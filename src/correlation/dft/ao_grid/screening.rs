//! Conservative support bounds for values, gradients and Hessians of shells.
use super::{cartesian_to_spherical_transform, PreparedAoShell, RhfBasisRepresentation};

/// Below the batch AO threshold, including normalization and spherical mixing.
pub(super) const DERIVATIVE_BOUND: f64 = 1e-18;

pub(super) fn derivative_support_squared(
    shell: &PreparedAoShell,
    rep: RhfBasisRepresentation,
) -> f64 {
    let spherical_bound = if rep == RhfBasisRepresentation::Spherical {
        let t = cartesian_to_spherical_transform(shell.angular_momentum);
        (0..t.spherical_count())
            .map(|s| {
                (0..shell.angular_components.len())
                    .map(|c| t.coefficient(s, c).abs())
                    .sum::<f64>()
            })
            .fold(0.0, f64::max)
    } else {
        1.0
    };
    let coefficients: Vec<f64> = (0..shell.exponents.len())
        .map(|p| {
            (0..shell.angular_components.len())
                .map(|c| shell.normalized_coefficients[c * shell.exponents.len() + p].abs())
                .fold(0.0, f64::max)
                * spherical_bound
        })
        .collect();
    let bound = |radius: f64| -> f64 {
        let l = shell.angular_momentum;
        shell
            .exponents
            .iter()
            .zip(&coefficients)
            .map(|(&a, &c)| {
                // Supremum of r^k exp(-a r^2) over the entire exterior r >= R.
                let term = |k: usize| {
                    let r = radius.max((k as f64 / (2.0 * a)).sqrt());
                    r.powi(k as i32) * (-a * r * r).exp()
                };
                let value = term(l);
                let grad =
                    (if l > 0 { l as f64 * term(l - 1) } else { 0.0 }) + 2.0 * a * term(l + 1);
                let hess = (if l > 1 {
                    (l * (l - 1)) as f64 * term(l - 2)
                } else {
                    0.0
                }) + 2.0 * a * (2 * l + 1) as f64 * term(l)
                    + 4.0 * a * a * term(l + 2);
                c * (value + grad + hess)
            })
            .sum()
    };
    let mut radius = 1.0;
    while bound(radius) > DERIVATIVE_BOUND && radius < 1e12 {
        radius *= 2.0;
    }
    if !bound(radius).is_finite() || bound(radius) > DERIVATIVE_BOUND {
        return f64::INFINITY;
    }
    let mut lower = radius * 0.5;
    for _ in 0..24 {
        let middle = (lower + radius) * 0.5;
        if bound(middle) > DERIVATIVE_BOUND {
            lower = middle;
        } else {
            radius = middle;
        }
    }
    radius * radius
}

pub(super) fn batch_distance_squared(center: [f64; 3], lower: [f64; 3], upper: [f64; 3]) -> f64 {
    (0..3)
        .map(|k| {
            let d = (lower[k] - center[k]).max(center[k] - upper[k]).max(0.0);
            d * d
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::super::{
        evaluate_shell_with_hessian, AoValuesGradientAndHessian, MolecularGridBatch,
        PreparedAoBasis,
    };
    use super::*;
    use crate::molecule::Molecule;

    #[test]
    fn bounded_hessian_screening_matches_unscreened_through_f_shells() {
        let molecule = Molecule::new(
            "2
CO
C -.2 .1 .3
O 1.0 -.3 .2
",
        )
        .basis("def2-tzvp");
        for rep in [
            RhfBasisRepresentation::Cartesian,
            RhfBasisRepresentation::Spherical,
        ] {
            let basis = PreparedAoBasis::new(&molecule, rep).unwrap();
            for shell in &basis.shells {
                for factor in [0.9, 1.001, 1.5] {
                    let r = shell.derivative_support_squared.sqrt() * factor;
                    let x = [shell.center[0] + r * 0.6];
                    let y = [shell.center[1] + r * 0.8];
                    let z = [shell.center[2]];
                    let batch = MolecularGridBatch {
                        x: &x,
                        y: &y,
                        z: &z,
                        weights: &[1.0],
                        owners: &[0],
                    };
                    let actual = basis.evaluate_batch_with_hessian(batch);
                    let mut expected = AoValuesGradientAndHessian::zeros(basis.number_of_aos(), 1);
                    for s in &basis.shells {
                        let mut unscreened = s.clone();
                        unscreened.derivative_support_squared = f64::INFINITY;
                        // Isolate screening error from harmless reassociation in
                        // specialized kernels (checked against the general
                        // kernel by a separate derivative-equivalence test).
                        evaluate_shell_with_hessian(&unscreened, rep, batch, &mut expected);
                    }
                    for (a, b) in std::iter::once((&actual.values, &expected.values))
                        .chain(actual.gradient.iter().zip(expected.gradient.iter()))
                        .chain(actual.hessian.iter().zip(expected.hessian.iter()))
                    {
                        assert!(a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-17));
                    }
                }
            }
        }
    }
}
