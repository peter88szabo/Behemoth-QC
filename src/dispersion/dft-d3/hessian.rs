//! D3 curvature including environment-dependent dispersion coefficients.
//! All seven native pair damping recipes and the optional ATM term use
//! the same CN and radial cutoffs as the energy and force driver.

use super::{
    data,
    model::{D3Model, COORDINATION_STEEPNESS},
    D3Config, D3Damping, D3Parameters,
};
use crate::dispersion::hessian::{
    atm, switch, Bond, Derivatives, Edge, Jet,
    Variable::{Cn, Distance},
};
use crate::molecule::Molecule;
use anyhow::Result;

/// Evaluate a pair in (R²,CN_i,CN_j). In particular Z damping depends
/// on C6 in the denominator, so its CN curvature cannot be obtained by
/// merely multiplying the curvature of an undamped dispersion coefficient.
fn pair(p: &D3Parameters, zi: usize, zj: usize, u: Jet<3>, c: Jet<3>) -> Result<Jet<3>> {
    let rr = 3. * data::r4r2(zi)? * data::r4r2(zj)?;
    let r0 = p.a1 * rr.sqrt() + p.a2;
    let u3 = u.powi(3);
    let u4 = u.powi(4);
    let potential = match p.damping {
        D3Damping::Rational | D3Damping::ModifiedRational => {
            p.s6 / (u3 + r0.powi(6)) + p.s8 * rr / (u4 + r0.powi(8))
        }
        D3Damping::Zero | D3Damping::ModifiedZero => {
            let r = u.sqrt();
            let radius = data::vdw_radius(zi, zj)?;
            let scale = |s: f64, a: f64| {
                let t = if p.damping == D3Damping::Zero {
                    (s * radius / r).powf(a)
                } else {
                    (r / (s * radius) + p.bet * radius).powf(-a)
                };
                1. / (1. + 6. * t)
            };
            p.s6 * scale(p.rs6, p.alp) / u3 + p.s8 * rr * scale(p.rs8, p.alp + 2.) / u4
        }
        D3Damping::OptimizedPower => {
            let d = u.powf(-0.5 * p.bet);
            p.s6 / (u3 + r0.powf(p.bet + 6.) * d) + p.s8 * rr / (u4 + r0.powf(p.bet + 8.) * d)
        }
        D3Damping::Cso => {
            let sigmoid = 1. / (1. + (u.sqrt() - p.a2 * rr.sqrt()).exp());
            (p.s6 + p.a1 * sigmoid) / (u3 + (p.rs6 * rr.sqrt() + p.rs8).powi(6))
        }
        D3Damping::Z => {
            let radius = p.a1 / (zi + zj) as f64;
            p.s6 / (u3 + radius * c) + p.s8 * rr / (u4 + radius * rr * c)
        }
    };
    Ok(-c * potential)
}

/// Differentiate the normalized interpolation with both atoms active.
/// A cutoff is a fixed local membership decision, as in the gradient.
pub(crate) fn evaluate(mol: &Molecule, config: &D3Config) -> Result<Derivatives> {
    config.validate()?;
    let p = config.parameters()?;
    let n = mol.atom.len();
    let z: Vec<_> = mol.atom.iter().map(|a| a.nproton as usize).collect();
    let coords: Vec<_> = mol.atom.iter().map(|a| a.coord).collect();
    let model = D3Model::new(&z)?;
    let cn = model.coordination_numbers(&coords, config.coordination_cutoff_bohr)?;
    let w: Vec<_> = cn
        .iter()
        .enumerate()
        .map(|(i, &x)| model.weight_curvatures(i, x))
        .collect();
    let mut h = Derivatives::zeros(4 * n);
    let mut counts = Vec::new();
    let triples = n >= 3 && p.s9.abs() >= f64::EPSILON;
    let mut edges = if triples {
        vec![Edge::default(); n * n]
    } else {
        Vec::new()
    };
    for i in 1..n {
        for j in 0..i {
            let b = Bond::new(mol, i, j);
            if b.u >= 1e-12 && b.u <= config.coordination_cutoff_bohr.powi(2) {
                let radius = data::covalent_radius(z[i])? + data::covalent_radius(z[j])?;
                let r = Jet::<1>::variable(b.u, 0).sqrt();
                let count = 1. / (1. + (-COORDINATION_STEEPNESS * (radius / r - 1.)).exp());
                counts.push((b, count));
            }
            if b.u < f64::EPSILON {
                continue;
            }
            let mut c = Jet::<2>::constant(0.);
            for (s, &a) in w[i].iter().enumerate() {
                for (t, &b) in w[j].iter().enumerate() {
                    c = c + a.lift::<2>([0]) * b.lift([1]) * data::reference_c6(z[i], s, z[j], t)?;
                }
            }
            if b.u <= config.two_body_cutoff_bohr.powi(2) {
                let u = Jet::variable(b.u, 0);
                let sw = switch(
                    u.sqrt(),
                    config.two_body_cutoff_bohr,
                    config.cutoff_smoothing_width_bohr,
                );
                let e = pair(&p, z[i], z[j], u, c.lift([1, 2]))? * sw;
                h.add(n, [Distance(b), Cn(i), Cn(j)], e);
            }
            if triples {
                edges[i * n + j] = Edge {
                    c6: c,
                    radius: 4. / 3. * data::vdw_radius(z[i], z[j])?,
                };
            }
        }
    }
    if triples {
        atm(
            mol,
            &mut h,
            &edges,
            p.s9,
            p.alp + 2.,
            config.three_body_cutoff_bohr,
            config.cutoff_smoothing_width_bohr,
        );
    }
    h.project(mol, &counts, None)
}
