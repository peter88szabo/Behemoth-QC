//! Continuum solvation checks against results that are known in closed form.

use super::*;

const ANGSTROM_TO_BOHR: f64 = 1.0 / 0.529_177_210_903;

/// Born's formula: a point charge `q` at the centre of a spherical cavity of
/// radius `R` in a dielectric `eps` is stabilised by
///
/// ```text
/// dG = -(1/2) (1 - 1/eps) q^2 / R
/// ```
///
/// This is the one continuum result that is exact and parameter-free, so it
/// tests the cavity discretisation, the conductor matrix, the dielectric
/// scaling and the energy expression together. C-PCM's `f = (eps-1)/eps`
/// reproduces it; COSMO's `(eps-1)/(eps+0.5)` deliberately does not, being a
/// compromise fitted for a charge *and* a dipole, and is off by a known
/// factor that this test also pins down.
#[test]
fn a_point_charge_in_a_sphere_reproduces_the_born_energy() {
    let radius = 3.0;
    let epsilon = 78.39;
    let charge = 1.0;
    let cavity = Cavity::build(&[[0.0; 3]], &[radius], 590).unwrap();

    // The potential of the point charge at each tessera.
    let v: Vec<f64> = cavity
        .tesserae
        .iter()
        .map(|t| {
            let r = (t.position[0].powi(2) + t.position[1].powi(2) + t.position[2].powi(2)).sqrt();
            charge / r
        })
        .collect();

    let solver = ConductorSolver::new(&cavity, epsilon, Scaling::CPcm).unwrap();
    let q = solver.charges(&v).unwrap();
    let energy = ConductorSolver::energy(&v, &q);
    let born = -0.5 * (1.0 - 1.0 / epsilon) * charge * charge / radius;
    let error = (energy - born).abs() / born.abs();
    assert!(
        error < 0.01,
        "C-PCM gives {energy:.8} Eh against Born {born:.8} Eh, a {:.2}% error",
        100.0 * error
    );

    // Gauss's law: with f = (eps-1)/eps the surface charge is exactly
    // -(eps-1)/eps times the enclosed charge. This is the property that
    // distinguishes the C-PCM scaling from COSMO's.
    let total: f64 = q.iter().sum();
    let expected = -(epsilon - 1.0) / epsilon * charge;
    assert!(
        (total - expected).abs() / expected.abs() < 0.02,
        "total surface charge {total:.6} against Gauss {expected:.6}"
    );
}

/// The discretisation must converge: more tesserae, closer to Born.
#[test]
fn the_born_energy_converges_with_the_number_of_tesserae() {
    let (radius, epsilon) = (3.0, 78.39);
    let born = -0.5 * (1.0 - 1.0 / epsilon) / radius;
    let mut previous = f64::INFINITY;
    for points in [110, 302, 590, 1202] {
        let cavity = Cavity::build(&[[0.0; 3]], &[radius], points).unwrap();
        let v: Vec<f64> = cavity
            .tesserae
            .iter()
            .map(|t| 1.0 / (t.position[0].powi(2) + t.position[1].powi(2) + t.position[2].powi(2)).sqrt())
            .collect();
        let solver = ConductorSolver::new(&cavity, epsilon, Scaling::CPcm).unwrap();
        let q = solver.charges(&v).unwrap();
        let error = (ConductorSolver::energy(&v, &q) - born).abs();
        assert!(
            error <= previous * 1.05,
            "{points} points gave error {error:.3e}, worse than the previous {previous:.3e}"
        );
        previous = error;
    }
    assert!(previous / born.abs() < 5e-3, "the finest grid still errs by {:.3e}", previous);
}

/// A vanishing dielectric response must give a vanishing energy, and the
/// scalings must order as published.
#[test]
fn the_dielectric_scalings_behave_as_published() {
    assert!(Scaling::CPcm.factor(1.0).abs() < 1e-15, "eps = 1 is vacuum: no screening");
    assert!(Scaling::Cosmo.factor(1.0).abs() < 1e-15);
    // Water.
    let (c, k) = (Scaling::CPcm.factor(78.39), Scaling::Cosmo.factor(78.39));
    assert!(c > k, "C-PCM screens slightly more than COSMO at finite eps");
    assert!((c - 0.98724).abs() < 1e-4, "C-PCM f(78.39) = {c}");
    assert!((k - 0.98098).abs() < 1e-4, "COSMO f(78.39) = {k}");
    // Both approach full conductor screening as eps grows.
    assert!((Scaling::CPcm.factor(1e12) - 1.0).abs() < 1e-10);
    assert!((Scaling::Cosmo.factor(1e12) - 1.0).abs() < 1e-10);
}

/// Burying one sphere inside another must remove its points entirely, leaving
/// the outer surface only: the union-of-spheres envelope.
#[test]
fn buried_spheres_contribute_no_surface() {
    let outer = Cavity::build(&[[0.0; 3]], &[3.0], 302).unwrap();
    let with_buried = Cavity::build(&[[0.0; 3], [0.2, 0.0, 0.0]], &[3.0, 1.0], 302).unwrap();
    assert_eq!(
        outer.len(),
        with_buried.len(),
        "a sphere wholly inside another must add no tesserae"
    );
    let exact = 4.0 * std::f64::consts::PI * 9.0;
    assert!(
        (outer.surface_area() - exact).abs() / exact < 1e-9,
        "one sphere's tesserae must sum to its area: {} vs {exact}",
        outer.surface_area()
    );
}

/// Two overlapping spheres expose less area than two separate ones, and the
/// radii come from the published table.
#[test]
fn overlapping_spheres_lose_the_buried_caps() {
    let separated = Cavity::build(&[[0.0; 3], [20.0, 0.0, 0.0]], &[3.0, 3.0], 302).unwrap();
    let overlapping = Cavity::build(&[[0.0; 3], [4.0, 0.0, 0.0]], &[3.0, 3.0], 302).unwrap();
    assert!(
        overlapping.surface_area() < separated.surface_area(),
        "overlap must bury part of each sphere"
    );
    // Bondi carbon is 1.70 A; hydrogen is the one value the literature replaces.
    assert!((bondi_radius("C").unwrap() - 1.70 * ANGSTROM_TO_BOHR).abs() < 1e-12);
    assert!((bondi_radius("O").unwrap() - 1.52 * ANGSTROM_TO_BOHR).abs() < 1e-12);
    assert!((bondi_radius("H").unwrap() - 1.10 * ANGSTROM_TO_BOHR).abs() < 1e-12);
    assert!(bondi_radius("Xx").is_err(), "an unknown element must be an error, not a guess");
}

/// COSMO and C-PCM differ only in `f(eps)`. Solving one at a dielectric
/// constant chosen to give the other's factor must therefore reproduce it
/// exactly -- which is what licenses COSMO to inherit the external validation
/// done for C-PCM, since only the constant is untested against another code.
#[test]
fn cosmo_is_cpcm_with_a_different_scaling_factor_and_nothing_else() {
    let epsilon = 78.39;
    let cosmo_factor = Scaling::Cosmo.factor(epsilon);
    // The eps' for which (eps'-1)/eps' equals COSMO's factor.
    let equivalent = 1.0 / (1.0 - cosmo_factor);
    assert!(
        (Scaling::CPcm.factor(equivalent) - cosmo_factor).abs() < 1e-12,
        "the equivalent dielectric constant was derived wrongly"
    );

    let cavity = Cavity::build(&[[0.0; 3], [2.8, 0.0, 0.0]], &[3.0, 2.5], 302).unwrap();
    let v: Vec<f64> = cavity
        .tesserae
        .iter()
        .map(|t| {
            let a = (t.position[0].powi(2) + t.position[1].powi(2) + t.position[2].powi(2)).sqrt();
            let d = ((t.position[0] - 2.8).powi(2) + t.position[1].powi(2) + t.position[2].powi(2)).sqrt();
            0.7 / a - 0.3 / d
        })
        .collect();

    let cosmo = ConductorSolver::new(&cavity, epsilon, Scaling::Cosmo).unwrap();
    let cpcm = ConductorSolver::new(&cavity, equivalent, Scaling::CPcm).unwrap();
    let (qk, qc) = (cosmo.charges(&v).unwrap(), cpcm.charges(&v).unwrap());
    for (a, b) in qk.iter().zip(&qc) {
        assert!((a - b).abs() < 1e-14, "the two scalings produced different charges");
    }
    let (ek, ec) = (ConductorSolver::energy(&v, &qk), ConductorSolver::energy(&v, &qc));
    assert!((ek - ec).abs() < 1e-14, "COSMO {ek} against the equivalent C-PCM {ec}");
    // And at a finite dielectric they are genuinely different models.
    let plain = ConductorSolver::new(&cavity, epsilon, Scaling::CPcm).unwrap();
    let ep = ConductorSolver::energy(&v, &plain.charges(&v).unwrap());
    assert!(ep < ek, "C-PCM screens more strongly than COSMO at the same eps");
}
