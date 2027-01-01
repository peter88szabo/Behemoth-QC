use anyhow::{bail, Result};

use super::{atm, damping, model::D4Model, ncoord};
use crate::molecule::Molecule;
use crate::properties::eeq_charges::eeq_charge_gradient;

use super::parameters::{D4Config, D4ModelParameters};

#[derive(Clone, Debug)]
pub struct D4Result {
    pub energy: f64,
    pub two_body_energy: f64,
    pub three_body_energy: f64,
    pub coordination_numbers: Vec<f64>,
    pub charges: Vec<f64>,
    pub gradient: Vec<[f64; 3]>,
}

/// Compute molecular D4 energy (hartree) and gradient (hartree/bohr).
/// The pair term uses EEQ charges; ATM uses neutral-reference C6 coefficients
/// at the same geometry-dependent coordination numbers, as in upstream D4.
pub fn evaluate_molecule(molecule: &Molecule, config: &D4Config) -> Result<D4Result> {
    config.validate()?;
    let parameters = config.parameters()?;
    let model = D4Model::new(molecule)?;
    let atomic_numbers: Vec<usize> = molecule
        .atom
        .iter()
        .map(|atom| atom.nproton as usize)
        .collect();
    let nat = atomic_numbers.len();
    if nat == 0 {
        bail!("cannot evaluate D4 dispersion for an empty molecule");
    }
    let coordinates: Vec<[f64; 3]> = molecule.atom.iter().map(|atom| atom.coord).collect();
    let c6 = model.atomic_c6_with_derivatives(&config.model)?;

    let cutoff2 = config.two_body_cutoff_bohr * config.two_body_cutoff_bohr;

    let mut two_body_energy = 0.0;
    for i in 0..nat {
        for j in 0..i {
            let dx = coordinates[i][0] - coordinates[j][0];
            let dy = coordinates[i][1] - coordinates[j][1];
            let dz = coordinates[i][2] - coordinates[j][2];
            let r2 = dx * dx + dy * dy + dz * dz;
            if r2 > cutoff2 || r2 < f64::EPSILON {
                continue;
            }
            two_body_energy += damping::pair_energy(
                &parameters,
                atomic_numbers[i],
                atomic_numbers[j],
                r2,
                c6.values[i * nat + j],
            )?;
        }
    }

    // Atom-centered pass: for every atom i, sum over all j != i (each pair
    // visited from both sides). This gives every atom its own correctly
    // signed direct pairwise gradient contribution, and -- since
    // `c6.dc6_dcn[i*nat+j]`/`dc6_dq[i*nat+j]` are one-sided (atom i's own
    // CN/charge sensitivity) -- also its own correctly separated CN- and
    // charge-mediated derivative, without any double counting.
    let mut gradient = vec![[0.0; 3]; nat];
    let mut derivative_energy_cn = vec![0.0; nat];
    let mut derivative_energy_q = vec![0.0; nat];
    for i in 0..nat {
        for j in 0..nat {
            if i == j {
                continue;
            }
            let vector = [
                coordinates[i][0] - coordinates[j][0],
                coordinates[i][1] - coordinates[j][1],
                coordinates[i][2] - coordinates[j][2],
            ];
            let r2 = vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2];
            if r2 > cutoff2 || r2 < f64::EPSILON {
                continue;
            }
            let kernel = damping::pair_energy_and_derivatives(
                &parameters,
                atomic_numbers[i],
                atomic_numbers[j],
                r2,
                c6.values[i * nat + j],
            )?;
            let coefficient = 2.0 * kernel.derivative_r2;
            for axis in 0..3 {
                gradient[i][axis] += coefficient * vector[axis];
            }
            derivative_energy_cn[i] += kernel.derivative_c6 * c6.dc6_dcn[i * nat + j];
            derivative_energy_q[i] += kernel.derivative_c6 * c6.dc6_dq[i * nat + j];
        }
    }

    let three_body_energy = if config.three_body {
        // The published ATM term uses q=0 coefficients at the molecular CN,
        // not the charge-scaled coefficients of the two-body dispersion.
        // Its CN derivative remains active; its EEQ-charge derivative is zero.
        let neutral_c6 = model.neutral_atomic_c6_with_derivatives(&config.model)?;
        let atm_result = atm::evaluate_atm(
            &atomic_numbers,
            &coordinates,
            &neutral_c6.values,
            &neutral_c6.dc6_dcn,
            &neutral_c6.dc6_dq,
            &parameters,
            config.three_body_cutoff_bohr,
            config.cutoff_smoothing_width_bohr,
        )?;
        for atom in 0..nat {
            derivative_energy_cn[atom] += atm_result.derivative_energy_cn[atom];
            derivative_energy_q[atom] += atm_result.derivative_energy_q[atom];
            for axis in 0..3 {
                gradient[atom][axis] += atm_result.gradient[atom][axis];
            }
        }
        atm_result.energy
    } else {
        0.0
    };

    ncoord::add_coordination_gradient(molecule, &derivative_energy_cn, &mut gradient)?;
    let charges = model.charges().to_vec();
    let charge_gradient = eeq_charge_gradient(molecule, &charges, &derivative_energy_q)?;
    for atom in 0..nat {
        for axis in 0..3 {
            gradient[atom][axis] += charge_gradient[atom][axis];
        }
    }

    Ok(D4Result {
        energy: two_body_energy + three_body_energy,
        two_body_energy,
        three_body_energy,
        coordination_numbers: model.coordination_numbers().to_vec(),
        charges,
        gradient,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Charge changes the pair dispersion but not ATM at fixed coordinates.
    /// This catches accidental reuse of the charge-scaled two-body C6 tensor.
    #[test]
    fn atm_is_independent_of_molecular_charge_at_fixed_geometry() {
        let config = D4Config::new("wb97m").with_three_body(true);
        let neutral = evaluate_molecule(&water(), &config).unwrap();
        let charged = evaluate_molecule(&water().charge(1), &config).unwrap();
        assert!((neutral.three_body_energy - charged.three_body_energy).abs() < 1e-15);
        assert!((neutral.two_body_energy - charged.two_body_energy).abs() > 1e-7);
    }

    fn water() -> Molecule {
        Molecule::new(
            "3
water
O 0.000000 0.000000 0.117300
H 0.000000 0.757200 -0.469200
H 0.000000 -0.757200 -0.469200
",
        )
        .charge(0)
        .multi(1)
    }

    fn formaldehyde_like() -> Molecule {
        // Deliberately asymmetric (no point-group symmetry), so every
        // Cartesian gradient component is genuinely exercised rather than
        // some being forced to zero or paired up by symmetry.
        Molecule::new(
            "4
formaldehyde-like
O 0.00000 0.00000 0.00000
C 0.00000 0.00000 1.20000
H 0.00000 0.94000 1.76000
H 0.87000 -0.51000 1.69000
",
        )
        .charge(0)
        .multi(1)
    }

    #[test]
    fn analytic_gradient_matches_energy_finite_difference_with_three_body() {
        // This is the whole point of this module's analytic gradient: every
        // piece (D4's own covalent CN, the EEQ charge adjoint solve, the C6
        // chain rule through both, BJ, and ATM) has its own isolated
        // finite-difference test elsewhere in this module's submodules;
        // this is the end-to-end check that assembling them together (as
        // `evaluate_molecule` does) reproduces the *total* energy's own
        // numerical gradient, mirroring `dft_d3::tests::
        // analytical_gradient_matches_energy_finite_difference`.
        let molecule = formaldehyde_like();
        let config = D4Config::new("pbe0").with_three_body(true);
        let analytic = evaluate_molecule(&molecule, &config).unwrap();
        let natoms = molecule.atom.len();
        let h = 2.0e-5;
        for atom in 0..natoms {
            for axis in 0..3 {
                let mut plus = molecule.clone();
                let mut minus = molecule.clone();
                plus.atom[atom].coord[axis] += h;
                minus.atom[atom].coord[axis] -= h;
                let numeric = (evaluate_molecule(&plus, &config).unwrap().energy
                    - evaluate_molecule(&minus, &config).unwrap().energy)
                    / (2.0 * h);
                assert!(
                    (analytic.gradient[atom][axis] - numeric).abs() < 5.0e-6,
                    "atom={atom} axis={axis} analytic={} numeric={numeric}",
                    analytic.gradient[atom][axis]
                );
            }
        }
    }

    #[test]
    fn gradient_matches_the_real_dftd4_program_on_propanal() {
        // The authoritative check on this module's analytic gradient: the
        // real reference implementation's own gradient, not a
        // finite-difference of Behemoth's own energy.
        //
        // Oracle: `dftd4 propanal.xyz -f r2scan-3c --grad --json` (dftd4
        // 3.x, the reference Fortran program), full precision read back out
        // of its JSON dump. r2SCAN-3c is used specifically because it is the
        // composite method that needs this gradient, and it exercises the
        // non-default charge-model parameters (`ga=2.0, gc=1.0`) plus
        // `s9=2.0` three-body scaling at the same time.
        //
        // Note this is a *pure* D4 comparison on a fixed geometry, so unlike
        // a CLI-level finite difference it carries no DFT-grid quadrature
        // noise -- the agreement below is a real statement about the
        // gradient formulas.
        //
        // Tolerances: every gradient component agrees to <= 1.1e-8 absolute,
        // on components of magnitude 1e-6 to 4e-5, i.e. three or more orders
        // of magnitude below the values themselves. That residual is the
        // floor set by this crate's `erf` approximation (documented max
        // absolute error ~1.5e-7, see `crate::numeric::erf`), which enters
        // both coordination numbers and the EEQ Coulomb matrix and equally
        // limits the *energy* comparison here (2.8e-9) and in the
        // pre-existing energy tests. A genuine missing chain-rule term would
        // show up at the 1e-5-1e-6 level -- comparable to the gradient
        // itself -- not this far below it.
        const ORACLE_ENERGY: f64 = -0.0013526001478662095;
        #[rustfmt::skip]
        const ORACLE_GRADIENT: [[f64; 3]; 8] = [
            [ 7.739674348012e-06, 0.0,  1.709373710180e-06],
            [ 1.372279859244e-05, 0.0,  3.209049804175e-05],
            [ 7.988930997754e-06, 0.0, -2.932589377192e-06],
            [ 1.142798773025e-05, 0.0,  1.528759653973e-05],
            [ 1.664539988500e-06, 0.0,  1.553928943973e-05],
            [-1.290006444547e-05, 0.0, -1.407153197239e-05],
            [-1.755268523056e-05, 0.0, -3.895339478430e-05],
            [-1.209118198093e-05, 0.0, -8.669241597511e-06],
        ];

        let molecule = Molecule::new(include_str!("reference/propanal.xyz"))
            .charge(0)
            .multi(1);
        let config = D4Config::new("r2scan-3c")
            .with_three_body(true)
            .with_model_parameters(D4ModelParameters {
                ga: 2.0,
                gc: 1.0,
                wf: 6.0,
            });
        let result = evaluate_molecule(&molecule, &config).unwrap();

        assert!(
            (result.energy - ORACLE_ENERGY).abs() < 1.0e-8,
            "energy = {:.15e}, oracle = {ORACLE_ENERGY:.15e}",
            result.energy
        );
        for atom in 0..8 {
            for axis in 0..3 {
                assert!(
                    (result.gradient[atom][axis] - ORACLE_GRADIENT[atom][axis]).abs() < 5.0e-8,
                    "atom={atom} axis={axis} behemoth={:.9e} dftd4={:.9e}",
                    result.gradient[atom][axis],
                    ORACLE_GRADIENT[atom][axis]
                );
            }
        }
    }

    #[test]
    fn gradient_sums_to_zero_by_translational_invariance() {
        let molecule = formaldehyde_like();
        let config = D4Config::new("pbe0").with_three_body(true);
        let result = evaluate_molecule(&molecule, &config).unwrap();
        for axis in 0..3 {
            let sum: f64 = result.gradient.iter().map(|g| g[axis]).sum();
            assert!(sum.abs() < 1.0e-9, "axis={axis} sum={sum}");
        }
    }

    #[test]
    fn atomic_c6_matches_the_real_dftd4_program() {
        // Regression test for a real bug: `element_references` originally
        // charge-scaled the hydride correction against `clsq`
        // (reference_charge, meant for the *outer* charge scaling against
        // an atom's actual molecular charge in `model::weight_references`)
        // instead of `clsh` (reference_secondary_charge, the correct
        // argument for this inner correction). For oxygen this made `zeta`
        // wildly overestimate the correction on the two references with
        // `hydride_count > 0`, subtracting more polarizability than the raw
        // reference had and collapsing both to exactly zero via the
        // `max(..., 0)` clamp -- silently, with no panic, just a C6(O,O)
        // about 117x too small.
        //
        // Oracle: `dftd4 water.xyz -f pbe0 --property -v` (dftd4 3.x /
        // libdftd4.so.4.2.0, the real reference implementation), on this
        // exact geometry: C6(O,O) = 24.9480, C6(H,H) = 0.7241 Eh*a0^6.
        let config = D4Config::new("pbe0").with_three_body(true);
        let model = D4Model::new(&water()).unwrap();
        let c6 = model.atomic_c6(&config.model).unwrap();
        let nat = 3;
        assert!(
            (c6[0] - 24.9480).abs() < 1.0e-3,
            "C6(O,O) = {}, expected 24.9480",
            c6[0]
        );
        assert!(
            (c6[1 * nat + 1] - 0.7241).abs() < 1.0e-3,
            "C6(H,H) = {}, expected 0.7241",
            c6[1 * nat + 1]
        );
    }

    #[test]
    fn water_pbe0_d4_matches_the_real_dftd4_program() {
        // Oracle: `dftd4 water.xyz -f pbe0 --property -v` (dftd4 3.x /
        // libdftd4.so.4.2.0, the real reference implementation, not a
        // reimplementation), on this exact geometry:
        //   CN(O) = 1.6112, CN(H) = 0.8056 (both H atoms)
        //   q(O) = -0.5978, q(H) = 0.2989
        //   C6(O,O) = 24.9480 Eh*a0^6, alpha(0)(O) = 6.7547 a0^3
        //   Dispersion energy = -1.5632190334895e-4 Eh
        let config = D4Config::new("pbe0").with_three_body(true);
        let result = evaluate_molecule(&water(), &config).unwrap();

        assert!(
            (result.coordination_numbers[0] - 1.6112).abs() < 1.0e-3,
            "CN(O) = {}",
            result.coordination_numbers[0]
        );
        assert!(
            (result.coordination_numbers[1] - 0.8056).abs() < 1.0e-3,
            "CN(H) = {}",
            result.coordination_numbers[1]
        );
        assert!(
            (result.charges[0] - (-0.5978)).abs() < 1.0e-3,
            "q(O) = {}",
            result.charges[0]
        );
        assert!(
            (result.energy - (-1.5632190334895e-4)).abs() < 1.0e-6,
            "D4 energy = {:.12}, expected -1.5632190334895e-4",
            result.energy
        );
    }
}
