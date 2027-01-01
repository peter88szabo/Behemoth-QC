//! Relaxation and dynamics of a QM/MM system through the existing optimizer
//! and MD engine, with one energy definition for both.

use anyhow::{bail, Result};

use crate::moldyn::{run_nve, run_nvt, MdConfig, MdEnsemble, MdForceResult, MdResult};
use crate::molecule::Molecule;
use crate::optimizer::minimum_cartesian::{minimize_cartesian, CartesianMinimumOptions, CartesianMinimumResult};

use super::provider::QmmmSystem;

const BOHR_TO_ANGSTROM: f64 = 0.529_177_210_903;

/// Cartesian minimization of the full geometry from `x0` (bohr).
pub fn relax(system: &mut QmmmSystem, x0: Vec<f64>, options: CartesianMinimumOptions) -> Result<CartesianMinimumResult> {
    minimize_cartesian(x0, system, options)
}

/// Builds the full-system `Molecule` the MD engine propagates. It carries the
/// elements, masses and coordinates; no electronic method is attached because
/// every force comes through the QM/MM provider.
pub fn full_system_molecule(elements: &[String], x: &[f64]) -> Result<Molecule> {
    if x.len() != 3 * elements.len() {
        bail!("geometry and element list disagree");
    }
    use std::fmt::Write as _;
    let mut text = crate::utils::xyzparser::xyz_header(elements.len(), "QM/MM system");
    for (i, e) in elements.iter().enumerate() {
        writeln!(
            text,
            "{e} {:.12} {:.12} {:.12}",
            x[3 * i] * BOHR_TO_ANGSTROM,
            x[3 * i + 1] * BOHR_TO_ANGSTROM,
            x[3 * i + 2] * BOHR_TO_ANGSTROM
        )
        .unwrap();
    }
    // The XYZ parser assigns the site types and masses, but printing in
    // angstroms and converting back would perturb a checkpoint's Cartesian
    // phase-space point on every restart. Restore both coordinate views
    // from the original binary64 values in bohr before the first force.
    let mut mol = Molecule::new(&text);
    for (i, xyz) in x.chunks_exact(3).enumerate() {
        let r = [xyz[0], xyz[1], xyz[2]];
        mol.xyz[i] = r;
        mol.atom[i].coord = r;
    }
    Ok(mol)
}

/// NVE or NVT dynamics of the full system. The provider is evaluated at every
/// force point; SCF is reconverged each time, never reused stale.
pub fn run_dynamics(system: &mut QmmmSystem, elements: &[String], x0: &[f64], config: &MdConfig) -> Result<MdResult> {
    if system.droplet_wall().is_some() && config.remove_center_of_mass {
        bail!("a droplet wall exerts an external force: set remove_center_of_mass = false");
    }
    let mut molecule = full_system_molecule(elements, x0)?;
    // The solvent model supplies what an element table cannot: united-atom
    // masses and the rigid bond lengths its parametrization assumed. Both are
    // merged into the caller's configuration here rather than being left for
    // every entry point to remember.
    let mut config = config.clone();
    let solvent = system.partition().solvent();
    let site_masses = solvent.site_masses();
    if !site_masses.is_empty() {
        let mut masses = config
            .masses_amu
            .clone()
            .unwrap_or_else(|| molecule.mass.clone());
        for (atom, mass) in site_masses {
            masses[atom] = mass;
        }
        config.masses_amu = Some(masses);
    }
    let constraints = solvent.constraints();
    if !constraints.is_empty() {
        config.constraints = constraints;
    }
    // Under periodic boundaries the integrator folds molecules back into the
    // cell as they leave it, by their centre and never atom by atom: an
    // atom-wise wrap would split a molecule across a face and tear apart
    // every bond and angle the force field computes from direct differences.
    // The solute is wrapped as one more rigid group for the same reason.
    if let Some(cell) = system.periodic_cell() {
        let mut groups = solvent.molecules();
        // The solute moves as one more rigid group -- unless there is none. An
        // empty group would divide by zero computing its centre, and in the
        // barostat it would also add one to the N of `N kT ln(V'/V)`, biasing
        // the pressure by a molecule that does not exist.
        if !system.partition().qm_atoms().is_empty() {
            groups.push(system.partition().qm_atoms().to_vec());
        }
        config.periodic_wrap = Some((cell.length(), groups));
    }
    let config = &config;
    let mut grad_fn = |mol: &mut Molecule| -> Result<MdForceResult> {
        let x: Vec<f64> = mol.xyz.iter().flat_map(|c| c.iter().copied()).collect();
        let evaluation = system.evaluate(&x)?;
        Ok(MdForceResult::new(evaluation.energy.total(), evaluation.gradient))
    };
    let start = crate::profile::enabled().then(std::time::Instant::now);
    let result = match config.ensemble {
        MdEnsemble::Nve => run_nve(&mut molecule, config, &mut grad_fn),
        MdEnsemble::Nvt => run_nvt(&mut molecule, config, &mut grad_fn),
    };
    if let Some(t) = start {
        crate::profile::charge(crate::profile::Kernel::Dynamics, t.elapsed());
        crate::profile::report();
    }
    result
}

/// Reconstruct both coordinate views repeatedly without propagating or
/// wrapping a physical step. Even a small conversion factor mismatch would
/// compound over many pressure-relaxation segments or production restarts.
#[test]
fn checkpoint_coordinates_survive_repeated_reconstruction() -> Result<()> {
    let labels = vec!["He".into(), "H".into()];
    let original = vec![11.338_355_931_600_04, -0.5, 1.0e-14, -2.135, 0.0, 0.001];
    let mut x = original.clone();
    for _ in 0..16 {
        let mol = full_system_molecule(&labels, &x)?;
        x = mol.xyz.iter().flatten().copied().collect();
        assert_eq!(x, original);
        assert_eq!(mol.atom.iter().flat_map(|atom| atom.coord).collect::<Vec<_>>(), original);
    }
    Ok(())
}
