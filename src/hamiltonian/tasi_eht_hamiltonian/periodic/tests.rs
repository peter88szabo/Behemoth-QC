//! Validation of periodic TASI against limits whose answer is known exactly.
//!
//! The isolated-molecule limit is the load-bearing test here. Put one molecule
//! in a cell far larger than the overlap cutoff and no image can contribute, so
//! `S(Gamma)` and `H(Gamma)` must equal the molecular matrices *element by
//! element*, and the band energy must equal the molecular electronic energy.
//! That checks the shell grouping, the image enumeration, the cutoff test, the
//! Wolfsberg-Helmholtz evaluation and the occupation filling in one shot,
//! against a reference that is independently tested.

use anyhow::Result;

use super::matrices::gamma_point_matrices;
use super::options::PeriodicTasiOptions;
use super::{periodic_repulsion_energy, periodic_tasi_energy, periodic_tasi_gradient};
use crate::hamiltonian::tasi_eht_hamiltonian::slater_basis::{
    build_slater_basis, slater_overlap_from_basis,
};
use crate::hamiltonian::tasi_eht_hamiltonian::TasiEhtParams;
use crate::molecule::Molecule;

/// A cell far wider than twice the overlap cutoff, so no image reaches back.
const ISOLATING_CELL: f64 = 60.0;

fn methanol() -> Molecule {
    let xyz = "6
methanol
C  -0.047131  0.664389  0.000000
O  -0.047131 -0.758551  0.000000
H  -1.092995  0.969785  0.000000
H   0.878534 -1.048458  0.000000
H   0.437145  1.080376  0.891772
H   0.437145  1.080376 -0.891772
";
    Molecule::new(xyz).charge(0).multi(1).basis("sto-3g")
}

fn isolating_options() -> PeriodicTasiOptions {
    PeriodicTasiOptions {
        lattice: [
            [ISOLATING_CELL, 0.0, 0.0],
            [0.0, ISOLATING_CELL, 0.0],
            [0.0, 0.0, ISOLATING_CELL],
        ],
        ..PeriodicTasiOptions::default()
    }
}

/// `S(Gamma)` and `H(Gamma)` in an isolating cell are the molecular matrices.
#[test]
fn isolating_cell_reproduces_the_molecular_matrices() -> Result<()> {
    let mol = methanol();
    let params = TasiEhtParams::from_default_json_file()?;
    let options = isolating_options();

    let periodic = gamma_point_matrices(&mol, &params, &options)?;
    let molecular_overlap = slater_overlap_from_basis(&build_slater_basis(&mol, &params)?);

    assert_eq!(periodic.overlap.dim(), molecular_overlap.dim());
    let worst_overlap = periodic
        .overlap
        .iter()
        .zip(molecular_overlap.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    println!("isolating cell: worst |S(Gamma) - S_molecular| = {worst_overlap:.3e}");
    assert!(
        worst_overlap < 1.0e-12,
        "S(Gamma) differs from the molecular overlap by {worst_overlap:.3e}"
    );

    let mut reference = methanol();
    let molecular = reference.tasi_eht_energy_closed_shell(&params, 1.0e-10)?;
    let worst_hamiltonian = periodic
        .hamiltonian
        .iter()
        .zip(molecular.hamiltonian.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    println!("isolating cell: worst |H(Gamma) - H_molecular| = {worst_hamiltonian:.3e}");
    assert!(
        worst_hamiltonian < 1.0e-12,
        "H(Gamma) differs from the molecular Hamiltonian by {worst_hamiltonian:.3e}"
    );
    Ok(())
}

/// The Gamma-point energy in an isolating cell is the molecular energy.
#[test]
fn isolating_cell_reproduces_the_molecular_energy() -> Result<()> {
    let mol = methanol();
    let params = TasiEhtParams::from_default_json_file()?;
    let options = isolating_options();

    let periodic = periodic_tasi_energy(&mol, &params, &options, 1.0e-10)?;
    let mut reference = methanol();
    let molecular = reference.tasi_eht_energy_closed_shell(&params, 1.0e-10)?;

    println!(
        "band {:.12} vs elec {:.12} | rep {:.12} vs {:.12} | images {}",
        periodic.e_band, molecular.e_elec, periodic.e_rep, molecular.e_rep, periodic.image_count
    );
    assert!(
        (periodic.e_band - molecular.e_elec).abs() < 1.0e-9,
        "band energy {} != molecular electronic energy {}",
        periodic.e_band,
        molecular.e_elec
    );
    assert!(
        (periodic.e_rep - molecular.e_rep).abs() < 1.0e-9,
        "lattice repulsion {} != molecular repulsion {}",
        periodic.e_rep,
        molecular.e_rep
    );
    // Closed shell with a gap: sharp occupations, and no entropy to report.
    assert_eq!(periodic.e_entropy, 0.0);
    let occupied = periodic.bands[0].occupations.iter().filter(|&&n| n > 1.5).count();
    assert_eq!(occupied as f64 * 2.0, periodic.nelec);
    Ok(())
}

/// Moving the cell contents by a lattice vector cannot change anything.
///
/// This is the cheapest way to catch an image enumeration that is not centred
/// on the origin, or a cutoff applied to the wrong displacement.
#[test]
fn translating_by_a_lattice_vector_leaves_the_energy_unchanged() -> Result<()> {
    let params = TasiEhtParams::from_default_json_file()?;
    let options = isolating_options();
    let base = periodic_tasi_energy(&methanol(), &params, &options, 1.0e-10)?;

    for shift in [
        [ISOLATING_CELL, 0.0, 0.0],
        [0.0, -ISOLATING_CELL, 0.0],
        [3.7, -1.2, 8.9],
    ] {
        let mut moved = methanol();
        for atom in moved.atom.iter_mut() {
            for k in 0..3 {
                atom.coord[k] += shift[k];
            }
        }
        for position in moved.xyz.iter_mut() {
            for k in 0..3 {
                position[k] += shift[k];
            }
        }
        let shifted = periodic_tasi_energy(&moved, &params, &options, 1.0e-10)?;
        let difference = (shifted.e_tot - base.e_tot).abs();
        println!("shift {shift:?}: |dE| = {difference:.3e}");
        assert!(
            difference < 1.0e-9,
            "translation by {shift:?} changed the energy by {difference:.3e}"
        );
    }
    Ok(())
}

/// A one-dimensional chain: the cheapest system where images actually contribute.
///
/// Equally spaced hydrogen atoms, two per cell. The isolating-cell tests check
/// that no image contributes when none should; this checks the opposite, that
/// the image sum converges when images do contribute.
///
/// Note this chain is *not* metallic at Gamma: folding two atoms into one cell
/// opens a bonding/antibonding gap at `k = 0`. Genuine metallic occupations
/// need `k`-point sampling, which is stage two.
fn hydrogen_chain(spacing: f64) -> (Molecule, [[f64; 3]; 3]) {
    // Two atoms per cell, so the cell is a proper repeat unit of the chain.
    let xyz = format!(
        "2
H chain
H  0.000000  0.000000  0.000000
H  {half:.8}  0.000000  0.000000
",
        half = 0.5 * spacing * 0.529_177_210_9,
    );
    let mol = Molecule::new(&xyz).charge(0).multi(1).basis("sto-3g");
    let lattice = [[spacing, 0.0, 0.0], [0.0, 40.0, 0.0], [0.0, 0.0, 40.0]];
    (mol, lattice)
}

#[test]
fn hydrogen_chain_lattice_sums_converge_with_the_cutoff() -> Result<()> {
    let params = TasiEhtParams::from_default_json_file()?;
    let (mol, lattice) = hydrogen_chain(5.0);

    let mut previous: Option<f64> = None;
    let mut converged = 0.0;
    for cutoff in [10.0, 15.0, 20.0, 25.0] {
        let options = PeriodicTasiOptions {
            lattice,
            overlap_cutoff: cutoff,
            repulsion_cutoff: cutoff,
            temperature_k: 1000.0,
            ..PeriodicTasiOptions::default()
        };
        let result = periodic_tasi_energy(&mol, &params, &options, 1.0e-10)?;
        let change = previous.map(|p: f64| (result.e_tot - p).abs());
        println!(
            "cutoff {cutoff:5.1} bohr: images {:4}  E = {:.12}  dE = {}",
            result.image_count,
            result.e_tot,
            change.map_or("-".to_string(), |d| format!("{d:.3e}"))
        );
        previous = Some(result.e_tot);
        converged = result.e_tot;
    }
    // Exponential decay: extending the cutoff past 20 bohr must do nothing.
    let tight = PeriodicTasiOptions {
        lattice,
        overlap_cutoff: 20.0,
        repulsion_cutoff: 20.0,
        temperature_k: 1000.0,
        ..PeriodicTasiOptions::default()
    };
    let reference = periodic_tasi_energy(&mol, &params, &tight, 1.0e-10)?;
    assert!(
        (converged - reference.e_tot).abs() < 1.0e-8,
        "energy still moving at 25 bohr: {:.3e}",
        (converged - reference.e_tot).abs()
    );
    Ok(())
}

/// Smearing lowers the free energy and conserves electrons.
///
/// At Gamma this chain has a gap, so the partial occupation here is thermal
/// rather than metallic. What is being tested is the plumbing -- that the
/// occupations come back normalized and that the entropy enters with the sign
/// that makes `e_tot` a free energy -- not metallic physics, which needs
/// `k`-point sampling.
#[test]
fn smearing_conserves_electrons_and_lowers_the_free_energy() -> Result<()> {
    let params = TasiEhtParams::from_default_json_file()?;
    let (mol, lattice) = hydrogen_chain(5.0);
    let make = |temperature_k| PeriodicTasiOptions {
        lattice,
        overlap_cutoff: 20.0,
        repulsion_cutoff: 20.0,
        temperature_k,
        ..PeriodicTasiOptions::default()
    };

    let cold = periodic_tasi_energy(&mol, &params, &make(0.0), 1.0e-10)?;
    let hot = periodic_tasi_energy(&mol, &params, &make(3000.0), 1.0e-10)?;

    println!(
        "T=0    E = {:.10}  entropy {:.3e}  occ {:?}",
        cold.e_tot, cold.e_entropy, &cold.bands[0].occupations
    );
    println!(
        "T=3000 E = {:.10}  entropy {:.3e}  occ {:?}  mu = {:.6}",
        hot.e_tot, hot.e_entropy, &hot.bands[0].occupations, hot.fermi_level
    );

    assert_eq!(cold.e_entropy, 0.0, "no smearing at zero temperature");
    assert!(
        hot.e_entropy < 0.0,
        "the entropy term must lower the free energy, got {}",
        hot.e_entropy
    );
    // Electron count is conserved whatever the smearing does.
    let electrons: f64 = hot.bands[0].occupations.iter().sum();
    assert!(
        (electrons - hot.nelec).abs() < 1.0e-9,
        "smearing lost electrons: {electrons} vs {}",
        hot.nelec
    );
    Ok(())
}

/// Move a molecule's atoms, keeping `xyz` and `atom` in step.
fn displace(mol: &Molecule, index: usize, axis: usize, step: f64) -> Molecule {
    let mut moved = mol.clone();
    moved.atom[index].coord[axis] += step;
    moved.xyz[index][axis] += step;
    moved
}

/// Central finite difference of the periodic energy, for every degree of freedom.
fn finite_difference_gradient(
    mol: &Molecule,
    params: &TasiEhtParams,
    options: &PeriodicTasiOptions,
    step: f64,
) -> Result<Vec<f64>> {
    let mut out = vec![0.0; 3 * mol.atom.len()];
    for atom in 0..mol.atom.len() {
        for axis in 0..3 {
            let up = periodic_tasi_energy(&displace(mol, atom, axis, step), params, options, 1.0e-10)?;
            let down =
                periodic_tasi_energy(&displace(mol, atom, axis, -step), params, options, 1.0e-10)?;
            out[3 * atom + axis] = (up.e_tot - down.e_tot) / (2.0 * step);
        }
    }
    Ok(out)
}

/// In an isolating cell the periodic gradient must be the molecular gradient.
///
/// This is the gradient counterpart of the matrix test: an exact reference
/// rather than a finite difference, and it covers `p` orbitals, which the
/// hydrogen chain below does not.
///
/// Dispersion is switched off in the reference, because the periodic path does
/// not carry it yet. Leaving it on would compare two different energies and the
/// mismatch would look like a gradient bug.
#[test]
fn isolating_cell_reproduces_the_molecular_gradient() -> Result<()> {
    let mut params = TasiEhtParams::from_default_json_file()?;
    params.dispersion = None;
    let options = isolating_options();

    let periodic = periodic_tasi_gradient(&methanol(), &params, &options, 1.0e-10)?;
    let mut reference = methanol();
    let (result, molecular) = reference.tasi_eht_energy_gradient(&params, 1.0e-10)?;

    let worst = periodic
        .gradient
        .iter()
        .zip(&molecular)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    println!(
        "isolating cell: E {:.12} vs {:.12}, worst |g_periodic - g_molecular| = {worst:.3e}",
        periodic.energy.e_tot, result.e_tot
    );
    assert!(
        worst < 1.0e-9,
        "periodic gradient differs from the molecular one by {worst:.3e}"
    );
    Ok(())
}

/// A cell small enough that images contribute, checked against finite differences.
///
/// Exercise both weak images and a dense periodic cell. The latter is a
/// force stress test, not a proposed crystal geometry. Distances in bohr.
#[test]
fn interacting_cell_gradient_matches_finite_differences() -> Result<()> {
    for a in [6.0_f64, 12.0] {
        check_image_gradient(a)?;
    }
    Ok(())
}

fn check_image_gradient(a: f64) -> Result<()> {
    let params = TasiEhtParams::from_default_json_file()?;
    let mol = methanol();
    let options = PeriodicTasiOptions {
        lattice: [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]],
        overlap_cutoff: 20.0,
        repulsion_cutoff: 20.0,
        temperature_k: 0.0,
        ..PeriodicTasiOptions::default()
    };

    // The images must actually matter, or this test is the isolating one again.
    let isolated = periodic_tasi_energy(&mol, &params, &isolating_options(), 1.0e-10)?;
    let packed = periodic_tasi_energy(&mol, &params, &options, 1.0e-10)?;
    let interaction = packed.e_tot - isolated.e_tot;
    println!("{a} bohr cell: image interaction = {interaction:.6} Eh");
    assert!(
        interaction.abs() > if a < 10.0 { 1.0e-3 } else { 1.0e-4 },
        "images contribute only {interaction:.3e} Eh; this is not testing them"
    );

    let analytic = periodic_tasi_gradient(&mol, &params, &options, 1.0e-10)?;
    let numerical = finite_difference_gradient(&mol, &params, &options, 1.0e-5)?;
    let worst = analytic
        .gradient
        .iter()
        .zip(&numerical)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    println!("{a} bohr cell: worst |analytic - finite difference| = {worst:.3e}");
    assert!(
        worst < 1.0e-6,
        "periodic gradient disagrees with finite differences by {worst:.3e}"
    );
    Ok(())
}

/// A distorted one-dimensional chain, with smearing on.
///
/// The evenly spaced chain has zero forces by symmetry, which would make a
/// finite-difference comparison pass on a gradient that was identically zero.
/// Displacing one atom removes that escape route.
#[test]
fn distorted_chain_gradient_matches_finite_differences() -> Result<()> {
    let params = TasiEhtParams::from_default_json_file()?;
    let (chain, lattice) = hydrogen_chain(5.0);
    let mol = displace(&chain, 1, 0, 0.6);
    let options = PeriodicTasiOptions {
        lattice,
        overlap_cutoff: 20.0,
        repulsion_cutoff: 20.0,
        temperature_k: 1000.0,
        ..PeriodicTasiOptions::default()
    };

    let analytic = periodic_tasi_gradient(&mol, &params, &options, 1.0e-10)?;
    let numerical = finite_difference_gradient(&mol, &params, &options, 1.0e-5)?;
    let worst = analytic
        .gradient
        .iter()
        .zip(&numerical)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    println!(
        "distorted chain: g_x = {:.8} / {:.8}, worst error = {worst:.3e}",
        analytic.gradient[0], analytic.gradient[3]
    );
    assert!(
        analytic.gradient[0].abs() > 1.0e-4,
        "the distorted chain should carry a real force, got {:.3e}",
        analytic.gradient[0]
    );
    assert!(
        worst < 1.0e-6,
        "chain gradient disagrees with finite differences by {worst:.3e}"
    );
    Ok(())
}

/// The forces in a periodic cell must sum to zero.
///
/// Translating the whole cell content changes nothing, so the net force is a
/// symmetry statement, not a numerical accident. It catches an image term that
/// is attributed to the wrong centre even when its magnitude is right.
#[test]
fn periodic_forces_sum_to_zero() -> Result<()> {
    let params = TasiEhtParams::from_default_json_file()?;
    let options = PeriodicTasiOptions {
        lattice: [[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]],
        overlap_cutoff: 20.0,
        repulsion_cutoff: 20.0,
        temperature_k: 0.0,
        ..PeriodicTasiOptions::default()
    };
    let result = periodic_tasi_gradient(&methanol(), &params, &options, 1.0e-10)?;

    for axis in 0..3 {
        let total: f64 = result.gradient.iter().skip(axis).step_by(3).sum();
        println!("sum of forces, axis {axis}: {total:.3e}");
        assert!(
            total.abs() < 1.0e-9,
            "net force along axis {axis} is {total:.3e}, not zero"
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// k-point sampling
// ---------------------------------------------------------------------------

/// A chain of `cells` repeat units, each holding two hydrogens.
///
/// `offset` displaces the second atom of every unit, breaking the symmetry
/// that would otherwise make all forces vanish.
fn hydrogen_chain_supercell(spacing: f64, cells: usize, offset: f64) -> (Molecule, [[f64; 3]; 3]) {
    let bohr_to_angstrom = 0.529_177_210_9;
    use std::fmt::Write as _;
    let mut xyz = crate::utils::xyzparser::xyz_header(2 * cells, "H chain");
    for cell in 0..cells {
        let base = cell as f64 * spacing;
        for x in [base, base + 0.5 * spacing + offset] {
            writeln!(xyz, "H  {:.10}  0.000000  0.000000", x * bohr_to_angstrom).unwrap();
        }
    }
    let mol = Molecule::new(&xyz).charge(0).multi(1).basis("sto-3g");
    let lattice = [
        [spacing * cells as f64, 0.0, 0.0],
        [0.0, 40.0, 0.0],
        [0.0, 0.0, 40.0],
    ];
    (mol, lattice)
}

fn chain_options(lattice: [[f64; 3]; 3], kmesh: [usize; 3]) -> PeriodicTasiOptions {
    PeriodicTasiOptions {
        lattice,
        overlap_cutoff: 25.0,
        repulsion_cutoff: 25.0,
        temperature_k: 1000.0,
        kmesh,
        // Incommensurate with the 5 bohr repeat, so no degenerate shell of
        // images sits on the cutoff.
        dispersion_cutoff: 47.0,
        ..PeriodicTasiOptions::default()
    }
}

/// Sampling `N` k-points of a cell equals the Gamma point of an `N`-fold supercell.
///
/// This is the test that decides whether the `k`-point machinery is right, and
/// it is not a consistency check against my own approximations: the two sides
/// are different calculations. The left is a complex Bloch sum over a small
/// cell with phases; the right is a real Gamma-point calculation over a cell
/// with `N` times as many atoms and no phases at all. They must agree exactly,
/// because the Gamma point of an `N`-fold supercell unfolds to precisely the
/// `N`-point Gamma-centred mesh of the primitive cell.
///
/// It also checks the complex eigensolver against the real one, since the
/// supercell side never leaves the real path.
#[test]
fn a_k_point_mesh_equals_the_matching_supercell_at_gamma() -> Result<()> {
    let params = TasiEhtParams::from_default_json_file()?;
    let spacing = 5.0;
    let offset = 0.6;

    let (primitive, primitive_lattice) = hydrogen_chain_supercell(spacing, 1, offset);
    for cells in [2usize, 3, 4] {
        let (supercell, supercell_lattice) = hydrogen_chain_supercell(spacing, cells, offset);

        let sampled = periodic_tasi_energy(
            &primitive,
            &params,
            &chain_options(primitive_lattice, [cells, 1, 1]),
            1.0e-10,
        )?;
        let folded = periodic_tasi_energy(
            &supercell,
            &params,
            &chain_options(supercell_lattice, [1, 1, 1]),
            1.0e-10,
        )?;

        // Per repeat unit, so the two are directly comparable.
        let per_unit = folded.e_tot / cells as f64;
        let difference = (sampled.e_tot - per_unit).abs();
        println!(
            "{cells} cells: {} k-points give {:.12}, supercell gives {:.12} per unit, d = {difference:.3e}",
            sampled.mesh.points.len(),
            sampled.e_tot,
            per_unit
        );
        assert!(
            difference < 1.0e-9,
            "{cells}-point mesh disagrees with the {cells}-fold supercell by {difference:.3e}"
        );
    }
    Ok(())
}

/// Folding `-k` onto `k` must change nothing at all.
#[test]
fn time_reversal_folding_changes_no_energy() -> Result<()> {
    let params = TasiEhtParams::from_default_json_file()?;
    let (mol, lattice) = hydrogen_chain_supercell(5.0, 1, 0.6);

    for divisions in [3usize, 4, 5] {
        let mut folded = chain_options(lattice, [divisions, 1, 1]);
        folded.time_reversal = true;
        let mut unfolded = folded;
        unfolded.time_reversal = false;

        let with = periodic_tasi_energy(&mol, &params, &folded, 1.0e-10)?;
        let without = periodic_tasi_energy(&mol, &params, &unfolded, 1.0e-10)?;
        let difference = (with.e_tot - without.e_tot).abs();
        println!(
            "{divisions} divisions: {} folded vs {} unfolded points, d = {difference:.3e}",
            with.mesh.points.len(),
            without.mesh.points.len()
        );
        assert!(
            with.mesh.points.len() < without.mesh.points.len(),
            "folding {divisions} divisions saved nothing"
        );
        assert!(
            difference < 1.0e-12,
            "time-reversal folding changed the energy by {difference:.3e}"
        );
    }
    Ok(())
}

/// The gradient must follow the energy at a general `k` point too.
///
/// The Gamma-only gradient never exercises the real-space back-transform,
/// because every phase there is one and `D(R)` is the same matrix for every
/// image. With a mesh it is not, so this is the first test where the
/// back-transform can be wrong.
#[test]
fn k_point_gradient_matches_finite_differences() -> Result<()> {
    let params = TasiEhtParams::from_default_json_file()?;
    let (mol, lattice) = hydrogen_chain_supercell(5.0, 1, 0.6);
    let options = chain_options(lattice, [4, 1, 1]);

    // The mesh must actually change the energy, or this repeats the Gamma test.
    let gamma = periodic_tasi_energy(&mol, &params, &chain_options(lattice, [1, 1, 1]), 1.0e-10)?;
    let sampled = periodic_tasi_energy(&mol, &params, &options, 1.0e-10)?;
    let dispersion_of_bands = (sampled.e_tot - gamma.e_tot).abs();
    println!("4 k-points move the energy by {dispersion_of_bands:.6} Eh vs Gamma");
    assert!(
        dispersion_of_bands > 1.0e-3,
        "the mesh barely changes the energy ({dispersion_of_bands:.3e}); this is not testing it"
    );

    let analytic = periodic_tasi_gradient(&mol, &params, &options, 1.0e-10)?;
    let numerical = finite_difference_gradient(&mol, &params, &options, 1.0e-5)?;
    let worst = analytic
        .gradient
        .iter()
        .zip(&numerical)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    println!(
        "4 k-points: g = {:?}, worst error = {worst:.3e}",
        analytic.gradient
    );
    assert!(
        analytic.gradient[0].abs() > 1.0e-4,
        "expected a real force, got {:.3e}",
        analytic.gradient[0]
    );
    assert!(
        worst < 1.0e-6,
        "k-point gradient disagrees with finite differences by {worst:.3e}"
    );
    Ok(())
}

/// A denser mesh must converge, not wander.
#[test]
fn the_mesh_converges_with_more_k_points() -> Result<()> {
    let params = TasiEhtParams::from_default_json_file()?;
    let (mol, lattice) = hydrogen_chain_supercell(5.0, 1, 0.6);

    let mut previous: Option<f64> = None;
    for divisions in [1usize, 2, 4, 8, 16] {
        let result =
            periodic_tasi_energy(&mol, &params, &chain_options(lattice, [divisions, 1, 1]), 1.0e-10)?;
        let change = previous.map(|p: f64| (result.e_tot - p).abs());
        println!(
            "{divisions:3} divisions ({:2} points): E = {:.12}  dE = {}",
            result.mesh.points.len(),
            result.e_tot,
            change.map_or("-".to_string(), |d| format!("{d:.3e}"))
        );
        previous = Some(result.e_tot);
    }
    let dense = periodic_tasi_energy(&mol, &params, &chain_options(lattice, [16, 1, 1]), 1.0e-10)?;
    let denser = periodic_tasi_energy(&mol, &params, &chain_options(lattice, [24, 1, 1]), 1.0e-10)?;
    let difference = (dense.e_tot - denser.e_tot).abs();
    println!("16 vs 24 divisions: {difference:.3e}");
    assert!(
        difference < 1.0e-5,
        "the mesh is not converged at 16 divisions: {difference:.3e}"
    );
    Ok(())
}


// ---------------------------------------------------------------------------
// Stress
// ---------------------------------------------------------------------------

/// Strain a whole calculation: the cell and every atom in it.
fn strained(
    mol: &Molecule,
    options: &PeriodicTasiOptions,
    strain: &[[f64; 3]; 3],
) -> (Molecule, PeriodicTasiOptions) {
    use super::stress::{strain_lattice, strain_position};
    let mut moved = mol.clone();
    for index in 0..moved.atom.len() {
        let position = strain_position(moved.atom[index].coord, strain);
        moved.atom[index].coord = position;
        moved.xyz[index] = position;
    }
    let mut strained_options = *options;
    strained_options.lattice = strain_lattice(&options.lattice, strain);
    (moved, strained_options)
}

/// `dE/d(strain)` against finite differences of strained energies.
///
/// Every component is checked independently, including the shears, because a
/// virial that is right on the diagonal and wrong off it would still pass a
/// hydrostatic test -- and shear is exactly what a cell relaxation needs to
/// get a non-orthogonal cell right.
fn check_virial(
    mol: &Molecule,
    params: &TasiEhtParams,
    options: &PeriodicTasiOptions,
    label: &str,
) -> Result<()> {
    let analytic = periodic_tasi_gradient(mol, params, options, 1.0e-10)?;
    println!(
        "{label}: e_disp = {:.6e}  e_band = {:.6}  populations = {:?}",
        analytic.energy.e_disp,
        analytic.energy.e_band,
        analytic.energy.populations
    );
    let step = 1.0e-5;
    let mut worst = 0.0_f64;
    let mut largest = 0.0_f64;
    for row in 0..3 {
        for column in 0..3 {
            let mut up = [[0.0; 3]; 3];
            up[row][column] += step;
            let mut down = [[0.0; 3]; 3];
            down[row][column] -= step;
            let (mol_up, options_up) = strained(mol, options, &up);
            let (mol_down, options_down) = strained(mol, options, &down);
            let e_up = periodic_tasi_energy(&mol_up, params, &options_up, 1.0e-10)?.e_tot;
            let e_down = periodic_tasi_energy(&mol_down, params, &options_down, 1.0e-10)?.e_tot;
            let numerical = (e_up - e_down) / (2.0 * step);
            worst = worst.max((analytic.virial[row][column] - numerical).abs());
            largest = largest.max(analytic.virial[row][column].abs());
        }
    }
    println!(
        "{label}: largest |virial| = {largest:.6}, worst |analytic - finite difference| = {worst:.3e}"
    );
    assert!(
        largest > 1.0e-3,
        "{label}: the virial is essentially zero ({largest:.3e}); this is not testing it"
    );
    assert!(
        worst < 1.0e-6,
        "{label}: virial disagrees with finite differences by {worst:.3e}"
    );
    Ok(())
}

#[test]
fn virial_matches_finite_differences_at_gamma() -> Result<()> {
    let params = TasiEhtParams::from_default_json_file()?;
    let options = PeriodicTasiOptions {
        lattice: [[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]],
        overlap_cutoff: 20.0,
        repulsion_cutoff: 20.0,
        temperature_k: 0.0,
        // Not an integer multiple of any lattice spacing: see the note in
        // `super::dispersion` about degenerate image shells landing on the
        // cutoff and crossing it together under strain.
        dispersion_cutoff: 47.0,
        ..PeriodicTasiOptions::default()
    };
    check_virial(&methanol(), &params, &options, "12 bohr cubic cell")
}

/// A triclinic cell, so the off-diagonal virial components are non-zero.
#[test]
fn virial_matches_finite_differences_for_a_triclinic_cell() -> Result<()> {
    let params = TasiEhtParams::from_default_json_file()?;
    let options = PeriodicTasiOptions {
        lattice: [[11.0, 0.0, 0.0], [2.5, 12.0, 0.0], [1.5, -1.8, 13.0]],
        overlap_cutoff: 20.0,
        repulsion_cutoff: 20.0,
        temperature_k: 0.0,
        dispersion_cutoff: 47.0,
        ..PeriodicTasiOptions::default()
    };
    check_virial(&methanol(), &params, &options, "triclinic cell")
}

/// With a `k`-point mesh the strain derivative must still follow the energy.
#[test]
fn virial_matches_finite_differences_with_a_k_point_mesh() -> Result<()> {
    let params = TasiEhtParams::from_default_json_file()?;
    let (mol, lattice) = hydrogen_chain_supercell(5.0, 1, 0.6);
    let options = PeriodicTasiOptions {
        lattice,
        overlap_cutoff: 25.0,
        repulsion_cutoff: 25.0,
        temperature_k: 1000.0,
        kmesh: [4, 1, 1],
        dispersion_cutoff: 47.0,
        ..PeriodicTasiOptions::default()
    };
    check_virial(&mol, &params, &options, "H chain, 4 k-points")
}

/// The lattice gradient must reproduce the virial it was derived from.
#[test]
fn the_lattice_gradient_matches_finite_differences() -> Result<()> {
    use super::stress::lattice_gradient;

    let params = TasiEhtParams::from_default_json_file()?;
    let lattice = [[11.0, 0.0, 0.0], [2.5, 12.0, 0.0], [1.5, -1.8, 13.0]];
    let options = PeriodicTasiOptions {
        lattice,
        overlap_cutoff: 20.0,
        repulsion_cutoff: 20.0,
        temperature_k: 0.0,
        ..PeriodicTasiOptions::default()
    };
    let mol = methanol();
    let analytic = periodic_tasi_gradient(&mol, &params, &options, 1.0e-10)?;
    let positions: Vec<[f64; 3]> = mol.atom.iter().map(|atom| atom.coord).collect();
    let derived = lattice_gradient(&analytic.virial, &lattice, &analytic.gradient, &positions)
        .expect("cell is not singular");

    // Move one lattice vector component, holding the atoms fixed in Cartesian
    // space, which is what dE/da_i means.
    let step = 1.0e-5;
    let mut worst = 0.0_f64;
    for vector in 0..3 {
        for axis in 0..3 {
            let mut up = options;
            up.lattice[vector][axis] += step;
            let mut down = options;
            down.lattice[vector][axis] -= step;
            let numerical = (periodic_tasi_energy(&mol, &params, &up, 1.0e-10)?.e_tot
                - periodic_tasi_energy(&mol, &params, &down, 1.0e-10)?.e_tot)
                / (2.0 * step);
            worst = worst.max((derived[vector][axis] - numerical).abs());
        }
    }
    println!("lattice gradient: worst |analytic - finite difference| = {worst:.3e}");
    assert!(
        worst < 1.0e-6,
        "lattice gradient disagrees with finite differences by {worst:.3e}"
    );
    Ok(())
}



/// The tail correction must make the dispersion energy cutoff-insensitive.
///
/// Without it the truncated `R^-6` sum is still 1-2 percent short at 60 bohr
/// and creeping; with it, cutoffs from 30 to 90 bohr must agree. That is the
/// whole point of adding it, and it is cheaper to verify than to trust.
#[test]
fn the_dispersion_tail_correction_removes_the_cutoff_dependence() -> Result<()> {
    use super::dispersion::periodic_dispersion;

    let params = TasiEhtParams::from_default_json_file()?;
    let base = PeriodicTasiOptions {
        lattice: [[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]],
        overlap_cutoff: 20.0,
        repulsion_cutoff: 20.0,
        temperature_k: 0.0,
        ..PeriodicTasiOptions::default()
    };
    let mol = methanol();
    let populations = periodic_tasi_energy(&mol, &params, &base, 1.0e-10)?.populations;

    let mut energies = Vec::new();
    for cutoff in [30.0_f64, 45.0, 60.0, 90.0] {
        let mut options = base;
        options.dispersion_cutoff = cutoff;
        let energy = periodic_dispersion(&mol, &params, &options, &populations)?
            .expect("dispersion is enabled in the default parameters")
            .energy;
        println!("  cutoff {cutoff:5.1} bohr: E_disp = {energy:.8e}");
        energies.push(energy);
    }
    let worst = energies
        .iter()
        .map(|value| (value - energies[energies.len() - 1]).abs())
        .fold(0.0_f64, f64::max);
    let magnitude = energies[energies.len() - 1].abs();
    println!("  spread = {worst:.3e} on |E_disp| = {magnitude:.3e}");
    assert!(
        worst < 0.02 * magnitude,
        "dispersion still depends on the cutoff: spread {worst:.3e} on {magnitude:.3e}"
    );
    Ok(())
}


// ---------------------------------------------------------------------------
// Variable-cell relaxation
//
// These test the *mechanics* of the relaxation -- that the frozen degrees of
// freedom stay frozen, that the objective never rises, and that a collapsing
// structure is refused rather than chased. They deliberately do not assert
// that a physical crystal structure comes out, because with the current
// unrefitted parameters the TASI surface has no bound minimum: its forces at
// the experimental methanol geometry are about 3 Eh/bohr, and its H2 curve
// falls monotonically to zero separation. That is a parameter problem, and an
// optimizer test that pretended otherwise would be testing the parameters.
// ---------------------------------------------------------------------------

use super::optimizer::{optimize_cell, CellOptimizationOptions, RelaxationMode};

fn compressed_crystal() -> (Molecule, PeriodicTasiOptions) {
    let options = PeriodicTasiOptions {
        lattice: [[11.0, 0.0, 0.0], [0.0, 10.5, 0.0], [0.0, 0.0, 12.0]],
        overlap_cutoff: 20.0,
        repulsion_cutoff: 20.0,
        temperature_k: 0.0,
        dispersion_cutoff: 47.0,
        ..PeriodicTasiOptions::default()
    };
    (methanol(), options)
}

fn quiet(mode: RelaxationMode) -> CellOptimizationOptions {
    CellOptimizationOptions {
        mode,
        max_cycles: 8,
        verbosity: 0,
        ..CellOptimizationOptions::default()
    }
}

/// Freezing the cell must leave it exactly where it started.
///
/// Not a tautology: the atomic variables are *fractional*, so a cell that
/// drifted would move every atom in Cartesian space while the fractional
/// coordinates looked untouched.
#[test]
fn atoms_only_relaxation_leaves_the_cell_alone() -> Result<()> {
    let params = TasiEhtParams::from_default_json_file()?;
    let (mol, options) = compressed_crystal();
    let relaxed = optimize_cell(
        &mol,
        &params,
        &options,
        &quiet(RelaxationMode::AtomsOnly),
        1.0e-10,
    )?;
    for vector in 0..3 {
        for axis in 0..3 {
            assert_eq!(
                relaxed.lattice[vector][axis], options.lattice[vector][axis],
                "the cell moved during an atoms-only relaxation"
            );
        }
    }
    Ok(())
}

/// Freezing the atoms must leave their fractional coordinates alone.
#[test]
fn cell_only_relaxation_leaves_the_fractional_coordinates_alone() -> Result<()> {
    use super::stress::fractional_from_cartesian;

    let params = TasiEhtParams::from_default_json_file()?;
    let (mol, options) = compressed_crystal();
    let before: Vec<[f64; 3]> = mol
        .atom
        .iter()
        .map(|atom| fractional_from_cartesian(atom.coord, &options.lattice).unwrap())
        .collect();

    let relaxed = optimize_cell(
        &mol,
        &params,
        &options,
        &quiet(RelaxationMode::CellOnly),
        1.0e-10,
    )?;
    for (atom, original) in relaxed.molecule.atom.iter().zip(&before) {
        let now = fractional_from_cartesian(atom.coord, &relaxed.lattice).unwrap();
        for axis in 0..3 {
            assert!(
                (now[axis] - original[axis]).abs() < 1.0e-12,
                "fractional coordinates moved during a cell-only relaxation"
            );
        }
    }
    Ok(())
}

/// The relaxation must never accept a step that raises the objective.
///
/// The line search backtracks until the enthalpy falls, so the reported final
/// value can never exceed the starting one. This is the one guarantee a
/// quasi-Newton relaxation owes its caller regardless of what the surface
/// looks like.
#[test]
fn relaxation_never_raises_the_objective() -> Result<()> {
    let params = TasiEhtParams::from_default_json_file()?;
    let (mol, options) = compressed_crystal();
    let start = periodic_tasi_energy(&mol, &params, &options, 1.0e-10)?.e_tot;

    for mode in [
        RelaxationMode::AtomsOnly,
        RelaxationMode::CellOnly,
        RelaxationMode::AtomsAndCell,
    ] {
        let relaxed = optimize_cell(&mol, &params, &options, &quiet(mode), 1.0e-10)?;
        println!(
            "{mode:?}: {start:.8} -> {:.8} in {} cycles",
            relaxed.energy, relaxed.cycles
        );
        assert!(
            relaxed.energy <= start + 1.0e-12,
            "{mode:?} raised the energy: {start} -> {}",
            relaxed.energy
        );
        assert!(
            relaxed.energy.is_finite(),
            "{mode:?} produced a non-finite energy"
        );
    }
    Ok(())
}

/// A step that would collapse two nuclei must be refused, not taken.
///
/// Below the floor the minimal basis is linearly dependent, the overlap metric
/// is numerically singular, and the Loewdin transform amplifies the near-null
/// direction enough to return an arbitrarily negative "energy". A line search
/// reading only that number would chase it to nonsense, which is exactly what
/// happened before the guard existed.
#[test]
fn a_collapsing_step_is_refused() -> Result<()> {
    let params = TasiEhtParams::from_default_json_file()?;
    let (mol, options) = compressed_crystal();

    // Start from a structure already at the edge: two hydrogens close together.
    let mut crowded = mol.clone();
    crowded.atom[4].coord = crowded.atom[5].coord;
    crowded.atom[4].coord[2] += 0.2;
    crowded.xyz[4] = crowded.atom[4].coord;

    let outcome = optimize_cell(
        &crowded,
        &params,
        &options,
        &quiet(RelaxationMode::AtomsAndCell),
        1.0e-10,
    );
    match outcome {
        Err(message) => {
            let text = message.to_string();
            println!("refused, as it should be: {text}");
            assert!(text.contains("linearly dependent"), "unexpected error: {text}");
        }
        Ok(relaxed) => {
            // If the very first point was acceptable the relaxation may run,
            // but it must never return a collapsed structure.
            for left in 0..relaxed.molecule.atom.len() {
                for right in (left + 1)..relaxed.molecule.atom.len() {
                    let separation = (0..3)
                        .map(|axis| {
                            (relaxed.molecule.atom[left].coord[axis]
                                - relaxed.molecule.atom[right].coord[axis])
                                .powi(2)
                        })
                        .sum::<f64>()
                        .sqrt();
                    assert!(
                        separation > 0.7,
                        "atoms {left} and {right} ended {separation:.3} bohr apart"
                    );
                }
            }
            assert!(relaxed.energy.is_finite());
        }
    }
    Ok(())
}
