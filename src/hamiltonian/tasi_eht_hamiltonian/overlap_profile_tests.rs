//! Timing probes for the overlap build on each engine.


use anyhow::Result;

use crate::molecule::Molecule;

use super::slater_basis::{build_slater_basis, slater_overlap_from_basis};
use super::*;
use std::time::Instant;

fn big_molecule() -> Molecule {
    let path = format!(
        "{}/validation/GMTKN55/ISOL24/i4p/struc.xyz",
        env!("CARGO_MANIFEST_DIR")
    );
    let xyz = std::fs::read_to_string(path).expect("structure file");
    Molecule::new(&xyz).charge(0).multi(1).basis("sto-3g")
}

#[test]
#[ignore]
fn profile_overlap_builds() -> Result<()> {
    use crate::integrals::slater_ao::convention::AxisConvention;
    use crate::integrals::slater_ao::overlap::overlap_two_centre;
    use crate::integrals::slater_ao::primitive::SlaterPrimitive;
    use crate::integrals::slater_ao::rotation::{
        two_centre_block, SlaterShell, TwoCentreOperator,
    };

    let mut mol = big_molecule();
    mol.flatten_atom_orbital_info_for_hamiltonian();
    let mut params = TasiEhtParams::from_default_json_file()?;
    let nao = mol.ao_data_flat.len();
    println!("atoms = {}, AOs = {nao}", mol.atom.len());

    // Gaussian overlap matrix
    params.basis_kind = TasiBasisKind::Gaussian;
    let start = Instant::now();
    for _ in 0..5 {
        let _ = build_scaled_overlap_matrix(&mut mol, &params)?;
    }
    let gaussian = start.elapsed().as_secs_f64() / 5.0;

    // Slater overlap matrix
    params.basis_kind = TasiBasisKind::Slater;
    let basis = build_slater_basis(&mol, &params)?;
    let start = Instant::now();
    for _ in 0..5 {
        let _ = slater_overlap_from_basis(&basis);
    }
    let slater = start.elapsed().as_secs_f64() / 5.0;

    println!("overlap matrix: gaussian {gaussian:.4} s   slater {slater:.4} s   \
              ratio {:.2}x", slater / gaussian);

    // Per-call cost of one shell-pair block, by angular momentum.
    let a_pos = [0.0, 0.0, 0.0];
    let b_pos = [0.7, -0.9, 1.4];
    for (la, lb) in [(0, 0), (0, 1), (1, 1)] {
        let a = SlaterShell { n: la + 1, l: la, zeta: 1.7, position: a_pos };
        let b = SlaterShell { n: lb + 1, l: lb, zeta: 1.2, position: b_pos };
        let reps = 20000;
        let start = Instant::now();
        for _ in 0..reps {
            let _ = two_centre_block(&a, &b, TwoCentreOperator::Overlap);
        }
        let per = start.elapsed().as_secs_f64() / reps as f64;
        // And a single primitive overlap, no rotation/block machinery.
        let pa = SlaterPrimitive::new(la + 1, la, 0, 1.7).unwrap();
        let pb = SlaterPrimitive::new(lb + 1, lb, 0, 1.2).unwrap();
        let start = Instant::now();
        for _ in 0..reps {
            let _ = overlap_two_centre(&pa, &pb, 1.8, AxisConvention::CommonFrame);
        }
        let per_prim = start.elapsed().as_secs_f64() / reps as f64;
        println!(
            "  block l=({la},{lb}): {:.2} us/block   single primitive: {:.2} us",
            per * 1e6,
            per_prim * 1e6
        );
    }
    Ok(())
}

#[test]
#[ignore]
fn profile_block_internals() {
    use crate::integrals::slater_ao::harmonics::real_spherical_harmonic;
    use crate::integrals::slater_ao::rotation::{frame_with_third_axis, harmonic_rotation_matrix};
    use crate::integrals::nao_engine::grid::radial_rules::gauss_legendre_unit_interval;
    let reps = 200000;
    let start = Instant::now();
    for _ in 0..reps { let _ = gauss_legendre_unit_interval(3); }
    println!("gauss_legendre_unit_interval(3): {:.3} us/call",
             start.elapsed().as_secs_f64()/reps as f64*1e6);
    let d = [0.7_f64, -0.9, 1.4];
    let start = Instant::now();
    for _ in 0..reps { let _ = frame_with_third_axis(d); }
    println!("frame_with_third_axis:           {:.3} us/call",
             start.elapsed().as_secs_f64()/reps as f64*1e6);
    let q = frame_with_third_axis(d);
    let start = Instant::now();
    for _ in 0..reps { let _ = harmonic_rotation_matrix(1, q); }
    println!("harmonic_rotation_matrix(l=1):   {:.3} us/call",
             start.elapsed().as_secs_f64()/reps as f64*1e6);
    let u = [0.3_f64, -0.5, 0.81];
    let start = Instant::now();
    for _ in 0..reps { let _ = real_spherical_harmonic(1, 0, u); }
    println!("real_spherical_harmonic(l=1):    {:.3} us/call",
             start.elapsed().as_secs_f64()/reps as f64*1e6);
}
