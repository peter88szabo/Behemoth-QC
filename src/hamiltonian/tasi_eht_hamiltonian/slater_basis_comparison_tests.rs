//! Cross-checks between the Slater and Gaussian integral engines.


use anyhow::Result;

use crate::molecule::Molecule;

use super::slater_basis::{build_slater_basis, slater_overlap_from_basis};
use super::test_support::set_coords_bohr;
use super::*;

fn formaldehyde() -> Molecule {
    let xyz = "4
formaldehyde
C  0.000000  0.000000 -0.529000
O  0.000000  0.000000  0.674000
H  0.000000  0.938000 -1.113000
H  0.000000 -0.938000 -1.113000
";
    Molecule::new(xyz).charge(0).multi(1).basis("sto-3g")
}

/// The unit-exponent STO-3G table, checked against exact Slater integrals.
///
/// This deliberately does not compare one table against another. It builds
/// the contracted Gaussian for a shell at a given Slater exponent and
/// compares its overlap with the **exact** Slater overlap from
/// [`crate::integrals::slater_ao`]. A correct STO-3G fit reproduces that to
/// a few times `1e-3`; a row scaled by the wrong factor does not come
/// close, which is the failure mode this replaces.
#[test]
fn unit_exponent_expansion_reproduces_exact_slater_overlaps() -> Result<()> {
    use crate::integrals::slater_ao::convention::AxisConvention;
    use crate::integrals::slater_ao::overlap::overlap_two_centre;
    use crate::integrals::slater_ao::primitive::SlaterPrimitive;
    use crate::integrals::overlap::overlap_ao_pair;
    use super::sto3g_reference::contracted_gaussian;

    let origin = [0.0_f64; 3];
    let mut worst = 0.0_f64;
    let mut worst_label = String::new();
    // (n, l, Cartesian powers) for every shell the Gaussian path supports.
    let shells: [(u8, u8, [isize; 3]); 5] = [
        (1, 0, [0, 0, 0]),
        (2, 0, [0, 0, 0]),
        (2, 1, [0, 0, 1]),
        (3, 0, [0, 0, 0]),
        (3, 1, [0, 0, 1]),
    ];
    for (n, l, lquant) in shells {
        for zeta in [0.9_f64, 1.4, 2.3, 5.4] {
            let (exps, coeffs) = contracted_gaussian(n, l, zeta)?;
            for separation in [0.0_f64, 1.3, 2.6] {
                let other = [0.0, 0.0, separation];
                let gaussian = overlap_ao_pair(
                    &lquant, &lquant, &exps, &exps, &coeffs, &coeffs, &origin, &other,
                );
                let primitive =
                    SlaterPrimitive::new(i32::from(n), i32::from(l), 0, zeta).unwrap();
                let slater = overlap_two_centre(
                    &primitive,
                    &primitive,
                    separation,
                    AxisConvention::CommonFrame,
                );
                let difference = (gaussian - slater).abs();
                if difference > worst {
                    worst = difference;
                    worst_label =
                        format!("n={n} l={l} zeta={zeta} R={separation}");
                }
            }
        }
    }
    println!("worst |S_STO3G - S_Slater| = {worst:.3e}  at {worst_label}");
    assert!(
        worst < 8.0e-3,
        "the STO-3G expansion should track the exact Slater overlap to ~5e-3; \
         worst deviation {worst:.3e} at {worst_label} indicates a mis-scaled table row"
    );
    Ok(())
}

/// The Slater overlap gradient against central finite differences of the
/// Slater overlap itself.
///
/// This is the matrix `tasi_eht_energy_gradient` will consume, so it is
/// checked on a real molecule with mixed shells before being wired in.
#[test]
fn slater_overlap_gradient_matches_finite_differences() -> Result<()> {
    use super::slater_basis::slater_overlap_and_gradient;

    let mut mol = formaldehyde();
    mol.flatten_atom_orbital_info_for_hamiltonian();
    let params = TasiEhtParams::from_default_json_file()?;
    let basis = build_slater_basis(&mol, &params)?;
    let (_overlap, gradient) = slater_overlap_and_gradient(&basis);

    let step = 1.0e-5;
    let mut worst = 0.0_f64;
    for moving_atom in 0..mol.atom.len() {
        for axis in 0..3 {
            // Displace one atom and rebuild the basis at the new geometry.
            let mut shifted_up = mol.clone();
            shifted_up.atom[moving_atom].coord[axis] += step;
            let mut shifted_down = mol.clone();
            shifted_down.atom[moving_atom].coord[axis] -= step;
            let up = slater_overlap_from_basis(&build_slater_basis(&shifted_up, &params)?);
            let down = slater_overlap_from_basis(&build_slater_basis(&shifted_down, &params)?);

            for mu in 0..basis.len() {
                for nu in 0..basis.len() {
                    let numerical = (up[(mu, nu)] - down[(mu, nu)]) / (2.0 * step);
                    // d S_mu nu / d R_atom: the stored gradient is with
                    // respect to nu's centre, so only orbitals on the moving
                    // atom contribute, with opposite signs.
                    let mut analytic = 0.0;
                    if basis[nu].atom_index == moving_atom {
                        analytic += gradient[mu][nu][axis];
                    }
                    if basis[mu].atom_index == moving_atom {
                        analytic -= gradient[mu][nu][axis];
                    }
                    worst = worst.max((analytic - numerical).abs());
                }
            }
        }
    }
    println!("worst |dS analytic - dS finite difference| = {worst:.3e}");
    assert!(
        worst < 1.0e-7,
        "Slater overlap gradient disagrees with finite differences by {worst:.3e}"
    );
    Ok(())
}

/// With gTASI rescaling fixed, the Gaussian and Slater paths describe the
/// same basis for CHON, so the remaining difference is exactly the quality
/// of the STO-3G fit.
#[test]
fn gaussian_and_slater_overlaps_agree_for_chon() -> Result<()> {
    let mut mol = formaldehyde();
    mol.flatten_atom_orbital_info_for_hamiltonian();
    let mut params = TasiEhtParams::from_default_json_file()?;
    params.basis_kind = TasiBasisKind::Gaussian;
    let gaussian = build_scaled_overlap_matrix(&mut mol, &params)?;
    params.basis_kind = TasiBasisKind::Slater;
    let slater_basis = build_slater_basis(&mol, &params)?;
    let slater = slater_overlap_from_basis(&slater_basis);
    assert_eq!(
        gaussian.nrows(),
        slater.nrows(),
        "CHON shell lists must coincide"
    );

    let mut worst = 0.0_f64;
    let mut worst_at = (0usize, 0usize);
    for i in 0..gaussian.nrows() {
        for j in 0..gaussian.ncols() {
            let difference = (gaussian[(i, j)] - slater[(i, j)]).abs();
            if difference > worst {
                worst = difference;
                worst_at = (i, j);
            }
        }
    }
    println!(
        "max |S_slater - S_gaussian| = {worst:.6e} at {worst_at:?}  \
         (gaussian {:.8}, slater {:.8})",
        gaussian[worst_at], slater[worst_at]
    );
    // An STO-3G fit reproduces a Slater overlap to a few times 1e-3; if the
    // exponents were still double-scaled this would be ~0.4.
    assert!(
        worst < 2.0e-2,
        "STO-3G fit error should be small once the rescaling is correct, got {worst:.3e}"
    );
    Ok(())
}

#[test]
#[ignore]
fn profile_block_internals() {
    use std::time::Instant;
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

/// Sulfur and chlorine carry a `3d` shell that STO-3G does not.
///
/// This is the case that forced `ao_data_flat` out of the TASI driver. The
/// Gaussian AO layout comes from the loaded basis set and stops at `3p`; the
/// Slater layout comes from the parameter file and includes `3d`. While the
/// driver read the atom map off `ao_data_flat`, every AO index past the first
/// sulfur `3d` function referred to the wrong atom — silently, because the
/// matrices still had consistent shapes.
///
/// The gradient is the sharp end of the check: the atom map decides which
/// centre each overlap derivative is attributed to, so a shifted map shows up
/// as a gradient that no longer differentiates its own energy.
#[test]
fn slater_engine_carries_the_3d_shells_stond_g_lacks() -> Result<()> {
    let xyz = "3
SCl2
S   0.000000  0.000000  0.000000
Cl  0.000000  1.639000  1.180000
Cl  0.000000 -1.639000  1.180000
";
    let mut mol = Molecule::new(xyz).charge(0).multi(1).basis("sto-3g");
    let params = TasiEhtParams::from_default_json_file()?;

    // The two layouts must differ, or the test proves nothing.
    mol.flatten_atom_orbital_info_for_hamiltonian();
    let gaussian_aos = mol.ao_data_flat.len();
    let basis = build_slater_basis(&mol, &params)?;
    println!("SCl2: {gaussian_aos} Gaussian AOs vs {} Slater AOs", basis.len());
    assert_eq!(gaussian_aos, 27, "STO-3G: 9 AOs each for S and Cl (1s..3p)");
    assert_eq!(basis.len(), 42, "Slater: 14 AOs each (1s..3d)");

    // Every atom must own exactly its 14 functions, in order.
    for (atom, expected) in [(0usize, 14usize), (1, 14), (2, 14)] {
        let owned = basis.iter().filter(|ao| ao.atom_index == atom).count();
        assert_eq!(owned, expected, "atom {atom} owns {owned} Slater AOs");
    }

    let (result, grad) = mol.tasi_eht_energy_gradient(&params, 1.0e-10)?;
    assert!(
        result.e_tot.is_finite(),
        "SCl2 TASI energy is not finite: {}",
        result.e_tot
    );

    let x0 = mol
        .xyz
        .iter()
        .flat_map(|c| c.iter().copied())
        .collect::<Vec<_>>();
    let h = 1.0e-4;
    let mut worst = 0.0_f64;
    for i in 0..x0.len() {
        let mut xp = x0.clone();
        xp[i] += h;
        set_coords_bohr(&mut mol, &xp);
        let e_plus = mol.tasi_eht_energy(&params, 1.0e-10)?.e_tot;

        let mut xm = x0.clone();
        xm[i] -= h;
        set_coords_bohr(&mut mol, &xm);
        let e_minus = mol.tasi_eht_energy(&params, 1.0e-10)?.e_tot;

        worst = worst.max((grad[i] - (e_plus - e_minus) / (2.0 * h)).abs());
    }
    set_coords_bohr(&mut mol, &x0);
    println!("SCl2 worst |analytic - finite difference| = {worst:.3e}");
    assert!(
        worst < 1.0e-5,
        "SCl2 Slater gradient disagrees with finite differences by {worst:.3e}"
    );
    Ok(())
}
