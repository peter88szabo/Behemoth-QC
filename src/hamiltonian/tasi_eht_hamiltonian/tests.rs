//! Energy, gradient and parameter-parsing regression tests for TASI.


use anyhow::Result;

use crate::molecule::Molecule;

use super::test_support::set_coords_bohr;

use super::*;

#[test]
fn open_shell_tasi_gradient_matches_finite_difference_ch3() -> Result<()> {
    let r = 1.08_f64;
    let h2 = 3.0_f64.sqrt() * 0.5 * r;
    let xyz = format!(
        "4
CH3 doublet
C  0.000000  0.000000  0.000000
H  {r:.8}  0.000000  0.000000
H -{half_r:.8}  {h2:.8}  0.000000
H -{half_r:.8} -{h2:.8}  0.000000
",
        half_r = 0.5 * r,
    );
    let mut mol = Molecule::new(&xyz).charge(0).multi(2).basis("sto-3g");
    let params_path = format!(
        "{}/parameters/tasi_eht_parameters.dat",
        env!("CARGO_MANIFEST_DIR")
    );
    let params = TasiEhtParams::from_file(&params_path)?;
    let (_res, grad) = mol.tasi_eht_energy_gradient(&params, 1.0e-10)?;

    let x0 = mol
        .xyz
        .iter()
        .flat_map(|c| c.iter().copied())
        .collect::<Vec<_>>();
    let h = 1.0e-4;
    let mut max_abs = 0.0_f64;
    for i in 0..x0.len() {
        let mut xp = x0.clone();
        xp[i] += h;
        set_coords_bohr(&mut mol, &xp);
        let e_plus = mol.tasi_eht_energy(&params, 1.0e-10)?.e_tot;

        let mut xm = x0.clone();
        xm[i] -= h;
        set_coords_bohr(&mut mol, &xm);
        let e_minus = mol.tasi_eht_energy(&params, 1.0e-10)?.e_tot;

        let fd = (e_plus - e_minus) / (2.0 * h);
        max_abs = max_abs.max((grad[i] - fd).abs());
    }
    set_coords_bohr(&mut mol, &x0);
    assert!(
        max_abs < 1.0e-5,
        "max open-shell TASI gradient finite-difference error = {max_abs:.3e}"
    );
    Ok(())
}

#[test]
fn debug_methane_levels() -> Result<()> {
    let xyz = "5
methane
C   0.000000  0.000000  0.000000
H   0.629118  0.629118  0.629118
H  -0.629118 -0.629118  0.629118
H  -0.629118  0.629118 -0.629118
H   0.629118 -0.629118 -0.629118
";
    let mut mol = Molecule::new(xyz).charge(0).multi(1).basis("sto-3g");
    let path = format!("{}/parameters/tasi_eht_parameters.dat", env!("CARGO_MANIFEST_DIR"));
    let params = TasiEhtParams::from_file(&path)?;
    let res = mol.tasi_eht_energy_closed_shell(&params, 1.0e-10)?;
    println!("  nao = {}  nelec = {}  nocc = {}", res.overlap.nrows(), res.nelec, res.nocc);
    println!("  H diagonal: {:?}", (0..res.hamiltonian.nrows()).map(|i| (res.hamiltonian[(i,i)]*1e4).round()/1e4).collect::<Vec<_>>());
    println!("  S diagonal: {:?}", (0..res.overlap.nrows()).map(|i| (res.overlap[(i,i)]*1e4).round()/1e4).collect::<Vec<_>>());
    let mut smax = 0.0f64; let mut sat = (0,0);
    for i in 0..res.overlap.nrows() { for j in 0..res.overlap.ncols() { if i!=j && res.overlap[(i,j)].abs() > smax { smax = res.overlap[(i,j)].abs(); sat=(i,j); } } }
    println!("  largest off-diagonal S = {smax:.4} at {sat:?}");
    println!("  MO energies: {:?}", res.mo_energies.iter().map(|e| (e*1e4).round()/1e4).collect::<Vec<_>>());
    println!("  E_elec = {:.6}  E_rep = {:.6}", res.e_elec, res.e_rep);
    println!("  S (row 0 = C1s, row 1 = C2s):");
    for i in 0..2 {
        println!("    {:?}", (0..9).map(|j| (res.overlap[(i,j)]*1e4).round()/1e4).collect::<Vec<_>>());
    }
    println!("  H (row 0 = C1s, row 1 = C2s):");
    for i in 0..2 {
        println!("    {:?}", (0..9).map(|j| (res.hamiltonian[(i,j)]*1e4).round()/1e4).collect::<Vec<_>>());
    }
    // EXPERIMENT: orthonormalise the AOs on each atom (same-centre block = I)
    // and re-solve, which is the standard extended-Hueckel convention.
    {
        use ndarray::Array2;
        mol.flatten_atom_orbital_info_for_hamiltonian();
        let basis = crate::hamiltonian::tasi_eht_hamiltonian::slater_basis::build_slater_basis(&mol, &params)?;
        let ao_atom: Vec<usize> = basis.iter().map(|b| b.atom_index).collect();
        let n = basis.len();
        let mut s2 = res.overlap.clone();
        for i in 0..n { for j in 0..n {
            if i != j && ao_atom[i] == ao_atom[j] { s2[(i, j)] = 0.0; }
        }}
        // Rebuild H with the same rule from the modified S.
        let mut h2 = Array2::<f64>::zeros((n, n));
        for i in 0..n { h2[(i, i)] = res.hamiltonian[(i, i)]; }
        for i in 0..n { for j in 0..n {
            if i != j && ao_atom[i] != ao_atom[j] { h2[(i, j)] = res.hamiltonian[(i, j)]; }
        }}
        let linalg = crate::numeric::linalg::LinAlg::new(crate::numeric::linalg::Backend::Auto)?;
        let x = crate::lowdin_gendiag::lowdin_orthogonalizer(&s2, 1.0e-10)?;
        let (e2, _c2) = crate::lowdin_gendiag::diag_in_orthonormal_basis_with_linalg(&linalg, &h2, &x, 1)?;
        let elec: f64 = e2.iter().take(res.nocc).map(|v| 2.0 * v).sum();
        println!("  ORTHONORMAL SAME-ATOM: MO = {:?}", e2.iter().map(|e| (e*1e4).round()/1e4).collect::<Vec<_>>());
        println!("  ORTHONORMAL SAME-ATOM: E_elec = {:.6}  E_tot = {:.6}   (paper -40.408305)",
                 elec, elec + res.e_rep);
    }

    // K_AB actually used for C-H at this geometry.
    let bp = &params.bonds[&("C(sp3)".to_string(), "H".to_string())];
    let r = 2.0665_f64;
    println!("  K_CH(R={r}) = {:.6}   (kappa={} alpha={} beta={})",
             bp.kappa * (-bp.r * r.powf(bp.beta)).exp(), bp.kappa, bp.r, bp.beta);
    Ok(())
}

#[test]
fn debug_same_atom_overlap_experiment() -> Result<()> {
    use ndarray::Array2;
    let xyz = "5
methane
C   0.000000  0.000000  0.000000
H   0.629118  0.629118  0.629118
H  -0.629118 -0.629118  0.629118
H  -0.629118  0.629118 -0.629118
H   0.629118 -0.629118 -0.629118
";
    let mut mol = Molecule::new(xyz).charge(0).multi(1).basis("sto-3g");
    let path = format!("{}/parameters/tasi_eht_parameters.dat", env!("CARGO_MANIFEST_DIR"));
    let params = TasiEhtParams::from_file(&path)?;
    let res = mol.tasi_eht_energy_closed_shell(&params, 1.0e-10)?;

    let basis = crate::hamiltonian::tasi_eht_hamiltonian::slater_basis::build_slater_basis(&mol, &params)?;
    let ao_atom: Vec<usize> = basis.iter().map(|b| b.atom_index).collect();
    let n = basis.len();

    let solve = |s: &Array2<f64>, h: &Array2<f64>| -> Result<(Vec<f64>, f64)> {
        let linalg = crate::numeric::linalg::LinAlg::new(crate::numeric::linalg::Backend::Auto)?;
        let x = crate::lowdin_gendiag::lowdin_orthogonalizer(s, 1.0e-10)?;
        let (e, _c) = crate::lowdin_gendiag::diag_in_orthonormal_basis_with_linalg(&linalg, h, &x, 1)?;
        let elec: f64 = e.iter().take(res.nocc).map(|v| 2.0 * v).sum();
        Ok((e.to_vec(), elec))
    };

    println!("  paper Table 4: methane E_tot = -40.408305, E_rep(ours) = {:.6}", res.e_rep);
    let (_e0, elec0) = solve(&res.overlap, &res.hamiltonian)?;
    println!("  AS IMPLEMENTED         E_elec = {elec0:.6}  E_tot = {:.6}", elec0 + res.e_rep);

    // (a) same-atom overlap block -> identity
    let mut s_a = res.overlap.clone();
    for i in 0..n { for j in 0..n {
        if i != j && ao_atom[i] == ao_atom[j] { s_a[(i, j)] = 0.0; }
    }}
    let (ea, elec_a) = solve(&s_a, &res.hamiltonian)?;
    println!("  (a) same-atom S = I     E_elec = {elec_a:.6}  E_tot = {:.6}", elec_a + res.e_rep);
    println!("      MO: {:?}", ea.iter().map(|e| (e*1e4).round()/1e4).collect::<Vec<_>>());

    // (b) keep same-atom S, but give it the Eq-10 coupling at R = 0
    let mut h_b = res.hamiltonian.clone();
    for i in 0..n { for j in 0..n {
        if i != j && ao_atom[i] == ao_atom[j] {
            let label = crate::hamiltonian::tasi_eht_hamiltonian::atom_type_label(
                &mol.atom[ao_atom[i]].element, &params)?;
            let bp = &params.bonds[&crate::hamiltonian::tasi_eht_hamiltonian::bond_key(&label, &label)];
            let k = bp.kappa;  // R_AB = 0
            h_b[(i, j)] = 0.5 * k * (res.hamiltonian[(i,i)] + res.hamiltonian[(j,j)]) * res.overlap[(i,j)];
        }
    }}
    let (_eb, elec_b) = solve(&res.overlap, &h_b)?;
    println!("  (b) same-atom H via Eq10 E_elec = {elec_b:.6}  E_tot = {:.6}", elec_b + res.e_rep);

    // (c) both: same-atom S = I and no same-atom H
    println!("  (c) sum of 5 lowest -I, doubly occupied = {:.6}",
             2.0 * (-17.804347 - 0.774008 - 3.0 * 0.486153));
    Ok(())
}

#[test]
fn debug_scan_k_scaling() -> Result<()> {
    use ndarray::Array2;
    let xyz = "5
methane
C   0.000000  0.000000  0.000000
H   0.629118  0.629118  0.629118
H  -0.629118 -0.629118  0.629118
H  -0.629118  0.629118 -0.629118
H   0.629118 -0.629118 -0.629118
";
    let mut mol = Molecule::new(xyz).charge(0).multi(1).basis("sto-3g");
    let path = format!("{}/parameters/tasi_eht_parameters.dat", env!("CARGO_MANIFEST_DIR"));
    let params = TasiEhtParams::from_file(&path)?;
    let res = mol.tasi_eht_energy_closed_shell(&params, 1.0e-10)?;
    let n = res.overlap.nrows();
    let linalg = crate::numeric::linalg::LinAlg::new(crate::numeric::linalg::Backend::Auto)?;

    println!("  paper E_tot = -40.408305   (E_rep = {:.6})", res.e_rep);
    for factor in [1.0_f64, 2.0, 5.0, 10.0, 17.0, 20.0, 30.0, 40.0] {
        let mut h = res.hamiltonian.clone();
        for i in 0..n { for j in 0..n { if i != j { h[(i, j)] *= factor; } } }
        let x = crate::lowdin_gendiag::lowdin_orthogonalizer(&res.overlap, 1.0e-10)?;
        let (e, _c) = crate::lowdin_gendiag::diag_in_orthonormal_basis_with_linalg(&linalg, &h, &x, 1)?;
        let elec: f64 = e.iter().take(res.nocc).map(|v| 2.0 * v).sum();
        println!("    K x {factor:5.1}  (K_CH = {:.4})  E_tot = {:12.6}",
                 0.058898 * factor, elec + res.e_rep);
    }
    Ok(())
}

#[test]
fn debug_zeta_as_scaling_factor() -> Result<()> {
    use ndarray::Array2;
    let xyz = "5
methane
C   0.000000  0.000000  0.000000
H   0.629118  0.629118  0.629118
H  -0.629118 -0.629118  0.629118
H  -0.629118  0.629118 -0.629118
H   0.629118 -0.629118 -0.629118
";
    let mut mol = Molecule::new(xyz).charge(0).multi(1).basis("sto-3g");
    let path = format!("{}/parameters/tasi_eht_parameters.dat", env!("CARGO_MANIFEST_DIR"));
    let params = TasiEhtParams::from_file(&path)?;
    mol.flatten_atom_orbital_info_for_hamiltonian();
    let nao = mol.ao_data_flat.len();

    // Build S with the element's own STO-3G exponents multiplied by zeta^2,
    // i.e. zeta read as a *scaling factor* on the tabulated basis.
    let mut exps: Vec<Vec<f64>> = Vec::with_capacity(nao);
    let mut h_diag = vec![0.0; nao];
    for ao in &mol.ao_data_flat {
        let label = crate::hamiltonian::tasi_eht_hamiltonian::atom_type_label(
            &mol.atom[ao.atomindex].element, &params)?;
        let at = &params.atoms[&label];
        let zeta = crate::hamiltonian::tasi_eht_hamiltonian::gaussian_basis::zeta_scale_for_ao(ao, at)?;
        exps.push(ao.exps.iter().map(|e| e * zeta * zeta).collect());
    }
    for (i, ao) in mol.ao_data_flat.iter().enumerate() {
        let label = crate::hamiltonian::tasi_eht_hamiltonian::atom_type_label(
            &mol.atom[ao.atomindex].element, &params)?;
        let at = &params.atoms[&label];
        h_diag[i] = -crate::hamiltonian::tasi_eht_hamiltonian::gaussian_basis::ionization_potential_for_ao(ao, at)?;
    }
    let mut s = Array2::<f64>::zeros((nao, nao));
    for i in 0..nao {
        for j in 0..nao {
            let a = &mol.ao_data_flat[i];
            let b = &mol.ao_data_flat[j];
            s[(i, j)] = crate::integrals::overlap::overlap_ao_pair(
                &a.lquant, &b.lquant, &exps[i], &exps[j], &a.coeffs, &b.coeffs, &a.center, &b.center);
        }
    }
    // Normalise so the diagonal is 1, as the model assumes.
    let diag: Vec<f64> = (0..nao).map(|i| s[(i, i)].sqrt()).collect();
    for i in 0..nao { for j in 0..nao { s[(i, j)] /= diag[i] * diag[j]; } }

    let mut h = Array2::<f64>::zeros((nao, nao));
    for i in 0..nao { h[(i, i)] = h_diag[i]; }
    for i in 0..nao { for j in 0..nao {
        let (a, b) = (mol.ao_data_flat[i].atomindex, mol.ao_data_flat[j].atomindex);
        if i != j && a != b {
            let la = crate::hamiltonian::tasi_eht_hamiltonian::atom_type_label(&mol.atom[a].element, &params)?;
            let lb = crate::hamiltonian::tasi_eht_hamiltonian::atom_type_label(&mol.atom[b].element, &params)?;
            let bp = &params.bonds[&crate::hamiltonian::tasi_eht_hamiltonian::bond_key(&la, &lb)];
            let r = (0..3).map(|k| (mol.atom[a].coord[k] - mol.atom[b].coord[k]).powi(2)).sum::<f64>().sqrt();
            let k = bp.kappa * (-bp.r * r.powf(bp.beta)).exp();
            h[(i, j)] = 0.5 * k * (h_diag[i] + h_diag[j]) * s[(i, j)];
        }
    }}

    let linalg = crate::numeric::linalg::LinAlg::new(crate::numeric::linalg::Backend::Auto)?;
    let x = crate::lowdin_gendiag::lowdin_orthogonalizer(&s, 1.0e-10)?;
    let (e, _c) = crate::lowdin_gendiag::diag_in_orthonormal_basis_with_linalg(&linalg, &h, &x, 1)?;
    let elec: f64 = e.iter().take(5).map(|v| 2.0 * v).sum();
    println!("  ZETA AS SCALING FACTOR (element STO-3G exps x zeta^2):");
    println!("    S(C2s,H1s) = {:.4}   S(C1s,C2s) = {:.4}", s[(1, 5)], s[(0, 1)]);
    println!("    MO = {:?}", e.iter().map(|v| (v*1e4).round()/1e4).collect::<Vec<_>>());
    println!("    E_elec = {elec:.6}   E_tot = {:.6}   (paper -40.408305)", elec + 0.033415);
    Ok(())
}

/// Which convention reproduces Tasi & Mizukami Table 4 for methane?
///
/// Two independent choices, four combinations:
///   zeta:      absolute Slater exponent  |  scaling factor on the element STO-3G
///   same-atom: off-diagonal H zeroed     |  Eq 10 applied at R = 0
#[test]
fn debug_which_convention_matches_the_paper() -> Result<()> {
    use ndarray::Array2;
    use crate::hamiltonian::tasi_eht_hamiltonian::{atom_type_label, bond_key};
    use crate::hamiltonian::tasi_eht_hamiltonian::gaussian_basis::{
        ionization_potential_for_ao, scaled_exponents_for_tasi, zeta_scale_for_ao,
    };

    let xyz = "5
methane
C   0.000000  0.000000  0.000000
H   0.629118  0.629118  0.629118
H  -0.629118 -0.629118  0.629118
H  -0.629118  0.629118 -0.629118
H   0.629118 -0.629118 -0.629118
";
    let mut mol = Molecule::new(xyz).charge(0).multi(1).basis("sto-3g");
    let path = format!("{}/parameters/tasi_eht_parameters.dat", env!("CARGO_MANIFEST_DIR"));
    let params = TasiEhtParams::from_file(&path)?;
    mol.flatten_atom_orbital_info_for_hamiltonian();
    let nao = mol.ao_data_flat.len();
    let e_rep = 0.033415_f64;

    // Per-AO ionization potentials.
    let mut h_diag = vec![0.0; nao];
    for (i, ao) in mol.ao_data_flat.iter().enumerate() {
        let at = &params.atoms[&atom_type_label(&mol.atom[ao.atomindex].element, &params)?];
        h_diag[i] = -ionization_potential_for_ao(ao, at)?;
    }

    // Exponent variant A: zeta as an absolute Slater exponent (current code).
    let exps_absolute = scaled_exponents_for_tasi(&mol, &params)?;
    // Exponent variant B: zeta as a scaling factor on the element's own STO-3G.
    let mut exps_scaling: Vec<Vec<f64>> = Vec::with_capacity(nao);
    for ao in &mol.ao_data_flat {
        let at = &params.atoms[&atom_type_label(&mol.atom[ao.atomindex].element, &params)?];
        let zeta = zeta_scale_for_ao(ao, at)?;
        exps_scaling.push(ao.exps.iter().map(|e| e * zeta * zeta).collect());
    }

    let linalg = crate::numeric::linalg::LinAlg::new(crate::numeric::linalg::Backend::Auto)?;
    for (zeta_label, exps) in [("zeta absolute", &exps_absolute), ("zeta scaling ", &exps_scaling)] {
        let mut s = Array2::<f64>::zeros((nao, nao));
        for i in 0..nao {
            for j in 0..nao {
                let (a, b) = (&mol.ao_data_flat[i], &mol.ao_data_flat[j]);
                s[(i, j)] = crate::integrals::overlap::overlap_ao_pair(
                    &a.lquant, &b.lquant, &exps[i], &exps[j], &a.coeffs, &b.coeffs, &a.center, &b.center);
            }
        }
        let norm: Vec<f64> = (0..nao).map(|i| s[(i, i)].sqrt()).collect();
        for i in 0..nao { for j in 0..nao { s[(i, j)] /= norm[i] * norm[j]; } }

        for same_atom_coupled in [false, true] {
            let mut h = Array2::<f64>::zeros((nao, nao));
            for i in 0..nao { h[(i, i)] = h_diag[i]; }
            for i in 0..nao { for j in 0..nao {
                if i == j { continue; }
                let (a, b) = (mol.ao_data_flat[i].atomindex, mol.ao_data_flat[j].atomindex);
                if a == b && !same_atom_coupled { continue; }
                let la = atom_type_label(&mol.atom[a].element, &params)?;
                let lb = atom_type_label(&mol.atom[b].element, &params)?;
                let bp = &params.bonds[&bond_key(&la, &lb)];
                let r = (0..3).map(|k| (mol.atom[a].coord[k] - mol.atom[b].coord[k]).powi(2))
                    .sum::<f64>().sqrt();
                let k = bp.kappa * (-bp.r * r.powf(bp.beta)).exp();
                h[(i, j)] = 0.5 * k * (h_diag[i] + h_diag[j]) * s[(i, j)];
            }}
            let x = crate::lowdin_gendiag::lowdin_orthogonalizer(&s, 1.0e-10)?;
            let (e, _c) = crate::lowdin_gendiag::diag_in_orthonormal_basis_with_linalg(&linalg, &h, &x, 1)?;
            let elec: f64 = e.iter().take(5).map(|v| 2.0 * v).sum();
            println!(
                "  {zeta_label} | same-atom {}  S(C2s,H1s)={:.4} S(C1s,C2s)={:.4}  E_tot = {:12.6}",
                if same_atom_coupled { "coupled" } else { "zeroed " },
                s[(1, 5)], s[(0, 1)], elec + e_rep
            );
        }
    }
    println!("  paper Table 4: methane E_tot = -40.408305");
    Ok(())
}

#[test]
fn debug_print_loaded_sto3g() -> Result<()> {
    let xyz = "2
CH
C 0.0 0.0 0.0
H 0.0 0.0 1.09
";
    let mut mol = Molecule::new(xyz).charge(0).multi(1).basis("sto-3g");
    mol.flatten_atom_orbital_info_for_hamiltonian();
    let mut seen = std::collections::BTreeSet::new();
    for ao in &mol.ao_data_flat {
        let key = format!("{} n={} {}", mol.atom[ao.atomindex].element, ao.nshell, ao.orbital);
        if seen.insert(key.clone()) {
            println!("  {key:12}  exps = {:?}", ao.exps.iter().map(|e| (e*1e6).round()/1e6).collect::<Vec<_>>());
            println!("  {:12}  coef = {:?}", "", ao.coeffs.iter().map(|e| (e*1e6).round()/1e6).collect::<Vec<_>>());
        }
    }
    println!("  standard STO-3G C 1s exps: 71.616837 13.045096 3.5305122");
    println!("  standard STO-3G C 2sp exps: 2.9412494 0.6834831 0.2222899");
    println!("  standard STO-3G H 1s exps: 3.42525091 0.62391373 0.1688554");
    Ok(())
}

#[test]
fn debug_normalisation_and_scaling_power() -> Result<()> {
    use ndarray::Array2;
    use crate::hamiltonian::tasi_eht_hamiltonian::{atom_type_label, bond_key};
    use crate::hamiltonian::tasi_eht_hamiltonian::gaussian_basis::{
        ionization_potential_for_ao, zeta_scale_for_ao,
    };
    let path = format!("{}/parameters/tasi_eht_parameters.dat", env!("CARGO_MANIFEST_DIR"));
    let params = TasiEhtParams::from_file(&path)?;
    let linalg = crate::numeric::linalg::LinAlg::new(crate::numeric::linalg::Backend::Auto)?;

    for r in [1.0897_f64, 1.30, 1.50] {
        let d = r / 3.0_f64.sqrt();
        let xyz = format!("5
CH4
C 0 0 0
H {d:.8} {d:.8} {d:.8}
H -{d:.8} -{d:.8} {d:.8}
H -{d:.8} {d:.8} -{d:.8}
H {d:.8} -{d:.8} -{d:.8}
");
        let mut mol = Molecule::new(&xyz).charge(0).multi(1).basis("sto-3g");
        mol.flatten_atom_orbital_info_for_hamiltonian();
        let nao = mol.ao_data_flat.len();
        let mut h_diag = vec![0.0; nao];
        for (i, ao) in mol.ao_data_flat.iter().enumerate() {
            let at = &params.atoms[&atom_type_label(&mol.atom[ao.atomindex].element, &params)?];
            h_diag[i] = -ionization_potential_for_ao(ao, at)?;
        }
        for normalise in [true, false] {
            let mut exps: Vec<Vec<f64>> = Vec::new();
            for ao in &mol.ao_data_flat {
                let at = &params.atoms[&atom_type_label(&mol.atom[ao.atomindex].element, &params)?];
                let z = zeta_scale_for_ao(ao, at)?;
                exps.push(ao.exps.iter().map(|e| e * z * z).collect());
            }
            let mut s = Array2::<f64>::zeros((nao, nao));
            for i in 0..nao { for j in 0..nao {
                let (a, b) = (&mol.ao_data_flat[i], &mol.ao_data_flat[j]);
                s[(i, j)] = crate::integrals::overlap::overlap_ao_pair(
                    &a.lquant, &b.lquant, &exps[i], &exps[j], &a.coeffs, &b.coeffs, &a.center, &b.center);
            }}
            if normalise {
                let n: Vec<f64> = (0..nao).map(|i| s[(i, i)].sqrt()).collect();
                for i in 0..nao { for j in 0..nao { s[(i, j)] /= n[i] * n[j]; } }
            }
            let mut h = Array2::<f64>::zeros((nao, nao));
            for i in 0..nao { h[(i, i)] = h_diag[i]; }
            for i in 0..nao { for j in 0..nao {
                if i == j { continue; }
                let (a, b) = (mol.ao_data_flat[i].atomindex, mol.ao_data_flat[j].atomindex);
                let la = atom_type_label(&mol.atom[a].element, &params)?;
                let lb = atom_type_label(&mol.atom[b].element, &params)?;
                let bp = &params.bonds[&bond_key(&la, &lb)];
                let rab = (0..3).map(|k| (mol.atom[a].coord[k]-mol.atom[b].coord[k]).powi(2)).sum::<f64>().sqrt();
                let k = bp.kappa * (-bp.r * rab.powf(bp.beta)).exp();
                h[(i, j)] = 0.5 * k * (h_diag[i] + h_diag[j]) * s[(i, j)];
            }}
            let x = crate::lowdin_gendiag::lowdin_orthogonalizer(&s, 1.0e-10)?;
            let (e, _c) = crate::lowdin_gendiag::diag_in_orthonormal_basis_with_linalg(&linalg, &h, &x, 1)?;
            let elec: f64 = e.iter().take(5).map(|v| 2.0*v).sum();
            let e_rep = crate::hamiltonian::tasi_eht_hamiltonian::repulsion_energy(&mol, &params)?;
            println!("  r={r:.4} A  normalise={normalise:5}  S_CC={:.4}  E_tot = {:12.6}",
                     s[(0,0)], elec + e_rep);
        }
    }
    println!("  paper: methane E_tot = -40.408305 at its optimized geometry");
    Ok(())
}

#[test]
fn debug_derive_standard_sto3g_zetas() -> Result<()> {
    use crate::hamiltonian::tasi_eht_hamiltonian::sto3g_reference;
    let elements = ["H", "C", "N", "O", "F", "S", "Cl"];
    for el in elements {
        let xyz = format!("2
x
{el} 0.0 0.0 0.0
{el} 0.0 0.0 3.0
");
        let mut mol = Molecule::new(&xyz).charge(0).multi(1).basis("sto-3g");
        mol.flatten_atom_orbital_info_for_hamiltonian();
        let mut seen = std::collections::BTreeSet::new();
        for ao in &mol.ao_data_flat {
            if ao.atomindex != 0 { continue; }
            let l: u8 = ao.lquant.iter().sum::<isize>() as u8;
            if !seen.insert((ao.nshell, l)) { continue; }
            let (unit, _c) = sto3g_reference::unit_exponent_expansion(ao.nshell, l)?;
            let zeta = (ao.exps[0] / unit[0]).sqrt();
            println!("  {el:2} n={} l={}  zeta_std = {:.6}", ao.nshell, l, zeta);
        }
    }
    Ok(())
}

/// The pre-session convention, scanned: does the original molecular TASI bind?
#[test]
fn debug_pre_session_convention_scan() -> Result<()> {
    use ndarray::Array2;
    use crate::hamiltonian::tasi_eht_hamiltonian::{atom_type_label, bond_key};
    use crate::hamiltonian::tasi_eht_hamiltonian::gaussian_basis::{
        ionization_potential_for_ao, zeta_scale_for_ao,
    };
    let path = format!("{}/parameters/tasi_eht_parameters.dat", env!("CARGO_MANIFEST_DIR"));
    let params = TasiEhtParams::from_file(&path)?;
    let linalg = crate::numeric::linalg::LinAlg::new(crate::numeric::linalg::Backend::Auto)?;
    println!("  pre-session convention: zeta scales the element STO-3G, same-atom H zeroed");
    for r in [0.80_f64, 0.95, 1.05, 1.0897, 1.20, 1.40, 1.80, 2.50, 4.00] {
        let d = r / 3.0_f64.sqrt();
        let xyz = format!("5
CH4
C 0 0 0
H {d:.8} {d:.8} {d:.8}
H -{d:.8} -{d:.8} {d:.8}
H -{d:.8} {d:.8} -{d:.8}
H {d:.8} -{d:.8} -{d:.8}
");
        let mut mol = Molecule::new(&xyz).charge(0).multi(1).basis("sto-3g");
        mol.flatten_atom_orbital_info_for_hamiltonian();
        let nao = mol.ao_data_flat.len();
        let mut h_diag = vec![0.0; nao];
        let mut exps: Vec<Vec<f64>> = Vec::new();
        for ao in &mol.ao_data_flat {
            let at = &params.atoms[&atom_type_label(&mol.atom[ao.atomindex].element, &params)?];
            h_diag.push(0.0);
            let z = zeta_scale_for_ao(ao, at)?;
            exps.push(ao.exps.iter().map(|e| e * z * z).collect());
        }
        h_diag.truncate(nao);
        for (i, ao) in mol.ao_data_flat.iter().enumerate() {
            let at = &params.atoms[&atom_type_label(&mol.atom[ao.atomindex].element, &params)?];
            h_diag[i] = -ionization_potential_for_ao(ao, at)?;
        }
        let mut s = Array2::<f64>::zeros((nao, nao));
        for i in 0..nao { for j in 0..nao {
            let (a, b) = (&mol.ao_data_flat[i], &mol.ao_data_flat[j]);
            s[(i, j)] = crate::integrals::overlap::overlap_ao_pair(
                &a.lquant, &b.lquant, &exps[i], &exps[j], &a.coeffs, &b.coeffs, &a.center, &b.center);
        }}
        let mut h = Array2::<f64>::zeros((nao, nao));
        for i in 0..nao { h[(i, i)] = h_diag[i]; }
        for i in 0..nao { for j in 0..nao {
            if i == j { continue; }
            let (a, b) = (mol.ao_data_flat[i].atomindex, mol.ao_data_flat[j].atomindex);
            if a == b { continue; }                       // pre-session: zeroed
            let la = atom_type_label(&mol.atom[a].element, &params)?;
            let lb = atom_type_label(&mol.atom[b].element, &params)?;
            let bp = &params.bonds[&bond_key(&la, &lb)];
            let rab = (0..3).map(|k| (mol.atom[a].coord[k]-mol.atom[b].coord[k]).powi(2)).sum::<f64>().sqrt();
            let k = bp.kappa * (-bp.r * rab.powf(bp.beta)).exp();
            h[(i, j)] = 0.5 * k * (h_diag[i] + h_diag[j]) * s[(i, j)];
        }}
        let e_rep = crate::hamiltonian::tasi_eht_hamiltonian::repulsion_energy(&mol, &params)?;
        let solve = |hm: &Array2<f64>| -> Result<f64> {
            let x = crate::lowdin_gendiag::lowdin_orthogonalizer(&s, 1.0e-10)?;
            let (e, _c) = crate::lowdin_gendiag::diag_in_orthonormal_basis_with_linalg(&linalg, hm, &x, 1)?;
            Ok(e.iter().take(5).map(|v| 2.0*v).sum::<f64>() + e_rep)
        };
        // Variant with K -> 1 + K, the "small correction to unity" reading.
        let mut h2 = h.clone();
        for i in 0..nao { for j in 0..nao {
            if i == j { continue; }
            let (a, b) = (mol.ao_data_flat[i].atomindex, mol.ao_data_flat[j].atomindex);
            if a == b { continue; }
            let la = atom_type_label(&mol.atom[a].element, &params)?;
            let lb = atom_type_label(&mol.atom[b].element, &params)?;
            let bp = &params.bonds[&bond_key(&la, &lb)];
            let rab = (0..3).map(|k| (mol.atom[a].coord[k]-mol.atom[b].coord[k]).powi(2)).sum::<f64>().sqrt();
            let k = 1.0 + bp.kappa * (-bp.r * rab.powf(bp.beta)).exp();
            h2[(i, j)] = 0.5 * k * (h_diag[i] + h_diag[j]) * s[(i, j)];
        }}
        println!("    C-H = {r:.4} A   K=kappa: {:12.6}    K=1+kappa: {:12.6}   E_rep = {:.6}",
                 solve(&h)?, solve(&h2)?, e_rep);
    }
    println!("  paper: -40.408305 at its optimized geometry (C-H about 1.09 A)");
    Ok(())
}

#[test]
fn historical_chonclsf_parameter_sets_are_readable() -> Result<()> {
    for suffix in [
        "eval311_best",
        "noatom_bh_re_force_eval500_best",
        "pre_force_priority_best_objective",
        "stage2_fixed_basis_start",
        "stage4_geometry_eval3000_best",
        "stage4_low_atom_force_eval2093_best",
        "stage5_force_priority_best_objective_eval1000",
        "zeta_basis_eval325_best",
    ] {
        let path = format!(
            "{}/parameters/tasi_chonclsf_parameters_{suffix}.json",
            env!("CARGO_MANIFEST_DIR")
        );
        let params = TasiEhtParams::from_json_file(&path)?;
        for symbol in ["C", "H", "O", "N", "Cl", "S", "F"] {
            assert!(params.atoms.contains_key(symbol), "{suffix} lacks {symbol}");
        }
    }
    Ok(())
}
