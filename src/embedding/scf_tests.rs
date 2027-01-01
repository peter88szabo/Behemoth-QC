//! End-to-end embedded SCF checks, including density response and host Pulay terms.
use super::*;
use crate::correlation::dft::{GridPruning, RksOptions};
use crate::hamiltonian::hartree_fock::{self as hf, RhfBasisRepresentation as Rep, RhfOptions};
use crate::molecule::Molecule;
use serde::Deserialize;

const WATER: &str = "3
water
O 0.08 -0.12 0.03
H 0.24 0.19 0.93
H 0.94 -0.23 -0.19
";
const OH: &str = "2
OH
O 0.08 -0.12 0.03
H 0.24 0.19 0.93
";
fn field() -> PointChargeEnvironment {
    PointChargeEnvironment::from_text(
        "2
0.4 4.2 1.3 0.7
-0.3 -3.1 1.8 3.6
",
        LengthUnit::Bohr,
    )
    .unwrap()
}
fn hf_options(rep: Rep) -> RhfOptions {
    RhfOptions {
        basis_representation: rep,
        energy_tolerance: 1e-12,
        density_tolerance: 1e-10,
        orbital_gradient_tolerance: 1e-9,
        max_iterations: 200,
        verbosity: 0,
        ..RhfOptions::default()
    }
}
fn dft_options(rep: Rep) -> RksOptions {
    let mut o = RksOptions {
        basis_representation: rep,
        energy_tolerance: 1e-12,
        density_tolerance: 1e-10,
        orbital_gradient_tolerance: 1e-9,
        max_iterations: 300,
        verbosity: 0,
        ..RksOptions::default()
    };
    // Embedded gradients include grid response even with the legacy bare-system default.
    o.grid.radial_points = 99;
    o.grid.angular_points = 590;
    o.grid.pruning = GridPruning::None;
    o
}
fn calculate(
    mol: &mut Molecule,
    method: &str,
    rep: Rep,
    gradient: bool,
) -> (f64, Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let h = hf_options(rep);
    let d = dft_options(rep);
    if gradient {
        let (e, g, embedding) = match method {
            "RHF" => {
                let r = hf::restricted_hartree_fock_gradient(mol, &h).unwrap();
                (r.rhf.total_energy, r.gradient, r.embedding)
            }
            "UHF" => {
                let r = hf::unrestricted_hartree_fock_gradient(mol, &h).unwrap();
                (r.uhf.total_energy, r.gradient, r.embedding)
            }
            "ROHF" => {
                let r = hf::restricted_open_shell_hartree_fock_gradient(mol, &h).unwrap();
                (r.rohf.total_energy, r.gradient, r.embedding)
            }
            _ if mol.multi == 2 => {
                let r = mol
                    .density_functional_unrestricted_libxc_gradient(&d, method)
                    .unwrap();
                (r.uks.total_energy, r.gradient, r.embedding)
            }
            _ => {
                let r = mol
                    .density_functional_closed_shell_libxc_gradient(&d, method)
                    .unwrap();
                (r.rks.total_energy, r.gradient, r.embedding)
            }
        };
        (
            e,
            g,
            embedding
                .map(|v| v.point_charge_gradient)
                .unwrap_or_default(),
        )
    } else {
        let e = match method {
            "RHF" => hf::restricted_hartree_fock(mol, &h).unwrap().total_energy,
            "UHF" => hf::unrestricted_hartree_fock(mol, &h).unwrap().total_energy,
            "ROHF" => {
                hf::restricted_open_shell_hartree_fock(mol, &h)
                    .unwrap()
                    .total_energy
            }
            _ if mol.multi == 2 => {
                mol.density_functional_unrestricted_libxc(&d, method)
                    .unwrap()
                    .total_energy
            }
            _ => {
                mol.density_functional_closed_shell_libxc(&d, method)
                    .unwrap()
                    .total_energy
            }
        };
        (e, Vec::new(), Vec::new())
    }
}
#[derive(Deserialize)]
struct Reference {
    cases: Vec<Case>,
}
#[derive(Deserialize)]
struct Case {
    name: String,
    method: String,
    xyz_angstrom: Vec<String>,
    basis: String,
    representation: String,
    qm_positions_bohr: Vec<[f64; 3]>,
    mm_positions_bohr: Vec<[f64; 3]>,
    charges: Vec<f64>,
    total_energy: f64,
    total_qm_gradient: Vec<[f64; 3]>,
    mm_gradient: Vec<[f64; 3]>,
}
fn error(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}
#[test]
fn converged_energies_and_complete_gradients_match_psi4_and_pyscf() {
    for (source, json) in [
        ("Psi4", include_str!("reference/psi4_point_charges.json")),
        ("PySCF", include_str!("reference/pyscf_point_charges.json")),
    ] {
        let data: Reference = serde_json::from_str(json).unwrap();
        for c in data.cases {
            let mut mol = Molecule::new(&c.xyz_angstrom.join("\n"))
                .multi(if c.method.starts_with("UKS") { 2 } else { 1 })
                .basis(&c.basis);
            for (a, &r) in c.qm_positions_bohr.iter().enumerate() {
                mol.atom[a].coord = r;
                mol.xyz[a] = r;
            }
            mol.method.coulomb_embedding = Some(PointChargeEnvironment::new(
                c.charges
                    .iter()
                    .zip(&c.mm_positions_bohr)
                    .map(|(&q, &r)| PointCharge::new(q, r, LengthUnit::Bohr).unwrap())
                    .collect(),
            ));
            let method = match c.method.as_str() {
                "RKS-PBE" => "gga_x_pbe+gga_c_pbe",
                "UKS-PBE0" => "hyb_gga_xc_pbeh",
                other => other,
            };
            let rep = if c.representation == "cartesian" {
                Rep::Cartesian
            } else {
                Rep::Spherical
            };
            let (e, g, mm) = calculate(&mut mol, method, rep, true);
            let de = (e - c.total_energy).abs();
            let dg = error(&g, &c.total_qm_gradient);
            let dm = error(&mm, &c.mm_gradient);
            println!(
                "{source} {} complete SCF: energy {de:.3e}, QM {dg:.3e}, MM {dm:.3e}",
                c.name
            );
            let (etol, gtol) = if c.method == "RHF" {
                (2e-8, 2e-7)
            } else {
                (2e-6, 1e-5)
            };
            assert!(de < etol, "{source} {} energy {de:e}", c.name);
            assert!(dg < gtol, "{source} {} QM {dg:e}", c.name);
            assert!(dm < 2e-7, "{source} {} MM {dm:e}", c.name);
        }
    }
}

#[test]
fn complete_hf_spin_gradients_match_all_coordinate_energy_differences() {
    for method in ["RHF", "UHF", "ROHF"] {
        let mut mol = Molecule::new(if method == "RHF" { WATER } else { OH })
            .multi(if method == "RHF" { 1 } else { 2 })
            .basis("sto-3g");
        mol.method.coulomb_embedding = Some(field());
        let (_, g, mm) = calculate(&mut mol, method, Rep::Spherical, true);
        let step = 2e-4;
        let mut max: f64 = 0.0;
        for center in 0..g.len() + mm.len() {
            for axis in 0..3 {
                let mut energies = [0.0; 2];
                for (i, sign) in [1.0, -1.0].into_iter().enumerate() {
                    let mut m = mol.clone();
                    if center < g.len() {
                        m.atom[center].coord[axis] += sign * step;
                        m.xyz[center] = m.atom[center].coord;
                    } else {
                        let mut sites = field().charges().to_vec();
                        let site = center - g.len();
                        let mut r = sites[site].position_bohr();
                        r[axis] += sign * step;
                        sites[site] =
                            PointCharge::new(sites[site].charge(), r, LengthUnit::Bohr).unwrap();
                        m.method.coulomb_embedding = Some(PointChargeEnvironment::new(sites));
                    }
                    energies[i] = calculate(&mut m, method, Rep::Spherical, false).0;
                }
                let actual = if center < g.len() {
                    g[center][axis]
                } else {
                    mm[center - g.len()][axis]
                };
                max = max.max((actual - (energies[0] - energies[1]) / (2.0 * step)).abs());
            }
        }
        println!("{method} complete gradient all-coordinate FD error {max:.3e}");
        assert!(max < 3e-7);
    }
}

#[test]
fn lda_gga_mgga_and_unrestricted_hybrid_include_scf_response() {
    for (method, open) in [
        ("lda_x+lda_c_vwn", false),
        ("gga_x_pbe+gga_c_pbe", false),
        ("mgga_x_r2scan+mgga_c_r2scan", false),
        ("hyb_gga_xc_pbeh", true),
        ("mgga_x_tpss+mgga_c_tpss", true),
    ] {
        let mut mol = Molecule::new(if open { OH } else { WATER })
            .multi(if open { 2 } else { 1 })
            .basis("sto-3g");
        mol.method.coulomb_embedding = Some(field());
        let (_, g, mm) = calculate(&mut mol, method, Rep::Spherical, true);
        for axis in 0..3 {
            let net: f64 = g.iter().chain(&mm).map(|r| r[axis]).sum();
            assert!(
                net.abs() < 1e-9,
                "{method}: translational derivative {net:e}"
            );
        }
        // Separate QM and MM directional derivatives; every coordinate moves.
        for move_mm in [false, true] {
            let mut values = [0.0; 2];
            let step = 2e-4;
            let direction = |i: usize, k: usize| ((3 * i + k + 1) as f64).sin() * 0.3;
            for (slot, sign) in [1.0, -1.0].into_iter().enumerate() {
                let mut m = mol.clone();
                if move_mm {
                    m.method.coulomb_embedding = Some(PointChargeEnvironment::new(
                        field()
                            .charges()
                            .iter()
                            .enumerate()
                            .map(|(i, c)| {
                                PointCharge::new(
                                    c.charge(),
                                    std::array::from_fn(|k| {
                                        c.position_bohr()[k] + sign * step * direction(i, k)
                                    }),
                                    LengthUnit::Bohr,
                                )
                                .unwrap()
                            })
                            .collect(),
                    ));
                } else {
                    for (i, a) in m.atom.iter_mut().enumerate() {
                        for k in 0..3 {
                            a.coord[k] += sign * step * direction(i, k);
                        }
                        m.xyz[i] = a.coord;
                    }
                }
                values[slot] = calculate(&mut m, method, Rep::Spherical, false).0;
            }
            let analytic: f64 = (if move_mm { &mm } else { &g })
                .iter()
                .enumerate()
                .map(|(i, r)| (0..3).map(|k| r[k] * direction(i, k)).sum::<f64>())
                .sum();
            let err = (analytic - (values[0] - values[1]) / (2.0 * step)).abs();
            println!("{method} complete directional FD (MM={move_mm}): {err:.3e}");
            assert!(err < if move_mm { 2e-7 } else { 1e-5 }, "{method}: {err:e}");
        }
    }
}

#[test]
fn empty_environment_recovers_bare_scf_and_changed_field_is_rejected() {
    let options = hf_options(Rep::Spherical);
    let mut mol = Molecule::new(WATER).basis("sto-3g");
    let bare = hf::restricted_hartree_fock_gradient(&mut mol, &options).unwrap();
    mol.method.coulomb_embedding = Some(PointChargeEnvironment::default());
    let empty = hf::restricted_hartree_fock_gradient(&mut mol, &options).unwrap();
    assert!((bare.rhf.total_energy - empty.rhf.total_energy).abs() < 1e-12);
    assert!(error(&bare.gradient, &empty.gradient) < 1e-12);
    assert!(empty
        .embedding
        .as_ref()
        .unwrap()
        .point_charge_gradient
        .is_empty());
    mol.method.coulomb_embedding = Some(field());
    assert!(
        hf::restricted_hartree_fock_gradient_from_result(&mut mol, empty.rhf, &options).is_err()
    );
}

#[test]
fn embedded_rijk_rhf_keeps_fitted_energy_and_complete_gradient_consistent() {
    let mut mol = Molecule::new(WATER).basis("def2-svp");
    mol.method.coulomb_embedding = Some(field());
    let mut options = hf_options(Rep::Spherical);
    options.initial_guess = hf::RhfInitialGuess::CoreHamiltonian;
    options.two_electron_mode =
        hf::HartreeFockTwoElectronMode::Rijk(crate::correlation::rijk::RiJkOptions::default());
    let r = hf::restricted_hartree_fock_gradient(&mut mol, &options).unwrap();
    assert!(r.rijk_gradient_timings.is_some());
    assert_eq!(r.eri_gradient_shell_quartets_evaluated, 0);
    let step = 2e-4;
    for mm in [false, true] {
        let mut values = [0.0; 2];
        for (slot, sign) in [1.0, -1.0].into_iter().enumerate() {
            let mut m = mol.clone();
            if mm {
                let mut sites = field().charges().to_vec();
                let mut pos = sites[0].position_bohr();
                pos[0] += sign * step;
                sites[0] = PointCharge::new(sites[0].charge(), pos, LengthUnit::Bohr).unwrap();
                m.method.coulomb_embedding = Some(PointChargeEnvironment::new(sites));
            } else {
                m.atom[0].coord[0] += sign * step;
                m.xyz[0] = m.atom[0].coord;
            }
            values[slot] = hf::restricted_hartree_fock(&mut m, &options)
                .unwrap()
                .total_energy;
        }
        let analytic = if mm {
            r.embedding.as_ref().unwrap().point_charge_gradient[0][0]
        } else {
            r.gradient[0][0]
        };
        let error = (analytic - (values[0] - values[1]) / (2.0 * step)).abs();
        println!("embedded RI-JK complete FD (MM={mm}): {error:.3e}");
        assert!(error < 3e-7);
    }
}
