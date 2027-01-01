//! Fixed external charges in RKS and UKS excited-state gradients.

use super::{
    restricted_kohn_sham_excited_state_gradient as restricted,
    unrestricted_kohn_sham_excited_state_gradient as unrestricted,
};
use crate::correlation::dft::{DftTwoElectronMode, GridPruning, MolecularGridOptions, RksOptions};
use crate::correlation::rijk::RiJkOptions;
use crate::embedding::{LengthUnit, PointCharge, PointChargeEnvironment};
use crate::hamiltonian::tddft::{
    ExactResponseMode, ExactResponseOptions, ExactSpinChannel, ResponseIntegralSource,
};
use crate::molecule::Molecule;

const AUX: &str = "def2-universal-jkfit";
const XC: &str = "hyb_gga_xc_pbeh";

struct State {
    energy: f64,
    omega: f64,
    qm: Vec<[f64; 3]>,
    sites: Vec<[f64; 3]>,
    excitation: Vec<[f64; 3]>,
}

/// Two QM atoms followed by two asymmetric external sites. The molecule
/// constructor takes Å. Apply displacements directly in bohr to avoid
/// mixing length conversions. Rebuild the field, SCF and root from scratch
/// at every geometry. The first root is isolated over these stencils.
fn state(
    open: bool,
    mode: ExactResponseMode,
    fit_scf: bool,
    fit_response: bool,
    center: usize,
    axis: usize,
    delta: f64,
) -> State {
    let mut m = if open {
        Molecule::new(
            "\
Li 0 0 0
H 0 0 1.6",
        )
        .charge(1)
        .multi(2)
        .basis("sto-3g")
    } else {
        Molecule::new(
            "\
He 0 0 0
H 0 0 1.0",
        )
        .charge(1)
        .multi(1)
        .basis("6-31g")
    };
    let mut sites = [[2.4, -1.3, 1.8], [-1.9, 1.5, -2.7]];
    if center < 2 {
        m.atom[center].coord[axis] += delta;
        m.xyz[center][axis] += delta;
    } else {
        sites[center - 2][axis] += delta;
    }
    m.method.coulomb_embedding = Some(PointChargeEnvironment::new(vec![
        PointCharge::new(0.35, sites[0], LengthUnit::Bohr).unwrap(),
        PointCharge::new(-0.2, sites[1], LengthUnit::Bohr).unwrap(),
    ]));
    let scf = RksOptions {
        two_electron_mode: if fit_scf {
            DftTwoElectronMode::Rijk(RiJkOptions {
                auxiliary_basis_name: AUX.to_string(),
            })
        } else {
            DftTwoElectronMode::Exact
        },
        energy_tolerance: 1e-12,
        density_tolerance: 1e-10,
        orbital_gradient_tolerance: 1e-11,
        grid_response: true,
        verbosity: 0,
        max_memory_mb: 1024,
        grid: MolecularGridOptions {
            radial_points: 26,
            angular_points: 86,
            pruning: GridPruning::None,
            weight_cutoff: 0.,
            ..Default::default()
        },
        ..Default::default()
    };
    let response = ExactResponseOptions {
        response_mode: mode,
        spin_channel: if open {
            ExactSpinChannel::Unrestricted
        } else {
            ExactSpinChannel::Singlet
        },
        integral_source: if fit_response {
            ResponseIntegralSource::Fitted {
                auxiliary_basis: AUX.to_string(),
            }
        } else {
            ResponseIntegralSource::Exact
        },
        number_of_roots: Some(2),
        max_memory_mb: 1024,
        gradient_response_tolerance: 1e-10,
        zvector_tolerance: 1e-10,
        ..Default::default()
    };
    // Match the same public fields on the two different result types.
    macro_rules! read_state {
        ($r:expr) => {{
            let r = $r.unwrap();
            assert_eq!(r.root, 0);
            let field = r.embedding.expect("the external sites require derivatives");
            assert_eq!(field.point_charge_gradient.len(), 2);
            assert_eq!(field.qm_gradient.len(), 2);
            for atom in 0..2 {
                for k in 0..3 {
                    let sum = r.one_electron[atom][k]
                        + r.two_electron[atom][k]
                        + r.overlap[atom][k]
                        + r.exchange_correlation[atom][k];
                    assert!((r.excitation[atom][k] - sum).abs() < 2e-11);
                }
            }
            State {
                energy: r.ground_state_energy + r.excitation_energy,
                omega: r.excitation_energy,
                qm: r.total,
                sites: field.point_charge_gradient,
                excitation: r.excitation,
            }
        }};
    }
    if open {
        read_state!(unrestricted(&mut m, &scf, &response, XC, AUX, 0))
    } else {
        read_state!(restricted(&mut m, &scf, &response, XC, AUX, 0))
    }
}

/// A common translation of all four centres cannot change E₀ + Ω. The QM
/// fragment alone has a nonzero gradient. A finite difference of Ω checks
/// the missing external potential directly, independently of E₀. All
/// derivatives below are dE/dR in Eh/bohr, with no force sign change.
fn check(
    open: bool,
    mode: ExactResponseMode,
    fit_scf: bool,
    fit_response: bool,
    components: &[(usize, usize)],
) {
    let sample = |i, k, h| state(open, mode, fit_scf, fit_response, i, k, h);
    let at = sample(0, 0, 0.);
    for k in 0..3 {
        let net = at.qm.iter().chain(&at.sites).map(|row| row[k]).sum::<f64>();
        assert!(net.abs() < 1e-8, "combined derivative {net:e} on axis {k}");
    }
    let h = 2e-4;
    for &(i, k) in components {
        let p = sample(i, k, h);
        let m = sample(i, k, -h);
        let numerical = (p.energy - m.energy) / (2. * h);
        let analytical = if i < 2 {
            let domega = (p.omega - m.omega) / (2. * h);
            assert!(
                (domega - at.excitation[i][k]).abs() < 5e-7,
                "dΩ/dR {i}/{k} {domega} versus {}",
                at.excitation[i][k]
            );
            at.qm[i][k]
        } else {
            at.sites[i - 2][k]
        };
        assert!(
            (numerical - analytical).abs() < 5e-7,
            "{mode:?} UKS={open} dE/dR {i}/{k} {numerical} versus {analytical}"
        );
    }
}

/// Exercise the CLI's common exact reference and fitted response. The H z
/// derivative previously missed 0.02 to 0.06 Eh/bohr in these systems.
#[test]
fn fitted_tddft_and_tda_differentiate_qm_and_external_coordinates() {
    for open in [false, true] {
        for mode in [ExactResponseMode::Coupled, ExactResponseMode::Tda] {
            check(open, mode, false, true, &[(1, 2), (2, 0)]);
        }
    }
}

/// Repeat the entire stencil with two like-for-like integral choices.
/// In particular the stationary reference in an RI-JK run must include
/// the external field and have no extra sites in its fitting domain.
#[test]
#[ignore = "200 state-specific gradient evaluations across two integral models"]
fn exact_and_rijk_gradients_match_every_component() {
    let all: Vec<_> = (0..4).flat_map(|i| (0..3).map(move |k| (i, k))).collect();
    for fit in [false, true] {
        for open in [false, true] {
            for mode in [ExactResponseMode::Coupled, ExactResponseMode::Tda] {
                check(open, mode, fit, fit, &all);
            }
        }
    }
}

/// A fixed one-electron field has no polarizable response. An explicitly
/// requested solvent response needs a continuum kernel, and its self-
/// consistent surface must never overwrite pre-existing external charges.
/// Reject both mismatches before the first SCF in either spin treatment.
#[test]
fn solvent_and_fixed_site_requests_cannot_replace_one_another() {
    use super::{
        restricted_kohn_sham_excited_state_gradient_in_continuum as r_pcm,
        unrestricted_kohn_sham_excited_state_gradient_in_continuum as u_pcm,
    };
    use crate::solvation::{ContinuumSolvation, CpcmOptions, SolventResponse};

    let scf = RksOptions::default();
    let treatment = SolventResponse::Equilibrium;
    let options = CpcmOptions {
        verbosity: 0,
        ..CpcmOptions::default()
    };
    for open in [false, true] {
        let response = ExactResponseOptions {
            spin_channel: if open {
                ExactSpinChannel::Unrestricted
            } else {
                ExactSpinChannel::Singlet
            },
            solvent_response: Some(treatment),
            ..ExactResponseOptions::default()
        };
        let mut m = Molecule::new(
            "\
H 0 0 0
H 0 0 0.75",
        )
        .charge(if open { 1 } else { 0 })
        .multi(if open { 2 } else { 1 })
        .basis("sto-3g");
        let medium = ContinuumSolvation::new(&m, options.clone()).unwrap();
        m.method.coulomb_embedding = Some(PointChargeEnvironment::new(vec![PointCharge::new(
            0.35,
            [2.4, -1.3, 1.8],
            LengthUnit::Bohr,
        )
        .unwrap()]));
        let mismatch = if open {
            unrestricted(&mut m, &scf, &response, XC, AUX, 0).err()
        } else {
            restricted(&mut m, &scf, &response, XC, AUX, 0).err()
        }
        .expect("a solvent treatment needs its kernel");
        assert!(
            mismatch.to_string().contains("in-continuum driver"),
            "{mismatch}"
        );

        let overwrite = if open {
            u_pcm(
                &mut m,
                &scf,
                &response,
                XC,
                AUX,
                0,
                &medium,
                options.epsilon,
                options.scaling,
                treatment,
            )
            .err()
        } else {
            r_pcm(
                &mut m,
                &scf,
                &response,
                XC,
                AUX,
                0,
                &medium,
                options.epsilon,
                options.scaling,
                treatment,
            )
            .err()
        }
        .expect("the continuum cannot consume fixed charges");
        assert!(
            overwrite.to_string().contains("cannot replace fixed"),
            "{overwrite}"
        );
        assert_eq!(
            m.method.coulomb_embedding.as_ref().unwrap().charges().len(),
            1
        );
        assert!(m.method.polarizable_continuum.is_none());
    }
}
