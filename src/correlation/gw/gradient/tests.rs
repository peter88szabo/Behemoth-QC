//! Finite-difference checks of the G0W0 gradient, from the MO level up.


use anyhow::Result;
use ndarray::{s, Array4};

use super::super::g0w0::G0W0Options;
use super::super::integrals::GwIntegrals;
use super::super::orbital_window::OrbitalWindow;
use super::super::orbital_windows::GwOrbitalWindows;
use super::super::quasiparticle::{QuasiparticleOptions, QuasiparticleSolver};
use super::super::restricted_driver::GwOptions;
use super::super::screening::ScreeningOptions;
use super::super::self_energy::SelfEnergyRegularisation;
use super::super::evgw::EvGwOptions;
use super::super::reference::GwReference;
use super::super::test_fixtures::{
    coefficients, full_mo_tensor_scaled, orbital_energies, AOS, OCCUPIED,
};
use super::evgw::gw_forward;
use super::driver::closed_shell_g0w0_gradient;
use super::orbital_response::{rhf_relaxed_gradient, MolecularOrbitalAdjoint};
use super::spectral_adjoint::spectral_g0w0_forward;
use super::orbital_response::IntegralAdjoint;
use super::{GwGradientOptions, GwIntegralSource};

fn dense<'a>(adjoint: &'a MolecularOrbitalAdjoint<'_>) -> &'a Array4<f64> {
    match &adjoint.integrals {
        IntegralAdjoint::Dense(tensor) => tensor,
        _ => panic!("expected a dense adjoint"),
    }
}
use crate::hamiltonian::hartree_fock::{RhfOptions, RhfResult};
use crate::integrals::ao_to_mo::transform_ao_eri_block;
use crate::molecule::Molecule;

/// GW integral blocks sliced out of an explicit full MO tensor.
struct TensorIntegrals {
    tensor: Array4<f64>,
    windows: GwOrbitalWindows,
}

impl GwIntegrals for TensorIntegrals {
    fn occupied_virtual_pairs(&self, _: usize, _: usize) -> Result<Array4<f64>> {
        let w = self.windows.screening();
        let (o, v) = (w.active_occupied(), w.active_virtual());
        Ok(self
            .tensor
            .slice(s![o.clone(), v.clone(), o, v])
            .to_owned())
    }
    fn orbital_pair_occupied_virtual(&self, a: usize, b: usize) -> Result<Array4<f64>> {
        let rows = self.windows.green().active_orbital_count();
        self.orbital_pair_occupied_virtual_rows(a, b, 0..rows)
    }
    fn orbital_pair_occupied_virtual_rows(
        &self,
        _: usize,
        _: usize,
        rows: std::ops::Range<usize>,
    ) -> Result<Array4<f64>> {
        let g = self.windows.green().active_orbitals();
        let w = self.windows.screening();
        let p = (g.start + rows.start)..(g.start + rows.end);
        Ok(self
            .tensor
            .slice(s![p, g, w.active_occupied(), w.active_virtual()])
            .to_owned())
    }
    fn occupied_occupied_virtual_virtual(&self, _: usize, _: usize) -> Result<Array4<f64>> {
        let w = self.windows.screening();
        let (o, v) = (w.active_occupied(), w.active_virtual());
        Ok(self
            .tensor
            .slice(s![o.clone(), o, v.clone(), v])
            .to_owned())
    }
    fn intermediate_bytes_per_orbital_row(&self, _: usize) -> usize {
        0
    }
    fn backend_name(&self) -> &'static str {
        "test tensor"
    }
}

fn tight_quasiparticle(solver: QuasiparticleSolver) -> QuasiparticleOptions {
    QuasiparticleOptions {
        solver,
        tolerance: 1.0e-13,
        max_iterations: 200,
        ..QuasiparticleOptions::default()
    }
}

/// Objective `sum seed E` for given energies and tensor.
fn model_objective(
    energies: &[f64],
    tensor: &Array4<f64>,
    windows: &GwOrbitalWindows,
    seed: &[f64],
    solver: QuasiparticleSolver,
    broadening: f64,
    regularisation: SelfEnergyRegularisation,
) -> f64 {
    let integrals = TensorIntegrals {
        tensor: tensor.clone(),
        windows: windows.clone(),
    };
    let shift = vec![0.0; windows.green().active_orbital_count()];
    spectral_g0w0_forward(
        &integrals,
        energies,
        windows,
        &shift,
        &ScreeningOptions::default(),
        broadening,
        regularisation,
        &tight_quasiparticle(solver),
        None,
    )
    .unwrap()
    .objective(seed)
}

fn model_energies() -> Vec<f64> {
    let base = orbital_energies();
    let offsets = [-0.21, 0.03, -0.09, 0.08, -0.13, 0.11];
    base.iter().zip(offsets).map(|(e, d)| e + d).collect()
}

/// Fourth-order central difference.
fn derivative<F: Fn(f64) -> f64>(step: f64, value: F) -> f64 {
    (8.0 * (value(step) - value(-step)) - (value(2.0 * step) - value(-2.0 * step)))
        / (12.0 * step)
}

fn model_check(windows: GwOrbitalWindows, solver: QuasiparticleSolver, broadening: f64) {
    model_check_with(windows, solver, broadening, SelfEnergyRegularisation::None);
}

fn model_check_with(
    windows: GwOrbitalWindows,
    solver: QuasiparticleSolver,
    broadening: f64,
    regularisation: SelfEnergyRegularisation,
) {
    let tensor = full_mo_tensor_scaled(0.05);
    // Irregular spacing: the fixture's evenly spaced energies place a
    // quasiparticle root on top of a self-energy pole.
    let energies = model_energies();
    let green = windows.green().active_orbital_count();
    // A seed on every Green's-function orbital, all different.
    let seed: Vec<f64> = (0..green).map(|p| 0.3 + 0.17 * p as f64).collect();
    let integrals = TensorIntegrals {
        tensor: tensor.clone(),
        windows: windows.clone(),
    };
    let shift = vec![0.0; green];
    let forward = spectral_g0w0_forward(
        &integrals,
        &energies,
        &windows,
        &shift,
        &ScreeningOptions::default(),
        broadening,
        regularisation,
        &tight_quasiparticle(solver),
        None,
    )
    .unwrap();
    assert!(forward.quasiparticle.converged.iter().all(|c| *c));
    let adjoint = forward.adjoint(&seed).unwrap();
    let full = super::driver::assemble_molecular_orbital_adjoint(&forward, &adjoint, None, GwIntegralSource::Exact, None).unwrap();

    let step = 1.0e-4;
    for p in 0..AOS {
        let numerical = derivative(step, |h| {
            let mut shifted = energies.clone();
            shifted[p] += h;
            model_objective(&shifted, &tensor, &windows, &seed, solver, broadening, regularisation)
        });
        let analytic = full.orbital_energies[p];
        assert!(
            (numerical - analytic).abs() < 1.0e-8 * (1.0 + analytic.abs()),
            "eps_{p}: analytic {analytic:.10e}, finite difference {numerical:.10e}"
        );
    }

    // Perturb whole symmetry classes of the real integral (pq|rs).
    let quadruples = [
        (0, 2, 1, 3),
        (1, 4, 1, 4),
        (0, 0, 1, 5),
        (2, 3, 4, 5),
        (1, 1, 0, 3),
        (0, 4, 1, 2),
        (3, 3, 1, 1),
        (2, 2, 4, 4),
    ];
    for (p, q, r, t) in quadruples {
        let positions = [
            [p, q, r, t],
            [q, p, r, t],
            [p, q, t, r],
            [q, p, t, r],
            [r, t, p, q],
            [t, r, p, q],
            [r, t, q, p],
            [t, r, q, p],
        ];
        let mut unique: Vec<[usize; 4]> = Vec::new();
        for position in positions {
            if !unique.contains(&position) {
                unique.push(position);
            }
        }
        let perturbed = |delta: f64| {
            let mut copy = tensor.clone();
            for [a, b, c, d] in &unique {
                copy[(*a, *b, *c, *d)] += delta;
            }
            copy
        };
        let numerical = derivative(step, |h| {
            model_objective(&energies, &perturbed(h), &windows, &seed, solver, broadening, regularisation)
        });
        let analytic: f64 = unique
            .iter()
            .map(|[a, b, c, d]| dense(&full)[(*a, *b, *c, *d)])
            .sum();
        assert!(
            (numerical - analytic).abs() < 1.0e-8 * (1.0 + analytic.abs()),
            "({p}{q}|{r}{t}): analytic {analytic:.10e}, finite difference {numerical:.10e}"
        );
    }
}

#[test]
fn model_newton_adjoint_matches_finite_differences() {
    let window = OrbitalWindow::all_electron(OCCUPIED, AOS).unwrap();
    model_check(GwOrbitalWindows::shared(window), QuasiparticleSolver::Newton, 0.0);
}

#[test]
fn model_linearised_adjoint_matches_finite_differences() {
    let window = OrbitalWindow::all_electron(OCCUPIED, AOS).unwrap();
    model_check(GwOrbitalWindows::shared(window), QuasiparticleSolver::Linearised, 0.0);
}

#[test]
fn model_broadened_split_window_adjoint_matches_finite_differences() {
    let green = OrbitalWindow::new(1, 0, OCCUPIED, AOS).unwrap();
    let screening = OrbitalWindow::new(0, 1, OCCUPIED, AOS).unwrap();
    let windows = GwOrbitalWindows::new(green, screening).unwrap();
    model_check(windows.clone(), QuasiparticleSolver::Newton, 0.02);
    model_check(windows, QuasiparticleSolver::Linearised, 0.02);
}

/// Strong regularisation (width ~0.1 Eh, comparable to the model's gaps), so
/// the exponential terms carry real weight in every derivative.
#[test]
fn model_srg_adjoints_match_finite_differences() {
    let srg = SelfEnergyRegularisation::Srg { flow: 50.0 };
    let window = OrbitalWindow::all_electron(OCCUPIED, AOS).unwrap();
    model_check_with(GwOrbitalWindows::shared(window), QuasiparticleSolver::Newton, 0.0, srg);
    model_check_with(GwOrbitalWindows::shared(window), QuasiparticleSolver::Linearised, 0.0, srg);
    let green = OrbitalWindow::new(1, 0, OCCUPIED, AOS).unwrap();
    let screening = OrbitalWindow::new(0, 1, OCCUPIED, AOS).unwrap();
    model_check_with(GwOrbitalWindows::new(green, screening).unwrap(), QuasiparticleSolver::Newton, 0.0, srg);
}

/// `f`, `f'`, `f''` of every kernel against central differences, through the
/// SRG series/closed-form switch (`2 s g^2 = 0.5`) and at the pole.
#[test]
fn regularised_propagators_match_finite_differences() {
    let kernels = [
        SelfEnergyRegularisation::None,
        SelfEnergyRegularisation::Srg { flow: 500.0 },
        SelfEnergyRegularisation::Srg { flow: 50.0 },
    ];
    let boundary = (0.5_f64 / 1000.0).sqrt(); // s = 500
    let gaps = [
        -0.7, -0.2, -0.05, -boundary - 1e-5, -boundary + 1e-5, -0.01, -1e-4, 0.0, 1e-6, 3e-3,
        boundary - 1e-5, boundary + 1e-5, 0.04, 0.3, 1.1,
    ];
    let eta = 0.02;
    for kernel in kernels {
        for &g in &gaps {
            let h = 1.0e-6;
            let (f, f1, f2) = kernel.propagator(g, eta);
            let (fp, f1p, _) = kernel.propagator(g + h, eta);
            let (fm, f1m, _) = kernel.propagator(g - h, eta);
            let scale1 = 1.0 + f1.abs();
            let scale2 = 1.0 + f2.abs();
            assert!(((fp - fm) / (2.0 * h) - f1).abs() < 1e-5 * scale1, "{kernel:?} f' at {g}: {f1} vs {}", (fp - fm) / (2.0 * h));
            assert!(((f1p - f1m) / (2.0 * h) - f2).abs() < 1e-4 * scale2, "{kernel:?} f'' at {g}: {f2} vs {}", (f1p - f1m) / (2.0 * h));
            if let SelfEnergyRegularisation::Srg { flow } = kernel {
                let exact = if g == 0.0 { 0.0 } else { -(-2.0 * flow * g * g).exp_m1() / g };
                assert!((f - exact).abs() < 1e-12 * (1.0 + exact.abs()), "SRG f at {g}: {f} vs {exact}");
            }
        }
    }
    // Far from the pole SRG gives back 1/D.
    let far = 2.0;
    assert!((SelfEnergyRegularisation::Srg { flow: 500.0 }.propagator(far, 0.0).0 * far - 1.0).abs() < 1e-15);
}

// ---------------------------------------------------------------------------
// Nuclear gradients, water/cc-pVDZ.
// ---------------------------------------------------------------------------

// Round-trip displaced coordinates through the very same conversion
// used by Molecule::new. Mixing two conversions biases every stencil.
const BOHR_TO_ANGSTROM: f64 = crate::utils::xyzparser::XYZ_BOHR_TO_ANGSTROM;
const STEP_BOHR: f64 = 1.0e-4;

/// Water slightly off its equilibrium, Angstrom.
const WATER_ANGSTROM: [[f64; 3]; 3] = [
    [0.0, 0.0, 0.12008],
    [0.0, 0.73604, -0.48061],
    [0.0, -0.70604, -0.47061],
];

fn water_xyz(coordinates: &[[f64; 3]; 3]) -> String {
    let labels = ["O", "H", "H"];
    use std::fmt::Write as _;
    let mut text = crate::utils::xyzparser::xyz_header(labels.len(), "water");
    for (label, xyz) in labels.iter().zip(coordinates) {
        writeln!(
            text,
            "{label} {:.16} {:.16} {:.16}",
            xyz[0], xyz[1], xyz[2]
        )
        .unwrap();
    }
    text
}

fn tight_rhf() -> RhfOptions {
    RhfOptions {
        energy_tolerance: 1.0e-13,
        density_tolerance: 1.0e-11,
        // Either criterion ends the SCF; the default 1e-9 leaves ~1e-9 Eh of
        // noise in the orbital energies, i.e. ~4e-6 in a 1e-4 bohr difference.
        orbital_gradient_tolerance: 1.0e-12,
        verbosity: 0,
        ..RhfOptions::default()
    }
}

fn water(coordinates: &[[f64; 3]; 3]) -> (Molecule, RhfResult) {
    let mut molecule = Molecule::new(&water_xyz(coordinates)).basis("cc-pvdz");
    let reference = molecule.hartree_fock_closed_shell(&tight_rhf()).unwrap();
    (molecule, reference)
}

fn displaced(atom: usize, axis: usize, bohr: f64) -> [[f64; 3]; 3] {
    let mut coordinates = WATER_ANGSTROM;
    coordinates[atom][axis] += bohr * BOHR_TO_ANGSTROM;
    coordinates
}

/// Central finite difference of `value(reference)` along one coordinate.
fn finite_difference<F>(atom: usize, axis: usize, value: F) -> f64
where
    F: Fn(&RhfResult) -> f64,
{
    let (_, plus) = water(&displaced(atom, axis, STEP_BOHR));
    let (_, minus) = water(&displaced(atom, axis, -STEP_BOHR));
    (value(&plus) - value(&minus)) / (2.0 * STEP_BOHR)
}

const CHECKED: [(usize, usize); 3] = [(0, 2), (1, 1), (2, 2)];

/// The orbital-relaxation layer alone: the HOMO energy and one MO integral.
#[test]
fn water_orbital_energy_and_integral_gradients_match_finite_differences() {
    let (mut molecule, reference) = water(&WATER_ANGSTROM);
    let orbitals = reference.orbital_energies.len();
    let homo = reference.occupied_orbitals - 1;
    let lumo = homo + 1;
    let options = GwGradientOptions::default();

    // F = eps_HOMO + 0.5 eps_LUMO + (HOMO HOMO|LUMO LUMO) + 0.3 (1 LUMO|1 LUMO)
    let mut adjoint = MolecularOrbitalAdjoint::zeros(orbitals);
    adjoint.orbital_energies[homo] = 1.0;
    adjoint.orbital_energies[lumo] = 0.5;
    adjoint.dense_mut()[(homo, homo, lumo, lumo)] = 1.0;
    adjoint.dense_mut()[(1, lumo, 1, lumo)] = 0.3;
    let analytic = rhf_relaxed_gradient(&mut molecule, &reference, &adjoint, &options).unwrap();

    let value = |result: &RhfResult| {
        let packed = result.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
        let c = &result.molecular_orbitals;
        let a = transform_ao_eri_block(packed, c, homo..homo + 1, homo..homo + 1, lumo..lumo + 1, lumo..lumo + 1)
            .unwrap()[(0, 0, 0, 0)];
        let b = transform_ao_eri_block(packed, c, 1..2, lumo..lumo + 1, 1..2, lumo..lumo + 1)
            .unwrap()[(0, 0, 0, 0)];
        result.orbital_energies[homo] + 0.5 * result.orbital_energies[lumo] + a + 0.3 * b
    };
    for (atom, axis) in CHECKED {
        let numerical = finite_difference(atom, axis, value);
        let found = analytic.gradient[atom][axis];
        eprintln!(
            "orbital layer atom {atom} axis {axis}: analytic {found:.10e} fd {numerical:.10e} \
             diff {:.2e}",
            found - numerical
        );
        assert!(
            (found - numerical).abs() < 5.0e-7,
            "atom {atom} axis {axis}: analytic {found:.10e}, finite difference {numerical:.10e}"
        );
    }
}

fn gw_options(solver: QuasiparticleSolver, frozen_core: usize) -> GwOptions {
    GwOptions {
        frozen_core,
        frozen_virtual: 0,
        screening_frozen_core: None,
        screening_frozen_virtual: None,
        virtual_cutoff: None,
        screening_virtual_cutoff: None,
        g0w0: G0W0Options {
            quasiparticle: tight_quasiparticle(solver),
            ..G0W0Options::default()
        },
    }
}

fn check_quasiparticle_gradient(solver: QuasiparticleSolver, frozen_core: usize) {
    let (mut molecule, reference) = water(&WATER_ANGSTROM);
    let options = gw_options(solver, frozen_core);
    let green = reference.orbital_energies.len() - frozen_core;
    let homo = reference.occupied_orbitals - 1 - frozen_core;
    let lumo = homo + 1;
    let mut seed = vec![0.0; green];
    seed[homo] = 1.0;
    seed[lumo] = -0.4;
    let analytic = closed_shell_g0w0_gradient(
        &mut molecule,
        &reference,
        &options,
        GwIntegralSource::Exact,
        &seed,
        &GwGradientOptions::default(),
    )
    .unwrap();
    let value = |result: &RhfResult| {
        let gw = result.closed_shell_g0w0(&options).unwrap();
        gw.quasiparticle.energies[homo] - 0.4 * gw.quasiparticle.energies[lumo]
    };
    for (atom, axis) in CHECKED {
        let numerical = finite_difference(atom, axis, value);
        let found = analytic.gradient[atom][axis];
        eprintln!(
            "G0W0 {solver:?} fc={frozen_core} atom {atom} axis {axis}: analytic {found:.10e} \
             fd {numerical:.10e} diff {:.2e}",
            found - numerical
        );
        assert!(
            (found - numerical).abs() < 5.0e-7,
            "{solver:?}, frozen core {frozen_core}, atom {atom} axis {axis}: analytic \
             {found:.10e}, finite difference {numerical:.10e}"
        );
    }
}

#[test]
fn water_g0w0_newton_gradient_matches_finite_differences() {
    check_quasiparticle_gradient(QuasiparticleSolver::Newton, 0);
}

#[test]
fn water_g0w0_linearised_frozen_core_gradient_matches_finite_differences() {
    check_quasiparticle_gradient(QuasiparticleSolver::Linearised, 1);
}

/// Diagnostic: every Cartesian component and the translational sum rule.
#[test]
#[ignore]
fn water_gradient_diagnostic_all_components() {
    let (mut molecule, reference) = water(&WATER_ANGSTROM);
    let orbitals = reference.orbital_energies.len();
    let homo = reference.occupied_orbitals - 1;
    let mut adjoint = MolecularOrbitalAdjoint::zeros(orbitals);
    adjoint.orbital_energies[homo] = 1.0;
    let analytic =
        rhf_relaxed_gradient(&mut molecule, &reference, &adjoint, &GwGradientOptions::default())
            .unwrap();
    let mut sums = [0.0; 3];
    for atom in 0..3 {
        for axis in 0..3 {
            sums[axis] += analytic.gradient[atom][axis];
            let numerical = finite_difference(atom, axis, |r| r.orbital_energies[homo]);
            eprintln!(
                "eps_HOMO atom {atom} axis {axis}: analytic {:.10e} fd {numerical:.10e} diff {:.2e}",
                analytic.gradient[atom][axis],
                analytic.gradient[atom][axis] - numerical
            );
        }
    }
    eprintln!("translational sums {sums:?}");
}

// ---------------------------------------------------------------------------
// BSE.
// ---------------------------------------------------------------------------

use super::bse::{bse_forward, BseModel};
use crate::correlation::bse::{closed_shell_bse_tda, BseOptions, BseSpin};

fn model_bse_objective(
    energies: &[f64],
    tensor: &Array4<f64>,
    windows: &GwOrbitalWindows,
    model: BseModel<'_>,
    state: usize,
) -> f64 {
    let integrals = TensorIntegrals {
        tensor: tensor.clone(),
        windows: windows.clone(),
    };
    bse_forward(&integrals, &model_reference(energies), windows, model)
        .unwrap()
        .excitations[state]
}

fn model_reference(energies: &[f64]) -> GwReference {
    GwReference::restricted(coefficients(), energies.to_vec(), OCCUPIED, false, 1.0)
}

fn model_g0w0_options() -> G0W0Options {
    G0W0Options {
        quasiparticle: tight_quasiparticle(QuasiparticleSolver::Newton),
        ..G0W0Options::default()
    }
}

fn tight_evgw(frozen_screening: bool) -> EvGwOptions {
    EvGwOptions {
        convergence: 1.0e-13,
        max_iterations: 300,
        frozen_screening,
        ..EvGwOptions::default()
    }
}

fn model_bse_check(
    windows: GwOrbitalWindows,
    tamm_dancoff: bool,
    spin: BseSpin,
    state: usize,
    self_consistency: Option<&EvGwOptions>,
    scissor: Option<std::ops::Range<usize>>,
) {
    let tensor = full_mo_tensor_scaled(0.05);
    let energies = model_energies();
    let g0w0 = model_g0w0_options();
    let shift = vec![0.0; windows.green().active_orbital_count()];
    let model = BseModel {
        static_shift: &shift,
        kohn_sham_exchange: None,
        g0w0: &g0w0,
        self_consistency,
        tamm_dancoff,
        spin,
        kernel_broadening: 0.01,
        local: None,
        scissor: scissor.as_ref(),
    };
    let integrals = TensorIntegrals {
        tensor: tensor.clone(),
        windows: windows.clone(),
    };
    let forward = bse_forward(&integrals, &model_reference(&energies), &windows, model).unwrap();
    let full = forward
        .molecular_orbital_adjoint(state, GwIntegralSource::Exact, None, &coefficients(), 128)
        .unwrap();
    let step = 1.0e-4;
    for p in 0..AOS {
        let numerical = derivative(step, |h| {
            let mut shifted = energies.clone();
            shifted[p] += h;
            model_bse_objective(&shifted, &tensor, &windows, model, state)
        });
        let analytic = full.orbital_energies[p];
        assert!(
            (numerical - analytic).abs() < 1.0e-8 * (1.0 + analytic.abs()),
            "BSE eps_{p}: analytic {analytic:.10e}, finite difference {numerical:.10e}"
        );
    }
    for (p, q, r, t) in [
        (0, 2, 1, 3),
        (1, 4, 1, 4),
        (0, 1, 2, 3),
        (0, 0, 4, 5),
        (2, 3, 4, 5),
        (1, 1, 0, 3),
        (0, 4, 1, 2),
        (3, 5, 3, 5),
        (2, 2, 4, 4),
    ] {
        let positions = [
            [p, q, r, t],
            [q, p, r, t],
            [p, q, t, r],
            [q, p, t, r],
            [r, t, p, q],
            [t, r, p, q],
            [r, t, q, p],
            [t, r, q, p],
        ];
        let mut unique: Vec<[usize; 4]> = Vec::new();
        for position in positions {
            if !unique.contains(&position) {
                unique.push(position);
            }
        }
        let numerical = derivative(step, |h| {
            let mut copy = tensor.clone();
            for [a, b, c, d] in &unique {
                copy[(*a, *b, *c, *d)] += h;
            }
            model_bse_objective(&energies, &copy, &windows, model, state)
        });
        // The numerical perturbation varies all equivalent ERIs together.
        // Packed weights sum the permutations within each pair already.
        let IntegralAdjoint::Packed(weights) = &full.integrals else {
            panic!("expected packed BSE adjoint")
        };
        let i = super::orbital_response::pairs::pair(p, q);
        let j = super::orbital_response::pairs::pair(r, t);
        let analytic = weights[(i, j)] * if i == j { 1. } else { 2. };
        assert!(
            (numerical - analytic).abs() < 1.0e-8 * (1.0 + analytic.abs()),
            "BSE ({p}{q}|{r}{t}): analytic {analytic:.10e}, finite difference {numerical:.10e}"
        );
    }
}

#[test]
fn model_bse_adjoints_match_finite_differences() {
    let shared = GwOrbitalWindows::shared(OrbitalWindow::all_electron(OCCUPIED, AOS).unwrap());
    model_bse_check(shared.clone(), true, BseSpin::Singlet, 0, None, None);
    model_bse_check(shared.clone(), false, BseSpin::Singlet, 1, None, None);
    model_bse_check(shared, true, BseSpin::Triplet, 0, None, None);
    let green = OrbitalWindow::all_electron(OCCUPIED, AOS).unwrap();
    let screening = OrbitalWindow::new(0, 1, OCCUPIED, AOS).unwrap();
    let split = GwOrbitalWindows::new(green, screening).unwrap();
    model_bse_check(split, false, BseSpin::Singlet, 0, None, None);
}

/// The frontier scissor: only the HOMO and LUMO are solved, the rest of the
/// window is shifted with their corrections (G0W0 and evGW underneath).
#[test]
fn model_scissored_bse_adjoints_match_finite_differences() {
    let shared = GwOrbitalWindows::shared(OrbitalWindow::all_electron(OCCUPIED, AOS).unwrap());
    let frontier = Some(OCCUPIED - 1..OCCUPIED + 1);
    model_bse_check(shared.clone(), true, BseSpin::Singlet, 0, None, frontier.clone());
    model_bse_check(shared.clone(), false, BseSpin::Singlet, 1, None, frontier.clone());
    model_bse_check(shared, false, BseSpin::Singlet, 0, Some(&tight_evgw(false)), frontier);
}

#[test]
fn model_scissored_evgw_adjoints_match_finite_differences() {
    let shared = GwOrbitalWindows::shared(OrbitalWindow::all_electron(OCCUPIED, AOS).unwrap());
    model_evgw_check(shared.clone(), &tight_evgw(false), Some(OCCUPIED - 1..OCCUPIED + 1));
    model_evgw_check(shared, &tight_evgw(true), Some(OCCUPIED - 2..OCCUPIED + 1));
}

#[test]
fn model_bse_at_evgw_adjoints_match_finite_differences() {
    let shared = GwOrbitalWindows::shared(OrbitalWindow::all_electron(OCCUPIED, AOS).unwrap());
    model_bse_check(shared.clone(), false, BseSpin::Singlet, 0, Some(&tight_evgw(false)), None);
    model_bse_check(shared, true, BseSpin::Singlet, 0, Some(&tight_evgw(true)), None);
}

/// evGW / evGW0 quasiparticle energies at the MO level.
fn model_evgw_check(windows: GwOrbitalWindows, evgw: &EvGwOptions, scissor: Option<std::ops::Range<usize>>) {
    let tensor = full_mo_tensor_scaled(0.05);
    let energies = model_energies();
    let g0w0 = model_g0w0_options();
    let green = windows.green().active_orbital_count();
    let seed: Vec<f64> = (0..green).map(|p| 0.3 + 0.17 * p as f64).collect();
    let shift = vec![0.0; green];
    let objective = |energies: &[f64], tensor: &Array4<f64>| {
        let integrals = TensorIntegrals {
            tensor: tensor.clone(),
            windows: windows.clone(),
        };
        let forward = gw_forward(
            &integrals,
            &model_reference(energies),
            &windows,
            &shift,
            None,
            &g0w0,
            Some(evgw),
            scissor.as_ref(),
        )
        .unwrap();
        forward.objective(&seed)
    };
    let integrals = TensorIntegrals {
        tensor: tensor.clone(),
        windows: windows.clone(),
    };
    let forward = gw_forward(
        &integrals,
        &model_reference(&energies),
        &windows,
        &shift,
        None,
        &g0w0,
        Some(evgw),
        scissor.as_ref(),
    )
    .unwrap();
    let adjoint = forward.full_adjoint(&seed, None).unwrap();
    let full = super::driver::assemble_molecular_orbital_adjoint(
        &forward,
        &adjoint,
        None,
        GwIntegralSource::Exact,
        None,
    )
    .unwrap();
    let step = 1.0e-4;
    for p in 0..AOS {
        let numerical = derivative(step, |h| {
            let mut shifted = energies.clone();
            shifted[p] += h;
            objective(&shifted, &tensor)
        });
        let analytic = full.orbital_energies[p];
        assert!(
            (numerical - analytic).abs() < 1.0e-8 * (1.0 + analytic.abs()),
            "evGW eps_{p}: analytic {analytic:.10e}, finite difference {numerical:.10e}"
        );
    }
    for (p, q, r, t) in [(0, 2, 1, 3), (1, 4, 1, 4), (0, 1, 2, 3), (2, 3, 4, 5), (3, 5, 3, 5)] {
        let positions = [
            [p, q, r, t],
            [q, p, r, t],
            [p, q, t, r],
            [q, p, t, r],
            [r, t, p, q],
            [t, r, p, q],
            [r, t, q, p],
            [t, r, q, p],
        ];
        let mut unique: Vec<[usize; 4]> = Vec::new();
        for position in positions {
            if !unique.contains(&position) {
                unique.push(position);
            }
        }
        let numerical = derivative(step, |h| {
            let mut copy = tensor.clone();
            for [a, b, c, d] in &unique {
                copy[(*a, *b, *c, *d)] += h;
            }
            objective(&energies, &copy)
        });
        let analytic: f64 = unique
            .iter()
            .map(|[a, b, c, d]| dense(&full)[(*a, *b, *c, *d)])
            .sum();
        assert!(
            (numerical - analytic).abs() < 1.0e-8 * (1.0 + analytic.abs()),
            "evGW ({p}{q}|{r}{t}): analytic {analytic:.10e}, finite difference {numerical:.10e}"
        );
    }
}

#[test]
fn model_evgw_adjoints_match_finite_differences() {
    let shared = GwOrbitalWindows::shared(OrbitalWindow::all_electron(OCCUPIED, AOS).unwrap());
    model_evgw_check(shared.clone(), &tight_evgw(false), None);
    model_evgw_check(shared, &tight_evgw(true), None);
    let green = OrbitalWindow::new(1, 0, OCCUPIED, AOS).unwrap();
    let screening = OrbitalWindow::new(0, 1, OCCUPIED, AOS).unwrap();
    model_evgw_check(GwOrbitalWindows::new(green, screening).unwrap(), &tight_evgw(false), None);
}

/// The 10 highest water/cc-pVDZ virtuals are frozen in both windows: their
/// G0W0@HF roots lie next to self-energy poles (Z = 0.001-0.15) and switch
/// solution branch under 1e-4 bohr displacements, which makes the BSE surface
/// itself jump by ~1e-7 Eh and finite differences meaningless.
const BSE_FROZEN_VIRTUALS: usize = 10;

fn bse_options(tamm_dancoff: bool) -> BseOptions {
    let mut gw = gw_options(QuasiparticleSolver::Newton, 0);
    gw.frozen_virtual = BSE_FROZEN_VIRTUALS;
    BseOptions {
        gw,
        tamm_dancoff,
        // Every root: the dense solver, no Davidson tolerance in the reference.
        roots: 10_000,
        ..BseOptions::default()
    }
}

fn check_bse_gradient(tamm_dancoff: bool, spin: BseSpin, state: usize) {
    let (mut molecule, reference) = water(&WATER_ANGSTROM);
    let mut options = bse_options(tamm_dancoff);
    options.singlet = spin == BseSpin::Singlet;
    options.triplet = spin == BseSpin::Triplet;
    let analytic = super::closed_shell_bse_gradient(
        &mut molecule,
        &reference,
        &options,
        GwIntegralSource::Exact,
        spin,
        state,
        &GwGradientOptions::default(),
    )
    .unwrap();
    let value = |result: &RhfResult| {
        let mut molecule = Molecule::new(&water_xyz(&WATER_ANGSTROM)).basis("cc-pvdz");
        let bse = closed_shell_bse_tda(&mut molecule, result, &options).unwrap();
        let solution = match spin {
            BseSpin::Singlet => bse.singlet.unwrap(),
            BseSpin::Triplet => bse.triplet.unwrap(),
        };
        solution.excitations[state]
    };
    // The production driver and the gradient's forward pass must agree.
    let (_, same) = water(&WATER_ANGSTROM);
    let production = value(&same);
    assert!(
        (production - analytic.excitation_energy).abs() < 1.0e-10,
        "forward mismatch: production {production:.12e}, gradient {:.12e}",
        analytic.excitation_energy
    );
    for (atom, axis) in CHECKED {
        let numerical = finite_difference(atom, axis, value);
        let found = analytic.gradient[atom][axis];
        eprintln!(
            "BSE tda={tamm_dancoff} {spin:?} state {state} atom {atom} axis {axis}: analytic \
             {found:.10e} fd {numerical:.10e} diff {:.2e}",
            found - numerical
        );
        assert!(
            (found - numerical).abs() < 5.0e-7,
            "BSE tda={tamm_dancoff} {spin:?}: analytic {found:.10e}, fd {numerical:.10e}"
        );
    }
}

#[test]
fn water_bse_tda_singlet_gradient_matches_finite_differences() {
    check_bse_gradient(true, BseSpin::Singlet, 0);
}

#[test]
fn water_bse_full_singlet_gradient_matches_finite_differences() {
    check_bse_gradient(false, BseSpin::Singlet, 0);
}

#[test]
fn water_bse_tda_triplet_gradient_matches_finite_differences() {
    check_bse_gradient(true, BseSpin::Triplet, 1);
}

/// Diagnostic: BSE finite differences at several steps, and orbital spacing.
#[test]
#[ignore]
fn water_bse_diagnostic_steps() {
    let (_, reference) = water(&WATER_ANGSTROM);
    let e = &reference.orbital_energies;
    let mut gaps: Vec<(f64, usize)> = (1..e.len()).map(|p| (e[p] - e[p - 1], p)).collect();
    gaps.sort_by(|a, b| a.0.total_cmp(&b.0));
    eprintln!("smallest orbital spacings {:?}", &gaps[..4]);
    for (tamm_dancoff, spin, state) in [(true, BseSpin::Triplet, 1), (true, BseSpin::Singlet, 0)] {
        let mut options = bse_options(tamm_dancoff);
        options.singlet = spin == BseSpin::Singlet;
        options.triplet = spin == BseSpin::Triplet;
        let (mut molecule, reference) = water(&WATER_ANGSTROM);
        let analytic = super::closed_shell_bse_gradient(
            &mut molecule, &reference, &options, GwIntegralSource::Exact, spin, state,
            &GwGradientOptions::default(),
        )
        .unwrap();
        eprintln!("{spin:?} energies {:?}", &analytic.excitation_energies[..4]);
        let value = |step: f64| {
            let (mut molecule, result) = water(&displaced(0, 2, step));
            let bse = closed_shell_bse_tda(&mut molecule, &result, &options).unwrap();
            let solution = match spin {
                BseSpin::Singlet => bse.singlet.unwrap(),
                BseSpin::Triplet => bse.triplet.unwrap(),
            };
            solution.excitations[state]
        };
        for step in [1e-3, 3e-4, 1e-4, 3e-5] {
            let fd = (value(step) - value(-step)) / (2.0 * step);
            eprintln!(
                "{spin:?} step {step:e}: fd {fd:.10e} analytic {:.10e}",
                analytic.gradient[0][2]
            );
        }
        eprintln!("z norm {} degenerate residual {}", analytic.relaxation.z_vector_norm, analytic.relaxation.degenerate_rotation_residual);
    }
}

/// Diagnostic: which quasiparticle roots fail to converge.
#[test]
#[ignore]
fn water_quasiparticle_convergence_diagnostic() {
    for step in [-3e-5, 0.0, 3e-5, 1e-4] {
        let (_, reference) = water(&displaced(0, 2, step));
        let gw = reference
            .closed_shell_g0w0(&gw_options(QuasiparticleSolver::Newton, 0))
            .unwrap();
        let q = &gw.quasiparticle;
        eprintln!(
            "step {step:e}: unconverged {:?} iterations {:?} Z {:?}",
            q.unconverged(),
            q.iterations,
            q.renormalisation.iter().map(|z| (z * 1000.0).round() / 1000.0).collect::<Vec<_>>()
        );
        for p in q.unconverged() {
            eprintln!("   orbital {p}: E {:.10} lin {:.10}", q.energies[p], q.linearised[p]);
        }
    }
}

// ---------------------------------------------------------------------------
// Kohn-Sham (PBE) reference.
// ---------------------------------------------------------------------------

#[cfg(feature = "libxc")]
mod kohn_sham {
    use super::*;
    use crate::correlation::dft::functionals::LibxcGgaPair;
    use crate::correlation::dft::{
        restricted_kohn_sham_gga, DftTwoElectronMode, GridPruning, MolecularGridOptions,
        RksOptions, RksResult,
    };
    use crate::correlation::gw::{
        closed_shell_kohn_sham_bse_gradient, closed_shell_kohn_sham_evgw_gradient,
        closed_shell_kohn_sham_g0w0_gradient,
    };

    pub(super) const PBE: &str = "gga_x_pbe+gga_c_pbe";

    pub(super) fn rks_options() -> RksOptions {
        RksOptions {
            two_electron_mode: DftTwoElectronMode::Exact,
            energy_tolerance: 1.0e-13,
            density_tolerance: 1.0e-11,
            orbital_gradient_tolerance: 1.0e-12,
            grid_response: true,
            verbosity: 0,
            grid: MolecularGridOptions {
                radial_points: 75,
                angular_points: 302,
                pruning: GridPruning::None,
                weight_cutoff: 0.0,
                ..MolecularGridOptions::default()
            },
            ..RksOptions::default()
        }
    }

    pub(super) fn pbe_water(coordinates: &[[f64; 3]; 3]) -> (Molecule, RksResult) {
        let mut molecule = Molecule::new(&water_xyz(coordinates)).basis("cc-pvdz");
        let reference = restricted_kohn_sham_gga(
            &mut molecule,
            &rks_options(),
            LibxcGgaPair::new("GGA_X_PBE", "GGA_C_PBE").unwrap(),
            "PBE",
        )
        .unwrap();
        (molecule, reference)
    }

    pub(super) fn pbe_difference<F: Fn(&RksResult) -> f64>(atom: usize, axis: usize, value: F) -> f64 {
        let (_, plus) = pbe_water(&displaced(atom, axis, STEP_BOHR));
        let (_, minus) = pbe_water(&displaced(atom, axis, -STEP_BOHR));
        (value(&plus) - value(&minus)) / (2.0 * STEP_BOHR)
    }

    /// The orbital layer on PBE: eps_HOMO, <LUMO|V_xc|LUMO> and an integral.
    #[test]
    fn pbe_water_orbital_layer_matches_finite_differences() {
        let (molecule, reference) = pbe_water(&WATER_ANGSTROM);
        let orbitals = reference.orbital_energies.len();
        let homo = reference.occupied_orbitals - 1;
        let lumo = homo + 1;
        let mut adjoint = MolecularOrbitalAdjoint::zeros(orbitals);
        adjoint.orbital_energies[homo] = 1.0;
        adjoint.xc_potential[lumo] = 0.7;
        adjoint.xc_potential[1] = -0.4;
        adjoint.dense_mut()[(homo, homo, lumo, lumo)] = 0.5;
        let mut working = molecule.clone();
        let analytic = super::super::kohn_sham::tests_support::relax(
            &mut working,
            &reference,
            &rks_options(),
            PBE,
            &adjoint,
        )
        .unwrap();
        let value = |result: &RksResult| {
            let c = &result.molecular_orbitals;
            let packed = result.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
            let v = |p: usize| c.column(p).dot(&result.xc_matrix.dot(&c.column(p)));
            let integral = transform_ao_eri_block(
                packed,
                c,
                homo..homo + 1,
                homo..homo + 1,
                lumo..lumo + 1,
                lumo..lumo + 1,
            )
            .unwrap()[(0, 0, 0, 0)];
            result.orbital_energies[homo] + 0.7 * v(lumo) - 0.4 * v(1) + 0.5 * integral
        };
        for (atom, axis) in CHECKED {
            let numerical = pbe_difference(atom, axis, value);
            let found = analytic.gradient[atom][axis];
            eprintln!(
                "PBE orbital layer atom {atom} axis {axis}: analytic {found:.10e} fd \
                 {numerical:.10e} diff {:.2e}",
                found - numerical
            );
            assert!((found - numerical).abs() < 2.0e-7);
        }
    }

    #[test]
    fn pbe_water_g0w0_gradient_matches_finite_differences() {
        let (mut molecule, reference) = pbe_water(&WATER_ANGSTROM);
        let options = gw_options(QuasiparticleSolver::Newton, 0);
        let green = reference.orbital_energies.len();
        let homo = reference.occupied_orbitals - 1;
        let mut seed = vec![0.0; green];
        seed[homo] = 1.0;
        seed[homo + 1] = -0.4;
        let analytic = closed_shell_kohn_sham_g0w0_gradient(
            &mut molecule,
            &reference,
            &rks_options(),
            PBE,
            &options,
            GwIntegralSource::Exact,
            &seed,
            &GwGradientOptions::default(),
        )
        .unwrap();
        let value = |result: &RksResult| {
            let gw = result.closed_shell_g0w0(&options).unwrap();
            gw.quasiparticle.energies[homo] - 0.4 * gw.quasiparticle.energies[homo + 1]
        };
        for (atom, axis) in CHECKED {
            let numerical = pbe_difference(atom, axis, value);
            let found = analytic.gradient[atom][axis];
            eprintln!(
                "G0W0@PBE atom {atom} axis {axis}: analytic {found:.10e} fd {numerical:.10e} \
                 diff {:.2e}",
                found - numerical
            );
            assert!((found - numerical).abs() < 2.0e-7);
        }
    }

    #[test]
    fn pbe_water_evgw_gradient_matches_finite_differences() {
        use crate::correlation::gw::{closed_shell_kohn_sham_evgw, EvGwOptions};
        let (mut molecule, reference) = pbe_water(&WATER_ANGSTROM);
        let mut options = gw_options(QuasiparticleSolver::Newton, 1);
        options.frozen_virtual = BSE_FROZEN_VIRTUALS;
        let evgw = EvGwOptions {
            convergence: 1.0e-13,
            max_iterations: 300,
            ..EvGwOptions::default()
        };
        let green = reference.orbital_energies.len() - BSE_FROZEN_VIRTUALS - 1;
        let homo = reference.occupied_orbitals - 2;
        let mut seed = vec![0.0; green];
        seed[homo] = 1.0;
        seed[homo + 1] = -0.4;
        let analytic = closed_shell_kohn_sham_evgw_gradient(
            &mut molecule,
            &reference,
            &rks_options(),
            PBE,
            &options,
            &evgw,
            GwIntegralSource::Exact,
            &seed,
            &GwGradientOptions::default(),
        )
        .unwrap();
        let value = |result: &RksResult| {
            let gw = closed_shell_kohn_sham_evgw(result, &options, &evgw).unwrap();
            let e = &gw.g0w0.quasiparticle.energies;
            e[homo] - 0.4 * e[homo + 1]
        };
        for (atom, axis) in CHECKED {
            let numerical = pbe_difference(atom, axis, value);
            let found = analytic.gradient[atom][axis];
            eprintln!(
                "evGW@PBE atom {atom} axis {axis}: analytic {found:.10e} fd {numerical:.10e} \
                 diff {:.2e}",
                found - numerical
            );
            assert!((found - numerical).abs() < 2.0e-7);
        }
    }

    #[test]
    fn pbe_water_contour_gradient_matches_spectral_and_finite_differences() {
        use crate::correlation::gw::{
            closed_shell_kohn_sham_g0w0_contour, closed_shell_kohn_sham_g0w0_contour_gradient,
            ImaginaryQuadratureOptions,
        };
        use crate::integrals::ri_jk::InCoreRiJk;
        let (mut molecule, reference) = pbe_water(&WATER_ANGSTROM);
        let representation = reference.basis_representation;
        let provider = |molecule: &Molecule| {
            InCoreRiJk::new(molecule, "cc-pvdz-rifit", representation).unwrap()
        };
        let ri = provider(&molecule);
        let options = gw_options(QuasiparticleSolver::Newton, 0);
        let quadrature = ImaginaryQuadratureOptions { points: 96, scale: 1.0 };
        let homo = reference.occupied_orbitals - 1;
        let mut seed = vec![0.0; reference.orbital_energies.len()];
        seed[homo] = 1.0;
        seed[homo + 1] = -0.4;
        let spectral = closed_shell_kohn_sham_g0w0_gradient(
            &mut molecule.clone(),
            &reference,
            &rks_options(),
            PBE,
            &options,
            GwIntegralSource::Ri(&ri),
            &seed,
            &GwGradientOptions::default(),
        )
        .unwrap();
        let analytic = closed_shell_kohn_sham_g0w0_contour_gradient(
            &mut molecule,
            &reference,
            &rks_options(),
            PBE,
            &ri,
            &options,
            &quadrature,
            &seed,
            &GwGradientOptions::default(),
        )
        .unwrap();
        for atom in 0..3 {
            for axis in 0..3 {
                let difference = analytic.gradient[atom][axis] - spectral.gradient[atom][axis];
                assert!(difference.abs() < 1.0e-8, "contour vs spectral: {difference:.2e}");
            }
        }
        let value = |coordinates: &[[f64; 3]; 3]| {
            let (molecule, result) = pbe_water(coordinates);
            let gw = closed_shell_kohn_sham_g0w0_contour(
                &result,
                &provider(&molecule),
                &options,
                &quadrature,
            )
            .unwrap();
            gw.quasiparticle.energies[homo] - 0.4 * gw.quasiparticle.energies[homo + 1]
        };
        for (atom, axis) in CHECKED {
            let numerical = (value(&displaced(atom, axis, STEP_BOHR))
                - value(&displaced(atom, axis, -STEP_BOHR)))
                / (2.0 * STEP_BOHR);
            let found = analytic.gradient[atom][axis];
            eprintln!(
                "contour G0W0@PBE atom {atom} axis {axis}: analytic {found:.10e} fd \
                 {numerical:.10e} diff {:.2e}",
                found - numerical
            );
            assert!((found - numerical).abs() < 2.0e-7);
        }
    }

    /// Linearised quasiparticle energies: on PBE, water/cc-pVDZ orbital 11
    /// has a Newton root on a pole (Z ~ 0) and orbitals 0-1 have Z = 0.2-0.3;
    /// their roots change branch under 1e-4 bohr displacements, so finite
    /// differences of the Newton BSE surface are erratic at the 1e-5 level.
    #[test]
    fn pbe_water_ri_g0w0_gradient_matches_finite_differences() {
        use crate::correlation::gw::closed_shell_kohn_sham_g0w0_fitted;
        use crate::integrals::ri_jk::InCoreRiJk;
        let (mut molecule, reference) = pbe_water(&WATER_ANGSTROM);
        let representation = reference.basis_representation;
        let provider = |molecule: &Molecule| {
            InCoreRiJk::new(molecule, "cc-pvdz-rifit", representation).unwrap()
        };
        let ri = provider(&molecule);
        let options = gw_options(QuasiparticleSolver::Newton, 0);
        let homo = reference.occupied_orbitals - 1;
        let mut seed = vec![0.0; reference.orbital_energies.len()];
        seed[homo] = 1.0;
        seed[homo + 1] = -0.4;
        let analytic = closed_shell_kohn_sham_g0w0_gradient(
            &mut molecule,
            &reference,
            &rks_options(),
            PBE,
            &options,
            GwIntegralSource::Ri(&ri),
            &seed,
            &GwGradientOptions::default(),
        )
        .unwrap();
        let value = |coordinates: &[[f64; 3]; 3]| {
            let (molecule, result) = pbe_water(coordinates);
            let gw = closed_shell_kohn_sham_g0w0_fitted(&result, &provider(&molecule), &options)
                .unwrap();
            gw.quasiparticle.energies[homo] - 0.4 * gw.quasiparticle.energies[homo + 1]
        };
        for (atom, axis) in CHECKED {
            let numerical = (value(&displaced(atom, axis, STEP_BOHR))
                - value(&displaced(atom, axis, -STEP_BOHR)))
                / (2.0 * STEP_BOHR);
            let found = analytic.gradient[atom][axis];
            eprintln!(
                "RI G0W0@PBE atom {atom} axis {axis}: analytic {found:.10e} fd {numerical:.10e} \
                 diff {:.2e}",
                found - numerical
            );
            assert!((found - numerical).abs() < 2.0e-7);
        }
    }

    #[test]
    fn pbe_water_bse_tda_singlet_gradient_matches_finite_differences() {
        let (mut molecule, reference) = pbe_water(&WATER_ANGSTROM);
        let mut options = bse_options(true);
        options.gw.g0w0.quasiparticle = tight_quasiparticle(QuasiparticleSolver::Linearised);
        let analytic = closed_shell_kohn_sham_bse_gradient(
            &mut molecule,
            &reference,
            &rks_options(),
            PBE,
            &options,
            GwIntegralSource::Exact,
            BseSpin::Singlet,
            0,
            &GwGradientOptions::default(),
        )
        .unwrap();
        let value = |result: &RksResult| {
            let mut molecule = Molecule::new(&water_xyz(&WATER_ANGSTROM)).basis("cc-pvdz");
            let bse = crate::correlation::bse::closed_shell_kohn_sham_bse_tda(
                &mut molecule,
                result,
                &options,
            )
            .unwrap();
            bse.singlet.unwrap().excitations[0]
        };
        for (atom, axis) in CHECKED {
            let numerical = pbe_difference(atom, axis, value);
            let found = analytic.gradient[atom][axis];
            eprintln!(
                "BSE@G0W0@PBE atom {atom} axis {axis}: analytic {found:.10e} fd \
                 {numerical:.10e} diff {:.2e}",
                found - numerical
            );
            assert!((found - numerical).abs() < 2.0e-7);
        }
    }
}

#[cfg(feature = "libxc")]
#[test]
#[ignore]
fn pbe_bse_diagnostic() {
    use crate::correlation::dft::functionals::LibxcGgaPair;
    use crate::correlation::dft::{restricted_kohn_sham_gga, DftTwoElectronMode, GridPruning, MolecularGridOptions, RksOptions};
    let opts = RksOptions {
        two_electron_mode: DftTwoElectronMode::Exact,
        energy_tolerance: 1.0e-13,
        density_tolerance: 1.0e-11,
        orbital_gradient_tolerance: 1.0e-12,
        grid_response: true,
        verbosity: 0,
        grid: MolecularGridOptions { radial_points: 75, angular_points: 302, pruning: GridPruning::None, weight_cutoff: 0.0, ..MolecularGridOptions::default() },
        ..RksOptions::default()
    };
    let run = |step: f64| {
        let mut molecule = Molecule::new(&water_xyz(&displaced(0, 2, step))).basis("cc-pvdz");
        let r = restricted_kohn_sham_gga(&mut molecule, &opts, LibxcGgaPair::new("GGA_X_PBE", "GGA_C_PBE").unwrap(), "PBE").unwrap();
        let options = bse_options(true);
        let gw = r.closed_shell_g0w0(&options.gw).unwrap();
        let bse = crate::correlation::bse::closed_shell_kohn_sham_bse_tda(&mut molecule, &r, &options).unwrap();
        (bse.singlet.unwrap().excitations[0], gw.quasiparticle.renormalisation.clone(), gw.quasiparticle.iterations.clone())
    };
    let (e0, z, it) = run(0.0);
    eprintln!("Z {:?}", z.iter().map(|v| (v * 1000.0).round() / 1000.0).collect::<Vec<_>>());
    eprintln!("iterations {it:?} e0 {e0}");
    for step in [1e-3, 3e-4, 1e-4, 3e-5] {
        let (p, zp, _) = run(step);
        let (m, zm, _) = run(-step);
        let dz: f64 = zp.iter().zip(&zm).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        eprintln!("step {step:e}: fd {:.10e}  max|dZ| {dz:.3e}", (p - m) / (2.0 * step));
    }
}

// ---------------------------------------------------------------------------
// Factorised integrals: RI and pivoted Cholesky.
// ---------------------------------------------------------------------------

mod factorised {
    use super::*;
    use crate::correlation::bse::closed_shell_bse_tda_fitted;
    use crate::correlation::gw::closed_shell_g0w0_fitted;
    use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
    use crate::integrals::cholesky_eri::full_pivoted::cholesky_from_packed;
    use crate::integrals::cholesky_eri::CholeskyFactors;
    use crate::integrals::ri_jk::InCoreRiJk;
    use crate::molecule_integrals::PackedAoEri;
    use ndarray::Array2;

    const AUXILIARY: &str = "cc-pvdz-rifit";

    fn provider(molecule: &Molecule) -> InCoreRiJk {
        InCoreRiJk::new(molecule, AUXILIARY, RhfBasisRepresentation::default()).unwrap()
    }

    fn ri_difference<F: Fn(&Molecule, &RhfResult) -> f64>(atom: usize, axis: usize, value: F) -> f64 {
        let (plus_molecule, plus) = water(&displaced(atom, axis, STEP_BOHR));
        let (minus_molecule, minus) = water(&displaced(atom, axis, -STEP_BOHR));
        (value(&plus_molecule, &plus) - value(&minus_molecule, &minus)) / (2.0 * STEP_BOHR)
    }

    fn report(label: &str, atom: usize, axis: usize, found: f64, numerical: f64) {
        eprintln!(
            "{label} atom {atom} axis {axis}: analytic {found:.10e} fd {numerical:.10e} diff {:.2e}",
            found - numerical
        );
        assert!(
            (found - numerical).abs() < 3.0e-7,
            "{label}: analytic {found:.10e}, finite difference {numerical:.10e}"
        );
    }

    #[test]
    fn ri_g0w0_gradient_matches_finite_differences() {
        let (mut molecule, reference) = water(&WATER_ANGSTROM);
        let ri = provider(&molecule);
        let options = gw_options(QuasiparticleSolver::Newton, 0);
        let homo = reference.occupied_orbitals - 1;
        let mut seed = vec![0.0; reference.orbital_energies.len()];
        seed[homo] = 1.0;
        seed[homo + 1] = -0.4;
        let analytic = closed_shell_g0w0_gradient(
            &mut molecule,
            &reference,
            &options,
            GwIntegralSource::Ri(&ri),
            &seed,
            &GwGradientOptions::default(),
        )
        .unwrap();
        let value = |molecule: &Molecule, result: &RhfResult| {
            let gw = closed_shell_g0w0_fitted(result, &provider(molecule), &options).unwrap();
            gw.quasiparticle.energies[homo] - 0.4 * gw.quasiparticle.energies[homo + 1]
        };
        let production = value(&molecule, &reference);
        assert!((production - analytic.objective).abs() < 1.0e-10, "RI forward mismatch");
        for (atom, axis) in CHECKED {
            let numerical = ri_difference(atom, axis, value);
            report("RI G0W0@HF", atom, axis, analytic.gradient[atom][axis], numerical);
        }
    }

    #[test]
    fn ri_bse_tda_gradient_matches_finite_differences() {
        let (mut molecule, reference) = water(&WATER_ANGSTROM);
        let ri = provider(&molecule);
        let options = bse_options(true);
        let analytic = super::super::closed_shell_bse_gradient(
            &mut molecule,
            &reference,
            &options,
            GwIntegralSource::Ri(&ri),
            BseSpin::Singlet,
            0,
            &GwGradientOptions::default(),
        )
        .unwrap();
        let value = |molecule: &Molecule, result: &RhfResult| {
            let mut copy = molecule.clone();
            let bse =
                closed_shell_bse_tda_fitted(&mut copy, result, &provider(molecule), &options).unwrap();
            bse.singlet.unwrap().excitations[0]
        };
        let production = value(&molecule, &reference);
        assert!(
            (production - analytic.excitation_energy).abs() < 1.0e-10,
            "RI BSE forward mismatch"
        );
        for (atom, axis) in CHECKED {
            let numerical = ri_difference(atom, axis, value);
            report("RI BSE@G0W0@HF", atom, axis, analytic.gradient[atom][axis], numerical);
        }
    }

    /// Cholesky vectors on a given pivot list: `B = A_P L^-T`, `A_P = (pair|P)`.
    fn cholesky_on_pivots(packed: &PackedAoEri, pivots: &[usize], threshold: f64) -> CholeskyFactors {
        let n_ao = packed.number_of_aos();
        let n_pair = n_ao * (n_ao + 1) / 2;
        let m = pivots.len();
        let mut columns = Array2::<f64>::zeros((n_pair, m));
        let mut row = vec![0.0; n_pair];
        for (k, &pivot) in pivots.iter().enumerate() {
            packed.unpack_pair_row_into(pivot, &mut row);
            for p in 0..n_pair {
                columns[(p, k)] = row[p];
            }
        }
        let mut lower = Array2::<f64>::zeros((m, m));
        for i in 0..m {
            for j in 0..=i {
                let mut value = columns[(pivots[i], j)];
                for k in 0..j {
                    value -= lower[(i, k)] * lower[(j, k)];
                }
                lower[(i, j)] = if i == j { value.sqrt() } else { value / lower[(j, j)] };
            }
        }
        let mut vectors = Array2::<f64>::zeros((n_pair, m));
        for p in 0..n_pair {
            for k in 0..m {
                let mut value = columns[(p, k)];
                for j in 0..k {
                    value -= vectors[(p, j)] * lower[(k, j)];
                }
                vectors[(p, k)] = value / lower[(k, k)];
            }
        }
        CholeskyFactors {
            number_of_aos: n_ao,
            vectors,
            threshold,
            pivots: pivots.to_vec(),
            auxiliary_basis: None,
        }
    }

    const CHOLESKY_THRESHOLD: f64 = 1.0e-5;

    fn reference_pivots() -> Vec<usize> {
        let (_, reference) = water(&WATER_ANGSTROM);
        let packed = reference.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
        cholesky_from_packed(packed, CHOLESKY_THRESHOLD, 4000).unwrap().pivots
    }

    #[test]
    fn cholesky_forward_converges_to_the_exact_integrals() {
        let (_, reference) = water(&WATER_ANGSTROM);
        let packed = reference.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
        let options = gw_options(QuasiparticleSolver::Newton, 0);
        let homo = reference.occupied_orbitals - 1;
        let exact = reference.closed_shell_g0w0(&options).unwrap().quasiparticle.energies[homo];
        let mut seed = vec![0.0; reference.orbital_energies.len()];
        seed[homo] = 1.0;
        for threshold in [1.0e-4, 1.0e-6, 1.0e-8] {
            let factors = cholesky_from_packed(packed, threshold, 4000).unwrap();
            let (mut molecule, _) = water(&WATER_ANGSTROM);
            let result = closed_shell_g0w0_gradient(
                &mut molecule,
                &reference,
                &options,
                GwIntegralSource::Cholesky(&factors),
                &seed,
                &GwGradientOptions::default(),
            )
            .unwrap();
            let error = (result.objective - exact).abs();
            eprintln!("Cholesky {threshold:e}: rank {} HOMO error {error:.3e} Eh", factors.rank());
            assert!(error < 10.0 * threshold, "Cholesky {threshold:e}: HOMO error {error:.3e}");
        }
    }

    fn cholesky_check<F>(label: &str, analytic_and_value: F)
    where
        F: Fn(&mut Molecule, &RhfResult, &CholeskyFactors) -> (Vec<[f64; 3]>, f64),
    {
        let pivots = reference_pivots();
        let at = |coordinates: &[[f64; 3]; 3]| {
            let (mut molecule, reference) = water(coordinates);
            let packed = reference.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
            let factors = cholesky_on_pivots(packed, &pivots, CHOLESKY_THRESHOLD);
            analytic_and_value(&mut molecule, &reference, &factors)
        };
        let (gradient, _) = at(&WATER_ANGSTROM);
        for (atom, axis) in CHECKED {
            let (_, plus) = at(&displaced(atom, axis, STEP_BOHR));
            let (_, minus) = at(&displaced(atom, axis, -STEP_BOHR));
            report(label, atom, axis, gradient[atom][axis], (plus - minus) / (2.0 * STEP_BOHR));
        }
    }

    #[test]
    fn cholesky_g0w0_gradient_matches_fixed_pivot_finite_differences() {
        let options = gw_options(QuasiparticleSolver::Newton, 0);
        cholesky_check("Cholesky G0W0@HF", |molecule, reference, factors| {
            let homo = reference.occupied_orbitals - 1;
            let mut seed = vec![0.0; reference.orbital_energies.len()];
            seed[homo] = 1.0;
            seed[homo + 1] = -0.4;
            let result = closed_shell_g0w0_gradient(
                molecule,
                reference,
                &options,
                GwIntegralSource::Cholesky(factors),
                &seed,
                &GwGradientOptions::default(),
            )
            .unwrap();
            (result.gradient, result.objective)
        });
    }

    #[test]
    fn cholesky_full_bse_gradient_matches_fixed_pivot_finite_differences() {
        let options = bse_options(false);
        cholesky_check("Cholesky full BSE@G0W0@HF", |molecule, reference, factors| {
            let result = super::super::closed_shell_bse_gradient(
                molecule,
                reference,
                &options,
                GwIntegralSource::Cholesky(factors),
                BseSpin::Singlet,
                0,
                &GwGradientOptions::default(),
            )
            .unwrap();
            (result.gradient, result.excitation_energy)
        });
    }
}

// ---------------------------------------------------------------------------
// evGW, nuclear gradients.
// ---------------------------------------------------------------------------

mod self_consistent {
    use super::*;
    use crate::correlation::gw::closed_shell_evgw;

    fn evgw_gw_options() -> GwOptions {
        let mut options = gw_options(QuasiparticleSolver::Newton, 0);
        options.frozen_virtual = BSE_FROZEN_VIRTUALS;
        options
    }

    fn check(frozen_screening: bool) {
        let (mut molecule, reference) = water(&WATER_ANGSTROM);
        let options = evgw_gw_options();
        let evgw = tight_evgw(frozen_screening);
        let green = reference.orbital_energies.len() - BSE_FROZEN_VIRTUALS;
        let homo = reference.occupied_orbitals - 1;
        let mut seed = vec![0.0; green];
        seed[homo] = 1.0;
        seed[homo + 1] = -0.4;
        let analytic = super::super::closed_shell_evgw_gradient(
            &mut molecule,
            &reference,
            &options,
            &evgw,
            GwIntegralSource::Exact,
            &seed,
            &GwGradientOptions::default(),
        )
        .unwrap();
        let value = |result: &RhfResult| {
            let gw = closed_shell_evgw(result, &options, &evgw).unwrap();
            let e = &gw.g0w0.quasiparticle.energies;
            e[homo] - 0.4 * e[homo + 1]
        };
        let (_, same) = water(&WATER_ANGSTROM);
        assert!((value(&same) - analytic.objective).abs() < 1.0e-9, "evGW forward mismatch");
        for (atom, axis) in CHECKED {
            let numerical = finite_difference(atom, axis, value);
            let found = analytic.gradient[atom][axis];
            eprintln!(
                "evGW frozen={frozen_screening} atom {atom} axis {axis}: analytic {found:.10e} fd \
                 {numerical:.10e} diff {:.2e}",
                found - numerical
            );
            assert!((found - numerical).abs() < 3.0e-7);
        }
    }

    #[test]
    fn water_evgw_gradient_matches_finite_differences() {
        check(false);
    }

    #[test]
    fn water_evgw0_gradient_matches_finite_differences() {
        check(true);
    }

    #[test]
    fn water_bse_at_evgw_gradient_matches_finite_differences() {
        let (mut molecule, reference) = water(&WATER_ANGSTROM);
        let mut options = bse_options(true);
        options.self_consistency = Some(tight_evgw(false));
        let analytic = super::super::closed_shell_bse_gradient(
            &mut molecule,
            &reference,
            &options,
            GwIntegralSource::Exact,
            BseSpin::Singlet,
            0,
            &GwGradientOptions::default(),
        )
        .unwrap();
        let value = |result: &RhfResult| {
            let mut molecule = Molecule::new(&water_xyz(&WATER_ANGSTROM)).basis("cc-pvdz");
            let bse = closed_shell_bse_tda(&mut molecule, result, &options).unwrap();
            bse.singlet.unwrap().excitations[0]
        };
        let (_, same) = water(&WATER_ANGSTROM);
        assert!(
            (value(&same) - analytic.excitation_energy).abs() < 1.0e-9,
            "BSE@evGW forward mismatch"
        );
        for (atom, axis) in CHECKED {
            let numerical = finite_difference(atom, axis, value);
            let found = analytic.gradient[atom][axis];
            eprintln!(
                "BSE@evGW atom {atom} axis {axis}: analytic {found:.10e} fd {numerical:.10e} diff \
                 {:.2e}",
                found - numerical
            );
            assert!((found - numerical).abs() < 3.0e-7);
        }
    }
}

// ---------------------------------------------------------------------------
// Contour deformation (RI).
// ---------------------------------------------------------------------------

mod contour_deformation {
    use super::*;
    use crate::correlation::gw::{closed_shell_g0w0_contour, ImaginaryQuadratureOptions};
    use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
    use crate::integrals::ri_jk::InCoreRiJk;

    fn provider(molecule: &Molecule) -> InCoreRiJk {
        InCoreRiJk::new(molecule, "cc-pvdz-rifit", RhfBasisRepresentation::default()).unwrap()
    }

    #[test]
    fn contour_g0w0_gradient_matches_finite_differences() {
        let (mut molecule, reference) = water(&WATER_ANGSTROM);
        let ri = provider(&molecule);
        let options = gw_options(QuasiparticleSolver::Newton, 0);
        // The default 48 points. Before the static subtraction this rule gave
        // quadrature-induced roots near the residue discontinuities (water/
        // cc-pVDZ valence: Z ~ -0.006, HOMO 45 mEh off); with it, contour and
        // spectral agree to 1e-13 here.
        let quadrature = ImaginaryQuadratureOptions::default();
        let homo = reference.occupied_orbitals - 1;
        let mut seed = vec![0.0; reference.orbital_energies.len()];
        seed[homo] = 1.0;
        seed[homo + 1] = -0.4;
        // The spectral RI gradient of the same G0W0: contour deformation with
        // a converged quadrature must reproduce it.
        let spectral = closed_shell_g0w0_gradient(
            &mut molecule.clone(),
            &reference,
            &options,
            GwIntegralSource::Ri(&ri),
            &seed,
            &GwGradientOptions::default(),
        )
        .unwrap();
        let analytic = super::super::closed_shell_g0w0_contour_gradient(
            &mut molecule,
            &reference,
            &ri,
            &options,
            &quadrature,
            &seed,
            &GwGradientOptions::default(),
        )
        .unwrap();
        let value = |coordinates: &[[f64; 3]; 3]| {
            let (molecule, result) = water(coordinates);
            let gw = closed_shell_g0w0_contour(&result, &provider(&molecule), &options, &quadrature)
                .unwrap();
            gw.quasiparticle.energies[homo] - 0.4 * gw.quasiparticle.energies[homo + 1]
        };
        let production = value(&WATER_ANGSTROM);
        assert!((production - analytic.objective).abs() < 1.0e-10, "contour forward mismatch");
        for atom in 0..3 {
            for axis in 0..3 {
                let difference = analytic.gradient[atom][axis] - spectral.gradient[atom][axis];
                eprintln!("contour vs spectral atom {atom} axis {axis}: {difference:.2e}");
                assert!(difference.abs() < 1.0e-8, "contour and spectral gradients differ");
            }
        }
        for (atom, axis) in CHECKED {
            let numerical = (value(&displaced(atom, axis, STEP_BOHR))
                - value(&displaced(atom, axis, -STEP_BOHR)))
                / (2.0 * STEP_BOHR);
            let found = analytic.gradient[atom][axis];
            eprintln!(
                "contour G0W0@HF atom {atom} axis {axis}: analytic {found:.10e} fd \
                 {numerical:.10e} diff {:.2e}",
                found - numerical
            );
            assert!((found - numerical).abs() < 3.0e-7);
        }
    }
}

#[test]
#[ignore]
fn contour_versus_spectral_diagnostic() {
    use crate::correlation::gw::{closed_shell_g0w0_contour, closed_shell_g0w0_fitted, ImaginaryQuadratureOptions};
    use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
    use crate::integrals::ri_jk::InCoreRiJk;
    let (molecule, reference) = water(&WATER_ANGSTROM);
    let ri = InCoreRiJk::new(&molecule, "cc-pvdz-rifit", RhfBasisRepresentation::default()).unwrap();
    let options = gw_options(QuasiparticleSolver::Newton, 0);
    let spectral = closed_shell_g0w0_fitted(&reference, &ri, &options).unwrap();
    for points in [48, 96, 200] {
        let contour = closed_shell_g0w0_contour(&reference, &ri, &options, &ImaginaryQuadratureOptions { points, scale: 1.0 }).unwrap();
        let homo = reference.occupied_orbitals - 1;
        eprintln!("points {points}");
        for p in 0..reference.orbital_energies.len().min(12) {
            eprintln!("  orbital {p}: spectral {:.8} contour {:.8} diff {:.2e}  Z {:.3}/{:.3} {}", spectral.quasiparticle.energies[p], contour.quasiparticle.energies[p],
                contour.quasiparticle.energies[p]-spectral.quasiparticle.energies[p], spectral.quasiparticle.renormalisation[p], contour.quasiparticle.renormalisation[p], if p==homo {"HOMO"} else {""});
        }
    }
}

// ---------------------------------------------------------------------------
// Direct-RPA total energy: E_EXX + E_c^dRPA (plasmon formula).
// ---------------------------------------------------------------------------

mod rpa {
    use super::*;
    use super::super::rpa::{closed_shell_rpa_gradient, with_nuclear_repulsion};
    use crate::correlation::gw::{restricted_hartree_fock_drpa, DirectRpaIntegrals, DirectRpaOptions};
    use crate::hamiltonian::hartree_fock::{restricted_hartree_fock_gradient, RhfBasisRepresentation};
    use crate::integrals::ri_jk::InCoreRiJk;

    const FROZEN_CORE: usize = 1;
    const AUXILIARY: &str = "cc-pvdz-rifit";

    fn window() -> GwOptions {
        GwOptions { frozen_core: FROZEN_CORE, ..GwOptions::default() }
    }

    fn production(result: &RhfResult, provider: Option<&InCoreRiJk>) -> f64 {
        let options = DirectRpaOptions { frozen_core: FROZEN_CORE, ..DirectRpaOptions::default() };
        let integrals = match provider {
            Some(provider) => DirectRpaIntegrals::Fitted(provider),
            None => DirectRpaIntegrals::Exact(result.packed_ao_electron_repulsion_integrals.as_ref().unwrap()),
        };
        restricted_hartree_fock_drpa(result, integrals, &options).unwrap().total()
    }

    fn check(label: &str, atom: usize, axis: usize, analytic: f64, numerical: f64) {
        eprintln!(
            "{label} atom {atom} axis {axis}: analytic {analytic:.10e} fd {numerical:.10e} diff {:.2e}",
            analytic - numerical
        );
        assert!(
            (analytic - numerical).abs() < 3.0e-7,
            "{label}: analytic {analytic:.10e}, finite difference {numerical:.10e}"
        );
    }

    /// `E_EXX[D]` on an RHF reference is the SCF energy, so the exchange-only
    /// adjoint alone must reproduce the RHF gradient.
    #[test]
    fn exchange_only_energy_on_hartree_fock_is_the_scf_gradient() {
        let (mut molecule, reference) = water(&WATER_ANGSTROM);
        let mut adjoint = MolecularOrbitalAdjoint::zeros(reference.orbital_energies.len());
        adjoint.exchange_only_energy = 1.0;
        let relaxed =
            rhf_relaxed_gradient(&mut molecule, &reference, &adjoint, &GwGradientOptions::default()).unwrap();
        let total = with_nuclear_repulsion(&molecule, relaxed.gradient).unwrap();
        let scf = restricted_hartree_fock_gradient(&mut molecule.clone(), &tight_rhf()).unwrap();
        for atom in 0..3 {
            for axis in 0..3 {
                let difference = total[atom][axis] - scf.gradient[atom][axis];
                eprintln!("E_EXX@HF atom {atom} axis {axis}: {:.10e} vs {:.10e}", total[atom][axis], scf.gradient[atom][axis]);
                assert!(difference.abs() < 1.0e-8, "E_EXX@HF gradient differs by {difference:.3e}");
            }
        }
    }

    #[test]
    fn drpa_at_hartree_fock_gradient_matches_finite_differences() {
        let (mut molecule, reference) = water(&WATER_ANGSTROM);
        let analytic = closed_shell_rpa_gradient(
            &mut molecule,
            &reference,
            &window(),
            GwIntegralSource::Exact,
            &GwGradientOptions::default(),
        )
        .unwrap();
        let energy = production(&reference, None);
        assert!((energy - analytic.total_energy).abs() < 1.0e-10, "dRPA energy mismatch");
        for (atom, axis) in CHECKED {
            let numerical = finite_difference(atom, axis, |result| production(result, None));
            check("dRPA@HF", atom, axis, analytic.gradient[atom][axis], numerical);
        }
    }

    #[test]
    fn ri_drpa_at_hartree_fock_gradient_matches_finite_differences() {
        let provider =
            |molecule: &Molecule| InCoreRiJk::new(molecule, AUXILIARY, RhfBasisRepresentation::default()).unwrap();
        let (mut molecule, reference) = water(&WATER_ANGSTROM);
        let ri = provider(&molecule);
        let analytic = closed_shell_rpa_gradient(
            &mut molecule,
            &reference,
            &window(),
            GwIntegralSource::Ri(&ri),
            &GwGradientOptions::default(),
        )
        .unwrap();
        let energy = production(&reference, Some(&ri));
        assert!((energy - analytic.total_energy).abs() < 1.0e-10, "RI dRPA energy mismatch");
        for (atom, axis) in CHECKED {
            let (plus_molecule, plus) = water(&displaced(atom, axis, STEP_BOHR));
            let (minus_molecule, minus) = water(&displaced(atom, axis, -STEP_BOHR));
            let numerical = (production(&plus, Some(&provider(&plus_molecule)))
                - production(&minus, Some(&provider(&minus_molecule))))
                / (2.0 * STEP_BOHR);
            check("RI dRPA@HF", atom, axis, analytic.gradient[atom][axis], numerical);
        }
    }

    #[cfg(feature = "libxc")]
    #[test]
    fn drpa_at_pbe_gradient_matches_finite_differences() {
        use super::kohn_sham::{pbe_difference, pbe_water, rks_options, PBE};
        use crate::correlation::gw::{closed_shell_kohn_sham_rpa_gradient, restricted_kohn_sham_drpa};
        let energy = |result: &crate::correlation::dft::RksResult| {
            let options = DirectRpaOptions { frozen_core: FROZEN_CORE, ..DirectRpaOptions::default() };
            let eris = result.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
            restricted_kohn_sham_drpa(result, DirectRpaIntegrals::Exact(eris), &options).unwrap().total()
        };
        let (mut molecule, reference) = pbe_water(&WATER_ANGSTROM);
        let analytic = closed_shell_kohn_sham_rpa_gradient(
            &mut molecule,
            &reference,
            &rks_options(),
            PBE,
            &window(),
            GwIntegralSource::Exact,
            &GwGradientOptions::default(),
        )
        .unwrap();
        assert!((energy(&reference) - analytic.total_energy).abs() < 1.0e-10, "RPA@PBE energy mismatch");
        for (atom, axis) in CHECKED {
            let numerical = pbe_difference(atom, axis, energy);
            check("dRPA@PBE", atom, axis, analytic.gradient[atom][axis], numerical);
        }
    }
}

#[cfg(feature = "libxc")]
#[path = "cbse_tests.rs"]
mod cbse_force_checks;
