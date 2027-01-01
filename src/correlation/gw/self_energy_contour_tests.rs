//! Stage 2 against Stage 1.
//!
//! The two compute the same `Sig_c` by entirely different routes: one sums
//! over an explicitly diagonalised particle-hole spectrum, the other
//! integrates `W` on the imaginary axis and adds the residues of the poles
//! crossed. They share the reference and the integrals and nothing else -- no
//! intermediate of one appears in the other.
//!
//! That makes agreement between them a genuine cross-check rather than a
//! consistency condition, and it is the only one available: Stage 2 has no
//! external reference, because QuAcK's GW is spectral and MolGW's contour
//! deformation could not be run here (its four-centre path is broken against
//! libint2 2.13, and its RI path fits a different basis).
//!
//! Both sides are driven from the **fitted** integrals. Using the exact ones
//! for Stage 1 would fold the auxiliary-basis error into the comparison and
//! make a real disagreement indistinguishable from a fitting difference.

use ndarray::Array2;

use super::excitation_density::excitation_density;
use super::imaginary_quadrature::{ImaginaryQuadrature, ImaginaryQuadratureOptions};
use super::integrals_ri::FittedGwIntegrals;
use super::orbital_window::OrbitalWindow;
use super::restricted_driver::{reference_from_restricted_hartree_fock, GwOptions};
use super::screening::{direct_rpa_screening, ScreeningOptions};
use super::screening_imaginary::{spectral_diagonal_in_pairs, ImaginaryAxisScreening};
use super::self_energy::{FrequencyDependentSelfEnergy, SpectralSelfEnergy, DEFAULT_BROADENING};
use super::self_energy_contour::ContourDeformationSelfEnergy;
use crate::correlation::ri_mp2::factors::transform_three_center_block;
use crate::hamiltonian::hartree_fock::{RhfBasisRepresentation, RhfOptions, RhfResult};
use crate::integrals::ri_jk::InCoreRiJk;
use crate::molecule::Molecule;
use crate::numeric::memory::default_max_memory_mb;

const AUXILIARY: &str = "cc-pvdz-rifit";

fn water() -> (Molecule, RhfResult) {
    let mut molecule = Molecule::new(
        "3

O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
",
    )
    .charge(0)
    .multi(1)
    .basis("cc-pvdz");
    let rhf = molecule
        .hartree_fock_closed_shell(&RhfOptions {
            energy_tolerance: 1.0e-12,
            density_tolerance: 1.0e-10,
            verbosity: 0,
            ..RhfOptions::default()
        })
        .expect("water/cc-pVDZ Hartree-Fock must converge");
    (molecule, rhf)
}

/// The whitened three-index block over every active orbital pair.
fn pair_factors(
    provider: &InCoreRiJk,
    coefficients: &Array2<f64>,
    window: &OrbitalWindow,
) -> Array2<f64> {
    let orbitals: Vec<usize> = window.active_orbitals().collect();
    let raw = transform_three_center_block(
        &provider.three_center,
        coefficients,
        &orbitals,
        &orbitals,
        default_max_memory_mb(),
    )
    .unwrap();
    provider.metric.whiten_rows(&raw).unwrap()
}

struct Fixture {
    provider: InCoreRiJk,
    reference: super::reference::GwReference,
    window: OrbitalWindow,
}

fn fixture() -> (Fixture, RhfResult) {
    let (molecule, rhf) = water();
    let provider = InCoreRiJk::new(&molecule, AUXILIARY, RhfBasisRepresentation::default())
        .expect("the cc-pVDZ correlation-fitting basis must be available");
    let reference = reference_from_restricted_hartree_fock(&rhf).unwrap();
    let window = OrbitalWindow::all_electron(rhf.occupied_orbitals, reference.orbitals()).unwrap();
    (
        Fixture {
            provider,
            reference,
            window,
        },
        rhf,
    )
}

/// The screened interaction itself, before any self-energy is built.
///
/// `W~_q(i w)` from the auxiliary-basis construction against the same quantity
/// rebuilt from Stage 1's excitation energies and densities. This isolates the
/// screening from the contour assembly: if the full comparison below ever
/// fails, this says which half is at fault.
#[test]
fn the_imaginary_axis_screening_matches_its_spectral_form() {
    let (fixture, _) = fixture();
    let integrals = FittedGwIntegrals::new(
        &fixture.provider,
        &fixture.reference,
        [fixture.window.clone(), fixture.window.clone()],
    )
    .unwrap();
    let energies = &fixture.reference.orbital_energies[0];
    let spectrum = direct_rpa_screening(
        &integrals,
        energies,
        &fixture.window,
        0,
        &ScreeningOptions::default(),
    )
    .unwrap();
    let density =
        excitation_density(&integrals, &fixture.window, &spectrum.x_plus_y, 0).unwrap();

    let screening = ImaginaryAxisScreening::new(
        &fixture.provider,
        &fixture.reference,
        &[fixture.window.clone(), fixture.window.clone()],
    )
    .unwrap();
    let factors = pair_factors(
        &fixture.provider,
        &fixture.reference.coefficients[0],
        &fixture.window,
    );
    let orbitals = fixture.window.active_orbital_count();

    for orbital in [0usize, 4, 5, 10] {
        let rows = factors
            .slice(ndarray::s![orbital * orbitals..(orbital + 1) * orbitals, ..])
            .to_owned();
        for frequency in [0.0, 0.3, 1.0, 5.0] {
            let fitted = screening.diagonal_in_pairs(&rows, frequency).unwrap();
            let spectral = spectral_diagonal_in_pairs(
                &density,
                &spectrum.excitations,
                orbital,
                frequency,
            );
            for q in 0..orbitals {
                assert!(
                    (fitted[q] - spectral[q]).abs() < 1.0e-8,
                    "orbital {orbital}, q = {q}, w = {frequency}: the auxiliary-basis W is \
                     {} but the spectral form gives {}",
                    fitted[q],
                    spectral[q]
                );
            }
        }
    }
}

/// The self-energies themselves, at the mean-field energies.
#[test]
fn contour_deformation_reproduces_the_spectral_self_energy() {
    let (fixture, _) = fixture();
    let energies = &fixture.reference.orbital_energies[0];

    // Stage 1, on the fitted integrals.
    let integrals = FittedGwIntegrals::new(
        &fixture.provider,
        &fixture.reference,
        [fixture.window.clone(), fixture.window.clone()],
    )
    .unwrap();
    let spectrum = direct_rpa_screening(
        &integrals,
        energies,
        &fixture.window,
        0,
        &ScreeningOptions::default(),
    )
    .unwrap();
    let density =
        excitation_density(&integrals, &fixture.window, &spectrum.x_plus_y, 0).unwrap();
    let spectral = SpectralSelfEnergy::new(
        energies,
        &fixture.window,
        &spectrum.excitations,
        &density,
        DEFAULT_BROADENING,
    )
    .unwrap();

    // Stage 2, from the same fitting domain.
    let screening = ImaginaryAxisScreening::new(
        &fixture.provider,
        &fixture.reference,
        &[fixture.window.clone(), fixture.window.clone()],
    )
    .unwrap();
    let quadrature = ImaginaryQuadrature::new(&ImaginaryQuadratureOptions {
        points: 96,
        scale: 1.0,
    })
    .unwrap();
    let factors = pair_factors(
        &fixture.provider,
        &fixture.reference.coefficients[0],
        &fixture.window,
    );
    let contour = ContourDeformationSelfEnergy::new(
        &screening,
        &quadrature,
        energies,
        &fixture.window,
        factors,
        DEFAULT_BROADENING,
    )
    .unwrap();

    let mut largest = 0.0f64;
    for orbital in 0..fixture.window.active_orbital_count() {
        let frequency = spectral.mean_field_energy(orbital);
        let ours = contour.correlation(orbital, frequency);
        let theirs = spectral.correlation(orbital, frequency);
        assert!(
            ours.is_finite(),
            "orbital {orbital}: the contour self-energy is not finite"
        );
        let difference = (ours - theirs).abs();
        largest = largest.max(difference);
        assert!(
            difference < 1.0e-5,
            "orbital {orbital}: contour deformation gives {ours:.9} Eh, the spectral sum \
             {theirs:.9} Eh"
        );
    }
    // And it is genuinely being computed, not trivially zero on both sides.
    assert!(
        largest > 0.0,
        "the two routes agree bit for bit, which would mean one is not being evaluated"
    );
}

/// Away from the mean-field energies too, where a different set of poles is
/// crossed.
///
/// The residue term changes discontinuously as `w` sweeps past an orbital
/// energy. Testing only at `w = eps_p` would sample one side of every such
/// boundary; these frequencies straddle several.
#[test]
fn the_two_routes_agree_away_from_the_orbital_energies() {
    let (fixture, _) = fixture();
    let energies = &fixture.reference.orbital_energies[0];
    let integrals = FittedGwIntegrals::new(
        &fixture.provider,
        &fixture.reference,
        [fixture.window.clone(), fixture.window.clone()],
    )
    .unwrap();
    let spectrum = direct_rpa_screening(
        &integrals,
        energies,
        &fixture.window,
        0,
        &ScreeningOptions::default(),
    )
    .unwrap();
    let density =
        excitation_density(&integrals, &fixture.window, &spectrum.x_plus_y, 0).unwrap();
    let spectral = SpectralSelfEnergy::new(
        energies,
        &fixture.window,
        &spectrum.excitations,
        &density,
        DEFAULT_BROADENING,
    )
    .unwrap();

    let screening = ImaginaryAxisScreening::new(
        &fixture.provider,
        &fixture.reference,
        &[fixture.window.clone(), fixture.window.clone()],
    )
    .unwrap();
    let quadrature = ImaginaryQuadrature::new(&ImaginaryQuadratureOptions {
        points: 96,
        scale: 1.0,
    })
    .unwrap();
    let factors = pair_factors(
        &fixture.provider,
        &fixture.reference.coefficients[0],
        &fixture.window,
    );
    let contour = ContourDeformationSelfEnergy::new(
        &screening,
        &quadrature,
        energies,
        &fixture.window,
        factors,
        DEFAULT_BROADENING,
    )
    .unwrap();

    let homo = fixture.window.active_occupied_count() - 1;
    for shift in [-0.30, -0.10, 0.05, 0.25, 0.60] {
        let frequency = energies[homo] + shift;
        let ours = contour.correlation(homo, frequency);
        let theirs = spectral.correlation(homo, frequency);
        assert!(
            (ours - theirs).abs() < 1.0e-5,
            "at w = eps_HOMO {shift:+.2}: contour gives {ours:.9} Eh, spectral {theirs:.9} Eh"
        );
    }
}

/// Dropping the residues must break the agreement.
///
/// Without this the test above could pass on an implementation that computed
/// only the imaginary-axis integral and happened to be close. It is not close:
/// the residues carry most of the self-energy for an occupied orbital.
#[test]
fn the_residues_are_not_a_small_correction() {
    let (fixture, _) = fixture();
    let energies = &fixture.reference.orbital_energies[0];
    let screening = ImaginaryAxisScreening::new(
        &fixture.provider,
        &fixture.reference,
        &[fixture.window.clone(), fixture.window.clone()],
    )
    .unwrap();
    let quadrature = ImaginaryQuadrature::new(&ImaginaryQuadratureOptions::default()).unwrap();
    let factors = pair_factors(
        &fixture.provider,
        &fixture.reference.coefficients[0],
        &fixture.window,
    );
    let contour = ContourDeformationSelfEnergy::new(
        &screening,
        &quadrature,
        energies,
        &fixture.window,
        factors,
        DEFAULT_BROADENING,
    )
    .unwrap();

    let homo = fixture.window.active_occupied_count() - 1;
    let frequency = energies[homo];
    let integral = contour.integral_part(homo, frequency);
    let residue = contour.residue_part(homo, frequency).unwrap();
    assert!(
        residue.abs() > 0.1 * integral.abs(),
        "the residue term is {residue:.9} Eh against an integral of {integral:.9} Eh, so this \
         test would not notice it being dropped"
    );
}

// ---------------------------------------------------------------------------
// The driver, end to end.
// ---------------------------------------------------------------------------

use super::g0w0::G0W0Options;
use super::g0w0_contour::closed_shell_g0w0_contour;
use super::quasiparticle::{QuasiparticleOptions, QuasiparticleSolver};
use super::restricted_driver::closed_shell_g0w0_fitted;

const HARTREE_TO_EV: f64 = 27.211_386_245_988;

fn driver_options() -> GwOptions {
    GwOptions {
        frozen_core: 0,
        frozen_virtual: 0,
        screening_frozen_core: None,
        screening_frozen_virtual: None,
        virtual_cutoff: None,
        screening_virtual_cutoff: None,
        g0w0: G0W0Options {
            retain_excitation_densities: false,
            quasiparticle: QuasiparticleOptions {
                solver: QuasiparticleSolver::Newton,
                ..QuasiparticleOptions::default()
            },
            ..G0W0Options::default()
        },
    }
}

/// The two stages must produce the same quasiparticle energies -- where the
/// quasiparticle energy is unique.
///
/// Stage 1 is compared on its *fitted* backend so that the only difference
/// between the two is the route to `Sig_c`, not the integrals.
///
/// # Why the orbitals are split by spectral weight
///
/// Some orbitals of this system have more than one solution of the
/// quasiparticle equation, and the two drivers' Newton iterations start from
/// slightly different linearised values and can land on different ones. On
/// water/cc-pVDZ orbital 15 has roots at 43.797 eV (`Z = 0.401`) and 44.071 eV
/// (`Z = 0.420`), both satisfying the *spectral* equation to better than
/// `5e-8` Eh. Requiring the two drivers to agree there would be requiring two
/// root finders to make the same arbitrary choice.
///
/// So orbitals with a well-defined quasiparticle -- `Z` above a half, which is
/// every occupied orbital and the low virtuals -- are compared directly. The
/// rest are held to the statement that actually means something: whatever the
/// contour driver returned is a solution of the spectral equation too.
///
/// The spectral-scan solver would remove the ambiguity by picking the heaviest
/// root, but it is not affordable on this path: each scan point needs `W` at
/// its own real frequency, and the real-frequency `W` is not cached.
#[test]
fn the_contour_driver_reproduces_the_spectral_driver() {
    let (molecule, rhf) = water();
    let provider = InCoreRiJk::new(&molecule, AUXILIARY, RhfBasisRepresentation::default())
        .unwrap();
    let options = driver_options();

    let spectral = closed_shell_g0w0_fitted(&rhf, &provider, &options).unwrap();
    let contour = closed_shell_g0w0_contour(
        &rhf,
        &provider,
        &options,
        &ImaginaryQuadratureOptions {
            points: 96,
            scale: 1.0,
        },
    )
    .unwrap();

    assert_eq!(contour.quadrature_points, 96);

    // The spectral self-energy, to check the ambiguous orbitals against.
    let fixture_reference = reference_from_restricted_hartree_fock(&rhf).unwrap();
    let window =
        OrbitalWindow::all_electron(rhf.occupied_orbitals, fixture_reference.orbitals()).unwrap();
    let integrals = FittedGwIntegrals::new(
        &provider,
        &fixture_reference,
        [window.clone(), window.clone()],
    )
    .unwrap();
    let energies = &fixture_reference.orbital_energies[0];
    let spectrum =
        direct_rpa_screening(&integrals, energies, &window, 0, &ScreeningOptions::default())
            .unwrap();
    let density = excitation_density(&integrals, &window, &spectrum.x_plus_y, 0).unwrap();
    let reference_self_energy = SpectralSelfEnergy::new(
        energies,
        &window,
        &spectrum.excitations,
        &density,
        DEFAULT_BROADENING,
    )
    .unwrap();

    let mut compared = 0usize;
    let mut cross_checked = 0usize;
    for orbital in 0..spectral.quasiparticle.energies.len() {
        let ours = contour.quasiparticle.energies[orbital];
        let theirs = spectral.quasiparticle.energies[orbital];
        let unique = spectral.quasiparticle.renormalisation[orbital] > 0.5;
        if unique {
            compared += 1;
            assert!(
                (ours - theirs).abs() * HARTREE_TO_EV < 1.0e-3,
                "orbital {orbital} (Z = {:.3}): contour gives {:.6} eV, the spectral route \
                 {:.6} eV",
                spectral.quasiparticle.renormalisation[orbital],
                ours * HARTREE_TO_EV,
                theirs * HARTREE_TO_EV
            );
        } else {
            cross_checked += 1;
            let residual = ours
                - reference_self_energy.mean_field_energy(orbital)
                - reference_self_energy.correlation(orbital, ours);
            // The tolerance follows from the quadrature rather than being
            // chosen. The two self-energies agree to about `1e-5` Eh, and a
            // root found on one of them, evaluated in the other, leaves a
            // residual of that difference amplified by `|1 - dSig/dw| = 1/Z`.
            // These are precisely the low-`Z` orbitals, so the amplification
            // is large: at `Z = 0.19` it is more than five.
            let weight = spectral.quasiparticle.renormalisation[orbital];
            let allowed = 1.0e-5 / weight.abs().max(0.05);
            assert!(
                residual.abs() < allowed,
                "orbital {orbital} (Z = {weight:.3}): the contour answer {:.6} eV is not a \
                 solution of the spectral equation; residual {residual:.3e} Eh exceeds the \
                 {allowed:.3e} Eh the quadrature allows at this weight",
                ours * HARTREE_TO_EV
            );
        }
    }
    assert!(
        compared > 10,
        "only {compared} orbitals had a unique quasiparticle; this test is not exercising much"
    );
    assert!(
        cross_checked > 0,
        "no orbital needed the root cross-check, so that branch is untested"
    );
    assert!(
        (contour.homo() - spectral.homo()).abs() * HARTREE_TO_EV < 1.0e-3,
        "the HOMO differs: {:.6} eV against {:.6} eV",
        contour.homo() * HARTREE_TO_EV,
        spectral.homo() * HARTREE_TO_EV
    );
    assert!((contour.gap() - spectral.gap()).abs() * HARTREE_TO_EV < 2.0e-3);
}

/// The adiabatic-connection correlation energy against the plasmon formula.
///
/// Two expressions for the same quantity: one an integral over imaginary
/// frequency of `ln det(1 - chi0)`, the other `(sum Om - tr A)/2` over the
/// explicitly diagonalised spectrum. They share only the reference.
#[test]
fn the_adiabatic_connection_energy_matches_the_plasmon_formula() {
    let (molecule, rhf) = water();
    let provider = InCoreRiJk::new(&molecule, AUXILIARY, RhfBasisRepresentation::default())
        .unwrap();
    let options = driver_options();

    let spectral = closed_shell_g0w0_fitted(&rhf, &provider, &options).unwrap();
    let contour = closed_shell_g0w0_contour(
        &rhf,
        &provider,
        &options,
        &ImaginaryQuadratureOptions {
            points: 128,
            scale: 1.0,
        },
    )
    .unwrap();

    assert!(
        contour.rpa_correlation_energy < 0.0,
        "the RPA correlation energy should be negative, got {}",
        contour.rpa_correlation_energy
    );
    assert!(
        (contour.rpa_correlation_energy - spectral.rpa_correlation_energy).abs() < 1.0e-4,
        "the adiabatic-connection energy is {:.9} Eh but the plasmon formula gives {:.9} Eh",
        contour.rpa_correlation_energy,
        spectral.rpa_correlation_energy
    );
}

/// Refining the quadrature must move the answer towards the spectral one.
///
/// This is what says the residual difference is quadrature error and not a
/// systematic disagreement: a wrong formula would not converge to the right
/// answer as points are added.
#[test]
fn refining_the_quadrature_converges_onto_the_spectral_answer() {
    let (molecule, rhf) = water();
    let provider = InCoreRiJk::new(&molecule, AUXILIARY, RhfBasisRepresentation::default())
        .unwrap();
    let options = driver_options();
    let spectral = closed_shell_g0w0_fitted(&rhf, &provider, &options).unwrap();

    let error = |points: usize| {
        let contour = closed_shell_g0w0_contour(
            &rhf,
            &provider,
            &options,
            &ImaginaryQuadratureOptions { points, scale: 1.0 },
        )
        .unwrap();
        (contour.homo() - spectral.homo()).abs() * HARTREE_TO_EV
    };

    let coarse = error(8);
    let fine = error(128);
    assert!(
        fine < coarse,
        "adding quadrature points did not help: {coarse:.3e} eV then {fine:.3e} eV"
    );
    assert!(
        fine < 1.0e-4,
        "a 128-point rule should reach a tenth of a millielectronvolt, got {fine:.3e} eV"
    );
}
