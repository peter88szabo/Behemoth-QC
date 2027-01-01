//! Same-size negative controls for the separated NAO SCF and gradient API.

use super::tests::{assemble, grid_options, pieces, scf_options};
use super::*;
use crate::correlation::dft::functionals::{Pbe, Svwn5};
use crate::integrals::nao_engine::{
    radial::RadialSpline,
    scf_dft::{restricted_kohn_sham_nao_with_coulomb, NaoCoulombMethod},
    tolerances::NaoTolerances,
    xc::{GgaModel, LdaModel, XcContribution},
};
use std::sync::Arc;

const H2: &str = "2
H2 generic orientation
H 0.13 -0.21 0.37
H 0.42 0.19 1.03
";

/// Perturb just one member of a converged H₂ input tuple. Every dimension
/// still fits, so a stale reference would otherwise return a plausible force.
#[test]
fn nao_gradient_rejects_stale_geometry_basis_quadrature_and_state() {
    let (centers, numbers, nuclei, orbitals, channels) = pieces(H2);
    let (basis, aux, grid) = assemble(&centers, &numbers, &orbitals, &channels);
    let model = GgaModel::pure(Pbe);
    let options = scf_options();
    let result = restricted_kohn_sham_nao_with_coulomb(
        &basis,
        &aux,
        &grid,
        &nuclei,
        2,
        &model,
        &options,
        NaoCoulombMethod::GlobalRi,
    )
    .unwrap();
    let check =
        |b: &NaoBasis,
         a: &MolecularAuxiliary,
         g: &NaoGrid,
         c: &[[f64; 3]],
         n: &[([f64; 3], f64)],
         r: &NaoRksResult,
         m: &dyn NaoXcModel,
         o: &NaoRhfOptions| { restricted_kohn_sham_gradient_nao(b, a, g, c, n, r, m, o) };
    // A real reconstruction with independent radial allocations is allowed.
    let (_, _, _, orbitals2, channels2) = pieces(H2);
    let (b2, a2, g2) = assemble(&centers, &numbers, &orbitals2, &channels2);
    let force = check(
        &b2,
        &a2,
        &g2,
        &centers,
        &nuclei,
        &result,
        &GgaModel::pure(Pbe),
        &scf_options(),
    )
    .unwrap();
    assert!(force.iter().all(|v| v.is_finite()));
    let rejected = |outcome: Result<Array2<f64>>, reason: &str| {
        let message = outcome.unwrap_err().to_string();
        assert!(message.contains(reason), "{message}");
    };
    let mut moved = centers.clone();
    moved[0][0] += 1e-10;
    let mut charged = nuclei.clone();
    charged[1].1 = 2.0;
    rejected(
        check(
            &basis, &aux, &grid, &moved, &nuclei, &result, &model, &options,
        ),
        "centers",
    );
    rejected(
        check(
            &basis, &aux, &grid, &centers, &charged, &result, &model, &options,
        ),
        "charges",
    );
    let (b3, a3, g3) = assemble(&moved, &numbers, &orbitals, &channels);
    rejected(
        check(
            &b3, &aux, &grid, &centers, &nuclei, &result, &model, &options,
        ),
        "orbital basis",
    );
    rejected(
        check(
            &basis, &a3, &grid, &centers, &nuclei, &result, &model, &options,
        ),
        "auxiliary basis",
    );
    rejected(
        check(
            &basis, &aux, &g3, &centers, &nuclei, &result, &model, &options,
        ),
        "gradient grid",
    );

    // Change the radial tables with fixed orbital and auxiliary labels.
    let mut orbitals3 = orbitals.clone();
    Arc::make_mut(&mut orbitals3[0]).shells[0].radial = Arc::new(
        RadialSpline::from_samples(0, vec![0.1, 0.2, 0.4, 0.8], vec![0.1, 0.2, 0.2, 0.0], 0.8)
            .unwrap(),
    );
    let other_basis = NaoBasis::new(&centers, &orbitals3).unwrap();
    assert_eq!(basis.orbital_count(), other_basis.orbital_count());
    rejected(
        check(
            &other_basis,
            &aux,
            &grid,
            &centers,
            &nuclei,
            &result,
            &model,
            &options,
        ),
        "orbital basis",
    );
    let mut channels3 = channels.clone();
    Arc::make_mut(&mut channels3[0]).channels[0].xi[0] += 1e-10;
    let other_aux = MolecularAuxiliary::new(&centers, &channels3).unwrap();
    assert_eq!(aux.function_count(), other_aux.function_count());
    rejected(
        check(
            &basis, &other_aux, &grid, &centers, &nuclei, &result, &model, &options,
        ),
        "auxiliary basis",
    );

    // Preserve all grid weights and points as a set but change their
    // ordering and bounding spheres. Cached AO rows are order-sensitive.
    let mut settings = grid_options().covering(
        basis
            .shells()
            .iter()
            .map(|s| s.r_cut())
            .chain(aux.placed().iter().map(|a| a.channel.r_cut())),
    );
    settings.batch_size = 53;
    let regrouped = NaoGrid::build(&centers, &numbers, &settings).unwrap();
    assert_eq!(regrouped.len(), grid.len());
    assert_ne!(regrouped.batches().len(), grid.batches().len());
    rejected(
        check(
            &basis, &aux, &regrouped, &centers, &nuclei, &result, &model, &options,
        ),
        "gradient grid",
    );
    rejected(
        check(
            &basis,
            &aux,
            &grid,
            &centers,
            &nuclei,
            &result,
            &LdaModel { functional: Svwn5 },
            &options,
        ),
        "XC model",
    );
    let mut hybrid = model.clone();
    hybrid.exchange_fraction = 0.25;
    rejected(
        check(
            &basis, &aux, &grid, &centers, &nuclei, &result, &hybrid, &options,
        ),
        "exchange fraction",
    );
    for index in 0..4 {
        let mut other = options.clone();
        match index {
            0 => other.tolerances.orbital_value = 1e-9,
            1 => other.metric.relative_cut *= 2.0,
            2 => other.scf.density_tolerance *= 2.0,
            _ => other.overlap_eigenvalue_floor *= 2.0,
        }
        rejected(
            check(
                &basis, &aux, &grid, &centers, &nuclei, &result, &model, &other,
            ),
            "tolerances",
        );
    }
    for index in 0..5 {
        let mut other = result.clone();
        match index {
            0 => other.density[(0, 0)] += 1e-10,
            1 => other.orbital_energies[0] += 1e-10,
            2 => other.molecular_orbitals[(0, 0)] += 1e-10,
            3 => other.total_energy += 1e-10,
            _ => other.molecular_orbitals = Array2::zeros((1, 0)),
        }
        rejected(
            check(
                &basis, &aux, &grid, &centers, &nuclei, &other, &model, &options,
            ),
            "changed after",
        );
    }
}

/// A wrapper with a fixed display name. The model revision may be supplied
/// explicitly. An unversioned custom kernel can still provide an energy.
struct VersionedLda(Option<u64>);

impl NaoXcModel for VersionedLda {
    fn name(&self) -> &'static str {
        "test-lda"
    }

    fn gradient_parameters(&self) -> Option<Vec<(&'static str, u64)>> {
        self.0.map(|v| vec![("revision", v)])
    }

    /// Delegate the test energy and potential to the standard local model.
    fn evaluate(
        &self,
        b: &NaoBasis,
        g: &NaoGrid,
        d: ndarray::ArrayView2<'_, f64>,
        t: &NaoTolerances,
    ) -> Result<XcContribution> {
        LdaModel { functional: Svwn5 }.evaluate(b, g, d, t)
    }
}

/// A type and a display label alone do not identify a parameterized kernel.
#[test]
fn nao_gradient_checks_declared_model_parameters() {
    let (centers, numbers, nuclei, orbitals, channels) = pieces(H2);
    let (basis, aux, grid) = assemble(&centers, &numbers, &orbitals, &channels);
    let options = scf_options();
    for (before, after, reason) in [
        (Some(1), Some(2), "XC model"),
        (None, None, "gradient_parameters"),
    ] {
        let result = restricted_kohn_sham_nao_with_coulomb(
            &basis,
            &aux,
            &grid,
            &nuclei,
            2,
            &VersionedLda(before),
            &options,
            NaoCoulombMethod::GlobalRi,
        )
        .unwrap();
        let err = restricted_kohn_sham_gradient_nao(
            &basis,
            &aux,
            &grid,
            &centers,
            &nuclei,
            &result,
            &VersionedLda(after),
            &options,
        )
        .unwrap_err();
        assert!(err.to_string().contains(reason), "{err}");
    }
}

/// The physical assignment matters with and without a Hessian cache. Alter
/// only the cache budget first to verify the two accepted paths agree.
#[cfg(all(feature = "nao-fftw", target_os = "linux"))]
#[test]
fn nao_gradient_guards_fft_assignment_across_both_cache_paths() {
    use crate::integrals::nao_engine::{
        hartree::fft_hartree::{FftAssignment, FftHartreeOptions},
        scf::AtomicOccupations,
    };
    let (centers, numbers, nuclei, orbitals, channels) = pieces(H2);
    let (basis, aux, grid) = assemble(&centers, &numbers, &orbitals, &channels);
    let mut options = scf_options();
    options.atomic_occupations = Some(AtomicOccupations(vec![1.0, 1.0]));
    let model = GgaModel::pure(Pbe);
    let fft = FftHartreeOptions {
        spacing: 0.8,
        max_memory_mb: 512,
        ..Default::default()
    };
    let mut result = restricted_kohn_sham_nao_with_coulomb(
        &basis,
        &aux,
        &grid,
        &nuclei,
        2,
        &model,
        &options,
        NaoCoulombMethod::FftWithGradient(fft),
    )
    .unwrap();
    let force = |r: &NaoRksResult, o: &NaoRhfOptions| {
        restricted_kohn_sham_gradient_nao(&basis, &aux, &grid, &centers, &nuclei, r, &model, o)
    };
    let cached = force(&result, &options).unwrap();
    let mut other = options.clone();
    other.atomic_occupations.as_mut().unwrap().0[0] = 0.5;
    for uncached in [false, true] {
        if uncached {
            result
                .fft_gradient
                .as_mut()
                .unwrap()
                .gradient_cache_budget_bytes = 0;
            let recomputed = force(&result, &options).unwrap();
            assert!(cached
                .iter()
                .zip(&recomputed)
                .all(|(a, b)| (a - b).abs() < 5e-12));
        }
        assert!(force(&result, &other)
            .unwrap_err()
            .to_string()
            .contains("options"));
        result.fft_gradient.as_mut().unwrap().assignment = FftAssignment::Hermite;
        assert!(force(&result, &options)
            .unwrap_err()
            .to_string()
            .contains("assignment"));
        result.fft_gradient.as_mut().unwrap().assignment = fft.assignment;
    }
}
