use super::{CalculationRequest, CalculationTask, ElectronicMethod, TwoElectronModel};

/// Capabilities of a method after applying the selected two-electron backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MethodCapabilities {
    pub energy: bool,
    pub analytic_gradient: bool,
    pub population_analysis: bool,
    pub localization: bool,
    pub natural_orbitals: bool,
    pub molden_export: bool,
    pub electric_properties: bool,
    pub xtb_correlation: bool,
}

impl MethodCapabilities {
    fn for_method(method: ElectronicMethod) -> Self {
        match method {
            ElectronicMethod::Xtb => Self {
                energy: true,
                analytic_gradient: true,
                population_analysis: true,
                localization: true,
                natural_orbitals: false,
                molden_export: false,
                electric_properties: true,
                xtb_correlation: true,
            },
            ElectronicMethod::Tasi => Self {
                energy: true,
                analytic_gradient: true,
                population_analysis: false,
                localization: false,
                natural_orbitals: false,
                molden_export: false,
                electric_properties: false,
                xtb_correlation: false,
            },
            ElectronicMethod::Hf
            | ElectronicMethod::Uhf
            | ElectronicMethod::Rohf
            | ElectronicMethod::Pccd
            | ElectronicMethod::Mp2
            | ElectronicMethod::Ump2
            | ElectronicMethod::RiUmp2
            | ElectronicMethod::RiMp2
            | ElectronicMethod::Rks
            | ElectronicMethod::Uks => Self {
                energy: true,
                analytic_gradient: true,
                population_analysis: true,
                localization: true,
                natural_orbitals: true,
                molden_export: true,
                electric_properties: false,
                xtb_correlation: false,
            },
            // Orbital output is for the RHF reference. Correlated dipoles
            // and frequencies use the relaxed density of the target state.
            ElectronicMethod::Cc2 | ElectronicMethod::RiCc2 | ElectronicMethod::Adc2 { .. }
            | ElectronicMethod::EomCcsd | ElectronicMethod::RiEomCcsd | ElectronicMethod::EomCcsdStar => Self {
                natural_orbitals: false,
                ..Self::for_method(ElectronicMethod::Mp2)
            },
            // Energy only: no gradient and no CCSD density yet; the analyses
            // act on the RHF reference.
            ElectronicMethod::Ccsd | ElectronicMethod::CcsdT => Self {
                energy: true,
                analytic_gradient: false,
                population_analysis: true,
                localization: true,
                natural_orbitals: false,
                molden_export: true,
                electric_properties: false,
                xtb_correlation: false,
            },
            // Energy only; no reference analyses are run after it yet.
            ElectronicMethod::Uccsd | ElectronicMethod::UccsdT | ElectronicMethod::Unoslgpt2 => Self {
                energy: true,
                analytic_gradient: false,
                population_analysis: false,
                localization: false,
                natural_orbitals: false,
                molden_export: false,
                electric_properties: false,
                xtb_correlation: false,
            },
            ElectronicMethod::Roks | ElectronicMethod::LowspinRoks | ElectronicMethod::LowspinRohf => Self {
                energy: true,
                analytic_gradient: false,
                population_analysis: false,
                localization: false,
                natural_orbitals: false,
                molden_export: false,
                electric_properties: false,
                xtb_correlation: false,
            },
        }
    }

    pub fn supports(self, task: CalculationTask) -> bool {
        match task {
            CalculationTask::Energy => self.energy,
            task if task.requires_analytic_gradient() => self.analytic_gradient,
            CalculationTask::PopulationAnalysis => self.population_analysis,
            CalculationTask::Localization => self.localization,
            CalculationTask::NaturalOrbitals => self.natural_orbitals,
            CalculationTask::WriteMolden => self.molden_export,
            CalculationTask::ElectricProperties
            | CalculationTask::FiniteFieldDipole
            | CalculationTask::FiniteFieldPolarizability => self.electric_properties,
            CalculationTask::Apsg | CalculationTask::Rpa | CalculationTask::Tda => {
                self.xtb_correlation
            }
            _ => false,
        }
    }
}

/// Capability resolution plus any backend-level incompatibility.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedCapabilities {
    pub capabilities: MethodCapabilities,
    pub backend_error: Option<String>,
}

impl ResolvedCapabilities {
    pub fn backend_is_supported(&self) -> bool {
        self.backend_error.is_none()
    }

    pub fn unsupported_tasks(&self, request: &CalculationRequest) -> Vec<CalculationTask> {
        request
            .tasks
            .iter()
            .copied()
            .filter(|&task| {
                !self.capabilities.supports(task)
                    // Enable only the validated gradient-driven milestones.
                    // Scans, paths and conformer search have separate drivers.
                    || (request.two_electron == TwoElectronModel::Rijk
                        && task.requires_analytic_gradient()
                        && !matches!(task, CalculationTask::Gradient
                            | CalculationTask::MinimumOptimization
                            | CalculationTask::Hessian
                            | CalculationTask::Frequencies
                            | CalculationTask::MolecularDynamics))
            })
            .collect()
    }
}

pub fn resolve_capabilities(request: &CalculationRequest) -> ResolvedCapabilities {
    let mut capabilities = MethodCapabilities::for_method(request.method);
    let mut backend_error = match request.two_electron {
        TwoElectronModel::Exact => None,
        TwoElectronModel::Rijk
            if matches!(
                request.method,
                ElectronicMethod::Hf
                    | ElectronicMethod::Uhf
                    | ElectronicMethod::Rohf
                    | ElectronicMethod::Rks
                    | ElectronicMethod::Uks
                    | ElectronicMethod::Roks
                    | ElectronicMethod::Pccd
                    | ElectronicMethod::Mp2
                    | ElectronicMethod::RiMp2
                    | ElectronicMethod::Ump2
                    | ElectronicMethod::RiUmp2
                    | ElectronicMethod::Ccsd
                    | ElectronicMethod::CcsdT
                    | ElectronicMethod::Uccsd
                    | ElectronicMethod::UccsdT
            ) =>
        {
            // The HF keyword selects RHF or UHF by multiplicity. Both
            // use the fitted derivative of the same SCF Coulomb metric.
            capabilities.analytic_gradient = match request.method {
                ElectronicMethod::Hf | ElectronicMethod::Uhf | ElectronicMethod::Rohf => true,
                ElectronicMethod::Rks | ElectronicMethod::Uks => {
                    (request.method == ElectronicMethod::Uks || request.multiplicity == 1)
                        && request.functional.as_deref().is_some_and(is_fitted_ks_gradient_functional)
                }
                _ => false,
            };
            None
        }
        TwoElectronModel::Rijk => {
            Some("RI-JK is supported for HF, UHF, ROHF, RKS, UKS, high-spin ROKS, pCCD, MP2, RI-MP2, UMP2, RI-UMP2, CCSD, CCSD(T), UCCSD and UCCSD(T) only".to_string())
        }
    };

    // UHF has independent alpha and beta rotations. The stationary UMP2
    // response differentiates the fitted Fock matrices, including their
    // common Coulomb term. The pair fit is an independent choice.
    if request.two_electron == TwoElectronModel::Rijk
        && matches!(request.method, ElectronicMethod::Ump2 | ElectronicMethod::RiUmp2)
    {
        capabilities.analytic_gradient = true;
        capabilities.natural_orbitals = false;
        if request.tasks.iter().any(|task| {
            !matches!(
                task,
                CalculationTask::Energy
                    | CalculationTask::Gradient
                    | CalculationTask::MinimumOptimization
                    | CalculationTask::Hessian
                    | CalculationTask::Frequencies
            )
        }) {
            backend_error = Some("UMP2 and RI-UMP2 on UHF-RIJK support energy, gradient, minimum optimization, Hessian and frequencies".into());
        }
    }

    // The fitted gradient differentiates the RI-JK orbital equations.
    // Keep workflows which still call the conventional RHF response
    // (including the natural orbital driver) off this path.
    let fitted = request.two_electron == TwoElectronModel::Rijk;
    if fitted && matches!(request.method, ElectronicMethod::Mp2 | ElectronicMethod::RiMp2) {
        capabilities.natural_orbitals = false;
        capabilities.analytic_gradient = request.multiplicity == 1;
        if request.multiplicity != 1 || request.tasks.iter().any(|task|
            !matches!(task, CalculationTask::Energy | CalculationTask::Gradient)) {
            backend_error = Some("MP2 and RI-MP2 with RI-JK support closed-shell energies and analytical gradients only".into());
        }
    }

    if matches!(request.method, ElectronicMethod::Rks | ElectronicMethod::Uks)
        && request.functional.as_deref().is_some_and(is_range_separated_functional) {
        // A separated RI-JK reference differentiates the independently
        // fitted Coulomb and screened interactions with fixed omega.
        capabilities.analytic_gradient = (request.method == ElectronicMethod::Uks || request.multiplicity == 1)
            && request.functional.as_deref().is_some_and(has_separated_gradient);
    }
    if request.functional.as_deref().and_then(crate::correlation::double_hybrid::DoubleHybridMethod::resolve).is_some() {
        // The restricted double-hybrid Lagrangian now differentiates the
        // fitted orbital and transition operators. The independent PT2
        // integral selection does not change this capability. Open-shell
        // double-hybrid derivatives still require conventional SCF integrals.
        let closed = request.method == ElectronicMethod::Rks && request.multiplicity == 1;
        capabilities.analytic_gradient = cfg!(feature = "libxc")
            && (closed || (!fitted && request.method == ElectronicMethod::Uks));
        if fitted && (!closed || request.tasks.iter().any(|task| !matches!(task,
            CalculationTask::Energy | CalculationTask::Gradient | CalculationTask::MinimumOptimization
            | CalculationTask::Hessian | CalculationTask::Frequencies))) {
            backend_error = Some("Double hybrids with RI-JK support closed-shell RKS energies, gradients, minimum optimization, Hessians and frequencies".into());
        }
    }
    ResolvedCapabilities {
        capabilities,
        backend_error,
    }
}

/// The fitted nuclear response must accept the same shorthand and raw
/// LibXC specifications as the electronic SCF. The separate range test
/// below handles the independent radial operators and any VV10 term.
fn is_fitted_ks_gradient_functional(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    let normalized = lower.replace(['-', '_', '/'], "");
    if matches!(
        normalized.as_str(),
        "svwn5legacy" | "svwnlegacy" | "nativesvwn5" | "spw92legacy" | "nativespw92"
            | "nativepbe" | "pbelegacy"
    ) {
        // These native backends provide gradients for numerical Hessians.
        return true;
    }
    #[cfg(feature = "libxc")]
    {
        use crate::correlation::dft::functionals::{
            libxc_semilocal_family, LibxcAssembledGga, LibxcAssembledHybridMgga,
            LibxcAssembledLda, LibxcAssembledMgga, LibxcHybridGga, LibxcSemilocalFamily,
        };
        use crate::correlation::dft::named_libxc_method;
        let spec = match normalized.as_str() {
            "svwn5" | "svwn" | "lda" => "lda_x+lda_c_vwn",
            "spw92lda" | "spw92" | "slaterpw92" => "lda_x+lda_c_pw",
            // Custom PBE exchange and correlation parameters, including
            // the fitted hybrid derivative and geometry-only corrections.
            "pbeh3c" => return true,
            _ => named_libxc_method(name).unwrap_or_else(|| {
                lower.strip_prefix("libxc:").unwrap_or(&lower)
            }),
        };
        match libxc_semilocal_family(spec) {
            Ok(LibxcSemilocalFamily::Lda) => LibxcAssembledLda::parse(spec).is_ok(),
            Ok(LibxcSemilocalFamily::Gga) => LibxcAssembledGga::parse(spec).is_ok(),
            Ok(LibxcSemilocalFamily::HybridGga) => LibxcHybridGga::new(spec).is_ok(),
            Ok(LibxcSemilocalFamily::Mgga) => LibxcAssembledMgga::parse(spec).is_ok(),
            Ok(LibxcSemilocalFamily::HybridMgga) => LibxcAssembledHybridMgga::parse(spec).is_ok(),
            Err(_) => false,
        }
    }
    #[cfg(not(feature = "libxc"))]
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rijk_rhf_enables_only_the_validated_gradient_workflows() {
        let mut request = CalculationRequest::new(ElectronicMethod::Hf);
        request.two_electron = TwoElectronModel::Rijk;
        request.add_task(CalculationTask::Gradient);
        assert!(resolve_capabilities(&request)
            .unsupported_tasks(&request)
            .is_empty());
        for task in [
            CalculationTask::Hessian,
            CalculationTask::Frequencies,
            CalculationTask::MinimumOptimization,
            CalculationTask::MolecularDynamics,
        ] {
            let mut derivative_request = request.clone();
            derivative_request.add_task(task);
            assert!(resolve_capabilities(&derivative_request).unsupported_tasks(&derivative_request).is_empty());
        }
        for task in [CalculationTask::Scan, CalculationTask::ReactionPath, CalculationTask::ConformerSearch] {
            let mut other = request.clone();
            other.add_task(task);
            assert_eq!(resolve_capabilities(&other).unsupported_tasks(&other), vec![task]);
        }
        for method in [ElectronicMethod::Hf, ElectronicMethod::Uhf, ElectronicMethod::Rohf] {
            request.method = method;
            request.multiplicity = 2;
            let mut open = request.clone();
            open.add_task(CalculationTask::Hessian);
            open.add_task(CalculationTask::Frequencies);
            assert!(resolve_capabilities(&open).unsupported_tasks(&open).is_empty());
        }
        request.multiplicity = 1;
        for method in [
            ElectronicMethod::Rks,
            ElectronicMethod::Uks,
        ] {
            request.method = method;
            assert_eq!(
                resolve_capabilities(&request).unsupported_tasks(&request),
                vec![CalculationTask::Gradient]
            );
        }
    }

    #[test]
    fn rijk_removes_gradient_workflows_but_preserves_energy() {
        let mut request = CalculationRequest::new(ElectronicMethod::Rks);
        request.two_electron = TwoElectronModel::Rijk;
        request.add_task(CalculationTask::Gradient);
        let resolved = resolve_capabilities(&request);
        assert!(resolved.backend_is_supported());
        assert!(resolved.capabilities.energy);
        assert!(!resolved.capabilities.analytic_gradient);
        assert_eq!(
            resolved.unsupported_tasks(&request),
            vec![CalculationTask::Gradient]
        );
    }

    #[test]
    fn xtb_research_correlation_is_not_exposed_for_ao_methods() {
        let xtb = resolve_capabilities(&CalculationRequest::new(ElectronicMethod::Xtb));
        let rhf = resolve_capabilities(&CalculationRequest::new(ElectronicMethod::Hf));
        assert!(xtb.capabilities.supports(CalculationTask::Rpa));
        assert!(!rhf.capabilities.supports(CalculationTask::Rpa));
    }
}

/// Identify supported erf-separated GGA names before launching a calculation,
/// so derivative tasks and unsupported fitting modes cannot fall back to a
/// global-hybrid operator. Raw LibXC names follow the same metadata path.
/// Recognize named recipes and raw GGA/meta-GGA LibXC metadata.
fn is_range_separated_functional(name: &str) -> bool {
    if crate::correlation::dft::range_separated_methods::resolve(name).is_some() { return true; }
    #[cfg(feature = "libxc")]
    {
        let lower=name.to_ascii_lowercase();
        let spec=lower.strip_prefix("libxc:").unwrap_or(&lower);
        use crate::correlation::dft::functionals::{LibxcAssembledHybridMgga, LibxcHybridGga};
        LibxcHybridGga::new_for_scf(spec).is_ok_and(|f| f.range_separation().is_some())
            || LibxcAssembledHybridMgga::parse_for_scf(spec).is_ok_and(|f| f.range_separation().is_some())
    }
    #[cfg(not(feature="libxc"))] {false}
}

/// The separated exchange derivative connects to GGA and τ-meta-GGA forces.
/// A VV10 recipe differentiates both moving grids and pair distances.
/// The separate TDDFT capability check still excludes a VV10 response.
fn has_separated_gradient(name: &str) -> bool {
    #[cfg(feature = "libxc")]
    {
        use crate::correlation::dft::{
            functionals::{LibxcAssembledHybridMgga, LibxcHybridGga},
            range_separated_methods::resolve,
        };
        let recipe = resolve(name);
        let lower = name.to_ascii_lowercase();
        let spec = recipe.map(|r| r.libxc).unwrap_or_else(|| lower.strip_prefix("libxc:").unwrap_or(&lower));
        LibxcHybridGga::new_for_scf(spec).is_ok_and(|f| {
            f.range_separation().is_some() && f.vv10_parameters().is_ok()
        }) || LibxcAssembledHybridMgga::parse_for_scf(spec).is_ok_and(|f| {
            f.range_separation().is_some() && f.vv10_parameters().is_ok()
        })
    }
    #[cfg(not(feature = "libxc"))]
    { let _ = name; false }
}
