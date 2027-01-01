use ndarray::Array2;

use crate::numeric::memory::default_max_memory_mb;

/// Exact response equation solved in the complete occupied-virtual space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExactResponseMode {
    /// Tamm-Dancoff approximation: `A X = omega X`.
    Tda,
    /// Coupled response equation including both `A` and `B` blocks.
    Coupled,
}

impl ExactResponseMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Tda => "TDA",
            Self::Coupled => "coupled response",
        }
    }
}

/// Solver used for the exact response eigenproblem.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExactResponseSolver {
    /// Full dense eigendecomposition; the established reference path.
    Dense,
    /// AO-direct matrix-free block Davidson for the requested lowest TDA roots.
    /// Coupled response uses the paired Stratmann block Davidson method.
    Davidson,
    /// Van Lenthe and Pulay's space-saving Davidson, *J. Comput. Chem.* **11**,
    /// 1164 (1990): a fixed three-vector recursion instead of an accumulating
    /// expansion space.
    ///
    /// Trades time for memory, deliberately. On a 200-dimensional test problem
    /// with three roots it held 3 vectors against the block solver's 17, and
    /// paid about twice the operator applications for it, because roots are
    /// converged one at a time with deflation rather than sharing one
    /// subspace. Worth choosing when the expansion space, not the integrals,
    /// is what does not fit.
    DavidsonLowMemory,
    /// Dense up to [`AUTO_MATRIX_FREE_DIMENSION`] configurations, matrix-free
    /// above. The input-file default. Measured 2026-10-03: NH2 UKS PBE0/cc-pVDZ
    /// full TDDFT (~175 configurations) dense 0.39 s vs matrix-free 6.0 s;
    /// dHPALD RKS PBE0/cc-pVDZ (3751) dense 62 s vs matrix-free 65 s. The dense
    /// build is cheap while small and grows as nS^2 in time and memory.
    /// Analytic gradients already own a matrix-free kernel operator. Auto
    /// keeps that operator for both TDA and coupled gradients at all sizes.
    /// Explicit Dense constructs its columns in bounded batches.
    Auto,
}

/// Where [`ExactResponseSolver::Auto`] switches from dense to matrix-free.
pub const AUTO_MATRIX_FREE_DIMENSION: usize = 4000;

impl ExactResponseSolver {
    /// True for the solvers that never build the response matrix.
    ///
    /// Written as a predicate rather than compared against a variant at each
    /// site, so adding a third matrix-free solver does not mean finding eight
    /// scattered equality tests and hoping none was missed.
    pub fn is_matrix_free(self) -> bool {
        matches!(self, Self::Davidson | Self::DavidsonLowMemory | Self::Auto)
    }

    /// Whether a response space of `dimension` configurations runs matrix-free
    /// under this choice; resolves [`Self::Auto`].
    pub fn matrix_free_for(self, dimension: usize) -> bool {
        match self {
            Self::Dense => false,
            Self::Davidson | Self::DavidsonLowMemory => true,
            Self::Auto => dimension > AUTO_MATRIX_FREE_DIMENSION,
        }
    }
}

/// Ground-state reference that supplied the exact response matrices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExactReferenceMethod {
    Rhf,
    Lda,
    Gga,
    HybridGga,
    Mgga,
    HybridMgga,
    UnrestrictedLda,
    UnrestrictedGga,
    UnrestrictedHybridGga,
}

impl ExactReferenceMethod {
    pub fn response_name(self, mode: ExactResponseMode) -> &'static str {
        match (self, mode) {
            (Self::Rhf, ExactResponseMode::Tda) => "CIS/TDA",
            (Self::Rhf, ExactResponseMode::Coupled) => "TDHF",
            (Self::Lda, ExactResponseMode::Tda) => "LDA-TDA",
            (Self::Lda, ExactResponseMode::Coupled) => "LDA-TDDFT",
            (Self::Gga, ExactResponseMode::Tda) => "GGA-TDA",
            (Self::Gga, ExactResponseMode::Coupled) => "GGA-TDDFT",
            (Self::HybridGga, ExactResponseMode::Tda) => "hybrid-GGA-TDA",
            (Self::HybridGga, ExactResponseMode::Coupled) => "hybrid-GGA-TDDFT",
            (Self::Mgga, ExactResponseMode::Tda) => "meta-GGA-TDA",
            (Self::Mgga, ExactResponseMode::Coupled) => "meta-GGA-TDDFT",
            (Self::HybridMgga, ExactResponseMode::Tda) => "hybrid-meta-GGA-TDA",
            (Self::HybridMgga, ExactResponseMode::Coupled) => "hybrid-meta-GGA-TDDFT",
            (Self::UnrestrictedLda, ExactResponseMode::Tda) => "unrestricted-LDA-TDA",
            (Self::UnrestrictedLda, ExactResponseMode::Coupled) => "unrestricted-LDA-TDDFT",
            (Self::UnrestrictedGga, ExactResponseMode::Tda) => "unrestricted-GGA-TDA",
            (Self::UnrestrictedGga, ExactResponseMode::Coupled) => "unrestricted-GGA-TDDFT",
            (Self::UnrestrictedHybridGga, ExactResponseMode::Tda) => "unrestricted-hybrid-GGA-TDA",
            (Self::UnrestrictedHybridGga, ExactResponseMode::Coupled) => {
                "unrestricted-hybrid-GGA-TDDFT"
            }
        }
    }
}

/// Spin of an unrestricted canonical-orbital excitation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExactOrbitalSpin {
    Alpha,
    Beta,
}

/// Spin-adapted response channel of a restricted closed-shell reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExactSpinChannel {
    Singlet,
    Triplet,
    /// Spin-mixed alpha/beta configuration space of an unrestricted reference.
    Unrestricted,
}

impl ExactSpinChannel {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Singlet => "singlet",
            Self::Triplet => "triplet",
            Self::Unrestricted => "unrestricted",
        }
    }
}

/// One exact singly excited configuration `i -> a`.
#[derive(Clone, Debug, PartialEq)]
pub struct ExactConfiguration {
    /// `None` for spin-adapted restricted configurations; otherwise the
    /// explicit spin channel of an unrestricted excitation.
    pub spin: Option<ExactOrbitalSpin>,
    /// Zero-based occupied spatial-orbital index in the canonical MO array.
    pub occupied: usize,
    /// Zero-based virtual spatial-orbital index in the canonical MO array.
    pub virtual_orbital: usize,
    /// Canonical orbital-energy difference `epsilon_a - epsilon_i` in Hartree.
    pub energy_gap: f64,
}

/// Dense exact spin-adapted response blocks.
#[derive(Clone, Debug)]
pub struct ExactResponseMatrices {
    pub reference_method: ExactReferenceMethod,
    pub configurations: Vec<ExactConfiguration>,
    pub a: Array2<f64>,
    pub b: Array2<f64>,
}

/// Linear response for a TDDFT/TDA nuclear Hessian. This controls both
/// orbital CPKS and the normalized amplitude response, independently
/// of the eigensolver used for the central excitation and gradient.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StateHessianSolver {
    /// Use the dense reference when economical, otherwise solve in blocks.
    #[default]
    Auto,
    /// Form and factor the full particle-hole response.
    Dense,
    /// Iterate with products, without a particle-hole matrix.
    MatrixFree,
}

/// Controls the exact response solver.
#[derive(Clone, Debug)]
pub struct ExactResponseOptions {
    /// Optional initial-reference transition-density following in gradient
    /// workflows. Clone shares the anchor; start each independent workflow
    /// with a fresh tracker. Spectral solvers alone do not consume this state.
    pub root_following: Option<super::root_following::SharedRootFollowing>,
    /// How the continuum responds to the excitation, when the reference was
    /// converged in one.
    ///
    /// `None` is the default and means the calculation does not supply a
    /// solvent term, so a reference carrying a reaction field is refused
    /// rather than run frozen-solvent. Setting it is an assertion that the
    /// caller **will** attach the matching action to the response operator;
    /// the production driver does both together, and a caller assembling an
    /// operator by hand must do the same.
    pub solvent_response: Option<crate::solvation::SolventResponse>,
    pub response_mode: ExactResponseMode,
    pub spin_channel: ExactSpinChannel,
    pub solver: ExactResponseSolver,
    /// Solver for analytical state Hessians and IR derivatives.
    pub hessian_solver: StateHessianSolver,
    /// Lowest roots retained after diagonalization.
    pub number_of_roots: Option<usize>,
    /// Memory target in MiB for each selected AO-to-MO transformation and
    /// for the matrix workspace of explicitly dense gradient solves.
    pub max_memory_mb: usize,
    /// Negative eigenvalues below this magnitude are treated as instabilities.
    pub stability_tolerance: f64,
    pub davidson_tolerance: f64,
    /// Iteration cap per block solve, or per root for low-memory Davidson.
    /// Direct diagonalization has no iteration counter.
    pub davidson_max_iterations: usize,
    /// Residual tolerance for the response solve *behind a gradient*.
    ///
    /// Separate from [`Self::davidson_tolerance`] because the two are asked
    /// for different things: a printed spectrum is read to a few decimals,
    /// while a gradient feeds an optimizer. The default matches what ORCA asks
    /// of the same quantity. It was `1e-9`, four orders tighter than the
    /// excitation energy is meaningful to, and most of the Casida cost.
    pub gradient_response_tolerance: f64,
    /// Relative residual tolerance for the Z-vector equation.
    ///
    /// Orbital relaxation is a correction to a correction; ORCA converges the
    /// same CP-SCF equations to `1e-4`. Tightening this from `1e-4` to `1e-6`
    /// moved an isoprene-OH gradient by 1e-6 Eh/bohr and cost a second.
    pub zvector_tolerance: f64,
    /// Exact retained AO integrals or a fitted auxiliary domain.
    ///
    /// Defaults to exact, so an existing caller keeps exact response numbers
    /// without change. The fitted variant is what lets a response run from an
    /// RI-JK reference that never formed four-centre integrals.
    pub integral_source: super::integral_source::ResponseIntegralSource,
}

impl ExactResponseOptions {
    /// Validate gradient controls before reference SCF or continuum setup.
    /// The low-memory recurrence solves a single Hermitian problem and
    /// cannot propagate the paired X+Y and X−Y Casida residuals.
    pub fn validate_gradient_solver(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.davidson_max_iterations > 0 && self.number_of_roots != Some(0),
            "TDDFT gradient roots and iteration limit must be positive"
        );
        for (name, value) in [
            ("spectrum", self.davidson_tolerance),
            ("gradient response", self.gradient_response_tolerance),
            ("Z-vector", self.zvector_tolerance),
            ("stability", self.stability_tolerance),
        ] {
            anyhow::ensure!(
                value.is_finite() && value > 0.0,
                "TDDFT {name} tolerance must be finite and positive"
            );
        }
        anyhow::ensure!(
            self.response_mode != ExactResponseMode::Coupled || self.solver != ExactResponseSolver::DavidsonLowMemory,
            "lowmem is available only for TDA gradients. Use auto, davidson or dense for coupled TDDFT gradients"
        );
        Ok(())
    }
}

impl Default for ExactResponseOptions {
    fn default() -> Self {
        Self {
            root_following: None,
            solvent_response: None,
            response_mode: ExactResponseMode::Tda,
            spin_channel: ExactSpinChannel::Singlet,
            solver: ExactResponseSolver::Dense,
            hessian_solver: StateHessianSolver::Auto,
            number_of_roots: Some(5),
            max_memory_mb: default_max_memory_mb(),
            stability_tolerance: 1.0e-8,
            // Residual norm. Measured on toluene/PBE0/def2-SVP, ten roots: 1e-5
            // reaches the same roots as 2.5e-7 to 1e-8 eV in seven iterations
            // instead of nine; the previous 1e-9 needed seventeen for identical
            // printed energies. Each iteration is a full grid pass per vector,
            // so this is the cheapest accuracy-neutral saving in the solver.
            davidson_tolerance: 1.0e-5,
            davidson_max_iterations: 200,
            gradient_response_tolerance: 2.5e-7,
            zvector_tolerance: 1.0e-6,
            integral_source: super::integral_source::ResponseIntegralSource::Exact,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ExactResponseDiagnostics {
    /// Lowest eigenvalue of the exact A block in Hartree.
    pub minimum_a_eigenvalue: f64,
    /// Lowest eigenvalue of A-B for coupled TDHF.
    pub minimum_a_minus_b_eigenvalue: Option<f64>,
    /// Lowest eigenvalue of the symmetric squared-frequency matrix.
    pub minimum_casida_eigenvalue: Option<f64>,
    /// Largest absolute failure of A or B symmetry before diagonalization.
    pub maximum_matrix_asymmetry: f64,
    /// Davidson iterations when the iterative TDA solver was selected.
    pub davidson_iterations: Option<usize>,
    /// Largest final Davidson residual norm when applicable.
    pub maximum_davidson_residual: Option<f64>,
    /// Detailed AO-direct work when matrix-free Davidson was selected.
    pub operator_timings: Option<ExactOperatorTimings>,
}

/// Accumulated wall-clock work inside a matrix-free TDA operator.
#[derive(Clone, Copy, Debug, Default)]
pub struct ExactOperatorTimings {
    pub applications: usize,
    pub transition_density_seconds: f64,
    pub coulomb_seconds: f64,
    pub exchange_seconds: f64,
    pub xc_kernel_seconds: f64,
    pub projection_seconds: f64,
}

/// Roots and transition properties from the dense exact reference engine.
#[derive(Clone, Debug)]
pub struct ExactResponseResult {
    pub reference_method: ExactReferenceMethod,
    pub response_mode: ExactResponseMode,
    pub spin_channel: ExactSpinChannel,
    pub configurations: Vec<ExactConfiguration>,
    /// Excitation energies in Hartree.
    pub excitation_energies: Vec<f64>,
    /// CIS/TDA X vectors, or normalized TDHF X+Y transition vectors.
    pub transition_vectors: Array2<f64>,
    /// Length-gauge transition dipoles in atomic units, when supplied.
    pub transition_dipoles: Option<Vec<[f64; 3]>>,
    /// Dimensionless dipole oscillator strengths, when dipoles were supplied.
    pub oscillator_strengths: Option<Vec<f64>>,
    pub diagnostics: ExactResponseDiagnostics,
}

impl ExactResponseResult {
    pub fn excitation_energies_ev(&self) -> Vec<f64> {
        const HARTREE_TO_EV: f64 = 27.211_386_245_988;
        self.excitation_energies
            .iter()
            .map(|energy| energy * HARTREE_TO_EV)
            .collect()
    }
}
