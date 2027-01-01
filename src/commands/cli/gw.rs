//! Command-line and input-file settings for GW quasiparticle calculations.
//!
//! The input file is the interface; these flags are what it is translated
//! into. Every setting here has an input keyword of the same name with `gw_`
//! in place of `--gw-`, so an input file never has to reach for the command
//! line.
//!
//! # Why the defaults are what they are
//!
//! `eta = 0` and the Newton solve match QuAcK, which is what the
//! implementation is validated against, so a bare `method = HF gw` reproduces the
//! validated path. The one place this deliberately departs from a reference
//! code is the scan window: see [`behemoth::correlation::gw::SpectralScanOptions`].

use anyhow::{bail, Result};
use behemoth::correlation::frozen_core::FrozenCorePolicy;
use behemoth::molecule::Molecule;

use behemoth::correlation::bse::BseOptions;
use behemoth::utils::frontier_orbital_table::DEFAULT_FRONTIER_WINDOW;
use behemoth::correlation::gw::{
    electronvolts_to_hartree, AcfdKernel, ResponseKernel,
    DirectRpaOptions, DirectRpaRoute, EvGwOptions, RpaSpectrumOptions, GalMigG0WcOptions, G0W0Options, GwOptions, ImaginaryQuadratureOptions,
    QuasiparticleOptions, QuasiparticleSolver, ScreeningOptions, SpectralScanOptions,
    DEFAULT_BROADENING,
};

/// The spectral weight below which a quasiparticle energy is worth doubting.
///
/// `Z` is the fraction of spectral weight in the peak that was reported. Below
/// a half the state is not a well-defined quasiparticle: the answer depends on
/// which solution the solver reached, and for the Newton and linearised
/// solvers that choice is not made on any physical criterion. Core states at a
/// semilocal reference routinely fall here.
pub(crate) const DEFAULT_WEIGHT_WARNING: f64 = 0.5;

#[derive(Clone, Debug)]
pub(crate) struct GwCli {
    /// An explicit quasiparticle method, including the GW step implied by
    /// BSE. Numerical controls are shared with other methods and can never
    /// activate a charged geometry or an extra quasiparticle calculation.
    pub enabled: bool,
    /// Frozen occupied orbitals as a count, resolved from
    /// [`Self::frozen_core_policy`] against the molecule when a GW-family run
    /// starts ([`Self::resolved`]); 0 until then.
    pub frozen_core: usize,
    /// `gw_frozen_core`: `auto` (the default: the chemical core of the shared
    /// NWChem table), `none`, or a count. Applies to G0W0/evGW/qsGW, BSE,
    /// dRPA and ACFD alike.
    pub frozen_core_policy: FrozenCorePolicy,
    /// `gw_sc_satellite_weight`: evGW roots with a smaller `Z` have no
    /// quasiparticle and are scissor-shifted with their nearest quasiparticle
    /// (0 = solve every root, QuAcK).
    pub self_consistency_satellite_weight: f64,
    /// `gw_qs_regularization` (`srg`, the default, or `eta`) and `gw_srg_flow`.
    pub qs_regularization: behemoth::correlation::gw::QsRegularization,
    pub frozen_virtual: usize,
    /// The screening's own truncation, MolGW's `ncorew`/`nvirtualw`.
    ///
    /// `None` gives `W` the same window as `G`, which is the behaviour every
    /// calculation had before the split existed.
    /// Solve the Bethe-Salpeter equation on top of the GW step.
    pub bse: bool,
    /// Which channels a BSE run solves for.
    pub bse_singlet: bool,
    pub bse_triplet: bool,
    /// Keep only the resonant block. Off means the full problem.
    pub bse_tamm_dancoff: bool,
    /// How many roots to print. The solve returns all of them.
    pub bse_roots: usize,
    /// Optional ground-state molecular response in the full charge space.
    pub(super) dipole: super::gw_dipole::ResponseRequest,
    /// Annotate the decomposition with Pipek-Mezey chemical characters.
    ///
    /// Off by default: the localization costs several seconds on a molecule
    /// where the whole BSE calculation takes two, and the labels are a
    /// heuristic reading aid rather than a result.
    pub bse_chemical_labels: bool,
    /// Apply the first-order frequency-dependent (dynamical) correction.
    pub bse_dynamical: bool,
    /// Add f_c to both static blocks and construct W from the KS spectrum.
    pub cbse: bool,
    /// Use orbitals from a multiplicative potential fitted to a relaxed MP2 density.
    pub mp2_reference: bool,
    pub mp2_fit_lambda: Option<f64>,
    /// Orbitals either side of the gap in the frontier tables.
    pub frontier_orbitals: usize,
    pub screening_frozen_core: Option<usize>,
    pub screening_frozen_virtual: Option<usize>,
    /// Orbital-energy cutoffs in hartree, a basis-independent spelling of the
    /// counts above.
    pub virtual_cutoff: Option<f64>,
    pub screening_virtual_cutoff: Option<f64>,
    pub broadening: f64,
    pub solver: QuasiparticleSolver,
    pub tamm_dancoff_screening: bool,
    pub scan_window: f64,
    pub scan_step: f64,
    /// Report quasiparticle energies whose weight falls below this.
    pub weight_warning: f64,
    /// Use density fitting for the four-index MO blocks.
    pub fitted: bool,
    /// The correlation-fitting auxiliary basis; `<orbital-basis>-rifit` when
    /// left unset.
    pub auxiliary_basis: Option<String>,
    /// Obtain the self-energy by contour deformation rather than by summing
    /// the particle-hole spectrum.
    pub contour: bool,
    /// The imaginary-frequency quadrature, used by the contour self-energy and
    /// by the adiabatic-connection correlation energy.
    pub quadrature: ImaginaryQuadratureOptions,
    /// Requested Galitskii–Migdal total energy.
    ///
    /// Separate from `direct_rpa`: it is a different correlation energy, not a
    /// third route to the same one, and asking for both runs both.
    pub galmig: bool,
    /// Keep the Galitskii–Migdal kernel independent of the GW and RPA selections.
    pub galmig_exchange: bool,
    pub acfd_kernel: AcfdKernel,
    pub coupling_constant_nodes: usize,
    /// Requested RPA ground-state correlation route. An energy and a
    /// vertical spectrum can have independent particle-hole kernels.
    pub direct_rpa: Option<DirectRpaRoute>,
    pub rpa_energy_kernel: ResponseKernel,
    /// Vertical spectrum settings. Spin and TDA selection apply only here.
    pub rpa_spectrum: bool,
    pub rpa_spectrum_kernel: ResponseKernel,
    pub rpa_spectrum_singlet: bool,
    pub rpa_spectrum_triplet: bool,
    /// Drop the antiresonant block only in the requested vertical RPA spectrum.
    pub rpa_tamm_dancoff: bool,
    /// Run eigenvalue-self-consistent GW instead of one-shot.
    pub evgw: bool,
    /// Run quasiparticle-self-consistent GW: the orbitals relax too.
    pub qsgw: bool,
    /// Hold `W` at the reference spectrum, which is `evGW0`.
    pub evgw_frozen_screening: bool,
    pub self_consistency_max_iterations: usize,
    pub self_consistency_threshold: f64,
    pub self_consistency_diis: usize,
    /// Fock-matrix damping for `qsGW`.
    pub self_consistency_damping: f64,
    /// Whether the user named a quasiparticle solver explicitly.
    ///
    /// Self-consistent GW defaults to the spectral scan where one-shot GW
    /// defaults to Newton, and an explicit choice must survive that.
    pub solver_explicitly_set: bool,
    /// Whether the user set `gw_sc_threshold` explicitly.
    pub threshold_explicitly_set: bool,
    /// Requested analysis of the direct-ring (dRPA) series: radius, orders,
    /// large-order law, bounds, resummation, soft mode.
    pub ring_series: bool,
    pub ring_series_options: behemoth::correlation::ring_series::RingSeriesOptions,
    /// Geometry jobs (`todo = gradient/opt/scan/md`) on a GW surface:
    /// which charged state `E_ground -/+ E_QP` is followed.
    pub geometry_state: GwChargedState,
    /// Which quasiparticle orbital ionises (cation) or is filled (anion);
    /// `None` = HOMO for the cation, LUMO for the anion.
    pub geometry_orbital: Option<OrbitalSelector>,
    /// The ground-state energy of GW and BSE geometry surfaces.
    pub ground: GwGroundState,
    /// Pivoted-Cholesky integrals for the GW/BSE gradient.
    pub cholesky: bool,
    pub cholesky_threshold: f64,
    /// The BSE root a geometry job follows, counted from one.
    pub bse_root: usize,
    /// Follow the root by transition-density overlap (on by default).
    pub bse_follow: bool,
    /// BSE/evGW geometry jobs: orbitals within this many eV below the HOMO or
    /// above the LUMO get their own quasiparticle solve, the rest the HOMO/LUMO
    /// correction (frontier scissor). Without explicit counts, `None`
    /// (`all`) solves every active orbital.
    pub qp_window: Option<f64>,
    /// Reproduce the same surface across separate optimization, gradient
    /// and frequency inputs. Counts include the HOMO and LUMO. A supplied
    /// pair supersedes both the energy and the weight selection criteria.
    pub qp_counts: Option<behemoth::correlation::gw::QuasiparticleWindow>,
    /// Minimum spectral weight `Z` (at the first geometry) for an orbital inside
    /// `qp_window` to be solved; the window stops at the first orbital below it.
    /// Zero disables the test.
    pub qp_min_weight: f64,
    /// `None`: not given (off for single points, SRG for geometry jobs).
    pub regularization: Option<GwRegularizationChoice>,
    /// `@gw srg_flow` as given; `None`: [`DEFAULT_G0W0_SRG_FLOW`] for the
    /// G0W0/evGW regulariser (qsGW keeps its own default).
    pub srg_flow_explicit: Option<f64>,
}

/// `@gw regularization`: how the pole terms of the diagonal self-energy are
/// regularised (restricted spectral G0W0/evGW).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GwRegularizationChoice {
    /// `1/D` (with `gw_eta`): QuAcK's default.
    Off,
    /// Marie-Loos SRG, `(1 - e^{-2 s D^2})/D`, flow `s` from `@gw srg_flow`.
    Srg,
}

/// Frontier-scissor width (eV) of BSE/evGW geometry jobs.
pub const DEFAULT_QP_WINDOW_EV: f64 = 10.0;

/// SRG flow `s` (Eh^-2) of the regularised G0W0/evGW self-energy. Smaller than
/// QuAcK's 500: along formaldehyde, water and ammonia paths, s = 500 still
/// lets valence roots switch branch (formaldehyde HOMO-3), s = 200 does not,
/// and frontier quasiparticle energies move by at most 1.3 meV
pub const DEFAULT_G0W0_SRG_FLOW: f64 = 200.0;

/// The charged state a GW geometry job differentiates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GwChargedState {
    /// `E_{N-1} = E_ground - E_QP(orbital)`.
    Cation,
    /// `E_{N+1} = E_ground + E_QP(orbital)`.
    Anion,
}

/// The ground-state energy under GW and BSE geometry surfaces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GwGroundState {
    /// The SCF total energy of the reference (HF or Kohn-Sham).
    SelfConsistentField,
    /// `E_EXX + E_c^dRPA` on the reference orbitals.
    Rpa,
}

/// An orbital named relative to the frontier or by its number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OrbitalSelector {
    /// HOMO-k.
    Homo(usize),
    /// LUMO+k.
    Lumo(usize),
    /// MO number, counted from one.
    Number(usize),
}

impl OrbitalSelector {
    pub(crate) fn parse(text: &str) -> Result<Self> {
        let lowered = text.trim().to_ascii_lowercase().replace(' ', "");
        let offset = |rest: &str, sign: char| -> Result<usize> {
            if rest.is_empty() {
                return Ok(0);
            }
            let digits = rest.strip_prefix(sign).ok_or_else(|| {
                anyhow::anyhow!("`gw_orbital = {text}`: write HOMO-k or LUMO+k")
            })?;
            Ok(digits.parse()?)
        };
        if let Some(rest) = lowered.strip_prefix("homo") {
            return Ok(Self::Homo(offset(rest, '-')?));
        }
        if let Some(rest) = lowered.strip_prefix("lumo") {
            return Ok(Self::Lumo(offset(rest, '+')?));
        }
        let number: usize = lowered.parse().map_err(|_| {
            anyhow::anyhow!("`gw_orbital = {text}` is not HOMO, HOMO-k, LUMO, LUMO+k or an MO number")
        })?;
        if number == 0 {
            bail!("`gw_orbital` MO numbers count from one");
        }
        Ok(Self::Number(number))
    }

    /// The zero-based MO index for `occupied` doubly occupied orbitals.
    pub(crate) fn index(&self, occupied: usize, orbitals: usize) -> Result<usize> {
        let index = match *self {
            Self::Homo(k) => occupied.checked_sub(k + 1).ok_or_else(|| {
                anyhow::anyhow!("HOMO-{k} does not exist with {occupied} occupied orbitals")
            })?,
            Self::Lumo(k) => occupied + k,
            Self::Number(n) => n - 1,
        };
        if index >= orbitals {
            bail!("orbital {} does not exist; the basis has {orbitals} orbitals", index + 1);
        }
        Ok(index)
    }
}

impl GwCli {
    /// A copy with [`Self::frozen_core`] resolved from the policy for this
    /// molecule (`occupied` = the reference's doubly occupied / beta count).
    pub(crate) fn resolved(&self, molecule: &Molecule, occupied: usize) -> Result<Self> {
        let mut resolved = self.clone();
        resolved.frozen_core = self.frozen_core_policy.frozen_occupied(molecule, occupied)?;
        Ok(resolved)
    }
}

impl Default for GwCli {
    fn default() -> Self {
        Self {
            enabled: false,
            frozen_core: 0,
            // The chemical core, like every correlation method (user decision
            // 2026-10-03: ordinary basis sets are not built to correlate the
            // core). MolGW and QuAcK default to all-electron: comparisons with
            // them set `gw_frozen_core = none`.
            frozen_core_policy: FrozenCorePolicy::ChemicalCore,
            qs_regularization: behemoth::correlation::gw::QsRegularization::default(),
            self_consistency_satellite_weight: behemoth::correlation::gw::DEFAULT_SATELLITE_WEIGHT,
            frozen_virtual: 0,
            bse: false,
            bse_singlet: true,
            bse_triplet: false,
            bse_tamm_dancoff: false,
            bse_roots: 10,
            dipole: Default::default(),
            bse_chemical_labels: false,
            bse_dynamical: false,
        mp2_reference: false,
        mp2_fit_lambda: None,
            cbse: false,
            frontier_orbitals: DEFAULT_FRONTIER_WINDOW,
            screening_frozen_core: None,
            screening_frozen_virtual: None,
            virtual_cutoff: None,
            screening_virtual_cutoff: None,
            broadening: DEFAULT_BROADENING,
            solver: QuasiparticleSolver::default(),
            tamm_dancoff_screening: false,
            scan_window: SpectralScanOptions::default().half_width,
            scan_step: SpectralScanOptions::default().step,
            weight_warning: DEFAULT_WEIGHT_WARNING,
            fitted: false,
            auxiliary_basis: None,
            contour: false,
            quadrature: ImaginaryQuadratureOptions::default(),
            direct_rpa: None,
            rpa_energy_kernel: ResponseKernel::Direct,
            rpa_spectrum: false,
            rpa_spectrum_kernel: ResponseKernel::Direct,
            rpa_spectrum_singlet: true,
            rpa_spectrum_triplet: false,
            rpa_tamm_dancoff: false,
            ring_series: false,
            ring_series_options: behemoth::correlation::ring_series::RingSeriesOptions::default(),
            evgw: false,
            qsgw: false,
            evgw_frozen_screening: false,
            self_consistency_max_iterations: 64,
            self_consistency_threshold: 1.0e-6,
            self_consistency_diis: 5,
            self_consistency_damping: 0.5,
            solver_explicitly_set: false,
            threshold_explicitly_set: false,
            galmig: false,
            galmig_exchange: false,
            acfd_kernel: AcfdKernel::default(),
            coupling_constant_nodes: DirectRpaOptions::default().coupling_constant_nodes,
            geometry_state: GwChargedState::Cation,
            geometry_orbital: None,
            ground: GwGroundState::SelfConsistentField,
            cholesky: false,
            cholesky_threshold: 1.0e-6,
            bse_root: 1,
            bse_follow: true,
            qp_window: Some(DEFAULT_QP_WINDOW_EV),
            qp_counts: None,
            qp_min_weight: DEFAULT_WEIGHT_WARNING,
            regularization: None,
            srg_flow_explicit: None,
        }
    }
}

impl GwCli {
    /// Select the response kernel and evaluation route for one ground-state
    /// correlation energy. The direct kernel contains Coulomb rings.
    /// Plasmon and ACFD are distinct routes, even when the numbers agree.
    /// Repeating an alias is harmless. Reject a second distinct energy
    /// before the first can be overwritten or assigned the wrong ledger key.
    fn request_rpa_energy(&mut self, route: DirectRpaRoute, kernel: ResponseKernel) -> Result<()> {
        if let Some(selected) = self.direct_rpa {
            if selected != route || self.rpa_energy_kernel != kernel {
                bail!(
                    "conflicting RPA energies. Choose one energy kernel and \
                     one route (plasmon or ACFD) per job. A separate spectrum is allowed."
                );
            }
        }
        self.direct_rpa = Some(route);
        self.rpa_energy_kernel = kernel;
        Ok(())
    }

    /// Select a vertical spectrum. TDA diagonalises A alone.
    /// Preserve any spin settings supplied before the method token.
    fn request_rpa_spectrum(&mut self, kernel: ResponseKernel, tda: bool) -> Result<()> {
        if self.rpa_spectrum
            && (self.rpa_spectrum_kernel != kernel || self.rpa_tamm_dancoff != tda)
        {
            bail!(
                "conflicting RPA spectra. Choose one spectrum kernel and \
                 one response model (coupled or TDA) per job. A separate energy is allowed."
            );
        }
        self.rpa_spectrum = true;
        self.rpa_spectrum_kernel = kernel;
        self.rpa_tamm_dancoff = tda;
        Ok(())
    }

    /// The direct imaginary-frequency ACFD implementation needs three-index
    /// integrals even on an otherwise exact job. Limit that requirement to
    /// the energy. phRPAx-ACFD and separate spectra can use four-centre integrals.
    pub fn rpa_energy_fitted(&self) -> bool {
        self.fitted
            || (self.direct_rpa == Some(DirectRpaRoute::AdiabaticConnection)
                && self.rpa_energy_kernel == ResponseKernel::Direct)
    }

    /// Parse one method token or setting from the CLI or translated input.
    /// Only GW, G0W0, evGW, evGW0, qsGW and BSE method tokens set `enabled`.
    /// Keep quadrature parameters independent of the self-energy route so
    /// their position relative to a method token cannot change the surface.
    pub fn parse_argument(&mut self, args: &[String], index: &mut usize) -> Result<bool> {
        let flag = args[*index].as_str();
        match flag {
            "--gw" | "--g0w0" => self.enabled = true,
            // BSE implies the GW step it is built on.
            "--bse-chemical-labels" | "--bse-labels" => self.bse_chemical_labels = true,
            "--bse-dynamical" | "--bse-dynamic" => self.bse_dynamical = true,
            "--bse-polarizability" => self.dipole.static_alpha = true,
            "--bse-c6" => self.dipole.c6 = true,
            "--bse-imaginary-frequencies" => {
                *index += 1;
                self.dipole.set_grid(super::value(args, *index, flag)?)?;
            }
            "--cbse" | "--cbse-tda" | "--cbse-full" => {
                self.enabled = true;
                self.bse = true;
                self.cbse = true;
                if flag != "--cbse" {
                    self.bse_tamm_dancoff = flag == "--cbse-tda";
                }
            }
            "--bse-mp2-reference" => self.mp2_reference = true,
            "--mp2-fit-lambda" | "--bse-mp2-fit-lambda" => {
                *index+=1;
                self.mp2_fit_lambda=Some(super::value(args,*index,flag)?.parse()?);
            }
            "--bse" | "--bse-full" | "--bse-rpa" | "--bse-tda" => {
                self.bse = true;
                self.enabled = true;
                // Unqualified names use the coupled equations. A bare
                // modifier must preserve an explicitly selected solver.
                if flag != "--bse" {
                    self.bse_tamm_dancoff = flag == "--bse-tda";
                }
            }
            "--galmig" | "--galmig-g0wc" | "--galmig-phrpax" | "--galmig-g0wx" => {
                let exchange = matches!(flag, "--galmig-phrpax" | "--galmig-g0wx");
                if self.galmig && self.galmig_exchange != exchange {
                    bail!("Choose one Galitskii-Migdal variant per job: GalMig-G0Wc or GalMig-phRPAx");
                }
                self.galmig_exchange = exchange;
                self.galmig = true;
            }
            "--qsgw" => {
                self.qsgw = true;
                self.enabled = true;
            }
            "--evgw" => {
                self.evgw = true;
                self.enabled = true;
            }
            "--evgw0" => {
                self.evgw = true;
                self.evgw_frozen_screening = true;
                self.enabled = true;
            }
            "--gw-sc-satellite-weight" => {
                *index += 1;
                let value = super::value(args, *index, flag)?;
                let weight: f64 = value.parse()?;
                if !(0.0..1.0).contains(&weight) {
                    bail!("`@gw sc_satellite_weight` is a quasiparticle weight in [0, 1), not `{value}`");
                }
                self.self_consistency_satellite_weight = weight;
            }
            "--gw-qs-regularization" | "--gw-srg-flow" => {
                *index += 1;
                let value = super::value(args, *index, flag)?;
                use behemoth::correlation::gw::QsRegularization;
                let flow = match self.qs_regularization {
                    QsRegularization::Srg { flow } => flow,
                    QsRegularization::Broadening => 500.0,
                };
                if flag == "--gw-srg-flow" {
                    let flow: f64 = value.parse()?;
                    if flow <= 0.0 {
                        bail!("`@gw srg_flow` must be positive, not `{value}`");
                    }
                    self.qs_regularization = QsRegularization::Srg { flow };
                    self.srg_flow_explicit = Some(flow);
                } else {
                    self.qs_regularization = match value.trim().to_ascii_lowercase().as_str() {
                        "srg" | "on" | "default" => QsRegularization::Srg { flow },
                        "eta" | "broadening" | "none" | "off" => QsRegularization::Broadening,
                        _ => bail!("`@gw qs_regularization` is srg or eta, not `{value}`"),
                    };
                }
            }
            "--gw-sc-iterations" | "--gw-sc-threshold" | "--gw-sc-diis"
            | "--gw-sc-damping" => {
                *index += 1;
                let value = super::value(args, *index, flag)?;
                match flag {
                    "--gw-sc-iterations" => {
                        self.self_consistency_max_iterations = value.parse()?
                    }
                    "--gw-sc-threshold" => {
                        self.self_consistency_threshold = value.parse()?;
                        self.threshold_explicitly_set = true;
                    }
                    "--gw-sc-damping" => self.self_consistency_damping = value.parse()?,
                    _ => self.self_consistency_diis = value.parse()?,
                }
            }
            "--phrpax" | "--phrpax-plasmon" => {
                self.request_rpa_energy(DirectRpaRoute::Plasmon, ResponseKernel::Exchange)?;
            }
            "--phrpax-acfd" => {
                self.request_rpa_energy(DirectRpaRoute::AdiabaticConnection, ResponseKernel::Exchange)?;
            }
            "--phrpax-spectrum" | "--phrpax-tda" => {
                self.request_rpa_spectrum(ResponseKernel::Exchange, flag == "--phrpax-tda")?;
            }
            "--acfd-nodes" => {
                *index += 1;
                self.coupling_constant_nodes = super::value(args, *index, flag)?.parse()?;
                if self.coupling_constant_nodes == 0 {
                    bail!("phRPAx-ACFD requires at least one coupling-constant node");
                }
            }
            "--acfd-kernel" => {
                *index += 1;
                self.acfd_kernel = match super::value(args, *index, flag)?.trim().to_ascii_lowercase().as_str() {
                    "coulomb" | "direct" | "rpa" => AcfdKernel::Coulomb,
                    "antisymmetrized" | "antisymmetrised" | "exchange" | "kx" => AcfdKernel::Antisymmetrized,
                    other => bail!("Unknown @rpa kernel '{other}'. Choose coulomb or antisymmetrized."),
                };
            }
            "--drpa-spectrum" | "--rpa-spectrum" => {
                self.request_rpa_spectrum(ResponseKernel::Direct, false)?;
            }
            "--rpa-tda" => self.request_rpa_spectrum(ResponseKernel::Direct, true)?,
            "--rpa-spin" => {
                *index += 1;
                let value = super::value(args, *index, flag)?;
                match value.trim().to_ascii_lowercase().as_str() {
                    "singlet" | "s" => {
                        self.rpa_spectrum_singlet = true;
                        self.rpa_spectrum_triplet = false;
                    }
                    "triplet" | "t" => {
                        self.rpa_spectrum_singlet = false;
                        self.rpa_spectrum_triplet = true;
                    }
                    "both" | "all" | "singlet+triplet" => {
                        self.rpa_spectrum_singlet = true;
                        self.rpa_spectrum_triplet = true;
                    }
                    other => bail!(
                        "unknown `@rpa spin` value `{other}`; use singlet (the default), \
                         triplet, or both"
                    ),
                }
            }
            "--drpa-ring-series" => {
                // Built from the three-index factors on the imaginary axis.
                self.ring_series = true;
                self.fitted = true;
            }
            "--ring-orders" | "--ring-frequency-points" | "--ring-frequency-scale" | "--ring-grid-check"
            | "--ring-map-order" | "--ring-dense-max" | "--ring-recursion-max" | "--ring-recursion-order"
            | "--ring-cycle-order" => {
                *index += 1;
                let value = super::value(args, *index, flag)?;
                let options = &mut self.ring_series_options;
                match flag {
                    "--ring-orders" => options.max_order = value.parse()?,
                    "--ring-frequency-points" => options.frequency_points = value.parse()?,
                    "--ring-frequency-scale" => options.frequency_scale = value.parse()?,
                    "--ring-grid-check" => {
                        options.check_grid = match value.trim().to_ascii_lowercase().as_str() {
                            "true" | "yes" | "on" | "1" => true,
                            "false" | "no" | "off" | "0" => false,
                            other => bail!("`@rpa grid_check` expects true or false, got `{other}`"),
                        }
                    }
                    "--ring-map-order" => options.map_order = value.parse()?,
                    "--ring-dense-max" => options.dense_max = value.parse()?,
                    "--ring-recursion-max" => options.recursion_max = value.parse()?,
                    "--ring-cycle-order" => options.cycle_order = value.parse()?,
                    _ => options.recursion_order = value.parse()?,
                }
            }
            "--drpa" | "--drpa-plasmon" | "--rpa-plasmon" => {
                self.request_rpa_energy(DirectRpaRoute::Plasmon, ResponseKernel::Direct)?;
            }
            "--drpa-acfd" | "--rpa-acfd" => {
                self.request_rpa_energy(DirectRpaRoute::AdiabaticConnection, ResponseKernel::Direct)?;
            }
            "--gw-contour" | "--gw-cd" => {
                // Contour deformation is built on the three-index tensor;
                // there is no four-centre variant and no point in one, since
                // assembling the exact tensor is the cost it exists to avoid.
                self.contour = true;
                self.fitted = true;
            }
            "--gw-quadrature-points" | "--gw-quadrature-scale" => {
                // Both dRPA-ACFD and contour GW use this imaginary-frequency
                // grid. Only their explicit method/route chooses the kernel.
                *index += 1;
                let value = super::value(args, *index, flag)?;
                match flag {
                    "--gw-quadrature-points" => self.quadrature.points = value.parse()?,
                    "--gw-quadrature-scale" => self.quadrature.scale = value.parse()?,
                    _ => unreachable!("the outer match limits these flags"),
                }
            }
            // Geometry-surface settings. None of them enables GW on its own:
            // they only say which surface a gradient job follows.
            "--gw-state" | "--gw-orbital" | "--gw-ground" | "--gw-cholesky-threshold"
            | "--bse-root" | "--bse-follow" | "--gw-qp-window" | "--gw-qp-min-weight"
            | "--gw-regularization" => {
                *index += 1;
                let value = super::value(args, *index, flag)?;
                let lowered = value.trim().to_ascii_lowercase();
                match flag {
                    "--gw-state" => {
                        self.geometry_state = match lowered.as_str() {
                            "cation" | "ip" | "ionization" | "ionisation" | "n-1" => GwChargedState::Cation,
                            "anion" | "ea" | "attachment" | "n+1" => GwChargedState::Anion,
                            other => bail!("unknown `gw_state` value `{other}`; use cation or anion"),
                        }
                    }
                    "--gw-orbital" => self.geometry_orbital = Some(OrbitalSelector::parse(value)?),
                    "--gw-qp-window" => {
                        self.qp_counts = None;
                        self.qp_window = match lowered.as_str() {
                            "all" | "none" | "off" | "full" => None,
                            counts if counts.contains(':') => {
                                let count = |s: &str| s.trim().parse::<usize>().ok()
                                    .filter(|&n| n > 0).ok_or_else(|| anyhow::anyhow!(
                                        "use positive occupied:virtual counts for gw_qp_window, e.g. 12:12"
                                    ));
                                let (occ, vir) = counts.split_once(':').unwrap();
                                self.qp_counts = Some(behemoth::correlation::gw::QuasiparticleWindow {
                                    occupied: count(occ)?,
                                    virtuals: count(vir)?,
                                });
                                None
                            }
                            number => {
                                let width: f64 = number.parse().map_err(|_| {
                                    anyhow::anyhow!("invalid gw_qp_window `{value}`. Use a width in eV, occupied:virtual counts or all")
                                })?;
                                if !width.is_finite() || width <= 0.0 {
                                    bail!("gw_qp_window requires a finite positive width in eV, occupied:virtual counts or all");
                                }
                                Some(width)
                            }
                        }
                    }
                    "--gw-regularization" => {
                        self.regularization = Some(match lowered.as_str() {
                            "srg" => GwRegularizationChoice::Srg,
                            "none" | "off" | "no" | "false" => GwRegularizationChoice::Off,
                            other => bail!("unknown `gw_regularization` value `{other}`; use srg or none"),
                        })
                    }
                    "--gw-qp-min-weight" => {
                        let weight: f64 = value.parse().map_err(|_| {
                            anyhow::anyhow!("`gw_qp_min_weight` is a spectral weight in [0, 1), not `{value}`")
                        })?;
                        if !(0.0..1.0).contains(&weight) {
                            bail!("`gw_qp_min_weight` must lie in [0, 1); 0 disables the test");
                        }
                        self.qp_min_weight = weight;
                    }
                    "--gw-ground" => {
                        self.ground = match lowered.as_str() {
                            "scf" | "reference" | "mean_field" | "meanfield" => GwGroundState::SelfConsistentField,
                            "rpa" | "drpa" | "exx+rpa" | "hf+rpa" => GwGroundState::Rpa,
                            other => bail!("unknown `gw_ground` value `{other}`; use scf (the default) or rpa"),
                        }
                    }
                    "--gw-cholesky-threshold" => {
                        let threshold: f64 = value.parse()?;
                        if threshold <= 0.0 {
                            bail!("`gw_cholesky_threshold` must be positive, not `{value}`");
                        }
                        self.cholesky_threshold = threshold;
                        self.cholesky = true;
                    }
                    "--bse-root" => {
                        let root: usize = value.parse()?;
                        if root == 0 {
                            bail!("`bse_root` counts from one, matching the printed BSE table");
                        }
                        self.bse_root = root;
                    }
                    _ => {
                        self.bse_follow = match lowered.as_str() {
                            "overlap" | "true" | "yes" | "on" | "follow" => true,
                            "off" | "false" | "no" | "index" | "fixed" => false,
                            other => bail!("unknown `bse_follow` value `{other}`; use overlap (the default) or off"),
                        }
                    }
                }
            }
            "--gw-cholesky" => self.cholesky = true,
            "--gw-ri" | "--gw-fitted" => {
                // Deliberately does NOT set `enabled`. This selects where the
                // integrals come from; it does not ask for a quasiparticle
                // calculation. Setting `enabled` here made
                // `gw_integrals = fitted` silently run a full G0W0 alongside
                // whatever was actually requested, which showed up as density
                // fitting apparently being three times slower and using twice
                // the memory of exact integrals.
                self.fitted = true;
            }
            "--gw-aux" => {
                // Naming a basis is itself a request for fitted integrals;
                // requiring both flags would only create a silently ignored
                // setting. As above, it does not enable the method.
                self.fitted = true;
                *index += 1;
                self.auxiliary_basis =
                    Some(super::value(args, *index, "--gw-aux")?.to_string());
            }
            "--gw-screening-tda" | "--gw-tda-w" => {
                self.tamm_dancoff_screening = true;
            }
            // The frozen-core window is shared by G0W0/evGW/qsGW, BSE, dRPA,
            // dRPA and ACFD, so setting it must not switch G0W0 on: with it in
            // the group below, `method = HF TDHF` + `gw_frozen_core = none` also
            // ran a full G0W0@RHF (dHPALD/cc-pVDZ: 116 s instead of 25 s,
            // 2026-10-03).
            "--gw-frozen-core" | "--gw-frozen-virtual" => {
                *index += 1;
                let value = super::value(args, *index, flag)?;
                if flag == "--gw-frozen-core" {
                    self.frozen_core_policy = FrozenCorePolicy::parse(value)?;
                } else {
                    self.frozen_virtual = value.parse()?;
                }
            }
            "--gw-eta"
            | "--gw-broadening"
            | "--gw-solver"
            | "--gw-scan-window"
            | "--gw-scan-step"
            | "--bse-spin"
            | "--bse-roots"
            | "--frontier-orbitals"
            | "--gw-screening-frozen-core"
            | "--gw-screening-frozen-virtual"
            | "--gw-virtual-cutoff"
            | "--gw-screening-virtual-cutoff"
            | "--gw-weight-warning" => {
                *index += 1;
                let value = super::value(args, *index, flag)?;
                match flag {
                    "--bse-roots" => self.bse_roots = value.parse()?,
                    "--frontier-orbitals" => self.frontier_orbitals = value.parse()?,
                    "--bse-spin" => match value.to_ascii_lowercase().as_str() {
                        "singlet" | "s" => {
                            self.bse_singlet = true;
                            self.bse_triplet = false;
                        }
                        "triplet" | "t" => {
                            self.bse_singlet = false;
                            self.bse_triplet = true;
                        }
                        "both" | "all" => {
                            self.bse_singlet = true;
                            self.bse_triplet = true;
                        }
                        other => bail!(
                            "unknown `@bse spin` value `{other}`; use singlet (the default), \
                             triplet, or both"
                        ),
                    },
                    "--gw-screening-frozen-core" => {
                        self.screening_frozen_core = Some(value.parse()?)
                    }
                    "--gw-screening-frozen-virtual" => {
                        self.screening_frozen_virtual = Some(value.parse()?)
                    }
                    // Written in electronvolts, which is how orbital energies
                    // are read off an output; stored in hartree.
                    "--gw-virtual-cutoff" => {
                        self.virtual_cutoff = Some(electronvolts_to_hartree(value.parse()?))
                    }
                    "--gw-screening-virtual-cutoff" => {
                        self.screening_virtual_cutoff =
                            Some(electronvolts_to_hartree(value.parse()?))
                    }
                    "--gw-eta" | "--gw-broadening" => self.broadening = value.parse()?,
                    "--gw-scan-window" => self.scan_window = value.parse()?,
                    "--gw-scan-step" => self.scan_step = value.parse()?,
                    "--gw-weight-warning" => self.weight_warning = value.parse()?,
                    "--gw-solver" => {
                        self.solver_explicitly_set = true;
                        self.solver = match value.trim().to_ascii_lowercase().as_str() {
                            "newton" | "graphical" | "qp" => QuasiparticleSolver::Newton,
                            "linearised" | "linearized" | "linear" | "lin" => {
                                QuasiparticleSolver::Linearised
                            }
                            "scan" | "spectral" | "molgw" => QuasiparticleSolver::SpectralScan,
                            other => bail!(
                                "unknown `--gw-solver` value `{other}`; use newton (the \
                                 default, as in QuAcK), linearised, or scan (every solution, \
                                 ranked by spectral weight, as in MolGW)"
                            ),
                        }
                    }
                    _ => unreachable!("the outer match limits these flags"),
                }
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// The SRG flow `s` (hartree^-2) of the G0W0/evGW regulariser:
    /// `@gw srg_flow` (shared with qsGW), [`DEFAULT_G0W0_SRG_FLOW`] by default.
    pub fn srg_flow(&self) -> f64 {
        self.srg_flow_explicit.unwrap_or(DEFAULT_G0W0_SRG_FLOW)
    }

    /// The driver-level regulariser for `choice` (`None`: unregularised).
    pub fn self_energy_regularisation(
        &self,
        choice: Option<GwRegularizationChoice>,
    ) -> behemoth::correlation::gw::SelfEnergyRegularisation {
        use behemoth::correlation::gw::SelfEnergyRegularisation as R;
        match choice {
            Some(GwRegularizationChoice::Srg) => R::Srg { flow: self.srg_flow() },
            Some(GwRegularizationChoice::Off) | None => R::None,
        }
    }

    /// The options the drivers consume.
    pub fn options(&self) -> GwOptions {
        GwOptions {
            frozen_core: self.frozen_core,
            frozen_virtual: self.frozen_virtual,
            screening_frozen_core: self.screening_frozen_core,
            screening_frozen_virtual: self.screening_frozen_virtual,
            virtual_cutoff: self.virtual_cutoff,
            screening_virtual_cutoff: self.screening_virtual_cutoff,
            g0w0: G0W0Options {
                // The BSE driver turns this on for itself; a bare GW run has
                // no use for rho once the self-energy is built.
                retain_excitation_densities: false,
                screening: ScreeningOptions {
                    tamm_dancoff: self.tamm_dancoff_screening,
                    kernel: ResponseKernel::Direct,
                },
                broadening: self.broadening,
                regularisation: self.self_energy_regularisation(self.regularization),
                quasiparticle: QuasiparticleOptions {
                    solver: self.solver,
                    scan: SpectralScanOptions {
                        half_width: self.scan_window,
                        step: self.scan_step,
                        ..SpectralScanOptions::default()
                    },
                    ..QuasiparticleOptions::default()
                },
            },
        }
    }

    /// The options a Tamm-Dancoff BSE calculation is run with.
    pub fn bse_options(&self) -> BseOptions {
        BseOptions {
            // Set by the BSE@qsGW paths, which supply the relaxed eigenvalues.
            quasiparticle_energies: None,
            // `method = HF BSE evGW` runs the GW step self-consistently; without it
            // BSE stays at one-shot, which is the historical behaviour.
            self_consistency: self.evgw.then(|| self.evgw_options()),
            // The scan default applies to the GW underneath BSE for the same
            // reason it applies to a bare evGW: a satellite picked up as a
            // quasiparticle propagates into `W` and then into every root.
            gw: if self.evgw {
                self.self_consistent_options()
            } else {
                self.options()
            },
            singlet: self.bse_singlet,
            triplet: self.bse_triplet,
            kernel_broadening: self.broadening,
            // A partial Davidson solve loses high-frequency oscillator strength.
            // Zero requests all poles. The CLI printing limit stays unchanged.
            roots: if self.dipole.requested() { 0 } else { self.bse_roots },
            dynamical: self.bse_dynamical,
            cbse: self.cbse,
            tamm_dancoff: self.bse_tamm_dancoff,
        }
    }

    /// Select screening for this energy independently of any quasiparticle job.
    pub fn galmig_options(&self) -> GalMigG0WcOptions {
        GalMigG0WcOptions {
            frozen_core: self.frozen_core,
            frozen_virtual: self.frozen_virtual,
            screening: ScreeningOptions {
                tamm_dancoff: self.tamm_dancoff_screening,
                kernel: if self.galmig_exchange {
                    ResponseKernel::Exchange
                } else {
                    ResponseKernel::Direct
                },
            },
            broadening: self.broadening,
        }
    }

    /// Options for the direct or static-exchange RPA energy.
    pub fn direct_rpa_options(&self, route: DirectRpaRoute) -> DirectRpaOptions {
        DirectRpaOptions {
            frozen_core: self.frozen_core,
            frozen_virtual: self.frozen_virtual,
            route,
            screening: ScreeningOptions {
                tamm_dancoff: self.tamm_dancoff_screening,
                kernel: self.rpa_energy_kernel,
            },
            quadrature: self.quadrature,
            acfd_kernel: self.acfd_kernel,
            coupling_constant_nodes: self.coupling_constant_nodes,
        }
    }

    /// Whether anything in this module was asked for.
    ///
    /// # Why this is a method rather than a condition at each call site
    ///
    pub fn any_requested(&self) -> bool {
        self.enabled || self.direct_rpa.is_some() || self.galmig || self.rpa_spectrum || self.ring_series
    }

    /// [`Self::options`] with the solver self-consistency needs.
    ///
    /// # Why this no longer overrides the solver
    ///
    /// It used to force the spectral scan. The reason was real: with Newton
    /// restarting from the *reference* energy every cycle, orbital 12 of
    /// water/cc-pVDZ landed on a satellite (`Z = 0.185` against `0.778`), and
    /// because that energy enters the gaps that build `W`, the error spread to
    /// every orbital and the iteration oscillated for fifteen cycles.
    ///
    /// The cause was the starting point, not the solver. Seeding Newton from
    /// the previous cycle's root -- what
    /// [`crate::advanced::correlation::gw::solve_quasiparticle_equation_seeded`] does,
    /// and what QuAcK's `evRGW` does -- fixes it at the source: water then
    /// converges in eight monotonic cycles to a gap of 16.955367 eV against
    /// QuAcK's 16.955404, closer than the scan managed. And it is far cheaper:
    /// on the acryloyl radical the scan was 82% of the whole `evGW` runtime.
    ///
    /// So the ordinary default stands, and this exists only as the seam where
    /// a self-consistency-specific option would go.
    pub fn self_consistent_options(&self) -> GwOptions {
        self.options()
    }

    /// How the self-consistent GW iteration is run.
    pub fn evgw_options(&self) -> EvGwOptions {
        EvGwOptions {
            max_iterations: self.self_consistency_max_iterations,
            // Retain the single-point qsGW default. Restricted qsGW
            // monitors the full canonical Fock residual in Eh, unrestricted
            // qsGW monitors the density commutator. Derivative runs set
            // their tighter fixed-point threshold after resolving defaults.
            convergence: if self.qsgw && !self.threshold_explicitly_set {
                1.0e-5
            } else {
                self.self_consistency_threshold
            },
            diis_vectors: self.self_consistency_diis,
            frozen_screening: self.evgw_frozen_screening,
            satellite_weight: self.self_consistency_satellite_weight,
            qs_regularization: self.qs_regularization,
            // Damping applies to qsGW only; evGW converges without it and
            // would only be slowed down.
            damping: if self.qsgw {
                self.self_consistency_damping
            } else {
                0.0
            },
        }
    }

    /// The manifolds and kernel an RPA spectrum is solved with.
    pub fn rpa_spectrum_options(&self) -> RpaSpectrumOptions {
        RpaSpectrumOptions {
            exchange: self.rpa_spectrum_kernel == ResponseKernel::Exchange,
            tamm_dancoff: self.rpa_tamm_dancoff,
            singlet: self.rpa_spectrum_singlet,
            triplet: self.rpa_spectrum_triplet,
        }
    }

    /// A one-line description of the requested total-energy calculation.
    pub fn direct_rpa_description(&self, route: DirectRpaRoute) -> String {
        let integrals = if self.rpa_energy_fitted() {
            match &self.auxiliary_basis {
                Some(basis) => format!("density-fitted ({basis})"),
                None => "density-fitted".to_string(),
            }
        } else {
            "exact four-centre".to_string()
        };
        let exchange = self.rpa_energy_kernel == ResponseKernel::Exchange;
        let kernel = if exchange { "phRPAx (static exchange)" } else { "direct RPA" };
        let mut text = format!(
            "{kernel} correlation energy from the {}, {integrals} integrals",
            route.name()
        );
        if route == DirectRpaRoute::AdiabaticConnection {
            if exchange {
                text.push_str(&format!(
                    ", {} coupling nodes, {:?} contraction",
                    self.coupling_constant_nodes, self.acfd_kernel
                ));
            } else {
                text.push_str(&format!(", {} imaginary frequencies", self.quadrature.points));
            }
        }
        if self.frozen_core > 0 || self.frozen_virtual > 0 {
            text.push_str(&format!(
                ", {} core and {} virtual orbitals frozen",
                self.frozen_core, self.frozen_virtual
            ));
        }
        text
    }

    /// Check shared numerical input even when the method is dRPA alone.
    /// The positive frequency scale is in Hartree. The contour-specific
    /// compatibility checks only apply to an explicit quasiparticle job.
    pub fn validate(&self) -> Result<()> {
        if let Some(lambda) = self.mp2_fit_lambda {
            if !self.mp2_reference || !lambda.is_finite() || lambda <= 0.0 {
                bail!("mp2_fit_lambda requires an @MP2 spectrum and a finite positive value");
            }
        }
        if self.mp2_reference && (!self.bse || !self.enabled || self.cholesky
            || self.cbse
            || self.contour || self.bse_dynamical || self.evgw_frozen_screening
            || self.ring_series || self.galmig || self.direct_rpa.is_some() || self.rpa_spectrum)
        {
            bail!("The MP2 reference requires a static full or TDA BSE spectrum with G0W0, evGW or qsGW");
        }
        if self.cbse {
            if self.contour || self.cholesky || self.bse_dynamical || (self.qsgw && !self.fitted) {
                bail!("cBSE requires static spectral G0W0 or evGW, or qsGW with @gw integrals = fitted");
            }
            if self.tamm_dancoff_screening {
                bail!("cBSE needs full direct-RPA screening. Select cBSE-TDA for the outer Tamm-Dancoff approximation");
            }
        }
        if self.quadrature.points == 0 {
            bail!("The imaginary-frequency quadrature needs at least one point");
        }
        if !self.quadrature.scale.is_finite() || self.quadrature.scale <= 0.0 {
            bail!("--gw-quadrature-scale must be finite and positive, got {}", self.quadrature.scale);
        }
        if self.tamm_dancoff_screening && (self.rpa_energy_kernel == ResponseKernel::Exchange || self.galmig_exchange) {
            bail!("phRPAx and GalMig-phRPAx energies require coupled response. Use phRPAx-TDA for a separate spectrum.");
        }
        if let Some(DirectRpaRoute::AdiabaticConnection) = self.direct_rpa {
            if self.tamm_dancoff_screening {
                bail!(
                    "the adiabatic-connection route builds the screening on the imaginary axis, \
                     where there is no Tamm-Dancoff variant to select; drop \
                     `@gw screening = tda` or use `method = HF dRPA-plasmon`"
                );
            }
        }
        if !self.broadening.is_finite() || self.broadening < 0.0 {
            bail!(
                "--gw-eta must not be negative, got {}; zero is the default and is exact when \
                 no screening pole coincides with an evaluation frequency",
                self.broadening
            );
        }
        if !self.scan_step.is_finite() || !self.scan_window.is_finite()
            || self.scan_step <= 0.0 || self.scan_window <= self.scan_step
        {
            bail!(
                "--gw-scan-window ({}) must be larger than --gw-scan-step ({}), and both \
                 positive",
                self.scan_window,
                self.scan_step
            );
        }
        if !(0.0..=1.0).contains(&self.weight_warning) {
            bail!(
                "--gw-weight-warning is a spectral weight and must lie in [0,1], got {}",
                self.weight_warning
            );
        }
        if !self.enabled {
            return Ok(());
        }
        if self.contour && self.tamm_dancoff_screening {
            bail!(
                "contour deformation builds the screening on the imaginary axis, where there is \
                 no Tamm-Dancoff variant to select; drop `@gw screening = tda` or use the \
                 spectral self-energy"
            );
        }
        let regularised = self.regularization == Some(GwRegularizationChoice::Srg);
        if regularised && (self.contour || self.qsgw) {
            bail!(
                "`@gw regularization` regularises the spectral G0W0/evGW self-energy; contour \
                 deformation has no such form, and qsGW has its own (`@gw qs_regularization`)"
            );
        }
        Ok(())
    }

    /// A one-line description of what was requested, for the output header.
    pub fn description(&self) -> String {
        let solver = match self.solver {
            QuasiparticleSolver::Newton => "Newton",
            QuasiparticleSolver::Linearised => "linearised",
            QuasiparticleSolver::SpectralScan => "spectral scan",
        };
        let screening = if self.tamm_dancoff_screening {
            "dRPA/TDA"
        } else {
            "dRPA"
        };
        if self.contour {
            let mut text = format!(
                "G0W0, contour deformation on {} imaginary frequencies, dRPA screening, {solver} \
                 quasiparticle equation",
                self.quadrature.points
            );
            if self.frozen_core > 0 || self.frozen_virtual > 0 {
                text.push_str(&format!(
                    ", {} core and {} virtual orbitals frozen",
                    self.frozen_core, self.frozen_virtual
                ));
            }
            return text;
        }
        let integrals = if self.fitted {
            match &self.auxiliary_basis {
                Some(basis) => format!("density-fitted ({basis})"),
                None => "density-fitted".to_string(),
            }
        } else {
            "exact four-centre".to_string()
        };
        let mut text =
            format!("G0W0, {integrals} integrals, {screening} screening, {solver} quasiparticle equation");
        if self.broadening != 0.0 {
            text.push_str(&format!(", eta = {:.4} Eh", self.broadening));
        }
        match self.regularization {
            Some(GwRegularizationChoice::Srg) => {
                text.push_str(&format!(", SRG-regularised self-energy (s = {} Eh^-2)", self.srg_flow()))
            }
            _ => {}
        }
        if self.frozen_core > 0 || self.frozen_virtual > 0 {
            text.push_str(&format!(
                ", {} core and {} virtual orbitals frozen",
                self.frozen_core, self.frozen_virtual
            ));
        }
        text
    }
}
