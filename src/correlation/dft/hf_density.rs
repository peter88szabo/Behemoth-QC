//! Non-self-consistent DFA energies on a converged Hartree–Fock density.
//!
//! `E_DFA[P_HF]` = Tr(P h) + `E_J[P]` + a_x E_x^`HF[P]` + E_xc^`DFA[P]` + E_NN.
//! LibXC supplies the already weighted semilocal term of a global hybrid;
//! multiplying that term by (1-a_x) again would be incorrect. The orbitals,
//! eigenvalues and density returned here remain HF quantities. This is an
//! HF-density evaluation, not an automatic claim that density correction
//! improves a particular molecule. No orbital-relaxed derivatives are supplied.

use super::functionals::*;
use super::{
    build_coulomb_matrix, MolecularGrid, MolecularGridOptions, PreparedGgaXcIntegrator,
    PreparedMggaXcIntegrator, PreparedXcIntegrator,
};
use crate::hamiltonian::hartree_fock::{
    self, HartreeFockTwoElectronMode, RhfOptions, RhfResult, UhfResult,
};
use crate::integrals::range_separated_molecular::exchange_matrix;
use crate::molecule::Molecule;
use crate::molecule_integrals::PackedAoEri;
use crate::numeric::memory::{packed_eri_bytes, MemoryBudget};
use anyhow::{ensure, Context, Result};
use ndarray::Array2;

/// Components in Hartree, except the dimensionless grid electron count.
#[derive(Clone, Debug, serde::Serialize)]
pub struct HfDensityEnergy {
    pub hf_reference: f64,
    pub one_electron: f64,
    pub coulomb: f64,
    /// Full-range HF exchange before multiplication by the hybrid fraction.
    pub hf_exchange: f64,
    pub exact_exchange_fraction: f64,
    pub semilocal_xc: f64,
    pub nuclear_repulsion: f64,
    pub total: f64,
    pub integrated_electrons: f64,
}

/// Complete supported semilocal recipe, resolved before starting an HF job.
/// Range separation and nonlocal correlation deliberately use constructors
/// that reject unsupported energy terms instead of silently omitting them.
enum Functional {
    Lda(LibxcAssembledLda),
    Gga(LibxcAssembledGga),
    HybridGga(LibxcHybridGga),
    Mgga(LibxcAssembledMgga),
    HybridMgga(LibxcAssembledHybridMgga),
}

impl Functional {
    /// Parse a LibXC identifier or same-rung X+C assembly. Double hybrids
    /// must use their dedicated PT2 driver and are not HF-density recipes.
    fn parse(spec: &str) -> Result<Self> {
        ensure!(
            ![
                "gga_xc_b97_d",
                "gga_xc_b97_3c",
                "gga_xc_oblyp_d",
                "gga_xc_opwlyp_d",
                "gga_xc_opbe_d"
            ]
            .contains(&spec.trim().to_ascii_lowercase().as_str()),
            "HF-density DFT does not supply the dispersion/composite part of this recipe"
        );
        if matches!(libxc_semilocal_family(spec)?, LibxcSemilocalFamily::Gga) {
            for name in spec.split('+').map(str::trim) {
                ensure!(
                    LibxcGga::new(name)?.vv10_parameters()?.is_none(),
                    "HF-density DFT does not yet include VV10 nonlocal correlation"
                );
            }
        }
        // LibXC does not expose a general PT2-energy contract. Whitelist
        // complete global hybrids here rather than accepting a DH's partial
        // semilocal expression as its complete energy.
        if matches!(
            libxc_semilocal_family(spec)?,
            LibxcSemilocalFamily::HybridGga | LibxcSemilocalFamily::HybridMgga
        ) {
            ensure!([
                "hyb_gga_xc_pbeh", "hyb_gga_xc_b3lyp", "hyb_gga_xc_b3lyp5",
                "hyb_gga_xc_bhandh", "hyb_gga_xc_bhandhlyp", "hyb_gga_xc_b97",
                "hyb_gga_xc_b97_1", "hyb_gga_xc_b97_2", "hyb_gga_xc_mpw1pw",
                "hyb_mgga_xc_tpssh", "hyb_mgga_xc_tpss0", "hyb_mgga_xc_m05",
                "hyb_mgga_xc_m05_2x", "hyb_mgga_xc_m06", "hyb_mgga_xc_m06_2x",
                "hyb_mgga_xc_m06_hf", "hyb_mgga_xc_pw6b95", "hyb_mgga_xc_mn15",
                "hyb_mgga_xc_r2scanh", "hyb_mgga_xc_r2scan0", "hyb_mgga_xc_r2scan50",
            ].contains(&spec.to_ascii_lowercase().as_str()),
                "HF-density DFT supports selected complete global hybrids only; range-separated, VV10 and double-hybrid energies are not connected");
        }
        Ok(match libxc_semilocal_family(spec)? {
            LibxcSemilocalFamily::Lda => Self::Lda(LibxcAssembledLda::parse(spec)?),
            LibxcSemilocalFamily::Gga => Self::Gga(LibxcAssembledGga::parse(spec)?),
            LibxcSemilocalFamily::HybridGga => Self::HybridGga(LibxcHybridGga::new(spec)?),
            LibxcSemilocalFamily::Mgga => Self::Mgga(LibxcAssembledMgga::parse(spec)?),
            LibxcSemilocalFamily::HybridMgga => {
                Self::HybridMgga(LibxcAssembledHybridMgga::parse(spec)?)
            }
        })
    }

    /// The nonlocal exchange coefficient belongs only on the explicit HF
    /// exchange energy, since the LibXC part already includes its own weights.
    fn fraction(&self) -> f64 {
        match self {
            Self::HybridGga(f) => f.exact_exchange_fraction(),
            Self::HybridMgga(f) => f.exact_exchange_fraction(),
            _ => 0.0,
        }
    }

    /// Integrate spin densities on the selected molecular quadrature. Using
    /// the polarized formula also for P_alpha=P_beta tests the spin limit
    /// and keeps tau-dependent functionals tied to the same HF density matrix.
    fn integrate(
        self,
        m: &Molecule,
        o: &RhfOptions,
        grid: &MolecularGridOptions,
        alpha: &Array2<f64>,
        beta: &Array2<f64>,
        memory_mb: usize,
    ) -> Result<(f64, f64)> {
        let grid = MolecularGrid::build(m, grid)?;
        macro_rules! evaluate {
            ($integrator:ident, $f:expr) => {
                $integrator::new(m, o.basis_representation, grid, $f, memory_mb)?
                    .integrate_unrestricted(alpha, beta)?
            };
        }
        let result = match self {
            Self::Lda(f) => evaluate!(PreparedXcIntegrator, f),
            Self::Gga(f) => evaluate!(PreparedGgaXcIntegrator, f),
            Self::HybridGga(f) => evaluate!(PreparedGgaXcIntegrator, f),
            Self::Mgga(f) => evaluate!(PreparedMggaXcIntegrator, f),
            Self::HybridMgga(f) => evaluate!(PreparedMggaXcIntegrator, f),
        };
        Ok((
            result.xc_energy,
            result.integrated_alpha_electrons + result.integrated_beta_electrons,
        ))
    }
}

/// Validate a functional before input dispatch starts HF, using the same
/// constructor as the numerical driver so partial recipes cannot slip through.
pub fn validate_functional(spec: &str) -> Result<()> {
    Functional::parse(spec).map(|_| ())
}

/// Check the model before expensive HF work. Exact ERIs are mandatory in this
/// stage so reference and post-HF Coulomb/exchange use the same Hamiltonian.
/// Budget with the Cartesian count (an upper bound for spherical AOs), leaving
/// half the allocation for SCF matrices, grid integration and worker scratch.
fn prepare(
    m: &mut Molecule,
    o: &RhfOptions,
    spec: &str,
    grid: &MolecularGridOptions,
) -> Result<Functional> {
    ensure!(
        matches!(o.two_electron_mode, HartreeFockTwoElectronMode::Exact),
        "HF-density DFT currently requires exact Gaussian integrals"
    );
    ensure!(
        !o.use_integral_direct_fock && !o.retain_ao_eri_tensor,
        "HF-density DFT requires packed ERIs without an additional dense tensor"
    );
    grid.validate()?;
    let f = Functional::parse(spec)?;
    m.flatten_atom_orbital_info_for_hamiltonian();
    let bytes = packed_eri_bytes(m.ao_data_flat.len()).context("HF-density ERI size overflow")?;
    ensure!(bytes < MemoryBudget::from_megabytes(o.max_memory_mb)?.max_bytes() / 2,
        "HF-density packed ERIs exceed half of max_memory_mb; increase the budget or reduce the basis");
    Ok(f)
}

/// Form each energy independently from a fixed density. With P=P_alpha+P_beta,
/// E_J=Tr(PJ)/2 and E_x=-sum_sigma Tr(P_sigma K_sigma)/2. These conventions
/// recover restricted -Tr(PK[P])/4 and the one-electron J+Ex cancellation.
fn energy(
    m: &Molecule,
    o: &RhfOptions,
    grid: &MolecularGridOptions,
    f: Functional,
    alpha: &Array2<f64>,
    beta: &Array2<f64>,
    h: &Array2<f64>,
    eri: &PackedAoEri,
    enn: f64,
    hf: f64,
) -> Result<HfDensityEnergy> {
    let density = alpha + beta;
    let one_electron = (&density * h).sum();
    let coulomb = build_coulomb_matrix(&density, eri)?.energy;
    let hf_exchange = -0.5
        * ((alpha * exchange_matrix(alpha, eri)?).sum()
            + (beta * exchange_matrix(beta, eri)?).sum());
    // A reference bookkeeping mismatch is a model error, not a grid error:
    // the HF reconstruction contains no numerical quadrature at all.
    ensure!((one_electron + coulomb + hf_exchange + enn - hf).abs() < 1e-7,
        "HF-density reference energy reconstruction failed; external/embedding terms are unsupported");
    let exact_exchange_fraction = f.fraction();
    let (semilocal_xc, integrated_electrons) =
        f.integrate(m, o, grid, alpha, beta, (o.max_memory_mb / 2).max(1))?;
    let total = one_electron + coulomb + exact_exchange_fraction * hf_exchange + semilocal_xc + enn;
    ensure!(
        total.is_finite(),
        "HF-density DFT produced a nonfinite energy"
    );
    Ok(HfDensityEnergy {
        hf_reference: hf,
        one_electron,
        coulomb,
        hf_exchange,
        exact_exchange_fraction,
        semilocal_xc,
        nuclear_repulsion: enn,
        total,
        integrated_electrons,
    })
}

/// Converge closed-shell HF, then evaluate the requested DFA once. Returns the
/// original HF orbitals for honest property/Molden labeling. Geometry is fixed;
/// this energy is not stationary with respect to the DFA orbital rotations.
pub fn restricted(
    m: &mut Molecule,
    o: &RhfOptions,
    spec: &str,
    grid: &MolecularGridOptions,
) -> Result<(RhfResult, HfDensityEnergy)> {
    let f = prepare(m, o, spec, grid)?;
    let r = hartree_fock::restricted_hartree_fock(m, o)?;
    ensure!(
        r.converged && r.embedding.is_none(),
        "HF-density DFT requires converged, unembedded HF"
    );
    let spin_density = &r.density * 0.5;
    let e = energy(
        m,
        o,
        grid,
        f,
        &spin_density,
        &spin_density,
        &r.core_hamiltonian,
        r.packed_ao_electron_repulsion_integrals
            .as_ref()
            .context("missing HF packed ERIs")?,
        r.nuclear_repulsion_energy,
        r.total_energy,
    )?;
    Ok((r, e))
}

/// Converge collinear UHF, preserving its spin contamination diagnostic.
/// UHF currently discards its packed ERIs; rebuild with precisely the same
/// representation, recurrence and screening options for the fixed-density
/// evaluation. No extra HF-density orbital optimization is performed.
pub fn unrestricted(
    m: &mut Molecule,
    o: &RhfOptions,
    spec: &str,
    grid: &MolecularGridOptions,
) -> Result<(UhfResult, HfDensityEnergy)> {
    let f = prepare(m, o, spec, grid)?;
    let r = hartree_fock::unrestricted_hartree_fock(m, o)?;
    ensure!(
        r.converged && r.embedding.is_none(),
        "HF-density DFT requires converged, unembedded HF"
    );
    let eri = hartree_fock::build_packed_eris_for_reference(m, o);
    let e = energy(
        m,
        o,
        grid,
        f,
        &r.alpha_density,
        &r.beta_density,
        &r.core_hamiltonian,
        &eri,
        r.nuclear_repulsion_energy,
        r.total_energy,
    )?;
    Ok((r, e))
}
