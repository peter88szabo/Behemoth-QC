//! Published global and fixed-range GGA double hybrids.
use crate::correlation::frozen_core::FrozenCorePolicy;
use crate::integrals::range_separated::CoulombKernel;

/// GGA double hybrids, including ground-state spin scaling and the
/// explicitly named, version-pinned D3(BJ)/D4 recipes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DoubleHybridMethod {
    /// Grimme, J. Chem. Phys. 124, 034108; DOI 10.1063/1.2148954.
    B2Plyp,
    /// Karton et al., J. Phys. Chem. A 112, 12868–12886; DOI 10.1021/jp801805p.
    B2GpPlyp,
    /// Casanova-Páez, Dardis and Goerigk, DOI 10.1021/acs.jctc.9b00013.
    /// Short-range B88 and HF exchange, long-range HF, ordinary LYP and PT2.
    OmegaB2Plyp,
    /// The fixed-omega B2GP analogue from the same paper.
    OmegaB2GpPlyp,
    /// B2K-PLYP: a_x = 0.72, a_c = 0.42, with complementary B88/LYP.
    /// Published recipe: <https://www.compchem.me/b2gp-plyp>.
    B2KPlyp,
    /// B2T-PLYP: a_x = 0.60, a_c = 0.31, with complementary B88/LYP.
    /// Published recipe: <https://www.compchem.me/b2gp-plyp>.
    B2TPlyp,
    /// Yu, J. Phys. Chem. A; DOI 10.1021/jp5005506.
    /// Original noncovalent-interaction recipe: B88/LYP, a_x=.81, a_c=.55.
    /// No empirical dispersion term is implied by this functional name.
    B2NcPlyp,
    /// Schwabe and Grimme, PCCP 8, 4398–4401; DOI 10.1039/B608478H.
    /// Uses modified PW91 exchange with LYP correlation, a_x=.55, a_c=.25.
    Mpw2Plyp,
    /// Tarnopolsky et al., J. Phys. Chem. A 112, 3; DOI 10.1021/jp710179r.
    /// Kinetics recipe: modified PW91/LYP, a_x=.72, a_c=.42.
    Mpw2KPlyp,
    /// Yu, J. Phys. Chem. A 118, 3175; DOI 10.1021/jp5005506.
    /// Noncovalent recipe: modified PW91/LYP, a_x=.67, a_c=.49.
    /// These coefficients differ from B2NC-PLYP's B88-based recipe.
    Mpw2NcPlyp,
    /// Bremond and Adamo, JCP 135, 024106; DOI 10.1063/1.3604569.
    /// PBE exchange/correlation with a_x=1/2 and a_c=(1/2)^3=1/8.
    Pbe0Dh,
    /// Bremond et al., JCP 141, 031101; DOI 10.1063/1.4890314.
    /// PBE quadratic-integrand model: a_x=(1/3)^(1/3), a_c=1/3.
    PbeQidh,
    /// Bremond et al., JCP 144, 124104; DOI 10.1063/1.4944465.
    /// Preserve the QIDH reference (a_x=3^(-1/3), GGA C=2/3), but use
    /// a_c*(4/3 E_OS + 0 E_SS): the effective OS coefficient is 4/9.
    /// This is distinct from excited-state-fitted SOS-PBE-QIDH recipes.
    Sos1PbeQidh,
    /// Chai and Mao, Chem. Phys. Lett. 538, 121; DOI 10.1016/j.cplett.2012.04.045.
    /// Half MP2 correlation with a_x=a_c^(1/3)=2^(-1/3) and complementary PBE.
    Pbe02,
    /// SOS0-PBE0-2 preserves the PBE0-2 reference and scales OS by 4/3.
    /// Its effective weights are (2/3, 0), not (1/2, 0).
    Sos0Pbe02,
    /// Toulouse et al., JCP 135, 101102; DOI 10.1063/1.3640019.
    /// LS1DH with lambda=3/4.
    /// The linearized density-scaling model gives a_c=lambda^3=27/64.
    Ls1DhPbe,
    /// B2pi-PLYP: B88/LYP with 60% HF and 27% PT2, for pi systems.
    /// Sancho-Garcia and Perez-Jimenez, JCP 131, 084108;
    /// DOI 10.1063/1.3212881. No dispersion is implied by the bare name.
    B2PiPlyp,
    /// Kozuch and Martin, JCC 34, 2327; DOI 10.1002/jcc.23391.
    /// Original 2013 DSD-BLYP fit INCLUDING its two-body D3(BJ) term.
    DsdBlypD3Bj,
    /// Same 2013 fit, with PBE exchange and original P86(PZ81) correlation.
    DsdPbeP86D3Bj,
    /// Original 2019 Table 4 fit; DOI 10.1021/acs.jpca.9b03157.
    /// P86(PZ81), EEQ D4 with ATM, and the frozen-core-fit coefficients.
    RevDsdPbeP86D4,
    /// Original 2019 opposite-spin-only fit from the same Table 4.
    RevDodPbeP86D4,
}

impl DoubleHybridMethod {
    /// Accept literature spellings and historical LibXC identifiers. The
    /// latter select the COMPLETE double hybrid, never its SCF part alone.
    pub fn resolve(name: &str) -> Option<Self> {
        let name = name.trim().to_lowercase();
        let name = name.strip_prefix("libxc:").unwrap_or(&name);
        match name
            .replace(['-', '_', '(', ')'], "")
            .replace('π', "pi")
            .replace('ω', "w")
            .as_str()
        {
            "b2plyp" | "hybggaxcb2plyp" => Some(Self::B2Plyp),
            "b2gpplyp" | "hybggaxcb2gpplyp" => Some(Self::B2GpPlyp),
            "wb2plyp" | "omegab2plyp" => Some(Self::OmegaB2Plyp),
            "wb2gpplyp" | "omegab2gpplyp" => Some(Self::OmegaB2GpPlyp),
            "b2kplyp" => Some(Self::B2KPlyp),
            "b2tplyp" => Some(Self::B2TPlyp),
            "b2ncplyp" => Some(Self::B2NcPlyp),
            "mpw2plyp" => Some(Self::Mpw2Plyp),
            "mpw2kplyp" => Some(Self::Mpw2KPlyp),
            "mpw2ncplyp" => Some(Self::Mpw2NcPlyp),
            "pbe0dh" => Some(Self::Pbe0Dh),
            "pbeqidh" => Some(Self::PbeQidh),
            "sos1pbeqidh" => Some(Self::Sos1PbeQidh),
            "pbe02" => Some(Self::Pbe02),
            "sos0pbe02" => Some(Self::Sos0Pbe02),
            "ls1dhpbe" | "ls1dh" => Some(Self::Ls1DhPbe),
            "b2piplyp" => Some(Self::B2PiPlyp),
            "dsdblypd3bj" | "dsdblyp2013d3bj" => Some(Self::DsdBlypD3Bj),
            "dsdpbep86d3bj" | "dsdpbep862013d3bj" => Some(Self::DsdPbeP86D3Bj),
            "revdsdpbep86d4" | "revdsdpbep862019d4" => Some(Self::RevDsdPbeP86D4),
            "revdodpbep86d4" | "revdodpbep862019d4" => Some(Self::RevDodPbeP86D4),
            _ => None,
        }
    }

    /// Literature name used in final energy tables.
    pub fn name(self) -> &'static str {
        match self {
            Self::B2Plyp => "B2PLYP",
            Self::B2GpPlyp => "B2GP-PLYP",
            Self::OmegaB2Plyp => "ωB2PLYP",
            Self::OmegaB2GpPlyp => "ωB2GP-PLYP",
            Self::B2KPlyp => "B2K-PLYP",
            Self::B2TPlyp => "B2T-PLYP",
            Self::B2NcPlyp => "B2NC-PLYP",
            Self::Mpw2Plyp => "mPW2PLYP",
            Self::Mpw2KPlyp => "mPW2K-PLYP",
            Self::Mpw2NcPlyp => "mPW2NC-PLYP",
            Self::Pbe0Dh => "PBE0-DH",
            Self::PbeQidh => "PBE-QIDH",
            Self::Sos1PbeQidh => "SOS1-PBE-QIDH",
            Self::Pbe02 => "PBE0-2",
            Self::Sos0Pbe02 => "SOS0-PBE0-2",
            Self::Ls1DhPbe => "LS1DH-PBE",
            Self::B2PiPlyp => "B2PI-PLYP",
            Self::DsdBlypD3Bj => "DSD-BLYP-D3(BJ)",
            Self::DsdPbeP86D3Bj => "DSD-PBEP86-D3(BJ)",
            Self::RevDsdPbeP86D4 => "revDSD-PBEP86-D4",
            Self::RevDodPbeP86D4 => "revDOD-PBEP86-D4",
        }
    }

    /// Fixed range parameter in inverse bohr. See also Wang et al.,
    /// Phys. Rev. Research 4, 033147 (2022), Table I and Eq. (1).
    /// Geometry and field differentiation hold this value constant.
    pub fn omega(self) -> Option<f64> {
        match self {
            Self::OmegaB2Plyp => Some(0.30),
            Self::OmegaB2GpPlyp => Some(0.27),
            _ => None,
        }
    }

    /// The weighted radial kernel acts on exchange in the reference and
    /// both TD blocks. Hartree, MP2 and CIS(D) always use bare Coulomb.
    pub fn range_separation(self) -> Option<CoulombKernel> {
        self.omega().map(|omega| CoulombKernel::Separated {
            omega,
            short_range: self.exact_exchange(),
            long_range: 1.0,
        })
    }

    /// Global fraction of exact exchange, or its short-range limit.
    pub fn exact_exchange(self) -> f64 {
        match self {
            Self::B2Plyp | Self::OmegaB2Plyp => 0.53,
            Self::B2GpPlyp | Self::OmegaB2GpPlyp => 0.65,
            Self::B2KPlyp => 0.72,
            Self::B2TPlyp => 0.60,
            Self::B2NcPlyp => 0.81,
            Self::Mpw2Plyp => 0.55,
            Self::Mpw2KPlyp => 0.72,
            Self::Mpw2NcPlyp => 0.67,
            Self::Pbe0Dh => 0.5,
            // Preserve the analytic definition; 69% is only a rounded label.
            Self::PbeQidh | Self::Sos1PbeQidh => (1.0_f64 / 3.0).cbrt(),
            // The analytic relation a_x^3=a_c must not be rounded to 79%.
            Self::Pbe02 | Self::Sos0Pbe02 => 0.5_f64.cbrt(),
            Self::Ls1DhPbe => 0.75,
            Self::B2PiPlyp => 0.60,
            Self::DsdBlypD3Bj => 0.71,
            Self::DsdPbeP86D3Bj | Self::RevDsdPbeP86D4 | Self::RevDodPbeP86D4 => 0.69,
        }
    }

    /// Base mixing fraction a_c in the published correlation model.
    /// For SOS1 this is 1/3 BEFORE spin scaling, not the effective OS weight.
    /// Use `pt2_coefficients` for energy assembly and `semilocal_correlation`
    /// for the SCF potential; they must not be inferred from each other.
    /// DSD/DOD have no common physical a_c: this returns the conventional
    /// normalization 1, with the entire fit in the two spin coefficients.
    pub fn pt2_fraction(self) -> f64 {
        match self {
            Self::B2Plyp | Self::OmegaB2Plyp => 0.27,
            Self::B2GpPlyp | Self::OmegaB2GpPlyp => 0.36,
            Self::B2KPlyp => 0.42,
            Self::B2TPlyp => 0.31,
            Self::B2NcPlyp => 0.55,
            Self::Mpw2Plyp => 0.25,
            Self::Mpw2KPlyp => 0.42,
            Self::Mpw2NcPlyp => 0.49,
            Self::Pbe0Dh => 0.125,
            Self::PbeQidh | Self::Sos1PbeQidh => 1.0 / 3.0,
            Self::Pbe02 | Self::Sos0Pbe02 => 0.5,
            Self::Ls1DhPbe => 27.0 / 64.0,
            Self::B2PiPlyp => 0.27,
            Self::DsdBlypD3Bj
            | Self::DsdPbeP86D3Bj
            | Self::RevDsdPbeP86D4
            | Self::RevDodPbeP86D4 => 1.0,
        }
    }

    /// Fraction of GGA correlation in the variational hybrid reference.
    /// DSD/DOD fit this independently of BOTH spin-resolved PT2 weights.
    /// SOS recipes retain the parent reference, not 1-c_OS correlation.
    pub fn semilocal_correlation(self) -> f64 {
        match self {
            Self::DsdBlypD3Bj => 0.54,
            Self::DsdPbeP86D3Bj => 0.44,
            Self::RevDsdPbeP86D4 => 0.4210,
            Self::RevDodPbeP86D4 => 0.4323,
            _ => 1.0 - self.pt2_fraction(),
        }
    }

    /// Effective (opposite-spin, same-spin) weights of the unscaled KS PT2
    /// energies. The base a_c is already included: never multiply it again.
    /// Keeping this separate from the SCF correlation coefficient preserves
    /// the published orbitals when introducing spin-component scaling.
    pub fn pt2_coefficients(self) -> (f64, f64) {
        match self {
            Self::Sos1PbeQidh => (4.0 / 9.0, 0.0),
            Self::Sos0Pbe02 => (2.0 / 3.0, 0.0),
            Self::DsdBlypD3Bj => (0.47, 0.40),
            Self::DsdPbeP86D3Bj => (0.52, 0.22),
            Self::RevDsdPbeP86D4 => (0.5922, 0.0636),
            Self::RevDodPbeP86D4 => (0.6122, 0.0),
            _ => (self.pt2_fraction(), self.pt2_fraction()),
        }
    }

    /// LibXC identifiers of the complete GGA exchange and correlation terms.
    /// The first term includes LDA exchange: neither Slater exchange nor a
    /// separate LDA correlation contribution should be added to this pair.
    /// SCF scales the pair by (1-a_x, c_DFT); native HF exchange supplies a_x.
    pub(super) fn semilocal_components(self) -> (&'static str, &'static str) {
        match self {
            Self::OmegaB2Plyp | Self::OmegaB2GpPlyp => ("gga_x_ityh", "gga_c_lyp"),
            Self::B2Plyp
            | Self::B2GpPlyp
            | Self::B2KPlyp
            | Self::B2TPlyp
            | Self::B2NcPlyp
            | Self::B2PiPlyp
            | Self::DsdBlypD3Bj => ("gga_x_b88", "gga_c_lyp"),
            Self::Mpw2Plyp | Self::Mpw2KPlyp | Self::Mpw2NcPlyp => ("gga_x_mpw91", "gga_c_lyp"),
            Self::Pbe0Dh
            | Self::PbeQidh
            | Self::Pbe02
            | Self::Sos1PbeQidh
            | Self::Sos0Pbe02
            | Self::Ls1DhPbe => ("gga_x_pbe", "gga_c_pbe"),
            Self::DsdPbeP86D3Bj | Self::RevDsdPbeP86D4 | Self::RevDodPbeP86D4 => {
                ("gga_x_pbe", "gga_c_p86")
            }
        }
    }
}

/// Post-SCF controls. SCF/grid/memory controls remain in `RksOptions`.
#[derive(Clone, Debug)]
pub struct DoubleHybridOptions {
    /// Freeze only the PT2 occupied space; all explicit electrons enter SCF.
    pub frozen_core: FrozenCorePolicy,
    /// Reject occupied–virtual gaps/denominators below this value in Hartree.
    pub denominator_tolerance: f64,
}

impl Default for DoubleHybridOptions {
    fn default() -> Self {
        Self {
            frozen_core: FrozenCorePolicy::ChemicalCore,
            denominator_tolerance: 1e-10,
        }
    }
}
