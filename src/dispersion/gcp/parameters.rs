use anyhow::{bail, Result};

use super::data::{basis_arrays, slater_exponents, MAX_GCP_ELEMENT};

#[derive(Clone, Debug, PartialEq)]
pub struct GcpConfig {
    /// Electronic-structure level used to select the original gCP fit.
    pub method: String,
    /// Orbital basis used to select the original gCP fit.
    pub basis: String,
    /// Molecular pair cutoff in bohr.
    pub cutoff: f64,
    /// Short-range correction cutoff in bohr.
    pub short_range_cutoff: f64,
}

impl GcpConfig {
    pub fn new(method: impl Into<String>, basis: impl Into<String>) -> Self {
        Self {
            method: method.into(),
            basis: basis.into(),
            cutoff: 60.0,
            short_range_cutoff: 60.0,
        }
    }

    pub fn validate_for_atomic_numbers(&self, atomic_numbers: &[usize]) -> Result<()> {
        prepare(atomic_numbers, self).map(|_| ())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Method {
    Hf,
    Dft,
    Hybrid,
    Gga,
    B3lyp,
    Blyp,
    Pbe,
    Tpss,
    Pw6b95,
    Hf3c,
    Pbeh3c,
    Hse3c,
    B973c,
    B3pbe3c,
    R2scan3c,
}

impl Method {
    fn parse(value: &str) -> Result<Self> {
        let normalized = normalize(value);
        match normalized.as_str() {
            "hf" | "rhf" | "uhf" | "rohf" => Ok(Self::Hf),
            "dft" => Ok(Self::Dft),
            "hyb" | "hybrid" => Ok(Self::Hybrid),
            "gga" => Ok(Self::Gga),
            "b3lyp" => Ok(Self::B3lyp),
            "blyp" => Ok(Self::Blyp),
            "pbe" => Ok(Self::Pbe),
            "tpss" => Ok(Self::Tpss),
            "pw6b95" => Ok(Self::Pw6b95),
            "hf3c" => Ok(Self::Hf3c),
            "pbeh3c" => Ok(Self::Pbeh3c),
            "hse3c" => Ok(Self::Hse3c),
            "b973c" => Ok(Self::B973c),
            "b3pbe3c" => Ok(Self::B3pbe3c),
            "r2scan3c" => Ok(Self::R2scan3c),
            _ => bail!(
                "unsupported gCP method {value}; use an original fitted level such as HF, B3LYP, BLYP, TPSS, PW6B95, PBEh-3c, HSE-3c, HF-3c, B97-3c, B3PBE-3c, or r2SCAN-3c"
            ),
        }
    }

    fn is_dft(self) -> bool {
        // This list intentionally mirrors s-dftd3 1.6.0 exactly.
        matches!(
            self,
            Self::Dft | Self::B3lyp | Self::Blyp | Self::Gga | Self::Tpss | Self::Pw6b95
        )
    }

    fn is_hybrid(self) -> bool {
        matches!(self, Self::Hybrid | Self::B3lyp | Self::Pw6b95)
    }

    fn is_gga(self) -> bool {
        matches!(self, Self::Gga | Self::Tpss | Self::Blyp)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct GcpParameters {
    pub effective_numbers: Vec<usize>,
    pub emiss: Vec<f64>,
    pub virtual_orbitals: Vec<f64>,
    pub slater: Vec<f64>,
    pub sigma: f64,
    pub alpha: f64,
    pub beta: f64,
    pub damp: bool,
    pub damping_scale: f64,
    pub damping_exponent: f64,
    pub short_range_bond: bool,
    pub radius_scale: f64,
    pub charge_scale: f64,
    pub hf3c_base: bool,
}

pub(crate) fn prepare(atomic_numbers: &[usize], config: &GcpConfig) -> Result<GcpParameters> {
    if config.cutoff <= 0.0 || config.short_range_cutoff <= 0.0 {
        bail!("gCP cutoffs must be positive");
    }
    let method = Method::parse(&config.method)?;
    let basis = canonical_basis(&config.basis, method)?;
    let (emiss_table, nbas_table) = basis_arrays(basis)?;
    let slater_table = slater_exponents()?;

    let mut sigma = 0.0;
    let mut eta = 0.0;
    let mut eta_special = 0.0;
    let mut alpha = 0.0;
    let mut beta = 0.0;
    let mut damp = false;
    let mut short_range_bond = false;
    let mut radius_scale = 0.0;
    let mut charge_scale = 0.0;
    let mut hf3c_base = false;

    let mut set = |values: (f64, f64, f64, f64)| {
        (sigma, eta, alpha, beta) = values;
    };

    match basis {
        "vmb" | "gcore" | "msvp" => {}
        "sv" => {
            if method == Method::Hf {
                set((0.1724, 1.2804, 0.8568, 1.2342));
            } else if method.is_hybrid() {
                set((0.4048, 1.1626, 0.8652, 1.2375));
            } else if method.is_gga() {
                set((0.2727, 1.4022, 0.8055, 1.3000));
            }
        }
        "sv_p" => {
            if method == Method::Hf {
                set((0.1373, 1.4271, 0.8141, 1.2760));
            } else if method.is_dft() {
                set((0.2424, 1.2371, 0.6076, 1.4078));
            }
        }
        "svx" => {
            if method.is_dft() {
                set((0.1861, 1.3200, 0.6171, 1.4019));
            }
        }
        "svp" => {
            if method == Method::Hf {
                set((0.2054, 1.3157, 0.8136, 1.2572));
            } else if method == Method::Tpss {
                set((0.6647, 1.3306, 1.0792, 1.1651));
            } else if method == Method::Pw6b95 {
                set((0.3098, 1.2373, 0.6896, 1.3347));
            } else if method.is_hybrid() {
                set((0.2990, 1.2605, 0.6438, 1.3694));
            } else if method.is_gga() {
                set((0.6823, 1.2491, 0.8225, 1.2811));
            }
        }
        "svp_old" => {
            if method == Method::Hf {
                set((0.2054, 1.3157, 0.8136, 1.2572));
            } else if method.is_dft() {
                set((0.2990, 1.2605, 0.6438, 1.3694));
            }
        }
        "minis" => {
            if method == Method::Hf {
                set((0.1290, 1.1526, 1.1549, 1.1763));
            } else if method == Method::Tpss {
                set((0.22982, 1.35401, 1.47633, 1.11300));
            } else if method == Method::Pw6b95 {
                set((0.21054, 1.25458, 1.35003, 1.14061));
            } else if method.is_gga() {
                set((0.1566, 1.0271, 1.0732, 1.1968));
            } else if method.is_hybrid() {
                set((0.2059, 0.9722, 1.1961, 1.1456));
            }
        }
        "631gd" => {
            if method == Method::Hf {
                set((0.2048, 1.5652, 0.9447, 1.2100));
            } else if method.is_dft() {
                set((0.3405, 1.6127, 0.8589, 1.2830));
            }
        }
        "tz" => {
            if method == Method::Hf {
                set((0.3127, 1.9914, 1.0216, 1.2833));
            } else if method.is_hybrid() {
                set((0.2905, 2.2495, 0.8120, 1.4412));
            } else if method.is_gga() {
                set((0.1182, 1.0631, 1.0510, 1.1287));
            }
        }
        "deftzvp" => {
            if method == Method::Hf {
                set((0.2600, 2.2448, 0.7998, 1.4381));
            } else if method.is_dft() {
                set((0.2393, 2.2247, 0.8185, 1.4298));
            }
        }
        "ccdz" => {
            if method == Method::Hf {
                set((0.4416, 1.5185, 0.6902, 1.3713));
            } else if method.is_dft() {
                set((0.5383, 1.6482, 0.6230, 1.4523));
            }
        }
        "accdz" => {
            if method == Method::Hf {
                set((0.0748, 0.0663, 0.3811, 1.0155));
            } else if method.is_dft() {
                set((0.1465, 0.0500, 0.6003, 0.8761));
            }
        }
        "pobtz" => {
            if method.is_dft() {
                set((0.1300, 1.3743, 0.4792, 1.3962));
            }
        }
        "minix" => {
            if method == Method::Hf || method == Method::Hf3c {
                set((0.1290, 1.1526, 1.1549, 1.1763));
                hf3c_base = method == Method::Hf3c;
                if hf3c_base {
                    radius_scale = 0.7;
                    charge_scale = 0.03;
                }
            } else if method.is_dft() {
                set((0.2059, 0.9722, 1.1961, 1.1456));
            }
        }
        "2g" => {
            if method == Method::Hf {
                set((0.2461, 1.1616, 0.7335, 1.4709));
            }
        }
        "dzp" => {
            if method == Method::Hf {
                set((0.1443, 1.4547, 0.3711, 1.6300));
            } else if method.is_dft() {
                set((0.2687, 1.4634, 0.3513, 1.6880));
            }
        }
        "dz" => {
            if method == Method::Hf {
                set((0.1059, 1.4554, 0.3711, 1.6342));
            } else if method.is_dft() {
                set((0.2687, 1.4634, 0.3513, 1.6880));
            }
        }
        "def2mtzvp" => {
            if method == Method::B3pbe3c {
                set((1.0, 2.98561, 0.3011, 2.4405));
            }
        }
        "pbeh3c" => {
            if method == Method::Pbeh3c {
                set((1.0, 1.32492, 0.27649, 1.95600));
                damp = true;
            } else if method == Method::Hse3c {
                set((1.0, 1.32378, 0.28314, 1.94527));
                damp = true;
            }
        }
        "lanl2" => {
            if method.is_dft() {
                set((0.3405, 1.6127, 0.8589, 1.2830));
            }
        }
        "def2mtzvpp" => {
            if method == Method::R2scan3c {
                set((1.0, 1.3150, 0.9410, 1.4636));
                eta_special = 1.15;
                damp = true;
            }
        }
        _ => unreachable!("canonical basis must have a parameter branch"),
    }

    if method == Method::B973c {
        short_range_bond = true;
        radius_scale = 10.0;
        charge_scale = 0.08;
    }
    if eta <= 0.0 && !short_range_bond {
        bail!(
            "no original gCP fit exists for method '{}' with basis '{}'",
            config.method,
            config.basis
        );
    }

    let effective_numbers = atomic_numbers
        .iter()
        .map(|&z| effective_atomic_number(z))
        .collect::<Result<Vec<_>>>()?;
    let valence_minimal = basis == "vmb";
    let mut emiss = Vec::with_capacity(atomic_numbers.len());
    let mut virtual_orbitals = Vec::with_capacity(atomic_numbers.len());
    let mut slater = Vec::with_capacity(atomic_numbers.len());
    for &zeff in &effective_numbers {
        let index = zeff - 1;
        emiss.push(emiss_table[index]);
        let electrons = if valence_minimal {
            match zeff {
                5..=10 => zeff - 2,
                11..=18 => zeff - 10,
                _ => zeff,
            }
        } else {
            zeff
        };
        let mut xv = nbas_table[index] - 0.5 * electrons as f64;
        if basis == "def2mtzvpp" {
            xv = match zeff {
                6 => 3.0,
                7 | 8 => 0.5,
                _ => 1.0,
            };
        }
        virtual_orbitals.push(xv);
        let scale = if eta_special > 0.0 && zeff > 10 {
            eta * eta_special
        } else {
            eta
        };
        slater.push(scale * slater_table[index]);
    }

    Ok(GcpParameters {
        effective_numbers,
        emiss,
        virtual_orbitals,
        slater,
        sigma,
        alpha,
        beta,
        damp,
        damping_scale: 4.0,
        damping_exponent: 6.0,
        short_range_bond,
        radius_scale,
        charge_scale,
        hf3c_base,
    })
}

fn canonical_basis(value: &str, method: Method) -> Result<&'static str> {
    if value.trim().is_empty() {
        return match method {
            Method::Hf3c => Ok("minix"),
            Method::Pbeh3c | Method::Hse3c => Ok("pbeh3c"),
            Method::R2scan3c => Ok("def2mtzvpp"),
            Method::B3pbe3c => Ok("def2mtzvp"),
            // B97-3c is defined in def2-mTZVP and carries no fitted gCP
            // term of its own (Table I of J. Chem. Phys. 148, 064104
            // (2018) lists gCP as "No"); this module is used for it purely
            // to supply the SRB short-range basis correction, so the basis
            // name only has to select that method's SRB parameters.
            Method::B973c => Ok("def2mtzvp"),
            _ => bail!("gCP requires a basis name for method-specific parameter selection"),
        };
    }
    let lower = value.to_ascii_lowercase().replace(' ', "");
    if matches!(lower.as_str(), "sv(p)" | "def2sv(p)" | "def2-sv(p)") {
        return Ok("sv_p");
    }
    match normalize(value).as_str() {
        "vmb" => Ok("vmb"),
        "sv" => Ok("sv"),
        "svp" | "def2svp" => Ok("svp"),
        "svpold" => Ok("svp_old"),
        "svpalt" | "def2svphaltc" | "svx" => Ok("svx"),
        "minis" => Ok("minis"),
        "631gd" | "631gs" => Ok("631gd"),
        "tz" | "def2tzvp" => Ok("tz"),
        "deftzvp" | "def1tzvp" => Ok("deftzvp"),
        "ccdz" | "ccpvdz" => Ok("ccdz"),
        "accdz" | "augccpvdz" | "accpvdz" => Ok("accdz"),
        "pobtz" | "pobtzvp" => Ok("pobtz"),
        "minix" | "hf3c" => Ok("minix"),
        "gcore" => Ok("gcore"),
        "2g" | "twog" | "fitg" => Ok("2g"),
        "dzp" => Ok("dzp"),
        "dz" => Ok("dz"),
        "lanl" | "lanl2" | "lanl2dz" => Ok("lanl2"),
        "msvp" | "def2msvp" => Ok("msvp"),
        "pbeh3c" | "hse3c" => Ok("pbeh3c"),
        "mtzvp" | "def2mtzvp" => Ok("def2mtzvp"),
        "mtzvpp" | "def2mtzvpp" | "r2scan3c" => Ok("def2mtzvpp"),
        _ => bail!("unsupported gCP basis {value}"),
    }
}

fn normalize(value: &str) -> String {
    value
        .chars()
        .filter(|character| character.is_ascii_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

fn effective_atomic_number(number: usize) -> Result<usize> {
    let zeff = match number {
        1..=36 => number,
        37..=54 => number - 18,
        55..=57 => number - 36,
        58..=71 | 90..=94 => 21,
        72..=89 => number - 50,
        _ => bail!("gCP supports elements H through Pu (Z=1..94); received Z={number}"),
    };
    debug_assert!((1..=MAX_GCP_ELEMENT).contains(&zeff));
    Ok(zeff)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepares_original_b3lyp_631gd_parameters() {
        let p = prepare(&[1, 6, 8], &GcpConfig::new("b3lyp", "6-31G(d)")).unwrap();
        assert!((p.sigma - 0.3405).abs() < 1.0e-14);
        assert!((p.alpha - 0.8589).abs() < 1.0e-14);
        assert_eq!(p.effective_numbers, vec![1, 6, 8]);
        assert_eq!(p.emiss.len(), 3);
    }

    #[test]
    fn infers_compound_method_basis() {
        let p = prepare(&[1, 6], &GcpConfig::new("pbeh3c", "")).unwrap();
        assert!(p.damp);
        assert_eq!(p.sigma, 1.0);
    }
}
