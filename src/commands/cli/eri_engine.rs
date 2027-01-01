//! Explicit energy-only ERI experiments. The normal CLI default is unchanged.
use super::{Cli, MethodChoice, SpinPol, TwoElectronChoice};
use anyhow::{bail, Result};
use behemoth::driver::CalculationTask;
use behemoth::integrals::eri_z_transform::OsZVariant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EnergyEriEngine {
    HybridOs,
    Os,
    Z(OsZVariant),
}

impl EnergyEriEngine {
    pub fn parse(value: &str) -> Result<Self> {
        Ok(match value.to_ascii_lowercase().as_str() {
            "hybrid-os" => Self::HybridOs,
            "os" => Self::Os,
            "os-z-direct" => Self::Z(OsZVariant::Direct),
            "os-z-cached" => Self::Z(OsZVariant::Cached),
            "os-z-factored" => Self::Z(OsZVariant::Factored),
            "os-z-coeff-dp" => Self::Z(OsZVariant::CoefficientDp),
            _ => bail!(
                "--eri-engine must be hybrid-os, os, os-z-direct, os-z-cached, os-z-factored, or os-z-coeff-dp"
            ),
        })
    }
}

pub(super) fn validate(cli: &Cli) -> Result<()> {
    if cli.eri_engine.is_none() {
        return Ok(());
    }
    if cli.method != MethodChoice::Hf
        || cli.hf3c
        || cli.multiplicity != 1
        || cli.spin != SpinPol::Rhf
        || cli.two_electron != TwoElectronChoice::Exact
        || cli
            .calculation_request()
            .tasks
            .iter()
            .any(|task| *task != CalculationTask::Energy)
        || cli.casci
        || cli.stda
        || cli.stddft
        || cli.exact_response.enabled
    {
        bail!("--eri-engine currently supports only exact closed-shell HF single-point energy calculations (no derivatives or response)");
    }
    Ok(())
}
