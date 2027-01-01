//! Optional stopping-criterion overrides shared by geometry workflows.
use anyhow::{bail, ensure, Result};
use behemoth::optimizer::{
    geom_opt::GeomOptOptions, transition_state::TransitionStateOptions,
    ConstrainedOptimizationOptions,
};
#[derive(Debug, Clone, Default)]
pub(crate) struct OptimizationTolerances {
    pub(crate) energy: Option<f64>,
    pub(crate) max_step: Option<f64>,
    pub(crate) rms_step: Option<f64>,
    pub(crate) max_gradient: Option<f64>,
    pub(crate) rms_gradient: Option<f64>,
}
impl OptimizationTolerances {
    pub(crate) fn set(&mut self, flag: &str, text: &str) -> Result<()> {
        let value: f64 = text.parse()?;
        ensure!(
            value.is_finite() && value > 0.,
            "{flag} must be positive and finite"
        );
        *match flag {
            "--opt-energy-tol" => &mut self.energy,
            "--opt-max-step" => &mut self.max_step,
            "--opt-rms-step" => &mut self.rms_step,
            "--opt-max-gradient" => &mut self.max_gradient,
            "--opt-rms-gradient" => &mut self.rms_gradient,
            _ => bail!("Unknown optimization tolerance {flag}"),
        } = Some(value);
        Ok(())
    }
    pub(crate) fn internal(&self, mut o: GeomOptOptions) -> GeomOptOptions {
        if let Some(v) = self.energy {
            o.energy_tol = v;
        }
        if let Some(v) = self.max_step {
            o.max_step = v;
        }
        if let Some(v) = self.rms_step {
            o.rms_step = v;
        }
        if let Some(v) = self.max_gradient {
            o.max_gradient = v;
        }
        if let Some(v) = self.rms_gradient {
            o.g_rms_tol = v;
        }
        o
    }
    pub(crate) fn ts(&self, mut o: TransitionStateOptions) -> TransitionStateOptions {
        if let Some(v) = self.energy {
            o.energy_tol = v;
        }
        if let Some(v) = self.max_step {
            o.max_step = v;
        }
        if let Some(v) = self.rms_step {
            o.rms_step = v;
        }
        if let Some(v) = self.max_gradient {
            o.max_gradient = v;
        }
        if let Some(v) = self.rms_gradient {
            o.rms_gradient = v;
        }
        o
    }
    pub(crate) fn constrained(
        &self,
        mut o: ConstrainedOptimizationOptions,
    ) -> ConstrainedOptimizationOptions {
        if let Some(v) = self.energy {
            o.energy_tol = v;
        }
        if let Some(v) = self.max_step {
            o.max_step = v;
        }
        if let Some(v) = self.rms_step {
            o.rms_step = v;
        }
        if let Some(v) = self.max_gradient {
            o.max_gradient = v;
        }
        if let Some(v) = self.rms_gradient {
            o.rms_gradient = v;
        }
        o
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn optimization_tolerances_reject_invalid_values_and_reach_all_optimizers() {
        let mut t = OptimizationTolerances::default();
        for value in ["0", "-1", "NaN", "inf"] {
            assert!(t.set("--opt-energy-tol", value).is_err());
        }
        t.set("--opt-energy-tol", "2e-7").unwrap();
        t.set("--opt-rms-gradient", "8e-6").unwrap();
        assert_eq!(t.internal(Default::default()).energy_tol, 2e-7);
        assert_eq!(t.internal(Default::default()).g_rms_tol, 8e-6);
        assert_eq!(t.ts(Default::default()).rms_gradient, 8e-6);
        assert_eq!(t.constrained(Default::default()).rms_gradient, 8e-6);
    }
    #[test]
    fn optimization_tolerances_parse_cli_and_input() {
        let args = [
            "--xyz",
            "guess.xyz",
            "--method",
            "xtb",
            "--opt-ts",
            "--opt-energy-tol",
            "3e-7",
            "--opt-max-gradient",
            "2e-5",
        ];
        let cli = super::super::Cli::parse(args.into_iter().map(str::to_string).collect()).unwrap();
        assert_eq!(cli.optimization_tolerances.energy, Some(3e-7));
        assert_eq!(cli.optimization_tolerances.max_gradient, Some(2e-5));
        let path = std::env::temp_dir().join(format!(
            "behemoth-opt-tolerances-{}.inp",
            std::process::id()
        ));
        std::fs::write(
            &path,
            "method = XTB
todo = TS-opt
xyz = [
H 0 0 0
H 0 0 0.74
]
@opt
opt_energy_tol = 3e-7
opt_rms_gradient = 4e-6
end
",
        )
        .unwrap();
        let cli = super::super::Cli::from_input_file(path.to_str().unwrap()).unwrap();
        assert_eq!(cli.optimization_tolerances.energy, Some(3e-7));
        assert_eq!(cli.optimization_tolerances.rms_gradient, Some(4e-6));
        std::fs::remove_file(path).unwrap();
    }
}
