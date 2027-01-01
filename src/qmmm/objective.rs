//! The QM/MM system as a Cartesian optimizer objective.
//!
//! Energy and gradient come from one evaluation, so both entry points share
//! it; a lone `energy` call still pays for the gradient, which for an SCF
//! method is a small fraction of the cost.

use anyhow::Result;

use crate::optimizer::traits::Objective;

use super::provider::QmmmSystem;

impl Objective for QmmmSystem {
    fn energy(&mut self, x: &[f64]) -> Result<f64> {
        Ok(self.evaluate(x)?.energy.total())
    }

    fn gradient(&mut self, x: &[f64], grad: &mut [f64]) -> Result<()> {
        let evaluation = self.evaluate(x)?;
        grad.copy_from_slice(&evaluation.gradient);
        Ok(())
    }

    fn energy_gradient(&mut self, x: &[f64], grad: &mut [f64]) -> Result<f64> {
        let evaluation = self.evaluate(x)?;
        grad.copy_from_slice(&evaluation.gradient);
        Ok(evaluation.energy.total())
    }
}
