//! One occupied-virtual matrix per spin channel.
//!
//! Every quantity in Furche's excited-state equations carries a spin label,
//! and for an unrestricted reference the alpha and beta blocks have different
//! shapes: different occupied counts, different virtual counts. Carrying them
//! as a list rather than as two named fields is what lets the Lagrangian, the
//! Z vector and the two-particle density be written once and loop, with a
//! restricted reference as the one-channel case.
//!
//! The response solver works on a single flattened vector, with the channels
//! stored consecutively. [`SpinBlocks::flatten`] and
//! [`SpinBlocks::from_flat`] are the only two places that ordering is
//! expressed.

use anyhow::{ensure, Context, Result};
use ndarray::Array2;

use super::super::coupled_operator::CoupledOperator;

/// One `(n_occupied, n_virtual)` matrix per spin channel.
#[derive(Clone, Debug)]
pub(crate) struct SpinBlocks(pub Vec<Array2<f64>>);

impl SpinBlocks {
    /// A single channel, which is what a restricted reference has.
    pub(crate) fn single(block: Array2<f64>) -> Self {
        Self(vec![block])
    }

    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    /// The only block, for a restricted caller.
    pub(crate) fn into_single(mut self) -> Result<Array2<f64>> {
        ensure!(
            self.0.len() == 1,
            "expected one spin channel, found {}",
            self.0.len()
        );
        Ok(self.0.pop().expect("length was checked"))
    }

    /// Zero blocks shaped to the operator's channels.
    pub(crate) fn zeros(operator: &dyn CoupledOperator) -> Self {
        Self(
            (0..operator.spin_channels())
                .map(|spin| {
                    Array2::zeros((
                        operator.occupied_orbitals_for(spin).ncols(),
                        operator.virtual_orbitals_for(spin).ncols(),
                    ))
                })
                .collect(),
        )
    }

    /// Checks the blocks against the operator's channel shapes.
    pub(crate) fn validate(&self, operator: &dyn CoupledOperator, what: &str) -> Result<()> {
        ensure!(
            self.0.len() == operator.spin_channels(),
            "{what} has {} spin channels, the operator has {}",
            self.0.len(),
            operator.spin_channels()
        );
        for (spin, block) in self.0.iter().enumerate() {
            let shape = (
                operator.occupied_orbitals_for(spin).ncols(),
                operator.virtual_orbitals_for(spin).ncols(),
            );
            ensure!(
                block.dim() == shape,
                "{what} spin channel {spin} is {:?}, expected {shape:?}",
                block.dim()
            );
        }
        Ok(())
    }

    /// The channels stacked consecutively into one column vector.
    pub(crate) fn flatten(&self, dimension: usize) -> Result<Array2<f64>> {
        let mut values = Vec::with_capacity(dimension);
        for block in &self.0 {
            values.extend(block.iter().copied());
        }
        ensure!(
            values.len() == dimension,
            "the spin blocks hold {} elements, the response space has {dimension}",
            values.len()
        );
        Array2::from_shape_vec((dimension, 1), values)
            .context("could not flatten the spin blocks")
    }

    /// The inverse of [`Self::flatten`], using the operator's channel shapes.
    pub(crate) fn from_flat(operator: &dyn CoupledOperator, flat: &Array2<f64>) -> Result<Self> {
        let values: Vec<f64> = flat.iter().copied().collect();
        let mut blocks = Vec::with_capacity(operator.spin_channels());
        let mut cursor = 0usize;
        for spin in 0..operator.spin_channels() {
            let nocc = operator.occupied_orbitals_for(spin).ncols();
            let nvirt = operator.virtual_orbitals_for(spin).ncols();
            let count = nocc * nvirt;
            ensure!(
                cursor + count <= values.len(),
                "the flattened vector is too short for spin channel {spin}"
            );
            blocks.push(
                Array2::from_shape_vec((nocc, nvirt), values[cursor..cursor + count].to_vec())
                    .context("could not shape a spin block")?,
            );
            cursor += count;
        }
        ensure!(
            cursor == values.len(),
            "the flattened vector has {} trailing elements",
            values.len() - cursor
        );
        Ok(Self(blocks))
    }

    /// `self + factor * other`, channel by channel.
    pub(crate) fn scaled_add(&mut self, factor: f64, other: &Self) -> Result<()> {
        ensure!(
            self.0.len() == other.0.len(),
            "cannot combine spin blocks with different channel counts"
        );
        for (own, extra) in self.0.iter_mut().zip(&other.0) {
            own.scaled_add(factor, extra);
        }
        Ok(())
    }

    /// Every channel negated.
    pub(crate) fn negated(&self) -> Self {
        Self(self.0.iter().map(|block| -block).collect())
    }

    /// Sum of squares over every channel.
    pub(crate) fn squared_norm(&self) -> f64 {
        self.0
            .iter()
            .map(|block| block.iter().map(|v| v * v).sum::<f64>())
            .sum()
    }
}
