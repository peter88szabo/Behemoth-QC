use anyhow::{ensure, Result};
use ndarray::{Array1, Array2};

use crate::numeric::davidson::DavidsonOperator;

use super::charges::{packed_pair, ContractedCharges, LowdinChargeWorkspace};
use super::configurations::{configuration_coupling, SelectedConfigurations};
use super::types::StddftOptions;

/// Exact factorized application of the selected sTDA response operator.
///
/// The response matrix is dense, but its monopole representation does not
/// require storing all `nconfig * nconfig` elements.  The direct term is a
/// product of two selected transition-charge matrices.  The exchange term is
/// applied by scattering each vector into occupied-by-virtual form and using
/// one pair of matrix products per atom.
pub(crate) struct StddftMatrixOperator<'a> {
    selected: &'a SelectedConfigurations,
    nocc: usize,
    nvirt: usize,
    spin_factor: f64,
    application_diagonal: Array1<f64>,
    selected_q_ia: Array2<f64>,
    selected_p_ia: Array2<f64>,
    p_occupied_by_atom: Vec<Array2<f64>>,
    q_virtual_by_atom: Vec<Array2<f64>>,
}

impl<'a> StddftMatrixOperator<'a> {
    pub(crate) fn new(
        options: &StddftOptions,
        charges: &LowdinChargeWorkspace,
        contracted: &ContractedCharges,
        selected: &'a SelectedConfigurations,
    ) -> Result<Self> {
        let dimension = selected.entries.len();
        ensure!(dimension > 0, "sTDA response operator is empty");
        let natoms = charges.q_ia.ncols();
        ensure!(natoms > 0, "sTDA response operator has no atomic charges");
        ensure!(
            contracted.transition_rows().dim() == charges.q_ia.dim(),
            "sTDA contracted transition-charge dimensions differ"
        );
        ensure!(
            contracted.occupied_pair_rows().dim() == charges.q_ij.dim(),
            "sTDA contracted occupied-pair charge dimensions differ"
        );

        let mut selected_q_ia = Array2::<f64>::zeros((dimension, natoms));
        let mut selected_p_ia = Array2::<f64>::zeros((dimension, natoms));
        for (row, entry) in selected.entries.iter().enumerate() {
            ensure!(
                entry.occupied_local < charges.nocc() && entry.virtual_local < charges.nvirt(),
                "sTDA selected configuration index exceeds the active orbital space"
            );
            let ia = charges.q_ia_index(entry.occupied_local, entry.virtual_local);
            selected_q_ia.row_mut(row).assign(&charges.q_ia.row(ia));
            selected_p_ia
                .row_mut(row)
                .assign(&contracted.transition_rows().row(ia));
        }

        let mut p_occupied_by_atom = Vec::with_capacity(natoms);
        let mut q_virtual_by_atom = Vec::with_capacity(natoms);
        for atom in 0..natoms {
            let mut occupied = Array2::<f64>::zeros((charges.nocc(), charges.nocc()));
            for i in 0..charges.nocc() {
                for j in 0..=i {
                    let value = contracted.occupied_pair_rows()[(packed_pair(i, j), atom)];
                    occupied[(i, j)] = value;
                    occupied[(j, i)] = value;
                }
            }
            p_occupied_by_atom.push(occupied);

            let mut virtuals = Array2::<f64>::zeros((charges.nvirt(), charges.nvirt()));
            for a in 0..charges.nvirt() {
                for b in 0..=a {
                    let value = charges.q_ab[(packed_pair(a, b), atom)];
                    virtuals[(a, b)] = value;
                    virtuals[(b, a)] = value;
                }
            }
            q_virtual_by_atom.push(virtuals);
        }

        // The stored selected diagonal already contains the self direct and
        // exchange terms (plus the orbital gap, local shift, and any PT2
        // downfolding).  The factorized contractions below include their
        // diagonal elements as well, so remove those self terms from the
        // multiplicative base here to count them exactly once.
        let spin_factor = options.spin_channel.direct_factor();
        let mut application_diagonal = Array1::<f64>::zeros(dimension);
        for (row, entry) in selected.entries.iter().enumerate() {
            let direct_self = selected_p_ia.row(row).dot(&selected_q_ia.row(row));
            let exchange_self = (0..natoms)
                .map(|atom| {
                    p_occupied_by_atom[atom][(entry.occupied_local, entry.occupied_local)]
                        * q_virtual_by_atom[atom][(entry.virtual_local, entry.virtual_local)]
                })
                .sum::<f64>();
            application_diagonal[row] =
                entry.configuration.diagonal_energy - spin_factor * direct_self + exchange_self;
        }

        Ok(Self {
            selected,
            nocc: charges.nocc(),
            nvirt: charges.nvirt(),
            spin_factor,
            application_diagonal,
            selected_q_ia,
            selected_p_ia,
            p_occupied_by_atom,
            q_virtual_by_atom,
        })
    }

    fn apply_factorized_block(&self, x: &Array2<f64>) -> Result<Array2<f64>> {
        let dimension = self.selected.entries.len();
        ensure!(
            x.nrows() == dimension,
            "sTDA operator-block dimension mismatch: got {}, expected {}",
            x.nrows(),
            dimension
        );

        let mut out = Array2::<f64>::zeros((dimension, x.ncols()));
        for row in 0..dimension {
            let diagonal = self.application_diagonal[row];
            for vector in 0..x.ncols() {
                out[(row, vector)] = diagonal * x[(row, vector)];
            }
        }

        if self.spin_factor != 0.0 {
            // K X = (q_ia Gamma_K) [q_ia^T X].
            let projected = self.selected_q_ia.t().dot(x);
            let direct = self.selected_p_ia.dot(&projected);
            for row in 0..dimension {
                for vector in 0..x.ncols() {
                    out[(row, vector)] += self.spin_factor * direct[(row, vector)];
                }
            }
        }

        // J X = sum_A P_A(occ,occ) X(occ,virt) Q_A(virt,virt).
        // Missing (unselected) configurations are exactly zero in the
        // scattered amplitude matrix.
        let mut amplitudes = Array2::<f64>::zeros((self.nocc, self.nvirt));
        let mut exchange = Array2::<f64>::zeros((self.nocc, self.nvirt));
        for vector in 0..x.ncols() {
            amplitudes.fill(0.0);
            for (row, entry) in self.selected.entries.iter().enumerate() {
                amplitudes[(entry.occupied_local, entry.virtual_local)] = x[(row, vector)];
            }
            exchange.fill(0.0);
            for atom in 0..self.p_occupied_by_atom.len() {
                let contribution = self.p_occupied_by_atom[atom]
                    .dot(&amplitudes)
                    .dot(&self.q_virtual_by_atom[atom]);
                exchange += &contribution;
            }
            for (row, entry) in self.selected.entries.iter().enumerate() {
                out[(row, vector)] -= exchange[(entry.occupied_local, entry.virtual_local)];
            }
        }
        Ok(out)
    }
}

impl DavidsonOperator for StddftMatrixOperator<'_> {
    fn dimension(&self) -> usize {
        self.selected.entries.len()
    }

    fn diagonal(&self) -> Result<Array1<f64>> {
        Ok(Array1::from_iter(
            self.selected
                .entries
                .iter()
                .map(|entry| entry.configuration.diagonal_energy),
        ))
    }

    fn apply(&self, x: &Array1<f64>) -> Result<Array1<f64>> {
        ensure!(
            x.len() == self.dimension(),
            "sTDA operator-vector dimension mismatch: got {}, expected {}",
            x.len(),
            self.dimension()
        );
        let mut block = Array2::<f64>::zeros((x.len(), 1));
        block.column_mut(0).assign(x);
        Ok(self.apply_factorized_block(&block)?.column(0).to_owned())
    }

    fn apply_block(&self, x: &Array2<f64>) -> Result<Array2<f64>> {
        self.apply_factorized_block(x)
    }
}

/// Build A'_{ia,jb} = delta_ij delta_ab Delta_ia
///                    + s_K (ia|jb)^K - (ij|ab)^J.
pub(crate) fn build_stda_matrix(
    options: &StddftOptions,
    charges: &LowdinChargeWorkspace,
    contracted: &ContractedCharges,
    selected: &SelectedConfigurations,
) -> Array2<f64> {
    let dimension = selected.entries.len();
    let spin_factor = options.spin_channel.direct_factor();
    let mut matrix = Array2::<f64>::zeros((dimension, dimension));
    for row in 0..dimension {
        matrix[(row, row)] = selected.entries[row].configuration.diagonal_energy;
        for column in 0..row {
            let value = configuration_coupling(
                spin_factor,
                charges,
                contracted,
                &selected.entries[row],
                &selected.entries[column],
            );
            matrix[(row, column)] = value;
            matrix[(column, row)] = value;
        }
    }
    matrix
}

/// Build the simplified TD-DFT coupling matrix
///
/// B'_{ia,jb} = s_K (ia|bj)^K - a_x (ib|aj)^K,
///
/// where `s_K` is two for singlets and zero for triplets. Both terms use the
/// Gamma^K transition-charge kernel, exactly as in Eq. 5.81 of the ORCA 6.1
/// manual and Eq. 4 of Bannwarth and Grimme's sTD-DFT paper. This matrix is
/// deliberately not constructed when [`StddftResponseMode::Stda`] is chosen.
pub(crate) fn build_stddft_b_matrix(
    options: &StddftOptions,
    charges: &LowdinChargeWorkspace,
    contracted: &ContractedCharges,
    selected: &SelectedConfigurations,
) -> Array2<f64> {
    let dimension = selected.entries.len();
    let spin_factor = options.spin_channel.direct_factor();
    let mut matrix = Array2::<f64>::zeros((dimension, dimension));
    for row in 0..dimension {
        let left = &selected.entries[row];
        for column in 0..=row {
            let right = &selected.entries[column];
            let direct = contracted.transition_term(
                charges,
                left.occupied_local,
                left.virtual_local,
                right.occupied_local,
                right.virtual_local,
            );
            let crossed_exchange = contracted.transition_term(
                charges,
                left.occupied_local,
                right.virtual_local,
                right.occupied_local,
                left.virtual_local,
            );
            let value = spin_factor * direct - options.exact_exchange * crossed_exchange;
            matrix[(row, column)] = value;
            matrix[(column, row)] = value;
        }
    }
    matrix
}
