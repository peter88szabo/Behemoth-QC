//! Streaming contractions of the whitened three-centre tensor.
//!
//! These are the entry points Behemoth's mean-field and correlated methods
//! actually need. Each one consumes `B_bar` directly and never materializes a
//! four-index array, which is the whole point of resolution of the identity:
//!
//! ```text
//! J_(mu nu)   = sum_Q B_bar_(mu nu)^Q  sum_(la si) D_(la si) B_bar_(la si)^Q
//! K_(mu nu)   = sum_Q sum_i  [sum_la C_(la i) B_bar_(mu la)^Q]
//!                            [sum_si C_(si i) B_bar_(nu si)^Q]
//! B_(ia)^Q    = sum_(mu nu) C_(mu i) C_(nu a) B_bar_(mu nu)^Q
//! ```
//!
//! # Density and packing conventions
//!
//! Densities are spin-summed AO matrices in the same convention the rest of
//! Behemoth uses, so a closed-shell `D` integrates to the electron count and
//! `J` needs no extra factor. Exchange takes occupied orbital coefficients
//! rather than a density, because the `K` contraction is only linear-scaling
//! in the auxiliary index when it goes through orbitals.
//!
//! The packed AO-pair convention means an off-diagonal pair `(mu, nu)` with
//! `mu != nu` appears once but represents two matrix elements. Every routine
//! below therefore weights off-diagonal pairs by two when contracting *into*
//! the auxiliary index, and writes both triangles when contracting out.

use anyhow::{bail, Result};
use ndarray::{Array1, Array2};

use crate::integrals::nao_engine::conventions::symmetric_pair_index;

use super::metric::CoulombMetric;
use super::three_center::ThreeCenterTensor;
use crate::numeric::tensor_contractions::{row_major_matrix_product, symmetric_rank_k_update};

impl ThreeCenterTensor {
    /// Coulomb matrix `J` from a spin-summed AO density.
    pub fn coulomb_matrix(&self, density: &Array2<f64>) -> Result<Array2<f64>> {
        let n = self.orbital_count();
        if density.dim() != (n, n) {
            bail!(
                "density is {:?} but the basis has {n} orbitals",
                density.dim()
            );
        }

        // gamma_Q = sum_(la si) D_(la si) B_bar_(la si)^Q, with the packed
        // pair list visited once and off-diagonals counted twice.
        let mut gamma = Array1::<f64>::zeros(self.rank());
        for lambda in 0..n {
            for sigma in 0..=lambda {
                let weight = if lambda == sigma { 1.0 } else { 2.0 };
                let scaled = weight * density[(lambda, sigma)];
                if scaled == 0.0 {
                    continue;
                }
                let row = self.pair_row(symmetric_pair_index(lambda, sigma));
                for q in 0..self.rank() {
                    gamma[q] += scaled * row[q];
                }
            }
        }

        let mut coulomb = Array2::<f64>::zeros((n, n));
        for mu in 0..n {
            for nu in 0..=mu {
                let row = self.pair_row(symmetric_pair_index(mu, nu));
                let mut value = 0.0;
                for q in 0..self.rank() {
                    value += row[q] * gamma[q];
                }
                coulomb[(mu, nu)] = value;
                coulomb[(nu, mu)] = value;
            }
        }
        Ok(coulomb)
    }

    /// Exchange matrix `K` from occupied orbital coefficients.
    ///
    /// `occupied` is `n_orbitals x n_occupied`. The result is the exchange
    /// matrix for *those* orbitals with unit occupation each, so a restricted
    /// caller supplies its doubly occupied set and applies its own prefactor.
    pub fn exchange_matrix(&self, occupied: &Array2<f64>) -> Result<Array2<f64>> {
        let n = self.orbital_count();
        let (rows, occupied_count) = occupied.dim();
        if rows != n {
            bail!("occupied coefficients have {rows} rows but the basis has {n} orbitals");
        }
        if occupied_count == 0 {
            return Ok(Array2::<f64>::zeros((n, n)));
        }
        let rank = self.rank();
        let occupied_standard = occupied.as_standard_layout();
        let occupied_values = occupied_standard
            .as_slice_memory_order()
            .expect("standard-layout occupied orbitals must be contiguous");

        // Lay every symmetric auxiliary slice below the preceding one, then
        // transform all of them in one BLAS call. The previous implementation
        // issued one tiny GEMM and one tiny SYRK for every Q; on a one-core
        // molecular calculation, dispatch overhead and poor kernel shape cost
        // more than the arithmetic itself.
        let mut slices = vec![0.0; rank * n * n];
        for q in 0..rank {
            for mu in 0..n {
                let row_start = (q * n + mu) * n;
                for nu in 0..n {
                    slices[row_start + nu] = self.pair_row(symmetric_pair_index(mu, nu))[q];
                }
            }
        }
        let mut half = vec![0.0; rank * n * occupied_count];
        row_major_matrix_product(
            rank * n,
            n,
            occupied_count,
            &slices,
            occupied_values,
            &mut half,
        );

        // SYRK wants one row per AO. Reorder only the much smaller half
        // transform so its columns are the combined (Q,i) index.
        let combined = rank * occupied_count;
        let mut contracted = Array2::<f64>::zeros((n, combined));
        let contracted_values = contracted
            .as_slice_memory_order_mut()
            .expect("RI all-Q half transform must be contiguous");
        for q in 0..rank {
            for mu in 0..n {
                let source = (q * n + mu) * occupied_count;
                let target = mu * combined + q * occupied_count;
                contracted_values[target..target + occupied_count]
                    .copy_from_slice(&half[source..source + occupied_count]);
            }
        }

        let mut exchange = Array2::<f64>::zeros((n, n));
        symmetric_rank_k_update(&contracted, 1.0, &mut exchange)?;
        Ok(exchange)
    }

    /// Coulomb-metric fitting coefficients `Gamma_(P,ij)` for occupied pairs.
    ///
    /// The stored tensor is `B_bar = B X`, while a gradient needs
    /// `Gamma = V^+ B = X (B X)`. Transforming `B_bar` to the occupied basis
    /// and multiplying by `X` recovers those coefficients exactly without a
    /// second numerical-grid integration.
    pub(crate) fn orbital_pair_fitting_coefficients(
        &self,
        occupied: &Array2<f64>,
        metric: &CoulombMetric,
    ) -> Result<Array2<f64>> {
        let n = self.orbital_count();
        let (rows, occupied_count) = occupied.dim();
        if rows != n {
            bail!("occupied coefficients have {rows} rows but the basis has {n} orbitals");
        }
        if metric.retained_rank() != self.rank() {
            bail!(
                "metric rank {} does not match the three-centre tensor rank {}",
                metric.retained_rank(),
                self.rank()
            );
        }
        if occupied_count == 0 {
            return Ok(Array2::<f64>::zeros((metric.dimension(), 0)));
        }

        let rank = self.rank();
        let occupied_standard = occupied.as_standard_layout();
        let occupied_values = occupied_standard
            .as_slice_memory_order()
            .expect("standard-layout occupied orbitals must be contiguous");

        // Stack the dense symmetric B_bar^q slices and transform their right
        // AO index together. This is the same large, efficient GEMM used by
        // the exchange matrix contraction.
        let mut slices = vec![0.0; rank * n * n];
        for q in 0..rank {
            for mu in 0..n {
                let row_start = (q * n + mu) * n;
                for nu in 0..n {
                    slices[row_start + nu] = self.pair_row(symmetric_pair_index(mu, nu))[q];
                }
            }
        }
        let mut half = vec![0.0; rank * n * occupied_count];
        row_major_matrix_product(
            rank * n,
            n,
            occupied_count,
            &slices,
            occupied_values,
            &mut half,
        );

        // Contract the remaining AO index. The output column convention is
        // i * n_occ + j, matching the exchange-gradient batch contractions.
        let mut transformed = Array2::<f64>::zeros((rank, occupied_count * occupied_count));
        for q in 0..rank {
            for mu in 0..n {
                let half_start = (q * n + mu) * occupied_count;
                for i in 0..occupied_count {
                    let coefficient = occupied[(mu, i)];
                    if coefficient == 0.0 {
                        continue;
                    }
                    for j in 0..occupied_count {
                        transformed[(q, i * occupied_count + j)] +=
                            coefficient * half[half_start + j];
                    }
                }
            }
        }

        Ok(metric.whitening().dot(&transformed))
    }

    /// Exchange matrix `K` from an AO density rather than from orbitals.
    ///
    /// ```text
    /// K_(mu nu) = sum_(la si) D_(la si) (mu la|nu si)
    ///           = sum_Q [A^Q D A^Q]_(mu nu),   A^Q_(mu la) = B_bar_(mu la)^Q
    /// ```
    ///
    /// The orbital form is cheaper whenever occupied coefficients exist, so
    /// this is for the cycles where they do not: an initial guess supplied as
    /// a density, or a density read back from a restart.
    pub fn exchange_matrix_from_density(&self, density: &Array2<f64>) -> Result<Array2<f64>> {
        let n = self.orbital_count();
        if density.dim() != (n, n) {
            bail!(
                "density is {:?} but the basis has {n} orbitals",
                density.dim()
            );
        }
        let mut exchange = Array2::<f64>::zeros((n, n));
        let mut slice = Array2::<f64>::zeros((n, n));
        for q in 0..self.rank() {
            for mu in 0..n {
                for lambda in 0..=mu {
                    let value = self.pair_row(symmetric_pair_index(mu, lambda))[q];
                    slice[(mu, lambda)] = value;
                    slice[(lambda, mu)] = value;
                }
            }
            let product = slice.dot(density).dot(&slice);
            exchange += &product;
        }
        Ok(exchange)
    }

    /// Occupied-virtual transformed tensor `B_(ia)^Q`, the MP2 input.
    ///
    /// Returned as `(n_occupied * n_virtual) x rank`, row index `i * n_virt + a`.
    pub fn transform_occupied_virtual(
        &self,
        occupied: &Array2<f64>,
        virtual_orbitals: &Array2<f64>,
    ) -> Result<Array2<f64>> {
        let n = self.orbital_count();
        let (occ_rows, occupied_count) = occupied.dim();
        let (virt_rows, virtual_count) = virtual_orbitals.dim();
        if occ_rows != n || virt_rows != n {
            bail!("orbital coefficients do not match the {n}-orbital basis");
        }
        let rank = self.rank();

        let mut result = Array2::<f64>::zeros((occupied_count * virtual_count, rank));
        let mut half = Array2::<f64>::zeros((n, occupied_count));
        for q in 0..rank {
            half.fill(0.0);
            for mu in 0..n {
                for nu in 0..n {
                    let b = self.pair_row(symmetric_pair_index(mu, nu))[q];
                    if b == 0.0 {
                        continue;
                    }
                    for i in 0..occupied_count {
                        half[(mu, i)] += b * occupied[(nu, i)];
                    }
                }
            }
            for i in 0..occupied_count {
                for a in 0..virtual_count {
                    let mut value = 0.0;
                    for mu in 0..n {
                        value += half[(mu, i)] * virtual_orbitals[(mu, a)];
                    }
                    result[(i * virtual_count + a, q)] = value;
                }
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use ndarray::Array2;

    use crate::integrals::nao_engine::auxiliary::{generate_species_auxiliary, AuxiliaryOptions};
    use crate::integrals::nao_engine::auxiliary_basis::MolecularAuxiliary;
    use crate::integrals::nao_engine::conventions::symmetric_pair_index;
    use crate::integrals::nao_engine::grid::molecular_grid::NaoGridOptions;
    use crate::integrals::nao_engine::numerical_gaussian::{
        species_from_gaussian_shells, GaussianShellSpec, TabulationOptions,
    };
    use crate::integrals::nao_engine::ri_v::metric::{CoulombMetric, MetricOptions};
    use crate::integrals::nao_engine::ri_v::three_center::ThreeCenterTensor;
    use crate::integrals::nao_engine::{NaoBasis, NaoGrid, NaoTolerances};

    fn h2_tensor() -> ThreeCenterTensor {
        let orbital = species_from_gaussian_shells(
            1,
            "test-H",
            &[GaussianShellSpec {
                angular_momentum: 0,
                exponents: vec![3.42525091, 0.62391373, 0.16885540],
                coefficients: vec![0.15432897, 0.53532814, 0.44463454],
            }],
            &TabulationOptions::default(),
        )
        .unwrap();
        let auxiliary_species =
            Arc::new(generate_species_auxiliary(&orbital, &AuxiliaryOptions::default()).unwrap());
        let centers = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]];
        let basis = NaoBasis::new(&centers, &[Arc::clone(&orbital), Arc::clone(&orbital)]).unwrap();
        let auxiliary = MolecularAuxiliary::new(
            &centers,
            &[Arc::clone(&auxiliary_species), auxiliary_species],
        )
        .unwrap();
        let cutoffs: Vec<f64> = basis
            .shells()
            .iter()
            .map(|shell| shell.r_cut())
            .chain(auxiliary.placed().iter().map(|p| p.channel.r_cut()))
            .collect();
        let grid = NaoGrid::build(
            &centers,
            &[1, 1],
            &NaoGridOptions {
                radial_shells: 50,
                angular_exactness: 17,
                ..NaoGridOptions::default()
            }
            .covering(cutoffs),
        )
        .unwrap();
        let metric = CoulombMetric::build(&auxiliary, &grid, &MetricOptions::default()).unwrap();
        ThreeCenterTensor::build(&basis, &auxiliary, &grid, &metric, &NaoTolerances::NORMAL)
            .unwrap()
    }

    /// Reference J built by explicitly contracting the reconstructed ERIs.
    fn reference_coulomb(tensor: &ThreeCenterTensor, density: &Array2<f64>) -> Array2<f64> {
        let n = tensor.orbital_count();
        let mut j = Array2::<f64>::zeros((n, n));
        for mu in 0..n {
            for nu in 0..n {
                let mut value = 0.0;
                for lambda in 0..n {
                    for sigma in 0..n {
                        value += density[(lambda, sigma)]
                            * tensor.electron_repulsion(mu, nu, lambda, sigma);
                    }
                }
                j[(mu, nu)] = value;
            }
        }
        j
    }

    /// Reference K built the same way, from the same reconstructed ERIs.
    fn reference_exchange(tensor: &ThreeCenterTensor, occupied: &Array2<f64>) -> Array2<f64> {
        let n = tensor.orbital_count();
        let (_, occ) = occupied.dim();
        let mut density = Array2::<f64>::zeros((n, n));
        for lambda in 0..n {
            for sigma in 0..n {
                let mut value = 0.0;
                for i in 0..occ {
                    value += occupied[(lambda, i)] * occupied[(sigma, i)];
                }
                density[(lambda, sigma)] = value;
            }
        }
        let mut k = Array2::<f64>::zeros((n, n));
        for mu in 0..n {
            for nu in 0..n {
                let mut value = 0.0;
                for lambda in 0..n {
                    for sigma in 0..n {
                        value += density[(lambda, sigma)]
                            * tensor.electron_repulsion(mu, lambda, nu, sigma);
                    }
                }
                k[(mu, nu)] = value;
            }
        }
        k
    }

    #[test]
    fn coulomb_matches_an_explicit_eri_contraction() {
        let tensor = h2_tensor();
        let n = tensor.orbital_count();
        let mut density = Array2::<f64>::zeros((n, n));
        // A generic symmetric density, not a special case.
        for mu in 0..n {
            for nu in 0..=mu {
                let value = 0.35 + 0.2 * (mu as f64) - 0.1 * (nu as f64);
                density[(mu, nu)] = value;
                density[(nu, mu)] = value;
            }
        }
        let streamed = tensor.coulomb_matrix(&density).unwrap();
        let explicit = reference_coulomb(&tensor, &density);
        for mu in 0..n {
            for nu in 0..n {
                assert!(
                    (streamed[(mu, nu)] - explicit[(mu, nu)]).abs() < 1.0e-12,
                    "J({mu},{nu}): {} vs {}",
                    streamed[(mu, nu)],
                    explicit[(mu, nu)]
                );
            }
        }
    }

    #[test]
    fn exchange_matches_an_explicit_eri_contraction() {
        let tensor = h2_tensor();
        let n = tensor.orbital_count();
        let mut occupied = Array2::<f64>::zeros((n, 1));
        occupied[(0, 0)] = 0.62;
        occupied[(1, 0)] = 0.44;
        let streamed = tensor.exchange_matrix(&occupied).unwrap();
        let explicit = reference_exchange(&tensor, &occupied);
        for mu in 0..n {
            for nu in 0..n {
                assert!(
                    (streamed[(mu, nu)] - explicit[(mu, nu)]).abs() < 1.0e-12,
                    "K({mu},{nu}): {} vs {}",
                    streamed[(mu, nu)],
                    explicit[(mu, nu)]
                );
            }
        }
    }

    #[test]
    fn density_and_orbital_exchange_agree() {
        // K[D] with D = C C^T must equal the orbital-driven exchange, which is
        // what lets an SCF start from a density and then switch to orbitals.
        let tensor = h2_tensor();
        let n = tensor.orbital_count();
        let mut occupied = Array2::<f64>::zeros((n, 1));
        occupied[(0, 0)] = 0.58;
        occupied[(1, 0)] = 0.41;
        let mut density = Array2::<f64>::zeros((n, n));
        for lambda in 0..n {
            for sigma in 0..n {
                density[(lambda, sigma)] = occupied[(lambda, 0)] * occupied[(sigma, 0)];
            }
        }
        let from_orbitals = tensor.exchange_matrix(&occupied).unwrap();
        let from_density = tensor.exchange_matrix_from_density(&density).unwrap();
        for mu in 0..n {
            for nu in 0..n {
                assert!(
                    (from_orbitals[(mu, nu)] - from_density[(mu, nu)]).abs() < 1.0e-12,
                    "K({mu},{nu}): {} vs {}",
                    from_orbitals[(mu, nu)],
                    from_density[(mu, nu)]
                );
            }
        }
    }

    #[test]
    fn coulomb_and_exchange_are_symmetric() {
        let tensor = h2_tensor();
        let n = tensor.orbital_count();
        let mut density = Array2::<f64>::zeros((n, n));
        for mu in 0..n {
            density[(mu, mu)] = 1.0;
        }
        let j = tensor.coulomb_matrix(&density).unwrap();
        let mut occupied = Array2::<f64>::zeros((n, 1));
        occupied[(0, 0)] = 0.7;
        occupied[(1, 0)] = 0.3;
        let k = tensor.exchange_matrix(&occupied).unwrap();
        for mu in 0..n {
            for nu in 0..n {
                assert!((j[(mu, nu)] - j[(nu, mu)]).abs() < 1.0e-14);
                assert!((k[(mu, nu)] - k[(nu, mu)]).abs() < 1.0e-14);
            }
        }
    }

    #[test]
    fn occupied_virtual_transform_matches_a_direct_mo_integral() {
        let tensor = h2_tensor();
        let n = tensor.orbital_count();
        let mut occupied = Array2::<f64>::zeros((n, 1));
        occupied[(0, 0)] = 0.55;
        occupied[(1, 0)] = 0.48;
        let mut virtuals = Array2::<f64>::zeros((n, 1));
        virtuals[(0, 0)] = 0.9;
        virtuals[(1, 0)] = -0.8;

        let transformed = tensor
            .transform_occupied_virtual(&occupied, &virtuals)
            .unwrap();

        // (ia|jb) rebuilt from the transformed tensor must equal the same
        // integral assembled directly from AO ERIs.
        let mut from_tensor = 0.0;
        for q in 0..tensor.rank() {
            from_tensor += transformed[(0, q)] * transformed[(0, q)];
        }
        let mut direct = 0.0;
        for mu in 0..n {
            for nu in 0..n {
                for lambda in 0..n {
                    for sigma in 0..n {
                        direct += occupied[(mu, 0)]
                            * virtuals[(nu, 0)]
                            * occupied[(lambda, 0)]
                            * virtuals[(sigma, 0)]
                            * tensor.electron_repulsion(mu, nu, lambda, sigma);
                    }
                }
            }
        }
        assert!(
            (from_tensor - direct).abs() < 1.0e-12,
            "(ia|ia): {from_tensor} vs {direct}"
        );
    }

    #[test]
    fn contractions_reject_mismatched_dimensions() {
        let tensor = h2_tensor();
        let wrong = Array2::<f64>::zeros((5, 5));
        assert!(tensor.coulomb_matrix(&wrong).is_err());
        assert!(tensor.exchange_matrix(&wrong).is_err());
        assert!(tensor.transform_occupied_virtual(&wrong, &wrong).is_err());
        let _ = symmetric_pair_index(0, 0);
    }
}
