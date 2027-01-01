//! Two-spin auxiliary-panel scheduling. One caller owns the
//! process-wide BLAS guard; workers must never acquire nested guards.
use super::*;

impl InCoreRiJk {
    /// Compared with sequential spin builds, retain one more set of panel
    /// results and both gathered occupied matrices. The BLAS worker slab
    /// still uses only the larger spin space, not their sum.
    pub(crate) fn unrestricted_exchange_workspace_bytes(
        &self,
        occupied: [usize; 2],
    ) -> Result<usize> {
        let base = self.exchange_workspace_bytes(occupied[0].max(occupied[1]))?;
        if occupied.contains(&0)
            || rayon::current_num_threads() < 8
            || matches!(
                self.whitened_three_center,
                WhitenedExchangeTensor::Packed(_)
            )
        {
            return Ok(base);
        }
        let n = self.number_of_aos();
        let total = occupied[0]
            .checked_add(occupied[1])
            .ok_or_else(|| anyhow::anyhow!("RI-JK spin orbital count overflow"))?;
        let extra = super::super::ri_jk_gradient::checked_storage_bytes(&[
            &[self.metric_rank().div_ceil(EXCHANGE_AUXILIARY_BLOCK), n, n],
            &[n, total],
        ])?;
        base.checked_add(extra)
            .ok_or_else(|| anyhow::anyhow!("RI-JK spin workspace overflow"))
    }

    pub(crate) fn build_exchange_spins(
        &self,
        orbitals: [&Array2<f64>; 2],
        occupied: [&[usize]; 2],
    ) -> Result<[Array2<f64>; 2]> {
        let n = self.number_of_aos();
        for spin in 0..2 {
            if orbitals[spin].nrows() != n
                || occupied[spin].iter().any(|&i| i >= orbitals[spin].ncols())
            {
                bail!("RI-JK spin exchange has inconsistent orbital dimensions");
            }
        }
        let fallback = || {
            Ok([
                self.build_exchange(orbitals[0], occupied[0])?,
                self.build_exchange(orbitals[1], occupied[1])?,
            ])
        };
        let WhitenedExchangeTensor::Blocked(values) = &self.whitened_three_center else {
            return fallback();
        };
        if occupied.iter().any(|columns| columns.is_empty()) || rayon::current_num_threads() < 8 {
            return fallback();
        }
        let nocc = [occupied[0].len(), occupied[1].len()];
        let total = nocc[0]
            .checked_add(nocc[1])
            .ok_or_else(|| anyhow::anyhow!("RI-JK spin orbital count overflow"))?;
        let blocks = self.metric_rank().div_ceil(EXCHANGE_AUXILIARY_BLOCK);
        let workers = rayon::current_num_threads();
        let m = self.number_of_auxiliaries();
        let bytes = super::super::ri_jk_gradient::checked_storage_bytes(&[
            &[n * (n + 1) / 2, m],
            &[values.len()],
            &[12, m, m],
            &[
                workers,
                2,
                n,
                EXCHANGE_AUXILIARY_BLOCK,
                nocc[0].max(nocc[1]),
            ],
            &[16 + 2 * blocks + workers, n, n],
            &[n, total],
            &[workers, 262144],
        ])?;
        if bytes > MemoryBudget::from_megabytes(self.max_memory_mb)?.max_bytes() {
            return fallback();
        }
        let start = Instant::now();
        let c: [Array2<f64>; 2] = std::array::from_fn(|spin| {
            Array2::from_shape_fn((n, nocc[spin]), |(mu, i)| {
                orbitals[spin][(mu, occupied[spin][i])]
            })
        });
        let _blas = SingleThreadedBlas::acquire();
        let panel_size = EXCHANGE_AUXILIARY_BLOCK * n * n;
        let tasks = (0..2 * blocks)
            .into_par_iter()
            .map(|task| {
                let spin = task % 2;
                let first = task / 2 * panel_size;
                let block = &values[first..(first + panel_size).min(values.len())];
                let width = block.len() / (n * n);
                let linalg = LinAlg::new(Backend::Auto)?;
                let b = ArrayView2::from_shape((n * width, n), block)?;
                let half = linalg.matmul_views(b, c[spin].view());
                let half = if half.is_standard_layout() {
                    half
                } else {
                    half.as_standard_layout().into_owned()
                };
                let slab = half.into_shape((n, width * nocc[spin]))?;
                let mut result = Array2::zeros((n, n));
                symmetric_rank_k_update(&slab, 1.0, &mut result)?;
                Ok(result)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut exchange = [Array2::zeros((n, n)), Array2::zeros((n, n))];
        // Identical auxiliary-panel order for each spin regardless of task scheduling.
        for (task, partial) in tasks.into_iter().enumerate() {
            exchange[task % 2] += &partial;
        }
        profile_stage("exchange", start);
        Ok(exchange)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rijk_spin_panels_match_sequential_and_packed() {
        let molecule = Molecule::new(
            "2
OH
O .1 -.2 .3
H .3 .1 1.4
",
        )
        .basis("def2-svp");
        for representation in [
            RhfBasisRepresentation::Spherical,
            RhfBasisRepresentation::Cartesian,
        ] {
            let mut ri =
                InCoreRiJk::new(&molecule, "def2-universal-jkfit", representation).unwrap();
            let n = ri.number_of_aos();
            let a =
                Array2::from_shape_fn((n, 4), |(i, j)| ((i * 7 + j * 3 + 1) as f64).sin() / 10.0);
            let b =
                Array2::from_shape_fn((n, 3), |(i, j)| ((i * 3 + j * 5 + 2) as f64).cos() / 10.0);
            let packed = whiten_packed_tensor(&ri.three_center, &ri.metric, None).unwrap();
            if rayon::current_num_threads() >= 8 {
                let base = ri.exchange_workspace_bytes(3).unwrap();
                let extra = super::super::super::ri_jk_gradient::checked_storage_bytes(&[
                    &[ri.metric_rank().div_ceil(EXCHANGE_AUXILIARY_BLOCK), n, n],
                    &[n, 5],
                ])
                .unwrap();
                assert_eq!(
                    ri.unrestricted_exchange_workspace_bytes([3, 2]).unwrap(),
                    base + extra
                );
            }
            for cache in 0..2 {
                if cache == 1 {
                    ri.whitened_three_center = WhitenedExchangeTensor::Packed(packed.clone());
                }
                if cache == 1 {
                    assert_eq!(
                        ri.unrestricted_exchange_workspace_bytes([3, 2]).unwrap(),
                        ri.exchange_workspace_bytes(3).unwrap()
                    );
                }
                for columns in [
                    [&[3, 0, 2][..], &[2, 1][..]],
                    [&[][..], &[1][..]],
                    [&[0][..], &[][..]],
                ] {
                    let expected = [
                        ri.build_exchange(&a, columns[0]).unwrap(),
                        ri.build_exchange(&b, columns[1]).unwrap(),
                    ];
                    let actual = ri.build_exchange_spins([&a, &b], columns).unwrap();
                    assert_eq!(actual, ri.build_exchange_spins([&a, &b], columns).unwrap());
                    for spin in 0..2 {
                        assert!(actual[spin]
                            .iter()
                            .zip(&expected[spin])
                            .all(|(x, y)| (x - y).abs() < 1e-10));
                    }
                }
            }
            assert_eq!(
                ri.unrestricted_exchange_workspace_bytes([3, 0]).unwrap(),
                ri.exchange_workspace_bytes(3).unwrap()
            );
            assert!(ri.build_exchange_spins([&a, &b], [&[4], &[0]]).is_err());
            assert!(ri
                .build_exchange_spins([&Array2::zeros((n + 1, 1)), &b], [&[0], &[0]])
                .is_err());
            ri.max_memory_mb = 1;
            assert!(ri.build_exchange_spins([&a, &b], [&[0], &[0]]).is_err());
        }
    }
}
