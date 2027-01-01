//! Reverse contraction of the two occupied/virtual sectors of the static BSE interaction.
//! All spectral energies and Coulomb integrals use atomic units.

use anyhow::{ensure, Result};
use ndarray::{linalg::general_mat_mul, s, Array2, Array3, Array4, ArrayView2};

use super::StaticKernelSeed;

/// A rectangular, row-major set of ordered MO pairs within the Green window.
/// The two mixed sectors use opposite orders, even for real orbitals.
#[derive(Clone, Copy)]
struct Sector {
    p0: usize,
    q0: usize,
    width: usize,
}

impl Sector {
    /// Recover the two Green-window MO indices of a flattened sector row.
    fn pair(self, row: usize) -> (usize, usize) {
        (self.p0 + row / self.width, self.q0 + row % self.width)
    }

    /// Form the spectral transform Y H = rho sqrt(Ω)/(Ω² + η²) for the
    /// requested rows. The precomputed weights contain the entire pole factor.
    fn transform(
        self,
        density: &Array3<f64>,
        weights: &[f64],
        start: usize,
        rows: usize,
    ) -> Array2<f64> {
        let mut panel = Array2::zeros((rows, weights.len()));
        for (r, mut target) in panel.outer_iter_mut().enumerate() {
            let (p, q) = self.pair(start + r);
            for (m, value) in target.iter_mut().enumerate() {
                *value = density[(p, q, m)] * weights[m];
            }
        }
        panel
    }
}

/// Accumulate derivatives at fixed density vertices and fixed square roots L
/// of the screening gaps. The two products of the chain rule share the same
/// back-transform, so each panel needs a single multiply by Q^T.
struct Bars<'a> {
    vertex: &'a Array4<f64>,
    gaps: &'a [f64],
    q: &'a Array2<f64>,
    vertex_bar: &'a mut Array4<f64>,
    gap_bar: &'a mut [f64],
    k_bar: &'a mut Array2<f64>,
}

impl Bars<'_> {
    /// Pull back the panel of dE/dY through Y = u L Q. Here u is the
    /// (pq|jb) vertex, Q diagonalizes the squared RPA frequency matrix.
    fn scatter(&mut self, sector: Sector, start: usize, y_bar: &Array2<f64>) {
        let projected = y_bar.dot(&self.q.t());
        let (_, _, occupied, virtuals) = self.vertex.dim();
        for row in 0..projected.nrows() {
            let (p, q) = sector.pair(start + row);
            for j in 0..occupied {
                for b in 0..virtuals {
                    let r = j * virtuals + b;
                    let value = projected[(row, r)];
                    self.vertex_bar[(p, q, j, b)] += self.gaps[r] * value;
                    self.gap_bar[r] += self.vertex[(p, q, j, b)] * value;
                }
            }
        }
    }

    /// For one rectangular amplitude block C, compute 4 C (Y H)_R and
    /// 4 C^T (Y H)_L. The two K derivatives are transposes, even for
    /// nonsymmetric C. Thus only the smaller left contraction is needed.
    /// No assumption is made about equality of rho(p,q) and rho(q,p).
    fn block(
        &mut self,
        c: ArrayView2<'_, f64>,
        left: Sector,
        right: Sector,
        density: &Array3<f64>,
        weights: &[f64],
    ) {
        let yl = left.transform(density, weights, 0, c.nrows());
        let mut left_bar = Array2::zeros(yl.raw_dim());
        // Retain at most ~2 MiB of right rows per buffer, or a single
        // pole vector if that is larger. The VV sector can dominate.
        let tile = ((256 * 1024) / weights.len().max(1)).max(1);
        for start in (0..c.ncols()).step_by(tile) {
            let end = (start + tile).min(c.ncols());
            let panel = c.slice(s![.., start..end]);
            let yr = right.transform(density, weights, start, end - start);
            general_mat_mul(4.0, &panel, &yr, 1.0, &mut left_bar);
            drop(yr);
            let mut right_bar = panel.t().dot(&yl);
            right_bar *= 4.0;
            self.scatter(right, start, &right_bar);
        }
        let cross = yl.t().dot(&left_bar);
        self.k_bar.scaled_add(-0.5, &cross);
        self.k_bar.scaled_add(-0.5, &cross.t());
        drop(cross);
        self.scatter(left, 0, &left_bar);
    }
}

impl StaticKernelSeed<'_> {
    /// Add dE/dK, dE/du and dE/dL for a static BSE root to the GW
    /// adjoints. Index offset translates the possibly smaller screening
    /// space into the Green window. The spectrum must be complete and
    /// stable, as checked by the parent spectral adjoint.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn accumulate(
        &self,
        offset: usize,
        density: &Array3<f64>,
        excitations: &[f64],
        vertex: &Array4<f64>,
        gaps: &[f64],
        q: &Array2<f64>,
        k_bar: &mut Array2<f64>,
        vertex_bar: &mut Array4<f64>,
        gap_bar: &mut [f64],
    ) -> Result<()> {
        let (_, _, o, v) = vertex.dim();
        ensure!(
            self.resonant.dim() == (o * o, v * v),
            "static BSE A seed shape"
        );
        let eta2 = self.broadening * self.broadening;
        let weights: Vec<f64> = excitations
            .iter()
            .map(|w| w.sqrt() / (w * w + eta2))
            .collect();
        let mut bars = Bars {
            vertex,
            gaps,
            q,
            vertex_bar,
            gap_bar,
            k_bar,
        };
        let occ = offset;
        let vir = offset + o;
        let sector = |p0, q0, width| Sector { p0, q0, width };
        bars.block(
            self.resonant,
            sector(occ, occ, o),
            sector(vir, vir, v),
            density,
            &weights,
        );
        if let Some(c) = &self.coupling {
            ensure!(c.dim() == (o * v, o * v), "static BSE B seed shape");
            bars.block(
                c.view(),
                sector(occ, vir, v),
                sector(vir, occ, o),
                density,
                &weights,
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
