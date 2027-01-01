//! Matrix-free products with the same local tensors as the dense
//! state Hessian. The orbital index in the response solver is ia
//! (spin then occupied then virtual), while Reference::map uses ai.
use super::*;

impl Pt2Grid {
    /// Maximum simultaneous trial columns. A fixed width bounds the
    /// working set independently of molecular size and iteration count.
    pub(crate) const ACTION_WIDTH: usize = 24;

    /// Apply 2 w sum_p w_p Z_p^T f_p Z_p to a real block in the complete
    /// rotation space. BLAS multiplies each local transition panel twice,
    /// avoiding a square rotation matrix or a descriptor per AO density.
    /// The map is reused for every nucleus and electric field direction.
    pub(crate) fn state_action(&self, r: &Reference, x: &Mat) -> Result<Mat> {
        let (m, k) = x.dim();
        ensure!(
            m == r.nrot && k <= Self::ACTION_WIDTH && self.spins == r.spins.len(),
            "invalid state XC trial dimensions"
        );
        if m == 0 || k == 0 {
            return Ok(Mat::zeros(x.dim()));
        }
        let mut order = Vec::with_capacity(m);
        for a in &r.spins {
            for i in 0..a.occ {
                for j in 0..r.nao() - a.occ {
                    order.push(a.map[(j, i)]);
                }
            }
        }
        let mut trial = Mat::zeros((m, k));
        for (i, &j) in order.iter().enumerate() {
            trial.row_mut(j).assign(&x.row(i));
        }
        let stride = self.functional.stride();
        let d = stride * self.spins;
        let _guard = SingleThreadedBlas::acquire();
        let parts: Vec<_> = (0..self.workers)
            .into_par_iter()
            .map(|w| {
                let mut out = Mat::zeros((m, k));
                let mut z = vec![0.; BLOCK * d * m];
                let mut zx = vec![0.; BLOCK * d * k];
                let mut field = vec![0.; BLOCK * d * k];
                for b in &self.batches[self.range(w)] {
                    let mo = Block::new(r, stride, &b.planes);
                    for p in 0..b.local.len() {
                        mo.transitions(r, stride, p, &mut z[p * d * m..(p + 1) * d * m]);
                    }
                    let rows = b.local.len() * d;
                    row_major_gemm(
                        false,
                        false,
                        rows,
                        k,
                        m,
                        1.,
                        &z,
                        m,
                        trial.as_slice().unwrap(),
                        k,
                        0.,
                        &mut zx,
                        k,
                    );
                    for (p, l) in b.local.iter().enumerate() {
                        let a = p * d * k..(p + 1) * d * k;
                        apply_local(
                            l,
                            d,
                            k,
                            &zx[a.clone()],
                            &mut field[a],
                            2. * r.weight() * self.grid.weights()[b.start + p],
                        );
                    }
                    row_major_gemm(
                        true,
                        false,
                        m,
                        k,
                        rows,
                        1.,
                        &z,
                        m,
                        &field,
                        k,
                        1.,
                        out.as_slice_mut().unwrap(),
                        k,
                    );
                }
                out
            })
            .collect();
        let result = parts.into_iter().reduce(|a, b| a + b).unwrap();
        Ok(Mat::from_shape_fn((m, k), |(i, j)| result[(order[i], j)]))
    }
}
