//! Polarized third and fourth partials of the LDA energy per volume.
//! LibXC's symmetric spin blocks are indexed by the number of beta
//! derivatives. Keep both spin directions even for a closed shell. Only
//! the final contraction distinguishes charge from spin perturbations.
use super::{ffi, LibxcAssembledLda, LibxcLda};
use anyhow::{ensure, Result};

impl LibxcAssembledLda {
    /// Enumerate exactly the handles contributing to the SCF energy.
    fn components(&self) -> impl Iterator<Item = &LibxcLda> {
        let (first, second) = match self {
            Self::Single(f) => (f, None),
            Self::Pair(f) => (&f.exchange, Some(&f.correlation)),
        };
        std::iter::once(first).chain(second)
    }

    /// Check the initialized handles, including both members of a pair.
    /// The presence of an LXC symbol alone does not imply support.
    pub(crate) fn supports_spin_lxc(&self) -> bool {
        self.components().all(|f| {
            f.supports_fxc() && f.supports_kxc() && f.handle.flags() & ffi::XC_FLAGS_HAVE_LXC != 0
        })
    }

    /// Return e''' and e'''' in atomic units at paired alpha/beta densities.
    /// The multiplicities of mixed derivatives belong to the contraction,
    /// never to the stored partial. LibXC applies its own density cutoff.
    pub(crate) fn spin_high(&self, a: &[f64], b: &[f64]) -> Result<Vec<([f64; 4], [f64; 5])>> {
        ensure!(
            a.len() == b.len() && self.supports_spin_lxc(),
            "invalid or unsupported fourth-order LDA response"
        );
        let n = a.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let rho: Vec<f64> = a.iter().zip(b).flat_map(|(&x, &y)| [x, y]).collect();
        let mut out = vec![([0.; 4], [0.; 5]); n];
        for f in self.components() {
            let mut k = vec![0.; 4 * n];
            let mut l = vec![0.; 5 * n];
            // SAFETY: the live polarized handle reads two densities and
            // writes four or five independent partials per grid point.
            unsafe {
                ffi::xc_lda_kxc(f.handle.pointer, n, rho.as_ptr(), k.as_mut_ptr());
                ffi::xc_lda_lxc(f.handle.pointer, n, rho.as_ptr(), l.as_mut_ptr());
            }
            for (p, (x, y)) in out.iter_mut().enumerate() {
                for j in 0..4 {
                    x[j] += k[4 * p + j];
                }
                for j in 0..5 {
                    y[j] += l[5 * p + j];
                }
            }
        }
        ensure!(
            out.iter()
                .all(|(k, l)| k.iter().chain(l).all(|x| x.is_finite())),
            "non-finite spin LDA partial"
        );
        Ok(out)
    }
}
