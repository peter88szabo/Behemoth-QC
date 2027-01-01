//! LibXC supplies the method's GGA exchange/correlation and spin potentials.
//! For fixed omega the exchange formula is (1-a_SR) E_x^SR-B88
//! + a_SR E_x^SR-HF + E_x^LR-HF. Both correlation terms stay full range.
//! DSD/DOD fit c_DFT independently of both PT2 spin weights.
//! PT2 is evaluated AFTER convergence; its orbital derivative is not in SCF.
//! Explicit composition also works with LibXC versions without DH entries.
use super::method::DoubleHybridMethod;
use crate::correlation::dft::functionals::{GgaFunctional, GgaOutput, LibxcGga};
use anyhow::Result;

#[derive(Clone)]
pub(super) struct Semilocal {
    method: DoubleHybridMethod,
    exchange: LibxcGga,
    correlation: LibxcGga,
}

impl Semilocal {
    /// Initialize the method's independently weighted GGA components: B88/LYP,
    /// mPW91/LYP, PBE/PBE or PBE/P86(PZ81). Each exchange includes its LDA contribution;
    /// adding Slater exchange separately would double count it. No PT2 is
    /// evaluated here: these handles supply the variational SCF reference.
    pub(super) fn new(method: DoubleHybridMethod) -> Result<Self> {
        let (exchange, correlation) = method.semilocal_components();
        Ok(Self {
            method,
            // ITYH is the short-range B88 recipe of LC-BLYP. Its LibXC
            // default (0.2) is different from both published omega values.
            exchange: match method.omega() {
                Some(omega) => LibxcGga::with_ext_params(exchange, &[("_omega", omega)])?,
                None => LibxcGga::new(exchange)?,
            },
            correlation: LibxcGga::new(correlation)?,
        })
    }

    /// Pass the actual parameterized handles to the response driver.
    /// Reconstructing them from names would lose omega in FXC/KXC.
    pub(super) fn components(self) -> (LibxcGga, LibxcGga) {
        (self.exchange, self.correlation)
    }

    /// Weight energy density AND every first derivative by the same factors.
    fn mix(&self, x: GgaOutput, c: GgaOutput) -> GgaOutput {
        x.scale(1.0 - self.method.exact_exchange())
            .add(c.scale(self.method.semilocal_correlation()))
    }
}

impl GgaFunctional for Semilocal {
    /// Identify the actual variational GGA for reference reuse. Both the
    /// component names and the mixing coefficients matter. PT2 spin
    /// scaling is applied after SCF and does not enter the KS potential.
    fn gradient_parameters(&self) -> Option<Vec<(&'static str, u64)>> {
        let mut keys = vec![
            (
                self.exchange.name(),
                (1.0 - self.method.exact_exchange()).to_bits(),
            ),
            (
                self.correlation.name(),
                self.method.semilocal_correlation().to_bits(),
            ),
        ];
        keys.extend(self.exchange.gradient_parameters()?);
        keys.extend(self.correlation.gradient_parameters()?);
        Some(keys)
    }

    fn name(&self) -> &'static str {
        self.method.name()
    }

    /// Evaluate spin-resolved densities/gradient invariants in atomic units.
    fn evaluate(&self, a: f64, b: f64, aa: f64, ab: f64, bb: f64) -> GgaOutput {
        self.mix(
            self.exchange.evaluate(a, b, aa, ab, bb),
            self.correlation.evaluate(a, b, aa, ab, bb),
        )
    }

    /// Use LibXC's vector interface for each component; temporary storage is
    /// bounded by one integration batch, not the complete molecular grid.
    fn evaluate_batch(
        &self,
        a: &[f64],
        b: &[f64],
        aa: &[f64],
        ab: &[f64],
        bb: &[f64],
        out: &mut [GgaOutput],
    ) {
        let mut c = vec![GgaOutput::default(); out.len()];
        self.exchange.evaluate_batch(a, b, aa, ab, bb, out);
        self.correlation.evaluate_batch(a, b, aa, ab, bb, &mut c);
        for (x, c) in out.iter_mut().zip(c) {
            *x = self.mix(*x, c);
        }
    }

    /// Preserve the existing spin-unpolarized LibXC fast path for RKS.
    fn evaluate_restricted_batch(&self, rho: &[f64], sigma: &[f64], out: &mut [GgaOutput]) {
        let mut c = vec![GgaOutput::default(); out.len()];
        self.exchange.evaluate_restricted_batch(rho, sigma, out);
        self.correlation
            .evaluate_restricted_batch(rho, sigma, &mut c);
        for (x, c) in out.iter_mut().zip(c) {
            *x = self.mix(*x, c);
        }
    }
}
