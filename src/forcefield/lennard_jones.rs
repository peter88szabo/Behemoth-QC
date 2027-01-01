//! Lennard-Jones 12-6 pair interaction and the combination rules that build
//! cross parameters from per-site values.
//!
//! The `sigma`/`epsilon` form `4 eps [(sigma/r)^12 - (sigma/r)^6]` is used
//! because SPC/Fw is tabulated that way. DREIDING's `R0`/`D0` form is the same
//! function with `R0 = 2^(1/6) sigma` and `D0 = eps`; converting at load time
//! keeps one kernel.

/// How two sites' `(sigma, epsilon)` combine into a pair parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixingRule {
    /// `sigma = (s_i + s_j) / 2`, `eps = sqrt(e_i e_j)` (Lorentz--Berthelot).
    LorentzBerthelot,
    /// `sigma = sqrt(s_i s_j)`, `eps = sqrt(e_i e_j)`; DREIDING's own rule.
    Geometric,
}

impl MixingRule {
    pub fn combine(self, (sigma_i, eps_i): (f64, f64), (sigma_j, eps_j): (f64, f64)) -> (f64, f64) {
        let eps = (eps_i * eps_j).sqrt();
        let sigma = match self {
            Self::LorentzBerthelot => 0.5 * (sigma_i + sigma_j),
            Self::Geometric => (sigma_i * sigma_j).sqrt(),
        };
        (sigma, eps)
    }
}

/// One pair's `(sigma, epsilon)` in bohr and Hartree.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LennardJonesPair {
    pub sigma: f64,
    pub epsilon: f64,
}

impl LennardJonesPair {
    /// Energy of the pair at separation vector `d` (bohr), accumulating the
    /// gradient on atom `i` into `grad_i` and its negative onto `grad_j`.
    ///
    /// Returns the energy. A zero separation is a pathological input, not a
    /// numerical case to survive, so it is reported rather than skipped.
    pub fn energy_and_gradient(
        &self,
        d: [f64; 3],
        grad_i: &mut [f64],
        grad_j: &mut [f64],
    ) -> anyhow::Result<f64> {
        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if r2 <= 0.0 {
            anyhow::bail!("Lennard-Jones pair at zero separation");
        }
        let s2 = self.sigma * self.sigma / r2;
        let s6 = s2 * s2 * s2;
        let s12 = s6 * s6;
        let energy = 4.0 * self.epsilon * (s12 - s6);
        // dE/dr = 4 eps (-12 s12 + 6 s6) / r ; dE/dx_i = dE/dr * d/r
        let de_over_r = 4.0 * self.epsilon * (6.0 * s6 - 12.0 * s12) / r2;
        for k in 0..3 {
            let g = de_over_r * d[k];
            grad_i[k] += g;
            grad_j[k] -= g;
        }
        Ok(energy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minimum_sits_at_two_to_the_sixth_sigma_with_depth_epsilon() {
        let pair = LennardJonesPair { sigma: 3.0, epsilon: 0.2 };
        let r_min = 2f64.powf(1.0 / 6.0) * pair.sigma;
        let mut gi = [0.0; 3];
        let mut gj = [0.0; 3];
        let e = pair.energy_and_gradient([r_min, 0.0, 0.0], &mut gi, &mut gj).unwrap();
        assert!((e + pair.epsilon).abs() < 1e-14, "depth {e}");
        assert!(gi[0].abs() < 1e-12, "gradient at minimum {gi:?}");
        assert!((gi[0] + gj[0]).abs() < 1e-15);
    }

    #[test]
    fn gradient_matches_finite_differences() {
        let pair = LennardJonesPair { sigma: 2.7, epsilon: 0.13 };
        let d = [1.9, -2.4, 0.7];
        let mut gi = [0.0; 3];
        let mut gj = [0.0; 3];
        pair.energy_and_gradient(d, &mut gi, &mut gj).unwrap();
        let h = 1e-6;
        for k in 0..3 {
            let mut plus = d;
            plus[k] += h;
            let mut minus = d;
            minus[k] -= h;
            let ep = pair.energy_and_gradient(plus, &mut [0.0; 3], &mut [0.0; 3]).unwrap();
            let em = pair.energy_and_gradient(minus, &mut [0.0; 3], &mut [0.0; 3]).unwrap();
            let fd = (ep - em) / (2.0 * h);
            assert!((fd - gi[k]).abs() < 1e-7, "axis {k}: fd {fd} vs {}", gi[k]);
        }
    }

    #[test]
    fn mixing_rules_reduce_to_the_site_value_for_identical_sites() {
        for rule in [MixingRule::LorentzBerthelot, MixingRule::Geometric] {
            let (s, e) = rule.combine((3.1, 0.2), (3.1, 0.2));
            assert!((s - 3.1).abs() < 1e-15 && (e - 0.2).abs() < 1e-15);
        }
        let (s_lb, _) = MixingRule::LorentzBerthelot.combine((2.0, 1.0), (4.0, 1.0));
        let (s_g, _) = MixingRule::Geometric.combine((2.0, 1.0), (4.0, 1.0));
        assert!((s_lb - 3.0).abs() < 1e-15 && (s_g - 8f64.sqrt()).abs() < 1e-15);
    }
}
