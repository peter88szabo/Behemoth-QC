use anyhow::{anyhow, Result};

const KB_HARTREE_PER_K: f64 = 3.166_811_563e-6;

pub fn fermi_occupations(evals: &[f64], nelec: f64, temp_k: f64) -> Result<Vec<f64>> {
    if evals.is_empty() {
        return Ok(Vec::new());
    }
    if nelec < 0.0 {
        return Err(anyhow!("fermi: nelec must be >= 0"));
    }
    if temp_k <= 0.0 {
        return Ok(step_occupations(evals.len(), nelec));
    }
    let kT = KB_HARTREE_PER_K * temp_k;
    if kT <= 0.0 {
        return Ok(step_occupations(evals.len(), nelec));
    }

    let (emin, emax) = evals
        .iter()
        .fold((evals[0], evals[0]), |acc, &e| (acc.0.min(e), acc.1.max(e)));
    let norb = evals.len();
    let nel = nelec.floor().max(0.0) as usize;
    let mu_guess = if nel == 0 {
        evals[0]
    } else if nel >= norb {
        evals[norb - 1]
    } else {
        0.5 * (evals[nel - 1] + evals[nel])
    };
    let mut mu_lo = emin - 100.0 * kT;
    let mut mu_hi = emax + 100.0 * kT;

    let mut n_lo = n_electrons(evals, mu_lo, kT);
    let mut n_hi = n_electrons(evals, mu_hi, kT);
    if nelec > n_hi {
        mu_hi = emax + 1000.0 * kT;
        n_hi = n_electrons(evals, mu_hi, kT);
    }
    if nelec < n_lo {
        mu_lo = emin - 1000.0 * kT;
        n_lo = n_electrons(evals, mu_lo, kT);
    }
    if !(n_lo <= nelec && nelec <= n_hi) {
        return Err(anyhow!("fermi: failed to bracket chemical potential"));
    }

    let mut mu = mu_guess.clamp(mu_lo, mu_hi);
    for _ in 0..200 {
        mu = 0.5 * (mu_lo + mu_hi);
        let n_mu = n_electrons(evals, mu, kT);
        // A loose electron-count tolerance adds chemical-potential noise to
        // the free energy, amplified by nuclear/MM energy differences.
        if (n_mu - nelec).abs() < 1e-14 * nelec.max(1.0) {
            break;
        }
        if n_mu > nelec {
            mu_hi = mu;
        } else {
            mu_lo = mu;
        }
    }

    Ok(evals.iter().map(|&e| fermi(e, mu, kT)).collect())
}

fn fermi(e: f64, mu: f64, kT: f64) -> f64 {
    1.0 / (1.0 + ((e - mu) / kT).exp())
}

fn n_electrons(evals: &[f64], mu: f64, kT: f64) -> f64 {
    evals.iter().map(|&e| fermi(e, mu, kT)).sum()
}

fn step_occupations(n_orb: usize, nelec: f64) -> Vec<f64> {
    let mut occ = vec![0.0f64; n_orb];
    let mut left = nelec;
    for o in occ.iter_mut() {
        if left >= 1.0 {
            *o = 1.0;
            left -= 1.0;
        } else if left > 0.0 {
            *o = left;
            left = 0.0;
        }
    }
    occ
}

pub fn fermi_entropy_hartree_per_k(occupations_by_spin: &[&[f64]]) -> f64 {
    let mut dimensionless = 0.0;
    for occupations in occupations_by_spin {
        for &f in *occupations {
            let f = f.clamp(0.0, 1.0);
            if f > 0.0 {
                dimensionless -= f * f.ln();
            }
            let hole = 1.0 - f;
            if hole > 0.0 {
                dimensionless -= hole * hole.ln();
            }
        }
    }
    KB_HARTREE_PER_K * dimensionless
}

pub fn fermi_entropy_term_hartree(occupations_by_spin: &[&[f64]], temp_k: f64) -> f64 {
    if temp_k <= 0.0 {
        0.0
    } else {
        temp_k * fermi_entropy_hartree_per_k(occupations_by_spin)
    }
}
#[cfg(test)]
mod tests {
    use super::{fermi_entropy_hartree_per_k, fermi_entropy_term_hartree, KB_HARTREE_PER_K};

    #[test]
    fn integer_occupations_have_zero_entropy() {
        let occ_a = [1.0, 0.0];
        let occ_b = [1.0, 0.0];
        assert_eq!(fermi_entropy_term_hartree(&[&occ_a, &occ_b], 300.0), 0.0);
    }

    #[test]
    fn half_occupied_level_has_kb_ln2_entropy() {
        let occ = [0.5];
        let entropy = fermi_entropy_hartree_per_k(&[&occ]);
        assert!((entropy - KB_HARTREE_PER_K * std::f64::consts::LN_2).abs() < 1.0e-16);
    }
}
