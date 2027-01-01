//! The ffAC0 class-IIIa pp replacement for a spin-orbital reference (any
//! multiplicity).
//!
//! The spin-free version (`ffac0`) sums the coupling over the two spin types
//! of a singlet and multiplies the energy by 2. In spin orbitals nothing is
//! summed: `a`, `t`, `i`, `u` are spin orbitals and, before that summation
//! (derivation in `ffac0`, JPCL 2024 SI eq S.2 for a natural-spin-orbital CAS
//! reference),
//!
//! ```text
//! A1_ai[t,u] = -n_u [(ai|tu) - (au|ti)] + sum_xy Gamma_tuyx [(ay|xi) - (ai|xy)]
//!              + delta_tu (f_ai / 2 - n_t F^I_ai)
//! ```
//!
//! with `Gamma` the spin-orbital active 2-RDM (Behemoth convention, `x`, `y`
//! over all active spin orbitals) and spin-orbital integrals (zero across
//! spins, so the exchange-like `(au|ti)` survives only for `t`, `u` of the
//! spin of `a`, `i`). The direct integral `(ai|tu)` needs `a`, `i` of one spin
//! `s` and `t`, `u` of one spin `tau`; the (va) attachment modes of spin `tau`
//! are the EA-EKT modes of the ph Oa blocks of spin `tau`, the (oa) removal
//! modes the IP-EKT modes of the ph Av blocks of spin `tau`:
//!
//! ```text
//! E_pp(IIIa) = sum_s sum_(a,i of spin s) sum_tau sum_kl (C^T A~1 C')_kl (C^T T C')_kl / (omega_l - omega_k)
//! ```
//!
//! For a singlet in spin orbitals this equals the spin-free `ffac0` (tested).

use std::time::Instant;

use anyhow::{ensure, Result};
use ndarray::parallel::prelude::*;
use ndarray::Array2;

use super::ffac0::{factor_product, gather, product, PpReplacement};
use super::mo_factors::MoFactors;
use super::pair_space::{PairSpace, Sector};
use super::reference::{AcReference, SpinConvention};
use super::zero_coupling::{BlockModes, ZeroCoupling};

/// EKT modes of one spin, from a ph zero-coupling block.
struct SpinModes {
    actives: Vec<usize>,
    lambda: Vec<f64>,
    vectors: Array2<f64>,
}

/// EA (`Sector::Oa`) or IP (`Sector::Av`) modes of spin `spin`, from the first
/// block of that sector whose outer orbital has that spin.
fn modes_of_spin(reference: &AcReference, pairs: &PairSpace, zero: &ZeroCoupling, sector: Sector, spin: u8) -> Option<SpinModes> {
    let blocks = match sector {
        Sector::Oa => &pairs.inactive_blocks,
        Sector::Av => &pairs.virtual_blocks,
        _ => return None,
    };
    let &(outer, (start, end)) = blocks.iter().find(|(p, _)| reference.spin[*p] == spin)?;
    let BlockModes::Dense { omega, u, .. } = zero.blocks.iter().find(|b| b.start() == start)? else { return None };
    let shift = reference.fock[(outer, outer)];
    let (actives, lambda): (Vec<usize>, Vec<f64>) = match sector {
        Sector::Oa => (pairs.pairs[start..end].iter().map(|p| p.p).collect(), omega.iter().map(|w| w + shift).collect()),
        _ => (pairs.pairs[start..end].iter().map(|p| p.q).collect(), omega.iter().map(|w| w - shift).collect()),
    };
    Some(SpinModes { actives, lambda, vectors: u.clone() })
}

/// `E_pp(IIIa)` of a spin-orbital reference from its spin-orbital factors.
pub fn pp_class_iiia_spin_orbital(reference: &AcReference, pairs: &PairSpace, zero: &ZeroCoupling, factors: &MoFactors) -> Result<PpReplacement> {
    let start = Instant::now();
    ensure!(reference.convention == SpinConvention::SpinOrbital, "pp_class_iiia_spin_orbital needs a spin-orbital reference");
    let n = reference.number_of_orbitals();
    ensure!(factors.left.len() == n && factors.right.len() == n, "pp class IIIa needs the all-orbital factors");
    let ea: Vec<Option<SpinModes>> = (0..2).map(|s| modes_of_spin(reference, pairs, zero, Sector::Oa, s)).collect();
    let ip: Vec<Option<SpinModes>> = (0..2).map(|s| modes_of_spin(reference, pairs, zero, Sector::Av, s)).collect();
    let virtuals = &reference.virtual_orbitals;
    // Frozen core orbitals are not correlated (`PairSpace::frozen`).
    let correlated: Vec<usize> = reference.inactive.iter().copied().filter(|i| pairs.frozen.binary_search(i).is_err()).collect();
    let inactives = &correlated;
    let active = &reference.active;
    let (nv, no, na) = (virtuals.len(), inactives.len(), active.len());
    if na == 0 || nv == 0 || no == 0 {
        return Ok(PpReplacement { pp_iiia: 0.0, attachment_modes: 0, removal_modes: 0, smallest_denominator: f64::INFINITY, seconds: start.elapsed().as_secs_f64() });
    }
    let occ = &reference.occupations;
    let position = |t: usize| active.iter().position(|&x| x == t).expect("active spin orbital");

    let coulomb = factor_product(&gather(factors, virtuals, inactives), &gather(factors, active, active)); // (ai|xy)
    let crossed = factor_product(&gather(factors, virtuals, active), &gather(factors, active, inactives)); // (ay|xi)
    // Gamma_tuyx as [(y,x),(t,u)] and [(x,y),(t,u)]
    let gamma = &reference.active_two_rdm;
    let mut gamma_yx = Array2::<f64>::zeros((na * na, na * na));
    let mut gamma_xy = Array2::<f64>::zeros((na * na, na * na));
    for t in 0..na {
        for u in 0..na {
            for y in 0..na {
                for x in 0..na {
                    let value = gamma[(t, u, y, x)];
                    gamma_yx[(y * na + x, t * na + u)] = value;
                    gamma_xy[(x * na + y, t * na + u)] = value;
                }
            }
        }
    }
    let mut crossed_ai = Array2::<f64>::zeros((nv * no, na * na));
    for a in 0..nv {
        for i in 0..no {
            for y in 0..na {
                for x in 0..na {
                    crossed_ai[(a * no + i, y * na + x)] = crossed[(a * na + y, x * no + i)];
                }
            }
        }
    }
    // sum_xy Gamma_tuyx (ay|xi) - sum_xy Gamma_tuyx (ai|xy)
    let density_terms = &product(&crossed_ai, &gamma_yx) - &product(&coulomb, &gamma_xy);
    let fock = &reference.fock;
    let inactive_fock = &reference.inactive_fock;

    let mut smallest_denominator = f64::INFINITY;
    let energy: f64 = (0..nv * no)
        .into_par_iter()
        .filter(|ai| reference.spin[virtuals[ai / no]] == reference.spin[inactives[ai % no]])
        .map(|ai| {
            let (a_pos, i_pos) = (ai / no, ai % no);
            let (a, i) = (virtuals[a_pos], inactives[i_pos]);
            let mut sum = 0.0;
            for tau in 0..2 {
                let (Some(ea), Some(ip)) = (&ea[tau], &ip[tau]) else { continue };
                let (ke, kl) = (ea.actives.len(), ip.actives.len());
                let mut coupling = Array2::<f64>::zeros((ke, kl));
                let mut trace = Array2::<f64>::zeros((ke, kl));
                for (x, &t) in ea.actives.iter().enumerate() {
                    let tp = position(t);
                    for (y, &u) in ip.actives.iter().enumerate() {
                        let up = position(u);
                        let ai_tu = coulomb[(ai, tp * na + up)];
                        let au_ti = crossed[(a_pos * na + up, tp * no + i_pos)];
                        let mut value = -occ[u] * (ai_tu - au_ti) + density_terms[(ai, tp * na + up)];
                        if t == u {
                            value += 0.5 * fock[(a, i)] - occ[t] * inactive_fock[(a, i)];
                        }
                        let (hole, particle) = (1.0 - occ[t], occ[u]);
                        coupling[(x, y)] = value / (hole * particle).sqrt();
                        trace[(x, y)] = -(hole * particle).sqrt() * ai_tu;
                    }
                }
                let b = ea.vectors.t().dot(&coupling).dot(&ip.vectors);
                let c = ea.vectors.t().dot(&trace).dot(&ip.vectors);
                for k in 0..ke {
                    let omega_k = ea.lambda[k] + fock[(a, a)];
                    for l in 0..kl {
                        let omega_l = -(ip.lambda[l] - fock[(i, i)]);
                        sum += b[(k, l)] * c[(k, l)] / (omega_l - omega_k);
                    }
                }
            }
            sum
        })
        .sum();
    for tau in 0..2 {
        if let (Some(ea), Some(ip)) = (&ea[tau], &ip[tau]) {
            for &a in virtuals {
                for &i in inactives {
                    for &lk in &ea.lambda {
                        for &ll in &ip.lambda {
                            let d = (-(ll - fock[(i, i)])) - (lk + fock[(a, a)]);
                            smallest_denominator = smallest_denominator.min(d.abs());
                        }
                    }
                }
            }
        }
    }
    let count = |m: &Vec<Option<SpinModes>>| m.iter().flatten().map(|x| x.lambda.len()).sum();
    Ok(PpReplacement {
        pp_iiia: energy,
        attachment_modes: count(&ea),
        removal_modes: count(&ip),
        smallest_denominator,
        seconds: start.elapsed().as_secs_f64(),
    })
}
