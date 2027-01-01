// integrals/nuclear_primitive_mcmurchie.rs
//! Primitive electron–nuclear attraction ⟨l1,α,A | -Z/|r-C| | l2,β,B⟩
//! via the McMurchie–Davidson (MD) Hermite expansion.
//!
//! Stable conventions for s, p, and d shells:
//!   • Seed:          R^{m}_{0,0,0} = F_m(T),   T = p |P - C|^2
//!   • Recurrences:   R^m built from R^{m+1} with 1/(2p) factors (separable in x,y,z)
//!   • Contraction:   V = -Z * (2π/p) * exp(-μ R_AB^2) * Σ E^x E^y E^z R^{0}_{tuv}
//!
//! References:
//!   McMurchie & Davidson, J. Comput. Phys. 26, 218 (1978)

use crate::numeric::boys::boys_sequence;

const PI: f64 = std::f64::consts::PI;

/// Primitive nuclear attraction for a single nucleus at `cent_nuc` with charge `znuc`.
#[inline]
pub fn nuclear_prim_gau_mcmurchie(
    l1: &[isize; 3],     // bra (ℓx,ℓy,ℓz) ≥ 0
    l2: &[isize; 3],     // ket (ℓx,ℓy,ℓz) ≥ 0
    alpha: f64,          // bra exponent
    beta: f64,           // ket exponent
    cent1: &[f64; 3],    // A
    cent2: &[f64; 3],    // B
    cent_nuc: &[f64; 3], // C
    znuc: f64,           // nuclear charge Z
) -> f64 {
    debug_assert!(alpha > 0.0 && beta > 0.0);

    // Gaussian product data
    let p = alpha + beta;
    let mu = alpha * beta / p;

    let ax = cent1[0];
    let ay = cent1[1];
    let az = cent1[2];
    let bx = cent2[0];
    let by = cent2[1];
    let bz = cent2[2];
    let cx = cent_nuc[0];
    let cy = cent_nuc[1];
    let cz = cent_nuc[2];

    let px = (alpha * ax + beta * bx) / p;
    let py = (alpha * ay + beta * by) / p;
    let pz = (alpha * az + beta * bz) / p;

    // Distances and Boys argument
    let rab2 = (ax - bx).powi(2) + (ay - by).powi(2) + (az - bz).powi(2);
    let pcx = px - cx;
    let pcy = py - cy;
    let pcz = pz - cz;

    let t = p * (pcx * pcx + pcy * pcy + pcz * pcz);

    // Prefactor
    let pref = -znuc * (2.0 * PI / p);

    // Angular totals
    let lx = (l1[0] + l2[0]) as usize;
    let ly = (l1[1] + l2[1]) as usize;
    let lz = (l1[2] + l2[2]) as usize;
    let ltot = lx + ly + lz;

    // Boys sequence F_0..F_L(t)
    let mut boys = vec![0.0_f64; ltot + 1];
    boys_sequence(ltot, t, &mut boys);

    // 1D Hermite overlap coefficients Ex/Ey/Ez for (l1,l2) along each axis
    let ex = hermite_e_axis_md(l1[0], l2[0], ax, bx, alpha, beta);
    let ey = hermite_e_axis_md(l1[1], l2[1], ay, by, alpha, beta);
    let ez = hermite_e_axis_md(l1[2], l2[2], az, bz, alpha, beta);

    // Allocate Coulomb auxiliaries (two buffers): size (Lx+1)*(Ly+1)*(Lz+1)
    let nx = lx + 1;
    let ny = ly + 1;
    let nz = lz + 1;
    let nxyz = nx * ny * nz;

    let mut r_next = vec![0.0_f64; nxyz]; // stores R^{m+1}
    let mut r_curr = vec![0.0_f64; nxyz]; // stores R^{m}

    // Seed top level m = L: R^{L}_{0,0,0} = F_L(T)
    r_next[0] = boys[ltot];

    // Descend m = L-1 .. 0 (separable Hermite-Coulomb recurrences)
    let inv2p = 1.0 / (2.0 * p);
    for m in (0..ltot).rev() {
        // zero current buffer and set base R^{m}_{0,0,0} = F_m(T)
        r_curr.fill(0.0);
        r_curr[0] = boys[m];

        // --- X ladder: R^{m}_{tx+1,0,0}
        for tx in 0..lx {
            let mut val = pcx * r_next[idx(tx, 0, 0, nx, ny, nz)];
            if tx > 0 {
                val += (tx as f64) * inv2p * r_next[idx(tx - 1, 0, 0, nx, ny, nz)];
            }
            r_curr[idx(tx + 1, 0, 0, nx, ny, nz)] = val;
        }

        // --- Y extension: for all tx, build R^{m}_{tx,ty+1,0}
        for tx in 0..=lx {
            for ty in 0..ly {
                let mut val = pcy * r_next[idx(tx, ty, 0, nx, ny, nz)];
                if ty > 0 {
                    val += (ty as f64) * inv2p * r_next[idx(tx, ty - 1, 0, nx, ny, nz)];
                }
                r_curr[idx(tx, ty + 1, 0, nx, ny, nz)] += val;
            }
        }

        // --- Z extension: for all (tx,ty), build R^{m}_{tx,ty,tz+1}
        for tx in 0..=lx {
            for ty in 0..=ly {
                for tz in 0..lz {
                    let mut val = pcz * r_next[idx(tx, ty, tz, nx, ny, nz)];
                    if tz > 0 {
                        val += (tz as f64) * inv2p * r_next[idx(tx, ty, tz - 1, nx, ny, nz)];
                    }
                    r_curr[idx(tx, ty, tz + 1, nx, ny, nz)] += val;
                }
            }
        }

        // Move down one m level
        std::mem::swap(&mut r_curr, &mut r_next);
    }

    // r_next now holds R^{0}; contract with top rows of E tables
    let mut vsum = 0.0;
    for tx in 0..=lx {
        let ex_t = ex[tx];
        for ty in 0..=ly {
            let ey_u = ey[ty];
            for tz in 0..=lz {
                let ez_v = ez[tz];
                vsum += ex_t * ey_u * ez_v * r_next[idx(tx, ty, tz, nx, ny, nz)];
            }
        }
    }

    // Final prefactor
    pref * vsum
}

#[inline(always)]
fn idx(tx: usize, ty: usize, tz: usize, nx: usize, ny: usize, nz: usize) -> usize {
    (tx * ny + ty) * nz + tz
}

/// Build 1D Hermite overlap table E[d][i] (0≤d≤l1+l2, 0≤i≤d) along one axis
/// using the MD 1D recurrence.  PA = P - A, PB = P - B.
/// Returns E[d][i] as a ragged 2D Vec (outer index = degree d).
fn hermite_e_axis_md(
    l1: isize,
    l2: isize,
    a_axis: f64,
    b_axis: f64,
    exp1: f64,
    exp2: f64,
) -> Vec<f64> {
    let l1u = l1.max(0) as usize;
    let l2u = l2.max(0) as usize;
    let ltot = l1u + l2u;
    let dist = a_axis - b_axis;
    let mut out = vec![0.0f64; ltot + 1];
    for t in 0..=ltot {
        out[t] = gh_coeff_rec(l1, l2, t as isize, dist, exp1, exp2);
    }
    out
}

/// Recursive Gauss-Hermite coefficient (includes exp(-mu * dist^2)).
fn gh_coeff_rec(l1: isize, l2: isize, t: isize, dist: f64, exp1: f64, exp2: f64) -> f64 {
    let p = exp1 + exp2;
    let q = exp1 * exp2 / p;
    if t < 0 || t > (l1 + l2) {
        return 0.0;
    }
    if l1 == 0 && l2 == 0 && t == 0 {
        return (-q * dist * dist).exp();
    }
    if l1 < 0 || l2 < 0 {
        return 0.0;
    }
    if l2 == 0 {
        let dum1 = gh_coeff_rec(l1 - 1, l2, t - 1, dist, exp1, exp2) * 0.5 / p;
        let dum2 = gh_coeff_rec(l1 - 1, l2, t, dist, exp1, exp2) * q * dist / exp1;
        let dum3 = gh_coeff_rec(l1 - 1, l2, t + 1, dist, exp1, exp2) * (t + 1) as f64;
        dum1 - dum2 + dum3
    } else {
        let dum1 = gh_coeff_rec(l1, l2 - 1, t - 1, dist, exp1, exp2) * 0.5 / p;
        let dum2 = gh_coeff_rec(l1, l2 - 1, t, dist, exp1, exp2) * q * dist / exp2;
        let dum3 = gh_coeff_rec(l1, l2 - 1, t + 1, dist, exp1, exp2) * (t + 1) as f64;
        dum1 + dum2 + dum3
    }
}
