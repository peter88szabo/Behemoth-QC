//! Hermitian neutral ADC(2) in the spatial particle-hole product basis.
//!
//! J. Schirmer, Phys. Rev. A 26, 2395 (1982), Eqs. (48), (53a–c),
//! DOI 10.1103/PhysRevA.26.2395. D. P. Tew, C. Hättig and N. K. Graf,
//! PCCP 21, 14063 (2019), Sec. 2.2, Eq. (20) and ESI,
//! DOI 10.1039/C8CP06952B. Spin-component factors follow A. Tajti,
//! L. Tulipán and P. G. Szalay, JCTC 16, 468 (2020), Sec. 2.2,
//! DOI 10.1021/acs.jctc.9b01065.
//!
//! The zeroth-order doubles block D is a Kronecker sum of two
//! occupied-virtual gaps. With MP2 amplitudes and no ground singles,
//! symmetrize the second-order singles block of CIS(D-infinity).
//! Keep first-order couplings in BOTH orientations. The same contraction
//! graph describes the unfolded real symmetric eigenproblem and its
//! frequency-dependent Schur complement for nuclear differentiation.
//! All tensors are real. Energies, Fock elements and ERIs are in hartree.
use super::{Adc2Scaling, Adc2Spin};
use crate::correlation::cc2::{
    equations::{Dressing, Integrals, Primitive, Root, Space},
    plan::{view as m, Id, Plan, R},
};

/// Spin contraction on ordered doubles (ia,jb). Q transposes the pairs,
/// P interchanges only a and b. Both are commuting, self-adjoint
/// involutions which commute with D and with its nuclear variations.
/// The spin sum in the folded response is
///
/// `S = c_ss (I-P)(I+Q) + c_os (I+eta Q)`,
///
/// with eta=+1 (singlet) or -1 (triplet). Distribute S^(1/2) equally
/// between the two coupling blocks to keep the *unfolded* ADC operator
/// symmetric. The same-spin projector (I-P)(I+Q)/4 lies inside the
/// singlet OS projector, but is orthogonal to the triplet OS projector.
/// Adding separate square roots without this overlap correction would
/// count spurious cross terms in the singlet channel.
#[derive(Clone, Copy)]
struct Spin {
    eta: f64,
    ss: f64,
    os: f64,
}

impl Spin {
    /// Apply the positive square root to an ordered q by q panel.
    /// The SOS channel needs no same-spin index exchange.
    fn sqrt(self, p: &mut Plan, s: Space, u: Id) -> Id {
        let q = s.m();
        let ut = p.transpose(u, q, q);
        let os = (2. * self.os).sqrt();
        let mut terms = vec![(0.5 * os, u), (0.5 * self.eta * os, ut)];
        if self.ss > 0. {
            let overlap = (1. + self.eta) * self.os;
            let coefficient = 0.25 * ((4. * self.ss + overlap).sqrt() - overlap.sqrt());
            let sym = p.sum(&[(1., u), (1., ut)]);
            let ex = s.exchange(p, sym);
            terms.extend([(coefficient, sym), (-coefficient, ex)]);
        }
        p.sum(&terms)
    }
}

/// Symmetric part of a square array. Recording the transpose makes the
/// left and right terms contribute separately to the derivative.
fn symmetric(p: &mut Plan, u: Id, n: usize) -> Id {
    let v = p.transpose(u, n, n);
    p.sum(&[(0.5, u), (0.5, v)])
}

/// Apply the second-order particle and hole self energies to r. With
/// Z_ia,jb = (c_os+c_ss)t_ia,jb - c_ss t_ib,ja and g_ia,jb=(ia|jb),
/// contract M_ik=Z_ic,jb g_kc,jb and N_ac=Z_ka,jb g_kc,jb. The action
/// is -sym(M)r - r sym(N). Both dressings are independent of target spin.
/// Contract the two pair arrays once before the Davidson iterations.
fn self_energy(p: &mut Plan, s: Space, z: Id, g: Id, r: Id) -> (Id, Id) {
    let (o, v, q) = (s.o, s.v, s.m());
    let hole = p.product(m(z, o, v * q), m(g, o, v * q).t());
    let hole = symmetric(p, hole, o);
    let zt = p.perm(z, [o, v, q, 1], [1, 0, 2, 3]);
    let gt = p.perm(g, [o, v, q, 1], [1, 0, 2, 3]);
    let particle = p.product(m(zt, v, o * q), m(gt, v, o * q).t());
    let particle = symmetric(p, particle, v);
    (
        p.product(m(hole, o, o), m(r, o, v)),
        p.product(m(r, o, v), m(particle, v, v)),
    )
}

/// Apply (T F + F T)/2 without forming the sixth-order matrix product.
/// F = (1+eta) g - P g is the CIS B block. T differs from Z by the
/// sign of the opposite-spin term for a triplet. The first-order CIS A
/// block uses (ij|ab) for exchange, which differs from (ib|ja) in F.
fn indirect(p: &mut Plan, q: usize, t: Id, f: Id, r: Id) -> (Id, Id) {
    let fr = p.product(m(f, q, q), m(r, q, 1));
    let tr = p.product(m(t, q, q), m(r, q, 1));
    (
        p.product(m(t, q, q), m(fr, q, 1)),
        p.product(m(f, q, q), m(tr, q, 1)),
    )
}

/// Record the MP2 correlation energy and optional secular equation.
/// For exact integrals the final index is already a particle-hole
/// pair. RI projects that index through the right factor B V^-1.
/// The same representation is used in each forward and reverse sweep.
pub(in crate::correlation) fn record(
    p: &mut Plan,
    s: Space,
    input: Primitive,
    gap: Id,
    sector: Option<Adc2Spin>,
    scaling: Adc2Scaling,
) -> (Id, Option<Root>) {
    let (o, v, k, q) = (s.o, s.v, s.k, s.m());
    let (a, right) = match input.integrals {
        Integrals::Direct(d) => (d.leg, None),
        Integrals::Factors(a, b) => (a, Some(b.ov)),
    };
    let (ss, os) = scaling.coefficients();
    let g = right.map_or(a.ov, |b| p.product(m(a.ov, q, k), m(b, q, k).t()));
    let minus = p.sum(&[(-1., g)]);
    let t = p.doubles(minus, gap, None);
    let kt = s.exchange(p, t);
    let z = p.sum(&[(os + ss, t), (-ss, kt)]);
    let energy = p.product(m(z, q * q, 1).t(), m(g, q * q, 1));
    let root = sector.map(|sector| {
        let eta = if sector == Adc2Spin::Singlet { 1. } else { -1. };
        let spin = Spin { eta, ss, os };
        let r = p.input(vec![0.; q], R);
        let w = p.input(vec![0.], R);
        let ex = match input.integrals {
            Integrals::Direct(d) => d.exchange.expect("ADC response requires (ij|ab)"),
            Integrals::Factors(a, b) => {
                let x = p.product(m(a.oo, o * o, k), m(b.vv, v * v, k).t());
                p.perm(x, [o, o, v, v], [0, 2, 1, 3])
            }
        };
        let cis = p.sum(&[(1., gap), (1. + eta, g), (-1., ex)]);
        let cr = p.product(m(cis, q, q), m(r, q, 1));
        let (mr, rn) = self_energy(p, s, z, g, r);
        let kg = s.exchange(p, g);
        let f = p.sum(&[(1. + eta, g), (-1., kg)]);
        let ts = p.sum(&[(ss + eta * os, t), (-ss, kt)]);
        let (tf, ft) = indirect(p, q, ts, f, r);

        // U(r)_ia,jb = r_ic (ca|jb) - r_ka (ki|jb).
        // Eliminating d gives d = -(D-w)^-1 sqrt(S) U(r). The reverse
        // coupling is exactly U^T sqrt(S) d, including with unequal
        // unwhitened left and right RI factors.
        let bare = Dressing { x: a.vv, y: a.oo };
        let delta = s.delta_pair(p, r, bare);
        let u = right.map_or(delta, |b| p.product(m(delta, q, k), m(b, q, k).t()));
        let su = spin.sqrt(p, s, u);
        let source = p.sum(&[(-1., su)]);
        let doubles = p.doubles(source, gap, Some(w));
        let sd = spin.sqrt(p, s, doubles);
        let zd = right.map_or(sd, |b| p.product(m(sd, q, q), m(b, q, k)));
        let coupling = s.gh(p, bare, zd);
        let wr = p.scale(w, r);
        let residual = p.sum(&[
            (1., cr),
            (-1., mr),
            (-1., rn),
            (0.5, tf),
            (0.5, ft),
            (1., coupling),
            (-1., wr),
        ]);
        // Unit singles norm is a response gauge. The energy derivative
        // uses the FULL norm (r.r + d.d), via the w derivative.
        let norm = p.product(m(r, q, 1).t(), m(r, q, 1));
        let total = p.sum(&[(1., energy), (1., w)]);
        Root {
            cis: Some(cis),
            r,
            w,
            source,
            doubles,
            residual,
            norm,
            total,
        }
    });
    (energy, root)
}
