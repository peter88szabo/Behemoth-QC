//! Common radial switches and Axilrod–Teller–Muto (ATM) response.
//! Each distinct triangle is evaluated once. Its three squared sides
//! and three atomic coordination numbers are the only local variables.

use super::{
    Bond, Derivatives, Jet,
    Variable::{Cn, Distance},
};
use crate::molecule::Molecule;

/// Differentiate the native real-space quintic, including the product
/// rule for simultaneous switching of more than one edge. The caller
/// excludes pairs beyond the cutoff before evaluating the kernel.
pub(crate) fn switch<const N: usize>(r: Jet<N>, cut: f64, width: f64) -> Jet<N> {
    if width <= 0. || width >= cut || r.v <= cut - width {
        return Jet::constant(1.);
    }
    if r.v >= cut {
        return Jet::constant(0.);
    }
    let x = (cut - r) / width;
    x.powi(3) * (10. + x * (-15. + 6. * x))
}

/// The lower triangular entry i*n+j holds the CN-only C6(i,j),
/// differentiated with respect to (CN_i,CN_j), and the damping radius
/// in bohr. D4 supplies neutral atomic coefficients for this term.
#[derive(Clone, Copy)]
pub(crate) struct Edge {
    pub c6: Jet<2>,
    pub radius: f64,
}

impl Default for Edge {
    fn default() -> Self {
        Self {
            c6: Jet::constant(0.),
            radius: 0.,
        }
    }
}

/// E_ijk = s9 sqrt(|C6ij C6ik C6jk|) (1+3 cos_i cos_j cos_k)
/// times the inverse cubed side product, damping and three switches.
/// The squared-side expression is regular at a linear geometry. D3 and
/// D4 pass different exponents and damping radii.
pub(crate) fn atm(
    mol: &Molecule,
    h: &mut Derivatives,
    edges: &[Edge],
    s9: f64,
    alpha: f64,
    cut: f64,
    width: f64,
) {
    if s9.abs() < f64::EPSILON {
        return;
    }
    let n = mol.atom.len();
    let valid = |b: Bond| {
        b.u >= f64::EPSILON && b.u <= cut * cut && edges[b.i * n + b.j].c6.v.abs() >= f64::EPSILON
    };
    for i in 2..n {
        for j in 1..i {
            let ij = Bond::new(mol, i, j);
            if !valid(ij) {
                continue;
            }
            for k in 0..j {
                let ik = Bond::new(mol, i, k);
                let jk = Bond::new(mol, j, k);
                if !valid(ik) || !valid(jk) {
                    continue;
                }
                let a = edges[i * n + j];
                let b = edges[i * n + k];
                let c = edges[j * n + k];
                let x = Jet::<6>::variable(ij.u, 0);
                let y = Jet::<6>::variable(ik.u, 1);
                let z = Jet::<6>::variable(jk.u, 2);
                let c9 = a.c6.lift::<6>([3, 4]) * b.c6.lift([3, 5]) * c.c6.lift([4, 5]);
                let c9 = s9 * (c9 * c9.v.signum()).sqrt();
                let product = x * y * z;
                let r = product.sqrt();
                let angular = 1. + 0.375 * (x + z - y) * (x - z + y) * (y + z - x) / product;
                let damp = 1. + 6. * (a.radius * b.radius * c.radius / r).powf(alpha / 3.);
                let switches = switch(x.sqrt(), cut, width)
                    * switch(y.sqrt(), cut, width)
                    * switch(z.sqrt(), cut, width);
                let energy = c9 * angular * switches / (product * r * damp);
                h.add(
                    n,
                    [
                        Distance(ij),
                        Distance(ik),
                        Distance(jk),
                        Cn(i),
                        Cn(j),
                        Cn(k),
                    ],
                    energy,
                );
            }
        }
    }
}
