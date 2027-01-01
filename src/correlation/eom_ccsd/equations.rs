//! Neutral EOM-CCSD as the derivative of the full CCSD residual.
//!
//! J. F. Stanton and R. J. Bartlett, J. Chem. Phys. 98, 7029 (1993),
//! DOI 10.1063/1.464746. For the equivalence to the poles of CC
//! linear response see H. Koch and P. Jørgensen, J. Chem. Phys. 93,
//! 3333 (1990), DOI 10.1063/1.458814.
//!
//! Ω_μ = <μ| exp(-T) H exp(T) |0>, A_μν = ∂Ω_μ/∂t_ν.
//! Pure excitation operators commute. Hence A is the connected
//! similarity-transformed Hamiltonian in the singles and doubles space.
//! A times a vector is a tangent sweep. Its ordinary transpose in
//! orthonormal spin coordinates follows by a reverse sweep. The same
//! matrix contractions are differentiated again for nuclear response.
//! Ground amplitudes come from Behemoth's normal CCSD solver.

use super::compact::Schedule;
use super::integrals::{Hamiltonian, Inputs};
use super::packed::Virtuals;
use super::spin::{Blocks, Space};
use super::tensor::{Builder, Tensor};
use super::{sigma::Sigma, EomSpin};
use crate::correlation::cc2::plan::{axpy, Id, Op, Panels, Plan};
use crate::correlation::ccsd::CcsdResult;
use anyhow::{ensure, Result};
use ndarray::Array2;

/// The five independent spin blocks of singles and doubles.
#[derive(Clone, Copy)]
pub(super) struct Labels(pub [Id; 5]);

impl Labels {
    /// Set all independent inputs to the supplied tensors, either the
    /// ground amplitudes, a trial direction or an adjoint seed.
    pub fn write(self, to: &mut Panels, b: Blocks) {
        for (i, x) in self.0.into_iter().zip(b) {
            to[i] = x
        }
    }
    /// Borrow independent panels in the standard determinant order.
    pub fn read(self, from: &Panels) -> [&[f64]; 5] {
        self.0.map(|i| from[i].as_slice())
    }

    /// Reconstruct the other αβ orders with independent fermion exchange
    /// signs on the occupied and the virtual pair.
    pub fn create(b: &mut Builder) -> (Self, Tensor, Tensor) {
        let q = b.o * b.v;
        let s = Self(std::array::from_fn(|i| {
            b.leaf(if i < 2 { q } else { q * q }, 1)
        }));
        let [a, c, aa, ab, bb] = s.0;
        let mut t = b.blank("ia");
        t.ids[0] = Some(a);
        t.ids[3] = Some(c);
        let mut u = b.blank("ijab");
        for (k, i) in [(0, aa), (5, ab), (15, bb)] {
            u.ids[k] = Some(i)
        }
        let shape = [b.o, b.o, b.v, b.v];
        for (s, p, sign) in [
            (6, [0, 1, 3, 2], -1.),
            (9, [1, 0, 2, 3], -1.),
            (10, [1, 0, 3, 2], 1.),
        ] {
            let j = b.perm(ab, shape, p);
            u.ids[s] = Some(b.add(&[(sign, j)]))
        }
        if b.singlet_only {
            // For spin scalars the alpha/beta interchange and simultaneous
            // hole/particle exchange leave the amplitude invariant. Its
            // transpose accumulates both weights on the representative.
            t.ids[3] = t.ids[0];
            u.ids[15] = u.ids[0];
            u.ids[10] = u.ids[5];
            u.ids[9] = u.ids[6];
        }
        (s, t, u)
    }
}

/// Spin-free RCCSD amplitudes are the opposite-spin block. Antisymmetry
/// gives t_ij^ab(αα) = t_ij^ab(αβ) - t_ij^ba(αβ) and likewise for ββ.
fn ground(cc: &CcsdResult) -> Blocks {
    let t: Vec<_> = cc.t1.iter().copied().collect();
    let mixed: Vec<_> = cc.t2.iter().copied().collect();
    let same: Vec<_> = cc
        .t2
        .indexed_iter()
        .map(|((i, j, a, b), &x)| x - cc.t2[(i, j, b, a)])
        .collect();
    [t.clone(), t, same.clone(), mixed, same]
}

/// Record Ω and E_corr. After the singles shear the remaining equations
/// are CCD with a non-Hermitian Hamiltonian and a singles residual.
/// Every g denotes an antisymmetrized spin-orbital integral. The
/// similarity transformation of the four-virtual ladder is distributed
/// over its output to avoid retaining a separate dressed v^4 tensor.
fn residual(b: &mut Builder, h: &mut Hamiltonian, u: Tensor) -> (Labels, Id) {
    let t = h.t;
    let g = h.g(b, 3);
    let foo = h.f(b, 0);
    let fov = h.f(b, 1);
    let fvo = h.f(b, 2);
    let fvv = h.f(b, 3);
    let vamef = h.v(b, 11);
    let vmnie = h.v(b, 1);
    let vabij = h.v(b, 12);
    // The projected excitation is stored as ijab throughout.
    let vabij = b.exchange(vabij, 0, 2);
    let vabij = b.exchange(vabij, 1, 3);
    let vmnij = h.v(b, 0);
    let vmbej = h.v(b, 6);

    // F_ov of the converged *untransformed* HF reference is identically
    // zero along the orbital Lagrangian. No f_ov*t term remains in E.
    let ed = b.mul("", g, "ijab", u, "ijab");
    let tg = b.mul("ia", g, "ijab", t, "jb");
    let es = b.mul("", tg, "ia", t, "ia");
    let energy = b.add(&[(0.25, ed.id(0)), (0.5, es.id(0))]);

    let s0 = b.exchange(fvo, 0, 1);
    let s1 = b.mul("ia", u, "imae", fov, "me");
    let s2 = b.mul("ia", u, "imef", vamef, "amef");
    let s3 = b.mul("ia", u, "mnae", vmnie, "mnie");
    let singles = b.sum(&[(1., s0), (1., s1), (0.5, s2), (-0.5, s3)]);

    // CCSD one-body intermediates and both one-body actions.
    let dv = b.mul("be", u, "mnbf", g, "mnef");
    let vv = b.sum(&[(1., fvv), (-0.5, dv)]);
    let doo = b.mul("mj", g, "mnef", u, "jnef");
    let oo = b.sum(&[(1., foo), (0.5, doo)]);
    let a = b.mul("ijab", u, "ijae", vv, "be");
    let a = b.antisym(a, 2, 3);
    let i = b.mul("ijab", u, "imab", oo, "mj");
    let i = b.antisym(i, 0, 1);

    // Hole ladder contains the whole 1/4 g t2 t2 contribution.
    let q = b.mul("mnij", g, "mnef", u, "ijef");
    let hh = b.sum(&[(1., vmnij), (0.5, q)]);
    let holes = b.mul("ijab", hh, "mnij", u, "mnab");

    // Particle ladder and the two left shears. Applying 1-P_ab
    // duplicates the quadratic shear and explains its factor of 1/2.
    let gvvvv = (!h.inputs.compact()).then(|| h.g(b, 15));
    let gmbef = h.g(b, 7);
    let particles = if let Some(fit) = h.inputs.fit {
        fit.particles(b, u)
    } else if let Some(p) = h.inputs.packed {
        p.particles(b, u)
    } else {
        b.mul("ijab", u, "ijef", gvvvv.unwrap(), "abef")
    };
    let mb = b.mul("ijmb", u, "ijef", gmbef, "mbef");
    let mt = b.mul("ijmb", q, "mnij", t, "nb");
    let left = b.sum(&[(1., mb), (-0.5, mt)]);
    let corr = b.mul("ijab", left, "ijmb", t, "ma");
    let corr = b.antisym(corr, 2, 3);

    // Particle-hole ring and its three exchanged partners.
    let dr = b.mul("mbej", g, "mnef", u, "jnfb");
    let ring = b.sum(&[(1., vmbej), (-0.5, dr)]);
    let cross = b.mul("ijab", u, "imae", ring, "mbej");
    let cross = b.antisym(cross, 0, 1);
    let cross = b.antisym(cross, 2, 3);
    let doubles = b.sum(&[
        (1., vabij),
        (1., a),
        (-1., i),
        (0.5, holes),
        (0.5, particles),
        (-0.5, corr),
        (1., cross),
    ]);
    if b.singlet_only {
        // The entire scalar residual, including its response to nuclear
        // and electric fields, obeys the same spin identities as T.
        let a = singles.id(0);
        let ab = doubles.id(5);
        let ba = b.perm(ab, [b.o, b.o, b.v, b.v], [0, 1, 3, 2]);
        let aa = b.add(&[(1., ab), (-1., ba)]);
        return (Labels([a, b.output(a), aa, ab, b.output(aa)]), energy);
    }
    (
        Labels([
            singles.id(0),
            singles.id(3),
            doubles.id(0),
            doubles.id(5),
            doubles.id(15),
        ]),
        energy,
    )
}

/// Recorded equations and labels. Arrays live at the converged T and
/// are immutable during each right or left Davidson solve.
pub(super) struct Model {
    pub plan: Plan,
    pub sizes: Vec<usize>,
    pub schedule: Option<Schedule>,
    pub t: Labels,
    pub omega: Labels,
    pub energy: Id,
    pub inputs: Inputs,
    pub elements: usize,
    /// Upper bound for the separately recorded A r suffix. This is
    /// shape metadata only. Energy-only jobs never allocate the suffix.
    #[cfg(test)]
    pub suffix_elements: usize,
    pub bare: [Option<Tensor>; 16],
    pub t2: Tensor,
    pub end: usize,
    pub sigma: [Sigma; 2],
}
impl Model {
    /// Build the expression topology before allocating the tensors.
    pub fn record(o: usize, v: usize) -> Self {
        Self::build(o, v, None)
    }

    /// Record the restricted CCSD polynomial. A specified target spin
    /// selects compact spatial pair contractions. Only a purely singlet
    /// calculation can also identify the spin-flipped cluster inputs.
    pub fn build(o: usize, v: usize, compact: Option<EomSpin>) -> Self {
        Self::record_source(o, v, compact, None)
    }

    /// Record the integral representation before allocating any tensors.
    /// The RI graph includes its factor products in all differentiation passes.
    pub fn record_source(o: usize, v: usize, compact: Option<EomSpin>, auxiliary: Option<usize>) -> Self {
        let mut b = Builder::new(o, v);
        b.singlet_only = compact == Some(EomSpin::Singlet);
        let (t, s, d) = Labels::create(&mut b);
        let mut h = Hamiltonian::new(&mut b, s);
        if let Some(k) = auxiliary {
            assert!(compact.is_some());
            h.inputs.fit = Some(super::ri::Factors::record(&mut b, k));
        } else if compact.is_some() {
            h.inputs.packed = Some(Virtuals::record(&mut b));
        }
        let (omega, energy) = residual(&mut b, &mut h, d);
        assert!(compact.is_none() || h.inputs.eri[15].is_none());
        #[cfg(test)]
        let suffix_elements=b.plan.ops.iter().enumerate().map(|(i,op)|{
            if !b.plan.cluster_dependent(i){return 0}
            // Both factors varying gives (dX)Y, X(dY) and their sum.
            // A sum, permutation or one-sided product needs one panel.
            let both=matches!(op,Op::Mul(a,c) if b.plan.cluster_dependent(a.id) && b.plan.cluster_dependent(c.id));
            b.sizes[i]*if both {3}else{1}
        }).sum();
        Self {
            #[cfg(test)]
            suffix_elements,
            sigma: [EomSpin::Singlet, EomSpin::Triplet]
                .map(|s| Sigma::record(&b.plan, t, omega, s)),
            end: b.plan.ops.len(),
            plan: b.plan,
            t,
            omega,
            energy,
            inputs: h.inputs,
            bare: h.bare,
            t2: d,
            elements: b.sizes.iter().sum(),
            sizes: b.sizes,
            schedule: None,
        }
    }

    /// Insert the converged RCCSD amplitudes, verify the independent
    /// residual and energy expressions, and return max |Ω_μ| in Eh.
    pub fn evaluate(
        &mut self,
        cc: &CcsdResult,
        fock: &Array2<f64>,
        eri: &Array2<f64>,
    ) -> Result<f64> {
        self.evaluate_legs(cc, fock, eri, None)
    }

    /// Supply the active Hamiltonian and check its energy and residual
    /// independently of the integral transform used by the CCSD solver.
    pub fn evaluate_legs(
        &mut self,
        cc: &CcsdResult,
        fock: &Array2<f64>,
        eri: &Array2<f64>,
        right: Option<&Array2<f64>>,
    ) -> Result<f64> {
        let p = &mut self.plan;
        if let Some(right) = right {
            self.inputs.write_legs(&mut p.data, cc.frozen_occupied_orbitals, fock, eri, Some(right));
        } else {
            self.inputs.write(&mut p.data, cc.frozen_occupied_orbitals, fock, eri);
        }
        self.t.write(&mut p.data, ground(cc));
        if let Some(schedule) = &self.schedule {
            schedule.evaluate(p, 0..self.end)?;
        } else {
            p.run(0..p.ops.len(), u8::MAX)?;
            ensure!(
                p.elements() == self.elements,
                "inconsistent CCSD expression size"
            );
        }
        let delta = p.data[self.energy][0] - cc.correlation_energy;
        ensure!(
            delta.abs() < 1e-8,
            "EOM and ground CCSD correlation energies differ by {delta:.3e} Eh"
        );
        let mut error = 0f64;
        for x in self.omega.read(&p.data).into_iter().flatten() {
            ensure!(x.is_finite(), "non-finite EOM-CCSD ground residual");
            error = error.max(x.abs())
        }
        Ok(error)
    }

    /// Accumulate the T and integral partials of l^T A r holding
    /// l and r fixed. Since A = Ω_T these are mixed second derivatives
    /// of l^T Ω. For first derivatives this avoids keeping a separate
    /// Jacobian contraction graph and its adjoint in memory. All four
    /// sweeps operate at exactly the same CCSD amplitudes and orbitals.
    pub fn add_bilinear(&self, seed: &mut Panels, s: Space, l: &[f64], r: &[f64]) -> Result<()> {
        let p = &self.plan;
        debug_assert_eq!(p.ops.len(), self.end);
        let mut direction = p.empty();
        self.t.write(&mut direction, s.expand(r, false));
        let forward = p.forward(direction)?;
        let mut lseed = p.empty();
        self.omega.write(&mut lseed, s.expand(l, true));
        let lbar = p.reverse(lseed, None)?;
        let mixed = p.reverse(p.empty(), Some((&forward, &lbar)))?;
        for (i, panel) in seed.iter_mut().enumerate() {
            if matches!(p.ops[i], Op::Leaf) {
                axpy(panel, 1., &mixed[i])
            }
        }
        Ok(())
    }

    /// Either A v or A^T v, with exactly adjoint determinant maps.
    pub fn apply(&self, space: Space, x: &[f64], transpose: bool) -> Result<Vec<f64>> {
        let op = &self.sigma[usize::from(space.spin == EomSpin::Triplet)];
        Ok(if transpose {
            op.left(&self.plan, space, x)
        } else {
            op.right(&self.plan, space, x)
        })
    }
}
