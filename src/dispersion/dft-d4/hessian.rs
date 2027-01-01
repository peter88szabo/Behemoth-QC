//! D4(BJ) with optional ATM. The two-body C6 coefficients respond to
//! both the covalent coordination numbers and the constrained EEQ
//! charges. ATM uses q_i=0 on every atom with the *same* changing CN.

use super::{
    damping::rrij,
    element_data::{effective_charge, electronegativity, hardness},
    model::{trapezoid_weights, D4Model},
    ncoord::CUTOFF_SQUARED,
    parameters::model_constants,
    reference::element_references,
    D4Config, D4ModelParameters,
};
use crate::{
    dispersion::{
        dft_d3::covalent_radius,
        hessian::{
            atm, Bond, Derivatives, Edge, Jet,
            Variable::{Charge, Cn, Distance},
        },
    },
    molecule::Molecule,
};
use anyhow::Result;

/// Reference interpolation on all 23 Casimir–Polder nodes. The first
/// local coordinate is CN_i, the second is q_i. Retain the native
/// normalization threshold and degenerate reference selection.
fn curve(z: usize, cn: f64, q: Option<f64>, p: &D4ModelParameters) -> Result<[Jet<2>; 23]> {
    let refs = element_references(z, p.ga, p.gc)?;
    let gi = hardness(z)? * p.gc;
    let zi = effective_charge(z)?;
    let qmod = match q {
        Some(v) => Jet::variable(v + zi, 1),
        None => Jet::constant(zi),
    };
    let x = Jet::<2>::variable(cn, 0);
    let mut norm = Jet::constant(0.);
    let mut raw = Vec::new();
    let mut max = f64::NEG_INFINITY;
    for r in &refs {
        let mut a = Jet::constant(0.);
        for k in 1..=r.gaussian_weight_multiplicity {
            a = a + (-(k as f64) * p.wf * (x - r.cn).powi(2)).exp();
        }
        max = max.max(r.cn);
        raw.push(a);
        norm = norm + a;
    }
    let mut alpha = [Jet::<2>::constant(0.); 23];
    for (r, gw) in refs.iter().zip(raw) {
        let w = if norm.v == 0. || !norm.v.is_finite() {
            Jet::constant(if (max - r.cn).abs() < 1e-12 { 1. } else { 0. })
        } else if norm.v.abs() <= f64::EPSILON.sqrt() {
            Jet::constant(0.)
        } else {
            gw / norm
        };
        let scale = if qmod.v <= 0. {
            Jet::constant(p.ga.exp())
        } else {
            (p.ga * (1. - (gi * (1. - (r.charge + zi) / qmod)).exp())).exp()
        };
        let weight = w * scale;
        for (t, &a) in alpha.iter_mut().zip(&r.alpha) {
            *t = *t + weight * a
        }
    }
    Ok(alpha)
}

/// Sum a pair of atomic polarizabilities with derivatives in the order
/// (CN_i,CN_j,q_i,q_j), including mixed charge–coordination entries.
fn c6(a: &[Jet<2>; 23], b: &[Jet<2>; 23], w: &[f64; 23]) -> Jet<4> {
    let mut c = Jet::constant(0.);
    for k in 0..23 {
        c = c + w[k] * a[k].lift::<4>([0, 2]) * b[k].lift([1, 3]);
    }
    c * (3. / std::f64::consts::PI)
}

/// Project the pair and triplet curvatures simultaneously. The D4
/// coordination count includes the electronegativity weight. The EEQ
/// response then separately differentiates its own unweighted count.
pub(crate) fn evaluate(mol: &Molecule, config: &D4Config) -> Result<Derivatives> {
    config.validate()?;
    let p = config.parameters()?;
    let n = mol.atom.len();
    let model = D4Model::new(mol)?;
    let constants = model_constants()?;
    let mut h = Derivatives::zeros(5 * n);
    let z: Vec<_> = mol.atom.iter().map(|a| a.nproton as usize).collect();
    let mut counts = Vec::new();
    let mut curves = Vec::new();
    let mut neutral = Vec::new();
    let triples = n >= 3 && config.three_body && p.s9.abs() >= f64::EPSILON;
    let mut edges = if triples {
        vec![Edge::default(); n * n]
    } else {
        Vec::new()
    };
    let w = trapezoid_weights();
    for i in 0..n {
        let cn = model.coordination_numbers()[i];
        curves.push(curve(z[i], cn, Some(model.charges()[i]), &config.model)?);
        if triples {
            neutral.push(curve(z[i], cn, None, &config.model)?)
        }
        for j in 0..i {
            let b = Bond::new(mol, i, j);
            if b.u <= CUTOFF_SQUARED {
                let rad = covalent_radius(z[i])? + covalent_radius(z[j])?;
                let r = Jet::<1>::variable(b.u, 0).sqrt();
                let de = (electronegativity(z[i])? - electronegativity(z[j])?).abs();
                let scale = constants.covalent_cn_k4
                    * (-(de + constants.covalent_cn_k5).powi(2) / constants.covalent_cn_k6).exp();
                let cn =
                    0.5 * scale * (1. + (-constants.covalent_cn_steepness * (r - rad) / rad).erf());
                counts.push((b, cn));
            }
            if b.u < f64::EPSILON {
                continue;
            }
            let rr = rrij(z[i], z[j])?;
            let radius = p.a1 * rr.sqrt() + p.a2;
            if b.u <= config.two_body_cutoff_bohr.powi(2) {
                let u = Jet::<5>::variable(b.u, 0);
                let c = c6(&curves[i], &curves[j], &w).lift([1, 2, 3, 4]);
                let e = -c
                    * (p.s6 / (u.powi(3) + radius.powi(6))
                        + p.s8 * rr / (u.powi(4) + radius.powi(8)));
                h.add(n, [Distance(b), Cn(i), Cn(j), Charge(i), Charge(j)], e);
            }
            if triples {
                let c = c6(&neutral[i], &neutral[j], &w);
                let c6 = Jet {
                    v: c.v,
                    d: [c.d[0], c.d[1]],
                    h: [[c.h[0][0], c.h[0][1]], [c.h[1][0], c.h[1][1]]],
                };
                edges[i * n + j] = Edge { c6, radius };
            }
        }
    }
    if triples {
        atm(
            mol,
            &mut h,
            &edges,
            p.s9,
            p.alp,
            config.three_body_cutoff_bohr,
            config.cutoff_smoothing_width_bohr,
        );
    }
    h.project(mol, &counts, Some(model.charges()))
}
