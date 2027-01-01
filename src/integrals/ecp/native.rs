//! Independent Rust scalar semilocal ECP integrals and nuclear derivatives through second order.
//!
//! Type 1 (local) terms integrate the product of two Gaussians on a sphere.
//! Type 2 terms project each Gaussian separately onto normalized real Y_lm,
//! then sum the products over m. Angular integrals use exponential moments or
//! a factored polynomial rule under cancellation; radial quadrature is adaptive.
//! This is an independent implementation of the semilocal operator, informed
//! by the McMurchie-Davidson/Pitzer-Winter decomposition also used in MRCC,
//! not a translation of MRCC or a call to libecpint.
use super::native_angular::{self as angular, Moments, Polynomial};
use super::native_derivatives;
use super::native_radial;
use super::native_shifted::{self, AngularGaussian};
use super::EcpTerm;
use crate::molecule::{Molecule, Primitive};
use anyhow::{ensure, Context, Result};
use ndarray::Array2;
use rayon::prelude::*;

/// Shell metadata; Gaussian contraction coefficients keep Behemoth's existing
/// primitive normalization and are never independently renormalized here.
pub(super) struct Shell<'a> {
    pub(super) center: [f64; 3],
    pub(super) atom: usize,
    pub(super) offset: usize,
    pub(super) basis: &'a Primitive,
    pub(super) l: usize,
}

/// The AO polynomial and its three derivatives with respect to its OWN centre.
/// ∂_A [(r-A)^l exp(-a|r-A|²)] = [2a(r-A)^(l+e)-l(r-A)^(l-e)] exp(...).
/// Shifted powers retain the ORIGINAL AO normalization; normalizing a raised
/// shell instead would give a wrong force even when the energy is correct.
fn polynomials(
    shell: &Shell<'_>,
    primitive: usize,
    displacement: [f64; 3],
    derivative: usize,
) -> Vec<Vec<Polynomial>> {
    let a = shell.basis.exponents[primitive];
    let c = shell.basis.coefficients[primitive];
    shell
        .basis
        .lshells
        .iter()
        .map(|l| {
            let norm = c * crate::integrals::nuclear::normalize_prim_gau(a, l);
            native_derivatives::factors(l.map(|p| p as usize), a, derivative)
                .iter()
                .map(|factors| {
                    angular::combine(
                        factors
                            .iter()
                            .flat_map(|&(p, c)| angular::shifted(p, displacement, norm * c))
                            .collect(),
                    )
                })
                .collect()
        })
        .collect()
}

/// Precomputed angular contractions for one ECP primitive and Gaussian pair.
/// Output block order is [value, Ax,Ay,Az,Bx,By,Bz], then Cartesian AO pair.
/// The ECP-centre derivative is subsequently -(dA+dB), enforcing translational
/// invariance while retaining distinct atom ownership when centres coincide.
pub(super) enum Plan {
    Local {
        moments: Moments,
        k: f64,
        vector: [f64; 3],
        ga: AngularGaussian,
        gb: AngularGaussian,
        polynomials: Vec<Polynomial>,
    },
    Projector {
        ma: Moments,
        mb: Moments,
        ka: f64,
        kb: f64,
        ga: AngularGaussian,
        gb: AngularGaussian,
        channel: usize,
        a: Vec<Vec<Vec<Polynomial>>>,
        b: Vec<Vec<Vec<Polynomial>>>,
        derivative: usize,
        gaussian: Option<bool>,
    },
}
impl Plan {
    /// Form a local product or a nonlocal projector; the local angular label is
    /// the sentinel largest ECP channel, not an additional finite projector.
    pub(super) fn new(
        a: &Shell<'_>,
        b: &Shell<'_>,
        ia: usize,
        ib: usize,
        da: [f64; 3],
        db: [f64; 3],
        term: &EcpTerm,
        local: usize,
        derivative: usize,
    ) -> Self {
        let pa = polynomials(a, ia, da, derivative);
        let pb = polynomials(b, ib, db, derivative);
        let aa = a.basis.exponents[ia];
        let bb = b.basis.exponents[ib];
        let ga = AngularGaussian::new(
            &a.basis.lshells,
            aa,
            a.basis.coefficients[ia],
            da,
            derivative,
        );
        let gb = AngularGaussian::new(
            &b.basis.lshells,
            bb,
            b.basis.coefficients[ib],
            db,
            derivative,
        );
        if term.angular as usize == local {
            let v = std::array::from_fn(|q| 2.0 * (aa * da[q] + bb * db[q]));
            let moments = Moments::new(v, a.l + b.l + derivative);
            let mut polys = Vec::new();
            for &(ip, jp) in native_derivatives::pairs(derivative) {
                for x in &pa {
                    for y in &pb {
                        polys.push(angular::product(&x[ip], &y[jp]));
                    }
                }
            }
            Self::Local {
                moments,
                k: norm(v),
                vector: v,
                ga,
                gb,
                polynomials: polys,
            }
        } else {
            let harmonics = angular::harmonics(term.angular as usize);
            let project = |polys: &Vec<Vec<Polynomial>>| {
                harmonics
                    .iter()
                    .map(|h| {
                        polys
                            .iter()
                            .map(|ao| ao.iter().map(|p| angular::product(p, h)).collect())
                            .collect()
                    })
                    .collect()
            };
            Self::Projector {
                // Keep high-degree cancellation stress cases on the original
                // quadrature path; low-degree on-centre projections are exact
                // polynomial Gaussian integrals for radial n=2 or n=4.
                gaussian: if da == [0.0; 3] && a.l + derivative <= 4 {
                    Some(true)
                } else if db == [0.0; 3] && b.l + derivative <= 4 {
                    Some(false)
                } else {
                    None
                },
                ma: Moments::new(da, a.l + derivative + term.angular as usize),
                mb: Moments::new(db, b.l + derivative + term.angular as usize),
                ga,
                gb,
                channel: term.angular as usize,
                ka: 2.0 * aa * norm(da),
                kb: 2.0 * bb * norm(db),
                a: project(&pa),
                b: project(&pb),
                derivative,
            }
        }
    }
    /// Sum of exponential angular scalings factored out of i_l; it combines
    /// with the radial Gaussian through a completed square, never exp(+large).
    pub(super) fn angular_exponent(&self) -> f64 {
        match self {
            Self::Local { k, .. } => *k,
            Self::Projector { ka, kb, .. } => ka + kb,
        }
    }
    /// Angular-integrated values and absolute-term magnitudes at radius r,
    /// with exp(-k r) applied to both. Magnitudes propagate angular cancellation
    /// into the radial quadrature roundoff allowance.
    pub(super) fn values(&self, r: f64) -> Vec<(f64, f64)> {
        match self {
            Self::Local {
                moments,
                k,
                vector,
                ga,
                gb,
                polynomials,
            } => {
                let table = moments.evaluate(k * r);
                let values: Vec<_> = polynomials
                    .iter()
                    .map(|p| moments.contract_bounded(p, r, &table))
                    .collect();
                // The moment expansion is fast and accurate when well conditioned,
                // even at large k (e.g. displaced s functions). Use the more costly
                // factored rule only when cancellation loses four or more digits.
                if k * r > 64.0 && values.iter().any(|&(v, mag)| mag > 1e4 * v.abs()) {
                    native_shifted::local(ga, gb, *vector, r, k * r)
                } else {
                    values
                }
            }
            Self::Projector {
                ma,
                mb,
                ka,
                kb,
                ga,
                gb,
                channel,
                a,
                b,
                derivative,
                ..
            } => {
                let ta = ma.evaluate(ka * r);
                let tb = mb.evaluate(kb * r);
                let na = a[0].len();
                let nb = b[0].len();
                let size = na * nb;
                let mut out = vec![(0.0, 0.0); size * native_derivatives::pairs(*derivative).len()];
                let mut avs: Vec<Vec<Vec<(f64, f64)>>> = a
                    .iter()
                    .map(|channel| {
                        channel
                            .iter()
                            .map(|ao| ao.iter().map(|p| ma.contract_bounded(p, r, &ta)).collect())
                            .collect()
                    })
                    .collect();
                let mut bvs: Vec<Vec<Vec<(f64, f64)>>> = b
                    .iter()
                    .map(|channel| {
                        channel
                            .iter()
                            .map(|ao| ao.iter().map(|p| mb.contract_bounded(p, r, &tb)).collect())
                            .collect()
                    })
                    .collect();
                if ka * r > 64.0
                    && avs
                        .iter()
                        .flatten()
                        .flatten()
                        .any(|&(v, mag)| mag > 1e4 * v.abs())
                {
                    avs = ga.project(*channel, r, ka * r);
                }
                if kb * r > 64.0
                    && bvs
                        .iter()
                        .flatten()
                        .flatten()
                        .any(|&(v, mag)| mag > 1e4 * v.abs())
                {
                    bvs = gb.project(*channel, r, kb * r);
                }
                for (av, bv) in avs.iter().zip(&bvs) {
                    for i in 0..na {
                        for j in 0..nb {
                            for (plane, (pa, pb)) in native_derivatives::pairs(*derivative)
                                .iter()
                                .copied()
                                .enumerate()
                            {
                                out[plane * size + i * nb + j].0 += av[i][pa].0 * bv[j][pb].0;
                                out[plane * size + i * nb + j].1 += av[i][pa].1 * bv[j][pb].1;
                            }
                        }
                    }
                }
                out
            }
        }
    }
}

/// Euclidean displacement norm in bohr.
fn norm(v: [f64; 3]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// One primitive-pair contribution. Completing the radial square combines the
/// angular exponential scale with Gaussian decay. The leftover exponent is
/// nonpositive by Cauchy-Schwarz, preventing overflow in tight displaced AOs.
fn primitive_block(
    a: &Shell<'_>,
    b: &Shell<'_>,
    ia: usize,
    ib: usize,
    c: [f64; 3],
    term: &EcpTerm,
    local: usize,
    derivative: usize,
    tolerance: f64,
    plans: &mut [Option<Plan>],
) -> Result<Vec<f64>> {
    let da = std::array::from_fn(|q| a.center[q] - c[q]);
    let db = std::array::from_fn(|q| b.center[q] - c[q]);
    let aa = a.basis.exponents[ia];
    let bb = b.basis.exponents[ib];
    let exponent = aa + bb + term.exponent;
    let size =
        a.basis.lshells.len() * b.basis.lshells.len() * native_derivatives::pairs(derivative).len();
    let channel = term.angular as usize;
    if channel != local
        && (!super::native_screen::channel_possible(a, da, channel, derivative)
            || !super::native_screen::channel_possible(b, db, channel, derivative))
    {
        return Ok(vec![0.0; size]);
    }
    // Radial exponents and coefficients do not change the angular algebra.
    // Reuse a plan for all radial terms in the same primitive-pair/channel.
    let plan = plans[channel]
        .get_or_insert_with(|| Plan::new(a, b, ia, ib, da, db, term, local, derivative));
    if matches!(term.power, 2 | 4) {
        let projection = match &*plan {
            Plan::Local { .. } => Some(None),
            Plan::Projector { gaussian, .. } => gaussian.map(|side| Some((channel, side))),
        };
        if let Some(projection) = projection {
            return Ok(super::native_gaussian::integrate(
                a, b, ia, ib, da, db, term, derivative, projection,
            ));
        }
    }
    // When all centres coincide, each value has exactly r^(La+Lb) dependence.
    // These common heavy-atom diagonal blocks therefore need no quadrature.
    if derivative == 0 && da == [0.0; 3] && db == [0.0; 3] {
        let factor = term.coefficient
            * native_radial::gaussian_moment(term.power as usize + a.l + b.l, exponent);
        return Ok(plan.values(1.0).into_iter().map(|v| v.0 * factor).collect());
    }
    let k = plan.angular_exponent();
    let peak = k / (2.0 * exponent);
    let constant = -aa * norm(da).powi(2) - bb * norm(db).powi(2) + k * peak * 0.5;
    ensure!(
        constant.is_finite() && exponent.is_finite(),
        "native ECP Gaussian geometry overflow"
    );
    let bound = super::native_screen::RadialBound::new(
        a, b, ia, ib, da, db, derivative, term, exponent, peak, constant, 1.0,
    );
    native_radial::integrate(
        |r| {
            // r² from volume cancels the ECP's r^-2 convention: only r^n remains.
            let factor = term.coefficient
                * r.powi(term.power)
                * (constant.min(0.0) - exponent * (r - peak).powi(2)).exp();
            plan.values(r)
                .into_iter()
                .map(|v| (factor * v.0, factor.abs() * v.1))
                .collect()
        },
        |left, right| bound.log_integral(left, right),
        size,
        exponent,
        peak,
        tolerance,
    )
}

/// Evaluate scalar ECP values or analytical FIRST nuclear derivatives directly
/// in Behemoth's Cartesian AO order. No native library or subprocess is used.
/// Basis shells through i and ECP projectors through l=7 are admitted. Values
/// are Hartree; derivatives are Hartree/bohr, one matrix per atom and axis.
pub(super) fn evaluate(molecule: &Molecule, derivative: bool) -> Result<Vec<Array2<f64>>> {
    evaluate_order(molecule, usize::from(derivative))
}

/// Shared validation and normalized Cartesian shell metadata for scalar operators.
pub(super) fn collect_shells(molecule: &Molecule) -> Result<(Vec<Shell<'_>>, usize)> {
    let mut shells = Vec::new();
    let mut nao = 0;
    for (atom, a) in molecule.atom.iter().enumerate() {
        ensure!(
            a.coord.iter().all(|v| v.is_finite()),
            "nonfinite ECP/basis centre"
        );
        for basis in &a.basis.shells {
            ensure!(!basis.lshells.is_empty(), "empty ECP Gaussian shell");
            let raw_l = basis.lshells[0].iter().sum::<isize>();
            ensure!(
                (0..=6).contains(&raw_l),
                "native Rust ECP supports orbital shells through i (l=6)"
            );
            let l = raw_l as usize;
            ensure!(
                basis.lshells.len() == (l + 1) * (l + 2) / 2
                    && basis
                        .lshells
                        .iter()
                        .all(|p| p.iter().all(|q| *q >= 0) && p.iter().sum::<isize>() == raw_l),
                "invalid Cartesian ECP shell"
            );
            ensure!(
                !basis.exponents.is_empty()
                    && basis.exponents.len() == basis.coefficients.len()
                    && basis.exponents.iter().all(|x| x.is_finite() && *x > 0.0)
                    && basis.coefficients.iter().all(|x| x.is_finite()),
                "invalid ECP Gaussian contraction"
            );
            shells.push(Shell {
                center: a.coord,
                atom,
                offset: nao,
                basis,
                l,
            });
            nao += basis.lshells.len();
        }
    }
    Ok((shells, nao))
}

/// Contract one shell pair independently. Workers own only small shell blocks;
/// the caller accumulates them in fixed order, making results independent of
/// Rayon scheduling and avoiding a full AO matrix or Hessian per worker.
fn shell_block(
    a: &Shell<'_>,
    b: &Shell<'_>,
    ecp: &super::Ecp,
    coord: [f64; 3],
    center: usize,
    derivative: usize,
) -> Result<Vec<f64>> {
    let size =
        a.basis.lshells.len() * b.basis.lshells.len() * native_derivatives::pairs(derivative).len();
    let count = a.basis.exponents.len() * b.basis.exponents.len();
    let tolerance = 2e-12 / (ecp.terms.len() * count) as f64;
    let compute = |index: usize| -> Result<Vec<f64>> {
        let ia = index / b.basis.exponents.len();
        let ib = index % b.basis.exponents.len();
        let mut block = vec![0.0; size];
        if a.basis.coefficients[ia] == 0.0 || b.basis.coefficients[ib] == 0.0 {
            return Ok(block);
        }
        let mut plans: Vec<Option<Plan>> = (0..=ecp.local_angular).map(|_| None).collect();
        for term in &ecp.terms {
            if term.coefficient == 0.0 {
                continue;
            }
            let values = primitive_block(
                a,
                b,
                ia,
                ib,
                coord,
                term,
                ecp.local_angular as usize,
                derivative,
                tolerance,
                &mut plans,
            )
            .with_context(|| {
                format!(
                    "native ECP centre {}, shells {}/{}, channel {}",
                    center + 1,
                    a.offset,
                    b.offset,
                    term.angular
                )
            })?;
            for (o, v) in block.iter_mut().zip(values) {
                *o += v;
            }
        }
        Ok(block)
    };
    let mut block = vec![0.0; size];
    // Two displaced contractions dominate small molecules after analytic
    // on-centre reduction. Splitting their primitive pairs lets idle workers
    // share this work; Rayon reuses the same pool, never nested OS threads.
    let parallel = count >= 4 && a.center != coord && b.center != coord;
    for first in (0..count).step_by(32) {
        let end = (first + 32).min(count);
        let pieces: Vec<_> = if parallel {
            (first..end).into_par_iter().map(&compute).collect()
        } else {
            (first..end).map(&compute).collect()
        };
        for piece in pieces {
            for (o, v) in block.iter_mut().zip(piece?) {
                *o += v;
            }
        }
    }
    Ok(block)
}

/// Scalar operator derivatives through second order. The Hessian consists of
/// (3N)^2 AO matrices in row-major nuclear-coordinate order, Hartree/bohr².
pub(super) fn evaluate_order(molecule: &Molecule, derivative: usize) -> Result<Vec<Array2<f64>>> {
    ensure!(derivative <= 2, "ECP derivative order must be 0, 1 or 2");
    let (shells, nao) = collect_shells(molecule)?;
    let coordinates = 3 * molecule.atom.len();
    let planes = match derivative {
        0 => 1,
        1 => coordinates,
        _ => coordinates * coordinates,
    };
    nao.checked_mul(nao)
        .and_then(|v| v.checked_mul(planes))
        .context("native ECP matrix size overflow")?;
    let bytes = nao
        .checked_mul(nao)
        .and_then(|v| v.checked_mul(planes))
        .and_then(|v| v.checked_mul(8))
        .context("ECP derivative allocation overflow")?;
    let budget = crate::numeric::memory::MemoryBudget::from_megabytes(
        crate::numeric::memory::default_max_memory_mb(),
    )?;
    ensure!(
        bytes <= budget.max_bytes(),
        "dense ECP derivatives exceed memory budget"
    );
    let mut out: Vec<Array2<f64>> = (0..planes).map(|_| Array2::zeros((nao, nao))).collect();
    for (center, atom) in molecule.atom.iter().enumerate() {
        let Some(ecp) = &atom.ecp else { continue };
        ensure!(!atom.ghost, "ghost centres cannot carry an ECP operator");
        ensure!(
            ecp.local_angular <= 8
                && !ecp.terms.is_empty()
                && ecp
                    .terms
                    .iter()
                    .any(|t| t.angular == ecp.local_angular as i32)
                && ecp.terms.iter().all(|t| (0..=4).contains(&t.power)
                    && (0..=ecp.local_angular as i32).contains(&t.angular)
                    && t.exponent.is_finite()
                    && t.exponent > 0.0
                    && t.coefficient.is_finite()),
            "invalid scalar ECP primitive/channel"
        );
        let pairs: Vec<_> = (0..shells.len())
            .flat_map(|sa| (0..=sa).map(move |sb| (sa, sb)))
            .filter(|&(sa, sb)| {
                derivative == 0 || shells[sa].atom != center || shells[sb].atom != center
            })
            .collect();
        // Bounded batches prevent a quadratic collection of intermediate
        // derivative blocks. Indexed parallel collection preserves pair order.
        for chunk in pairs.chunks(32) {
            let blocks: Vec<_> = chunk
                .par_iter()
                .map(|&(sa, sb)| {
                    shell_block(
                        &shells[sa],
                        &shells[sb],
                        ecp,
                        atom.coord,
                        center,
                        derivative,
                    )
                })
                .collect();
            for (&(sa, sb), block) in chunk.iter().zip(blocks) {
                let a = &shells[sa];
                let b = &shells[sb];
                let na = a.basis.lshells.len();
                let nb = b.basis.lshells.len();
                let size = na * nb;
                let block = block?;
                let mut accumulate = |plane: usize, i: usize, j: usize, v: f64| {
                    out[plane][[a.offset + i, b.offset + j]] += v;
                    if a.offset != b.offset {
                        out[plane][[b.offset + j, a.offset + i]] += v;
                    }
                };
                for i in 0..na {
                    for j in 0..nb {
                        if derivative == 2 {
                            super::native_hessian::accumulate(
                                &mut accumulate,
                                &block,
                                size,
                                i,
                                j,
                                nb,
                                a.atom,
                                b.atom,
                                center,
                                coordinates,
                            );
                        } else if derivative == 1 {
                            for q in 0..3 {
                                let da = block[(q + 1) * size + i * nb + j];
                                let db = block[(q + 4) * size + i * nb + j];
                                accumulate(3 * a.atom + q, i, j, da);
                                accumulate(3 * b.atom + q, i, j, db);
                                accumulate(3 * center + q, i, j, -da - db);
                            }
                        } else {
                            accumulate(0, i, j, block[i * nb + j]);
                        }
                    }
                }
            }
        }
    }
    ensure!(
        out.iter().flat_map(|m| m.iter()).all(|v| v.is_finite()),
        "native ECP matrix overflow"
    );
    Ok(out)
}
