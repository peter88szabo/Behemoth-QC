//! Particle-hole RPA with static exchange (phRPAx, also called RPAx).
//!
//! For the distinct response and energy contractions see Ángyán, Liu,
//! Toulouse and Jansen, <https://doi.org/10.1021/ct200501r>. The spin-flip
//! sectors are discussed by Klopper et al., <https://doi.org/10.1016/j.cplett.2011.04.101>.
//!
//! At each coupling strength λ the orbital gaps are fixed. In a restricted
//! spin channel with d=+1 (singlet) or -1 (triplet), the interaction enters as
//!
//! ```text
//! A(λ) = diag(Δ) + λ [(1+d)(ia|jb) - (ij|ab)]
//! B(λ) =           λ [(1+d)(ia|jb) - (ib|ja)].
//! ```
//!
//! The ACFD energy is one half the integral of tr(K Pλ) from 0 to 1.
//! The exchange terms always enter the particle-hole response. The final
//! contraction uses either a Coulomb or an antisymmetrized interaction.
//! The direct RPA trace-log on the imaginary axis would omit exchange.
//! The reference orbitals are fixed, with no separate singles correction.
//!
//! For the Coulomb contraction the restricted triplet has zero weight.
//! For the antisymmetrized contraction the restricted weights are 1/2 for
//! the singlet and 3/2 for the triplet. An unrestricted determinant instead
//! needs the spin-conserving and spin-flip sectors, each with weight 1/2.
//! In the closed-shell limit this recovers (S+T)/2 + 2T/2 = S/2 + 3T/2.

use anyhow::{ensure, Context, Result};
use ndarray::Array2;

use crate::integrals::nao_engine::grid::radial_rules::gauss_legendre_unit_interval;

use super::response_solver::{
    positive, response_excitations_only, solve_response_with_instability, ResponseStability,
};
use super::screening::ResponseKernel;

/// How the kernel contracted against `P_l` is built.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AcfdKernel {
    /// Coulomb only, `K = (1+d) (ia|jb)`. QuAcK's default, and the setting its
    /// published numbers use. The triplet manifold contributes zero.
    #[default]
    Coulomb,
    /// Antisymmetrized, `K = (1+d) (ia|jb) - (ij|ab)`, with the compensating
    /// `1/2` singlet and `3/2` triplet factors QuAcK applies alongside it.
    Antisymmetrized,
}

/// One coupling-constant node's contribution.
#[derive(Clone, Copy, Debug)]
pub struct CouplingConstantPoint {
    pub lambda: f64,
    pub weight: f64,
    /// `tr[K P_l]` at this node.
    pub interaction_trace: f64,
    /// Minimum A(λ)−B(λ) eigenvalue in Eh, absent in TDA.
    pub lowest_a_minus_b: Option<f64>,
    /// Signed minimum Ω² in Eh² when A(λ)−B(λ) is positive. Its sign
    /// tests the inertia of A(λ)+B(λ) without another dense solve.
    pub lowest_squared_frequency: Option<f64>,
    /// Minimum eigenvalue of A(λ) in Eh on the TDA path alone.
    pub lowest_tda: Option<f64>,
}

impl CouplingConstantPoint {
    /// Check the signed response before the diagnostic continuation.
    /// No inverse or square of a TDA energy is involved.
    pub fn is_stable(&self) -> bool {
        match (
            self.lowest_a_minus_b,
            self.lowest_squared_frequency,
            self.lowest_tda,
        ) {
            (Some(m), Some(s), None) => positive(m) && positive(s),
            (None, None, Some(a)) => positive(a),
            _ => false,
        }
    }
}

/// One manifold's coupling integral, including the stability of both
/// endpoints which Gauss–Legendre quadrature never samples.
#[derive(Clone, Debug)]
pub struct CouplingConstantIntegral {
    /// Half the weighted sum of traces in Eh, manifold factor included.
    /// A continued response gives a diagnostic value only.
    pub correlation: f64,
    pub points: Vec<CouplingConstantPoint>,
    /// Lowest bare gap in Eh at λ=0. Spin-flip gaps may have either sign.
    pub lowest_gap: f64,
    /// Signed tests at λ=1, independent of the quadrature order.
    pub full_coupling: ResponseStability,
}

impl CouplingConstantIntegral {
    /// First sampled nonpositive response, including the endpoints.
    /// This reports a failing sample, not the precise position of a pole.
    pub fn first_unstable_coupling(&self) -> Option<f64> {
        if !positive(self.lowest_gap) {
            return Some(0.0);
        }
        self.points
            .iter()
            .filter(|point| !point.is_stable())
            .map(|point| point.lambda)
            .min_by(f64::total_cmp)
            .or_else(|| (!self.full_coupling.is_stable()).then_some(1.0))
    }

    /// The two factors are affine in λ. Positive-definite endpoints
    /// imply a positive-definite interior by convexity. Check the actual
    /// numerical solves too so that a failed node can never pass silently.
    pub fn is_stable(&self) -> bool {
        self.first_unstable_coupling().is_none()
    }
}

/// Integrates `tr[K P_l]` over the coupling constant for one spin manifold.
///
/// `a` and `b` are the response matrices at full coupling, `gaps` the
/// orbital-energy differences on the diagonal of `a`. The interaction is
/// recovered as `a - diag(gaps)` rather than rebuilt, so this cannot disagree
/// with the matrices the plasmon route used.
///
/// # Errors
///
/// Propagates a failed response solve. An unstable manifold is tolerated and
/// recorded on each point, as it is on the plasmon route: refusing here would
/// throw away the stable nodes along with the unstable ones.
pub fn coupling_constant_integral(
    a: &Array2<f64>,
    b: &Array2<f64>,
    gaps: &[f64],
    kernel: ResponseKernel,
    // `2(ia|jb)`, the direct problem's `B`. Required only for the singlet
    // RPAx manifold under `AcfdKernel::Coulomb`; ignored otherwise.
    coulomb: Option<&Array2<f64>>,
    acfd_kernel: AcfdKernel,
    nodes: usize,
    tamm_dancoff: bool,
) -> Result<CouplingConstantIntegral> {
    let dimension = a.nrows();
    ensure!(
        dimension > 0 && a.is_square() && b.dim() == a.dim(),
        "phRPAx-ACFD requires non-empty square response matrices of equal dimension"
    );
    ensure!(
        nodes > 0,
        "phRPAx-ACFD needs at least one coupling-constant node"
    );
    ensure!(
        gaps.len() == dimension && gaps.iter().all(|v| v.is_finite()),
        "phRPAx-ACFD needs one finite gap per particle-hole pair"
    );
    // A coarse quadrature can have no points beyond a near-endpoint
    // instability. Test λ=1 without the inverse roots used for amplitudes.
    let (_, full_coupling) = response_excitations_only(a, b, tamm_dancoff)?;
    let lowest_gap = gaps.iter().copied().fold(f64::INFINITY, f64::min);
    let triplet = matches!(
        kernel,
        ResponseKernel::ExchangeTriplet | ResponseKernel::DirectTriplet
    );

    // Subtract only the bare gaps, retaining diagonal interaction elements.
    let mut interaction = a.clone();
    for (ia, &gap) in gaps.iter().enumerate() {
        interaction[(ia, ia)] -= gap;
    }

    // The kernel contracted against `P_l`, which is not required to be the
    // kernel that was scaled in the response.
    let zeros = || Array2::<f64>::zeros((dimension, dimension));
    let (kernel_a, kernel_b) = match (acfd_kernel, kernel) {
        // Antisymmetrized: contract the same interaction that was scaled.
        (AcfdKernel::Antisymmetrized, _) => (interaction.clone(), b.clone()),
        // Direct RPA has no exchange term anywhere, so its interaction already
        // *is* the Coulomb kernel and the two conventions coincide.
        (AcfdKernel::Coulomb, ResponseKernel::Direct) => (interaction.clone(), b.clone()),
        // `(1+d) = 0` leaves a Coulomb-only kernel identically zero, so the
        // triplet manifold contributes nothing. Correct arithmetic, not a gap.
        (AcfdKernel::Coulomb, ResponseKernel::ExchangeTriplet)
        | (AcfdKernel::Coulomb, ResponseKernel::DirectTriplet) => (zeros(), zeros()),
        // The singlet RPAx interaction is `2(ia|jb) - (ij|ab)`, and the
        // Coulomb part cannot be separated back out of it -- the exchange term
        // is a different contraction of the same integrals, not an additive
        // piece that cancels against `B`. So it has to be supplied.
        (AcfdKernel::Coulomb, ResponseKernel::Exchange) => {
            let coulomb = coulomb.context(
                "the Coulomb-only ACFD kernel on the singlet RPAx manifold needs the \
                 direct-kernel B matrix, which is 2(ia|jb); it cannot be recovered from the \
                 exchange matrices",
            )?;
            ensure!(
                coulomb.dim() == a.dim(),
                "Coulomb kernel and response dimensions disagree"
            );
            (coulomb.clone(), coulomb.clone())
        }
    };

    let manifold_factor = match (acfd_kernel, triplet) {
        (AcfdKernel::Antisymmetrized, false) => 0.5,
        (AcfdKernel::Antisymmetrized, true) => 1.5,
        (AcfdKernel::Coulomb, _) => 1.0,
    };

    let mut points = Vec::with_capacity(nodes);
    let mut accumulated = 0.0;
    let kernel_trace: f64 = (0..dimension).map(|ia| kernel_a[(ia, ia)]).sum();

    for (lambda, weight) in gauss_legendre_unit_interval(nodes) {
        let mut scaled_a = &interaction * lambda;
        for (ia, &gap) in gaps.iter().enumerate() {
            scaled_a[(ia, ia)] += gap;
        }
        let scaled_b = b * lambda;

        // A Coulomb-only triplet has an identically zero contraction.
        // Its stability is still informative, even at a singular node
        // where normalising X and Y would require division by zero.
        if triplet && acfd_kernel == AcfdKernel::Coulomb {
            let (_, tests) = response_excitations_only(&scaled_a, &scaled_b, tamm_dancoff)?;
            let (lowest_squared_frequency, lowest_tda) = match tests {
                ResponseStability::Coupled {
                    lowest_squared_frequency,
                    ..
                } => (lowest_squared_frequency, None),
                ResponseStability::TammDancoff { lowest_a } => (None, Some(lowest_a)),
            };
            points.push(CouplingConstantPoint {
                lambda,
                weight,
                interaction_trace: 0.0,
                lowest_a_minus_b: tests.lowest_a_minus_b(),
                lowest_squared_frequency,
                lowest_tda,
            });
            continue;
        }
        let solution = solve_response_with_instability(&scaled_a, &scaled_b, tamm_dancoff, true)
            .with_context(|| format!("phRPAx-ACFD response at λ = {lambda:.12}"))?;

        // `X = (X+Y + X-Y)/2`, `Y = (X+Y - X-Y)/2`, both stored row-per-state,
        // so the traces below transpose relative to QuAcK's column-per-state
        // layout.
        let x = (&solution.x_plus_y + &solution.x_minus_y) * 0.5;
        let y = (&solution.x_plus_y - &solution.x_minus_y) * 0.5;

        let trace = trace_of_product(&x, &kernel_b, &y)
            + trace_of_product(&y, &kernel_b, &x)
            + trace_of_product(&x, &kernel_a, &x)
            + trace_of_product(&y, &kernel_a, &y)
            - kernel_trace;

        ensure!(
            trace.is_finite(),
            "non-finite phRPAx-ACFD trace at λ = {lambda:.12}"
        );
        accumulated += weight * trace;
        points.push(CouplingConstantPoint {
            lambda,
            weight,
            interaction_trace: trace,
            lowest_a_minus_b: solution.lowest_a_minus_b,
            lowest_squared_frequency: solution.lowest_squared_frequency,
            lowest_tda: tamm_dancoff.then(|| {
                solution
                    .excitations
                    .iter()
                    .copied()
                    .fold(f64::INFINITY, f64::min)
            }),
        });
    }

    let correlation = manifold_factor * 0.5 * accumulated;
    ensure!(correlation.is_finite(), "non-finite phRPAx-ACFD integral");
    Ok(CouplingConstantIntegral {
        correlation,
        points,
        lowest_gap,
        full_coupling,
    })
}

/// `tr[L M R^T]` for row-per-state amplitude matrices.
fn trace_of_product(left: &Array2<f64>, middle: &Array2<f64>, right: &Array2<f64>) -> f64 {
    // `tr[L M R^T] = sum_mn (L M)_mn R_mn`, which avoids forming the product
    // with `R^T` and then discarding everything off the diagonal.
    let intermediate = left.dot(middle);
    intermediate
        .iter()
        .zip(right.iter())
        .map(|(left_value, right_value)| left_value * right_value)
        .sum()
}
