//! Blockwise positive cubature for one fixed determinant and geometry.
//!
//! Match charge and XC energy in every accepted group. Let M = sum w_i rho_i
//! and epsilon_i = e_i/rho_i, with e_i the XC energy per volume. For M > 0
//! the mean sum(w_i e_i)/M is between two node values on a positive rule.
//! Their barycentric weights give the desired two-point integral. This is
//! the two-moment case of finite Tchakaloff compression. AMG may use signed
//! Lebedev weights. In that case the interval condition must be checked.
//! Merge failed groups, and reject if even the full support cannot match.
//! A separate constant matrix restores the first variation. The two scalar
//! moments alone impose no exactness on the Fock matrix.
use super::*;
use std::sync::{Arc, Mutex};

/// Compute the two integrals for a contiguous region of the sorted grid.
/// The integrals are in electrons and hartree, respectively. Prefer large
/// charge contributions on either side to avoid amplifying tail weights.
fn pair(
    weights: &[f64],
    data: &[[f64; 2]],
    start: usize,
    end: usize,
    nodes: &mut Vec<(usize, f64)>,
) -> bool {
    let mut mass = 0.;
    let mut energy = 0.;
    let mut abs_moment = 0.;
    for i in start..end {
        let [rho, exc] = data[i];
        let m = weights[i] * rho;
        let e = weights[i] * exc;
        mass += m;
        energy += e;
        abs_moment += m.abs() + e.abs();
    }
    // A group of identically vanishing integrands needs no representative.
    if abs_moment == 0. {
        return true;
    }
    if mass <= 0. {
        return false;
    }
    let mean = energy / mass;
    let (mut lo, mut hi) = (None, None);
    let mut strength = [0.; 2];
    for i in start..end {
        let [rho, exc] = data[i];
        if weights[i] <= 0. || rho <= 0. {
            continue;
        }
        let m = weights[i] * rho;
        let value = exc / rho;
        if value <= mean && m > strength[0] {
            lo = Some((i, value));
            strength[0] = m;
        }
        if value >= mean && m > strength[1] {
            hi = Some((i, value));
            strength[1] = m;
        }
    }
    let (Some((l, a)), Some((h, b))) = (lo, hi) else {
        return false;
    };
    let fraction = if a == b {
        1.
    } else {
        ((b - mean) / (b - a)).clamp(0., 1.)
    };
    let pair = [
        (l, mass * fraction / data[l][0]),
        (h, mass * (1. - fraction) / data[h][0]),
    ];
    // No unsafe extrapolation outside the energy interval. Reject excessive
    // amplification near a node of the pilot density as well.
    let bound = 32. * (end - start) as f64;
    if pair
        .iter()
        .any(|&(i, w)| !w.is_finite() || w > bound * weights[i])
    {
        return false;
    }
    for (i, w) in pair {
        if w > 0. {
            nodes.push((i, w));
        }
    }
    true
}

/// Subdivide in spatial order until each group spans at most `block`
/// original nodes. An infeasible group is retried together with its sibling.
/// The common case visits each point twice and allocates no dense moment table.
fn subdivide(
    weights: &[f64],
    data: &[[f64; 2]],
    start: usize,
    end: usize,
    block: usize,
    nodes: &mut Vec<(usize, f64)>,
) -> bool {
    if end - start > block {
        let mark = nodes.len();
        let mid = start + (end - start) / 2;
        if subdivide(weights, data, start, mid, block, nodes)
            && subdivide(weights, data, mid, end, block, nodes)
        {
            return true;
        }
        nodes.truncate(mark);
    }
    pair(weights, data, start, end, nodes)
}

/// Obtain pilot values in exactly the order used by the production XC
/// integrator. Work at the parent points is done only once. The capture
/// exists only in this test build and is freed before the final SCF.
pub(super) fn compress(
    sys: &System<'_>,
    method: Method,
    mut grid: MolecularGrid,
    initial: &RestrictedScfResult<KohnShamBuild>,
    block: usize,
) -> Result<(MolecularGrid, XcIntegrationResult, Quad)> {
    ensure!(block >= 3, "expected at least three input nodes per block");
    let values = Arc::new(Mutex::new(vec![[f64::NAN; 2]; grid.len()]));
    grid.pilot_data = Some(values.clone());
    let mut rule = Quad::new(sys.m, method, grid)?;
    let target = rule.integrate(initial, sys.occ)?;
    // A checked single point reuses this parent and its AO cache for
    // the final energy, without rebuilding a second large quadrature.
    let parent = match &mut rule {
        Quad::Pbe(q) => &mut q.grid,
        Quad::Pbe0(q) => &mut q.grid,
        Quad::Scan(q) => q.pilot_grid_mut(),
    };
    parent.pilot_data = None;
    let data = Arc::try_unwrap(values)
        .map_err(|_| anyhow::anyhow!("unexpected grid alias"))?
        .into_inner()
        .map_err(|_| anyhow::anyhow!("incomplete pilot capture"))?;
    ensure!(
        data.iter().flatten().all(|v| v.is_finite()),
        "incomplete pilot descriptors"
    );
    let begin = Instant::now();
    let mut nodes = Vec::with_capacity(parent.len() * 4 / block);
    ensure!(
        subdivide(parent.weights(), &data, 0, parent.len(), block, &mut nodes),
        "no positive two-moment rule for this parent"
    );
    let mut count = 0.;
    let mut energy = 0.;
    for &(i, w) in &nodes {
        count += w * data[i][0];
        energy += w * data[i][1];
    }
    let residual = (count - target.integrated_electron_count)
        .abs()
        .max((energy - target.xc_energy).abs());
    ensure!(
        residual < 2e-9,
        "failed charge or energy check on compressed nodes: {residual}"
    );
    let grid = parent.positive_subset(&nodes)?;
    eprintln!("compressed block={block} parent_nodes={} retained_nodes={} removed_nodes={} charge_energy_max={residual:.6e} compression_seconds={:.6}",parent.len(),grid.len(),parent.len()-grid.len(),begin.elapsed().as_secs_f64());
    Ok((grid, target, rule))
}

#[cfg(test)]
mod tests {
    use super::*;
    /// A signed block with a negative cell must merge. Reordering should
    /// never allow a negative or unused tail node in the accepted support.
    #[test]
    fn charge_energy_compression_preserves_both_moments() {
        let w = [-1., 0.1, 0.2, 0.3, 1., 2., 3., 1.];
        let data = [
            [1., -2.],
            [1., -1.],
            [1., -1.],
            [0., 0.],
            [1., -1.],
            [1., -1.5],
            [1., -3.],
            [1., -3.],
        ];
        let mut nodes = Vec::new();
        assert!(subdivide(&w, &data, 0, w.len(), 4, &mut nodes));
        assert!(nodes.len() <= 2);
        assert!(nodes.iter().all(|&(i, x)| w[i] > 0. && x > 0.));
        for k in 0..2 {
            let exact: f64 = w.iter().zip(data).map(|(x, f)| x * f[k]).sum();
            let result: f64 = nodes.iter().map(|&(i, x)| x * data[i][k]).sum();
            assert!((exact - result).abs() < 1e-12);
        }
    }

    /// The theorem requires a positive measure. Refuse an impossible mean
    /// outside the retained convex hull, even with positive total charge.
    #[test]
    fn charge_energy_compression_rejects_bad_signed_measure() {
        let mut nodes = Vec::new();
        assert!(!subdivide(
            &[-1., 2.],
            &[[1., -1.], [1., -3.]],
            0,
            2,
            4,
            &mut nodes
        ));
        assert!(nodes.is_empty());
    }
}
