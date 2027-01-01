//! Exact rank-four factorization of the restricted meta-GGA point matrix.
//!
//! For descriptors x=(phi,dx,dy,dz), the matrix has the arrow form
//! A=[[a,b^T],[b,t I]]. Rotate b onto one derivative axis: two eigenvalues
//! are t, and only a symmetric 2x2 block remains. Signed square roots then
//! give A=L+ L+^T-L- L-^T, without divisions by a or t. No weights are cut
//! off. Four rank-one contributions replace the old two semilocal plus
//! three tau contributions.

use anyhow::{bail, Result};
use ndarray::Array2;

/// Each row is a descriptor-space factor, with its separate sign.
fn factor([a, bx, by, bz, tau]: [f64; 5]) -> ([[f64; 4]; 4], [f64; 4]) {
    let bnorm = bx.hypot(by).hypot(bz);
    if bnorm == 0.0 {
        let eigenvalues = [a, tau, tau, tau];
        return (std::array::from_fn(|i| std::array::from_fn(|j|
            if i == j { eigenvalues[i].abs().sqrt() } else { 0.0 })),
            eigenvalues.map(|v| if v == 0.0 { 0.0 } else { v.signum() }));
    }
    let u = [bx / bnorm, by / bnorm, bz / bnorm];
    // A stable Householder reflection supplies two perpendicular axes.
    let mut v = u;
    v[0] += if u[0] < 0.0 { -1.0 } else { 1.0 };
    let inv_norm = 1.0 / (2.0 * (1.0 + u[0].abs())).sqrt();
    for value in &mut v { *value *= inv_norm; }
    let tangent: [[f64; 3]; 2] = std::array::from_fn(|axis|
        std::array::from_fn(|j| if j == axis + 1 {
            1.0 - 2.0*v[axis+1]*v[j]
        } else { -2.0*v[axis+1]*v[j] }));

    let scale = a.abs().max(tau.abs()).max(bnorm);
    let aa = a / scale;
    let tt = tau / scale;
    let bb = bnorm / scale;
    let delta = 0.5 * (tt - aa);
    let rotation = bb / (delta.abs() + delta.hypot(bb));
    let rotation = if delta < 0.0 { -rotation } else { rotation };
    let c = 1.0 / (1.0 + rotation*rotation).sqrt();
    let s = rotation*c;
    let eigenvalues = [aa - rotation*bb, tt + rotation*bb, tt, tt];
    let root_scale = scale.sqrt();
    let roots = eigenvalues.map(|v| root_scale * v.abs().sqrt());
    let factors = [
        [roots[0]*c, -roots[0]*s*u[0], -roots[0]*s*u[1], -roots[0]*s*u[2]],
        [roots[1]*s, roots[1]*c*u[0], roots[1]*c*u[1], roots[1]*c*u[2]],
        [0.0, roots[2]*tangent[0][0], roots[2]*tangent[0][1], roots[2]*tangent[0][2]],
        [0.0, roots[3]*tangent[1][0], roots[3]*tangent[1][1], roots[3]*tangent[1][2]],
    ];
    (factors, eigenvalues.map(|v| if v == 0.0 { 0.0 } else { v.signum() }))
}

/// Returns the lower triangle of the combined semilocal + tau matrix.
pub(super) fn contract(
    values: &Array2<f64>, gradients: &[Array2<f64>; 3], coefficients: &[[f64; 5]],
) -> Result<Array2<f64>> {
    let (rows, points) = values.dim();
    if coefficients.len() != points || gradients.iter().any(|g| g.dim() != (rows, points)) {
        bail!("meta-GGA descriptor factor dimensions do not match");
    }
    if coefficients.iter().flatten().any(|v| !v.is_finite()) {
        bail!("meta-GGA descriptor factor is non-finite");
    }
    let mut output = Array2::zeros((rows, rows));
    if rows == 0 || points == 0 { return Ok(output); }
    let factors: Vec<_> = coefficients.iter().copied().map(factor).collect();
    let descriptors = [values, &gradients[0], &gradients[1], &gradients[2]]
        .map(|a| a.as_slice().expect("screened descriptors are row-major"));
    for sign in [1.0, -1.0] {
        let selected: Vec<_> = factors.iter().enumerate().flat_map(|(point, (f, signs))|
            (0..4).filter_map(move |channel|
                (signs[channel] == sign).then_some((point, f[channel])))).collect();
        if selected.is_empty() { continue; }
        let mut packed = Array2::zeros((rows, selected.len()));
        for (row, target) in packed.as_slice_mut().unwrap()
            .chunks_exact_mut(selected.len()).enumerate() {
            let [phi, dx, dy, dz] = descriptors.map(|d| &d[row*points..(row+1)*points]);
            for (target, &(point, f)) in target.iter_mut().zip(&selected) {
                *target = f[0]*phi[point] + f[1]*dx[point] + f[2]*dy[point] + f[3]*dz[point];
            }
        }
        crate::numeric::tensor_contractions::symmetric_rank_k_update_lower(&packed, sign, &mut output)?;
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rijk_mgga_descriptor_factor_reconstructs_signed_and_singular_arrows() {
        for scale in [1e-100, 1e-12, 1.0, 1e12, 1e100] {
            for a in [-2.0, 0.0, 1.0] { for tau in [-1.0, 0.0, 2.0] {
                for b in [[0.0; 3], [0.3,-0.7,0.2], [1e-14,0.0,0.0],
                    [-1.0,0.0,0.0], [0.0,0.0,1.0], [0.0,1.0,0.0]] {
                    let input = [a,b[0],b[1],b[2],tau].map(|v| v*scale);
                    let (f, signs) = factor(input);
                    for i in 0..4 { for j in 0..4 {
                        let actual: f64 = (0..4).map(|k| signs[k]*f[k][i]*f[k][j]).sum();
                        let expected = if i==0 && j==0 { input[0] }
                            else if i==0 { input[j] } else if j==0 { input[i] }
                            else if i==j { input[4] } else { 0.0 };
                        assert!((actual-expected).abs() < 8e-15*scale,
                            "input={input:?} ({i},{j}) {actual} != {expected}");
                    }}
                }
            }}
        }
    }

    #[test]
    fn rijk_mgga_descriptor_contraction_matches_direct_formula() {
        for rows in [0, 1, 9, 129] {
            let points = 31;
            let values = Array2::from_shape_fn((rows,points), |(i,p)| ((i+3*p) as f64).cos());
            let gradients = std::array::from_fn(|k| Array2::from_shape_fn((rows,points),
                |(i,p)| (0.2*(i+2*p+k) as f64).sin()));
            let coefficients: Vec<_> = (0..points).map(|p|
                std::array::from_fn(|k| 0.01*((p+3*k) as f64).cos())).collect();
            let actual = contract(&values,&gradients,&coefficients).unwrap();
            for i in 0..rows { for j in 0..=i {
                let mut expected = 0.0;
                for p in 0..points {
                    let w = coefficients[p];
                    expected += w[0]*values[(i,p)]*values[(j,p)];
                    for k in 0..3 {
                        expected += w[k+1]*(values[(i,p)]*gradients[k][(j,p)]
                            + gradients[k][(i,p)]*values[(j,p)])
                            + w[4]*gradients[k][(i,p)]*gradients[k][(j,p)];
                    }
                }
                assert!((actual[(i,j)]-expected).abs() < 2e-13);
            }}
        }
    }
}
