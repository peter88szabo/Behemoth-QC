//! p-shell derivatives with one radial contraction shared by x, y and z.
use super::{AoValuesGradientAndHessian, MolecularGridBatch, PreparedAoShell};

pub(super) fn evaluate(
    shell: &PreparedAoShell,
    batch: MolecularGridBatch<'_>,
    output: &mut AoValuesGradientAndHessian,
    output_offset: usize,
) {
    let mut radial = vec![[0.0; 6]; batch.len()];
    for (p, values) in radial.iter_mut().enumerate() {
        let x = batch.x[p] - shell.center[0];
        let y = batch.y[p] - shell.center[1];
        let z = batch.z[p] - shell.center[2];
        let r2 = x * x + y * y + z * z;
        if r2 > shell.derivative_support_squared {
            continue;
        }
        let (mut r0, mut r1, mut r2sum) = (0.0, 0.0, 0.0);
        for (&a, &c) in shell.exponents.iter().zip(&shell.normalized_coefficients) {
            let v = c * (-a * r2).exp();
            r0 += v;
            r1 += a * v;
            r2sum += a * a * v;
        }
        *values = [x, y, z, r0, r1, r2sum];
    }
    for (c, angular) in shell.angular_components.iter().enumerate() {
        let ao = output_offset + c;
        match angular.iter().position(|&l| l == 1).unwrap() {
            0 => component::<0>(ao, &radial, output),
            1 => component::<1>(ao, &radial, output),
            _ => component::<2>(ao, &radial, output),
        }
    }
}

fn component<const A: usize>(
    ao: usize,
    radial: &[[f64; 6]],
    output: &mut AoValuesGradientAndHessian,
) {
    let n = radial.len();
    let start = ao * n;
    let values = &mut output.values.as_slice_mut().unwrap()[start..start + n];
    let [gx, gy, gz] = &mut output.gradient;
    let gx = &mut gx.as_slice_mut().unwrap()[start..start + n];
    let gy = &mut gy.as_slice_mut().unwrap()[start..start + n];
    let gz = &mut gz.as_slice_mut().unwrap()[start..start + n];
    let [xx, xy, xz, yy, yz, zz] = &mut output.hessian;
    let xx = &mut xx.as_slice_mut().unwrap()[start..start + n];
    let xy = &mut xy.as_slice_mut().unwrap()[start..start + n];
    let xz = &mut xz.as_slice_mut().unwrap()[start..start + n];
    let yy = &mut yy.as_slice_mut().unwrap()[start..start + n];
    let yz = &mut yz.as_slice_mut().unwrap()[start..start + n];
    let zz = &mut zz.as_slice_mut().unwrap()[start..start + n];
    for p in 0..n {
        let [x, y, z, r0, r1, r2] = radial[p];
        let u = radial[p][A];
        values[p] = u * r0;
        gx[p] = if A == 0 {
            r0 - 2.0 * x * x * r1
        } else {
            u * (-2.0 * x * r1)
        };
        gy[p] = if A == 1 {
            r0 - 2.0 * y * y * r1
        } else {
            u * (-2.0 * y * r1)
        };
        gz[p] = if A == 2 {
            r0 - 2.0 * z * z * r1
        } else {
            u * (-2.0 * z * r1)
        };
        let a = -2.0 * r1;
        let b = 4.0 * r2;
        xx[p] = u * (a + x * x * b) + if A == 0 { 2.0 * x * a } else { 0.0 };
        yy[p] = u * (a + y * y * b) + if A == 1 { 2.0 * y * a } else { 0.0 };
        zz[p] = u * (a + z * z * b) + if A == 2 { 2.0 * z * a } else { 0.0 };
        xy[p] = u * x * y * b
            + if A == 0 {
                y * a
            } else if A == 1 {
                x * a
            } else {
                0.0
            };
        xz[p] = u * x * z * b
            + if A == 0 {
                z * a
            } else if A == 2 {
                x * a
            } else {
                0.0
            };
        yz[p] = u * y * z * b
            + if A == 1 {
                z * a
            } else if A == 2 {
                y * a
            } else {
                0.0
            };
    }
}
