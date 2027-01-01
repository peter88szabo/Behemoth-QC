//! Direct s-shell derivatives, without angular powers or spherical transforms.
use super::{AoValuesGradientAndHessian, MolecularGridBatch, PreparedAoShell};

pub(super) fn evaluate(
    shell: &PreparedAoShell,
    batch: MolecularGridBatch<'_>,
    output: &mut AoValuesGradientAndHessian,
    output_offset: usize,
) {
    let n = batch.len();
    let start = output_offset * n;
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
        values[p] = r0;
        gx[p] = -2.0 * x * r1;
        gy[p] = -2.0 * y * r1;
        gz[p] = -2.0 * z * r1;
        let a = -2.0 * r1;
        let b = 4.0 * r2sum;
        xx[p] = a + x * x * b;
        yy[p] = a + y * y * b;
        zz[p] = a + z * z * b;
        xy[p] = x * y * b;
        xz[p] = x * z * b;
        yz[p] = y * z * b;
    }
}
