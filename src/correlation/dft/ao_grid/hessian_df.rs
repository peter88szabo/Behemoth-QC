//! Fixed-angular d/f derivatives with shared contracted radial factors.
//! Component normalization ratios are exponent independent. Cartesian rows
//! are assembled with const angular powers, then transformed in contiguous
//! point rows. Exterior points are zeroed before forming any polynomial.
use super::{
    cartesian_to_spherical_transform, AoValuesGradientAndHessian, MolecularGridBatch,
    PreparedAoShell, RhfBasisRepresentation,
};

pub(super) fn evaluate(
    shell: &PreparedAoShell,
    representation: RhfBasisRepresentation,
    batch: MolecularGridBatch<'_>,
    output: &mut AoValuesGradientAndHessian,
    output_offset: usize,
    tile: usize,
) {
    let count = shell.angular_components.len();
    let width = tile.min(batch.len());
    if width == 0 {
        return;
    }
    let mut radial = vec![[0.0; 6]; width];
    let mut cartesian = vec![0.0; count * 10 * width];
    let transform = (representation == RhfBasisRepresentation::Spherical)
        .then(|| cartesian_to_spherical_transform(shell.angular_momentum));
    for first in (0..batch.len()).step_by(width) {
        let n = width.min(batch.len() - first);
        radial[..n].fill([0.0; 6]);
        for (p, row) in radial[..n].iter_mut().enumerate() {
            let x = batch.x[first + p] - shell.center[0];
            let y = batch.y[first + p] - shell.center[1];
            let z = batch.z[first + p] - shell.center[2];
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
            *row = [x, y, z, r0, r1, r2sum];
        }
        for (component, &angular) in shell.angular_components.iter().enumerate() {
            let rows = &mut cartesian[component * 10 * n..(component + 1) * 10 * n];
            let scale = shell.component_scales[component];
            macro_rules! dispatch { ($($a:literal,$b:literal,$c:literal);+ $(;)?) => {
                match angular { $([$a,$b,$c] => component_rows::<$a,$b,$c>(&radial[..n], scale, rows),)+
                    _ => unreachable!("d/f angular component"), }
            }; }
            dispatch!(2,0,0; 1,1,0; 1,0,1; 0,2,0; 0,1,1; 0,0,2;
                3,0,0; 2,1,0; 2,0,1; 1,2,0; 1,1,1; 1,0,2; 0,3,0; 0,2,1; 0,1,2; 0,0,3);
        }
        for (derivative, matrix) in std::iter::once(&mut output.values)
            .chain(output.gradient.iter_mut())
            .chain(output.hessian.iter_mut())
            .enumerate()
        {
            let data = matrix.as_slice_mut().unwrap();
            for ao in 0..shell.output_count {
                let offset = (output_offset + ao) * batch.len() + first;
                let row = &mut data[offset..offset + n];
                if let Some(transform) = &transform {
                    row.fill(0.0);
                    for component in 0..count {
                        let coefficient = transform.coefficient(ao, component);
                        if coefficient == 0.0 {
                            continue;
                        }
                        let source = &cartesian[(component * 10 + derivative) * n
                            ..(component * 10 + derivative + 1) * n];
                        for p in 0..n {
                            row[p] += coefficient * source[p];
                        }
                    }
                } else {
                    row.copy_from_slice(
                        &cartesian[(ao * 10 + derivative) * n..(ao * 10 + derivative + 1) * n],
                    );
                }
            }
        }
    }
}

#[inline(always)]
fn powers<const L: usize>(x: f64) -> [f64; 3] {
    match L {
        0 => [1.0, 0.0, 0.0],
        1 => [x, 1.0, 0.0],
        2 => [x * x, 2.0 * x, 2.0],
        3 => [x * x * x, 3.0 * x * x, 6.0 * x],
        _ => unreachable!(),
    }
}

fn component_rows<const X: usize, const Y: usize, const Z: usize>(
    radial: &[[f64; 6]],
    scale: f64,
    rows: &mut [f64],
) {
    let n = radial.len();
    let mut slices = rows.chunks_exact_mut(n);
    let [v, gx, gy, gz, xx, xy, xz, yy, yz, zz] =
        std::array::from_fn::<_, 10, _>(|_| slices.next().unwrap());
    for p in 0..n {
        let [x, y, z, r0, r1, r2] = radial[p];
        let [a, ax, axx] = powers::<X>(x);
        let [b, by, byy] = powers::<Y>(y);
        let [c, cz, czz] = powers::<Z>(z);
        let polynomial = a * b * c;
        let px = ax * b * c;
        let py = a * by * c;
        let pz = a * b * cz;
        let r0 = r0 * scale;
        let r1 = -2.0 * r1 * scale;
        let r2 = 4.0 * r2 * scale;
        v[p] = polynomial * r0;
        gx[p] = px * r0 + polynomial * x * r1;
        gy[p] = py * r0 + polynomial * y * r1;
        gz[p] = pz * r0 + polynomial * z * r1;
        xx[p] = axx * b * c * r0 + (2.0 * px * x + polynomial) * r1 + polynomial * x * x * r2;
        xy[p] = ax * by * c * r0 + (px * y + py * x) * r1 + polynomial * x * y * r2;
        xz[p] = ax * b * cz * r0 + (px * z + pz * x) * r1 + polynomial * x * z * r2;
        yy[p] = a * byy * c * r0 + (2.0 * py * y + polynomial) * r1 + polynomial * y * y * r2;
        yz[p] = a * by * cz * r0 + (py * z + pz * y) * r1 + polynomial * y * z * r2;
        zz[p] = a * b * czz * r0 + (2.0 * pz * z + polynomial) * r1 + polynomial * z * z * r2;
    }
}
