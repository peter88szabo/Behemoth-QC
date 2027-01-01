fn cenmass(m: &[usize], q: &mut [f64], p: &mut [f64], w: &[f64]) {
    // Initialize variables
    let mut vcm = [0.0; 3];
    let mut qcm = [0.0; 3];
    let mut wt = 0.0;
    let n = m.len();

    // Calculate total weight
    for i in 0..n {
        let j = m[i];
        wt += w[j];
    }

    // Calculate center of mass velocity and coordinates
    for i in 0..n {
        let j = m[i];
        let jx = 3 * j;
        let jy = jx + 1;
        let jz = jx + 2;

        vcm[0] += p[jx];
        vcm[1] += p[jy];
        vcm[2] += p[jz];

        qcm[0] += w[j] * q[jx];
        qcm[1] += w[j] * q[jy];
        qcm[2] += w[j] * q[jz];
    }

    // Calculate center of mass velocity and coordinates
    for i in 0..3 {
        vcm[i] /= wt;
        qcm[i] /= wt;
    }

    println!();
    // Update momenta and coordinates
    for i in 0..n {
        let j = m[i];
        let jx = 3 * j;
        let jy = jx + 1;
        let jz = jx + 2;
        println!("jx = {}, jy = {}, jz {}", jx, jy, jz);

        let pcm_x = w[j] * vcm[0];
        let pcm_y = w[j] * vcm[1];
        let pcm_z = w[j] * vcm[2];

        p[jx] -= pcm_x;
        p[jy] -= pcm_y;
        p[jz] -= pcm_z;

        q[jx] -= qcm[0];
        q[jy] -= qcm[1];
        q[jz] -= qcm[2];
    }
}

fn main() {
    let m = [0, 1, 2]; // Example m array, adjust as needed
    let mut q = [0.0, 0.0, 1.0, 2.0, 1.0, 0.0, 3.0, 4.0, 6.0]; // Initialize q array with appropriate size
    let mut p = [0.0; 9]; // Initialize p array with appropriate size
    let w = [0.1, 0.2, 0.3]; // Example w array, adjust as needed
    println!("{:?}", w);

    println!("{:?}", q);
    cenmass(&m, &mut q, &mut p, &w);
    println!("{:?}", q);

    // Now q and p have been updated with the new values
}
