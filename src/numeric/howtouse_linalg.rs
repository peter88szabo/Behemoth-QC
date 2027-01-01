mod linalg;
mod jacobi_diag_improved; // your external Jacobi file

use linalg::{Backend, LinAlg};
use ndarray::{array, Array1, Array2};

fn main() -> anyhow::Result<()> {
    // Pick backend: Auto (BLAS if available, else pure Rust)
    let la = LinAlg::new(Backend::Auto)?;

    // Example matrix (symmetric)
    let a: Array2<f64> = array![
        [4.0, 1.0, 1.0],
        [1.0, 3.0, 0.0],
        [1.0, 0.0, 2.0]
    ];

    // 1. Transpose
    let at = la.transpose(&a);
    println!("Transpose:\n{at:?}");

    // 2. Dot (cdot)
    let v1 = Array1::from(vec![1.0, 2.0, 3.0]);
    let v2 = Array1::from(vec![4.0, 5.0, 6.0]);
    let dot_val = la.cdot(v1.view(), v2.view());
    println!("Dot product = {dot_val}");

    // 3. Matmul
    let b: Array2<f64> = array![
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0]
    ];
    let c = la.matmul(&a, &b);
    println!("Matmul (A*I):\n{c:?}");

    // 4. Diad (outer product)
    let mut cmat = vec![vec![0.0; v1.len()]; v1.len()];
    la.diad(v1.as_slice().unwrap(), v2.as_slice().unwrap(), &mut cmat);
    println!("Diad matrix:");
    for row in &cmat {
        println!("{row:?}");
    }

    // 5. Eigen-decomposition
    let (w, v) = la.eigh(&a)?;
    println!("Eigenvalues: {w:?}");
    println!("Eigenvectors:\n{v:?}");

    Ok(())
}
