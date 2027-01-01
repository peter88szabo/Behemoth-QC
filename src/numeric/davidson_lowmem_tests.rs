//! The space-saving Davidson variant must find the same spectrum as the
//! established solver, from a fixed-size subspace.

use std::cell::Cell;

use ndarray::{Array1, Array2};

use super::davidson::{davidson_lowest, DavidsonOperator, DavidsonOptions};
use super::davidson_lowmem::davidson_lowmem;
use super::linalg::{Backend, LinAlg};

struct Dense {
    matrix: Array2<f64>,
    /// Counts genuine operator applications, which is the cost that matters.
    /// The two solvers report `iterations` in different units -- the original
    /// counts cycles over a whole block, this variant counts single-vector
    /// steps -- so comparing those directly flatters one of them.
    applications: Cell<usize>,
}

impl DavidsonOperator for Dense {
    fn dimension(&self) -> usize {
        self.matrix.nrows()
    }
    fn diagonal(&self) -> anyhow::Result<Array1<f64>> {
        Ok(Array1::from_iter(
            (0..self.dimension()).map(|i| self.matrix[(i, i)]),
        ))
    }
    fn apply(&self, x: &Array1<f64>) -> anyhow::Result<Array1<f64>> {
        self.applications.set(self.applications.get() + 1);
        Ok(self.matrix.dot(x))
    }
}

/// Diagonally dominant with a spread of gaps, which is the shape of a Casida
/// matrix: orbital-energy differences on the diagonal, two-electron coupling
/// off it.
fn casida_like(dimension: usize) -> Dense {
    let mut matrix = Array2::<f64>::zeros((dimension, dimension));
    for i in 0..dimension {
        matrix[(i, i)] = 1.0 + i as f64 * 0.37;
        for j in 0..i {
            let coupling = 0.08 / (1.0 + (i as f64 - j as f64).abs());
            matrix[(i, j)] = coupling;
            matrix[(j, i)] = coupling;
        }
    }
    Dense { matrix, applications: Cell::new(0) }
}

/// The three-term recursion reproduces the exact lowest eigenvalues.
///
/// The reference is a full diagonalization rather than the other iterative
/// solver, so a bug shared by two Davidson implementations cannot hide.
#[test]
fn the_space_saving_davidson_reproduces_the_exact_lowest_eigenvalues() {
    let operator = casida_like(120);
    let linalg = LinAlg::new(Backend::Auto).unwrap();
    let (exact, _) = linalg.eigh(&operator.matrix).unwrap();

    let roots = 4;
    let result = davidson_lowmem(
        &operator,
        roots,
        DavidsonOptions {
            tolerance: 1.0e-9,
            max_iter: 400,
            ..DavidsonOptions::default()
        },
    )
    .unwrap();

    assert!(result.converged, "the space-saving solver must converge");
    for root in 0..roots {
        let deviation = (result.eigenvalues[root] - exact[root]).abs();
        println!(
            "VLP root {root}: {:.12} exact {:.12} deviation {deviation:.3e}",
            result.eigenvalues[root], exact[root]
        );
        assert!(deviation < 1.0e-8, "root {root} deviates by {deviation:.3e}");
    }
}

/// It agrees with the established Davidson while holding a bounded subspace.
///
/// The subspace assertion is the whole point of the method: storage stays at a
/// few vectors however many iterations the solve takes, against the space the
/// original accumulates and then has to restart from.
#[test]
fn the_space_saving_davidson_matches_the_original_with_a_bounded_subspace() {
    let operator = casida_like(200);
    let options = DavidsonOptions {
        tolerance: 1.0e-9,
        max_iter: 400,
        ..DavidsonOptions::default()
    };
    let original = davidson_lowest(&operator, 3, options.clone()).unwrap();
    let original_applications = operator.applications.get();
    operator.applications.set(0);
    let saving = davidson_lowmem(&operator, 3, options).unwrap();
    let saving_applications = operator.applications.get();

    for root in 0..3 {
        let deviation = (original.eigenvalues[root] - saving.eigenvalues[root]).abs();
        println!(
            "root {root}: original {:.12} space-saving {:.12} deviation {deviation:.3e}",
            original.eigenvalues[root], saving.eigenvalues[root]
        );
        assert!(deviation < 1.0e-8, "root {root} differs by {deviation:.3e}");
    }
    println!(
        "subspace vectors: original {}, space-saving {}",
        original.subspace_size, saving.subspace_size
    );
    println!(
        "operator applications: original {original_applications}, space-saving {saving_applications}"
    );
    assert!(
        saving.subspace_size <= 3,
        "the recursion must stay within three vectors, got {}",
        saving.subspace_size
    );
}

/// The roots come back in ascending order.
///
/// Each deflated solve finds the lowest eigenvalue orthogonal to the roots
/// already converged, which is the next one in exact arithmetic. The
/// three-dimensional subspace is a local method, though, so a solve can settle
/// on a higher root than its starting diagonal suggested -- on
/// water/def2-SVP/PBE0 the second and third excitations came back swapped
/// before this was enforced. Out-of-order roots are worse than a wrong number:
/// "root 1" silently means a different state than it does from the block
/// solver, and a root-following optimization would walk onto the wrong surface.
#[test]
fn the_lowmem_davidson_returns_roots_in_ascending_order() {
    let operator = casida_like(150);
    let result = davidson_lowmem(
        &operator,
        5,
        DavidsonOptions {
            tolerance: 1.0e-9,
            max_iter: 400,
            ..DavidsonOptions::default()
        },
    )
    .unwrap();

    for root in 1..5 {
        println!(
            "root {}: {:.12} <= root {}: {:.12}",
            root - 1,
            result.eigenvalues[root - 1],
            root,
            result.eigenvalues[root]
        );
        assert!(
            result.eigenvalues[root - 1] <= result.eigenvalues[root],
            "roots {} and {} are out of order: {} then {}",
            root - 1,
            root,
            result.eigenvalues[root - 1],
            result.eigenvalues[root]
        );
    }
}
