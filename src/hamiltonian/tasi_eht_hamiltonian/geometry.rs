//! Geometric helpers shared by the repulsion and Hamiltonian assemblies.


/// Euclidean inter-center distance `RAB` in bohr.
///
/// Working equation:
/// `RAB = ||RA - RB||₂`.
pub(crate) fn dist_bohr(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}
