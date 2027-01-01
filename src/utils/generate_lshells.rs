use crate::utils::orbitaltype::OrbitalType;

/// Generate all Cartesian angular momentum components [Lx, Ly, Lz]
/// for a given orbital type (S, P, D, F, ...).
///
/// Each orbital type corresponds to a total angular momentum quantum number L,
/// and the Cartesian components satisfy Lx + Ly + Lz = L.
///
/// The degeneracy (number of Cartesian functions) is given by:
///     (L + 1)(L + 2) / 2
///
/// (there are more Cartesian components than Spherical harmonics)
///
/// For example:
/// - S shell (l = 0) --> [[0, 0, 0]]
/// - P shell (l = 1) --> [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
/// - D shell (l = 2) --> `[[2,0,0], [1,1,0], [1,0,1], [0,2,0], [0,1,1], [0,0,2]]`
///
/// This is used to construct the Cartesian Gaussian atomic orbitals.
pub fn generate_lshells(orbital: &OrbitalType) -> Vec<[isize; 3]> {
    let l = match orbital {
        OrbitalType::S => 0,
        OrbitalType::P => 1,
        OrbitalType::D => 2,
        OrbitalType::F => 3,
        OrbitalType::G => 4,
        OrbitalType::H => 5,
        OrbitalType::I => 6,
        OrbitalType::Unknown(_) => return vec![],
    };

    let mut shells = Vec::new();
    for lx in (0..=l).rev() {
        for ly in (0..=(l - lx)).rev() {
            let lz = l - lx - ly;
            shells.push([lx, ly, lz]);
        }
    }
    shells
}
