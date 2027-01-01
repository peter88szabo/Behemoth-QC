//! P86 on a grid can cross the Perdew-Zunger r_s = 1 join between two
//! displaced geometries. Check the derivative of the actual local branch
//! and explicitly show when a larger finite difference changes branches.
//! See the PZ81 part of the bundled LibXC gga_c_p86 implementation and
//! J. P. Perdew and A. Zunger, Phys. Rev. B 23, 5048 (1981), Appendix C.
use super::{
    tests::scf, DoubleHybridMethod, DoubleHybridOptions, DoubleHybridReference, DoubleHybridScf,
};
use crate::correlation::dft::{MolecularGrid, PreparedAoBasis, RksOptions};
use crate::molecule::Molecule;
use anyhow::Result;
use ndarray::Array2;

/// Distorted formaldehyde in Angstrom. Both stored coordinate arrays
/// must follow the displacement of coordinate x, supplied in bohr.
fn formaldehyde(x: usize, step: f64) -> Molecule {
    let mut m = Molecule::new(
        "4
formaldehyde
C 0.01 0 0
O 0.0 0.01 1.21
H 0.94 -0.02 -0.59
H -0.93 0.03 -0.57
",
    )
    .basis("sto-3g")
    .charge(0)
    .multi(1);
    m.xyz[x / 3][x % 3] += step;
    m.atom[x / 3].coord[x % 3] += step;
    m.flatten_atom_orbital_info_for_hamiltonian();
    m
}

/// Classify each point by the same r_s = (3/(4 pi rho))^(1/3) branch as
/// P86. rho is the spin-summed SCF density in bohr^-3. The relaxed PT2
/// density would probe a different energy. Use the same point identities
/// even if a Becke weight rounds to zero at a displaced geometry.
fn high_density(
    m: &Molecule,
    o: &RksOptions,
    grid: &MolecularGrid,
    r: &DoubleHybridReference,
) -> Result<Vec<bool>> {
    let DoubleHybridScf::Restricted(s) = r.scf() else {
        unreachable!()
    };
    let basis = PreparedAoBasis::new(m, o.basis_representation)?;
    let mut branch = Vec::with_capacity(grid.len());
    for start in (0..grid.len()).step_by(128) {
        let a = basis.evaluate_batch(grid.batch(start..(start + 128).min(grid.len())));
        let da = s.density.dot(&a);
        for j in 0..a.ncols() {
            let density = a.column(j).dot(&da.column(j));
            branch.push(density > 3. / (4. * std::f64::consts::PI));
        }
    }
    Ok(branch)
}

/// Use full precision gradients so output rounding cannot dominate a very
/// short step. Count grid points changing branch at either endpoint and
/// compare each unsymmetrised Hessian row (Eh/bohr^2) to analytical H.
#[test]
#[ignore = "50 displaced revDSD-PBEP86-D4 gradient calculations"]
fn p86_local_force_constants() -> Result<()> {
    let mut o = scf();
    o.max_memory_mb = 1024;
    o.max_iterations = 180;
    o.energy_tolerance = 1e-12;
    o.density_tolerance = 1e-12;
    o.orbital_gradient_tolerance = 1e-11;
    o.grid.radial_points = 50;
    o.grid.angular_points = 194;
    let solve = |m: &mut Molecule| {
        DoubleHybridReference::new(
            m,
            DoubleHybridMethod::RevDsdPbeP86D4,
            &o,
            &DoubleHybridOptions::default(),
            false,
        )
    };
    let mut m = formaldehyde(0, 0.);
    let r = solve(&mut m)?;
    let hess: Array2<f64> = r.hessian(&mut m)?.hessian;
    let centers: Vec<[f64; 3]> = m
        .atom
        .iter()
        .map(|a| std::array::from_fn(|k| a.coord[k]))
        .collect();
    let grid = MolecularGrid::build(&m, &o.grid)?;
    let center = high_density(&m, &o, &grid, &r)?;
    let displaced = |x, step| -> Result<_> {
        let mut m = formaldehyde(x, step);
        let r = solve(&mut m)?;
        let moving = grid.rebuild_with_frozen_topology(&centers, &m, o.grid.radius_adjustment)?;
        let branch = high_density(&m, &o, &moving, &r)?;
        let gradient = r.gradient(&mut m)?.gradient;
        Ok((branch, gradient))
    };
    // This first step demonstrates why a regular, longer gradient
    // stencil cannot be treated as an oracle at every geometry.
    for (h, rows) in [(1.5e-4, 2..3), (5.0e-5, 0..12), (2.5e-5, 0..12)] {
        let mut maximum = 0_f64;
        let mut changes = 0;
        for x in rows {
            let (bp, gp) = displaced(x, h)?;
            let (bm, gm) = displaced(x, -h)?;
            changes += (0..center.len())
                .filter(|&j| bp[j] != center[j] || bm[j] != center[j])
                .count();
            for y in 0..12 {
                let value = (gp[y / 3][y % 3] - gm[y / 3][y % 3]) / (2. * h);
                let error = (value - hess[[x, y]]).abs();
                assert!(error.is_finite());
                maximum = maximum.max(error);
            }
        }
        eprintln!(
            "revDSD CH2O step {h:e} bohr, branch changes {changes}, max |dH| {maximum:e} Eh/bohr^2"
        );
        if h == 1.5e-4 {
            assert!(changes > 0, "C-z branch crossing was not reproduced");
        } else {
            assert_eq!(changes, 0);
            assert!(maximum < 3e-8, "branch-preserving difference {maximum:e}");
        }
    }
    Ok(())
}
