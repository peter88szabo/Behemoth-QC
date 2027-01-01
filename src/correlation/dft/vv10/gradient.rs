//! Explicit nuclear derivative of the VV10 energy. Pulay terms are
//! provided by the ordinary energy-weighted density constructed with
//! the full converged KS operator, including the VV10 potential.

use super::response::{energy, fields, Site};
use crate::correlation::dft::{
    ao_grid::hessian_slot, partition::BeckeGradientScratch, vv10_integrator::Vv10Reference,
    BeckePartition, RksOptions,
};
use crate::molecule::Molecule;
use anyhow::{ensure, Result};
use ndarray::Array2;

/// Reconstruct the Becke weights on the independent VV10 quadrature for
/// both nuclear derivatives. Coordinates are in bohr. As in the original
/// grid construction, the radius belongs to the basis centre's element,
/// including for a ghost or an atom represented by a scalar ECP.
pub(crate) fn partition(mol: &Molecule, options: &RksOptions) -> Result<BeckePartition> {
    let (coords, charges): (Vec<_>, Vec<_>) =
        mol.atom.iter().map(|a| (a.coord, a.grid_charge())).unzip();
    BeckePartition::new(&coords, &charges, options.nonlocal.grid.radius_adjustment)
}

/// Add the fixed-density derivative (Eh/bohr) to an existing semilocal
/// XC gradient. UKS supplies Pα+Pβ. A grid point translates with its
/// parent nucleus. Both the explicit pair distances and the normalized
/// Becke weights therefore change, as do the AOs on all other centres.
pub(crate) fn add(
    molecule: &Molecule,
    options: &RksOptions,
    reference: Option<&Vv10Reference>,
    expected: f64,
    density: &Array2<f64>,
    result: &mut [[f64; 3]],
) -> Result<()> {
    let Some(nl) =
        Vv10Reference::rebuild(reference, molecule, options, options.nonlocal_correlation)?
    else {
        ensure!(expected == 0., "missing VV10 gradient reference");
        return Ok(());
    };
    let grid = &nl.grid;
    let n = nl.basis.number_of_aos();
    let atom_count = molecule.atom.len();
    let required = grid
        .len()
        .saturating_mul(512)
        .saturating_add(n.saturating_mul(8 * 64 * 32))
        .saturating_add(atom_count.saturating_pow(2).saturating_mul(128));
    ensure!(
        required < options.max_memory_mb.saturating_mul(1024 * 1024),
        "insufficient memory for the VV10 moving-grid gradient"
    );
    ensure!(
        result.len() == atom_count,
        "VV10 gradient and geometry dimensions differ"
    );
    let (points, gradients) = nl.descriptors(density)?;
    let mut sites = Vec::with_capacity(grid.len());
    for (p, &point) in points.iter().enumerate() {
        if let Some(site) = Site::from_point(p, grid.owners()[p], point, nl.parameters)? {
            sites.push(site);
        }
    }
    let field = fields(&sites, nl.parameters, 0);
    let actual = energy(&sites, &field, nl.parameters);
    ensure!(
        (actual - expected).abs() <= 2e-8 * (1. + expected.abs()),
        "VV10 gradient energy {actual:.12} differs from the SCF {expected:.12} Eh"
    );
    let partition = partition(molecule, options)?;
    let mut scratch = BeckeGradientScratch::new(atom_count);
    let mut dw = vec![[0.; 3]; atom_count];
    let centers = nl.basis.ao_atom_indices();
    let mut next = 0;
    for start in (0..grid.len()).step_by(64) {
        let end = (start + 64).min(grid.len());
        // The gradient of ∇ρ needs the AO Hessian, but no AO third derivative.
        let ao = nl.basis.spatial_derivatives(grid.batch(start..end), false);
        let product: Vec<_> = ao.planes[..4].iter().map(|a| density.dot(a)).collect();
        while next < sites.len() && sites[next].index < end {
            let site = &sites[next];
            let field = &field[next];
            next += 1;
            let p = site.index;
            let k = p - start;
            let owner = site.owner;
            let point = points[p];
            let base = grid.base_weights()[p];
            let fraction =
                partition.owner_weight_gradient(site.position, owner, &mut scratch, &mut dw);
            ensure!(
                (point.weight - base * fraction).abs() <= 5e-13 * (1. + base.abs()),
                "VV10 partition differs from the SCF at point {p}"
            );
            for (g, w) in result.iter_mut().zip(&dw) {
                for a in 0..3 {
                    g[a] += field.y[0] * point.density * base * w[a];
                }
            }
            // z=(ρ,∇ρ), v_z=Y_z^T v_Y. The quadrature weights are
            // already included in the descriptors and their adjoints.
            let (j, _) = site.density_derivatives(
                point.density,
                gradients[p],
                point.weight,
                nl.parameters.c,
                field.y,
            );
            let v: [f64; 4] = std::array::from_fn(|b| (0..3).map(|a| j[a][b] * field.y[a]).sum());
            for a in 0..3 {
                result[owner][a] += field.position[a];
            }
            for (mu, &center) in centers.iter().enumerate() {
                if center == owner {
                    continue;
                }
                let ix = (mu, k);
                // dρ=2 dφᵀ P φ and d∇ρ=2(d∇φᵀ P φ + dφᵀ P ∇φ).
                let left = v[0] * product[0][ix]
                    + (0..3).map(|b| v[1 + b] * product[1 + b][ix]).sum::<f64>();
                for a in 0..3 {
                    let right = (0..3)
                        .map(|b| v[1 + b] * ao.planes[hessian_slot(a, b)][ix])
                        .sum::<f64>();
                    let df = 2. * (left * ao.planes[1 + a][ix] + product[0][ix] * right);
                    result[owner][a] += df;
                    result[center][a] -= df;
                }
            }
        }
    }
    ensure!(
        result.iter().flatten().all(|x| x.is_finite()),
        "nonfinite VV10 gradient"
    );
    Ok(())
}
