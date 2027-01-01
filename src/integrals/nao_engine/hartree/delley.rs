//! Delley's partitioned-multipole Hartree solver.
//!
//! For a density `rho` on the molecular grid:
//!
//! 1. Subtract the free-atom superposition, leaving `delta_rho`, which has no
//!    nuclear cusp and therefore a fast-converging multipole expansion.
//! 2. Split `delta_rho` between centers with the partition of unity, and
//!    project each atom's share onto real spherical harmonics, shell by shell.
//!    The projection is a pure angular quadrature at fixed radius.
//! 3. Solve the radial Poisson equation for each `(atom, l, m)` channel. The
//!    one-dimensional Green's function is
//!
//!    ```text
//!    v_lm(r) = 4 pi / (2l+1) [ r^-(l+1) int_0^r s^(l+2) rho_lm(s) ds
//!                            + r^l      int_r^inf s^(1-l) rho_lm(s) ds ]
//!    ```
//!
//!    which is exactly what [`RadialCoulomb`] already accumulates in
//!    cumulative prefix/suffix form, so it is reused rather than rewritten.
//! 4. Evaluate `v_H` on the grid and add the free-atom potentials back.
//!
//! The cost is `O(N_points * (l_max+1)^2)` for the projection and evaluation,
//! plus a handful of one-dimensional solves. Nothing scales with an auxiliary
//! basis, and no metric is inverted.
//!
//! Following the production realizations, the grid used for integration is
//! kept separate from the logarithmic grid used for the Poisson solve: the
//! projected channels are splined off the integration shells and resampled,
//! because a Green's-function sweep wants a mesh uniform in `ln r` while the
//! integration shells are not.
//!
//! # References
//!
//! * B. Delley, J. Chem. Phys. **92**, 508 (1990) -- the scheme.
//! * V. Blum et al., Comput. Phys. Commun. **180**, 2175 (2009) -- production
//!   realization, the separate radial grid, and the distance-switched
//!   evaluation.
//! * R. E. Stratmann, G. E. Scuseria, M. J. Frisch, Chem. Phys. Lett. **257**,
//!   213 (1996) -- the partition of unity used to split the density.

use anyhow::{bail, Context, Result};
use ndarray::{Array2, ArrayView2};

use super::super::eval::evaluate_batch;
use super::super::poisson::RadialCoulomb;
use super::super::radial::RadialSpline;
use super::super::solid_harmonics;
use super::super::tolerances::NaoTolerances;
use super::super::xc::density::batch_density;
use super::super::{NaoBasis, NaoGrid};
use super::free_atom::FreeAtomSuperposition;

/// Controls for the multipole expansion and the radial solve.
#[derive(Clone, Copy, Debug)]
pub struct DelleyOptions {
    /// Highest angular momentum kept in the multipole expansion.
    ///
    /// This is the scheme's one real approximation. Production NAO codes run
    /// 4 for routine work and 6 for tight settings; it is a convergence
    /// parameter, not a fixed constant.
    pub multipole_l_max: usize,
    /// Points on the logarithmic mesh used for the radial Poisson solve.
    pub radial_mesh_points: usize,
    /// Innermost radius of that mesh, in bohr.
    pub first_radius: f64,
    /// Outermost radius, in bohr. Must reach past the density's support.
    pub last_radius: f64,
}

impl Default for DelleyOptions {
    fn default() -> Self {
        Self {
            multipole_l_max: 4,
            radial_mesh_points: 600,
            first_radius: 1.0e-5,
            last_radius: 40.0,
        }
    }
}

/// A converged Hartree potential in partitioned-multipole form.
pub struct DelleyHartree {
    centers: Vec<[f64; 3]>,
    /// Radial Poisson solution per atom and per `(l, m)` channel.
    channels: Vec<Vec<RadialCoulomb>>,
    l_max: usize,
    free_atoms: FreeAtomSuperposition,
}

impl DelleyHartree {
    /// Builds the potential for one density matrix.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        basis: &NaoBasis,
        grid: &NaoGrid,
        centers: &[[f64; 3]],
        density_matrix: ArrayView2<'_, f64>,
        free_atoms: &FreeAtomSuperposition,
        tolerances: &NaoTolerances,
        options: &DelleyOptions,
    ) -> Result<Self> {
        let atom_count = centers.len();
        let l_max = options.multipole_l_max;
        let channel_count = (l_max + 1) * (l_max + 1);

        // Projected delta_rho_lm on each atom's own integration shells.
        let mut projected: Vec<Vec<Vec<f64>>> = (0..atom_count)
            .map(|atom| vec![vec![0.0; grid.shell_radii(atom).len()]; channel_count])
            .collect();

        for batch in grid.batches() {
            let points = &grid.points()[batch.start..batch.end];
            let weights = &grid.weights()[batch.start..batch.end];
            let raw_weights = &grid.raw_weights()[batch.start..batch.end];
            let angular_weights = &grid.angular_weight()[batch.start..batch.end];
            let parents = &grid.parent_atom()[batch.start..batch.end];
            let shells = &grid.shell_index()[batch.start..batch.end];

            let values = evaluate_batch(basis, points, batch, tolerances.orbital_value, false);
            if values.orbital_count() == 0 {
                continue;
            }
            let electron = batch_density(&values, density_matrix, false);

            for point in 0..points.len() {
                let parent = parents[point] as usize;
                let shell = shells[point] as usize;
                // Partition value of the point's own center. weights = raw *
                // p_parent by construction, so this needs no second partition
                // evaluation and no division by a possibly-zero neighbour.
                let raw = raw_weights[point];
                if raw == 0.0 {
                    continue;
                }
                let partition = weights[point] / raw;
                let difference = electron.density[point] - free_atoms.density_at(points[point]);
                let amplitude = angular_weights[point] * partition * difference;
                if amplitude == 0.0 {
                    continue;
                }

                let displacement = [
                    points[point][0] - centers[parent][0],
                    points[point][1] - centers[parent][1],
                    points[point][2] - centers[parent][2],
                ];
                let radius = (displacement[0] * displacement[0]
                    + displacement[1] * displacement[1]
                    + displacement[2] * displacement[2])
                    .sqrt();

                let mut channel = 0usize;
                for l in 0..=l_max {
                    // The solid harmonic carries r^l; divide it out to recover
                    // the unit-sphere harmonic the projection needs.
                    let scale = if l == 0 {
                        1.0
                    } else if radius > 0.0 {
                        radius.powi(-(l as i32))
                    } else {
                        0.0
                    };
                    for harmonic in solid_harmonics::shell(l) {
                        let y = harmonic.value(displacement) * scale;
                        projected[parent][channel][shell] += amplitude * y;
                        channel += 1;
                    }
                }
            }
        }

        // Spline each channel off the integration shells, resample onto a
        // logarithmic mesh, and solve the radial Poisson equation there.
        let log_mesh = logarithmic_mesh(
            options.first_radius,
            options.last_radius,
            options.radial_mesh_points,
        );
        let mut channels = Vec::with_capacity(atom_count);
        for atom in 0..atom_count {
            let shell_radii = grid.shell_radii(atom).to_vec();
            let outer = shell_radii
                .last()
                .copied()
                .context("an atom contributed no radial shells")?;
            let mut per_atom = Vec::with_capacity(channel_count);
            let mut channel = 0usize;
            for l in 0..=l_max {
                for _ in solid_harmonics::shell(l) {
                    // xi_lm = r * rho_lm, which behaves as r^(l+1) at the
                    // origin -- exactly the form RadialSpline assumes.
                    let xi: Vec<f64> = shell_radii
                        .iter()
                        .zip(&projected[atom][channel])
                        .map(|(&r, &value)| r * value)
                        .collect();
                    let spline = RadialSpline::from_samples(l, shell_radii.clone(), xi, outer)
                        .with_context(|| {
                            format!("splining Hartree channel l={l} on atom {atom}")
                        })?;
                    let resampled: Vec<f64> = log_mesh
                        .iter()
                        .map(|&r| {
                            if r >= outer {
                                0.0
                            } else {
                                // shape * r^(l+1) recovers xi from the spline.
                                spline.eval_shape(r).f * r.powi(l as i32 + 1)
                            }
                        })
                        .collect();
                    let solution = RadialCoulomb::solve(l, &log_mesh, &resampled)
                        .with_context(|| format!("radial Poisson for l={l} on atom {atom}"))?;
                    per_atom.push(solution);
                    channel += 1;
                }
            }
            channels.push(per_atom);
        }

        if channels.len() != atom_count {
            bail!(
                "built {} channel sets for {atom_count} atoms",
                channels.len()
            );
        }

        Ok(Self {
            centers: centers.to_vec(),
            channels,
            l_max,
            free_atoms: free_atoms.clone(),
        })
    }

    /// Total Hartree potential at one point.
    pub fn potential_at(&self, point: [f64; 3]) -> f64 {
        let mut total = self.free_atoms.potential_at(point);
        for (atom, per_atom) in self.channels.iter().enumerate() {
            let displacement = [
                point[0] - self.centers[atom][0],
                point[1] - self.centers[atom][1],
                point[2] - self.centers[atom][2],
            ];
            let radius = (displacement[0] * displacement[0]
                + displacement[1] * displacement[1]
                + displacement[2] * displacement[2])
                .sqrt();
            let mut channel = 0usize;
            for l in 0..=self.l_max {
                let scale = if l == 0 {
                    1.0
                } else if radius > 0.0 {
                    radius.powi(-(l as i32))
                } else {
                    0.0
                };
                let safe_radius = radius.max(1.0e-12);
                for harmonic in solid_harmonics::shell(l) {
                    let y = harmonic.value(displacement) * scale;
                    total += per_atom[channel].potential(safe_radius) * y;
                    channel += 1;
                }
            }
        }
        total
    }

    /// The potential sampled at every grid point.
    pub fn potential_on_grid(&self, grid: &NaoGrid) -> Vec<f64> {
        grid.points()
            .iter()
            .map(|&point| self.potential_at(point))
            .collect()
    }
}

/// `J_(mu nu) = sum_g W_g phi_mu(g) v_H(g) phi_nu(g)`.
///
/// Identical in shape to the exchange-correlation assembly, and identical in
/// cost: this is the whole point of the scheme.
pub fn coulomb_matrix_from_potential(
    basis: &NaoBasis,
    grid: &NaoGrid,
    potential: &[f64],
    tolerances: &NaoTolerances,
) -> Array2<f64> {
    let n = basis.orbital_count();
    let mut matrix = Array2::<f64>::zeros((n, n));
    for batch in grid.batches() {
        let points = &grid.points()[batch.start..batch.end];
        let weights = &grid.weights()[batch.start..batch.end];
        let local_potential = &potential[batch.start..batch.end];
        let values = evaluate_batch(basis, points, batch, tolerances.orbital_value, false);
        let active = values.orbital_count();
        if active == 0 {
            continue;
        }
        let point_count = values.point_count;
        let mut weighted = vec![0.0; point_count];
        for point in 0..point_count {
            weighted[point] = weights[point] * local_potential[point];
        }
        for left in 0..active {
            let left_row = values.column(left);
            let global_left = values.active_orbitals[left];
            for right in 0..=left {
                let right_row = values.column(right);
                let mut sum = 0.0;
                for point in 0..point_count {
                    sum += weighted[point] * left_row[point] * right_row[point];
                }
                let global_right = values.active_orbitals[right];
                matrix[(global_left, global_right)] += sum;
                if global_left != global_right {
                    matrix[(global_right, global_left)] += sum;
                }
            }
        }
    }
    matrix
}

/// A mesh uniform in `ln r`, which the radial Poisson sweep requires.
fn logarithmic_mesh(first: f64, last: f64, points: usize) -> Vec<f64> {
    let step = (last / first).ln() / (points - 1) as f64;
    (0..points)
        .map(|index| first * (step * index as f64).exp())
        .collect()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::super::free_atom::FreeAtomRadial;
    use super::*;
    use crate::integrals::nao_engine::auxiliary::{generate_species_auxiliary, AuxiliaryOptions};
    use crate::integrals::nao_engine::auxiliary_basis::MolecularAuxiliary;
    use crate::integrals::nao_engine::generation::atomic_scf::{
        aufbau_configuration, hartree_potential, solve_atom, AtomicScfOptions,
    };
    use crate::integrals::nao_engine::generation::minimal_basis::{
        default_auxiliary_extras, generating_species_basis, minimal_species_basis,
        GenerationOptions,
    };
    use crate::integrals::nao_engine::grid::molecular_grid::NaoGridOptions;
    use crate::integrals::nao_engine::ri_v::metric::{CoulombMetric, MetricOptions};
    use crate::integrals::nao_engine::ri_v::three_center::ThreeCenterTensor;
    use crate::integrals::nao_engine::scf::{restricted_hartree_fock_nao, NaoRhfOptions};
    use crate::molecule::Molecule;

    /// Builds the free-atom tables from the same confined atomic solver the
    /// basis generation uses, so the subtracted density is consistent with the
    /// orbitals.
    fn free_atom_tables(atomic_numbers: &[u32]) -> Vec<FreeAtomRadial> {
        let mut distinct: Vec<u32> = atomic_numbers.to_vec();
        distinct.sort_unstable();
        distinct.dedup();
        distinct
            .into_iter()
            .map(|z| {
                let options = GenerationOptions::for_element(z);
                let cutoff = options.confinement.cutoff_radius().unwrap();
                // Same mesh the basis generation uses, so the subtracted
                // free-atom density is the one the orbitals were solved in.
                let step = (cutoff / options.first_radius).ln() / (options.mesh_points - 1) as f64;
                let radii: Vec<f64> = (0..options.mesh_points)
                    .map(|i| options.first_radius * (step * i as f64).exp())
                    .collect();
                let occupations = aufbau_configuration(z).unwrap();
                let scf_options = AtomicScfOptions {
                    confinement: options.confinement,
                    ..options.scf.clone()
                };
                let solution = solve_atom(z, &radii, &occupations, &scf_options).unwrap();
                let potential = hartree_potential(&solution.radii, &solution.density).unwrap();
                FreeAtomRadial::new(z, &solution.radii, &solution.density, &potential).unwrap()
            })
            .collect()
    }

    #[test]
    fn delley_hartree_matches_the_ri_v_coulomb_matrix() {
        // The RI-V path is validated to ~1e-8 against analytic four-centre
        // ERIs, so it is the reference here. Delley's scheme is a genuinely
        // different algorithm for the same physics: agreement is meaningful,
        // and its residual is the multipole truncation, not noise.
        let geometry = "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";
        let molecule = Molecule::new(geometry).charge(0).multi(1);
        let centers: Vec<[f64; 3]> = molecule.atom.iter().map(|a| a.coord).collect();
        let numbers: Vec<u32> = molecule.atom.iter().map(|a| u32::from(a.nproton)).collect();
        let nuclei: Vec<([f64; 3], f64)> = molecule
            .atom
            .iter()
            .map(|a| (a.coord, f64::from(a.nproton)))
            .collect();

        let mut orbital = Vec::new();
        let mut auxiliary_species = Vec::new();
        let mut cache: Vec<(u32, Arc<_>, Arc<_>)> = Vec::new();
        for &z in &numbers {
            if let Some((_, o, a)) = cache.iter().find(|(c, _, _)| *c == z) {
                orbital.push(Arc::clone(o));
                auxiliary_species.push(Arc::clone(a));
                continue;
            }
            let options = GenerationOptions::for_element(z);
            let minimal = minimal_species_basis(z, &options).unwrap();
            let generating =
                generating_species_basis(z, &options, &default_auxiliary_extras(z)).unwrap();
            let aux = Arc::new(
                generate_species_auxiliary(&generating.basis, &AuxiliaryOptions::default())
                    .unwrap(),
            );
            cache.push((z, Arc::clone(&minimal.basis), Arc::clone(&aux)));
            orbital.push(minimal.basis);
            auxiliary_species.push(aux);
        }

        let basis = NaoBasis::new(&centers, &orbital).unwrap();
        let auxiliary = MolecularAuxiliary::new(&centers, &auxiliary_species).unwrap();
        let cutoffs: Vec<f64> = basis
            .shells()
            .iter()
            .map(|s| s.r_cut())
            .chain(auxiliary.placed().iter().map(|p| p.channel.r_cut()))
            .collect();
        let grid = NaoGrid::build(
            &centers,
            &numbers,
            &NaoGridOptions {
                radial_shells: 90,
                angular_exactness: 29,
                ..NaoGridOptions::default()
            }
            .covering(cutoffs),
        )
        .unwrap();

        // A converged density from the existing, validated path.
        let converged = restricted_hartree_fock_nao(
            &basis,
            &auxiliary,
            &grid,
            &nuclei,
            10,
            &NaoRhfOptions::default(),
        )
        .unwrap();
        let density = converged.density;

        // Reference: RI-V Coulomb energy.
        let metric = CoulombMetric::build(&auxiliary, &grid, &MetricOptions::default()).unwrap();
        let tensor =
            ThreeCenterTensor::build(&basis, &auxiliary, &grid, &metric, &NaoTolerances::TIGHT)
                .unwrap();
        let reference_matrix = tensor.coulomb_matrix(&density).unwrap();
        let reference_energy = 0.5
            * density
                .iter()
                .zip(reference_matrix.iter())
                .map(|(d, j)| d * j)
                .sum::<f64>();

        // Delley.
        let free_atoms =
            FreeAtomSuperposition::new(&centers, &numbers, free_atom_tables(&numbers)).unwrap();
        let hartree = DelleyHartree::build(
            &basis,
            &grid,
            &centers,
            density.view(),
            &free_atoms,
            &NaoTolerances::TIGHT,
            &DelleyOptions::default(),
        )
        .unwrap();
        let potential = hartree.potential_on_grid(&grid);
        let delley_matrix =
            coulomb_matrix_from_potential(&basis, &grid, &potential, &NaoTolerances::TIGHT);
        let delley_energy = 0.5
            * density
                .iter()
                .zip(delley_matrix.iter())
                .map(|(d, j)| d * j)
                .sum::<f64>();

        let difference = (delley_energy - reference_energy).abs();
        let relative = difference / reference_energy.abs();
        println!(
            "Delley E_H = {delley_energy:.8}, RI-V E_H = {reference_energy:.8}, \
             diff = {difference:.3e} ({relative:.2e} relative)"
        );
        assert!(
            relative < 5.0e-3,
            "Delley Hartree disagrees with RI-V by {relative:.3e} relative \
             ({delley_energy} vs {reference_energy})"
        );
    }
}
