//! The TASI driver: single-point energy and analytic gradient on [`Molecule`].
//!
//! This is the only place the pieces are assembled -- engine, Hamiltonian,
//! eigensolve, repulsion, dispersion and embedding -- and the only place that
//! knows the order they run in.

use anyhow::{anyhow, bail, Result};
use ndarray::Array2;

use crate::integrals::overlap::{overlap_ao_pair, overlap_ao_pair_value_and_grad};
use crate::lowdin_gendiag::{diag_in_orthonormal_basis_with_linalg, lowdin_orthogonalizer};
use crate::molecule::Molecule;
use crate::numeric::linalg::{Backend, LinAlg};

use super::density::{
    closed_shell_occupation, density_from_coeffs, density_from_occ_coeffs,
    electronic_energy_density, energy_weighted_density, energy_weighted_density_from_occ_coeffs,
};
use super::dispersion::tasi_ts_dispersion_energy;
use super::dispersion_response::dispersion_response;
use super::embedding::TasiEmbedding;
use super::gaussian_basis::tasi_contracted_gaussians;
use super::geometry::dist_bohr;
use super::hamiltonian_core::{build_tasi_seoem_hamiltonian, build_tasi_seoem_hamiltonian_core};
use super::params::{atom_type_label, bond_key, TasiBasisKind, TasiEhtParams, TasiRepulsionKind};
use super::repulsion::repulsion_energy;
use super::result::TasiEhtResult;
use super::shell_repulsion;

impl Molecule {
    /// Run the Tasi SEOEM (EHMO-ASED) model for **closed-shell total energy**.
    ///
    /// Working equations:
    /// - Eq. (1): `Etot = Eelec + Erep`
    /// - Eq. (2): `Eelec = Σµ Σν Pµν Hµν` (density form)
    /// - Eq. (3): `Erep = Σ_{A<B} EAB`
    /// - Eq. (7): generalized eigenproblem `H C = S C ε`
    /// - Eq. (9–11): definitions of `H` via Wolfsberg–Helmholtz with distance-dependent `K`
    /// - Eq. (12): Jurs–Dixon two-body repulsion `EAB`
    pub fn tasi_eht_energy_closed_shell(
        &mut self,
        params: &TasiEhtParams,
        tol: f64,
    ) -> Result<TasiEhtResult> {
        let nelec: isize =
            self.atom.iter().map(|a| a.nproton as isize).sum::<isize>() - self.charge;
        if nelec < 0 {
            bail!("invalid electron count: sum(Z)-charge = {nelec}");
        }
        let nelec = nelec as usize;
        let nocc = closed_shell_occupation(nelec)?;

        let engine_overlap = params.basis_kind.overlap(self, params)?;
        let overlap = engine_overlap.matrix;
        let ao_data = engine_overlap.ao_data;
        let ao_to_atom: Vec<usize> = ao_data.iter().map(|(atom, _)| *atom).collect();
        let mut hamiltonian =
            build_tasi_seoem_hamiltonian_core(self, &overlap, params, &ao_data)?;
        let embedding = TasiEmbedding::prepare(self, params)?;
        if let Some(env) = &embedding {
            env.apply(&ao_to_atom, &overlap, &mut hamiltonian);
        }
        let embedding_core_energy = embedding.as_ref().map_or(0.0, |env| env.core_energy);

        let linalg = LinAlg::new(Backend::Auto)?;
        let x = lowdin_orthogonalizer(&overlap, tol)?;
        let (mo_energies_a, mo_coeffs) =
            diag_in_orthonormal_basis_with_linalg(&linalg, &hamiltonian, &x, 1)?;
        let mo_energies = mo_energies_a.to_vec();

        let density = density_from_coeffs(&linalg, &mo_coeffs, nocc)?;
        let e_elec = electronic_energy_density(&density, &hamiltonian)?;
        let e_rep = repulsion_energy(self, params)?;
        let e0 = e_elec + e_rep + embedding_core_energy;
        let e_disp = tasi_ts_dispersion_energy(self, &ao_to_atom, params, &density, &overlap)?;
        let e_tot = e0 + e_disp;

        Ok(TasiEhtResult {
            overlap,
            hamiltonian,
            mo_energies,
            mo_coeffs,
            density,
            e_elec,
            e_rep,
            embedding_core_energy,
            point_charge_gradient: None,
            e0,
            e_disp,
            e_tot,
            nelec,
            nocc,
        })
    }

    /// Run Tasi SEOEM with occupations filled from `(charge, multiplicity)`.
    ///
    /// This uses the same one-electron Hamiltonian as the closed-shell routine,
    /// but avoids rejecting odd-electron W4/BH9 species during parameter fitting.
    pub fn tasi_eht_energy(&mut self, params: &TasiEhtParams, tol: f64) -> Result<TasiEhtResult> {
        let engine_overlap = params.basis_kind.overlap(self, params)?;
        let overlap = engine_overlap.matrix;
        let ao_data = engine_overlap.ao_data;
        let ao_to_atom: Vec<usize> = ao_data.iter().map(|(atom, _)| *atom).collect();
        let mut hamiltonian =
            build_tasi_seoem_hamiltonian_core(self, &overlap, params, &ao_data)?;
        let embedding = TasiEmbedding::prepare(self, params)?;
        if let Some(env) = &embedding {
            env.apply(&ao_to_atom, &overlap, &mut hamiltonian);
        }
        let embedding_core_energy = embedding.as_ref().map_or(0.0, |env| env.core_energy);
        let solution = self.solve_one_electron(hamiltonian.clone(), overlap.clone(), tol)?;
        let linalg = LinAlg::new(Backend::Auto)?;
        let density = density_from_occ_coeffs(&linalg, &solution.mo_coeffs, &solution.mo_occ)?;
        let e_elec = electronic_energy_density(&density, &hamiltonian)?;
        let e_rep = repulsion_energy(self, params)?;
        let e0 = e_elec + e_rep + embedding_core_energy;
        let e_disp = tasi_ts_dispersion_energy(self, &ao_to_atom, params, &density, &overlap)?;
        let e_tot = e0 + e_disp;
        let nocc = solution.mo_occ.iter().filter(|&&o| o > 0).count();

        Ok(TasiEhtResult {
            overlap,
            hamiltonian,
            mo_energies: solution.mo_energies,
            mo_coeffs: solution.mo_coeffs,
            density,
            e_elec,
            e_rep,
            embedding_core_energy,
            point_charge_gradient: None,
            e0,
            e_disp,
            e_tot,
            nelec: solution.nelec,
            nocc,
        })
    }

    /// Run the Tasi SEOEM model for total energy + analytic gradient.
    ///
    /// This is a single-shot open-shell extension, not an SCF ROHF method.
    /// Occupations are filled from `(charge, multiplicity)` as total MO
    /// occupations `2/1/0`, and both `P` and `W` use those occupations.
    ///
    /// Working equations:
    /// - Eq. (13): grad_A Etot (overlap + distance derivative terms).
    /// - Occupation-weighted energy-weighted density `W`.
    pub fn tasi_eht_energy_gradient(
        &mut self,
        params: &TasiEhtParams,
        tol: f64,
    ) -> Result<(TasiEhtResult, Vec<f64>)> {
        self.flatten_atom_orbital_info_for_hamiltonian();
        // Gaussian-engine scratch: the Slater engine neither needs nor can
        // index these, because they are laid out over `ao_data_flat`.
        // Exponents *and* coefficients: the contraction is renormalized after
        // the exponents are scaled, so differentiating with the tabulated
        // coefficients would differentiate a different basis than the energy
        // was computed in -- which shows up as an optimizer walking uphill.
        let gaussian_basis = match params.basis_kind {
            TasiBasisKind::Gaussian => Some(tasi_contracted_gaussians(self, params)?),
            TasiBasisKind::Slater => None,
        };
        // The overlap and its derivative must come from the same basis, or the
        // analytic gradient silently stops matching the energy it differentiates.
        let engine_overlap = params.basis_kind.overlap_with_gradient(self, params)?;
        let overlap = engine_overlap.overlap.matrix;
        let slater_overlap_gradient = engine_overlap.gradient;

        let ao_data = engine_overlap.overlap.ao_data;
        let ao_to_atom: Vec<usize> = ao_data.iter().map(|(atom, _)| *atom).collect();

        let nat = self.atom.len();
        let nao = ao_data.len();
        let linalg = LinAlg::new(Backend::Auto)?;

        let mut atom_labels = Vec::with_capacity(nat);
        let mut atom_params = Vec::with_capacity(nat);
        for atom in &self.atom {
            let label = atom_type_label(&atom.element, params)?;
            let at = params
                .atoms
                .get(&label)
                .ok_or_else(|| anyhow!("missing ATOM parameters for `{label}`"))?;
            atom_labels.push(label);
            atom_params.push(at);
        }

        // The engine already resolved each AO's ionization potential; reading it
        // back off `ao_data_flat` would reintroduce the Gaussian AO layout.
        let mut h_diag = vec![0.0f64; nao];
        for (mu, (_, ionization)) in ao_data.iter().enumerate() {
            h_diag[mu] = -ionization;
        }

        let mut k_ab = Array2::<f64>::zeros((nat, nat));
        let mut r_param_ab = Array2::<f64>::zeros((nat, nat));
        let mut beta_ab = Array2::<f64>::zeros((nat, nat));
        for a in 0..nat {
            for b in (a + 1)..nat {
                let bp = params
                    .bonds
                    .get(&bond_key(&atom_labels[a], &atom_labels[b]))
                    .ok_or_else(|| {
                        anyhow!(
                            "missing BOND parameters for `{}`-`{}`",
                            atom_labels[a],
                            atom_labels[b]
                        )
                    })?;
                let rab = dist_bohr(self.atom[a].coord, self.atom[b].coord);
                if rab == 0.0 {
                    bail!("zero interatomic distance between atoms {a} and {b}");
                }
                let k = bp.kappa * (-bp.r * rab.powf(bp.beta)).exp();
                k_ab[(a, b)] = k;
                k_ab[(b, a)] = k;
                r_param_ab[(a, b)] = bp.r;
                r_param_ab[(b, a)] = bp.r;
                beta_ab[(a, b)] = bp.beta;
                beta_ab[(b, a)] = bp.beta;
            }
        }

        // Built by the shared routine, not inline. This assembly used to be
        // duplicated here, with its own copy of `K_AB(R) = kappa exp(-r R^b)`.
        // The two agreed only as long as both were edited together: changing
        // the Wolfsberg-Helmholtz factor in one place made `todo = energy` and
        // `todo = gradient` report different energies for the same geometry,
        // with nothing to flag it. The `k_ab` table below is still needed, but
        // only for the *derivative* of `K`, which is genuinely local to the
        // gradient.
        let mut hamiltonian =
            build_tasi_seoem_hamiltonian_core(self, &overlap, params, &ao_data)?;

        let embedding = TasiEmbedding::prepare(self, params)?;
        if let Some(env) = &embedding {
            env.apply(&ao_to_atom, &overlap, &mut hamiltonian);
        }
        let embedding_core_energy = embedding.as_ref().map_or(0.0, |env| env.core_energy);

        let solution = self.solve_one_electron(hamiltonian.clone(), overlap.clone(), tol)?;
        let mo_energies = solution.mo_energies;
        let mo_coeffs = solution.mo_coeffs;
        let mo_occ = solution.mo_occ;
        let nelec = solution.nelec;
        let nocc = mo_occ.iter().filter(|&&o| o > 0).count();

        let density = density_from_occ_coeffs(&linalg, &mo_coeffs, &mo_occ)?;
        let wmat =
            energy_weighted_density_from_occ_coeffs(&linalg, &mo_coeffs, &mo_energies, &mo_occ)?;
        let e_elec = electronic_energy_density(&density, &hamiltonian)?;
        let e_rep = repulsion_energy(self, params)?;
        let e0 = e_elec + e_rep + embedding_core_energy;
        let e_disp = tasi_ts_dispersion_energy(self, &ao_to_atom, params, &density, &overlap)?;
        let e_tot = e0 + e_disp;

        let response = dispersion_response(
            self, &ao_to_atom, params, &density, &overlap, &mo_coeffs, &mo_energies, &mo_occ,
        )?;
        let gradient_density = &density + &response.h;
        let gradient_w = &wmat - &response.s;

        let mut aos_by_atom = vec![Vec::new(); nat];
        for (mu, atom) in ao_to_atom.iter().enumerate() {
            aos_by_atom[*atom].push(mu);
        }

        let mut grad = vec![0.0f64; nat * 3];
        for a in 0..nat {
            for b in (a + 1)..nat {
                let ra = self.atom[a].coord;
                let rb = self.atom[b].coord;
                let rab = dist_bohr(ra, rb);
                if rab == 0.0 {
                    bail!("zero interatomic distance between atoms {a} and {b}");
                }
                let dr = [
                    (ra[0] - rb[0]) / rab,
                    (ra[1] - rb[1]) / rab,
                    (ra[2] - rb[2]) / rab,
                ];

                let k = k_ab[(a, b)];
                let r_param = r_param_ab[(a, b)];
                let beta = beta_ab[(a, b)];
                let rab_pow = rab.powf(beta - 1.0);

                for &mu in &aos_by_atom[a] {
                    for &nu in &aos_by_atom[b] {
                        let pmunu = gradient_density[(mu, nu)];
                        let wmunu = gradient_w[(mu, nu)];
                        let hsum = h_diag[mu] + h_diag[nu];
                        let coeff_h = k * hsum;
                        let embedding_potential = embedding.as_ref().map_or(0.0, |env| env.potential[a] + env.potential[b]);
                        let coeff1 = (coeff_h - embedding_potential) * pmunu - 2.0 * wmunu;
                        let s_munu = overlap[(mu, nu)];
                        let coeff2 = r_param * beta * coeff_h * rab_pow * pmunu * s_munu;

                        // dA is the derivative with respect to mu's centre and
                        // dB with respect to nu's. The Slater gradient stores
                        // only the latter; the former is its exact negative,
                        // because the integral depends on the two centres only
                        // through their displacement.
                        let (dA, dB) = match &slater_overlap_gradient {
                            Some(derivative) => {
                                let d = derivative[mu][nu];
                                ([-d[0], -d[1], -d[2]], d)
                            }
                            None => {
                                // Gaussian path only. `ao_data_flat` and
                                // `scaled_exps` follow the Gaussian AO layout,
                                // which is *shorter* than the Slater one
                                // whenever a shell has no STO-3G counterpart
                                // (sulfur and chlorine `3d`). Indexing them
                                // with a Slater AO index is out of bounds at
                                // best and silently wrong at worst, so they
                                // are only reachable from inside this arm.
                                let ao_mu = &self.ao_data_flat[mu];
                                let ao_nu = &self.ao_data_flat[nu];
                                let (scaled_exps, scaled_coeffs) = gaussian_basis
                                    .as_ref()
                                    .expect("Gaussian engine always supplies a basis");
                                let (_sval, dA, dB) = overlap_ao_pair_value_and_grad(
                                    &ao_mu.lquant,
                                    &ao_nu.lquant,
                                    &scaled_exps[mu],
                                    &scaled_exps[nu],
                                    &scaled_coeffs[mu],
                                    &scaled_coeffs[nu],
                                    &ao_mu.center,
                                    &ao_nu.center,
                                );
                                (dA, dB)
                            }
                        };

                        for kcoord in 0..3 {
                            grad[3 * a + kcoord] += coeff1 * dA[kcoord] - coeff2 * dr[kcoord];
                            grad[3 * b + kcoord] += coeff1 * dB[kcoord] + coeff2 * dr[kcoord];
                        }
                    }
                }

                // TASI1 resolves this sum by shell; the shell-resolved routine
                // adds its own contribution below, so skip the atom-resolved
                // term entirely rather than double-counting.
                if params.repulsion_kind == TasiRepulsionKind::ShellResolved {
                    continue;
                }
                let pa = atom_params[a];
                let pb = atom_params[b];
                let za = self.atom[a].nproton as f64;
                let zb = self.atom[b].nproton as f64;
                let phi_sum = pa.phi + pb.phi;
                let delta_sum = pa.delta + pb.delta;
                let r_phi = rab.powf(phi_sum);
                let exp_term = (-delta_sum * r_phi).exp();
                let pref =
                    -(za * zb / (rab * rab)) * exp_term * (1.0 + delta_sum * phi_sum * r_phi);
                for kcoord in 0..3 {
                    let term = pref * dr[kcoord];
                    grad[3 * a + kcoord] += term;
                    grad[3 * b + kcoord] -= term;
                }
            }
        }

        if params.repulsion_kind == TasiRepulsionKind::ShellResolved {
            let shell_gradient =
                shell_repulsion::shell_resolved_repulsion_gradient(self, params)?;
            for (g, dg) in grad.iter_mut().zip(&shell_gradient) {
                *g += *dg;
            }
        }

        for (g, dg) in grad.iter_mut().zip(&response.gradient) {
            *g += *dg;
        }
        let point_charge_gradient = embedding.as_ref().map(|env| {
            let (qm, mm) = env.position_gradients(self, &ao_to_atom, &gradient_density, &overlap);
            for (g, dg) in grad.iter_mut().zip(qm) {
                *g += dg;
            }
            mm
        });

        Ok((
            TasiEhtResult {
                overlap,
                hamiltonian,
                mo_energies,
                mo_coeffs,
                density,
                e_elec,
                e_rep,
                embedding_core_energy,
                point_charge_gradient,
                e0,
                e_disp,
                e_tot,
                nelec,
                nocc,
            },
            grad,
        ))
    }

    /// Compatibility wrapper for explicitly closed-shell Tasi gradients.
    pub fn tasi_eht_energy_gradient_closed_shell(
        &mut self,
        params: &TasiEhtParams,
        tol: f64,
    ) -> Result<(TasiEhtResult, Vec<f64>)> {
        if self.multi != 1 {
            bail!(
                "closed-shell Tasi gradient requested for multi={}",
                self.multi
            );
        }
        let nelec = self.electron_count()?;
        closed_shell_occupation(nelec)?;
        self.tasi_eht_energy_gradient(params, tol)
    }
}
