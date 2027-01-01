//! Population analysis for explicit-electron AO densities.
//! Element identity and the ionic charge paired with the density are
//! distinct for pseudopotentials. Keep that distinction through dipoles.

use anyhow::{bail, Result};
use ndarray::Array2;

use super::dipolemoment::{
    dipole_exact, dipole_xtb_approx, DipoleInputApprox, DipoleInputExact, DipoleMoment, AU_TO_DEBYE,
};
use super::dispersion::ts_from_density_array2;

use super::population_orbitals::{PopulationOrbitals, PopulationSource, ReferencePopulationInput};
use crate::numeric::linalg::{trace_array2, trace_matmul_array2, Backend, LinAlg};
use crate::reference::OrbitalReference;

#[derive(Debug, Clone)]
pub struct PopulationAnalysisInput {
    pub overlap: Array2<f64>,
    pub p_alpha: Array2<f64>,
    pub p_beta: Array2<f64>,
    pub ao_to_atom: Vec<usize>,
    pub atom_labels: Vec<String>,
    /// Elemental nuclear charges in units of e (zero for a ghost).
    pub atom_z: Vec<f64>,
    /// Positive charge seen by the explicit electrons, Z minus the
    /// number of removed core electrons per atom. None means full Z.
    pub atom_core_z: Option<Vec<f64>>,
    pub mo_energies: Option<Vec<f64>>,
    pub atom_coords_bohr: Vec<[f64; 3]>,
    pub dipole_x: Option<Array2<f64>>,
    pub dipole_y: Option<Array2<f64>>,
    pub dipole_z: Option<Array2<f64>>,
}

impl PopulationAnalysisInput {
    /// Retain the validated spin spectra and occupations with the AO data.
    /// A single common spectrum exists only for appropriate restricted inputs.
    pub fn from_orbital_reference(
        reference: &OrbitalReference<'_>,
    ) -> Result<ReferencePopulationInput> {
        reference.validate(1.0e-5)?;
        let density = Self {
            overlap: reference.overlap.clone(),
            p_alpha: reference.alpha.density.as_ref().clone(),
            p_beta: reference.beta.density.as_ref().clone(),
            ao_to_atom: reference.metadata.ao_to_atom.clone(),
            atom_labels: reference.metadata.atom_labels.clone(),
            atom_z: reference.metadata.atom_z.clone(),
            atom_core_z: reference.metadata.atom_core_z.clone(),
            mo_energies: reference
                .canonical_orbital_energies()
                .map(|energies| energies.to_vec()),
            atom_coords_bohr: reference.metadata.atom_coords_bohr.clone(),
            dipole_x: None,
            dipole_y: None,
            dipole_z: None,
        };
        Ok(ReferencePopulationInput::new(density, reference))
    }

    pub fn with_dipole_matrices(mut self, matrices: [Array2<f64>; 3]) -> Self {
        let [dipole_x, dipole_y, dipole_z] = matrices;
        self.dipole_x = Some(dipole_x);
        self.dipole_y = Some(dipole_y);
        self.dipole_z = Some(dipole_z);
        self
    }
}

#[derive(Debug, Clone)]
pub struct PopulationAnalysisResult {
    pub mulliken_pop: Vec<f64>,
    pub mulliken_charge: Vec<f64>,
    pub mulliken_spin: Vec<f64>,
    pub lowdin_pop: Vec<f64>,
    pub lowdin_charge: Vec<f64>,
    pub lowdin_spin: Vec<f64>,
    pub mayer_bond_order: Vec<Vec<f64>>, // [nat][nat]
    pub s2: Option<f64>,
    pub spin_contamination: Option<f64>,
    pub sz: Option<f64>,
    pub n_alpha: Option<f64>,
    pub n_beta: Option<f64>,
    pub natural_occupations: Vec<f64>,
    pub natural_orbital_pops: Vec<Vec<f64>>, // [norb][nat]
    pub homo_lumo_gap: Option<f64>,
    /// Per-spin energies and occupations in the original reference order.
    pub orbitals: Option<PopulationOrbitals>,
    /// Common spatial spectrum if present. Empty for independent spin orbitals.
    pub canonical_mo_energies: Vec<f64>,
    pub canonical_mo_occ: Vec<f64>,
    pub canonical_homo_index: Option<usize>,
    pub dipole_exact: Option<DipoleMoment>,
    pub dipole_xtb: Option<DipoleMoment>,
    pub h_a: Vec<f64>,
    pub alpha_a: Vec<f64>,
    pub c6_a: Vec<f64>,
    pub alpha_total: f64,
}

impl PopulationAnalysisResult {
    pub fn print(&self, labels: &[String], z: &[f64]) {
        println!();
        println!("========================");
        println!("Population Analysis");
        println!("========================");

        println!();
        println!("--- Mulliken populations ---");
        println!(
            "{:>5} {:>4} {:>10} {:>10} {:>10} {:>10}",
            "Index", "Atom", "N", "Charge", "Spin", "h_A"
        );
        for i in 0..labels.len() {
            println!(
                "{:>5} {:>4} {:>10.6} {:>10.6} {:>10.6} {:>10.6}",
                i + 1,
                labels[i],
                self.mulliken_pop[i],
                self.mulliken_charge[i],
                self.mulliken_spin[i],
                self.h_a[i]
            );
        }

        println!();
        println!("--- Lowdin populations ---");
        println!(
            "{:>5} {:>4} {:>10} {:>10} {:>10} {:>10}",
            "Index", "Atom", "N", "Charge", "Spin", "h_A"
        );
        for i in 0..labels.len() {
            println!(
                "{:>5} {:>4} {:>10.6} {:>10.6} {:>10.6} {:>10.6}",
                i + 1,
                labels[i],
                self.lowdin_pop[i],
                self.lowdin_charge[i],
                self.lowdin_spin[i],
                self.h_a[i]
            );
        }

        println!();
        println!("--- Mayer bond orders (threshold 0.05) ---");
        let mut any = false;
        for i in 0..labels.len() {
            for j in (i + 1)..labels.len() {
                let v = self.mayer_bond_order[i][j];
                if v.abs() >= 0.05 {
                    any = true;
                    println!(
                        "{}({})-{}({}): {:>10.6}",
                        labels[i],
                        i + 1,
                        labels[j],
                        j + 1,
                        v
                    );
                }
            }
        }
        if !any {
            println!("(no bond orders above threshold)");
        }

        if let (Some(s2), Some(contam), Some(sz), Some(na), Some(nb)) = (
            self.s2,
            self.spin_contamination,
            self.sz,
            self.n_alpha,
            self.n_beta,
        ) {
            println!();
            println!("--- Spin diagnostics (UHF) ---");
            println!("N_alpha : {:>12.6}", na);
            println!("N_beta  : {:>12.6}", nb);
            println!("S_z     : {:>12.6}", sz);
            println!("<S^2>   : {:>12.6}", s2);
            println!("Spin Contamination (Delta S^2): {:>12.6}", contam);
        }

        if let Some(gap) = self.homo_lumo_gap {
            println!();
            println!("HOMO-LUMO gap (Eh): {:>12.6}", gap);
        }

        if let Some(orbitals) = &self.orbitals {
            println!();
            print!("{orbitals}");
        } else if !self.canonical_mo_energies.is_empty() {
            println!();
            println!("--- Supplied orbital energies (Eh), occupations unavailable ---");
            for (i, e) in self.canonical_mo_energies.iter().enumerate() {
                println!("{:>4} {:>12.6}", i + 1, e);
            }
        }

        println!();
        println!("--- Natural orbital occupations ---");
        for (i, occ) in self.natural_occupations.iter().enumerate() {
            println!("{:>4} {:>12.6}", i + 1, occ);
        }

        println!();
        println!("--- Natural orbital populations (per atom) ---");
        println!("(print all atoms; each row sums to occupation)");
        for (i, occ) in self.natural_occupations.iter().enumerate() {
            print!("NO {:>3} occ {:>9.6} |", i + 1, occ);
            for a in 0..labels.len() {
                print!(" {:>2}:{:>8.4}", labels[a], self.natural_orbital_pops[i][a]);
            }
            println!();
        }

        println!();
        println!("--- Dipole moments ---");
        match &self.dipole_exact {
            Some(d) => print_dipole("Exact (AO)", d),
            None => println!("Exact (AO): n/a"),
        }
        match &self.dipole_xtb {
            Some(d) => {
                println!("Note: xTB dipole uses Mulliken charge approximation (not exact).");
                print_dipole("xTB approx", d)
            }
            None => println!("xTB approx: n/a"),
        }

        println!();
        println!(
            "--- van der Waals C6 + atomic polarizabilities (TS, charge-population analysis) ---"
        );
        println!(
            "h_A = atom-projected trace of the density matrix (Eq. 4); see h_A in the tables above"
        );
        println!("alpha_A = h_A/Z_A * alpha_A^free, C6_AA = (h_A/Z_A)^2 * C6_AA^free   (Eq. 5)");
        println!(
            "Ref: Martin Stöhr et al., J. Chem. Phys. 144, 151101 (2016), doi:10.1063/1.4947214"
        );
        println!(
            "{:>5} {:>4} {:>12} {:>12}",
            "Index", "Atom", "alpha_A", "C6_AA"
        );
        for i in 0..labels.len() {
            println!(
                "{:>5} {:>4} {:>12.6} {:>12.6}",
                i + 1,
                labels[i],
                self.alpha_a[i],
                self.c6_a[i]
            );
        }
        let bohr_to_ang = 0.529_177_210_9_f64;
        let alpha_ang3 = self.alpha_total * bohr_to_ang * bohr_to_ang * bohr_to_ang;
        // Deliberately not called the molecular polarizability: this is the
        // sum of effective *atomic* polarizabilities for a dispersion model,
        // which omits the mutual depolarization a self-consistently screened
        // treatment supplies and so sits well above the measured molecular
        // value. --finite-field-polarizability computes that one.
        println!(
            "Sum of atomic polarizabilities (dispersion input, not the molecular alpha): {:>12.6} a0^3  {:>12.6} Ang^3",
            self.alpha_total, alpha_ang3
        );
    }
}

/// Partition P = P_alpha + P_beta in a nonorthogonal AO basis.
///
/// In atomic units Mulliken sums the on-site diagonal of P S and
/// Löwdin that of S^(1/2) P S^(1/2). Each partition sums to Tr(P S),
/// which counts only the electrons present in the density. A site's
/// net charge in units of e is Z_ion - N_site. Subtracting populations
/// from the bare nuclear charge would count every replaced electron as
/// a positive charge. Spin populations use P_alpha - P_beta and need
/// no ionic term. Both dipole reductions use the same ionic convention.
/// Occupations come directly from the reference when available. A density
/// trace gives a count, which cannot identify the occupied MO indices.
pub fn population_analysis(source: &impl PopulationSource) -> Result<PopulationAnalysisResult> {
    let input = source.density_input();
    let nat = input.atom_labels.len();
    if input.atom_z.len() != nat {
        bail!("atom_z length mismatch");
    }
    let ionic = input.atom_core_z.as_deref().unwrap_or(&input.atom_z);
    if ionic.len() != nat {
        bail!("atom_core_z length mismatch");
    }
    for (a, (&z, &q)) in input.atom_z.iter().zip(ionic).enumerate() {
        if !z.is_finite() || !q.is_finite() || q < 0.0 || q > z {
            bail!("invalid ionic charge {q} for atom {} with Z = {z}", a + 1);
        }
    }

    let (nbf, nbf2) = input.overlap.dim();
    if nbf == 0 || input.ao_to_atom.len() != nbf || input.ao_to_atom.iter().any(|&a| a >= nat) {
        bail!("ao_to_atom must identify one valid atom for every AO");
    }
    if nbf != nbf2 {
        bail!("overlap must be square");
    }
    if input.p_alpha.dim() != (nbf, nbf) || input.p_beta.dim() != (nbf, nbf) {
        bail!("density matrix size mismatch");
    }

    let la = LinAlg::new(Backend::Auto)?;
    let s = &input.overlap;
    let p_alpha = &input.p_alpha;
    let p_beta = &input.p_beta;
    crate::reference::check_symmetric(p_alpha, "alpha density")?;
    crate::reference::check_symmetric(p_beta, "beta density")?;
    let p_total = p_alpha + p_beta;

    let ps = la.matmul(&p_total, s);
    let ps_a = la.matmul(p_alpha, s);
    let ps_b = la.matmul(p_beta, s);

    let mut mull_pop = vec![0.0f64; nat];
    let mut mull_pop_a = vec![0.0f64; nat];
    let mut mull_pop_b = vec![0.0f64; nat];
    for mu in 0..nbf {
        let at = input.ao_to_atom[mu];
        mull_pop[at] += ps[(mu, mu)];
        mull_pop_a[at] += ps_a[(mu, mu)];
        mull_pop_b[at] += ps_b[(mu, mu)];
    }
    let mut mull_charge = vec![0.0f64; nat];
    let mut mull_spin = vec![0.0f64; nat];
    for a in 0..nat {
        mull_charge[a] = ionic[a] - mull_pop[a];
        mull_spin[a] = mull_pop_a[a] - mull_pop_b[a];
    }

    let (s_half, s_inv_half) = lowdin_s_half_and_inv(s)?;
    let ptilde = la.matmul(&la.matmul(&s_half, &p_total), &s_half);
    let ptilde_a = la.matmul(&la.matmul(&s_half, p_alpha), &s_half);
    let ptilde_b = la.matmul(&la.matmul(&s_half, p_beta), &s_half);

    let mut low_pop = vec![0.0f64; nat];
    let mut low_pop_a = vec![0.0f64; nat];
    let mut low_pop_b = vec![0.0f64; nat];
    for mu in 0..nbf {
        let at = input.ao_to_atom[mu];
        low_pop[at] += ptilde[(mu, mu)];
        low_pop_a[at] += ptilde_a[(mu, mu)];
        low_pop_b[at] += ptilde_b[(mu, mu)];
    }
    let mut low_charge = vec![0.0f64; nat];
    let mut low_spin = vec![0.0f64; nat];
    for a in 0..nat {
        low_charge[a] = ionic[a] - low_pop[a];
        low_spin[a] = low_pop_a[a] - low_pop_b[a];
    }

    let mut mayer = vec![vec![0.0f64; nat]; nat];
    for mu in 0..nbf {
        let a = input.ao_to_atom[mu];
        for nu in 0..nbf {
            let b = input.ao_to_atom[nu];
            mayer[a][b] += ps[(mu, nu)] * ps[(nu, mu)];
        }
    }

    let (s2, contam, sz, na, nb) = spin_diagnostics(p_alpha, p_beta, s)?;
    let orbitals = source.orbital_data().cloned();
    let (canonical_occ, canonical_homo) = orbitals
        .as_ref()
        .map(PopulationOrbitals::spatial)
        .unwrap_or_default();

    let (no_occ, no_pops) =
        natural_orbitals(&p_total, s, &ptilde, &s_inv_half, &input.ao_to_atom, nat)?;

    // The existing dispersion model uses element-specific free-atom
    // parameters and its own normalization, separate from net charge.
    let ts = ts_from_density_array2(
        &p_total,
        &input.ao_to_atom,
        &input.atom_z,
        &input.atom_labels,
    )?;

    let dipole_exact = match (&input.dipole_x, &input.dipole_y, &input.dipole_z) {
        (Some(dx), Some(dy), Some(dz)) => {
            let dip_in = DipoleInputExact {
                dipole_x: dx.clone(),
                dipole_y: dy.clone(),
                dipole_z: dz.clone(),
                p_alpha: input.p_alpha.clone(),
                p_beta: input.p_beta.clone(),
                atom_z: ionic.to_vec(),
                atom_coords_bohr: input.atom_coords_bohr.clone(),
            };
            dipole_exact(&dip_in).ok()
        }
        _ => None,
    };
    let dipole_xtb = if input.atom_coords_bohr.len() == nat {
        let dip_in = DipoleInputApprox {
            overlap: input.overlap.clone(),
            p_alpha: input.p_alpha.clone(),
            p_beta: input.p_beta.clone(),
            ao_to_atom: input.ao_to_atom.clone(),
            atom_z: ionic.to_vec(),
            atom_coords_bohr: input.atom_coords_bohr.clone(),
        };
        dipole_xtb_approx(&dip_in).ok()
    } else {
        None
    };

    Ok(PopulationAnalysisResult {
        mulliken_pop: mull_pop,
        mulliken_charge: mull_charge,
        mulliken_spin: mull_spin,
        lowdin_pop: low_pop,
        lowdin_charge: low_charge,
        lowdin_spin: low_spin,
        mayer_bond_order: mayer,
        s2,
        spin_contamination: contam,
        sz,
        n_alpha: na,
        n_beta: nb,
        natural_occupations: no_occ,
        natural_orbital_pops: no_pops,
        homo_lumo_gap: None,
        orbitals,
        canonical_mo_energies: input.mo_energies.clone().unwrap_or_default(),
        canonical_mo_occ: canonical_occ,
        canonical_homo_index: canonical_homo,
        dipole_exact,
        dipole_xtb,
        h_a: ts.h_a,
        alpha_a: ts.alpha_a,
        c6_a: ts.c6_a,
        alpha_total: ts.alpha_total,
    })
}

fn print_dipole(label: &str, d: &DipoleMoment) {
    println!(
        "{}: mu = [{:>10.6}, {:>10.6}, {:>10.6}] |mu| = {:>10.6} a.u.  [{:>10.6}, {:>10.6}, {:>10.6}] |mu| = {:>10.6} D",
        label,
        d.mu_total[0],
        d.mu_total[1],
        d.mu_total[2],
        d.mu_total_norm,
        d.mu_total_debye[0],
        d.mu_total_debye[1],
        d.mu_total_debye[2],
        d.mu_total_norm_debye
    );
    println!(
        "{:>12} = [{:>10.6}, {:>10.6}, {:>10.6}] a.u.",
        "Spin dipole", d.mu_spin[0], d.mu_spin[1], d.mu_spin[2]
    );
    println!(
        "{:>12} = [{:>10.6}, {:>10.6}, {:>10.6}] a.u.",
        "Electronic", d.mu_el[0], d.mu_el[1], d.mu_el[2]
    );
    println!(
        "{:>12} = [{:>10.6}, {:>10.6}, {:>10.6}] a.u.",
        "Nuclear", d.mu_nuc[0], d.mu_nuc[1], d.mu_nuc[2]
    );
    let mu_el_debye = [
        d.mu_el[0] * AU_TO_DEBYE,
        d.mu_el[1] * AU_TO_DEBYE,
        d.mu_el[2] * AU_TO_DEBYE,
    ];
    println!(
        "{:>12} = [{:>10.6}, {:>10.6}, {:>10.6}] D",
        "Electronic", mu_el_debye[0], mu_el_debye[1], mu_el_debye[2]
    );
}

fn spin_diagnostics(
    p_alpha: &Array2<f64>,
    p_beta: &Array2<f64>,
    s: &Array2<f64>,
) -> Result<(
    Option<f64>,
    Option<f64>,
    Option<f64>,
    Option<f64>,
    Option<f64>,
)> {
    let la = LinAlg::new(Backend::Auto)?;
    let pa_s = la.matmul(p_alpha, s);
    let pb_s = la.matmul(p_beta, s);

    let n_alpha = trace_array2(&pa_s)?;
    let n_beta = trace_array2(&pb_s)?;

    let sz = 0.5 * (n_alpha - n_beta);
    let t = trace_matmul_array2(&pa_s, &pb_s)?;
    let s2 = sz * (sz + 1.0) + n_beta - t;
    let s_target = sz.abs();
    let mut contam = s2 - s_target * (s_target + 1.0);
    if contam.abs() < 1e-10 {
        contam = 0.0;
    }

    Ok((
        Some(s2),
        Some(contam),
        Some(sz),
        Some(n_alpha),
        Some(n_beta),
    ))
}

/// Reduce each metric-normalized column by its Mulliken contribution.
/// The atomic sum is nᵢ Cᵢᵀ S Cᵢ = nᵢ in electrons. Reuse the orthogonal
/// density already computed for the Löwdin populations so the standalone
/// natural orbitals and the table use identical metric conventions.
fn natural_orbitals(
    p: &Array2<f64>,
    s: &Array2<f64>,
    orthogonal_density: &Array2<f64>,
    s_inv_half: &Array2<f64>,
    ao_to_atom: &[usize],
    nat: usize,
) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
    let la = LinAlg::new(Backend::Auto)?;
    let natural =
        crate::reference::diagonalize_natural_density(p, s, orthogonal_density, s_inv_half, &la)?;
    let mut populations = vec![vec![0.0; nat]; natural.occupations.len()];
    let sc = la.matmul(s, &natural.coefficients);
    for (i, &occ) in natural.occupations.iter().enumerate() {
        for (mu, &atom) in ao_to_atom.iter().enumerate() {
            populations[i][atom] += occ * natural.coefficients[(mu, i)] * sc[(mu, i)];
        }
    }
    Ok((natural.occupations.to_vec(), populations))
}

/// Symmetric Löwdin factors of the actual AO overlap. A full-rank
/// population table needs the same resolved subspace as orbital export.
fn lowdin_s_half_and_inv(s: &Array2<f64>) -> Result<(Array2<f64>, Array2<f64>)> {
    crate::reference::symmetric_overlap_powers(s, &LinAlg::new(Backend::Auto)?)
}

#[cfg(test)]
#[path = "populations_tests.rs"]
mod tests;
