use std::collections::HashMap;

use anyhow::{bail, ensure, Result};
use ndarray::Array2;
use serde::Deserialize;

use crate::hamiltonian::xtb_hamiltonian::{XtbEnergy, XtbWavefunction};
use crate::utils::atomic_numbers::AtomicNumbers;

use super::correction::{rpa_xtb_correction, tda_xtb_spectrum};
use super::types::{
    RpaAtomicHardnessSource, RpaKernelModel, RpaXtbInput, RpaXtbOptions, RpaXtbResult, TdaXtbResult,
};

/// Apply RPA-xTB directly to an xTB energy result with retained wavefunction.
///
/// The current wrapper uses the common spatial alpha orbital set and the total
/// alpha plus beta occupation vector. This supports RHF and ROHF-like xTB
/// references, where closed pairs can be identified cleanly from total
/// occupations. True UHF needs a separate spin-resolved RPA formulation and is
/// rejected instead of silently mixing incompatible alpha and beta orbitals.
///
/// The wrapper rebuilds the separate sTDA-xTB Coulomb-like and exchange-like
/// atom kernels from xTB atomic hardnesses and bohr distances. The atomic
/// hardnesses are recovered from the diagonal of the atom-level xTB gamma
/// matrix.
pub fn rpa_xtb_correction_from_xtb(
    energy: &XtbEnergy,
    options: RpaXtbOptions,
) -> Result<RpaXtbResult> {
    let options = options.resolve_kernel_defaults();
    let wfn = energy
        .wavefunction
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("xTB wavefunction data not available"))?;
    if !common_spatial_orbitals(wfn) {
        bail!(
            "RPA-xTB wrapper currently supports RHF and ROHF common spatial orbitals only; true UHF spin-resolved RPA is not implemented"
        );
    }

    let occupations = wfn
        .occ_alpha
        .iter()
        .zip(wfn.occ_beta.iter())
        .map(|(a, b)| a + b)
        .collect::<Vec<_>>();

    let (gamma_j, gamma_k) = build_response_kernels(wfn, &options)?;

    rpa_xtb_correction(
        RpaXtbInput {
            overlap: &wfn.overlap,
            coefficients: &wfn.c_alpha,
            occupations: &occupations,
            mo_energies: &wfn.mo_energies_alpha,
            ao_to_atom: &wfn.ao_to_atom,
            atom_labels: &wfn.atom_labels,
            gamma_j: &gamma_j,
            gamma_k: &gamma_k,
            atom_coords_bohr: Some(&wfn.atom_coords_bohr),
            atom_multipoles: wfn.atom_multipoles.as_deref(),
            ao_kinds: Some(&wfn.ao_kinds),
            reference_energy: energy.e_total,
        },
        options,
    )
}

pub fn tda_xtb_spectrum_from_xtb(
    energy: &XtbEnergy,
    options: RpaXtbOptions,
) -> Result<TdaXtbResult> {
    let options = options.resolve_kernel_defaults();
    let wfn = energy
        .wavefunction
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("xTB wavefunction data not available"))?;
    if !common_spatial_orbitals(wfn) {
        bail!(
            "TDA-xTB wrapper currently supports RHF and ROHF common spatial orbitals only; true UHF spin-resolved TDA is not implemented"
        );
    }

    let occupations = wfn
        .occ_alpha
        .iter()
        .zip(wfn.occ_beta.iter())
        .map(|(a, b)| a + b)
        .collect::<Vec<_>>();

    let (gamma_j, gamma_k) = build_response_kernels(wfn, &options)?;

    tda_xtb_spectrum(
        RpaXtbInput {
            overlap: &wfn.overlap,
            coefficients: &wfn.c_alpha,
            occupations: &occupations,
            mo_energies: &wfn.mo_energies_alpha,
            ao_to_atom: &wfn.ao_to_atom,
            atom_labels: &wfn.atom_labels,
            gamma_j: &gamma_j,
            gamma_k: &gamma_k,
            atom_coords_bohr: Some(&wfn.atom_coords_bohr),
            atom_multipoles: wfn.atom_multipoles.as_deref(),
            ao_kinds: Some(&wfn.ao_kinds),
            reference_energy: energy.e_total,
        },
        options,
    )
}

fn build_response_kernels(
    wfn: &XtbWavefunction,
    options: &RpaXtbOptions,
) -> Result<(Array2<f64>, Array2<f64>)> {
    match options.kernel_model {
        RpaKernelModel::LowdinJK => build_stda_kernels(
            wfn,
            options.exchange_fraction,
            options.response_kernel_scale,
            options.atomic_hardness_source,
        ),
        RpaKernelModel::MullikenGamma => {
            build_mulliken_gamma_kernel(wfn, options.response_kernel_scale)
        }
    }
}

fn build_mulliken_gamma_kernel(
    wfn: &XtbWavefunction,
    response_kernel_scale: f64,
) -> Result<(Array2<f64>, Array2<f64>)> {
    let nat = wfn.atom_coords_bohr.len();
    ensure!(
        wfn.gamma_atom.dim() == (nat, nat),
        "atom gamma matrix dimension {:?} does not match atom count {}",
        wfn.gamma_atom.dim(),
        nat
    );
    ensure!(
        response_kernel_scale >= 0.0,
        "RPA-xTB response kernel scale must be non-negative"
    );
    let gamma = wfn.gamma_atom.mapv(|v| response_kernel_scale * v);
    Ok((gamma.clone(), gamma))
}

fn build_stda_kernels(
    wfn: &XtbWavefunction,
    exchange_fraction: f64,
    response_kernel_scale: f64,
    atomic_hardness_source: RpaAtomicHardnessSource,
) -> Result<(Array2<f64>, Array2<f64>)> {
    let nat = wfn.atom_coords_bohr.len();
    ensure!(
        wfn.gamma_atom.dim() == (nat, nat),
        "atom gamma matrix dimension {:?} does not match atom count {}",
        wfn.gamma_atom.dim(),
        nat
    );
    ensure!(
        exchange_fraction > 0.0,
        "RPA-xTB exchange fraction must be positive for sTDA kernel construction"
    );
    ensure!(
        response_kernel_scale >= 0.0,
        "RPA-xTB response kernel scale must be non-negative"
    );

    let eta = atomic_hardnesses(wfn, atomic_hardness_source)?;

    let mut gamma_j = Array2::<f64>::zeros((nat, nat));
    let mut gamma_k = Array2::<f64>::zeros((nat, nat));
    for a in 0..nat {
        for b in 0..nat {
            let eta_ab = 0.5 * (eta[a] + eta[b]);
            let r = atom_distance_bohr(wfn.atom_coords_bohr[a], wfn.atom_coords_bohr[b]);
            gamma_j[(a, b)] =
                response_kernel_scale * damped_kernel(r, exchange_fraction * eta_ab, 4.0);
            gamma_k[(a, b)] = response_kernel_scale * damped_kernel(r, eta_ab, 2.0);
        }
    }

    Ok((gamma_j, gamma_k))
}

#[derive(Debug, Deserialize)]
struct GlobalHardnessTable {
    hardness_by_z: HashMap<String, f64>,
}

fn atomic_hardnesses(wfn: &XtbWavefunction, source: RpaAtomicHardnessSource) -> Result<Vec<f64>> {
    match source {
        RpaAtomicHardnessSource::Specific => specific_atomic_hardnesses(wfn),
        RpaAtomicHardnessSource::Global => global_atomic_hardnesses(wfn),
    }
}

fn specific_atomic_hardnesses(wfn: &XtbWavefunction) -> Result<Vec<f64>> {
    let nat = wfn.atom_coords_bohr.len();
    (0..nat)
        .map(|a| {
            let value = wfn.gamma_atom[(a, a)];
            ensure!(
                value > 0.0,
                "non-positive atom-specific RPA hardness eta for atom {}: {}",
                a + 1,
                value
            );
            Ok(value)
        })
        .collect()
}

fn global_atomic_hardnesses(wfn: &XtbWavefunction) -> Result<Vec<f64>> {
    let table: GlobalHardnessTable = serde_json::from_str(include_str!(
        "../../../../parameters/rpa_stda_global_atomic_hardness.json"
    ))?;
    let atomic_numbers = AtomicNumbers::new();
    wfn.atom_labels
        .iter()
        .enumerate()
        .map(|(idx, label)| {
            let z = atomic_numbers.get_nproton(label);
            ensure!(z > 0, "unknown element `{}` for RPA global hardness", label);
            let key = z.to_string();
            let value = *table.hardness_by_z.get(&key).ok_or_else(|| {
                anyhow::anyhow!(
                    "RPA global hardness table has no value for atom {} `{}` (Z={})",
                    idx + 1,
                    label,
                    z
                )
            })?;
            ensure!(
                value > 0.0,
                "non-positive global RPA hardness eta for atom {} `{}` (Z={}): {}",
                idx + 1,
                label,
                z,
                value
            );
            Ok(value)
        })
        .collect()
}

fn damped_kernel(r_bohr: f64, eta: f64, exponent: f64) -> f64 {
    (r_bohr.powf(exponent) + eta.powf(-exponent)).powf(-1.0 / exponent)
}

fn atom_distance_bohr(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn common_spatial_orbitals(wfn: &XtbWavefunction) -> bool {
    if wfn.c_alpha.dim() != wfn.c_beta.dim() || wfn.occ_alpha.len() != wfn.occ_beta.len() {
        return false;
    }
    for i in 0..wfn.c_alpha.nrows() {
        for j in 0..wfn.c_alpha.ncols() {
            if (wfn.c_alpha[(i, j)] - wfn.c_beta[(i, j)]).abs() > 1.0e-10 {
                return false;
            }
        }
    }
    true
}
