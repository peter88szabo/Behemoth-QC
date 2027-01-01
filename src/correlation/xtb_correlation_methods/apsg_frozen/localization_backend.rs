use anyhow::Result;
use ndarray::Array2;

use crate::properties::boys_approx::boys_approx_localize;
use crate::properties::localization::pipek_mezey_localize;

use super::types::{FrozenApsgInput, FrozenApsgLocalization, FrozenApsgLocalizationResult};

pub(crate) fn localize_occupied_block(
    input: &FrozenApsgInput<'_>,
    c_occ_can: &Array2<f64>,
    natoms: usize,
    localization: FrozenApsgLocalization,
) -> Result<FrozenApsgLocalizationResult> {
    match localization {
        FrozenApsgLocalization::PipekMezey(pm) => {
            let loc = pipek_mezey_localize(input.overlap, c_occ_can, input.ao_to_atom, natoms, pm)?;
            Ok(FrozenApsgLocalizationResult {
                method_name: "Pipek-Mezey".to_string(),
                coefficients: loc.coefficients,
                rotation: loc.rotation,
                objective_initial: loc.objective_initial,
                objective_final: loc.objective_final,
                sweeps: loc.sweeps,
                converged: loc.converged,
            })
        }
        FrozenApsgLocalization::BoysApprox(boys) => {
            let coords = input.atom_coords_bohr.ok_or_else(|| {
                anyhow::anyhow!("BoysApprox localization requires atom coordinates in bohr")
            })?;
            let loc =
                boys_approx_localize(input.overlap, c_occ_can, input.ao_to_atom, coords, boys)?;
            Ok(FrozenApsgLocalizationResult {
                method_name: "BoysApprox".to_string(),
                coefficients: loc.coefficients,
                rotation: loc.rotation,
                objective_initial: loc.objective_initial,
                objective_final: loc.objective_final,
                sweeps: loc.sweeps,
                converged: loc.converged,
            })
        }
    }
}
