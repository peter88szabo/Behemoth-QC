//! Conventional molecular integration grids and pruning controls.
use crate::correlation::dft::{GridLevel, GridPruning, MolecularGridOptions};
use crate::input_file::BehemothInput;
use anyhow::{bail, ensure, Result};

pub(super) fn grid_from_input(input: &BehemothInput) -> Result<MolecularGridOptions> {
    let Some(section) = input.section("grid") else {
        return Ok(MolecularGridOptions::default());
    };
    let mut grid = if let Some(level) = section.entries.get("level") {
        let level = match level.trim().to_ascii_lowercase().as_str() {
            "1" | "coarse" => GridLevel::Coarse,
            "2" | "economy" => GridLevel::Economy,
            "3" | "standard" => GridLevel::Standard,
            "4" | "fine" => GridLevel::Fine,
            _ => bail!("unknown DFT grid level `{level}`; use coarse/economy/standard/fine"),
        };
        MolecularGridOptions::from_level(level)
    } else {
        MolecularGridOptions::default()
    };
    if let Some(value) = section.entries.get("radial_points") {
        grid.radial_points = value.parse()?;
    }
    if let Some(value) = section.entries.get("angular_points") {
        grid.angular_points = value.parse()?;
    }
    if let Some(value) = section.entries.get("weight_cutoff") {
        grid.weight_cutoff = value.parse()?;
    }
    let pruning = section
        .entries
        .get("pruning")
        .map(|value| value.trim().to_ascii_lowercase())
        .unwrap_or_else(|| "amg".to_string());
    grid.pruning = match pruning.as_str() {
        "none" | "unpruned" => GridPruning::None,
        "tight_adaptive" | "core_pruned" | "multizone" | "multizone_light" | "multizone_loose" => {
            for key in [
                "pruning_tolerance",
                "minimum_angular_points",
                "inner_threshold",
                "outer_threshold",
            ] {
                ensure!(
                    !section.entries.contains_key(key),
                    "`{key}` does not apply to `pruning = {pruning}`; it uses a fixed shell schedule"
                );
            }
            match pruning.as_str() {
                "core_pruned" => GridPruning::CorePruned,
                "multizone" => GridPruning::Multizone,
                "multizone_light" => GridPruning::MultizoneLight,
                "multizone_loose" => GridPruning::MultizoneLoose,
                _ => GridPruning::TightAdaptive,
            }
        }
        "adaptive" => GridPruning::Adaptive {
            tolerance: section
                .entries
                .get("pruning_tolerance")
                .map(|value| value.parse())
                .transpose()?
                .unwrap_or(1.0e-6),
            minimum_angular_points: section
                .entries
                .get("minimum_angular_points")
                .map(|value| value.parse())
                .transpose()?
                .unwrap_or(50),
        },
        "amg" | "molpro" | "adaptive_molpro" => {
            for key in ["inner_threshold", "outer_threshold"] {
                ensure!(
                    !section.entries.contains_key(key),
                    "`{key}` does not apply to `pruning = {pruning}`; it selects orders from a model integrand, not a radius window"
                );
            }
            // `pruning_tolerance` is Molpro's T_grid here; the per-shell
            // angular threshold is one tenth of it, as in Molpro. The default
            // is tighter than Molpro's 1e-6 for the reasons given at
            // `GridPruning::amg_default`.
            GridPruning::Amg {
                threshold: section
                    .entries
                    .get("pruning_tolerance")
                    .map(|value| value.parse())
                    .transpose()?
                    .unwrap_or(1.0e-10),
                minimum_angular_points: section
                    .entries
                    .get("minimum_angular_points")
                    .map(|value| value.parse())
                    .transpose()?
                    .unwrap_or(26),
                valence_floor: match section.entries.get("amg_valence_floor") {
                    None => None,
                    Some(value) if matches!(value.trim().to_ascii_lowercase().as_str(), "none" | "off" | "false") => None,
                    Some(value) => Some(value.parse::<f64>().map_err(|_| {
                        anyhow::anyhow!("`amg_valence_floor` must be a radius factor in Bragg-Slater units or `none`, not `{value}`")
                    })?),
                },
                valence_floor_hydrogen: match section.entries.get("amg_valence_floor_h") {
                    None => None,
                    Some(value) if matches!(value.trim().to_ascii_lowercase().as_str(), "none" | "off" | "false") => None,
                    Some(value) => Some(value.parse::<f64>().map_err(|_| {
                        anyhow::anyhow!("`amg_valence_floor_h` must be a radius factor in Bragg-Slater units or `none`, not `{value}`")
                    })?),
                },
                freeze: section
                    .entries
                    .get("amg_freeze")
                    .map(|value| parse_bool_keyword("amg_freeze", value))
                    .transpose()?
                    .unwrap_or(true),
            }
        }
        "static" | "static_threshold" => GridPruning::StaticThreshold {
            inner_threshold: section
                .entries
                .get("inner_threshold")
                .map(|value| value.parse())
                .transpose()?
                .unwrap_or(0.3),
            outer_threshold: section
                .entries
                .get("outer_threshold")
                .map(|value| value.parse())
                .transpose()?
                .unwrap_or(4.0),
            minimum_angular_points: section
                .entries
                .get("minimum_angular_points")
                .map(|value| value.parse())
                .transpose()?
                .unwrap_or(86),
        },
        _ => bail!("unknown grid pruning mode `{pruning}`"),
    };
    if !matches!(grid.pruning, GridPruning::Amg { .. }) {
        for key in ["amg_valence_floor", "amg_valence_floor_h", "amg_freeze"] {
            ensure!(
                !section.entries.contains_key(key),
                "`{key}` applies only to `pruning = amg`, not to `pruning = {pruning}`"
            );
        }
    }
    const KNOWN: &[&str] = &[
        "level",
        "radial_points",
        "angular_points",
        "weight_cutoff",
        "pruning",
        "pruning_tolerance",
        "minimum_angular_points",
        "inner_threshold",
        "outer_threshold",
        "amg_valence_floor",
        "amg_valence_floor_h",
        "amg_freeze",
    ];
    for key in section.entries.keys() {
        if !KNOWN.contains(&key.as_str()) {
            bail!("unknown `@grid` keyword `{key}`");
        }
    }
    grid.validate()?;
    Ok(grid)
}

fn parse_bool_keyword(key: &str, value: &str) -> Result<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "true" | "yes" | "on" | "1" => Ok(true),
        "false" | "no" | "off" | "0" => Ok(false),
        other => bail!("`{key}` must be true or false, not `{other}`"),
    }
}
