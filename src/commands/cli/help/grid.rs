//! Topic help for the Gaussian AO DFT integration grid.
use std::fmt::Write;

use behemoth::correlation::dft::{GridLevel, MolecularGridOptions, SUPPORTED_LEBEDEV_RULES};

pub(super) fn render() -> String {
    let defaults = MolecularGridOptions::default();
    let mut text = String::from(
        r#"DFT integration grids
Usage: behemoth --help grid

Use BOTH settings together in the same @grid input section:
  1. level sets the nominal grid resolution.
  2. pruning selects how angular points are reduced within that resolution.
These are independent controls, not two alternative lists of grid choices.
They do not change the functional or a composite method's built-in basis.
There is no standalone --grid calculation flag.

1. GRID RESOLUTION: level (or explicit radial_points / angular_points)
--------------------------------------------------------------------
This defines the nominal, unpruned grid: radial nodes per atom and the
maximum angular points per radial shell. It does NOT select pruning.

Preset (level)           Radial/atom   Angular ceiling/shell   Unpruned/atom
"#,
    );
    for level in [GridLevel::Coarse, GridLevel::Economy, GridLevel::Standard, GridLevel::Fine] {
        writeln!(
            text, "  {:<23} {:>5} {:>23} {:>15}",
            level.name(), level.radial_points(), level.angular_points(),
            level.radial_points() * level.angular_points(),
        ).expect("writing to a String");
    }
    writeln!(
        text,
        "\nResolution default: standard, {} radial nodes, {} angular ceiling.",
        defaults.radial_points, defaults.angular_points,
    ).expect("writing to a String");
    text.push_str(
        r#"Each level also accepts its number: 1/2/3/4. Angular counts are points,
not algebraic degrees. The unpruned totals are per atom before filtering.

Resolution keywords:
  level                   coarse|economy|standard|fine or 1|2|3|4; default standard
  radial_points           Positive integer per atom; overrides the level
  angular_points          Supported Lebedev count; overrides the level's ceiling

Explicit radial_points and angular_points may replace or override the level.
Radial rule: Treutler-Ahlrichs M4 (currently H through Kr); angular: Lebedev;
atomic partition: Becke. These schemes are not selectable @grid keywords.

Supported angular_points / minimum_angular_points (Lebedev point counts)
"#,
    );
    for chunk in SUPPORTED_LEBEDEV_RULES.chunks(8) {
        text.push_str("  ");
        for (_, points) in chunk {
            write!(text, "{points:>6}").expect("writing to a String");
        }
        text.push('\n');
    }
    text.push_str(
        r#"
2. ANGULAR PRUNING: pruning
--------------------------
Choose this IN ADDITION TO any resolution above.
Pruning leaves the radial-node count unchanged and selects angular rules
at or below that resolution's ceiling. The code selects the pruned rules
directly; it need not construct the entire unpruned grid first.

fine does NOT mean unpruned:
  fine + none       = 99 radial nodes, all 590 angular points on every shell.
  fine + multizone  = 99 radial nodes, angular counts chosen by multizone,
                     never exceeding 590.
  coarse + multizone = 35 radial nodes, angular counts chosen by multizone,
                      never exceeding 110.

Pruning default: amg. The combined default is standard + amg.
Any listed pruning mode can be paired with coarse/economy/standard/fine.

Pruning strategies (point-count examples below use fine = 99/590)
  none (alias: unpruned)
    Full angular ceiling at every radial node: 99 x 590 = 58410 points/atom
    before filtering. Use as a same-resolution pruning reference.
  adaptive
    Tries successive Lebedev rules from minimum_angular_points to the ceiling.
    Selects a smaller rule when sphere-average Becke partition weights agree
    within pruning_tolerance. Default range: 50..590 points per shell on fine.
    This proxy does not estimate density, tau, XC energy or gradient error.
    Re-planned at every geometry: the energy is NOT continuous in the nuclear
    coordinates (jumps of ~1e-5 Eh for 1e-3 bohr displacements), so finite
    differences and single-point energy scans are unreliable. MD, geometry
    optimisations and scans freeze its plan at their first geometry.
  tight_adaptive
    Fixed shell schedule despite its name; inspired by Psi4 ROBUST pruning.
    At 99/590: 24 inner shells x 26 points, 25 middle x 434, 50 outer x 590.
    At other resolutions: degree 7 core, nominal degree minus 6 middle
    (round upward to a supported rule), full outer half. Kr stays unpruned.
  core_pruned
    Fixed H/C/O shell-index schedule. At 99/590, inner to outer:
    24 shells x 50, 10 x 194, 6 x 302, 4 x 434, 55 x 590 angular points.
  multizone
    Fixed element/radius zones; protects carbon/oxygen middle shells.
  multizone_light
    Wider reduced-angular hydrogen zones than multizone; C/O unchanged.
  multizone_loose
    Wider hydrogen zones again; retains the user-accepted looser profile.
    None of these names specifies a guaranteed force-error bound.

Multizone hydrogen zones: upper r/R for each angular point count at 590
  Points     multizone     multizone_light     multizone_loose
      50          0.10              0.3875                0.60
      86          0.20               0.775                1.20
     146          0.30              1.1625                1.80
     194          0.45             1.74375                2.70
     302          0.65             2.51875                3.90
     434          0.80                 3.1                4.80
     590       outside             outside             outside
  r/R = shell radius / Bragg-Slater atomic radius; boundaries are inclusive.
  All three modes use the same C/O zones:
    r/R <= 0.08: 50; <= 0.15: 194; <= 0.25: 302; <= 0.50: 434; outside: 590.
  core_pruned and the multizone modes use tight_adaptive for other elements.
  Their rules are capped on coarser grids. Above degree 41 (590 points),
  core/intermediate degrees rise with the nominal degree and round upward
  to a supported rule. Fixed profiles do not inspect the current density.
  These fixed modes reject pruning_tolerance, minimum_angular_points,
  inner_threshold and outer_threshold: those knobs do not apply to them.

  static (alias: static_threshold)
    Full angular ceiling only inside inner_threshold < r/R < outer_threshold;
    minimum_angular_points elsewhere. Defaults: 86 outside, full order inside
    0.3 < r/R < 4.0. No per-shell convergence test or force-error estimate.
  amg (default; aliases: molpro, adaptive_molpro)
    Molpro-style Adaptive Molpro Grid (Hesselmann, Werner, Knowles, JCP 157,
    234106, 2022). Per shell, integrates a Slater-atom model of the XC
    integrand (PW92 kernel plus a density-sampling term) with every supported
    rule and keeps the smallest one that matches a 1202-point probe within
    0.1 x pruning_tolerance, confirmed by the next three orders, then smooths
    the profile along the radial grid and caps it at the angular ceiling.
    Unlike the fixed schedules it also reduces the outer shells, and it is
    element-independent (any H..Kr atom). pruning_tolerance is Molpro's
    T_grid; minimum_angular_points default 26. The default T_grid here is
    1e-10 (T_ang 1e-11), NOT Molpro's 1e-6: on Isoprene-OH + O2 the Molpro
    value gives ~1 microEh/atom energies but gradient components off by up
    to 2e-4 Eh/bohr, while 1e-10 reaches the 1e-6 Eh/bohr class with fewer
    points than multizone_loose (r2SCAN-3c) or multizone_light (PBE0).
    The model density is spherical per atom, so an isolated atom gets the
    minimum order everywhere, and valence-shell anisotropy is invisible to
    it: expect gradients no better than ~1e-6 Eh/bohr at any threshold
    with the plain model. Two additions for dynamics:
      amg_valence_floor = F     inside F Bragg-Slater radii the order is
                floored by the multizone_light schedule (H zones for H, the
                C/O zones for every heavier element); default none.
      amg_valence_floor_h = F   hydrogen's own floor radius (default = F above).
      amg_freeze = true|false   keep the first geometry's angular orders
                within one calculation, including finite differences
                (default true). Independent jobs start with fresh plans.
                Optimizations and scans explicitly freeze both adaptive and
                AMG plans. MD uses @mdrun grid_freeze (default on). Turning
                it off replans each step and can increase energy drift.
    The grid build prints what it selected.

Pruning keywords:
  pruning                 One of the modes above; default amg
  pruning_tolerance       Adaptive: positive partition-average tolerance,
                          default 1e-6; NOT an energy or gradient-error tolerance
                          amg: Molpro T_grid, default 1e-10 (angular T_ang = 0.1 x)
  minimum_angular_points  Adaptive default 50; amg default 26; static default 86;
                          must be a supported count no larger than angular_points
  amg_valence_floor       amg only: multizone_light floor radius in Bragg-Slater
                          units, or none (default)
  amg_valence_floor_h     amg only: hydrogen floor radius; default = amg_valence_floor
  amg_freeze              amg only: true (default) freezes the first geometry's plan
  inner_threshold         Static only: lower r/R boundary, default 0.3, >= 0
  outer_threshold         Static only: upper r/R boundary, default 4.0,
                          must exceed inner_threshold; both must be finite

Additional weight filtering (separate from resolution and angular pruning):
  weight_cutoff           Finite nonnegative |weight| cutoff; default 0
                          0 disables the optional positive cutoff; exact-zero
                          weights can still be discarded.
Actual retained molecular points depend on resolution, pruning, elements,
geometry and weight filtering. Pruning never removes requested radial nodes.

Example: place this section in calculation.inp, then run behemoth calculation.inp
  @grid
    level = fine               # resolution: 99 radial, 590 angular ceiling
    pruning = multizone_loose   # angular reduction within that resolution
  end

The first example keeps 99 radial nodes and prunes angular counts below 590.
Use pruning = none for all 590 points on every shell. You can instead pair
level = coarse with the same pruning mode: 35 radial nodes, up to 110 angular
points per shell. Both settings are used together, not one instead of the other.

Adaptive example (do not combine these tuning knobs with fixed modes):
  @grid
    radial_points = 99
    angular_points = 590
    pruning = adaptive
    pruning_tolerance = 1e-6
    minimum_angular_points = 50
    weight_cutoff = 0
  end

Accuracy: compare energies and full-response gradients with an unpruned and,
when needed, denser reference for the intended method/system. Similar point
counts do not imply equal accuracy. Accuracy measured with fine plus a given
pruning mode does not automatically carry over to coarse/economy/standard.
Single-geometry calibration is not an
MD force-accuracy or energy-conservation guarantee. An automatic preliminary
SCF guess grid, when used, is separate from the final integration grid.

3. OPTIONAL CORRECTED SCF GRID (closed-shell ground-state RKS)
-------------------------------------------------------------
  corrected               true or false (default false)
  compact_radial_points   Optional positive radial order for the inner SCF
  compact_angular_points  Optional supported Lebedev order for the inner SCF

Keep the usual level and pruning settings for the final (parent) grid.
To try the small ordinary grid, add this line inside @grid:
    corrected = true
The solver automatically chooses 9-14 radial shells and 14 or 26 directions
per atom, capped at the parent orders. To choose a specific inner grid,
also set BOTH compact orders, for example 14 and 26. The pilot and compact
rules are unpruned. Corrections update the XC energy and potential until
the parent energy, density, commutator and occupied orbitals pass the SCF
checks. A stall triggers ordinary parent SCF. Forces use the parent grid.
The output reports pilot, compact and parent point counts separately.
Example input: examples/dft/formaldehyde_r2scan_corrected_grid.inp

Other backend grid controls (separate from Gaussian AO @grid pruning):
  --nao-radial N --nao-angular L    NAO radial shells / Lebedev DEGREE (75 / 29)
  --nao-fft-spacing H              FFT spacing in bohr (0.4)
  --nao-fft-padding P              FFT box padding multiplier (1.05, >= 1)
  --nao-fft-origin bbox|centroid    FFT box origin (bbox)
  --nao-fft-assignment lagrange|hermite  Assignment scheme (lagrange)
  These experimental NAO/FFT options are not Gaussian pruning modes.
"#,
    );
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_help_presets_and_supported_rules_match_the_implementation() {
        let help = render();
        for level in [GridLevel::Coarse, GridLevel::Economy, GridLevel::Standard, GridLevel::Fine] {
            let row = help.lines().find(|line| line.trim_start().starts_with(level.name())).unwrap();
            let counts: Vec<usize> = row.split_whitespace().filter_map(|word| word.parse().ok()).collect();
            assert_eq!(counts, [level.radial_points(), level.angular_points(),
                level.radial_points() * level.angular_points()]);
        }
        let rules = help.split("Supported angular_points / minimum_angular_points (Lebedev point counts)\n")
            .nth(1).unwrap().split("\n2. ANGULAR PRUNING").next().unwrap();
        let counts: Vec<usize> = rules.split_whitespace().map(|word| word.parse().unwrap()).collect();
        assert_eq!(counts, SUPPORTED_LEBEDEV_RULES.iter().map(|&(_, n)| n).collect::<Vec<_>>());
    }

    #[test]
    fn grid_help_lists_every_input_keyword_and_pruning_mode() {
        let help = render();
        for keyword in ["level", "radial_points", "angular_points", "pruning",
            "weight_cutoff", "pruning_tolerance", "minimum_angular_points",
            "inner_threshold", "outer_threshold", "amg_valence_floor",
            "amg_valence_floor_h", "amg_freeze", "corrected",
            "compact_radial_points", "compact_angular_points"] {
            assert!(help.contains(keyword), "missing keyword {keyword}");
        }
        for mode in ["none", "unpruned", "adaptive", "tight_adaptive", "core_pruned",
            "multizone", "multizone_light", "multizone_loose", "static", "static_threshold",
            "amg", "molpro", "adaptive_molpro"] {
            assert!(help.contains(mode), "missing pruning mode {mode}");
        }
        assert!(help.contains("NOT an energy or gradient-error tolerance"));
        assert!(help.contains("No per-shell convergence test or force-error estimate"));
        assert!(help.contains("no standalone --grid"));
    }

    #[test]
    fn grid_help_explains_resolution_then_pruning_as_combined_controls() {
        let help = render();
        let resolution = help.find("1. GRID RESOLUTION").unwrap();
        let pruning = help.find("2. ANGULAR PRUNING").unwrap();
        let example = help.find("\nExample:").unwrap();
        assert!(resolution < pruning && pruning < example);
        assert!(help[resolution..pruning].contains("radial_points"));
        assert!(help[resolution..pruning].contains("angular_points"));
        assert!(!help[resolution..pruning].contains("multizone_loose"));
        assert!(help[pruning..example].contains("multizone_loose"));
        assert!(help.contains("Use BOTH settings together"));
        assert!(help.contains("Pruning leaves the radial-node count unchanged"));
        assert!(help.contains("fine does NOT mean unpruned"));
        assert!(help.contains("does not automatically carry over"));
    }

    #[test]
    fn grid_help_input_examples_parse_with_the_documented_settings() {
        use crate::advanced::cli::Cli;
        use behemoth::correlation::dft::GridPruning;
        let help = render();
        let mut count = 0;
        for example in help.split("  @grid\n").skip(1) {
            let section = example.split("  end").next().unwrap();
            let input = format!(
                "method = UKS-RIJK r2scan-3c
todo = Gradient
nproc = 8
charge = 0
multi = 2
xyz = [
H 0 0 0
]
@grid
{section}end
"
            );
            let path = std::env::temp_dir().join(format!(
                "behemoth-grid-help-{}-{count}.inp", std::process::id(),
            ));
            std::fs::write(&path, input).unwrap();
            let parsed = Cli::from_input_file(path.to_str().unwrap());
            std::fs::remove_file(&path).unwrap();
            let cli = parsed.unwrap();
            assert_eq!((cli.dft_grid.radial_points, cli.dft_grid.angular_points), (99, 590));
            assert_eq!(cli.dft_grid.pruning, if count == 0 {
                GridPruning::MultizoneLoose
            } else {
                GridPruning::adaptive_default()
            });
            count += 1;
        }
        assert_eq!(count, 2);
    }
}
