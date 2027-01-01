//! Properties of the quantum solute, evaluated frame by frame along a QM/MM
//! trajectory and averaged over it.
//!
//! The spectra workflow answers "what does the solvent do to the excitations".
//! This answers the same question for the ground state: how much does the
//! dipole moment fluctuate, how does the polarizability respond to the field
//! of the solvent, do the bond orders move at all. Each is a number that a
//! single gas-phase calculation gives once and a solvated ensemble gives as a
//! distribution, and the distribution is usually the interesting part.
//!
//! Every property here comes from one embedded RKS reference per frame, the
//! same reference the spectra stage builds, so requesting properties and a
//! spectrum together costs one SCF rather than two.
//!
//! What is deliberately *not* here: nothing is computed for the solvent. The
//! solvent is classical -- it has point charges and Lennard-Jones sites, not a
//! density -- so a Mulliken charge or a bond order for it would be a number
//! with no definition behind it.

use anyhow::{bail, ensure, Context, Result};

use crate::properties::{population_analysis, PopulationAnalysisInput};
#[path = "frame_property_io.rs"]
mod io;
pub use io::{
    checkpoint_properties, read_frame_properties, resume_properties, write_frame_properties,
};

use super::embedded_spectra::XyzFrame;

/// A property that can be collected along a trajectory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameProperty {
    /// Exact AO dipole moment of the embedded solute, Debye.
    Dipole,
    /// Tkatchenko-Scheffler atomic and molecular polarizabilities, from the
    /// density's Hirshfeld-like volume ratios.
    Polarizability,
    /// Mayer bond orders between solute atoms.
    BondOrder,
    /// Mulliken and Lowdin atomic charges.
    Charges,
}

impl FrameProperty {
    pub fn name(self) -> &'static str {
        match self {
            Self::Dipole => "dipole",
            Self::Polarizability => "polarizability",
            Self::BondOrder => "bond_order",
            Self::Charges => "charges",
        }
    }

    /// Parses a comma- or space-separated list; `all` selects everything.
    pub fn parse_list(text: &str) -> Result<Vec<Self>> {
        let mut chosen = Vec::new();
        for token in text.split([',', ' ', '\t']).filter(|t| !t.trim().is_empty()) {
            let token = token.trim().to_ascii_lowercase().replace('-', "_");
            let property = match token.as_str() {
                "all" => {
                    chosen = Self::all().to_vec();
                    continue;
                }
                "dipole" | "dipoles" => Self::Dipole,
                "polarizability" | "polarisability" | "alpha" | "ts" => Self::Polarizability,
                "bond_order" | "bond_orders" | "mayer" => Self::BondOrder,
                "charges" | "charge" | "population" => Self::Charges,
                other => bail!(
                    "unknown property `{other}`; use dipole, polarizability, bond_order, charges, or all"
                ),
            };
            if !chosen.contains(&property) {
                chosen.push(property);
            }
        }
        ensure!(!chosen.is_empty(), "no properties were named");
        Ok(chosen)
    }

    pub fn all() -> [Self; 4] {
        [Self::Dipole, Self::Polarizability, Self::BondOrder, Self::Charges]
    }
}

/// One frame's properties. Fields are `None` when that property was not asked
/// for, which is not the same as zero and is kept distinguishable on purpose.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FrameProperties {
    pub step: Option<usize>,
    pub ground_state_energy: f64,
    /// Total dipole in Debye, as `[x, y, z, |mu|]`.
    pub dipole_debye: Option<[f64; 4]>,
    /// Molecular polarizability, bohr^3, and the per-atom values behind it.
    pub polarizability_bohr3: Option<f64>,
    pub atomic_polarizability: Option<Vec<f64>>,
    pub c6: Option<Vec<f64>>,
    /// Sparse nonzero Mayer bond orders (zero-based QM atom pairs).
    /// The display threshold is applied only after averaging.
    pub bond_orders: Option<Vec<(usize, usize, f64)>>,
    pub mulliken_charges: Option<Vec<f64>>,
    pub lowdin_charges: Option<Vec<f64>>,
}

/// Mean and standard deviation of a scalar over the ensemble.
#[derive(Clone, Copy, Debug)]
pub struct Statistic {
    /// Number of frames contributing to this particular observable.
    pub samples: usize,
    pub mean: f64,
    /// Population standard deviation over the sampled frames. This is the
    /// spread of the property itself, not the uncertainty of the mean: with a
    /// correlated trajectory the latter needs the correlation time, which is
    /// not estimated here.
    pub standard_deviation: f64,
    pub minimum: f64,
    pub maximum: f64,
}

impl Statistic {
    pub fn of(values: &[f64]) -> Option<Self> {
        if values.is_empty() {
            return None;
        }
        let n = values.len() as f64;
        let mean = values.iter().sum::<f64>() / n;
        let variance = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
        Some(Self {
            samples: values.len(),
            mean,
            standard_deviation: variance.sqrt(),
            minimum: values.iter().cloned().fold(f64::INFINITY, f64::min),
            maximum: values.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
        })
    }
}

/// Average each property over the frames that actually contain it. The
/// total sample count can differ from a property's count in a standalone
/// mixed set. Reject invalid dimensions before indexing any atomic arrays.
pub fn average(frames: &[FrameProperties], natoms: usize) -> Result<PropertyAverages> {
    ensure!(!frames.is_empty(), "cannot average zero property frames");
    for frame in frames {
        io::validate(frame, natoms)?;
    }
    let scalar = |f: &dyn Fn(&FrameProperties) -> Option<f64>| -> Option<Statistic> {
        Statistic::of(&frames.iter().filter_map(f).collect::<Vec<_>>())
    };
    let dipole = scalar(&|p| p.dipole_debye.map(|d| d[3]));
    let polarizability = scalar(&|p| p.polarizability_bohr3);
    let energy = Statistic::of(&frames.iter().map(|p| p.ground_state_energy).collect::<Vec<_>>());

    // The dipole vector averages component-wise as well: the mean vector and
    // the mean magnitude are different numbers, and for a solute tumbling in
    // solvent the first tends to zero while the second does not.
    let dipole_vector = (0..3)
        .map(|k| {
            let values: Vec<f64> = frames.iter().filter_map(|p| p.dipole_debye.map(|d| d[k])).collect();
            Statistic::of(&values)
        })
        .collect::<Option<Vec<_>>>();

    // Accumulate nonzero entries in one pass. For each pair combine its
    // running (number, mean, sum of squared deviations) with a block of
    // zeros for the frames in which the bond was measured but absent.
    // Frames without *any* bond measurement do not enter the denominator.
    let mut pairs = std::collections::BTreeMap::new();
    let mut bond_samples = 0usize;
    for bonds in frames.iter().filter_map(|p| p.bond_orders.as_ref()) {
        bond_samples += 1;
        for &(i, j, x) in bonds {
            let (n, mean, m2, min, max) = pairs.entry((i, j)).or_insert((0usize, 0.0, 0.0, x, x));
            *n += 1;
            let delta = x - *mean;
            *mean += delta / *n as f64;
            *m2 += delta * (x - *mean);
            *min = min.min(x);
            *max = max.max(x);
        }
    }
    let mut bond_orders = Vec::new();
    for ((i, j), (n, nonzero_mean, m2, min, max)) in pairs {
        let missing = bond_samples - n;
        let fraction = n as f64 / bond_samples as f64;
        let mean = nonzero_mean * fraction;
        if mean.abs() >= 0.05 {
            let variance =
                (m2 + nonzero_mean.powi(2) * missing as f64 * fraction) / bond_samples as f64;
            bond_orders.push((
                i,
                j,
                Statistic {
                    samples: bond_samples,
                    mean,
                    standard_deviation: variance.max(0.0).sqrt(),
                    minimum: if missing == 0 { min } else { min.min(0.0) },
                    maximum: if missing == 0 { max } else { max.max(0.0) },
                },
            ));
        }
    }
    let per_atom = |f: &dyn Fn(&FrameProperties) -> Option<&Vec<f64>>| -> Option<Vec<Statistic>> {
        let first = frames.iter().find_map(f)?.len();
        (0..first)
            .map(|a| {
                let values: Vec<f64> = frames.iter().filter_map(f).map(|v| v[a]).collect();
                Statistic::of(&values)
            })
            .collect::<Option<Vec<_>>>()
    };

    Ok(PropertyAverages {
        frames: frames.len(),
        bond_samples,
        c6: per_atom(&|p| p.c6.as_ref()),
        ground_state_energy: energy,
        dipole_magnitude_debye: dipole,
        dipole_vector_debye: dipole_vector,
        polarizability_bohr3: polarizability,
        atomic_polarizability: per_atom(&|p| p.atomic_polarizability.as_ref()),
        mulliken_charges: per_atom(&|p| p.mulliken_charges.as_ref()),
        lowdin_charges: per_atom(&|p| p.lowdin_charges.as_ref()),
        bond_orders,
    })
}

#[derive(Clone, Debug)]
pub struct PropertyAverages {
    pub frames: usize,
    pub bond_samples: usize,
    pub c6: Option<Vec<Statistic>>,
    pub ground_state_energy: Option<Statistic>,
    pub dipole_magnitude_debye: Option<Statistic>,
    pub dipole_vector_debye: Option<Vec<Statistic>>,
    pub polarizability_bohr3: Option<Statistic>,
    pub atomic_polarizability: Option<Vec<Statistic>>,
    pub mulliken_charges: Option<Vec<Statistic>>,
    pub lowdin_charges: Option<Vec<Statistic>>,
    pub bond_orders: Vec<(usize, usize, Statistic)>,
}

/// Directory holding one file per frame.
pub fn properties_directory(prefix: &str) -> Result<String> {
    let dir = format!("{prefix}_properties");
    std::fs::create_dir_all(&dir).with_context(|| format!("could not create {dir}"))?;
    Ok(dir)
}

/// The file a given frame would be written to, for checking whether a resumed
/// run has already done it.
pub fn frame_path(dir: &str, step: Option<usize>, index: usize) -> String {
    let label = match step {
        Some(step) => format!("{step:08}"),
        None => format!("idx{index:06}"),
    };
    format!("{dir}/frame_{label}.dat")
}

/// Writes the ensemble averages.
pub fn write_averages(prefix: &str, averages: &PropertyAverages, elements: &[String]) -> Result<String> {
    let path = format!("{prefix}_properties.dat");
    for values in [
        &averages.atomic_polarizability,
        &averages.c6,
        &averages.mulliken_charges,
        &averages.lowdin_charges,
    ]
    .into_iter()
    .flatten()
    {
        ensure!(
            values.len() == elements.len(),
            "property average atom count mismatch"
        );
    }
    ensure!(
        averages
            .dipole_vector_debye
            .as_ref()
            .is_none_or(|v| v.len() == 3)
            && averages
                .bond_orders
                .iter()
                .all(|(i, j, _)| i < j && *j < elements.len()),
        "invalid dipole or Mayer dimensions"
    );
    let mut text = format!("# ensemble properties over {} frames\n", averages.frames);
    text.push_str("# every value is  mean  stddev  min  max  samples\n");
    text.push_str(&format!("# bond_order_samples {}\n", averages.bond_samples));
    let line = |name: &str, s: &Statistic| {
        format!(
            "{name:<28} {:e} {:e} {:e} {:e} {}\n",
            s.mean, s.standard_deviation, s.minimum, s.maximum, s.samples
        )
    };
    if let Some(s) = &averages.ground_state_energy {
        text.push_str(&line("ground_state_energy_Eh", s));
    }
    if let Some(s) = &averages.dipole_magnitude_debye {
        text.push_str(&line("dipole_magnitude_D", s));
    }
    if let Some(v) = &averages.dipole_vector_debye {
        for (k, s) in v.iter().enumerate() {
            text.push_str(&line(&format!("dipole_{}_D", ["x", "y", "z"][k]), s));
        }
    }
    if let Some(s) = &averages.polarizability_bohr3 {
        text.push_str(&line("polarizability_bohr3", s));
    }
    if let Some(v) = &averages.atomic_polarizability {
        text.push_str("\n# per-atom Tkatchenko-Scheffler polarizability, bohr^3\n");
        for (a, s) in v.iter().enumerate() {
            text.push_str(&line(&format!("alpha_{:03}_{}", a + 1, elements[a]), s));
        }
    }
    if let Some(v) = &averages.c6 {
        text.push_str("\n# atomic C6 coefficients, atomic units\n");
        for (a, s) in v.iter().enumerate() {
            text.push_str(&line(&format!("c6_{:03}_{}", a + 1, elements[a]), s));
        }
    }
    if let (Some(m), Some(l)) = (&averages.mulliken_charges, &averages.lowdin_charges) {
        text.push_str("\n# atomic charges\n");
        for a in 0..m.len() {
            text.push_str(&line(&format!("mulliken_{:03}_{}", a + 1, elements[a]), &m[a]));
            text.push_str(&line(&format!("lowdin_{:03}_{}", a + 1, elements[a]), &l[a]));
        }
    }
    if !averages.bond_orders.is_empty() {
        text.push_str("\n# Mayer bond orders with mean above 0.05\n");
        for (i, j, s) in &averages.bond_orders {
            text.push_str(&line(
                &format!("bond_{}{}-{}{}", elements[*i], i + 1, elements[*j], j + 1),
                s,
            ));
        }
    }
    super::spectra_checkpoint::atomic_write(&path, text.as_bytes())?;
    Ok(path)
}

#[cfg(feature = "libxc")]
pub use dft::frame_properties;

#[cfg(feature = "libxc")]
mod dft {
    use super::*;
    use crate::properties::dipolemoment::ao_dipole_matrices;
    use crate::reference::OrbitalReferenceAdapter;

    /// One frame: the embedded reference, then whatever was asked for.
    ///
    /// `reference` is reused rather than reconverged, so asking for a spectrum
    /// and properties together costs one SCF.
    pub fn frame_properties(
        frame: &XyzFrame,
        wanted: &[FrameProperty],
        molecule: &mut crate::molecule::Molecule,
        reference: &crate::correlation::dft::RksResult,
    ) -> Result<FrameProperties> {
        let mut out = FrameProperties {
            step: frame.step,
            ground_state_energy: reference.total_energy,
            ..FrameProperties::default()
        };
        if wanted.is_empty() {
            return Ok(out);
        }
        let orbital = reference.to_orbital_reference(molecule)?;
        let basis = orbital
            .basis_representation
            .context("property analysis needs an explicit AO basis representation")?;
        let mut input = PopulationAnalysisInput::from_orbital_reference(&orbital)?;
        if wanted.contains(&FrameProperty::Dipole) {
            input = input.with_dipole_matrices(ao_dipole_matrices(molecule, basis)?);
        }
        let analysis = population_analysis(&input)?;

        for property in wanted {
            match property {
                FrameProperty::Dipole => {
                    let dipole = analysis
                        .dipole_exact
                        .as_ref()
                        .context("the exact dipole needs AO dipole matrices, which were not built")?;
                    out.dipole_debye = Some([
                        dipole.mu_total_debye[0],
                        dipole.mu_total_debye[1],
                        dipole.mu_total_debye[2],
                        dipole.mu_total_norm_debye,
                    ]);
                }
                FrameProperty::Polarizability => {
                    out.polarizability_bohr3 = Some(analysis.alpha_total);
                    out.atomic_polarizability = Some(analysis.alpha_a.clone());
                    out.c6 = Some(analysis.c6_a.clone());
                }
                FrameProperty::BondOrder => {
                    let n = analysis.mayer_bond_order.len();
                    let mut bonds = Vec::new();
                    for i in 0..n {
                        for j in (i + 1)..n {
                            let order = analysis.mayer_bond_order[i][j];
                            // A small value can materially change the mean
                            // of a bond that forms or breaks along the path.
                            if order != 0.0 {
                                bonds.push((i, j, order));
                            }
                        }
                    }
                    out.bond_orders = Some(bonds);
                }
                FrameProperty::Charges => {
                    out.mulliken_charges = Some(analysis.mulliken_charge.clone());
                    out.lowdin_charges = Some(analysis.lowdin_charge.clone());
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_property_list_is_parsed_and_deduplicated() {
        assert_eq!(FrameProperty::parse_list("dipole").unwrap(), vec![FrameProperty::Dipole]);
        assert_eq!(
            FrameProperty::parse_list("dipole, bond_order,dipole").unwrap(),
            vec![FrameProperty::Dipole, FrameProperty::BondOrder],
            "a repeated property must not be evaluated twice"
        );
        assert_eq!(FrameProperty::parse_list("all").unwrap().len(), 4);
        assert!(FrameProperty::parse_list("enthalpy").is_err(), "an unknown name must be refused");
        assert!(FrameProperty::parse_list("  ").is_err(), "an empty list is a mistake, not a default");
    }

    /// The spread over the ensemble is the point of the exercise, so the
    /// statistics have to be right on a case that can be checked by hand.
    #[test]
    fn statistics_are_the_population_values() {
        let s = Statistic::of(&[1.0, 2.0, 3.0]).unwrap();
        assert!((s.mean - 2.0).abs() < 1e-12);
        // Population sigma of {1,2,3} is sqrt(2/3), not the sample sqrt(1).
        assert!((s.standard_deviation - (2.0f64 / 3.0).sqrt()).abs() < 1e-12);
        assert_eq!(s.minimum, 1.0);
        assert_eq!(s.maximum, 3.0);
        assert!(Statistic::of(&[]).is_none());
    }

    /// A bond present in one frame and absent from another must average as a
    /// weaker bond, not silently vanish from the average or be counted only
    /// over the frames where it appeared.
    #[test]
    fn a_bond_missing_from_some_frames_averages_over_all_of_them() {
        let frames = vec![
            FrameProperties { bond_orders: Some(vec![(0, 1, 1.0)]), ..FrameProperties::default() },
            FrameProperties { bond_orders: Some(vec![]), ..FrameProperties::default() },
        ];
        let averages = average(&frames, 2).unwrap();
        let (_, _, stat) = averages
            .bond_orders
            .iter()
            .find(|&&(i, j, _)| i == 0 && j == 1)
            .expect("the bond should survive averaging");
        assert!((stat.mean - 0.5).abs() < 1e-12, "the absent frame counts as zero");
        assert_eq!(stat.minimum, 0.0);
        assert_eq!(stat.maximum, 1.0);
    }

    /// The mean dipole vector and the mean magnitude are different numbers for
    /// a tumbling solute, and both are reported because confusing them is the
    /// classic way to report a solvated dipole of zero.
    #[test]
    fn the_dipole_vector_and_its_magnitude_average_separately() {
        let frames = vec![
            FrameProperties { dipole_debye: Some([2.0, 0.0, 0.0, 2.0]), ..FrameProperties::default() },
            FrameProperties { dipole_debye: Some([-2.0, 0.0, 0.0, 2.0]), ..FrameProperties::default() },
        ];
        let averages = average(&frames, 1).unwrap();
        let magnitude = averages.dipole_magnitude_debye.expect("magnitude");
        assert!((magnitude.mean - 2.0).abs() < 1e-12, "the magnitude does not cancel");
        let vector = averages.dipole_vector_debye.expect("vector");
        assert!(vector[0].mean.abs() < 1e-12, "but the vector does");
    }
}

#[cfg(test)]
mod round_trip_tests {
    use super::*;

    /// The per-frame files are the storage the averages are built from, so
    /// writing and reading must be exact inverses. If they are not, a resumed
    /// run silently averages over corrupted numbers.
    #[test]
    fn a_frame_file_round_trips_every_property() {
        let elements: Vec<String> = ["C", "O", "H"].iter().map(|s| s.to_string()).collect();
        let original = FrameProperties {
            step: Some(1234),
            ground_state_energy: -193.123_456_789_0,
            dipole_debye: Some([1.25, -0.5, 0.125, 1.382_5]),
            polarizability_bohr3: Some(42.5),
            atomic_polarizability: Some(vec![12.0, 8.5, 3.25]),
            c6: Some(vec![30.0, 20.5, 6.75]),
            bond_orders: Some(vec![(0, 1, 1.875), (0, 2, 0.95)]),
            mulliken_charges: Some(vec![0.25, -0.5, 0.25]),
            lowdin_charges: Some(vec![0.2, -0.45, 0.25]),
        };
        let dir = std::env::temp_dir().join(format!("behemoth-props-{}", std::process::id()));
        let dir = dir.to_str().unwrap();
        std::fs::create_dir_all(dir).unwrap();
        let path = write_frame_properties(dir, &original, &elements, 0).unwrap();
        assert_eq!(path, frame_path(dir, Some(1234), 0), "the writer and the resume check must agree on the name");

        let back = read_frame_properties(&path).unwrap();
        std::fs::remove_dir_all(dir).ok();
        assert_eq!(back.step, original.step);
        assert!((back.ground_state_energy - original.ground_state_energy).abs() < 1e-9);
        assert_eq!(back.dipole_debye.unwrap()[3], original.dipole_debye.unwrap()[3]);
        assert_eq!(back.atomic_polarizability, original.atomic_polarizability);
        assert_eq!(back.c6, original.c6);
        assert_eq!(back.mulliken_charges, original.mulliken_charges);
        assert_eq!(back.lowdin_charges, original.lowdin_charges);
        assert_eq!(back.bond_orders, original.bond_orders, "bond indices must survive the one-based round trip");
    }

    /// "No bonds above threshold" and "bond orders were never asked for" are
    /// different states and must not be confused: the first averages as zero,
    /// the second must not appear in the averages at all.
    #[test]
    fn an_empty_bond_list_is_distinguished_from_an_absent_one() {
        let elements: Vec<String> = vec!["H".to_string()];
        let dir = std::env::temp_dir().join(format!("behemoth-props-empty-{}", std::process::id()));
        let dir = dir.to_str().unwrap();
        std::fs::create_dir_all(dir).unwrap();

        let empty = FrameProperties { step: Some(1), bond_orders: Some(vec![]), ..FrameProperties::default() };
        let path = write_frame_properties(dir, &empty, &elements, 0).unwrap();
        assert_eq!(read_frame_properties(&path).unwrap().bond_orders, Some(vec![]));

        let absent = FrameProperties { step: Some(2), ..FrameProperties::default() };
        let path = write_frame_properties(dir, &absent, &elements, 1).unwrap();
        assert_eq!(read_frame_properties(&path).unwrap().bond_orders, None);
        std::fs::remove_dir_all(dir).ok();
    }
}
