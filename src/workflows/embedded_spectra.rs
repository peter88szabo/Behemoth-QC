//! Ensemble absorption spectrum from QM/MM trajectory snapshots.
//!
//! For every selected frame the QM atoms and the SPC/Fw charge sites are
//! extracted in matching order, an embedded RKS reference is converged, the
//! requested response is solved, and the roots are collected. The ensemble
//! spectrum is the average of the per-frame stick spectra, broadened with a
//! Gaussian in energy.
//!
//! Equilibration is discarded and frames are taken at a stride so that
//! successive samples are not strongly correlated; both are recorded in the
//! output rather than assumed.

use anyhow::{bail, ensure, Context, Result};

use crate::forcefield::SpcFwParameters;
use crate::qmmm::QmmmPartition;

const ANGSTROM_TO_BOHR: f64 = 1.0 / 0.529_177_210_903;
const BOHR_TO_ANGSTROM: f64 = 0.529_177_210_903;
pub const HARTREE_TO_EV: f64 = 27.211_386_245_988;

#[derive(Clone, Debug, PartialEq)]
pub struct XyzFrame {
    pub step: Option<usize>,
    pub elements: Vec<String>,
    /// Flat coordinates, bohr.
    pub x: Vec<f64>,
    /// Cubic cell side in bohr, when the frame came from a periodic run. Its
    /// coordinates are then wrapped into that box, and cannot be interpreted
    /// without it.
    pub cell: Option<f64>,
}

/// Parses a multi-frame XYZ file (Angstrom) as written by the MD engine.
pub fn read_xyz_frames(text: &str) -> Result<Vec<XyzFrame>> {
    let lines: Vec<&str> = text.lines().collect();
    let mut frames = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let head = lines[i].trim();
        if head.is_empty() {
            i += 1;
            continue;
        }
        let n: usize = head.parse().with_context(|| format!("expected an atom count at line {}", i + 1))?;
        let comment = lines.get(i + 1).copied().unwrap_or("");
        let step = comment
            .split_whitespace()
            .nth(1)
            .and_then(|v| v.parse().ok())
            .filter(|_| comment.trim_start().starts_with("step"));
        let cell = crate::qmmm::lattice_from_comment(comment)
            .with_context(|| format!("frame at line {}", i + 1))?
            .map(|c| c.length());
        let mut elements = Vec::with_capacity(n);
        let mut x = Vec::with_capacity(3 * n);
        for k in 0..n {
            let line = lines
                .get(i + 2 + k)
                .with_context(|| format!("frame at line {} is truncated", i + 1))?;
            let mut fields = line.split_whitespace();
            let element = fields.next().context("missing element")?.to_string();
            for _ in 0..3 {
                let v: f64 = fields.next().context("missing coordinate")?.parse()?;
                x.push(v * ANGSTROM_TO_BOHR);
            }
            elements.push(element);
        }
        frames.push(XyzFrame { step, elements, x, cell });
        i += 2 + n;
    }
    Ok(frames)
}

#[derive(Clone, Debug)]
pub struct FrameSpectrum {
    pub step: Option<usize>,
    pub ground_state_energy: f64,
    /// Excitation energies, eV.
    pub excitation_ev: Vec<f64>,
    pub oscillator_strengths: Vec<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Broadening {
    /// Gaussian standard deviation in eV.
    pub sigma_ev: f64,
    pub points: usize,
    pub margin_ev: f64,
}

impl Default for Broadening {
    fn default() -> Self {
        Self { sigma_ev: 0.1, points: 1000, margin_ev: 1.0 }
    }
}

#[derive(Clone, Debug)]
pub struct EnsembleSpectrum {
    pub frames: Vec<FrameSpectrum>,
    /// Every root of every frame as `(eV, f / n_frames)`.
    pub sticks: Vec<(f64, f64)>,
    /// Broadened ensemble curve, `(eV, intensity)`.
    pub curve: Vec<(f64, f64)>,
}

/// Gaussian-broadened curve of a stick list.
pub fn broaden(sticks: &[(f64, f64)], broadening: Broadening) -> Vec<(f64, f64)> {
    if sticks.is_empty() {
        return Vec::new();
    }
    let sigma = broadening.sigma_ev.max(1.0e-6);
    let lo = sticks.iter().map(|s| s.0).fold(f64::INFINITY, f64::min) - broadening.margin_ev;
    let hi = sticks.iter().map(|s| s.0).fold(f64::NEG_INFINITY, f64::max) + broadening.margin_ev;
    let n = broadening.points.max(2);
    (0..n)
        .map(|i| {
            let x = lo + (hi - lo) * i as f64 / (n - 1) as f64;
            let y: f64 = sticks
                .iter()
                .map(|&(x0, h)| {
                    let z = (x - x0) / sigma;
                    h * (-0.5 * z * z).exp()
                })
                .sum();
            (x, y)
        })
        .collect()
}

/// Frames retained for sampling: skip `discard`, then every `stride`-th.
pub fn select_frames(frames: &[XyzFrame], discard: usize, stride: usize) -> Vec<&XyzFrame> {
    let stride = stride.max(1);
    frames.iter().skip(discard).step_by(stride).collect()
}

/// Directory holding one file per sampled frame, created if absent.
///
/// Per-frame spectra used to live only inside the resume checkpoint, which is
/// the wrong place to read them from: it is a restart artefact with its own
/// format, not data. Each frame now also lands in its own two-column file, so
/// the individual spectra can be plotted, re-broadened, or fed to anything
/// else without going through Behemoth at all.
pub fn frames_directory(prefix: &str) -> Result<String> {
    let dir = format!("{prefix}_frames");
    std::fs::create_dir_all(&dir).with_context(|| format!("could not create {dir}"))?;
    Ok(dir)
}

/// Writes one frame's sticks to `<dir>/frame_<step>.dat`.
///
/// Written as each frame finishes rather than at the end, so an interrupted
/// run leaves behind everything it actually computed.
pub fn write_frame_spectrum(dir: &str, spectrum: &FrameSpectrum, index: usize) -> Result<String> {
    let (path, text) = frame_export(dir, spectrum, index)?;
    super::spectra_checkpoint::atomic_write(&path, text.as_bytes())?;
    Ok(path)
}

/// The index checks the actual exported contents against the frame, so
/// interrupted or stale data cannot become part of a newly published index.
fn frame_export(dir: &str, spectrum: &FrameSpectrum, index: usize) -> Result<(String, String)> {
    anyhow::ensure!(
        !spectrum.excitation_ev.is_empty()
            && spectrum.excitation_ev.len() == spectrum.oscillator_strengths.len()
            && spectrum.ground_state_energy.is_finite()
            && spectrum
                .excitation_ev
                .iter()
                .chain(&spectrum.oscillator_strengths)
                .all(|x| x.is_finite()),
        "invalid spectrum for frame {index}"
    );
    let label = match spectrum.step {
        Some(step) => format!("{step:08}"),
        None => format!("idx{index:06}"),
    };
    let path = format!("{dir}/frame_{label}.dat");
    let mut text = String::new();
    text.push_str(&format!("# frame step {}\n", spectrum.step.map(|s| s.to_string()).unwrap_or_else(|| "unknown".into())));
    text.push_str(&format!("# ground-state energy {:.10} Eh\n", spectrum.ground_state_energy));
    text.push_str("# excitation_eV  oscillator_strength\n");
    for (e, f) in spectrum.excitation_ev.iter().zip(&spectrum.oscillator_strengths) {
        text.push_str(&format!("{e:.6} {f:.8}\n"));
    }
    Ok((path, text))
}

/// An index of the per-frame files: one line per frame, so a plotting script
/// needs no directory listing and the frame order is explicit.
pub fn write_frame_index(dir: &str, spectra: &[FrameSpectrum]) -> Result<String> {
    let path = format!("{dir}/index.dat");
    let mut text = String::from("# index  step  ground_state_energy_Eh  n_roots  file\n");
    let mut listed = std::collections::HashSet::new();
    for (i, s) in spectra.iter().enumerate() {
        let (file, expected) = frame_export(dir, s, i)?;
        anyhow::ensure!(listed.insert(file.clone()), "duplicate frame file {file}");
        anyhow::ensure!(
            std::fs::read_to_string(&file)
                .with_context(|| format!("checking {file} before publishing the frame index"))?
                == expected,
            "incomplete or stale frame spectrum {file}"
        );
        let label = match s.step {
            Some(step) => format!("{step:08}"),
            None => format!("idx{i:06}"),
        };
        text.push_str(&format!(
            "{i:>6} {:>9} {:>22.10} {:>7} frame_{label}.dat\n",
            s.step.map(|v| v.to_string()).unwrap_or_else(|| "-".into()),
            s.ground_state_energy,
            s.excitation_ev.len()
        ));
    }
    super::spectra_checkpoint::atomic_write(&path, text.as_bytes())?;
    Ok(path)
}

/// Writes `sticks` and `curve` as two-column files next to `prefix`.
pub fn write_ensemble(prefix: &str, spectrum: &EnsembleSpectrum) -> Result<(String, String)> {
    let sticks_path = format!("{prefix}_sticks.dat");
    let curve_path = format!("{prefix}_spectrum.dat");
    let mut sticks = String::from("# excitation_eV  oscillator_strength_per_frame\n");
    for (x, y) in &spectrum.sticks {
        sticks.push_str(&format!("{x:.6} {y:.8}\n"));
    }
    let mut curve = format!("# frames={} gaussian ensemble spectrum\n# eV intensity\n", spectrum.frames.len());
    for (x, y) in &spectrum.curve {
        curve.push_str(&format!("{x:.5} {y:.8}\n"));
    }
    super::spectra_checkpoint::atomic_write(&sticks_path, sticks.as_bytes())?;
    super::spectra_checkpoint::atomic_write(&curve_path, curve.as_bytes())?;
    Ok((sticks_path, curve_path))
}

#[cfg(feature = "libxc")]
pub use dft::{
    embedded_molecule, embedded_reference, ensemble_spectrum, frame_spectrum, response_from, EnsembleResponse,
    SimplifiedRequest, SpectrumSettings,
};

/// Per-atom translations in bohr for a validated trajectory frame.
/// Each solvent molecule uses its first site relative to the QM centroid,
/// with the same tie rule as sampling. Non-periodic frames have zero shifts.
pub fn minimum_image_shifts(frame: &XyzFrame, partition: &QmmmPartition) -> Vec<[f64; 3]> {
    partition.solvent_image_shifts(&frame.x, frame.cell, &partition.solvent().charge_sites())
}

#[cfg(feature = "libxc")]
mod dft {
    use super::*;
    use crate::correlation::dft::functionals::{
        libxc_semilocal_family, LibxcAssembledGga, LibxcAssembledLda, LibxcSemilocalFamily,
    };
    use crate::correlation::dft::{RksOptions, RksResult};
    use crate::embedding::{LengthUnit, PointCharge, PointChargeEnvironment};
    use crate::hamiltonian::tddft::{
        gga_tddft_from_rks_with_functional, hybrid_gga_tddft_from_rks, lda_tddft_from_rks_with_functional,
        ExactResponseOptions, ExactResponseResult,
    };
    use crate::hamiltonian::stddft::{StddftOptions, StddftResponseMode};
    use crate::molecule::Molecule;

    /// Which linear response to run on each frame.
    ///
    /// The choice is a cost decision more than an accuracy one. Exact response
    /// dominates the runtime of an ensemble -- a few hundred frames of TDA on
    /// a real basis is the expensive part of the whole workflow -- while the
    /// simplified methods reduce each frame to a small configuration problem
    /// built from the same converged orbitals. Both start from the identical
    /// embedded RKS reference, so the solvent field is the same either way.
    #[derive(Clone, Debug)]
    pub enum EnsembleResponse {
        /// Exact linear response: TDA or the coupled equation.
        Exact(ExactResponseOptions),
        /// Simplified response: sTDA or sTD-DFT. Needs a global hybrid.
        ///
        /// Only the user's choices are carried here. The exact-exchange
        /// fraction the kernel needs is read from each frame's converged
        /// reference rather than guessed in advance: it is a property of the
        /// functional as the SCF actually assembled it, and a value set ahead
        /// of time can disagree with it -- which the solver rejects, one frame
        /// into a long run.
        Simplified(SimplifiedRequest),
    }

    #[derive(Clone, Copy, Debug)]
    pub struct SimplifiedRequest {
        pub mode: StddftResponseMode,
        pub roots: usize,
        /// Upper edge of the configuration window, eV. `None` keeps the
        /// published default for the parameterization.
        pub spectral_range_ev: Option<f64>,
    }

    impl EnsembleResponse {
        pub fn name(&self) -> String {
            match self {
                Self::Exact(options) => format!("exact {}", options.response_mode.as_str()),
                Self::Simplified(request) => format!("simplified {}", request.mode.as_str()),
            }
        }
    }

    pub struct SpectrumSettings {
        pub functional: String,
        pub basis: String,
        pub charge: isize,
        pub multiplicity: usize,
        pub rks: RksOptions,
        pub response: EnsembleResponse,
        pub discard: usize,
        pub stride: usize,
        pub broadening: Broadening,
    }

    /// Construct a molecule in the sampled field. Validate public frame
    /// data before indexing coordinates or taking a periodic image.
    fn qm_molecule(frame: &XyzFrame, partition: &QmmmPartition, settings: &SpectrumSettings) -> Result<Molecule> {
        ensure!(!partition.qm_atoms().is_empty(), "a spectrum needs a QM region");
        ensure!(
            frame.elements == partition.elements() && frame.x.len() == 3 * partition.natoms()
                && frame.x.iter().all(|v| v.is_finite())
                && frame
                    .cell
                    .is_none_or(|length| length.is_finite() && length > 0.0),
            "invalid geometry or cell for the QM/MM frame"
        );
        use std::fmt::Write as _;
        let mut text = crate::utils::xyzparser::xyz_header(partition.qm_atoms().len(), "QM region");
        for &i in partition.qm_atoms() {
            writeln!(
                text,
                "{} {:.12} {:.12} {:.12}",
                frame.elements[i],
                frame.x[3 * i] * BOHR_TO_ANGSTROM,
                frame.x[3 * i + 1] * BOHR_TO_ANGSTROM,
                frame.x[3 * i + 2] * BOHR_TO_ANGSTROM
            )
            .unwrap();
        }
        let mut molecule = Molecule::try_new(&text)?
            .charge(settings.charge)
            .multi(settings.multiplicity)
            .basis(&settings.basis);
        // The text parser builds the basis and site metadata. Restore
        // the supplied bohr coordinates, exactly as the sampling backend
        // does, so the two unit conversions cannot move a QM atom.
        for (local, &i) in partition.qm_atoms().iter().enumerate() {
            let r = std::array::from_fn(|axis| frame.x[3 * i + axis]);
            molecule.xyz[local] = r;
            molecule.atom[local].coord = r;
        }
        let charges = partition
            .embedding_sites(&frame.x, frame.cell)
            .into_iter()
            .map(|(q, r)| PointCharge::new(q, r, LengthUnit::Bohr))
            .collect::<Result<Vec<_>>>()?;
        molecule.method.coulomb_embedding = Some(PointChargeEnvironment::new(charges));
        Ok(molecule)
    }

    /// One frame's reference SCF and response, as `(E_ground, excitations in
    /// Hartree, oscillator strengths)`.
    ///
    /// The two response families return different types carrying the same two
    /// physical quantities, so they are reduced to those here rather than
    /// leaking the distinction into everything downstream.
    /// The embedded reference SCF for one frame.
    ///
    /// Split out from the response because the ground-state properties need
    /// the same converged reference: asking for a spectrum and properties
    /// together must cost one SCF, not two, and an SCF is the expensive part
    /// of a frame.
    pub fn embedded_reference(molecule: &mut Molecule, settings: &SpectrumSettings) -> Result<RksResult> {
        let reference = molecule
            .density_functional_closed_shell_libxc(&settings.rks, &settings.functional)
            .context("embedded reference SCF failed")?;
        ensure!(reference.converged, "embedded reference SCF did not converge");
        Ok(reference)
    }

    fn response(molecule: &mut Molecule, settings: &SpectrumSettings) -> Result<(f64, Vec<f64>, Vec<f64>)> {
        let reference = embedded_reference(molecule, settings)?;
        let (excitations, oscillator) = response_from(molecule, &reference, settings)?;
        Ok((reference.total_energy, excitations, oscillator))
    }

    /// The response for a frame whose reference is already converged.
    pub fn response_from(
        molecule: &mut Molecule,
        reference: &RksResult,
        settings: &SpectrumSettings,
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        let options = match &settings.response {
            EnsembleResponse::Exact(options) => options.clone(),
            EnsembleResponse::Simplified(request) => {
                let mut options =
                    StddftOptions::for_global_hybrid(reference.exact_exchange_fraction, request.mode);
                options.number_of_roots = Some(request.roots);
                if let Some(range) = request.spectral_range_ev {
                    options.spectral_range_ev = range;
                }
                let result = crate::hamiltonian::stddft::stddft_spectrum_from_rks(
                    molecule,
                    reference,
                    options,
                    &settings.functional,
                )
                .context("embedded simplified response failed")?;
                let oscillator = result
                    .oscillator_strengths
                    .clone()
                    .unwrap_or_else(|| vec![0.0; result.excitation_energies.len()]);
                return Ok((result.excitation_energies, oscillator));
            }
        };
        let spec = settings.functional.as_str();
        let result = match libxc_semilocal_family(spec)? {
            LibxcSemilocalFamily::Lda => lda_tddft_from_rks_with_functional(
                molecule, reference, &settings.rks, LibxcAssembledLda::parse(spec)?, options,
            )?,
            LibxcSemilocalFamily::Gga => gga_tddft_from_rks_with_functional(
                molecule, reference, &settings.rks, LibxcAssembledGga::parse(spec)?, options,
            )?,
            LibxcSemilocalFamily::HybridGga => {
                hybrid_gga_tddft_from_rks(molecule, reference, &settings.rks, spec, options)?
            }
            _ => bail!("exact response is available for LDA, GGA and full-range hybrid GGA only"),
        };
        let oscillator = result
            .oscillator_strengths
            .clone()
            .unwrap_or_else(|| vec![0.0; result.excitation_energies.len()]);
        Ok((result.excitation_energies, oscillator))
    }

    /// Builds the embedded QM molecule for a frame, for callers that then run
    /// the reference and the response themselves.
    pub fn embedded_molecule(
        frame: &XyzFrame,
        partition: &QmmmPartition,
        settings: &SpectrumSettings,
    ) -> Result<Molecule> {
        ensure!(
            frame.elements == partition.elements(),
            "frame elements do not match the QM/MM partition"
        );
        qm_molecule(frame, partition, settings)
    }

    pub fn frame_spectrum(frame: &XyzFrame, partition: &QmmmPartition, settings: &SpectrumSettings) -> Result<FrameSpectrum> {
        ensure!(
            frame.elements == partition.elements(),
            "frame elements do not match the QM/MM partition"
        );
        let mut molecule = qm_molecule(frame, partition, settings)?;
        let (ground_state_energy, excitations, oscillator_strengths) = response(&mut molecule, settings)?;
        let excitation_ev = excitations.iter().map(|e| e * HARTREE_TO_EV).collect();
        Ok(FrameSpectrum { step: frame.step, ground_state_energy, excitation_ev, oscillator_strengths })
    }

    pub fn ensemble_spectrum(frames: &[XyzFrame], partition: &QmmmPartition, settings: &SpectrumSettings) -> Result<EnsembleSpectrum> {
        let selected = select_frames(frames, settings.discard, settings.stride);
        ensure!(!selected.is_empty(), "no frames left after discarding {} and striding by {}", settings.discard, settings.stride);
        let mut spectra = Vec::with_capacity(selected.len());
        for frame in &selected {
            spectra.push(frame_spectrum(frame, partition, settings)?);
        }
        let weight = 1.0 / spectra.len() as f64;
        let mut sticks: Vec<(f64, f64)> = spectra
            .iter()
            .flat_map(|s| s.excitation_ev.iter().zip(&s.oscillator_strengths).map(move |(&e, &f)| (e, f * weight)))
            .collect();
        sticks.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let curve = broaden(&sticks, settings.broadening);
        Ok(EnsembleSpectrum { frames: spectra, sticks, curve })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_frames_written_by_the_md_engine() {
        let text = "2
step 0
 O   0.0 0.0 0.0
 H   0.0 0.0 0.97
2
step 5
 O 1.0 0.0 0.0
 H 1.0 0.0 0.97
";
        let frames = read_xyz_frames(text).unwrap();
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[1].step, Some(5));
        assert!((frames[1].x[0] - ANGSTROM_TO_BOHR).abs() < 1e-12);
        assert_eq!(select_frames(&frames, 1, 1).len(), 1);
    }

    #[test]
    fn broadening_integrates_to_the_stick_weight() {
        let sticks = [(5.0, 2.0)];
        let b = Broadening { sigma_ev: 0.05, points: 4001, margin_ev: 1.0 };
        let curve = broaden(&sticks, b);
        let dx = curve[1].0 - curve[0].0;
        let area: f64 = curve.iter().map(|c| c.1).sum::<f64>() * dx;
        let expected = 2.0 * b.sigma_ev * (2.0 * std::f64::consts::PI).sqrt();
        assert!((area - expected).abs() < 1e-3 * expected, "{area} vs {expected}");
    }

    /// A periodic frame's coordinates are wrapped into the box, so a molecule
    /// just across a face from the solute is written on the far side of the
    /// system. Embedding it there would put its charges most of a box length
    /// from where they act -- a silent error, and a large one. The shift has
    /// to move the whole molecule, not its atoms one at a time: the latter
    /// would tear it in half and destroy the dipole doing the embedding.
    #[test]
    fn periodic_frames_embed_the_nearest_image_of_each_molecule() {
        let length = 20.0;
        // QM water at the origin corner; a solvent water wrapped to the far
        // face, 1 A away through the boundary but 19 A away as written.
        let elements: Vec<String> = ["O", "H", "H", "O", "H", "H"].iter().map(|s| s.to_string()).collect();
        let x = vec![
            1.0, 1.0, 1.0, 1.9, 1.0, 1.0, 0.7, 1.9, 1.0,
            19.9, 1.0, 1.0, 19.0, 1.0, 1.0, 19.6, 1.9, 1.0,
        ];
        let frame = XyzFrame { step: Some(0), elements: elements.clone(), x: x.clone(), cell: Some(length) };
        let solvent = crate::qmmm::SolventModel::consecutive("water", 3, 1, &elements).unwrap();
        let partition = QmmmPartition::new(elements, (0..3).collect(), solvent).unwrap();

        let shift = minimum_image_shifts(&frame, &partition);
        for i in 0..3 {
            assert_eq!(shift[i], [0.0; 3], "the QM region is never shifted");
        }
        // All three solvent atoms take the identical translation.
        assert_eq!(shift[3], shift[4], "the molecule must move as one piece");
        assert_eq!(shift[4], shift[5], "the molecule must move as one piece");
        assert!((shift[3][0] + length).abs() < 1e-12, "expected a -{length} shift along x, got {:?}", shift[3]);

        // And the result really is the near image.
        let moved_x = x[9] + shift[3][0];
        assert!((moved_x - (-0.1)).abs() < 1e-12);
        assert!((moved_x - x[0]).abs() < 1.2, "the oxygen should end up about 1 A from the QM oxygen");

        // The molecule's internal geometry is untouched by the shift.
        for k in 0..3 {
            let before = x[9 + k] - x[12 + k];
            let after = (x[9 + k] + shift[3][k]) - (x[12 + k] + shift[4][k]);
            assert!((before - after).abs() < 1e-12, "the shift distorted the molecule");
        }
    }

    /// A frame with no cell is a droplet or a free cluster, and must be left
    /// exactly as written.
    #[test]
    fn frames_without_a_cell_are_not_shifted() {
        let elements: Vec<String> = ["O", "H", "H", "O", "H", "H"].iter().map(|s| s.to_string()).collect();
        let x = vec![0.0, 0.0, 0.0, 0.9, 0.0, 0.0, -0.3, 0.9, 0.0, 30.0, 0.0, 0.0, 30.9, 0.0, 0.0, 29.7, 0.9, 0.0];
        let frame = XyzFrame { step: None, elements: elements.clone(), x, cell: None };
        let solvent = crate::qmmm::SolventModel::consecutive("water", 3, 1, &elements).unwrap();
        let partition = QmmmPartition::new(elements, (0..3).collect(), solvent).unwrap();
        assert!(minimum_image_shifts(&frame, &partition).iter().all(|s| *s == [0.0; 3]));
    }
}
