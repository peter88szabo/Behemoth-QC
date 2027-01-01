//! The identical step label and pathname below deliberately survive every
//! mutation. Only a physical input or a mathematical setting should matter.
use super::*;
use crate::correlation::dft::RksOptions;
use crate::hamiltonian::tddft::{ExactResponseMode, ExactResponseOptions};
use crate::qmmm::{QmmmPartition, SolventModel};
use crate::workflows::embedded_spectra::{
    Broadening, EnsembleResponse, SpectrumSettings, XyzFrame,
};
use crate::workflows::frame_identity::frame_identities;

fn fixture() -> (XyzFrame, QmmmPartition, SpectrumSettings, FrameSpectrum) {
    let elements: Vec<String> = ["He", "O", "H", "H"]
        .into_iter()
        .map(String::from)
        .collect();
    let solvent = SolventModel::consecutive("water", 1, 1, &elements).unwrap();
    let partition = QmmmPartition::new(elements.clone(), vec![0], solvent).unwrap();
    let geometry = XyzFrame {
        step: Some(0),
        elements,
        cell: Some(30.0),
        x: vec![0., 0., 0., 4., 0., 0., 5., 1., 0., 5., -1., 0.],
    };
    let settings = SpectrumSettings {
        functional: "PBE".into(),
        basis: "sto-3g".into(),
        charge: 0,
        multiplicity: 1,
        rks: RksOptions::default(),
        response: EnsembleResponse::Exact(ExactResponseOptions {
            response_mode: ExactResponseMode::Tda,
            number_of_roots: Some(1),
            ..Default::default()
        }),
        discard: 0,
        stride: 1,
        broadening: Broadening::default(),
    };
    let spectrum = FrameSpectrum {
        step: Some(0),
        ground_state_energy: -192.778_008_43,
        excitation_ev: vec![4.0],
        oscillator_strengths: vec![1.123456789012345e-9],
    };
    (geometry, partition, settings, spectrum)
}

/// Verify exact disk round trips, including a space in the path. Changing
/// the geometry, topology, reference or response must invalidate the stick,
/// while subsequent convolution at another resolution must preserve it.
#[test]
fn spectra_checkpoint_round_trips_and_resumes() -> Result<()> {
    let (frame, partition, mut settings, spectrum) = fixture();
    let id = |f: &XyzFrame, p: &QmmmPartition, s: &SpectrumSettings| -> Result<_> {
        Ok(frame_identities(&[f], p, s)?.remove(0))
    };
    let first = id(&frame, &partition, &settings)?;
    let path = std::env::temp_dir().join(format!("behemoth-spec-{}.chk", std::process::id()));
    let path = path.to_str().unwrap();
    let mut chk = SpectraCheckpoint::new("test trajectory.xyz", 0, 1);
    chk.record(&first, &spectrum)?;
    chk.write(path)?;
    let chk = SpectraCheckpoint::resume_or_new(path, "test trajectory.xyz", 0, 1);
    let restored = chk.completed(&first).unwrap();
    assert_eq!(restored.ground_state_energy, spectrum.ground_state_energy);
    assert_eq!(restored.oscillator_strengths, spectrum.oscillator_strengths);
    assert_eq!(restored.excitation_ev, vec![4.0]);
    assert!(
        SpectraCheckpoint::resume_or_new(path, "test trajectory.xyz", 0, 2)
            .completed(&first)
            .is_none()
    );
    settings.broadening.sigma_ev *= 2.0;
    settings.broadening.points *= 2;
    assert!(chk.completed(&id(&frame, &partition, &settings)?).is_some());
    for k in [0, 8] {
        let mut shifted = frame.clone();
        shifted.x[k] += 1e-12;
        assert!(chk
            .completed(&id(&shifted, &partition, &settings)?)
            .is_none());
    }
    let mut changed = frame.clone();
    changed.cell = None;
    assert!(chk
        .completed(&id(&changed, &partition, &settings)?)
        .is_none());
    let mut solvent = partition.solvent().clone();
    if let SolventModel::Water { parameters, .. } = &mut solvent {
        parameters.q_o += 0.001;
    }
    let changed = QmmmPartition::new(frame.elements.clone(), vec![0], solvent)?;
    assert!(chk.completed(&id(&frame, &changed, &settings)?).is_none());
    for choice in 0..7 {
        let (_, _, mut other, _) = fixture();
        let EnsembleResponse::Exact(ref mut response) = other.response else {
            unreachable!()
        };
        match choice {
            0 => other.functional = "PBE0".into(),
            1 => other.basis = "def2-svp".into(),
            2 => other.rks.grid.radial_points += 1,
            3 => response.number_of_roots = Some(2),
            4 => response.response_mode = ExactResponseMode::Coupled,
            5 => other.charge += 1,
            _ => other.multiplicity += 2,
        }
        let other_id = id(&frame, &partition, &other)?;
        assert!(
            chk.completed(&other_id).is_none(),
            "stale result for change {choice}"
        );
        assert_eq!(
            other_id.reference == first.reference,
            matches!(choice, 3 | 4)
        );
    }
    let bytes = fs::read(path)?;
    fs::write(path, &bytes[..bytes.len() - 1])?;
    assert!(SpectraCheckpoint::read(path).is_err());
    fs::write(
        path,
        "trajectory test trajectory.xyz
discard 0
stride 1
frame 0 -1 4 1
",
    )?;
    assert!(
        SpectraCheckpoint::resume_or_new(path, "test trajectory.xyz", 0, 1)
            .completed(&first)
            .is_none()
    );
    fs::remove_file(path)?;
    Ok(())
}

/// Unknown step labels are unambiguous by selection index and contents.
/// Repeated explicit steps would produce the same export filename.
#[test]
fn partial_restart_keeps_only_matching_frames_and_rejects_ambiguous_labels() -> Result<()> {
    let (mut f, p, settings, mut result) = fixture();
    assert!(frame_identities(&[&f, &f], &p, &settings).is_err());
    f.step = None;
    result.step = None;
    let mut later = f.clone();
    later.x[0] = 2.0;
    let keys = frame_identities(&[&f, &later], &p, &settings)?;
    let mut chk = SpectraCheckpoint::new("test", 0, 1);
    chk.record(&keys[0], &result)?;
    result.excitation_ev[0] = 5.0;
    chk.record(&keys[1], &result)?;
    assert_eq!(chk.completed(&keys[1]).unwrap().excitation_ev, vec![5.0]);
    later.x[1] = -0.5;
    let changed = frame_identities(&[&f, &later], &p, &settings)?;
    assert_eq!(chk.retain_matching(&changed), 1);
    assert_eq!(chk.completed(&changed[0]).unwrap().excitation_ev, vec![4.0]);
    assert!(chk.completed(&changed[1]).is_none());
    result.oscillator_strengths.clear();
    assert!(chk.record(&keys[1], &result).is_err());
    result.oscillator_strengths.push(f64::NAN);
    assert!(chk.record(&keys[1], &result).is_err());
    f.x[0] = f64::INFINITY;
    assert!(frame_identities(&[&f], &p, &settings).is_err());
    Ok(())
}
