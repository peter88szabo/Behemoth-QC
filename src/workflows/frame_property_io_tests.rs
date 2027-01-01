use super::*;
use crate::workflows::embedded_spectra::{write_frame_index, write_frame_spectrum, FrameSpectrum};
use crate::workflows::frame_properties::{average, write_averages};
use crate::workflows::spectra_checkpoint::SpectraCheckpoint;

/// All values intentionally exceed the precision of the old text format.
fn fixture() -> (FrameIdentity, Vec<String>, FrameProperties) {
    let frame = FrameIdentity {
        index: 0,
        step: Some(42),
        reference: [7; 32],
        spectrum: [8; 32],
    };
    let data = FrameProperties {
        step: frame.step,
        ground_state_energy: -7.123456789012345,
        dipole_debye: Some([1.12345677, 0., 0., 1.12345677]),
        polarizability_bohr3: Some(3.123456789012),
        atomic_polarizability: Some(vec![1.123456789012, 2.]),
        c6: Some(vec![1.0e-11, 4.234567890123]),
        bond_orders: Some(vec![(0, 1, 0.1234567890123)]),
        mulliken_charges: Some(vec![0.012345678901, -0.012345678901]),
        lowdin_charges: Some(vec![0.123456789012, -0.123456789012]),
    };
    (frame, vec!["C".into(), "O".into()], data)
}

#[test]
fn persisted_properties_require_the_frame_and_requested_observables() -> Result<()> {
    let (frame, elements, all) = fixture();
    let dir = std::env::temp_dir().join(format!("behemoth-data-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let dir = dir.to_str().unwrap();
    let wanted = FrameProperty::all();
    let dipole = FrameProperties {
        step: frame.step,
        ground_state_energy: all.ground_state_energy,
        dipole_debye: all.dipole_debye,
        ..Default::default()
    };
    let path = checkpoint_properties(dir, &dipole, &elements, &frame, &[FrameProperty::Dipole])?;
    assert!(resume_properties(&path, &frame, &elements, &wanted).is_none());
    assert!(checkpoint_properties(dir, &dipole, &elements, &frame, &wanted).is_err());
    checkpoint_properties(dir, &all, &elements, &frame, &wanted)?;
    let mut reversed = wanted;
    reversed.reverse();
    let back = resume_properties(&path, &frame, &elements, &reversed).unwrap();
    assert_eq!(all, back);
    assert_eq!(
        average(&[back], 2)?.dipole_vector_debye.unwrap()[0].mean,
        1.12345677
    );
    let mut changed = frame.clone();
    changed.reference[3] += 1;
    assert!(resume_properties(&path, &changed, &elements, &wanted).is_none());
    changed = frame.clone();
    changed.spectrum[3] += 1;
    assert!(resume_properties(&path, &changed, &elements, &wanted).is_some());
    assert!(resume_properties(&path, &frame, &elements[..1], &wanted).is_none());
    assert!(resume_properties(&path, &frame, &["O".into(), "C".into()], &wanted).is_none());
    let good = fs::read_to_string(&path)?;
    fs::write(&path, "")?;
    assert!(read_frame_properties(&path).is_err());
    fs::write(&path, &good[..good.len() - 1])?;
    assert!(resume_properties(&path, &frame, &elements, &wanted).is_none());
    // Recompute the checksum independently so the parser itself must
    // catch these mutations, including a one-based index underflow.
    let data = good.split_once('\n').unwrap().1;
    for malformed in [
        data.replace("bond    1", "bond    0"),
        data.replace("atom    1", "atom    2"),
        data.replace("charge    1", "charge    9"),
        data.replace("1.12345677e0", "NaN"),
        data.lines()
            .filter(|l| !l.starts_with("# ground-state"))
            .collect::<Vec<_>>()
            .join("\n")
            + "\n",
    ] {
        assert_ne!(malformed, data);
        fs::write(
            &path,
            format!(
                "# behemoth-properties-v2 {:x}\n{malformed}",
                Sha256::digest(malformed.as_bytes())
            ),
        )?;
        assert!(read_frame_properties(&path).is_err(), "{malformed}");
    }
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn each_statistic_carries_its_own_sample_count() -> Result<()> {
    let (_, elements, mut one) = fixture();
    let two = FrameProperties {
        ground_state_energy: -7.,
        bond_orders: Some(vec![(0, 1, 0.04)]),
        ..Default::default()
    };
    let three = FrameProperties {
        ground_state_energy: -7.,
        ..Default::default()
    };
    let stats = average(&[one.clone(), two, three], 2)?;
    assert_eq!(stats.frames, 3);
    assert_eq!(stats.ground_state_energy.unwrap().samples, 3);
    assert_eq!(stats.bond_samples, 2);
    assert_eq!(stats.dipole_magnitude_debye.unwrap().samples, 1);
    assert_eq!(stats.dipole_vector_debye.as_ref().unwrap()[0].samples, 1);
    assert_eq!(stats.mulliken_charges.as_ref().unwrap()[1].samples, 1);
    assert_eq!(stats.bond_orders[0].2.samples, 2);
    assert!((stats.bond_orders[0].2.mean - (0.1234567890123 + 0.04) / 2.).abs() < 1e-14);
    let prefix = std::env::temp_dir().join(format!("behemoth-stats-{}", std::process::id()));
    let file = write_averages(prefix.to_str().unwrap(), &stats, &elements)?;
    let text = fs::read_to_string(&file)?;
    assert!(text
        .lines()
        .any(|line| line.starts_with("dipole_x_D") && line.ends_with(" 1")));
    fs::remove_file(file)?;
    one.lowdin_charges.as_mut().unwrap().pop();
    assert!(average(&[one], 2).is_err());
    assert!(average(&[], 2).is_err());
    Ok(())
}

/// A checkpoint can survive deletion or corruption of a stick file.
/// The index must never list the missing data. Re-export is sufficient.
#[test]
fn frame_index_verifies_checkpoint_exports_before_publication() -> Result<()> {
    let (frame, _, _) = fixture();
    let dir = std::env::temp_dir().join(format!("behemoth-index-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let dir = dir.to_str().unwrap();
    let mut checkpoint = SpectraCheckpoint::new("x.xyz", 0, 1);
    let spectrum = FrameSpectrum {
        step: frame.step,
        ground_state_energy: -123.4,
        excitation_ev: vec![4.],
        oscillator_strengths: vec![0.001],
    };
    checkpoint.record(&frame, &spectrum)?;
    let spectra = [checkpoint.completed(&frame).unwrap()];
    assert!(write_frame_index(dir, &spectra).is_err());
    let path = write_frame_spectrum(dir, &spectra[0], 0)?;
    fs::write(&path, "# incomplete")?;
    assert!(write_frame_index(dir, &spectra).is_err());
    write_frame_spectrum(dir, &spectra[0], 0)?;
    let index = write_frame_index(dir, &spectra)?;
    assert!(fs::read_to_string(index)?.contains("frame_00000042.dat"));
    fs::remove_dir_all(dir)?;
    Ok(())
}
