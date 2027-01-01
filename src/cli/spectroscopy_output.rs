//! Spectroscopy files are produced only by the executable. Every output is
//! checked before starting the job and independently opened with create_new.
use super::new_file;
use anyhow::{Context, Result};
use behemoth::engine::{
    BandSolver, Calculation, OpticalBand, SpectroscopicSurface, SpectroscopyResult, SpinChannel,
    StokesLine, Task, VibrationalAnalysis, VibronicReplay,
};
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;

const GROUND: &str = "adiabatic_ground.xyz";
const EXCITED: &str = "adiabatic_excited.xyz";
const RAMAN_GROUND: &str = "raman_ground.xyz";
const RAMAN: &str = "raman.dat";
const RESONANCE: &str = "resonance_raman.dat";
const BANDS: [&str; 2] = ["absorption_band.dat", "emission_band.dat"];
const PROFILES: [&str; 2] = ["absorption_profile.dat", "emission_profile.dat"];

pub(super) fn files(job: &Calculation) -> Vec<&'static str> {
    if !job.task.is_spectroscopy() {
        return vec![];
    }
    if job.task == Task::Raman {
        return vec![RAMAN_GROUND, RAMAN];
    }
    let mut paths = vec![GROUND, EXCITED];
    let o = job.spectroscopy_options();
    if o.vibrations == VibrationalAnalysis::Bands {
        if o.solver != BandSolver::Correlation {
            paths.extend(BANDS)
        }
        if o.solver != BandSolver::Sticks {
            paths.extend(PROFILES)
        }
        if !o.laser_ev.is_empty() {
            paths.push(RESONANCE)
        }
        if o.static_raman {
            paths.push(RAMAN)
        }
    }
    paths
}

fn table(name: &str) -> Result<BufWriter<File>> {
    table_in(Path::new("."), name)
}

fn table_in(dir: &Path, name: &str) -> Result<BufWriter<File>> {
    Ok(BufWriter::new(
        OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(dir.join(name))
            .with_context(|| format!("cannot create {name}, use a fresh directory"))?,
    ))
}

fn surface(s: &SpectroscopicSurface, name: &str, label: &str) -> Result<()> {
    let source = if s.optimized { "optimized" } else { "input" };
    let title = format!("{label} ({source}) E = {:.14} Eh", s.energy_hartree);
    new_file(Path::new(name), s.geometry.to_xyz(&title).as_bytes())?;
    println!(
        "{title}    max |force| {:.3e} Eh/bohr    {name}",
        s.max_force_hartree_per_bohr
    );
    if let Some(z) = s.zero_point_hartree {
        println!(
            "  Harmonic ZPE {z:.10} Eh    {}",
            s.hessian_kind.as_deref().unwrap_or("")
        );
        println!("  Mode  Frequency (cm^-1)");
        for (i, f) in s.frequencies_cm1.iter().enumerate() {
            println!("  {:4}  {:12.5}", i + 1, f)
        }
    }
    Ok(())
}

fn optical(dir: &Path, b: &OpticalBand, idx: usize, write_sticks: bool) -> Result<()> {
    let unit = ["oscillator_strength", "Einstein_A_s-1"][idx];
    let name = BANDS[idx];
    if let Some(sum) = b.sum.as_ref().filter(|_| write_sticks) {
        let mut file = table_in(dir, name)?;
        writeln!(file,"# photon_eV   {unit}   FC_probability   line_strength_au   Condon_au   HT_au   interference_au   final_quanta(one-based,0=vacuum)")?;
        for s in &b.sticks {
            let l = &s.optical;
            write!(
                file,
                "{:.10} {:.11e} {:.11e} {:.11e} {:.11e} {:.11e} {:.11e} ",
                l.energy * 27.211_386_245_988,
                l.observable,
                l.fc,
                l.strength,
                l.condon,
                l.ht,
                l.interference
            )?;
            if s.final_quanta.is_empty() {
                write!(file, "0")?
            }
            for (i, k) in s.final_quanta.iter().enumerate() {
                if i > 0 {
                    write!(file, ",")?
                }
                write!(file, "{k}")?;
            }
            writeln!(file)?;
        }
        file.flush()?;
        println!(
            "{name}    {} open lines    sum {unit} = {:.9e}",
            b.sticks.len(),
            sum.observable
        );
        println!(
            "  Dipole strength (au)    retained {:.8e}    closure {:.8e}",
            sum.dipole_squared, sum.closure
        );
        if let Some(x) = sum.missing_rate_bound {
            println!("  Upper bound on omitted emission (s^-1) {x:.6e}")
        }
        if let Some(x) = sum.complete_oscillator_strength {
            println!("  Infinite-ladder oscillator strength {x:.8e}")
        }
    }
    if let Some(p) = &b.profile {
        let name = PROFILES[idx];
        let mut file = table_in(dir, name)?;
        writeln!(
            file,
            "# photon_cm-1   dipole_squared_au_per_cm-1   {unit}_per_cm-1"
        )?;
        for [f, d, a] in &p.samples {
            writeln!(file, "{f:.10} {d:.11e} {a:.11e}")?;
        }
        file.flush()?;
        println!(
            "{name}    {} positive bins    integral {unit} = {:.9e}",
            p.samples.len(),
            p.profile_integral
        );
    }
    Ok(())
}

pub(super) fn display(s: &SpectroscopyResult) -> Result<()> {
    println!("\nSpectroscopy");
    surface(
        &s.ground,
        if s.excited.is_some() {
            GROUND
        } else {
            RAMAN_GROUND
        },
        "Ground state",
    )?;
    if let Some(e) = &s.excited {
        let triplet = s.channel == Some(SpinChannel::Triplet);
        surface(
            e,
            EXCITED,
            if triplet {
                "Triplet state"
            } else {
                "Excited state"
            },
        )?;
        if triplet {
            println!("Spin-free singlet to triplet. Electric oscillator strengths and emission rates vanish.");
            if s.duschinsky.is_some() {
                println!("The FC_probability columns give vibrational overlap probabilities only.");
            }
        }
        for (name, value) in [
            (
                if triplet {
                    "Vertical gap at R0"
                } else {
                    "Vertical absorption"
                },
                s.vertical_absorption_ev,
            ),
            ("Excited-state relaxation", s.excited_relaxation_ev),
            ("Adiabatic electronic gap", s.adiabatic_ev),
            ("Ground-state deformation", s.ground_deformation_ev),
            (
                if triplet {
                    "Vertical gap at RI"
                } else {
                    "Vertical emission"
                },
                s.vertical_emission_ev,
            ),
            ("Harmonic 0-0 transition", s.zero_zero_ev),
        ] {
            if let Some(x) = value {
                println!("{name:28} {x:13.8} eV");
            }
        }
        if let Some(x) = s.final_overlap {
            println!("Final state overlap {x:.8}");
        }
    }
    if let Some(d) = &s.duschinsky {
        println!(
            "Duschinsky transformation    {} modes    0-0 Franck-Condon factor {:.9e}",
            d.matrix.len(),
            d.origin_fc
        );
        if s.absorption
            .as_ref()
            .is_some_and(|b| b.derivatives_au.is_some())
        {
            println!("Herzberg-Teller transition moments included");
        }
    }
    if let Some(b) = &s.absorption {
        optical(Path::new("."), b, 0, true)?
    }
    if let Some(b) = &s.emission {
        optical(Path::new("."), b, 1, true)?
    }
    if !s.static_raman.is_empty() {
        let mut f = table(RAMAN)?;
        writeln!(
            f,
            "# mode  shift_cm-1  activity_angstrom4_amu  depolarization  activity_au"
        )?;
        for (i, r) in s.static_raman.iter().enumerate() {
            writeln!(
                f,
                "{} {:.7} {:.11e} {:.9} {:.11e}",
                i + 1,
                r.frequency_cm1,
                r.activity_angstrom4_amu,
                r.depolarisation_ratio,
                r.activity_au
            )?;
        }
        f.flush()?;
        println!(
            "{RAMAN}    {} static Raman activities (angstrom^4/amu)",
            s.static_raman.len()
        );
    }
    if s.intermediate_coverage.is_some() {
        resonance(Path::new("."), &s.resonance_raman)?;
    }
    Ok(())
}

fn resonance(dir: &Path, lines: &[StokesLine]) -> Result<()> {
    let mut f = table_in(dir, RESONANCE)?;
    writeln!(f,"# laser_eV   ground_mode   shift_cm-1   scattered_eV   total_rel   parallel_rel   perpendicular_rel   Condon_rel   abs_truncation_bound_rel")?;
    for r in lines {
        writeln!(
            f,
            "{:.9} {} {:.7} {:.10} {:.11e} {:.11e} {:.11e} {:.11e} {:.11e}",
            r.laser_ev,
            r.mode,
            r.shift_cm1,
            r.scattered_ev,
            r.total,
            r.parallel,
            r.perpendicular,
            r.condon,
            r.truncation_bound
        )?;
    }
    f.flush()?;
    println!(
        "{RESONANCE}    {} fundamental Stokes lines (relative intensity)",
        lines.len()
    );
    Ok(())
}

/// A replay consumes one immutable archive and writes only spectral files.
/// Require an empty output directory and exclusive file creation. Commit the
/// completion manifest last, after all profile and summary data are flushed.
pub(crate) fn replay(path: &str, check: bool) -> Result<()> {
    let job = VibronicReplay::from_file(path)?;
    if check {
        println!("Valid harmonic archive and replay settings");
        return Ok(());
    }
    let dir = &job.directory;
    if dir.try_exists()? {
        anyhow::ensure!(
            dir.is_dir() && dir.read_dir()?.next().is_none(),
            "choose a separate empty replay directory. {} is occupied",
            dir.display()
        );
    }
    let r = job.run()?;
    std::fs::create_dir_all(dir)?;
    println!(
        "Harmonic replay of {}  {:?}  0-0 energy {:.8} eV  FC(0,0) {:.9e}",
        r.method, r.channel, r.zero_zero_ev, r.origin_fc
    );
    if r.channel == SpinChannel::Triplet {
        println!("Only vibrational overlap probabilities are nonzero for spin-free triplets.");
    }
    optical(dir, &r.absorption, 0, r.write_sticks)?;
    optical(dir, &r.emission, 1, r.write_sticks)?;
    if r.intermediate_coverage.is_some() {
        resonance(dir, &r.resonance_raman)?;
    }
    for warning in &r.warnings {
        eprintln!("Warning: {warning}");
    }
    let mut report = table_in(dir, "spectrum.json")?;
    serde_json::to_writer_pretty(&mut report, &r)?;
    crate::advanced::records::collect(|out| {
        out.insert("spectroscopy".into(), serde_json::json!(r));
    });
    report.flush()?;
    let mut outputs = vec!["spectrum.json"];
    if r.absorption.profile.is_some() {
        outputs.extend(PROFILES);
    }
    if r.write_sticks {
        outputs.extend(BANDS);
    }
    if r.intermediate_coverage.is_some() {
        outputs.push(RESONANCE);
    }
    let mut manifest = table_in(dir, "spectrum_status.json")?;
    serde_json::to_writer_pretty(
        &mut manifest,
        &serde_json::json!({
            "task": "spectrum",
            "status": "complete",
            "error": null,
            "outputs": outputs
        }),
    )?;
    manifest.flush()?;
    println!("Wrote {}", dir.join("spectrum.json").display());
    Ok(())
}
