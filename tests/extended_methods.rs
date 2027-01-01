//! End-to-end numerical regressions for the extended input driver.
//! Each job uses one distributed input, its own work directory, and values
//! from an independent run of the reference executable at the same geometry.
//! Comparisons use chemical observables, never the number of SCF iterations.
use anyhow::{ensure, Context, Result};
use std::path::{Path, PathBuf};
use std::{fs, process::Command};

struct Work(PathBuf);
impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run(name: &str) -> Result<String> {
    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("examples")
        .join(format!("{name}.inp"));
    let stem = source.file_stem().unwrap().to_string_lossy();
    let path = std::env::temp_dir().join(format!("behemoth-{}-{stem}", std::process::id()));
    fs::create_dir(&path)?;
    let dir = Work(path);
    let input = fs::read_to_string(&source)?;
    for xyz in input.lines().filter_map(|s| s.strip_prefix("xyzfile = ")) {
        let xyz = xyz.trim();
        ensure!(
            Path::new(xyz).components().count() == 1 && xyz.ends_with(".xyz"),
            "unexpected sibling path"
        );
        fs::copy(source.with_file_name(xyz), dir.0.join(xyz))?;
    }
    fs::write(dir.0.join("input.inp"), input)?;
    let output = Command::new(env!("CARGO_BIN_EXE_behemoth"))
        .arg("input.inp")
        .current_dir(&dir.0)
        .env("OMP_NUM_THREADS", "1")
        .env("OPENBLAS_NUM_THREADS", "1")
        .output()?;
    ensure!(
        output.status.success(),
        "{name} failed\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(String::from_utf8(output.stdout)?
        .lines()
        .map(|s| s.split_whitespace().collect::<Vec<_>>().join(" "))
        .collect::<Vec<_>>()
        .join("\n"))
}

/// Match a unique row prefix and a zero-indexed column in the whole row.
fn check(name: &str, tests: &[(&str, usize, f64, f64)]) -> Result<()> {
    let out = run(name)?;
    for &(prefix, col, reference, tolerance) in tests {
        let mut rows = out.lines().filter(|row| row.starts_with(prefix));
        let row = rows
            .next()
            .with_context(|| format!("{name} has no row starting with {prefix:?}"))?;
        ensure!(rows.next().is_none(), "{name} has ambiguous row {prefix:?}");
        let got = row
            .split_whitespace()
            .nth(col)
            .with_context(|| format!("{name} missing column {col} in {row}"))?
            .parse::<f64>()?;
        ensure!(
            (got - reference).abs() <= tolerance,
            "{name} in {row}, column {col} is {got}, expected {reference} within {tolerance}"
        );
    }
    Ok(())
}

#[test]
fn active_space_energies_in_hartree() -> Result<()> {
    check(
        "multireference/h2_rhf_casci_minimal",
        &[("Total CASCI energy:", 3, -1.137275945269, 1e-8)],
    )?;
    check(
        "multireference/water_sa_casscf",
        &[("total energy ", 2, -74.7546449251, 1e-7)],
    )?;
    check(
        "multireference/lih_pccd",
        &[("Total pCCD energy ", 3, -7.8820966160, 1e-8)],
    )?;
    // The valence cc-pVDZ examples freeze both nitrogen 1s orbitals after CASSCF.
    check(
        "multireference/n2_casscf_ac",
        &[
            ("E_corr(AC0) ", 1, -0.1509412836, 2e-7),
            ("E_corr(ACn) ", 1, -0.1550787666, 2e-7),
            ("E_corr(AC1n) ", 1, -0.1583344100, 2e-7),
        ],
    )?;
    check(
        "multireference/n2_casscf_ffac0",
        &[("E_corr(ffAC0) ", 1, -0.1541255268, 2e-7)],
    )?;
    for (name, total) in [("nevpt2", -109.2419423498), ("pc_nevpt2", -109.2431149400)] {
        let output = run(&format!("multireference/n2_casscf_{name}"))?;
        let (_, table) = output
            .split_once(
                "root E(CASSCF)/Eh E(2)/Eh E(total)/Eh dE(CASSCF)/eV dE(NEVPT2)/eV wall/s\n",
            )
            .context("missing NEVPT2 summary")?;
        let energy = table
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(3))
            .context("missing NEVPT2 total energy")?
            .parse::<f64>()?;
        ensure!(
            (energy - total).abs() < 2e-7,
            "{name} found {energy}, expected {total}"
        );
    }
    Ok(())
}

#[test]
fn wavefunction_roots_and_gradients_in_atomic_units() -> Result<()> {
    for (name, label, energy, gz) in [
        (
            "water_eom_ccsd_gradient",
            "EOM-CCSD",
            -74.551725057843,
            0.2063393831,
        ),
        (
            "lih_ri_cc2_gradient",
            "RI-CC2",
            -7.857792321093,
            0.0240780148,
        ),
        (
            "lih_ri_scs_adc2",
            "RI-SCS-ADC(2)",
            -7.864006960880,
            0.0249521536,
        ),
    ] {
        check(
            &format!("excited_states/{name}"),
            &[
                (&format!("{label} total energy "), 3, energy, 2e-7),
                ("atom 1 ", 4, gz, 3e-6),
            ],
        )?;
    }
    check(
        "excited_states/water_adc2_triplet",
        &[("ADC(2) total energy ", 3, -74.590294946759, 2e-7)],
    )?;
    check(
        "excited_states/water_eom_ccsd_star",
        &[("EOM-CCSD* total energy ", 3, -74.551135759006, 2e-7)],
    )?;
    // A curvature test at the supplied geometry, with signed frequencies
    // in inverse centimetres. It is not a minimum or a spectral assignment.
    check(
        "excited_states/water_cc2_freq",
        &[("6 0 -", 2, -7152.42, 0.1), ("8 2 ", 2, 5330.62, 0.1)],
    )
}

#[test]
fn static_gw_and_direct_rpa() -> Result<()> {
    // QP gaps and neutral roots in eV. Compare both spin blocks separately.
    check(
        "gw/water_g0w0",
        &[("Fundamental gap reference ", 6, 25.432134, 1e-5)],
    )?;
    check(
        "gw/water_qsgw_bse",
        &[("1 T1 ", 2, 10.67019, 3e-5), ("2 S1 ", 2, 12.77303, 3e-5)],
    )?;
    // Rotations within a Pi subspace can change the displayed MO percentages.
    // Test the energies of both partners and the fundamentals instead.
    check(
        "gw/lih_evgw_mp2",
        &[
            ("Fundamental gap reference ", 3, 3.622860, 1e-5),
            ("Fundamental gap reference ", 6, 8.945111, 1e-5),
            ("1 T1 ", 2, 2.57203, 3e-5),
            ("2 S1 ", 2, 3.82122, 3e-5),
            ("3 T2 ", 2, 4.24185, 3e-5),
            ("4 T3 ", 2, 4.24185, 3e-5),
            ("5 S2 ", 2, 5.33346, 3e-5),
            ("6 S3 ", 2, 5.33346, 3e-5),
        ],
    )?;
    // The GW window excludes oxygen 1s, as selected by the default chemical core.
    check(
        "gw/water_bse_dynamical",
        &[
            ("1 S1 ", 2, 8.43647, 3e-5),
            ("1 8.", 2, 8.31843, 3e-5),
            ("1 8.", 3, -0.11803, 3e-5),
        ],
    )?;
    check(
        "gw/lih_g0w0_bse_tda_gradient",
        &[
            ("Omega (BSE root 1) ", 4, 0.1427910616, 2e-7),
            ("atom 1 ", 4, 0.0246581263, 3e-6),
        ],
    )?;
    // Correlation and total gradients in atomic units.
    check(
        "gw/water_drpa_acfd",
        &[("dRPA total energy ", 3, -76.187843298, 1e-7)],
    )?;
    check(
        "gw/water_drpa_acfd_gradient",
        &[
            ("total -", 1, -76.1878432978, 1e-7),
            ("atom 1 ", 2, 0.0175271508, 2e-6),
        ],
    )
}

/// Frozen-core RHF/def2-SVP water. Values are from separate runs of the
/// parent program with the shipped geometry. The two ACFD contractions
/// and the plasmon sum have distinct spin weights. Energies are in Eh.
#[test]
fn particle_hole_exchange_and_galitskii_migdal() -> Result<()> {
    for (name, correlation, total) in [
        ("water_phrpax", -0.304892007, -76.265648013),
        ("water_phrpax_acfd", -0.181854474, -76.142610479),
        (
            "water_phrpax_acfd_antisymmetrized",
            -0.272091930,
            -76.232847935,
        ),
    ] {
        check(
            &format!("gw/{name}"),
            &[
                ("phRPAx correlation ", 2, correlation, 1e-7),
                ("phRPAx total energy -", 3, total, 1e-7),
            ],
        )?;
    }
    check(
        "gw/water_galmig_g0wc",
        &[
            ("GalMig correlation ", 2, -0.406571648, 1e-7),
            ("GalMig total energy -", 3, -76.367327653, 1e-7),
        ],
    )?;
    check(
        "gw/water_galmig_phrpax",
        &[
            ("GalMig-phRPAx correlation ", 2, -0.481207499, 1e-7),
            ("GalMig-phRPAx total energy -", 3, -76.441963504, 1e-7),
        ],
    )?;
    // The energy-sorted table mixes triplets and singlets. Excitations in eV.
    check(
        "gw/water_phrpax_spectrum",
        &[("1 T1 ", 2, 8.34691, 2e-5), ("2 S1 ", 2, 9.30422, 2e-5)],
    )
}

#[test]
#[cfg(feature = "libxc")]
fn response_roots_dipoles_and_forces() -> Result<()> {
    check(
        "gw/water_evgw_bse",
        &[("1 T1 ", 2, 10.60176, 3e-5), ("2 S1 ", 2, 12.64776, 3e-5)],
    )?;
    check(
        "gw/water_qsgw_cbse",
        &[("1 T1 ", 2, 7.83198, 3e-5), ("2 S1 ", 2, 8.52000, 3e-5)],
    )?;
    check(
        "gw/water_c6",
        &[
            ("0.000000000e0 ", 7, 2.2502990815, 2e-6),
            ("Isotropic C6(A,A) = ", 3, 3.2495805540, 2e-6),
        ],
    )?;
    for (name, omega, gx) in [
        ("water_g0w0_bse_gradient", 0.3526128203, 0.2879245065),
        ("water_evgw_cbse_triplet", 0.4003760254, 0.2530221723),
    ] {
        check(
            &format!("gw/{name}"),
            &[
                ("Omega (BSE root 1) ", 4, omega, 2e-7),
                ("atom 1 ", 2, gx, 3e-6),
            ],
        )?;
    }
    Ok(())
}

#[cfg(feature = "libxc")]
#[test]
fn vertical_double_hybrid_components_in_ev() -> Result<()> {
    for (name, expected) in [
        (
            "lih_td_b2plyp",
            [3.75439366, -0.41788531, 0.18054532, 3.51705368],
        ),
        (
            "lih_tda_b2plyp_triplet",
            [2.90362998, -0.15948010, 0.17949239, 2.92364227],
        ),
    ] {
        let output = run(&format!("excited_states/{name}"))?;
        let (_, table) = output
            .split_once("Root Parent Direct U Indirect T Corrected Total E_I\n")
            .context("missing vertical correction table")?;
        let values = table
            .lines()
            .next()
            .context("missing first root")?
            .split_whitespace()
            .skip(1)
            .take(4)
            .map(str::parse::<f64>)
            .collect::<Result<Vec<_>, _>>()?;
        ensure!(values.len() == 4, "incomplete first-root row");
        for (i, (a, b)) in values.iter().zip(expected).enumerate() {
            ensure!(
                (a - b).abs() < 2e-6,
                "{name} component {i} is {a}, expected {b}"
            );
        }
    }
    Ok(())
}

#[test]
fn seeded_microcanonical_trajectory_energy_in_hartree() -> Result<()> {
    check(
        "dynamics/water_hf_nve",
        &[
            ("MD step 0 ", 8, -74.95834227, 2e-7),
            ("MD step 4 ", 8, -74.95836484, 2e-7),
        ],
    )?;
    #[cfg(feature = "libxc")]
    check(
        "dynamics/water_rks_nve",
        &[
            ("MD step 0 ", 8, -76.26962030, 2e-7),
            ("MD step 4 ", 8, -76.26962509, 2e-7),
        ],
    )?;
    Ok(())
}

/// The crossed-gradient command has a different band model from Vibronic.
/// Both should use electronic force constants whenever they are available.
#[cfg(feature = "libxc")]
#[test]
fn emission_uses_two_analytical_hessians_unless_overridden() -> Result<()> {
    let source = include_str!("../examples/spectroscopy/lih_bands.inp");
    let (electronic, _) = source.split_once("@adiabatic").context("LiH input")?;
    let mut origins = Vec::new();
    for mode in ["auto", "full"] {
        let label = format!("behemoth-{}-emission-{mode}", std::process::id());
        let path = std::env::temp_dir().join(label);
        fs::create_dir(&path)?;
        let work = Work(path);
        let input = electronic.replace(
            "todo = Vibronic",
            &format!(
                "todo = Emission
hessian_method = {mode}"
            ),
        );
        fs::write(work.0.join("lih.inp"), input)?;
        let output = Command::new(env!("CARGO_BIN_EXE_behemoth"))
            .arg("lih.inp")
            .current_dir(&work.0)
            .env("OMP_NUM_THREADS", "1")
            .env("OPENBLAS_NUM_THREADS", "1")
            .output()?;
        let text = String::from_utf8(output.stdout)?;
        ensure!(
            output.status.success(),
            "{mode} failed\n{text}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            text.contains("analytical ground-state Hessian"),
            mode == "auto"
        );
        assert_eq!(
            text.contains("analytical excited-state Hessian"),
            mode == "auto"
        );
        assert_eq!(
            text.contains("numerical Hessians requested"),
            mode == "full"
        );
        let mut bands = Vec::new();
        for name in ["absorption_band.dat", "emission_band.dat"] {
            let profile = fs::read_to_string(work.0.join(name))?;
            let first = profile
                .lines()
                .find(|line| !line.starts_with('#'))
                .context("empty band")?;
            let start: f64 = first
                .split_whitespace()
                .next()
                .context("missing origin")?
                .parse()?;
            ensure!(
                (start - 3.55335).abs() < 0.0002,
                "unexpected origin {start} eV"
            );
            bands.push(start);
        }
        assert_eq!(bands[0], bands[1]);
        origins.push(bands[0]);
    }
    assert!((origins[0] - origins[1]).abs() < 0.0001);
    Ok(())
}
