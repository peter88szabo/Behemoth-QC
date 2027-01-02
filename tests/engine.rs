//! Public job API checks. These call the same library used by a GUI client.
use anyhow::{ensure, Result};
use behemoth::engine::{Calculation, Method, Spin, Task};

const WATER: &str = include_str!("../examples/hf/water.xyz");

fn water(method: Method) -> Calculation {
    let mut job = Calculation::new(method, "def2-svp", WATER);
    job.control.threads = 2;
    job.control.verbosity = 0;
    job
}

#[test]
fn scf_block_controls_the_reference_build() -> Result<()> {
    let water = include_str!("../examples/hf/water_hf_direct_scf.inp");
    let (base, _) = water.split_once("@scf").unwrap();
    let job =
        |lines: &str| Calculation::from_text(&format!("{base}@scf\n{lines}\nend\n"), "water.inp");
    let direct = Calculation::from_text(water, "water.inp")?;
    assert!(direct.control.direct);
    assert_eq!(direct.control.max_iterations, Some(150));
    assert_eq!(direct.control.ri_jk, None);
    let plain = job("  direct_scf = plain")?;
    assert!(plain.control.direct);
    assert_eq!(plain.control.ri_jk, Some(false));
    let stored = job("  direct_scf = false")?;
    assert!(!stored.control.direct);
    let reference = stored.run()?.energy_hartree;
    for candidate in [plain, direct] {
        assert!((candidate.run()?.energy_hartree - reference).abs() < 1e-10);
    }

    let fitted = job("  rijk = true\n  jk_basis = def2-universal-jkfit")?;
    assert_eq!(fitted.control.ri_jk, Some(true));
    assert_eq!(
        fitted.control.jk_basis.as_deref(),
        Some("def2-universal-jkfit")
    );
    let automatic = job("  jk_basis = auto")?;
    assert_eq!(automatic.control.ri_jk, Some(true));
    assert!(automatic.control.jk_basis.is_none());
    automatic.validate()?;
    assert_eq!(job("  two_electron = exact")?.control.ri_jk, Some(false));
    assert!(job("  rijk = true\n  norijk = true").is_err());
    assert!(job("  direct_scf = plain\n  rijk = true").is_err());
    assert!(job("  direct_scf = invalid").is_err());
    assert!(job("  direct_scf = true\n  direct_scf = false").is_err());
    Ok(())
}

/// Read the published input through the public driver. Kr has 26 explicit
/// electrons after the ECP and eight explicit chemical-core electrons.
/// A six-electron release and an absolute count of one frozen pair must
/// give the same total energy in hartree and the same count in JSON.
#[cfg(feature = "libecpint")]
#[test]
fn frozen_core_electron_release_matches_the_absolute_pair_count() -> Result<()> {
    let source = include_str!("../examples/pt2/kr_mp2_outer_core.inp");
    let job = |value: &str| {
        Calculation::from_text(
            &source.replace("unfreeze(6e)", value),
            "kr_mp2_outer_core.inp",
        )
    };
    let released = job("unfreeze(6e)")?.run()?;
    let absolute = job("1")?.run()?;
    assert_eq!(released.electrons, 26);
    assert_eq!(released.frozen_occupied_orbitals, Some(1));
    assert_eq!(absolute.frozen_occupied_orbitals, Some(1));
    assert_eq!(
        serde_json::to_value(&released)?["frozen_occupied_orbitals"],
        1
    );
    assert!((released.energy_hartree - absolute.energy_hartree).abs() < 1e-10);
    // Odd counts fail during parsing. ECP removal is checked once the
    // molecule and basis have been resolved, before any SCF work starts.
    assert!(job("unfreeze(3e)").is_err());
    assert!(job("unfreeze(10e)")?.validate().is_err());
    Ok(())
}

#[test]
fn single_point_reports_observables_and_scf_convergence() -> Result<()> {
    let mut job = water(Method::HartreeFock);
    job.control.orbitals = true;
    job.control.dipole = true;
    let r = job.run()?;
    assert_eq!(r.spin, Spin::Restricted);
    assert_eq!(r.electrons, 10);
    assert_eq!(r.geometry.symbols, ["O", "H", "H"]);
    assert!(r.scf_cycles.is_some_and(|n| n > 0));
    assert!((r.energy_hartree + 75.960756005745).abs() < 5e-8);
    assert!(r.dipole_au.unwrap()[0].abs() > 0.1);
    assert_eq!(r.orbitals[0].occupied, 5);
    assert_eq!(
        r.orbitals[0].coefficients.len(),
        r.orbitals[0].energies_hartree.len()
    );
    let json = serde_json::to_value(&r)?;
    assert_eq!(
        json["geometry"]["coordinates_bohr"]
            .as_array()
            .unwrap()
            .len(),
        3
    );
    assert!(json["energy_hartree"].is_number());
    Ok(())
}

#[test]
fn invalid_scientific_requests_fail_before_scf() {
    for geom in [
        "Xx 0 0 0",
        "O 0 nan 1",
        "\
H 0 0 0
H 0 0 0",
        "H 1 0",
        "",
    ] {
        let c = Calculation::new(Method::HartreeFock, "def2-SVP", geom);
        assert!(c.validate().is_err(), "unexpectedly valid {geom:?}");
    }
    let mut job = water(Method::HartreeFock);
    job.multiplicity = 2;
    assert!(job.validate().is_err());
    job.multiplicity = 1;
    job.control.ri_jk = Some(true);
    job.control.direct = true;
    assert!(job.validate().is_err());
    job.control.direct = false;
    job.control.threads = 0;
    assert!(job.validate().is_err());
}

#[test]
fn correlation_and_scf_fits_are_independent() -> Result<()> {
    for jk in [false, true] {
        for fitted in [false, true] {
            let mut j = water(Method::Mp2 { fitted });
            j.control.ri_jk = Some(jk);
            let r = j.run()?;
            assert!(r.reference_energy_hartree.unwrap() > r.energy_hartree);
            assert_eq!(r.jk_basis.is_some(), jk);
            assert_eq!(r.correlation_basis.is_some(), fitted);
        }
    }
    Ok(())
}

/// Displace the Cartesian coordinate in bohr and use the engine's XYZ
/// writer. This round trip uses exactly the length convention of its reader.
fn displaced_job(
    job: &Calculation,
    geometry: &behemoth::engine::Geometry,
    column: usize,
    delta_bohr: f64,
    task: Task,
) -> Calculation {
    let mut displaced = geometry.clone();
    displaced.coordinates_bohr[column / 3][column % 3] += delta_bohr;
    let mut probe = job.clone();
    probe.task = task;
    probe.xyz = displaced.to_xyz("Cartesian derivative check");
    probe
}

/// Differentiate energies along all nine nuclear coordinates independently
/// of the gradient driver. Only the correlation fit changes inside the loop.
#[test]
fn fitted_scf_mp2_gradient_follows_the_requested_energy() -> Result<()> {
    let h = 2e-4;
    for fitted in [false, true] {
        let mut job = water(Method::Mp2 { fitted });
        job.control.ri_jk = Some(true);
        job.control.energy_tolerance = Some(1e-11);
        job.control.density_tolerance = Some(1e-9);
        job.task = Task::Gradient;
        let result = job.run()?;
        let g = result.gradient_hartree_per_bohr.unwrap();
        for (i, &actual) in g.as_flattened().iter().enumerate() {
            let energy = |d| -> Result<f64> {
                Ok(displaced_job(&job, &result.geometry, i, d, Task::Energy)
                    .run()?
                    .energy_hartree)
            };
            let fd = (energy(h)? - energy(-h)?) / (2. * h);
            ensure!(
                (actual - fd).abs() < 2e-6,
                "fit={fitted}, component {i}, gradient {actual}, finite difference {fd}"
            );
        }
        for i in 0..3 {
            assert!(g.iter().map(|x| x[i]).sum::<f64>().abs() < 1e-7);
        }
    }
    Ok(())
}

#[test]
#[cfg(feature = "libxc")]
fn dft_fit_can_be_disabled_and_is_reported() -> Result<()> {
    let mut job = water(Method::functional("PBE")?);
    let fitted = job.run()?;
    assert!(fitted.jk_basis.is_some());
    assert!(fitted.grid_points.is_some_and(|n| n > 0));
    job.control.ri_jk = Some(false);
    let exact = job.run()?;
    assert!(exact.jk_basis.is_none());
    assert!((exact.energy_hartree - fitted.energy_hartree).abs() < 5e-4);
    Ok(())
}

#[test]
fn closed_shell_frequency_job_removes_rigid_modes() -> Result<()> {
    let mut job = water(Method::HartreeFock);
    job.task = Task::Frequencies;
    job.control.thermochemistry = true;
    let result = job.run()?;
    let v = result.vibrations.unwrap();
    assert_eq!(v.frequencies_cm1.len(), 3);
    assert!(v.frequencies_cm1.iter().all(|&x| x > 500.));
    assert!(v.zero_point_hartree > 0.01);
    assert!(v.thermochemistry.unwrap().entropy_j_mol_k > 0.);
    let h = result.hessian_hartree_per_bohr2.unwrap();
    assert_eq!(h.len(), 9);
    for (i, row) in h.iter().enumerate() {
        for (j, &x) in row.iter().enumerate() {
            assert!((x - h[j][i]).abs() < 1e-8);
        }
    }
    Ok(())
}

#[test]
#[cfg(feature = "libxc")]
fn requested_derivative_order_is_checked_for_the_actual_functional() -> Result<()> {
    use behemoth::engine::Excitations;
    let mut job = water(Method::functional("r2scan")?);
    job.task = Task::Hessian;
    job.validate()?;
    job.excitations = Some(Excitations {
        roots: 2,
        target: Some(1),
        tda: true,
        ..Default::default()
    });
    job.task = Task::Energy;
    job.validate()?;
    job.task = Task::Gradient;
    // The projected meta-GGA response supplies the third derivative.
    job.validate()?;
    // The corresponding screened exchange kernel has no KXC.
    job.method = Method::functional("HSE06")?;
    let e = job.validate().unwrap_err().to_string();
    assert!(e.contains("KXC"), "{e}");
    job.method = Method::functional("PBE0")?;
    job.validate()?;
    Ok(())
}

#[test]
#[cfg(feature = "libxc")]
fn advertised_common_names_validate_on_water() -> Result<()> {
    let labels = Method::named_functionals();
    for keyword in [
        "pbe0",
        "b3lyp",
        "B2PLYP",
        "cam-b3lyp",
        "b97-2",
        "pbe50",
        "m05",
        "wb2plyp",
        "hf-3c",
    ] {
        assert!(labels.contains(&keyword), "missing {keyword}");
    }
    for label in labels {
        let mut job = water(Method::functional(label)?);
        if label.ends_with("-3c") {
            job.basis.clear();
        }
        let result = job.validate();
        ensure!(result.is_ok(), "invalid name {label}: {result:?}");
    }
    Ok(())
}

/// Check the public parser, metadata and post-SCF dispatch on one
/// open-shell example. All three tasks must describe the same energy
/// surface for either perturbative interaction, in hartree and bohr.
#[test]
fn uhf_rijk_mp2_and_ri_ump2_from_input() -> Result<()> {
    let source = include_str!("../examples/pt2/nh2_rijk_ri_ump2_gradient.inp");
    for fit_pairs in [false, true] {
        let input = if fit_pairs {
            source.to_string()
        } else {
            source
                .replace("RI-MP2", "MP2")
                .replace("auxbasis = cc-pvdz-rifit\n", "")
        };
        let mut job = Calculation::from_text(&input, "nh2.inp")?;
        assert!(matches!(job.method, Method::Mp2 { fitted } if fitted == fit_pairs));
        assert_eq!(job.control.ri_jk, Some(true));
        job.control.verbosity = 0;
        let g = job.run()?;
        assert!(g.jk_basis.is_some());
        assert_eq!(g.correlation_basis.is_some(), fit_pairs);
        assert_eq!(g.frozen_occupied_orbitals, Some(1));
        assert!(g.gradient_hartree_per_bohr.is_some());
        job.task = Task::Energy;
        let e = job.run()?;
        assert!((e.energy_hartree - g.energy_hartree).abs() < 1e-9);
        job.task = Task::Hessian;
        let h = job.run()?;
        assert!((e.energy_hartree - h.energy_hartree).abs() < 1e-9);
        assert!(h
            .hessian_kind
            .as_deref()
            .unwrap_or("")
            .to_ascii_lowercase()
            .contains("analyt"));
        assert_eq!(h.hessian_hartree_per_bohr2.unwrap().len(), 9);
    }
    Ok(())
}

/// Check the complete, unprojected 9×9 Cartesian force constant matrix
/// (hartree/bohr²) including off-diagonal elements for both PT2 routes.
#[test]
fn restricted_mp2_force_constants_match_analytical_forces_with_fitted_jk() -> Result<()> {
    for fitted in [false, true] {
        let mut job = water(Method::Mp2 { fitted });
        job.control.ri_jk = Some(true);
        job.control.energy_tolerance = Some(1e-11);
        job.control.density_tolerance = Some(1e-9);
        job.task = Task::Hessian;
        let result = job.run()?;
        assert!(result
            .hessian_kind
            .as_deref()
            .unwrap_or("")
            .to_ascii_lowercase()
            .contains("analyt"));
        let h = result.hessian_hartree_per_bohr2.unwrap();
        let delta = 1.0e-4;
        for j in 0..9 {
            let gradient = |d: f64| -> Result<Vec<[f64; 3]>> {
                Ok(displaced_job(&job, &result.geometry, j, d, Task::Gradient)
                    .run()?
                    .gradient_hartree_per_bohr
                    .unwrap())
            };
            let gp = gradient(delta)?;
            let gm = gradient(-delta)?;
            for (i, (a, b)) in gp.as_flattened().iter().zip(gm.as_flattened()).enumerate() {
                let fd = (a - b) / (2.0 * delta);
                ensure!(
                    (h[i][j] - fd).abs() < 2e-5,
                    "fit={fitted} ({i},{j}) Hessian {} finite difference {fd}",
                    h[i][j]
                );
            }
        }
    }
    Ok(())
}

/// The parent program uses σ inferred from the final Cartesian geometry and
/// a 100 cm⁻¹ qRRHO entropy crossover. A σ override changes neither the
/// electronic surface nor the vibrational zero point.
#[test]
fn frequency_thermochemistry_uses_molecular_symmetry() -> Result<()> {
    let mut job = water(Method::HartreeFock);
    job.task = Task::Frequencies;
    job.control.thermochemistry = true;
    let v = job.run()?.vibrations.unwrap();
    let t = v.thermochemistry.unwrap();
    assert_eq!(t.rotational_symmetry, 2);
    assert_eq!(t.qrrho_cutoff_cm1, 100.);
    assert!((t.gibbs_correction_hartree - 0.005077).abs() < 5.1e-7);
    job.control.rotational_symmetry = 1;
    let v1 = job.run()?.vibrations.unwrap();
    let t1 = v1.thermochemistry.unwrap();
    let rt_ln2 = 3.166811563e-6 * t.temperature_k * 2f64.ln();
    assert!((t.gibbs_correction_hartree - t1.gibbs_correction_hartree - rt_ln2).abs() < 2e-9);
    assert!((t.enthalpy_correction_hartree - t1.enthalpy_correction_hartree).abs() < 1e-9);
    assert!((v.zero_point_hartree - v1.zero_point_hartree).abs() < 1e-9);
    Ok(())
}

/// Reject invalid combinations at preflight, before running a reference or
/// transforming integrals. Fitting restrictions apply independently of spin
/// labels, solver names and the spelling of the exchange functional.
#[test]
fn preflight_checks_response_integrals_and_reference_spin() -> Result<()> {
    #[cfg(feature = "libxc")]
    use behemoth::engine::Excitations;
    let mut open = Calculation::new(
        Method::Gfn1Xtb,
        "",
        "2
OH
O 0 0 0
H 0 0 0.98
",
    );
    open.multiplicity = 2;
    open.validate()?;
    open.spin = behemoth::engine::Spin::Restricted;
    assert!(open
        .validate()
        .unwrap_err()
        .to_string()
        .contains("restricted closed shells"));
    let mut pt = Calculation::new(Method::Mp2 { fitted: true }, "def2-svp", &open.xyz);
    pt.multiplicity = 2;
    pt.control.ri_jk = Some(true);
    pt.validate()?;
    pt.control.ri_jk = Some(false);
    pt.validate()?;
    #[cfg(feature = "libxc")]
    for name in ["CAM-B3LYP", "hyb_gga_xc_cam_b3lyp", "M11"] {
        let mut job = water(Method::functional(name)?);
        job.excitations = Some(Excitations::default());
        job.validate()?;
        job.control.ri_jk = Some(true);
        assert!(job
            .validate()
            .unwrap_err()
            .to_string()
            .contains("exact response integrals"));
        job.control.ri_jk = Some(false);
        job.validate()?;
    }
    Ok(())
}

/// Input-file thermochemistry settings override the automatic defaults.
#[test]
fn explicit_rotor_settings_are_checked() -> Result<()> {
    let sample = "method = HF
basis = def2-SVP
todo = Freq
xyz = [
H 0 0 0
H 0 0 0.75
]
@freq
 symmetry_number = 1
 qrrho_cutoff = 0
end
";
    let c = Calculation::from_text(sample, "h2.inp")?;
    c.validate()?;
    assert_eq!(c.control.rotational_symmetry, 1);
    assert_eq!(c.control.qrrho_cutoff_cm1, 0.);
    for s in [
        sample.replace("number = 1", "number = 0"),
        sample.replace("cutoff = 0", "cutoff = -1"),
    ] {
        assert!(Calculation::from_text(&s, "h2.inp")
            .and_then(|job| job.validate())
            .is_err());
    }
    Ok(())
}

#[test]
#[cfg(feature = "libxc")]
fn range_separated_response_selects_the_same_integrals_as_explicit_exact() -> Result<()> {
    use behemoth::engine::Excitations;
    let mut job = water(Method::functional("CAM-B3LYP")?);
    job.excitations = Some(Excitations {
        roots: 3,
        ..Default::default()
    });
    let automatic = job.run()?;
    assert!(automatic.jk_basis.is_none());
    job.control.ri_jk = Some(false);
    let exact = job.run()?;
    assert_eq!(automatic.excitations.len(), 3);
    for (a, e) in automatic.excitations.iter().zip(&exact.excitations) {
        assert!((a.energy_ev - e.energy_ev).abs() < 1e-7);
        assert!((a.oscillator_strength - e.oscillator_strength).abs() < 1e-7);
    }
    assert!((automatic.excitations[0].energy_ev - 7.73895091).abs() < 2e-6);
    Ok(())
}

#[test]
fn numerical_frequencies_use_the_relaxed_dipole_and_reference_step() -> Result<()> {
    for (method, first, ir) in [
        (Method::HartreeFock, 1702.58, [92.4644, 25.5450, 94.8150]),
        (
            Method::Mp2 { fitted: false },
            1527.25,
            [75.7725, 11.4185, 71.8402],
        ),
    ] {
        let mut job = water(method);
        job.task = Task::Frequencies;
        job.control.numerical_hessian = true;
        assert_eq!(job.control.displacement_bohr, 0.005);
        let r = job.run()?;
        assert_eq!(r.hessian_kind.as_deref(), Some("numerical"));
        let v = r.vibrations.unwrap();
        assert!((v.frequencies_cm1[0] - first).abs() < 0.02);
        let actual = v.ir_intensities_km_mol.unwrap();
        assert_eq!(actual.len(), ir.len());
        for (calculated, expected) in actual.iter().zip(ir) {
            assert!(
                (calculated - expected).abs() < 0.002,
                "IR intensity {calculated}, expected {expected}"
            );
        }
    }
    Ok(())
}

#[test]
fn gfn1_preserves_the_open_shell_model_for_energy_and_displacements() -> Result<()> {
    let radical = "method = GFN1-xTB
multi = 2
todo = Freq
nproc = 2
xyz = [
N 0 0 0
H 0.76 -0.05 0.57
H -0.83 0.04 0.60
]
";
    for (spin, expected, energy, first, ir) in [
        (
            "",
            Spin::RestrictedOpenShell,
            -4.1783978035,
            1290.82,
            2.7997,
        ),
        (
            "spinpol = rohf\n",
            Spin::RestrictedOpenShell,
            -4.1783978035,
            1290.82,
            2.7997,
        ),
        (
            "spinpol = total-charge-uhf\n",
            Spin::Unrestricted,
            -4.1783978035,
            1290.82,
            2.7997,
        ),
        (
            "spinpol = uhf\n",
            Spin::Unrestricted,
            -4.0698526903,
            1198.26,
            13.2608,
        ),
    ] {
        let job = Calculation::from_text(&format!("{spin}{radical}"), "radical.inp")?;
        let r = job.run()?;
        assert_eq!(r.spin, expected);
        assert!((r.energy_hartree - energy).abs() < 1e-7);
        let v = r.vibrations.unwrap();
        assert!((v.frequencies_cm1[0] - first).abs() < 0.02);
        assert!((v.ir_intensities_km_mol.unwrap()[0] - ir).abs() < 0.002);
    }
    for s in ["spinpol = other\n", "spinpol = rhf\n"] {
        assert!(
            Calculation::from_text(&format!("{s}{radical}"), "radical.inp")
                .and_then(|job| job.validate())
                .is_err()
        );
    }
    Ok(())
}

/// Check the composite kernel, selection of an excited total in hartree,
/// and the warning for a calculation lacking the nonlocal correlation term.
#[test]
#[cfg(feature = "libxc")]
fn response_uses_the_named_kernel_and_reports_semilocal_limitations() -> Result<()> {
    let deck = |method: &str, basis: &str| {
        format!(
            "method = RKS {method} TDDFT
{basis}todo = Energy
nproc = 2
@tddft
 roots = 3
 root = 1
end
xyz = [
{}
]
",
            WATER.lines().skip(2).collect::<Vec<_>>().join("\n")
        )
    };
    let pbeh = deck("PBEh-3c", "");
    let s = Calculation::from_text(&pbeh, "pbeh.inp")?.run()?;
    assert_eq!(s.target_root, Some(1));
    assert_eq!(s.excitations.len(), 3);
    assert!((s.excitations[0].energy_ev - 9.2844582531).abs() < 1e-6);
    assert!((s.excitations[0].oscillator_strength - 0.0204770350).abs() < 1e-6);
    assert!((s.energy_hartree - s.reference_energy_hartree.unwrap() - 0.341197547571).abs() < 1e-7);
    let g = pbeh.replace("Energy", "Gradient");
    assert!(Calculation::from_text(&g, "pbeh_grad.inp")
        .and_then(|job| job.validate())
        .is_err());
    let v = Calculation::from_text(&deck("VV10", "basis = def2-SVP\n"), "vv10.inp")?.run()?;
    assert!(v.warnings.iter().any(|w| w.contains("nonlocal VV10")));
    assert!((v.energy_hartree + 76.2215654790).abs() < 1e-7);
    Ok(())
}

/// Compare the path energies in hartree independently of the sign chosen
/// for the imaginary eigenvector. The two endpoints must invert the pyramid.
#[test]
fn ammonia_inversion_path_preserves_both_branches() -> Result<()> {
    let deck = "method = GFN1-xTB
todo = IRC
nproc = 2
@opt
 coordinates = cartesian
 irc_steps = 4
end
xyz = [
N 0 0 0
H 0.99 0 0
H -0.495 0.857365149746594 0
H -0.495 -0.857365149746594 0
]
";
    let c = Calculation::from_text(deck, "inversion.inp")?;
    let separate = deck.replace(
        " irc_steps = 4",
        "end
@irc
 steps = 4",
    );
    let other = Calculation::from_text(&separate, "irc.inp")?;
    assert_eq!(c.control.irc_steps, other.control.irc_steps);
    assert!(!other.control.internal_coordinates);
    let duplicate = format!(
        "{deck}@irc
 steps = 4
end
"
    );
    assert!(Calculation::from_text(&duplicate, "duplicate.inp").is_err());
    let r = c.run()?;
    let t = &r.trajectory;
    assert_eq!(t.len(), 11);
    let mid = t.len() / 2;
    let reference = [
        -4.823636851666,
        -4.823642570891,
        -4.823743253090,
        -4.823796952139,
        -4.823866621325,
        -4.823971086098,
    ];
    for (i, &e) in reference.iter().enumerate() {
        for step in [&t[mid - i], &t[mid + i]] {
            assert!((step.energy_hartree - e).abs() < 1e-7);
        }
    }
    let pyramid = |i: usize| {
        let q = &t[i].geometry.coordinates_bohr;
        q[0][2] - (q[1][2] + q[2][2] + q[3][2]) / 3.
    };
    assert!(pyramid(0) * pyramid(t.len() - 1) < 0.);
    Ok(())
}

/// A geometry-only dispersion term appears once in E₀ and differentiates
/// once in ∇(E₀ + Ω₁). Check the total from an independent spectrum and
/// differentiate the first H atom's z coordinate in bohr. This displacement
/// has a nonzero dispersion force in both the CHG and the D3 recipes.
#[test]
#[cfg(feature = "libxc")]
fn selected_state_counts_the_dispersion_energy_and_force_once() -> Result<()> {
    use behemoth::engine::Excitations;
    let h = 2e-4;
    for (name, tda) in [("wb97x-d", false), ("wb97x-d3", true)] {
        let mut job = water(Method::functional(name)?);
        // Use the same angular order at the two displaced geometries.
        // Changes in shell pruning would otherwise enter the difference.
        job.control.grid.pruning = behemoth::correlation::dft::GridPruning::None;
        job.control.energy_tolerance = Some(1e-11);
        job.control.density_tolerance = Some(1e-9);
        job.excitations = Some(Excitations {
            roots: 3,
            target: Some(1),
            tda,
            ..Default::default()
        });
        let spectrum = job.run()?;
        job.task = Task::Gradient;
        let state = job.run()?;
        let difference = state.energy_hartree - spectrum.energy_hartree;
        ensure!(
            difference.abs() < 1e-8,
            "{name} state total differs by {difference} Eh"
        );
        let derivative = state.gradient_hartree_per_bohr.as_ref().unwrap()[1][2];
        let energy = |offset| -> Result<f64> {
            Ok(
                displaced_job(&job, &state.geometry, 5, offset, Task::Energy)
                    .run()?
                    .energy_hartree,
            )
        };
        let fd = (energy(h)? - energy(-h)?) / (2. * h);
        ensure!(
            (derivative - fd).abs() < 1e-6,
            "{name} ∂E₁/∂z_H {derivative} vs {fd} Eh/bohr"
        );
    }
    Ok(())
}
