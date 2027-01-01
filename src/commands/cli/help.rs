use anyhow::{bail, Context, Result};

mod adiabatic_connection;
mod grid;
mod methods;
mod multireference;
mod workflows;

const RESPONSE: &str = r#"Excited states and response

Use one reference and an explicit response method on the method line.
Examples under examples/gw and examples/excited_states specify complete inputs.

  method = RKS PBE0 TDDFT       Singlet or triplet, with de-excitations
  method = RKS PBE0 TDDFT-TDA   Resonant approximation
  method = RKS B2PLYP TDDFT     Vertical doubly corrected spectrum
  method = HF CIS               Resonant HF
  method = HF TDHF              Coupled HF

Use @tddft with roots and spin to select a spectrum. Set root for a
specific state, numbered from one. Gradient, Hessian and Freq select
analytical derivatives when available. NumHessian and NumFreq request
numerical differentiation. Excited double hybrids are vertical only.

  method = HF G0W0 BSE-full
  method = RKS PBE NoRIJK evGW BSE-TDA
  method = RKS PBE0 NoRIJK qsGW cBSE-full
  @bse
    spin = both
    roots = 3
  end

Use G0W0, evGW0, evGW or qsGW. BSE and cBSE retain A and B by default.
BSE-full and cBSE-full are explicit synonyms. Use BSE-TDA or cBSE-TDA
for the resonant block only. cBSE uses static KS screening and the PBE
correlation kernel with PBE or PBE0.

Set frozen_core in @gw. With a valence basis, auto excludes the chemical
core from G and W. A number freezes that many pairs. For unfreeze(Ne)
and core-valence bases see --help frozen-core. The screening_frozen_core
override counts frozen orbitals in W only.

For vertical closed-shell BSE@evGW@MP2 or BSE@evGW@HF use that name
as the entire method. Also accepts G0W0 or qsGW. As on a reference
line, insert -TDA before the first @ to select TDA.
@MP2 obtains local orbitals from the relaxed RHF-MP2 density, with no
user-specified density functional. Set mp2_fit_lambda in @bse.

For static BSE gradients on G0W0, evGW0 or evGW select one root and
one spin. Use conventional RHF or supported RKS with NoRIJK. For
fitted GW specify integrals = fitted in @gw. The qp_window setting
can fix an occupied:virtual count around the frontier for a geometry job.
On qsGW only the fixed-geometry spectrum is available.
Use todo = MECP with roots in @bse and singlet and triplet in
@crossing for a spin crossing. Check and curvature are optional.

For the ground-state response of an ordinary static BSE model set
polarizability = true, imaginary_frequencies = 0.1, 0.5 or c6 = true
in @bse. Frequencies use hartree, polarizabilities bohr^3 and
isotropic C6 hartree bohr^6.
"#;

const AC_RESPONSE: &str = concat!(r#"RPA and Galitskii-Migdal energies

  method = HF dRPA-ACFD          Imaginary-frequency direct RPA
  method = HF dRPA-plasmon       Direct RPA from the plasmon formula
  method = HF dRPA-ring-series   Contributions by ring order
  method = HF phRPAx             Particle-hole RPA with static exchange
  method = HF phRPAx-ACFD        Coupling-strength integration with exchange
  method = HF GalMig-G0Wc        One-shot Galitskii-Migdal energy
  method = HF GalMig-phRPAx      Diagnostic with the phRPAx spectrum

Particle-hole RPA with exchange is also called RPAx in the literature.
Use phRPAx for the plasmon formula. For phRPAx-ACFD the default settings are

  @rpa
    kernel = coulomb
    nodes = 21
  end

Use kernel = antisymmetrized to include exchange in the final contraction.
Both kernels include exchange in the particle-hole response. The two
contractions and the plasmon formula have different spin weights.

Use dRPA-spectrum or phRPAx-spectrum for vertical spectra. Only direct RPA
supports gradients. Its geometry jobs use the analytical plasmon gradient.
For active-space correlation see --help ac.

"#, include_str!("help/ring_series.txt"));

const ADIABATIC: &str = r#"Adiabatic transitions and vibrational spectra

Use todo = Adiabatic to obtain vertical absorption, the relaxed gap and
vertical emission in one calculation. Without vibrational analysis, the
adiabatic gap is electronic. The @adiabatic block accepts root and
ground = optimize or input. Only use input for a stationary ground structure.
Select a supported TDDFT, BSE, ADC(2), CC2 or EOM-CCSD surface.

For harmonic singlet TDDFT use todo = Vibronic with @vibronic and
@tddft. Optical jobs include Franck-Condon and Duschinsky effects and
optional Herzberg-Teller terms. Raman and ResonanceRaman are separate tasks.
See docs/spectroscopy.md for the input choices, outputs and units.
"#;

const INPUT: &str = r#"Behemoth-QC input files

  # A hydrogen molecule, with coordinates in angstrom
  nproc = 2
  memory = 1024

  method = HF
  basis = sto-3g
  todo = Gradient

  charge = 0
  multi = 1
  xyz = [
    H 0 0 0
    H 0 0 0.74
  ]

Use xyzfile = molecule.xyz instead of an inline geometry if preferred.
Start a block with @name and finish it with end. Use --check FILE.inp
to validate the request before starting SCF. See docs/input.md.
"#;

pub(super) fn print_requested_help(args: &[String]) -> Result<()> {
    let topic = args
        .last()
        .context("missing help topic")?
        .to_ascii_lowercase();
    let text = match topic.as_str() {
        "frozen-core" | "frozen_core" => include_str!("help/frozen_core.txt"),
        "electric-field" | "electric_field" => include_str!("help/electric_field.txt"),
        "drpa-ring-series" | "ring-series" => include_str!("help/ring_series.txt"),
        "cas" | "casscf" => multireference::CASSCF,
        "casci" => workflows::CASCI,
        "nevpt2" => multireference::NEVPT2,
        "ac" | "ac0" | "acn" | "ac1n" | "ffac0" => adiabatic_connection::AC,
        "acfd" | "drpa" | "rpa" | "drpa-acfd" | "phrpax" | "phrpax-acfd" | "galmig"
        | "galmig-phrpax" | "galmig-g0wc" => AC_RESPONSE,
        "basis" => methods::BASIS,
        "eom" | "eom-ccsd" | "ri-eom-ccsd" => methods::eom(),
        "adc" | "adc2" => methods::adc2(),
        "cc2" => methods::cc2(),
        "input" => INPUT,
        "opt" | "freq" | "hessian" => workflows::OPT,
        "md" | "moldyn" | "dynamics" => workflows::DYNAMICS,
        "qmmm" | "solvent" => workflows::QMMM,
        "cpcm" | "cosmo" => workflows::CPCM,
        "scf" => workflows::SCF,
        "properties" => workflows::PROPERTIES,
        "xtb" | "tasi" => workflows::XTB,
        "vibronic" | "adiabatic" | "raman" => ADIABATIC,
        "response" | "gw" | "bse" | "tddft" => RESPONSE,
        "grid" => &grid::render(),
        "hf" => &methods::hf(),
        "dft" => &methods::dft(),
        "ccsd" => &methods::ccsd(),
        "mp2" => &methods::mp2(),
        "pccd" => &methods::pccd(),
        "methods" | "abinitio" | "--help" | "-h" => {
            print_abinitio_catalog();
            return Ok(());
        }
        "all" => {
            for key in [
                "input",
                "basis",
                "grid",
                "scf",
                "hf",
                "dft",
                "mp2",
                "ccsd",
                "pccd",
                "acfd",
                "frozen-core",
                "electric-field",
                "casci",
                "casscf",
                "nevpt2",
                "ac",
                "cc2",
                "adc2",
                "eom",
                "xtb",
                "response",
                "opt",
                "dynamics",
                "cpcm",
                "qmmm",
                "properties",
                "adiabatic",
            ] {
                print_requested_help(&[key.to_string()])?;
            }
            return Ok(());
        }
        _ => bail!("unknown help topic {topic}. Use --help for the list"),
    };
    println!("{text}");
    Ok(())
}

pub(super) fn print_list_catalog(requested: &str) -> Result<()> {
    match requested.to_ascii_lowercase().as_str() {
        "func" | "functional" | "functionals" | "xc" => {
            print_functional_catalog();
            Ok(())
        }
        "abinitio" | "ab-initio" | "methods" => {
            print_abinitio_catalog();
            Ok(())
        }
        "basis" | "bases" => print_basis_catalog(),
        "--disp" | "disp" | "dispersion" | "dispersions" | "vdw" => {
            print_dispersion_catalog();
            Ok(())
        }
        "scf" => {
            print_scf_catalog();
            Ok(())
        }
        other => bail!(
            "unknown --list category {other}; available categories are func, xc, abinitio, basis, disp, vdw, and scf"
        ),
    }
}

fn print_catalog_group(title: &str, entries: &[(&str, &str)]) {
    println!();
    println!("{title}");
    println!("{}", "-".repeat(title.len()));
    for (name, description) in entries {
        println!("  {name:<18} {description}");
    }
}

fn print_scf_group(title: &str, entries: &[(&str, &str)]) {
    println!();
    println!("{title}");
    println!("{}", "-".repeat(title.len()));
    for (name, description) in entries {
        println!("  {name:<52} {description}");
    }
}

fn print_functional_catalog() {
    println!();
    println!("BEHEMOTH DFT FUNCTIONALS");
    println!("Use --list func for the complete keyword list.");
    println!("Use --functional for an XC recipe and --method for HF-3c.");
    print_catalog_group(
        "LDA",
        &[
            ("svwn5", "LibXC Slater exchange + VWN5 correlation"),
            ("spw92-lda", "LibXC Slater exchange + PW92 correlation"),
            ("svwn5-legacy", "Behemoth legacy SVWN5 implementation"),
            ("spw92-legacy", "Behemoth legacy Slater-PW92 implementation"),
        ],
    );
    print_catalog_group(
        "GGA",
        &[
            ("pbe", "PBE exchange-correlation through LibXC"),
            ("blyp", "Becke88 exchange + LYP correlation"),
            ("pw91", "PW91 exchange-correlation"),
            ("pbesol", "PBEsol"),
            ("rpbe", "RPBE exchange + PBE correlation"),
            ("revpbe", "revPBE exchange + PBE correlation"),
            ("olyp", "OPTX exchange + LYP correlation"),
            ("am05", "AM05"),
            ("pbeint", "PBEint"),
            ("bp86", "Becke88 exchange + P86 correlation"),
            ("xlyp", "XLYP"),
            ("hcth93", "HCTH/93"),
            ("hcth120", "HCTH/120"),
            ("hcth147", "HCTH/147"),
            ("hcth407", "HCTH/407"),
            ("mpwlyp1w", "mPWLYP1W"),
            ("sogga11", "SOGGA11"),
            ("n12", "N12"),
            ("gam", "GAM"),
            ("mohlyp", "MOHLYP"),
            ("th1", "TH1"),
            ("th2", "TH2"),
            ("edf1", "EDF1"),
            ("vv10", "VV10 LibXC GGA entry"),
            ("kt2", "KT2"),
            ("pbe-legacy", "Behemoth legacy PBE implementation"),
        ],
    );
    print_catalog_group(
        "Tau meta-GGA",
        &[
            ("scan / r2scan", "SCAN and regularized r2SCAN"),
            ("tpss / revtpss", "TPSS and revised TPSS"),
            ("m06-l", "M06-L"),
        ],
    );
    print_catalog_group(
        "Hybrid GGA (exact exchange; why useful)",
        &[
            (
                "pbe0",
                "25.0%; nonempirical general-purpose hybrid reference",
            ),
            ("b3lyp", "20.0%; common general-purpose baseline; VWN-RPA"),
            (
                "b3lyp3",
                "20.0%; alternate VWN3 convention for cross-code comparisons",
            ),
            (
                "b3lyp5",
                "20.0%; alternate VWN5 convention for cross-code comparisons",
            ),
            (
                "revb3lyp",
                "20.0%; reoptimized B3LYP variant for molecular energetics",
            ),
            (
                "b3lyps",
                "15.0%; lower exchange, often useful for spin-state studies",
            ),
            (
                "mb3lyp-rc04",
                "20.0%; specialized B3LYP variant with RC04 correlation",
            ),
            (
                "b3lyp-mcm1",
                "19.9%; enthalpy-of-formation reparameterization",
            ),
            (
                "b3lyp-mcm2",
                "22.3%; higher-exchange enthalpy reparameterization",
            ),
            (
                "b5050lyp",
                "50.0%; high-exchange B3LYP-family sensitivity tests",
            ),
            (
                "bhlyp",
                "50.0%; radicals, barriers, and high-exchange tests; alias: bhandhlyp",
            ),
            (
                "b3pw91",
                "20.0%; classic B3 alternative using PW91 correlation",
            ),
            (
                "b3p86",
                "20.0%; classic B3 alternative using P86 correlation",
            ),
            (
                "mpw1pw91",
                "25.0%; established molecular energetics hybrid; alias: mpw1pw",
            ),
            ("mpw1pbe", "25.0%; mPW exchange with PBE correlation"),
            ("mpw1lyp", "25.0%; mPW exchange with LYP correlation"),
            ("mpw1k", "42.8%; kinetics and reaction-barrier calculations"),
            ("x3lyp", "21.8%; general main-group molecular calculations"),
            ("pbe0-1/3", "33.3%; moderate higher-exchange PBE0 variant"),
            (
                "pbe38",
                "37.5%; intermediate PBE exchange-sensitivity point",
            ),
            ("pbe50", "50.0%; high-exchange PBE sensitivity tests"),
            ("pbe-2x", "56.0%; very-high-exchange PBE sensitivity tests"),
            ("b97", "19.4%; original parameterized B97 global hybrid"),
            ("b97-1", "21.0%; broadly parameterized B97 refinement"),
            ("b97-2", "21.0%; alternative B97 parameterization"),
            ("b97-3", "26.9%; higher-exchange B97 refinement"),
            ("b1lyp", "25.0%; simple one-parameter BLYP hybrid"),
            ("b1pw91", "25.0%; simple one-parameter B88/PW91 hybrid"),
        ],
    );
    print_catalog_group(
        "Hybrid tau meta-GGA (exact exchange; why useful)",
        &[
            ("scan0", "SCAN hybrid"),
            ("b1b95 / pw6b95", "B88/B95 and PW6B95 hybrids"),
            ("tpssh", "10.0%; gentle exact-exchange correction to TPSS"),
            (
                "revtpssh",
                "10.0%; revised TPSS hybrid for molecular properties",
            ),
            ("tpss0", "25.0%; nonempirical high-exchange TPSS variant"),
            ("r2scanh", "10.0%; mild hybridization of regularized SCAN"),
            ("r2scan0", "25.0%; general-purpose global r2SCAN hybrid"),
            ("r2scan50", "50.0%; high-exchange r2SCAN sensitivity tests"),
            (
                "m05",
                "28.0%; early Minnesota hybrid for thermochemistry and kinetics",
            ),
            (
                "m05-2x",
                "56.0%; high-exchange Minnesota functional for barriers",
            ),
            (
                "m06",
                "27.0%; broad thermochemistry and transition-metal applications",
            ),
            (
                "m06-2x",
                "54.0%; main-group thermochemistry, kinetics, and noncovalent work",
            ),
            (
                "m06-hf",
                "100.0%; full HF exchange for charge-transfer-sensitive cases",
            ),
            (
                "m08-hx",
                "52.2%; high-exchange main-group thermochemistry and kinetics",
            ),
            ("m08-so", "56.8%; high-exchange Minnesota alternative"),
            (
                "revm06",
                "40.4%; revised M06 for improved broad molecular accuracy",
            ),
            (
                "mn15",
                "44.0%; broad main-group and transition-metal chemistry",
            ),
        ],
    );
    print_catalog_group(
        "Composite (\"3c\") methods",
        &[
            (
                "hf-3c",
                "plain HF + MINIX + D3(BJ) (no ATM) + combined gCP/SRB",
            ),
            (
                "b97-3c",
                "refitted mB97 GGA + def2-mTZVP + D3(BJ)+ATM + SRB",
            ),
            (
                "r2scan-3c",
                "unmodified r2SCAN + def2-mTZVPP + D4(BJ)+ATM + damped gCP",
            ),
            (
                "pbeh-3c",
                "reparametrized PBE hybrid (42% HF) + def2-mSVP + D3(BJ)+ATM + damped gCP",
            ),
            (
                "b3lyp-3c",
                "unmodified B3LYP (VWN5) + def2-mSVP + D3(BJ)+ATM + gCP",
            ),
        ],
    );
    println!();
    println!("Composite methods pull in their own published basis set, dispersion");
    println!("correction, and BSSE correction automatically -- do not set --basis,");
    println!("--dispersion, or --gcp unless overriding the published recipe on purpose.");
    println!("All five support RKS/UKS (or, for HF-3c, RHF/UHF/ROHF) energies and");
    println!("analytical gradients. HF-3c is plain Hartree-Fock, not a DFT functional,");
    println!("so it is requested as --method hf-3c rather than --functional hf-3c.");
    println!();
    print_catalog_group(
        "Range-separated hybrids (RKS/UKS, exact or RI-JK)",
        &[
            (
                "cam-b3lyp",
                "19% short-range and 65% long-range HF exchange",
            ),
            ("lc-wpbe", "0% short-range and 100% long-range HF exchange"),
            ("hse03 / hse06", "screened short-range HF exchange"),
            ("wb97 / wb97x", "long-range corrected B97 hybrids"),
            ("m11 / revm11", "range-separated hybrid tau-meta-GGAs"),
            (
                "mn12-sx / m06-sx",
                "screened short-range hybrid tau-meta-GGAs",
            ),
            ("wr2scan / lc-tmlyp", "long-range corrected tau-meta-GGAs"),
            (
                "wb97x-v / wb97m-v",
                "GGA / tau-meta-GGA with self-consistent VV10",
            ),
        ],
    );
    println!("Use todo = Hessian or Freq for analytical CPKS on supported ground states.");
    println!("Use todo = NumFreq for numerical frequencies or NumHessian for a numerical matrix.");
    print_catalog_group(
        "Double hybrids",
        &[
            (
                "b2plyp / b2gp-plyp",
                "RKS/UKS double hybrids with analytical PT2 gradients and Hessians",
            ),
            (
                "wb2plyp / wb2gp-plyp",
                "Fixed-range B2 double hybrids with ground-state derivatives and vertical excitations",
            ),
            (
                "b2k-plyp / b2t-plyp",
                "double hybrids with the same derivatives and core controls",
            ),
            (
                "b2nc-plyp / pbe0-2",
                "B88/LYP and PBE double hybrids: RKS/UKS energies with PT2",
            ),
            (
                "mpw2plyp / pbe0-dh / pbe-qidh",
                "mPW91/LYP and PBE double hybrids: RKS/UKS energies with PT2",
            ),
            (
                "mpw2k-plyp / mpw2nc-plyp",
                "mPW91/LYP double hybrids for kinetics and noncovalent interactions",
            ),
            (
                "sos1-pbe-qidh",
                "ground-state spin-scaled QIDH: OS PT2=4/9, SS PT2=0",
            ),
            ("sos0-pbe0-2", "PBE0-2 reference with OS PT2=2/3 and SS=0"),
            (
                "ls1dh-pbe",
                "linearized density-scaled PBE double hybrid, lambda=3/4",
            ),
            (
                "b2pi-plyp",
                "B88/LYP double hybrid for pi systems: HF=60%, PT2=27%",
            ),
            (
                "dsd-blyp-d3bj",
                "2013 spin-component-scaled BLYP with automatic D3(BJ)",
            ),
            (
                "dsd-pbep86-d3bj",
                "2013 spin-component-scaled PBE/P86 with automatic D3(BJ)",
            ),
            (
                "revdsd-pbep86-d4",
                "2019 revised DSD-PBEP86 with automatic D4/ATM",
            ),
            (
                "revdod-pbep86-d4",
                "2019 opposite-spin-only PBEP86 with automatic D4/ATM",
            ),
        ],
    );
    println!("wB97X-D/D3/V/D3BJ/D4 and wB97M-V/D3BJ/D4 select complete recipes.");
    println!("V includes self-consistent VV10; @nlc_grid controls its separate quadrature.");
    println!("Also: LC-BLYP, LRC-wPBE/h, HSE12/12s/sol, CAM-QTP-00/01/02, LC-QTP.");
    println!();
}

fn print_abinitio_catalog() {
    println!();
    println!("BEHEMOTH NON-DFT AB-INITIO METHODS");
    println!("Use these names with --method.");
    print_catalog_group(
        "Self-consistent-field methods",
        &[
            (
                "hf",
                "Automatic RHF for singlets or UHF for open shells; energy + gradient",
            ),
            ("uhf", "Unrestricted Hartree-Fock; energy + gradient"),
            (
                "rohf",
                "Restricted open-shell Hartree-Fock; energy + gradient",
            ),
        ],
    );
    print_catalog_group(
        "Post-Hartree-Fock methods",
        &[
            (
                "mp2",
                "Closed-shell MP2, frozen core by default, analytical gradient and Hessian",
            ),
            (
                "ri-mp2",
                "Closed-shell RI-MP2, frozen core by default, analytical gradient and Hessian",
            ),
            (
                "ump2",
                "UMP2 on UHF, frozen core by default, analytical gradient and Hessian",
            ),
            (
                "ri-ump2",
                "RI-UMP2 on UHF, frozen core by default, analytical gradient and Hessian",
            ),
            (
                "pccd",
                "Orbital-optimised pair coupled-cluster doubles (AP1roG), frozen core; energy",
            ),
        ],
    );
    print_catalog_group(
        "Methods after the reference (method = HF CASSCF[6e,6o] NEVPT2; settings in @casscf, @nevpt2, @ac, @gw, @bse, @rpa, @cc2, @adc2, @eom, @ccsd, @mp2, @pccd, @tddft, @stda; frozen core by default)",
        &[
            ("EOM-CCSD RI-EOM-CCSD EOM-CCSD*", "Closed-shell neutral excitations and derivatives, see --help eom"),
            ("ADC(2) RI-ADC(2)", "Singlet and triplet response including SCS and SOS, see --help adc2"),
            ("CC2 RI-CC2", "Closed-shell HF with ground and excited derivatives, see --help cc2"),
            ("CCSD(T) RI-/CD-CCSD(T)", "Coupled cluster on HF, UHF or ROHF; RI via auxbasis; --help ccsd"),
            ("MP2 RI-MP2", "method = HF MP2 / HF RI-MP2 / UHF MP2 / UHF RI-MP2 (@mp2); --help mp2"),
            ("pCCD", "method = HF pCCD / HF-RIJK pCCD, orbital-optimised (@pccd); --help pccd"),
            ("TDDFT TDDFT-TDA spin-flip", "Linear-response excited states (@tddft); jobs on a state in todo; --help response"),
            ("sTDA sTDDFT xtb-tda", "Simplified and xTB response spectra (@stda); --help response"),
            ("CASSCF[6e,6o]", "State-averaged CASSCF, any multiplicity; --help casscf"),
            ("NEVPT2", "SC-, PC- and QD-NEVPT2 on CASSCF, multi-root spectra; --help nevpt2"),
            ("AC0 ACn AC1n ffAC0", "Multireference adiabatic connection on CASSCF; --help ac"),
            ("GW evGW qsGW", "Quasiparticle energies (also evGW0) on RHF/UHF/RKS/UKS; --help response"),
            ("BSE BSE-full BSE-TDA", "Coupled Bethe-Salpeter equations by default. Use BSE-TDA for the resonant block."),
            ("cBSE cBSE-TDA cBSE-full", "Static correlation-augmented BSE on PBE or PBE0"),
            ("TDHF CIS", "Time-dependent HF and its Tamm-Dancoff approximation"),
            ("phRPAx phRPAx-ACFD", "Static particle-hole exchange via plasmon or coupling integration"),
            ("GalMig-G0Wc GalMig-phRPAx", "Galitskii-Migdal single points with direct or exchange screening"),
            ("dRPA-ACFD dRPA-plasmon", "Direct RPA correlation by imaginary-frequency quadrature or plasmon summation"),
        ],
    );
    print_catalog_group(
        "Optional two-electron approximation",
        &[
            (
                "--two-electron rijk",
                "Fitted J/K and analytical derivatives for RHF, UHF, high-spin ROHF and supported RKS/UKS models",
            ),
            (
                "--two-electron exact",
                "Exact four-center Coulomb/exchange, default for HF",
            ),
        ],
    );
    println!();
    println!("Use --help frozen-core for orbital and electron counts, or --help ring-series for @rpa.");
    println!("See --help dft, --help xtb, --help response, --help dynamics and --help adiabatic.");
    println!("Use --check INPUT.inp to check the selected reference, backend and task.");
}

fn print_dispersion_catalog() {
    const D3_MODELS: &[(&str, &str)] = &[
        ("d3bj", "Standard D3(BJ), rational Becke–Johnson damping"),
        ("d3zero", "Original D3(0), zero damping"),
        ("d3bjm", "Modified D3(BJ,M) damping"),
        ("d3zerom", "Modified D3(0,M) damping"),
        ("d3op", "Optimized-power damping"),
        ("d3cso", "CSO-optimized damping"),
        ("d3z", "C₆-dependent Z damping"),
    ];

    println!();
    println!("BEHEMOTH DISPERSION MODELS");
    println!("Use an available keyword with --dispersion or --disp.");

    println!();
    println!("D3 corrections (available)");
    println!("--------------------------");
    println!("  {:<9}  Correction", "Keyword");
    println!("  {}  {}", "━".repeat(9), "━".repeat(52));
    for (index, (keyword, description)) in D3_MODELS.iter().enumerate() {
        if index > 0 {
            println!("  {}  {}", "─".repeat(9), "─".repeat(52));
        }
        println!("  {keyword:<9}  {description}");
    }
    println!();
    println!("  Add --d3-atm to include the optional Axilrod–Teller–Muto");
    println!("  three-body contribution. Damping parameters must exist for the");
    println!("  selected functional.");

    println!();
    println!("D4 corrections (available)");
    println!("--------------------------");
    println!("  d4         Charge-dependent D4(BJ) with optional ATM three-body term");
    println!("  d4bj       Alias for d4");
    println!("  d4-eeq-atm Explicit D4 EEQ/ATM spelling");
    println!();
    println!("  D4 parameters are selected from the requested functional. r2SCAN-3c");
    println!("  applies its published non-default charge-model parameters automatically.");

    println!();
    println!("TS corrections (not available yet)");
    println!("----------------------------------");
    println!("  Tkatchenko–Scheffler dispersion is planned for later CLI integration.");
    println!();
}

fn print_scf_catalog() {
    println!();
    println!("BEHEMOTH SCF CONVERGENCE AND SOLVER TUNING");
    println!("Flags below unset use each method's own internal default.");

    print_scf_convergence_tiers();

    print_scf_group(
        "Ab-initio/DFT SCF loop (hf/uhf/rohf/rks/uks/mp2/ri-mp2/ump2/lowspin-roks/lowspin-rohf)",
        &[
            (
                "--scf-mixer <diis|broyden>",
                "Gaussian SCF accelerator (default adaptive DIIS)",
            ),
            (
                "--scf-maxiter <n>",
                "SCF iteration cap (default 100, alias --scf-max-iterations)",
            ),
            (
                "--scf-ethresh <eh>",
                "Energy-convergence threshold, Hartree (overrides the selected tier)",
            ),
            (
                "--scf-qconv <rms>",
                "RMS density-change convergence threshold (overrides the selected tier)",
            ),
            (
                "--scf-damping <0..1>",
                "Fraction of the old density retained (Gaussian default 0, below 1)",
            ),
            (
                "--scf-diis-max <n>",
                "Retained mixer history (Gaussian default 10)",
            ),
        ],
    );
    println!();
    println!("  In @scf, try level_shift = 0.2 (Eh) for oscillating occupations.");
    println!("  For density damping or Broyden, choose conventional J/K (NoRIJK).");

    print_scf_group(
        "Additional controls (note CLI vs input-file restrictions)",
        &[
            (
                "--scf-emergency-damping <0..1>",
                "Fallback damping once ordinary mixing stalls (default 0.15)",
            ),
            (
                "--scf-level-shift <eh>",
                "Virtual orbital shift in Eh (default 0, alias --level-shift)",
            ),
            (
                "--elec-temp <k>",
                "Alias --electronic-temperature; Fermi smearing (default 300 K)",
            ),
        ],
    );
    println!();
    println!("  The @scf keys emergency_damping and electronic_temperature apply to xTB.");
    println!("  Gaussian @scf accepts guess, level_shift and convergence.");
    println!("  Use guess = sad (default), core, diagonal, minao, huckel or gfn1-xtb (closed shell).");
    println!("  For high-spin ROHF or non-range-separated UKS, set minus_1electron_guess = true");
    println!("  in @scf to project orbitals from an extra SCF with one fewer electron.");
    println!("  Set direct_scf = true in @scf to reduce integral storage. See --help scf.");

    print_scf_group(
        "lowspin-roks / lowspin-rohf engine choice",
        &[(
            "--roks-solver <sgm|gfdiis|bfgs>",
            "Which of the three interchangeable engines to run (default gfdiis)",
        )],
    );
    print_scf_group(
        "lowspin-roks / lowspin-rohf -- shared across all three engines",
        &[
            (
                "--roks-max-iterations <n>",
                "Iteration cap for the selected engine",
            ),
            (
                "--roks-gradient-tolerance <eh>",
                "Convergence threshold on the largest orbital-gradient component",
            ),
            (
                "--roks-square-gradient-tolerance <eh>",
                "Convergence threshold on ||g||^2 (sgm and gfdiis only; bfgs has no analogue)",
            ),
        ],
    );
    print_scf_group(
        "lowspin-roks / lowspin-rohf -- sgm engine only",
        &[
            (
                "--roks-sgm-finite-difference-step <eh>",
                "Step used for the Hessian-vector finite difference",
            ),
            (
                "--roks-sgm-initial-trust-radius <eh>",
                "Starting trust-region radius",
            ),
            (
                "--roks-sgm-max-trust-radius <eh>",
                "Largest trust-region radius allowed",
            ),
            (
                "--roks-sgm-min-trust-radius <eh>",
                "Trust radius below which sgm gives up rather than grinding",
            ),
        ],
    );
    print_scf_group(
        "lowspin-roks / lowspin-rohf -- gfdiis engine only",
        &[
            (
                "--roks-gfdiis-diis-history <n>",
                "Retained DIIS subspace size",
            ),
            (
                "--roks-gfdiis-level-shift-closed-open <eh>",
                "Level shift separating the closed shell from open shells",
            ),
            (
                "--roks-gfdiis-level-shift-open-virtual <eh>",
                "Level shift separating open shells from virtuals",
            ),
            (
                "--roks-gfdiis-level-shift-open-open <eh>",
                "Extra level shift separating different open shells from each other",
            ),
            (
                "--roks-gfdiis-shift-removal-gradient-threshold <eh>",
                "Gradient level below which level shifts are switched off",
            ),
            (
                "--roks-gfdiis-state-tracking <imom|mom>",
                "Track orbitals against the initial guess (imom) or the previous iterate (mom)",
            ),
        ],
    );
    print_scf_group(
        "lowspin-roks / lowspin-rohf -- bfgs engine only",
        &[
            (
                "--roks-bfgs-initial-trust-radius <eh>",
                "Starting trust-region radius",
            ),
            ("--roks-bfgs-max-trust-radius <eh>", "Largest trust-region radius allowed"),
            (
                "--roks-bfgs-min-trust-radius <eh>",
                "Trust radius below which bfgs gives up (real molecules typically need this much lower than sgm's)",
            ),
            (
                "--roks-bfgs-sufficient-decrease <0..1>",
                "Armijo sufficient-decrease constant for step acceptance",
            ),
            (
                "--roks-bfgs-curvature-floor <n>",
                "Relative curvature floor guarding the BFGS Hessian update",
            ),
            (
                "--roks-bfgs-minimum-occupied-subspace-overlap <0..1>",
                "Collapse-detection threshold against the initial occupied subspace",
            ),
        ],
    );
    println!();
    println!("  These ~20 flags tune a different solver family entirely (the");
    println!("  low-spin ROKS/ROHF orbital optimizer, not the ordinary SCF loop");
    println!("  above) and only apply to --method lowspin-roks / lowspin-rohf.");
    println!();
    println!("Also relevant to SCF/correlation cost but not SCF convergence per se:");
    println!("  --two-electron exact|rijk         exact four-centre or approximate RI-JK");
    println!("  --memory <mb>, --nproc <n>       resource limits shared by every method");
    println!();
}

fn print_basis_names(title: &str, names: &[String]) {
    println!();
    println!("{title} ({})", names.len());
    println!("{}", "-".repeat(title.len() + 5));
    for row in names.chunks(3) {
        let first = row.first().map(String::as_str).unwrap_or("");
        let second = row.get(1).map(String::as_str).unwrap_or("");
        let third = row.get(2).map(String::as_str).unwrap_or("");
        println!("  {first:<30} {second:<30} {third}");
    }
}

fn print_basis_catalog() -> Result<()> {
    let mut orbital = Vec::new();
    let mut ri_fit = Vec::new();
    let mut j_fit = Vec::new();
    for (name, role) in behemoth::basis::available() {
        match role {
            behemoth::basis::Role::Orbital => orbital.push(name.to_string()),
            _ if name.contains("rifit") || name.ends_with("-ri_mrcc") => ri_fit.push(name.to_string()),
            _ => j_fit.push(name.to_string()),
        }
    }
    orbital.sort();
    ri_fit.sort();
    j_fit.sort();
    println!();
    println!("BEHEMOTH BASIS-SET CATALOG");
    println!("These names correspond to basis files available to this build.");
    print_basis_names("Orbital basis sets", &orbital);
    print_basis_names("RI/MP2 correlation-fitting basis sets", &ri_fit);
    print_basis_names("Coulomb/exchange J- and JK-fitting basis sets", &j_fit);
    println!();
    Ok(())
}

/// Prints the named convergence tiers and the thresholds each one selects.
fn print_scf_convergence_tiers() {
    use behemoth::solver::scf_convergence_tier::ScfConvergenceTier;

    println!();
    println!("Named convergence tiers");
    println!("  Select with --scf-convergence <tier> or the bare flag --<tier>.");
    println!("  Input files accept convergence = FussySCF inside @scf, for example.");
    println!("  Explicit thresholds and max_iterations override individual tier settings.");
    println!();
    println!(
        "  {:<14}{:>11}{:>11}{:>11}{:>7}  {}",
        "tier", "energy", "density", "gradient", "iters", "intended for"
    );
    println!("  {}", "-".repeat(104));
    for tier in ScfConvergenceTier::ALL {
        let thresholds = tier.thresholds();
        let marker = if tier == ScfConvergenceTier::default() {
            "*"
        } else {
            " "
        };
        println!(
            " {marker}{:<14}{:>11.0e}{:>11.0e}{:>11.0e}{:>7}  {}",
            tier.display_name(),
            thresholds.energy_tolerance,
            thresholds.density_tolerance,
            thresholds.orbital_gradient_tolerance,
            thresholds.max_iterations,
            tier.purpose()
        );
    }
    println!();
    println!("  * default. Energy is in Eh. Density is the RMS change in the density matrix.");
    println!("  Gradient is the electronic orbital residual, distinct from a nuclear force.");
    println!("  Check the energy change and electronic residuals for the chosen reference.");
}
