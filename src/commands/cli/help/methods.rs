//! Condensed Gaussian-AO method manuals. Capability cells use the driver gates.
use std::fmt::Write;

use behemoth::driver::{
    resolve_capabilities, CalculationRequest, ElectronicMethod, TwoElectronModel,
};

fn capability(
    method: ElectronicMethod,
    multi: usize,
    functional: Option<&str>,
    backend: TwoElectronModel,
) -> &'static str {
    let mut request = CalculationRequest::new(method);
    request.multiplicity = multi;
    request.functional = functional.map(str::to_owned);
    request.two_electron = backend;
    let resolved = resolve_capabilities(&request);
    if !resolved.backend_is_supported() || !resolved.capabilities.energy {
        "--"
    } else if resolved.capabilities.analytic_gradient {
        "E+G"
    } else {
        "E"
    }
}

const COMMON: &str = r#"
Common calculation keywords
  --basis NAME                 Orbital basis (required except composite recipes)
  --ecp-backend NAME           auto|native|libecpint; in @scf use ecp_backend = native
  --charge N --multi N          Charge and spin multiplicity; defaults 0 and 1
  --nproc 8 --memory 1024       Threads and integral-storage budget in MiB
  --energy / --gradient        Energy (default task) / analytical nuclear gradient
  --scf-convergence TIER       Named convergence tier; default StandardSCF
  --scf-mixer diis|broyden      SCF acceleration
  --scf-maxiter N              Iteration limit
  --scf-ethresh X              Energy-change threshold, Eh
  --scf-qconv X                RMS density-change threshold
  --scf-gconv X                Orbital-gradient threshold, NOT nuclear forces
  --scf-guess NAME             sad|core|diagonal|minao|huckel|gfn1-xtb

Related: --help input, --help scf, --help basis, --help opt,
         --help dynamics, --help properties; --help returns the index.
"#;

pub(super) fn dft() -> String {
    let mut text = String::from(
        r#"DFT: Gaussian-basis Kohn-Sham methods
Usage: behemoth --help dft

1. References and functional selection
  --method rks       Restricted closed shell; requires --multi 1
  --method uks       Unrestricted alpha/beta orbitals; closed or open shell
  --functional NAME Required; aliases --func and --xc, case-insensitive names
  --list func        Full catalog of implemented functional keywords
  --list xc          Alias for the same catalog
  Raw LibXC: a complete XC name, or exchange+correlation names joined by '+'.
  Availability is restricted to supported constructors, not all of LibXC.
  RKS/UKS derivatives with exact integrals or RI-JK include these hybrids
  CAM-B3LYP/QTP, LC/LRC-wPBE, LC-BLYP/QTP, HSE03/06/12/12s/sol;
  wB97, wB97X, wB97X-D/D3/V/D3BJ/D4, wB97M-V/D3BJ/D4,
  M11, revM11, MN12-SX, M06-SX, wr2SCAN, LC-TMLYP.
  V methods include self-consistent VV10. @nlc_grid sets its separate grid.
  wB97M-V and wB97X-V include VV10 in analytical CPKS with either backend.
  Dispersion suffixes select complete recipes automatically.
  Corrected CPKS includes the CHG, D3 or D4 curvature of each recipe.
  Laplacian-dependent meta-GGA and Yukawa exchange remain unsupported.
  B2PLYP, B2GP-PLYP, wB2PLYP, wB2GP-PLYP, B2K-PLYP, B2T-PLYP, B2NC-PLYP, mPW2PLYP,
  mPW2K-PLYP, mPW2NC-PLYP, PBE0-DH, PBE-QIDH, PBE0-2, SOS1-PBE-QIDH,
  SOS0-PBE0-2, LS1DH-PBE, B2PI-PLYP, DSD-BLYP-D3(BJ), DSD-PBEP86-D3(BJ),
  revDSD-PBEP86-D4 and revDOD-PBEP86-D4:
  RKS/UKS energies, analytical gradients and geometry optimization with
  KS-orbital PT2. Chemical core is frozen by default.
  SOS1 keeps the QIDH reference and uses PT2 weights OS=4/9, SS=0.
  Named DSD-D3(BJ) uses the 2013 fit without ATM; revDSD/revDOD-D4 uses
  the 2019 fit with ATM. These complete recipes include dispersion automatically.
  In @double_hybrid, frozen_core = auto freezes the chemical core with
  a valence basis. See --help frozen-core for core-valence bases and
  unfreeze(Ne), which counts the outer-core electrons to correlate.
  Hessian and Freq use analytical CPKS and PT2 response when LibXC
  third derivatives are available. NumHessian and NumFreq force a stencil.
  IR uses the relaxed density. Orbital output uses the SCF reference.
  RKS fits J/K by default for Energy, Gradient, Opt, Hessian and Freq.
  Set ri_aux = false in @scf for conventional J/K with RI-PT2.
  UKS double hybrids use conventional J/K and support RI-PT2.
  PT2 uses the matching <basis>-rifit by default (RKS and UKS).
  In @double_hybrid use ri_aux = true (default) or false. ri_basis names a fit.
  Without a matching automatic fit the program warns and uses conventional PT2.

  method = RKS B2PLYP TDDFT     (or TDDFT-TDA)
  For fixed range separation use wB2PLYP or wB2GP-PLYP (omega 0.30 or
  0.27 bohr^-1). Only exchange is split. PT2 and CIS(D) use full Coulomb.
  Set roots, root, spin = singlet / triplet in @tddft.
  The root index follows the dense hybrid parent spectrum.
  This correction is available for vertical excitations only.
  Fitted RKS implies ri_aux = true in @tddft. The response and SCF
  use the same jk_basis in @scf for global and fixed-range double hybrids.
  @double_hybrid frozen_core controls ground PT2 and both CIS(D) terms.
  freeze_parent = on removes those core holes in the parent too (default off).
  amplitudes = raw (default), unit or x+y selects X, X/|X| or X+Y.
  ri_aux = true (default) fits ground PT2 and both CIS(D) terms.
  ri_aux = false selects conventional pairs. CLI: --double-hybrid-ri-aux false.
  direct_os, direct_ss, indirect_os and indirect_ss override the effective
  U and T weights. Defaults copy the named ground PT2 OS and SS coefficients.
  Spin-scaled extensions are model choices. Inspect the printed weights.

2. Single-point capabilities
E = energy; G = analytical nuclear gradient, including XC grid response.
RI-JK is the molecular DFT default. In @scf use ri_aux = false for four-center J/K.
For pure functionals only fitted J contributes; there is no exact-exchange K.
Cells below follow the current driver gate for the representative keyword.
"#,
    );
    if cfg!(feature = "libxc") {
        text.push_str("This binary includes LibXC.\n\n");
        writeln!(
            text,
            "  {:<28} {:<10} {:>9} {:>9} {:>9} {:>9}",
            "Functional class", "Example", "RKS exact", "UKS exact", "RKS RIJK", "UKS RIJK"
        )
        .unwrap();
        for (class, example) in [
            ("LDA", "svwn5"),
            ("GGA", "pbe"),
            ("tau-meta-GGA", "r2scan"),
            ("Global hybrid GGA", "pbe0"),
            ("Double hybrid GGA", "b2plyp"),
            ("Global hybrid tau-meta-GGA", "tpssh"),
            ("Range-separated GGA", "cam-b3lyp"),
            ("Range-separated tau-meta-GGA", "m11"),
        ] {
            writeln!(
                text,
                "  {class:<28} {example:<10} {:>9} {:>9} {:>9} {:>9}",
                capability(
                    ElectronicMethod::Rks,
                    1,
                    Some(example),
                    TwoElectronModel::Exact
                ),
                capability(
                    ElectronicMethod::Uks,
                    2,
                    Some(example),
                    TwoElectronModel::Exact
                ),
                capability(
                    ElectronicMethod::Rks,
                    1,
                    Some(example),
                    TwoElectronModel::Rijk
                ),
                capability(
                    ElectronicMethod::Uks,
                    2,
                    Some(example),
                    TwoElectronModel::Rijk
                )
            )
            .unwrap();
        }
    } else {
        text.push_str("This binary has NO LibXC: the broad functional table is unavailable.\nUse native legacy LDA/PBE kernels (svwn5-legacy, spw92-legacy, pbe-legacy),\nor rebuild with --features libxc for production LDA/GGA/meta-GGA/hybrids.\n");
    }
    text.push_str(r#"
  --scf-ri-aux true|false      Fit SCF J/K. Input: ri_aux in @scf.
  --two-electron exact|rijk    Require a particular J/K backend.
  --no-rijk                    Disable the implicit fit (norijk = true in @scf).
  --jk-basis auto|NAME         Select a J/K basis. Automatic DFT choice uses a
                               matching cc-pVnZ set or def2-universal-jkfit.
  RI-JK is usually faster on medium and large systems. On small molecules,
  fit setup can outweigh the saving. Compare with method = RKS PBE0 NoRIJK.
  Conventional J/K normally stores four-centre integrals in RAM. For pure
  and global hybrid functionals, direct_scf = true in @scf builds J/K
  without storing the four-centre array. Omit explicit RIJK and jk_basis.
  See --help scf for initial guesses, level shifts and difficult open shells.
  RI-JK is not RIJCOSX. No COSX approximation is exposed here.
  RI-JK gradient-capable references also support --opt, --hessian, --freq
  and --moldyn NVE|NVT. Analytical RI-JK Hessians include fitting response.
  Named functionals and explicit LibXC formulas use the same RI-JK
  derivative checks. Composite names also select the basis and corrections.
  RI-JK scans, paths and conformer search remain disabled.
  Geometry/MD forces include full XC grid response and all requested 3c terms.
  Use --opt --freq for frequencies at the converged optimized geometry,
  or --opt --moldyn for MD after optimization. Run MD and frequencies separately.
  With exact J/K, gradient-capable RKS/UKS can drive minimum optimization,
  scans, RDA/poor-man's NEB, Hessians/frequencies and NVE/NVT MD.
  For field-free, unembedded LibXC RKS/UKS, analytical Hessians and dipole
  derivatives cover LDA, GGA and tau-meta-GGA, including global hybrids
  (PBE0, B3LYP, TPSSh) and fixed-omega erf/erfc hybrids (CAM-B3LYP,
  LC-wPBE, HSE06, M11, MN12-SX) with exact or RI-JK integrals.
  Corrections include D3/D4, ATM, gCP, SRB and the 3c recipes.
  Freq and Hessian use analytical derivatives when available and
  gradient differences otherwise. Use todo = NumFreq for numerical
  frequencies or todo = NumHessian for the numerical matrix.
  The equivalent switches are --numfreq and --numhessian.
  TS/IRC/spin-crossing drivers are not wired for Gaussian DFT.
  Experimental --method lowspin-roks: two-open-orbital singlet energy only,
  using --multi 3 for its triplet reference; LibXC GGA/global-hybrid GGA,
  exact J/K only. This is not a general ROKS nuclear-gradient implementation.

3. Composite methods: keep their built-in basis and corrections
  --functional r2scan-3c       def2-mTZVPP + D4 + gCP
  --functional b97-3c          def2-mTZVP + D3(BJ)/ATM + short-range correction
  --functional pbeh-3c         def2-mSVP + D3(BJ)/ATM + gCP
  --functional b3lyp-3c        def2-mSVP + D3(BJ)/ATM + gCP
  Select RKS or UKS explicitly; do NOT add --basis for the standard 3c recipe.
  A 3c name does not select a special grid or change the RI-JK workflow gates.
  Non-composite DFT: --dispersion MODEL [--d3-atm], --gcp auto|METHOD/BASIS.
  These corrections require matching parameters; see --help dispersion.

4. Basis and grid starting points (not universal accuracy guarantees)
  Ordinary DFT: def2-SVP for inexpensive checks; def2-TZVP for a larger-basis
  comparison. Both have been used in this project's molecular benchmarks.
  For tau-meta-GGA forces start with fine + tight_adaptive; compare against
  fine + none, then a denser unpruned grid if absolute grid convergence matters.
  Default is standard (75/302) + amg. The finer grid above is optional.
  fine means 99 radial nodes and a 590-point angular ceiling, not "unpruned".
  multizone/core_pruned are additional fixed profiles; multizone_light and
  multizone_loose trade more pruning for accuracy. Their measured errors on
  Isoprene-OH+O2 are geometry-specific, not a guaranteed force tolerance.
  For MD validate forces and energy drift over representative configurations.
  --help grid explains, in order, resolution AND angular pruning, all modes,
  point counts and keywords. Use @grid in an input file; no --grid flag exists.

Examples (8 threads)
  behemoth --xyz water.xyz --method rks --xc pbe0 --basis def2-tzvp --gradient --nproc 8
  behemoth --xyz radical.xyz --method uks --xc r2scan-3c --multi 2 --two-electron rijk --gradient --nproc 8

Input-file equivalent with an explicit grid (run: behemoth calculation.inp):
  method = UKS-RIJK r2scan-3c
  multi = 2
  nproc = 8
  todo = Gradient
  xyzfile = "radical.xyz"
  @grid
    level = fine
    pruning = tight_adaptive
  end
"#);
    text.push_str(COMMON);
    text
}

pub(super) fn hf() -> String {
    let mut text = String::from(
        r#"HF: Gaussian-basis Hartree-Fock
Usage: behemoth --help hf

1. References and single-point capabilities
E = energy; G = analytical nuclear gradient. --two-electron exact is default.
"#,
    );
    writeln!(
        text,
        "  {:<37} {:>10} {:>10}",
        "Reference / CLI selection", "Exact", "RI-JK"
    )
    .unwrap();
    for (label, method, multi) in [
        ("RHF: --method hf --multi 1", ElectronicMethod::Hf, 1),
        ("UHF: --method hf --multi >1", ElectronicMethod::Hf, 2),
        (
            "UHF: --method uhf (any multiplicity)",
            ElectronicMethod::Uhf,
            2,
        ),
        ("ROHF: --method rohf", ElectronicMethod::Rohf, 2),
        (
            "Two-open-orbital: lowspin-rohf",
            ElectronicMethod::LowspinRohf,
            3,
        ),
    ] {
        writeln!(
            text,
            "  {label:<37} {:>10} {:>10}",
            capability(method, multi, None, TwoElectronModel::Exact),
            capability(method, multi, None, TwoElectronModel::Rijk)
        )
        .unwrap();
    }
    text.push_str(
        r#"
  -- means unsupported. RI-JK includes RHF, UHF and high-spin ROHF gradients.
  --method hf chooses RHF/UHF from multiplicity; --spinpol does not override
  that Gaussian HF selection. Use --method rohf to request ROHF explicitly.
  lowspin-rohf is an experimental two-open-orbital singlet energy ansatz;
  --multi 3 specifies its triplet reference, not the target singlet spin.
  No functional is supplied for HF; --functional is a DFT option.

2. Two-electron approximation and workflow limits
  --two-electron exact|rijk    Four-centre J/K (default) or density-fitted J/K
  --jk-basis NAME              RI-JK auxiliary basis (default def2-universal-jkfit)
  HF normally stores four-centre integrals in RAM. Set direct_scf = true
  inside @scf if they will not fit. Set ri_aux = false to skip the fitted start.
  See --help scf for initial guesses, level shifts and open-shell options.
  RI-JK supports --gradient / --engrad, --opt, --hessian, --freq and
  --moldyn NVE|NVT. For field-free, unembedded RHF/UHF/high-spin ROHF,
  CPHF gives analytical Hessians and dipole derivatives for either backend.
  HF-3c includes the analytical D3(BJ), gCP and SRB corrections.
  Use todo = NumHessian or NumFreq to force numerical derivatives.
  RI-JK scans, paths and conformer search remain disabled.
  Exact RHF/UHF/ROHF: minimum optimization, scans, RDA/poor-man's NEB,
  Hessians/frequencies and NVE/NVT MD are wired.
  HF TS/IRC/spin-crossing drivers are not wired in the executable.
  --population, --localize boys|pipekmezey, --natorb, --wf2molden:
  available for single-determinant HF references, not lowspin-rohf.
  RHF TDHF/TDA: see --help response. CASCI: see --help casci.

3. Basis and settings
  --list basis lists installed orbital and fitting bases.
  def2-SVP is a small starting basis; compare def2-TZVP for basis sensitivity.
  HF has no XC quadrature, so @grid resolution/pruning does not tune HF.
  --method hf-3c selects the MINIX + D3(BJ) + gCP/SRB composite recipe;
  omit --basis for that recipe. Ordinary HF requires --basis.
  --eri-engine selects experimental HF energy integral algorithms; see --help all.

Examples (8 threads)
  behemoth --xyz water.xyz --method hf --basis def2-svp --two-electron rijk --gradient --nproc 8
  behemoth --xyz radical.xyz --method uhf --basis def2-tzvp --multi 2 --gradient --nproc 8
  behemoth --xyz radical.xyz --method rohf --basis def2-svp --multi 2 --energy --nproc 8
  Input-file method syntax: method = HF-RIJK (or UHF / ROHF / ROHF-RIJK).
"#,
    );
    text.push_str(COMMON);
    text
}

/// The pCCD manual page.
pub(super) fn pccd() -> String {
    r#"pCCD: pair coupled-cluster doubles (AP1roG)
Usage: behemoth --help pccd

1. What it is
  A seniority-zero wavefunction: every spatial orbital is empty or doubly
  occupied, and the cluster operator moves electron PAIRS only. That makes it
  a mean-field-cost description of strong correlation -- its amplitude
  equations are cheaper than MP2's, because they touch only integrals diagonal
  in both pair indices, two N x N matrices.

  method = HF pCCD       (also oo-pCCD, AP1roG); settings in @pccd, written
                         without the pccd_ prefix:
  @pccd
    frozen_core = auto
  end

2. Orbital optimisation is ON by default, and should stay on
  pCCD's exponential ansatz gives size EXTENSIVITY. Size CONSISTENCY needs the
  orbitals optimised as well (Boguslawski 2014a/2014b). Without it, two
  fragments at infinite separation do not give the sum of their energies, so
  binding energies and reaction energies come out wrong.
    orbital_optimisation = false    in @pccd: bare pCCD, for comparison only

  Orbital optimisation does not converge on every system: water/cc-pVDZ stalls
  near |g| = 8e-3 after 200 iterations where water/6-31G converges easily.
  Raise max orbital iterations, or fall back to the unoptimised model and say so.

3. FROZEN CORE -- on by default; keep it (in @pccd)
    frozen_core = auto | none | N | unfreeze(Ne)
    frozen_virtual = N                virtuals dropped from the top
  N counts frozen pairs. unfreeze(Ne) counts electrons restored from the
  chemical core. For the basis-dependent auto rule see --help frozen-core.
  The core is not correlated and not rotated, matching PyBEST, but it still
  screens the valence through an inactive Fock operator -- freezing is not
  deleting. Core counts come from one table shared with every correlated
  method (1s for Li-Ne, 1s2s2p for Na-Ar, 1s2s2p3s3p for K-Kr).
  Use a suitable core-valence basis to include core correlation.

4. Integrals
    method = HF-RIJK pCCD    density-fitted pCCD on the RI-JK reference
    aux = BASIS              in @pccd: auxiliary basis; default <orbital-basis>-rifit
  Fitting buys less here than in MP2: the amplitude equations need only
  pair-diagonal integrals, so RI relieves the N^3 tensors of the orbital
  gradient and little else.

5. Scope
  Closed-shell only, from an RHF reference. This is feature parity, not a gap:
  a singly occupied orbital contradicts seniority zero, and neither PyBEST nor
  QuAcK implements an open-shell pCCD. Energies only -- no gradients, so no
  optimisation, frequencies or dynamics.

6. Validation
  Water/6-31G against PyBEST 2.2.0 RpCCD and ROOpCCD, all-electron and
  ncore = 1, agrees to 1.8e-8 Eh in every case.
"#
    .to_string()
}

/// Input syntax, branch selection and approximations for spin-adapted CC2.
pub(super) fn cc2() -> &'static str {
    r#"CC2 and RI-CC2 on closed-shell RHF

  method = HF RI-CC2
  basis = cc-pvdz
  auxbasis = cc-pvdz-rifit
  todo = Opt Freq
  @cc2
    roots = 3
    root = 1
    spin = singlet
    frozen_core = auto
    tolerance = 1e-9
    pole_tolerance = 1e-9
    max_iterations = 80
  end

Use method = HF CC2 without auxbasis for conventional integrals.
RI-CC2 fits the correlation integrals only. The default auxiliary
basis follows the orbital basis. Both versions use multi = 1.

Omit @cc2 for the ground state. Set roots = N for a spectrum.
Give root = 0 for ground-state derivatives alongside a spectrum,
or root = 1 to N for an excited state in the chosen spin sector.
A positive root alone also requests that many roots. Choose singlet
(default) or triplet. Use several roots for overlap tracking in
geometry jobs. Right singles character is followed from the initial
geometry. Ambiguous assignments and unresolved state derivatives stop.

Gradient, Opt, Hessian and Freq use analytical derivatives of the
selected total energy. Freq includes analytical IR intensities.
NumFreq and NumHessian force differences of analytical gradients.
For frozen_core, auto uses the orbital basis and chemical core. An integer
keeps that many pairs frozen. To restore electrons see --help frozen-core.
Tolerances are in hartree. In-core memory grows with the orbital
and doubles spaces. The solver targets isolated real excitations
accessible from singles. Orbital analysis refers to the RHF reference.

CLI equivalents include --method cc2 or ri-cc2, --cc2-roots N,
--cc2-root I, --cc2-spin singlet|triplet, --cc2-frozen-core POLICY,
--cc2-aux BASIS, --cc2-tolerance, --cc2-pole-tolerance and --cc2-max-iterations.
"#
}

/// Document the selected energy, the triples convention and the
/// distinction between analytical and numerical second derivatives.
pub(super) fn eom() -> &'static str {
    r#"EOM-EE-CCSD on a conventional closed-shell RHF reference

  method = HF EOM-CCSD
  basis = cc-pvdz
  todo = Opt Freq
  @eom
    roots = 3
    root = 1
    spin = singlet
    algorithm = auto
    frozen_core = auto
    tolerance = 1e-9
    max_iterations = 100
  end

Use multi = 1 even for spin = triplet. Use roots = N for a spectrum.
A bare EOM-CCSD single point requests one singlet and reports the CCSD
ground energy. Specify root = 1 to N for an excited-state total energy
or derivative, or root = 0 for CCSD. A positive root alone requests at
least that many roots. In geometry jobs several roots allow AO-overlap
tracking by the normalized right singles. Only isolated, real roots
accessible from singles are supported. For frozen_core, use auto (default),
none, the number of pairs to freeze or unfreeze(Ne) to restore electrons.
See --help frozen-core for the basis-dependent auto rule.

Both EOM-CCSD and RI-EOM-CCSD support analytical gradients and geometry
optimization. Hessian and Freq use central differences of analytical
gradients. NumHessian and NumFreq use the same route. IR intensities
use finite differences of the relaxed dipole.

  method = HF RI-EOM-CCSD
  basis = cc-pvdz
  auxbasis = auto
  @scf
    direct_scf = true
    ri_aux = false
  end

Use the same @eom controls as above. RI fits the correlation integrals in
the CCSD and EOM equations. The default auxiliary basis for cc-pvdz is
cc-pvdz-rifit. Choose a matching correlation basis explicitly if needed.
The optional @scf block avoids keeping the four-centre RHF integrals in
memory. The RHF reference always uses exact Coulomb and exchange.
RI requires algorithm = auto or compact. RI-EOM-CCSD* is unavailable.

Use method = HF EOM-CCSD* for the Stanton–Gauss final-state triples
correction with analytical gradients. Root numbers follow the parent
CCSD spectrum. Corrected excitation energies are relative to CCSD.
EOM-CCSD* Hessian and Freq automatically use numerical differences.
The separate Bartlett EOM-CCSD(T) method is unavailable.
The default algorithm = auto uses the compact in-memory schedule for
EOM-CCSD and the original schedule for EOM-CCSD*. Use algorithm = legacy
for the original full graph or algorithm = compact for the reduced
memory schedule (ordinary EOM-CCSD only). Both use the same equations.
Conventional EOM-CCSD and EOM-CCSD* require stored four-centre integrals.
Set memory for the orbital and doubles spaces even with RI. Orbital analysis
uses the RHF reference.

CLI flags include --method eom-ccsd, ri-eom-ccsd or eom-ccsd-star,
--eom-aux BASIS for RI, --eom-roots N,
--eom-root I, --eom-spin singlet|triplet, --eom-frozen-core POLICY,
--eom-algorithm auto|compact|legacy, --eom-tolerance and --eom-max-iterations.
"#
}

/// The CCSD manual page.
pub(super) fn ccsd() -> String {
    r#"CCSD, CCSD(T), UCCSD, UCCSD(T): coupled-cluster singles and doubles
Usage: behemoth --help ccsd

1. What it is
  Closed shell: spin-adapted CCSD on an RHF reference, PySCF's production
  equations (two ring intermediates), the particle-particle ladder over packed
  symmetric/antisymmetric pairs, every o^3 v^3 term one threaded GEMM, Jacobi
  updates with DIIS from MP2 amplitudes; (T) by fused occupied- or
  virtual-triple loops. Open shell: UCCSD and UCCSD(T) on a UHF or ROHF
  determinant, T1-dressed, on Cholesky or RI factors; ROHF-(T) runs in
  semicanonical ROHF orbitals.

  UHF-based UCCSD(T) can be sensitive to spin contamination. Compare the
  reference <S^2> with S(S+1), where S = (multi - 1)/2. A pure doublet
  has 0.75. Check the occupied orbitals and compare with high-spin ROHF
  at the same geometry, basis, frozen core and integral settings.

  Coupled cluster follows its Hartree-Fock reference on the method line; the
  integrals are part of the name, as for MP2 and RI-MP2:

  method = HF CCSD(T)           exact integrals (CCSD without the triples)
  method = HF RI-CCSD(T)        density-fitted; fitting basis from auxbasis
  method = HF CD-CCSD(T)        Cholesky vectors; threshold in @ccsd
  method = HF-RIJK CCSD         fitted RHF, conventional CCSD integrals rebuilt after SCF
  method = HF-RIJK RI-CCSD      fitted RHF and fitted CCSD correlation
  method = HF-RIJK RI-CCSD(T)   fitted RHF and RI correlation including triples
  Plain CCSD(T) still requires conventional HF. The new mixed CCSD path is energy only.
  method = UHF RI-CCSD(T)       UCCSD(T) on UHF (also spelled UHF RI-UCCSD(T))
  method = ROHF CD-CCSD(T)      UCCSD(T) on ROHF
  auxbasis = auto               RI fitting basis, exactly as for RI-MP2: auto (the
                                default) is each atom's <basis>-rifit; or a name;
                                per element with auxbasis[O] = ...

  The settings below go in an @ccsd block, written without the ccsd_ prefix:
  @ccsd
    frozen_core = auto
  end

2. FROZEN CORE -- on by default
    frozen_core = auto | none | N | unfreeze(Ne)
  N counts frozen pairs. unfreeze(Ne) counts electrons restored from the
  chemical core. For the basis-dependent auto rule see --help frozen-core.
  The same core table as every correlated method (1s for Li-Ne, 1s2s2p for
  Na-Ar, ...). Keep auto for a valence basis. Use a core-valence orbital
  basis when including core correlation.

3. Integrals (CCSD, RI-CCSD or CD-CCSD on the method line)
  Plain UCCSD has no four-index route: it runs on Cholesky vectors at 1e-10.
    cholesky_threshold = 1e-8             CD-CCSD decomposition threshold
    ladder = auto | stored | direct       stored V+- pair matrices (~v^4/4
                                          doubles) or rebuilt from the factors
                                          each iteration; auto stores when they fit
  The MO integrals stay in memory; `memory` must hold about o v^3 + v^4/2
  doubles with a stored ladder.

4. Convergence
    energy_tolerance = 1e-8      change of the correlation energy
    amplitude_tolerance = 1e-6   2-norm of the amplitude update
    max_iterations = 100

5. Perturbative triples
    triples = auto | occupied | virtual   occupied triples i >= j >= k with fused
                                          GEMMs (fastest, as MRCC's talg=occ) or
                                          virtual triples a >= b >= c (least memory);
                                          auto takes occupied when it fits `memory`
  (T) reports the minimum absolute denominator over allowed spin triples.
  Zero and numerically unresolved denominators stop the calculation.
  A nonpositive orbital gap triggers a warning. Check the occupation and
  the size of (T) in that case. No level shift or damping is applied.

6. Scope
  Energies only: no gradients and no CCSD density.
"#
    .to_string()
}

pub(super) fn mp2() -> String {
    let mut text = String::from(
        r#"MP2: second-order perturbation theory
Usage: behemoth --help mp2

1. Implemented executable methods
E = energy; G = analytical nuclear gradient.
"#,
    );
    writeln!(
        text,
        "  {:<10} {:<22} {:<20} {:>8}",
        "Keyword", "Reference", "CLI core treatment", "Support"
    )
    .unwrap();
    for (keyword, method, multi, reference, core) in [
        (
            "mp2",
            ElectronicMethod::Mp2,
            1,
            "closed-shell RHF",
            "frozen core (auto)",
        ),
        (
            "ri-mp2",
            ElectronicMethod::RiMp2,
            1,
            "closed-shell RHF",
            "frozen core (auto)",
        ),
        (
            "ump2",
            ElectronicMethod::Ump2,
            2,
            "UHF, closed/open shell",
            "frozen core (auto)",
        ),
        (
            "ri-ump2",
            ElectronicMethod::RiUmp2,
            2,
            "UHF, closed/open shell",
            "frozen core (auto)",
        ),
    ] {
        writeln!(
            text,
            "  {keyword:<10} {reference:<22} {core:<20} {:>8}",
            capability(method, multi, None, TwoElectronModel::Exact)
        )
        .unwrap();
    }
    text.push_str(
        r#"
  HF MP2 and HF RI-MP2 require a closed shell. UHF MP2 and UHF RI-MP2
  support other multiplicities. Set the frozen core in @mp2 and use
  auxbasis to select the correlation fit on either reference.
  method = HF-RIJK MP2       fitted RHF, conventional MP2 integrals rebuilt after SCF
  method = HF-RIJK RI-MP2    fitted RHF and fitted MP2 correlation
  Both RI-JK references support closed-shell energies and analytical gradients.
  Choose the SCF fitting basis with jk_basis inside @scf. The top-level
  auxbasis controls only RI-MP2. These two fits are independent.
  No CLI switch selects SCS/SOS scaling.

  FROZEN CORE in @mp2 (--mp2-frozen-core)
    frozen_core = auto               default for MP2, UMP2 and RI variants
  With cc-pVDZ on water, HF treats all ten electrons and MP2 correlates
  eight. The oxygen 1s pair stays frozen. With a recognized cc-pCV or
  cc-pwCV orbital basis, auto correlates every explicit electron.
    frozen_core = 1                  keep one pair frozen
    frozen_core = unfreeze(8e)       release four pairs from the chemical core
    frozen_core = none               correlate every explicit electron
  Choose one value. A release applies once per molecule. Check that the
  chemical core is large enough and use a suitable core-valence basis.
  See --help frozen-core or docs/frozen-core.md for examples and ECPs.

  ROHF-MP2 remains unavailable.

2. Correlation fitting
  RI-MP2 and RI-UMP2 select fitted correlation integrals.
  All four methods use conventional SCF by default. Closed-shell MP2
  and RI-MP2 also accept HF-RIJK with todo = Energy or Gradient.
  Open-shell inputs: UHF-RIJK MP2 or UHF-RIJK RI-MP2 for energy,
  analytical gradient, optimization, Hessian or frequencies.
  The analytical derivatives include the SCF fitting metric and,
  for RI correlation, the independent MP2 fitting metric. Conventional
  MP2 still builds four-centre integrals after the fitted SCF.
  Use conventional J/K for the MP2 natural orbital driver.
  Select the correlation basis with auxbasis.
  Default correlation fit: <orbital-basis>-rifit, if that local file exists;
  aug-cc-pvxz-rifit are Weigend's aug-cc-pVXZ-RI sets.
  Examples: cc-pvdz -> cc-pvdz-rifit; def2-tzvp -> def2-tzvp-rifit.
  To choose an auxiliary basis explicitly, use top-level auxbasis in an input
  file. auxbasis = auto selects the matching file, including atom-wise bases.
  Missing automatic matches are errors; a JKFIT basis is not a correlation fit.

3. Tasks, basis and convergence
  All four analytical gradients drive minimum optimization, scans,
  RDA, poor-man's NEB and NVE/NVT MD with the exact SCF backend.
  For field-free molecules without embedding, todo = Hessian or Freq
  uses the analytical force constants and relaxed dipole derivatives.
  Use NumHessian or NumFreq to force numerical differences.
  The in-core Hessian needs additional memory for the orbital and
  amplitude response. ROHF, TS, IRC and spin crossing are unsupported.
  --natorb additionally computes the relaxed MP2/RI-MP2 density; this can
  require gradient-response work even for an energy request.
  SCF-reference --population / --localize / --wf2molden work in the energy
  reporting path; they are not a general set of correlated MP2 properties.
  Starting orbital choices: cc-pVDZ then cc-pVTZ for a basis-convergence
  check; def2 bases are also available. Converge basis/core choices for the
  target observable before comparing methods. --list basis lists local files.
  MP2 itself has no XC grid; DFT pruning settings do not accelerate it.

Examples (8 threads)
  behemoth --xyz water.xyz --method mp2 --basis cc-pvdz --gradient --nproc 8
  behemoth --xyz water.xyz --method ri-mp2 --basis def2-tzvp --gradient --nproc 8
  behemoth --xyz radical.xyz --method ump2 --basis cc-pvdz --multi 2 --energy --nproc 8
  behemoth --xyz radical.xyz --method ri-ump2 --basis cc-pvdz --multi 2 --freq --nproc 8

Input-file example (run: behemoth calculation.inp):
  method = HF RI-MP2
  basis = cc-pvdz
  auxbasis = auto
  multi = 1
  nproc = 8
  todo = Hessian Freq
  xyzfile = "water.xyz"
"#,
    );
    text.push_str(COMMON);
    text
}

pub(super) const BASIS: &str = r#"Basis selection
Usage: behemoth --help basis

  --list basis          List local orbital and auxiliary basis files
  --basis NAME          Gaussian orbital basis; names are case-insensitive
  --jk-basis NAME       RI-JK SCF J/K fit (default def2-universal-jkfit)
  auxbasis = NAME       Input-file RI-MP2, RI-CCSD(T) or RI/RIJK-CASCI auxiliary basis
                        (not a synonym for the SCF --jk-basis flag)

Ordinary HF/DFT: def2-SVP for inexpensive checks; compare def2-TZVP for a
larger polarized basis. MP2: cc-pVDZ -> cc-pVTZ is a starting convergence
sequence, not a guarantee of converged correlation energy.
Diffuse functions can matter for anions and weakly bound electrons; verify
element coverage, basis convergence and the selected fit for your system.
Orbital, JKFIT and RIFIT files serve different purposes; do not interchange them.
Basis-family background: ORCA manual, "Basis Sets":
https://www.faccts.de/docs/orca/6.1/manual/contents/essentialelements/basisset.html

3c methods supply their fitted basis AND corrections: omit --basis when
using the standard hf-3c/b97-3c/r2scan-3c/pbeh-3c/b3lyp-3c recipe.
xTB/TASI have method-internal bases. NAO species recipes are a separate
experimental backend, not Gaussian basis/pruning choices (see --help all).
Input files support mixed atom-wise bases; see --help input and examples/.

Grid resolution/pruning is independent of orbital and auxiliary bases.
Related: --help hf, --help dft, --help mp2, --help grid; --help for the index.
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dft_tables_follow_current_single_point_gradient_gates() {
        #[cfg(feature = "libxc")]
        {
            for (functional, rks, uks) in [
                ("svwn5", "E+G", "E+G"),
                ("pbe", "E+G", "E+G"),
                ("r2scan", "E+G", "E+G"),
                ("pbe0", "E+G", "E+G"),
                ("tpssh", "E+G", "E+G"),
            ] {
                assert_eq!(
                    capability(
                        ElectronicMethod::Rks,
                        1,
                        Some(functional),
                        TwoElectronModel::Rijk
                    ),
                    rks
                );
                assert_eq!(
                    capability(
                        ElectronicMethod::Uks,
                        2,
                        Some(functional),
                        TwoElectronModel::Rijk
                    ),
                    uks
                );
                let help = dft();
                let row = help
                    .lines()
                    .find(|line| line.split_whitespace().any(|word| word == functional))
                    .unwrap();
                let cells: Vec<_> = row.split_whitespace().rev().take(4).collect();
                assert_eq!(cells, [uks, rks, "E+G", "E+G"]);
            }
        }
        assert!(dft().contains("--list func"));
        assert!(dft().contains("--help grid"));
        assert!(dft().contains("Default is standard (75/302) + amg"));
        assert!(dft().contains(
            "RI-JK scans, paths and conformer search remain disabled"
        ));
    }

    #[test]
    fn hf_and_mp2_tables_preserve_reference_and_backend_limits() {
        assert_eq!(
            capability(ElectronicMethod::Hf, 1, None, TwoElectronModel::Rijk),
            "E+G"
        );
        for method in [ElectronicMethod::Uhf, ElectronicMethod::Rohf] {
            assert_eq!(capability(method, 1, None, TwoElectronModel::Rijk), "E+G");
        }
        // Restricted gradients include the derivative of the JK fit.
        for method in [ElectronicMethod::Mp2, ElectronicMethod::RiMp2] {
            assert_eq!(capability(method, 1, None, TwoElectronModel::Rijk), "E+G");
            assert_eq!(capability(method, 2, None, TwoElectronModel::Rijk), "--");
        }
        for method in [ElectronicMethod::Ump2, ElectronicMethod::RiUmp2] {
            assert_eq!(capability(method, 1, None, TwoElectronModel::Rijk), "--");
        }
        for method in [ElectronicMethod::Ump2, ElectronicMethod::RiUmp2] {
            assert_eq!(capability(method, 2, None, TwoElectronModel::Exact), "E+G");
        }
        assert!(mp2().contains("CLI core treatment"));
        assert!(mp2().contains("No CLI switch"));
        assert!(hf().contains("--spinpol does not override"));
    }
}

/// Show a complete method block for a fitted neutral excitation. Root 0
/// selects the MP2 reference correction with the same scaling and fit.
pub(super) fn adc2() -> &'static str {
    r#"Neutral ADC(2) on conventional closed-shell RHF

  method = HF RI-SCS-ADC(2)
  basis = cc-pvdz
  auxbasis = cc-pvdz-rifit
  todo = Opt Freq
  @adc2
    roots = 3
    root = 1
    spin = singlet
    frozen_core = auto
    tolerance = 1e-9
    pole_tolerance = 1e-9
    max_iterations = 80
  end

Use HF followed by one of the following six methods.

  Conventional     Fitted            Same spin    Opposite spin
  ADC(2)           RI-ADC(2)             1              1
  SCS-ADC(2)       RI-SCS-ADC(2)        1/3            6/5
  SOS-ADC(2)       RI-SOS-ADC(2)         0             1.3

RI fits the correlation and excitation integrals. Omit auxbasis
to use the orbital basis's matching RIFIT set. Use multi = 1 even
for spin = triplet. Spin scaling applies to the MP2 energy and
second-order response terms. This is strict neutral ADC(2).

Omit @adc2 for the corresponding MP2 ground state. Set roots = N for
a vertical spectrum. To differentiate a spectrum, specify root = 1
through N within its singlet or triplet sector, or root = 0 for ground.
A positive root alone requests at least that many roots. A geometry
job tracks the initial singles character within the search window.
Use a larger window near crossings. Derivatives require an isolated
singles-accessible root separated from folded doubles poles.

Gradient, Opt, Hessian and Freq use analytical derivatives of the
selected total energy. Freq includes analytical IR intensities.
NumFreq and NumHessian displace the analytical gradient.
For frozen_core, auto uses the orbital basis and chemical core. An integer
keeps that many pairs frozen. To restore electrons see --help frozen-core.
Residual and pole tolerances are in hartree. The in-core Davidson
vectors contain singles and doubles. Orbital output is for RHF.

CLI method names are adc2, scs-adc2, sos-adc2, ri-adc2, ri-scs-adc2
and ri-sos-adc2. The corresponding switches are --adc2-roots N,
--adc2-root I, --adc2-spin singlet|triplet, --adc2-frozen-core POLICY,
--adc2-aux BASIS, --adc2-tolerance, --adc2-pole-tolerance and --adc2-max-iterations.
"#
}
