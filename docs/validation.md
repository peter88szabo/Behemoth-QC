# Molecular validation

The molecular regression suite compares Behemoth-QC with a separate build of the original Behemoth program. Agreement measures compatibility between the two builds. The [external reference tests](#external-reference-tests) use stored values from other programs and published tables. The [method references](#references) identify the papers behind each calculation.

## Reproduce the checks

Use a release build with the default native libraries. Limit each BLAS call to one thread. Run the longer groups individually if you need to isolate a discrepancy.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=2
cargo test --release --locked --test engine --test cli --test library_molecules --test extended_methods --test molecular --test examples --test spectroscopy --test vibronic_replay --test gw_convergence --test ri_eom -- --test-threads=1
cargo test --release --locked --test cli functional_catalogue_water_energies -- --ignored --exact --test-threads=1
cargo test --release --locked --test molecular -- --ignored --test-threads=1
cargo test --release --locked --test examples run_shipped_inputs -- --ignored --exact --test-threads=1
cargo test --release --locked --lib -- --test-threads=1
```

The first command validates the input files and runs the shorter integration tests. The next commands run the keyword survey, the twelve longer molecular groups, the complete example collection and the module tests. To select a single molecular group, run `cargo test --release --locked --test molecular singlet_spectra -- --ignored --exact --test-threads=1` or substitute another group name from the tables.

### Functional keyword and data checks

The [keyword survey](../validation/molecular/functional_energies.csv) is separate from the derivative benchmarks below. It checks every spelling printed by `--list func`, including alternate spellings of the same model. Each row gives the final energy from the original executable for [water](../examples/hf/water.xyz). We used two workers, STO-3G and the ordinary defaults for a restricted single point. Composite methods used their built-in orbital basis and corrections. All 141 keywords produced a total energy in each executable. The largest absolute difference was 5.0 × 10⁻¹¹ hartree at the precision of the original output. These 141 checks include all 116 keywords in the earlier menu. They do not measure the number of distinct functionals or their derivative support.

We also tested the eight historical [TASI checkpoints](tools.md#historical-tasi-baselines) with the same water geometry. Every printed energy matched the reference. Specifying `tasi_chonclsf_parameters.json` gave the same result as leaving `--tasi-params` unset.

### Fitting and orbital bases

We compared the angular momentum, primitive count, exponent order and contraction coefficients for the [additional basis sets](basis.md). The 21 fitting profiles contained 374 element records and 18,583 exponent/coefficient rows across 15,355 contracted shells. All matched exactly with local extensions enabled. Of these records, 346 are bundled. The two dual sets and the Li, Na and Mg extensions to four core–valence sets contributed the other 28 records. The uncontracted cc-pVTZ orbital table matched for all 35 elements. A missing optional record must stop a calculation that names it.

The following comparisons used a closed-shell singlet, the first atom at the origin and the second on the positive z axis. The first three rows used cc-pVDZ orbitals. We selected each fit explicitly and checked its name in the Behemoth-QC result. The RI-MP2 total includes the HF reference and the frozen-core correlation energy.

| Calculation | Bond length (Å) | Cases | Largest absolute difference in total energy (hartree) |
|---|---:|---:|---:|
| CO, RI-MP2, all additional correlation fits | 1.128 | 15 | 4.1 × 10⁻¹¹ |
| CO, RI-JK PBE0, all additional JK fits | 1.128 | 6 | 4.2 × 10⁻¹¹ |
| LiF, NaF and MgO, RI-MP2 with `aug-cc-pwcvdz-ri_mrcc` | 1.565, 1.926, 1.749 | 3 | 4.6 × 10⁻¹¹ |
| H₂, HF/cc-pVTZ-unc | 0.740 | 1 | 3.8 × 10⁻¹¹ |

### External embedding protocol

The [Python driver](../src/embedding/wrappers/) example places charges of +0.1 and −0.1 e at (2.4, −0.7, 0.6) and (−2.0, 0.5, 0.0) Å around water. We tested HF/STO-3G, PBE/STO-3G, the default r²SCAN/def2-SVP calculation, TASI and GFN1-xTB. The five energies, 45 QM gradient components and 30 point-charge gradient components matched the original external driver at printed precision. These checks cover one call at a time, including units, dimensions and file handling. A coupled trajectory in an external MM program was outside the test.

```sh
BEHEMOTH_BIN="$PWD/target/release/behemoth" python3 -m unittest discover -s src/embedding/wrappers -p 'test_*.py'
```

## Workspace compatibility

The packaging regression compared the four-member workspace on Linux x86-64
with the preceding Behemoth-QC 0.1.0 binary archive (SHA-256
`7cb52ddfa945b7fee39dd4867ea55702a46180c1be019800bb182aa203040fcf`).
Both executables ran the same inputs under `examples/` with the default native
libraries. All JSON fields except elapsed time matched exactly. The two
gradient calculations each compared nine Cartesian components. The ab initio
and DFT examples use def2-SVP, including its ECP for gold.

| Example input | Energy from both binaries (hartree) | Other quantities checked |
|---|---:|---|
| `hf/water_energy.inp` | −75.96075600574514 | Dipole |
| `xtb/water_gfn1.inp` | −5.768585308008781 | Gradient |
| `dft/water_rks_b3lyp_gradient.inp` | −76.35704899686392 | Gradient |
| `ecp/auh_hf.inp` | −135.3432592729045 | 20 explicit electrons |
| `ecp/auh_pbe.inp` | −136.3542416804124 | 20 explicit electrons |

Two standalone tests check the native interfaces against analytical values.
The Libxc test evaluates LDA exchange and its fourth derivative. The
libecpint test evaluates a displaced Gaussian potential, its gradient and
all Cartesian second derivatives. An independent Rust client ran the
[water spectrum example](library.md#construct-a-job-in-memory) with a fresh
lockfile and no Python dependency. The same Python wheel passed the four
installed-package tests on CPython 3.12 and 3.14. These exercise all five
GFN1-xTB calls and invalid input handling. The [packaging guide](../packaging/README.md)
gives the local build and test commands.

## Reference calculations

In the JSON fixtures under `validation/molecular/` and `validation/response/`, the `input` array holds one line of a Behemoth-QC input file per entry. To recreate a calculation, write those lines in order to a `.inp` file. Each atom in the `xyz` block has its own line.

Each entry in `validation/molecular/*.json` contains a complete calculation input with its coordinates, charge, multiplicity, basis and relevant settings. The input spelling follows the Behemoth-QC reader. References are final molecular energies, including any requested correlation and geometry-dependent corrections. For a selected state, the total includes its excitation energy. Repeated jobs test different tasks or routes for the same molecule. The counts measure test coverage. Multiple calculations on the same molecule are statistically dependent.

| Group | Calculations | Quantities checked |
|---|---:|---|
| `molecular_reference_methods` | 82 | Closed and open-shell HF, HF-3c, MP2, CCSD, perturbative triples, direct RPA, RI variants and GFN1-xTB |
| `closed_shell_catalogue` | 399 | 133 named entries on H₂O, with energy, gradient and vibrational jobs |
| `open_shell_catalogue` | 399 | The corresponding doublet NH₂ calculations |
| `electronic_response` | 108 | 240 excitation energies and oscillator strengths, including 42 selected-state gradients |
| `additional_models` | 44 | C-PCM, COSMO, D3 variants, D4, gCP, integral-direct SCF, analytical and numerical force constants |
| `closed_shell_conventional` | 266 | Gradients and force constants with conventional SCF integrals for 133 named entries |
| `open_shell_conventional` | 224 | The same controls on NH₂ for the 112 entries that can also use fitted SCF |
| **Total** | **1,522** | **590 gradients, 549 Cartesian Hessians, 549 frequency and IR spectra, and 549 Gibbs corrections** |

Most tests use def2-SVP. Composite recipes use the orbital basis specified by the recipe. GFN1-xTB uses its own valence parametrization. The DFT count includes aliases and 21 ground-state double hybrids. The totals include four GFN1-xTB jobs with six-decimal reference energies. It covers the named entries selected by the program, including the common functional list. Arbitrary user assemblies of raw LibXC IDs are outside that count. The unrestricted double hybrids specify conventional SCF. The two conventional control groups omit 42 duplicate open-shell derivative jobs. The fitting treatment of the perturbative correlation is a separate choice. The test checks the actual fitting routes as well as the results.

The response group includes CIS and TDHF, coupled TDDFT and its Tamm–Dancoff approximation, restricted singlets and triplets, open shells, exact and fitted integral paths, and several solvers. Excited-state gradients require the third exchange-correlation derivative. The [input guide](input.md) explains the response and nonlocal-correlation restrictions.

## Functional coverage for excitation energies and state gradients

The separate `validation/response/` files compare 1,224 calculations. Together with the 1,522 calculations above they give 2,746 repeatable cases. The survey starts from the 112 entries outside the ground-state double hybrids. Each spin channel contains two calculations per supported entry, coupled TDDFT and TDA. Each vertical calculation compares three energies and three oscillator strengths. The gradient tests compare the selected state, total energy and all Cartesian components. The same geometry can occur in several groups.

| Test group | Jobs | Observable |
|---|---:|---|
| `singlet_spectra` | 212 | 636 singlet roots of water |
| `triplet_spectra` | 212 | 636 triplet roots of water |
| `radical_spectra` | 212 | 636 unrestricted roots of NH₂ or CH₃ |
| `singlet_gradients` | 196 | Lowest singlet on water |
| `triplet_gradients` | 196 | Lowest triplet on water |
| `radical_gradients` | 196 | First unrestricted root on NH₂ or CH₃ |

The unrestricted coupled M06-HF response on NH₂ has an indefinite stability matrix in both programs. The corresponding coupled tests use CH₃. An unstable response on the original molecule remains a failure for that geometry.

The direct numerical counts exclude unsupported jobs. Six nonlocal hybrid entries lack the required response kernel in both programs. Another five functionals lack third derivatives for gradients in both programs, and PBEh-3c supports only the vertical response. The gradient groups include 36 jobs across six r²SCAN entries, testing three spin cases and both TDDFT and TDA.

For ωB97X-D and ωB97X-D3, the original gradient command adds a second geometry-dependent correction compared with the total obtained from the spectrum. These two functionals are included in the vertical comparisons. Their gradient totals from the original command are unsuitable as regression targets. `selected_state_counts_the_dispersion_energy_and_force_once` instead compares the total with the reference plus excitation energy and differentiates the independently computed total at two displaced geometries. Both displacements use unpruned angular grids to avoid changing angular orders in the finite difference.

## Comparison rules

The test reads the final energy, checks array lengths and compares every finite component. It checks which Hessian route ran. Frequencies are compared after projecting translations and rotations. Cartesian force constants are compared before projection. Scalar oscillator strengths avoid an arbitrary eigenvector sign. A near-degeneracy may still require comparing state subspaces.

| Quantity | Maximum absolute error allowed |
|---|---:|
| Total energy | 10⁻⁸ Eh |
| Energy from a six-decimal thermochemistry table | 5.1 × 10⁻⁷ Eh |
| Cartesian gradient | 10⁻⁷ Eh/bohr |
| Cartesian Hessian | 10⁻⁷ Eh/bohr² |
| Harmonic frequency | 0.01 cm⁻¹ |
| IR intensity | 0.001 km/mol |
| Gibbs correction | 10⁻⁶ Eh |
| Excitation energy | 10⁻⁶ eV |
| Oscillator strength | 10⁻⁶ |

Several tolerances reflect the precision of the original output. In particular its printed frequencies have two decimal places. Changing the fixtures to the output of the program under test would defeat this comparison. Verify any change against the underlying Hamiltonian, spin, basis and derivative convention first.

## Additional library tests

`tests/library_molecules.rs` checks 61 cases directly through the Rust library using `validation/library/molecules.json`. These cover all 25 OPLS and 21 TraPPE solvent templates, SPC/Fw water, three embedded water-pair calculations, three open-shell xTB treatments and eight short molecular dynamics trajectories. Each solvent template is duplicated with a separation based on its spatial extent. Small, deterministic displacements exercise the gradient. Molecular dynamics checks compare the step count, positions and velocities after five seeded steps, with four integrators in both NVE and NVT. A five-step test verifies the integration path. Ensemble convergence would require longer trajectories.

`tests/engine.rs` includes independent differential checks of MP2 with a fitted SCF reference, automatic symmetry numbers, normal-mode dipole differences, explicit and automatic integral selection, and the two branches of a Cartesian ammonia inversion path. The path test allows the arbitrary sign of the imaginary eigenvector. The example tests additionally exercise effective core potentials, mixed bases and geometry searches.

## BSE input equivalence and GW failure status

The following vertical singlet test uses formaldehyde, RHF, 6-31G, the default core policy and three roots. Coordinates in Å are C (0, 0, 0), O (0, 0, 1.208) and H (0, ±0.943, −0.587). Energies are in eV.

| Method line | S₁ | S₂ | S₃ |
|---|---:|---:|---:|
| `HF G0W0 BSE` | 4.41213 | 9.55091 | 9.88995 |
| `BSE@G0W0@HF` | 4.41213 | 9.55091 | 9.88995 |
| `HF G0W0 BSE-full` | 4.41213 | 9.55091 | 9.88995 |
| `HF G0W0 BSE-TDA` | 4.44176 | 9.60140 | 9.96271 |
| `BSE-TDA@G0W0@HF` | 4.44176 | 9.60140 | 9.96271 |

Older versions ran the first row with TDA. The three coupled forms now reproduce the previous explicit coupled result. The two TDA forms reproduce the previous explicit TDA result. The printed wavelengths, oscillator strengths and state labels also agree within each group. This comparison checks the input selection at one geometry.

For `HF evGW BSE` on the same molecule, setting `sc_iterations = 1` in `@gw` leaves a residual of 0.1344285 Eₕ against a 10⁻⁶ Eₕ target. Previously the executable returned success, printed a spectrum and wrote BSE orbitals. It now exits with status 1 before the BSE solve. It retains the cycle diagnostics. A batch script should check the exit code before reading results. Use a fresh directory or a distinct job name so a previous calculation's output cannot be mistaken for new data.

| Additional command checks | Inputs | Expected outcome |
|---|---:|---|
| Water and NH₂, STO-3G, HF or PBE, evGW/evGW₀/qsGW, with and without BSE-TDA | 24 | One cycle fails, no final spectrum or BSE orbitals |
| Fitted evGW/BSE, evGW/cBSE and qsGW/BSE-TDA on water, def2-SVP-RIFIT | 3 | One cycle fails before a spectrum |
| Water, STO-3G, HF with G₀W₀, evGW, evGW₀ or qsGW followed by BSE | 4 | All finish successfully and print spectra |

The low-level Rust GW solvers still return diagnostic histories. Check `converged` before using a result. The sequential BSE drivers enforce the check for evGW and evGW₀. A low quasiparticle weight is a separate diagnostic. Run `cargo test --release --test gw_convergence` for the automated water regression.

## Correlated methods and workflows

`tests/extended_methods.rs` runs distributed input files in separate working directories and checks numerical output. The reference values come from the original program with the same basis, geometry, spin, active space and solver controls. Test tolerances apply to the printed observables.

| Check | System | Quantities |
|---|---|---|
| CASCI, CASSCF, pCCD, AC and NEVPT2 | H₂, H₂O, LiH, N₂ | Total energies and separately weighted AC0, ACn, AC1n and ffAC0 corrections |
| ADC(2), CC2, EOM-CCSD and variants | H₂O, LiH | Selected-root totals, Cartesian derivatives and signed CC2 frequencies at the input geometry |
| phRPAx, phRPAx-ACFD, Galitskii–Migdal | H₂O | Plasmon, both ACFD contractions, direct and exchange screening, first singlet and triplet |
| Direct RPA, GW, BSE, cBSE | H₂O, LiH | ACFD energy, forces, quasiparticle gap, singlets and triplets, static polarizability and C₆ |
| TD-B2PLYP and TDA-B2PLYP | LiH | Parent, direct, indirect and corrected first-root energies |
| Molecular dynamics | H₂O | Initial and fourth-step total energies on identical seeded NVE trajectories for HF and PBE |

Additional development comparisons included 84 double-hybrid vertical jobs on LiH (21 names, both spin channels, coupled and TDA response), 24 cBSE gradient jobs on water (PBE and PBE0, G₀W₀, evGW₀ and evGW, both spin channels, coupled and TDA response) and 16 GW window tests. Match the root and inspect near-degeneracies before comparing an individual transition weight. In an exactly degenerate orbital subspace the eigenvectors can rotate even when total intensities and energies agree.

The spin-crossing tests followed water singlet 1 and triplet 2 from the same distorted geometry with a fixed three-occupied, two-virtual quasiparticle window. G₀W₀ and evGW starting from HF converged in both response variants. The maximum difference between final Cartesian coordinates was below $5\times10^{-7}$ bohr. A separate PBE trial led to an unstable triplet in both programs. A failed trial is excluded from numerical comparisons of converged crossings.

Three H₂ transport jobs also compared the complete machine-readable results with the original calculation, including the bias sweep and transmission data. The frozen HF, self-consistent PBE and GW examples reproduced their respective reference JSON results.

The [one-level transport input](../examples/transport/resonant_level.json) goes through the same command as the molecular inputs. The `transport_cli` test compares both transmission directions against the [analytic Lorentzian](tools.md#matrix-model) and integrates that curve independently for the current. At 0.10 V the transmission at resonance is 0.64 per spin and the total current is 3.89461569 µA. Invalid JSON and an unsupported model version both give a nonzero exit status and leave standard output empty.

### RI-EOM-CCSD

The [independent excitation and gradient comparison](../validation/response/eom_ccsd/README.md) includes the PySCF reference roots and reproducible inputs for water and formaldehyde. `tests/ri_eom.rs` also compares stored and direct HF references and verifies that the standard and explicitly numerical Hessian and frequency requests use finite differences of analytical gradients.

The [EOM-CCSD timing tables](../validation/response/eom_ccsd/README.md#cost-of-a-selected-singlet) compare conventional and fitted correlation integrals for formaldehyde, acetone, acrolein, benzaldehyde and naphthalene. They include selected gradients, finite-difference Hessians, a test of the displacement size and [machine-readable timings and peak memory](../validation/response/eom_ccsd/timings.csv).

### Particle–hole exchange and Galitskii–Migdal

The [ring-series example](../examples/gw/water_drpa_ring_series.inp) uses an RHF reference, def2-SVP orbitals, def2-SVP-RIFIT integrals and the chemical frozen core. For a second check use H₂ at 2.00 Å. Both executables gave the following static convergence-radius estimates and the same stability decision at unit coupling.

| System | Direct radius | phRPAx radius | Exchange ring sum (hartree) | Absolute difference between exchange order two and RI-MP2 (hartree) |
|---|---:|---:|---:|---:|
| H₂O | 0.82933359 | 1.447101 | −0.271967122767 | 1.1 × 10⁻¹⁶ |
| H₂ at 2.00 Å | 0.53596087 | 0.615427 | Unstable triplet | 0 |

For water, the estimated radius crosses unity when including exchange. For stretched H₂ the triplet stability threshold is reached before physical coupling. The program still reports the perturbative coefficients and flags the instability. The PBE0 water control with a restricted Kohn–Sham reference produced only the direct series.

The spin weights explain why the ring sum differs from the standalone plasmon energy. To isolate this effect we repeated both standalone water calculations with `integrals = fitted` and `aux = def2-svp-rifit` in `@gw`. The printed channel contributions, each half of a trace difference, were −0.185331633344 and −0.119534204063 hartree for singlet and triplet. Their unweighted sum gave −0.304865837 hartree for `HF phRPAx`. Weighting them by 1/2 and 3/2 gave the exchange ring sum above, in agreement with `HF phRPAx-ACFD` using `kernel = antisymmetrized` and 21 coupling nodes (−0.271967123 hartree).

The six water inputs below use the same frozen-core RHF/def2-SVP reference, with oxygen at the origin and hydrogens at (0, 0, 0.95) and (0.89567, 0, −0.316663) Å. These standalone inputs use conventional four-centre integrals. The parent executable and Behemoth-QC agreed to all printed digits for the correlation energies and totals below.

| Water calculation | Correlation (Eh) | Total (Eh) |
|---|---:|---:|
| [phRPAx, plasmon](../examples/gw/water_phrpax.inp) | −0.304892007 | −76.265648013 |
| [phRPAx-ACFD, Coulomb](../examples/gw/water_phrpax_acfd.inp) | −0.181854474 | −76.142610479 |
| [phRPAx-ACFD, antisymmetrized](../examples/gw/water_phrpax_acfd_antisymmetrized.inp) | −0.272091930 | −76.232847935 |
| [GalMig-G0Wc](../examples/gw/water_galmig_g0wc.inp) | −0.406571648 | −76.367327653 |
| [GalMig-phRPAx](../examples/gw/water_galmig_phrpax.inp) | −0.481207499 | −76.441963504 |

The [phRPAx spectrum](../examples/gw/water_phrpax_spectrum.inp) gives T₁ = 8.34691 eV and S₁ = 9.30422 eV. Changing the method to `phRPAx-TDA` gives 8.47876 and 9.36082 eV, respectively. The [method guide](methods.md#choosing-the-rpa-energy) explains how the energy expressions weight the different spin channels.

A broader comparison covered 38 pairs of runs on that geometry. The RHF checks included conventional and fitted def2-SVP integrals. The UHF, restricted and unrestricted PBE50 and restricted and unrestricted PBE checks used STO-3G and conventional integrals. The two programs agreed to the printed precision on all 21 stable energy pairs and 116 printed roots in seven stable spectra, including oscillator strengths where available.

Both programs detected an unstable response in the ten PBE/STO-3G cases. Four spectrum or Galitskii–Migdal runs failed in both programs. In the six plasmon and ACFD cases the parent printed a diagnostic total with a warning. Behemoth-QC reports the unstable channels and stops before recording a total when an unstable channel contributes to the energy. The comparison excludes all ten cases from the numerical agreement counts.

A separate all-electron water/cc-pVDZ regression uses the QuAcK geometry and stored reference values. The first five singlet and five triplet roots agree within 0.000002 eV at the displayed precision. Both RHF and the closed-shell UHF limit give an antisymmetrized phRPAx-ACFD correlation energy of −0.277587733 Eh. The UHF value includes the spin-conserving and spin-flip sectors.

### Local MP2 reference

The fit was checked directly on H₂O, LiH and HF in def2-SVP. With the same frozen core and the same fit, the largest difference in fitted one-electron energies was below $7\times10^{-13}$ Eh. For a degenerate space the comparison used the sum of orbital projectors. All three comparisons gave a maximum absolute difference below $6\times10^{-12}$ in the AO coefficients of those projectors.

The response check on water used O at the origin and H at (0, 0, 0.95) and (0.89567, 0, −0.316663) Å. The input requested three roots per spin and conventional integrals in def2-SVP. The two programs agreed to the printed precision for all six excitation energies in the converged tests. For this system the default qsGW iteration failed to converge in both programs. With `sc_diis = 1`, `sc_damping = 0.5`, `sc_threshold = 1e-8` and an iteration limit of 480, both converged at cycle 35 and gave 7.65040 eV for the first triplet and 8.45425 eV for the first singlet.

Near a change of quasiparticle pole even a small rounding difference can change the self-consistent solution. In this example changing the first O–H distance by $10^{-13}$ Å changed one evGW excitation by 0.00059 eV in both programs. That sensitivity is numerical. Treat near-degenerate poles and weak spectral weights with particular care. Never interpret a spectrum from an unconverged quasiparticle calculation as a benchmark value.

### Further checks

The [dynamical BSE example](../examples/gw/water_bse_dynamical.inp) uses the water geometry from QuAcK, cc-pVDZ, frozen-core G₀W₀ on HF and five coupled singlet roots. With oxygen 1s frozen, the original and release programs give the same first-root static energy of 8.43647 eV and dynamical shift of −0.11803 eV. Orbitals 16 through 24 have a quasiparticle weight below 0.50. This is a regression test of the correction, and the warning should be considered when interpreting high virtual states.

The low-spin PBE test for H₂ starts from a triplet. The initial gradient-based DIIS iteration reaches its iteration limit. The subsequent BFGS optimization converges to −0.829069684085 Eh in both builds. At the same separation of 1.80 Å, singlet UNOSLGPT2 gives −1.0295000354 Eh on the unrestricted reference.

The periodic TASI regression also checks the limit of an isolated molecule. In the zero translation block the diagonal uses each orbital's onsite energy. Distinct orbitals on the same centre use the molecular off-diagonal coupling. This corrects an inconsistency in the original periodic implementation. The tests compare the isolated-cell matrices, energy and gradient against the molecular calculation, and check the interacting-cell forces against displacements.

## Finite-field properties

The GFN1-xTB check uses H₂ at 0.74 Å and H₂O with O at the origin and H at (0, 0, 0.95) and (0.89567, 0, −0.316663) Å. The electronic solution is restricted and neutral. The field step is in atomic units. The raw tensor uses a central difference of dipole component $i$ with respect to a field along $j$. For an exact static response the two mixed derivatives agree. Finite fields and incomplete electronic convergence can leave a residual difference.

| H₂O calculation | Field step | Isotropic polarizability (bohr³) | Absolute xz–zx difference (bohr³) |
|---|---:|---:|---:|
| Default SCF | 0.002 | 1.83075915 | 4.60 × 10⁻⁵ |
| Default SCF | 0.001 | 1.83084303 | 1.27 × 10⁻⁴ |
| Tight SCF | 0.002 | 1.83071572 | 4.68 × 10⁻⁶ |
| Tight SCF | 0.001 | 1.83069888 | 1.17 × 10⁻⁶ |
| Tight SCF | 0.0001 | 1.83069332 | 1.17 × 10⁻⁸ |

Use `set_scf_energy_threshold(1e-12)` and `set_scf_charge_threshold(1e-10)` in the Rust interface for the tight comparison. Both programs reproduced the individual tensor elements, principal values and atom-based estimate at all seven steps from 0.004 to 0.00005. The default Python result agreed with the original Rust values within 2 × 10⁻¹² bohr³. At the smallest step the default H₂ isotropic value shifted from approximately 1.150 to 1.103 bohr³. This is a reason to check electronic convergence before reducing the field.

## Spectroscopy checks

The [optical jobs](spectroscopy.md) have separate checks in `tests/spectroscopy.rs`. They cover analytical versus numerical force constants, state selection, occupation labels, signs of interfering amplitudes, the origin probability, the two electronic energy identities and collision-safe output. The harmonic module also tests independent Gaussian integrals, reciprocity, oscillator-strength and dipole sum rules, time-domain profiles and polarized Stokes lines. To repeat the small water calculation that connects a selected-state gradient to a Franck–Condon analysis, run

```sh
cargo test --release --locked --lib a_franck_condon_analysis_of_water_from_behemoth_gradients -- --ignored --test-threads=1
```

The following spot checks use the same molecular examples and electronic settings in both codes. Old denotes the reference program, New denotes Behemoth-QC. We independently optimized H₂ and LiH, using PBE0/def2-SVP. Formaldehyde used PBE0/cc-pVDZ, six singlet roots, an unpruned 50 × 194 grid and the same two input geometries. The TDDFT and TDA excited geometries were prepared separately. Calculations use conventional SCF unless indicated. The table gives harmonic 0–0 energies, with the largest absolute difference across positive excited-state frequencies.

| System and response | Old (eV) | New (eV) | Largest frequency difference (cm⁻¹) |
|---|---:|---:|---:|
| H₂ TDA | 12.1459480567 | 12.1459480567 | 2.350e-9 |
| LiH TDDFT | 3.4419545655 | 3.4419545584 | 4.594e-5 |
| LiH TDA | 3.5533152847 | 3.5533152657 | 1.755e-4 |
| LiH TDA RI-JK | 3.5521726108 | 3.5521726203 | 7.478e-6 |
| H₂CO TDDFT | 3.6160606656 | 3.6160606656 | 1.503e-7 |
| H₂CO TDA | 3.6619067165 | 3.6619067165 | 1.860e-7 |
| H₂CO TDA RI-JK | 3.6619046862 | 3.6619046862 | 2.035e-7 |

Explicitly match the auxiliary basis in comparisons. The two programs initially resolved different automatic JK fits for cc-pVDZ. This changed the formaldehyde TDA origin by 0.000610 eV. The comparison above uses analytical response and the same `def2-universal-jkfit` basis in both programs. In Behemoth-QC, set `jk_basis = def2-universal-jkfit` in `@scf`.

For the two conventional H₂CO calculations the maximum absolute difference in the Franck–Condon origin probability was below $4\times10^{-12}$. Absorption and emission sticks were matched by quanta through nine total quanta. Adding linear dipole terms gave an integrated cold absorption oscillator strength of 0.00029646 for TDDFT. A constant transition moment at the planar ground geometry gives essentially zero. The test also covered 298 K profiles at 50 cm⁻¹ Gaussian standard deviation, six static activities and 18 fundamental resonance Raman lines per response model at 3.70, 3.90 and 4.10 eV with 0.08 eV half-width. The sum of absolute changes in resonance intensity divided by the summed reference intensity was below $4\times10^{-10}$. For static activities the same ratio was below $4\times10^{-13}$. Intermediate and final-state sums still need convergence checks before physical interpretation.

The optional numerical route provides an independent derivative check. Halving the step from 0.002 to 0.001 bohr reduced the maximum formaldehyde frequency discrepancy against the analytical reference from 0.00411 to 0.00103 cm⁻¹. For fitted LiH at identical geometries it fell from 0.1661 to 0.0415 cm⁻¹. This step dependence is consistent with the leading quadratic error of a centered difference.

### Triplet adiabatic energies and harmonic origins

We checked 40 PBE0/def2-SVP inputs on LiH at 1.6 Å, starting from the [adiabatic example](../examples/spectroscopy/lih_adiabatic.inp). Each of the four spin and response combinations passed `--check` with both `RIJK` and `NoRIJK`. Each cell counts the two integral choices. These checks cover input routing and derivative selection. The numerical tests follow separately.

| Requested task | TDDFT singlet | TDA singlet | TDDFT triplet | TDA triplet |
|---|---:|---:|---:|---:|
| Analytical gradient | 2/2 | 2/2 | 2/2 | 2/2 |
| Analytical Hessian | 2/2 | 2/2 | 2/2 | 2/2 |
| Electronic adiabatic gap without Hessians | 2/2 | 2/2 | 2/2 | 2/2 |
| Harmonic 0–0 gap with analytical Hessians | 2/2 | 2/2 | 2/2 | 2/2 |
| Franck–Condon analysis with analytical Hessians | 2/2 | 2/2 | 2/2 | 2/2 |

The [HNO](../examples/spectroscopy/hno_triplet_tda.inp) and [formaldehyde](../examples/spectroscopy/formaldehyde_triplet.inp) inputs select triplet root 1 of 3 with overlap following. The ground state is a restricted singlet. Both jobs use PBE0/def2-SVP, RI-JK and an unpruned 50 × 194 grid. To isolate the derivative calculation from optimization tolerances we used the [same two geometries](../validation/response/triplet_surfaces/) in each program, with `ground = input` and `excited = input`. Both Hessians were analytical. The 0–0 origin adds the triplet zero-point energy and subtracts the ground-state zero-point energy.

| Response | Original adiabatic (eV) | QC adiabatic (eV) | Original 0–0 (eV) | QC 0–0 (eV) | QC origin FC probability | Largest frequency difference (cm⁻¹) |
|---|---:|---:|---:|---:|---:|---:|
| HNO, TDA | 0.26462817 | 0.26462818 | 0.26035818 | 0.26035819 | 0.3582913933 | 3.85 × 10⁻⁶ |
| Formaldehyde, TDDFT | 2.75771432 | 2.75771437 | 2.63855751 | 2.63855756 | 0.0011359406 | 2.60 × 10⁻⁶ |

With the optimizations enabled, Behemoth-QC gave 0.26039964 eV for HNO and 2.63887330 eV for formaldehyde. The separately optimized reference calculations gave 0.26048591 and 2.63869900 eV. The much smaller differences at identical geometries demonstrate why the test records the endpoints. The coupled TDDFT HNO trial encountered an unstable triplet response. The HNO example explicitly requests TDA. The program does not change the response model automatically.

### Archive replay

At six total quanta HNO gave 84 absorption and three positive-energy emission lines. Formaldehyde gave 924 in each direction. All 1,935 lines in each archive format retained zero spin-free electric strength. The largest change in a Franck–Condon probability was 1.7 × 10⁻¹⁶ for native JSON replay and 5.0 × 10⁻¹³ against the original printed stick tables. These probabilities characterize nuclear overlaps. They do not predict a radiative triplet lifetime.

The [LiH replay](spectroscopy.md#replay-a-saved-spectrum) also tested the original `vibronic.json` with signed dipole derivatives, 12 total quanta, 77 K and Gaussian width 60 cm⁻¹. We ran both initial- and final-well expansions, adding resonance Raman at 3.40 and 3.55 eV with a half-width of 0.10 eV. All 13 absorption and 13 emission stick intensities per expansion matched at printed precision. The summed absolute profile difference divided by the summed absolute reference intensity was below 1.4 × 10⁻¹² for both bands. Both Raman intensities per expansion matched at printed precision.

### Crossed-gradient emission

For the separate [Emission workflow](spectroscopy.md#crossed-gradient-emission), we optimized LiH at each level with def2-SVP, three singlet roots, state 1, and an unpruned grid with 50 radial and 194 angular points. We compared the analytical ground- and excited-state Hessians with central differences of the corresponding gradients at three displacements. The table gives absolute differences in the harmonic 0–0 origin. Use `hessian_method = full` with `emission_hessian_step` in bohr to reproduce a numerical column.

| LiH method | Analytical origin (eV) | 0.005 bohr (µeV) | 0.0025 bohr (µeV) | 0.00125 bohr (µeV) |
|---|---:|---:|---:|---:|
| TDA-PBE0, conventional | 3.55331529 | 36.88 | 9.15 | 2.31 |
| TDA-PBE0, RI-JK | 3.55217264 | 64.14 | 15.99 | 4.03 |
| TD-B3LYP, conventional | 3.32779768 | 1.54 | 0.39 | 0.10 |

Halving the displacement reduced the origin discrepancy by about a factor of four. The vertical absorption, vertical emission and electronic adiabatic energies agreed to the printed precision of 0.0001 eV. In a discrete spectrum a small frequency change can shift a strong line to the next 10 cm⁻¹ bin. Matching the LiH progression by vibrational quantum number, the largest absolute difference in a normalized line intensity decreased from 0.00112 to 0.0000703 between the largest and smallest steps. This check compares calculations on the same electronic surfaces. Experimental accuracy requires a separate assessment.

## External reference tests

These library tests compare Behemoth-QC with previously recorded values. They run without installations of PyBEST, QuAcK or GammCor. The tolerances below are acceptance limits in the tests. They do not measure error against experiment.

To reproduce the eleven reference and internal consistency checks, use the thread settings [above](#reproduce-the-checks) and run this command from the project root.

```sh
cargo test --release --locked --lib -- \
  matches_pybest \
  correlation::bse::quack_reference_tests:: \
  correlation::ac::ac0_tests::analytic_ac0_matches_gammcor_on_n2_sector_by_sector \
  correlation::ac::production_tests::production_ac0_and_acn_on_n2_and_rhf_water \
  correlation::ac::pp_reference_tests::n2_classes_and_ffac0_against_jpcl_tables \
  correlation::ac::ffac0_tests:: \
  --test-threads=1 --nocapture
```

| Calculation | Reference and observable | Acceptance limit |
|---|---|---:|
| [Fixed-orbital pCCD](../src/correlation/pccd/tests.rs) | [PyBEST 2.2.0](https://doi.org/10.1016/j.cpc.2021.107933) `RpCCD` correlation energy for H₂ and H₂O in STO-3G and 6-31G | 5 × 10⁻⁸ Eₕ |
| [Orbital-optimized pCCD](../src/correlation/pccd/tests.rs) | PyBEST `ROOpCCD` total energy on the same four inputs | 1 × 10⁻⁷ Eₕ |
| [Frozen-core pCCD](../src/correlation/pccd/tests.rs) | PyBEST total energies for both `RpCCD` and `ROOpCCD` on H₂O/6-31G with one frozen orbital | 1 × 10⁻⁷ Eₕ per energy |
| [BSE@G₀W₀ and dynamical BSE](../src/correlation/bse/quack_reference_tests.rs) | [QuAcK](https://pfloos.github.io/QuAcK/) first five singlet energies and first-order dynamical shifts for H₂O/cc-pVDZ on RHF | 2 × 10⁻⁵ eV per energy or shift |
| [BSE@SRG-qsGW](../src/correlation/bse/quack_reference_tests.rs) | QuAcK first five singlet energies for the same molecule with flow parameter 500 Eₕ⁻² | 2 × 10⁻⁵ eV per energy |
| [AC0](../src/correlation/ac/ac0_tests.rs) | [GammCor](https://github.com/pernalk/GAMMCOR) correction and nine sector contributions for N₂, CAS(6,6)/cc-pVDZ at 2.075 bohr | 2 × 10⁻⁷ Eₕ per value |
| [ffAC0 reconstruction](../src/correlation/ac/pp_reference_tests.rs) | Particle–hole and particle–particle contributions for N₂, CAS(6,6)/cc-pVDZ at 2.080 bohr, in [Tucholska, Guo and Pernal, Table S2](https://doi.org/10.1021/acs.jpclett.4c02788.s001) | 5.5 × 10⁻⁵ Eₕ per printed class |

The first two pCCD rows and both BSE rows reproduce historical all-electron benchmarks. The [frozen-core guide](frozen-core.md) explains how to choose a basis for a production calculation.

### Pair coupled cluster

[Limacher et al.](https://doi.org/10.1021/ct300902c) introduced the AP1roG wave function. [Stein, Henderson and Scuseria](https://doi.org/10.1063/1.4880819) formulated the pCCD equations. The orbital optimization follows [Boguslawski et al.](https://doi.org/10.1103/PhysRevB.89.201106) and their [nonvariational optimization study](https://doi.org/10.1021/ct500759q). Two implementations can partition the optimized total energy differently between the reference and correlation contributions. The optimized test therefore compares total energies.

For H₂O/6-31G with the oxygen 1s orbital frozen, PyBEST gives −76.016395029278 Eₕ with fixed orbitals and −76.032658001167 Eₕ after orbital optimization. Both tests include the interaction of the active electrons with the frozen core.

### Singlet energies and dynamical shifts in water

The BSE reference values come from [QuAcK, by Pierre-François Loos and collaborators](https://pfloos.github.io/QuAcK/project.html). [Blase, Duchemin, Jacquemin and Loos](https://doi.org/10.1021/acs.jpclett.0c01875) describe the molecular response, [Marie and Loos](https://doi.org/10.1021/acs.jctc.3c00281) the self-energy regularization and [Loos and Blase](https://doi.org/10.1063/5.0023168) the dynamical shift. The G₀W₀ test uses coupled static roots and the resonant part of the dynamical correction.

These are the first five singlet roots of H₂O in spherical cc-pVDZ. Each entry gives **Behemoth-QC / QuAcK** in eV. The dynamical column is the additive shift to the G₀W₀ result. Agreement at the printed precision does not imply exact equality.

| Root | BSE@G₀W₀@RHF | Dynamical shift | BSE@SRG-qsGW@RHF |
|---:|---:|---:|---:|
| 1 | 8.433690 / 8.433677 | −0.118036 / −0.118036 | 8.336370 / 8.336369 |
| 2 | 10.485947 / 10.485932 | −0.155005 / −0.155005 | 10.308433 / 10.308432 |
| 3 | 11.086385 / 11.086372 | −0.091029 / −0.091029 | 10.984227 / 10.984227 |
| 4 | 13.145726 / 13.145712 | −0.116739 / −0.116739 | 13.036738 / 13.036737 |
| 5 | 14.942231 / 14.942217 | −0.104142 / −0.104142 | 14.890082 / 14.890081 |

For analytical gradients on G₀W₀, see [Tölle, Kitsaras and Loos](https://doi.org/10.1021/acs.jpclett.5c02219). For correlation-augmented BSE, see [Holzer and Klopper](https://doi.org/10.1063/1.5051028). The water table tests excitation energies and dynamical shifts only.

### Reconstructing the nitrogen ffAC0 energy

[Pernal](https://doi.org/10.1103/PhysRevLett.120.013001) formulated the multireference adiabatic connection. [Drwal et al.](https://doi.org/10.1021/acs.jpclett.2c00993) developed the ACn and AC1n expansions. The [two N₂ geometries](../src/correlation/ac/test_systems.rs) differ by 0.005 bohr. At the GammCor geometry (2.075 bohr), the AC0 correction is −0.1551903306 Eₕ in Behemoth-QC and −0.15519029 Eₕ in GammCor. In the [production test](../src/correlation/ac/production_tests.rs), the first term of ACn reproduces AC0 to 4 × 10⁻¹⁵ Eₕ with 48 frequency points. For a single RHF determinant on H₂O/cc-pVDZ, the AC0 and MP2 correlation energies agree within 2 × 10⁻¹¹ Eₕ.

[Pastorczak and Pernal](https://doi.org/10.1021/acs.jctc.8b00213) give the AC0 approximation. For ffAC0, replace only the particle–hole class IIIa energy by its particle–particle counterpart, following [Tucholska, Guo and Pernal, Eq. 21](https://doi.org/10.1021/acs.jpclett.4c02788) and [Tucholska and Pernal, Eq. 87](https://doi.org/10.1021/acs.jctc.5c01759).

$$
E_{\mathrm{ffAC0}} = E_{\mathrm{phAC0}}
- E_{\mathrm{ph}}^{\mathrm{IIIa}} + E_{\mathrm{pp}}^{\mathrm{IIIa}}.
$$

At the geometry in the paper (2.080 bohr), the printed class IIIa values are −0.0148 and −0.0176 Eₕ. Substitution lowers the reconstructed phAC0 energy by 0.0028 Eₕ. Each reconstructed total starts from the CASSCF energy of −109.0902 Eₕ in [Table S1](https://doi.org/10.1021/acs.jpclett.4c02788.s001). The independent Behemoth-QC calculation starts from −109.090281 Eₕ.

| N₂ energy | Table S1 (Eₕ) | CASSCF + Table S2 classes (Eₕ) | Reconstruction minus S1 (mEₕ) | Behemoth-QC (Eₕ) |
|---|---:|---:|---:|---:|
| ppAC0 | −109.2349 | −109.2350 | −0.1 | −109.234971 |
| phAC0 | −109.2442 | −109.2458 | −1.6 | −109.245820 |
| ffAC0 | −109.2466 | −109.2486 | −2.0 | −109.248653 |

The phAC0 and ffAC0 discrepancies exceed the rounding uncertainty of the nine printed classes. The test checks each class and compares the two totals with their reconstructions, allowing 0.5 mEₕ for rounding. A [separate test](../src/correlation/ac/ffac0_tests.rs) compares the production class IIIa calculation with a dense spin-orbital evaluation.

## References

The links go directly to the original papers and implementation references on each guide. For a combined calculation, cite the reference model, the correlation or excitation method and the particular approximation used.

| Method family | Papers by method |
|---|---|
| Self-consistent field | [HF](methods/hf.md#references) · [Convergence and initial guesses](scf.md#references) · [Orbital and fitting bases](basis.md#references) · [Core correlation](frozen-core.md#references) |
| Ground-state correlation | [MP2](methods/mp2.md#references) · [CCSD and CCSD(T)](methods/ccsd-t.md#references) · [UCCSD and UCCSD(T)](methods/uccsd-t.md#references) · [pCCD](methods/pccd.md#references) |
| Density functionals | [DFT](methods/dft.md#references) · [Individual functionals](methods/dft.md#papers-by-functional) · [Double hybrids](methods/double-hybrids.md#references) |
| Ground-state response | [dRPA](methods/drpa.md#references) · [dRPA-ACFD](methods/drpa-acfd.md#references) · [phRPAx](methods/phrpax.md#references) · [phRPAx-ACFD](methods/phrpax-acfd.md#references) · [Galitskii–Migdal](methods/galitskii-migdal.md#references) |
| Neutral excitations | [TDDFT and TDA](methods/tddft.md#references) · [Double-hybrid TDDFT](methods/double-hybrid-tddft.md#references) · [CIS and TDHF](methods/cis-tdhf.md#references) · [Spin-flip CIS](methods/spin-flip-cis.md#references) · [RPA spectra](methods/rpa-spectra.md#references) · [sTDA and sTDDFT](methods/simplified-response.md#references) |
| Quasiparticles and electron–hole response | [GW](methods/gw.md#references) · [BSE](methods/bse.md#references) · [cBSE](methods/cbse.md#references) · [Dynamical BSE](methods/dynamical-bse.md#references) |
| Correlated excitations | [CC2](methods/cc2.md#references) · [ADC(2)](methods/adc2.md#references) · [EOM-CCSD](methods/eom-ccsd.md#references) · [EOM-CCSD\*](methods/eom-ccsd-star.md#references) |
| Active-space methods | [CASCI](methods/casci.md#references) · [CASSCF](methods/casscf.md#references) · [NEVPT2](methods/nevpt2.md#references) · [AC0, ACn, AC1n and ffAC0](methods/multireference-ac.md#references) |
| Semiempirical methods | [GFN1-xTB](methods/gfn1-xtb.md#references) · [TASI](methods/tasi.md#references) |
| Spectroscopy | [Vibronic transitions and Raman spectra](spectroscopy.md#references) |
