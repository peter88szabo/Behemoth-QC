# Kohn–Sham density functional theory

> **Example inputs** &nbsp; **[B3LYP gradient](../../examples/dft/water_rks_b3lyp_gradient.inp)** ([XYZ](../../examples/dft/water.xyz)) · **[CAM-B3LYP frequencies](../../examples/dft/force_constants/water_rijk_cam_b3lyp_freq.inp)** · **[Low-spin ROKS](../../examples/extended/h2_lowspin_roks.inp)**

**[RI fitting switches and examples](../ri-fitting.md)** · Set `ri_aux = true` or `ri_aux = false` in the block for the step you want to change.

**[Controls and defaults](#scf-and-integration-controls)** · [RI-JK and direct SCF](#ri-jk-integral-storage-and-direct-scf) · [Initial guesses](#initial-guesses-for-dft) · [Difficult SCF cases](../scf.md) · [External electric field](../electric-field.md)

**[Functional catalogue](#functional-catalogue)** · [Grid settings](#quadrature-in-grid) · [Low-spin solvers](#low-spin-orbital-optimization) · [Double hybrids](double-hybrids.md) · [TDDFT and TDA](tddft.md)

The first part of the method line selects the orbitals. Use `RKS` for a closed shell, `UKS` for independent α and β orbitals and the appropriate `multi` for the reference. The second part names the exchange–correlation functional. For example, `method = UKS PBE0` with `multi = 2` describes an unrestricted doublet. Restricted open-shell calculations such as the linked low-spin ROKS example support energies only.

## RI-JK, integral storage and direct SCF

**Molecular DFT uses RI-JK by default where supported.** Behemoth-QC uses an auxiliary basis to fit the Coulomb matrix J and, for hybrids, the exact exchange contribution K. Pure functionals need only J. The numerical integration grid for exchange and correlation is a separate choice.

**For medium-sized and large molecules, keep RI-JK as the first choice.** It usually reduces time and storage. For a small molecule, preparing the fit can take longer than building conventional integrals. To compare, run the same input with `ri_aux = false` in `@scf`. Keep the basis, grid, SCF thresholds and thread count fixed. The fit is an approximation, so compare energies as well as timings.

**Conventional DFT normally stores the four-centre integrals in memory.** Reuse is fast when the array fits, but storage grows roughly as the fourth power of the number of basis functions. Even a medium-sized system with a large basis can exhaust RAM. For acetone with cc-pVQZ, the 400 basis functions require about 24 GiB for the packed array alone, before allocating the grid or solver workspace. See [memory estimates by molecule and basis](../scf.md#when-the-integrals-do-not-fit).

With `method = RKS PBE0`, both settings in this table belong in `@scf`. Give each setting on its own line.

| `ri_aux` | `direct_scf` | Result |
|---|---|---|
| Omitted or `true` | Omitted or `false` | RI-JK with an automatically selected fitting basis on supported jobs. |
| `false` | `false` | Conventional J and K, normally stored and reused. |
| Omitted | `true` | Conventional J and K without storing the full four-centre array. Fitted iterations can accelerate convergence. |
| `false` | `true` | Conventional integral-direct SCF without any fitted iterations. |

**If conventional J and K will not fit, set `direct_scf = true` inside `@scf`.** See the [complete direct PBE0 input](../scf.md#comparing-stored-direct-and-fitted-integrals). Omit an explicit `RIJK` request and `jk_basis`. Direct SCF evaluates screened integrals as needed, trading computation time for lower memory use. For a run with no fitting at any step, use `direct_scf = true` and `ri_aux = false` on separate lines.

These direct choices apply to pure and global hybrid RKS and UKS calculations. Range-separated hybrids such as CAM-B3LYP require supported fitted or stored integrals. Double hybrids and excited-state jobs have separate integral requirements. For double hybrids, `NoRIJK` leaves the [perturbative correlation fit](double-hybrids.md#fitting-and-convergence-controls) unchanged.

## Initial guesses for DFT

Set `guess` inside `@scf`. It selects a starting density for the chosen functional. The final calculation uses the requested functional and basis. If the SCF reaches a different electronic solution after a change of guess, compare the occupations, spin and energy.

| `guess` | How the program starts | When to try it |
|---|---|---|
| `sad` (default) | Superposes spherically averaged free-atom SCF densities. | First choice for most systems. |
| `core` | Occupies eigenvectors of the one-electron core Hamiltonian. | An independent start for a small molecule. It lacks electronic screening. |
| `diagonal` | Retains the diagonal of an atomic density, normalized to the electron count. | A simple alternative to the full atomic density. |
| `minao` | Projects atomic orbitals from STO-3G into the target basis. | Try a compact atomic start when the target basis is large. Check element coverage. |
| `huckel` | Projects a minimal-basis extended Hückel molecular guess. | Try when the starting density needs bonding information. |
| `gfn1-xtb` | Projects GFN1-xTB valence orbitals and adds atomic core orbitals. | Closed shells with supported elements. Requires a preliminary semiempirical calculation. |

### Difficult UKS radicals

**[SCF convergence for difficult HF and DFT calculations](../scf.md)** covers initial guesses, oscillating occupations, stalled iterations and spin checks.

For a neutral doublet with competing singly occupied orbitals, try **`minus_1electron_guess = true`** inside `@scf`. A singlet cation can converge more easily. Behemoth-QC runs one extra SCF with the same functional and geometry, projects the orbitals into the target basis, then uses the cation LUMO as the initial singly occupied orbital. The target keeps the input charge and multiplicity.

| Keyword in `@scf` | Default | What it controls |
|---|---|---|
| `minus_1electron_guess` | `false` | Enable the one-electron-removed start for UKS without range separation. For a higher-spin target, the preliminary state may also be open shell. |
| `minus_1electron_guess_basis` | `def2-SVP` | Basis used only for the preliminary SCF. It must support the elements and supply enough orbitals for the target. |

Use an ordinary `guess` for RKS, ROKS or range-separated UKS. See the [complete UKS–PBE0 input and output checks](../scf.md#starting-a-radical-from-the-cation).

### Level shifting and slow convergence

If occupied and virtual orbitals keep swapping, try `level_shift = 0.2` in `@scf`. The default is `0` Eₕ. The positive shift separates the orbital spaces temporarily and is removed near convergence. Check the converged occupations. If the residuals fall steadily but the calculation reaches the cycle limit, raise `max_iterations` instead.

For damping or Broyden density mixing, set `ri_aux = false` in `@scf`. Otherwise the program may switch integral treatment or reject the combination. See [SCF troubleshooting](../scf.md) for a step-by-step comparison.

## Functional catalogue

Each entry in code font below is an input spelling. The catalogue covers the names from `behemoth --list func`. Several names are aliases, and the 3c entries select entire calculation recipes. Use `behemoth --list xc` for brief descriptions and exchange fractions. Availability of a ground-state energy does not guarantee every nuclear derivative or excitation calculation.

### LDA, GGA and meta-GGA

| Family | Input names | Distinction |
|---|---|---|
| LDA | `svwn5`, `spw92-lda` | Local density with VWN5 or PW92 correlation |
| GGA, PBE and related forms | `pbe`, `pw91`, `pbesol`, `rpbe`, `revpbe`, `am05`, `pbeint` | Depend on the density and its gradient |
| GGA, molecular | `blyp`, `bp86`, `olyp`, `xlyp`, `mpwlyp1w`, `mohlyp` | Alternative exchange and correlation combinations |
| GGA, HCTH | `hcth93`, `hcth120`, `hcth147`, `hcth407` | Distinct parameterizations |
| Other GGA and nonseparable gradient functionals | `sogga11`, `n12`, `gam`, `th1`, `th2`, `edf1`, `kt2` | Use the complete name |
| GGA component of VV10 | `vv10` | Libxc GGA entry. For complete hybrids with nonlocal correlation see the −V recipes below. |
| Meta-GGA | `scan`, `r2scan`, `tpss`, `revtpss`, `m06-l` | Also use the orbital kinetic-energy density |
| Legacy LDA and GGA | `svwn5-legacy`, `spw92-legacy`, `pbe-legacy` | Native implementations for reproducing earlier calculations |

### Global hybrid GGAs

A global hybrid uses the same fraction of exact exchange at every electron separation. The fraction alone does not specify the functional.

| Family | Input names | Distinction |
|---|---|---|
| PBE hybrids | `pbe0`, `pbe0-1/3`, `pbe38`, `pbe50`, `pbe-2x` | 25%, 33⅓%, 37.5%, 50% and 56% exact exchange, respectively |
| B3LYP conventions | `b3lyp`, `b3lyp3`, `b3lyp5` | VWN-RPA, VWN3 and VWN5 correlation conventions, all with 20% exact exchange |
| Other B3 variants | `revb3lyp`, `b3lyps`, `mb3lyp-rc04`, `b3lyp-mcm1`, `b3lyp-mcm2`, `b3pw91`, `b3p86` | Check the named variant when comparing different programs |
| Half-and-half | `b5050lyp`, `bhlyp` | Two 50% exchange recipes |
| Modified PW and X3LYP | `mpw1pw91`, `mpw1pbe`, `mpw1lyp`, `mpw1k`, `x3lyp` | Include the higher-exchange mPW1K variant |
| B97 and B1 | `b97`, `b97-1`, `b97-2`, `b97-3`, `b1lyp`, `b1pw91` | B97 variants have different exact-exchange fractions |

### Global hybrid meta-GGAs

| Family | Input names | Distinction |
|---|---|---|
| SCAN and r²SCAN | `scan0`, `r2scanh`, `r2scan0`, `r2scan50` | The r²SCAN hybrids use 10%, 25% and 50% exact exchange |
| TPSS and B95 | `tpssh`, `revtpssh`, `tpss0`, `b1b95`, `pw6b95` | TPSSh and revTPSSh use 10%, TPSS0 uses 25% |
| Minnesota | `m05`, `m05-2x`, `m06`, `m06-2x`, `m06-hf`, `m08-hx`, `m08-so`, `revm06`, `mn15` | Includes M06-HF with 100% exact exchange and a density-functional correlation term |

### Range-separated and screened hybrids

These hybrids use different exchange fractions at short and long range. CAM-B3LYP increases the fraction from 19% to 65%. The HSE family screens out long-range exact exchange.

| Family | Input names |
|---|---|
| Range-separated hybrid GGA | `cam-b3lyp`, `cam-qtp-00`, `cam-qtp-01`, `cam-qtp-02`, `lc-qtp`, `lc-blyp`, `lc-wpbe`, `lrc-wpbe`, `lrc-wpbeh` |
| Range-separated B97 hybrids | `wb97`, `wb97x`, `wb97x-d`, `wb97x-d3`, `wb97x-v`, `wb97x-d3bj`, `wb97x-d4` |
| Screened hybrid GGA | `hse03`, `hse06`, `hse12`, `hse12s`, `hsesol` |
| Range-separated hybrid meta-GGA | `m11`, `revm11`, `wr2scan`, `lc-tmlyp`, `wb97m-v`, `wb97m-d3bj`, `wb97m-d4` |
| Screened hybrid meta-GGA | `mn12-sx`, `m06-sx` |

The −V variants include self-consistent VV10 nonlocal correlation. Use `@nlc_grid` for its separate integration grid. The named dispersion variants include their prescribed corrections. Adding another dispersion model would change the recipe.

### Double hybrids

The [ground-state double-hybrid guide](double-hybrids.md) explains the perturbative correlation space and the two independent fitting choices. [Double-hybrid TDDFT](double-hybrid-tddft.md) covers vertical excitation energies.

| Family | Input names |
|---|---|
| B2 | `B2PLYP`, `B2GP-PLYP`, `B2K-PLYP`, `B2NC-PLYP`, `B2PI-PLYP`, `B2T-PLYP` |
| mPW2 | `mPW2PLYP`, `mPW2K-PLYP`, `mPW2NC-PLYP` |
| PBE and one-parameter variants | `PBE0-DH`, `PBE-QIDH`, `PBE0-2`, `LS1DH-PBE` |
| Opposite-spin PBE | `SOS1-PBE-QIDH`, `SOS0-PBE0-2` |
| Spin-component-scaled with D3(BJ) | `DSD-BLYP-D3(BJ)` (alias `dsd-blyp-d3bj`), `DSD-PBEP86-D3(BJ)` (alias `dsd-pbep86-d3bj`) |
| Revised DSD and DOD with D4 | `revDSD-PBEP86-D4`, `revDOD-PBEP86-D4` |
| Range-separated | `ωB2PLYP` (alias `wb2plyp`), `ωB2GP-PLYP` (alias `wb2gp-plyp`) |

### Composite methods

Give the recipe on the method line and omit a separate `basis` or additional dispersion correction to retain the prescribed settings.

| Recipe | Electronic method | Built-in basis |
|---|---|---|
| `b97-3c` | Refitted GGA | def2-mTZVP |
| `r2scan-3c` | Meta-GGA | def2-mTZVPP |
| `pbeh-3c` | Global hybrid | def2-mSVP |
| `b3lyp-3c` | B3LYP with VWN5 | def2-mSVP |
| `hf-3c` | [Hartree–Fock](hf.md) composite, selected with `method = HF-3c` | MINIX |

## Grid, fitting and derivatives

- **Quadrature.** The default `@grid` settings are `level = standard` and `pruning = amg`. Choose `coarse`, `economy`, `standard` or `fine` for the base grid. For sensitive energy differences or soft modes, check convergence against a finer grid.
- **Two-electron integrals.** [Choose fitted, stored or direct J and K](#ri-jk-integral-storage-and-direct-scf) independently of the integration grid.
- **Nuclear derivatives.** `Gradient`, `Hessian` and `Freq` use analytical derivatives when available. `NumHessian` and `NumFreq` explicitly request numerical differentiation. For selected excited states check [TDDFT derivative coverage](../validation.md#functional-coverage-for-excitation-energies-and-state-gradients) separately.

## Water gradient with a global hybrid

```text
# Use B3LYP and set the grid pruning and SCF thresholds explicitly.

nproc = 2
memory = 3000

method = RKS B3LYP
basis = def2-SVP
todo = Gradient

charge = 0
multi = 1
xyz = [
  O  0.000000  0.000000  0.000000
  H  0.000000  0.000000  0.950000
  H  0.895670  0.000000 -0.316663
]

@grid
  level = standard
  pruning = adaptive
  pruning_tolerance = 1.0e-6
  minimum_angular_points = 50
end

@scf
  mixer = diis
  max_iterations = 100
  energy_threshold = 1.0e-10
  density_threshold = 1.0e-8
  damping = 0.0
  diis_subspace = 8
end
```

## Water frequencies with a range-separated hybrid

```text
# Calculate CAM-B3LYP frequencies using a specified JK fitting basis.

nproc = 2
memory = 2048

method = RKS-RIJK CAM-B3LYP
basis = cc-pVDZ
todo = Freq

charge = 0
multi = 1
xyz = [
  O   0.000  0.000  0.000
  H   0.000 -0.757  0.587
  H   0.000  0.757  0.587
]

@scf
  jk_basis = def2-universal-jkfit
  max_iterations = 180
  energy_threshold = 1e-12
  density_threshold = 1e-11
  gradient_threshold = 1e-10
end
```

This second job takes the supplied geometry as given. Use `todo = Opt Freq` to locate a stationary point before evaluating the vibrational modes.

## SCF and integration controls

### Electronic convergence in `@scf`

| Keyword | Default | How to adjust it |
|---|---|---|
| `convergence` | `StandardSCF` | Choose a [preset](../scf.md#convergence-presets). Explicit thresholds and iteration counts take precedence. |
| `guess` | `sad` | Choose one of the six [starting densities](#initial-guesses-for-dft). |
| `mixer` | `diis` | Adaptive DIIS. Use `broyden` with conventional J and K for an alternative density update. |
| `diis_subspace` | `10` | Number of retained iterations. Try 6 if oscillations persist. Use at least 2 for DIIS. |
| `level_shift` | `0` Eₕ | Temporary nonnegative orbital shift. Try 0.2 Eₕ for repeated changes of occupation. |
| `damping` | `0` | Fraction of the old density retained, from 0 to less than 1. Try 0.2 with `NoRIJK`. |
| `max_iterations` | `100` | Increase if the residuals keep decreasing. |
| `energy_threshold` | `1e-10` Eₕ | Limit on the absolute change in total energy between cycles. |
| `density_threshold` | `1e-8` | Limit on the RMS change in the density matrix. |
| `gradient_threshold` | `1e-9` | Orbital stationarity threshold. Geometry optimization has separate force thresholds. |

For derivatives, check the orbital solution and the XC integration grid independently. A finer grid changes the numerical integration, while tighter SCF thresholds change how accurately the orbitals solve the equations on that grid.

### Reference and fitting

| Selection | Default | What it changes |
|---|---|---|
| `memory` with `nproc` | `1024` MiB unless overridden | Planning target for integral storage, grid data and work arrays. Leave headroom for other allocations. |
| `ri_aux = false` in `@scf` | RI-JK where supported | Request conventional Coulomb and exchange. Pure functionals fit only the Coulomb term. An unsupported automatic fit falls back to conventional integrals. |
| `jk_basis` in `@scf` | Automatic for RI-JK | Select the fitting basis by name to override the automatic JK choice. A matching correlation-consistent set or the def2 universal JK fit is selected where available. |
| `direct_scf` in `@scf` | `false` | Set `true` when conventional integrals exceed RAM. Add `ri_aux = false` to skip the fitted start. See [memory and integral choices](#ri-jk-integral-storage-and-direct-scf). |

### Quadrature in `@grid`

| Keyword | Default | Values and purpose |
|---|---|---|
| `level` | `standard` | Sets radial nodes and the angular ceiling per shell. `coarse` uses 35 × 110, `economy` 50 × 194, `standard` 75 × 302 and `fine` 99 × 590. Numbers 1–4 select the same presets. |
| `radial_points` | From level | Positive count per atom. Overrides the radial part of the preset. |
| `angular_points` | From level | Lebedev point count, for example 302 or 590. Overrides the angular ceiling. See `behemoth --help grid` for supported counts. |
| `pruning` | `amg` | AMG adapts angular orders by shell. `none` keeps the ceiling everywhere. Other choices are `adaptive`, `static`, `tight_adaptive`, `core_pruned`, `multizone`, `multizone_light` and `multizone_loose`. |
| `pruning_tolerance` | AMG `1e-10`, adaptive `1e-6` | Smaller positive values request tighter angular sampling. AMG applies one tenth of the supplied value to its angular model. Adaptive pruning tests the partition weights. Neither value bounds the total energy error. |
| `minimum_angular_points` | AMG 26, adaptive 50, static 86 | Lowest allowed Lebedev count. Keep it at or below `angular_points`. |
| `amg_valence_floor` | `none` | Radius in Bragg–Slater units within which AMG keeps at least the light multizone order. Increase the radius to retain more valence points. |
| `amg_valence_floor_h` | Inherits `amg_valence_floor` | Override the valence floor radius on hydrogen. |
| `amg_freeze` | `true` | Reuse the initial angular orders within a calculation. Replanning with `false` can introduce discontinuities between geometries. |
| `inner_threshold`, `outer_threshold` | `0.3`, `4.0` | Static pruning only. Keep the full angular order between these scaled radii. Use the minimum order elsewhere. |
| `weight_cutoff` | `0` | Nonnegative cutoff for the absolute final grid weight. Raising it discards more points independently of angular pruning. |

For a quadrature check at fixed geometry, change `level` from `standard` to `fine`. To measure the effect of pruning alone, compare `amg` and `none` at the same level. Omit pruning-specific controls when selecting a fixed schedule. For VV10, `@nlc_grid` independently sets `radial_points` (50) and `angular_points` (110) for the nonlocal term.

### Optional corrected grid

This option is off by default. It applies to ordinary closed-shell molecular RKS calculations. Keep `level`, `pruning` and the parent orders fixed when testing it. It is unavailable for UKS, double hybrids, excited states, other post-SCF methods and embedded or solvated jobs.

| Key in `@grid` | Default | What it controls |
|---|---|---|
| `corrected` | `false` | Set `true` to do the inner SCF on a compact grid with repeated corrections to the exchange–correlation energy and potential on the parent grid. |
| `compact_radial_points` | Automatic, 9–14 | Number of radial shells for the unpruned inner grid, capped by the parent order in automatic mode. |
| `compact_angular_points` | Automatic, 14 or 26 | Lebedev points per inner shell, capped by the parent order in automatic mode. |

Set both compact orders together or omit both. For example, start with `corrected = true` alone. The solver checks the electronic solution on the parent grid and falls back to ordinary SCF there if correction stalls. Forces use the parent grid. Compare energies and forces with `corrected = false` at the same geometry before changing grid sizes.

### Special single points in `@dft`

Use an isolated molecule and conventional integrals, for example `method = RKS LC-wPBE NoRIJK`. Choose one of HF-density evaluation, finite temperature, fixed range separation, IP tuning or Cholesky exchange. Ordinary self-consistent DFT needs none of these overrides.

| Keyword | Default | Values and purpose |
|---|---|---|
| `density` | `ks` | `hf` evaluates the functional on a converged HF density. `ks` uses self-consistent KS orbitals. |
| `temperature` | Off | Positive electronic temperature in kelvin for fractional occupations with fixed spin populations. |
| `omega` | Functional value | For LC-wPBE, supply a positive fixed range parameter in bohr⁻¹. |
| `tune` | Off | `ip` searches for an LC-wPBE range parameter using the ionization-potential condition. Omit `omega` when tuning. |
| `omega_min`, `omega_max` | `0.05`, `0.8` bohr⁻¹ | Lower and upper bounds of the positive IP search interval. If the optimum is at a bound, check the interval. |
| `omega_tolerance` | `1e-3` bohr⁻¹ | Range-parameter search tolerance. Reducing it can require additional neutral and cation SCF solves. |
| `cation_multiplicity` | 2 for a singlet parent | Set the spin multiplicity after removing one electron. Required explicitly for open-shell IP tuning. |
| `cholesky_threshold` | Off | A positive threshold enables Cholesky exchange for supported range-separated hybrid single points. Lower values retain more factors. Leave RI-JK off for this option. |

## Low-spin orbital optimization

The [stretched H₂ example](../../examples/extended/h2_lowspin_roks.inp) uses `multi = 3` for the initial triplet and targets the two-open-orbital singlet. Use conventional integrals with a supported GGA or global hybrid GGA. These are electronic energy calculations. The gradients and steps in the tables below refer to **orbital rotations**.

The following options are command-line flags shared by `--method lowspin-roks` and `--method lowspin-rohf`. They are separate from the `@scf` settings of the starting determinant.

| Option | Default | What it controls |
|---|---|---|
| `--roks-solver` | `gfdiis` | Generalized Fock DIIS. `sgm` minimizes the squared orbital gradient. `bfgs` uses a quasi-Newton update. Compare final orbital character if two solvers find different stationary points. |
| `--roks-max-iterations` | 100 for GFDIIS, 200 for SGM and BFGS | Iteration cap per solver. An explicit positive count overrides all three. |
| `--roks-gradient-tolerance` | `5e-5` | Limit on the largest nonredundant orbital gradient. Reduce it to demand greater stationarity. |
| `--roks-square-gradient-tolerance` | `5e-8` | Additional limit on the sum of squared orbital gradients for GFDIIS and SGM. |

<details>
<summary>State tracking, level shifts and orbital step sizes</summary>

| GFDIIS option | Default | What it controls |
|---|---|---|
| `--roks-gfdiis-state-tracking` | `imom` | Match orbitals to the initial target. `mom` updates the reference after each iteration. |
| `--roks-gfdiis-diis-history` | `8` | Number of operator and error pairs used for extrapolation. Shorten it to remove older steps. |
| `--roks-gfdiis-level-shift-closed-open` | `0.2` hartree | Separate closed and singly occupied orbitals early in the iteration. |
| `--roks-gfdiis-level-shift-open-virtual` | `0.2` hartree | Separate singly occupied and virtual orbitals. |
| `--roks-gfdiis-level-shift-open-open` | `0.1` hartree | Discourage unwanted mixing between the two open orbitals. |
| `--roks-gfdiis-shift-removal-gradient-threshold` | `1e-2` | Switch off the shifts once the largest unshifted gradient drops below this value. Lower it to retain shifts longer. |

| SGM or BFGS option | Default | What it controls |
|---|---|---|
| `--roks-sgm-finite-difference-step` | `1e-3` | Orbital displacement in the SGM finite difference. Very small displacements can amplify numerical noise. |
| `--roks-sgm-initial-trust-radius` | `0.1` | Initial bound on the SGM rotation step. |
| `--roks-sgm-min-trust-radius` | `1e-6` | Lower limit when shrinking the SGM step. |
| `--roks-sgm-max-trust-radius` | `0.5` | Upper limit when expanding the SGM step. |
| `--roks-bfgs-initial-trust-radius` | `0.1` | Initial bound on the BFGS rotation step. |
| `--roks-bfgs-min-trust-radius` | `1e-9` | Smallest BFGS step bound. |
| `--roks-bfgs-max-trust-radius` | `0.5` | Largest BFGS step bound. |
| `--roks-bfgs-sufficient-decrease` | `1e-4` | Required decrease in the BFGS line search. Raising it makes the acceptance test more demanding. |
| `--roks-bfgs-curvature-floor` | `1e-8` | Safeguard for updates with insufficient curvature. |
| `--roks-bfgs-minimum-occupied-subspace-overlap` | `0.3` | Reject candidate rotations that leave too little overlap with the occupied subspace. Increasing this guard limits state changes. |

</details>

## References

### Electronic structure and numerical integration

- **Density as the basic variable** · P. Hohenberg and W. Kohn, [Inhomogeneous Electron Gas](https://doi.org/10.1103/PhysRev.136.B864), *Phys. Rev.* **136**, B864–B871 (1964).
- **Kohn–Sham equations** · W. Kohn and L. J. Sham, [Self-Consistent Equations Including Exchange and Correlation Effects](https://doi.org/10.1103/PhysRev.140.A1133), *Phys. Rev.* **140**, A1133–A1138 (1965).
- **Three-parameter hybrid exchange** · A. D. Becke, [Density-functional thermochemistry. III. The role of exact exchange](https://doi.org/10.1063/1.464913), *J. Chem. Phys.* **98**, 5648–5652 (1993).
- **Low-spin restricted open-shell Kohn–Sham theory** · I. Frank, J. Hutter, D. Marx and M. Parrinello, [Molecular dynamics in low-spin excited states](https://doi.org/10.1063/1.475804), *J. Chem. Phys.* **108**, 4060–4069 (1998).
- **Restricted open-shell excitation energies** · T. Kowalczyk, T. Tsuchimochi, P.-T. Chen, L. Top and T. Van Voorhis, [Excitation energies and Stokes shifts from a restricted open-shell Kohn-Sham approach](https://doi.org/10.1063/1.4801790), *J. Chem. Phys.* **138**, 164101 (2013).
- **Squared-gradient minimization** · D. Hait and M. Head-Gordon, [*J. Chem. Theory Comput.* **16**, 1699–1710 (2020)](https://doi.org/10.1021/acs.jctc.9b01127).
- **Libxc library** · M. A. L. Marques, M. J. T. Oliveira and T. Burnus, [Libxc: A library of exchange and correlation functionals for density functional theory](https://doi.org/10.1016/j.cpc.2012.05.007), *Comput. Phys. Commun.* **183**, 2272–2281 (2012).
- **Libxc functional implementations** · S. Lehtola, C. Steigemann, M. J. T. Oliveira and M. A. L. Marques, [Recent developments in libxc — A comprehensive library of functionals for density functional theory](https://doi.org/10.1016/j.softx.2017.11.002), *SoftwareX* **7**, 1–5 (2018).
- **Exchange fitting basis sets** · F. Weigend, [Hartree–Fock exchange fitting basis sets for H to Rn](https://doi.org/10.1002/jcc.20702), *J. Comput. Chem.* **29**, 167–175 (2008).
- **Atom-centered integration** · A. D. Becke, [A multicenter numerical integration scheme for polyatomic molecules](https://doi.org/10.1063/1.454033), *J. Chem. Phys.* **88**, 2547–2553 (1988).
- **Adaptive and fixed integration grids** · A. Hesselmann, H.-J. Werner and P. J. Knowles, [Thermochemical evaluation of adaptive and fixed density functional theory quadrature schemes](https://doi.org/10.1063/5.0119622), *J. Chem. Phys.* **157**, 234106 (2022).

### Dispersion and composite methods

- **D3 dispersion** · S. Grimme, J. Antony, S. Ehrlich and H. Krieg, [A consistent and accurate ab initio parametrization of density functional dispersion correction (DFT-D) for the 94 elements H-Pu](https://doi.org/10.1063/1.3382344), *J. Chem. Phys.* **132**, 154104 (2010).
- **D3 with Becke–Johnson damping** · S. Grimme, S. Ehrlich and L. Goerigk, [Effect of the damping function in dispersion corrected density functional theory](https://doi.org/10.1002/jcc.21759), *J. Comput. Chem.* **32**, 1456–1465 (2011).
- **D4 dispersion** · E. Caldeweyher et al., [A generally applicable atomic-charge dependent London dispersion correction](https://doi.org/10.1063/1.5090222), *J. Chem. Phys.* **150**, 154122 (2019).
- **D3(BJ) variants of nonlocal hybrids** · A. Najibi and L. Goerigk, [*J. Chem. Theory Comput.* **14**, 5725–5738 (2018)](https://doi.org/10.1021/acs.jctc.8b00842).
- **D4 variants of nonlocal hybrids** · A. Najibi and L. Goerigk, [DFT‐D4 counterparts of leading meta‐generalized‐gradient approximation and hybrid density functionals for energetics and geometries](https://doi.org/10.1002/jcc.26411), *J. Comput. Chem.* **41**, 2562–2572 (2020).
- **Nonlocal VV10 correlation** · O. A. Vydrov and T. Van Voorhis, [Nonlocal van der Waals density functional: The simpler the better](https://doi.org/10.1063/1.3521275), *J. Chem. Phys.* **133**, 244103 (2010).
- **Geometrical counterpoise correction** · H. Kruse and S. Grimme, [A geometrical correction for the inter- and intra-molecular basis set superposition error in Hartree-Fock and density functional theory calculations for large systems](https://doi.org/10.1063/1.3700154), *J. Chem. Phys.* **136**, 154101 (2012).
- **B3LYP-3c** · P. Pracht, D. F. Grant and S. Grimme, [Comprehensive Assessment of GFN Tight-Binding and Composite Density Functional Theory Methods for Calculating Gas-Phase Infrared Spectra](https://doi.org/10.1021/acs.jctc.0c00877), *J. Chem. Theory Comput.* **16**, 7044–7060 (2020).
- **B97-3c** · J. G. Brandenburg, C. Bannwarth, A. Hansen and S. Grimme, [B97-3c: A revised low-cost variant of the B97-D density functional method](https://doi.org/10.1063/1.5012601), *J. Chem. Phys.* **148**, 064104 (2018).
- **r²SCAN-3c** · S. Grimme, A. Hansen, S. Ehlert and J.-M. Mewes, [r²SCAN-3c: A “Swiss army knife” composite electronic-structure method](https://doi.org/10.1063/5.0040021), *J. Chem. Phys.* **154**, 064103 (2021).
- **PBEh-3c** · S. Grimme, J. G. Brandenburg, C. Bannwarth and A. Hansen, [Consistent structures and interactions by density functional theory with small atomic orbital basis sets](https://doi.org/10.1063/1.4927476), *J. Chem. Phys.* **143**, 054107 (2015).

For `b3lyp-3c`, report B3LYP/VWN5, the def2-mSVP basis, D3(BJ) with the three-body term and the geometrical counterpoise correction. The B3LYP references are under global hybrid GGAs below. For HF-3c see [HF references](hf.md#references).

### Papers by functional

Expand a family to find the sources for each input name. The mapping follows the exchange and correlation components in the bundled Libxc 7.1.2. The legacy entries cite the same underlying formulae. The [double-hybrid guide](double-hybrids.md#references) lists the separate perturbative recipes.

<details>
<summary>LDA, GGA and meta-GGA</summary>

| Functional | Original papers and corrections |
|---|---|
| `svwn5`, `svwn5-legacy` | [Dirac, *Proc. Cambridge Philos. Soc.* **26**, 376–385 (1930)](https://doi.org/10.1017/S0305004100016108) · [Bloch, *Z. Phys.* **57**, 545–555 (1929)](https://doi.org/10.1007/BF01340281) · [Vosko et al., *Can. J. Phys.* **58**, 1200–1211 (1980)](https://doi.org/10.1139/p80-159) |
| `spw92-lda`, `spw92-legacy` | [Dirac, *Proc. Cambridge Philos. Soc.* **26**, 376–385 (1930)](https://doi.org/10.1017/S0305004100016108) · [Bloch, *Z. Phys.* **57**, 545–555 (1929)](https://doi.org/10.1007/BF01340281) · [Perdew and Wang, *Phys. Rev. B* **45**, 13244–13249 (1992)](https://doi.org/10.1103/PhysRevB.45.13244) |
| `pbe`, `pbe-legacy` | [Perdew et al., *Phys. Rev. Lett.* **77**, 3865–3868 (1996)](https://doi.org/10.1103/PhysRevLett.77.3865) · [Perdew et al., *Phys. Rev. Lett.* **78**, 1396–1396 (1997)](https://doi.org/10.1103/PhysRevLett.78.1396) |
| `pw91` | [Perdew et al., *Phys. Rev. B* **46**, 6671–6687 (1992)](https://doi.org/10.1103/PhysRevB.46.6671) · [Correction, *Phys. Rev. B* **48**, 4978–4978 (1993)](https://doi.org/10.1103/PhysRevB.48.4978.2) |
| `pbesol` | [Perdew et al., *Phys. Rev. Lett.* **100**, 136406 (2008)](https://doi.org/10.1103/PhysRevLett.100.136406) |
| `rpbe` | [Hammer et al., *Phys. Rev. B* **59**, 7413–7421 (1999)](https://doi.org/10.1103/PhysRevB.59.7413) · [Perdew et al., *Phys. Rev. Lett.* **77**, 3865–3868 (1996)](https://doi.org/10.1103/PhysRevLett.77.3865) · [Perdew et al., *Phys. Rev. Lett.* **78**, 1396–1396 (1997)](https://doi.org/10.1103/PhysRevLett.78.1396) |
| `revpbe` | [Zhang and Yang, *Phys. Rev. Lett.* **80**, 890–890 (1998)](https://doi.org/10.1103/PhysRevLett.80.890) · [Perdew et al., *Phys. Rev. Lett.* **77**, 3865–3868 (1996)](https://doi.org/10.1103/PhysRevLett.77.3865) · [Perdew et al., *Phys. Rev. Lett.* **78**, 1396–1396 (1997)](https://doi.org/10.1103/PhysRevLett.78.1396) |
| `am05` | [Armiento and Mattsson, *Phys. Rev. B* **72**, 085108 (2005)](https://doi.org/10.1103/PhysRevB.72.085108) · [Mattsson et al., *J. Chem. Phys.* **128**, 084714 (2008)](https://doi.org/10.1063/1.2835596) |
| `pbeint` | [Fabiano et al., *Phys. Rev. B* **82**, 113104 (2010)](https://doi.org/10.1103/PhysRevB.82.113104) |
| `blyp` | [Becke, *Phys. Rev. A* **38**, 3098–3100 (1988)](https://doi.org/10.1103/PhysRevA.38.3098) · [Lee et al., *Phys. Rev. B* **37**, 785–789 (1988)](https://doi.org/10.1103/PhysRevB.37.785) · [Miehlich et al., *Chem. Phys. Lett.* **157**, 200–206 (1989)](https://doi.org/10.1016/0009-2614(89)87234-3) |
| `bp86` | [Becke, *Phys. Rev. A* **38**, 3098–3100 (1988)](https://doi.org/10.1103/PhysRevA.38.3098) · [Perdew, *Phys. Rev. B* **33**, 8822–8824 (1986)](https://doi.org/10.1103/PhysRevB.33.8822) · [Correction, *Phys. Rev. B* **34**, 7406–7406 (1986)](https://doi.org/10.1103/PhysRevB.34.7406) |
| `olyp` | [Handy and Cohen, *Mol. Phys.* **99**, 403–412 (2001)](https://doi.org/10.1080/00268970010018431) · [Lee et al., *Phys. Rev. B* **37**, 785–789 (1988)](https://doi.org/10.1103/PhysRevB.37.785) · [Miehlich et al., *Chem. Phys. Lett.* **157**, 200–206 (1989)](https://doi.org/10.1016/0009-2614(89)87234-3) |
| `xlyp` | [Xu and Goddard, *Proc. Natl. Acad. Sci. USA* **101**, 2673–2677 (2004)](https://doi.org/10.1073/pnas.0308730100) |
| `mpwlyp1w` | [Dahlke and Truhlar, *J. Phys. Chem. B* **109**, 15677–15683 (2005)](https://doi.org/10.1021/jp052436c) |
| `mohlyp` | [Schultz et al., *J. Phys. Chem. A* **109**, 11127–11143 (2005)](https://doi.org/10.1021/jp0539223) |
| `hcth93` | [Hamprecht et al., *J. Chem. Phys.* **109**, 6264–6271 (1998)](https://doi.org/10.1063/1.477267) |
| `hcth120`, `hcth147` | [Boese et al., *J. Chem. Phys.* **112**, 1670–1678 (2000)](https://doi.org/10.1063/1.480732) |
| `hcth407` | [Boese and Handy, *J. Chem. Phys.* **114**, 5497–5503 (2001)](https://doi.org/10.1063/1.1347371) |
| `sogga11` | [Peverati et al., *J. Phys. Chem. Lett.* **2**, 1991–1997 (2011)](https://doi.org/10.1021/jz200616w) |
| `n12` | [Peverati and Truhlar, *J. Chem. Theory Comput.* **8**, 2310–2319 (2012)](https://doi.org/10.1021/ct3002656) |
| `gam` | [Yu et al., *Phys. Chem. Chem. Phys.* **17**, 12146–12160 (2015)](https://doi.org/10.1039/C5CP01425E) |
| `th1` | [Tozer and Handy, *J. Chem. Phys.* **108**, 2545–2555 (1998)](https://doi.org/10.1063/1.475638) |
| `th2` | [Tozer and Handy, *J. Phys. Chem. A* **102**, 3162–3168 (1998)](https://doi.org/10.1021/jp980259s) |
| `edf1` | [Adamson et al., *Chem. Phys. Lett.* **284**, 6–11 (1998)](https://doi.org/10.1016/S0009-2614(97)01282-7) |
| `kt2` | [Keal and Tozer, *J. Chem. Phys.* **119**, 3015–3024 (2003)](https://doi.org/10.1063/1.1590634) |
| `vv10` | [Vydrov and Van Voorhis, *J. Chem. Phys.* **133**, 244103 (2010)](https://doi.org/10.1063/1.3521275) |
| `scan` | [Sun et al., *Phys. Rev. Lett.* **115**, 036402 (2015)](https://doi.org/10.1103/PhysRevLett.115.036402) |
| `r2scan` | [Furness et al., *J. Phys. Chem. Lett.* **11**, 8208–8215 (2020)](https://doi.org/10.1021/acs.jpclett.0c02405) · [Correction, *J. Phys. Chem. Lett.* **11**, 9248–9248 (2020)](https://doi.org/10.1021/acs.jpclett.0c03077) |
| `tpss` | [Tao et al., *Phys. Rev. Lett.* **91**, 146401 (2003)](https://doi.org/10.1103/PhysRevLett.91.146401) · [Perdew et al., *J. Chem. Phys.* **120**, 6898–6911 (2004)](https://doi.org/10.1063/1.1665298) |
| `revtpss` | [Perdew et al., *Phys. Rev. Lett.* **103**, 026403 (2009)](https://doi.org/10.1103/PhysRevLett.103.026403) · [Correction, *Phys. Rev. Lett.* **106**, 179902 (2011)](https://doi.org/10.1103/PhysRevLett.106.179902) |
| `m06-l` | [Zhao and Truhlar, *J. Chem. Phys.* **125**, 194101 (2006)](https://doi.org/10.1063/1.2370993) · [Zhao and Truhlar, *Theor. Chem. Acc.* **120**, 215–241 (2008)](https://doi.org/10.1007/s00214-007-0310-x) |

</details>

<details>
<summary>Global hybrid GGAs</summary>

| Functional | Original papers and corrections |
|---|---|
| `pbe0` | [Adamo and Barone, *J. Chem. Phys.* **110**, 6158–6170 (1999)](https://doi.org/10.1063/1.478522) · [Ernzerhof and Scuseria, *J. Chem. Phys.* **110**, 5029–5036 (1999)](https://doi.org/10.1063/1.478401) |
| `pbe0-1/3` | [Cortona, *J. Chem. Phys.* **136**, 086101 (2012)](https://doi.org/10.1063/1.3690462) |
| `pbe38` | [Grimme et al., *J. Chem. Phys.* **132**, 154104 (2010)](https://doi.org/10.1063/1.3382344) |
| `pbe50` | [Bernard et al., *J. Chem. Phys.* **136**, 204103 (2012)](https://doi.org/10.1063/1.4714499) |
| `pbe-2x` | [Tahchieva et al., *J. Chem. Theory Comput.* **14**, 4806–4817 (2018)](https://doi.org/10.1021/acs.jctc.8b00174) |
| `b3lyp`, `b3lyp3`, `b3lyp5` | [Becke, *J. Chem. Phys.* **98**, 5648–5652 (1993)](https://doi.org/10.1063/1.464913) · [Lee et al., *Phys. Rev. B* **37**, 785–789 (1988)](https://doi.org/10.1103/PhysRevB.37.785) · [Stephens et al., *J. Phys. Chem.* **98**, 11623–11627 (1994)](https://doi.org/10.1021/j100096a001) · [Vosko et al., *Can. J. Phys.* **58**, 1200–1211 (1980)](https://doi.org/10.1139/p80-159) |
| `revb3lyp` | [Lu et al., *Comput. Theor. Chem.* **1015**, 64–71 (2013)](https://doi.org/10.1016/j.comptc.2013.04.009) · [Lu, *Int. J. Quantum Chem.* **115**, 502–509 (2015)](https://doi.org/10.1002/qua.24876) |
| `b3lyps` | [Reiher et al., *Theor. Chem. Acc.* **107**, 48–55 (2001)](https://doi.org/10.1007/s00214-001-0300-3) |
| `mb3lyp-rc04` | [Tognetti et al., *Chem. Phys. Lett.* **439**, 381–385 (2007)](https://doi.org/10.1016/j.cplett.2007.03.081) |
| `b3lyp-mcm1`, `b3lyp-mcm2` | [Caldeira and Custodio, *J. Mol. Model.* **25**, 62 (2019)](https://doi.org/10.1007/s00894-019-3952-4) |
| `b3pw91` | [Becke, *J. Chem. Phys.* **98**, 5648–5652 (1993)](https://doi.org/10.1063/1.464913) |
| `b3p86` | [Becke, *J. Chem. Phys.* **98**, 5648–5652 (1993)](https://doi.org/10.1063/1.464913) · [Perdew, *Phys. Rev. B* **33**, 8822–8824 (1986)](https://doi.org/10.1103/PhysRevB.33.8822) |
| `b5050lyp` | [Shao et al., *J. Chem. Phys.* **118**, 4807–4818 (2003)](https://doi.org/10.1063/1.1545679) |
| `bhlyp` | [Becke, *J. Chem. Phys.* **98**, 1372–1377 (1993)](https://doi.org/10.1063/1.464304) · [Becke, *Phys. Rev. A* **38**, 3098–3100 (1988)](https://doi.org/10.1103/PhysRevA.38.3098) · [Lee et al., *Phys. Rev. B* **37**, 785–789 (1988)](https://doi.org/10.1103/PhysRevB.37.785) |
| `mpw1pw91`, `mpw1pbe`, `mpw1lyp` | [Adamo and Barone, *J. Chem. Phys.* **108**, 664–675 (1998)](https://doi.org/10.1063/1.475428) |
| `mpw1k` | [Lynch et al., *J. Phys. Chem. A* **104**, 4811–4815 (2000)](https://doi.org/10.1021/jp000497z) |
| `x3lyp` | [Xu and Goddard, *Proc. Natl. Acad. Sci. USA* **101**, 2673–2677 (2004)](https://doi.org/10.1073/pnas.0308730100) |
| `b97` | [Becke, *J. Chem. Phys.* **107**, 8554–8560 (1997)](https://doi.org/10.1063/1.475007) |
| `b97-1` | [Hamprecht et al., *J. Chem. Phys.* **109**, 6264–6271 (1998)](https://doi.org/10.1063/1.477267) |
| `b97-2` | [Wilson et al., *J. Chem. Phys.* **115**, 9233–9242 (2001)](https://doi.org/10.1063/1.1412605) |
| `b97-3` | [Keal and Tozer, *J. Chem. Phys.* **123**, 121103 (2005)](https://doi.org/10.1063/1.2061227) |
| `b1lyp`, `b1pw91` | [Adamo and Barone, *Chem. Phys. Lett.* **274**, 242–250 (1997)](https://doi.org/10.1016/S0009-2614(97)00651-9) |

For `b3p86` and `bhlyp` the references identify the underlying exchange and correlation ingredients. Libxc also specifies implementation conventions for these combinations. The B3LYP entries share the same parent papers. The [functional catalogue](#global-hybrid-ggas) distinguishes the VWN choices.

</details>

<details>
<summary>Global hybrid meta-GGAs</summary>

| Functional | Original papers and corrections |
|---|---|
| `scan0` | [Hui and Chai, *J. Chem. Phys.* **144**, 044114 (2016)](https://doi.org/10.1063/1.4940734) · [Sun et al., *Phys. Rev. Lett.* **115**, 036402 (2015)](https://doi.org/10.1103/PhysRevLett.115.036402) |
| `r2scanh`, `r2scan0`, `r2scan50` | [Bursch et al., *J. Chem. Phys.* **156**, 134105 (2022)](https://doi.org/10.1063/5.0086040) |
| `tpssh` | [Staroverov et al., *J. Chem. Phys.* **119**, 12129–12137 (2003)](https://doi.org/10.1063/1.1626543) |
| `revtpssh` | [Csonka et al., *J. Chem. Theory Comput.* **6**, 3688–3703 (2010)](https://doi.org/10.1021/ct100488v) |
| `tpss0` | [Grimme, *J. Phys. Chem. A* **109**, 3067–3077 (2005)](https://doi.org/10.1021/jp050036j) |
| `b1b95` | [Becke, *J. Chem. Phys.* **104**, 1040–1046 (1996)](https://doi.org/10.1063/1.470829) |
| `pw6b95` | [Zhao and Truhlar, *J. Phys. Chem. A* **109**, 5656–5667 (2005)](https://doi.org/10.1021/jp050536c) |
| `m05` | [Zhao et al., *J. Chem. Phys.* **123**, 161103 (2005)](https://doi.org/10.1063/1.2126975) |
| `m05-2x` | [Zhao et al., *J. Chem. Theory Comput.* **2**, 364–382 (2006)](https://doi.org/10.1021/ct0502763) |
| `m06`, `m06-2x` | [Zhao and Truhlar, *Theor. Chem. Acc.* **120**, 215–241 (2008)](https://doi.org/10.1007/s00214-007-0310-x) |
| `m06-hf` | [Zhao and Truhlar, *J. Phys. Chem. A* **110**, 13126–13130 (2006)](https://doi.org/10.1021/jp066479k) |
| `m08-hx`, `m08-so` | [Zhao and Truhlar, *J. Chem. Theory Comput.* **4**, 1849–1868 (2008)](https://doi.org/10.1021/ct800246v) |
| `revm06` | [Wang et al., *Proc. Natl. Acad. Sci. USA* **115**, 10257–10262 (2018)](https://doi.org/10.1073/pnas.1810421115) |
| `mn15` | [Yu et al., *Chem. Sci.* **7**, 5032–5051 (2016)](https://doi.org/10.1039/C6SC00705H) |

</details>

<details>
<summary>Range-separated and screened hybrids</summary>

| Functional | Original papers and corrections |
|---|---|
| `cam-b3lyp` | [Yanai et al., *Chem. Phys. Lett.* **393**, 51–57 (2004)](https://doi.org/10.1016/j.cplett.2004.06.011) |
| `cam-qtp-00` | [Verma and Bartlett, *J. Chem. Phys.* **140**, 18A534 (2014)](https://doi.org/10.1063/1.4871409) |
| `cam-qtp-01` | [Jin and Bartlett, *J. Chem. Phys.* **145**, 034107 (2016)](https://doi.org/10.1063/1.4955497) |
| `cam-qtp-02`, `lc-qtp` | [Haiduke and Bartlett, *J. Chem. Phys.* **148**, 184106 (2018)](https://doi.org/10.1063/1.5025723) |
| `lc-blyp` | [Tawada et al., *J. Chem. Phys.* **120**, 8425–8433 (2004)](https://doi.org/10.1063/1.1688752) |
| `lc-wpbe` | [Vydrov and Scuseria, *J. Chem. Phys.* **125**, 234109 (2006)](https://doi.org/10.1063/1.2409292) |
| `lrc-wpbe`, `lrc-wpbeh` | [Rohrdanz et al., *J. Chem. Phys.* **130**, 054112 (2009)](https://doi.org/10.1063/1.3073302) |
| `wb97`, `wb97x` | [Chai and Head-Gordon, *J. Chem. Phys.* **128**, 084106 (2008)](https://doi.org/10.1063/1.2834918) |
| `wb97x-d` | [Chai and Head-Gordon, *Phys. Chem. Chem. Phys.* **10**, 6615 (2008)](https://doi.org/10.1039/B810189B) |
| `wb97x-d3` | [Lin et al., *J. Chem. Theory Comput.* **9**, 263–272 (2013)](https://doi.org/10.1021/ct300715s) |
| `wb97x-v` | [Mardirossian and Head-Gordon, *Phys. Chem. Chem. Phys.* **16**, 9904 (2014)](https://doi.org/10.1039/C3CP54374A) |
| `wb97x-d3bj` | [Mardirossian and Head-Gordon, *Phys. Chem. Chem. Phys.* **16**, 9904 (2014)](https://doi.org/10.1039/C3CP54374A) · [Najibi and Goerigk, *J. Chem. Theory Comput.* **14**, 5725–5738 (2018)](https://doi.org/10.1021/acs.jctc.8b00842) |
| `wb97x-d4` | [Mardirossian and Head-Gordon, *Phys. Chem. Chem. Phys.* **16**, 9904 (2014)](https://doi.org/10.1039/C3CP54374A) · [Najibi and Goerigk, *J. Comput. Chem.* **41**, 2562–2572 (2020)](https://doi.org/10.1002/jcc.26411) |
| `hse03` | [Heyd et al., *J. Chem. Phys.* **118**, 8207–8215 (2003)](https://doi.org/10.1063/1.1564060) · [Correction, *J. Chem. Phys.* **124**, 219906 (2006)](https://doi.org/10.1063/1.2204597) |
| `hse06` | [Heyd et al., *J. Chem. Phys.* **118**, 8207–8215 (2003)](https://doi.org/10.1063/1.1564060) · [Correction, *J. Chem. Phys.* **124**, 219906 (2006)](https://doi.org/10.1063/1.2204597) · [Krukau et al., *J. Chem. Phys.* **125**, 224106 (2006)](https://doi.org/10.1063/1.2404663) |
| `hse12`, `hse12s` | [Moussa et al., *J. Chem. Phys.* **136**, 204117 (2012)](https://doi.org/10.1063/1.4722993) |
| `hsesol` | [Schimka et al., *J. Chem. Phys.* **134**, 024116 (2011)](https://doi.org/10.1063/1.3524336) |
| `m11` | [Peverati and Truhlar, *J. Phys. Chem. Lett.* **2**, 2810–2817 (2011)](https://doi.org/10.1021/jz201170d) |
| `revm11` | [Verma et al., *J. Phys. Chem. A* **123**, 2966–2990 (2019)](https://doi.org/10.1021/acs.jpca.8b11499) |
| `wr2scan` | [Wittmann et al., *J. Chem. Phys.* **159**, 224103 (2023)](https://doi.org/10.1063/5.0174988) · [Furness et al., *J. Phys. Chem. Lett.* **11**, 8208–8215 (2020)](https://doi.org/10.1021/acs.jpclett.0c02405) · [Correction, *J. Phys. Chem. Lett.* **11**, 9248–9248 (2020)](https://doi.org/10.1021/acs.jpclett.0c03077) |
| `lc-tmlyp` | [Jana et al., *Chem. Phys. Lett.* **713**, 1–9 (2018)](https://doi.org/10.1016/j.cplett.2018.10.007) |
| `wb97m-v` | [Mardirossian and Head-Gordon, *J. Chem. Phys.* **144**, 214110 (2016)](https://doi.org/10.1063/1.4952647) |
| `wb97m-d3bj` | [Mardirossian and Head-Gordon, *J. Chem. Phys.* **144**, 214110 (2016)](https://doi.org/10.1063/1.4952647) · [Najibi and Goerigk, *J. Chem. Theory Comput.* **14**, 5725–5738 (2018)](https://doi.org/10.1021/acs.jctc.8b00842) |
| `wb97m-d4` | [Mardirossian and Head-Gordon, *J. Chem. Phys.* **144**, 214110 (2016)](https://doi.org/10.1063/1.4952647) · [Najibi and Goerigk, *J. Comput. Chem.* **41**, 2562–2572 (2020)](https://doi.org/10.1002/jcc.26411) |
| `mn12-sx` | [Peverati and Truhlar, *Phys. Chem. Chem. Phys.* **14**, 16187 (2012)](https://doi.org/10.1039/C2CP42576A) |
| `m06-sx` | [Wang et al., *Proc. Natl. Acad. Sci. USA* **117**, 2294–2301 (2020)](https://doi.org/10.1073/pnas.1913699117) |

The −V, D3(BJ) and D4 variants share an electronic functional. Use the paper for the selected dispersion treatment as well.

</details>

---

[All methods](../../README.md#methods) · [SCF troubleshooting](../scf.md) · [Input guide](../input.md) · [Basis sets](../basis.md)
