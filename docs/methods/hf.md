# Hartree–Fock references

> **Example inputs** &nbsp; **[Direct HF](../../examples/hf/water_hf_direct_scf.inp)** · **[ROHF cation guess](../../examples/extended/nh2_rohf_cation_guess.inp)** · **[Water gradient](../../examples/hf/water_hf_rijk_gradient.inp)** ([XYZ](../../examples/hf/water.xyz)) · **[OH frequencies](../../examples/hf/oh_radical_uhf_freq_thermo.inp)** ([XYZ](../../examples/hf/oh_radical.xyz)) · **[Low-spin example](../../examples/extended/h2_lowspin_rohf.inp)**

**[RI fitting switches and examples](../ri-fitting.md)** · Set `ri_aux = true` or `ri_aux = false` in the block for the step you want to change.

**[Controls and defaults](#scf-convergence)** · [Memory and direct SCF](#integral-storage-and-direct-scf) · [Initial guesses](#initial-guesses-for-hf) · [UHF spin contamination](#uhf-spin-contamination) · [Convergence presets](#convergence-presets) · [Difficult SCF cases](../scf.md) · [External electric field](../electric-field.md)

Hartree–Fock (HF) optimizes a single determinant. Start with the charge and multiplicity, then choose how much freedom to give the α and β orbitals. The choice carries over to subsequent correlation calculations.

| Method | Orbitals | Typical application |
|---|---|---|
| `HF` or `RHF` for a closed shell | Shared spatial orbitals, all doubly occupied | Closed-shell molecules and references for [MP2](mp2.md) and [CCSD(T)](ccsd-t.md) |
| `UHF` | Independent α and β sets | Radicals and open-shell fragments. [Check spin contamination](#uhf-spin-contamination). |
| `ROHF` | Shared doubly occupied orbitals and high-spin open shells | A spin-pure high-spin determinant |
| `lowspin-ROHF` | A singlet from two open orbitals with a triplet reference (`multi = 3`) | Single-point energies only. See the [example](../../examples/extended/h2_lowspin_rohf.inp) and [low-spin solver settings](dft.md#low-spin-orbital-optimization). |
| `HF-3c` | Composite recipe with its own small basis and corrections | Low-cost molecular calculations. Omit a separate basis choice. |

For a non-singlet, plain `HF` selects the unrestricted route. Use `ROHF` explicitly to request restricted open-shell orbitals. The ordinary RHF, UHF and high-spin ROHF drivers support analytical gradients and Hessians.

## Integral storage and direct SCF

**Conventional HF stores the four-centre electron repulsion integrals in RAM by default.** Reusing them usually makes each SCF cycle faster. Storage grows roughly as the fourth power of the number of basis functions. Even a medium-sized molecule with a large basis can run out of memory. For example, acetone with cc-pVQZ has 400 basis functions. Its packed integral array alone takes about **24 GiB**. [Check the memory estimates for water, toluene and other molecules.](../scf.md#when-the-integrals-do-not-fit)

### Running HF with less memory

**Set `direct_scf = true` inside `@scf`.** Keep `method = HF` unchanged. The [water input](../../examples/hf/water_hf_direct_scf.inp) shows where to put the setting.

```text
# Calculate the HF energy of water without storing the four-centre integrals.

nproc = 2
memory = 1024

method = HF
basis = def2-SVP
todo = Energy

charge = 0
multi = 1
xyz = [
  O  0.000  0.000  0.000
  H  0.000 -0.757  0.587
  H  0.000  0.757  0.587
]

verbosity = 1

@scf
  direct_scf = true
  max_iterations = 150
end
```

**[Open the `direct_scf = true` example input (water_hf_direct_scf.inp)](../../examples/hf/water_hf_direct_scf.inp)**

In `@scf`, `direct_scf = true` switches on direct integral evaluation. The optional `max_iterations` setting raises the iteration limit to 150. For this geometry, both stored and direct HF give **−75.960975170739 Eₕ**.

**Check the Fock build.** If the output shows only a short summary, add `guess = sad` inside the `@scf` block above. With `verbosity = 1` the detailed output shows `Fock build` as `integral-direct, incremental` and `AO ERI tensor retained` as `no`.

Direct SCF evaluates screened integrals as needed and updates the Fock matrix from changes in the density. It saves memory at the cost of more integral evaluations.

| Setting in `@scf` | How HF builds the Fock matrix | When to use it |
|---|---|---|
| `direct_scf = false` (default) | Reuses the packed four-centre integrals when they fit. | Start here if RAM permits. You can omit this line. |
| `direct_scf = true` | Builds conventional J and K directly. Fitted iterations can accelerate convergence. | Keep four-centre accuracy with less memory. [Example input](../../examples/hf/water_hf_direct_scf.inp) |
| `direct_scf = true` and `ri_aux = false` on separate lines | Uses only direct four-centre builds. | Skip the fitted start if its workspace also exceeds the budget. |

The same storage choices apply to UHF and high-spin ROHF. In a direct calculation, RHF can use fitted iterations with exact corrections. UHF and ROHF can use RI-JK to obtain the initial density. Both direct settings target the conventional four-centre result.

To fit J and K throughout the SCF instead, use `method = HF-RIJK` and omit the direct SCF setting. See the [RI-JK gradient example](#closed-shell-gradient-with-fitting).

Some calculations switch to direct SCF automatically when the packed array exceeds `memory`. A later correlation or response step can still require stored integrals.

## Initial guesses for HF

Use `guess` inside `@scf` to choose the starting density. Start with `sad`. If a calculation stalls or gives unexpected occupations, compare a second guess at the **same geometry, charge, multiplicity and basis**.

| `guess` | How the program starts | When to try it |
|---|---|---|
| `sad` (default) | Superposes spherically averaged free-atom SCF densities. | First choice for most molecules. |
| `core` | Occupies eigenvectors of the one-electron core Hamiltonian. | Simple systems or an independent check. The initial orbitals lack electronic screening. |
| `diagonal` | Keeps only the diagonal of an atomic density and restores the electron count. | A simple alternative when an atomic start is troublesome. |
| `minao` | Projects atomic orbitals from STO-3G into the target basis. | A compact atomic start for a large basis, provided STO-3G covers the atoms. |
| `huckel` | Builds extended Hückel molecular orbitals in a minimal basis and projects them. | Try when the starting guess needs bonding information. |
| `gfn1-xtb` | Projects GFN1-xTB valence orbitals and adds atomic core orbitals. | Closed shells with supported elements. This costs an extra semiempirical calculation. |

**[How to handle difficult SCF convergence](../scf.md)**

## UHF spin contamination

A UHF determinant has a definite spin projection $M_S$ but can mix states of different total spin. For multiplicity `multi`, the desired spin is $S=(\mathrm{multi}-1)/2$. The pure-state expectation in units of $\hbar^2$ is $S(S+1)$.

For $N_\alpha\ge N_\beta$ and $M_S=(N_\alpha-N_\beta)/2$, the occupied α and β orbitals give

$$
\langle \hat S^2\rangle_{\mathrm{UHF}}
= M_S(M_S+1)+N_\beta
-\sum_{i=1}^{N_\alpha}\sum_{j=1}^{N_\beta}
\left|\langle\phi_i^\alpha\mid\phi_j^\beta\rangle\right|^2 .
$$

$$
\Delta S^2=\langle \hat S^2\rangle_{\mathrm{UHF}}-S(S+1).
$$

Compare `Actual <S^2>` with `Optimal <S^2>` under `Spin diagnostics` in the detailed output. The target is 0 for a singlet, 0.75 for a doublet, 2 for a triplet and 3.75 for a quartet. An excess measures higher-spin admixture. Its effect on an energy difference depends on both states.

To reproduce the diagnostic, use the [OH input below](#open-shell-frequencies) with `todo = Energy` and append these settings after the geometry.

```ini
verbosity = 1

@scf
  guess = sad
end
```

At 0.970 Å, UHF/def2-SVP gives **0.754814** against **0.750000**, an excess of **0.004814**. If the excess is appreciable, inspect the spin density and occupied orbitals, repeat with another guess and compare with high-spin ROHF when appropriate. [Stretched H₂](../scf.md#when-a-lower-energy-has-the-wrong-spin) illustrates how a lower energy can accompany strong spin contamination.

## Closed-shell gradient with fitting

The [water gradient input](../../examples/hf/water_hf_rijk_gradient.inp) and its [geometry](../../examples/hf/water.xyz) use `HF-RIJK` to fit the Coulomb and exchange matrices throughout the SCF. The `@scf` block selects DIIS, allows 150 iterations and sets tolerances of `1e-10` Eₕ for energy and `1e-8` for density. Check both residuals before using the gradient.

## Open-shell frequencies

```text
# Calculate the OH stretching mode at the supplied doublet geometry.

nproc = 2
memory = 2000

method = UHF
basis = def2-SVP
todo = freq

charge = 0
multi = 2
xyz = [
  O 0.000000 0.000000 0.000000
  H 0.000000 0.000000 0.970000
]
```

`Freq` evaluates the curvature at the input geometry. Use `todo = Opt Freq` to optimize first. At a minimum, OH has one internal vibration after translation and rotation have been removed.

## SCF convergence

Use `@scf` for the Gaussian HF or Kohn–Sham reference. The [direct HF example](#running-hf-with-less-memory) keeps the default energy and density thresholds and raises the limit to 150 iterations. The energy, density and orbital gradient test different aspects of the electronic solution.

| Keyword | Default | What to change |
|---|---|---|
| `convergence` | `StandardSCF` | Choose a preset below. Explicit thresholds and `max_iterations` override the preset. |
| `energy_threshold` | `1e-10` Eₕ | Maximum absolute change in total energy between cycles. Tighten this for small energy differences. |
| `density_threshold` | `1e-8` | RMS change in the AO density matrix. Tighten this to reduce noise in properties and forces. |
| `gradient_threshold` | `1e-9` | RMS orbital gradient in the orthonormal basis. This measures electronic stationarity. Geometry optimization has separate force tolerances. |
| `max_iterations` | `100` | Positive cycle limit. Raise it when the electronic residuals are still decreasing. |
| `guess` | `sad` | Choose the [initial density](#initial-guesses-for-hf). Use `guess` or its alias `initial_guess` inside `@scf`. |
| `mixer` | `diis` | Adaptive Pulay DIIS extrapolates the effective matrix. Try `broyden` for density mixing if DIIS oscillates. |
| `diis_subspace` | `10` | Number of retained iterations. Use at least 2 for DIIS. A smaller history can remove stale directions. |
| `damping` | `0` | Fraction of the old density retained, from 0 to less than 1. Try `0.2` for early oscillations. Damping and Broyden require conventional J and K. |
| `level_shift` | `0` Eₕ | Temporary orbital shift in hartree. Try `0.2` for alternating occupations. Use a nonnegative value. |
| `guess_mix` | `false` | UHF singlets only. Mix the HOMO and LUMO on a fresh start to allow broken spin symmetry. |
| `uhf_stability` | `false` | Set `true` to test UHF stability and allow a restart along an unstable rotation. Check the resulting spin and energy. |
| `kalman` | Off | Experimental closed-shell RHF option. Requires DIIS, zero damping and zero level shift. See the advanced settings below. |

The short keys `ethresh`, `qconv` and `gconv` refer to `energy_threshold`, `density_threshold` and `gradient_threshold`, respectively. All three are electronic criteria.

### Convergence presets

| `convergence` | Energy (Eₕ) | Density RMS | Orbital RMS | Maximum cycles |
|---|---:|---:|---:|---:|
| `RecklessSCF` | 1e-5 | 1e-3 | 1e-4 | 50 |
| `SloppySCF` | 1e-6 | 1e-5 | 1e-6 | 75 |
| `ChillSCF` | 1e-8 | 1e-6 | 1e-7 | 100 |
| `StandardSCF` | 1e-10 | 1e-8 | 1e-9 | 100 |
| `FussySCF` | 1e-11 | 1e-9 | 1e-10 | 150 |
| `TightAssSCF` | 1e-12 | 1e-10 | 1e-11 | 200 |
| `ParanoidSCF` | 1e-13 | 1e-11 | 1e-12 | 300 |

Use a loose preset for screening or preliminary steps. Recheck the final geometry at the accuracy needed for the observable. For finite differences, repeat with tighter electronic thresholds and check that the result is stable.

### Integral storage and difficult references

Set `memory` with `nproc` at the top of the input. The default planning target is 1024 MiB unless overridden. Leave headroom for other allocations. See [estimating memory](../scf.md#when-the-integrals-do-not-fit).

| Keyword in `@scf` | Default | Purpose |
|---|---|---|
| `direct_scf` | `false` | Use the [direct HF input](#running-hf-with-less-memory) when the integrals exceed RAM. Add `ri_aux = false` to skip the fitted start. |
| `rijk` | `false` for HF | Set `true` to fit the Coulomb and exchange matrices. The method name `HF-RIJK` makes the same choice. Use one selector. |
| `jk_basis` | Automatic for RI-JK | Select a fitting basis by name. A named basis requests RI-JK. Omit it for direct SCF. |
| `ecp_backend` | `auto` | Choose the effective core potential evaluator. Automatic selection uses `libecpint` if built in, otherwise `native`. An explicit `libecpint` request requires that feature. |
| `eri_engine` | Automatic | For exact closed-shell HF single-point energies, select an integral implementation for comparison. Choices are `hybrid-os`, `os`, `os-z-direct`, `os-z-cached`, `os-z-factored` and `os-z-coeff-dp`. This choice leaves the basis and integral thresholds unchanged. |
| `scf_fallback` | `true` | Allow direct orbital optimization after ordinary iteration stalls. This is independent of `direct_scf`. |
| `scf_stall_detection` | `true` | Detect stagnation before the cycle limit. Set `false` to let the iterative solver exhaust its full budget first. |

<details>
<summary>Advanced settings for SCF stagnation and experimental RHF mixing</summary>

The following controls in `@scf` change when the solver intervenes. They leave the final convergence thresholds intact.

| Keyword | Default | Purpose |
|---|---:|---|
| `scf_stall_rescue_after` | 30 | Earliest cycle for the progress-budget test. |
| `scf_stall_window` | 10 | Number of cycles examined for slow progress or a plateau. |
| `scf_stall_progress_ratio` | 3 | Reduction factor in the commutator residual considered progress over the window. |
| `scf_stall_endgame_threshold` | 1e-4 | Commutator threshold that activates the near-convergence test. |
| `scf_stall_endgame_window` | 6 | Cycles allowed for progress near convergence. |
| `scf_stall_plateau_energy_gain` | 1e-5 Eₕ | Minimum energy improvement that counts as progress in the plateau test. |
| `scf_stall_plateau_density_factor` | 100 | Density change relative to its convergence threshold required before flagging a plateau. |
| `scf_stall_excursion_minimum` | 3 | Excursions required to diagnose a limit cycle. |
| `scf_stall_divergence_swing` | 1 Eₕ | Energy rise counted as a divergence event. |
| `scf_stall_divergence_count` | 3 | Number of such events that triggers intervention. |

For the experimental RHF mixer, use a single `@scf` entry such as `kalman = diis,history=8,prior=0.3,alpha=1`. Available modes are `shadow`, `diis`, `response`, `risk-diis`, `inverse`, `coefficients`, `bank` and `scaled-diis`. Omit the entry for standard SCF.

The following parameters appear on the same `kalman` line after the mode, separated by commas. Only the options used by the selected mode affect its updates.

| Parameter | Default | Purpose |
|---|---|---|
| `warmup` | `3` | Number of observations before using the fitted response, from 2 through `history` + 1. |
| `history` | `8` | Retained observations, from 2 through 32. |
| `rank` | `8` | Maximum fitted response rank, from 1 through 32. |
| `prior` | `1` | Standard deviation of the initial response model. |
| `floor` | `1e-10` hartree | Lower bound on the assumed discrepancy between observed and predicted changes. |
| `nonlinearity` | `0.1` | Increase the model uncertainty for larger steps. |
| `risk` | `1` | Weight on prediction uncertainty in the step choice. |
| `alpha` | `1` | Upper bound on the proposed step multiplier. |
| `trust` | `10` hartree | Step bound measured in the orthonormal Fock matrix representation. |
| `ridge` | `1e-3` | Relative diagonal penalty for regularizing the empirical fit. |
| `beta` | `1` | Baseline inverse-response scale or fixed-point step for the direction bank. |
| `carry` | `false` | Use the previous coefficients as the initial centre of the coefficient model. |
| `scale` | `false` | Apply Gram-matrix scaling to the DIIS proposal. |

</details>

### Derivative accuracy

Use `todo = Hessian` or `todo = Freq` to select analytical derivatives where available. To compare against finite differences, use `todo = NumHessian` or `todo = NumFreq`.

| Top-level key | Default | What it controls |
|---|---|---|
| `hessian_method` | `auto` | Use the supported analytical path first. For numerical derivatives, `full` displaces each Cartesian coordinate separately. `coloured` groups displacements of well-separated atoms on supported jobs. |
| `hessian_cutoff` | `8.0` Å | Coupling range for `coloured`. A larger cutoff retains more couplings and reduces the number of displacements that can be grouped. Compare against `full` before relying on small frequencies. |

## References

- **Self-consistent atomic orbitals** · D. R. Hartree, [The Wave Mechanics of an Atom with a Non-Coulomb Central Field. Part I. Theory and Methods](https://doi.org/10.1017/S0305004100011919), *Proc. Cambridge Philos. Soc.* **24**, 89–110 (1928).
- **Antisymmetry and exchange** · V. Fock, [Näherungsmethode zur Lösung des quantenmechanischen Mehrkörperproblems](https://doi.org/10.1007/BF01340294), *Z. Phys.* **61**, 126–148 (1930).
- **Closed-shell equations in a finite basis** · C. C. J. Roothaan, [New Developments in Molecular Orbital Theory](https://doi.org/10.1103/RevModPhys.23.69), *Rev. Mod. Phys.* **23**, 69–89 (1951).
- **Unrestricted orbitals for radicals** · J. A. Pople and R. K. Nesbet, [Self-Consistent Orbitals for Radicals](https://doi.org/10.1063/1.1740120), *J. Chem. Phys.* **22**, 571–572 (1954).
- **Restricted open-shell theory** · C. C. J. Roothaan, [Self-Consistent Field Theory for Open Shells of Electronic Systems](https://doi.org/10.1103/RevModPhys.32.179), *Rev. Mod. Phys.* **32**, 179–185 (1960).
- **Recurrence for Gaussian molecular integrals** · S. Obara and A. Saika, [Efficient recursive computation of molecular integrals over Cartesian Gaussian functions](https://doi.org/10.1063/1.450106), *J. Chem. Phys.* **84**, 3963–3974 (1986).
- **Direct SCF** · J. Almlöf, K. Fægri Jr. and K. Korsell, [Principles for a direct SCF approach to LICAO–MO ab initio calculations](https://doi.org/10.1002/jcc.540030314), *J. Comput. Chem.* **3**, 385–399 (1982).
- **RI approximation to Coulomb and exchange integrals** · O. Vahtras, J. Almlöf and M. W. Feyereisen, [Integral approximations for LCAO-SCF calculations](https://doi.org/10.1016/0009-2614(93)89151-7), *Chem. Phys. Lett.* **213**, 514–518 (1993).
- **Fitting the exchange matrix** · F. Weigend, [Hartree–Fock exchange fitting basis sets for H to Rn](https://doi.org/10.1002/jcc.20702), *J. Comput. Chem.* **29**, 167–175 (2008).
- **HF-3c** · R. Sure and S. Grimme, [Corrected small basis set Hartree‐Fock method for large systems](https://doi.org/10.1002/jcc.23317), *J. Comput. Chem.* **34**, 1672–1685 (2013).

---

[All methods](../../README.md#methods) · [SCF troubleshooting](../scf.md) · [Input guide](../input.md) · [Basis sets](../basis.md)
