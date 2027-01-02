# SCF convergence for difficult HF and DFT calculations

[HF and UHF](methods/hf.md) · [Kohn–Sham DFT](methods/dft.md) · [Input format](input.md) · [All methods](../README.md#methods)

**Start with the symptom.** Check the geometry, charge, multiplicity and electron count first. A neutral radical and its cation have different electron counts. Always enter the charge and multiplicity of the **target**. Change one setting at a time and keep the original output for comparison.

| What you see | First change to try | What to check next |
|---|---|---|
| The job runs out of RAM building integrals | [Check the integral storage](#when-the-integrals-do-not-fit). For conventional HF or supported DFT, try `direct_scf = true`. | If the fitted start also exceeds RAM, add `ri_aux = false` in the same block. |
| The energy decreases steadily until the iteration limit | [Raise `max_iterations`](#when-progress-is-steady-but-slow) from 100 to 150 or 200. | The density change and orbital residual should also decrease. |
| The energy alternates between two values or orbital occupations swap | [Try `level_shift = 0.2`](#when-occupations-oscillate). | Confirm the intended occupations again without the shift. |
| The first steps are erratic or DIIS stalls | [Change the guess](#choosing-an-initial-guess), then try a shorter DIIS history or modest density damping. | Check whether the integral treatment also changed. |
| A doublet has competing singly occupied orbitals | For ROHF or supported UKS, [start from the cation](#starting-a-radical-from-the-cation). | Verify the projected orbitals and the final spin. |
| Two guesses give different converged energies | [Inspect the spin and occupations](#when-a-lower-energy-has-the-wrong-spin) of both solutions. | Check stability and identify the intended electronic state. |
| A supposedly converged energy gives noisy forces | [Tighten the electronic thresholds](#convergence-presets). For DFT, check a finer [XC grid](methods/dft.md#quadrature-in-grid) separately. | Recheck the property and state at the same geometry. |

## Read the iteration history

For a detailed HF or DFT energy calculation, set `verbosity = 1` at the top level and specify `guess = sad` in `@scf`. Check the `Fock build` and `Initial density` or `Initial guess` lines. The shorter output for simple inputs can omit the iteration table. Use `behemoth --check job.inp` to check input syntax before running `behemoth job.inp`.

| Column in detailed output | What it measures | Standard threshold |
|---|---|---:|
| `Delta E (Eh)` | Absolute energy change between cycles | `1e-10` Eₕ |
| `RMS Delta P` | Root mean square change in the density matrix | `1e-8` |
| `RMS Commutator` | Residual measuring whether the occupied space is stationary under the current Fock or Kohn–Sham operator | `1e-9` |

**A flat energy can hide an unconverged density.** In the [water example](#comparing-stored-direct-and-fitted-integrals) with conventional RHF, the energy already met its threshold at cycle 9. Both other columns were still above their thresholds.

| RHF cycle | Absolute energy change (Eₕ) | RMS density change | RMS commutator |
|---:|---:|---:|---:|
| 9 | 1.86 × 10⁻¹¹ | 7.23 × 10⁻⁷ | 4.21 × 10⁻⁸ |
| 10 | 4.69 × 10⁻¹³ | 1.05 × 10⁻⁷ | 3.04 × 10⁻⁹ |
| 11 | 1.14 × 10⁻¹³ | 5.65 × 10⁻⁹ | 4.33 × 10⁻¹⁰ |

The ordinary restricted solver checks all three quantities and verifies the unshifted orbitals. UHF and high-spin ROHF can satisfy the stationarity test through the density change or orbital residual in addition to the energy criterion. UKS checks spin-resolved residuals. Use the final convergence message and inspect the solution. The orbital residual is an electronic quantity, distinct from the force on a nucleus.

## Choosing an initial guess

Use one `guess` entry **inside** `@scf`. The alias `initial_guess` accepts the same names. A good starting density can help both convergence and the choice of electronic state. An optimization or trajectory that already supplies a density can reuse it instead of constructing a fresh one.

| `guess` | Useful when | Construction and limitations |
|---|---|---|
| `sad` | Starting a routine calculation | **Default.** Superposes spherically averaged atomic SCF densities. |
| `huckel` | A superposition of atoms gives the wrong initial bonding pattern | Projects extended Hückel orbitals from a minimal basis. |
| `minao` | You want a different atomic starting density in a large target basis | Projects occupied atomic orbitals from STO-3G. Check basis coverage. |
| `core` | You need a simple, independent check | Diagonalizes the one-electron Hamiltonian. The lack of screening can make it poor for larger molecules. |
| `diagonal` | You want to remove off-diagonal atomic density terms | Keeps the diagonal part and restores the electron count. |
| `gfn1-xtb` | A closed-shell molecule needs a molecular starting guess | Runs a preliminary GFN1-xTB calculation and projects its valence orbitals. Requires supported elements and a singlet. |

<details>
<summary>Other accepted spellings for the same six guesses</summary>

| `guess` | Equivalent input values |
|---|---|
| `sad` | `superposition`, `atomic` |
| `huckel` | `hueckel`, `eht` |
| `minao` | `minbas`, `minbas-proj`, `projection` |
| `core` | `hcore`, `onee`, `1e` |
| `diagonal` | `diag`, `diag-atomic` |
| `gfn1-xtb` | `gfn1`, `xtb` |

</details>

### Starting a radical from the cation

For a neutral doublet, the corresponding singlet cation may be much easier to converge. Removing the unpaired electron avoids the initial choice between nearly degenerate orbitals. The program performs one extra SCF at the same geometry, projects the orbitals into the target basis and restores the target occupations. The projected cation LUMO supplies the starting singly occupied orbital. The target SCF can still relax or change that occupation.

**Set both keywords inside `@scf`.** The option is off by default. The guess basis (`def2-SVP` by default) applies only to the preliminary calculation. It needs enough orbitals for the target occupation. Keep `charge = 0` and `multi = 2` for a neutral doublet.

```text
# Start neutral doublet NH2 from the projected singlet cation orbitals.

nproc = 2
memory = 1024

method = UKS PBE0
basis = cc-pVDZ
todo = Energy

charge = 0
multi = 2
xyz = [
  N  0.000  0.000  0.000
  H  0.000 -0.800  0.620
  H  0.000  0.800  0.620
]

verbosity = 1

@scf
  minus_1electron_guess = true
  minus_1electron_guess_basis = def2-SVP
end
```

Look for `Minus-1-electron guess`, charge 1 and multiplicity 1 for the preliminary SCF, then `projected minus-1-electron orbitals` and **5 α and 4 β electrons** for NH₂. The printed `Guess energy` belongs to the ion. Read the final energy from the neutral calculation.

| Target reference | Support and recommended action |
|---|---|
| High-spin ROHF | The [NH₂ ROHF input](../examples/extended/nh2_rohf_cation_guess.inp) uses `method = ROHF`. Look for `RHF on the cation` followed by `minus-one-electron cation (def2-SVP), projected` in the ROHF output. Higher multiplicities can require an open-shell preliminary state. |
| UKS without range separation | Uses the same functional for the preliminary calculation. The example uses the default RI-JK fit. |
| UHF | The current driver accepts the flag but starts from the ordinary guess. Use `guess = huckel` or `minao` for a different radical start. |
| Range-separated UKS | The program rejects the cation option. Use a standard `guess` instead. |
| RHF, RKS or ROKS | Use the ordinary starting guesses. |

For a charged target the preliminary charge is $Q+1$. For multiplicity $M>1$ the temporary multiplicity is $M-1$. The preliminary calculation supplies orbitals only. If it fails, check basis coverage and try a different guess basis, or turn the option off.

In this example, SAD and the cation start reached the same UKS–PBE0 energy of **−55.8102021651 Eₕ**. The `huckel` and `minao` starts also reached this solution. SAD needed 11 target cycles. The cation start used 8 preliminary and 12 target cycles. Reserve the extra calculation for difficult cases.

## When progress is steady but slow

If the last several residuals keep decreasing, raise `max_iterations`. Keep the requested accuracy. For example, put the following block after the geometry, or edit the existing `@scf` block.

```ini
@scf
  max_iterations = 200
end
```

If the calculation stops before the limit, look for a stall or a failed orbital minimization. A larger limit alone will seldom fix repeated occupations or a persistent plateau.

## When occupations oscillate

**Try a level shift first.** A positive `level_shift` temporarily raises the virtual space relative to the occupied orbitals. This can prevent a small gap from causing a different occupation on every iteration. It is measured in hartree and defaults to zero. A trial value of 0.2 Eₕ is a starting point for diagnosis.

```ini
@scf
  level_shift = 0.2
end
```

In ordinary HF, RKS and UKS iterations the shift switches off as the electronic residual drops to about `1e-4`. This internal cutoff is separate from the final `gradient_threshold`. The final orbitals must solve the unshifted problem. A large shift can slow progress or favour a particular occupation. Check the final state against an unshifted run from a second guess. Low-spin orbital optimization has [separate settings](methods/dft.md#low-spin-orbital-optimization).

**If the cycle persists, change one setting at a time.**

| Keyword in `@scf` | Default | Trial and reason |
|---|---|---|
| `diis_subspace` | `10` | Try `6` to forget older oscillating steps. Use at least 2 for DIIS. |
| `damping` | `0` | Try `0.2` to retain 20% of the previous density in a damped update. Values must be at least zero and below one. |
| `mixer` | `diis` | Try `broyden` for density mixing if adaptive DIIS keeps cycling. |

Use `diis` or `broyden` when combining a mixer with a named guess, a convergence preset or a level shift. The compact input format also accepts `fixed_diis` and `none` for simple calculations. Turning off acceleration can prevent convergence.

**Keep the integral treatment consistent.** For damping or Broyden, use conventional HF or add `NoRIJK` to the DFT method line. Check that the conventional integrals will fit. First establish a conventional baseline without mixing changes. A nonzero damping factor or Broyden can cause automatic fitting to switch off or an explicit RI-JK request to fail. If the intended production calculation uses RI-JK, repeat with that fit and verify the same electronic state.

### When the solver reports a stall

In `@scf`, the default `scf_stall_detection = true` can identify slow progress, cycling or divergence before the iteration limit. On supported calculations, `scf_fallback = true` lets the program try direct energy minimization by rotating the orbitals. This can cost several Fock builds per step. Both controls go at the top level.

Keep the rescue enabled for normal jobs. If it interrupts a calculation that still makes progress, try `scf_stall_detection = false` to allow the full iteration budget. Use `scf_fallback = false` to examine the original iterative failure in isolation. [Advanced stall controls](methods/hf.md#integral-storage-and-difficult-references) tune the detection thresholds. Direct **orbital minimization** changes the solver. `direct_scf` changes how integrals are handled.

## When a lower energy has the wrong spin

A converged UHF determinant can mix different total spins. Compare `Actual <S^2>` with `Optimal <S^2>`. The [UHF spin-contamination formula](methods/hf.md#uhf-spin-contamination) explains the difference. Also inspect the occupied orbitals and spin density. A stability check and a spin-purity check answer different questions.

Try the following example twice, first with `guess_mix = false` and then with `true`. At a bond length of 2.50 Å the two UHF solutions of H₂ are very different.

```text
# Test whether an unrestricted singlet can lower its energy by breaking spin symmetry.

nproc = 2
memory = 1024

method = UHF
basis = def2-SVP
todo = Energy

charge = 0
multi = 1
xyz = [
  H  0.000  0.000  0.000
  H  0.000  0.000  2.500
]

verbosity = 1

@scf
  guess = sad
  guess_mix = true
end
```

| Starting orbitals | UHF energy (Eₕ) | Actual ⟨S²⟩ | Singlet target |
|---|---:|---:|---:|
| Unmixed | −0.8652618944 | 0.000000 | 0 |
| Opposite α and β rotations | −0.9993622188 | 0.977701 | 0 |

The mixed solution lowers the energy by about 0.134 Eₕ, but it contains substantial higher-spin character. Treat it as a broken-symmetry determinant. A pure singlet requires ⟨S²⟩ = 0.

- `guess_mix = true` rotates the initial HOMO and LUMO by +45° for α and −45° for β. It applies to a fresh UHF start with equal spin populations and an available virtual orbital. It is off by default.
- `uhf_stability = true` checks for a lower solution and permits a restart along an unstable rotation. It is also off by default. A lower determinant can have **more** spin contamination. Always recheck the occupations and ⟨S²⟩ after a restart.
- For a high-spin radical, compare with ROHF when appropriate. Keep the geometry, basis, charge and multiplicity unchanged.

## When the integrals do not fit

**The same molecule can fit comfortably in memory with one basis and exceed it with another.** For toluene, the packed four-centre integrals take about **351 MiB with cc-pVDZ**, **2.77 GiB with aug-cc-pVDZ** and **10.07 GiB with cc-pVTZ**. With a 4 GiB budget, choose [direct HF](methods/hf.md#running-hf-with-less-memory) for the last case.

These estimates apply to conventional HF and DFT when storing the integrals. They use the spherical orbital basis functions in Behemoth-QC. RI-JK and direct SCF use different storage.

| Molecule | Orbital basis | Basis functions | Packed four-centre array alone |
|---|---|---:|---:|
| Water (H₂O) | STO-3G | 7 | 3.17 KiB |
| Water (H₂O) | def2-SVP | 24 | 352.73 KiB |
| Water (H₂O) | cc-pVTZ | 58 | 11.17 MiB |
| Propionic acid (C₃H₆O₂) | cc-pVDZ | 100 | 97.30 MiB |
| Toluene (C₇H₈) | cc-pVDZ | 138 | 350.94 MiB |
| Tetralin (C₁₀H₁₂) | def2-SVP | 200 | 1.51 GiB |
| Toluene (C₇H₈) | aug-cc-pVDZ | 233 | 2.77 GiB |
| 1-Methylnaphthalene (C₁₁H₁₀) | def2-SVPD | 300 | 7.59 GiB |
| Toluene (C₇H₈) | cc-pVTZ | 322 | 10.07 GiB |
| Acetone (C₃H₆O) | cc-pVQZ | 400 | 23.96 GiB |
| Biphenyl (C₁₂H₁₀) | cc-pVTZ | 500 | 58.44 GiB |

**How to estimate the size before a run.** With aug-cc-pVDZ, carbon contributes 23 spherical basis functions and hydrogen contributes 9. Toluene therefore has $7\times 23 + 8\times 9 = 233$ functions. The counts per atom change with the basis. In detailed HF output, look for `Number of AO basis functions` or `AO functions`.

For $N$ basis functions there are $P=N(N+1)/2$ unique pairs. The packed double-precision array takes $8P(P+1)/2$ bytes.

These figures exclude matrices, numerical grids, derivative workspaces and other storage. The top-level `memory` setting is a planning target in MiB. Its default is 1024 MiB unless `BEHEMOTH_MAX_MEMORY_MB` supplies another value. For example, `memory = 4096` requests a 4 GiB budget. Leave headroom for the system and other allocations.

| Your goal | What to set |
|---|---|
| Fast conventional calculation when storage fits | Use ordinary `HF` or `RKS PBE0 NoRIJK`. Leave `direct_scf` at its default, `false`. |
| Lower storage while keeping conventional integrals | Set `direct_scf = true` in `@scf`. Omit explicit `RIJK` and `jk_basis`. |
| Avoid even the preliminary fitted workspace | Set `direct_scf = true` and `ri_aux = false` on separate lines. This can require more four-centre builds. |
| Speed up medium or large DFT calculations | Keep the default RI-JK approximation when supported. On small molecules, compare against `NoRIJK` because fitting has a setup cost. |
| Use fitted integrals for HF | Select `HF-RIJK`, `UHF-RIJK` or `ROHF-RIJK`. Leave direct SCF off. |

Eligible conventional calculations can switch automatically when stored integrals exceed the budget. In detailed output, check `Fock build` and `RI-JK in direct SCF`. If the run reports that the **RI-JK Fock workspace** exceeds the budget during direct SCF, try `plain`. A smaller integral allocation cannot guarantee enough memory for a subsequent response, derivative or correlation calculation.

### Comparing stored, direct and fitted integrals

**[Direct HF water input](../examples/hf/water_hf_direct_scf.inp)** · [HF example with an explanation of each setting](methods/hf.md#running-hf-with-less-memory)

The input below requests **conventional integral-direct PBE0**. Keep `method = RKS PBE0` and set `direct_scf = true` inside `@scf`. The comparison uses the same water geometry, def2-SVP and SCF thresholds throughout, with the default grid for DFT.

```text
# Build the conventional PBE0 Fock matrix without storing four-centre integrals.

nproc = 2
memory = 1024

method = RKS PBE0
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
  guess = sad
end
```

| `method` | `direct_scf` in `@scf` | Final treatment | Total energy (Eₕ) |
|---|---|---|---:|
| `HF` | `false` | Stored | −75.960975170739 |
| `HF` | `true` | Direct | −75.960975170739 |
| `HF` | `true` with `ri_aux = false` | Direct without fitted steps | −75.960975170739 |
| `RKS PBE0 NoRIJK` | `false` | Stored | −76.276270302463 |
| `RKS PBE0` | `true` | Direct | −76.276270302463 |
| `RKS PBE0` | `true` with `ri_aux = false` | Direct without fitted steps | −76.276270302463 |
| `RKS PBE0` | `false` | Default RI-JK | −76.276276101497 |

Both direct variants reproduced the respective stored result to the displayed precision. With the default `def2-universal-jkfit` auxiliary basis, fitted PBE0 differed from conventional PBE0 by −5.80 µEₕ in this example. The difference depends on the system and bases. A fitted step inside direct SCF only accelerates the search for the conventional solution.

Direct DFT supports pure functionals and global hybrids. For a range-separated hybrid, use supported RI-JK or stored integrals. See the [HF](methods/hf.md#integral-storage-and-direct-scf) and [DFT](methods/dft.md#ri-jk-integral-storage-and-direct-scf) guides for additional restrictions.

## Convergence presets

Set `convergence` inside `@scf`. A preset sets the thresholds and iteration budget together. Explicit values take precedence. For a sensitive energy difference or numerical derivative, try the following block.

```ini
@scf
  convergence = FussySCF
  max_iterations = 200
end
```

| Preset | `energy_threshold` (Eₕ) | `density_threshold` | `gradient_threshold` | `max_iterations` |
|---|---:|---:|---:|---:|
| `RecklessSCF` | 1e-5 | 1e-3 | 1e-4 | 50 |
| `SloppySCF` | 1e-6 | 1e-5 | 1e-6 | 75 |
| `ChillSCF` | 1e-8 | 1e-6 | 1e-7 | 100 |
| **`StandardSCF` (default)** | 1e-10 | 1e-8 | 1e-9 | 100 |
| `FussySCF` | 1e-11 | 1e-9 | 1e-10 | 150 |
| `TightAssSCF` | 1e-12 | 1e-10 | 1e-11 | 200 |
| `ParanoidSCF` | 1e-13 | 1e-11 | 1e-12 | 300 |

Use the loose presets for preliminary work. Near the numerical noise floor, further tightening may stall without changing the property. Check that the **observable of interest** is stable. For DFT, test a finer integration grid at the same electronic tolerance. For a post-SCF or excited-state job, check the reference first and then the separate solver tolerances.

## References

- **Comparison of starting guesses** · S. Lehtola, [Assessment of Initial Guesses for Self-Consistent Field Calculations. Superposition of Atomic Potentials: Simple yet Efficient](https://doi.org/10.1021/acs.jctc.8b01089), *J. Chem. Theory Comput.* **15**, 1593–1604 (2019).
- **Level shifting for closed shells** · V. R. Saunders and I. H. Hillier, [A “Level–Shifting” method for converging closed shell Hartree–Fock wave functions](https://doi.org/10.1002/qua.560070407), *Int. J. Quantum Chem.* **7**, 699–705 (1973).
- **Convergence for open shells** · M. F. Guest and V. R. Saunders, [On methods for converging open-shell Hartree-Fock wave-functions](https://doi.org/10.1080/00268977400102171), *Mol. Phys.* **28**, 819–828 (1974).
- **Direct inversion in the iterative subspace** · P. Pulay, [Convergence acceleration of iterative sequences. The case of SCF iteration](https://doi.org/10.1016/0009-2614(80)80396-4), *Chem. Phys. Lett.* **73**, 393–398 (1980).
- **Practical DIIS acceleration** · P. Pulay, [Improved SCF convergence acceleration](https://doi.org/10.1002/jcc.540030413), *J. Comput. Chem.* **3**, 556–560 (1982).
- **Direct Fock builds** · J. Almlöf, K. Fægri Jr. and K. Korsell, [Principles for a direct SCF approach to LICAO–MO ab initio calculations](https://doi.org/10.1002/jcc.540030314), *J. Comput. Chem.* **3**, 385–399 (1982).
- **Exchange fitting** · F. Weigend, [Hartree–Fock exchange fitting basis sets for H to Rn](https://doi.org/10.1002/jcc.20702), *J. Comput. Chem.* **29**, 167–175 (2008).

[HF controls](methods/hf.md#scf-convergence) · [DFT controls](methods/dft.md#scf-and-integration-controls) · [Input guide](input.md) · [All methods](../README.md#methods)
