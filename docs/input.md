# Preparing a molecular calculation

Use the input file as the first positional argument. Start with `behemoth --check job.inp`. This checks the selected input path without starting an electronic calculation. The checks depend on the driver. Numerical convergence, stability and the identity of a root still need to be verified in the output.

```text
# Single-point PBE0 energy at the geometry in water.xyz.

nproc = 2
memory = 2048

method = RKS PBE0
basis = def2-SVP
todo = Energy

charge = 0
multi = 1
xyzfile = "water.xyz"
```

Save the following coordinates alongside the input as `water.xyz`.

```text
3
Water in angstroms
O   0.000000  0.000000  0.000000
H   0.000000  0.000000  0.950000
H   0.895670  0.000000 -0.316663
```

Use `behemoth --json water.json job.inp` to save machine-readable results. You can also specify a calculation using flags, for example `behemoth --xyz water.xyz --method rks --functional pbe0 --basis def2-SVP --gradient`. Choose one place for the calculation settings. The input file cannot be combined with method overrides on the command line.

## Molecule and resources

* `xyzfile` points to an XYZ file relative to the job file. Alternatively, place an XYZ block inside `xyz = [` and `]`. Angstroms are the default. Use `xyz[bohr]` for atomic units.
* `charge` is the signed molecular charge in elementary charge units. `multi` is the spin multiplicity, 2S+1. For example, a neutral OH radical has `charge = 0` and `multi = 2`.
* `basis` sets the orbital basis. Element and 1-based atom overrides are supported. See [mixed basis HF](../examples/hf/water_hf_mixed_basis_gradient.inp). Orbital and auxiliary basis names are distinct. See [additional orbital and fitting tables](basis.md) for uncontracted cc-pVTZ and correlation-consistent RI and JK fits. An ECP is applied for the elements for which the selected basis contains one.
* `nproc` sets the worker count. `memory` is the job's memory target in MiB. For example `memory = 4096` requests a 4 GiB budget. This is a target for numerical planning and allocation checks. Leave space for the executable, operating system and native libraries.
* `verbosity` accepts 0, 1 or 2. Jobs supported by the Rust `Calculation` interface can also write JSON. More specialized inputs use method-specific tables and files. See [methods](methods.md) for details.

## External electric field

For a uniform static field, set `todo = Energy` and put the vector on its own line after the geometry, **outside all blocks**.

```ini
electric_field = 0.0, 0.0, 0.001
```

This is a field along $+z$. Give $F_x,F_y,F_z$ in atomic units. Reverse the sign to point along $-z$, or omit the line for zero field. Use the plain text report for this calculation. See the [complete water input](../examples/workflows/water_hf_electric_field.inp) and [supported HF, RKS and coupled-cluster energies](electric-field.md), including a worked dipole and polarizability check.

## Methods and integral choices

The [method tables](../README.md#methods) link to worked inputs and controls for each family. For DFT, see the [functional catalogue by family](methods/dft.md#functional-catalogue).

| Request | Interpretation |
|---|---|
| `method = HF` | Restricted closed shell for a singlet and unrestricted HF for higher multiplicity |
| `method = RHF`, `UHF` or `ROHF` | Explicit HF spin treatment |
| `method = RKS PBE0` or `UKS B3LYP` | Explicit spin treatment and density functional |
| `method = RKS gga_x_pbe+gga_c_pbe` | LibXC exchange and correlation specified together |
| `method = RKS B2PLYP` | Ground-state double hybrid with a separate perturbative correction |
| `method = HF MP2` or `UHF RI-MP2` | HF followed by conventional or fitted perturbation theory |
| `method = HF CCSD(T)` or `HF RI-CCSD(T)` | Single-point coupled cluster with perturbative triples |
| `method = UHF CCSD(T)` or `ROHF CCSD(T)` | Open-shell triples. [Check the UHF reference for spin contamination](methods/uccsd-t.md#choosing-the-reference). |
| `method = HF dRPA` | Direct RPA plasmon energy on a closed-shell HF reference |
| `method = HF dRPA-ACFD` | Direct RPA energy by imaginary-frequency integration |
| `method = HF phRPAx` | Particle–hole RPA plasmon energy with static exchange |
| `method = HF phRPAx-ACFD` | Coupling-strength integral with [two contraction options](methods.md#choosing-the-rpa-energy) |
| `method = HF GalMig-phRPAx` | Galitskii–Migdal trace with the phRPAx spectrum. Use `GalMig-G0Wc` for direct RPA screening. |
| `method = HF CIS` or `HF TDHF` | Closed-shell excitations in the Tamm–Dancoff or coupled response |
| `method = RKS PBE0 TDDFT` or `UKS PBE TDDFT-TDA` | Vertical or selected-state calculations, including analytical Hessians where available |
| `method = RKS B2PLYP TDDFT` | Vertical excitation energies with a perturbative doubles correction |
| `method = HF CASSCF[2e,2o] ACn` | Active-space optimization with AC0, ACn and AC1n energies |
| `method = HF G0W0 BSE-full` | Coupled singlet or triplet response on one-shot GW |
| `method = RKS PBE0 NoRIJK qsGW cBSE-full` | Coupled correlation-augmented BSE, using `ri_aux = true` in `@gw` |
| `method = HF CC2`, `HF ADC(2)`, `HF EOM-CCSD` or `HF RI-EOM-CCSD` | Correlated excited states with method-specific controls |
| `method = RKS PBEh-3c` or `HF-3c` | Composite recipe with its own orbital basis and corrections |
| `method = GFN1-xTB` | Energies, analytical gradients and numerical frequencies with the built-in valence basis |

See [correlation and response methods](methods.md) for CASSCF and NEVPT2, dRPA, phRPAx, Galitskii–Migdal, GW, BSE, vertical double hybrids, ADC(2), CC2 and EOM-CCSD. Use `behemoth --help all` to list the input controls, and `--list func`, `--list basis` and `--list aux` to see the catalogues. A catalogue entry can have different spin, solvent and derivative capabilities.

`--list func` prints one keyword per line, including ASCII spellings of the ω double hybrids. `--list xc` groups the recipes by family. The native command also accepts `spw92-lda`, `spw92-legacy`, `svwn5-legacy` and `pbe-legacy` through `--functional`. Use `--method hf-3c` for the HF composite. For explicit orbital and fitting assignments see [basis selection](basis.md).

For GFN1-xTB, omit the orbital basis. Singlets default to the restricted model. Open shells use the restricted open-shell model unless `spinpol = uhf` selects spin-separated atomic charges. For example, an NH₂ radical requires `charge = 0` and `multi = 2`. Use `spinpol = total-charge-uhf` for the unrestricted variant with a single set of atomic charges. The xTB-only `spinpol` keyword also accepts `rhf` and `rohf`. The same spin model is used at displaced geometries.

**[RI fitting switches and complete examples](ri-fitting.md)**

**SCF fitting.** Use `ri_aux = true` or `ri_aux = false` in `@scf` for fitted or conventional Coulomb and exchange matrices. DFT uses RI-JK by default where supported. HF defaults to conventional integrals. Set `jk_basis = def2-universal-jkfit` in `@scf` to select that fitting basis explicitly. The auxiliary functions must cover every required element.

**SCF memory.** For conventional HF or DFT, packed four-centre integrals can exhaust RAM even for a medium-sized molecule with a large basis. For supported HF, pure DFT and global hybrids, omit explicit RI-JK and put the following setting in `@scf`. If a block already exists, add the setting to that block.

```text
@scf
  direct_scf = true
end
```

See the [direct HF input](../examples/hf/water_hf_direct_scf.inp), [PBE0 input](scf.md#comparing-stored-direct-and-fitted-integrals) and [memory estimates by molecule](scf.md#when-the-integrals-do-not-fit). Use `direct_scf = true` and `ri_aux = false` on separate lines to skip the fitted start as well. A subsequent property or correlation calculation can still require a stored integral representation.

**Correlation fitting.** Set `ri_aux` independently in `@mp2`, `@ccsd` or `@double_hybrid`. Double hybrids default to `true`. For an explicit correlation basis use `auxbasis` for MP2 and CCSD, or `ri_basis` in `@double_hybrid`. For a valence basis, keep the default `frozen_core = auto`. The [frozen-core guide](frozen-core.md) explains the basis rules. A bare integer counts **pairs kept frozen**. To correlate additional electrons, use [`unfreeze(Ne)` in the appropriate method block](frozen-core.md#unfreeze-outer-core-electrons).

**Direct-ring series.** Use `method = HF dRPA-ring-series` or `method = RKS PBE dRPA-ring-series`. In `@rpa`, `orders` sets the highest printed coefficient, while `map_order` controls a resummed energy estimate. See the [worked 500-order example](methods/drpa.md#ring-series-controls-in-rpa).

**Open shells.** For [UMP2 and RI-UMP2](methods/mp2.md#open-shell-mp2-with-an-ri-jk-reference), choose conventional UHF or UHF-RIJK independently of the MP2 fitting basis. Use conventional SCF integrals for unrestricted double hybrids. Their perturbative step can still use RI. For density damping, choose `NoRIJK`. See the [open-shell B3LYP gradient](../examples/dft/isoprene_oh_uks_b3lyp_gradient.inp) and [unrestricted fitted MP2 optimization](../examples/pt2/nh2_ri_ump2_opt_freq.inp).

## SCF and integration grid

**[SCF convergence for difficult calculations](scf.md)** covers initial guesses, the projected cation start, level shifts, spin checks and memory limits. **Put all SCF settings inside `@scf`**, including `direct_scf`, `jk_basis`, `guess`, `minus_1electron_guess` and `level_shift`. Keep `nproc`, `memory`, `method` and `basis` at the top level.

The `@scf` and `@grid` blocks end with `end`. A typical convergence block is

```text
@scf
  mixer = diis
  diis_subspace = 8
  energy_threshold = 1.0e-10
  density_threshold = 1.0e-8
  max_iterations = 150
end
```

The default `diis` setting uses adaptive DIIS. For basic inputs, `fixed_diis` selects the fixed policy. When combining a mixer with `guess`, `level_shift` or a named convergence preset, use `diis` or `broyden`. Check the electronic residuals and final state before comparing energies.

For DFT, grid levels 1 to 4 correspond to `coarse`, `economy`, `standard` and `fine`. AMG selects angular orders by shell. Custom radial and angular orders and other pruning settings can be supplied explicitly.

```text
@grid
  level = fine
  pruning = amg
end
```

Compare grid levels at fixed geometry when studying small energy differences. Check the actual grid size in the result. See the [custom BLYP grid](../examples/dft/water_rks_blyp_custom_grid.inp) and [unpruned response grid](../examples/response/cam_b3lyp_tddft.inp).

## Tasks

| `todo` value | Requested quantity |
|---|---|
| `Energy` | Single-point total energy |
| [`Counterpoise`](#counterpoise-correction) | Corrected and uncorrected interaction energies and the signed basis set superposition error |
| `Energy Dipole`, `Energy Orbitals` | Additional reference properties on supported SCF jobs |
| `Gradient` | Cartesian derivative of the total energy in Hartree per bohr |
| `Opt` | Minimize the energy, saving the accepted geometries |
| `TS` | Saddle-point optimization from a suitable starting geometry |
| `IRC` | Reaction path starting near a transition state |
| `Hessian` or `NumHessian` | Cartesian force constants, with `NumHessian` forcing gradient differences |
| `Freq` or `NumFreq` | Projected harmonic frequencies, with `NumFreq` forcing gradient differences |
| `Opt Freq` | Optimize and then evaluate frequencies at the converged geometry |
| `Adiabatic` | Report absorption, electronic adiabatic energy and emission in one calculation |
| `MECP` | Optimize a singlet–triplet crossing on supported BSE surfaces |
| `MD` | Propagate an ordinary molecular dynamics trajectory. See [examples](../examples/dynamics/) |

Analytical ground-state derivatives are used where the driver supports them. A numerical Hessian uses central differences of gradients. GFN1-xTB and the continuum job interface use this route. Check `hessian_kind` and any warnings. A numerical fallback for a missing formula does not hide a failed analytical solve. A frequency calculation projects rigid motions prior to diagonalization. Imaginary frequencies require physical interpretation, especially away from a stationary point. `NumFreq` evaluates force constants from gradients at displacements of ±0.005 bohr. Set `step` in `@freq` to override the displacement in bohr. The frequency and IR calculations reuse the quadrature at the reference geometry. Numerical IR intensities use dipole differences along the projected normal modes, with relaxed densities for second-order methods. Solvent frequency jobs currently omit IR intensities.

The default minimum optimizer uses internal-coordinate BFGS. Select `coordinates = cartesian` or `coordinates = pulay` in `@opt` to change the coordinates. The optimizer holds the angular integration plan fixed along a geometry search. In `Opt Freq`, the frequency calculation builds a fresh plan at the optimized geometry.

For a reaction path, begin near a first-order saddle. Check the imaginary mode before following the path and verify both endpoints. In an `IRC` job, choose the coordinates as for optimization. Set the step count with `@irc` or the equivalent `irc_steps` in `@opt`, using only one of the two settings. The default is 50. Accepted path points include the initial displacement away from the saddle.

```text
@opt
  coordinates = cartesian
end
@irc
  steps = 4
end
```

Optimization outputs are `optimized_geometry.xyz` and `optimization_trajectory.xyz`. The compatibility filename `optimized_geoemtry.xyz` contains the same final geometry. The IRC output is `irc_trajectory.xyz`. Existing output paths are protected. Run each job in its own directory.

### Thermochemistry

The default frequency calculation uses 298.15 K and 101325 Pa. It infers the rotational symmetry number from the final geometry and atomic masses. Changing the symmetry number from 1 to σ increases the Gibbs free energy by RT ln σ. The printed and JSON results give the actual symmetry number and the entropy crossover frequency.

Low-frequency modes use the Grimme quasi-rigid-rotor harmonic-oscillator entropy interpolation with a 100 cm⁻¹ crossover. This affects the entropy and Gibbs correction. Harmonic frequencies and zero-point energies are unchanged. To force a specific symmetry number and use the pure harmonic vibrational entropy, add this block to a frequency job.

~~~text
@freq
  symmetry_number = 1
  qrrho_cutoff = 0
end
~~~

Omit the symmetry setting for automatic detection. Inspect the inferred value carefully for near-symmetric structures and isotopic substitutions.

## Electronic excitations

The following fragment requests the lowest three singlet excitations on a PBE0 reference. Supply resources, charge, multiplicity and geometry as in the first example.

```text
method = RKS PBE0 TDDFT
basis = def2-SVP
todo = Energy

@tddft
  roots = 3
  spin = singlet
  ri_aux = true
end
```

Use `TDDFT-TDA` for the Tamm–Dancoff approximation. For a closed shell, `spin = triplet` selects the triplet channel. UKS uses the unrestricted response without assigning a pure spin multiplicity to the excitation. `CIS` and `TDHF` require a closed-shell HF reference.

Range-separated TDDFT and TDA automatically use exact integrals for the SCF and response. `NoRIJK` and `ri_aux = false` select this explicitly. Requesting a fit for a range-separated response raises an input error. Global hybrids support the fitted response. Ground-state calculations keep their usual SCF fitting policy.

When `root` is absent, a vertical job returns the ground-state total and the list of excitations. Selecting a root changes the reported total to the reference energy plus that state's excitation energy. In JSON, `reference_energy_hartree` retains the ground-state energy. Excitation energies are available separately in hartree and eV.

For a supported excited-state gradient or optimization, select a 1-based state with `root`. The requested root must be between 1 and `roots`. See the [TDA gradient](../examples/response/water_tda_pbe0_gradient.inp) and [excited-state optimization](../examples/response/formaldehyde_pbe0_s1_opt.inp). Inspect the character of the states if roots approach one another. A root index alone does not establish that the same electronic state has been followed through a crossing.

PBEh-3c uses its own exchange parameters, kernel and basis for vertical spectra. It does not provide the response derivative required for a state gradient. For the plain `VV10` GGA entry, the implementation evaluates only the semilocal LibXC part. A warning in the text output and the returned result identifies the omitted nonlocal contribution. The dedicated nonlocal hybrid ground-state methods have separate drivers. Requests for their unsupported nonlocal response kernel fail explicitly.

A state gradient needs third derivatives of the exchange-correlation energy. An analytical state Hessian generally requires fourth derivatives. The distribution builds LibXC through order four and checks capabilities per functional. The r²SCAN family also has projected response derivatives. The gradient tests cover r²SCAN, r²SCAN-3c, r²SCAN0, r²SCANh, r²SCAN50 and ωr²SCAN. When a gradient is available but the analytical state Hessian is unavailable, the job reports a numerical fallback. Use `NumFreq` or `NumHessian` to request gradient differences explicitly.

## Optical spectra and Raman

The [spectroscopy guide](spectroscopy.md) covers electronic relaxation, harmonic corrections, spectra and output units. [Example inputs](../examples/spectroscopy/) use LiH, water, HNO and formaldehyde. Run each job in its own directory.

* `todo = Adiabatic` reports absorption, the electronic relaxation energy, the adiabatic gap and emission. Set `vibrations = zpe` in `@adiabatic` to compute the harmonic 0–0 transition.
* `todo = Vibronic` includes both bands, with optional linear transition moments and thermal profiles.
* `todo = ResonanceRaman` also requires incident photon energies and a positive half-width in `@vibronic`.
* `todo = Raman` computes static activities on one ground surface. Use restricted HF or Kohn–Sham DFT without an excited-state keyword.

For gas-phase TDDFT or TDA use `spin = singlet` or `spin = triplet` in `@tddft` and keep `multi = 1`. Triplets support spin-free Franck–Condon probabilities with `solver = sticks`. Electric transition intensities vanish. Analytical excited-state force constants are the default where supported. The default `follow = overlap` matches transition densities within the requested root window. The optional `excited_guess` filename is resolved relative to the input. [Electronic adiabatic jobs](../examples/workflows/) also cover correlated methods with gradients.

## Counterpoise correction

For a fixed complex, select `todo = Counterpoise`. Define the fragment membership after the coordinates. In the water dimer, atoms 1–3 belong to the first water and 4–6 to the second.

```text
@counterpoise
  fragments = [1-3] [4-6]
end
```

Behemoth creates the ghost centres automatically. Read `dE CP` in the final table for the corrected interaction energy. See the [counterpoise guide](counterpoise.md) for fragment charges, multiplicities and the BSSE sign convention, or open the [MP2 input](../examples/pt2/water_dimer_counterpoise_mp2.inp) and [Python example](../python_examples/water_dimer_counterpoise_mp2.py).

## Solvent and corrections

`solvent = water` selects equilibrium C-PCM. `solvent = cosmo/water` selects COSMO. A numeric relative permittivity can replace a solvent name. The structured interface supports ground-state continuum jobs. Selected solvated TDDFT jobs use the specialized input driver. Check `behemoth --help cpcm` for its restrictions.

Dispersion and geometrical counterpoise corrections are model dependent. Composite recipes already specify their corrections. See the [dispersion examples](../examples/dft/dispersion/) and [composite examples](../examples/dft/composites/).
