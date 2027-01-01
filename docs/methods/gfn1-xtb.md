# GFN1-xTB

> **Example inputs** &nbsp; **[Water gradient](../../examples/xtb/water_gfn1.inp)** ([XYZ](../../examples/xtb/water.xyz)) · **[Water sTDA](../../examples/extended/water_gfn1_stda.inp)**

**[Controls and defaults](#charge-convergence)** · [Spin treatment](#choose-a-spin-treatment) · [Python interface](#python-interface)

GFN1-xTB is a self-consistent tight-binding model with built-in element parameters and valence orbitals. Use it for molecular energies, rapid structure relaxation, harmonic analysis and ground-state molecular dynamics. Omit the Gaussian `basis` setting.

## Choose a spin treatment

| `spinpol` | Meaning |
|---|---|
| `rhf` | Restricted closed-shell model, the default for singlets |
| `rohf` | Restricted open-shell model, the default for open shells |
| `uhf` | Unrestricted model with spin-separated atomic charges |
| `total-charge-uhf` | Unrestricted model with a common set of total atomic charges |

The multiplicity is set independently with `multi`. For a neutral doublet use `charge = 0` and `multi = 2`. The `spinpol` keyword belongs to the xTB model.

## Ground-state gradient

```text
# Compute the GFN1-xTB energy and analytical nuclear gradient of water.

nproc = 2
memory = 2048

method = GFN1-xTB
todo = Gradient

charge = 0
multi = 1
xyz = [
  O  0.000000  0.000000  0.000000
  H  0.000000  0.000000  0.950000
  H  0.895670  0.000000 -0.316663
]
```

Use `todo = Opt` for a minimum search or `todo = Opt Freq` to follow the optimization with harmonic analysis. Hessians use numerical differences of analytical gradients with the same spin model at each geometry.

## Simplified excitations with built-in orbitals

```text
# Select the built-in GFN1 orbitals for a three-root sTDA calculation.

nproc = 2
memory = 2048

method = xTB sTDA

charge = 0
multi = 1
xyz = [
  O 0.000000 0.000000 0.000000
  H 0.000000 0.000000 0.950000
  H 0.895670 0.000000 -0.316663
]

@stda
  orbitals = gfn1
  roots = 3
end
```

Here `orbitals = gfn1` in `@stda` selects the internal orbital generator. The distinct external xTB4sTDA generator has its own parameters and executable. See [simplified spectra](simplified-response.md) for the alternatives. To compare a different semiempirical Hamiltonian see [TASI](tasi.md).

## Python interface

The [general Python interface](../python.md) supports ordinary GFN1-xTB inputs. You can also use five direct GFN1-xTB functions with multiline XYZ coordinates in ångström.

| Function | Result |
|---|---|
| `xtb_energy` | Internal energy in hartree |
| `xtb_gradient` | Variational energy in hartree and atomic gradients in hartree per bohr |
| `xtb_optimize` | Energy, convergence flag, cycle count and final labelled coordinates in ångström |
| `xtb_finite_field_dipole` | Cartesian components and magnitudes in atomic units and debye |
| `xtb_finite_field_polarizability` | Isotropic value, Cartesian tensor, principal values and an optional atom-based estimate |

With fractional occupations, `xtb_gradient` returns the electronic free energy $F = U - TS$ together with its derivative. `xtb_energy` returns the internal energy $U$. To check a gradient by finite differences, use the first value returned by `xtb_gradient` at both displaced geometries. When the entropy contribution vanishes the energies coincide.

Set `charge`, `multiplicity` and optionally `spinpol` for a system other than a neutral singlet. The default field step for the last two calls is `delta_field = 0.002` atomic units. Check the optimization convergence flag before using the final coordinates.

## Charge convergence

For a molecular energy or gradient, set `spinpol` beside the method and put the following three controls in `@scf`. At each cycle the solver checks the absolute energy change and the RMS change of shell charges. Both must pass.

| Key | Default | What it controls |
|---|---|---|
| `max_iterations` | `500` | Maximum charge iterations for the standard GFN1-xTB energy or gradient. Increase it when both residuals are still decreasing. |
| `energy_threshold` | `1e-9` hartree | Energy-change threshold. Alias `ethresh`. |
| `density_threshold` | `2e-5` | Charge residual tolerance. Alias `qconv`. Reduce it to test the stability of small gradients. |

For the extended xTB controls use `method = xTB` with the desired `spinpol` and the following `@scf` keys. This spelling works with `diis_max`, `level_shift`, `emergency_damping` and `electronic_temperature`. For example, `mixer = diis` and `diis_max = 8` select DIIS with an eight-vector history. Use the same spin treatment and temperature at each geometry.

| Key | Default | What it controls |
|---|---|---|
| `mixer` | `broyden` | Mix successive charge estimates by Broyden updates. `diis` selects direct inversion in the iterative subspace. |
| `diis_max` | `6` | Number of vectors retained for DIIS. Reduce it if extrapolations become erratic. |
| `damping` | `0.3` | Charge mixing factor for damped updates outside the Broyden path. Smaller steps can reduce oscillations. |
| `emergency_damping` | `0.15` | Fallback charge damping when the driver retries convergence. |
| `level_shift` | `0` hartree | Shift the virtual levels to discourage changes of occupation while converging the charges. Check sensitivity to the shift. |
| `electronic_temperature` | `300` K | Temperature for electronic occupations. `0` disables thermal smearing. This is separate from the nuclear temperature of a trajectory. |

The command-line option `--gfn1-json-params FILE` overrides the [bundled GFN1 parameters](../../parameters/xtb/gfn1_behemoth_parameters.json). Keep the same parameter file for every structure in an energy comparison.

## References

- **GFN1-xTB Hamiltonian and parametrization** · S. Grimme, C. Bannwarth and P. Shushkov, [*J. Chem. Theory Comput.* **13**, 1989–2009 (2017)](https://doi.org/10.1021/acs.jctc.7b00118).

---

[All methods](../../README.md#methods) · [Input guide](../input.md) · [Basis sets](../basis.md)
