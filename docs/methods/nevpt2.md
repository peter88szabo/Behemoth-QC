# NEVPT2 on a CASSCF reference

> **Example inputs** &nbsp; **[Strong contraction](../../examples/multireference/n2_casscf_nevpt2.inp)** ([XYZ](../../examples/multireference/n2_casscf.xyz)) · **[Partial contraction](../../examples/multireference/n2_casscf_pc_nevpt2.inp)** · **[Quasi-degenerate states](../../examples/multireference/formaldehyde_sa_casscf_qd_nevpt2.inp)**

**[RI fitting controls](../ri-fitting.md)** · Use `ri_aux = true` or `ri_aux = false` in `@nevpt2`.

**[Controls and defaults](#controls-in-nevpt2)**

N-electron valence state second-order perturbation theory (NEVPT2) adds dynamic correlation outside a [CASSCF](casscf.md) active space. The contraction determines how many perturber functions represent a given class of external excitations. A separate setting controls mixing between near-degenerate reference states.

| Choice in `@nevpt2` | Treatment |
|---|---|
| `variant = sc` | Strongly contracted, the default. Use a single contracted perturber per external label. |
| `variant = pc` | Partially contracted. Retain more active-index freedom within each class. |
| `qd = on` with `roots = N` | Build and diagonalize a Hermitian effective Hamiltonian for N states. Available with strong contraction only. |

## Correct one nitrogen state

```text
# Apply strongly contracted NEVPT2 to a six-electron six-orbital reference.

nproc = 2
memory = 4000

method = HF CASSCF[6e,6o] NEVPT2
basis = cc-pVDZ

charge = 0
multi = 1
xyz = [
  N 0 0 0
  N 0 0 1.098
]

@nevpt2
  frozen_core = auto
end
```

To compare contractions, add `variant = pc` to the same block, as in the [partially contracted input](../../examples/multireference/n2_casscf_pc_nevpt2.inp). With cc-pVDZ, `auto` [freezes both nitrogen 1s orbitals](../frozen-core.md) in NEVPT2. Keep the basis and correlated space fixed across variants.

## Treat interacting states together

```text
# Build a three-state effective Hamiltonian on state-averaged formaldehyde orbitals.

nproc = 2
memory = 3800

method = HF CASSCF[4e,3o] NEVPT2
basis = cc-pVDZ

charge = 0
multi = 1
xyz = [
  C 0.000000 0.000000 0.000000
  O 0.000000 0.000000 1.208000
  H 0.000000 0.943000 -0.587000
  H 0.000000 -0.943000 -0.587000
]

@casscf
  weights = [1.0, 1.0, 1.0]
  ci_basis = csf
end

@nevpt2
  roots = 3
  qd = on
  frozen_core = auto
end
```

The `weights` in `@casscf` select the states used for orbital optimization. The `roots` in `@nevpt2` select the lowest states to correct. A state average may include more roots than receive a correction. For quasi-degenerate treatment inspect the final mixing weights of the CASSCF roots before assigning the corrected states.

`orbital_energies = state_specific` is the default for the inactive and virtual orbital energies. The `state_averaged` option uses the common average density. This family provides electronic energies and excitation gaps at fixed geometries. Nuclear derivatives are unavailable.

## Controls in `@nevpt2`

| Key | Default | What it controls |
|---|---|---|
| `variant` | `sc` | Strong contraction. Choose `pc` to allow more independent perturbers in each external class. Changing this choice changes the approximation. |
| `roots` | `1` | Correct the lowest N roots of the same multiplicity. N must be positive and cannot exceed the number of CASSCF states. Each additional root adds a perturbation calculation. |
| `qd` | `off` | Set `on` to mix the selected states in a Hermitian effective Hamiltonian. Requires `variant = sc` and at least two roots. |
| `orbital_energies` | `state_specific` | Diagonalize the inactive and virtual Fock blocks separately for each root. `state_averaged` uses the common reference density for these orbital energies. |
| `frozen_core` | `auto` | With a valence basis freeze the chemical core for perturbation theory. Set this independently of CASSCF orbital rotations. [Counts and `unfreeze(Ne)`](../frozen-core.md#unfreeze-outer-core-electrons) |
| `densities` | `blocked` | Accumulate densities in determinant blocks. `full` uses full-length intermediates and needs substantially more memory. It targets the same densities. |
| `cholesky_threshold` | Reuse factors where possible, otherwise `1e-6` | Set a positive threshold to request a separate decomposition from four-centre integrals. A tighter value retains more factors. |
| `auxiliary_basis` | No explicit override | Name an RI correlation fitting basis. After RI-CASSCF the driver looks for a companion correlation fit automatically. |

For a comparison of contractions, use the same [CASSCF roots and orbitals](casscf.md), frozen core and integral factors. With exact CASSCF integrals, compare two Cholesky thresholds before interpreting small energy differences. A CASSCF average over several multiplicities cannot be used for this correction.

## References

- **Dyall zeroth-order Hamiltonian** · K. G. Dyall, [The choice of a zeroth-order Hamiltonian for second-order perturbation theory with a complete active space self-consistent-field reference function](https://doi.org/10.1063/1.469539), *J. Chem. Phys.* **102**, 4909–4918 (1995).
- **N-electron valence states** · C. Angeli, R. Cimiraglia, S. Evangelisti, T. Leininger and J. P. Malrieu, [Introduction of n-electron valence states for multireference perturbation theory](https://doi.org/10.1063/1.1361246), *J. Chem. Phys.* **114**, 10252–10264 (2001).
- **Strong contraction** · C. Angeli, R. Cimiraglia and J.-P. Malrieu, [N-electron valence state perturbation theory: a fast implementation of the strongly contracted variant](https://doi.org/10.1016/S0009-2614(01)01303-3), *Chem. Phys. Lett.* **350**, 297–305 (2001).
- **Strongly and partially contracted working equations** · C. Angeli, R. Cimiraglia and J.-P. Malrieu, [n-electron valence state perturbation theory: A spinless formulation and an efficient implementation of the strongly contracted and of the partially contracted variants](https://doi.org/10.1063/1.1515317), *J. Chem. Phys.* **117**, 9138–9153 (2002).
- **Quasi-degenerate NEVPT2** · C. Angeli, S. Borini, M. Cestari and R. Cimiraglia, [A quasidegenerate formulation of the second order n-electron valence state perturbation theory approach](https://doi.org/10.1063/1.1778711), *J. Chem. Phys.* **121**, 4043–4049 (2004).

---

[All methods](../../README.md#methods) · [Input guide](../input.md) · [Basis sets](../basis.md)
