# EOM-CCSD for neutral excitations

> **Example inputs** &nbsp; **[Excited-state gradient](../../examples/excited_states/water_eom_ccsd_gradient.inp)** · **[RI triplet gradient with direct SCF](../../examples/excited_states/water_ri_eom_ccsd_gradient.inp)** · **[Optimization and frequencies](../../examples/excited_states/lih_ri_eom_ccsd_opt_freq.inp)** · **[Triples correction](../../examples/excited_states/water_eom_ccsd_star.inp)**

**[RI fitting controls](../ri-fitting.md)** · Use `ri_aux = true` or `ri_aux = false` in `@eom`.

**[Controls and defaults](#controls-in-eom)** · [Validation](../../validation/response/eom_ccsd/README.md) · [Wall time and peak memory](../../validation/response/eom_ccsd/README.md#cost-of-a-selected-singlet)

Equation-of-motion CCSD for electronic excitation (EOM-EE-CCSD) first solves the closed-shell [CCSD](ccsd-t.md) equations. It then finds neutral excitation energies in the space of single and double substitutions. A selected excited-state total is the CCSD ground-state energy plus its excitation energy.

## Which surface does the derivative follow?

| Input | Target |
|---|---|
| `roots = N` | A spectrum of N roots in the chosen spin channel |
| `root = 1` through `N` | Selected excited-state total energy surface |
| `spin = triplet` | Triplet roots of the same closed-shell reference. Keep `multi = 1`. |

Set `root` explicitly for an excited-state total or derivative. Both methods support analytical gradients, geometry optimization and finite-difference Hessians. The [EOM-CCSD* method](eom-ccsd-star.md) adds a final-state triples correction.

## Choosing the integral treatment

| Method line | HF reference | Correlation step |
|---|---|---|
| `method = HF EOM-CCSD` | Stored four-centre integrals | Conventional CCSD and EOM-CCSD |
| `method = HF RI-EOM-CCSD` | Exact HF, stored or integral-direct | Fit the Coulomb integrals in both CCSD and EOM-CCSD |

RI changes the integrals and can shift the excitation energies. It retains all single and double substitutions in the active orbital space. One auxiliary basis serves the ground-state amplitudes, the excitation problem and the analytical gradient. The gradient accounts for the motion of the fitting functions and the Coulomb metric.

Set `auxbasis` alongside `basis`. The default `auto` selects the matching correlation fit, for example `cc-pvdz-rifit` for `cc-pvdz`. Give the fit explicitly if the orbital basis has no automatic match. Use a correlation fitting basis here. RI-JK fits the SCF step and is a different approximation. These methods require exact RHF.

For a large job, set `direct_scf = true` and `ri_aux = false` on separate lines inside `@scf` with RI-EOM-CCSD. This builds the exact HF matrix as needed and avoids the stored four-centre AO array. The correlation step forms small blocks of the four-virtual interaction as needed. Doubles amplitudes, trial vectors and response intermediates still require memory. See the [direct SCF input](../../examples/excited_states/water_ri_eom_ccsd_gradient.inp).

Choose RI when memory limits the calculation. In the [formaldehyde S₁ benchmark](../../validation/response/eom_ccsd/README.md#analytical-gradients), RI with direct HF reduced the cc-pVTZ gradient peak from 1,568 to 934 MiB. Wall time increased from 48 to 138 s. With cc-pVDZ the same two calculations each needed about 106 MiB. The benefit depends on the basis size and the numbers of active occupied and virtual orbitals.

## First excited singlet

```text
# Select the first singlet and calculate its total energy gradient.

nproc = 2
memory = 2048

method = HF EOM-CCSD
basis = sto-3g
todo = Gradient

charge = 0
multi = 1
xyz = [
  O 0.000000 0.000000 0.000000
  H 0.000000 0.000000 0.950000
  H 0.895670 0.000000 -0.316663
]

@eom
  roots = 2
  root = 1
  spin = singlet
end
```

## Controls in `@eom`

| Keyword | Default | Values and purpose |
|---|---|---|
| `roots` | `1`, or the requested `root` if supplied | Number of excited roots in one spin channel. Include nearby states to make assignments easier. |
| `root` | No target selected | Choose 1 through `roots` for a selected excited state. A derivative requires an explicit selection. |
| `spin` | `singlet` | `singlet` or `triplet` excitations on closed-shell RHF. Keep `multi = 1`. |
| `frozen_core` | `auto` | Freeze the chemical core with a valence basis in both cluster and excitation spaces. [Counts and `unfreeze(Ne)`](../frozen-core.md#unfreeze-outer-core-electrons) |
| `algorithm` | `auto` | Selects `compact` to reduce memory. `legacy` keeps the full set of intermediates for conventional EOM-CCSD. RI accepts `auto` or `compact`. |
| `tolerance` | `1e-9` Eₕ | Maximum unprojected Davidson residual norm for a parent root. Choose a value between zero and one. Reduce it to test convergence of close roots. |
| `max_iterations` | `100` | Positive limit on solver iterations. Increase it only if the residual is approaching the target. |

Geometry jobs follow the initial state by overlap of its right singles amplitudes in the AO basis. Check the character of neighboring states. Derivatives require an isolated real state with accessible singles character. [SCF controls](hf.md#scf-convergence) set the accuracy of the RHF reference.

## Hessians, frequencies and IR

`todo = Hessian` and `todo = Freq` automatically use central differences of analytical gradients. `NumHessian` and `NumFreq` select the same route. For each of the 3N Cartesian coordinates, the default calculation uses two displacements of ±0.005 bohr. IR intensities use differences of the relaxed state dipole along normal modes. Check that the selected state remains isolated at the displaced geometries.

For a Rust calculation, `behemoth::correlation::eom_ccsd::closed_shell_eom_ccsd_fd_hessian(&molecule, &rhf_options, &eom_options, 0.005)` returns a symmetric 3N × 3N matrix in Eₕ/bohr². The final argument is the displacement in bohr. Set `eom_options.state = Some(0)` for the first excited root in its spin channel. Rust counts from zero, while `root = 1` selects the same state in a text input. A correlation fitting basis in `eom_options.auxiliary_basis` selects RI.

This complete [LiH input](../../examples/excited_states/lih_ri_eom_ccsd_opt_freq.inp) first optimizes S₁. The frequency is evaluated at the final geometry. The small basis keeps the example quick.

```text
# Optimize the first excited singlet and check its vibration.
# This small test gives a Li-H distance of 1.860 A and a mode near 912 cm^-1.

nproc = 1
memory = 2048

method = HF RI-EOM-CCSD
basis = sto-3g
auxbasis = def2-svp-rifit
todo = Opt Freq

charge = 0
multi = 1
xyz = [
  Li 0 0 0
  H 0 0 1.6
]

@scf
  direct_scf = true
  ri_aux = false
end

@eom
  root = 1
  roots = 2
  spin = singlet
end
```

To repeat only the frequency step, use `todo = Freq` and replace the `xyz` block with `xyzfile = optimized_geometry.xyz`. Keep the basis, fit and state controls unchanged. Both runs give 912.03 cm⁻¹ for this example.

## References

- **Coupled-cluster linear response** · H. Koch and P. Jørgensen, [Coupled cluster response functions](https://doi.org/10.1063/1.458814), *J. Chem. Phys.* **93**, 3333–3344 (1990).
- **Equation-of-motion singles and doubles** · J. F. Stanton and R. J. Bartlett, [The equation of motion coupled-cluster method. A systematic biorthogonal approach to molecular excitation energies, transition probabilities, and excited state properties](https://doi.org/10.1063/1.464746), *J. Chem. Phys.* **98**, 7029–7039 (1993).
- **Analytical energy gradients** · J. F. Stanton and J. Gauss, [Analytic energy gradients for the equation-of-motion coupled-cluster method: Implementation and application to the HCN/HNC system](https://doi.org/10.1063/1.466253), *J. Chem. Phys.* **100**, 4695–4698 (1994).
- **Gradients with a reduced orbital space** · K. K. Baeck, [The analytic gradient for the equation-of-motion coupled-cluster energy with a reduced molecular orbital space: An application for the first excited state of formaldehyde](https://doi.org/10.1063/1.480555), *J. Chem. Phys.* **112**, 1–4 (2000).

- **Density fitting in the CCSD reference and gradient** · U. Bozkaya and C. D. Sherrill, [Analytic energy gradients for the coupled-cluster singles and doubles method with the density-fitting approximation](https://doi.org/10.1063/1.4948318), *J. Chem. Phys.* **144**, 174103 (2016).

---

[All methods](../../README.md#methods) · [Input guide](../input.md) · [Basis sets](../basis.md)
