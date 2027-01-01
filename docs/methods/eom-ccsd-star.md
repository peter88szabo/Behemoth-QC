# EOM-CCSD\* with a final-state triples correction

> **Example inputs** &nbsp; **[Corrected singlet](../../examples/excited_states/water_eom_ccsd_star.inp)** · **[Parent EOM-CCSD](../../examples/excited_states/water_eom_ccsd_gradient.inp)**

**[Controls and defaults](#controls-in-eom)**

EOM-CCSD\* adds the Stanton–Gauss perturbative triples correction to a selected [EOM-CCSD](eom-ccsd.md) final state. Excitation energies remain relative to the **CCSD ground state**. The asterisk identifies this correction. Use conventional integrals for this method. The RI option is available for the parent EOM-CCSD. The distinct Bartlett EOM-CCSD(T) method is unavailable.

| Target | Method and derivative coverage |
|---|---|
| Ground-state energy with triples | [CCSD(T)](ccsd-t.md), single points |
| Neutral excited-state energy without triples | [EOM-CCSD or RI-EOM-CCSD](eom-ccsd.md), analytical gradients and finite-difference Hessians |
| Neutral excited-state energy with the final-state correction | `HF EOM-CCSD*`, analytical gradients and numerical Hessians from gradients |

## Correct the first water singlet

```text
# Apply the final-state triples correction to the first parent EOM-CCSD root.

nproc = 2
memory = 2048

method = HF EOM-CCSD*
basis = sto-3g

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

The root numbering in `@eom` follows the **parent** spectrum even when the correction changes the energy ordering. Compare the parent state character and the size of the correction before assigning peaks. Use `spin = triplet` to select the triplet sector while keeping the reference closed shell.

## Controls in `@eom`

| Keyword | Default | Values and purpose |
|---|---|---|
| `roots` | `1`, or the requested `root` if supplied | Number of excited roots in one spin channel. Include nearby states to make assignments easier. |
| `root` | No target selected | Choose 1 through `roots` for a selected excited state. A derivative requires an explicit selection. Numbering follows the parent spectrum. |
| `spin` | `singlet` | `singlet` or `triplet` excitations on closed-shell RHF. Keep `multi = 1`. |
| `frozen_core` | `auto` | Freeze the chemical core with a valence basis in both cluster and excitation spaces. [Counts and `unfreeze(Ne)`](../frozen-core.md#unfreeze-outer-core-electrons) |
| `algorithm` | `auto` | Selects `legacy`. The triples correction requires these intermediates, so `compact` is unavailable. |
| `tolerance` | `1e-9` Eₕ | Maximum unprojected Davidson residual norm for a parent root. Choose a value between zero and one. Reduce it to test convergence of close roots. |
| `max_iterations` | `100` | Positive limit on solver iterations. Increase it only if the residual is approaching the target. |

`todo = Gradient` differentiates the corrected total energy. `Hessian` and `Freq` use finite differences of analytical gradients. Keep the parent root, frozen core and tolerances fixed at all displacements. [SCF controls](hf.md#scf-convergence) set the accuracy of the RHF reference.

## References

The [formaldehyde gradient check](../../src/correlation/eom_ccsd/tests.rs) uses the Cartesian coordinates from the [supporting information of Loos et al.](https://doi.org/10.1021/acs.jctc.8b01205.s001) and derivative values from Tables S1 and S2 of Zhao and Matthews.

- **Underlying EOM-CCSD states** · J. F. Stanton and R. J. Bartlett, [The equation of motion coupled-cluster method. A systematic biorthogonal approach to molecular excitation energies, transition probabilities, and excited state properties](https://doi.org/10.1063/1.464746), *J. Chem. Phys.* **98**, 7029–7039 (1993).
- **Stanton–Gauss final-state triples correction** · J. F. Stanton and J. Gauss, [Perturbative treatment of the similarity transformed Hamiltonian in equation-of-motion coupled-cluster approximations](https://doi.org/10.1063/1.469817), *J. Chem. Phys.* **103**, 1064–1076 (1995).
- **Energy expression and analytical gradient** · T. Zhao and D. A. Matthews, [Analytic Gradients for Equation-of-Motion Coupled Cluster with Single, Double, and Perturbative Triple Excitations](https://doi.org/10.1021/acs.jctc.4c00752), *J. Chem. Theory Comput.* **20**, 7948–7957 (2024).
- **CC3 geometry for the formaldehyde gradient test** · P.-F. Loos, M. Boggio-Pasqua, A. Scemama, M. Caffarel and D. Jacquemin, [Reference Energies for Double Excitations](https://doi.org/10.1021/acs.jctc.8b01205), *J. Chem. Theory Comput.* **15**, 1939–1956 (2019).

---

[All methods](../../README.md#methods) · [Input guide](../input.md) · [Basis sets](../basis.md)
