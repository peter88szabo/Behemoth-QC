# Complete active space self-consistent field

> **Example inputs** &nbsp; **[Two singlets](../../examples/multireference/water_sa_casscf.inp)** ([XYZ](../../examples/multireference/water_casscf.xyz)) · **[Automatic selection](../../examples/multireference/water_casscf_auto.inp)** · **[Multiple spin sectors](../../examples/multireference/water_sa_singlet_triplet_casscf.inp)** · **[Stability restart](../../examples/multireference/water_casscf_stability_restart.inp)**

**[RI fitting controls](../ri-fitting.md)** · Use `ri_aux = true` or `ri_aux = false` in `@casscf`.

**[Controls and defaults](#starting-orbitals-and-active-space-in-casscf)** · [State averaging](#state-averaging-and-ci-convergence-in-casscf) · [Optimization and stability](#orbital-optimization-and-stability-in-casscf) · [Integral accuracy](#integral-accuracy-in-casscf)

CASSCF optimizes both the configuration coefficients and the molecular orbitals. The optimized active space can describe several important configurations. Choose active orbitals that contain the bonds, lone pairs or other orbitals involved in the states being compared.

| Calculation | How it differs |
|---|---|
| State-specific | Optimize the orbitals for one state. |
| State-averaged | Optimize common orbitals for a weighted sum of several state energies. |
| Automatic active space | Use pair occupations and partner orbitals to propose a space within the requested limits. Verify the selected orbitals in the output. |

Use RHF for a closed shell or ROHF for a high-spin open shell. The orbital optimization is internal to the electronic problem. This driver does not provide analytical nuclear gradients or Hessians.

## Two singlets with common orbitals

```text
# Average two singlet roots of four active electrons in four orbitals.

nproc = 2
memory = 4000

method = HF CASSCF[4e,4o]
basis = sto-3g

charge = 0
multi = 1
xyz = [
  O 0.000000 0.000000 0.000000
  H 0.000000 0.757000 0.587000
  H 0.000000 -0.757000 0.587000
]

@casscf
  weights = 0.5,0.5
  ci_basis = determinants
  spin_shift = 0.2
end
```

`weights` in `@casscf` gives the relative importance of each state. The example selects determinants so that `spin_shift` penalizes the triplet in the zero-spin-projection sector. The default spin-adapted solver selects singlets directly and ignores the penalty. Both choices give an average of −74.7546449251 hartree for this input after the stability restart. Check the reported spin of each root. The excitation energy is the **difference of the individual root energies**. The weighted average is the functional minimized in the orbital step.

For this water example, the first stationary solution is an orbital saddle. The default stability restart lowers the average by roughly 13.2 mEₕ. Inspect the final stability result before using those orbitals for a correlation correction.

## Automatic active space

```text
# Allow automatic selection of up to eight electrons and six orbitals.

nproc = 2
memory = 3800

method = HF CASSCF[auto,8e,6o]
basis = sto-3g

charge = 0
multi = 1
xyz = [
  O 0.000000 0.000000 0.000000
  H 0.000000 0.757000 0.587000
  H 0.000000 -0.757000 0.587000
]

@casscf
  auto_threshold = 0.01
  auto_partners = 0.9
end
```

`auto_threshold` controls which pair occupations indicate appreciable static correlation. `auto_partners` controls inclusion of partner orbitals. Check the actual active space, especially when comparing geometries where orbitals may move across a cutoff.

Use [CASCI](casci.md) when the orbitals must stay fixed. For dynamic correlation on a CASSCF reference compare [NEVPT2](nevpt2.md) and [multireference adiabatic connection](multireference-ac.md).

## Starting orbitals and active space in `@casscf`

| Key | Default | What it controls |
|---|---|---|
| `electrons`, `orbitals` | From `CASSCF[Ne,Mo]` | Set both counts to choose a frontier active space when the method line omits them. |
| `active_orbitals` | Derived from counts or a matching restart | Select one-based MOs, for example `4-5,7,9`. Counts, if also given, must match. The alternative spelling `active_space` accepts the orbital list. |
| `initguess` | `rhf` | Start with RHF orbitals or ROHF for an open shell. `MP2-natorb`, `UHF-natorb` and `UMP2-natorb` provide natural orbitals for compatible references. Use `read_from_file` to restart. |
| `initguess_file` | `<input>.mp2nat.orbitals` when reading | Select a compatible orbital file. A saved `<input>.casscf.orbitals` can supply its active space if the requested size matches. |
| `frozen_core` | `none` | All occupied orbitals can rotate by default. Choose `auto` or a fixed count to freeze low orbitals. This setting is independent of post-CASSCF correlation. [Counts and `unfreeze(Ne)`](../frozen-core.md#unfreeze-outer-core-electrons) |

With `CASSCF[auto]` the initial orbitals come from orbital-optimized pCCD. The default limits are 12 electrons and 12 orbitals. `CASSCF[auto,8e,6o]` lowers those limits. Do not combine automatic selection with a manual orbital list or a separate starting guess.

| Automatic selection key | Default | What it controls |
|---|---|---|
| `auto_threshold` | `0.02` | Seed the space with orbitals whose occupations lie between the threshold and 2 minus the threshold. Lowering it admits more nearly empty or nearly filled orbitals. |
| `auto_partners` | `0.9` | Fraction of the partner weight to cover per seed. Raising it usually admits more partner orbitals. |
| `auto_partner_weight` | `flow` | Rank partners by pair occupation flow or choose `mutual_information` for an entropy-based ranking. |
| `auto_include` | Empty | One-based orbital numbers to include explicitly in automatic selection, for example an orbital important for an excited state. |

## State averaging and CI convergence in `@casscf`

| Key | Default | What it controls |
|---|---|---|
| `weights` | `[1.0]` | Relative weights of the lowest roots for one spin. The list length selects the number of roots. Weights are normalized. |
| `multiplicities` | Single spin from `multi` | Specify several spin blocks, for example `1,3` for singlets and triplets. Use `roots` and `block_weights` for this form of averaging. |
| `roots` | One per specified multiplicity | Give one positive count per block, for example `2,1` for two singlets and one triplet with `multiplicities = 1,3`. |
| `block_weights` | Equal total weight per block | Set one nonnegative weight per multiplicity. Each block shares its weight equally among its roots. |
| `ci_basis` | `csf` | Use spin-adapted configuration state functions. `determinants` works at fixed spin projection and allows a spin penalty. |
| `spin_shift` | `0.2` hartree with determinants | Penalize unwanted total spins. `off` disables the shift. The CSF solver ignores this option. |
| `ci_pspace` | `400` | Approximate size of the low-configuration space used to initialize Davidson. Increasing it can help find roots of different symmetry. `0` uses unit-vector guesses. |
| `ci_preconditioner` | `pspace` | Use the small Hamiltonian block for the CSF Davidson correction. `diagonal` uses diagonal entries only. |
| `root_check` | `on` | Check for missed lower roots after a fresh CI solve and again at convergence. Disabling it can leave an unintended solution. |
| `root_tracking` | `off` | Set `on` to follow states by CI overlap when energy ordering changes. Check the character of each final root. |

## Orbital optimization and stability in `@casscf`

| Key | Default | What it controls |
|---|---|---|
| `orbital_solver` | `super_ci_qn` | Super-CI with quasi-Newton acceleration. `super_ci` omits acceleration. `trust_newton`, `augmented_hessian` and `steihaug_cg` use curvature information. `lbfgs` and `bfgs` are quasi-Newton alternatives. |
| `max_iterations` | `100` | Maximum orbital iterations. Raise only if the energy and gradient are still improving. |
| `gradient_threshold` | `1e-5` | Limit on the largest orbital-gradient component. Decrease to converge orbital rotations more tightly. |
| `energy_threshold` | `1e-9` hartree | Limit on the change of the state-specific or weighted energy. Check the orbital gradient even if the energy barely changes. |
| `trust_radius` | `0.5` | Initial step bound for trust-region updates. A smaller radius limits large orbital rotations. |
| `hessian_product` | `forward` | For Hessian-based steps, use a forward difference of orbital gradients. `central` uses two displaced gradients. `relaxed` uses the CI response for supported single-state steps and otherwise falls back to forward differences. |
| `stability` | `restart` | Check for negative orbital curvature and restart downhill from a saddle. `report` checks only. `off` skips the test. |
| `stability_algorithm` | `relative` | Confirm the lowest orbital curvature with a relative residual. `plain` uses a stricter Davidson check. `screened` starts with fixed-CI curvature before the relaxed check. |
| `stability_products` | `finite_difference` | How the stability test applies the CI-relaxed orbital Hessian. `analytic` requests analytical products when supported. |
| `verbosity` | `1` | Amount of iteration detail in the calculation log. |

The Hessian settings in this block concern orbital rotations at a fixed nuclear geometry. For a difficult case, first check the active orbitals, spin and root ordering. Compare a second initial guess and inspect the stability result before using the wavefunction for NEVPT2 or AC.

## Integral accuracy in `@casscf`

| Key | Default | What it controls |
|---|---|---|
| `ri_aux` | `false` | Set `true` to use a fitting basis. For a Cholesky decomposition, give `integrals = cholesky` in place of this switch. |
| `cholesky_threshold` | `1e-8` | Positive tolerance for the decomposition. A smaller value keeps more vectors and approaches the exact-integral result. |
| `auxiliary_basis` | `def2-universal-jkfit` | Fitting basis for `ri_aux = true`. A subsequent perturbation calculation can use its own correlation fit. |

## References

For `CASSCF[auto]`, also cite the [orbital-optimized pCCD reference](pccd.md#references). The `mutual_information` option ranks orbital partners using the two-orbital correlations described by [Boguslawski, Tecmer and Legeza](https://doi.org/10.1103/PhysRevB.94.155126).

- **Complete active space and orbital optimization** · B. O. Roos, P. R. Taylor and P. E. M. Siegbahn, [A complete active space SCF method (CASSCF) using a density matrix formulated super-CI approach](https://doi.org/10.1016/0301-0104(80)80045-0), *Chem. Phys.* **48**, 157–173 (1980).
- **Newton–Raphson formulation** · P. E. M. Siegbahn, J. Almlöf, A. Heiberg and B. O. Roos, [The complete active space SCF (CASSCF) method in a Newton–Raphson formulation with application to the HNO molecule](https://doi.org/10.1063/1.441359), *J. Chem. Phys.* **74**, 2384–2396 (1981).
- **Simultaneous optimization of multiple states** · H.-J. Werner and W. Meyer, [A quadratically convergent MCSCF method for the simultaneous optimization of several states](https://doi.org/10.1063/1.440892), *J. Chem. Phys.* **74**, 5794–5801 (1981).

---

[All methods](../../README.md#methods) · [Input guide](../input.md) · [Basis sets](../basis.md)
