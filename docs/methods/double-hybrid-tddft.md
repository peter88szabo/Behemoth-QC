# Double-hybrid TDDFT and TDA

> **Example inputs** &nbsp; **[LiH singlet](../../examples/excited_states/lih_td_b2plyp.inp)** · **[LiH triplet](../../examples/excited_states/lih_tda_b2plyp_triplet.inp)**

**[RI fitting switches and examples](../ri-fitting.md)** · Set `ri_aux = true` or `ri_aux = false` in the block for the step you want to change.

**[Controls and defaults](#controls-and-interpretation)** · [Spin weights](double-hybrids.md#default-spin-weights)

A [double hybrid](double-hybrids.md) first supplies a hybrid response problem. Behemoth-QC then applies the direct and indirect CIS(D) contributions to each selected parent excitation energy. This route supplies **vertical energies only**. Ground-state double-hybrid gradients and Hessians do not provide derivatives of these corrected excited states.

| Choice | Parent amplitudes and correction |
|---|---|
| `TDDFT` | Solve the coupled response problem. The default correction uses the excitation amplitudes $X$. |
| `TDDFT-TDA` | Solve only the excitation block before applying the doubles correction. |
| `wb2plyp` or `wb2gp-plyp` | Range-separate exchange in the reference and response. Use full-range Coulomb integrals in the perturbative terms. |

## Coupled singlet calculation

```text
# Start from a B2PLYP singlet parent root and add the doubles correction.

nproc = 2
memory = 2048

method = RKS B2PLYP TDDFT
basis = def2-svp

charge = 0
multi = 1
xyz = [
  Li 0 0 0
  H 0 0 1.6
]

@tddft
  roots = 1
  spin = singlet
end
```

## Triplet in the Tamm–Dancoff approximation

```text
# Keep the ground state closed shell and request the triplet response.

nproc = 2
memory = 2048

method = RKS B2PLYP TDDFT-TDA
basis = def2-svp

charge = 0
multi = 1
xyz = [
  Li 0 0 0
  H 0 0 1.6
]

@tddft
  roots = 1
  spin = triplet
end
```

These examples change both spin and response approximation. To measure a singlet–triplet splitting, use the same approximation and geometry for both spins. To isolate the effect of TDA, hold `spin` fixed and change only the response method.

## Controls and interpretation

The response uses a closed-shell hybrid parent. The root index follows that spectrum. The doubles correction can reorder the final energies, so inspect the state character before assigning a corrected root.

| `@tddft` keyword | Default | Values and purpose |
|---|---|---|
| `roots` | `5` | Number of parent roots to request. Include neighboring states if assignments are uncertain. |
| `root` | `1` | One-based state within the chosen parent spin channel. Choose a value from 1 through `roots`. |
| `spin` | `singlet` | Select `singlet` or `triplet`. Keep the RKS reference at `multi = 1`. |
| `solver` | `auto` | Both `auto` and `dense` use the dense parent solver. Iterative solver tolerances do not control the doubles correction. |
| `ri_aux` | Inherit the reference | Use `true` with RI-JK or `false` with a conventional reference. |
| `aux` | Reference JK basis | The fitted response must use the same basis as the reference. The pair fit below is independent. |

| `@double_hybrid` keyword | Default | Values and purpose |
|---|---|---|
| `frozen_core` | `auto` | With a valence basis freeze the chemical core for ground-state PT2 and both CIS(D) terms. [Counts and `unfreeze(Ne)`](../frozen-core.md#unfreeze-outer-core-electrons) |
| `freeze_parent` | `off` | Set `on` to exclude the frozen core holes from the parent excitation space too. This can change the parent roots. |
| `ri_aux` | `true` | Fit PT2 and both CIS(D) terms. Use `false` for conventional pairs. |
| `ri_basis` | Matching correlation basis | Optionally name the fitting set. |
| `amplitudes` | `raw` | `raw` uses $X$, `unit` normalizes $X$ and `x+y` uses $X+Y$. TDA has $Y=0$. |
| `direct_os` | PT2 OS | Weight of the opposite-spin direct doubles term. |
| `direct_ss` | PT2 SS | Weight of the same-spin direct doubles term. |
| `indirect_os` | PT2 OS | Weight of the opposite-spin indirect term. |
| `indirect_ss` | PT2 SS | Weight of the same-spin indirect term. |

The [default spin weights](double-hybrids.md#default-spin-weights) apply separately to each slot. B2PLYP uses 0.27 in all four. DSD-BLYP-D3(BJ) uses 0.47 in both OS slots and 0.40 in both SS slots. A finite numeric override **replaces** just that weight. It changes the excitation model. Leave all four unset for the named defaults.

Control the reference with [`@scf`](hf.md#scf-convergence) and [`@grid`](dft.md#quadrature-in-grid). These vertical calculations have no excited-state geometry or derivative controls.

## References

Cite the [ground-state functional](double-hybrids.md#references) together with the excitation correction. For a spin-scaled calculation, report the direct and indirect weights used.

- **Direct and indirect CIS(D) terms** · M. Head-Gordon, R. J. Rico, M. Oumi and T. J. Lee, [A doubles correction to electronic excited states from configuration interaction in the space of single substitutions](https://doi.org/10.1016/0009-2614(94)00070-0), *Chem. Phys. Lett.* **219**, 21–29 (1994).
- **Excited-state double hybrids** · S. Grimme and F. Neese, [Double-hybrid density functional theory for excited electronic states of molecules](https://doi.org/10.1063/1.2772854), *J. Chem. Phys.* **127**, 154116 (2007).
- **Range-separated ωB2PLYP and ωB2GP-PLYP** · M. Casanova-Páez, M. B. Dardis and L. Goerigk, [ωB2PLYP and ωB2GPPLYP: The First Two Double-Hybrid Density Functionals with Long-Range Correction Optimized for Excitation Energies](https://doi.org/10.1021/acs.jctc.9b00013), *J. Chem. Theory Comput.* **15**, 4735–4744 (2019).
- **Spin-component and spin-opposite scaling** · M. Casanova-Páez and L. Goerigk, [Time-Dependent Long-Range-Corrected Double-Hybrid Density Functionals with Spin-Component and Spin-Opposite Scaling: A Comprehensive Analysis of Singlet–Singlet and Singlet–Triplet Excitation Energies](https://doi.org/10.1021/acs.jctc.1c00535), *J. Chem. Theory Comput.* **17**, 5165–5186 (2021).

---

[All methods](../../README.md#methods) · [Input guide](../input.md) · [Basis sets](../basis.md)
