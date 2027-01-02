# Neutral ADC(2)

> **Example inputs** &nbsp; **[Triplet spectrum](../../examples/excited_states/water_adc2_triplet.inp)** · **[RI-SCS singlet gradient](../../examples/excited_states/lih_ri_scs_adc2.inp)**

**[RI fitting controls](../ri-fitting.md)** · Use `ri_aux = true` or `ri_aux = false` in `@adc2`.

**[Controls and defaults](#controls-in-adc2)**

Second-order algebraic diagrammatic construction, ADC(2), describes neutral excitations from a closed-shell RHF reference. Its ground-state partner is [MP2](mp2.md). Scaled variants modify both the ground-state correlation and the second-order response terms.

| Conventional input after `HF` | Fitted input after `HF` | Same-spin weight | Opposite-spin weight |
|---|---|---:|---:|
| `ADC(2)` | `RI-ADC(2)` | 1 | 1 |
| `SCS-ADC(2)` | `RI-SCS-ADC(2)` | 1/3 | 6/5 |
| `SOS-ADC(2)` | `RI-SOS-ADC(2)` | 0 | 1.3 |

SCS scales the two spin components separately. SOS drops the same-spin term. RI fits the correlation and excitation integrals while keeping the RHF reference conventional. All six variants support analytical gradients, Hessians and IR intensities for the corresponding ground state and supported excited states. The module handles neutral excitations, excluding electron attachment and ionization.

## Water triplet spectrum

```text
# Compute two triplet roots from a closed-shell RHF reference.

nproc = 2
memory = 2048

method = HF ADC(2)
basis = sto-3g

charge = 0
multi = 1
xyz = [
  O 0.000000 0.000000 0.000000
  H 0.000000 0.000000 0.950000
  H 0.895670 0.000000 -0.316663
]

@adc2
  roots = 2
  root = 1
  spin = triplet
end
```

`multi = 1` describes the ground reference. `spin = triplet` selects the excitation sector. When assigning energies, check that the state can be reached through the singles space.

## Spin-component-scaled derivative

```text
# Calculate the first singlet gradient with spin scaling and density fitting.

nproc = 2
memory = 2048

method = HF RI-SCS-ADC(2)
basis = def2-svp
todo = Gradient

charge = 0
multi = 1
xyz = [
  Li 0 0 0
  H 0 0 1.6
]

@adc2
  roots = 2
  root = 1
  spin = singlet
end
```

## Controls in `@adc2`

Use a conventional closed-shell RHF reference with `multi = 1` for both spin channels. With no excited roots, this method returns the MP2 ground state with the chosen spin scaling. The RI variant fits the correlation integrals. Set `auxbasis` at the top level to override the automatic matching RIFIT basis.

| Keyword | Default | Values and purpose |
|---|---|---|
| `roots` | `0`, or the requested `root` if supplied | Number of positive excitation energies in one spin channel. Request additional roots if states approach one another along a geometry change. |
| `root` | No excited state selected | `0` selects the MP2 ground state. Values 1 through `roots` select an excited-state total energy. Specify it for derivatives when a spectrum is requested. |
| `spin` | `singlet` | `singlet` or `triplet`. Set this only when requesting excited states. |
| `frozen_core` | `auto` | Use the chemical core with a valence basis. Keep the occupied window fixed when comparing scaling variants. [Counts and `unfreeze(Ne)`](../frozen-core.md#unfreeze-outer-core-electrons) |
| `tolerance` | `1e-9` Eₕ | Euclidean residual target for the excitation residuals. Use a value between zero and one. Reduce it to check a sensitive state or derivative. |
| `max_iterations` | `80` | Positive iteration limit. Raise it when residuals are falling but have not reached `tolerance`. |
| `pole_tolerance` | `1e-9` Eₕ | Minimum permitted absolute denominator in the folded equations. Values must be between zero and one. Increasing it flags nearby doubles poles earlier. |

A small denominator is a conditioning problem. Lowering `pole_tolerance` can hide it. Inspect the root and its neighbors first. Geometry jobs follow the initial singles character by overlap. Use [SCF controls](hf.md#scf-convergence) for the reference and keep the frozen core and fitting basis fixed across geometries.

## References

- **ADC of the polarization propagator** · J. Schirmer, [Beyond the random-phase approximation: A new approximation scheme for the polarization propagator](https://doi.org/10.1103/PhysRevA.26.2395), *Phys. Rev. A* **26**, 2395–2416 (1982).
- **SCS-ADC(2) and SOS-ADC(2)** · A. Tajti, L. Tulipán and P. G. Szalay, [Accuracy of Spin-Component Scaled ADC(2) Excitation Energies and Potential Energy Surfaces](https://doi.org/10.1021/acs.jctc.9b01065), *J. Chem. Theory Comput.* **16**, 468–474 (2020).
- **Second-order response equations, Section 2.2** · D. P. Tew, C. Hättig and N. K. Graf, [Anharmonic excited state frequencies of para-difluorobenzene, toluene and catechol using analytic RI-CC2 second derivatives](https://doi.org/10.1039/C8CP06952B), *Phys. Chem. Chem. Phys.* **21**, 14063–14072 (2019).

---

[All methods](../../README.md#methods) · [Input guide](../input.md) · [Basis sets](../basis.md)
