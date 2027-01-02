# Correlation-augmented BSE

> **Example inputs** &nbsp; **[evGW triplet gradient](../../examples/gw/water_evgw_cbse_triplet.inp)** · **[qsGW spectrum](../../examples/gw/water_qsgw_cbse.inp)**

**[RI fitting controls](../ri-fitting.md)** · Use `ri_aux = true` or `ri_aux = false` in `@bse`.

**[Controls and defaults](#controls-and-accuracy)**

Static cBSE combines quasiparticle energies with static screening built from the Kohn–Sham reference and a PBE correlation kernel. Compared with [ordinary BSE](bse.md), **two things change**. The electron–hole attraction uses a different screening convention, and the kernel has an additional correlation term. A difference between the two spectra cannot be assigned to that term alone.

| Choice | Response |
|---|---|
| `cBSE` or `cBSE-full` | Retain both excitation and de-excitation blocks. |
| `cBSE-TDA` | Use the resonant block in the final electron–hole problem. The screening step still uses coupled direct RPA. |

Use a restricted PBE or PBE0 reference with conventional SCF integrals. The method is static and cannot be combined with `dynamical = true`. For older inputs that used `cBSE` to request the Tamm–Dancoff approximation, write `cBSE-TDA` explicitly.

## Triplet derivative on evGW

```text
# Differentiate the first cBSE triplet starting from closed-shell PBE0.

nproc = 2
memory = 2048

method = RKS PBE0 NoRIJK evGW cBSE-full
basis = sto-3g
todo = gradient

charge = 0
multi = 1
xyz = [
  O 0.000000 0.000000 0.000000
  H 0.000000 0.000000 0.950000
  H 0.895670 0.000000 -0.316663
]

@gw
  ri_aux = false
end

@bse
  spin = triplet
  roots = 2
  root = 1
end
```

Set `spin` and `root` in `@bse`. Keep `multi = 1` for the singlet ground reference. The derivative follows the selected triplet surface. Check the [self-energy regularization](gw.md#gradient-after-electron-removal) when comparing single points with geometry jobs. For supported G₀W₀ and eigenvalue self-consistent calculations, gradients are analytical and force constants use numerical differentiation of gradients.

## Vertical spectrum on qsGW

```text
# Compute both spin channels using the fitted qsGW route.

nproc = 2
memory = 2048

method = RKS PBE0 NoRIJK qsGW cBSE-full
basis = def2-SVP

charge = 0
multi = 1
xyz = [
  O 0.000000 0.000000 0.000000
  H 0.000000 0.000000 0.950000
  H 0.895670 0.000000 -0.316663
]

@gw
  ri_aux = true
end

@bse
  spin = both
  roots = 3
end
```

In this example the GW output flags quasiparticle weights below 0.5 for orbital 2 and orbitals 18–24. Inspect the dominant transitions of each state before relying on its energy. The warning concerns the single-particle poles, independently of convergence of the BSE eigenproblem.

`ri_aux = true` in `@gw` is required here even though the ground-state reference uses `NoRIJK`. The controls apply to different stages. qsGW supports vertical cBSE spectra only. To compare cBSE with BSE, repeat with `BSE-full` or `BSE-TDA` at fixed reference, orbital window, basis, geometry and spin channel.

## Controls and accuracy

| Block | Key | Default | What it controls |
|---|---|---|---|
| `@bse` | `spin` | `singlet` | Select `singlet` or `triplet` for a derivative, or `both` for both vertical spectra. |
| `@bse` | `roots` | `10` | Low states per channel. Include nearby roots if their character may interchange along a path. |
| `@bse` | `root` | `1` | One-based target for the selected-state gradient. |
| `@bse` | `follow` | `overlap` | Select the state of largest transition-density overlap. `off` keeps the energy-order index. |
| `@bse` | `chemical_labels` | `false` | Add orbital-character labels to the spectrum. |
| `@gw` | `ri_aux` | `false` | Set `true` for RI, required for qsGW here. `aux` defaults to the fitting basis associated with the orbital basis. |
| `@gw` | `frozen_core` / `frozen_virtual` | `auto` / `0` | Use the valence occupied space for a valence basis and retain all virtuals. Increase `frozen_virtual` to remove high orbitals, then check against a larger space. [Counts and `unfreeze(Ne)`](../frozen-core.md#unfreeze-outer-core-electrons) |
| `@gw` | `screening` | `rpa` | Coupled screening is required. `cBSE-TDA` changes only the final excitation problem. |

The PBE correlation kernel has a fixed coefficient. There is no adjustable kernel scale. For evGW and qsGW the [self-consistency controls](gw.md#self-consistency-in-gw) set the iteration cap and tolerances. The [geometry controls](gw.md#ion-and-geometry-controls-in-gw) describe the quasiparticle window for derivatives. Use the same [DFT grid](dft.md) for controlled comparisons.

## References

The first paper defines the extra correlation kernel. Cite the [GW starting point](gw.md#references) separately.

- **Correlation-augmented BSE kernel, Eq. 4** · C. Holzer and W. Klopper, [Communication: A hybrid Bethe–Salpeter/time-dependent density-functional-theory approach for excitation energies](https://doi.org/10.1063/1.5051028), *J. Chem. Phys.* **149**, 101101 (2018).
- **Hybrid BSE formulation, Section 4.4** · C. Holzer, [Die GW-Methode und Bethe-Salpeter-Gleichung in der Quantenchemie: Theorie und Anwendung](https://doi.org/10.5445/IR/1000095752), doctoral thesis, Karlsruhe Institute of Technology (2019).
- **Underlying molecular GW–BSE formalism** · X. Blase, I. Duchemin, D. Jacquemin and P.-F. Loos, [The Bethe–Salpeter Equation Formalism: From Physics to Chemistry](https://doi.org/10.1021/acs.jpclett.0c01875), *J. Phys. Chem. Lett.* **11**, 7371–7382 (2020).

---

[All methods](../../README.md#methods) · [Input guide](../input.md) · [Basis sets](../basis.md)
