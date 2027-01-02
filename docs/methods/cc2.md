# CC2 and RI-CC2

> **Example inputs** &nbsp; **[Water frequencies](../../examples/excited_states/water_cc2_freq.inp)** · **[LiH with RI](../../examples/excited_states/lih_ri_cc2_gradient.inp)**

**[RI fitting controls](../ri-fitting.md)** · Use `ri_aux = true` or `ri_aux = false` in `@cc2`.

**[Controls and defaults](#controls-in-cc2)**

CC2 is an approximate coupled-cluster singles and doubles model. It retains an iterative singles treatment with an approximate doubles contribution. Both variants start from a conventional closed-shell RHF reference.

| Method line | Integral treatment |
|---|---|
| `HF CC2` | Conventional four-centre integrals |
| `HF RI-CC2` | Fit the correlation integrals. Omit `auxbasis` to choose the automatic fit or set a matching basis explicitly. |

Both routes provide ground- and excited-state energies, analytical gradients, geometry optimization and analytical Hessians. `Freq` includes analytical IR intensities. Open-shell references are outside this driver. A triplet excitation still starts from the closed-shell reference.

## Excited-state force constants

```text
# Compute harmonic frequencies on the first CC2 singlet surface of water.

nproc = 2
memory = 2048

method = HF CC2
basis = sto-3g
todo = Freq

charge = 0
multi = 1
xyz = [
  O 0.000000 0.000000 0.000000
  H 0.000000 0.000000 0.950000
  H 0.895670 0.000000 -0.316663
]

@cc2
  roots = 2
  root = 1
  spin = singlet
end
```

This example gives two imaginary modes at the supplied geometry. It demonstrates how to evaluate a state Hessian away from equilibrium. Do not interpret these frequencies or the thermochemistry as a minimum. For equilibrium frequencies first optimize on the same state, then verify the assignment and check for imaginary internal modes.

## Fitted state gradient

```text
# Calculate a selected singlet gradient with RI-CC2 on LiH.

nproc = 2
memory = 2048

method = HF RI-CC2
basis = def2-svp
todo = Gradient

charge = 0
multi = 1
xyz = [
  Li 0 0 0
  H 0 0 1.6
]

@cc2
  roots = 2
  root = 1
  spin = singlet
end
```

## Controls in `@cc2`

Use a conventional closed-shell RHF reference with `multi = 1` for both spin channels. With no excited roots, this method returns the CC2 ground state. The RI variant fits the correlation integrals. Set `auxbasis` at the top level to override the automatic matching RIFIT basis.

| Keyword | Default | Values and purpose |
|---|---|---|
| `roots` | `0`, or the requested `root` if supplied | Number of positive excitation energies in one spin channel. Request additional roots if states approach one another along a geometry change. |
| `root` | No excited state selected | `0` selects the CC2 ground state. Values 1 through `roots` select an excited-state total energy. Specify it for derivatives when a spectrum is requested. |
| `spin` | `singlet` | `singlet` or `triplet`. Set this only when requesting excited states. |
| `frozen_core` | `auto` | Use the chemical core with a valence basis. The count applies to the ground and excited states. [Counts and `unfreeze(Ne)`](../frozen-core.md#unfreeze-outer-core-electrons) |
| `tolerance` | `1e-9` Eₕ | Euclidean residual target for the CC2 amplitudes and the excitation residuals. Use a value between zero and one. Reduce it to check a sensitive state or derivative. |
| `max_iterations` | `80` | Positive iteration limit. Raise it when residuals are falling but have not reached `tolerance`. |
| `pole_tolerance` | `1e-9` Eₕ | Minimum permitted absolute denominator in the folded equations. Values must be between zero and one. Increasing it flags nearby doubles poles earlier. |

A small denominator is a conditioning problem. Lowering `pole_tolerance` can hide it. Inspect the root and its neighbors first. Geometry jobs follow the initial singles character by overlap. Use [SCF controls](hf.md#scf-convergence) for the reference and keep the frozen core and fitting basis fixed across geometries.

## References

- **Original CC2 model** · O. Christiansen, H. Koch and P. Jørgensen, [The second-order approximate coupled cluster singles and doubles model CC2](https://doi.org/10.1016/0009-2614(95)00841-Q), *Chem. Phys. Lett.* **243**, 409–418 (1995).
- **RI-CC2 singlets** · C. Hättig and F. Weigend, [CC2 excitation energy calculations on large molecules using the resolution of the identity approximation](https://doi.org/10.1063/1.1290013), *J. Chem. Phys.* **113**, 5154–5161 (2000).
- **RI-CC2 triplets** · C. Hättig and K. Hald, [Implementation of RI-CC2 triplet excitation energies with an application to trans-azobenzene](https://doi.org/10.1039/B110847F), *Phys. Chem. Chem. Phys.* **4**, 2111–2118 (2002).
- **Ground-state geometry derivatives** · C. Hättig, [Geometry optimizations with the coupled-cluster model CC2 using the resolution-of-the-identity approximation](https://doi.org/10.1063/1.1564061), *J. Chem. Phys.* **118**, 7751–7761 (2003).
- **Excited-state analytical gradients** · A. Köhn and C. Hättig, [Analytic gradients for excited states in the coupled-cluster model CC2 employing the resolution-of-the-identity approximation](https://doi.org/10.1063/1.1597635), *J. Chem. Phys.* **119**, 5021–5036 (2003).
- **Excited-state second derivatives** · D. P. Tew, C. Hättig and N. K. Graf, [Anharmonic excited state frequencies of para-difluorobenzene, toluene and catechol using analytic RI-CC2 second derivatives](https://doi.org/10.1039/C8CP06952B), *Phys. Chem. Chem. Phys.* **21**, 14063–14072 (2019).

---

[All methods](../../README.md#methods) · [Input guide](../input.md) · [Basis sets](../basis.md)
