# Pair coupled-cluster doubles

> **Example inputs** &nbsp; **[LiH with optimized orbitals](../../examples/multireference/lih_pccd.inp)**

**[RI fitting controls](../ri-fitting.md)** · Use `ri_aux = true` or `ri_aux = false` in `@pccd`. The RHF and pCCD steps share this choice.

**[Controls and defaults](#controls-in-pccd)**

Pair coupled-cluster doubles (pCCD) transfers electron pairs between doubly occupied and empty spatial orbitals. It can describe rearrangement of pairs with many fewer amplitudes than [CCSD](ccsd-t.md). It omits broken-pair doubles and requires a closed-shell RHF reference.

## Orbital-optimized pCCD

```text
# Optimize the pair amplitudes and the orbitals for singlet LiH.

nproc = 2
memory = 2048

method = HF pCCD
basis = sto-3g

charge = 0
multi = 1
xyz = [
  Li 0 0 0
  H 0 0 1.6
]

@pccd
  orbital_optimisation = true
  frozen_core = auto
end
```

The pair restriction makes the energy sensitive to the orbital basis. Orbital optimization is on by default. Check both the amplitude residual and the orbital gradient. If orbital optimization stalls, an amplitude solution at fixed orbitals is a different result and should be labelled explicitly.

## Controls in `@pccd`

| Keyword | Default | Values and purpose |
|---|---|---|
| `orbital_optimisation` | `true` | Optimize the orbitals along with the pair amplitudes. Use `false` for a fixed-orbital comparison. The spelling `orbital_optimization` is also accepted. |
| `frozen_core` | `auto` | Keep the core fixed in both orbital optimization and correlation on a valence basis. [Counts and `unfreeze(Ne)`](../frozen-core.md#unfreeze-outer-core-electrons) |
| `frozen_virtual` | `0` | Exclude that many highest virtual orbitals. Increasing this reduces work and changes the energy. Check convergence back toward zero. |
| `aux` | Matching RIFIT basis when omitted | For `HF-RIJK pCCD`, supply a correlation fitting basis by name. Plain `HF pCCD` uses conventional integrals. |

The pair solver checks the largest absolute amplitude residual against `1e-10` with a limit of 256 iterations. Orbital optimization checks the largest orbital-gradient element against `1e-6` with a limit of 200 macroiterations. These are internal settings. The input block exposes the four controls above. [SCF controls](hf.md#scf-convergence) affect the starting determinant.

## References

The first two papers describe the pair wave function and amplitude equations. The pair solver follows [QuAcK by Pierre-François Loos and collaborators](https://pfloos.github.io/QuAcK/project.html). The orbital gradient, diagonal orbital Hessian and trust-region step follow PyBEST. These derivatives describe rotations of the orbitals at fixed nuclear positions. See the [fixed-orbital and optimized comparisons](../validation.md#pair-coupled-cluster) for the energies used in validation.

- **AP1roG pair ansatz** · P. A. Limacher et al., [A New Mean-Field Method Suitable for Strongly Correlated Electrons: Computationally Facile Antisymmetric Products of Nonorthogonal Geminals](https://doi.org/10.1021/ct300902c), *J. Chem. Theory Comput.* **9**, 1394–1401 (2013).
- **pCCD amplitude equations** · T. Stein, T. M. Henderson and G. E. Scuseria, [Seniority zero pair coupled cluster doubles theory](https://doi.org/10.1063/1.4880819), *J. Chem. Phys.* **140**, 214113 (2014).
- **Comparison with doubly occupied configuration interaction (DOCI)** · T. M. Henderson, I. W. Bulik, T. Stein and G. E. Scuseria, [Seniority-based coupled cluster theory](https://doi.org/10.1063/1.4904384), *J. Chem. Phys.* **141**, 244104 (2014).
- **Orbital-optimized AP1roG** · K. Boguslawski et al., [Efficient description of strongly correlated electrons with mean-field cost](https://doi.org/10.1103/PhysRevB.89.201106), *Phys. Rev. B* **89**, 201106 (2014).
- **Nonvariational orbital optimization** · K. Boguslawski et al., [Nonvariational Orbital Optimization Techniques for the AP1roG Wave Function](https://doi.org/10.1021/ct500759q), *J. Chem. Theory Comput.* **10**, 4873–4882 (2014).
- **Orbital entropies and mutual information for [automatic active-space selection](casscf.md#automatic-active-space)** · K. Boguslawski, P. Tecmer and Ö. Legeza, [Analysis of two-orbital correlations in wave functions restricted to electron-pair states](https://doi.org/10.1103/PhysRevB.94.155126), *Phys. Rev. B* **94**, 155126 (2016).
- **PyBEST implementation of orbital optimization** · K. Boguslawski et al., [Pythonic Black-box Electronic Structure Tool (PyBEST). An open-source Python platform for electronic structure calculations at the interface between chemistry and physics](https://doi.org/10.1016/j.cpc.2021.107933), *Comput. Phys. Commun.* **264**, 107933 (2021).

---

[All methods](../../README.md#methods) · [Input guide](../input.md) · [Basis sets](../basis.md)
