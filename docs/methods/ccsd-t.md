# Closed-shell CCSD and CCSD(T)

> **Example inputs** &nbsp; **[CCSD](../../examples/coupled_cluster/water_ccsd.inp)** · **[CCSD(T)](../../examples/coupled_cluster/water_ccsd_t.inp)** ([XYZ](../../examples/coupled_cluster/water.xyz)) · **[CD-CCSD(T)](../../examples/extended/water_cd_ccsd_t.inp)** · **[RI-CCSD(T)](../../examples/coupled_cluster/water_ri_ccsd_t.inp)**

**[RI fitting controls](../ri-fitting.md)** · Use `ri_aux = true` or `ri_aux = false` in `@ccsd`.

**[Controls and defaults](#controls-in-ccsd)** · [Reference SCF](hf.md#scf-convergence) · [Open-shell methods](uccsd-t.md) · [External electric field](../electric-field.md)

CCSD solves the coupled-cluster singles and doubles equations. CCSD(T) adds a perturbative triples correction. Both provide single-point energies only. Analytical gradients and Hessians are unavailable.

**Closed-shell RHF uses conventional four-centre integrals by default.** Omitting `(T)` leaves the integral choice unchanged. [Open-shell UCCSD and UCCSD(T)](uccsd-t.md) have a different default.

| Method line | Correlation integrals | Default setting |
|---|---|---|
| `HF CCSD(T)` | Conventional four-centre | No Cholesky decomposition |
| `HF CD-CCSD(T)` | Cholesky | `cholesky_threshold = 1e-8` in `@ccsd` |
| `HF RI-CCSD(T)` | Density fitting | `auxbasis = auto` |

## Conventional water calculation

```text
# Evaluate the closed-shell CCSD(T) total energy at a fixed water geometry.

nproc = 2
memory = 2048

method = HF CCSD(T)
basis = def2-SVP
todo = Energy

charge = 0
multi = 1
xyz = [
  O  0.000000  0.000000  0.000000
  H  0.000000  0.000000  0.950000
  H  0.895670  0.000000 -0.316663
]
```

## The same calculation with tight Cholesky decomposition

```text
# Use a tighter Cholesky threshold for the same water geometry and basis.

nproc = 2
memory = 2048

method = HF CD-CCSD(T)
basis = def2-SVP
todo = Energy

charge = 0
multi = 1
xyz = [
  O  0.000000  0.000000  0.000000
  H  0.000000  0.000000  0.950000
  H  0.895670  0.000000 -0.316663
]

@ccsd
  cholesky_threshold = 1e-10
end
```

## Controls in `@ccsd`

| Keyword | Default | Values and purpose |
|---|---|---|
| `energy_tolerance` | `1e-8` Eₕ | Positive absolute change in the CCSD correlation energy allowed between iterations. Reduce it to resolve smaller energy differences. |
| `amplitude_tolerance` | `1e-6` | Positive limit on the Euclidean norm of the denominator-scaled amplitude correction. Tighten this along with the energy criterion. |
| `max_iterations` | `100` | Positive limit on amplitude iterations. Increase it if the residual is still falling at the limit. |
| `frozen_core` | `auto` | Freeze the chemical core for a valence basis. An integer counts frozen pairs. `none` includes all explicit electrons. [Counts and `unfreeze(Ne)`](../frozen-core.md#unfreeze-outer-core-electrons) |
| `cholesky_threshold` | `1e-8` | Only for `CD-CCSD` and `CD-CCSD(T)`. A smaller positive value retains more factors and approaches the four-centre energy. |
| `ladder` | `auto` | Store the particle–particle pair matrices if they fit in `memory`. With CD or RI, `direct` rebuilds them each iteration to save memory. `stored` forces storage. Conventional integrals require storage. |
| `triples` | `auto` | For (T), use the `occupied` loop if it fits in memory and the lower-memory `virtual` loop otherwise. Both evaluate the same correction. The method name enables triples. |

The solver checks both convergence criteria and verifies the amplitude residual at the new amplitudes. To tighten a calculation, try `energy_tolerance = 1e-10` and `amplitude_tolerance = 1e-8` together. These settings leave the reference SCF and the integral accuracy unchanged.

**Outside the block**, `auxbasis = auto` selects the matching correlation fitting basis for RI. Supply a basis name to override it. Use `HF-RIJK RI-CCSD(T)` to fit both the reference and the correlation step. See [HF convergence controls](hf.md) for the reference.

## References

- **CCSD singles and doubles** · G. D. Purvis III and R. J. Bartlett, [A full coupled-cluster singles and doubles model: The inclusion of disconnected triples](https://doi.org/10.1063/1.443164), *J. Chem. Phys.* **76**, 1910–1918 (1982).
- **Perturbative triples in CCSD(T)** · K. Raghavachari, G. W. Trucks, J. A. Pople and M. Head-Gordon, [A fifth-order perturbation comparison of electron correlation theories](https://doi.org/10.1016/S0009-2614(89)87395-6), *Chem. Phys. Lett.* **157**, 479–483 (1989).
- **Analytical CCSD gradients** · G. E. Scuseria, A. C. Scheiner, J. E. Rice, T. J. Lee and H. F. Schaefer, [*Int. J. Quantum Chem.* **32**, 495–501 (1987)](https://doi.org/10.1002/qua.560320748).
- **Integral factorization in coupled-cluster calculations** · A. E. DePrince III and C. D. Sherrill, [Accuracy and Efficiency of Coupled-Cluster Theory Using Density Fitting/Cholesky Decomposition, Frozen Natural Orbitals, and a t₁-Transformed Hamiltonian](https://doi.org/10.1021/ct400250u), *J. Chem. Theory Comput.* **9**, 2687–2696 (2013).
- **Density-fitted CCSD gradients** · U. Bozkaya and C. D. Sherrill, [Analytic energy gradients for the coupled-cluster singles and doubles method with the density-fitting approximation](https://doi.org/10.1063/1.4948318), *J. Chem. Phys.* **144**, 174103 (2016).

---

[All methods](../../README.md#methods) · [Input guide](../input.md) · [Basis sets](../basis.md)
