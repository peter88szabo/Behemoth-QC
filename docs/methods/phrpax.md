# Particle–hole RPA with static exchange

> **Example inputs** &nbsp; **[Plasmon energy](../../examples/gw/water_phrpax.inp)** · **[Stability and ring coefficients](../../examples/gw/water_drpa_ring_series.inp)** · **[Neutral spectrum](../../examples/gw/water_phrpax_spectrum.inp)**

**[RI fitting controls](../ri-fitting.md)** · Use `ri_aux = true` or `ri_aux = false` in `@rpa`.

**[Controls and defaults](#controls-in-rpa)** · [Stability and ring expansion](#stability-and-the-ring-expansion)

Particle–hole RPA with static exchange is also called **RPAx** in the literature. Use `phRPAx` in Behemoth-QC. Exchange enters the electron–hole response, so a closed-shell calculation has distinct singlet and triplet contributions.

| Calculation | Quantity returned |
|---|---|
| `phRPAx` or `phRPAx-plasmon` | Ground-state plasmon energy from the sum of the two printed channel contributions |
| [phRPAx-ACFD](phrpax-acfd.md) | Ground-state energy from a chosen contraction along the coupling path |
| [phRPAx-spectrum](rpa-spectra.md) | Neutral excitation energies with spin selection |

The ground-state phRPAx routes are single-point calculations. The analytical gradient available for [direct RPA](drpa.md) does not extend to static exchange.

## Fitted plasmon calculation

```text
# Evaluate the static-exchange plasmon formula with density-fitted integrals.

nproc = 2
memory = 2048

method = HF phRPAx
basis = def2-svp

charge = 0
multi = 1
xyz = [
  O 0.000000 0.000000 0.000000
  H 0.000000 0.000000 0.950000
  H 0.895670 0.000000 -0.316663
]

@rpa
  ri_aux = true
  frozen_core = auto
end
```

Use `@rpa` to set `ri_aux = false` for conventional four-centre integrals or `ri_aux = true` for density fitting. Match the frozen core and integral representation before comparing two energy formulas.

## Stability and the ring expansion

```text
# Compare direct and exchange ring terms on the same restricted HF reference.

nproc = 2
memory = 2048

method = HF dRPA-ring-series
basis = def2-svp

charge = 0
multi = 1
xyz = [
  O 0.000000 0.000000 0.000000
  H 0.000000 0.000000 0.950000
  H 0.895670 0.000000 -0.316663
]
```

The diagnostic prints coupling thresholds for the gap-scaled $A+B$ and $A-B$ matrices, an estimated convergence radius and the lowest squared frequencies. A negative squared frequency indicates an instability. Inspect which channel becomes unstable and whether it happens before physical coupling. A Taylor series about zero coupling can still be defined.

The second-order exchange ring-CCD coefficient should agree with [RI-MP2](mp2.md) for identical integrals and frozen orbitals. For the antisymmetrized ring sum use **½ times the printed singlet channel plus 3⁄2 times the printed triplet channel**. The standalone plasmon formula adds the printed channels directly. See the [numerical comparison](../validation.md#particlehole-exchange-and-galitskiimigdal).

## Controls in `@rpa`

| Key | Default | What it controls |
|---|---|---|
| `frozen_core` | `auto` | With a valence basis, freeze the chemical core. A number keeps that many pairs frozen. `none` includes all explicit electrons. [Counts and `unfreeze(Ne)`](../frozen-core.md#unfreeze-outer-core-electrons) |
| `frozen_virtual` | `0` | Number of highest virtual orbitals excluded. Restore them in stages to check the effect of truncation. |
| `ri_aux` | `false` | Set `true` for density fitting or `false` for conventional integrals. This choice is independent of the SCF fit. |
| `aux` | Matched to the orbital basis | Override the auxiliary basis for fitted integrals. Check availability with `behemoth --list aux`. |
| `screening` | `rpa` | The plasmon energy requires coupled response. The method name `phRPAx` supplies the exchange terms. For vertical TDA roots choose `phRPAx-TDA`. |

For the RHF ring diagnostic, `dense_max = 2500` bounds the dense checks, `recursion_max = 1500` bounds the transition count for ring-CCD, and `recursion_order = 40` sets its highest order, capped by `orders`. `map_order` controls the separate direct-ring conformal sum. See [all ring-series settings](drpa.md#ring-series-controls-in-rpa) for frequency convergence and the cost of higher orders. Raising these limits can enable a skipped diagnostic. It cannot remove a negative stability eigenvalue.

## References

- **Particle–hole equations with exchange** · A. D. McLachlan and M. A. Ball, [Time-Dependent Hartree–Fock Theory for Molecules](https://doi.org/10.1103/RevModPhys.36.844), *Rev. Mod. Phys.* **36**, 844–855 (1964).
- **Ring amplitudes and the plasmon energy** · G. E. Scuseria, T. M. Henderson and D. C. Sorensen, [The ground state correlation energy of the random phase approximation from a ring coupled cluster doubles approach](https://doi.org/10.1063/1.3043729), *J. Chem. Phys.* **129**, 231101 (2008).
- **Exchange kernels and spin weights** · J. G. Ángyán, R.-F. Liu, J. Toulouse and G. Jansen, [Correlation Energy Expressions from the Adiabatic-Connection Fluctuation–Dissipation Theorem Approach](https://doi.org/10.1021/ct200501r), *J. Chem. Theory Comput.* **7**, 3116–3130 (2011).
- **Spin-flip terms for open shells** · W. Klopper, A. M. Teale, S. Coriani, T. B. Pedersen and T. Helgaker, [Spin flipping in ring-coupled-cluster-doubles theory](https://doi.org/10.1016/j.cplett.2011.04.101), *Chem. Phys. Lett.* **510**, 147–153 (2011).

---

[All methods](../../README.md#methods) · [Input guide](../input.md) · [Basis sets](../basis.md)
