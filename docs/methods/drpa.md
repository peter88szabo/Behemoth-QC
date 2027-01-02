# Direct RPA with the plasmon formula

> **Example inputs** &nbsp; **[Water energy](../../examples/pt2/water_drpa.inp)** ([XYZ](../../examples/pt2/water.xyz)) · **[Ring expansion](../../examples/gw/water_drpa_ring_series.inp)** · **[Gradient](../../examples/gw/water_drpa_acfd_gradient.inp)**

**[RI fitting controls](../ri-fitting.md)** · Use `ri_aux = true` or `ri_aux = false` in `@rpa`.

**[Controls and defaults](#plasmon-controls-in-rpa)** · [Ring series](#ring-series-controls-in-rpa)

Direct random-phase approximation (dRPA) sums Coulomb ring diagrams. The plasmon route obtains the correlation energy from the difference between collective-mode frequencies and a reference trace. The input spelling `dRPA-plasmon` selects the same energy as `dRPA`.

| Goal | Method |
|---|---|
| Ground-state correlation energy by a mode sum | `dRPA` |
| Same direct RPA target by a frequency integral | [dRPA-ACFD](drpa-acfd.md) |
| Individual perturbation terms and convergence tests | `dRPA-ring-series` |
| Neutral excitation energies | [dRPA-spectrum](rpa-spectra.md) |

Analytical energy gradients are available for supported closed-shell direct RPA jobs. The ring expansion is a single-point analysis. There is no analytical dRPA Hessian.

## Plasmon energy

```text
# Sum the direct RPA plasmon contributions on converged RHF orbitals.

nproc = 2
memory = 2048

method = HF dRPA
basis = def2-SVP
todo = Energy

charge = 0
multi = 1
xyz = [
  O  0.000000  0.000000  0.000000
  H  0.000000  0.000000  0.950000
  H  0.895670  0.000000 -0.316663
]

@rpa
  ri_aux = true
  frozen_core = auto
end
```

For this water geometry the fitted plasmon and [64-point ACFD example](drpa-acfd.md#converge-the-frequency-integral) both give a correlation energy of −0.227087292 Eₕ and a total of −76.187843298 Eₕ. The linked standalone energy input leaves the integral choice at its default. This worked example requests a fit to match ACFD. For a comparison with the frequency integral, match the orbitals, frozen core and integral representation. Use `ri_aux = true` and `frozen_core = auto` in `@rpa` to request fitted integrals and freeze the chemical core.

## Is the ring expansion converging?

```text
# Inspect orders 2 through 8 and check the first three by ring-CCD.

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

@rpa
  orders = 8
  map_order = 40
  recursion_order = 4
end
```

The [worked example below](#which-table-changes) explains why this prints seven coefficients and three checks. The formal series can diverge at physical coupling even when the resummed dRPA energy is finite.

An RHF reference also produces the [phRPAx stability analysis](phrpax.md#stability-and-the-ring-expansion). A restricted Kohn–Sham reference gives the direct analysis only.

## Plasmon controls in `@rpa`

| Key | Default | What it controls |
|---|---|---|
| `frozen_core` | `auto` | With a valence basis, freeze the chemical core. A number keeps that many pairs frozen. `none` includes all explicit electrons. [Counts and `unfreeze(Ne)`](../frozen-core.md#unfreeze-outer-core-electrons) |
| `frozen_virtual` | `0` | Number of highest virtual orbitals excluded. Restore them in stages to check the effect of truncation. |
| `ri_aux` | `false` | Set `true` for density fitting or `false` for conventional integrals. This choice is independent of the SCF fit. |
| `aux` | Matched to the orbital basis | Override the auxiliary basis for fitted integrals. Check availability with `behemoth --list aux`. |
| `screening` | `rpa` | Keep the coupled response for the plasmon energy. `tda` changes the response approximation. Use [dRPA-TDA](rpa-spectra.md) for a TDA excitation spectrum. |
| `cholesky_threshold` | `1e-6` when `integrals = cholesky` | Decomposition threshold for supported plasmon gradients and geometry calculations. A smaller threshold retains more factors. Single-point calculations use exact or fitted integrals. |

## Ring-series controls in `@rpa`

**To print more ring coefficients, change only `orders`.** The default `orders = 60` prints 59 terms, from second through sixtieth order. The series starts at second order because the first-order term cancels in the correlation energy.

Choose **one** method line. Use `method = HF dRPA-ring-series` for closed-shell HF or `method = RKS PBE dRPA-ring-series` for restricted PBE. Both use a fixed reference and RI integrals. The method line requests the calculation. The optional `@rpa` block adjusts it. To request 499 coefficients in the linked water example, replace its `@rpa` block with this one.

```ini
@rpa
  orders = 500
end
```

The following alternative spells out the same request with four default settings. Use just one block.

```ini
@rpa
  frozen_core = auto
  orders = 500
  frequency_points = 200
  map_order = 40
  recursion_order = 40
end
```

### Which table changes?

| Setting | Default | What the 500-order example gives |
|---|---:|---|
| `orders` | `60` | **Ring coefficients** prints 499 rows, one for each $m=2,\ldots,500$. The `E^(m)` column is the signed contribution at order $m$. Minimum setting 4. |
| `map_order` | `40` | **Conformal resummation** uses the first 39 coefficients, $E^{(2)}$ through $E^{(40)}$, to build a second expansion through $w^{40}$. The table shows selected **sums**. Minimum setting 2. |
| `recursion_order` | `40` | **ring-CCD E^(m)** independently checks the first 39 coefficients if the transition count permits. The two check columns show dashes after order 40. Minimum setting 2 when enabled. |
| `frequency_points` | `200` | Integrate the response at 200 imaginary frequencies. All orders use that same grid. The default grid check repeats the calculation at 400 points. Minimum setting 8. |
| `frozen_core` | `auto` | Sets which occupied orbitals enter every check. For water with cc-pVDZ the O 1s pair stays frozen. See [automatic counts and unfreezing by electron count](../frozen-core.md#unfreeze-outer-core-electrons). |

**Why are there two expansion orders?** `orders` controls powers of the interaction strength $\lambda$ in the original direct-ring expansion. `map_order` controls powers of a different variable $w$ in a resummation of that same energy. With $\rho$ the largest static response eigenvalue in the positive convention, the two expressions are

$$
E_c(\lambda) = \sum_{m=2}^{\infty} E^{(m)}\lambda^m,
\qquad
w(\lambda) = \frac{\sqrt{1+\rho\lambda}-1}{\sqrt{1+\rho\lambda}+1},
\qquad
E_c(\lambda) = \sum_{n=2}^{\infty} b_n w(\lambda)^n .
$$

At physical coupling $\lambda=1$ the original terms can grow. The conformal map puts this coupling inside the convergence disk in $w$. Each $b_n$ uses only $E^{(2)},\ldots,E^{(n)}$. The `mapped partial sum` at row $n$ estimates the **total** correlation energy, while `E^(m)` is **one term**. The mapped table shows orders 2 through 6, multiples of 5 and the final order. Check `minus E_dRPA` and the grid-based `input bound` before increasing `map_order`. High orders can amplify small errors in the original coefficients.

**Why compute a coefficient twice?** Ring-CCD obtains the coefficients from amplitude equations without frequency integration. Agreement in `rel. diff` tests the numerical integration. Raising `recursion_order` costs additional time and memory. It never changes the original coefficients.

Both secondary orders stop at `orders`. For example, `orders = 8`, `map_order = 40` and `recursion_order = 4` give seven original terms through $m=8$, a last mapped sum at $n=8$ and at most three ring-CCD comparisons at $m=2,3,4$.

### Accuracy and cost

| Setting | Default | When to change it |
|---|---|---|
| `aux` | Matched RI basis, normally `<basis>-rifit` | Set an explicit correlation-fitting basis to match another calculation. The reference SCF fit is separate. |
| `frequency_scale` | `0.5` Eₕ | Positive scale $u_0$ in $u=u_0t/(1-t)$ for Gauss–Legendre nodes $0<t<1$. A smaller value puts more points near zero, which can help at high order. |
| `grid_check` | `true` | The extra sweep doubles `frequency_points` and reports changes in the trace-log energy, $U_c$ and the highest coefficient. The displayed series uses the original grid. Keep this check while choosing a grid. |
| `dense_max` | `2500` | Maximum number of occupied–virtual pairs for dense plasmon, soft-mode, ring-CCD, cycle and HF exchange checks. Use `0` to skip these while retaining the frequency series and mapped sums. |
| `recursion_max` | `1500` | Additional pair-count limit for ring-CCD. Use `0` to skip the recursion alone. Both limits must admit the calculation. |
| `cycle_order` | `0` | Explicit transition-cycle sums are off. For a very small test, choose 2, 3 or 4. The highest order is capped by `orders` and the work grows as $N_{ph}^m$. |

Here $N_{ph}$ is the number of active occupied spatial orbitals times the number of virtual orbitals. It counts transitions. Neither transition limit changes how many rows the main series prints. The RHF reference also supports a static particle–hole exchange analysis with the same recursion limits.

For a long series, inspect `E^(m) / rho^m` if `E^(m)` overflows or underflows. The `|ratio|` column compares the magnitudes of consecutive original terms. A calculation that ends before the first ratio above one can still be divergent. Use the spectral radius and convergence radius alongside the ratio.

Terminal help is available with `behemoth --help ring-series` and `behemoth --help frozen-core`.

## References

- **Collective electron response** · D. Bohm and D. Pines, [A Collective Description of Electron Interactions: III. Coulomb Interactions in a Degenerate Electron Gas](https://doi.org/10.1103/PhysRev.92.609), *Phys. Rev.* **92**, 609–625 (1953).
- **Molecular RPA correlation energy** · F. Furche, [Developing the random phase approximation into a practical post-Kohn–Sham correlation model](https://doi.org/10.1063/1.2977789), *J. Chem. Phys.* **129**, 114105 (2008).
- **Ring coupled-cluster formulation** · G. E. Scuseria, T. M. Henderson and D. C. Sorensen, [The ground state correlation energy of the random phase approximation from a ring coupled cluster doubles approach](https://doi.org/10.1063/1.3043729), *J. Chem. Phys.* **129**, 231101 (2008).
- **Analytical RPA gradients** · J. Rekkedal et al., [Communication: Analytic gradients in the random-phase approximation](https://doi.org/10.1063/1.4819399), *J. Chem. Phys.* **139**, 081101 (2013).

---

[All methods](../../README.md#methods) · [Input guide](../input.md) · [Basis sets](../basis.md)
