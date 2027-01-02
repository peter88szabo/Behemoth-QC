# Multireference adiabatic connection

> **Example inputs** &nbsp; **[AC0](../../examples/multireference/n2_casscf_ac.inp)** ([XYZ](../../examples/multireference/n2_ac.xyz)) · **[ACn](../../examples/multireference/lih_casscf_acn.inp)** · **[AC1n](../../examples/multireference/lih_casscf_ac1n.inp)** · **[ffAC0](../../examples/multireference/n2_casscf_ffac0.inp)** ([XYZ](../../examples/multireference/n2_208_ac.xyz)) · **[Triplet comparison](../../examples/multireference/ch2_triplet_casscf_ac.inp)**

**[RI fitting controls](../ri-fitting.md)** · Use `ri_aux = true` or `ri_aux = false` in `@ac`.

**[Controls and defaults](#series-and-state-controls-in-ac)** · [Pair screening](#screening-of-response-pairs-in-ac)

Multireference adiabatic connection estimates the dynamic correlation missing from a [CASSCF](casscf.md) reference. It uses the reference one- and two-particle density matrices, an extended RPA response and a Dyall zeroth-order Hamiltonian. The density matrices stay fixed along the coupling path. This differs from [single-reference direct RPA](drpa-acfd.md).

| Token after CASSCF | Treatment |
|---|---|
| `AC0` | Linearize the adiabatic-connection integrand at zero coupling. |
| `ACn` | Expand the response through order $n$ and integrate each power of the coupling. |
| `AC1n` | Use the same response coefficients with the endpoint-linear weights. |
| `ffAC0` | Replace the class IIIa particle–hole contribution in AC0 by its particle–particle counterpart. The output also gives AC0 for comparison. |

If the integrand is written as $\sum_{k=1}^n c_k\lambda^k$, ACn weights $c_k$ by $1/(k+1)$ and AC1n by $1/2$. They agree at first order, which recovers AC0 within quadrature accuracy. Higher orders can change their values and convergence differently.

## Compare the two series

```text
# Generate the ACn and AC1n series on a small LiH active space.

nproc = 2
memory = 2048

method = HF CASSCF[2e,2o] ACn
basis = sto-3g

charge = 0
multi = 1
xyz = [
  Li 0 0 0
  H 0 0 1.6
]

@ac
  order = 42
end
```

Here both series pass the convergence test at order 42. The correlation contributions are −0.0008983170 Eₕ for ACn and −0.0009740024 Eₕ for AC1n. Use `order` in `@ac` for the maximum Taylor order and `order_tolerance` for the energy convergence target. Read the convergence status of each series separately. An unconverged partial sum is useful for diagnosing convergence and should be excluded from a table of converged energies.

## Change one response channel

```text
# Compare AC0 and ffAC0 for nitrogen with explicit screening tolerances.

nproc = 2
memory = 4000

method = HF CASSCF[6e,6o] ffAC0
basis = cc-pVDZ

charge = 0
multi = 1
xyz = [
  N 0.000000 0.000000 0.000000
  N 0.000000 0.000000 1.100688599
]

@casscf
  stability = off
  integrals = cholesky
  cholesky_threshold = 1e-10
end

@ac
  screening = metric
  metric_threshold = 1e-8
  verbosity = 2
  frozen_core = auto
end
```

`screening = metric` and `metric_threshold` control the metric cutoff. Tighten the threshold to test sensitivity. The nitrogen example [freezes the two 1s orbitals](../frozen-core.md) in the AC step. It disables the CASSCF stability step for this comparison. Verify orbital stability when selecting a new reference.

Combine `ffAC0 ACn` after CASSCF to request all four corrections on one reference, as in the triplet input above. Closed- and open-shell reference states are supported. These calculations return fixed-geometry correlation energies only.

## Series and state controls in `@ac`

| Key | Default | What it controls |
|---|---|---|
| `roots` | `1` | Correct the lowest N reference states separately, each with its own density matrices. Request enough states in [CASSCF](casscf.md) first. |
| `frozen_core` | `auto` | Omit pairs involving frozen orbitals. These orbitals still contribute to the reference energy and Fock operator. Set the AC core independently of CASSCF. [Counts and `unfreeze(Ne)`](../frozen-core.md#unfreeze-outer-core-electrons) |
| `order` | `10` | Maximum Taylor order for ACn and AC1n, at least 1. Order 1 checks AC0 within frequency-integration accuracy. |
| `order_tolerance` | `1e-6` hartree | Positive energy threshold for the series. Both series need at least four orders, small consecutive increments and a small estimated tail to claim convergence. |
| `frequency_points` | `18` | Positive number of Gauss–Legendre nodes for the imaginary-frequency sweep. Increase independently of `order` to distinguish quadrature error from series truncation. |
| `cholesky_threshold` | Reuse CASSCF factors or decompose exact integrals at `1e-6` | Override to build separate Cholesky factors. A tighter threshold increases the number of vectors and the memory cost. |
| `verbosity` | `1` | Choose `2` for individual response sectors, increments and partial sums. |

## Screening of response pairs in `@ac`

Here screening means discarding nearly redundant orbital pairs in the response space. Let $n_q$ and $n_p$ be per-spin occupations with $n_q$ greater than $n_p$.

| Key | Default | What it controls |
|---|---|---|
| `screening` | `gammcor` | Use the three occupation tests below. `metric` uses a single occupation difference instead. |
| `thr_sel_act` | `1e-8` | Under `gammcor`, reject active–active pairs with positive $n_p$ and relative difference $(n_q-n_p)/n_p$ below the threshold. |
| `thr_q_inact` | `1e-4` | Under `gammcor`, discard almost fully occupied pairs whose occupation sum is within this tolerance of 2. |
| `thr_q_virt` | `1e-7` | Under `gammcor`, discard nearly empty pairs whose occupation sum is at most this threshold. |
| `metric_threshold` | `1e-6` | Under `metric`, retain only pairs whose occupation difference exceeds this threshold. |

Smaller cutoffs keep more pairs, including directions with a small response metric. Compare both the retained pair count and the energy as the cutoffs change. Raising the Taylor order cannot recover a pair removed during screening.

## References

For `ffAC0`, cite the AC0 reference and the two papers on particle–hole and particle–particle duality. The class IIIa replacement distinguishes `ffAC0` from `AC0`. The [nitrogen comparison](../validation.md#reconstructing-the-nitrogen-ffac0-energy) shows how the published class energies add up.

### Response and coupling expansion

- **Multireference adiabatic connection** · K. Pernal, [Electron Correlation from the Adiabatic Connection for Multireference Wave Functions](https://doi.org/10.1103/PhysRevLett.120.013001), *Phys. Rev. Lett.* **120**, 013001 (2018).
- **Extended random-phase approximation** · K. Chatterjee and K. Pernal, [Excitation energies from extended random phase approximation employed with approximate one- and two-electron reduced density matrices](https://doi.org/10.1063/1.4766934), *J. Chem. Phys.* **137**, 204109 (2012).
- **Linearized AC0** · E. Pastorczak and K. Pernal, [Correlation Energy from the Adiabatic Connection Formalism for Complete Active Space Wave Functions](https://doi.org/10.1021/acs.jctc.8b00213), *J. Chem. Theory Comput.* **14**, 3493–3503 (2018).
- **Spinless formulation of AC0** · Y. Guo and K. Pernal, [Spinless formulation of linearized adiabatic connection approximation and its comparison with the second order N-electron valence state perturbation theory](https://doi.org/10.1039/D4FD00054D), *Faraday Discuss.* **254**, 332–358 (2024).
- **Reference states and response approximations** · K. Pernal, [Exact and approximate adiabatic connection formulae for the correlation energy in multireference ground and excited states](https://doi.org/10.1063/1.5048988), *J. Chem. Phys.* **149**, 204101 (2018).
- **Excited-state adiabatic connection** · D. Drwal, E. Pastorczak and K. Pernal, [Excited states in the adiabatic connection fluctuation-dissipation theory: Recovering missing correlation energy from the negative part of the density response spectrum](https://doi.org/10.1063/5.0046852), *J. Chem. Phys.* **154**, 164102 (2021).
- **ACn and AC1n series** · D. Drwal et al., [Efficient Adiabatic Connection Approach for Strongly Correlated Systems: Application to Singlet–Triplet Gaps of Biradicals](https://doi.org/10.1021/acs.jpclett.2c00993), *J. Phys. Chem. Lett.* **13**, 4570–4578 (2022).

### Combining particle–hole and particle–particle channels

- **ffAC0 and the class IIIa substitution, Eq. 21** · A. Tucholska, Y. Guo and K. Pernal, [Duality of Particle–Hole and Particle–Particle Theories for Strongly Correlated Electronic Systems](https://doi.org/10.1021/acs.jpclett.4c02788), *J. Phys. Chem. Lett.* **15**, 12001–12009 (2024).
- **Combined particle–hole and particle–particle formulation, Eq. 87** · A. Tucholska and K. Pernal, [Multireference Dynamic Correlation Energy from the Combined Particle–Hole and Particle–Particle Adiabatic Connection with Random Phase Approximation](https://doi.org/10.1021/acs.jctc.5c01759), *J. Chem. Theory Comput.* **22**, 912–929 (2026).
- **ffAC0 validation on nitrogen, Tables S1 and S2** · A. Tucholska, Y. Guo and K. Pernal, [Supporting information for the particle–hole and particle–particle duality study](https://doi.org/10.1021/acs.jpclett.4c02788.s001), *J. Phys. Chem. Lett.* **15** (2024).

---

[All methods](../../README.md#methods) · [Input guide](../input.md) · [Basis sets](../basis.md)
