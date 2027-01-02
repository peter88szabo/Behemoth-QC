# Particle–hole RPA with exchange by adiabatic connection

> **Example inputs** &nbsp; **[Coulomb contraction](../../examples/gw/water_phrpax_acfd.inp)** · **[Antisymmetrized contraction](../../examples/gw/water_phrpax_acfd_antisymmetrized.inp)**

**[RI fitting controls](../ri-fitting.md)** · Use `ri_aux = true` or `ri_aux = false` in `@rpa`.

**[Controls and defaults](#controls-in-rpa)**

`phRPAx-ACFD` integrates the interacting particle–hole response from zero to unit coupling at fixed orbital gaps. Exchange enters the response in **both** variants. The `kernel` option changes how the response is contracted to form the energy.

| `@rpa` choice | Effect on a restricted reference |
|---|---|
| `kernel = coulomb` | The final contraction gives the triplet response zero weight. This is the default. |
| `kernel = antisymmetrized` | Both channels enter. The weights on the printed plasmon channel energies are ½ for the singlet and 3⁄2 for the triplet in the converged stable limit. |

The separate [phRPAx plasmon sum](phrpax.md) uses unit weights on those printed contributions. These definitions can therefore return different results with exactly the same orbitals.

## Coulomb contraction

```text
# Integrate the static-exchange response using the default Coulomb contraction.

nproc = 2
memory = 2048

method = HF phRPAx-ACFD
basis = def2-svp

charge = 0
multi = 1
xyz = [
  O 0.000000 0.000000 0.000000
  H 0.000000 0.000000 0.950000
  H 0.895670 0.000000 -0.316663
]

@rpa
  kernel = coulomb
  nodes = 21
end
```

## Antisymmetrized contraction

```text
# Change only the final contraction to include exchange in the energy trace.

nproc = 2
memory = 2048

method = HF phRPAx-ACFD
basis = def2-svp

charge = 0
multi = 1
xyz = [
  O 0.000000 0.000000 0.000000
  H 0.000000 0.000000 0.950000
  H 0.895670 0.000000 -0.316663
]

@rpa
  kernel = antisymmetrized
  nodes = 21
end
```

`nodes` selects the Gauss–Legendre quadrature along the coupling path. The default is 21. Increase it to check convergence. `ri_aux = true` in `@rpa` requests density fitting. With Kohn–Sham orbitals the correlation energy is added to the exchange-only energy evaluated with those orbitals.

The solver checks both endpoints and the integration nodes. An unstable channel with nonzero weight prevents a physical energy from being reported. A zero-weight triplet instability is still flagged. This method supplies single-point energies only. See [water and stretched hydrogen](../validation.md#particlehole-exchange-and-galitskiimigdal) for examples of the stability checks.

## Controls in `@rpa`

| Key | Default | What it controls |
|---|---|---|
| `kernel` | `coulomb` | Choose the final contraction. `antisymmetrized` includes exchange in this contraction and changes the energy definition. |
| `nodes` | `21` | Positive number of Gauss–Legendre points between zero and unit coupling. Increase for a more accurate coupling integral. |
| `frozen_core` | `auto` | With a valence basis, freeze the chemical core. A number keeps that many pairs frozen. `none` includes all explicit electrons. [Counts and `unfreeze(Ne)`](../frozen-core.md#unfreeze-outer-core-electrons) |
| `frozen_virtual` | `0` | Number of highest virtual orbitals excluded. Restore them in stages to check the effect of truncation. |
| `ri_aux` | `false` | Set `true` for density fitting or `false` for conventional integrals. This choice is independent of the SCF fit. |
| `aux` | Matched to the orbital basis | Override the auxiliary basis for fitted integrals. Check availability with `behemoth --list aux`. |
| `screening` | `rpa` | Coupled equations are required for both contractions. |

First compare node counts at a fixed kernel, for example 21 and 41. If the solver reports an unstable mode, inspect the coupling and spin channel. Quadrature refinement can locate the instability more precisely but cannot restore a stable response.

## References

- **Adiabatic connection and density response** · D. C. Langreth and J. P. Perdew, [The exchange-correlation energy of a metallic surface](https://doi.org/10.1016/0038-1098(75)90618-3), *Solid State Commun.* **17**, 1425–1429 (1975).
- **Exchange in the particle–hole response** · A. D. McLachlan and M. A. Ball, [Time-Dependent Hartree–Fock Theory for Molecules](https://doi.org/10.1103/RevModPhys.36.844), *Rev. Mod. Phys.* **36**, 844–855 (1964).
- **Coulomb and antisymmetrized contractions** · J. G. Ángyán, R.-F. Liu, J. Toulouse and G. Jansen, [Correlation Energy Expressions from the Adiabatic-Connection Fluctuation–Dissipation Theorem Approach](https://doi.org/10.1021/ct200501r), *J. Chem. Theory Comput.* **7**, 3116–3130 (2011).
- **Spin-flip sectors in ring coupled-cluster theory** · W. Klopper, A. M. Teale, S. Coriani, T. B. Pedersen and T. Helgaker, [Spin flipping in ring-coupled-cluster-doubles theory](https://doi.org/10.1016/j.cplett.2011.04.101), *Chem. Phys. Lett.* **510**, 147–153 (2011).

---

[All methods](../../README.md#methods) · [Input guide](../input.md) · [Basis sets](../basis.md)
