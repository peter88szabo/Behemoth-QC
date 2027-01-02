# Galitskii–Migdal correlation energies

> **Example inputs** &nbsp; **[Direct screening](../../examples/gw/water_galmig_g0wc.inp)** · **[Static-exchange screening](../../examples/gw/water_galmig_phrpax.inp)**

**[RI fitting controls](../ri-fitting.md)** · Use `ri_aux = true` or `ri_aux = false` in `@rpa`.

**[Controls and defaults](#controls-in-gw)**

The one-shot Galitskii–Migdal calculation contracts a Green function with a correlation self-energy to estimate a ground-state energy. It is useful for comparing two models of screening at a common reference.

| Method | Screening used in the energy trace |
|---|---|
| `GalMig-G0Wc` or `GalMig` | Direct RPA |
| `GalMig-phRPAx` or `GalMig-G0Wx` | Particle–hole RPA with static exchange, as a diagnostic |

A direct ring at order $n$ has weight 1 in the one-shot trace and $1/n$ in the [ACFD energy](drpa-acfd.md). Even with the same direct response these totals need not agree. Both Galitskii–Migdal methods support single points only.

## Direct screening

```text
# Evaluate the one-shot energy trace on the RHF reference with a frozen core.

nproc = 2
memory = 2048

method = HF GalMig-G0Wc
basis = def2-svp

charge = 0
multi = 1
xyz = [
  O 0.000000 0.000000 0.000000
  H 0.000000 0.000000 0.950000
  H 0.895670 0.000000 -0.316663
]

@gw
  frozen_core = auto
end
```

## Screening with static exchange

```text
# Compare the trace constructed from the particle-hole exchange spectrum.

nproc = 2
memory = 2048

method = HF GalMig-phRPAx
basis = def2-svp

charge = 0
multi = 1
xyz = [
  O 0.000000 0.000000 0.000000
  H 0.000000 0.000000 0.950000
  H 0.895670 0.000000 -0.316663
]
```

Control the frozen space in `@gw` and keep the orbitals, basis and integral representation fixed across the comparison. A simultaneous [GW quasiparticle calculation](gw.md) retains direct RPA screening. Choosing the exchange diagnostic here changes only the energy trace.

## Controls in `@gw`

| Key | Default | What it controls |
|---|---|---|
| `frozen_core` | `auto` | With a valence basis, freeze the chemical core. A number keeps that many pairs frozen. `none` includes all explicit electrons. [Counts and `unfreeze(Ne)`](../frozen-core.md#unfreeze-outer-core-electrons) |
| `frozen_virtual` | `0` | Number of highest virtual orbitals excluded. Restore them in stages to check the effect of truncation. |
| `ri_aux` | `false` | Set `true` for density fitting or `false` for conventional integrals. This choice is independent of the SCF fit. |
| `aux` | Matched to the orbital basis | Override the auxiliary basis for fitted integrals. Check availability with `behemoth --list aux`. |
| `screening` | `rpa` | Coupled response. `tda` is an alternative for the direct trace only. `GalMig-phRPAx` requires coupling between excitations and de-excitations. |
| `eta` | `0` hartree | Nonnegative broadening of the self-energy denominators. A positive value changes the energy trace. Keep it fixed across comparisons. |

This energy is a one-shot trace. Quasiparticle root-finding and GW self-consistency tolerances do not refine it. For an accuracy check, converge the orbital space and compare exact and fitted traces at the same broadening.

## References

The original energy expression and the choice of screening are separate. `GalMig-phRPAx` uses the [static particle–hole exchange response](phrpax.md#references) in the energy trace.

- **Energy from the one-electron Green function** · V. M. Galitskii and A. B. Migdal, [Application of Quantum Field Theory Methods to the Many Body Problem](https://www.jetp.ras.ru/cgi-bin/dn/e_007_01_0096.pdf), *Sov. Phys. JETP* **7**, 96 (1958).
- **GW self-energy and screening** · L. Hedin, [New Method for Calculating the One-Particle Green's Function with Application to the Electron-Gas Problem](https://doi.org/10.1103/PhysRev.139.A796), *Phys. Rev.* **139**, A796–A823 (1965).
- **Total energies from Green functions** · F. Caruso, P. Rinke, X. Ren, A. Rubio and M. Scheffler, [Self-consistent GW: All-electron implementation with localized basis functions](https://doi.org/10.1103/PhysRevB.88.075105), *Phys. Rev. B* **88**, 075105 (2013).
- **Model-system analysis of GW correlation energies** · P.-F. Loos, P. Romaniello and J. A. Berger, [Green Functions and Self-Consistency: Insights From the Spherium Model](https://doi.org/10.1021/acs.jctc.8b00260), *J. Chem. Theory Comput.* **14**, 3071–3082 (2018).
- **Exchange in the particle–hole response** · J. G. Ángyán, R.-F. Liu, J. Toulouse and G. Jansen, [Correlation Energy Expressions from the Adiabatic-Connection Fluctuation–Dissipation Theorem Approach](https://doi.org/10.1021/ct200501r), *J. Chem. Theory Comput.* **7**, 3116–3130 (2011).

---

[All methods](../../README.md#methods) · [Input guide](../input.md) · [Basis sets](../basis.md)
