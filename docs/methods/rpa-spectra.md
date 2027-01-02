# Neutral excitation spectra from RPA

> **Example inputs** &nbsp; **[Direct RPA](../../examples/gw/water_drpa_spectrum.inp)** · **[Particle–hole exchange](../../examples/gw/water_phrpax_spectrum.inp)**

**[RI fitting controls](../ri-fitting.md)** · Use `ri_aux = true` or `ri_aux = false` in `@rpa`.

**[Controls and defaults](#spectrum-controls-in-rpa)**

The `-spectrum` suffix requests the poles of a response function. The unsuffixed [dRPA](drpa.md) and [phRPAx](phrpax.md) jobs target ground-state correlation energies.

| Response kernel | Coupled equations | Tamm–Dancoff approximation |
|---|---|---|
| Direct Coulomb | `dRPA-spectrum` | `dRPA-TDA` |
| Particle–hole interaction including static exchange | `phRPAx-spectrum` | `phRPAx-TDA` |

On a restricted reference the direct Coulomb interaction couples charge fluctuations. Static particle–hole exchange also modifies the triplet response. TDA removes excitation–de-excitation coupling in the eigenproblem. All four spectral routes are for vertical calculations.

## Direct response

```text
# Calculate the neutral direct RPA roots on a minimal-basis water reference.

nproc = 2
memory = 2048

method = HF dRPA-spectrum
basis = sto-3g

charge = 0
multi = 1
xyz = [
  O 0.000000 0.000000 0.000000
  H 0.000000 0.000000 0.950000
  H 0.895670 0.000000 -0.316663
]
```

## Include static exchange

```text
# Request the singlet and triplet spectra with particle-hole exchange.

nproc = 2
memory = 2048

method = HF phRPAx-spectrum
basis = def2-svp

charge = 0
multi = 1
xyz = [
  O 0.000000 0.000000 0.000000
  H 0.000000 0.000000 0.950000
  H 0.895670 0.000000 -0.316663
]

@rpa
  spin = both
end
```

In `@rpa` choose `spin = singlet`, `triplet` or `both` for a restricted reference. The default is singlet. An unrestricted reference gives a spin-conserving spectrum. To assess the effect of exchange alone, use the same orbital basis in both examples and compare states with matching character. The two examples as printed use different basis sizes.

## Spectrum controls in `@rpa`

| Key | Default | What it controls |
|---|---|---|
| `spin` | `singlet` | For a restricted reference select `triplet` or `both` to include triplets. The spin of the reference is still set by `multi`. |
| `frozen_core` | `auto` | With a valence basis, freeze the chemical core. A number keeps that many pairs frozen. `none` includes all explicit electrons. [Counts and `unfreeze(Ne)`](../frozen-core.md#unfreeze-outer-core-electrons) |
| `frozen_virtual` | `0` | Number of highest virtual orbitals excluded. Restore them in stages to check the effect of truncation. |
| `ri_aux` | `false` | Set `true` for density fitting or `false` for conventional integrals. This choice is independent of the SCF fit. |
| `aux` | Matched to the orbital basis | Override the auxiliary basis for fitted integrals. Check availability with `behemoth --list aux`. |
| `virtual_cutoff` | No cutoff | Remove orbitals above the specified orbital energy in eV. If `frozen_virtual` is also set, the stricter restriction wins. |

Use the method suffix in the first table to select the coupled or TDA eigenproblem. These spectra have no `roots` control in `@rpa`. Reducing the virtual space changes the response itself. Test the energies of interest against a larger space.

## References

- **Collective charge oscillations** · D. Bohm and D. Pines, [A Collective Description of Electron Interactions: III. Coulomb Interactions in a Degenerate Electron Gas](https://doi.org/10.1103/PhysRev.92.609), *Phys. Rev.* **92**, 609–625 (1953).
- **Molecular particle–hole response with exchange** · A. D. McLachlan and M. A. Ball, [Time-Dependent Hartree–Fock Theory for Molecules](https://doi.org/10.1103/RevModPhys.36.844), *Rev. Mod. Phys.* **36**, 844–855 (1964).
- **Single-excitation limit of the exchange response** · J. B. Foresman, M. Head-Gordon, J. A. Pople and M. J. Frisch, [Toward a systematic molecular orbital theory for excited states](https://doi.org/10.1021/j100180a030), *J. Phys. Chem.* **96**, 135–149 (1992).

---

[All methods](../../README.md#methods) · [Input guide](../input.md) · [Basis sets](../basis.md)
