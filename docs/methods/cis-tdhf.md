# CIS and time-dependent Hartree–Fock

> **Example inputs** &nbsp; **[Water CIS](../../examples/response/water_cis.inp)** ([XYZ](../../examples/response/water.xyz)) · **[Water TDHF](../../examples/response/water_tdhf.inp)**

**[RI fitting controls](../ri-fitting.md)** · Use `ri_aux = true` or `ri_aux = false` in `@tddft`.

**[Controls and defaults](#controls-in-tdhf)**

Configuration interaction singles (CIS) and time-dependent Hartree–Fock (TDHF) start from the same closed-shell HF orbitals and occupied-to-virtual transitions. Both jobs report vertical excitation energies at a fixed geometry.

| Method | Eigenproblem | What to compare |
|---|---|---|
| `HF CIS` | Diagonalize the singles block $A$. This is the Tamm–Dancoff approximation to TDHF. | Excitations without coupling to de-excitations |
| `HF TDHF` | Include the coupling block $B$ and the de-excitation amplitudes. | Changes in excitation energies, intensities and state ordering |

These routes provide spectra only. For a DFT reference and excited-state derivatives use the [TDDFT and TDA guide](tddft.md). For a high-spin reference with an electron spin change see [spin-flip CIS](spin-flip-cis.md).

## Four CIS roots

```text
# Calculate the first four singles excitations of water.

nproc = 2
memory = 2048

method = HF CIS
basis = def2-SVP
todo = Energy

charge = 0
multi = 1
xyz = [
  O  0.000000  0.000000  0.000000
  H  0.000000  0.000000  0.950000
  H  0.895670  0.000000 -0.316663
]

@tdhf
  roots = 4
end
```

## Repeat with excitation–de-excitation coupling

```text
# Change the response operator while keeping the water reference fixed.

nproc = 2
memory = 2048

method = HF TDHF
basis = def2-SVP
todo = Energy

charge = 0
multi = 1
xyz = [
  O  0.000000  0.000000  0.000000
  H  0.000000  0.000000  0.950000
  H  0.895670  0.000000 -0.316663
]

@tdhf
  roots = 4
end
```

Both inputs use `@tdhf`. Increase `roots` to extend the calculated energy range. Match the dominant configurations and oscillator strengths before comparing energies by root number. A change in the ordering of two roots can obscure the effect of the coupling block.

## Controls in `@tdhf`

| Keyword | Default | Values and purpose |
|---|---|---|
| `roots` | `5` | Positive number of low-lying states. Raise it to cover a wider energy interval. |
| `root` | Unset | Choose 1 through `roots` for a selected-state total energy alongside the spectrum. |
| `spin` | `singlet` | Choose `singlet` or `triplet` on closed-shell RHF. Keep `multi = 1`. |
| `solver` | `auto` | Dense through 4,000 configurations, matrix-free above that. `dense` and `davidson` force a solver. `lowmem` uses a smaller recurrence on supported CIS jobs. |
| `tolerance` | `1e-5` | Positive iterative residual threshold. Tighten it to check a close pair of transitions. |
| `ri_aux` | `false` for conventional HF | Set `true` for density fitting. Use a matching HF reference. |
| `aux` | Reference JK basis for a fit | Specify a fitting basis by name to request fitted response integrals. |

For a comparison, keep the same [HF convergence](hf.md#scf-convergence), spin and integral settings. Change only `CIS` to `TDHF`.

## References

- **Configuration interaction with singles** · J. B. Foresman, M. Head-Gordon, J. A. Pople and M. J. Frisch, [Toward a systematic molecular orbital theory for excited states](https://doi.org/10.1021/j100180a030), *J. Phys. Chem.* **96**, 135–149 (1992).
- **Time-dependent Hartree–Fock equations** · A. D. McLachlan and M. A. Ball, [Time-Dependent Hartree–Fock Theory for Molecules](https://doi.org/10.1103/RevModPhys.36.844), *Rev. Mod. Phys.* **36**, 844–855 (1964).

---

[All methods](../../README.md#methods) · [Input guide](../input.md) · [Basis sets](../basis.md)
