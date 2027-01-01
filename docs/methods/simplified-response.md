# Simplified spectra with sTDA and sTDDFT

> **Example inputs** &nbsp; **[PBE0 sTDA](../../examples/extended/water_pbe0_stda.inp)** · **[PBE0 sTDDFT](../../examples/extended/water_pbe0_stddft.inp)** · **[GFN1 orbitals](../../examples/extended/water_gfn1_stda.inp)** · **[TASI orbitals](../../examples/extended/water_tasi_stda.inp)**

**[Controls and defaults](#spectrum-controls-in-stda)** · [Interaction parameters](#interaction-parameters-for-rks-and-uks)

The simplified methods approximate the interactions between orbital transitions to reduce the cost of a **vertical spectrum**. sTDA retains only excitations. sTDDFT couples excitations to de-excitations. Both use a simplified interaction, which distinguishes them from [ordinary TDDFT and TDA](tddft.md). These spectrum drivers do not supply excited-state gradients or Hessians.

## Compare the two models on identical orbitals

```text
# Solve the simplified excitation problem for three roots on PBE0 orbitals.

nproc = 2
memory = 2048

method = RKS PBE0 NoRIJK sTDA
basis = def2-SVP

charge = 0
multi = 1
xyz = [
  O 0.000000 0.000000 0.000000
  H 0.000000 0.000000 0.950000
  H 0.895670 0.000000 -0.316663
]

@stda
  roots = 3
end
```

```text
# Retain the de-excitation coupling while using the same PBE0 reference.

nproc = 2
memory = 2048

method = RKS PBE0 NoRIJK sTDDFT
basis = def2-SVP

charge = 0
multi = 1
xyz = [
  O 0.000000 0.000000 0.000000
  H 0.000000 0.000000 0.950000
  H 0.895670 0.000000 -0.316663
]

@stda
  roots = 3
end
```

Both inputs use `@stda`. Set `roots` there to change the number of states. Compare the state character as well as the ordered excitation energies when measuring the effect of the coupling block.

## Other orbital sources

| Method line | Setting |
|---|---|
| `xTB sTDA` | Set `orbitals = gfn1` in `@stda` for the built-in [GFN1-xTB](gfn1-xtb.md) route. |
| `TASI sTDA` | Use the built-in [TASI](tasi.md) valence orbitals. |

These built-in sources need no external basis file. The original sTDA-xTB orbital generator is a separate choice and needs an external `xtb4stda` executable. If it is outside the search path, set `BEHEMOTH_XTB4STDA` to its location.

## Spectrum controls in `@stda`

| Key | Default | What it controls |
|---|---|---|
| `roots` | `5` | Number of low excitations requested. Use the same count to compare sTDA and sTDDFT. |
| `emax` | `10` eV | Positive spectral range for selecting transition configurations. Raise this separately from `roots` to check convergence of a band. |
| `chemical_labels` | `false` | Add chemical assignments for the DFT response analysis. Inspect mixed configurations before assigning a state. |
| `orbitals` | `original` for `xTB sTDA` | Select external xTB4sTDA orbitals, `gfn1` for internal GFN1-xTB, or `tasi` for internal TASI. With RKS or UKS the converged DFT orbitals are used directly. Omit this setting on those references. |
| `xtb4stda_executable` | Environment or executable search path | Path to the external orbital generator for `orbitals = original`. Set this only when using that generator. |

## Interaction parameters for RKS and UKS

These `@stda` controls define the simplified interaction. Changing the damping model can shift the excitation energies even with identical orbitals and a converged configuration space.

| Key | Default | What it controls |
|---|---|---|
| `damping` | `global-hybrid` | Derive the damping exponents from the exact exchange fraction. `stda-xtb` uses the pair 4 and 2 and enables the local diagonal correction. `custom` requires both exponents below. |
| `yj` | $0.200 + 1.830 a_x$ | Positive Coulomb damping exponent, with $a_x$ the exact exchange fraction of the reference. |
| `yk` | $1.420 + 0.480 a_x$ | Positive exchange damping exponent. Supply `yj` and `yk` together. |

For PBE0, $a_x=0.25$ gives `yj = 0.6575` and `yk = 1.54`. The program computes these values automatically. To reproduce a different parameterization, set `damping = custom` and give both numbers. The [DFT guide](dft.md) covers the orbital grid and SCF accuracy.

## References

- **Simplified Tamm–Dancoff approximation** · S. Grimme, [A simplified Tamm-Dancoff density functional approach for the electronic excitation spectra of very large molecules](https://doi.org/10.1063/1.4811331), *J. Chem. Phys.* **138**, 244104 (2013).
- **Simplified TDDFT** · C. Bannwarth and S. Grimme, [A simplified time-dependent density functional theory approach for electronic ultraviolet and circular dichroism spectra of very large molecules](https://doi.org/10.1016/j.comptc.2014.02.023), *Comput. Theor. Chem.* **1040-1041**, 45–53 (2014).
- **xTB4sTDA orbitals and excitation energies** · S. Grimme and C. Bannwarth, [Ultra-fast computation of electronic spectra for large systems by tight-binding based simplified Tamm-Dancoff approximation (sTDA-xTB)](https://doi.org/10.1063/1.4959605), *J. Chem. Phys.* **145**, 054103 (2016).

---

[All methods](../../README.md#methods) · [Input guide](../input.md) · [Basis sets](../basis.md)
