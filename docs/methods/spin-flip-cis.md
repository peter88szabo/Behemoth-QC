# Spin-flip CIS

> **Example inputs** &nbsp; **[Triplet methylene reference](../../examples/excited_states/ch2_spin_flip.inp)**

**[Controls and defaults](#controls)** · [Reading the state table](#reading-the-state-table)

Spin-flip CIS (SF-TDA on UHF) starts from a high-spin determinant. Each configuration moves one electron from an occupied α orbital to a virtual β orbital. This generates lower-$M_S$ states that can be difficult to represent as ordinary single excitations of a closed-shell determinant.

## Methylene

```text
# Use the high-spin triplet as the reference for three spin-flipped states.

nproc = 2
memory = 2048

method = UHF SF-TDA
basis = def2-SVP

charge = 0
multi = 3
xyz = [
  C 0 0 0
  H 0 0.991 0.417
  H 0 -0.990 0.415
]

@tddft
  roots = 3
end
```

`multi = 3` sets the high-spin **reference**. The spin flip changes $M_S$ from 1 to 0. Use `roots` in `@tddft` to set the number of spin-flipped states. The starting determinant is outside the list of final states.

## Reading the state table

| Column | Meaning |
|---|---|
| `E - E(ref)` | Signed energy relative to the high-spin determinant. A negative value can be expected for a lower-lying state. |
| `Total` | Energy of the spin-flipped state |
| `E - E(1)` | Excitation energy relative to the lowest spin-flipped state. Use this column for gaps within the spectrum. |
| `<S^2>` and `Mult` | Spin expectation and assigned multiplicity. Check for spin mixing before assigning singlets or triplets. |

The spin-flip driver provides vertical spectra only. Ordinary [CIS and TDHF](cis-tdhf.md) conserve the spin projection. Setting `spin = triplet` for a closed-shell [TDDFT](tddft.md) calculation also describes a different reference and excitation space.

## Controls

| Location | Keyword | Default | Values and purpose |
|---|---|---|---|
| Top level | `multi` | 1 for a generic input | Set a high-spin multiplicity explicitly. Use 3 for the triplet reference above. |
| `@tddft` | `roots` | `5` | Positive number of spin-flipped states. Increase it to include other spin partners. |
| Top level | `memory` | 1,024 MB for this response when omitted | Workspace budget for the spin-flip matrix. Fewer requested roots reduce the output but the solver still builds the matrix. |
| `@scf` | `energy_threshold`, `density_threshold`, `gradient_threshold` | `1e-10` Eₕ, `1e-8`, `1e-9` | Test the accuracy of the UHF reference before assigning small splittings. |

The spin-flip driver passes the root count and memory budget to its diagonalization. The ordinary TDDFT Davidson settings do not tune this step. For a questionable high-spin determinant, check the orbital occupations and [UHF stability](hf.md#scf-convergence).

## References

- **High-spin spin-flip framework** · A. I. Krylov, [Size-consistent wave functions for bond-breaking: the equation-of-motion spin-flip model](https://doi.org/10.1016/S0009-2614(01)00287-1), *Chem. Phys. Lett.* **338**, 375–384 (2001).
- **Variational spin-flip configuration interaction** · A. I. Krylov, [Spin-flip configuration interaction: an electronic structure model that is both variational and size-consistent](https://doi.org/10.1016/S0009-2614(01)01316-1), *Chem. Phys. Lett.* **350**, 522–530 (2001).

---

[All methods](../../README.md#methods) · [Input guide](../input.md) · [Basis sets](../basis.md)
