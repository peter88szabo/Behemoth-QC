# Complete active space configuration interaction

> **Example inputs** &nbsp; **[H₂ with RI-JK](../../examples/multireference/h2_rijk_reference_jkfit_casci.inp)** · **[Open-shell OH](../../examples/multireference/oh_rohf_casci_exact.inp)** · **[Minimal H₂](../../examples/multireference/h2_rhf_casci_minimal.inp)**

**[RI fitting controls](../ri-fitting.md)** · Use `ri_aux = true` or `ri_aux = false` in `@casci`.

**[Controls and defaults](#active-space-and-spin-in-casci)** · [CI convergence](#ci-controls-in-casci)

CASCI diagonalizes the electronic Hamiltonian for a chosen set of active electrons and **fixed** active orbitals. It includes all configurations in the selected active space and spin sector. [CASSCF](casscf.md) also varies the orbitals. A CASCI energy is therefore sensitive to the reference and the active orbital selection.

| Decision | Options |
|---|---|
| Reference | RHF, common-orbital ROHF, RKS or UKS. UHF-CASCI is unavailable. |
| Active space | `CASCI[2e,4o]` specifies two electrons in four spatial orbitals. Alternatively use `electron` and `orbital` in `@casci`. |
| Active Hamiltonian | `ri_aux = false` for conventional integrals or `ri_aux = true` for a correlation fit. The SCF setting is independent. |
| Eigensolver | `dense` for a small CI space or `davidson` for selected low roots. |

## Three roots from a fitted reference

```text
# Use the RI-JK fit for both the HF reference and the H2 active Hamiltonian.

nproc = 2
memory = 2000

method = HF-RIJK CASCI[2e, 4o]
basis = def2-SVP

charge = 0
multi = 1
xyz = [
  H 0.000000 0.000000 0.000000
  H 0.000000 0.000000 0.740848
]

@casci
  integrals = rijk
  solver = dense
  roots = 3
  leading_determinants = 8
end
```

The top-level `auxbasis` selects the fitting basis for RI or RI-JK active integrals. Omit it for automatic selection. `roots` requests the lowest states, and `leading_determinants` controls how many dominant configurations appear in the output.

## Open-shell CASCI

```text
# Treat seven active electrons in five orbitals of the OH doublet.

nproc = 2
memory = 1500

method = ROHF CASCI
basis = sto-3g

charge = 0
multi = 2
xyz = [
  O 0.000000 0.000000 0.000000
  H 0.000000 0.000000 0.970000
]

@casci
  electron = 7
  orbital = 5
  ri_aux = false
  solver = davidson
  roots = 3
  davidson_tolerance = 1.0e-9
  leading_determinants = 10
end

@scf
  max_iterations = 120
  energy_threshold = 1.0e-10
  density_threshold = 1.0e-8
end
```

`multi` specifies the reference multiplicity. For manual orbital selection use one-based indices in `active_orbitals`. Check the dominant determinants, spin and residual for each root. `davidson_tolerance` controls the iterative residual. CASCI supplies fixed-geometry energies and states only.

## Active space and spin in `@casci`

| Key | Default | What it controls |
|---|---|---|
| `electron`, `orbital` | Counts from `CASCI[Ne,Mo]` | Supply the two counts together if the method line omits them. When both forms are present their counts must agree. |
| `active_orbitals` | Frontier space for the given counts | List one-based MO numbers to select particular orbitals. Check that the selected occupations give the intended number of active electrons. |
| `spin_sector` | Inherited from the reference and the active space | Set the numbers of active alpha and beta electrons as a pair, for example `4,3`. Alternatively provide both `n_alpha` and `n_beta`. A fixed spin projection can contain several total spins. |
| `ri_aux` | `false` | Set `true` for the correlation fit. To use a JK fitting domain for the active Hamiltonian instead, select `integrals = rijk` in place of this switch. |

Set `auxbasis` **outside** the block to override automatic fitting. With `ri` the default follows the orbital basis. With `rijk` it follows `jk_basis` in `@scf`. A minimal basis such as STO-3G has no automatic RI correlation fit. Use a basis with a matching auxiliary set such as cc-pVDZ, or supply a suitable set explicitly.

For compatibility, the parser also accepts `electrons` for `electron`, `orbitals` for `orbital`, `integral_provider` for `integrals` and `n_roots` for `roots`. Use one spelling per option.

## CI controls in `@casci`

| Key | Default | What it controls |
|---|---|---|
| `solver` | `davidson` | Compute low roots iteratively. `dense` builds and diagonalizes the whole Hamiltonian and is useful for checking small spaces. |
| `roots` | `1` | Number of lowest eigenstates requested, at least one. Increase this to inspect nearby states and their spin. |
| `davidson_tolerance` | `1e-8` | Positive residual tolerance for the iterative CI eigenproblem. Lower it to converge the eigenvectors more tightly. |
| `davidson_max_iterations` | `200` | Iteration cap. Raise it when residuals are still decreasing. The dense solver ignores both Davidson limits. |
| `davidson_verbose` | `false` | Print iteration details to diagnose convergence. |
| `leading_determinants` | `5` | Number of dominant configurations shown for interpreting a state. |
| `print` | `true` | Print the detailed CASCI report. Output controls leave the CI space unchanged. |

The `@scf` settings in the open-shell example converge the reference orbitals. See the [HF guide](hf.md) for their defaults. Tightening them cannot compensate for a missing active orbital.

## References

- **Complete active space** · B. O. Roos, P. R. Taylor and P. E. M. Siegbahn, [A complete active space SCF method (CASSCF) using a density matrix formulated super-CI approach](https://doi.org/10.1016/0301-0104(80)80045-0), *Chem. Phys.* **48**, 157–173 (1980).
- **Determinant-based full CI in the active orbitals** · P. J. Knowles and N. C. Handy, [A new determinant-based full configuration interaction method](https://doi.org/10.1016/0009-2614(84)85513-X), *Chem. Phys. Lett.* **111**, 315–321 (1984).

---

[All methods](../../README.md#methods) · [Input guide](../input.md) · [Basis sets](../basis.md)
