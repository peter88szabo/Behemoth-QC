# Additional orbital and fitting basis sets

`behemoth --list basis` lists orbital bases. `behemoth --list aux` lists the available fitting bases. Use `basis = cc-pVTZ-unc` for the uncontracted orbital set with one unit-coefficient shell per distinct primitive. Set `jk_basis` inside `@scf` for Coulomb and exchange fitting. Set `auxbasis` at the top level for the separate perturbative correlation fit.

**[Frozen core versus all-electron correlation](frozen-core.md)** explains which orbital bases describe core correlation and how automatic freezing works.

| Input family | Cardinal numbers | Intended use | Source |
|---|---|---|---|
| `aug-cc-pVXZ-rifit` | D, T, Q, 5 | Diffuse correlation fit | Embedded |
| `aug-cc-pwCVXZ-ri_mrcc` | D, T, Q, 5 | Weighted core–valence fit | Embedded, plus local Li, Na and Mg records |
| `cc-pCVXZ-F12-ri_mrcc` | D, T, Q | Correlation fit | Embedded |
| `cc-pVXZ-ri_mrcc` | D, T, Q, 5 | Correlation fit | Embedded |
| `cc-pVXZ-ri-jk_mrcc` | D, T, Q, 5 | Coulomb and exchange fit | Embedded |
| `cc-pVXZ-ri-jk-dual_mrcc` | T, Q | Dual Coulomb and exchange fit for H, C, N, O, F, P, S and Cl | Local |

In the table replace X with one cardinal number, for example `jk_basis = cc-pVTZ-ri-jk_mrcc` in `@scf`. The suffix preserves existing input names. The embedded tables use the [Basis Set Exchange](https://www.basissetexchange.org/) data and its [distribution notice](../LICENSES/BASIS-SET-EXCHANGE.txt). Each auxiliary file records the exact source URL, version and SHA-256 of the JSON record. The D and augmented D correlation profiles use version 0. The JK double-zeta profile removes the highest angular momentum on each element of the triple-zeta JK set. The correlation profiles retain the selected element coverage, shell order and decimal precision of the corresponding published fits. The F12 labels identify fitting data only.

For the two dual sets or the extra core–valence entries, point the process to the `BASIS` directory of your own MRCC installation before starting it.

```sh
export BEHEMOTH_MRCC_BASIS=/path/to/MRCC/BASIS
behemoth --list aux
```

The native reader expands the local general contractions in memory. It keeps both the source installation and the embedded data read-only. No external program runs. The local extensions require complete records for the elements listed above. An unavailable extension leaves the embedded records usable. If an explicit fit needs a missing record, the calculation stops before SCF. The library caches each resolved profile for the lifetime of the process. Set the environment variable before launching the program and leave it unset for the embedded catalogue alone.

## References

For a calculation using fitted integrals, cite both the orbital and the auxiliary basis sets. The sources below cover the principal families in this guide.

- **Basis Set Exchange** · B. P. Pritchard, D. Altarawy, B. Didier, T. D. Gibson and T. L. Windus, [New Basis Set Exchange: An Open, Up-to-Date Resource for the Molecular Sciences Community](https://doi.org/10.1021/acs.jcim.9b00725), *J. Chem. Inf. Model.* **59**, 4814–4820 (2019).
- **Correlation-consistent valence bases** · T. H. Dunning Jr., [Gaussian basis sets for use in correlated molecular calculations. I. The atoms boron through neon and hydrogen](https://doi.org/10.1063/1.456153), *J. Chem. Phys.* **90**, 1007–1023 (1989).
- **Karlsruhe def2 orbital bases** · F. Weigend and R. Ahlrichs, [Balanced basis sets of split valence, triple zeta valence and quadruple zeta valence quality for H to Rn: Design and assessment of accuracy](https://doi.org/10.1039/B508541A), *Phys. Chem. Chem. Phys.* **7**, 3297 (2005).
- **Coulomb fitting** · F. Weigend, [Accurate Coulomb-fitting basis sets for H to Rn](https://doi.org/10.1039/B515623H), *Phys. Chem. Chem. Phys.* **8**, 1057 (2006).
- **Exchange fitting** · F. Weigend, [Hartree–Fock exchange fitting basis sets for H to Rn](https://doi.org/10.1002/jcc.20702), *J. Comput. Chem.* **29**, 167–175 (2008).
- **Core–valence orbital bases** · D. E. Woon and T. H. Dunning Jr., [Gaussian basis sets for use in correlated molecular calculations. V. Core-valence basis sets for boron through neon](https://doi.org/10.1063/1.470645), *J. Chem. Phys.* **103**, 4572–4585 (1995).
- **Weighted core–valence orbital bases** · K. A. Peterson and T. H. Dunning Jr., [Accurate correlation consistent basis sets for molecular core–valence correlation effects: The second row atoms Al–Ar, and the first row atoms B–Ne revisited](https://doi.org/10.1063/1.1520138), *J. Chem. Phys.* **117**, 10548–10560 (2002).
