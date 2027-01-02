# TDDFT on formaldehyde

[Validation and speed tests](README.md) · [Calculation settings](protocol.md) · [Reproduce a calculation](../../validation/cc_pvdz_20270102/README.md)

Five vertical singlet excitations were calculated at the same [geometry](../../validation/cc_pvdz_20270102/geometries/formaldehyde.xyz), with cc-pVDZ and eight physical cores. The coupled TDDFT equations include excitation and de-excitation amplitudes. Behemoth used the **Davidson** solver, tolerance 10⁻⁶ and at most 150 iterations. All eight occupied and 30 virtual spatial orbitals were available.

Energies are compared in order within the singlet sector. Oscillator strengths provide a second check on the assignments. The reported difference is each program minus Behemoth. The mean absolute difference is over the same five roots. These comparisons test consistency between implementations. They do not measure error against experiment.

The fitted PBE0 comparison uses def2-universal-jkfit in each program.

For the fitted PBE0 comparison PySCF was started with a larger trial space to obtain the same five low roots. The original, exact inputs are in the [run catalog](../../validation/cc_pvdz_20270102/jobs.csv).

## TD-PBE0

The wall time includes SCF and five roots. The Davidson count is the number of Behemoth iterations. Max Δf is the largest absolute oscillator-strength difference.

| Program | J/K | SCF cycles | XC points | Davidson | Wall (s) | Mean abs. Δ (meV) | Max abs. Δ (meV) | Max Δf |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | conventional | 11 | 90,391 | 10 | 1.135 | ref. | ref. | ref. |
| PySCF | conventional | 11 | 90,600 | — | 8.277 | 0.00085 | 0.00137 | 3.64e-8 |
| Psi4 | conventional | 10 | 86,916 | — | 3.800 | 0.00066 | 0.00146 | 4.07e-8 |

**Excitation energy** · TD-PBE0 · eV. Values are grouped by singlet root.

| State | Behemoth | PySCF | Psi4 |
| :--- | ---: | ---: | ---: |
| S1 | 3.971522 | 3.971522 | 3.971522 |
| S2 | 8.361646 | 8.361645 | 8.361646 |
| S3 | 9.162127 | 9.162126 | 9.162127 |
| S4 | 9.633396 | 9.633395 | 9.633395 |
| S5 | 10.385006 | 10.385004 | 10.385004 |

**Oscillator strength** · TD-PBE0 · dimensionless. Values are grouped by singlet root.

| State | Behemoth | PySCF | Psi4 |
| :--- | ---: | ---: | ---: |
| S1 | 0.0000000 | 1.79e-26 | 7.00e-31 |
| S2 | 0.1265722 | 0.1265722 | 0.1265723 |
| S3 | 0.0008519 | 0.0008519 | 0.0008519 |
| S4 | 0.0064572 | 0.0064572 | 0.0064572 |
| S5 | 0.0000000 | 8.57e-26 | 4.02e-27 |

## TD-PBE0 with fitted J/K

The wall time includes SCF and five roots. The Davidson count is the number of Behemoth iterations. Max Δf is the largest absolute oscillator-strength difference.

| Program | J/K | SCF cycles | XC points | Davidson | Wall (s) | Mean abs. Δ (meV) | Max abs. Δ (meV) | Max Δf |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | RI-JK | 10 | 90,391 | 10 | 1.129 | ref. | ref. | ref. |
| PySCF | RI-JK | 11 | 90,600 | — | 7.888 | 0.00085 | 0.00137 | 3.64e-8 |
| Psi4 | RI-JK | 10 | 86,916 | — | 3.441 | 0.00066 | 0.00146 | 4.08e-8 |

**Excitation energy** · TD-PBE0 with fitted J/K · eV. Values are grouped by singlet root.

| State | Behemoth | PySCF | Psi4 |
| :--- | ---: | ---: | ---: |
| S1 | 3.971523 | 3.971523 | 3.971523 |
| S2 | 8.362123 | 8.362122 | 8.362123 |
| S3 | 9.162270 | 9.162269 | 9.162270 |
| S4 | 9.633764 | 9.633763 | 9.633764 |
| S5 | 10.385156 | 10.385155 | 10.385155 |

**Oscillator strength** · TD-PBE0 with fitted J/K · dimensionless. Values are grouped by singlet root.

| State | Behemoth | PySCF | Psi4 |
| :--- | ---: | ---: | ---: |
| S1 | 0.0000000 | 2.34e-27 | 1.08e-27 |
| S2 | 0.1265659 | 0.1265659 | 0.1265659 |
| S3 | 0.0008520 | 0.0008520 | 0.0008520 |
| S4 | 0.0064770 | 0.0064770 | 0.0064770 |
| S5 | 0.0000000 | 8.34e-29 | 1.38e-26 |

## TD-ωB97X

The wall time includes SCF and five roots. The Davidson count is the number of Behemoth iterations. Max Δf is the largest absolute oscillator-strength difference.

| Program | J/K | SCF cycles | XC points | Davidson | Wall (s) | Mean abs. Δ (meV) | Max abs. Δ (meV) | Max Δf |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | conventional | 12 | 90,391 | 9 | 1.132 | ref. | ref. | ref. |
| PySCF | conventional | 12 | 90,600 | — | 9.597 | 0.00086 | 0.00136 | 5.74e-8 |
| Psi4 | conventional | 10 | 86,916 | — | 4.293 | 0.08860 | 0.29944 | 0.000004 |

**Excitation energy** · TD-ωB97X · eV. Values are grouped by singlet root.

| State | Behemoth | PySCF | Psi4 |
| :--- | ---: | ---: | ---: |
| S1 | 3.979385 | 3.979385 | 3.979389 |
| S2 | 8.848863 | 8.848863 | 8.848813 |
| S3 | 9.242337 | 9.242336 | 9.242038 |
| S4 | 9.823855 | 9.823854 | 9.823805 |
| S5 | 10.522726 | 10.522724 | 10.522766 |

**Oscillator strength** · TD-ωB97X · dimensionless. Values are grouped by singlet root.

| State | Behemoth | PySCF | Psi4 |
| :--- | ---: | ---: | ---: |
| S1 | 0.0000000 | 1.28e-26 | 2.46e-31 |
| S2 | 0.1390986 | 0.1390987 | 0.1390957 |
| S3 | 0.0008753 | 0.0008753 | 0.0008758 |
| S4 | 0.0423683 | 0.0423683 | 0.0423642 |
| S5 | 0.0000000 | 2.88e-26 | 1.68e-28 |

## Effect of a finer ωB97X grid

Only the quadrature changes in this check. Compare the maximum absolute difference over five roots on each grid with Behemoth on the corresponding grid.

| Program | Radial | Angular | XC points | Timed max (meV) | Finer max (meV) | Finer max Δf |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 150 | 590 | 353,234 | ref. | ref. | ref. |
| PySCF | 150 | 590 | 354,000 | 0.00136 | 0.00136 | 5.74e-8 |
| Psi4 | 150 | 590 | 337,255 | 0.29944 | 0.00185 | 7.28e-8 |

The largest differences decrease with grid refinement. [Ground-state grid checks](grids.md) give the reported quadrature sizes and the corresponding nuclear-gradient differences.

**Source tables** · [SCF cycles, Davidson iterations and timings](data/tddft.csv) · [Transition energies and strengths](data/tddft_roots.csv) · [Refined-grid roots](data/tddft_fine.csv)
