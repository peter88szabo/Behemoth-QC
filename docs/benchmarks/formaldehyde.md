# Formaldehyde · cc-pVDZ · eight cores

[Validation and speed tests](README.md) · [Calculation settings](protocol.md) · [Reproduce a calculation](../../validation/cc_pvdz_20270102/README.md)

These earlier measurements on four atoms, 16 electrons and 38 spherical basis functions provide a small-system check. Startup and file handling can dominate such short jobs.

[Cartesian coordinates](../../validation/cc_pvdz_20270102/geometries/formaldehyde.xyz) · [Integral and Fock timings](timers.md#formaldehyde) · [Grid checks](grids.md) · [SCF scaling](scaling.md)

**Reading the tables.** Each completed calculation starts in a fresh directory. SCF, correlation and gradient times are in seconds. **Wall** is the independently measured time from launch to exit, including the reference calculation. Cycles count iterations reported by the SCF solver. The [timing definitions](protocol.md#timers) explain why individual counters can overlap.

ΔE is the program’s total energy minus Behemoth’s in µEₕ. Max Δg and RMS Δg are the largest absolute and root-mean-square differences over all 12 Cartesian gradient components in µEₕ/bohr. “ref.” identifies the value used for subtraction. A dash means no quantity was measured.

## RHF

Each run builds the RHF reference from four-centre integrals. Wall time includes startup and all SCF iterations.

| Program | SCF build | Cycles | Energy (Eₕ) | ΔE (µEₕ) | SCF (s) | **Wall (s)** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Behemoth | conventional | 13 | -113.8759916468 | ref. | 0.038 | **0.055** |
| PySCF | conventional | 14 | -113.8759916387 | +0.0081 | 0.350 | **1.109** |
| Psi4 | conventional | 11 | -113.8759916387 | +0.0081 | 0.949 | **1.952** |

## RHF with fitted J/K

The SCF uses a fitted Coulomb and exchange treatment.

| Program | SCF build | Cycles | Energy (Eₕ) | ΔE (µEₕ) | SCF (s) | **Wall (s)** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Behemoth | RI-JK | 13 | -113.8759280253 | ref. | 0.038 | **0.056** |
| PySCF | RI-JK | 14 | -113.8759280173 | +0.0080 | 0.186 | **0.875** |
| Psi4 | RI-JK | 11 | -113.8759280172 | +0.0081 | 0.851 | **1.862** |

## MP2 on RHF

Both RHF and MP2 use conventional integrals. Two occupied orbitals stay frozen in the correlation step.

| Program | SCF build | Cycles | Energy (Eₕ) | ΔE (µEₕ) | SCF (s) | Corr. (s) | **Wall (s)** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | conventional | 13 | -114.1927306524 | ref. | 0.035 | 0.003 | **0.056** |
| PySCF | conventional | 14 | -114.1927306583 | -0.0059 | 0.142 | 0.004 | **0.893** |
| Psi4 | conventional | 11 | -114.1927306581 | -0.0057 | 0.971 | 0.317 | **2.306** |

Separating the SCF and correlation terms shows where the total energy differences arise. Both differences use Behemoth in this table as the reference.

| Program | Reference (Eₕ) | Correlation (Eₕ) | Δ reference (µEₕ) | Δ correlation (µEₕ) |
| :--- | ---: | ---: | ---: | ---: |
| Behemoth | -113.8759916468 | -0.3167390056 | ref. | ref. |
| PySCF | -113.8759916387 | -0.3167390196 | +0.0081 | -0.0140 |
| Psi4 | -113.8759916387 | -0.3167390194 | +0.0081 | -0.0138 |

## RI-MP2 on RHF

RHF uses conventional integrals. Only the MP2 step uses the cc-pVDZ correlation fit. Two occupied orbitals stay frozen.

| Program | SCF build | Cycles | Energy (Eₕ) | ΔE (µEₕ) | SCF (s) | Corr. (s) | **Wall (s)** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | conventional | 13 | -114.1927426489 | ref. | 0.040 | 0.009 | **0.067** |
| PySCF | conventional | 14 | -114.1927426548 | -0.0059 | 0.088 | 0.009 | **0.828** |
| Psi4 | conventional | 11 | -114.1927426545 | -0.0056 | 0.991 | 0.156 | **2.159** |

Separating the SCF and correlation terms shows where the total energy differences arise. Both differences use Behemoth in this table as the reference.

| Program | Reference (Eₕ) | Correlation (Eₕ) | Δ reference (µEₕ) | Δ correlation (µEₕ) |
| :--- | ---: | ---: | ---: | ---: |
| Behemoth | -113.8759916468 | -0.3167510021 | ref. | ref. |
| PySCF | -113.8759916387 | -0.3167510160 | +0.0081 | -0.0139 |
| Psi4 | -113.8759916387 | -0.3167510158 | +0.0081 | -0.0137 |

## RI-CCSD(T) on RHF

The runs start from conventional RHF. The CCSD and perturbative triples terms use the cc-pVDZ correlation fit. Two occupied orbitals stay frozen.

| Program | SCF build | Cycles | Energy (Eₕ) | ΔE (µEₕ) | SCF (s) | Corr. (s) | **Wall (s)** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | conventional | 13 | -114.2186479913 | ref. | 0.040 | 0.091 | **0.160** |
| PySCF | conventional | 14 | -114.2186480176 | -0.0263 | 0.088 | 1.693 | **2.526** |
| Psi4 | conventional | 11 | -114.2186480200 | -0.0287 | 0.963 | 0.516 | **2.516** |

Separating the SCF and correlation terms shows where the total energy differences arise. Both differences use Behemoth in this table as the reference.

| Program | Reference (Eₕ) | Correlation (Eₕ) | Δ reference (µEₕ) | Δ correlation (µEₕ) |
| :--- | ---: | ---: | ---: | ---: |
| Behemoth | -113.8759916468 | -0.3426563445 | ref. | ref. |
| PySCF | -113.8759916387 | -0.3426563788 | +0.0081 | -0.0343 |
| Psi4 | -113.8759916387 | -0.3426563813 | +0.0081 | -0.0368 |

The [CCSD and triples contributions](data/ccsd_parts.csv) are checked separately. The CCSD column includes RHF. The triples time is part of the correlation time above. Δ values are relative to Behemoth.

| Program | CCSD cycles | CCSD (Eₕ) | ΔCCSD (µEₕ) | (T) (Eₕ) | Δ(T) (µEₕ) | (T) (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 12 | -114.2087216368 | ref. | -0.0099263545 | ref. | 0.006 |
| PySCF | 14 | -114.2087216583 | -0.0215 | -0.0099263593 | -0.0048 | 0.080 |
| Psi4 | 14 | -114.2087216605 | -0.0237 | -0.0099263595 | -0.0050 | 0.032 |

## PBE0

The SCF uses conventional Coulomb and exchange integrals. The timed calculation includes the analytical nuclear gradient.

| Program | SCF build | Cycles | Energy (Eₕ) | ΔE (µEₕ) | SCF (s) | Grad. (s) | **Wall (s)** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | conventional | 11 | -114.3764699762 | ref. | 0.213 | 0.108 | **0.353** |
| PySCF | conventional | 11 | -114.3764699778 | -0.0016 | 0.804 | 0.470 | **2.018** |
| Psi4 | conventional | 10 | -114.3764698673 | +0.1089 | 1.160 | 0.350 | **2.571** |

The SCF grid and gradient check use the same run as the energy above, where available. Counts are the grid sizes reported by each program after its own point selection.

| Program | Radial | Angular | XC points | Max Δg (µEₕ/bohr) | RMS Δg (µEₕ/bohr) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 75 | 302 | 90,391 | ref. | ref. |
| PySCF | 75 | 302 | 90,600 | 0.1574 | 0.0577 |
| Psi4 | 75 | 302 | 86,916 | 12.1964 | 4.6495 |

## PBE0 with fitted J/K

The SCF uses fitting. The timed calculation includes the analytical nuclear gradient.

| Program | SCF build | Cycles | Energy (Eₕ) | ΔE (µEₕ) | SCF (s) | Grad. (s) | **Wall (s)** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | RI-JK | 10 | -114.3764838502 | ref. | 0.223 | 0.079 | **0.334** |
| PySCF | RI-JK | 11 | -114.3764838518 | -0.0016 | 0.855 | 0.286 | **1.810** |
| Psi4 | RI-JK | 10 | -114.3764837414 | +0.1088 | 1.091 | 0.232 | **2.361** |

The SCF grid and gradient check use the same run as the energy above, where available. Counts are the grid sizes reported by each program after its own point selection.

| Program | Radial | Angular | XC points | Max Δg (µEₕ/bohr) | RMS Δg (µEₕ/bohr) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 75 | 302 | 90,391 | ref. | ref. |
| PySCF | 75 | 302 | 90,600 | 0.1572 | 0.0577 |
| Psi4 | 75 | 302 | 86,916 | 12.1892 | 4.6473 |

## ωB97X

The SCF uses conventional Coulomb and exchange integrals. The timed calculation includes the analytical nuclear gradient.

| Program | SCF build | Cycles | Energy (Eₕ) | ΔE (µEₕ) | SCF (s) | Grad. (s) | **Wall (s)** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | conventional | 12 | -114.4743193301 | ref. | 0.268 | 4.268 | **4.568** |
| PySCF | conventional | 12 | -114.4743193316 | -0.0015 | 1.509 | 0.722 | **2.967** |
| Psi4 | conventional | 10 | -114.4743184741 | +0.8560 | 1.559 | 0.688 | **3.289** |

The SCF grid and gradient check use the same run as the energy above, where available. Counts are the grid sizes reported by each program after its own point selection.

| Program | Radial | Angular | XC points | Max Δg (µEₕ/bohr) | RMS Δg (µEₕ/bohr) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 75 | 302 | 90,391 | ref. | ref. |
| PySCF | 75 | 302 | 90,600 | 0.1580 | 0.0579 |
| Psi4 | 75 | 302 | 86,916 | 341.0281 | 100.4582 |

## ωB97X with fitted J/K

The SCF uses fitting. The timed calculation includes the analytical nuclear gradient.

| Program | SCF build | Cycles | Energy (Eₕ) | ΔE (µEₕ) | SCF (s) | Grad. (s) | **Wall (s)** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | RI-JK | 12 | -114.4743432197 | ref. | 0.345 | 0.297 | **0.673** |
| PySCF | RI-JK | 12 | -114.4743432126 | +0.0071 | 0.966 | 0.319 | **1.984** |
| Psi4 | RI-JK | 10 | -114.4743427950 | +0.4247 | 1.144 | 0.451 | **2.656** |

The SCF grid and gradient check use the same run as the energy above, where available. Counts are the grid sizes reported by each program after its own point selection.

| Program | Radial | Angular | XC points | Max Δg (µEₕ/bohr) | RMS Δg (µEₕ/bohr) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 75 | 302 | 90,391 | ref. | ref. |
| PySCF | 75 | 302 | 90,600 | 0.1728 | 0.0634 |
| Psi4 | 75 | 302 | 86,916 | 346.3905 | 102.4292 |

## Effect of fitting in Behemoth

Each row changes one fitting choice and reports the total energy change, after minus before. The DFT comparisons require analytical gradients in both runs. The other rows measure energies.

| Change | Cycles | Before (s) | After (s) | Wall speedup | ΔE (µEₕ) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| RHF → RI-JK RHF | 13 → 13 | 0.055 | 0.056 | 0.99× | +63.622 |
| MP2 → RI-MP2 on RHF | 13 → 13 | 0.056 | 0.067 | 0.83× | -11.996 |
| PBE0, fit J/K | 11 → 10 | 0.353 | 0.334 | 1.05× | -13.874 |
| ωB97X, fit J/K | 12 → 12 | 4.568 | 0.673 | 6.79× | -23.890 |

## Small-system PBE0 scaling

These earlier formaldehyde timings include the analytical PBE0 gradient and RI-JK reference. Cycles are given for 1 / 4 / 8 physical cores. The main [scaling comparison](scaling.md) uses phenylalanine.

| Program | Cycles | 1 core (s) | 4 cores (s) | 8 cores (s) | 1→8 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Behemoth | 10 / 10 / 10 | 1.356 | 0.480 | 0.334 | 4.05× |
| PySCF | 11 / 11 / 11 | 3.535 | 1.897 | 1.810 | 1.95× |
| Psi4 | 10 / 10 / 10 | 3.853 | 2.388 | 2.361 | 1.63× |

For excitation energies see the [five-root TDDFT comparison](tddft.md) and [GW–BSE comparison](bse.md).

**Source tables** · [All energies, timings and spin diagnostics](data/ground.csv) · [All Cartesian gradient components](data/gradients.csv) · [Integration grids](data/grids.csv)
