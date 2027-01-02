# Phenylalanine · cc-pVDZ · eight cores

[Validation and speed tests](README.md) · [Calculation settings](protocol.md) · [Reproduce a calculation](../../validation/cc_pvdz_20270102/README.md)

Neutral phenylalanine is the main timing system. It has 23 atoms, 88 electrons and 223 spherical basis functions. All calculations use the same fixed geometry.

[Cartesian coordinates](../../validation/cc_pvdz_20270102/geometries/phenylalanine.xyz) · [Integral and Fock timings](timers.md#phenylalanine) · [Grid checks](grids.md) · [SCF scaling](scaling.md) · [B2PLYP energies and gradient timings with each code’s default grid](README.md#b2plyp-on-phenylalanine)

**Reading the tables.** Each completed calculation starts from a fresh SCF guess. SCF, correlation and gradient times are in seconds. **Wall** is the independently measured time from launch to exit, including the reference calculation. Cycles count iterations reported by the SCF solver. The [timing definitions](protocol.md#timers) explain why individual counters can overlap.

ΔE is the program’s total energy minus Behemoth’s in µEₕ. Max Δg and RMS Δg are the largest absolute and root-mean-square differences over all 69 Cartesian gradient components in µEₕ/bohr. “ref.” identifies the value used for subtraction. A dash means no quantity was measured.

## RHF

Each run builds the RHF reference from four-centre integrals. Wall time includes startup and all SCF iterations.

| Program | SCF build | Cycles | Energy (Eₕ) | ΔE (µEₕ) | SCF (s) | **Wall (s)** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Behemoth | conventional | 17 | -551.4487145894 | ref. | 8.463 | **8.988** |
| PySCF | conventional | 21 | -551.4487145578 | +0.0316 | 7.900 | **8.663** |
| Psi4 | conventional | 13 | -551.4487145575 | +0.0319 | 32.902 | **33.933** |

## RHF with fitted J/K

The SCF uses a fitted Coulomb and exchange treatment.

| Program | SCF build | Cycles | Energy (Eₕ) | ΔE (µEₕ) | SCF (s) | **Wall (s)** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Behemoth | RI-JK | 21 | -551.4484413557 | ref. | 3.077 | **3.398** |
| PySCF | RI-JK | 21 | -551.4484413240 | +0.0317 | 4.755 | **5.434** |
| Psi4 | RI-JK | 13 | -551.4484413200 | +0.0357 | 5.776 | **6.799** |

## MP2 on RHF

Both RHF and MP2 use conventional integrals. Twelve occupied orbitals stay frozen in the correlation step.

| Program | SCF build | Cycles | Energy (Eₕ) | ΔE (µEₕ) | SCF (s) | Corr. (s) | **Wall (s)** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | conventional | 17 | -553.1767328624 | ref. | 7.665 | 11.088 | **19.320** |
| PySCF | conventional | 21 | -553.1767328823 | -0.0200 | 7.829 | 3.862 | **12.459** |
| Psi4 | conventional | 13 | -553.1767328921 | -0.0297 | 32.894 | 161.406 | **196.788** |

Separating the SCF and correlation terms shows where the total energy differences arise. Both differences use Behemoth in this table as the reference.

| Program | Reference (Eₕ) | Correlation (Eₕ) | Δ reference (µEₕ) | Δ correlation (µEₕ) |
| :--- | ---: | ---: | ---: | ---: |
| Behemoth | -551.4487145894 | -1.7280182730 | ref. | ref. |
| PySCF | -551.4487145578 | -1.7280183246 | +0.0316 | -0.0516 |
| Psi4 | -551.4487145575 | -1.7280183345 | +0.0319 | -0.0616 |

## RI-MP2 on RHF

RHF uses conventional integrals. Only the MP2 step uses the cc-pVDZ correlation fit. Twelve occupied orbitals stay frozen.

| Program | SCF build | Cycles | Energy (Eₕ) | ΔE (µEₕ) | SCF (s) | Corr. (s) | **Wall (s)** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | conventional | 17 | -553.1766286071 | ref. | 7.802 | 1.096 | **9.457** |
| PySCF | conventional | 21 | -553.1766286269 | -0.0198 | 7.962 | 0.736 | **9.459** |
| Psi4 | conventional | 13 | -553.1766286366 | -0.0295 | 32.876 | 2.472 | **36.373** |

Separating the SCF and correlation terms shows where the total energy differences arise. Both differences use Behemoth in this table as the reference.

| Program | Reference (Eₕ) | Correlation (Eₕ) | Δ reference (µEₕ) | Δ correlation (µEₕ) |
| :--- | ---: | ---: | ---: | ---: |
| Behemoth | -551.4487145894 | -1.7279140177 | ref. | ref. |
| PySCF | -551.4487145578 | -1.7279140691 | +0.0316 | -0.0514 |
| Psi4 | -551.4487145575 | -1.7279140791 | +0.0319 | -0.0614 |

## RI-MP2 on fitted RHF

The SCF uses fitting and the MP2 step uses the cc-pVDZ correlation fit. Twelve occupied orbitals stay frozen.

| Program | SCF build | Cycles | Energy (Eₕ) | ΔE (µEₕ) | SCF (s) | Corr. (s) | **Wall (s)** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | RI-JK | 21 | -553.1762194499 | ref. | 2.915 | 1.034 | **4.255** |
| PySCF | RI-JK | 21 | -553.1762194736 | -0.0237 | 5.424 | 0.815 | **6.941** |
| Psi4 | RI-JK | 13 | -553.1762194796 | -0.0297 | 5.723 | 2.433 | **9.193** |

Separating the SCF and correlation terms shows where the total energy differences arise. Both differences use Behemoth in this table as the reference.

| Program | Reference (Eₕ) | Correlation (Eₕ) | Δ reference (µEₕ) | Δ correlation (µEₕ) |
| :--- | ---: | ---: | ---: | ---: |
| Behemoth | -551.4484413557 | -1.7277780942 | ref. | ref. |
| PySCF | -551.4484413240 | -1.7277781497 | +0.0317 | -0.0555 |
| Psi4 | -551.4484413200 | -1.7277781595 | +0.0357 | -0.0653 |

## Behemoth analytical gradients with fitted references

The [cross-program B2PLYP comparison](README.md#b2plyp-on-phenylalanine) uses each code’s default grid. The separate [ground-state PT2 tests](pt2-gradients.md) cover MP2, RI-MP2 and B2PLYP on this same geometry. Each total includes its own reference SCF and gradient. The derivative check uses two independent energies displaced along the x coordinate of oxygen atom 2. The maximum over these four checks is 0.0652 µEₕ/bohr. The [core scaling test](scaling.md#behemoth-single-points-and-analytical-gradients) also checks all 69 components across core counts.

| Method | SCF cycles | SCF (s) | Wall (s) | Peak RSS (GiB) |
| :--- | ---: | ---: | ---: | ---: |
| MP2 | 21 | 2.827 | 101.40 | 3.87 |
| RI-MP2 | 21 | 2.859 | 25.07 | 1.55 |
| B2PLYP with RI-PT2 | 16 | 6.241 | 57.19 | 3.58 |
| B2PLYP with four-centre PT2 | 16 | 6.220 | 132.58 | 5.89 |

## RI-CCSD(T) on RHF

The runs start from conventional RHF. The CCSD and perturbative triples terms use the cc-pVDZ correlation fit. Twelve occupied orbitals stay frozen. See [interrupted runs and repeat checks](#ri-ccsdt-run-limits) for separate CCSD results and timing qualifications.

| Program | SCF build | Cycles | Energy (Eₕ) | ΔE (µEₕ) | SCF (s) | Corr. (s) | **Wall (s)** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | conventional | 17 | -553.3160973779 | ref. | 7.944 | 862.727 | **872.173** |
| PySCF | conventional | 21 | -553.3160974217 | -0.0438 | 10.462 | 3101.374 | **3114.636** |

Separating the SCF and correlation terms shows where the total energy differences arise. Both differences use Behemoth in this table as the reference.

| Program | Reference (Eₕ) | Correlation (Eₕ) | Δ reference (µEₕ) | Δ correlation (µEₕ) |
| :--- | ---: | ---: | ---: | ---: |
| Behemoth | -551.4487145894 | -1.8673827885 | ref. | ref. |
| PySCF | -551.4487145578 | -1.8673828639 | +0.0316 | -0.0754 |

The [CCSD and triples contributions](data/ccsd_parts.csv) are checked separately. The CCSD column includes RHF. The triples time is part of the correlation time above. Δ values are relative to Behemoth.

| Program | CCSD cycles | CCSD (Eₕ) | ΔCCSD (µEₕ) | (T) (Eₕ) | Δ(T) (µEₕ) | (T) (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 15 | -553.2466492536 | ref. | -0.0694481243 | ref. | 608.239 |
| PySCF | 18 | -553.2466492886 | -0.0350 | -0.0694481331 | -0.0088 | 1855.590 |

## PBE0

The SCF uses conventional Coulomb and exchange integrals. The timed calculation includes the analytical nuclear gradient.

| Program | SCF build | Cycles | Energy (Eₕ) | ΔE (µEₕ) | SCF (s) | Grad. (s) | **Wall (s)** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | conventional | 16 | -554.1950591645 | ref. | 14.262 | 28.214 | **43.226** |
| PySCF | conventional | 21 | -554.1950591639 | +0.0006 | 49.126 | 40.922 | **90.822** |
| Psi4 | conventional | 13 | -554.1950497388 | +9.4257 | 42.306 | 23.508 | **66.990** |

The SCF grid and gradient check use the same run as the energy above, where available. Counts are the grid sizes reported by each program after its own point selection.

| Program | Radial | Angular | XC points | Max Δg (µEₕ/bohr) | RMS Δg (µEₕ/bohr) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 75 | 302 | 519,096 | ref. | ref. |
| PySCF | 75 | 302 | 520,952 | 0.1161 | 0.0352 |
| Psi4 | 75 | 302 | 475,861 | 388.0371 | 83.4879 |

## PBE0 with fitted J/K

The SCF uses fitting. The timed calculation includes the analytical nuclear gradient.

| Program | SCF build | Cycles | Energy (Eₕ) | ΔE (µEₕ) | SCF (s) | Grad. (s) | **Wall (s)** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | RI-JK | 15 | -554.1951567096 | ref. | 8.794 | 3.843 | **13.085** |
| PySCF | RI-JK | 21 | -554.1951567090 | +0.0006 | 46.488 | 23.698 | **70.885** |
| Psi4 | RI-JK | 13 | -554.1951472796 | +9.4300 | 12.311 | 4.668 | **18.319** |

The SCF grid and gradient check use the same run as the energy above, where available. Counts are the grid sizes reported by each program after its own point selection.

| Program | Radial | Angular | XC points | Max Δg (µEₕ/bohr) | RMS Δg (µEₕ/bohr) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 75 | 302 | 519,096 | ref. | ref. |
| PySCF | 75 | 302 | 520,952 | 0.1164 | 0.0356 |
| Psi4 | 75 | 302 | 475,861 | 388.3416 | 83.5048 |

## ωB97X

Conventional Coulomb and exchange. **The Behemoth row gives a separate energy-only run.** In the [gradient job](data/gradient_limit.csv) the SCF converged after 16 cycles in 45.689 s with the same energy. The process reached its cutoff at 2030.943 s without a gradient. Other programs completed energy and gradient. Their gradient components are archived, with no difference against an unfinished Behemoth gradient.

| Program | SCF build | Cycles | Energy (Eₕ) | ΔE (µEₕ) | SCF (s) | Grad. (s) | **Wall (s)** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | conventional | 16 | -554.6878140962 | ref. | 42.471 | — | **43.621** |
| PySCF | conventional | 22 | -554.6878140964 | -0.0002 | 121.364 | 66.383 | **188.519** |
| Psi4 | conventional | 13 | -554.6878088165 | +5.2797 | 134.757 | 77.659 | **213.545** |

The SCF grid and gradient check use the same run as the energy above, where available. Counts are the grid sizes reported by each program after its own point selection.

| Program | Radial | Angular | XC points | Max Δg (µEₕ/bohr) | RMS Δg (µEₕ/bohr) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 75 | 302 | 519,096 | — | — |
| PySCF | 75 | 302 | 520,952 | — | — |
| Psi4 | 75 | 302 | 475,861 | — | — |

## ωB97X with fitted J/K

The SCF uses fitting. The timed calculation includes the analytical nuclear gradient.

| Program | SCF build | Cycles | Energy (Eₕ) | ΔE (µEₕ) | SCF (s) | Grad. (s) | **Wall (s)** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | RI-JK | 16 | -554.6879639023 | ref. | 14.511 | 49.538 | **64.543** |
| PySCF | RI-JK | 22 | -554.6879638736 | +0.0287 | 50.866 | 26.687 | **78.261** |
| Psi4 | RI-JK | 13 | -554.6879575610 | +6.3413 | 19.735 | 11.099 | **32.156** |

The SCF grid and gradient check use the same run as the energy above, where available. Counts are the grid sizes reported by each program after its own point selection.

| Program | Radial | Angular | XC points | Max Δg (µEₕ/bohr) | RMS Δg (µEₕ/bohr) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 75 | 302 | 519,096 | ref. | ref. |
| PySCF | 75 | 302 | 520,952 | 0.1315 | 0.0418 |
| Psi4 | 75 | 302 | 475,861 | 282.7287 | 73.9624 |

## RI-CCSD(T) run limits

These phenylalanine launches reached a resource limit or repeated an interrupted calculation. Cycles give the last reported iteration for each solver. Each row gives the elapsed time of that process. A printed CCSD total records the converged singles and doubles energy even when the triples step did not finish. Only completed RI-CCSD(T) energies enter the main comparison.

| Program | Launch | SCF cycles | CCSD cycles | CCSD (Eₕ) | (T) (Eₕ) | RI-CCSD(T) (Eₕ) | Wall (s) | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| PySCF | Initial launch | 21 | 18 | -553.2466492886 | — | — | 2030.269 | time budget |
| PySCF | RHF and RI-CCSD | 21 | 18 | -553.2466492886 | — | — | 1247.476 | complete |
| PySCF | Rebuild and (T) | reuse | — | -553.2466492886 | -0.0694481331 | -553.3160974217 | 1867.160 | complete |
| Psi4 | Initial launch | 13 | 14 | -553.2466493023 | — | — | 2030.440 | time budget |

The PySCF check spans two launches totalling 3114.64 s. The second launch reads the saved RHF orbitals and CCSD amplitudes and rebuilds the correlation integrals. It checks the CCSD energy to 10⁻⁹ Eₕ before evaluating (T). Both process times count, including checkpoint I/O and the second transformation. The initial interrupted run is excluded.

The [individual run records](data/restarts.csv) include the corresponding input identifier, exit status and peak resident memory. An elapsed time at a cutoff measures work already spent. It gives no completion time.

## Effect of fitting in Behemoth

Each row changes one fitting choice and reports the total energy change, after minus before. The DFT comparisons require analytical gradients in both runs. The other rows measure energies.

| Change | Cycles | Before (s) | After (s) | Wall speedup | ΔE (µEₕ) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| RHF → RI-JK RHF | 17 → 21 | 8.988 | 3.398 | 2.65× | +273.234 |
| MP2 → RI-MP2 on RHF | 17 → 17 | 19.320 | 9.457 | 2.04× | +104.255 |
| RI-MP2, fit the RHF step | 17 → 21 | 9.457 | 4.255 | 2.22× | +409.157 |
| PBE0, fit J/K | 16 → 15 | 43.226 | 13.085 | 3.30× | -97.545 |

## Measured memory use

Peak resident memory of the process tree in GiB, sampled during the same eight-core jobs. The Behemoth conventional ωB97X entry covers energy alone. Other DFT rows include gradients. RSS can include shared pages multiple times and excludes many scratch files. The [data table](data/ground.csv) also gives the change in scratch space during each run. These figures describe a particular run and cannot set a safe input memory limit.

| Method | Behemoth | PySCF | Psi4 |
| :--- | ---: | ---: | ---: |
| RHF | 2.28 | 2.46 | 5.00 |
| RHF with fitted J/K | 0.79 | 0.35 | 0.77 |
| MP2 on RHF | 3.58 | 3.77 | 9.32 |
| RI-MP2 on RHF | 2.49 | 2.62 | 5.00 |
| RI-MP2 on fitted RHF | 0.86 | 0.50 | 0.76 |
| RI-CCSD(T) on RHF | 10.93 | 8.73 | — |
| PBE0 | 5.12 | 3.61 | 6.04 |
| PBE0 with fitted J/K | 3.54 | 1.33 | 2.85 |
| ωB97X | 7.43 | 3.62 | 8.33 |
| ωB97X with fitted J/K | 3.28 | 1.48 | 3.75 |

Fitting only the MP2 correlation cuts the wall time roughly in half. Fitting the RHF step as well reduces it again. The change in the reference energy is visible at the µEₕ scale. Compare codes at the same fitting choice before drawing a conclusion about accuracy.

Of the 872.17 s Behemoth RI-CCSD(T) launch, the triples correction used 608.24 s (69.7%). Improving the RHF step alone would have a limited effect on the total time for this system.

**Source tables** · [All energies, timings and spin diagnostics](data/ground.csv) · [All Cartesian gradient components](data/gradients.csv) · [Integration grids](data/grids.csv)
