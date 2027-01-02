# Where the SCF time went

[Validation and speed tests](README.md) · [Calculation settings](protocol.md) · [Reproduce a calculation](../../validation/cc_pvdz_20270102/README.md)

The tables show native wall timers in seconds. A blank timer is shown as a dash. The same integral evaluation can contribute to several counters, so adding columns would double-count work. See the [timer definitions](protocol.md#timers) for the scope of each column.

**1e** covers the reported overlap and core-Hamiltonian work. **2e / fit** is the conventional integral build or fitting setup. **Setup** is the code’s combined integral timer where available. **J/K** is the time to form Coulomb and exchange contributions over the SCF. **XC** is numerical functional integration. **Fock** uses the code’s broader effective-potential timer where it exists. **SCF** covers the energy driver. Correlation and analytical gradients are timed separately on the molecule pages.

## Phenylalanine

[Phenylalanine energies, gradients and process timings](phenylalanine.md) · [Scaling](scaling.md)

**RHF** · 8 physical cores · conventional reference.

| Program | Cycles | 1e | 2e / fit | Setup | J/K | XC | Fock | SCF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 17 | 0.117 | 6.093 | 6.212 | 2.017 | — | 2.017 | 8.463 |
| PySCF | 21 | 0.017 | 2.651 | — | 7.434 | — | 7.436 | 7.900 |
| Psi4 | 13 | 0.026 | 20.720 | — | 10.192 | — | 10.199 | 32.902 |

**RHF with fitted J/K** · 8 physical cores · RI-JK reference.

| Program | Cycles | 1e | 2e / fit | Setup | J/K | XC | Fock | SCF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 21 | 0.132 | 1.002 | 1.137 | 1.588 | — | 1.588 | 3.077 |
| PySCF | 21 | 0.015 | 1.140 | — | 4.362 | — | 4.364 | 4.755 |
| Psi4 | 13 | 0.028 | 1.288 | — | 2.537 | — | 2.541 | 5.776 |

**MP2 on RHF** · 8 physical cores · conventional reference.

| Program | Cycles | 1e | 2e / fit | Setup | J/K | XC | Fock | SCF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 17 | 0.121 | 5.259 | 5.383 | 2.089 | — | 2.089 | 7.665 |
| PySCF | 21 | 0.006 | 2.589 | — | 7.450 | — | 7.452 | 7.829 |
| Psi4 | 13 | 0.027 | 20.689 | — | 10.202 | — | 10.208 | 32.894 |

**RI-MP2 on RHF** · 8 physical cores · conventional reference.

| Program | Cycles | 1e | 2e / fit | Setup | J/K | XC | Fock | SCF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 17 | 0.115 | 5.385 | 5.503 | 2.085 | — | 2.085 | 7.802 |
| PySCF | 21 | 0.005 | 2.595 | — | 7.437 | — | 7.438 | 7.962 |
| Psi4 | 13 | 0.028 | 20.634 | — | 10.187 | — | 10.194 | 32.876 |

**RI-MP2 on fitted RHF** · 8 physical cores · RI-JK reference.

| Program | Cycles | 1e | 2e / fit | Setup | J/K | XC | Fock | SCF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 21 | 0.113 | 1.040 | 1.156 | 1.461 | — | 1.461 | 2.915 |
| PySCF | 21 | 0.006 | 1.162 | — | 4.993 | — | 4.995 | 5.424 |
| Psi4 | 13 | 0.028 | 1.276 | — | 2.489 | — | 2.495 | 5.723 |

**RI-CCSD(T) on RHF** · 8 physical cores · conventional reference.

| Program | Cycles | 1e | 2e / fit | Setup | J/K | XC | Fock | SCF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 17 | 0.108 | 5.445 | 5.556 | 2.085 | — | 2.085 | 7.944 |
| PySCF | 21 | 0.006 | 2.926 | — | 9.933 | — | 9.936 | 10.462 |

**PBE0** · 8 physical cores · conventional reference.

| Program | Cycles | 1e | 2e / fit | Setup | J/K | XC | Fock | SCF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 16 | 0.146 | 5.391 | 5.539 | 1.639 | 5.565 | — | 14.262 |
| PySCF | 21 | 0.015 | 2.528 | — | 7.310 | 40.526 | 48.740 | 49.126 |
| Psi4 | 13 | 0.030 | 20.827 | — | 10.220 | 8.341 | 18.568 | 42.306 |

**PBE0 with fitted J/K** · 8 physical cores · RI-JK reference.

| Program | Cycles | 1e | 2e / fit | Setup | J/K | XC | Fock | SCF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 15 | 0.120 | 1.114 | 1.236 | 0.828 | 5.371 | — | 8.794 |
| PySCF | 21 | 0.005 | 1.122 | — | 4.281 | 40.940 | 46.108 | 46.488 |
| Psi4 | 13 | 0.031 | 1.270 | — | 2.558 | 5.294 | 7.859 | 12.311 |

**PBE0 with fitted J/K** · 4 physical cores · RI-JK reference.

| Program | Cycles | 1e | 2e / fit | Setup | J/K | XC | Fock | SCF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 15 | 0.209 | 1.536 | 1.747 | 1.252 | 9.116 | — | 14.594 |
| PySCF | 21 | 0.009 | 1.272 | — | 6.472 | 61.667 | 69.122 | 69.487 |
| Psi4 | 13 | 0.038 | 1.892 | — | 3.080 | 8.989 | 12.074 | 17.688 |

**PBE0 with fitted J/K** · 1 physical core · RI-JK reference.

| Program | Cycles | 1e | 2e / fit | Setup | J/K | XC | Fock | SCF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 15 | 0.649 | 5.158 | 5.812 | 4.221 | 34.389 | — | 53.222 |
| PySCF | 21 | 0.032 | 2.372 | — | 21.706 | 221.503 | 244.900 | 245.395 |
| Psi4 | 13 | 0.106 | 5.994 | — | 7.723 | 35.455 | 43.184 | 57.027 |

**ωB97X** · 8 physical cores · conventional reference.

| Program | Cycles | 1e | 2e / fit | Setup | J/K | XC | Fock | SCF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 16 | 0.135 | 29.228 | 29.366 | 3.856 | 7.762 | — | 42.471 |
| PySCF | 22 | 0.006 | 2.538 | — | 77.401 | 42.700 | 120.994 | 121.364 |
| Psi4 | 13 | 0.038 | 77.471 | — | 46.054 | 8.110 | 54.175 | 134.757 |

**ωB97X with fitted J/K** · 8 physical cores · RI-JK reference.

| Program | Cycles | 1e | 2e / fit | Setup | J/K | XC | Fock | SCF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 16 | 0.112 | 3.201 | 3.315 | 3.766 | 5.848 | — | 14.511 |
| PySCF | 22 | 0.005 | 1.931 | — | 6.604 | 42.995 | 50.499 | 50.866 |
| Psi4 | 13 | 0.034 | 4.532 | — | 6.606 | 5.316 | 11.927 | 19.735 |

## Isoprene–OH

[Isoprene–OH energies, gradients and process timings](isoprene-oh.md) · [Scaling](scaling.md)

**RI-UMP2 on UHF** · 8 physical cores · conventional reference.

| Program | Cycles | 1e | 2e / fit | Setup | J/K | XC | Fock | SCF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 18 | 0.032 | 0.822 | 0.855 | 0.812 | — | 0.812 | 1.921 |
| PySCF | 30 | 0.020 | 0.388 | — | 1.917 | — | 1.919 | 2.377 |
| Psi4 | 16 | 0.009 | 3.096 | — | 2.766 | — | 2.772 | 7.203 |

**UKS-PBE0** · 8 physical cores · conventional reference.

| Program | Cycles | 1e | 2e / fit | Setup | J/K | XC | Fock | SCF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 19 | 0.036 | 0.799 | 0.836 | 0.555 | 4.517 | — | 6.702 |
| PySCF | 24 | 0.042 | 0.387 | — | 1.640 | 28.640 | 30.822 | 31.217 |
| Psi4 | 16 | 0.013 | 3.142 | — | 2.771 | 4.646 | 7.428 | 12.315 |

**UKS-PBE0 with fitted J/K** · 8 physical cores · RI-JK reference.

| Program | Cycles | 1e | 2e / fit | Setup | J/K | XC | Fock | SCF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 17 | 0.027 | 0.238 | 0.267 | 0.262 | 4.235 | — | 5.466 |
| PySCF | 24 | 0.060 | 0.170 | — | 1.394 | 27.007 | 28.943 | 29.318 |
| Psi4 | 16 | 0.021 | 0.263 | — | 0.499 | 4.570 | 5.077 | 7.272 |

## Formaldehyde

[Formaldehyde energies, gradients and process timings](formaldehyde.md) · [Scaling](scaling.md)

**RHF** · 8 physical cores · conventional reference.

| Program | Cycles | 1e | 2e / fit | Setup | J/K | XC | Fock | SCF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 13 | 0.002 | 0.017 | 0.019 | 0.005 | — | 0.005 | 0.038 |
| PySCF | 14 | 0.018 | 0.006 | — | 0.012 | — | 0.012 | 0.350 |
| Psi4 | 11 | 0.004 | 0.235 | — | 0.008 | — | 0.008 | 0.949 |

**RHF with fitted J/K** · 8 physical cores · RI-JK reference.

| Program | Cycles | 1e | 2e / fit | Setup | J/K | XC | Fock | SCF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 13 | 0.003 | 0.017 | 0.020 | 0.004 | — | 0.004 | 0.038 |
| PySCF | 14 | 0.001 | 0.014 | — | 0.035 | — | 0.035 | 0.186 |
| Psi4 | 11 | 0.002 | 0.060 | — | 0.003 | — | 0.004 | 0.851 |

**MP2 on RHF** · 8 physical cores · conventional reference.

| Program | Cycles | 1e | 2e / fit | Setup | J/K | XC | Fock | SCF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 13 | 0.002 | 0.017 | 0.019 | 0.004 | — | 0.004 | 0.035 |
| PySCF | 14 | 0.004 | 0.006 | — | 0.012 | — | 0.012 | 0.142 |
| Psi4 | 11 | 0.004 | 0.237 | — | 0.008 | — | 0.008 | 0.971 |

**RI-MP2 on RHF** · 8 physical cores · conventional reference.

| Program | Cycles | 1e | 2e / fit | Setup | J/K | XC | Fock | SCF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 13 | 0.003 | 0.020 | 0.022 | 0.005 | — | 0.005 | 0.040 |
| PySCF | 14 | 0.001 | 0.006 | — | 0.012 | — | 0.012 | 0.088 |
| Psi4 | 11 | 0.004 | 0.247 | — | 0.008 | — | 0.008 | 0.991 |

**RI-CCSD(T) on RHF** · 8 physical cores · conventional reference.

| Program | Cycles | 1e | 2e / fit | Setup | J/K | XC | Fock | SCF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 13 | 0.004 | 0.019 | 0.023 | 0.005 | — | 0.005 | 0.040 |
| PySCF | 14 | 0.001 | 0.006 | — | 0.012 | — | 0.012 | 0.088 |
| Psi4 | 11 | 0.004 | 0.237 | — | 0.008 | — | 0.008 | 0.963 |

**PBE0** · 8 physical cores · conventional reference.

| Program | Cycles | 1e | 2e / fit | Setup | J/K | XC | Fock | SCF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 11 | 0.002 | 0.018 | 0.021 | 0.002 | 0.110 | — | 0.213 |
| PySCF | 11 | 0.002 | 0.005 | — | 0.012 | 0.563 | 0.715 | 0.804 |
| Psi4 | 10 | 0.004 | 0.239 | — | 0.007 | 0.185 | 0.193 | 1.160 |

**PBE0 with fitted J/K** · 8 physical cores · RI-JK reference.

| Program | Cycles | 1e | 2e / fit | Setup | J/K | XC | Fock | SCF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 10 | 0.002 | 0.016 | 0.018 | 0.004 | 0.121 | — | 0.223 |
| PySCF | 11 | 0.001 | 0.018 | — | 0.046 | 0.591 | 0.777 | 0.855 |
| Psi4 | 10 | 0.003 | 0.040 | — | 0.003 | 0.189 | 0.193 | 1.091 |

**PBE0 with fitted J/K** · 4 physical cores · RI-JK reference.

| Program | Cycles | 1e | 2e / fit | Setup | J/K | XC | Fock | SCF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 10 | 0.003 | 0.019 | 0.022 | 0.004 | 0.195 | — | 0.341 |
| PySCF | 11 | 0.001 | 0.013 | — | 0.024 | 0.657 | 0.817 | 0.887 |
| Psi4 | 10 | 0.002 | 0.038 | — | 0.005 | 0.351 | 0.356 | 1.192 |

**PBE0 with fitted J/K** · 1 physical core · RI-JK reference.

| Program | Cycles | 1e | 2e / fit | Setup | J/K | XC | Fock | SCF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 10 | 0.007 | 0.032 | 0.039 | 0.007 | 0.694 | — | 1.012 |
| PySCF | 11 | 0.001 | 0.020 | — | 0.041 | 1.954 | 2.139 | 2.211 |
| Psi4 | 10 | 0.001 | 0.044 | — | 0.014 | 1.444 | 1.458 | 2.419 |

**ωB97X** · 8 physical cores · conventional reference.

| Program | Cycles | 1e | 2e / fit | Setup | J/K | XC | Fock | SCF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 12 | 0.002 | 0.063 | 0.066 | 0.004 | 0.126 | — | 0.268 |
| PySCF | 12 | 0.001 | 0.006 | — | 0.546 | 0.730 | 1.414 | 1.509 |
| Psi4 | 10 | 0.004 | 0.531 | — | 0.034 | 0.208 | 0.243 | 1.559 |

**ωB97X with fitted J/K** · 8 physical cores · RI-JK reference.

| Program | Cycles | 1e | 2e / fit | Setup | J/K | XC | Fock | SCF |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 12 | 0.003 | 0.033 | 0.036 | 0.017 | 0.210 | — | 0.345 |
| PySCF | 12 | 0.002 | 0.029 | — | 0.050 | 0.633 | 0.822 | 0.966 |
| Psi4 | 10 | 0.003 | 0.125 | — | 0.007 | 0.198 | 0.209 | 1.144 |

**Source tables** · [All counters](data/timers.csv) · [Corresponding total energies and wall times](data/ground.csv)
