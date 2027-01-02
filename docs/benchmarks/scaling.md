# Core scaling on phenylalanine

[Validation and speed tests](README.md) · [Calculation settings](protocol.md) · [Reproduce a calculation](../../validation/cc_pvdz_20270102/README.md)

All runs use cc-pVDZ, the same neutral geometry and a fitted SCF. Times are seconds for one process launch including the reference calculation. The eight-core PBE0 gradient rows also appear in the [main comparison](phenylalanine.md). They are the same observations.

**Speedup** is the one-core wall time divided by the wall time at the indicated core count. Efficiency divides this speedup by the number of cores. Affinity selects one logical CPU per physical core. Small differences across timings should be treated cautiously.

## PBE0 across programs

Each launch computes the PBE0 energy and analytical nuclear gradient. Cycle counts follow the order 1 / 4 / 8 cores.

| Program | SCF build | Cycles | 1 core | 4 cores | 8 cores | 1→4 | 1→8 | 8-core efficiency |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | RI-JK | 15 / 15 / 15 | 79.003 | 21.711 | 13.085 | 3.64× | 6.04× | 75.5% |
| PySCF | RI-JK | 21 / 21 / 21 | 310.961 | 98.158 | 70.885 | 3.17× | 4.39× | 54.8% |
| Psi4 | RI-JK | 13 / 13 / 13 | 76.264 | 25.419 | 18.319 | 3.00× | 4.16× | 52.0% |

**1 core** · ΔE and max Δg compare each code with Behemoth at the same core count. See [integration grids](grids.md) for the radial and angular settings.

| Program | Cycles | XC points | Energy (Eₕ) | ΔE (µEₕ) | Max Δg (µEₕ/bohr) | SCF (s) | Grad. (s) | Wall (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 15 | 519,096 | -554.1951567096 | ref. | ref. | 53.222 | 25.355 | 79.003 |
| PySCF | 21 | 520,952 | -554.1951567090 | +0.0006 | 0.116 | 245.395 | 64.878 | 310.961 |
| Psi4 | 13 | 475,861 | -554.1951472799 | +9.4297 | 388.113 | 57.027 | 17.961 | 76.264 |

**4 cores** · ΔE and max Δg compare each code with Behemoth at the same core count. See [integration grids](grids.md) for the radial and angular settings.

| Program | Cycles | XC points | Energy (Eₕ) | ΔE (µEₕ) | Max Δg (µEₕ/bohr) | SCF (s) | Grad. (s) | Wall (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 15 | 519,096 | -554.1951567096 | ref. | ref. | 14.594 | 6.706 | 21.711 |
| PySCF | 21 | 520,952 | -554.1951567090 | +0.0006 | 0.116 | 69.487 | 27.947 | 98.158 |
| Psi4 | 13 | 475,861 | -554.1951472767 | +9.4329 | 388.176 | 17.688 | 6.393 | 25.419 |

**8 cores** · ΔE and max Δg compare each code with Behemoth at the same core count. See [integration grids](grids.md) for the radial and angular settings.

| Program | Cycles | XC points | Energy (Eₕ) | ΔE (µEₕ) | Max Δg (µEₕ/bohr) | SCF (s) | Grad. (s) | Wall (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 15 | 519,096 | -554.1951567096 | ref. | ref. | 8.794 | 3.843 | 13.085 |
| PySCF | 21 | 520,952 | -554.1951567090 | +0.0006 | 0.116 | 46.488 | 23.698 | 70.885 |
| Psi4 | 13 | 475,861 | -554.1951472796 | +9.4300 | 388.342 | 12.311 | 4.668 | 18.319 |

## Behemoth single points and analytical gradients

Energy and energy plus gradient were launched separately. PBE0 uses 519,096 XC points. The two MP2 variants have the same RI-JK HF reference and 12 frozen occupied orbitals. Conventional MP2 evaluates four-centre integrals after SCF. RI-MP2 uses the cc-pVDZ correlation fit.

| Method | Task | Cycles | 1 core | 4 cores | 8 cores | 1→8 | 8-core efficiency |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| PBE0 | Energy | 15 | 54.017 | 15.291 | 9.343 | 5.78× | 72.3% |
| PBE0 | Energy + gradient | 15 | 79.003 | 21.711 | 13.085 | 6.04× | 75.5% |
| MP2 | Energy | 21 | 66.478 | 27.895 | 19.386 | 3.43× | 42.9% |
| MP2 | Energy + gradient | — | — | — | — | — | — |
| RI-MP2 | Energy | 21 | 16.435 | 5.855 | 4.255 | 3.86× | 48.3% |
| RI-MP2 | Energy + gradient | 21 | 255.338 | 240.815 | 239.480 | 1.07× | 13.3% |

**PBE0** · All times are in seconds. The post-SCF ERI column is the separate four-centre build after RI-JK. Peak RSS is sampled over the process tree.

| Task | Cores | Energy (Eₕ) | SCF | ERI after SCF | Correlation | Grad. | Wall | Peak RSS (GiB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Energy | 1 | -554.19515670960 | 53.346 | — | — | — | 54.017 | 3.51 |
| Energy | 4 | -554.19515670960 | 14.654 | — | — | — | 15.291 | 3.53 |
| Energy | 8 | -554.19515670960 | 8.692 | — | — | — | 9.343 | 3.54 |
| Energy + gradient | 1 | -554.19515670960 | 53.222 | — | — | 25.355 | 79.003 | 3.57 |
| Energy + gradient | 4 | -554.19515670960 | 14.594 | — | — | 6.706 | 21.711 | 3.53 |
| Energy + gradient | 8 | -554.19515670960 | 8.794 | — | — | 3.843 | 13.085 | 3.54 |

**MP2** · All times are in seconds. The post-SCF ERI column is the separate four-centre build after RI-JK. Peak RSS is sampled over the process tree.

| Task | Cores | Energy (Eₕ) | SCF | ERI after SCF | Correlation | Grad. | Wall | Peak RSS (GiB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Energy | 1 | -553.17632388966 | 11.900 | 42.087 | 11.805 | — | 66.478 | 3.58 |
| Energy | 4 | -553.17632388966 | 4.084 | 10.352 | 12.793 | — | 27.895 | 3.57 |
| Energy | 8 | -553.17632388966 | 2.987 | 5.279 | 10.461 | — | 19.386 | 3.59 |

**RI-MP2** · All times are in seconds. The post-SCF ERI column is the separate four-centre build after RI-JK. Peak RSS is sampled over the process tree.

| Task | Cores | Energy (Eₕ) | SCF | ERI after SCF | Correlation | Grad. | Wall | Peak RSS (GiB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Energy | 1 | -553.17621944990 | 11.998 | — | 4.131 | — | 16.435 | 0.82 |
| Energy | 4 | -553.17621944990 | 4.104 | — | 1.454 | — | 5.855 | 0.71 |
| Energy | 8 | -553.17621944990 | 2.915 | — | 1.034 | — | 4.255 | 0.86 |
| Energy + gradient | 1 | -553.17621944990 | — | — | — | — | 255.338 | 4.86 |
| Energy + gradient | 4 | -553.17621944991 | — | — | — | — | 240.815 | 4.88 |
| Energy + gradient | 8 | -553.17621944991 | — | — | — | — | 239.480 | 4.91 |

## Integral and J/K costs

These Behemoth timers cover the fitted SCF within each scaling run, in seconds. The one-electron and RI-JK setup times are parts of the reported integral total. The RI-MP2 gradient driver reports the cycle count and total process time without separate component timers.

| Method | Task | Cores | Cycles | 1e | RI-JK setup | All integrals | J/K | XC | SCF |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PBE0 | Energy | 1 | 15 | 0.643 | 5.064 | 5.711 | 4.184 | 34.653 | 53.346 |
| PBE0 | Energy | 4 | 15 | 0.185 | 1.531 | 1.720 | 1.242 | 9.256 | 14.654 |
| PBE0 | Energy | 8 | 15 | 0.117 | 1.014 | 1.133 | 0.816 | 5.330 | 8.692 |
| PBE0 | Energy + gradient | 1 | 15 | 0.649 | 5.158 | 5.812 | 4.221 | 34.389 | 53.222 |
| PBE0 | Energy + gradient | 4 | 15 | 0.209 | 1.536 | 1.747 | 1.252 | 9.116 | 14.594 |
| PBE0 | Energy + gradient | 8 | 15 | 0.120 | 1.114 | 1.236 | 0.828 | 5.371 | 8.794 |
| MP2 | Energy | 1 | 21 | 0.639 | 5.035 | 5.678 | 5.873 | — | 11.900 |
| MP2 | Energy | 4 | 21 | 0.183 | 1.515 | 1.701 | 2.108 | — | 4.084 |
| MP2 | Energy | 8 | 21 | 0.116 | 0.995 | 1.114 | 1.597 | — | 2.987 |
| RI-MP2 | Energy | 1 | 21 | 0.643 | 5.051 | 5.698 | 5.946 | — | 11.998 |
| RI-MP2 | Energy | 4 | 21 | 0.201 | 1.531 | 1.734 | 2.091 | — | 4.104 |
| RI-MP2 | Energy | 8 | 21 | 0.113 | 1.040 | 1.156 | 1.461 | — | 2.915 |
| RI-MP2 | Energy + gradient | 1 | 21 | — | — | — | — | — | — |
| RI-MP2 | Energy + gradient | 4 | 21 | — | — | — | — | — | — |
| RI-MP2 | Energy + gradient | 8 | 21 | — | — | — | — | — | — |

The RI-MP2 gradient path reports a combined wall time. The standalone energy time belongs to a separate launch and cannot be subtracted to obtain an exact derivative timer.

**Numerical repeatability.** The first energy difference compares gradient and energy-only launches at equal core count. The other differences compare energy and every gradient component with the one-core gradient calculation. The last column is the ratio of the two measured process times.

| Method | Cores | ΔE vs energy (µEₕ) | ΔE vs 1 core (µEₕ) | Max Δg vs 1 core (µEₕ/bohr) | Wall ratio |
| :--- | ---: | ---: | ---: | ---: | ---: |
| PBE0 | 1 | 0.000000 | 0.000000 | 0.000000 | 1.46× |
| PBE0 | 4 | 0.000000 | 0.000000 | 0.000001 | 1.42× |
| PBE0 | 8 | 0.000000 | 0.000000 | 0.000001 | 1.40× |
| RI-MP2 | 1 | -0.000002 | 0.000000 | 0.000000 | 15.54× |
| RI-MP2 | 4 | -0.000008 | -0.000006 | 0.000001 | 41.13× |
| RI-MP2 | 8 | -0.000006 | -0.000004 | 0.000001 | 56.29× |

## Conventional MP2 gradient memory

The eight-core job requested **26,702 MiB** within a 28 GB decimal limit. After allowing 2,392 MiB for the retained integrals and SCF matrices, the driver passed 24,310 MiB to the derivative routine. Its 27,540.9 MiB estimate rejected the job. The same check applies at one and four cores, so these runs were skipped. The [eight-core input](../../validation/cc_pvdz_20270102/behemoth/phenylalanine-mp2jkg-8-cap28.inp) records the check. No gradient, peak workspace measurement or speedup is inferred for these cases.

The tested code used 223 spherical basis functions, 235 Cartesian functions, 27,730 Cartesian pairs and 5,728 active occupied–virtual pairs. The following contributions reconstruct its conservative derivative storage estimate.

| Contribution | MiB |
| :--- | ---: |
| Two dense Cartesian pair matrices | 11,733.3 |
| Nine pair × occupied–virtual panels | 10,906.5 |
| Ten occupied–virtual pair matrices | 2,503.2 |
| Reference and derivative matrices | 18.2 |
| Retained packed AO integrals | 2,379.7 |
| **Estimated total** | **27,540.9** |

The estimate includes a second allowance for the same retained integrals that the caller has already reserved. This is double counting in the memory check. The program borrows the array. Even after removing that duplication, the panel estimate alone exceeds this test’s 28 GB limit. The limit concerns conventional correlation derivatives after the fitted SCF. Switching the SCF Fock builder to direct evaluation does not remove those derivative panels.

The RI-MP2 gradient completed with a much smaller measured resident set. Its total wall time changed little with the number of cores. In contrast, the PBE0 energy plus gradient sped up by about sixfold under the same affinity settings.

**Source tables** · [Behemoth scaling and component times](data/scaling.csv) · [Gradient vectors](data/scaling_gradients.csv) · [Rejected and skipped cases](data/scaling_exclusions.csv) · [PBE0 across programs](data/ground.csv)
