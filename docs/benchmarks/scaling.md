# Core scaling on phenylalanine

[Validation and speed tests](README.md) · [Calculation settings](protocol.md) · [Reproduce a calculation](../../validation/cc_pvdz_20270102/README.md)

**[Native RI-MP2 and B2PLYP energy and gradient scaling](ri-response.md#phenylalanine)**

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

The timings below are in seconds. Each row covers three separate launches with a fitted SCF reference. Each energy plus gradient run includes its own SCF and total energy. PBE0 uses 519,096 XC points. MP2 and RI-MP2 freeze 12 occupied orbitals after RI-JK HF. MP2 builds four-centre integrals for correlation and RI-MP2 uses the cc-pVDZ correlation fit.

| Method | Task | SCF cycles | 1 core | 4 cores | 8 cores | 1→4 | 1→8 | 8-core efficiency |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PBE0 | Energy | 15 | 54.017 | 15.291 | 9.343 | 3.53× | 5.78× | 72.3% |
| PBE0 | Energy + gradient | 15 | 79.003 | 21.711 | 13.085 | 3.64× | 6.04× | 75.5% |
| MP2 | Energy | 21 | 66.478 | 27.895 | 19.386 | 2.38× | 3.43× | 42.9% |
| MP2 | Energy + gradient | 21 | 703.450 | 180.280 | 101.400 | 3.90× | 6.94× | 86.7% |
| RI-MP2 | Energy | 21 | 16.435 | 5.855 | 4.255 | 2.81× | 3.86× | 48.3% |
| RI-MP2 | Energy + gradient | 21 | 108.690 | 35.970 | 25.070 | 3.02× | 4.34× | 54.2% |

## Time and memory by calculation

SCF covers the reference. The ERI column records the separate four-centre build after an RI-JK reference. Correlation and derivative times appear only when the program reports them separately. MP2 and RI-MP2 analytical gradients have a combined wall time. Subtracting a separate energy run would mix different execution paths.

Each wall time is in seconds. For MP2 and RI-MP2 gradients the peak resident set comes from GNU time. The remaining entries use sampled process-tree RSS. [Measurement details](protocol.md#timers) identify the clocks and the limits.

### PBE0

| Task | Cores | Energy (Eₕ) | SCF (s) | ERI after SCF (s) | Correlation (s) | Gradient (s) | Wall (s) | Peak RSS (GiB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Energy | 1 | -554.19515670960 | 53.346 | — | — | — | 54.017 | 3.51 |
| Energy | 4 | -554.19515670960 | 14.654 | — | — | — | 15.291 | 3.53 |
| Energy | 8 | -554.19515670960 | 8.692 | — | — | — | 9.343 | 3.54 |
| Energy + gradient | 1 | -554.19515670960 | 53.222 | — | — | 25.355 | 79.003 | 3.57 |
| Energy + gradient | 4 | -554.19515670960 | 14.594 | — | — | 6.706 | 21.711 | 3.53 |
| Energy + gradient | 8 | -554.19515670960 | 8.794 | — | — | 3.843 | 13.085 | 3.54 |

### MP2

| Task | Cores | Energy (Eₕ) | SCF (s) | ERI after SCF (s) | Correlation (s) | Gradient (s) | Wall (s) | Peak RSS (GiB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Energy | 1 | -553.17632388966 | 11.900 | 42.087 | 11.805 | — | 66.478 | 3.58 |
| Energy | 4 | -553.17632388966 | 4.084 | 10.352 | 12.793 | — | 27.895 | 3.57 |
| Energy | 8 | -553.17632388966 | 2.987 | 5.279 | 10.461 | — | 19.386 | 3.59 |
| Energy + gradient | 1 | -553.17632388966 | 11.905 | 41.344 | — | — | 703.450 | 3.81 |
| Energy + gradient | 4 | -553.17632388966 | 4.040 | 10.270 | — | — | 180.280 | 3.84 |
| Energy + gradient | 8 | -553.17632388966 | 2.827 | 5.304 | — | — | 101.400 | 3.87 |

### RI-MP2

| Task | Cores | Energy (Eₕ) | SCF (s) | ERI after SCF (s) | Correlation (s) | Gradient (s) | Wall (s) | Peak RSS (GiB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Energy | 1 | -553.17621944990 | 11.998 | — | 4.131 | — | 16.435 | 0.82 |
| Energy | 4 | -553.17621944990 | 4.104 | — | 1.454 | — | 5.855 | 0.71 |
| Energy | 8 | -553.17621944990 | 2.915 | — | 1.034 | — | 4.255 | 0.86 |
| Energy + gradient | 1 | -553.17621944990 | 11.957 | — | — | — | 108.690 | 1.50 |
| Energy + gradient | 4 | -553.17621944990 | 4.068 | — | — | — | 35.970 | 1.53 |
| Energy + gradient | 8 | -553.17621944990 | 2.859 | — | — | — | 25.070 | 1.55 |

## Integral and Fock timings

All times are in seconds. The integral setup total includes the one-electron integrals, AO transformation and RI-JK provider setup. Fock or hybrid J/K construction and XC integration are included in SCF. PBE0 and both HF references use `def2-universal-jkfit`. Use the [input catalog](../../validation/cc_pvdz_20270102/jobs.csv) for each calculation.

| Method | Task | Cores | One-electron | RI-JK setup | Integral setup total | Fock or J/K | XC | SCF |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PBE0 | Energy | 1 | 0.643 | 5.064 | 5.711 | 4.184 | 34.653 | 53.346 |
| PBE0 | Energy | 4 | 0.185 | 1.531 | 1.720 | 1.242 | 9.256 | 14.654 |
| PBE0 | Energy | 8 | 0.117 | 1.014 | 1.133 | 0.816 | 5.330 | 8.692 |
| PBE0 | Energy + gradient | 1 | 0.649 | 5.158 | 5.812 | 4.221 | 34.389 | 53.222 |
| PBE0 | Energy + gradient | 4 | 0.209 | 1.536 | 1.747 | 1.252 | 9.116 | 14.594 |
| PBE0 | Energy + gradient | 8 | 0.120 | 1.114 | 1.236 | 0.828 | 5.371 | 8.794 |
| MP2 | Energy | 1 | 0.639 | 5.035 | 5.678 | 5.873 | — | 11.900 |
| MP2 | Energy | 4 | 0.183 | 1.515 | 1.701 | 2.108 | — | 4.084 |
| MP2 | Energy | 8 | 0.116 | 0.995 | 1.114 | 1.597 | — | 2.987 |
| MP2 | Energy + gradient | 1 | 0.639 | 5.033 | 5.677 | 5.876 | — | 11.905 |
| MP2 | Energy + gradient | 4 | 0.181 | 1.533 | 1.717 | 2.067 | — | 4.040 |
| MP2 | Energy + gradient | 8 | 0.111 | 0.999 | 1.113 | 1.452 | — | 2.827 |
| RI-MP2 | Energy | 1 | 0.643 | 5.051 | 5.698 | 5.946 | — | 11.998 |
| RI-MP2 | Energy | 4 | 0.201 | 1.531 | 1.734 | 2.091 | — | 4.104 |
| RI-MP2 | Energy | 8 | 0.113 | 1.040 | 1.156 | 1.461 | — | 2.915 |
| RI-MP2 | Energy + gradient | 1 | 0.647 | 5.058 | 5.710 | 5.888 | — | 11.957 |
| RI-MP2 | Energy + gradient | 4 | 0.183 | 1.581 | 1.766 | 2.052 | — | 4.068 |
| RI-MP2 | Energy + gradient | 8 | 0.108 | 1.022 | 1.132 | 1.462 | — | 2.859 |

## Numerical repeatability

For each method the first two columns of differences compare each run with its one-core counterpart, using the largest absolute deviation over all core counts. The gradient check covers all 69 Cartesian components. The final column compares the independently launched energy and gradient jobs at matching core counts. Zeros indicate agreement to the saved precision.

| Method | Max energy change (µEₕ) | Max gradient change (µEₕ/bohr) | Max energy discrepancy between tasks (µEₕ) |
| :--- | ---: | ---: | ---: |
| PBE0 | 0 | 1e-06 | 0 |
| MP2 | 9.09e-07 | 0 | 9.09e-07 |
| RI-MP2 | 9.09e-07 | 0 | 1.93e-06 |

See [analytical PT2 gradients](pt2-gradients.md) for the independent displaced-energy validation of one Cartesian derivative and the two runs with an 8 GiB address-space limit.

**Source tables** · [Behemoth scaling and component times](data/scaling.csv) · [Gradient vectors](data/scaling_gradients.csv) · [PBE0 across programs](data/ground.csv)
