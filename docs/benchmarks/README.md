# Validation and speed tests

**Phenylalanine is the main benchmark.** The same neutral, 23-atom molecule and cc-pVDZ basis were used in Behemoth, PySCF and Psi4. The [B2PLYP comparison](#b2plyp-on-phenylalanine) also includes MRCC. The main runs use eight physical cores. The scaling and GW–BSE tables give their own core counts. The open-shell test uses isoprene–OH. Excitation energies are checked separately on formaldehyde and water.

**[RI-MP2 and B2PLYP scaling, fitted UHF, analytical Hessian memory and independent derivative checks](ri-response.md)**

1–2 January 2027 · Behemoth 0.1.0 · AMD Ryzen 7 PRO 7735U · single measurements

**[Run settings and limits](protocol.md) · [Exact inputs and geometries](../../validation/cc_pvdz_20270102/README.md) · [All measured data](data/README.md)**

## Phenylalanine at eight cores

**Process wall time in seconds.** Every entry includes the reference SCF. A dash indicates missing data. The DFT rows include an analytical gradient. Behemoth’s conventional ωB97X gradient reached the time limit. Its separate energy-only timing appears [with the completed energy comparisons](phenylalanine.md). MP2 and coupled cluster freeze 12 occupied orbitals. See [times, SCF cycles, energies and gradient errors by method](phenylalanine.md) for the numerical comparisons.

| Method | Task | Behemoth | PySCF | Psi4 |
| :--- | :--- | ---: | ---: | ---: |
| RHF | Energy | **8.988** | 8.663 | 33.933 |
| RHF with fitted J/K | Energy | **3.398** | 5.434 | 6.799 |
| MP2 on RHF | Energy | **19.320** | 12.459 | 196.788 |
| RI-MP2 on RHF | Energy | **9.457** | 9.459 | 36.373 |
| RI-MP2 on fitted RHF | Energy | **4.255** | 6.941 | 9.193 |
| RI-CCSD(T) on RHF | Energy | **872.173** | 3114.636† | — |
| PBE0 | Energy + gradient | **43.226** | 90.822 | 66.990 |
| PBE0 with fitted J/K | Energy + gradient | **13.085** | 70.885 | 18.319 |
| ωB97X | Energy + gradient | cutoff | 188.519 | 213.545 |
| ωB97X with fitted J/K | Energy + gradient | **64.543** | 78.261 | 32.156 |

The [RI-CCSD(T) run log](phenylalanine.md#ri-ccsdt-run-limits) separates interrupted launches from completed calculations. The validation includes intermediate CCSD energies when available. The PySCF value marked † includes two launches and a second correlation integral transformation.

On this geometry Behemoth needed **13.09 s** for PBE0 with a fitted reference and an analytical gradient, compared with 43.23 s for conventional PBE0. For MP2, fitting only the correlation step changed the total time from 19.32 to 9.46 s. Fitting the reference too took 4.25 s.

## B2PLYP on phenylalanine

**cc-pVDZ · 8 physical cores · default grids**

**Each code used its own default DFT integration grid.** No grid settings were overridden. All four codes used RI-JK for the DFT reference. The calculations used the same [neutral phenylalanine geometry](../../validation/cc_pvdz_20270102/geometries/phenylalanine.xyz) and froze 12 core orbitals in the perturbative correlation step (PT2).

### RI-PT2 energies and SCF convergence

These energy-only runs use RI for PT2. The table gives the SCF iteration count, the number of exchange–correlation (XC) grid points reported by each code, wall time and total B2PLYP energy. Codes differ in how they screen and count grid points.

| Code | SCF cycles | XC points | Wall time | Energy (Eₕ) |
| :--- | ---: | ---: | ---: | ---: |
| Behemoth | 16 | 271,142 | 9.48 s | −554.258205964 |
| Psi4 | 13 | 478,824 | 18.37 s | −554.258222746 |
| PySCF | 16 | 231,608 | 35.00 s | −554.258223206 |
| MRCC | 26 | 178,636 | 70.37 s | −554.258226477 |

### Energy and analytical gradient timings

All times are wall seconds for one complete run, including the reference SCF. The gradient columns include the energy. The RI and conventional columns differ only in how the PT2 integrals are evaluated within each code.

| Code | RI-PT2 energy | RI-PT2 energy + gradient | Conventional PT2 energy | Conventional PT2 energy + gradient |
| :--- | ---: | ---: | ---: | ---: |
| Behemoth | 9.48 | 38.10 | 26.11 | 137.37 |
| Psi4 | 18.37 | — | — | — |
| PySCF | 35.00 | — | 56.79 | — |
| MRCC | 70.37 | 102.89 | — | — |

A dash marks a combination unavailable through the tested driver. PySCF used its RKS and MP2 modules to assemble the B2PLYP energy. Psi4 required RI-PT2, and MRCC automatically enabled correlation fitting for B2PLYP. Neither the PySCF nor the Psi4 route provided a complete analytical B2PLYP gradient.

## Behemoth analytical gradients on phenylalanine

These separate [gradient validation runs](pt2-gradients.md) used an RI-JK reference, cc-pVDZ and eight cores. Each wall time includes the SCF energy, correlation and analytical gradient. MP2 and RI-MP2 use the same fitted HF reference. B2PLYP uses its default correlation fit and a pruned XC grid with 271,142 points. Peak RSS is the maximum resident memory for the run.

| Method | SCF cycles | SCF (s) | Wall (s) | Peak RSS (GiB) |
| :--- | ---: | ---: | ---: | ---: |
| MP2 | 21 | 2.827 | 101.40 | 3.87 |
| RI-MP2 | 21 | 2.859 | 25.07 | 1.55 |
| B2PLYP with RI-PT2 | 16 | 6.241 | 57.19 | 3.58 |

[**Timings and gradient checks**](pt2-gradients.md) include independent displaced energies, conventional PT2 controls and runs with an 8 GiB address-space limit. The [core scaling results](scaling.md#behemoth-single-points-and-analytical-gradients) cover 1, 4 and 8 physical cores.

## Cross-program numerical checks

**Phenylalanine deviations from Behemoth.** ΔE is the signed total energy difference in µEₕ. Δg is the maximum absolute difference in µEₕ/bohr over 69 Cartesian components. Energy-only jobs have no gradient comparison.

| Method | PySCF ΔE | PySCF Δg | Psi4 ΔE | Psi4 Δg |
| :--- | ---: | ---: | ---: | ---: |
| RHF | +0.032 | — | +0.032 | — |
| RHF with fitted J/K | +0.032 | — | +0.036 | — |
| MP2 on RHF | -0.020 | — | -0.030 | — |
| RI-MP2 on RHF | -0.020 | — | -0.030 | — |
| RI-MP2 on fitted RHF | -0.024 | — | -0.030 | — |
| RI-CCSD(T) on RHF | -0.044 | — | — | — |
| PBE0 | +0.001 | 0.116 | +9.426 | 388.037 |
| PBE0 with fitted J/K | +0.001 | 0.116 | +9.430 | 388.342 |
| ωB97X | -1.53e-4 | — | +5.280 | — |
| ωB97X with fitted J/K | +0.029 | 0.132 | +6.341 | 282.729 |

Behemoth and PySCF agree closely on the available PBE0 and fitted ωB97X gradients. The largest Psi4 differences warrant a [grid refinement check](grids.md). Identical nominal radial and angular orders can give different numerical grids.

## What to inspect next

Each page below gives the calculation protocol and the individual results behind a comparison.

| Topic | What is measured |
| :--- | :--- |
| [Phenylalanine](phenylalanine.md) | RHF, MP2, RI-MP2, RI-CCSD(T), PBE0 and ωB97X, including the cost and energy effect of fitting |
| [Core scaling](scaling.md) | PBE0, MP2 and RI-MP2 with a fitted reference on 1, 4 and 8 cores |
| [Analytical PT2 gradients](pt2-gradients.md) | MP2, RI-MP2 and B2PLYP wall times, peak memory, 8 GiB controls and independent energy derivatives |
| [Isoprene–OH](isoprene-oh.md) | RI-UMP2, UKS-PBE0, spin contamination and the 45-component gradient check |
| [Formaldehyde](formaldehyde.md) | Small-molecule energy, gradient and scaling controls |
| [DFT quadrature](grids.md) | Actual grid sizes, refined calculations and changes in gradient discrepancies |
| [Integral and Fock timings](timers.md) | Reported one- and two-electron setup, J/K, XC, Fock and SCF times |
| [Davidson TDDFT](tddft.md) | Five singlet energies and oscillator strengths per calculation on formaldehyde |
| [BSE against QuAcK](bse.md) | 120 paired singlet and triplet energies with G₀W₀, evGW and qsGW, plus evGW sensitivity checks |

Absolute energies and small timing differences depend on the precise setup. The benchmark compares implementations under the recorded conditions. It does not measure agreement with experiment or justify a general ranking of programs.
