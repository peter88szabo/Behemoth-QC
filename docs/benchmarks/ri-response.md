# RI-MP2 and double hybrids · Scaling, memory and validation

**[All benchmarks](README.md)** · **[Input files and scripts](../../validation/ri_response/README.md)** · **[MP2 options](../methods/mp2.md)** · **[Double-hybrid options](../methods/double-hybrids.md)**

**2 January 2027 · Behemoth 0.1.0, source revision `49ed98a` · Linux, release build**

On phenylalanine with eight physical cores, the native ground-state energy and gradient took **17.18 s for RI-MP2** and **50.43 s for B2PLYP**. For the acetone B2PLYP Hessian the measured peak was **555.2 MiB** at the larger memory setting. The tables separate timing runs, force-constant checks and independent energy derivatives.

| Question | Test |
|---|---|
| How does performance change with core count? | [Phenylalanine, 1, 4 and 8 cores](#phenylalanine) |
| What does fitting the perturbative step change on a radical? | [Isoprene–OH doublet with a fitted UHF reference](#isoprene-oh) |
| How much memory do analytical force constants require? | [Formaldehyde and acetone](#analytical-hessians) |
| Do gradients match independent energy derivatives? | [PySCF and Psi4 comparisons](#independent-energy-and-gradient-checks) |

All comparisons use spherical cc-pVDZ with the chemical core frozen. RI-JK fits the Coulomb and exchange matrices in the reference calculation. RI-PT2 fits the integrals used for the perturbative energy and its derivatives. These two choices can use different auxiliary bases.

## Phenylalanine

The 23-atom neutral molecule has 223 spherical cc-pVDZ basis functions and 12 frozen 1s pairs. Each job starts from an atomic guess in an empty directory on an AMD Ryzen 7 PRO 7735U. One logical CPU per physical core was selected. Each time is a single wall-clock measurement from launch to exit, including the reference SCF. The timing runs used the native command line. No warm-up jobs or precomputed orbitals were supplied.

**One, four and eight cores.** Energy and energy plus analytical gradient are separate jobs. Each speedup divides that column's one-core time by its time on the indicated core count.

| Method | Cores | SCF cycles¹ | Energy (s) | Speedup | Energy + gradient (s) | Speedup | Peak MiB¹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RI-MP2 | 1 | 21 | 15.67 | 1.00× | 74.61 | 1.00× | 1,534.9 |
| RI-MP2 | 4 | 21 | 5.44 | 2.88× | 25.56 | 2.92× | 1,564.7 |
| RI-MP2 | 8 | 21 | 3.80 | 4.12× | 17.18 | 4.34× | 1,583.8 |
| B2PLYP | 1 | 16 | 41.20 | 1.00× | 316.97 | 1.00× | 4,837.9 |
| B2PLYP | 4 | 16 | 11.83 | 3.48× | 86.73 | 3.65× | 3,458.9 |
| B2PLYP | 8 | 16 | 7.15 | 5.76× | 50.43 | 6.29× | 3,474.1 |

¹ SCF cycle counts were the same in both jobs. The memory column is the gradient job's peak process RSS in MiB. The [job records](../../validation/ri_response/measurements.csv) include both memory measurements. The difference between the two times is only an estimate of the additional derivative work.

The fitted SCF uses `def2-universal-jkfit` for RHF and the automatic `cc-pvdz-ri-jk_mrcc` for B2PLYP. Both fit the perturbative integrals with `cc-pvdz-rifit`. The energy and density thresholds are 10⁻¹⁰ Eₕ and 10⁻⁸. B2PLYP uses the standard AMG grid with 75 radial shells per atom, at most 302 angular points per shell, angular tolerance 10⁻¹¹ and 271,142 retained points out of 272,370 planned. This is a fixed-geometry performance test.

**Time within the energy-plus-gradient jobs, in seconds.** 1e sums the overlap, kinetic and nuclear-attraction timers. RI-JK setup builds the fitted integral provider. J/K and XC are included in the SCF iteration timer. Whole SCF includes preparation. Wall includes the SCF. These counters overlap and should never be added together.

| Method | Cores | 1e | RI-JK setup | J/K | XC | SCF iterations | Whole SCF | Wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RI-MP2 | 1 | 0.635 | 5.072 | 5.879 | - | 6.234 | 11.946 | 74.61 |
| RI-MP2 | 4 | 0.189 | 1.675 | 2.088 | - | 2.379 | 4.247 | 25.56 |
| RI-MP2 | 8 | 0.122 | 1.002 | 1.483 | - | 1.750 | 2.877 | 17.18 |
| B2PLYP | 1 | 0.648 | 4.282 | 4.581 | 18.494 | 23.320 | 37.283 | 316.97 |
| B2PLYP | 4 | 0.165 | 1.387 | 1.346 | 5.053 | 6.564 | 10.537 | 86.73 |
| B2PLYP | 8 | 0.103 | 0.867 | 0.882 | 3.026 | 4.055 | 6.320 | 50.43 |

**Numerical repeatability.** The spread covers the six printed total energies per method. Max Δg compares each of 69 Cartesian components at four and eight cores with its one-core value. A zero means agreement at the printed precision of ten decimal places.

| Method | Total at 8 cores (Eₕ) | XC points | Energy spread (Eₕ) | Max Δg (Eₕ/bohr) |
| --- | ---: | ---: | ---: | ---: |
| RI-MP2 | −553.1762194499 | - | 1.93 × 10⁻¹² | 0 |
| B2PLYP | −554.2582059637 | 271,142 | 7.28 × 10⁻¹² | 0 |

On this geometry the energy-plus-gradient jobs gained 4.34× for RI-MP2 and 6.29× for B2PLYP from one to eight cores. This comparison does not establish a general scaling law. The [gradient table](../../validation/ri_response/gradients.csv) preserves atom ordering.

## Isoprene-OH

The 15-atom neutral radical is a doublet with 24 α electrons, 23 β electrons and 129 spherical cc-pVDZ functions. Both jobs use `UHF-RIJK` with `def2-universal-jkfit` for J/K and six frozen pairs. The two calculations differ in the correlation step. [UMP2](../../validation/ri_response/inputs/isoprene-ump2.inp) builds conventional four-centre integrals after the fitted reference. [RI-UMP2](../../validation/ri_response/inputs/isoprene-ri-ump2.inp) uses `cc-pvdz-rifit`.

**Eight-core energy plus analytical gradient.** The integral column times only the separate four-centre build. Wall includes all steps. Both codes find ⟨S²⟩ close to 0.95826. The excess over the pure-doublet value of 0.75 is significant. Agreement here tests the same spin-contaminated determinant.

| Correlation | SCF cycles | ⟨S²⟩ | SCF (s) | Post-SCF ERIs (s) | Wall (s) | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| UMP2 | 18 | 0.958259 | 0.986 | 0.787 | 12.02 | 726.5 |
| RI-UMP2 | 18 | 0.958259 | 0.940 | - | 4.21 | 546.7 |

**Independent oxygen check.** Δ means Behemoth minus PySCF. Both gradient columns and their difference refer to the x coordinate of oxygen, atom 11, in Eₕ/bohr. PySCF used its conventional UMP2 and DF-UMP2 solvers on the same fitted UHF reference at each geometry. Central energy differences with steps 0.0004 and 0.0002 bohr were extrapolated to zero step. The [five geometries' results](../../validation/ri_response/radical_pyscf.json) support this one coordinate. The NH₂ checks below test all coordinates.

| Correlation | Behemoth (Eₕ) | ΔE (Eₕ) | Behemoth gₓ | PySCF slope | Δgₓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| UMP2 | −270.2381132966 | 4.19 × 10⁻⁸ | -0.0187838533 | -0.0187838280 | −2.53 × 10⁻⁸ |
| RI-UMP2 | −270.2380039070 | 4.19 × 10⁻⁸ | -0.0187647726 | -0.0187647475 | −2.51 × 10⁻⁸ |

Changing the MP2 integral treatment at fixed RI-JK UHF changed the total energy by +109.39 µEₕ. It reduced the measured time from 12.02 to 4.21 s. The separate comparisons against PySCF use the matching choice of MP2 integrals in each row.

## Analytical Hessians

**B2PLYP/cc-pVDZ at fixed coordinates, eight cores.** Each row is a separate analytical Hessian run with RI-JK (`cc-pvdz-ri-jk_mrcc`), RI-PT2 (`cc-pvdz-rifit`) and standard AMG pruning. The structured `--json` interface preserves the full Cartesian matrix. The two heavy-atom 1s orbitals of formaldehyde and all four core orbitals of acetone stay frozen in PT2. The geometry is held fixed across the two input memory budgets. RSS is GNU time's peak resident memory for the entire process. The input budget sets the workspace allowance and does not guarantee a process RSS ceiling.

| System | Budget (MiB) | XC points | SCF cycles | Energy (Eₕ) | Wall (s) | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H₂CO | 17,500 | 47,705 | 12 | −114.4002351493 | 2.56 | 93.7 |
| H₂CO | 163 | 47,705 | 12 | −114.4002351493 | 2.57 | 93.9 |
| Acetone | 17,500 | 117,435 | 13 | −192.9590325028 | 43.92 | 555.2 |
| Acetone | 1,100 | 117,435 | 13 | −192.9590325028 | 43.53 | 575.8 |

**Changing the budget.** All 144 H₂CO matrix entries agree within 6.48 × 10⁻¹⁴ Eₕ/bohr². All 900 acetone entries agree to the precision of the saved numbers. The [complete matrices](../../validation/ri_response/force_matrices.csv) are in Cartesian order before mass weighting and projection. These tests do not establish equilibrium geometries or vibrational spectra.

**Independent check of the force constants.** A separate four-core formaldehyde calculation tightened the SCF energy and density thresholds to 10⁻¹² Eₕ and 10⁻¹⁰. Twenty-four new analytical gradients at ±10⁻⁴ bohr give all 12 columns by central differences. The maximum absolute error is 1.50 × 10⁻⁸ Eₕ/bohr² and the RMS error is 2.50 × 10⁻⁹ Eₕ/bohr². The maximum translational sum is 2.08 × 10⁻¹³ Eₕ/bohr². The angular rule is held fixed. The number of points left after dropping exactly zero partition weights can vary with the displacement. The [force-constant check](../../validation/ri_response/hessian.csv) includes that count at each geometry.

The solver packs symmetric doubles responses, contracts fitted derivatives in the auxiliary basis and regenerates blocks of AO values when needed. This changes temporary storage. The correlation space, fitting bases, grid and analytical response equations stay fixed.

## Independent energy and gradient checks

**How to read the tables.** ΔE is the Behemoth total minus the independent value in Eₕ. Max Δg is the largest absolute difference between an analytical Behemoth derivative and an independent energy derivative over *all* Cartesian coordinates of that system. The first table separates the errors in the reference energy and in the scaled perturbative correction. Their maxima can occur on different cases. The following tables give the individual results. Cycle and XC-point counts belong to Behemoth. The same Behemoth run supplies a given comparison in both tables.

| Reference | Cases | Coordinates | Max abs. ΔSCF (Eₕ) | Max abs. ΔPT2 (Eₕ) | Max abs. ΔE (Eₕ) | Max Δg (Eₕ/bohr) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PySCF 2.12.1 | 13 | 129 | 7.67 × 10⁻¹³ | 8.52 × 10⁻¹¹ | 8.53 × 10⁻¹¹ | 1.66 × 10⁻⁷ |
| Psi4 1.11 | 8 | 84 | 1.22 × 10⁻⁸ | 4.99 × 10⁻¹¹ | 1.22 × 10⁻⁸ | 7.35 × 10⁻⁷ |

For each coordinate, an independent SCF and perturbative energy calculation at each of four displacements gives a central derivative at two step sizes. With h = 0.0002 bohr and D(h) = [E(+h) − E(−h)]/(2h), the comparison uses [4D(h/2) − D(h)]/3. No displaced energy enters Behemoth's analytical gradient. The 21 comparisons sample 213 components, with some Behemoth gradients checked against two independent codes.

All references use spherical cc-pVDZ, the same atom order, 1 Å = 1.8897259886 bohr and a frozen 1s pair per heavy atom. Each fitted SCF uses `def2-universal-jkfit`. All perturbative terms use `cc-pvdz-rifit` (called `cc-pvdz-ri` in the reference scripts) except conventional UMP2. These small DFT cases use unpruned 99 × 590 quadrature per atom. The packages can use different point partitions and zero-weight filters. The larger timing jobs above use a separate grid protocol.

**PySCF 2.12.1.** The independent calculation uses analytically specified hybrid references and explicit occupied-pair sums. PySCF supplies the AO integrals. The script constructs fitted pair integrals with an independent Cholesky solve in the auxiliary basis. [Pair components and spin weights](../../validation/ri_response/pairs.csv) allow the total correction to be reconstructed.

| Molecule | Method | SCF J/K | Cycles | XC points | Behemoth (Eₕ) | ΔE (Eₕ) | Max Δg (Eₕ/bohr) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| H₂O | B2PLYP | Conventional | 21 | 174,930 | −76.3527826433 | −1.85 × 10⁻¹³ | 2.27 × 10⁻⁹ |
| H₂O | B2PLYP | RI-JK | 33 | 174,930 | −76.3527743827 | 0 | 2.18 × 10⁻⁹ |
| H₂O | B2GP-PLYP | Conventional | 17 | 174,930 | −76.3361737787 | 0 | 1.18 × 10⁻⁸ |
| H₂O | B2GP-PLYP | RI-JK | 13 | 174,930 | −76.3361557629 | 0 | 8.03 × 10⁻⁹ |
| H₂CO | B2PLYP | Conventional | 24 | 233,170 | −114.4003165121 | −9.38 × 10⁻¹³ | 1.66 × 10⁻⁷ |
| H₂CO | B2PLYP | RI-JK | 24 | 233,170 | −114.4002955044 | 1.08 × 10⁻¹¹ | 1.66 × 10⁻⁷ |
| H₂CO | B2GP-PLYP | Conventional | 14 | 233,170 | −114.3719600033 | −3.44 × 10⁻¹² | 1.06 × 10⁻⁷ |
| H₂CO | B2GP-PLYP | RI-JK | 28 | 233,170 | −114.3719238616 | 1.32 × 10⁻¹² | 1.27 × 10⁻⁷ |
| NH₂ | UMP2 | RI-JK | 14 | - | −55.7039610621 | −8.53 × 10⁻¹¹ | 8.42 × 10⁻⁹ |
| NH₂ | RI-UMP2 | RI-JK | 14 | - | −55.7039433767 | −8.51 × 10⁻¹¹ | 8.38 × 10⁻⁹ |
| H₂O | PBE0-2 | RI-JK | 15 | 174,930 | −76.2945230145 | −1.73 × 10⁻¹² | 1.60 × 10⁻⁸ |
| H₂O | SOS0-PBE0-2 | RI-JK | 15 | 174,930 | −76.2942904451 | −2.15 × 10⁻¹² | 1.82 × 10⁻⁸ |
| NH₂ | UKS B2PLYP | Conventional | 15 | 174,962 | −55.8122896274 | −4.33 × 10⁻¹³ | 1.19 × 10⁻⁹ |

**Psi4 1.11.** Psi4 calls its named B2PLYP and B2GP-PLYP functions with DF-MP2. Conventional in the SCF column means four-centre J/K. It leaves the perturbative fit enabled.

| Molecule | Method | SCF J/K | Cycles | XC points | Behemoth (Eₕ) | ΔE (Eₕ) | Max Δg (Eₕ/bohr) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| H₂O | B2PLYP | Conventional | 21 | 174,930 | −76.3527826433 | −1.22 × 10⁻⁸ | 6.28 × 10⁻⁸ |
| H₂O | B2PLYP | RI-JK | 33 | 174,930 | −76.3527743827 | −1.22 × 10⁻⁸ | 2.34 × 10⁻⁷ |
| H₂O | B2GP-PLYP | Conventional | 17 | 174,930 | −76.3361737787 | −9.35 × 10⁻⁹ | 4.78 × 10⁻⁸ |
| H₂O | B2GP-PLYP | RI-JK | 13 | 174,930 | −76.3361557629 | −9.36 × 10⁻⁹ | 2.33 × 10⁻⁷ |
| H₂CO | B2PLYP | Conventional | 24 | 233,170 | −114.4003165121 | −9.26 × 10⁻¹⁰ | 1.80 × 10⁻⁷ |
| H₂CO | B2PLYP | RI-JK | 24 | 233,170 | −114.4002955044 | −9.81 × 10⁻¹⁰ | 7.35 × 10⁻⁷ |
| H₂CO | B2GP-PLYP | Conventional | 14 | 233,170 | −114.3719600033 | −7.16 × 10⁻¹⁰ | 1.37 × 10⁻⁷ |
| H₂CO | B2GP-PLYP | RI-JK | 28 | 233,170 | −114.3719238616 | −7.74 × 10⁻¹⁰ | 7.29 × 10⁻⁷ |

**Spin weighting at fixed orbitals.** B2PLYP uses 53% HF exchange and 0.27 times both PT2 pair energies. B2GP-PLYP uses 65% HF exchange and 0.36 times both. As a separate check, PBE0-2 and SOS0-PBE0-2 on water share the same fitted reference with HF fraction ∛(1/2) and PBE correlation weight 1/2. Their unscaled opposite-spin (OS) and same-spin (SS) pair sums are −0.1614430369 and −0.0542794845 Eₕ. The different OS and SS weights give the following energies.

| Method | OS coefficient | SS coefficient | SCF (Eₕ) | PT2 (Eₕ) | Total (Eₕ) |
| --- | ---: | ---: | ---: | ---: | ---: |
| PBE0-2 | 1/2 | 1/2 | −76.1866617538 | -0.1078612607 | −76.2945230145 |
| SOS0-PBE0-2 | 2/3 | 0 | −76.1866617538 | -0.1076286913 | −76.2942904451 |

Solving the two weighting equations for the unscaled Behemoth contributions gives differences of −3.13 × 10⁻¹² Eₕ for OS and −2.19 × 10⁻¹³ Eₕ for SS relative to the explicit PySCF pair sums.

### Effect of the two independent fits

**What changes when only one setting changes?** Each row subtracts two calculations in each code at the same geometry. For the first eight rows the reference changes from four-centre (4c) J/K to RI-JK while correlation remains fitted. The next row changes only the correlation integrals on fitted UHF. The last row changes only the spin weights. The shift columns are Behemoth values in microhartree units. Errors are the differences between the shifts in the two codes, in atomic units. Max error is computed component by component before taking the largest magnitude.

| Molecule | Method | Change | Check | Shift (µEₕ) | Error (Eₕ) | Max gradient shift (µEₕ/bohr) | Max error (Eₕ/bohr) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| H₂O | B2PLYP | RI-JK − 4c J/K | PySCF | +8.261 | 1.85 × 10⁻¹³ | 8.857 | 3.15 × 10⁻⁹ |
| H₂O | B2PLYP | RI-JK − 4c J/K | Psi4 | +8.261 | −6.65 × 10⁻¹² | 8.857 | 2.45 × 10⁻⁷ |
| H₂O | B2GP-PLYP | RI-JK − 4c J/K | PySCF | +18.016 | 0 | 10.307 | 1.55 × 10⁻⁸ |
| H₂O | B2GP-PLYP | RI-JK − 4c J/K | Psi4 | +18.016 | −6.38 × 10⁻¹² | 10.307 | 2.41 × 10⁻⁷ |
| H₂CO | B2PLYP | RI-JK − 4c J/K | PySCF | +21.008 | 1.17 × 10⁻¹¹ | 34.538 | 2.38 × 10⁻⁷ |
| H₂CO | B2PLYP | RI-JK − 4c J/K | Psi4 | +21.008 | −5.50 × 10⁻¹¹ | 34.538 | 7.37 × 10⁻⁷ |
| H₂CO | B2GP-PLYP | RI-JK − 4c J/K | PySCF | +36.142 | 4.76 × 10⁻¹² | 40.985 | 1.30 × 10⁻⁷ |
| H₂CO | B2GP-PLYP | RI-JK − 4c J/K | Psi4 | +36.142 | −5.80 × 10⁻¹¹ | 40.985 | 7.31 × 10⁻⁷ |
| NH₂ | RI-UMP2 | RI − 4c PT2 | PySCF | +17.685 | 1.49 × 10⁻¹³ | 16.101 | 4.57 × 10⁻¹¹ |
| H₂O | SOS0-PBE0-2 | SOS0 − PBE0-2 | PySCF | +232.569 | −4.12 × 10⁻¹³ | 1234.772 | 2.22 × 10⁻⁹ |

For NH₂ the change in gradient from fitting the MP2 step reaches 16.101 µEₕ/bohr. The independently calculated effect agrees within 4.57 × 10⁻¹¹ Eₕ/bohr. The much smaller residual separates the numerical agreement between codes from the actual effect of the approximation. The [paired shifts](../../validation/ri_response/changes.csv) include both independent energies as differences.

The full [energies](../../validation/ri_response/energies.csv) and [Cartesian checks](../../validation/ri_response/components.csv) retain the signed differences. Agreement with independent calculations tests implementation of the specified approximations. It does not measure agreement with experiment.
