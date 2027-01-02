# Analytical gradients for MP2, RI-MP2 and B2PLYP

**[Validation and speed tests](README.md)** · **[Inputs and reproduction](../../validation/pt2_gradients/README.md)** · **[Energies and timings](../../validation/pt2_gradients/measurements.csv)** · **[Cartesian gradients](../../validation/pt2_gradients/gradients.csv)**

**[RI-MP2 and B2PLYP on 1, 4 and 8 cores](ri-response.md#phenylalanine)** · **[Independent checks against PySCF and Psi4](ri-response.md#independent-energy-and-gradient-checks)**

These Behemoth calculations measure ground-state total energies and analytical nuclear gradients at fixed geometries. The main test is neutral phenylalanine with 23 atoms, 223 spherical cc-pVDZ basis functions and 69 Cartesian derivatives. Acetone and formaldehyde test the same options on smaller systems.

## Eight-core calculations

Each row gives **one complete energy and gradient run**, including reference SCF. The wall time runs from launch to exit. Peak RSS is the maximum resident memory recorded by GNU time. The [core scaling table](scaling.md#behemoth-single-points-and-analytical-gradients) includes the same two fitted-reference MP2 jobs and their one- and four-core counterparts. These are single measurements on an AMD Ryzen 7 PRO 7735U.

The two fit columns are independent. **SCF J/K** specifies the Coulomb and exchange treatment in RHF or RKS. **PT2** specifies the integrals for second-order correlation. MP2 with RI in the PT2 column is RI-MP2. B2PLYP uses RI-JK and RI-PT2 by default for this basis. The [double-hybrid manual](../methods/double-hybrids.md) shows how to select either fit.

### Phenylalanine

| Molecule | Method | SCF J/K | PT2 | Cycles | Energy (Eₕ) | Wall (s) | Peak RSS (GiB) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| Phenylalanine | MP2 | Four-centre | Four-centre | 17 | -553.176732862342 | 85.11 | 8.753 |
| Phenylalanine | MP2 | Four-centre | RI | 17 | -553.176628607098 | 62.82 | 3.667 |
| Phenylalanine | MP2 | RI-JK | Four-centre | 21 | -553.176323889657 | 101.40 | 3.867 |
| Phenylalanine | MP2 | RI-JK | RI | 21 | -553.176219449901 | 25.07 | 1.549 |
| Phenylalanine | B2PLYP | RI-JK | RI | 16 | -554.258205963702 | 57.19 | 3.577 |
| Phenylalanine | B2PLYP | RI-JK | Four-centre | 16 | -554.258216080676 | 132.58 | 5.892 |

### Acetone and formaldehyde

| Molecule | Method | SCF J/K | PT2 | Cycles | Energy (Eₕ) | Wall (s) | Peak RSS (GiB) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| Acetone | MP2 | Four-centre | Four-centre | 14 | -192.576298785140 | 1.85 | 0.225 |
| Acetone | MP2 | Four-centre | RI | 14 | -192.576238695859 | 2.00 | 0.173 |
| Acetone | B2PLYP | RI-JK | RI | 13 | -192.959032502794 | 8.12 | 0.609 |
| Acetone | B2PLYP | RI-JK | Four-centre | 13 | -192.959044076333 | 9.50 | 0.663 |
| Formaldehyde | B2PLYP | RI-JK | RI | 12 | -114.400235149340 | 0.56 | 0.153 |
| Formaldehyde | B2PLYP | RI-JK | Four-centre | 12 | -114.400229906613 | 0.64 | 0.157 |
| Formaldehyde | B2PLYP | Four-centre | RI | 11 | -114.400316553965 | 0.58 | 0.152 |

## Independent energy derivatives

For each method, two single-point calculations displaced the x coordinate of oxygen atom 2 in phenylalanine. All other coordinates, the core selection, orbital basis, SCF fit and PT2 treatment were fixed. Each point used a fresh SCF. The nominal step was 0.00015 bohr in either direction. The difference quotient uses the actual coordinate separation after conversion by the XYZ reader.

$$
g_{x,2}^{\mathrm{FD}} = \frac{E(x_+) - E(x_-)}{x_+ - x_-}.
$$

The first two numerical columns are signed derivatives in Eₕ/bohr. The last column gives the absolute difference in µEₕ/bohr. This checks one component of each analytical gradient. It tests differentiation of the selected energy expression.

| Method | SCF J/K | PT2 | Analytical | Finite difference | Absolute difference |
| :--- | :--- | :--- | ---: | ---: | ---: |
| MP2 | RI-JK | Four-centre | -0.0142222173 | -0.0142222396 | 0.0223 |
| MP2 | RI-JK | RI | -0.0142715255 | -0.0142715482 | 0.0227 |
| B2PLYP | RI-JK | RI | -0.0186129849 | -0.0186130495 | 0.0646 |
| B2PLYP | RI-JK | Four-centre | -0.0185990691 | -0.0185991343 | 0.0652 |

## Numerical effect of the correlation fit

Each pair uses the same SCF prescription, geometry and frozen core. ΔE is the fitted PT2 total energy minus the four-centre PT2 total energy. The last two columns give the maximum absolute and RMS changes over all 3N gradient components. These changes measure the correlation fitting approximation. The derivative check above instead holds the approximation fixed.

| Molecule | Method | SCF J/K | ΔE (µEₕ) | Max Δg (µEₕ/bohr) | RMS Δg (µEₕ/bohr) |
| :--- | :--- | :--- | ---: | ---: | ---: |
| Phenylalanine | MP2 | Four-centre | +104.255 | 49.317 | 18.321 |
| Phenylalanine | MP2 | RI-JK | +104.440 | 49.308 | 18.320 |
| Acetone | MP2 | Four-centre | +60.089 | 59.908 | 16.241 |
| Phenylalanine | B2PLYP | RI-JK | +10.117 | 14.425 | 5.213 |
| Acetone | B2PLYP | RI-JK | +11.574 | 17.489 | 4.595 |
| Formaldehyde | B2PLYP | RI-JK | -5.243 | 16.220 | 6.231 |

## SCF and integral timings on phenylalanine

These values come from the same eight-core runs with fitted references. Times are in seconds. The integral setup total includes the one-electron integrals, AO transformation and RI-JK setup. The SCF total includes integral setup and Fock or hybrid J/K construction. XC is the fused numerical integration timer for B2PLYP. The timers overlap. A dash means no separate timer is available for that step.

| Method | SCF J/K | PT2 | One-electron | RI-JK setup | Integral setup total | Fock or J/K | XC | SCF total | Four-centre ERIs after SCF |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MP2 | RI-JK | Four-centre | 0.111 | 0.999 | 1.113 | 1.452 | — | 2.827 | 5.304 |
| MP2 | RI-JK | RI | 0.108 | 1.022 | 1.132 | 1.462 | — | 2.859 | — |
| B2PLYP | RI-JK | RI | 0.114 | 0.844 | 0.960 | 0.871 | 2.914 | 6.241 | — |
| B2PLYP | RI-JK | Four-centre | 0.114 | 0.885 | 1.001 | 0.870 | 2.979 | 6.220 | — |

## Memory-limited runs

Two additional phenylalanine calculations used eight cores, `memory = 8192` MiB and a Linux address-space limit of 8 GiB. Each row compares the result with the corresponding eight-core RI-JK HF calculation above. The native output prints fewer decimal places than JSON. The differences include that rounding.

| Method | SCF cycles | Wall (s) | Peak RSS (GiB) | Absolute ΔE (Eₕ) | Max Δg (Eₕ/bohr) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| MP2 | 21 | 106.70 | 3.848 | 4.32e-12 | 4.85e-11 |
| RI-MP2 | 21 | 32.11 | 1.533 | 4.55e-12 | 4.95e-11 |

## Computational settings

- All molecules are neutral singlets with the spherical cc-pVDZ basis. The SCF includes all electrons. PT2 freezes 12 occupied spatial orbitals for phenylalanine, four for acetone and two for formaldehyde.
- Fitted HF uses `def2-universal-jkfit`. B2PLYP with automatic RI-JK uses `cc-pvdz-ri-jk_mrcc`. All fitted correlation terms use `cc-pvdz-rifit`. The two B2PLYP spin components each carry a factor of 0.27.
- The SCF allows 150 cycles with energy and density thresholds of 10⁻¹⁰ Eₕ and 10⁻⁸. The [B2PLYP grid](grids.md#b2plyp-analytical-gradients) uses AMG pruning and a fixed angular topology during each run.
- One physical core per worker, one BLAS thread and one calculation at a time. The analytical and displaced-energy jobs are distinct. The finite-difference jobs contribute no time to the analytical measurements.

[MP2 settings](../methods/mp2.md) · [Double-hybrid settings](../methods/double-hybrids.md) · [Check the numerical records](../../validation/pt2_gradients/verify.py)
