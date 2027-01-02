# Isoprene–OH · cc-pVDZ · eight cores

[Validation and speed tests](README.md) · [Calculation settings](protocol.md) · [Reproduce a calculation](../../validation/cc_pvdz_20270102/README.md)

**[UMP2 and RI-UMP2 on an RI-JK UHF reference](ri-response.md#isoprene-oh)**

The neutral isoprene–OH radical has 15 atoms, 47 electrons, 24 α and 23 β electrons, and 129 spherical basis functions. Each calculation starts from the same doublet geometry.

[Cartesian coordinates](../../validation/cc_pvdz_20270102/geometries/isoprene-oh.xyz) · [Integral and Fock timings](timers.md#isoprene-oh) · [Grid checks](grids.md) · [SCF scaling](scaling.md)

**Reading the tables.** Each completed calculation starts in a fresh directory. SCF, correlation and gradient times are in seconds. **Wall** is the independently measured time from launch to exit, including the reference calculation. Cycles count iterations reported by the SCF solver. The [timing definitions](protocol.md#timers) explain why individual counters can overlap.

ΔE is the program’s total energy minus Behemoth’s in µEₕ. Max Δg and RMS Δg are the largest absolute and root-mean-square differences over all 45 Cartesian gradient components in µEₕ/bohr. “ref.” identifies the value used for subtraction. A dash means no quantity was measured.

A pure doublet has ⟨S²⟩ = 0.75. The UHF determinants give about 0.9583 and the PBE0 determinants about 0.7894. The programs agree on the reference solutions, including the excess spin. This test measures implementation agreement. It cannot establish the accuracy of unrestricted MP2 for this radical.

## RI-UMP2 on UHF

Conventional UHF supplies the orbitals. RI fits both spin channels in the correlation step. Six doubly occupied core orbitals stay frozen.

| Program | SCF build | Cycles | Energy (Eₕ) | ΔE (µEₕ) | ⟨S²⟩ | SCF (s) | Corr. (s) | **Wall (s)** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | conventional | 18 | -270.2381781676 | ref. | 0.958277 | 1.921 | — | **2.284** |
| PySCF | conventional | 30 | -270.2381782267 | -0.0592 | 0.958276 | 2.377 | 0.156 | **3.295** |
| Psi4 | conventional | 16 | -270.2381781862 | -0.0186 | 0.958277 | 7.203 | 0.777 | **9.007** |

Separating the SCF and correlation terms shows where the total energy differences arise. Both differences use Behemoth in this table as the reference.

| Program | Reference (Eₕ) | Correlation (Eₕ) | Δ reference (µEₕ) | Δ correlation (µEₕ) |
| :--- | ---: | ---: | ---: | ---: |
| Behemoth | -269.4049502977 | -0.8332278699 | ref. | ref. |
| PySCF | -269.4049503121 | -0.8332279146 | -0.0144 | -0.0448 |
| Psi4 | -269.4049503122 | -0.8332278740 | -0.0145 | -0.0041 |

## UKS-PBE0

The SCF uses conventional Coulomb and exchange integrals. The timed calculation includes the analytical nuclear gradient.

| Program | SCF build | Cycles | Energy (Eₕ) | ΔE (µEₕ) | ⟨S²⟩ | SCF (s) | Grad. (s) | **Wall (s)** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | conventional | 19 | -270.7848486551 | ref. | 0.789384 | 6.702 | 5.216 | **12.178** |
| PySCF | conventional | 24 | -270.7848486770 | -0.0219 | 0.789384 | 31.217 | 14.295 | **46.277** |
| Psi4 | conventional | 16 | -270.7848657243 | -17.0692 | 0.789383 | 12.315 | 4.383 | **17.844** |

The SCF grid and gradient check use the same run as the energy above, where available. Counts are the grid sizes reported by each program after its own point selection.

| Program | Radial | Angular | XC points | Max Δg (µEₕ/bohr) | RMS Δg (µEₕ/bohr) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 75 | 302 | 338,548 | ref. | ref. |
| PySCF | 75 | 302 | 339,752 | 0.0778 | 0.0318 |
| Psi4 | 75 | 302 | 316,281 | 172.7690 | 44.1148 |

## UKS-PBE0 with fitted J/K

The SCF uses fitting. The timed calculation includes the analytical nuclear gradient.

| Program | SCF build | Cycles | Energy (Eₕ) | ΔE (µEₕ) | ⟨S²⟩ | SCF (s) | Grad. (s) | **Wall (s)** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | RI-JK | 17 | -270.7849280117 | ref. | 0.789378 | 5.466 | 1.146 | **6.831** |
| PySCF | RI-JK | 24 | -270.7849280336 | -0.0219 | 0.789378 | 29.318 | 8.285 | **38.288** |
| Psi4 | RI-JK | 16 | -270.7849450810 | -17.0693 | 0.789378 | 7.272 | 1.630 | **10.082** |

The SCF grid and gradient check use the same run as the energy above, where available. Counts are the grid sizes reported by each program after its own point selection.

| Program | Radial | Angular | XC points | Max Δg (µEₕ/bohr) | RMS Δg (µEₕ/bohr) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 75 | 302 | 338,548 | ref. | ref. |
| PySCF | 75 | 302 | 339,752 | 0.0797 | 0.0326 |
| Psi4 | 75 | 302 | 316,281 | 172.8309 | 44.1176 |

This comparison uses conventional UHF for all RI-UMP2 calculations. To fit the UHF step as well, see the [RI-JK UHF and RI-UMP2 example](../methods/mp2.md#open-shell-mp2-with-an-ri-jk-reference). The two choices give different reference orbitals.

**Source tables** · [All energies, timings and spin diagnostics](data/ground.csv) · [All Cartesian gradient components](data/gradients.csv) · [Integration grids](data/grids.csv)
