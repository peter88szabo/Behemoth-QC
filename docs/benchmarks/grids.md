# DFT grids and gradient checks

[Validation and speed tests](README.md) · [Calculation settings](protocol.md) · [Reproduce a calculation](../../validation/cc_pvdz_20270102/README.md)

The cross-program timing runs set 75 radial points per atom and 302 angular points per shell, with angular pruning disabled in Behemoth, PySCF and Psi4. Psi4 calls its unpruned grid “flat”. Each code can eliminate negligible weights or pad batches. The number of evaluated or stored points therefore differs even with the same nominal grid.

The tables report one copy of each grid as printed by the program. Multiplying those numbers by the number of cycles would not measure the actual work. The [gradient file](data/gradients.csv) contains all signed Cartesian components in Eₕ/bohr.

## Phenylalanine

**SCF quadrature.** These settings apply to the PBE0 and ωB97X calculations on [this geometry](phenylalanine.md). Rows with identical settings across methods and core counts appear once.

| Program | Radial | Angular | Radial scheme | Partition | Pruning | Reported points |
| :--- | ---: | ---: | :--- | :--- | :--- | ---: |
| Behemoth | 75 | 302 | Treutler–Ahlrichs M4 | Becke, Bragg–Slater | none | 519,096 |
| PySCF | 75 | 302 | Treutler–Ahlrichs M4 | Becke, Bragg | none | 520,952 |
| Psi4 | 75 | 302 | Treutler | Becke | flat | 475,861 |

**PBE0** · The first pair compares signed ΔE (µEₕ) against Behemoth on the timed and finer grids. The second pair compares max absolute Δg (µEₕ/bohr). The last column changes the grid within each program. Point and cycle counts refer to the refined calculation.

| Program | Finer grid | Points | Cycles | ΔE timed | ΔE fine | Δg timed | Δg fine | Own Δg |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 150 × 590 | 2,027,688 | 16 | ref. | ref. | ref. | ref. | 428.846 |
| PySCF | 150 × 590 | 2,035,504 | 21 | +0.001 | +0.001 | 0.116 | 0.116 | 428.846 |
| Psi4 | 150 × 590 | 1,842,691 | 13 | +9.426 | -0.567 | 388.037 | 52.990 | 89.050 |

For Psi4 versus Behemoth the largest component difference falls from 388.037 to 52.990 µEₕ/bohr. The reduction shows how strongly the timed comparison depends on quadrature.

**ωB97X with fitted J/K** · The first pair compares signed ΔE (µEₕ) against Behemoth on the timed and finer grids. The second pair compares max absolute Δg (µEₕ/bohr). The last column changes the grid within each program. Point and cycle counts refer to the refined calculation.

| Program | Finer grid | Points | Cycles | ΔE timed | ΔE fine | Δg timed | Δg fine | Own Δg |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 150 × 590 | 2,027,688 | 16 | ref. | ref. | ref. | ref. | 190.898 |
| PySCF | 150 × 590 | 2,035,504 | 22 | +0.029 | +0.029 | 0.132 | 0.136 | 190.895 |
| Psi4 | 150 × 590 | 1,842,691 | 13 | +6.341 | +0.109 | 282.729 | 25.906 | 180.910 |

## Isoprene–OH

**SCF quadrature.** These settings apply to the PBE0 calculations on [this geometry](isoprene-oh.md). Rows with identical settings across methods and core counts appear once.

| Program | Radial | Angular | Radial scheme | Partition | Pruning | Reported points |
| :--- | ---: | ---: | :--- | :--- | :--- | ---: |
| Behemoth | 75 | 302 | Treutler–Ahlrichs M4 | Becke, Bragg–Slater | none | 338,548 |
| PySCF | 75 | 302 | Treutler–Ahlrichs M4 | Becke, Bragg | none | 339,752 |
| Psi4 | 75 | 302 | Treutler | Becke | flat | 316,281 |

**UKS-PBE0** · The first pair compares signed ΔE (µEₕ) against Behemoth on the timed and finer grids. The second pair compares max absolute Δg (µEₕ/bohr). The last column changes the grid within each program. Point and cycle counts refer to the refined calculation.

| Program | Finer grid | Points | Cycles | ΔE timed | ΔE fine | Δg timed | Δg fine | Own Δg |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 150 × 590 | 1,322,505 | 19 | ref. | ref. | ref. | ref. | 201.712 |
| PySCF | 150 × 590 | 1,327,504 | 24 | -0.022 | -0.022 | 0.078 | 0.078 | 201.712 |
| Psi4 | 150 × 590 | 1,224,577 | 16 | -17.069 | +1.360 | 172.769 | 18.741 | 62.440 |

For Psi4 versus Behemoth the largest component difference falls from 172.769 to 18.741 µEₕ/bohr. The reduction shows how strongly the timed comparison depends on quadrature.

## Formaldehyde

**SCF quadrature.** These settings apply to the PBE0 and ωB97X calculations on [this geometry](formaldehyde.md). Rows with identical settings across methods and core counts appear once.

| Program | Radial | Angular | Radial scheme | Partition | Pruning | Reported points |
| :--- | ---: | ---: | :--- | :--- | :--- | ---: |
| Behemoth | 75 | 302 | Treutler–Ahlrichs M4 | Becke, Bragg–Slater | none | 90,391 |
| PySCF | 75 | 302 | Treutler–Ahlrichs M4 | Becke, Bragg | none | 90,600 |
| Psi4 | 75 | 302 | Treutler | Becke | flat | 86,916 |

**PBE0** · The first pair compares signed ΔE (µEₕ) against Behemoth on the timed and finer grids. The second pair compares max absolute Δg (µEₕ/bohr). The last column changes the grid within each program. Point and cycle counts refer to the refined calculation.

| Program | Finer grid | Points | Cycles | ΔE timed | ΔE fine | Δg timed | Δg fine | Own Δg |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 150 × 590 | 353,234 | 11 | ref. | ref. | ref. | ref. | 3.195 |
| PySCF | 150 × 590 | 354,000 | 11 | -0.002 | -0.002 | 0.157 | 0.157 | 3.195 |
| Psi4 | 150 × 590 | 337,255 | 10 | +0.109 | -0.001 | 12.196 | 0.509 | 9.663 |

For Psi4 versus Behemoth the largest component difference falls from 12.196 to 0.509 µEₕ/bohr. The reduction shows how strongly the timed comparison depends on quadrature.

**ωB97X** · The first pair compares signed ΔE (µEₕ) against Behemoth on the timed and finer grids. The second pair compares max absolute Δg (µEₕ/bohr). The last column changes the grid within each program. Point and cycle counts refer to the refined calculation.

| Program | Finer grid | Points | Cycles | ΔE timed | ΔE fine | Δg timed | Δg fine | Own Δg |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 150 × 590 | 353,234 | 12 | ref. | ref. | ref. | ref. | 261.999 |
| PySCF | 150 × 590 | 354,000 | 12 | -0.002 | -0.002 | 0.158 | 0.158 | 261.999 |
| Psi4 | 150 × 590 | 337,255 | 10 | +0.856 | +0.023 | 341.028 | 8.627 | 106.845 |
| Behemoth | 200 × 974 | 777,426 | 12 | ref. | ref. | ref. | ref. | 269.290 |
| PySCF | 200 × 974 | 779,200 | 12 | -0.002 | -0.002 | 0.158 | 0.158 | 269.290 |
| Psi4 | 200 × 974 | 737,396 | 10 | +0.856 | +0.003 | 341.028 | 2.779 | 112.315 |

**ωB97X with fitted J/K** · The first pair compares signed ΔE (µEₕ) against Behemoth on the timed and finer grids. The second pair compares max absolute Δg (µEₕ/bohr). The last column changes the grid within each program. Point and cycle counts refer to the refined calculation.

| Program | Finer grid | Points | Cycles | ΔE timed | ΔE fine | Δg timed | Δg fine | Own Δg |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Behemoth | 150 × 590 | 353,234 | 12 | ref. | ref. | ref. | ref. | 261.995 |
| PySCF | 150 × 590 | 354,000 | 12 | +0.007 | +0.007 | 0.173 | 0.172 | 261.999 |
| Psi4 | 150 × 590 | 337,255 | 10 | +0.425 | -0.409 | 346.391 | 13.952 | 106.843 |

## B2PLYP analytical gradients

The separate [Behemoth PT2 tests](pt2-gradients.md) use the default AMG angular pruning with 75 Treutler–Ahlrichs M4 radial points per atom, 26 to 302 Lebedev points per shell and Becke partitioning with Bragg–Slater radii. The angular tolerance is 10⁻¹¹ and the grid tolerance is 10⁻¹⁰. The program fixes the angular orders during the calculation. The table gives the number of XC points per grid. Each molecule uses the same point count for fitted and conventional PT2.

| Molecule | Spherical basis | XC points |
| :--- | :--- | ---: |
| Formaldehyde | cc-pVDZ | 47,705 |
| Acetone | cc-pVDZ | 117,435 |
| Phenylalanine | cc-pVDZ | 271,142 |

## Excited-state calculations

These counts apply to the five-root formaldehyde [TDDFT calculations](tddft.md), including the separate ωB97X grid refinement.

| Response | Program | Radial | Angular | SCF XC points |
| :--- | :--- | ---: | ---: | ---: |
| TD-PBE0 | Behemoth | 75 | 302 | 90,391 |
| TD-PBE0 | PySCF | 75 | 302 | 90,600 |
| TD-PBE0 | Psi4 | 75 | 302 | 86,916 |
| TD-PBE0 with fitted J/K | Behemoth | 75 | 302 | 90,391 |
| TD-PBE0 with fitted J/K | PySCF | 75 | 302 | 90,600 |
| TD-PBE0 with fitted J/K | Psi4 | 75 | 302 | 86,916 |
| TD-ωB97X | Behemoth | 75 | 302 | 90,391 |
| TD-ωB97X | Behemoth | 150 | 590 | 353,234 |
| TD-ωB97X | PySCF | 75 | 302 | 90,600 |
| TD-ωB97X | PySCF | 150 | 590 | 354,000 |
| TD-ωB97X | Psi4 | 75 | 302 | 86,916 |
| TD-ωB97X | Psi4 | 150 | 590 | 337,255 |

**Source tables** · [All grid settings](data/grids.csv) · [Refined energies and errors](data/grid_controls.csv) · [Refined gradient components](data/control_gradients.csv)
