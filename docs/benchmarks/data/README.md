# Numerical records

[Overview](../README.md) · [Input catalog](../../../validation/cc_pvdz_20270102/jobs.csv) · [Protocol and units](../protocol.md)

Entries in separate files can refer to the same job. The counts include components, states and control calculations. They should not be added as independent measurements.

| File | Rows | Contents |
| :--- | ---: | :--- |
| [gradient_limit.csv](gradient_limit.csv) | 1 | Conventional ωB97X SCF energy, iterations and time limit during the gradient |
| [restarts.csv](restarts.csv) | 4 | Elapsed times and intermediate energies for interrupted RI-CCSD(T) launches and retries |
| [ccsd_parts.csv](ccsd_parts.csv) | 5 | CCSD totals, perturbative triples corrections, cycles and wall times from RI-CCSD(T) |
| [ground.csv](ground.csv) | 77 | SCF counts, total and reference energies, timings, spin diagnostics, gradient differences and sampled memory |
| [timers.csv](timers.csv) | 77 | One- and two-electron integrals, Fock build, XC, SCF and gradient phase timers |
| [gradients.csv](gradients.csv) | 1659 | Cartesian nuclear gradients for the timed DFT runs |
| [scaling.csv](scaling.csv) | 18 | Behemoth energy and analytical gradient timings with RI-JK at 1, 4 and 8 cores |
| [scaling_gradients.csv](scaling_gradients.csv) | 621 | All Cartesian gradient components in the Behemoth scaling series |
| [PT2 measurements](../../../validation/pt2_gradients/measurements.csv) | 19 | Energy and gradient runs, including six scaling rows, two 8 GiB checks and the energies for four independent finite differences |
| [PT2 gradients](../../../validation/pt2_gradients/gradients.csv) | 328 | One row per atom with three Cartesian components in Eₕ/bohr |
| [grids.csv](grids.csv) | 78 | Quadrature settings and reported point counts for SCF and response |
| [grid_controls.csv](grid_controls.csv) | 21 | Independent gradient calculations with finer quadrature |
| [control_gradients.csv](control_gradients.csv) | 693 | Cartesian components of the refined-grid controls |
| [tddft.csv](tddft.csv) | 9 | TDDFT timings, SCF cycles and Davidson iterations |
| [tddft_roots.csv](tddft_roots.csv) | 45 | Individual singlet energies and oscillator strengths |
| [tddft_fine.csv](tddft_fine.csv) | 15 | Finer-grid ωB97X excitation energies and oscillator strengths |
| [bse.csv](bse.csv) | 12 | Summary by GW protocol and molecule with evGW solver sensitivity checks |
| [bse_states.csv](bse_states.csv) | 240 | Paired singlet and triplet eigenvalues with signed differences |
| [bse_hf.csv](bse_hf.csv) | 12 | Reference SCF energies, iterations and low-weight warnings |
| [evgw_orbitals.csv](evgw_orbitals.csv) | 161 | Quasiparticle energies and weights in the evGW diagnostics |

Use `id` to join runs to the input catalog. For tables reported by state or component, match program, molecule, method, root, spin or axis as applicable. `phe`, `oh`, `ch2o` and `h2o` denote phenylalanine, isoprene–OH, formaldehyde and water. Program identifiers are `bh` for Behemoth, `py` for PySCF, `psi` for Psi4, `quack` for QuAcK.

A method suffix `jk` identifies a fitted reference. `rimp2` uses RI-MP2 or RI-UMP2, `ricct` uses RI-CCSD(T), `wb97x` denotes ωB97X and `td` denotes TDDFT. A blank numeric field means there is no corresponding measurement. The primary GW protocols are `g0w0`, `evgw` and `qsgw`. Other evGW labels identify controls.

Energies are in Eₕ, Cartesian gradients in Eₕ/bohr and timings in seconds unless the column gives a different unit. BSE uses Behemoth minus QuAcK in meV. Other inter-program differences use the external result minus Behemoth. Values retain the available precision of the original output.

Run `python3 ../verify.py` from this directory to check the table relationships without running any chemistry jobs.
