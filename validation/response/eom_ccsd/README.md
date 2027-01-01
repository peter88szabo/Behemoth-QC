# EOM-CCSD and RI-EOM-CCSD validation

[EOM-CCSD method guide](../../../docs/methods/eom-ccsd.md) · [RI gradient example](../../../examples/excited_states/water_ri_eom_ccsd_gradient.inp)

## Integral treatment and state selection

All comparisons use an isolated molecule with a closed-shell RHF reference. One orbital is frozen per C or O atom. S₁ is the first singlet excitation at the supplied geometry. A derivative follows the selected **total** energy, $E_\mathrm{CCSD}+\omega_k$. The RHF reference uses exact Coulomb and exchange in all three routes.

| Route | Method | RHF integrals | CCSD and EOM correlation integrals |
|---|---|---|---|
| Conventional | `HF EOM-CCSD` | Stored | Four-centre |
| RI with stored HF | `HF RI-EOM-CCSD` | Stored | Coulomb metric fit |
| RI with direct HF | `HF RI-EOM-CCSD` and `direct_scf = plain` inside `@scf` | Evaluated as needed | Same Coulomb metric fit |

The fit uses $(pr|qs)\simeq\sum_P X_{pr,P}Y_{qs,P}$ with $X_{pr,P}=(pr|P)$ and $Y=XV^+$, where $V$ is the auxiliary Coulomb metric. Both factors enter the excitation and adjoint equations. Differentiating the fit includes the response of the auxiliary functions and the metric. The ground amplitudes use whitened factors of the same fit. The four-virtual ladder forms a tile of the interaction, immediately contracts it with doubles, then reuses that storage. The calculation still retains the active doubles amplitudes and the excitation solver's vectors.

## Independent comparison against PySCF

Both implementations used spherical cc-pVDZ, RHF without RI-JK and the cc-pVDZ correlation fit. The programs read their own basis tables. The name of the auxiliary set is `cc-pvdz-rifit` in Behemoth-QC and `cc-pvdz-ri` in PySCF 2.12.1. Water and formaldehyde used one and two frozen occupied orbitals, respectively. The gradient check contracts the native Cartesian gradient with a unit direction spanning all atoms. The reference differentiates the independently computed total energy along that same direction with a central displacement of ±0.0002 bohr.

| Molecule | Spin | Δω₁ (µeV) | Δω₂ (µeV) | First-root gradient (Eₕ/bohr) | Reference (Eₕ/bohr) | Difference (Eₕ/bohr) |
|---|---|---:|---:|---:|---:|---:|
| Water | Singlet | +0.696 | +0.752 | +0.024929625 | +0.024929613 | +1.22e-08 |
| Water | Triplet | +0.749 | +0.829 | +0.026285326 | +0.026285314 | +1.22e-08 |
| Formaldehyde | Singlet | +0.558 | +0.249 | -0.066877225 | -0.066877163 | -6.22e-08 |
| Formaldehyde | Triplet | +0.499 | +1.328 | -0.066454623 | -0.066454563 | -6.01e-08 |

The values above are signed differences, native minus reference. A two-root reference search initially missed the second singlet of water, giving an apparent discrepancy of 0.33 eV. Increasing the search to seven reference roots with singles guesses recovered the missing state. The table compares the lowest two roots in each spin channel with the corresponding results of a four-root native search. Only the lowest root in each spin channel was differentiated. The tests say how closely the programs reproduce the same RI model. Deviations of that model from conventional integrals are a separate question.

[Reference results and all reference roots](reference.json) · [Independent test script](independent.py)

## Cost of a selected singlet

[Raw measurements](timings.csv) · [Benchmark script](benchmark.py) · [Geometries](geometries/)

The measurements cover 49 Behemoth-QC jobs using the executable from the `e08acb3` source tree. Each entry is one fresh process on an AMD Ryzen 7 PRO 7735U under Linux x86-64 with OpenBLAS 0.3.26. The release executable ran on eight physical cores with `nproc = 8` and `memory = 15000` MiB. The jobs ran one at a time. Wall time includes process startup, the RHF reference, integral construction, CCSD iterations, solution for the first singlet and any requested derivative. Peak memory is the maximum resident set recorded by GNU time, in MiB (1,048,576 bytes). The CSV records the original KiB readings, solver residuals, active spaces and executable checksum.

Each job requests `roots = 1` and `root = 1` with a Davidson residual target of $10^{-9}$ Eₕ. The table compares the first singlet at a fixed geometry within each basis. The state was selected by energy order. These data do not establish that the same state is lowest across all basis sets. The largest observed residual was 9.998e-10 Eₕ. Interpret small differences cautiously because startup, CPU frequency and thread scheduling vary between runs.

The STO-3G and 6-31G tests use `auxbasis = cc-pvdz-rifit` to hold the fit fixed as the orbital basis changes. The larger calculations use `auxbasis = auto`, selecting `cc-pvdz-rifit` for cc-pVDZ and `cc-pvtz-rifit` for cc-pVTZ. The label **RI direct** means RI correlation with exact, integral-direct HF. The conventional calculation stores the exact HF integrals and uses four-centre integrals for correlation.

### Vertical excitation energies and cost

Δ is the RI excitation energy minus the conventional value at the same geometry. Each excitation is measured from the corresponding CCSD ground state. This difference measures sensitivity to the integral treatment. Accuracy against experiment requires a separate reference.

| Molecule | Basis | AOs | Conventional s | Conventional MiB | RI direct s | RI direct MiB | Conventional eV | RI eV | Δ meV |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Formaldehyde | STO-3G | 12 | 0.071 | 27.7 | 0.087 | 30.0 | 4.10627 | 4.10435 | -1.915 |
| Acetone | STO-3G | 26 | 0.510 | 44.9 | 0.671 | 52.2 | 4.20002 | 4.19807 | -1.955 |
| Acrolein | STO-3G | 24 | 0.494 | 40.6 | 0.615 | 46.8 | 3.65410 | 3.65249 | -1.611 |
| Benzaldehyde | STO-3G | 46 | 6.61 | 176.0 | 8.46 | 187.2 | 3.73915 | 3.73752 | -1.628 |
| Naphthalene | STO-3G | 58 | 13.25 | 381.2 | 17.12 | 391.2 | 5.22584 | 5.22485 | -0.983 |
| Formaldehyde | 6-31G | 22 | 0.257 | 36.7 | 0.369 | 37.5 | 3.93853 | 3.93399 | -4.542 |
| Acetone | 6-31G | 48 | 5.84 | 200.2 | 9.16 | 203.0 | 4.41640 | 4.41382 | -2.580 |
| Acrolein | 6-31G | 44 | 4.99 | 148.4 | 7.45 | 152.4 | 3.79981 | 3.79716 | -2.650 |
| Benzaldehyde | 6-31G | 84 | 117.2 | 1,496.1 | 173.5 | 1,439.7 | 3.91557 | 3.91307 | -2.501 |
| Naphthalene | 6-31G | 106 | 317.8 | 3,479.3 | 488.6 | 3,317.3 | 4.60189 | 4.60149 | -0.395 |
| Formaldehyde | cc-pVDZ | 38 | 1.29 | 84.6 | 2.23 | 83.4 | 4.09799 | 4.09523 | -2.763 |
| Acetone | cc-pVDZ | 86 | 60.96 | 1,311.7 | 124.4 | 1,081.9 | 4.55783 | 4.55602 | -1.816 |
| Acrolein | cc-pVDZ | 76 | 41.85 | 817.0 | 81.80 | 702.1 | 3.91091 | 3.90910 | -1.809 |
| Formaldehyde | cc-pVTZ | 88 | 26.34 | 989.1 | 77.49 | 653.1 | 4.06086 | 4.06113 | +0.272 |

RI with direct HF used more time in 14 of 14 paired energy runs. The largest absolute shift in S₁ was 4.542 meV. At 6-31G, the peak fell by 3.8% on benzaldehyde and 4.7% on naphthalene. In formaldehyde/cc-pVTZ it fell by 34.0%. The active orbital counts help explain the different savings. Formaldehyde/cc-pVTZ has six active occupied and 80 virtual orbitals. Naphthalene/6-31G has 24 active occupied and 72 virtual orbitals. Its much larger doubles space still requires memory after fitting. These measurements cover the two smaller bases on all five molecules. The cc-pVDZ panel covers formaldehyde, acetone and acrolein. Only formaldehyde was run with cc-pVTZ.

### Separating RI from the choice of HF integral storage

These controls keep the correlation fitting basis fixed and change only how the RHF matrix is built. Both routes converge exact HF. The final column compares the printed excitation energies to 0.01 µeV resolution.

| Molecule | Basis | RI with stored HF, s | RI with direct HF, s | Stored HF, MiB | Direct HF, MiB | Difference in S₁ (µeV) |
|---|---|---:|---:|---:|---:|---:|
| Formaldehyde | STO-3G | 0.075 | 0.087 | 31.4 | 30.0 | 0.00 |
| Acetone | STO-3G | 0.590 | 0.671 | 52.8 | 52.2 | 0.00 |
| Acrolein | STO-3G | 0.527 | 0.615 | 46.9 | 46.8 | 0.00 |
| Benzaldehyde | STO-3G | 8.07 | 8.46 | 189.7 | 187.2 | 0.00 |
| Naphthalene | STO-3G | 16.15 | 17.12 | 401.6 | 391.2 | 0.00 |
| Formaldehyde | cc-pVDZ | 2.00 | 2.23 | 84.7 | 83.4 | 0.00 |
| Formaldehyde | cc-pVTZ | 75.19 | 77.49 | 704.7 | 653.1 | 0.00 |

For formaldehyde/cc-pVTZ the reduction from 989.1 to 704.7 MiB came with RI correlation at fixed HF storage. Direct HF then saved another 51.6 MiB. The three runs took 26.34, 75.19 and 77.49 s, respectively. Timing differences between the two fitted routes are small compared with the cost of the fit and its repeated contractions. A smaller peak allocation need not mean a faster calculation.

### Analytical gradients

The last column reports the largest absolute difference between Cartesian components of the two gradients of the total S₁ energy. It includes the change due to the fit. The independent differentiation check above measures agreement at a fixed fit.

| Molecule | Basis | Conventional s | RI direct s | Conventional MiB | RI direct MiB | Maximum absolute gradient change (Eₕ/bohr) |
|---|---|---:|---:|---:|---:|---:|
| Formaldehyde | 6-31G | 0.394 | 0.660 | 39.2 | 41.7 | 1.355e-04 |
| Acetone | 6-31G | 10.20 | 17.18 | 252.4 | 255.0 | 6.105e-05 |
| Acrolein | 6-31G | 7.98 | 12.76 | 185.1 | 189.9 | 9.123e-05 |
| Formaldehyde | cc-pVDZ | 2.18 | 4.10 | 105.6 | 105.6 | 1.567e-04 |
| Formaldehyde | cc-pVTZ | 48.02 | 138.4 | 1,568.4 | 933.6 | 1.687e-05 |

For formaldehyde/cc-pVTZ, RI with direct HF reduced the gradient peak by 40.5% and increased elapsed time by a factor of 2.88. For cc-pVDZ on the same molecule the two memory readings agree within 0.1 MiB. These timings support choosing RI when the four-centre storage is limiting. They give no evidence for a general speed advantage.


### Formaldehyde Hessians

At a fixed S₁ geometry, `todo = Hessian` in Behemoth-QC uses 24 displaced gradient evaluations, two for each of the 12 Cartesian coordinates. The central difference before symmetrization is

$$
H_{ij}(h)=\frac{g_i(\mathbf R+h\mathbf e_j)-g_i(\mathbf R-h\mathbf e_j)}{2h},
\qquad h=0.005\ \mathrm{bohr}.
$$

The timings include the reference solution. They exclude geometry optimization and IR intensities. The coordinates come from the ground-state structure, so these Hessians test the derivative at a common geometry.

| Basis | EOM-CCSD (s) | RI-EOM-CCSD (s) | EOM-CCSD (MiB) | RI-EOM-CCSD (MiB) |
|---|---:|---:|---:|---:|
| 6-31G | 9.76 | 15.16 | 42.9 | 44.2 |
| cc-pVDZ | 53.36 | 98.99 | 126.0 | 124.8 |

For an independent check of the step, run the 6-31G gradient input at ±0.0025 bohr along each Cartesian coordinate, then form the same central difference and average the matrix with its transpose. We generated these 24 displaced geometries separately for each method. The largest change relative to the default Hessian was 2.940 × 10⁻⁵ Eₕ/bohr² for EOM-CCSD and 2.942 × 10⁻⁵ Eₕ/bohr² for RI-EOM-CCSD. These values measure displacement sensitivity at this geometry. Always check that the requested state stays isolated during the displacements.

### Rust and input-file results

A separate Rust program linked against the optimized library and called `closed_shell_eom_ccsd_fd_hessian`. It used the [water geometry](../../../examples/excited_states/water_ri_eom_ccsd_gradient.inp), STO-3G, two roots in the chosen spin channel, one frozen occupied orbital and a 0.005 bohr step. The first excited state of each spin was selected. The conventional control used stored RHF integrals. The RI jobs used direct RHF and `cc-pvdz-rifit`.

| Method | Max S₁ difference (Eₕ/bohr²) | Max T₁ difference (Eₕ/bohr²) |
|---|---:|---:|
| EOM-CCSD | 4.557e-9 | 4.893e-9 |
| RI-EOM-CCSD | 4.884e-9 | 4.865e-9 |

All 81 entries of each matrix agree to the eight decimal places printed by the command-line program. This verifies consistency between the two interfaces. The separate Rust test `fd_hessian_matches_energy_curvature` checks a mixed displacement of two atoms against the second difference of the total energy. Run it with `cargo test --release --lib fd_hessian_matches_energy_curvature`.

## Reproduction

Set `BIN` to the absolute path of the release executable and `VALIDATION` to the directory containing `benchmark.py`. Use an empty working directory. The benchmark script uses Python 3.11 or newer and GNU time. Each job gets a directory with its complete input, XYZ file, output log, GNU time readings and a JSON record. The script refuses to reuse a job directory. Each job has a 30-minute time limit. The independent check also needs PySCF and NumPy.

```sh
# Five molecules at two orbital basis sizes
python3 "$VALIDATION/benchmark.py" "$BIN" results sto-3g --methods conventional ri-stored ri-direct
python3 "$VALIDATION/benchmark.py" "$BIN" results 6-31g

# Larger orbital bases and stored-HF controls
for basis in cc-pvdz cc-pvtz
do
    python3 "$VALIDATION/benchmark.py" "$BIN" results "$basis" --molecules formaldehyde --methods conventional ri-stored ri-direct
done
python3 "$VALIDATION/benchmark.py" "$BIN" results cc-pvdz --molecules acetone acrolein

# Total singlet gradients and Hessians
python3 "$VALIDATION/benchmark.py" "$BIN" results 6-31g --molecules formaldehyde acetone acrolein --task gradient
for basis in cc-pvdz cc-pvtz
do
    python3 "$VALIDATION/benchmark.py" "$BIN" results "$basis" --molecules formaldehyde --task gradient
done
for basis in 6-31g cc-pvdz
do
    python3 "$VALIDATION/benchmark.py" "$BIN" results "$basis" --molecules formaldehyde --task hessian
done

# Independent singlet and triplet checks
python3 "$VALIDATION/independent.py" "$BIN" > independent.jsonl
```

### Coordinate sources

The [geometry directory](geometries/) supplies all coordinates in ångström. The formaldehyde, acetone, acrolein and naphthalene coordinates reproduce the supplied precision from [QUESTDB at revision 003c41a](https://github.com/pfloos/QUESTDB/tree/003c41a77af68d01a4ea0d25378fe0d6d4be5a21/geometries/xyz). The file `formaldehyde_1.xyz` was renamed to `formaldehyde.xyz` and a trailing space was removed from the acrolein comment line. The benzaldehyde geometry is an idealized planar structure constructed for timing. No nuclear optimization is included in any timing.

The four QUESTDB coordinates are distributed under [CC BY-SA 4.0](geometries/QUESTDB-LICENSE.txt). Credit goes to P.-F. Loos, M. Boggio-Pasqua, A. Blondel, F. Lipparini and D. Jacquemin, [The QUEST database of highly-accurate excitation energies](https://doi.org/10.1021/acs.jctc.5c00975), *J. Chem. Theory Comput.* **21**, 8010 (2025), and the [QUESTDB contributors](https://doi.org/10.5281/zenodo.15671384).
