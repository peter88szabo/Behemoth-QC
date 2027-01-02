# Calculation settings and timing definitions

[Validation and speed tests](README.md) · [Calculation settings](protocol.md) · [Reproduce a calculation](../../validation/cc_pvdz_20270102/README.md)

Each benchmark starts from fixed Cartesian coordinates in ångströms, neutral charge, cc-pVDZ with spherical functions and a fresh SCF guess. The [RI-CCSD(T) run log](phenylalanine.md#ri-ccsdt-run-limits) gives the elapsed times and intermediate results from interrupted jobs separately.

**Molecules.** The last column counts occupied spatial orbitals excluded only from perturbative or coupled-cluster correlation. TDDFT and GW–BSE use all occupied orbitals.

| XYZ | Formula | Spin | Atoms | Electrons | AOs | Core pairs |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| [Phenylalanine](../../validation/cc_pvdz_20270102/geometries/phenylalanine.xyz) | C₉H₁₁NO₂ | Singlet | 23 | 88 | 223 | 12 |
| [Isoprene–OH](../../validation/cc_pvdz_20270102/geometries/isoprene-oh.xyz) | C₅H₉O | Doublet | 15 | 47 | 129 | 6 |
| [Formaldehyde](../../validation/cc_pvdz_20270102/geometries/formaldehyde.xyz) | CH₂O | Singlet | 4 | 16 | 38 | 2 |
| [Acetone](../../examples/dft/acetone_pbe0.inp) | C₃H₆O | Singlet | 10 | 32 | 86 | 4 |
| [Water](../../validation/cc_pvdz_20270102/geometries/water.xyz) | H₂O | Singlet | 3 | 10 | 24 | n/a |

The phenylalanine coordinates are the neutral L conformer from PubChem CID 6140. The radical coordinates come from the isoprene–OH example. These are single geometries for code comparisons. No thermochemical or equilibrium-structure conclusion follows from them.

## Software and hardware

One laptop was used, with an AMD Ryzen 7 PRO 7735U, eight physical cores and 16 logical CPUs. These are the programs used for each saved run.

| Program | Version or revision | Execution |
| :--- | :--- | :--- |
| Behemoth | 0.1.0 | Release binary with system OpenBLAS, one Rayon worker per selected physical core and single-threaded BLAS |
| PySCF | 2.12.1 | Native thread count set to the requested core count. OpenBLAS limited to one thread. Integral and effective-potential calls timed with scoped wrappers. |
| Psi4 | 1.11 | Core count passed to Psi4. Conventional PK or density-fitted SCF selected explicitly. The preliminary DF guess was disabled for the conventional runs. |
| QuAcK | 2236bfcd | Four threads in the separate RHF and BSE validation. The Python driver generates the integral data from the saved coordinates. |

The [ground-state PT2 gradients](pt2-gradients.md), including the MP2 and RI-MP2 gradient scaling series and the displaced energy checks, used release executable SHA-256 `56eaa07c5cd69c4e9c7507b7c7f9c43399c7faf974ff8af12ae6b1fa2f3d0949`. The cross-program benchmark and the independent single-point controls used `5f4183014ff4ce2061faf16e9fb5db844c95008b05580fa1e7572c6bd0e3ad44`. All timings include reference SCF. The single-threaded library setting limits nested work. A different BLAS configuration can change the relative costs in any of the programs.

The timing runs used CPUs 0, 2, 4, 6, 8, 10, 12 and 14, or the first 1 or 4 entries. CPU numbers depend on the machine. One calculation ran at a time. The primary timed jobs generally requested 16,384 MiB. The [Behemoth scaling data](data/scaling.csv) report job-specific limits for the gradient checks. The initial elapsed-time limit was 2,030 seconds per large calculation. Peak process-tree RSS is sampled and may count shared pages more than once. The scratch column records the largest change in free space on the shared scratch filesystem. Other activity can affect that reading. Memory-backed scratch also uses physical memory. The two peaks need not coincide.

## Reference and orbital spaces

All restricted ground-state calculations use the same fixed nuclei. RI-JK fits Coulomb and exchange in the reference calculation. RI-MP2 and RI-CCSD(T) fit the correlation step independently. The [input archive](../../validation/cc_pvdz_20270102/README.md) records those two choices separately.

**Integral choices.** The left column names the calculation. The reference builder is selected before correlation or response.

| Calculation | Reference | Correlation or response |
| :--- | :--- | :--- |
| RHF, UHF | Conventional four-centre | None |
| Fitted RHF | RI-JK | None |
| MP2 | Conventional RHF for the cross-program benchmark, RI-JK RHF for core scaling | Conventional MP2 |
| B2PLYP | RI-JK RKS or conventional RKS | Automatic RI-PT2 or conventional PT2 with `ri_aux = false` |
| RI-MP2, RI-UMP2, RI-CCSD(T) | Conventional RHF or UHF | cc-pVDZ correlation fit |
| RI-MP2 on fitted RHF | RI-JK | cc-pVDZ correlation fit |
| PBE0 or ωB97X | Conventional or RI-JK | Analytical gradient with the same choice |
| TD-PBE0 or TD-ωB97X | Conventional RKS | Coupled singlets |
| TD-PBE0 with fitting | RI-JK RKS | Fitted coupled singlets |
| BSE@G₀W₀, BSE@evGW, BSE@qsGW | Conventional RHF | All-electron screening and static BSE |

The cross-program comparisons and Behemoth core scaling runs use def2-universal-jkfit for fitted SCF calculations. The separate Behemoth B2PLYP tests use the automatic `cc-pvdz-ri-jk_mrcc` selection when the SCF fit is enabled. Their cc-pVDZ correlation-fitting basis is named cc-pvdz-rifit or cc-pvdz-ri. For the conventional comparison PySCF builds a standard reference and Psi4 uses PK. Conventional integral evaluation can be in-core or direct depending on the program.

For PBE0 the exchange fraction is 25%. The range-separated functional is the original ωB97X. The nominal parameters are ω = 0.30 bohr⁻¹, 15.7706% short-range and 100% long-range exact exchange. The treatment of the range-separated fitting metric can differ between implementations. The [grid tables](grids.md) give actual XC point counts, including the independent finer-grid checks.

## SCF convergence

The main energy threshold was 10⁻¹⁰ Eₕ, with a second threshold of 10⁻⁸ and up to 150 iterations. Behemoth tests the density. PySCF uses an orbital-gradient criterion. Psi4 uses its SCF density or commutator criterion. Each program retained its own convergence accelerator and initial-guess implementation. Matching the input numbers does not make the final residuals identical.

The Behemoth BSE comparisons used RHF thresholds 10⁻¹² Eₕ and 10⁻¹⁰. The QuAcK RHF threshold was 10⁻¹⁰. See [GW–BSE settings and warnings](bse.md) for the orbital window and iteration controls.

## Timers

**Wall time** is the interval from launching the process until it exits. This includes Python imports, startup, reference SCF, the requested correlation or gradient, and process shutdown. File preparation and analysis are outside this interval. A small subset of Behemoth runs used a polling clock with up to about 0.05 s resolution. The later runs use exit notifications. The `clock` columns identify those runs. PT2 gradients use GNU time for elapsed seconds and peak RSS in KiB. These jobs run one process with threaded linear algebra limited to one BLAS thread. The timeout is 2,075 seconds per calculation. The 8 GiB controls also limit the Linux virtual address space. See the [reproduction instructions](../../validation/pt2_gradients/README.md).

**SCF time** is the program’s own complete reference time or the measured call to the energy driver. Correlation is timed separately when the program reports it. Gradient timings are from the same energy-plus-gradient run. A separate energy launch is explicitly labelled in [scaling](scaling.md). The cost of the reference is always present in the process wall time.

**What the integral and Fock columns measure.** Timers within a program can overlap. A dash in a result table indicates that the program did not expose a matching counter.

| Program | One- and two-electron setup | J/K, XC and Fock |
| :--- | :--- | :--- |
| Behemoth | Overlap, kinetic and attraction counters. The ERI or fit column is the four-centre build or provider setup. A separate setup total is printed. | Native Fock or hybrid J/K construction and fused XC integration. |
| PySCF | Timed molecular integrals and in-core ERI or DF build calls. These can occur inside J/K. | get_jk, nr_rks or nr_uks and the broader get_veff call. Numerical grid response was enabled for DFT gradients. |
| Psi4 | Form S/X plus Form core H, followed by PK formation or DFH initialization. | JK, Form V and the broader HF Form G counter from timer.dat. |

## Numerical comparisons

For total energies, gradients and TDDFT roots, signed differences are the external value minus Behemoth. The BSE page labels the opposite convention in its own tables, Behemoth minus QuAcK. Differences use the saved precision before rounding for display. One µEₕ is 10⁻⁶ Eₕ and one meV is 10⁻³ eV.

Gradients retain the atom sequence, coordinate frame and signs of the input. The maximum absolute component and the RMS component are evaluated over all 3N Cartesian coordinates, including hydrogen. None are removed through rotational alignment or projection. A comparison of fitted and conventional calculations changes the model as well as the computational effort. The appropriate implementation check uses like integral treatments.

All timings are **single observations**. They describe the recorded jobs on this laptop. Startup delays, thermal conditions, the number of SCF iterations, BLAS and convergence paths affect ratios. Very small differences do not establish which program is faster in general.
