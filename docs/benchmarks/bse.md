# GW–BSE against QuAcK

[Validation and speed tests](README.md) · [Calculation settings](protocol.md) · [Reproduce a calculation](../../validation/cc_pvdz_20270102/README.md)

At each fixed geometry, Behemoth and QuAcK computed ten singlets and ten triplets for each of G₀W₀, evGW and qsGW. This gives **120 paired excitation energies** across [formaldehyde](../../validation/cc_pvdz_20270102/geometries/formaldehyde.xyz) and [water](../../validation/cc_pvdz_20270102/geometries/water.xyz). The extra evGW settings below are sensitivity checks on those same states.

**Matched model.** RHF/cc-pVDZ, four physical cores, conventional integrals, RPA screening, static BSE and both excitation and de-excitation amplitudes. All occupied and virtual orbitals participate in the screening and response. This all-electron choice matches the QuAcK comparison. The MP2 and coupled-cluster timings use frozen cores.

Behemoth used Newton quasiparticle solutions with zero broadening. The self-consistent protocols use a threshold of 10⁻⁷ and a DIIS history of five in the main calculation. The qsGW runs use SRG regularization with flow parameter 500. The [input catalog](../../validation/cc_pvdz_20270102/jobs.csv) includes both programs’ options.

**Sign and matching.** Here Δ is Behemoth minus QuAcK in meV. The programs are paired by energy rank within each spin sector. Symmetry labels in the state list come from Behemoth. Agreement of sorted eigenvalues alone cannot establish equal state character near a crossing.

**Lowest transitions.** S₁ and T₁ are vertical excitation energies in eV. All rows start from RHF at the same molecular geometry.

| Molecule | GW step | Behemoth S₁ | QuAcK S₁ | Behemoth T₁ | QuAcK T₁ |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Formaldehyde | G₀W₀ | 4.497350 | 4.497350 | 3.691900 | 3.691904 |
| Formaldehyde | evGW | 4.401500 | 4.401700 | 3.600560 | 3.600752 |
| Formaldehyde | qsGW | 4.137090 | 4.137091 | 3.304950 | 3.304953 |
| Water | G₀W₀ | 8.433690 | 8.433677 | 7.646620 | 7.646610 |
| Water | evGW | 8.343560 | 8.343571 | 7.561140 | 7.561177 |
| Water | qsGW | 8.336370 | 8.336369 | 7.484480 | 7.484476 |

**Agreement over 20 states per row.** The two spin-specific maxima and the combined mean absolute and maximum absolute differences are in meV. The last column identifies a state with the largest discrepancy.

| Molecule | GW step | Singlet max | Triplet max | Mean abs. Δ | Overall max | State |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| Formaldehyde | G₀W₀ | 0.005 | 0.004 | 0.0021 | 0.005 | S4 |
| Formaldehyde | evGW | 0.200 | 0.192 | 0.0771 | 0.200 | S1 |
| Formaldehyde | qsGW | 0.005 | 0.004 | 0.0025 | 0.005 | S7 |
| Water | G₀W₀ | 0.018 | 0.019 | 0.0095 | 0.019 | T5 |
| Water | evGW | 0.174 | 0.329 | 0.0599 | 0.329 | T8 |
| Water | qsGW | 0.006 | 0.005 | 0.0025 | 0.006 | S7 |

The largest difference among the main runs is **0.329 meV** for water T₈ with evGW. G₀W₀ and qsGW stay within 0.019 meV across both systems. Differences of a few thousandths of a meV approach the precision printed by the programs.

## Reference orbitals and warnings

The first two numeric columns count RHF iterations. ΔE is the RHF difference. The remaining columns summarize Behemoth quasiparticle weights. A small Z warns that a single quasiparticle root may poorly represent that orbital.

| Molecule | GW step | Behemoth cycles | QuAcK cycles | ΔE (µEₕ) | Z < 0.5 | HOMO Z | LUMO Z |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Formaldehyde | G₀W₀ | 20 | 40 | -0.00810 | 18 | 0.9405 | 0.9574 |
| Formaldehyde | evGW | 20 | 40 | -0.00810 | 16 | 0.9326 | 0.9524 |
| Formaldehyde | qsGW | 20 | 40 | -0.00810 | 18 | 0.9311 | 0.9472 |
| Water | G₀W₀ | 15 | 24 | -0.00380 | 9 | 0.9505 | 0.9892 |
| Water | evGW | 15 | 24 | -0.00380 | 7 | 0.9453 | 0.9882 |
| Water | qsGW | 15 | 24 | -0.00380 | 7 | 0.9465 | 0.9870 |

The low-weight warnings occur away from the HOMO and LUMO. The table retains them because agreement of low-lying BSE eigenvalues does not validate every quasiparticle pole.

## Dependence on evGW convergence

The gaps are quasiparticle HOMO–LUMO gaps in eV. The last three columns refer to the 20 BSE excitation energies. Tightening the convergence threshold to 10⁻⁸ and disabling DIIS at 10⁻⁷ are separate tests. The last control also tightens to 10⁻⁸ and disables the Behemoth satellite-weight fallback.

| Molecule | Setting | Behemoth gap | QuAcK gap | Mean abs. Δ (meV) | Max abs. Δ (meV) | State |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| Formaldehyde | evGW | 13.474437 | 13.474607 | 0.0771 | 0.200 | S1 |
| Formaldehyde | evGW, tighter tolerance | 13.474437 | 13.474607 | 0.0771 | 0.200 | S1 |
| Formaldehyde | evGW, DIIS off | 13.474252 | 13.474256 | 0.0134 | 0.026 | S3 |
| Formaldehyde | evGW, DIIS and fallback off | 13.474252 | 13.474256 | 0.0134 | 0.026 | S3 |
| Water | evGW | 16.741233 | 16.741243 | 0.0599 | 0.329 | T8 |
| Water | evGW, tighter tolerance | 16.741233 | 16.741243 | 0.0599 | 0.329 | T8 |
| Water | evGW, DIIS off | 16.741257 | 16.741239 | 0.0112 | 0.023 | S1 |
| Water | evGW, DIIS and fallback off | 16.741257 | 16.741239 | 0.0112 | 0.023 | S1 |

Changing only the convergence tolerance has little effect. The largest difference drops to 0.026 meV or less with DIIS off. The paired calculations show sensitivity to the iteration path. These small tests cannot determine how general the effect is.

## Individual excitations

**Formaldehyde · BSE@G₀W₀@RHF** · Within each spin sector the excitation energies are in eV and Δ is in meV.

| Rank | S Behemoth | S QuAcK | S Δ | T Behemoth | T QuAcK | T Δ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4.497350 | 4.497350 | 0.000 | 3.691900 | 3.691904 | -0.004 |
| 2 | 9.008000 | 9.008003 | -0.003 | 5.605610 | 5.605607 | +0.003 |
| 3 | 9.701460 | 9.701458 | +0.002 | 8.071610 | 8.071610 | 0.000 |
| 4 | 9.959120 | 9.959115 | +0.005 | 8.485340 | 8.485341 | -0.001 |
| 5 | 11.240430 | 11.240431 | -0.001 | 9.845650 | 9.845648 | +0.002 |
| 6 | 11.465780 | 11.465777 | +0.003 | 10.356570 | 10.356567 | +0.003 |
| 7 | 12.071690 | 12.071688 | +0.002 | 11.403970 | 11.403971 | -0.001 |
| 8 | 12.271160 | 12.271155 | +0.005 | 12.012340 | 12.012339 | +0.001 |
| 9 | 14.038210 | 14.038209 | +0.001 | 13.735790 | 13.735793 | -0.003 |
| 10 | 14.523120 | 14.523118 | +0.002 | 13.833900 | 13.833899 | +0.001 |

**Formaldehyde · BSE@evGW@RHF** · Within each spin sector the excitation energies are in eV and Δ is in meV.

| Rank | S Behemoth | S QuAcK | S Δ | T Behemoth | T QuAcK | T Δ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4.401500 | 4.401700 | -0.200 | 3.600560 | 3.600752 | -0.192 |
| 2 | 8.879400 | 8.879526 | -0.126 | 5.600160 | 5.600196 | -0.036 |
| 3 | 9.563830 | 9.563887 | -0.057 | 7.955690 | 7.955798 | -0.108 |
| 4 | 9.886460 | 9.886399 | +0.061 | 8.354360 | 8.354418 | -0.058 |
| 5 | 11.096090 | 11.096193 | -0.103 | 9.735570 | 9.735645 | -0.075 |
| 6 | 11.344590 | 11.344668 | -0.078 | 10.218230 | 10.218332 | -0.102 |
| 7 | 11.969360 | 11.969454 | -0.094 | 11.307020 | 11.307093 | -0.073 |
| 8 | 12.188260 | 12.188228 | +0.032 | 11.931850 | 11.931820 | +0.030 |
| 9 | 13.965640 | 13.965600 | +0.040 | 13.559850 | 13.559858 | -0.008 |
| 10 | 14.332880 | 14.332890 | -0.010 | 13.762730 | 13.762672 | +0.058 |

**Formaldehyde · BSE@qsGW@RHF** · Within each spin sector the excitation energies are in eV and Δ is in meV.

| Rank | S Behemoth | S QuAcK | S Δ | T Behemoth | T QuAcK | T Δ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4.137090 | 4.137091 | -0.001 | 3.304950 | 3.304953 | -0.003 |
| 2 | 8.980560 | 8.980560 | 0.000 | 5.365020 | 5.365016 | +0.004 |
| 3 | 9.494980 | 9.494981 | -0.001 | 8.121710 | 8.121714 | -0.004 |
| 4 | 9.878950 | 9.878947 | +0.003 | 8.139900 | 8.139899 | +0.001 |
| 5 | 10.964390 | 10.964393 | -0.003 | 9.844300 | 9.844301 | -0.001 |
| 6 | 11.530650 | 11.530646 | +0.004 | 10.075880 | 10.075883 | -0.003 |
| 7 | 11.867240 | 11.867245 | -0.005 | 11.135310 | 11.135312 | -0.002 |
| 8 | 12.363290 | 12.363288 | +0.002 | 12.036930 | 12.036929 | +0.001 |
| 9 | 14.080010 | 14.080014 | -0.004 | 13.728680 | 13.728684 | -0.004 |
| 10 | 14.508600 | 14.508604 | -0.004 | 13.836610 | 13.836611 | -0.001 |

**Water · BSE@G₀W₀@RHF** · Within each spin sector the excitation energies are in eV and Δ is in meV.

| Rank | S Behemoth | S QuAcK | S Δ | T Behemoth | T QuAcK | T Δ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8.433690 | 8.433677 | +0.013 | 7.646620 | 7.646610 | +0.010 |
| 2 | 10.485950 | 10.485932 | +0.018 | 9.908460 | 9.908443 | +0.017 |
| 3 | 11.086380 | 11.086372 | +0.008 | 9.989550 | 9.989539 | +0.011 |
| 4 | 13.145730 | 13.145712 | +0.018 | 11.982460 | 11.982448 | +0.012 |
| 5 | 14.942230 | 14.942217 | +0.013 | 13.712040 | 13.712021 | +0.019 |
| 6 | 18.013770 | 18.013754 | +0.016 | 15.491190 | 15.491175 | +0.015 |
| 7 | 21.657810 | 21.657810 | 0.000 | 21.211020 | 21.211021 | -0.001 |
| 8 | 23.513120 | 23.513118 | +0.002 | 22.481450 | 22.481450 | 0.000 |
| 9 | 25.179260 | 25.179258 | +0.002 | 22.729960 | 22.729958 | +0.002 |
| 10 | 26.120420 | 26.120414 | +0.006 | 23.985590 | 23.985583 | +0.007 |

**Water · BSE@evGW@RHF** · Within each spin sector the excitation energies are in eV and Δ is in meV.

| Rank | S Behemoth | S QuAcK | S Δ | T Behemoth | T QuAcK | T Δ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8.343560 | 8.343571 | -0.011 | 7.561140 | 7.561177 | -0.037 |
| 2 | 10.395200 | 10.395193 | +0.007 | 9.840810 | 9.840819 | -0.009 |
| 3 | 11.010040 | 11.010050 | -0.010 | 9.901750 | 9.901739 | +0.011 |
| 4 | 13.069370 | 13.069353 | +0.017 | 11.919910 | 11.919901 | +0.009 |
| 5 | 14.889410 | 14.889418 | -0.008 | 13.660830 | 13.660841 | -0.011 |
| 6 | 17.953050 | 17.953041 | +0.009 | 15.444750 | 15.444730 | +0.020 |
| 7 | 21.518650 | 21.518689 | -0.039 | 21.072200 | 21.072241 | -0.041 |
| 8 | 23.356340 | 23.356504 | -0.164 | 22.325580 | 22.325909 | -0.329 |
| 9 | 25.053870 | 25.053914 | -0.044 | 22.616730 | 22.616769 | -0.039 |
| 10 | 25.970530 | 25.970704 | -0.174 | 23.860950 | 23.861158 | -0.208 |

**Water · BSE@qsGW@RHF** · Within each spin sector the excitation energies are in eV and Δ is in meV.

| Rank | S Behemoth | S QuAcK | S Δ | T Behemoth | T QuAcK | T Δ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8.336370 | 8.336369 | +0.001 | 7.484480 | 7.484476 | +0.004 |
| 2 | 10.308430 | 10.308432 | -0.002 | 9.754020 | 9.754020 | 0.000 |
| 3 | 10.984230 | 10.984227 | +0.003 | 9.793830 | 9.793830 | 0.000 |
| 4 | 13.036740 | 13.036737 | +0.003 | 11.737690 | 11.737686 | +0.004 |
| 5 | 14.890080 | 14.890081 | -0.001 | 13.517850 | 13.517853 | -0.003 |
| 6 | 18.005680 | 18.005680 | 0.000 | 15.196830 | 15.196828 | +0.002 |
| 7 | 21.696490 | 21.696484 | +0.006 | 21.263720 | 21.263721 | -0.001 |
| 8 | 23.482690 | 23.482689 | +0.001 | 22.472230 | 22.472231 | -0.001 |
| 9 | 25.192130 | 25.192124 | +0.006 | 22.851310 | 22.851305 | +0.005 |
| 10 | 26.102450 | 26.102452 | -0.002 | 24.031960 | 24.031956 | +0.004 |

**Source tables** · [Summary and controls](data/bse.csv) · [All states including controls](data/bse_states.csv) · [RHF and spectral weights](data/bse_hf.csv) · [evGW orbital comparisons](data/evgw_orbitals.csv)
