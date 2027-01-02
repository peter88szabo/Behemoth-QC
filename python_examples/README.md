# Behemoth Python examples

Each script runs independently with `import behemoth as bh`. Each row links to the equivalent command-line input. All Python examples include the coordinates in ångströms.

## Run one example

After [installing the Python interface](../docs/python.md#installation), run the following command from the repository root.

```sh
python python_examples/acetone_pbe0.py
```

The SCF iterations and native report appear in the terminal. The PBE0/def2-SVP total energy should be close to **−192.78568223 Eₕ**. The script keeps the result in `result`. To explore it interactively, run `python -i python_examples/acetone_pbe0.py` and enter `result["energy_hartree"]`.

To run the matching input with the command-line executable, use

```sh
behemoth examples/dft/acetone_pbe0.inp
```

You can copy a single Python script to a working directory. Scripts with `workdir` write under `runs/` relative to where you launch Python. Choose a fresh directory when repeating an optimization or spectrum. When copying a native input, also copy the linked XYZ file if shown. Adjust `nproc` and `memory` (MiB) for your machine.

## Ground-state energies and gradients

| Calculation | Python script | Native input |
|---|---|---|
| Water · direct HF without storing four-centre integrals | [water_hf_direct_scf.py](water_hf_direct_scf.py) | [.inp](../examples/hf/water_hf_direct_scf.inp) |
| Water · HF gradient with RI-JK | [water_hf_rijk_gradient.py](water_hf_rijk_gradient.py) | [.inp](../examples/hf/water_hf_rijk_gradient.inp) · [XYZ](../examples/hf/water.xyz) |
| Acetone · PBE0 energy, default RI-JK | [acetone_pbe0.py](acetone_pbe0.py) | [.inp](../examples/dft/acetone_pbe0.inp) |
| Water · B2PLYP gradient with default RI-JK and RI-PT2 | [water_b2plyp_gradient_ri.py](water_b2plyp_gradient_ri.py) | [.inp](../examples/dft/double_hybrid/water_b2plyp_gradient_ri.inp) |
| Water · same SCF, conventional PT2 | [water_b2plyp_gradient_conventional.py](water_b2plyp_gradient_conventional.py) | [.inp](../examples/dft/double_hybrid/water_b2plyp_gradient_conventional.inp) |
| Acetone · RI-MP2 with automatic fitting basis | [acetone_ri_mp2.py](acetone_ri_mp2.py) | [.inp](../examples/pt2/acetone_ri_mp2.inp) |
| Acetone · RI-JK reference followed by RI-MP2 | [acetone_rijk_ri_mp2.py](acetone_rijk_ri_mp2.py) | [.inp](../examples/pt2/acetone_rijk_ri_mp2.inp) |
| NH₂ radical · unrestricted MP2 gradient | [nh2_ump2_gradient.py](nh2_ump2_gradient.py) | [.inp](../examples/pt2/nh2_ump2_gradient.inp) |
| NH₂ radical · RI-UMP2 gradient on RI-JK UHF | [nh2_rijk_ri_ump2_gradient.py](nh2_rijk_ri_ump2_gradient.py) | [.inp](../examples/pt2/nh2_rijk_ri_ump2_gradient.inp) |
| Acetone · conventional CCSD(T) | [acetone_ccsd_t.py](acetone_ccsd_t.py) | [.inp](../examples/coupled_cluster/acetone_ccsd_t.inp) |
| Acetone · RI-CCSD(T) with the same RHF reference | [acetone_ri_ccsd_t.py](acetone_ri_ccsd_t.py) | [.inp](../examples/coupled_cluster/acetone_ri_ccsd_t.inp) |

**Two separate fits.** Compare `acetone_ri_mp2` with `acetone_rijk_ri_mp2`. Both fit the MP2 integrals. The second also fits the Coulomb and exchange matrices in HF. Compare `acetone_ccsd_t` with `acetone_ri_ccsd_t` to change the correlation integrals while keeping the conventional RHF reference.

## Excited states

| Calculation | Python script | Native input |
|---|---|---|
| Acetone · five TD-PBE0 singlet excitations | [acetone_pbe0_tddft.py](acetone_pbe0_tddft.py) | [.inp](../examples/response/acetone_pbe0_tddft.inp) |
| Formaldehyde · analytical TD-PBE0 Hessian of S₁ | [formaldehyde_tddft_s1_hessian.py](formaldehyde_tddft_s1_hessian.py) | [.inp](../examples/response/formaldehyde_tddft_s1_hessian.inp) |
| trans-Glyoxal · analytical CC2 gradient of S₁ | [trans_glyoxal_cc2_s1_gradient.py](trans_glyoxal_cc2_s1_gradient.py) | [.inp](../examples/excited_states/trans_glyoxal_cc2_s1_gradient.inp) |
| Formaldehyde · three EOM-CCSD singlets | [formaldehyde_eom_ccsd.py](formaldehyde_eom_ccsd.py) | [.inp](../examples/excited_states/formaldehyde_eom_ccsd.inp) |
| Acetone · five BSE@evGW@PBE singlet excitations | [acetone_bse_evgw_pbe.py](acetone_bse_evgw_pbe.py) | [.inp](../examples/gw/acetone_bse_evgw_pbe.inp) |
| Formaldehyde · three cBSE@evGW@PBE0 triplets | [formaldehyde_cbse_evgw_pbe0_triplets.py](formaldehyde_cbse_evgw_pbe0_triplets.py) | [.inp](../examples/gw/formaldehyde_cbse_evgw_pbe0_triplets.inp) |

**Selecting an excited state.** `roots` controls how many states the solver finds. `root=1` selects the first state within the specified spin channel for a derivative. Keep `multi=1` for the closed-shell reference even in the cBSE triplet example. For the formaldehyde S₁ Hessian look for `TDDFT analytical Hessian` and `Selected root 1`. The supplied planar geometry has not been optimized on S₁.

**Reading GW output.** Both GW examples can report low quasiparticle weight. Check the orbital numbers against the dominant transitions. In the acetone example, the default evGW solver reached its satellite safeguard. Depending on the run, it used neighbouring quasiparticle shifts for 41 or 42 levels. The first singlet was 4.3040–4.3043 eV. Compare state character and the convergence report before interpreting sub-meV differences.

## Absorption and emission

| Calculation | Python script | Native input |
|---|---|---|
| LiH · vertical absorption, adiabatic gap and vertical emission | [lih_adiabatic.py](lih_adiabatic.py) | [.inp](../examples/spectroscopy/lih_adiabatic.inp) |
| LiH · Franck–Condon and Herzberg–Teller absorption and emission bands | [lih_rijk_bands.py](lih_rijk_bands.py) | [.inp](../examples/spectroscopy/lih_rijk_bands.inp) |

**Which energy to read.** Both LiH jobs optimize S₀ and S₁ at TDA-PBE0/def2-SVP with RI-JK. For these settings the vertical absorption at the S₀ minimum is about 3.69382 eV, the electronic adiabatic gap is 3.59346 eV and vertical emission at the S₁ minimum is 3.42750 eV.

The `Vibronic` job also calculates both harmonic zero-point energies and gives a 0–0 transition near 3.55217 eV. It writes `absorption_band.dat` and `emission_band.dat` to `runs/lih_rijk_bands/`. Check the reported intensity coverage if you change `max_quanta`.

## Direct RPA

| Calculation | Python script | Native input |
|---|---|---|
| Water · dRPA correlation on RHF orbitals | [water_drpa.py](water_drpa.py) | [.inp](../examples/pt2/water_drpa.inp) · [XYZ](../examples/pt2/water.xyz) |
| Water · fitted plasmon energy for comparison with ACFD | [water_drpa_fitted.py](water_drpa_fitted.py) | [.inp](../examples/pt2/water_drpa_fitted.inp) |
| Water · dRPA from the frequency integral | [water_drpa_acfd.py](water_drpa_acfd.py) | [.inp](../examples/gw/water_drpa_acfd.inp) |
| Water · direct-ring coefficients E₂ through E₆₀ | [water_drpa_ring_series.py](water_drpa_ring_series.py) | [.inp](../examples/gw/water_drpa_ring_series.inp) |

**Comparing energies.** The conventional plasmon job uses four-centre integrals. Compare the **fitted** plasmon job with ACFD and the ring series, which both use density fitting. These three give about −0.227087292 Eₕ for the correlation energy of this water geometry.

In the series, `orders=60` prints the 59 coefficients starting at second order. `frequency_points=200` sets the frequency quadrature. `map_order=40` and `recursion_order=40` control the mapped sums and the independent ring-CCD check. The static spectral radius is about 1.206 here, so the raw terms eventually grow at physical coupling.

## CASSCF and NEVPT2

| Calculation | Python script | Native input |
|---|---|---|
| Stretched H₂ · CASSCF(2e,2o) | [h2_stretched_casscf_2e2o.py](h2_stretched_casscf_2e2o.py) | [.inp](../examples/multireference/h2_stretched_casscf_2e2o.inp) |
| Water · two equally weighted singlets, CASSCF(4e,4o) | [water_sa_casscf.py](water_sa_casscf.py) | [.inp](../examples/multireference/water_sa_casscf.inp) · [XYZ](../examples/multireference/water_casscf.xyz) |
| N₂ · SC-NEVPT2 on CASSCF(6e,6o) | [n2_casscf_nevpt2.py](n2_casscf_nevpt2.py) | [.inp](../examples/multireference/n2_casscf_nevpt2.inp) · [XYZ](../examples/multireference/n2_casscf.xyz) |
| N₂ · PC-NEVPT2 on CASSCF(6e,6o) | [n2_casscf_pc_nevpt2.py](n2_casscf_pc_nevpt2.py) | [.inp](../examples/multireference/n2_casscf_pc_nevpt2.inp) · [XYZ](../examples/multireference/n2_casscf.xyz) |
| Formaldehyde · three-state QD-NEVPT2 on CASSCF(4e,3o) | [formaldehyde_sa_casscf_qd_nevpt2.py](formaldehyde_sa_casscf_qd_nevpt2.py) | [.inp](../examples/multireference/formaldehyde_sa_casscf_qd_nevpt2.inp) |

**Changing the active space.** `CASSCF[6e,6o]` places six electrons in six active orbitals. The N₂ examples keep that space and the frozen core fixed and change only the NEVPT2 contraction. For formaldehyde, `weights` specifies the CASSCF average and `roots` selects states for quasi-degenerate mixing. Inspect the active occupations and final stability check. In the water example the first stationary point is a saddle and the default restart finds a lower minimum.

## Basis sets, core electrons, solvent and counterpoise

| Calculation | Python script | Native input |
|---|---|---|
| Acetone · PBE0 in water with C-PCM | [acetone_pbe0_cpcm_water.py](acetone_pbe0_cpcm_water.py) | [.inp](../examples/dft/acetone_pbe0_cpcm_water.inp) |
| Water · def2-TZVP on O and def2-SVP on H | [water_element_basis.py](water_element_basis.py) | [.inp](../examples/hf/water_element_basis.inp) |
| AuH · gold pseudopotential and a separate basis on H | [auh_ccpvdz_pp.py](auh_ccpvdz_pp.py) | [.inp](../examples/ecp/auh_ccpvdz_pp.inp) |
| Krypton · MP2 with four explicit core pairs frozen | [kr_mp2_frozen_core.py](kr_mp2_frozen_core.py) | [.inp](../examples/pt2/kr_mp2_frozen_core.inp) |
| Krypton · MP2 with six outer-core electrons added | [kr_mp2_outer_core.py](kr_mp2_outer_core.py) | [.inp](../examples/pt2/kr_mp2_outer_core.inp) |
| Water dimer · Boys–Bernardi counterpoise correction at MP2/cc-pVDZ | [water_dimer_counterpoise_mp2.py](water_dimer_counterpoise_mp2.py) | [.inp](../examples/pt2/water_dimer_counterpoise_mp2.inp) |

**Choosing a basis by element.** In Python, `**{"basis[O]": "def2-TZVP"}` passes an element-specific keyword. The regular `basis` argument still applies to every other element. The AuH example uses the same syntax for the gold basis and its matching ECP.

**Choosing the core.** Compare the two Kr examples in the same cc-pwCVDZ-PP basis. The ECP replaces ten electrons in both. `unfreeze(0e)` keeps four explicit core pairs frozen. `unfreeze(6e)` correlates the 3p electrons too, leaving the 3s pair frozen. See the [frozen-core guide](../docs/frozen-core.md).

For the water dimer, see [how to choose fragments and read the counterpoise correction](../docs/counterpoise.md). For solvated acetone, `cpcm={"solvent": "water"}` requests the electrostatic contribution at fixed geometry. A complete solvation free energy also requires other terms.
