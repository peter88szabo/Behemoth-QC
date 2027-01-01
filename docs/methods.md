# Correlation, excited states and dynamics

**[Method guides and example inputs](../README.md#methods)** · [DFT functional catalogue](methods/dft.md#functional-catalogue) · [Choosing a UCCSD(T) reference](methods/uccsd-t.md#choosing-the-reference)

Use `behemoth --check path/to/job.inp` to validate a calculation and `behemoth path/to/job.inp` to run it. The Debian executable is `behemoth-qc`. Each link below opens a complete input with coordinates or a sibling XYZ file. Run calculations with different output files in separate directories. The small bases and brief trajectories in these examples keep the checks affordable. Converge the basis, grid, correlation and orbital windows for a scientific calculation.

The command-line program exposes method-specific controls beyond the jobs in `engine::Calculation`. The [library guide](library.md) explains how to use the Rust modules. The extended jobs print their own tables and write method-specific artifacts. The common `--json` option applies only to the structured job interface.

See [original papers by method](validation.md#references) and [external reference tests](validation.md#external-reference-tests) for the sources of the equations and comparison values.

## Choosing an active space

`CASCI[4e,4o]` diagonalizes the Hamiltonian for four active electrons in four fixed orbitals. `CASSCF[4e,4o]` also optimizes the orbitals. The number of active electrons is distinct from the total electron count of the molecule. `multi` fixes the multiplicity of the reference. For multiple spin sectors, give the desired blocks in `@casscf`.

| Calculation | Input | What to inspect |
|---|---|---|
| Two-electron CASCI | [H₂ with RKS orbitals](../examples/multireference/h2_rks_pbe_casci_exact.inp) and [H₂ with RI-JK](../examples/multireference/h2_rijk_reference_jkfit_casci.inp) | Choice of orbitals and active integrals |
| Open-shell CASCI | [Exact integrals on OH](../examples/multireference/oh_rohf_casci_exact.inp) and [RI on OH](../examples/multireference/oh_uks_pbe_ri_casci.inp) | Spin sector and Davidson residuals |
| Orbital-optimized pair CCD | [LiH](../examples/multireference/lih_pccd.inp) | Orbital and amplitude convergence |
| Automatic selection | [H₂O](../examples/multireference/water_casscf_auto.inp) | Pair occupations, selected partners and actual active space |
| State average | [Two singlets](../examples/multireference/water_sa_casscf.inp) and [singlets and triplet](../examples/multireference/water_sa_singlet_triplet_casscf.inp) | Individual roots, spin and weighted energy |
| Spin-adapted average | [Methylene](../examples/multireference/ch2_sa_singlet_triplet_csf.inp) | Multiplicities, roots in each block and common orbitals |
| Stationary point check | [H₂O](../examples/multireference/water_casscf_stability_restart.inp) | Orbital stability analysis and energy after a restart |

For example, the equal-weight water calculation uses

```text
method = HF CASSCF[4e,4o]
basis = sto-3g

@casscf
  weights = 0.5,0.5
  spin_shift = 0.2
end
```

`spin_shift` discourages a lower triplet in the zero-spin-projection determinant space. Check the reported spin of each root. The weighted average is not an excitation energy. In this example the initial stationary point has a negative orbital curvature. The stability restart reaches a lower energy. Check the final stationary point before using its density matrices.

### Dynamic correlation on the active space

| Method token after CASSCF | Calculation | Input |
|---|---|---|
| `NEVPT2` | Strongly contracted second-order correction | [N₂](../examples/multireference/n2_casscf_nevpt2.inp) |
| `NEVPT2` with `variant = pc` | Partially contracted correction | [N₂](../examples/multireference/n2_casscf_pc_nevpt2.inp) |
| `NEVPT2` with `qd = on` | Quasi-degenerate treatment of several roots | [Formaldehyde](../examples/multireference/formaldehyde_sa_casscf_qd_nevpt2.inp) |
| `AC0` | Linearized adiabatic connection with the active-space density matrices | [Common AC example](../examples/multireference/n2_casscf_ac.inp) |
| `ACn`, `AC1n` | Evaluate the two series and AC0 on the same reference | [LiH ACn](../examples/multireference/lih_casscf_acn.inp), [LiH AC1n](../examples/multireference/lih_casscf_ac1n.inp) |
| `ffAC0` | Modify the class IIIa contribution using the particle-particle channel, and print AC0 for comparison | [N₂](../examples/multireference/n2_casscf_ffac0.inp) |
| `ffAC0 ACn` | Evaluate all four corrections on one open-shell reference | [Triplet CH₂](../examples/multireference/ch2_triplet_casscf_ac.inp) |

The two series share a recursion. Increasing `@ac order` raises the truncation limit. Read each convergence message separately, because one series can converge earlier. An unconverged partial sum is a diagnostic. Check the number of frozen orbitals in the correlation step. The AC and NEVPT2 examples use [automatic core selection](frozen-core.md).

## Direct RPA and GW

| Request | Observable |
|---|---|
| [`HF dRPA`](../examples/pt2/water_drpa.inp) | Direct RPA correlation from the plasmon formula |
| [`HF dRPA-ACFD`](../examples/gw/water_drpa_acfd.inp) | Direct RPA correlation by imaginary-frequency integration |
| [`HF dRPA-ACFD` with `Gradient`](../examples/gw/water_drpa_acfd_gradient.inp) | Total energy derivative with the fitted Coulomb representation |
| [`HF dRPA-spectrum`](../examples/gw/water_drpa_spectrum.inp) | Direct RPA excitation energies and oscillator strengths |
| [`HF dRPA-ring-series`](../examples/gw/water_drpa_ring_series.inp) | Direct rings and RHF particle–hole exchange stability and ring-CCD coefficients |
| [`HF phRPAx`](../examples/gw/water_phrpax.inp) | Particle–hole RPA with static exchange, evaluated with the plasmon formula |
| [`HF phRPAx-ACFD`](../examples/gw/water_phrpax_acfd.inp) | Coupling-strength integral with the default Coulomb contraction or the [antisymmetrized contraction](../examples/gw/water_phrpax_acfd_antisymmetrized.inp) |
| [`HF phRPAx-spectrum`](../examples/gw/water_phrpax_spectrum.inp) | Singlet and triplet excitations with static particle–hole exchange |
| [`HF GalMig-G0Wc`](../examples/gw/water_galmig_g0wc.inp) | One-shot Galitskii–Migdal energy with direct RPA screening |
| [`HF GalMig-phRPAx`](../examples/gw/water_galmig_phrpax.inp) | Galitskii–Migdal diagnostic with exchange in the screening response |
| [`HF G0W0`](../examples/gw/water_g0w0.inp) | Single-shot quasiparticle energies and spectral weights |
| [`RKS PBE NoRIJK evGW BSE-full`](../examples/gw/water_evgw_bse.inp) | Update eigenvalues in GW and solve for neutral excitations |
| [`HF qsGW BSE-full`](../examples/gw/water_qsgw_bse.inp) | Update the effective one-electron Hamiltonian and orbitals before BSE |

### Choosing the RPA energy

`dRPA` and `dRPA-plasmon` select the plasmon sum. `dRPA-ACFD` evaluates the direct RPA trace logarithm on the imaginary axis using fitted integrals. These two direct RPA energies should agree when the orbitals, frozen core and integral approximation match and the frequency quadrature has converged. The [direct ring series](../examples/gw/water_drpa_ring_series.inp) can diverge even when the resummed result is finite.

See [ring-series settings and printed orders](methods/drpa.md#ring-series-controls-in-rpa) and [automatic core selection](frozen-core.md) for the corresponding `@rpa` controls.

For `HF dRPA-ring-series` the direct and static-exchange analyses share the same frozen core, gaps and RI factors. The extra phRPAx block reports the limiting negative and positive coupling thresholds of the gap-scaled A+B and A−B matrices, the estimated radius `R_x`, and the lowest squared frequencies on either side of the stability boundary. A positive-coupling instability can prevent a real plasmon energy. The ring-CCD recursion still gives the expansion about zero coupling. Its second-order coefficient must reproduce the RI-MP2 energy from the same integrals. The singlet and triplet trace differences carry weights 1/4 and 3/4, respectively.

The weights apply to the unhalved trace differences `S` and `T`. The channel line prints half of each trace difference. Multiply the two printed values by 1/2 and 3/2 to recover the ring-series total. This weighting reproduces the antisymmetrized phRPAx-ACFD energy for a stable restricted reference and converged integration. The standalone `HF phRPAx` plasmon calculation adds the two printed values directly. See the [water comparison and stretched hydrogen test](validation.md#particlehole-exchange-and-galitskiimigdal).

The default dense limit is 2,500 transitions. The recursion runs through at most order 40 for at most 1,500 transitions. A restricted Kohn–Sham reference retains the direct analysis only.

The literature sometimes calls particle–hole RPA with static exchange **RPAx**. Use **phRPAx** in Behemoth inputs to identify this approximation explicitly. `phRPAx` and `phRPAx-plasmon` sum the plasmon contributions of the singlet and triplet channels for a restricted reference. `phRPAx-ACFD` instead integrates the response at fixed orbital gaps from zero to unit interaction strength. It accepts both conventional four-centre and fitted integrals. For example, use the following block for an antisymmetrized energy.

```text
@rpa
  kernel = antisymmetrized
  nodes = 21
end
```

The default quadrature has 21 Gauss–Legendre nodes. Both contractions include exchange in the response. The default `kernel = coulomb` gives the restricted triplet zero weight in the final trace. With `kernel = antisymmetrized`, the singlet and triplet traces have weights 1/2 and 3/2. For an unrestricted determinant the antisymmetrized trace includes both spin-conserving and spin-flip contributions. These weights give distinct energies for the two phRPAx-ACFD choices and the plasmon sum.

The code checks the response at both endpoints and at the quadrature nodes. An unstable channel with nonzero weight prevents reporting a physical energy. An unstable triplet with zero Coulomb weight is still flagged. For Kohn–Sham references the correlation energy is added to the exchange-only energy evaluated with those orbitals. Use `integrals = fitted` in `@rpa` to request density fitting with a suitable auxiliary basis.

For a separate vertical spectrum choose `dRPA-spectrum` or `phRPAx-spectrum`. Their Tamm–Dancoff variants are `dRPA-TDA` and `phRPAx-TDA`. On restricted references, `spin = both` in `@rpa` requests singlets and triplets. The default is singlets. An unrestricted reference gives one spin-conserving spectrum.

### Galitskii–Migdal and GW

`GalMig` is shorthand for `GalMig-G0Wc`. Its one-shot trace gives every direct ring weight 1, compared with 1/n for the ring of order n in the adiabatic connection. `GalMig-phRPAx` (also `GalMig-G0Wx`) uses the phRPAx screening spectrum in that trace. Use the latter as a diagnostic. Both Galitskii–Migdal variants and the phRPAx energies support single points only. Requesting them alongside a GW calculation leaves the GW screening at direct RPA.

In a qsGW job the reference orbital column of the final table already contains the updated qsGW eigenvalues. The accompanying G₀W₀ column is a one-shot diagnostic evaluated on the last determinant. The BSE calculation uses the qsGW spectrum.

The numbers labeled HOMO and LUMO in the GW table are charged quasiparticle energies. Their difference is the fundamental gap. Use neutral BSE roots for optical transitions.

### BSE and cBSE

`HF G0W0 BSE`, `BSE@G0W0@HF` and `HF G0W0 BSE-full` solve the coupled excitation and de-excitation equations. Use `BSE-TDA` or `cBSE-TDA` to reproduce an older input that relied on a short token for the Tamm–Dancoff approximation. [NH₂](../examples/gw/nh2_bse_tda.inp) illustrates an unrestricted vertical calculation. Spin labels on unrestricted states require care.

`cBSE-full` and `cBSE-TDA` request the correlation-augmented kernel on a restricted PBE or PBE0 reference. They alter the response calculation, including the screening convention. With qsGW, choose fitted integrals as in [water cBSE](../examples/gw/water_qsgw_cbse.inp). The TDA suffix concerns the outer excitation problem. The screening calculation uses coupled direct RPA.

The [LiH MP2 input](../examples/gw/lih_evgw_mp2.inp) uses `BSE@evGW@MP2`. An RHF calculation supplies the relaxed MP2 one-electron density. A regularized fit constructs a common local potential from that density. Its occupied and virtual orbitals and eigenvalues start the GW calculation. GW then builds its own independent-particle screening. The fit does not supply an interacting MP2 frequency response. This reference supports closed-shell vertical spectra. Record the potential basis, penalty, fit residual and frozen core as well as the GW controls.

Inspect the GW convergence flag and the weight of each quasiparticle pole. A spectrum printed after a convergence warning is unsuitable for quantitative comparisons. With competing high-energy poles, check the orbital window and convergence with respect to the number of virtuals. For qsGW, simple mixing can help when DIIS cycles. For example, the following is a convergence check for a small system.

```text
@gw
  sc_diis = 1
  sc_damping = 0.5
  sc_iterations = 150
  sc_threshold = 1e-8
end
```

Changing the orbital window changes the calculation. Keep it fixed across the geometries of a derivative check. For a small [spin-crossing example](../examples/workflows/water_bse_mecp.inp), `qp_window = 3:2` follows three occupied and two virtual quasiparticle energies, counting outward from the frontier. This setting is distinct from `roots` in the excitation calculation. A separate [water input](../examples/gw/water_c6.inp) uses the ground-state dipole response of the singlet BSE equation for the polarizability and isotropic dispersion coefficient.

### Surfaces and nuclear derivatives

| Model | Surface and controls |
|---|---|
| Direct RPA and GW | Supported analytical gradients and geometry optimizations. GW distinguishes the charged surface from a neutral excitation. |
| Static BSE and cBSE with G₀W₀ or evGW | Select one spin channel, a root and a compatible restricted reference. Both coupled and TDA derivatives are available. [Water triplet](../examples/gw/water_g0w0_bse_gradient.inp), [cBSE triplet](../examples/gw/water_evgw_cbse_triplet.inp), [fitted singlet](../examples/gw/lih_g0w0_bse_tda_gradient.inp) |
| BSE force constants | Numerical differentiation of available first derivatives. Keep the same root and quasiparticle settings at displacements. |
| qsGW-based BSE and cBSE | Vertical spectra. Select a different GW protocol for a gradient. |
| [Dynamical BSE](../examples/gw/water_bse_dynamical.inp) | Use the dynamical correction for single points. Geometry derivatives require a static kernel. |

For a selected neutral excitation, the total surface includes the ground-state reference and the excitation energy. Some geometry jobs regularize the GW self-energy and follow a frontier window to control pole changes along the path. Read the settings printed with the derivative. Comparing a derivative with finite differences of a differently regularized vertical calculation can give a misleading error.

## Wavefunction and density-functional excitations

| Family | Example and choice |
|---|---|
| CC2 and RI-CC2 | [Water analytical frequencies](../examples/excited_states/water_cc2_freq.inp) and [LiH RI gradient](../examples/excited_states/lih_ri_cc2_gradient.inp) |
| ADC(2), SCS-ADC(2) and SOS-ADC(2), including RI | [Triplet spectrum](../examples/excited_states/water_adc2_triplet.inp) and [scaled RI singlet gradient](../examples/excited_states/lih_ri_scs_adc2.inp) |
| EOM-CCSD, RI-EOM-CCSD and EOM-CCSD* | [Singlet gradient](../examples/excited_states/water_eom_ccsd_gradient.inp), [RI triplet gradient](../examples/excited_states/water_ri_eom_ccsd_gradient.inp) and [perturbative triples correction](../examples/excited_states/water_eom_ccsd_star.inp) |
| Spin flip | [Methylene SF-TDA](../examples/excited_states/ch2_spin_flip.inp) |
| Double hybrids | [B2PLYP singlet](../examples/excited_states/lih_td_b2plyp.inp) and [B2PLYP triplet in TDA](../examples/excited_states/lih_tda_b2plyp_triplet.inp) |

`roots` sets the number of roots to compute. `root` selects the surface. The first excited state of the selected spin is 1. In a geometry job supply enough roots to follow the state if two levels exchange order. Check the amplitudes and state overlaps when two roots are close. Double-hybrid TDDFT and TDA report vertical energies with separate direct and indirect corrections. Ground-state double hybrids also support analytical derivatives. Use a single hybrid or semilocal functional when a TDDFT excited-state gradient or force constant is needed.

An [adiabatic transition](../examples/workflows/) connects two geometries. The electronic workflow reports absorption at the ground geometry, the difference between the two optimized electronic energies and emission at the excited geometry. These differences exclude zero-point corrections. For Duschinsky rotation, vibrational overlaps, harmonic origins, intensities and Raman calculations, see [harmonic spectroscopy](spectroscopy.md).

### Simplified response and open-shell references

Compare [sTDA](../examples/extended/water_pbe0_stda.inp) with [sTDDFT](../examples/extended/water_pbe0_stddft.inp) on the same water geometry. These models simplify the interaction in the response matrix. The coupled model also retains de-excitation amplitudes. Both are different from an ordinary hybrid TDDFT calculation.

The [GFN1](../examples/extended/water_gfn1_stda.inp) and [TASI](../examples/extended/water_tasi_stda.inp) examples use built-in orbitals. Use `orbitals = gfn1` explicitly with `xTB sTDA` for the first route. Selecting the original sTDA-xTB generator requires a separate `xtb4stda` executable. Set `BEHEMOTH_XTB4STDA` to its path if it is outside the search path.

The stretched H₂ examples have two different spin conventions. [Low-spin ROHF](../examples/extended/h2_lowspin_rohf.inp) and [low-spin ROKS](../examples/extended/h2_lowspin_roks.inp) use a triplet initial reference for an open-shell singlet. For the latter, inspect the final convergence flag after any optimizer changes. [UNOSLGPT2](../examples/extended/h2_unoslgpt2.inp) starts from an unrestricted determinant with equal spin populations. Its geminal construction uses the resulting natural orbitals and occupations.

## Additional controls and dynamics

[These inputs](../examples/extended/) illustrate constrained charges, finite electronic temperature, a functional evaluated on a Hartree–Fock density, Cholesky integrals and tuning the range parameter. A minimum at a tuning boundary signals that the minimum has not been bracketed. Check orbital occupations, states, grid and interval before using the parameter.

`todo = MD` launches ordinary molecular dynamics. The [HF](../examples/dynamics/water_hf_nve.inp) and [PBE](../examples/dynamics/water_rks_nve.inp) inputs run four velocity-Verlet steps at a fixed random seed. The time step is in femtoseconds. These are trajectory checks. To compute thermodynamic averages, equilibrate the system and assess energy drift, sampling length and time-step dependence.

## References

The [citation index](validation.md#references) links to the papers for every method. For an orbital-optimized [pCCD](methods/pccd.md#references) calculation, cite the pair model and its orbital optimization. For [BSE](methods/bse.md#references), include the [GW approximation](methods/gw.md#references) that supplied the quasiparticles. For [ffAC0](methods/multireference-ac.md#references), cite the linearized adiabatic connection and the class IIIa substitution. The [validation report](validation.md#external-reference-tests) identifies the external programs and published tables used for these three comparisons.
