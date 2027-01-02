# Ground-state double hybrids

> **Example inputs** &nbsp; **[B2PLYP water](../../examples/pt2/water_b2plyp_hessian_freq.inp)** · **[Open-shell revDSD](../../examples/pt2/nh2_revdsd_pbep86_d4_hessian_freq.inp)** · **[DSD with D3(BJ)](../../examples/dft/double_hybrid/dsdblypd3bj_water.inp)**

**[RI fitting switches and examples](../ri-fitting.md)** · Set `ri_aux = true` or `ri_aux = false` in the block for the step you want to change.

**[Analytical Hessian memory and accuracy](../benchmarks/ri-response.md#analytical-hessians)** · **[B2PLYP scaling and independent gradient checks](../benchmarks/ri-response.md)**

**[Default RI and how to switch it off](#using-ri-for-double-hybrids)** · [Controls and defaults](#fitting-and-convergence-controls) · [Spin weights](#default-spin-weights)

A double hybrid combines a self-consistent hybrid reference with a second-order perturbative correlation energy (PT2). Some recipes weight same-spin and opposite-spin pairs differently. Choose the [named functional](dft.md#double-hybrids) to set the coefficients consistently.

| Family | Distinguishing feature |
|---|---|
| B2, mPW2 and PBE-based double hybrids | A hybrid reference plus a scaled PT2 term |
| DSD and revDSD | Separate weights for opposite- and same-spin correlation, with the specified dispersion treatment |
| SOS and revDOD | Retain only the opposite-spin PT2 contribution |
| ωB2PLYP and ωB2GP-PLYP | Fixed exchange range parameters of 0.30 and 0.27 bohr⁻¹, respectively. PT2 uses the full Coulomb interaction. |

RKS and UKS support ground-state energies, gradients and analytical Hessians for the supported recipes. The dispersion term in a named D3(BJ) or D4 recipe contributes to the total energy surface. For excitation energies see [double-hybrid TDDFT](double-hybrid-tddft.md), which supports vertical calculations only.

## Using RI for double hybrids

**RI is the default for the second-order correlation (PT2) term.** With a matching
correlation basis, the same fit is used for the ground-state energy, analytical
gradient and Hessian. Leave `@double_hybrid` out to use the default. To switch
off only the PT2 fit, add this block to the input.

```text
@double_hybrid
  ri_aux = false
end
```

To disable the SCF fit too, add the following block. The two switches are independent. The older `NoRIJK` method-line spelling also disables the SCF fit.

```text
@scf
  ri_aux = false
end
```

**Water gradient inputs** · [Default RI-PT2](../../examples/dft/double_hybrid/water_b2plyp_gradient_ri.inp) · [Conventional PT2](../../examples/dft/double_hybrid/water_b2plyp_gradient_conventional.inp) · [Python with RI-PT2](../../python_examples/water_b2plyp_gradient_ri.py) · [Python with conventional PT2](../../python_examples/water_b2plyp_gradient_conventional.py)

The following `method = RKS B2PLYP` energies use the geometry in the linked water gradient inputs,
cc-pVDZ and the default frozen oxygen 1s pair. With automatic RI-JK the
reference uses `cc-pvdz-ri-jk_mrcc`. The fitted PT2 term uses `cc-pvdz-rifit`.

| `ri_aux` in `@scf` | `ri_aux` in `@double_hybrid` | SCF | PT2 | Total energy (Eₕ) |
|---|---|---|---|---:|
| omitted or `true` | omitted or `true` | RI-JK | RI | −76.353102228336 |
| omitted or `true` | `false` | RI-JK | Conventional | −76.353106422571 |
| `false` | omitted or `true` | Conventional | RI | −76.353103304452 |
| `false` | `false` | Conventional | Conventional | −76.353107496259 |

An explicit `ri_basis = cc-pvdz-rifit` gives the same energy and gradient as the
automatic fit here. To require a particular fit, specify its name. An
unavailable named basis is an error. In automatic mode Behemoth looks for
a matching `<orbital-basis>-rifit` on each atom, including when orbital
bases differ. If any atom lacks a match, it warns and uses conventional
PT2 for the whole molecule. A JK fitting basis is used for the reference
and a correlation fitting basis is used for PT2.

The ordinary output identifies the SCF choice under `Fock build` and the
PT2 fit under `RI basis for ground PT2`. When running with `--json`, inspect
`jk_basis` and `correlation_basis`, respectively. A null value means that
step used conventional integrals. Changing either fit leaves the frozen
core, spin weights and exchange range parameter unchanged.

For an open shell, the ground-state double hybrid uses conventional UKS
Coulomb and exchange. RI-PT2 is still automatic. To disable it, use the
same `ri_aux = false` block.

See the [B2PLYP gradient timings and finite-difference checks](../benchmarks/pt2-gradients.md) for the numerical effect of fitting at fixed geometry and basis.

## Closed-shell frequencies

```text
# Use RI-JK for the reference and the matching correlation fit for PT2.

nproc = 2
memory = 2048

method = RKS B2PLYP
basis = cc-pvdz
todo = Hessian Freq

charge = 0
multi = 1
xyz = [
  O   0.00   0.00  0.00
  H   0.76  -0.05  0.57
  H  -0.83   0.04  0.60
]

@double_hybrid
  frozen_core = auto
end

@scf
  jk_basis = def2-universal-jkfit
  max_iterations = 180
  energy_threshold = 1e-11
  density_threshold = 1e-10
  gradient_threshold = 1e-9
end
```

## Open-shell frequencies

```text
# Use a conventional unrestricted reference with fitted perturbative correlation.

nproc = 2
memory = 2048

method = UKS revDSD-PBEP86-D4 NoRIJK
basis = cc-pvdz
todo = Hessian Freq

charge = 0
multi = 2
xyz = [
  N   0.00   0.00  0.00
  H   0.76  -0.05  0.57
  H  -0.83   0.04  0.60
]

@double_hybrid
  frozen_core = auto
end

@scf
  max_iterations = 180
  energy_threshold = 1e-11
  density_threshold = 1e-10
  gradient_threshold = 1e-9
end
```

## Fitting and convergence controls

| Location | Keyword | Default | Values and purpose |
|---|---|---|---|
| `@double_hybrid` | `frozen_core` | `auto` | Freeze the chemical core in PT2 on a valence basis. The SCF retains the core. An integer freezes the lowest N orbitals per spin. [Counts and `unfreeze(Ne)`](../frozen-core.md#unfreeze-outer-core-electrons) |
| `@double_hybrid` | `ri_aux` | `true` | Fit PT2 automatically. Set `false` for conventional PT2. If a match is unavailable, the program warns and uses conventional pairs. |
| `@double_hybrid` | `ri_basis` | Matching correlation fit | Optional basis name for RI-PT2. Remove this line when disabling RI. |
| `@scf` | `ri_aux` | RKS fitted where supported, UKS conventional for double hybrids | Set `false` for conventional J/K. |
| `@scf` | `jk_basis` | Automatic for RI-JK | Set the SCF Coulomb and exchange fitting basis. Supported RKS jobs default to RI-JK. UKS double hybrids use conventional J/K. `NoRIJK` on the method line disables the SCF fit. |
| `@scf` | `energy_threshold`, `density_threshold`, `gradient_threshold` | `1e-10` Eₕ, `1e-8`, `1e-9` | Tighten the reference solution before judging a small change in PT2 or a force constant. The perturbative correction has no amplitude iterations. |
| `@grid` | `level`, `pruning` | `standard`, `amg` | Check XC quadrature independently of the two fitting choices. See [DFT quadrature](dft.md#quadrature-in-grid) and [SCF controls](hf.md#scf-convergence). |

For a controlled comparison, keep the geometry, frozen core, basis, XC grid and convergence thresholds fixed. Change one fit at a time, as in the [water example](#using-ri-for-double-hybrids).

## Default spin weights

The named method fixes the ground-state coefficients. The opposite-spin (OS) and same-spin (SS) weights below multiply the **unscaled** pair energies directly. They already include the perturbative mixing fraction. They also supply the defaults for both terms of the [vertical excitation correction](double-hybrid-tddft.md#controls-and-interpretation).

| Functional | HF exchange fraction | PT2 OS | PT2 SS |
|---|---:|---:|---:|
| B2PLYP, ωB2PLYP | 0.53 | 0.27 | 0.27 |
| B2GP-PLYP, ωB2GP-PLYP | 0.65 | 0.36 | 0.36 |
| B2K-PLYP, mPW2K-PLYP | 0.72 | 0.42 | 0.42 |
| B2T-PLYP | 0.60 | 0.31 | 0.31 |
| B2NC-PLYP | 0.81 | 0.55 | 0.55 |
| mPW2PLYP | 0.55 | 0.25 | 0.25 |
| mPW2NC-PLYP | 0.67 | 0.49 | 0.49 |
| PBE0-DH | 0.50 | 0.125 | 0.125 |
| PBE-QIDH | ∛(1/3) | 1/3 | 1/3 |
| SOS1-PBE-QIDH | ∛(1/3) | 4/9 | 0 |
| PBE0-2 | ∛(1/2) | 1/2 | 1/2 |
| SOS0-PBE0-2 | ∛(1/2) | 2/3 | 0 |
| LS1DH-PBE | 0.75 | 27/64 | 27/64 |
| B2PI-PLYP | 0.60 | 0.27 | 0.27 |
| DSD-BLYP-D3(BJ) | 0.71 | 0.47 | 0.40 |
| DSD-PBEP86-D3(BJ) | 0.69 | 0.52 | 0.22 |
| revDSD-PBEP86-D4 | 0.69 | 0.5922 | 0.0636 |
| revDOD-PBEP86-D4 | 0.69 | 0.6122 | 0 |

For the two ω variants, the exchange column gives the short-range fraction. Long-range exchange reaches 100%. The fixed range parameter is part of the functional.

## References

### B2 and mPW families

- **B2PLYP** · S. Grimme, [Semiempirical hybrid density functional with perturbative second-order correlation](https://doi.org/10.1063/1.2148954), *J. Chem. Phys.* **124**, 034108 (2006).
- **Analytical double-hybrid gradients** · F. Neese, T. Schwabe and S. Grimme, [Analytic derivatives for perturbatively corrected “double hybrid” density functionals: Theory, implementation, and applications](https://doi.org/10.1063/1.2712433), *J. Chem. Phys.* **126**, 124115 (2007).
- **mPW2PLYP** · T. Schwabe and S. Grimme, [Towards chemical accuracy for the thermodynamics of large molecules: new hybrid density functionals including non-local correlation effects](https://doi.org/10.1039/B608478H), *Phys. Chem. Chem. Phys.* **8**, 4398 (2006).
- **B2K-PLYP, mPW2K-PLYP and B2T-PLYP** · A. Tarnopolsky, A. Karton, R. Sertchook, D. Vuzman and J. M. L. Martin, [Double-Hybrid Functionals for Thermochemical Kinetics](https://doi.org/10.1021/jp710179r), *J. Phys. Chem. A* **112**, 3–8 (2008).
- **B2GP-PLYP** · A. Karton, A. Tarnopolsky, J.-F. Lamère, G. C. Schatz and J. M. L. Martin, [*J. Phys. Chem. A* **112**, 12868–12886 (2008)](https://doi.org/10.1021/jp801805p).
- **B2NC-PLYP and mPW2NC-PLYP** · F. Yu, [Double-Hybrid Density Functionals Free of Dispersion and Counterpoise Corrections for Non-Covalent Interactions](https://doi.org/10.1021/jp5005506), *J. Phys. Chem. A* **118**, 3175–3182 (2014).
- **B2PI-PLYP** · J. C. Sancho-García and A. J. Pérez-Jiménez, [Assessment of double-hybrid energy functionals for π-conjugated systems](https://doi.org/10.1063/1.3212881), *J. Chem. Phys.* **131**, 084108 (2009).
- **ωB2PLYP and ωB2GP-PLYP** · M. Casanova-Páez, M. B. Dardis and L. Goerigk, [ωB2PLYP and ωB2GPPLYP: The First Two Double-Hybrid Density Functionals with Long-Range Correction Optimized for Excitation Energies](https://doi.org/10.1021/acs.jctc.9b00013), *J. Chem. Theory Comput.* **15**, 4735–4744 (2019).

### PBE and density scaling

- **PBE0-DH** · E. Brémond and C. Adamo, [Seeking for parameter-free double-hybrid functionals: The PBE0-DH model](https://doi.org/10.1063/1.3604569), *J. Chem. Phys.* **135**, 024106 (2011).
- **LS1DH** · J. Toulouse, K. Sharkas, E. Brémond and C. Adamo, [Communication: Rationale for a new class of double-hybrid approximations in density-functional theory](https://doi.org/10.1063/1.3640019), *J. Chem. Phys.* **135**, 101102 (2011).
- **PBE0-2** · J.-D. Chai and S.-P. Mao, [Seeking for reliable double-hybrid density functionals without fitting parameters: The PBE0-2 functional](https://doi.org/10.1016/j.cplett.2012.04.045), *Chem. Phys. Lett.* **538**, 121–125 (2012).
- **PBE-QIDH** · É. Brémond, J. C. Sancho-García, Á. J. Pérez-Jiménez and C. Adamo, [Communication: Double-hybrid functionals from adiabatic-connection: The QIDH model](https://doi.org/10.1063/1.4890314), *J. Chem. Phys.* **141**, 031101 (2014).
- **Opposite-spin scaling for PBE-QIDH** · É. Brémond, M. Savarese, J. C. Sancho-García, Á. J. Pérez-Jiménez and C. Adamo, [Quadratic integrand double-hybrid made spin-component-scaled](https://doi.org/10.1063/1.4944465), *J. Chem. Phys.* **144**, 124104 (2016).

### Spin-dependent dispersion-corrected double hybrids

- **DSD double hybrids with D3(BJ)** · S. Kozuch and J. M. L. Martin, [Spin‐component‐scaled double hybrids: An extensive search for the best fifth‐rung functionals blending DFT and perturbation theory](https://doi.org/10.1002/jcc.23391), *J. Comput. Chem.* **34**, 2327–2344 (2013).
- **Revised DSD and DOD parameters with D4** · G. Santra, N. Sylvetsky and J. M. L. Martin, [Minimally Empirical Double-Hybrid Functionals Trained against the GMTKN55 Database: revDSD-PBEP86-D4, revDOD-PBE-D4, and DOD-SCAN-D4](https://doi.org/10.1021/acs.jpca.9b03157), *J. Phys. Chem. A* **123**, 5129–5143 (2019).

---

[All methods](../../README.md#methods) · [Input guide](../input.md) · [Basis sets](../basis.md)
