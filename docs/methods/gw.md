# GW quasiparticle energies

> **Example inputs** &nbsp; **[Neutral water](../../examples/gw/water_g0w0.inp)** · **[Cation gradient](../../examples/gw/water_g0w0_cation_gradient.inp)** · **[evGW and BSE](../../examples/gw/water_evgw_bse.inp)** · **[qsGW and BSE](../../examples/gw/water_qsgw_bse.inp)**

**[RI fitting controls](../ri-fitting.md)** · Use `ri_aux = true` or `ri_aux = false` in `@gw`.

**[Controls and defaults](#orbital-spaces-and-integral-accuracy)** · [Self-energy](#screening-and-self-energy-in-gw) · [Self-consistency](#self-consistency-in-gw) · [Ion and geometry controls](#ion-and-geometry-controls-in-gw)

A GW calculation can start from a **neutral molecule**. The quasiparticle energies describe removal or addition of an electron. Their frontier difference is the fundamental gap. For a neutral optical excitation, the electron and hole interact and the appropriate next step is [BSE](bse.md).

| Method | Quantities updated | Analytical gradient of the ion |
|---|---|---|
| `G0W0` | One evaluation starting from HF or DFT orbitals and energies | Supported |
| `evGW0` | Iterate quasiparticle energies in the Green function while keeping the initial screening | Supported |
| `evGW` | Update quasiparticle energies in the Green function and screening, retaining the orbitals | Supported |
| `qsGW` | Update the effective one-electron Hamiltonian, orbitals and eigenvalues | Unavailable |

## One-shot water spectrum

```text
# Compute one-electron removal and addition energies for neutral water.

nproc = 2
memory = 2048

method = HF G0W0
basis = sto-3g

charge = 0
multi = 1
xyz = [
  O 0.000000 0.000000 0.000000
  H 0.000000 0.000000 0.950000
  H 0.895670 0.000000 -0.316663
]
```

For a bound frontier state the typical estimates are $I=-\varepsilon_\mathrm{HOMO}^{\mathrm{QP}}$ and $A=-\varepsilon_\mathrm{LUMO}^{\mathrm{QP}}$. The minimal basis keeps the example small. Electron affinities in particular need careful tests with diffuse functions. Inspect the quasiparticle weights and convergence flags before assigning a pole.

## Gradient after electron removal

```text
# Differentiate the cation energy obtained from the neutral reference.

nproc = 2
memory = 2048

method = HF G0W0
basis = sto-3g
todo = Gradient

charge = 0
multi = 1
xyz = [
  O 0.000000 0.000000 0.000000
  H 0.000000 0.000000 0.950000
  H 0.895670 0.000000 -0.316663
]

@gw
  state = cation
end
```

Keep `charge = 0` and `multi = 1` for the water reference. In `@gw`, `state = cation` follows removal from the HOMO and `state = anion` follows addition to the LUMO. The target surfaces are $E_N-\varepsilon_\mathrm{HOMO}^{\mathrm{QP}}$ and $E_N+\varepsilon_\mathrm{LUMO}^{\mathrm{QP}}$, respectively. These gradients require a supported closed-shell HF or RKS reference. No analytical GW Hessian is available.

The example reports a regularized self-energy for the gradient. Its flow parameter is $s=200\,E_h^{-2}$. The factor $(1-\exp[-2sD^2])/D$ replaces the pole $1/D$ for a denominator $D$. This also matters for [BSE](bse.md) geometry jobs. Comparing a gradient against finite differences requires the **same regularization** at every displacement.

## Orbital spaces and integral accuracy

Place the following keys inside `@gw`. For a convergence study, first check the orbital and auxiliary bases, then increase the number of active virtual orbitals until the energies of interest are stable. Keep the same frozen core throughout.

| Key | Default | What it controls |
|---|---|---|
| `frozen_core` | `auto` | Freeze the chemical core in $G$ with a valence basis. $W$ inherits this setting unless overridden. [Counts and `unfreeze(Ne)`](../frozen-core.md#unfreeze-outer-core-electrons) |
| `frozen_virtual` | `0` | Number of highest virtual orbitals removed from $G$. Increasing this saves work and can change the quasiparticle energies. |
| `virtual_cutoff` | No cutoff | Remove virtuals with orbital energies above this value in eV. When a count is also given, the more restrictive limit wins. |
| `screening_frozen_core` | Inherit `frozen_core` | Override the frozen occupied count in $W$ only. Give an absolute number of orbitals here. To apply the same electron release to $G$ and $W$, set `frozen_core` and omit this override. |
| `screening_frozen_virtual` | Inherit `frozen_virtual` | Override the number of high virtuals omitted from $W$. |
| `screening_virtual_cutoff` | Inherit `virtual_cutoff` | Upper orbital energy in eV for virtuals in $W$. Test the screening space separately if you truncate it. |
| `frontier_orbitals` | `10` | Orbitals printed on each side of the frontier. Changing this value affects only the report. Alias `orbital_window`. |
| `ri_aux` | `false` | Set `true` for fitted integrals. For supported spectral gradient and geometry jobs, `integrals = cholesky` can replace this switch. The reference SCF has its own integral choice. |
| `aux` | Selected from the orbital basis | Auxiliary basis for fitted GW. Name a compatible fitting set explicitly when no match is available or to test auxiliary-basis convergence. |
| `cholesky_threshold` | `1e-6` | Residual tolerance for pivoted Cholesky integrals. Lower values retain more factors. This control also selects Cholesky and is unavailable for a standalone spectrum. |

The alternative keys `ncoreg` and `nvirtualg` set the same counts as `frozen_core` and `frozen_virtual`. Their screening counterparts are `ncorew` and `nvirtualw`. Use one spelling per setting.

## Screening and self-energy in `@gw`

| Key | Default | What it controls |
|---|---|---|
| `screening` | `rpa` | Coupled direct RPA in $W$. With the spectral self-energy, `tda` drops the de-excitation block in the screening calculation. The final [BSE](bse.md) equation has its own TDA choice. |
| `self_energy` | `spectral` | Sum over screening poles. Choose `contour` for a supported fitted contour-deformation calculation with coupled screening. |
| `quadrature_points` | `48` | Positive number of imaginary-frequency nodes for contour deformation. Increase it to check the integral. |
| `quadrature_scale` | `1.0` hartree | Positive frequency scale of the quadrature. Smaller values concentrate more nodes near zero. Check the result at higher order when changing the scale. |
| `solver` | `newton` | Solve the quasiparticle equation iteratively. `linearized` takes the linear approximation. `scan` searches for poles over a specified energy interval. |
| `scan_window` | `1.5` hartree | Half-width of the spectral scan around the reference orbital energy. Increase it if a peak falls near the edge. |
| `scan_step` | `0.01` hartree | Energy spacing of the scan. Use a smaller positive step to resolve close peaks. It must be smaller than `scan_window`. |
| `eta` | `0` hartree | Nonnegative denominator broadening. A positive value smooths poles and can move the roots. Alias `broadening`. |
| `weight_warning` | `0.5` | Warn for a quasiparticle weight $Z$ below this value in [0, 1]. This flag alone never removes an orbital. |
| `regularization` | `none` for spectral single points, `srg` for spectral geometry derivatives | Regularize near-pole denominators for G₀W₀ and evGW. Use the same setting when comparing energies and gradients. Contour deformation has no SRG option. |
| `qs_regularization` | `srg` | Regularization of the qsGW self-energy matrix. `eta` uses broadening instead. |
| `srg_flow` | `200` for G₀W₀ and evGW, `500` for qsGW | Positive SRG flow in inverse squared hartree. Larger values approach the unregularized denominators away from poles. Set `regularization = srg` explicitly for a spectral G₀W₀ or evGW single point. |

## Self-consistency in `@gw`

**GW convergence and batch jobs.** If evGW, evGW₀ or qsGW reaches `sc_iterations` without meeting `sc_threshold`, the executable returns a nonzero exit status. The output retains the GW cycle history and reports the final residual and target. The calculation stops before the BSE spectrum. Increase `sc_iterations` in `@gw` if the residual is still decreasing. For oscillating residuals, check the orbital window and the mixing settings. G₀W₀ has no outer self-consistency cycle.

These settings govern the outer GW iteration. The [SCF controls](hf.md) govern the initial HF or DFT orbitals.

| Key | Default | What it controls |
|---|---|---|
| `sc_iterations` | `64` | Maximum GW cycles. Raise the limit if the residual is still decreasing. |
| `sc_threshold` | `1e-6` for evGW₀ and evGW, `1e-5` for qsGW single points | Stop on the largest quasiparticle energy change in evGW, or the effective Fock residual in restricted qsGW, in hartree. Unrestricted qsGW checks the density commutator. Lower values demand closer self-consistency. |
| `sc_diis` | `5` | Number of updates stored for DIIS extrapolation. Use `0` to disable it, or shorten the history if extrapolation oscillates. |
| `sc_damping` | `0.5` | Fraction of the previous effective Fock matrix retained by qsGW. Use `0` for no damping or increase towards 1 to reduce oscillations. This setting has no effect on evGW. |
| `sc_satellite_weight` | `0.1` | If evGW stalls, use a neighbouring quasiparticle shift in the same occupation class for a satellite-dominated level below this weight. Use `0` to disable this safeguard. |

In qsGW the final reference column already contains the updated qsGW eigenvalues. The accompanying G₀W₀ column is a one-shot diagnostic on the final determinant. The BSE calculation uses the qsGW spectrum.

## Ion and geometry controls in `@gw`

| Key | Default | What it controls |
|---|---|---|
| `state` | `cation` | For a charged-state derivative, remove an electron or select `anion` to add one. The input charge and multiplicity still describe the starting determinant. |
| `orbital` | HOMO for removal, LUMO for addition | Select a pole with `HOMO-1`, `LUMO+1` or a one-based orbital number. Match its occupation to the chosen process. |
| `ground` | `scf` | Energy of the underlying neutral surface. `rpa` uses exact exchange plus direct RPA correlation. The choice affects the total surface and its derivatives. |
| `qp_window` | `10` eV | In supported spectral BSE and evGW derivative jobs, solve for orbitals within the window of the frontier. `3:2` fixes three occupied and two virtual levels. `all` solves all active levels. |
| `qp_min_weight` | `0.5` | Minimum G₀W₀ weight accepted while expanding the automatic window away from the frontier. Use `0` to remove the weight test. Explicit counts bypass the test. |

The automatic window fixes the number of levels at the initial geometry. Outside it, occupied levels receive the HOMO correction and virtuals receive the LUMO correction. Check a larger window before trusting a state involving deeper occupied or higher virtual orbitals. Use `frozen_virtual` or `virtual_cutoff` to change the virtual space of an ordinary vertical calculation.

## References

The HF-based GW implementation was ported with permission from [QuAcK](https://pfloos.github.io/QuAcK/project.html) by Pierre-François Loos and collaborators. Choose the sources for your self-consistency scheme and any optional regularization.

- **Original GW equations** · L. Hedin, [New Method for Calculating the One-Particle Green's Function with Application to the Electron-Gas Problem](https://doi.org/10.1103/PhysRev.139.A796), *Phys. Rev.* **139**, A796–A823 (1965).
- **Eigenvalue updates in molecular GW** · X. Blase, C. Attaccalite and V. Olevano, [First-principles GW calculations for fullerenes, porphyrins, phtalocyanine, and other molecules of interest for organic photovoltaic applications](https://doi.org/10.1103/PhysRevB.83.115103), *Phys. Rev. B* **83**, 115103 (2011).
- **Quasiparticle self-consistency** · M. van Schilfgaarde, T. Kotani and S. Faleev, [Quasiparticle Self-Consistent GW Theory](https://doi.org/10.1103/PhysRevLett.96.226402), *Phys. Rev. Lett.* **96**, 226402 (2006).
- **Static Hermitian quasiparticle Hamiltonian** · T. Kotani, M. van Schilfgaarde and S. V. Faleev, [Quasiparticle self-consistent GW method: A basis for the independent-particle approximation](https://doi.org/10.1103/PhysRevB.76.165106), *Phys. Rev. B* **76**, 165106 (2007).
- **Similarity renormalization of the self-energy** · A. Marie and P.-F. Loos, [A Similarity Renormalization Group Approach to Green’s Function Methods](https://doi.org/10.1021/acs.jctc.3c00281), *J. Chem. Theory Comput.* **19**, 3943–3957 (2023).
- **Analytical G₀W₀ gradients** · J. Tölle, [Fully Analytic G₀W₀ Nuclear Gradients](https://doi.org/10.1021/acs.jpclett.5c00046), *J. Phys. Chem. Lett.* **16**, 3672–3678 (2025).
- **Analytical G₀W₀ gradients from a similarity-transformed Hamiltonian** · M.-P. Kitsaras, J. Tölle and P.-F. Loos, [Analytic G₀W₀ gradients based on a double-similarity transformation equation-of-motion coupled-cluster treatment](https://doi.org/10.1063/5.0309945), *J. Chem. Phys.* **164**, 044122 (2026).
- **Density inversion for the local MP2 reference** · Q. Wu and W. Yang, [A direct optimization method for calculating density functionals and exchange–correlation potentials from electron densities](https://doi.org/10.1063/1.1535422), *J. Chem. Phys.* **118**, 2498–2509 (2003).

---

[All methods](../../README.md#methods) · [Input guide](../input.md) · [Basis sets](../basis.md)
