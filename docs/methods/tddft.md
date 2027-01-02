# TDDFT and the Tamm–Dancoff approximation

> **Example inputs** &nbsp; **[CAM-B3LYP spectrum](../../examples/response/cam_b3lyp_tddft.inp)** · **[TDA gradient](../../examples/response/water_tda_pbe0_gradient.inp)** ([XYZ](../../examples/response/water.xyz)) · **[Triplet spectrum](../../examples/response/water_tda_pbe0_triplet.inp)** · **[Open-shell response](../../examples/response/nh2_uks_pbe0_tddft.inp)** ([XYZ](../../examples/response/nh2_radical.xyz))

**[RI fitting controls](../ri-fitting.md)** · Use `ri_aux = true` or `ri_aux = false` in `@tddft`.

**[Controls and defaults](#controls-in-tddft)** · [Solvers and tolerances](#solvers-and-tolerances) · [State tracking](#state-tracking)

Time-dependent density functional theory (TDDFT) obtains neutral excitations from the linear response of a [Kohn–Sham reference](dft.md). Choose the functional, decide whether to retain excitation–de-excitation coupling and select a state within the desired spin channel.

| Method line | Response calculation |
|---|---|
| `RKS PBE0 TDDFT` | Coupled excitation and de-excitation amplitudes on a closed-shell reference |
| `RKS PBE0 TDDFT-TDA` | Tamm–Dancoff approximation (TDA). Only the excitation block enters the eigenproblem. |
| `UKS PBE0 TDDFT` | Spin-conserving response of an unrestricted reference |

Both TDDFT and TDA support analytical excited-state gradients and Hessians on supported LDA, GGA, meta-GGA and hybrid paths. The available derivatives depend on the functional, reference and integral backend. Check the [functional coverage](../validation.md#functional-coverage-for-excitation-energies-and-state-gradients) and the derivative plan with `behemoth --check job.inp`. [Double-hybrid excitations](double-hybrid-tddft.md) are vertical only.

## Vertical spectrum with a range-separated hybrid

```text
# Compute three vertical CAM-B3LYP roots using conventional integrals.

nproc = 2
memory = 2048

method = RKS CAM-B3LYP TDDFT NoRIJK
basis = def2-svp
todo = energy

charge = 0
multi = 1
xyz = [
  O 0 0 0
  H 0 -.757 .587
  H 0 .757 .587
]

@tddft
  roots = 3
  solver = davidson
  ri_aux = false
end

@grid
  radial_points = 100
  angular_points = 434
  pruning = none
end

@scf
  ethresh = 1e-12
  qconv = 1e-10
  gconv = 1e-10
end
```

For this calculation `NoRIJK` selects conventional SCF integrals and `ri_aux = false` in `@tddft` selects conventional response integrals. The Davidson solver targets the requested low roots. Inspect the excitation energies, oscillator strengths and dominant orbital transitions together.

## Selected excited-state gradient

```text
# Calculate the first PBE0 TDA singlet gradient with fitted response integrals.

nproc = 2
memory = 2048

method = RKS PBE0 TDDFT-TDA
basis = def2-SVP
todo = Gradient

charge = 0
multi = 1
xyz = [
  O  0.000000  0.000000  0.000000
  H  0.000000  0.000000  0.950000
  H  0.895670  0.000000 -0.316663
]

@tddft
  roots = 3
  root = 1
  ri_aux = true
end
```

## Controls in `@tddft`

### States and integral accuracy

| Keyword | Default | Values and purpose |
|---|---|---|
| `roots` | `5` | Number of roots in one spin channel. Include nearby states when assigning a band or following a state. |
| `root` | Unset for a spectrum | Select a state from 1 through `roots` for derivatives. Specify it explicitly. An adiabatic calculation defaults to the first excited state. |
| `spin` | `singlet` on RKS, `unrestricted` on UKS | On RKS choose `singlet` or `triplet` with `multi = 1`. UKS uses the spin-conserving unrestricted response. |
| `ri_aux` | Follows the reference where supported | Set `true` for fitted response or `false` for four-centre integrals. Put `ri_aux = false` in both `@scf` and `@tddft` for conventional integrals throughout. |
| `aux` | Reference JK basis for fitted response | Giving a basis name requests fitted response integrals. Avoid a conflicting `jk_basis` in `@scf` or `ri_aux = false` in the response block. |

### Solvers and tolerances

| Keyword | Default | Values and purpose |
|---|---|---|
| `solver` | `auto` | For spectra, use `dense` through 4,000 configurations, then iterative matrix-free products. `davidson` forces iteration. `lowmem` trades extra products for a smaller subspace on supported TDA jobs. |
| `tolerance` | `1e-5` | Positive residual-norm target for the iterative spectrum. Tighten this to separate closely spaced roots. Dense diagonalization has no iteration tolerance. |
| `maxiter` | `200` | Positive iteration limit. Raise it when the residual is still falling at the limit. |
| `grad_tolerance` | `2.5e-7` | Tolerance for the excitation amplitudes entering the analytical gradient. Tighten it independently of the vertical spectrum. |
| `zvector_tolerance` | `1e-6` | Orbital-relaxation residual target. Lower it when checking force accuracy. |
| `hessian_solver` | `auto` | Choose by workspace estimates. `dense` forms and factors the response matrices. `matrix_free` uses iterative products. This choice is independent of the excitation eigensolver. |
| `degenerate_roots` | `1` | For an isolated, exactly degenerate group, give the size of the contiguous block starting at `root`. Include all members in `roots`. Use a standalone analytical Hessian or frequency job with following off. |

The analytical Hessian tightens the amplitude and Z-vector tolerances to at most `1e-9`. It also limits the reference energy, density and orbital tolerances to `1e-11`, `1e-9` and `1e-9`, respectively. Tighter user values are retained. The [SCF](hf.md#scf-convergence) and [grid](dft.md#quadrature-in-grid) control the underlying reference.

### State tracking

| Keyword | Default | Values and purpose |
|---|---|---|
| `follow_root` | `off` | Keep energy order. Set `on` to match transition-density character to the initial state through a geometry or derivative workflow. |
| `follow_write` | Unset | File path for saving the reference used to track the state. Requires `follow_root = on`. |
| `follow_read` | Unset | Load an existing reference for a continuation. Requires following. Use only one of `follow_read` and `follow_write` in a job. |

Use `todo = Opt` for the selected excited surface or `todo = Adiabatic` to compare the ground- and excited-state minima. For a harmonic 0–0 correction add `vibrations = zpe` in `@adiabatic`. Check the character of nearby roots along the path. The [triplet spectroscopy guide](../spectroscopy.md#triplet-energies-and-spin-free-overlaps) explains how to interpret spin-free overlaps.

## References

Report the [exchange–correlation functional](dft.md#papers-by-functional) with the response approximation.

- **Time-dependent density functional theory** · E. Runge and E. K. U. Gross, [Density-Functional Theory for Time-Dependent Systems](https://doi.org/10.1103/PhysRevLett.52.997), *Phys. Rev. Lett.* **52**, 997–1000 (1984).
- **Casida response equations** · M. E. Casida, [Time-Dependent Density Functional Response Theory for Molecules](https://doi.org/10.1142/9789812830586_0005), in *Recent Advances in Density Functional Methods*, Part I, edited by D. P. Chong, World Scientific, pp. 155–192 (1995).
- **Tamm–Dancoff approximation** · S. Hirata and M. Head-Gordon, [Time-dependent density functional theory within the Tamm–Dancoff approximation](https://doi.org/10.1016/S0009-2614(99)01149-5), *Chem. Phys. Lett.* **314**, 291–299 (1999).
- **Analytical excited-state gradients** · F. Furche and R. Ahlrichs, [Adiabatic time-dependent density functional methods for excited state properties](https://doi.org/10.1063/1.1508368), *J. Chem. Phys.* **117**, 7433–7447 (2002).
- **TDA Hessians** · J. Liu and W. Liang, [Analytical Hessian of electronic excited states in time-dependent density functional theory with Tamm-Dancoff approximation](https://doi.org/10.1063/1.3605504), *J. Chem. Phys.* **135**, 014113 (2011).
- **Coupled TDDFT Hessians** · J. Liu and W. Liang, [Analytical approach for the excited-state Hessian in time-dependent density functional theory: Formalism, implementation, and performance](https://doi.org/10.1063/1.3659312), *J. Chem. Phys.* **135**, 184111 (2011).
- **Extrapolating the initial transition density in molecular dynamics** · M. Nottoli, D. Castrignano', P. Mazzeo, L. Cupellini and B. Stamm, [Making excited state MD faster: Extrapolation of transition densities for TD-DFT calculations](https://doi.org/10.1063/5.0323068), *J. Chem. Phys.* **164**, 154103 (2026).

---

[All methods](../../README.md#methods) · [Input guide](../input.md) · [Basis sets](../basis.md)
