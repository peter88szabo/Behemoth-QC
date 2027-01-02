# Bethe–Salpeter equation for neutral excitations

> **Example inputs** &nbsp; **[evGW singlets and triplets](../../examples/gw/water_evgw_bse.inp)** · **[HF and TDA](../../examples/gw/lih_g0w0_bse_tda_gradient.inp)** · **[Triplet gradient](../../examples/gw/water_g0w0_bse_gradient.inp)** · **[Local-fit MP2](../../examples/gw/lih_evgw_mp2.inp)**

**[RI fitting controls](../ri-fitting.md)** · Use `ri_aux = true` or `ri_aux = false` in `@bse`.

**[Controls and defaults](#state-selection-in-bse)** · [Dipole response](#ground-state-dipole-response-in-bse) · [GW accuracy](gw.md#orbital-spaces-and-integral-accuracy)

The Bethe–Salpeter equation (BSE) combines [GW quasiparticle gaps](gw.md) with an interacting electron–hole kernel. The standard kernel uses static screening $W(0)$. Its eigenvalues are neutral excitation energies. They can differ substantially from the quasiparticle gap.

## Selecting the reference and the response

| Method line | Calculation |
|---|---|
| `HF G0W0 BSE-full` | HF reference, one-shot quasiparticles and coupled excitation and de-excitation equations |
| `RKS PBE NoRIJK evGW BSE-TDA` | PBE orbitals, eigenvalue self-consistency and the resonant block only |
| `RKS PBE NoRIJK qsGW BSE-full` | Quasiparticle self-consistency followed by the coupled BSE spectrum. Vertical calculations only. |
| `BSE@evGW@MP2` | Fit a local potential to the relaxed RHF-MP2 density, then run evGW and coupled BSE. Vertical calculations only. |

**BSE retains excitation–de-excitation coupling by default.** Choose the solver on the `method` line. This rule also applies to evGW, qsGW and the local MP2 starting orbitals.

| Solver | Reference first | Compact form |
|---|---|---|
| Coupled | `HF G0W0 BSE` or `HF G0W0 BSE-full` | `BSE@G0W0@HF` |
| Tamm–Dancoff | `HF G0W0 BSE-TDA` | `BSE-TDA@G0W0@HF` |

**Older inputs.** If the separate `BSE` token previously gave you TDA, change it to `BSE-TDA` to reproduce that calculation. The `screening` option in `@gw` controls the GW screening step separately.

With `@MP2` the fitted potential supplies orbitals **and** eigenvalues. No DFT starting functional is required. `mp2_fit_lambda` in `@bse` controls the fit regularization. Screening uses the independent-particle response of the fitted orbitals. This is different from inserting a correlated MP2 response matrix into the kernel.

## Spectrum in both spin channels

```text
# Compute three singlets and three triplets from the PBE-based evGW spectrum.

nproc = 2
memory = 2048

method = RKS PBE NoRIJK evGW BSE-full
basis = sto-3g

charge = 0
multi = 1
xyz = [
  O 0.000000 0.000000 0.000000
  H 0.000000 0.000000 0.950000
  H 0.895670 0.000000 -0.316663
]

@bse
  roots = 3
  spin = both
end
```

Use `@gw` for integral fitting, the quasiparticle window and self-consistency. Use `@bse` for `roots` and `spin`. The number of neutral states and the quasiparticle window control different spaces. Check the GW convergence flag before interpreting BSE roots. An [unrestricted NH₂ example](../../examples/gw/nh2_bse_tda.inp) illustrates an open-shell vertical calculation.

## Selected-state derivative

```text
# Differentiate the lowest LiH singlet in the Tamm-Dancoff approximation.

nproc = 2
memory = 2048

method = HF G0W0 BSE-tda
basis = def2-svp
todo = gradient

charge = 0
multi = 1
xyz = [
  Li 0 0 0
  H 0 0 1.6
]

@gw
  ri_aux = true
end

@bse
  spin = singlet
  roots = 2
  root = 1
end
```

For a gradient choose **one** spin and a one-based `root` within that channel. Supported static G₀W₀, evGW₀ and evGW jobs use conventional RHF or supported RKS references with `NoRIJK`. The example uses fitted GW integrals on conventional HF orbitals. Both coupled and TDA gradients are available. For gradient checks match the [GW self-energy regularization](gw.md#gradient-after-electron-removal) across geometries. Where supported, force constants come from numerical differentiation of analytical gradients. Keep the same state and quasiparticle window throughout.

## State selection in `@bse`

| Key | Default | What it controls |
|---|---|---|
| `spin` | `singlet` | For a closed shell, request `singlet`, `triplet` or `both`. A geometry derivative needs one channel. |
| `roots` | `10` | Number of low excitations requested per spin channel. Increase it to include nearby states for assignment and state following. Alias `nroots`. |
| `root` | `1` | One-based state within the selected spin channel for a derivative. Include at least this many roots. |
| `follow` | `overlap` | Follow the transition density by overlap along a geometry path. `off` keeps the energy-order index and can change state character near a crossing. |
| `chemical_labels` | `false` | Add chemical assignments to the transition analysis. Check the dominant orbitals for mixed states. |
| `mp2_fit_lambda` | `1e-3` | Positive regularization for the local potential fitted to the relaxed MP2 density in `@MP2` spectra. A larger value suppresses poorly determined potential components. Check the sensitivity of the virtual spectrum. |
| `dynamical` | `false` | Add the [frequency-dependent correction](dynamical-bse.md) to a vertical spectrum. Alias `dynamic`. |

For numerical convergence, use [the GW settings](gw.md#orbital-spaces-and-integral-accuracy). The defaults are `frozen_core = auto`, `frozen_virtual = 0`, `ri_aux = false` and `screening = rpa`. Converge the quasiparticle energies and the virtual space before comparing kernels. Raising `roots` alone leaves the screening space unchanged. See [`@gw` core selection and `unfreeze(Ne)`](../frozen-core.md#unfreeze-outer-core-electrons) for the occupied window.

## Ground-state dipole response in `@bse`

| Key | Default | What it controls |
|---|---|---|
| `polarizability` | `false` | Compute the static electronic dipole polarizability at fixed nuclei in bohr³. |
| `imaginary_frequencies` | Empty | Comma-separated nonnegative imaginary-frequency arguments in hartree, for example `0.0,0.2,0.5`. This also requests the static tensor. |
| `c6` | `false` | Compute the isotropic dispersion coefficient for a pair of identical molecules in hartree bohr⁶. |

Use an ordinary static coupled or TDA spectrum on spectral G₀W₀, evGW or qsGW. Include the singlet channel. The [water response input](../../examples/gw/water_c6.inp) illustrates these options. The response calculation uses the complete active charge spectrum even when `roots` limits the printed list.

## Related calculations

- [Correlation-augmented BSE](cbse.md) modifies the static screening and correlation kernel.
- [Dynamical BSE](dynamical-bse.md) estimates a frequency-dependent shift of a static root.

## References

For a calculation on a GW reference, also cite the [GW treatment](gw.md#references) used to generate the quasiparticles. The [water benchmark](../validation.md#singlet-energies-and-dynamical-shifts-in-water) compares the static singlet roots and dynamical shifts with QuAcK. The gradient paper below treats G₀W₀. The [dynamical](dynamical-bse.md#references) and [correlation-augmented](cbse.md#references) kernels have separate sources.

- **Original two-particle equation** · E. E. Salpeter and H. A. Bethe, [A Relativistic Equation for Bound-State Problems](https://doi.org/10.1103/PhysRev.84.1232), *Phys. Rev.* **84**, 1232–1242 (1951).
- **Screened electron–hole interaction and optical spectra** · M. Rohlfing and S. G. Louie, [Electron-hole excitations and optical spectra from first principles](https://doi.org/10.1103/PhysRevB.62.4927), *Phys. Rev. B* **62**, 4927–4944 (2000).
- **Molecular GW–BSE formalism** · X. Blase, I. Duchemin, D. Jacquemin and P.-F. Loos, [The Bethe–Salpeter Equation Formalism: From Physics to Chemistry](https://doi.org/10.1021/acs.jpclett.0c01875), *J. Phys. Chem. Lett.* **11**, 7371–7382 (2020).
- **Spin-conserving equations for unrestricted references** · E. Monino and P.-F. Loos, [Spin-Conserved and Spin-Flip Optical Excitations from the Bethe–Salpeter Equation Formalism](https://doi.org/10.1021/acs.jctc.1c00074), *J. Chem. Theory Comput.* **17**, 2852–2867 (2021).

### Derivatives and dynamical screening

- **Analytical gradients for BSE@G₀W₀** · J. Tölle, M.-P. Kitsaras and P.-F. Loos, [Fully Analytic Nuclear Gradients for the Bethe–Salpeter Equation](https://doi.org/10.1021/acs.jpclett.5c02219), *J. Phys. Chem. Lett.* **16**, 11134–11143 (2025).
- **Frequency-dependent correction** · P.-F. Loos and X. Blase, [Dynamical correction to the Bethe–Salpeter equation beyond the plasmon-pole approximation](https://doi.org/10.1063/5.0023168), *J. Chem. Phys.* **153**, 114120 (2020).

### Dipole response and local starting orbitals

- **Molecular dipole response** · F. Bruneval et al., [molgw 1: Many-body perturbation theory software for atoms, molecules, and clusters](https://doi.org/10.1016/j.cpc.2016.06.019), *Comput. Phys. Commun.* **208**, 149–161 (2016).
- **Dispersion from the imaginary-frequency response** · H. B. G. Casimir and D. Polder, [The Influence of Retardation on the London-van der Waals Forces](https://doi.org/10.1103/PhysRev.73.360), *Phys. Rev.* **73**, 360–372 (1948).
- **Casimir–Polder integral, Eq. 60** · J. Hermann, R. A. DiStasio Jr. and A. Tkatchenko, [First-Principles Models for van der Waals Interactions in Molecules and Materials: Concepts, Theory, and Applications](https://doi.org/10.1021/acs.chemrev.6b00446), *Chem. Rev.* **117**, 4714–4758 (2017).
- **Local potential fit for the MP2 starting density** · Q. Wu and W. Yang, [A direct optimization method for calculating density functionals and exchange–correlation potentials from electron densities](https://doi.org/10.1063/1.1535422), *J. Chem. Phys.* **118**, 2498–2509 (2003).

### Molecular benchmarks

- **Singlet excitation benchmarks** · D. Jacquemin, I. Duchemin and X. Blase, [Benchmarking the Bethe–Salpeter Formalism on a Standard Organic Molecular Set](https://doi.org/10.1021/acs.jctc.5b00304), *J. Chem. Theory Comput.* **11**, 3290–3304 (2015).
- **Triplet excitation benchmarks** · D. Jacquemin, I. Duchemin, A. Blondel and X. Blase, [Benchmark of Bethe-Salpeter for Triplet Excited-States](https://doi.org/10.1021/acs.jctc.6b01169), *J. Chem. Theory Comput.* **13**, 767–783 (2017).
- **Choice of GW starting point** · X. Gui, C. Holzer and W. Klopper, [Accuracy Assessment of GW Starting Points for Calculating Molecular Excitation Energies Using the Bethe–Salpeter Formalism](https://doi.org/10.1021/acs.jctc.8b00014), *J. Chem. Theory Comput.* **14**, 2127–2136 (2018).

---

[All methods](../../README.md#methods) · [Input guide](../input.md) · [Basis sets](../basis.md)
