# Dynamical correction to BSE

> **Example inputs** &nbsp; **[Water with dynamical shifts](../../examples/gw/water_bse_dynamical.inp)**

**[RI fitting controls](../ri-fitting.md)** · Use `ri_aux = true` or `ri_aux = false` in `@gw`.

**[Controls and defaults](#controls-for-a-dynamical-calculation)**

Ordinary [BSE](bse.md) uses the screened interaction at zero frequency. With `dynamical = true` Behemoth-QC starts from the static roots and estimates a first-order correction from the frequency dependence of the kernel. The calculation provides corrected **vertical** energies.

For a static excitation energy $\Omega_s$ with excitation amplitude $X$, the shift is evaluated in the form

$$
\delta\Omega =
Z\,X^\dagger[K(\Omega_s)-K_\mathrm{stat}]X,
\qquad
Z=\left[1-X^\dagger K'(\Omega_s)X\right]^{-1}.
$$

The result is $\Omega_s+\delta\Omega$. The dimensionless $Z$ is the renormalization for this **excitation**. It is distinct from a one-electron GW pole weight. A large deviation of $Z$ from one calls for caution when interpreting the first-order shift.

## Five singlet excitations of water

```text
# Compare static and dynamical singlet energies with the oxygen 1s frozen.

nproc = 2
memory = 2048

method = HF G0W0 BSE-full
basis = cc-pVDZ

charge = 0
multi = 1
xyz = [
  O 0.00000000 0.00000000 -0.06990256
  H 0.00000000 0.75753241 0.51843495
  H 0.00000000 -0.75753241 0.51843495
]

@gw
  frozen_core = auto
end

@bse
  roots = 5
  spin = singlet
  dynamical = true
end
```

`roots` and `spin` in `@bse` select the static roots. The default `auto` in `@gw` [freezes the oxygen 1s orbital](../frozen-core.md) with cc-pVDZ. Keep the same choice when comparing with a static run.

For this example the first singlet moves from 8.43647 to 8.31843 eV, a shift of −0.11803 eV before rounding. The excitation factor is 1.00916. The GW step also flags low **quasiparticle** weights on orbitals 16–24. Check whether a state of interest uses those orbitals before assigning it. The numbers here are a reproducibility check of the algorithm.

The correction acts on the selected static states. It does not generate an independent set of double-excitation roots. It is incompatible with [cBSE](cbse.md) and with nuclear derivatives. Use a static kernel for an excited-state geometry calculation.

## Controls for a dynamical calculation

| Block | Key | Default | What it controls |
|---|---|---|---|
| `@bse` | `dynamical` | `false` | Set `true` to evaluate the first-order shifts. `dynamic` is an alias. |
| `@bse` | `spin` | `singlet` | Select `singlet`, `triplet` or `both` for a restricted reference. |
| `@bse` | `roots` | `10` | Number of low static states per channel to report and correct. Increase it to resolve nearby states. |
| `@bse` | `chemical_labels` | `false` | Print chemical assignments to help match static and corrected roots. |
| `@gw` | `eta` | `0` hartree | Nonnegative broadening in the denominators of the dynamical kernel and its derivative. Check sensitivity to small changes near a pole. This also enters the GW calculation. |
| `@gw` | `frozen_core` / `frozen_virtual` | `auto` / `0` | Use the valence occupied space for a valence basis and retain all virtuals. Keep the core treatment fixed when comparing kernels. [Counts and `unfreeze(Ne)`](../frozen-core.md#unfreeze-outer-core-electrons) |

The [GW controls](gw.md#screening-and-self-energy-in-gw) set screening, pole selection and convergence. To isolate the dynamical shift, change only `dynamical`, then compare the same spin and orbital character. A larger number of printed states cannot cure a small denominator.

## References

The Loos–Blase paper gives the correction used here. Specify the [GW reference](gw.md#references) and whether the static eigenproblem used TDA.

- **Static electron–hole reference** · M. Rohlfing and S. G. Louie, [Electron-hole excitations and optical spectra from first principles](https://doi.org/10.1103/PhysRevB.62.4927), *Phys. Rev. B* **62**, 4927–4944 (2000).
- **Perturbative dynamical correction and renormalization** · P.-F. Loos and X. Blase, [Dynamical correction to the Bethe–Salpeter equation beyond the plasmon-pole approximation](https://doi.org/10.1063/5.0023168), *J. Chem. Phys.* **153**, 114120 (2020).
- **Frequency-dependent kernels and additional poles** · J. Authier and P.-F. Loos, [Dynamical kernels for optical excitations](https://doi.org/10.1063/5.0028040), *J. Chem. Phys.* **153**, 184105 (2020).

---

[All methods](../../README.md#methods) · [Input guide](../input.md) · [Basis sets](../basis.md)
