# Direct RPA by adiabatic connection

> **Example inputs** &nbsp; **[Frequency integral](../../examples/gw/water_drpa_acfd.inp)** · **[Analytical gradient](../../examples/gw/water_drpa_acfd_gradient.inp)**

**[RI fitting controls](../ri-fitting.md)** · This route requires `ri_aux = true` in `@rpa` when you specify a switch. It uses RI by default.

**[Controls and defaults](#integration-controls-in-gw)**

The adiabatic-connection fluctuation–dissipation (ACFD) formula expresses the correlation energy in terms of the response along an interaction-strength path. In direct RPA the coupling integration gives a trace logarithm. Behemoth-QC integrates the remaining imaginary-frequency dependence using fitted Coulomb integrals.

For the independent-particle response $\chi_0$ and Coulomb interaction $v$, define $X=v^{1/2}\chi_0(iu)v^{1/2}$. The integrand is real on the imaginary axis.

$$
E_c=\frac{1}{2\pi}\int_0^\infty \mathrm{Tr}\,[\ln(I-X)+X]\,du .
$$

## Converge the frequency integral

```text
# Specify the imaginary-frequency quadrature and keep the chemical core frozen.

nproc = 2
memory = 2048

method = HF dRPA-ACFD
basis = def2-svp

charge = 0
multi = 1
xyz = [
  O 0.000000 0.000000 0.000000
  H 0.000000 0.000000 0.950000
  H 0.895670 0.000000 -0.316663
]

@gw
  quadrature_points = 64
  frozen_core = auto
end
```

Use `quadrature_points` in `@gw` to refine the frequency grid and `quadrature_scale` to control its scale. Repeat at higher point counts until the energy difference of interest stops moving. Compare with [dRPA by the plasmon formula](drpa.md) using the same basis, integral fit and occupied space. The two evaluations target the same energy.

## Analytical gradient

```text
# Calculate a direct RPA energy gradient with the fitted Coulomb representation.

nproc = 2
memory = 2048

method = HF dRPA-ACFD
basis = def2-svp
todo = Gradient

charge = 0
multi = 1
xyz = [
  O 0.000000 0.000000 0.000000
  H 0.000000 0.000000 0.950000
  H 0.895670 0.000000 -0.316663
]
```

The geometry driver evaluates the analytical gradient through the equivalent plasmon expression. An analytical Hessian is unavailable. The `nodes` control in [phRPAx-ACFD](phrpax-acfd.md) discretizes the interaction strength for a different approximation. It does not refine this frequency grid.

## Integration controls in `@gw`

| Key | Default | What it controls |
|---|---|---|
| `quadrature_points` | `48` | Positive number of imaginary-frequency nodes. The first example increases it to 64. Compare two successive grids for the energy difference you will report. |
| `quadrature_scale` | `1.0` hartree | Positive energy scale for mapping the frequency axis. A smaller scale concentrates points near zero. |
| `frozen_core` | `auto` | With a valence basis, freeze the chemical core. A number keeps that many pairs frozen. `none` includes all explicit electrons. [Counts and `unfreeze(Ne)`](../frozen-core.md#unfreeze-outer-core-electrons) |
| `frozen_virtual` | `0` | Number of highest virtual orbitals to exclude. Check convergence with the active space before refining the integral. |
| `aux` | Matched to the orbital basis | Override the fitting basis. This direct ACFD route always uses a fit, including when `ri_aux` is omitted. |
| `screening` | `rpa` | The imaginary-frequency expression requires the coupled response. There is no TDA option for this energy. |

If increasing the grid order makes no difference but the plasmon result still disagrees, compare the fitting bases and the frozen orbitals first. The ring-series controls `frequency_points` and `frequency_scale` belong to the separate [order-by-order diagnostic](drpa.md#ring-series-controls-in-rpa).

## References

- **Adiabatic connection** · J. Harris and R. O. Jones, [The surface energy of a bounded electron gas](https://doi.org/10.1088/0305-4608/4/8/013), *J. Phys. F: Met. Phys.* **4**, 1170–1186 (1974).
- **Fluctuation–dissipation formulation** · D. C. Langreth and J. P. Perdew, [The exchange-correlation energy of a metallic surface](https://doi.org/10.1016/0038-1098(75)90618-3), *Solid State Commun.* **17**, 1425–1429 (1975).
- **Molecular correlation by the response function** · F. Furche, [Molecular tests of the random phase approximation to the exchange-correlation energy functional](https://doi.org/10.1103/PhysRevB.64.195120), *Phys. Rev. B* **64**, 195120 (2001).
- **Molecular direct RPA** · F. Furche, [Developing the random phase approximation into a practical post-Kohn–Sham correlation model](https://doi.org/10.1063/1.2977789), *J. Chem. Phys.* **129**, 114105 (2008).
- **Response contractions and energy expressions** · J. G. Ángyán, R.-F. Liu, J. Toulouse and G. Jansen, [Correlation Energy Expressions from the Adiabatic-Connection Fluctuation–Dissipation Theorem Approach](https://doi.org/10.1021/ct200501r), *J. Chem. Theory Comput.* **7**, 3116–3130 (2011).

---

[All methods](../../README.md#methods) · [Input guide](../input.md) · [Basis sets](../basis.md)
