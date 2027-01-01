# Single-point energies in an external electric field

**[Water example](../examples/workflows/water_hf_electric_field.inp)** · [Supported methods](#supported-methods) · [Check the result](#check-the-result) · [Dipoles and polarizabilities](#estimate-a-dipole-and-a-polarizability)

To apply a **uniform static electric field**, add one line **outside all input blocks**, after the coordinates. Use `todo = Energy` and keep the nuclei fixed. The program solves for the electronic state in the applied field.

```ini
electric_field = 0.0, 0.0, 0.001
```

The three numbers are $F_x,F_y,F_z$ in **atomic units**, along the Cartesian axes of the supplied coordinates. Omitting the line gives zero field. One atomic unit of field is $E_\mathrm{h}/(e a_0)$, approximately $51.4221$ V/Å. A field of $0.001$ a.u. is therefore about $0.05142$ V/Å. Coordinate units never change the units of the field.

| Desired field | Input line |
|---|---|
| Zero field for comparison | `electric_field = 0.0, 0.0, 0.0` |
| Positive $z$ | `electric_field = 0.0, 0.0, 0.001` |
| Negative $z$ | `electric_field = 0.0, 0.0, -0.001` |
| Positive $x$ | `electric_field = 0.001, 0.0, 0.0` |

For a field of magnitude $F$ along a bond from atom A to atom B, multiply the **unit** vector $(\mathbf R_B-\mathbf R_A)/|\mathbf R_B-\mathbf R_A|$ by $F$. Enter its three components. Reversing all three signs reverses the field.

## Complete water input

The two hydrogens lie on the positive $z$ side of the oxygen. The permanent dipole of this geometry points along $+z$.

```text
# Water in a uniform static electric field along +z (atomic units).
# Keep the geometry fixed. Reverse the sign of Fz for the opposite field.

nproc = 2
memory = 2048

method = HF
basis = cc-pVDZ
todo = Energy

charge = 0
multi = 1
xyz = [
  O   0.0000   0.0000   0.0000
  H   0.0000   0.7572   0.5865
  H   0.0000  -0.7572   0.5865
]

electric_field = 0.0, 0.0, 0.001

@scf
  energy_threshold = 1e-12
  density_threshold = 1e-10
  gradient_threshold = 1e-10
end
```

Run the file from the repository root with `behemoth examples/workflows/water_hf_electric_field.inp`. Use `behemoth --check examples/workflows/water_hf_electric_field.inp` to validate the input. This option uses the method-specific text report. Omit `--json`. To reproduce the DFT column below, replace only the method line with `method = RKS PBE0`. Keep the same coordinates, including their orientation, basis, grid and convergence settings across field strengths. Run one input file per field vector.

## Supported methods

| Method line | Calculation |
|---|---|
| `method = HF` | Restricted closed-shell Hartree–Fock |
| `method = UHF` | Unrestricted Hartree–Fock |
| `method = RKS PBE0` | Restricted Kohn–Sham, illustrated with PBE0 |
| `method = HF CCSD` or `method = HF CCSD(T)` | Closed-shell coupled cluster on the field-dependent RHF reference |
| `method = UHF CCSD` or `method = UHF CCSD(T)` | UCCSD or UCCSD(T) on the field-dependent UHF reference |

For an open shell, supply the correct `charge` and `multi`. A neutral OH radical, for example, has `charge = 0` and `multi = 2`. For coupled cluster keep the [frozen-core policy](frozen-core.md) fixed and compare the **total energy of the requested method**.

The nonzero-field input supports Gaussian **single-point energies**. Use only `todo = Energy`. Nuclear gradients, optimization, Hessians, frequencies and excitation spectra are outside this option. ROHF, UKS and MP2 also fall outside the supported list.

Two other controls serve different purposes. The scalar xTB `--field` sets the step used to differentiate a property. The Raman `field_au` in `@vibronic` sets the finite-difference step for the polarizability. Neither applies a chosen static vector to the energy calculation above.

## Check the result

These are total energies in Eₕ for **water/cc-pVDZ** at the fixed geometry above. The HF calculation used conventional integrals. PBE0 used the default RI-JK reference with `cc-pvdz-ri-jk_mrcc` and the default integration grid. Each row is a separate SCF calculation. Read `SCF total energy` for HF and `Total energy (all terms)` for PBE0.

| $F_z$ (a.u.) | HF (Eₕ) | PBE0 (Eₕ) |
|---:|---:|---:|
| −0.0010 | −76.0259651763 | −76.3380900707 |
| −0.0005 | −76.0263679794 | −76.3384688532 |
| 0.0000 | −76.0267720567 | −76.3388489753 |
| 0.0005 | −76.0271774070 | −76.3392304354 |
| 0.0010 | −76.0275840289 | −76.3396132320 |

Why does the energy fall for a weak positive field? The interaction is $-\mathbf F\cdot\hat{\boldsymbol\mu}$. In atomic units the field adds

$$
\hat H(\mathbf F)-\hat H(0)=
\sum_i \mathbf F\cdot\mathbf r_i
- \mathbf F\cdot\sum_A Z_A^\mathrm{eff}\mathbf R_A .
$$

The first term changes the electronic Hamiltonian. The second includes the nuclei with their effective charges when an ECP is present. Both terms belong in the total energy. At weak fields, the change is approximately $-\mu_z(0)F_z$. Here $\mu_z(0)>0$, so a small positive $F_z$ lowers the energy.

Translating a neutral molecule leaves its total energy unchanged in a uniform field. For a system with net charge $Q$ in elementary charge units, translating the geometry by $\mathbf a$ at a fixed origin changes the energy by $-Q\,\mathbf F\cdot\mathbf a$. Keep the same origin when comparing ions.

## Estimate a dipole and a polarizability

Use three **total** energies at $F_z=-h,0,+h$. At fixed geometry the zero-field dipole and one diagonal element of the static electronic polarizability are

$$
\mu_z(0)\simeq\frac{E(-h)-E(+h)}{2h},
\qquad
\alpha_{zz}(0)\simeq\frac{2E(0)-E(+h)-E(-h)}{h^2}.
$$

With $h=0.001$ a.u., the printed HF energies give $\mu_z=0.8094263$ a.u. and $\alpha_{zz}=5.0918$ a.u. As an independent check, differentiate the SCF dipole component $\mu_z$ using $[\mu_z(+h)-\mu_z(-h)]/(2h)$. Compare the **signed component** with the corresponding direction. The dipole magnitude loses the sign, and the printed TS polarizability is a different model.

The following comparison uses the printed energies and dipoles. Dipoles are in $e a_0$ and polarizabilities in $a_0^3$.

| Method | Printed $\mu_z(0)$ | $\mu_z$ from energies, $h=0.001$ | $\mu_z$ from energies, $h=0.0005$ | $\alpha_{zz}$ from energies, $h=0.001$ | $\alpha_{zz}$ from dipoles, $h=0.001$ |
|---|---:|---:|---:|---:|---:|
| HF | 0.80942805 | 0.80942630 | 0.80942760 | 5.0918 | 5.091755 |
| PBE0 | 0.76158282 | 0.76158065 | 0.76158220 | 5.3521 | 5.352185 |

Halving $h$ checks the finite-field approximation. The energy curvature is especially sensitive to cancellation because it divides a small difference by $h^2$. Tighten the SCF thresholds, check the DFT grid and retain enough energy digits before reducing the step further. Verify that every point converged to the same electronic state.

Terminal help is available with `behemoth --help electric-field`.
