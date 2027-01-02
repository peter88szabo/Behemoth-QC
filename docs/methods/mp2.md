# MP2 and RI-MP2

> **Example inputs** &nbsp; **[Water frequencies](../../examples/pt2/water_ri_mp2_freq.inp)** · **[Open-shell optimization](../../examples/pt2/nh2_ri_ump2_opt_freq.inp)** · **[Conventional UMP2](../../examples/pt2/nh2_ump2_gradient.inp)**

**[RI fitting switches and examples](../ri-fitting.md)** · Set `ri_aux = true` or `ri_aux = false` in the block for the step you want to change.

Use `method = HF MP2` or `method = UHF MP2` with the following blocks. The first fits the reference and the second fits the MP2 pair integrals. Omit both to use conventional integrals on this method line. Existing names such as `HF-RIJK RI-MP2` still work.

```text
@scf
  ri_aux = true
end

@mp2
  ri_aux = true
end
```

**[Fitted UHF on a radical](../benchmarks/ri-response.md#isoprene-oh)** · **[RI-MP2 scaling on phenylalanine](../benchmarks/ri-response.md#phenylalanine)**

**[Controls and defaults](#correlation-and-accuracy-controls)** · [Automatic core selection](#how-automatic-core-selection-works) · [Frozen core versus all-electron correlation](../frozen-core.md)

Second-order Møller–Plesset perturbation theory adds a correlation energy to a converged HF reference. A small occupied–virtual gap or a poor single determinant can make the perturbation correction unreliable.

| Reference | Four-centre integrals | Density-fitted correlation |
|---|---|---|
| Closed-shell RHF | `HF MP2` | `HF RI-MP2` |
| Open-shell UHF | `UHF MP2` (UMP2) | `UHF RI-MP2` (RI-UMP2) |

All four routes support energies, analytical gradients and Hessians. For an open shell use UHF and [check the reference spin](uccsd-t.md#choosing-the-reference). This MP2 driver has no ROHF route.

## Using an RI-JK reference

For closed shells, select the SCF and MP2 fits independently. The following
choices use the same frozen-core rule. Ordinary molecular inputs support
energies, analytical gradients and analytical Hessians for all four choices.

| Method line | HF Coulomb and exchange | MP2 pair integrals |
|---|---|---|
| `method = HF MP2` | Conventional | Conventional |
| `method = HF RI-MP2` | Conventional | Fitted |
| `method = HF-RIJK MP2` | Fitted | Conventional |
| `method = HF-RIJK RI-MP2` | Fitted | Fitted |

The [acetone energy input](../../examples/pt2/acetone_rijk_ri_mp2.inp)
uses both fits. Set `todo = Gradient` for the analytical nuclear gradient.
In that calculation the derivative includes the response of the fitted
HF orbitals and the derivatives of both fitting metrics. The top-level
`auxbasis` sets the MP2 basis. Use `jk_basis` in `@scf` for the HF basis.

For `HF-RIJK MP2`, conventional perturbation theory still requires a
four-centre integral build after SCF. The gradient releases the temporary
integrals before allocating their packed derivative. Switching to
`HF-RIJK RI-MP2` also removes the four-centre build from the perturbative
step. Set `memory` to the **total** budget in MiB. The program accounts for
the resident integrals and work arrays.

## Open-shell MP2 with an RI-JK reference

**[NH₂ gradient input](../../examples/pt2/nh2_rijk_ri_ump2_gradient.inp)** · **[Python example](../../python_examples/nh2_rijk_ri_ump2_gradient.py)**

For a radical, set the target charge and multiplicity. Choose the UHF
and correlation integrals independently.

| Method line | UHF Coulomb and exchange | MP2 pair integrals |
|---|---|---|
| `method = UHF MP2` | Conventional | Conventional |
| `method = UHF RI-MP2` | Conventional | RI |
| `method = UHF-RIJK MP2` | RI-JK | Conventional |
| `method = UHF-RIJK RI-MP2` | RI-JK | RI |

Both fitted UHF choices support energies, analytical gradients, minimum
optimizations, Hessians and frequencies. The fitted Coulomb term uses
the sum of the two spin densities. Exchange uses each spin density
separately. The derivatives include the response of both spin orbitals
and the selected fitting metrics. Check the UHF spin expectation value
for contamination before interpreting the correlation energy.

Choose the UHF fitting basis with `jk_basis` in `@scf` and the
RI-UMP2 correlation basis with the top-level `auxbasis` keyword.
For conventional UMP2, omit `auxbasis`. The four-centre MP2 integrals
can still dominate memory even when the UHF step uses RI-JK.

For
[double hybrids](double-hybrids.md#using-ri-for-double-hybrids), RI-PT2
is automatic and the correlation fit is controlled in `@double_hybrid`.

**[Phenylalanine timings and gradient checks](../benchmarks/pt2-gradients.md)** · **[One-, four- and eight-core scaling](../benchmarks/scaling.md#behemoth-single-points-and-analytical-gradients)**

## Frequencies of water

```text
# Calculate the frozen-core RI-MP2 Hessian and harmonic frequencies.

nproc = 2
memory = 2048

method = HF RI-MP2
basis = cc-pvdz
todo = Freq

charge = 0
multi = 1
xyz = [
  O   0.00   0.00  0.00
  H   0.76  -0.05  0.57
  H  -0.83   0.04  0.60
]

@mp2
  frozen_core = auto
end

@scf
  max_iterations = 180
  energy_threshold = 1e-11
  density_threshold = 1e-10
  gradient_threshold = 1e-9
end
```

`RI-MP2` fits the two-electron integrals used for the correlation correction. `auxbasis = auto` chooses the correlation fitting basis from the orbital basis. Fitting the **HF** Coulomb and exchange matrices is a separate choice. For derivatives use conventional HF as in these examples.

## Relax an open-shell structure first

```text
# Optimize the amidogen doublet before evaluating its vibrational frequencies.

nproc = 2
memory = 2048

method = UHF RI-MP2
basis = cc-pvdz
auxbasis = cc-pvdz-rifit
todo = Opt Freq

charge = 0
multi = 2
xyz = [
  N   0.00   0.00  0.00
  H   0.76  -0.05  0.57
  H  -0.83   0.04  0.60
]

@mp2
  frozen_core = auto
end

@scf
  max_iterations = 180
  energy_threshold = 1e-11
  density_threshold = 1e-10
  gradient_threshold = 1e-9
end
```

## Correlation and accuracy controls

| Location | Keyword | Default | Values and purpose |
|---|---|---|---|
| `@mp2` | `frozen_core` | `auto` | Freeze the chemical core with a valence basis. An integer counts frozen orbitals per spin. `none` includes all explicit electrons. [Counts and `unfreeze(Ne)`](../frozen-core.md#unfreeze-outer-core-electrons) |
| Top level | `auxbasis` | `auto` for RI | Choose the matching correlation fitting basis or supply its name. For mixed bases, specify element overrides such as `auxbasis[O]`. |
| `@scf` | `jk_basis` | Automatic for RI-JK | Fit the reference Coulomb and exchange matrices. This choice is independent of the RI-MP2 correlation fit. |
| `@scf` | `energy_threshold`, `density_threshold`, `gradient_threshold` | `1e-10` Eₕ, `1e-8`, `1e-9` | Tighten the reference solution for sensitive derivatives. See [SCF convergence](hf.md#scf-convergence) for the complete controls. |

The perturbative energy has no amplitude iterations. To test the correlation fitting error, compare MP2 with RI-MP2 at the same geometry, basis, reference and frozen core.

### How automatic core selection works

The same chemical-core policy is used by the coupled-cluster methods. With a valence basis, water freezes the oxygen 1s orbital. Recognized `cc-pCV` and `cc-pwCV` core–valence basis families include that core in correlation. Electrons already removed by an ECP are excluded from the count. An ambiguous mixture of core–valence and valence bases needs an explicit choice. Use a basis with core–valence flexibility for all-electron comparisons.

**[Krypton MP2 input](../../examples/pt2/kr_mp2_outer_core.inp)** · `frozen_core = unfreeze(6e)` releases three pairs from the chemical core after subtracting the ECP electrons and leaves one explicit pair frozen. In this example `frozen_core = 1` gives the same occupied space. See [the electron count and the choice of basis](../frozen-core.md#worked-ecp-input).

## References

- **Original perturbation expansion** · C. Møller and M. S. Plesset, [Note on an Approximation Treatment for Many-Electron Systems](https://doi.org/10.1103/PhysRev.46.618), *Phys. Rev.* **46**, 618–622 (1934).
- **Resolution of the identity in MP2** · D. E. Bernholdt and R. J. Harrison, [Large-scale correlated electronic structure calculations: the RI-MP2 method on parallel computers](https://doi.org/10.1016/0009-2614(96)00054-1), *Chem. Phys. Lett.* **250**, 477–484 (1996).
- **Orbital-invariant MP2 gradients** · P. Pulay and S. Sæbø, [Orbital-invariant formulation and second-order gradient evaluation in Møller-Plesset perturbation theory](https://doi.org/10.1007/BF00526697), *Theor. Chim. Acta* **69**, 357–368 (1986).
- **Frozen-orbital UMP2 gradients** · C. M. Aikens et al., [A derivation of the frozen-orbital unrestricted open-shell and restricted closed-shell second-order perturbation theory analytic gradient expressions](https://doi.org/10.1007/s00214-003-0453-3), *Theor. Chem. Acc.* **110**, 233–253 (2003).
- **Unrestricted MP2 gradients** · C. M. Aikens and M. S. Gordon, [Parallel Unrestricted MP2 Analytic Gradients Using the Distributed Data Interface](https://doi.org/10.1021/jp031142t), *J. Phys. Chem. A* **108**, 3103–3110 (2004).
- **RI-MP2 first derivatives** · F. Weigend and M. Häser, [RI-MP2: first derivatives and global consistency](https://doi.org/10.1007/S002140050269), *Theor. Chem. Acc.* **97**, 331–340 (1997).
- **Efficient RI-MP2 gradient evaluation** · R. A. DiStasio Jr., R. P. Steele, Y. M. Rhee, Y. Shao and M. Head‐Gordon, [An improved algorithm for analytical gradient evaluation in resolution‐of‐the‐identity second‐order Møller‐Plesset perturbation theory: Application to alanine tetrapeptide conformational analysis](https://doi.org/10.1002/jcc.20604), *J. Comput. Chem.* **28**, 839–856 (2007).
- **RI-MP2 energy and gradient contractions** · C. Hättig, A. Hellweg and A. Köhn, [Distributed memory parallel implementation of energies and gradients for second-order Møller–Plesset perturbation theory with the resolution-of-the-identity approximation](https://doi.org/10.1039/B515355G), *Phys. Chem. Chem. Phys.* **8**, 1159–1169 (2006).
- **Density-fitted gradient intermediates** · U. Bozkaya, [Derivation of general analytic gradient expressions for density-fitted post-Hartree-Fock methods: An efficient implementation for the density-fitted second-order Møller–Plesset perturbation theory](https://doi.org/10.1063/1.4896235), *J. Chem. Phys.* **141**, 124108 (2014).
- **Correction to the density-fitted gradient equations** · U. Bozkaya, [*J. Chem. Phys.* **141**, 219901 (2014)](https://doi.org/10.1063/1.4903269).
- **Stable evaluation of second derivatives** · T. Helgaker, P. Jørgensen and N. C. Handy, [A numerically stable procedure for calculating Møller-Plesset energy derivatives, derived using the theory of Lagrangians](https://doi.org/10.1007/BF00532006), *Theor. Chim. Acta* **76**, 227–245 (1989).
- **Second derivatives with unrestricted references** · J. F. Stanton, J. Gauss and R. J. Bartlett, [Analytic evaluation of second derivatives using second-order many-body perturbation theory and unrestricted Hartree–Fock reference functions](https://doi.org/10.1016/0009-2614(92)86135-5), *Chem. Phys. Lett.* **195**, 194–199 (1992).

---

[All methods](../../README.md#methods) · [Input guide](../input.md) · [Basis sets](../basis.md)
