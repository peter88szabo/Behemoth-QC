# Open-shell UCCSD and UCCSD(T)

> **Example inputs** &nbsp; **[UCCSD](../../examples/coupled_cluster/oh_radical_uccsd.inp)** · **[UCCSD(T) with UHF](../../examples/coupled_cluster/oh_radical_uccsd_t.inp)** ([XYZ](../../examples/coupled_cluster/oh_radical.xyz)) · **[UCCSD(T) with ROHF](../../examples/coupled_cluster/oh_rohf_uccsd_t.inp)** · **[RI-UCCSD](../../examples/coupled_cluster/oh_rohf_ri_ccsd.inp)**

**[RI fitting controls](../ri-fitting.md)** · Use `ri_aux = true` or `ri_aux = false` in `@ccsd`. With RI disabled, UCCSD and UCCSD(T) use Cholesky factors.

**[Controls and defaults](#controls-in-ccsd)** · [Choosing the reference](#choosing-the-reference) · [Closed-shell methods](ccsd-t.md) · [External electric field](../electric-field.md)

UCCSD solves the open-shell singles and doubles equations. UCCSD(T) adds a perturbative triples correction. Both provide single-point energies only. Analytical gradients and Hessians are unavailable.

**UCCSD(T) and UCCSD have no conventional four-centre variant. Only Cholesky and RI are available.** With either UHF or ROHF, the default Cholesky threshold is `1e-10`. At this tight threshold, the energy is typically very close to the conventional four-centre limit. The threshold controls the integral decomposition and does not guarantee a specific energy error.

| Method line with UHF or ROHF | Correlation integrals | Default setting |
|---|---|---|
| `UHF CCSD(T)` | Cholesky | Fixed at `1e-10` |
| `UHF CD-CCSD(T)` | Cholesky | `cholesky_threshold = 1e-8` in `@ccsd` |
| `UHF RI-CCSD(T)` | Density fitting | `auxbasis = auto` |

> [!WARNING]
> **Check a UHF reference for spin contamination.** A converged UHF determinant can mix higher spin states into the multiplicity you requested. This can affect both the CCSD energy and the perturbative triples correction. Check the occupied orbitals and compare the determinant's ⟨S²⟩ with the pure-spin value before relying on a small energy difference.

## Choosing the reference

The first word on the method line selects the reference orbitals.

| Reference | What changes | What to check |
|---|---|---|
| `UHF CCSD(T)` | The α and β orbitals can relax independently. | Spin contamination, occupied orbital character and possible competing SCF solutions |
| `ROHF CCSD(T)` | A high-spin ROHF determinant shares the doubly occupied spatial orbitals. Behemoth-QC uses semicanonical orbitals for the open-shell calculation. | Intended singly occupied orbitals and the energy difference from the matched UHF calculation |

For multiplicity `multi` the target spin is $S=(\mathrm{multi}-1)/2$. The pure-spin value of $\langle\hat S^2\rangle$ in units of $\hbar^2$ is $S(S+1)$, or **0.75 for a doublet**, **2 for a triplet** and **3.75 for a quartet**. For a UHF determinant with $N_\alpha\ge N_\beta$ and $M_S=(N_\alpha-N_\beta)/2$, the occupied-orbital diagnostic is

$$
\langle \hat S^2\rangle_\mathrm{UHF}
= M_S(M_S+1)+N_\beta
-\sum_{i\in\mathrm{occ}\,\alpha}\sum_{j\in\mathrm{occ}\,\beta}
|\langle\phi_i^\alpha|\phi_j^\beta\rangle|^2 .
$$

An excess above the target measures higher-spin admixture in the **reference determinant**. The UHF-based UCCSD(T) warning reports the actual reference value, target and signed difference. A warning asks you to check the reference even when the difference is small. To check either determinant separately, use `method = UHF` or `method = ROHF` with `todo = Population` and omit the correlation block. The SCF section prints `Actual <S^2>` and `Optimal <S^2>`. If you have doubts about the reference, repeat the calculation with high-spin ROHF at the same geometry, basis, frozen core and integral settings. Check the reference sensitivity of the energy **difference** of interest across all participating structures.

## Matched OH radical calculations

Both examples describe the same neutral doublet at an O–H distance of 0.970 Å.

```text
# Start from independently optimized alpha and beta orbitals for OH.

nproc = 2
memory = 2048

method = UHF CCSD(T)
basis = cc-pVDZ
todo = Energy

charge = 0
multi = 2
xyz = [
  O 0.000000 0.000000 0.000000
  H 0.000000 0.000000 0.970000
]

@ccsd
  frozen_core = auto
end
```

```text
# Repeat the doublet calculation with a high-spin ROHF reference.

nproc = 2
memory = 2048

method = ROHF CCSD(T)
basis = cc-pVDZ
todo = Energy

charge = 0
multi = 2
xyz = [
  O 0.000000 0.000000 0.000000
  H 0.000000 0.000000 0.970000
]

@ccsd
  frozen_core = auto
end
```

| Reference | Actual ⟨S²⟩ | Excess over 0.75 | Reference energy (Eₕ) | UCCSD(T) total energy (Eₕ) |
|---|---:|---:|---:|---:|
| UHF | 0.754603 | 0.004603 | −75.393838928229 | −75.559272301410 |
| ROHF | 0.750000 | 0.000000 | −75.390002842965 | −75.559239586168 |

Here the UHF-based total is lower by about 33 µEₕ. This comparison measures reference sensitivity. Neither the sign nor the size of that difference determines the spin contamination.

## Controls in `@ccsd`

| Keyword | Default | Values and purpose |
|---|---|---|
| `energy_tolerance` | `1e-8` Eₕ | Positive limit on the absolute change in UCCSD correlation energy. Lower it to resolve smaller energy differences. |
| `amplitude_tolerance` | `1e-6` | Positive limit on the largest absolute component of the denominator-scaled amplitude correction. The solver checks the residual again at the candidate solution. |
| `max_iterations` | `100` | Positive limit on amplitude iterations. Increase it for slow, steady convergence. For oscillations, first check the reference occupations. |
| `frozen_core` | `auto` | Freeze the chemical core for a valence basis. An integer counts occupied orbitals frozen **per spin**. `none` includes all explicit electrons. [Counts and `unfreeze(Ne)`](../frozen-core.md#unfreeze-outer-core-electrons) |
| `cholesky_threshold` | `1e-8` for explicit `CD-` | Smaller positive values retain more factors. Set `1e-10` with `CD-` to match plain UCCSD or UCCSD(T), which uses a fixed `1e-10`. |

For tighter amplitude convergence try `energy_tolerance = 1e-10` and `amplitude_tolerance = 1e-8` together. For RI, set `auxbasis` **outside** the block. The default `auto` selects the matching correlation fitting basis. The closed-shell `ladder` and `triples` loop controls do not apply here.

Keep the basis, frozen core and convergence settings fixed when comparing UHF with ROHF. See [HF convergence controls](hf.md) for the reference and [CCSD and CCSD(T)](ccsd-t.md) for closed shells.

## References

- **Direct-product formulation of coupled-cluster equations** · J. F. Stanton, J. Gauss, J. D. Watts and R. J. Bartlett, [A direct product decomposition approach for symmetry exploitation in many-body methods. I. Energy calculations](https://doi.org/10.1063/1.460620), *J. Chem. Phys.* **94**, 4334–4345 (1991).
- **Open-shell CCSD gradients** · J. Gauss, J. F. Stanton and R. J. Bartlett, [Coupled-cluster open-shell analytic gradients: Implementation of the direct product decomposition approach in energy gradient calculations](https://doi.org/10.1063/1.460915), *J. Chem. Phys.* **95**, 2623–2638 (1991).
- **Perturbative triples** · K. Raghavachari, G. W. Trucks, J. A. Pople and M. Head-Gordon, [A fifth-order perturbation comparison of electron correlation theories](https://doi.org/10.1016/S0009-2614(89)87395-6), *Chem. Phys. Lett.* **157**, 479–483 (1989).
- **Semicanonical open-shell triples** · J. D. Watts, J. Gauss and R. J. Bartlett, [Coupled-cluster methods with noniterative triple excitations for restricted open-shell Hartree–Fock and other general single determinant reference functions. Energies and analytical gradients](https://doi.org/10.1063/1.464480), *J. Chem. Phys.* **98**, 8718–8733 (1993).

---

[All methods](../../README.md#methods) · [Input guide](../input.md) · [Basis sets](../basis.md)
