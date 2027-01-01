# Frozen core versus all-electron correlation

**[Automatic counts](#how-behemoth-qc-chooses-the-core)** · **[Unfreeze outer-core electrons](#unfreeze-outer-core-electrons)** · **[Method blocks](#where-to-put-the-setting)** · **[Krypton example](#worked-ecp-input)**

**For a routine MP2 or coupled-cluster calculation with cc-pVDZ, cc-pVTZ, def2-SVP or def2-TZVP, leave the frozen-core setting at its default.** To study core correlation, choose an orbital basis designed for it before changing the occupied space.

[Water RI-MP2 input](../examples/pt2/water_ri_mp2_freq.inp) · [NH₂ UMP2 gradient](../examples/pt2/nh2_ump2_gradient.inp) · [N₂ NEVPT2 input](../examples/multireference/n2_casscf_nevpt2.inp) · [Basis selection](basis.md)

## What changes in the calculation?

Consider water with an all-electron orbital basis. The HF calculation treats ten electrons in five doubly occupied orbitals. The choice below affects the subsequent correlation calculation.

| Treatment | Occupied orbitals that enter MP2 | Correlated electrons |
|---|---|---:|
| Frozen core | Four valence orbitals. The oxygen 1s orbital stays doubly occupied. | 8 |
| All-electron correlation | All five occupied orbitals, including oxygen 1s. | 10 |

The frozen oxygen orbital still contributes to the reference density, Fock matrix and energy. Freezing it excludes excitations out of that orbital and reduces the cost of the correlation step. An **all-electron SCF** and a **frozen-core MP2 calculation** are therefore a common combination. Ordinary HF and Kohn–Sham DFT have no separate MP2 correlation space to freeze.

An **effective core potential (ECP)** replaces selected electrons in the reference calculation itself. Even if every remaining electron is correlated, the electrons represented by the ECP remain absent.

## Which orbital basis should I choose?

Core orbitals are compact. Describing how two electrons avoid each other close to a nucleus requires extra tight functions with large exponents. A valence basis can represent an occupied 1s orbital well enough for SCF while giving a poor description of excitations from it. Simply correlating more electrons can then increase the cost without improving the property of interest.

| Goal | Orbital basis examples | Recommended treatment |
|---|---|---|
| Routine valence energies, gradients and frequencies | cc-pVDZ, cc-pVTZ, def2-SVP, def2-TZVP | Keep the chemical core frozen. |
| Diffuse valence density, for example in an anion | aug-cc-pVDZ, aug-cc-pVTZ | Keep the chemical core frozen. The extra diffuse functions describe the outer density. |
| Core–core and core–valence correlation | cc-pCVTZ, cc-pCVQZ | Correlate the intended core shells and check convergence with the larger basis. See [Woon and Dunning (1995)](https://doi.org/10.1063/1.470645). |
| Core–valence contributions to energy differences | cc-pwCVTZ, cc-pwCVQZ | These sets emphasize core–valence correlation. See [Peterson and Dunning (2002)](https://doi.org/10.1063/1.1520138). |
| Correlation of explicit outer-core electrons with a pseudopotential | cc-pwCVTZ-PP or cc-pwCVQZ-PP for a supported element | Use the matching pseudopotential. Check which shells it replaces. |

**Check availability before preparing a job.** The table describes basis families. The current distribution includes `cc-pwCV…-PP` orbital sets. It does not bundle the plain light-element `cc-pCVTZ` or `cc-pwCVTZ` orbital sets. A similarly named RI fitting set cannot supply the tight functions missing from the orbital basis.

```sh
behemoth --list basis
behemoth --list aux
```

The first command lists **orbital** bases for `basis`. The second lists **auxiliary** bases for fitting. For RI correlation, check that the auxiliary set is suitable for the chosen orbital basis and occupied space. Changing `jk_basis` in `@scf` only changes the reference fit.

## How Behemoth-QC chooses the core

**`auto` uses a table, the orbital basis and any effective core potential.** It does not infer a valence shell by looking for a gap in the occupied orbital energies. With an ordinary valence basis, start by adding the following counts for each real atom.

| Elements | Shells in the chemical core | Frozen orbital pairs per atom | Frozen electrons per atom |
|---|---|---:|---:|
| H, He | None | 0 | 0 |
| Li–Ne | 1s | 1 | 2 |
| Na–Ar | 1s, 2s, 2p | 5 | 10 |
| K–Kr | 1s, 2s, 2p, 3s, 3p | 9 | 18 |

- **Molecules.** H₂O contributes one pair from O. N₂ and formaldehyde each contribute two pairs, so four electrons stay frozen. Ghost centres contribute zero.
- **ECPs.** Subtract replaced electron pairs on each atom, stopping at zero. These electrons are absent from the reference and cannot be unfrozen.
- **Core–valence basis sets.** For `auto`, an orbital basis file name containing `cc-pCV` or `cc-pwCV`, ignoring case, makes every explicit core pair on that centre available for correlation. This includes the corresponding augmented and pseudopotential sets. Changing only an auxiliary basis has no such effect.
- **Mixed bases.** If some sites with explicit core pairs would freeze them and others would correlate them, `auto` rejects the ambiguous choice. A single count cannot reliably select atoms. Inspect the occupied orbitals before overriding it.
- **Beyond Kr.** There is no tabulated chemical core. If the count is needed, supply a verified absolute number of pairs. A recognized core–valence basis can still select all explicit electrons under `auto`.

## Unfreeze outer-core electrons

To **add ten electrons** to the correlation calculation, use `unfreeze(10e)`. A bare `10` has a different unit and direction. It **keeps ten pairs frozen**. Counts apply once to the whole molecule.

| Value of `frozen_core` | What stays frozen |
|---|---|
| `auto` | The basis-dependent count above. This is the usual setting for a valence calculation. |
| `10` | Exactly the ten lowest occupied orbitals, or 20 electrons. In an unrestricted calculation this means ten occupied orbitals in each spin channel. |
| `unfreeze(10e)` | The tabulated explicit core minus five pairs. Ten more electrons participate than with the entire chemical core frozen. |
| `unfreeze(0e)` | The entire tabulated explicit chemical core, even with a core–valence basis. Useful for the frozen reference in a matched comparison. |
| `none` or `0` | No frozen orbitals. This includes every explicit electron. |

Let $C$ be the sum of tabulated pairs after ECP subtraction. For `unfreeze(Ne)` the number of frozen orbitals is

$$
n_{\mathrm{frozen}}= C - N/2,\qquad N=0,2,4,\ldots,2C.
$$

The explicit release **always starts at the chemical boundary**. In a core–valence basis `auto` already includes every explicit core electron, so subtracting from `auto` would leave no way to keep just the deeper shells frozen. Odd, negative or excessive releases give an error. The optional `e` stands for electrons. Keep it in input files for clarity.

**Check the orbitals at the boundary.** The setting counts the lowest occupied orbitals in the reference ordering. It cannot select a named shell or atom. Check the last frozen and first active orbitals, especially in open shells, mixed bases and clusters. Avoid splitting a near-degenerate shell. Check the count separately for every fragment of a reaction or counterpoise calculation.

### Ten electrons in chloromethane

For CH₃Cl with no ECP, carbon contributes one pair, chlorine five and hydrogen none. The chemical core therefore has 12 electrons. In a suitable core–valence orbital basis, use the following block for MP2.

```text
@mp2
  frozen_core = unfreeze(10e)
end
```

This leaves **one pair frozen** and **24 of the 26 electrons active**. The equivalent absolute count is `frozen_core = 1`. With the usual ordering the frozen pair is Cl 1s. Using `frozen_core = 10` would instead leave only **six** electrons active.

### First-row transition metals

For Fe without an ECP, **3d is already active** with `auto` and a valence basis. A calculation intended to add the 3s and 3p semicore electrons requires a basis that can describe them. With no other core-bearing atoms, the following choices have the indicated effect.

| Choice for Fe | Pairs frozen | Electrons frozen | Expected frozen shells in normal energy order |
|---|---:|---:|---|
| `unfreeze(0e)` or `9` | 9 | 18 | 1s, 2s, 2p, 3s, 3p |
| `unfreeze(8e)` or `5` | 5 | 10 | 1s, 2s, 2p |
| `none` or `0` | 0 | 0 | None |

A ten-electron release here would cut into 2p in the usual ordering. In a complex, the highest core orbitals may instead belong to ligands. Use orbital character to check which electrons actually entered the calculation.

### Worked ECP input

**[Krypton MP2 input](../examples/pt2/kr_mp2_outer_core.inp)**

The supplied `cc-pwCVDZ-PP` file replaces ten of Kr's 18 chemical-core electrons. The reference has 26 explicit electrons, including four explicit chemical-core pairs. `unfreeze(6e)` leaves one pair frozen. In this example `auto`, `none` and `unfreeze(8e)` all leave zero pairs frozen. `unfreeze(10e)` is invalid.

```text
# Correlate the outer 3p electrons of krypton in a core-valence basis.
# The ECP replaces ten electrons. One explicit core pair (3s) stays frozen.

nproc = 2
memory = 2048

method = HF MP2
basis = cc-pwCVDZ-PP

charge = 0
multi = 1
xyz = [
  Kr  0.000000  0.000000  0.000000
]

@mp2
  frozen_core = unfreeze(6e)
end
```

### Check the selected space

The krypton input above gives the following conventional MP2 energies with the same basis and ECP. Only the `frozen_core` value changes. The reference always has 26 explicit electrons.

| Equivalent inputs | Frozen pairs | Correlated electrons | MP2 total energy (Eₕ) |
|---|---:|---:|---:|
| `unfreeze(6e)` or `1` | 1 | 24 | −462.695850267096 |
| `unfreeze(8e)` or `auto` | 0 | 26 | −462.733563171415 |

In this example `auto` includes the remaining core because the orbital basis is a recognized core–valence set. The equality between `unfreeze(8e)` and `auto` is specific to this core count and basis.

## Where to put the setting

Use the block for the calculation you are changing. For example, the following block keeps the usual valence treatment for a ring series with cc-pVDZ.

```text
@rpa
  frozen_core = auto
end
```

| Calculation | Block | Scope |
|---|---|---|
| MP2, UMP2 and RI variants | `@mp2` | Occupied orbitals for the perturbative correction |
| Double hybrids | `@double_hybrid` | Perturbative correlation space |
| CCSD, CCSD(T) and unrestricted variants | `@ccsd` | Occupied cluster space |
| pCCD | `@pccd` | Frozen pairs in the orbital and correlation treatment |
| CC2, ADC(2), EOM-CCSD | `@cc2`, `@adc2`, `@eom` | Occupied orbitals used by the selected method |
| dRPA, phRPAx, ring-series analysis | `@rpa` | Occupied response space |
| GW and BSE | `@gw` | Occupied window in the Green function. Screening inherits it unless `screening_frozen_core` explicitly overrides the number of frozen orbitals. |
| CASSCF | `@casscf` | Orbital rotations. The default here is `none`. |
| NEVPT2 and multireference AC | `@nevpt2` and `@ac` | Post-CASSCF correlation. Set these independently of the rotations. |

In the terminal, `behemoth --help frozen-core` gives the table and examples. Quote a value such as `'unfreeze(6e)'` if passing it directly as a shell argument. In an input file, use it without quotes.

## Isolating a core contribution

To measure the effect on a reaction or excitation energy, keep the geometry of each species, method, orbital basis, fitting treatment and convergence thresholds fixed. Use the same core–valence basis for both runs. In one run freeze the intended shell count explicitly, since `auto` recognizes the core–valence basis. In the other include those shells. Then evaluate

$$
\delta_{\mathrm{core}}(\Delta E)
= \Delta E_{\mathrm{all}}-\Delta E_{\mathrm{frozen}}.
$$

Check the frozen count for each species and repeat with a larger core–valence basis when feasible. Comparing a frozen-core valence-basis result directly with an all-electron core–valence-basis result changes two things at once. The difference then includes the change in basis as well as the contribution from the core.

## References

- **Valence correlation** · T. H. Dunning Jr., [Gaussian basis sets for use in correlated molecular calculations. I. The atoms boron through neon and hydrogen](https://doi.org/10.1063/1.456153), *J. Chem. Phys.* **90**, 1007–1023 (1989).
- **Core–valence correlation** · D. E. Woon and T. H. Dunning Jr., [Gaussian basis sets for use in correlated molecular calculations. V. Core-valence basis sets for boron through neon](https://doi.org/10.1063/1.470645), *J. Chem. Phys.* **103**, 4572–4585 (1995).
- **Weighted core–valence basis sets** · K. A. Peterson and T. H. Dunning Jr., [Accurate correlation consistent basis sets for molecular core–valence correlation effects: The second row atoms Al–Ar, and the first row atoms B–Ne revisited](https://doi.org/10.1063/1.1520138), *J. Chem. Phys.* **117**, 10548–10560 (2002).
