# Choosing RI fitting

Use **`ri_aux = true`** to enable the resolution of the identity (RI) and **`ri_aux = false`** to disable it. Put each line in the block for the step you want to change. In Python the values are `True` and `False`. Leaving a block out keeps that method's default.

## Two independent choices

The SCF uses a JK fitting basis to build Coulomb and exchange matrices. Its orbitals can feed conventional or fitted perturbation theory. The second fit approximates the **correlation integrals** with an RI-C basis. Switching off either fit leaves the other choice alone.

| Step | Block | What `true` selects | What `false` selects | Default when omitted |
|---|---|---|---|---|
| HF or DFT reference | `@scf` | RI-JK, or fitted J for a pure functional | Conventional J/K | Conventional HF. Supported molecular DFT uses RI-JK. |
| MP2 and UMP2 | `@mp2` | RI-MP2 or RI-UMP2 | Conventional MP2 or UMP2 | Conventional for `MP2` |
| Double hybrids | `@double_hybrid` | RI for the PT2 term and any supported perturbative excitation correction | Conventional pair integrals | **True** |
| CCSD and CCSD(T), including open shells | `@ccsd` | RI correlation | Unfitted route for the selected method | Follows the method name. Unrestricted coupled cluster uses Cholesky without RI. |
| CC2 | `@cc2` | RI-CC2 | CC2 | Conventional |
| ADC(2), SCS and SOS | `@adc2` | RI with the selected spin scaling | Conventional with that scaling | Conventional |
| EOM-CCSD | `@eom` | RI-EOM-CCSD | EOM-CCSD | Conventional |
| TDHF, TDDFT and TDA | `@tddft` | Fitted response integrals | Exact response integrals | Follows the reference where supported |
| GW, BSE and RPA | `@gw`, `@bse` or `@rpa` | Fitted response | Conventional response | Conventional when available. Give the shared setting once. |
| pCCD | `@pccd` or `@scf` | Fitted RHF and pCCD | Conventional RHF and pCCD | Follows the reference |
| CASCI | `@casci` | RI factors | Four-centre integrals | Conventional |
| CASSCF | `@casscf` | RI factors | Four-centre integrals | Conventional |
| NEVPT2 | `@nevpt2` | RI-C factors | Cholesky factors | Inherits the CASSCF choice, with a matching correlation fit when available |
| Multireference AC | `@ac` | Fitted factors inherited from CASSCF or built for AC | Cholesky factors | Reuses the CASSCF factors or decomposes conventional integrals |
| UNOSLGPT2 | `@unoslgpt` | RI factors | Cholesky factors | Follows the selected model |

Use a plain method name with the switches. Existing method names such as `HF-RIJK RI-MP2` still work. An explicitly fitted method cannot be combined with a contradictory `false`. For a coupled-cluster **energy** on RI-JK orbitals, explicitly choose `ri_aux = false` in `@ccsd` to rebuild conventional restricted integrals or use tight Cholesky factors (threshold `1e-10` Eₕ) in UCCSD and UCCSD(T). An **RI** correlation run instead uses `ri_aux = true` in `@ccsd`. Alternative decompositions such as `CD-CCSD(T)` remain separate method choices. Cholesky decomposition uses a numerical threshold and does not require an RI basis.

**Availability.** A switch does not enable an unavailable method, derivative or spin reference. CC2, ADC(2) and EOM-CCSD require a conventional closed-shell HF reference in these drivers. EOM-CCSD* needs conventional correlation integrals. A UKS double hybrid has conventional J/K and can still use RI-PT2. For TDDFT with fitted SCF, use fitted response. Setting `ri_aux = false` in `@tddft` selects a conventional reference where the reference is automatic. An explicitly conventional reference can still supply orbitals for a fitted TDDFT spectrum. The imaginary-frequency dRPA-ACFD integral, the dRPA ring series, contour deformation and analytic continuation require fitted integrals. These routes reject an explicit `ri_aux = false`. For conventional direct RPA energy use the plasmon formula.

## Double-hybrid example

The standard restricted calculation uses both fits. This input keeps the RI-JK reference and turns off RI for the B2PLYP analytical gradient. It uses the same correlation treatment in the energy and derivative.

```text
# B2PLYP gradient with a fitted SCF and conventional PT2.

nproc = 4
memory = 2048

method = RKS B2PLYP
basis = cc-pVDZ
todo = Gradient

charge = 0
multi = 1
xyz = [
  O   0.000000   0.000000   0.000000
  H   0.000000   0.000000   0.950000
  H   0.895670   0.000000  -0.316663
]

@scf
  ri_aux = true
end

@double_hybrid
  ri_aux = false
end
```

To select the opposite combination, put `false` in `@scf` and `true` in `@double_hybrid`. A named PT2 fitting basis goes in `ri_basis` under `@double_hybrid`. The automatic double-hybrid choice looks for a companion `-rifit` basis for every centre. If a centre has no match, the program reports a warning and uses conventional PT2 throughout. An unavailable explicitly named basis is an error.

```python
import behemoth as bh

result = bh.run(
    nproc=4,
    memory=2048,

    method="RKS B2PLYP",
    basis="cc-pVDZ",
    todo="Gradient",

    charge=0,
    multi=1,
    xyz="""
    O   0.000000   0.000000   0.000000
    H   0.000000   0.000000   0.950000
    H   0.895670   0.000000  -0.316663
    """,

    scf={
        "ri_aux": True,
    },

    double_hybrid={
        "ri_aux": False,
    },
)
```

## Open-shell MP2 example

**[Complete NH₂ input](../examples/pt2/nh2_rijk_ri_ump2_gradient.inp) · [Matching Python example](../python_examples/nh2_rijk_ri_ump2_gradient.py)**

```text
method = UHF MP2
basis = cc-pVDZ
todo = Gradient

@scf
  ri_aux = true
end

@mp2
  ri_aux = true
end
```

This combination selects RI-UMP2 on fitted UHF. For conventional UMP2 on exactly the same reference set `ri_aux = false` inside `@mp2`. Conventional correlation can require a four-centre array even when the reference is fitted. The corresponding closed-shell calculation uses `method = HF MP2`.

## Basis names and direct SCF

- Use `jk_basis` within `@scf` for the SCF fit. For RI-MP2, RI-CCSD and RI-CASCI the optional top-level `auxbasis` selects the correlation fit. Remove an explicit fitting basis when disabling the corresponding approximation.
- For CASSCF, NEVPT2 and AC, `auxiliary_basis` in the relevant block selects a named basis. With RI disabled after fitted CASSCF, the post-CASSCF step can build its own Cholesky factors. The default threshold for this separate build is `1e-6`.
- `direct_scf` controls how conventional integrals are evaluated and stored. To avoid even preliminary fitted iterations, put both lines below inside the same block.

```text
@scf
  direct_scf = true
  ri_aux = false
end
```

Look for the Fock build and the correlation fitting basis separately in the output. On the command line the corresponding switches include `--scf-ri-aux false`, `--mp2-ri-aux true` and `--double-hybrid-ri-aux false`. Use the block form in normal input files.
