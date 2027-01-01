# Counterpoise correction for interaction energies

**[Water dimer input](../examples/pt2/water_dimer_counterpoise_mp2.inp)** · **[Python example](../python_examples/water_dimer_counterpoise_mp2.py)** · [Frozen core](frozen-core.md)

Use `todo = Counterpoise` to compute a Boys–Bernardi counterpoise correction for basis set superposition error (BSSE). Two molecules can lower their calculated energies by borrowing each other's basis functions. Comparing the complex and fragments in the same basis removes this imbalance.

## Run the water dimer

From the repository root, choose either command. Both run the same frozen-core MP2 calculation with cc-pVDZ at the S66 water-dimer geometry.

```sh
behemoth examples/pt2/water_dimer_counterpoise_mp2.inp
```

```sh
python python_examples/water_dimer_counterpoise_mp2.py
```

The [complete input](../examples/pt2/water_dimer_counterpoise_mp2.inp) contains the six atoms in the order O, H, H, O, H, H. To adapt a single-point input, change its task and put the fragment list in a separate block after the geometry.

```text
todo = Counterpoise

@counterpoise
  fragments = [1-3] [4-6]
end
```

In Python, pass the bracketed groups as one string. This is the calculation from the [complete script](../python_examples/water_dimer_counterpoise_mp2.py).

```python
import behemoth as bh

result = bh.run(
    nproc=8,
    memory=8000,

    method="HF MP2",
    basis="cc-pVDZ",
    todo="Counterpoise",

    charge=0,
    multi=1,
    xyz="""
    O  -1.69297273640132  -0.05591445488946   0.00000000000000
    H  -2.01297191590607   0.84717508778869   0.00000000000000
    H  -0.73325314586811   0.04235473468858   0.00000000000000
    O   1.23010292590996   0.02706991776776   0.00000000000000
    H   1.60454743613277  -0.43034264267779   0.75646341524602
    H   1.60454743613277  -0.43034264267779  -0.75646341524602
    """,

    counterpoise={
        "fragments": "[1-3] [4-6]",
    },
)
```

The first bracket contains atoms 1, 2 and 3. The second contains 4, 5 and 6. Number atoms from **1** in coordinate order, even in Python. Use one bracket per fragment and assign every atom exactly once. A list such as `[1,3,5] [2,4,6]` works for interleaved fragments. Supply real atoms in the input. Behemoth creates the ghost centres.

| Control | Default | When to set it |
|---|---|---|
| `fragments` | Required | Give at least two disjoint groups. Update the indices if you reorder the geometry. |
| `charges` | All zero for a neutral complex | Give one integer per fragment in bracket order for a charged complex or an ion pair. The sum must equal the top-level `charge`. |
| `multiplicities` | Each defaults to 1 for a singlet complex | Supply one positive multiplicity per fragment for an open-shell complex or open-shell fragments. Choose a method that supports those fragment states. |

For a neutral pair of singly charged, closed-shell ions, use `charges = 1 -1` and `multiplicities = 1 1` inside the block. The water example uses two neutral singlets. The top-level `charge` and `multi` refer to the complex.

## Read the result

Look for **Counterpoise-corrected interaction energies** at the end of the report. The MP2 job reports separate RHF and MP2 rows. The MP2 row already includes the reference energy. These values are in kcal/mol.

| Method | `dE uncorr` | `dE CP` | Signed `BSSE` |
|---|---:|---:|---:|
| RHF | −5.8015 | −3.8203 | −1.9812 |
| MP2 | −7.2797 | −4.0477 | −3.2320 |

For this geometry the **corrected MP2 interaction energy is −4.0477 kcal/mol**. The negative value means attraction. The correction raises the interaction energy by 3.2320 kcal/mol. Behemoth prints the signed BSSE as uncorrected minus corrected, so its sign is negative here.

The Python example retains the unrounded energies in hartree. After `bh.run(...)` you can use the following fields without parsing the printed table.

```python
energies = result["energies_hartree"]
uncorrected = energies["MP2 dE"]
corrected = energies["MP2 dE(CP)"]
bsse = uncorrected - corrected
```

The key `"MP2"` alone gives the total energy of the complex. Use `"MP2 dE(CP)"` for the corrected interaction. Its value for the example is approximately −0.0064504464 Eₕ.

## What Behemoth computes

For two fragments A and B the job evaluates five single points at fixed geometry. A superscript denotes the centres supplying basis functions and a subscript denotes the real atoms.

| Calculation | Real atoms | Basis centres |
|---|---|---|
| $E_{AB}^{AB}$ | Both fragments | Both fragments |
| $E_A^{AB}$ | A | A plus ghosts on B |
| $E_B^{AB}$ | B | B plus ghosts on A |
| $E_A^A$ | A | A only |
| $E_B^B$ | B | B only |

A ghost centre contributes basis functions without nuclear charge or electrons. Each fragment keeps its coordinates in the complex. A relaxed-fragment binding energy would also need the fragment deformation energies.

$$
\begin{aligned}
\Delta E_{\mathrm{uncorr}} &= E_{AB}^{AB} - E_A^A - E_B^B,\\
\Delta E_{\mathrm{CP}} &= E_{AB}^{AB} - E_A^{AB} - E_B^{AB},\\
\mathrm{BSSE} &= \Delta E_{\mathrm{uncorr}} - \Delta E_{\mathrm{CP}}.
\end{aligned}
$$

With $N$ fragments, the same procedure uses $2N+1$ single points. In this example `frozen_core = auto` freezes two oxygen 1s orbitals in the dimer and one in each monomer. Ghosts add no frozen orbitals.

## Scope

Use a molecular orbital basis and a supported energy method such as HF, DFT, MP2, RI-MP2 or CCSD(T). Start with the fixed-geometry calculation above. A rigid scan can repeat the correction at each geometry. The counterpoise task does not optimize the fragments or supply corrected gradients or Hessians.

The explicit ghost calculation is separate from the empirical geometrical counterpoise (gCP) correction. Behemoth rejects ghost jobs with gCP, D3/D4, a 3c composite method or implicit solvation.
