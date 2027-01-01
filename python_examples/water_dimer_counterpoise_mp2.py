# Compute the frozen-core MP2 interaction energy of the S66 water dimer.
# Atoms 1-3 and 4-6 are neutral singlet waters. Behemoth adds ghost centres automatically.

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

# Both interaction energies are in hartree. The MP2 row includes the RHF reference.
energies = result["energies_hartree"]
uncorrected = energies["MP2 dE"]
corrected = energies["MP2 dE(CP)"]
bsse = uncorrected - corrected
