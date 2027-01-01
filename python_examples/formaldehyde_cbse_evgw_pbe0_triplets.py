# Calculate the lowest three triplets with correlation-augmented BSE on evGW.
# Keep the ground reference a singlet and select triplets in the BSE block.

import behemoth as bh

result = bh.run(
    nproc=4,
    memory=4000,

    method="RKS PBE0 NoRIJK evGW cBSE",
    basis="def2-SVP",
    todo="Energy",

    charge=0,
    multi=1,
    xyz="""
    C  0.000000   0.000000   0.000000
    O  0.000000   0.000000   1.208000
    H  0.000000   0.943000  -0.587000
    H  0.000000  -0.943000  -0.587000
    """,

    gw={
        "integrals": "exact",
    },

    bse={
        "roots": 3,
        "spin": "triplet",
    },

    workdir="runs/formaldehyde_cbse_evgw_pbe0_triplets",
)
