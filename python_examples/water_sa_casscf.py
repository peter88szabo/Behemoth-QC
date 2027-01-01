# Optimize common orbitals for two singlets of water in a small demonstration basis.
# The spin penalty raises the competing triplet in the determinant calculation.

import behemoth as bh

result = bh.run(
    nproc=8,
    memory=4000,

    method="HF CASSCF[4e,4o]",
    basis="sto-3g",

    charge=0,
    multi=1,
    xyz="""
    O  0.000000   0.000000  0.000000
    H  0.000000   0.757000  0.587000
    H  0.000000  -0.757000  0.587000
    """,

    casscf={
        "weights": [0.5, 0.5],
        "ci_basis": "determinants",
        "spin_shift": 0.2,
    },

    workdir="runs/water_sa_casscf",
)
