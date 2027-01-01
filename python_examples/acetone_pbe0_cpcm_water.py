# Place acetone in a water continuum without changing the gas-phase geometry.
# Compare the electronic energy with acetone_pbe0 at the same coordinates.

import behemoth as bh

result = bh.run(
    nproc=8,
    memory=8000,

    method="RKS PBE0",
    basis="def2-SVP",
    todo="Energy",

    charge=0,
    multi=1,
    xyz="""
    C   0.00000000   0.00000000   0.09952603
    C   0.00000000   1.28064827  -0.69726848
    C   0.00000000  -1.28064827  -0.69726848
    O   0.00000000   0.00000000   1.31378294
    H   0.00000000   2.13623851  -0.02743853
    H   0.00000000  -2.13623851  -0.02743853
    H   0.87875797   1.31458431  -1.34408463
    H  -0.87875797   1.31458431  -1.34408463
    H   0.87875797  -1.31458431  -1.34408463
    H  -0.87875797  -1.31458431  -1.34408463
    """,

    scf={
        "max_iterations": 150,
        "energy_threshold": 1e-10,
        "density_threshold": 1e-8,
    },

    cpcm={
        "solvent": "water",
    },
)
