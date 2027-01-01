# Compute three CC2 singlet roots of trans-glyoxal and differentiate the first.
# The gradient belongs to the total excited-state energy at this geometry.

import behemoth as bh

result = bh.run(
    nproc=8,
    memory=8000,

    method="HF CC2",
    basis="def2-SVP",
    todo="Gradient",

    charge=0,
    multi=1,
    xyz="""
    C   0.751046240879   0.000000000000   0.000000000000
    O   1.439991017699   1.029602424278   0.000000000000
    H   1.195158497385  -1.016561173320   0.000000000000
    C  -0.751046240879   0.000000000000   0.000000000000
    O  -1.439991017699  -1.029602424278   0.000000000000
    H  -1.195158497385   1.016561173320   0.000000000000
    """,

    scf={
        "max_iterations": 150,
        "energy_threshold": 1e-10,
        "density_threshold": 1e-8,
    },

    cc2={
        "roots": 3,
        "root": 1,
        "spin": "singlet",
    },

    workdir="runs/trans_glyoxal_cc2_s1_gradient",
)
