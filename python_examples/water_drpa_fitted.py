# Use a fitted Coulomb matrix in the dRPA plasmon formula.
# Compare with water_drpa_acfd using the same RHF orbitals and frozen core.

import behemoth as bh

result = bh.run(
    nproc=2,
    memory=2048,

    method="HF dRPA",
    basis="def2-SVP",
    todo="Energy",

    charge=0,
    multi=1,
    xyz="""
    O  0.000000  0.000000   0.000000
    H  0.000000  0.000000   0.950000
    H  0.895670  0.000000  -0.316663
    """,

    rpa={
        "integrals": "fitted",
        "frozen_core": "auto",
    },
)
