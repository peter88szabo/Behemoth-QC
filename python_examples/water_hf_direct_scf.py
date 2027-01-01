# Build the HF Fock matrix directly for water.
# The direct_scf option belongs inside the SCF controls.

import behemoth as bh

result = bh.run(
    nproc=2,
    memory=1024,

    method="HF",
    basis="def2-SVP",
    todo="Energy",
    verbosity=1,

    charge=0,
    multi=1,
    xyz="""
    O  0.000  0.000  0.000
    H  0.000 -0.757  0.587
    H  0.000  0.757  0.587
    """,

    scf={
        "direct_scf": True,
        "max_iterations": 150,
    },
)
