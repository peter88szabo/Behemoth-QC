# Use def2-SVP by default and override the basis for every oxygen atom.
# The two hydrogens keep def2-SVP.

import behemoth as bh

result = bh.run(
    nproc=2,
    memory=2048,

    method="HF",
    basis="def2-SVP",
    **{"basis[O]": "def2-TZVP"},
    todo="Energy",

    charge=0,
    multi=1,
    xyz="""
    O  0.000000  0.000000   0.000000
    H  0.000000  0.000000   0.950000
    H  0.895670  0.000000  -0.316663
    """,
)
