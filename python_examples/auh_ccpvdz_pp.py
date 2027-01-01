# Use the cc-pVDZ-PP basis and its matching effective core potential on Au.
# Hydrogen keeps the def2-SVP orbital basis.

import behemoth as bh

result = bh.run(
    nproc=4,
    memory=4096,

    method="HF",
    basis="def2-SVP",
    **{"basis[Au]": "cc-pVDZ-PP"},
    todo="Energy",

    charge=0,
    multi=1,
    xyz="""
    Au 0 0 0
    H  0 0 1.55
    """,
)
