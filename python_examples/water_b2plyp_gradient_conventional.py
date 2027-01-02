# B2PLYP energy and analytical gradient with RI-JK and conventional PT2.

import behemoth as bh

result = bh.run(
    nproc=2,
    memory=2048,

    method="RKS B2PLYP",
    basis="cc-pVDZ",
    todo="Gradient",

    charge=0,
    multi=1,
    xyz="""
    O   0.000   0.000   0.000
    H   0.000  -0.757   0.587
    H   0.000   0.757   0.587
    """,

    double_hybrid={
        "ri_aux": False,
    },
)
