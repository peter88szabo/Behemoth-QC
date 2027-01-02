# B2PLYP energy and analytical gradient with the default RI-JK and RI-PT2 fits.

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
)
