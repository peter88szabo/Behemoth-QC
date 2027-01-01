# Keep the chemical core frozen on Kr even in a core-valence basis.
# The ECP replaces ten electrons. The explicit 3s and 3p shells stay frozen.

import behemoth as bh

result = bh.run(
    nproc=2,
    memory=2048,

    method="HF MP2",
    basis="cc-pwCVDZ-PP",

    charge=0,
    multi=1,
    xyz="""
    Kr  0.000000  0.000000  0.000000
    """,

    mp2={
        "frozen_core": "unfreeze(0e)",
    },
)
