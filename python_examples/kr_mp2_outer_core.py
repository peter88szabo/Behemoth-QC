# Release the six Kr 3p electrons into the MP2 correlation space.
# The same ECP replaces ten electrons. The 3s pair stays frozen.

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
        "frozen_core": "unfreeze(6e)",
    },
)
