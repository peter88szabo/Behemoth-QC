# Print 59 direct-ring terms, from second through sixtieth order.
# The conformal sums and the independent ring-CCD recursion stop at order 40.

import behemoth as bh

result = bh.run(
    nproc=2,
    memory=2048,

    method="HF dRPA-ring-series",
    basis="def2-svp",

    charge=0,
    multi=1,
    xyz="""
    O  0.000000  0.000000   0.000000
    H  0.000000  0.000000   0.950000
    H  0.895670  0.000000  -0.316663
    """,

    rpa={
        "frozen_core": "auto",
        "orders": 60,
        "frequency_points": 200,
        "map_order": 40,
        "recursion_order": 40,
    },
)
