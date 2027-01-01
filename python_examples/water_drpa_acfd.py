# Evaluate the direct RPA energy by imaginary-frequency ACFD integration.
# Compare with water_drpa_fitted to keep the fitting approximation fixed.

import behemoth as bh

result = bh.run(
    nproc=2,
    memory=2048,

    method="HF dRPA-ACFD",
    basis="def2-svp",

    charge=0,
    multi=1,
    xyz="""
    O  0.000000  0.000000   0.000000
    H  0.000000  0.000000   0.950000
    H  0.895670  0.000000  -0.316663
    """,
)
