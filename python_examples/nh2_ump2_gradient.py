# Calculate the UMP2 gradient of the neutral NH2 doublet.
# Inspect the UHF spin expectation value before interpreting the energy.

import behemoth as bh

result = bh.run(
    nproc=2,
    memory=2048,

    method="UHF MP2",
    basis="cc-pvdz",
    todo="Gradient",

    charge=0,
    multi=2,
    xyz="""
    N   0.00   0.00  0.00
    H   0.76  -0.05  0.57
    H  -0.83   0.04  0.60
    """,

    scf={
        "max_iterations": 180,
        "energy_threshold": 1e-11,
        "density_threshold": 1e-10,
        "gradient_threshold": 1e-9,
    },
)
