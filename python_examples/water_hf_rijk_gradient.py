# Fit both Coulomb and exchange in the RHF reference and compute its gradient.
# HF-RIJK selects the fitting basis automatically.

import behemoth as bh

result = bh.run(
    nproc=4,
    memory=4096,

    method="HF-RIJK",
    basis="def2-svp",
    todo="Gradient",
    verbosity=1,

    charge=0,
    multi=1,
    xyz="""
    O  0.000000  0.000000   0.000000
    H  0.000000  0.000000   0.950000
    H  0.895670  0.000000  -0.316663
    """,

    scf={
        "mixer": "diis",
        "max_iterations": 150,
        "energy_threshold": 1e-10,
        "density_threshold": 1e-8,
    },
)
