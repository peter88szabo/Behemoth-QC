# Fit the UHF and RI-UMP2 interactions with separate auxiliary bases.
# The ground state of NH2 is a doublet. Check the UHF spin expectation value.

import behemoth as bh

result = bh.run(
    nproc=4,
    memory=4096,

    method="UHF MP2",
    basis="cc-pVDZ",
    auxbasis="cc-pvdz-rifit",
    todo="Gradient",

    charge=0,
    multi=2,
    xyz="""
    N   0.00   0.00  0.00
    H   0.76  -0.05  0.57
    H  -0.83   0.04  0.60
    """,

    scf={
        "ri_aux": True,
        "jk_basis": "def2-universal-jkfit",
        "max_iterations": 180,
        "energy_threshold": 1e-11,
        "density_threshold": 1e-10,
        "gradient_threshold": 1e-9,
    },

    mp2={
        "ri_aux": True,
    },
)
