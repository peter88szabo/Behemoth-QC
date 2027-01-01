# Optimize a two-electron, two-orbital singlet active space for stretched H2.
# The H-H separation is 1.6 angstrom. Inspect the active orbital occupations.

import behemoth as bh

result = bh.run(
    nproc=2,
    memory=2048,

    method="HF CASSCF[2e,2o]",
    basis="cc-pVDZ",
    todo="Energy",

    charge=0,
    multi=1,
    xyz="""
    H  0.000000  0.000000  0.000000
    H  0.000000  0.000000  1.600000
    """,

    casscf={
        "ci_basis": "csf",
    },

    workdir="runs/h2_stretched_casscf_2e2o",
)
