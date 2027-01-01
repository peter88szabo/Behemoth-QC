# Average three singlets with equal weights, then allow mixing in QD-NEVPT2.
# The weights select the orbital average. The roots select the states to correct.

import behemoth as bh

result = bh.run(
    nproc=2,
    memory=3800,

    method="HF CASSCF[4e,3o] NEVPT2",
    basis="cc-pVDZ",

    charge=0,
    multi=1,
    xyz="""
    C  0.000000   0.000000   0.000000
    O  0.000000   0.000000   1.208000
    H  0.000000   0.943000  -0.587000
    H  0.000000  -0.943000  -0.587000
    """,

    casscf={
        "weights": [1.0, 1.0, 1.0],
        "ci_basis": "csf",
    },

    nevpt2={
        "roots": 3,
        "qd": "on",
        "frozen_core": "auto",
    },

    workdir="runs/formaldehyde_sa_casscf_qd_nevpt2",
)
