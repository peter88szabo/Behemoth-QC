# Add partially contracted NEVPT2 to a six-orbital CASSCF reference on N2.
# The nitrogen 1s orbitals remain frozen in the perturbation step.

import behemoth as bh

result = bh.run(
    nproc=4,
    memory=4000,

    method="HF CASSCF[6e,6o] NEVPT2",
    basis="cc-pVDZ",

    charge=0,
    multi=1,
    xyz="""
    N  0.000000  0.000000  0.000000
    N  0.000000  0.000000  1.098000
    """,

    nevpt2={
        "variant": "pc",
        "frozen_core": "auto",
    },

    workdir="runs/n2_casscf_pc_nevpt2",
)
