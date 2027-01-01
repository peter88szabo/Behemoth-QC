# Compute the analytical Cartesian Hessian of the first singlet excited state.
# This planar geometry is a single point. Optimize S1 before interpreting frequencies.

import behemoth as bh

result = bh.run(
    nproc=4,
    memory=4000,

    method="RKS PBE0 NoRIJK TDDFT",
    basis="def2-SVP",
    todo="Hessian",

    charge=0,
    multi=1,
    xyz="""
    C  0.000000   0.000000   0.000000
    O  0.000000   0.000000   1.208000
    H  0.000000   0.943000  -0.587000
    H  0.000000  -0.943000  -0.587000
    """,

    tddft={
        "roots": 3,
        "root": 1,
        "spin": "singlet",
        "integrals": "exact",
    },

    workdir="runs/formaldehyde_tddft_s1_hessian",
)
