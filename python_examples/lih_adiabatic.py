# Relax LiH on the ground and first excited singlet surfaces with TDA-PBE0.
# Report absorption, the adiabatic electronic gap and emission without zero-point energies.

import behemoth as bh

result = bh.run(
    nproc=2,
    memory=2048,

    method="RKS PBE0 TDDFT-TDA RIJK",
    basis="def2-SVP",
    todo="Adiabatic",

    charge=0,
    multi=1,
    xyz="""
    Li   0.0000  0.0000  0.0000
    H    0.0000  0.0000  1.6000
    """,

    tddft={
        "spin": "singlet",
        "roots": 3,
        "root": 1,
    },

    grid={
        "radial_points": 50,
        "angular_points": 194,
        "pruning": "none",
    },

    adiabatic={
        "ground": "optimize",
        "excited": "optimize",
        "follow": "overlap",
    },

    workdir="runs/lih_adiabatic",
)
