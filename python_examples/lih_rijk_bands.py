# Calculate LiH absorption and emission bands with TDA-PBE0.
# Include the linear change in transition dipole with nuclear displacement.

import behemoth as bh

result = bh.run(
    nproc=2,
    memory=2048,

    method="RKS PBE0 TDDFT-TDA RIJK",
    basis="def2-SVP",
    todo="Vibronic",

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

    vibronic={
        "max_quanta": 24,
        "max_states": 2000,
        "herzberg_teller": "on",
    },

    workdir="runs/lih_rijk_bands",
)
