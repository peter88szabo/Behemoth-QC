# Calculate three vertical EOM-CCSD singlet excitations of formaldehyde.
# Read the excitation table for the energy differences from the CCSD ground state.

import behemoth as bh

result = bh.run(
    nproc=4,
    memory=4000,

    method="HF EOM-CCSD",
    basis="def2-SVP",
    todo="Energy",

    charge=0,
    multi=1,
    xyz="""
    C  0.000000   0.000000   0.000000
    O  0.000000   0.000000   1.208000
    H  0.000000   0.943000  -0.587000
    H  0.000000  -0.943000  -0.587000
    """,

    eom={
        "roots": 3,
        "spin": "singlet",
    },

    workdir="runs/formaldehyde_eom_ccsd",
)
