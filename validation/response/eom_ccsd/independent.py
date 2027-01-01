#!/usr/bin/env python3
"""Independent RI-EOM control with PySCF. Run from a fresh calculation directory.

Both codes use conventional spherical RHF, frozen chemical cores and the same
Coulomb fit for correlation. PySCF uses its own orbital and auxiliary tables.
Gradients are compared to energy derivatives along a normalized, mixed
Cartesian displacement in bohr. No derivative implementation is shared.
"""
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pyscf
from pyscf import cc, gto, lib, scf
from pyscf.cc import eom_rccsd

lib.num_threads(1)
BINARY = Path(sys.argv[1]).resolve(strict=True)
HERE = Path(__file__).resolve().parent
WATER = """O 0.000000 0.000000 0.000000
H 0.000000 0.000000 0.950000
H 0.895670 0.000000 -0.316663"""
FORMALDEHYDE = "\n".join((HERE / "geometries" / "formaldehyde.xyz").read_text().splitlines()[2:])


def reference(symbols, pos, frozen, unit, roots=2):
    """Energies in hartree. Use the same exact HF Fock matrix in DF-CCSD."""
    mol = gto.M(atom=list(zip(symbols, pos)), unit=unit, basis="cc-pvdz",
                max_memory=2600, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-10)
    assert mf.converged
    cluster = cc.CCSD(mf, frozen=frozen).density_fit(auxbasis="cc-pvdz-ri")
    cluster.conv_tol = 1e-12
    cluster.conv_tol_normt = 1e-10
    cluster.max_cycle = 100
    cluster.kernel()
    assert cluster.converged
    omega = []
    for solver in (eom_rccsd.EOMEESinglet, eom_rccsd.EOMEETriplet):
        ee = solver(cluster)
        ee.conv_tol = 1e-10
        ee.max_cycle = 100
        ee.max_space = 72
        w, _ = ee.kernel(nroots=roots, koopmans=True)
        assert np.all(ee.converged), (ee.converged, w)
        assert np.all(np.asarray(w) > 0)  # Only for these two gapped controls.
        omega.append(np.sort(np.asarray(w)))
    return mol.atom_coords(), mf.e_tot, cluster.e_tot, np.array(omega)


def native(name, coords, spin):
    """Use a fresh direct-SCF computation for every spin channel."""
    directory = Path(f"{name}_{spin}")
    directory.mkdir()
    (directory / "job.inp").write_text(f"""# Four fitted roots and the gradient of the first.

nproc = 1
memory = 3000

method = HF RI-EOM-CCSD
basis = cc-pvdz
todo = Gradient

charge = 0
multi = 1
xyz = [
{coords}
]

@scf
  direct_scf = plain
end

@eom
  roots = 4
  root = 1
  spin = {spin}
  tolerance = 1e-10
end
""")
    with (directory / "job.log").open("w") as out:
        subprocess.run([str(BINARY), "job.inp"], cwd=directory, stdout=out,
                       stderr=subprocess.STDOUT, timeout=360, check=True)
    s = (directory / "job.log").read_text()
    hf = float(re.search(r"RHF reference energy\s+([-\d.]+)\s+Hartree", s)[1])
    gs = float(re.search(r"CCSD ground-state energy\s+([-\d.]+)\s+Hartree", s)[1])
    rows = s.split("Excitation (Eh)", 1)[1].splitlines()[1:3]
    roots = np.array([float(line.split()[1]) for line in rows])
    grad = np.array([list(map(float, line.split()[2:5]))
                     for line in s.split("Analytical RI-EOM-CCSD nuclear gradient", 1)[1].splitlines()
                     if line.lstrip().startswith("atom ")])
    return hf, gs, roots, grad


def compare(name, coords, frozen):
    atoms = coords.splitlines()
    symbols = [line.split()[0] for line in atoms]
    xyz = np.array([line.split()[1:] for line in atoms], dtype=float)
    # Extra starting vectors avoid missing states in weakly connected symmetry sectors.
    pos, hf, gs, omega = reference(symbols, xyz, frozen, "Angstrom", roots=7)
    direction = np.sin(np.arange(pos.size).reshape(pos.shape) * 1.71 + 0.251)
    direction /= np.linalg.norm(direction)
    def displaced(step):
        _, _, g, w = reference(symbols, pos + direction * step, frozen, "Bohr")
        return g + w[:, 0]
    h = 2e-4
    derivative = (displaced(h) - displaced(-h)) / (2 * h)
    for i, spin in enumerate(("singlet", "triplet")):
        hf2, gs2, omega2, g = native(name, coords, spin)
        assert g.shape == pos.shape
        native_grad = np.sum(direction * g)
        row = dict(molecule=name, spin=spin, reference=pyscf.__version__,
                   SCF_diff_Eh=hf2-hf, ground_diff_Eh=gs2-gs,
                   omega_Eh=omega2.tolist(), omega_ref_Eh=omega[i, :2].tolist(),
                   reference_roots=omega[i].tolist(),
                   delta_omega_Eh=(omega2-omega[i, :2]).tolist(),
                   directional_gradient=native_grad, reference_fd=derivative[i],
                   delta_gradient=native_grad-derivative[i])
        print(json.dumps(row), flush=True)


compare("water", WATER, 1)
compare("formaldehyde", FORMALDEHYDE, 2)
