"""Independent RI-JK UHF + MP2 check on the isoprene–OH doublet.

Use PySCF's native UMP2 and DFUMP2 implementations with a common, fitted
reference. Keep its converged orbitals and eigenvalues. The conventional
post-SCF integral transformation must not inherit the JK auxiliary basis.
Each displaced geometry starts from a fresh SCF. The derivative checked
is the x direction of atom 11, oxygen. Energy in hartree and x in bohr.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pyscf
from pyscf import gto, lib, scf
from pyscf.mp import ump2

from reference_pyscf import geometry


def energies(symbols, coordinates):
    mol = gto.M(atom=list(zip(symbols, coordinates)), basis="cc-pvdz",
                unit="Bohr", charge=0, spin=1, symmetry=False, cart=False,
                max_memory=4600, verbose=0)
    mf = scf.UHF(mol).density_fit(auxbasis="def2-universal-jkfit")
    mf.init_guess = "atom"
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-9
    mf.max_cycle = 180
    mf.chkfile = None
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("RI-JK UHF did not converge")
    # undo_df removes the SCF provider. It does not rerun HF. PySCF UMP2
    # would otherwise use def2-universal-jkfit for its conventional AO2MO.
    post = mf.undo_df()
    if (getattr(post, "with_df", None) is not None or not post.converged
            or not np.array_equal(post.mo_energy, mf.mo_energy)
            or not np.array_equal(post.mo_coeff, mf.mo_coeff)):
        raise RuntimeError("Unexpected change to fitted reference")
    ncore = sum(x in ("C", "O") for x in symbols)
    result = dict(uhf=mf.e_tot, frozen=ncore, cycles=int(mf.cycles),
                  spin2=float(mf.spin_square()[0]), nao=mol.nao)
    for name in ("UMP2", "RI-UMP2"):
        pt = ump2.UMP2(post, frozen=ncore)
        if name == "RI-UMP2":
            pt = pt.density_fit(auxbasis="cc-pvdz-ri")
        correction = float(pt.kernel(with_t2=False)[0])
        result[name] = float(mf.e_tot + correction)
        # The total must include exactly the same RI-JK reference.
        if abs(pt.e_tot - result[name]) > 1e-10:
            raise RuntimeError("The reference energy changed during the MP2 solve")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("inputs"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--file", type=Path, default=Path("radical_pyscf.json"))
    args = parser.parse_args()
    if args.file.exists():
        parser.error("Choose a new results path")
    lib.num_threads(args.threads)
    symbols, q = geometry(args.inputs / "isoprene-oh.xyz")
    if len(symbols) != 15 or symbols[10] != "O":
        raise RuntimeError("Unexpected structure or atom ordering")
    step = 0.0004
    report = dict(pyscf=pyscf.__version__, atom=11, axis="x", step_bohr=step, points={})
    for key, offset in (("center", 0), ("plus", step), ("minus", -step),
                        ("half_plus", step/2), ("half_minus", -step/2)):
        coords = q.copy()
        coords[10, 0] += offset
        report["points"][key] = energies(symbols, coords)
        print(key, report["points"][key], flush=True)
        args.file.write_text(json.dumps(report, indent=2)+"\n")
    for method in ("UMP2", "RI-UMP2"):
        e = {k: row[method] for k, row in report["points"].items()}
        g1 = (e["plus"] - e["minus"]) / (2 * step)
        g2 = (e["half_plus"] - e["half_minus"]) / step
        print(method, "oxygen x derivative", (4*g2 - g1)/3)


if __name__ == "__main__":
    main()
