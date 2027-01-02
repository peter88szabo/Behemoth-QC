"""Independent RI B2PLYP/B2GP-PLYP comparison using Psi4 energies.

One clean C1 reference at each geometry. No library from Behemoth is
imported. Use atomic units and retain atom ordering for the gradients.
"""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import psi4

BOHR_PER_ANGSTROM = 1.8897259886


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("--inputs", type=Path, default=Path("inputs"))
    parser.add_argument("--out", type=Path, default=Path("psi4"))
    parser.add_argument("--radial", type=int, default=99)
    parser.add_argument("--angular", type=int, default=590)
    parser.add_argument("--steps", type=float, nargs="*", default=[0.0002, 0.0001])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    file = args.out / (args.case + ".json")
    molecule, spec = args.case.split("-", 1)
    method, fit = spec.rsplit("-", 1)
    if fit not in ("rijk", "norijk") or method not in ("b2plyp", "b2gp-plyp"):
        raise ValueError(spec)
    method = method.replace("-", "")
    path = args.inputs / (molecule + ".xyz")
    lines = path.read_text().splitlines()
    atoms = [row.split() for row in lines[2:] if row.strip()]
    if len(atoms) != int(lines[0]):
        raise ValueError(f"Bad atom count in {path}")
    symbols = [a[0] for a in atoms]
    coords = np.array([a[1:4] for a in atoms], dtype=float) * BOHR_PER_ANGSTROM
    frozen = sum(x in ("C", "O", "N") for x in symbols)
    opts = dict(reference="rks", basis="cc-pvdz", scf_type="df" if fit == "rijk" else "pk",
                e_convergence=1.e-12, d_convergence=1.e-10, maxiter=160,
                puream=True, freeze_core=True, mp2_type="df", df_basis_mp2="cc-pvdz-ri",
                dft_radial_points=args.radial, dft_spherical_points=args.angular,
                dft_radial_scheme="treutler", dft_pruning_scheme="flat",
                dft_nuclear_scheme="becke")
    if fit == "rijk":
        opts["df_basis_scf"] = "def2-universal-jkfit"
    info = dict(case=args.case, version=psi4.__version__, options=opts,
                symbols=symbols, coordinates_bohr=coords.tolist(), results={})
    if file.exists():
        existing = json.loads(file.read_text())
        if any(existing[k] != v for k, v in info.items() if k != "results"):
            raise RuntimeError(f"Choose a new directory for changed settings at {file}")
        info = existing

    def save():
        tmp = file.with_suffix(".tmp")
        tmp.write_text(json.dumps(info, indent=2) + "\n")
        tmp.replace(file)

    def evaluate(label, geom):
        if label not in info["results"]:
            psi4.core.clean()
            psi4.core.clean_variables()
            xyz = "\n".join(f"{e} {r[0]:.16f} {r[1]:.16f} {r[2]:.16f}"
                            for e, r in zip(symbols, geom))
            mol = psi4.geometry(f"0 1\n{xyz}\nunits bohr\nsymmetry c1\nno_reorient\nno_com\n")
            e, w = psi4.energy(method, molecule=mol, return_wfn=True)
            emp2 = float(psi4.variable("DOUBLE-HYBRID CORRECTION ENERGY"))
            nf = int(w.frzcpi()[0])
            if nf != frozen:
                raise RuntimeError(f"Frozen core mismatch ({nf}, expected {frozen})")
            result = dict(energy=float(e), reference=float(e)-emp2,
                          pt2=emp2, frozen=nf, nao=int(w.basisset().nbf()))
            info["results"][label] = result
            save()
        return info["results"][label]["energy"]

    psi4.set_num_threads(1)
    psi4.set_memory(1450*1024**2)
    psi4.core.set_output_file(str(file.with_suffix(".log")), False)
    psi4.set_options(opts)
    with tempfile.TemporaryDirectory(dir=args.out) as scratch:
        psi4.core.IOManager.shared_object().set_default_path(str(Path(scratch).resolve()))
        print(args.case, "centre", evaluate("centre", coords), flush=True)
        grads = info.setdefault("gradients", {})
        for h in args.steps:
            g = np.zeros_like(coords)
            for i in range(len(symbols)):
                for a in range(3):
                    d = np.zeros_like(coords)
                    d[i, a] = h
                    key = f"{i}-{a}-{h}"
                    g[i, a] = (evaluate(key + "+", coords + d)
                               - evaluate(key + "-", coords - d)) / (2 * h)
            grads[str(h)] = g.tolist()
            save()
            print(args.case, h, "max |gradient|", abs(g).max(), flush=True)
        if len(args.steps) == 2:
            large, small = sorted(args.steps, reverse=True)
            a, b = [np.array(grads[str(h)]) for h in (large, small)]
            ratio = (large / small)**2
            info["extrapolated"] = ((ratio * b - a) / (ratio - 1)).tolist()
            save()
        psi4.core.clean()


if __name__ == "__main__":
    main()
