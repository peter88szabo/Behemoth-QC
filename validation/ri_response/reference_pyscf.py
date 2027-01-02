"""Independent frozen-core energy and Cartesian derivatives from PySCF.

Run one case per process, with a single BLAS and PySCF worker. No Behemoth
executable, orbitals, fitting data or other numerical results are required.
The references are BLYP/HF or PBE/HF mixtures and spin-resolved UHF.
The second-order energy is evaluated from PySCF AO integrals.
Energy units are hartree, Cartesian displacements are in bohr.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pyscf
from pyscf import df, dft, gto, lib, scf
from scipy.linalg import solve_triangular

BOHR_PER_ANGSTROM = 1.8897259886
# Fractions of HF exchange and semilocal correlation, OS PT2 weight.
# The same-spin weight equals OS except for SOS0, where it is zero.
RECIPES = {"b2plyp": (0.53, 0.73, 0.27), "b2gp-plyp": (0.65, 0.64, 0.36),
           "pbe0-2": (0.5**(1/3), 0.5, 0.5), "sos0-pbe0-2": (0.5**(1/3), 0.5, 2/3)}


def geometry(filename):
    """Use exactly the XYZ reader's conversion and preserve orientation."""
    lines = Path(filename).read_text().splitlines()
    atoms = [row.split() for row in lines[2:] if row.strip()]
    if len(atoms) != int(lines[0]):
        raise ValueError(f"Bad atom count in {filename}")
    return ([a[0] for a in atoms],
            np.array([a[1:4] for a in atoms], dtype=float) * BOHR_PER_ANGSTROM)


def reference(symbols, coords, name, fitted, radial, angular):
    """Solve SCF from a fresh atomic guess, with no symmetry or damping."""
    radical = sum(gto.charge(s) for s in symbols) % 2 == 1
    mol = gto.M(atom=list(zip(symbols, coords)), unit="Bohr",
                basis="cc-pvdz", cart=False, symmetry=False, verbose=0,
                max_memory=2600, spin=int(radical))
    if name in ("u", "riu"):
        mf = scf.UHF(mol)
    else:
        mf = dft.UKS(mol) if radical else dft.RKS(mol)
        ahf, ac, _ = RECIPES[name]
        if name.endswith("pbe0-2"):
            mf.xc = f"{ahf:.16f}*HF + {1-ahf:.16f}*GGA_X_PBE, {ac}*GGA_C_PBE"
        else:
            mf.xc = f"{ahf}*HF + {1-ahf:.8f}*GGA_X_B88, {ac}*GGA_C_LYP"
        mf.grids.atom_grid = (radial, angular)
        mf.grids.radi_method = dft.radi.treutler
        mf.grids.radii_adjust = dft.radi.becke_atomic_radii_adjust
        mf.grids.atomic_radii = dft.radi.BRAGG_RADII
        mf.grids.becke_scheme = dft.gen_grid.original_becke
        mf.grids.prune = None
        mf.small_rho_cutoff = 0.0
    if fitted:
        mf = mf.density_fit(auxbasis="def2-universal-jkfit")
    mf.init_guess = "atom"
    mf.conv_tol = 1e-13
    mf.conv_tol_grad = 1e-9
    mf.max_cycle = 160
    mf.chkfile = None
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"SCF did not converge for {name} at {coords}")
    return mf


def factors(mol):
    """Use untruncated Cholesky of the standalone RI correlation metric.

    The JK fit, where present, belongs only to SCF. The pair fit is made
    independently from (uv|P) and (P|Q) in the cc-pVDZ-RI auxiliary basis.
    """
    aux = df.addons.make_auxmol(mol, "cc-pvdz-ri")
    raw = df.incore.aux_e2(mol, aux, intor="int3c2e", aosym="s1")
    chol = np.linalg.cholesky(aux.intor("int2c2e", hermi=1))
    return raw, chol


def correlation(mf, name, frozen):
    """Explicit occupied-pair sums, counting alpha-beta once.

    For same spin take half the sum of g(ia,jb) [g(ia,jb)-g(ib,ja)]
    per positive denominator with an overall minus sign. At closed shell
    the two equal-spin contributions coincide. No singles are included.
    """
    mol = mf.mol
    if name == "u":
        # The UHF solution still uses fitted J/K for the conventional case.
        ao = mol.intor("int2e", aosym="s1")
    else:
        raw, chol = factors(mol)
    spins = []
    for k, nocc in enumerate(mol.nelec):
        eps, c = mf.mo_energy, mf.mo_coeff
        if mol.spin:
            eps, c = eps[k], c[k]
        co = c[:, frozen:nocc]
        cv = c[:, nocc:]
        delta = eps[nocc:][None, :] - eps[frozen:nocc, None]
        if delta.min() <= 0:
            raise RuntimeError("The reference has a nonpositive orbital gap")
        if name == "u":
            v = np.einsum("ui,va->iauv", co, cv)
        else:
            t = np.einsum("uvP,ui,va->Pia", raw, co, cv, optimize=True)
            z = solve_triangular(chol, t.reshape(len(chol), -1), lower=True)
            v = z.T.reshape(*delta.shape, len(chol))
        spins.append((v, delta))

    os, ss = 0.0, 0.0
    for s, (x, dx) in enumerate(spins):
        for t in range(s, 2):
            y, dy = spins[t]
            for i, row in enumerate(x):
                for j, col in enumerate(y):
                    if name == "u":
                        g = np.einsum("auv,uvwx,bwx->ab", row, ao, col, optimize=True)
                    else:
                        g = row @ col.T
                    h = -g / (dx[i, :, None] + dy[j, None, :])
                    if s == t:
                        ss += float(0.5 * (h * (g - g.T)).sum())
                    else:
                        os += float((h * g).sum())
    return os, ss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("--inputs", type=Path, default=Path("inputs"))
    parser.add_argument("--out", type=Path, default=Path("pyscf"))
    parser.add_argument("--radial", type=int, default=99)
    parser.add_argument("--angular", type=int, default=590)
    parser.add_argument("--steps", type=float, nargs="*", default=[0.0002, 0.0001])
    args = parser.parse_args()
    lib.num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    file = args.out / (args.case + ".json")
    molecule, spec = args.case.split("-", 1)
    if spec in ("u", "riu"):
        method, fitted = spec, True
    else:
        method, fit = spec.rsplit("-", 1)
        if fit not in ("rijk", "norijk"):
            raise ValueError(fit)
        fitted = fit == "rijk"
    symbols, coords = geometry(args.inputs / (molecule + ".xyz"))
    frozen = sum(x in ("C", "O", "N") for x in symbols)
    scale = RECIPES[method][2] if method in RECIPES else 1.0
    info = dict(case=args.case, version=pyscf.__version__, frozen=frozen,
                rijk=fitted, pt2_scale=scale, symbols=symbols,
                coordinates_bohr=coords.tolist(), results={})
    if method == "sos0-pbe0-2":
        info["same_spin_weight"] = 0.0
    if method in RECIPES:
        info.update(radial=args.radial, angular=args.angular)
    if file.exists():
        existing = json.loads(file.read_text())
        if any(existing[k] != v for k, v in info.items() if k != "results"):
            raise RuntimeError(f"Settings changed. Choose a new output directory for {file}")
        info = existing

    def save():
        tmp = file.with_suffix(".tmp")
        tmp.write_text(json.dumps(info, indent=2) + "\n")
        tmp.replace(file)

    def evaluate(label, geom):
        if label not in info["results"]:
            mf = reference(symbols, geom, method, fitted, args.radial, args.angular)
            os, ss = correlation(mf, method, frozen)
            correction = scale * (os if method == "sos0-pbe0-2" else os + ss)
            result = dict(energy=float(mf.e_tot + correction),
                          reference=float(mf.e_tot), os=os, ss=ss,
                          cycles=int(mf.cycles), nao=int(mf.mol.nao))
            if method in RECIPES:
                result["grid_points"] = int(len(mf.grids.weights))
            else:
                result["spin2"] = float(mf.spin_square()[0])
            info["results"][label] = result
            save()
        return info["results"][label]["energy"]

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


if __name__ == "__main__":
    main()
