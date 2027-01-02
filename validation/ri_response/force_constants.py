"""Verify every force constant for B2PLYP/cc-pVDZ on formaldehyde.

Run --run once with the release executable. No numerical derivatives enter
the measured analytical Hessian. The finite differences use distinct,
fresh SCFs at the two displaced geometries for each Cartesian direction.
All archived energies are frozen-core. Distances and derivatives in bohr.
"""

import argparse
import json
import math
import re
from pathlib import Path
import subprocess

from verify import read_csv, require, write_csv, equal, ANGSTROM_TO_BOHR

HERE = Path(__file__).resolve().parent
STEP = 0.0001


def solve(root, exe, key, xyz, hessian):
    """Run one analytic force or Hessian without reusing any orbitals."""
    wd = root / key
    wd.mkdir()
    source = (HERE / "inputs" / "formaldehyde-fitcap.inp").read_text()
    source = source.replace("nproc = 8", "nproc = 4")
    source = source.replace("energy_threshold = 1e-10", "energy_threshold = 1e-12")
    source = source.replace("density_threshold = 1e-8", "density_threshold = 1e-10")
    if not hessian:
        source = source.replace("todo = Hessian", "todo = Gradient")
    (wd / "job.inp").write_text(source)
    (wd / "formaldehyde.xyz").write_text(xyz)
    with (wd / "job.log").open("w") as stream:
        subprocess.run([exe, "--json", "job.json", "job.inp"], cwd=wd,
                       stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=600)
    data = json.loads((wd / "job.json").read_text())
    require(data["jk_basis"] == "cc-pvdz-ri-jk_mrcc" and data["correlation_basis"] ==
            "cc-pvdz-rifit" and data["frozen_occupied_orbitals"] == 2, key)
    if hessian:
        require(data["hessian_kind"] == "analytical", key)
    # Behemoth drops a point if its final weight rounds to exactly zero.
    # Such points can change on displacement. Check the planned angular
    # size before this filter and record retained counts separately.
    match = re.search(r"DFT grid: angular orders frozen.*?, (\d+) angular points",
                      (wd / "job.log").read_text())
    require(match, (key, "AMG grid report"))
    data["nominal_points"] = int(match[1])
    return data


def sample(exe, raw):
    """Translate a ±h step in bohr to the input's angstrom coordinates."""
    xyz = (HERE / "inputs" / "formaldehyde.xyz").read_text()
    lines = xyz.splitlines()
    raw.mkdir(parents=True, exist_ok=False)
    initial = solve(raw, exe, "central", xyz, True)
    for k in range(12):
        i, a = divmod(k, 3)
        for tag, factor in (("plus", 1), ("minus", -1)):
            label = f"{k+1:02d}-{tag}"
            displaced = lines.copy()
            atoms = displaced[2+i].split()
            x = float(atoms[1+a]) + factor*STEP/ANGSTROM_TO_BOHR
            atoms[1+a] = f"{x:.16f}"
            displaced[2+i] = "   ".join(atoms)
            result = solve(raw, exe, label, "\n".join(displaced)+"\n", False)
            print(label, result["grid_points"], flush=True)
            require(initial["nominal_points"] == result["nominal_points"], (label, "AMG plan size changed"))


def collect(raw, dest):
    """Store the two gradients and the original, unprojected Hessian."""
    def read(key):
        return json.loads((raw / key / "job.json").read_text())

    base = read("central")
    rows = []
    for k in range(12):
        plus, minus = [read(f"{k+1:02d}-{sign}") for sign in ("plus", "minus")]
        i, a = divmod(k, 3)
        sep = (plus["geometry"]["coordinates_bohr"][i][a]
               - minus["geometry"]["coordinates_bohr"][i][a])
        equal(sep, 2*STEP, ("step", k))
        for j in range(12):
            ia, ax = divmod(j, 3)
            gp, gm = [v["gradient_hartree_per_bohr"][ia][ax] for v in (plus, minus)]
            rows.append(dict(row=j+1, column=k+1, separation_bohr=sep, g_plus=gp,
                             g_minus=gm, analytical=base["hessian_hartree_per_bohr2"][j][k],
                             grid_points=base["grid_points"], plus_points=plus["grid_points"],
                             minus_points=minus["grid_points"]))
    write_csv(dest, rows)


def check(table):
    rows = read_csv(table)
    require(len(rows) == 144, "complete 12 x 12 Hessian")
    results = {}
    errors = []
    for row in rows:
        i, j = int(row["row"]), int(row["column"])
        require(1 <= i <= 12 and 1 <= j <= 12 and (i,j) not in results, (i,j))
        sep = float(row["separation_bohr"])
        equal(sep, 2*STEP, ("separation", i, j))
        fd = (float(row["g_plus"]) - float(row["g_minus"])) / sep
        value = float(row["analytical"])
        error = abs(fd - value)
        require(math.isfinite(error), ("finite",i,j))
        results[i,j] = value
        errors.append(error)
    asym = max(abs(x - results[j,i]) for (i,j), x in results.items())
    tr = max(abs(sum(results[i,k] for k in range(axis,13,3)))
             for i in range(1,13) for axis in (1,2,3))
    rms = math.sqrt(sum(x*x for x in errors)/len(errors))
    print("Maximum", max(errors), "RMS", rms, "asymmetry", asym, "translation", tr)
    require(max(errors) < 3e-6 and asym < 1e-10 and tr < 1e-8, "force constants")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path)
    ap.add_argument("--raw", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.run and not args.raw:
        ap.error("Select an unused directory for --raw")
    if args.raw and (not args.out or args.out.exists()):
        ap.error("Choose an unused name for --out")
    if args.run:
        sample(args.run.resolve(strict=True), args.raw)
    if args.raw:
        collect(args.raw, args.out)
    check(args.out or HERE / "hessian.csv")
