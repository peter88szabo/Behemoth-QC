"""Verify the frozen-core analytical Hessian runs at two memory budgets.

Use the same geometry, energy, XC grid and RI fits in each pair. The two
limits are separate jobs. The smaller input exercises a branch of the
memory preflight and may depend on the machine and numerical backends.
No recomputed finite difference is used by the analytical solver.
"""
import argparse
import json
from pathlib import Path
import math

from verify import read_csv, require, write_csv

HERE = Path(__file__).resolve().parent
SIZES = {"formaldehyde": 12, "acetone": 30}


def collect(folder, out):
    """Combine the structured Hessians with the GNU time records."""
    summary, matrices = [], []
    for mol, n in SIZES.items():
        for suffix in ("h", "fitcap"):
            case = f"{mol}-{suffix}"
            src = folder / case
            requested = (src / "run.inp").read_text()
            require(requested == (HERE / "inputs" / (case + ".inp")).read_text(), case)
            mem = int(requested.split("memory = ")[1].splitlines()[0])
            r = json.loads((src / "run.json").read_text())
            require(r["hessian_kind"] == "analytical" and r["task"] == "Hessian", case)
            require(r["method"] == "B2PLYP" and r["jk_basis"] == "cc-pvdz-ri-jk_mrcc"
                    and r["correlation_basis"] == "cc-pvdz-rifit", case)
            time, user, system, rss = (src / "run.time").read_text().split()
            m = r["hessian_hartree_per_bohr2"]
            require(len(m) == n and all(len(row) == n for row in m), case)
            summary.append(dict(case=case, cores=8, input_MiB=mem, energy_Eh=r["energy_hartree"],
                                frozen_pairs=r["frozen_occupied_orbitals"], grid=r["grid_points"],
                                cycles=r["scf_cycles"], wall_s=time, peak_rss_KiB=rss))
            matrices.extend(dict(case=case, row=i, column=j, Hessian_Eh_bohr2=x)
                            for i, row in enumerate(m, 1) for j, x in enumerate(row, 1))
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "memory.csv", summary)
    write_csv(out / "force_matrices.csv", matrices)


def check(folder):
    """Test every signed Cartesian entry before mass weighting or projection."""
    data = read_csv(folder / "memory.csv")
    entries = read_csv(folder / "force_matrices.csv")
    require(len(data) == 4 and len(entries) == 2*sum(n*n for n in SIZES.values()), "coverage")
    for mol, n in SIZES.items():
        pair = [r for r in data if r["case"].startswith(mol+"-")]
        require([r["case"] for r in pair] == [mol+"-h", mol+"-fitcap"], mol)
        require(int(pair[0]["input_MiB"]) > int(pair[1]["input_MiB"]), mol)
        require(pair[0]["grid"] == pair[1]["grid"] and pair[0]["cycles"] == pair[1]["cycles"], mol)
        require(abs(float(pair[0]["energy_Eh"]) - float(pair[1]["energy_Eh"])) < 1e-9, mol)
        h = []
        for r in pair:
            require(int(r["cores"]) == 8 and int(r["frozen_pairs"]) == (2 if n == 12 else 4), mol)
            require(float(r["wall_s"]) > 0 and int(r["peak_rss_KiB"]) > 0, mol)
            mat = {(int(v["row"]), int(v["column"])): float(v["Hessian_Eh_bohr2"])
                   for v in entries if v["case"] == r["case"]}
            require(set(mat) == {(i,j) for i in range(1, n+1) for j in range(1, n+1)}, mol)
            require(all(math.isfinite(x) for x in mat.values()), mol)
            require(max(abs(x - mat[j,i]) for (i,j), x in mat.items()) < 1e-10, mol)
            require(max(abs(sum(mat[i,k] for k in range(axis,n+1,3)))
                        for i in range(1,n+1) for axis in (1,2,3)) < 1e-8, mol)
            h.append(mat)
        delta = max(abs(h[0][key]-h[1][key]) for key in h[0])
        require(delta < 1e-8, mol)
        print(mol, n*n, "elements compared, largest change", delta, "Eh/bohr^2")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--collect", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.collect:
        if not args.out or args.out.exists():
            ap.error("--collect needs an unused output directory")
        collect(args.collect, args.out)
    check(args.out or HERE)
