"""Reproduce the native ground-state derivative timing table on Linux.

Launch one ordinary input at a time in a fresh directory. GNU time
measures the wall clock and process peak resident set including threads.
Runs have no initial orbitals on disk and no preliminary warm-up. The
default mode verifies the archived numbers without launching Behemoth.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

from verify import read_csv, require, write_csv

HERE = Path(__file__).resolve().parent
PHE = ("phenylalanine-rimp2", "phenylalanine-b2plyp")
RAD = ("isoprene-ump2", "isoprene-ri-ump2")
SERIES = [(method, task, n) for method in PHE for task in ("Energy", "Gradient")
          for n in (1, 4, 8)] + [(method, "Gradient", 8) for method in RAD]


def key(method, task, n):
    return f"{method}-{task.lower()}-{n}"


def run(executable, dest, mask):
    """Use physical cores in the specified order. Take the first n per input."""
    cores = [int(x) for x in mask.split(",")]
    require(len(cores) == 8 and len(set(cores)) == 8, "eight distinct CPU IDs")
    require(set(cores) <= os.sched_getaffinity(0), "allowed Linux CPU IDs")
    program = executable.resolve(strict=True)
    dest.mkdir(parents=True, exist_ok=False)
    for model, task, n in SERIES:
        case = key(model, task, n)
        wd = dest / case
        wd.mkdir()
        source = (HERE / "inputs" / (model + ".inp")).read_text()
        inp = re.sub(r"^nproc = \d+", f"nproc = {n}", source, flags=re.M)
        inp = inp.replace("todo = Gradient", f"todo = {task}")
        require(f"todo = {task}" in inp, case)
        xyz = re.search(r"^xyzfile = (\S+)", inp, re.M)[1]
        shutil.copyfile(HERE / "inputs" / xyz, wd / xyz)
        (wd / "run.inp").write_text(inp)
        env = dict(os.environ, RAYON_NUM_THREADS=str(n), OPENBLAS_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
        cmd = ["timeout", "-k", "5s", "2065s", "/usr/bin/time", "-o", "run.time",
               "-f", r"%e\t%U\t%S\t%M", "taskset", "-c", ",".join(map(str, cores[:n])),
               str(program), "run.inp"]
        print("Starting", case, flush=True)
        with (wd / "run.log").open("w") as stream:
            subprocess.run(cmd, check=True, stdout=stream, stderr=subprocess.STDOUT,
                           env=env, cwd=wd)
        print((wd / "run.time").read_text().strip(), flush=True)


def collect(directory, dest):
    """Extract native SCF diagnostics and compare each gradient in atom order."""
    rows, gradients = [], []
    for model, task, n in SERIES:
        job = key(model, task, n)
        path = directory / job
        report = (path / "run.log").read_text()
        inp = (path / "run.inp").read_text()
        require(f"todo = {task}" in inp and f"nproc = {n}" in inp, job)
        require("Total run time (s):" in report and "SCF successfully converged" in report, job)
        wall, user, system, rss = (path / "run.time").read_text().split()
        mol, method = model.split("-", 1)
        ks, unrestricted = method == "b2plyp", model in RAD
        label = "B2PLYP" if ks else "RI-MP2" if model == PHE[0] else method.upper()
        ref = "RKS" if ks else "UHF" if unrestricted else "RHF"

        def find(rx):
            hit = re.search(rx, report, re.M)
            require(hit, (job, rx))
            return hit[1]

        def number(name):
            return float(find(r"^\s*" + re.escape(name) + r"\s+([0-9.eE+-]+)"))

        if ks:
            block = report.split("Iter     Total Energy (Eh)")[1].split("SCF successfully")[0]
            cycles = [int(i) for i in re.findall(r"^ +(\d+) +-\d+\.", block, re.M)]
            require(cycles == list(range(1, len(cycles)+1)) and cycles, job)
            cycles = len(cycles)
        else:
            cycles = int(number("SCF iterations:"))
        xyz = [a.split()[0] for a in (path / ("isoprene-oh.xyz" if unrestricted
               else "phenylalanine.xyz")).read_text().splitlines()[2:] if a.strip()]
        jk = find(r"^Fock build:\s+RI-JK,.*\(([^)]+)\)")
        frozen = int(find(r"[Ff]rozen occupied(?: / spin| orbitals)[ :]+(\d+)"))
        aux = "" if label == "UMP2" else "cc-pvdz-rifit"
        require(not aux or aux in report, job)
        # Energy and derivative drivers print different final summary labels.
        if task == "Energy":
            total = "Double-hybrid total / Eh :" if ks else "RHF plus RI-MP2 energy:"
        else:
            total = label + " total energy"
        one_e = sum(number(k) for k in ("Overlap matrix", "Kinetic-energy matrix",
                                        "Nuclear-attraction matrix"))
        rows.append(dict(case=job, molecule=mol, method=label, task=task, cores=n,
                         frozen=frozen, jk=jk, pt2=aux, cycles=cycles,
                         spin2=number("Actual <S^2>:") if unrestricted else "",
                         xc_points=int(number("Molecular grid points:")) if ks else "",
                         scf_energy_Eh=number("SCF energy:" if ks else "SCF total energy:"),
                         energy_Eh=number(total), one_e_s=one_e,
                         ao_transform_s=number("AO representation transformation"),
                         fit_setup_s=number("RI-JK provider setup"),
                         fock_s=number("Hybrid J/K construction:" if ks else "Fock construction:"),
                         xc_s=number("Fused XC integration:") if ks else "",
                         scf_iterations_s=number("Complete SCF phase:"),
                         scf_total_s=number("Whole "+ref+":"),
                         eri_after_scf_s=(number("Conventional AO ERIs after RI-JK:")
                                          if "Conventional AO ERIs after RI-JK:" in report else ""),
                         wall_s=wall, user_s=user, system_s=system, peak_rss_KiB=rss))
        if task == "Gradient":
            grad = re.findall(r"^ +atom +(\d+) +(\S+) +(\S+) +(\S+)",
                              report.split("nuclear gradient")[-1], re.M)
            require(len(grad) == len(xyz), job)
            for i, (row, sym) in enumerate(zip(grad, xyz), 1):
                require(int(row[0]) == i, job)
                gradients.append(dict(case=job, atom=i, element=sym, x=row[1], y=row[2], z=row[3]))
    dest.mkdir(parents=True, exist_ok=True)
    write_csv(dest / "measurements.csv", rows)
    write_csv(dest / "gradients.csv", gradients)


def check_radical(benchmark, components, independent):
    """Compare one oxygen coordinate against five independent PySCF runs.

    Each calculation solves fitted UHF, then both conventional and fitted
    open-shell MP2. Use energies in Eh and a field-free displacement in bohr.
    The spin expectation verifies that the same determinant was selected.
    """
    given = json.loads(independent.read_text())
    points, h = given["points"], given["step_bohr"]
    require((given["atom"], given["axis"], h) == (11, "x", 0.0004), "oxygen spot check")
    require(set(points) == {"center", "plus", "minus", "half_plus", "half_minus"},
            "complete independent displacements")
    require(all(p["frozen"] == 6 and p["nao"] == 129 for p in points.values()), "reference space")
    for case in benchmark:
        kind = case["method"]
        if kind not in ("UMP2", "RI-UMP2"):
            continue
        oxygen = [g for g in components if g["case"] == case["case"] and g["atom"] == "11"]
        require(len(oxygen) == 1 and oxygen[0]["element"] == "O", case)
        de = float(case["energy_Eh"]) - points["center"][kind]
        coarse = (points["plus"][kind] - points["minus"][kind]) / (2*h)
        fine = (points["half_plus"][kind] - points["half_minus"][kind]) / h
        dg = float(oxygen[0]["x"]) - (4*fine-coarse)/3
        require(abs(points["center"]["spin2"] - float(case["spin2"])) < 1e-5, kind)
        require(abs(de) < 1e-6 and abs(dg) < 2e-6, (kind, de, dg))
        print(f"{kind}: energy difference {de:+.3e} Eh, oxygen x {dg:+.3e} Eh/bohr")


def check(folder, independent):
    """Check core scaling, occupations, fit names and all gradient components."""
    rows = read_csv(folder / "measurements.csv")
    grads = read_csv(folder / "gradients.csv")
    require(len(rows) == len(SERIES) and len(grads) == 6*23+2*15, "timing coverage")
    totals, gradients = {}, {}
    for (model, task, n), r in zip(SERIES, rows):
        k = key(model, task, n)
        require((r["case"], r["task"], int(r["cores"])) == (k, task, n), k)
        require(int(r["cycles"]) >= 1 and int(r["peak_rss_KiB"]) > 0, k)
        require(0 < float(r["scf_total_s"]) <= float(r["wall_s"]) + 0.02, k)
        require(int(r["frozen"]) == (6 if model in RAD else 12), k)
        jk = "cc-pvdz-ri-jk_mrcc" if model == PHE[1] else "def2-universal-jkfit"
        require(r["jk"] == jk and r["pt2"] == ("" if model == RAD[0] else "cc-pvdz-rifit"), k)
        e = float(r["energy_Eh"])
        require(abs(e - totals.setdefault(model, e)) < 1e-8, (k, "energy"))
        if task == "Gradient":
            vec = [g for g in grads if g["case"] == k]
            require(len(vec) == (15 if model in RAD else 23), k)
            for i, g in enumerate(vec, 1):
                require(int(g["atom"]) == i, k)
                for axis in "xyz":
                    val = float(g[axis])
                    ref = gradients.setdefault((model, i, axis), val)
                    require(abs(val - ref) < 1e-7, (k, i, axis))
            for axis in "xyz":
                require(abs(sum(float(g[axis]) for g in vec)) < 1e-6, (k, axis))
    check_radical(rows, grads, independent)
    print("Verified", len(rows), "timings and", len(grads)*3, "Cartesian derivatives.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, help="path to the release binary")
    ap.add_argument("--raw", type=Path, help="folder for native logs and GNU time files")
    ap.add_argument("--mask", default="0,2,4,6,8,10,12,14")
    ap.add_argument("--out", type=Path, help="new directory for CSVs if reading native logs")
    ap.add_argument("--independent", type=Path, default=HERE / "radical_pyscf.json")
    args = ap.parse_args()
    if args.raw and (not args.out or args.out.exists()):
        ap.error("--raw requires a new --out directory")
    if args.run:
        if not args.raw or args.raw.exists():
            ap.error("--run requires --raw with an unused path")
        run(args.run, args.raw, args.mask)
    if args.raw:
        collect(args.raw, args.out)
    check(args.out or HERE, args.independent)
