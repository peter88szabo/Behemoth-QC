"""Produce the structured ground-state outputs used by the validation.

--mode gradients runs 13 closed- and open-shell tests. --mode hessians
runs the two fixed-geometry force matrices at each of two memory limits.
The benchmark clocks come from GNU time and include the reference SCF.
"""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess

from verify import CASES, require
from memory_check import SIZES

HERE = Path(__file__).resolve().parent


def run(binary, destination, selected, mask):
    """Run one process per molecule and setting, in isolated directories."""
    exe = binary.resolve(strict=True)
    cores = [int(x) for x in mask.split(",")]
    family = (CASES["pyscf"] if selected == "gradients" else
              [f"{m}-{tag}" for m in SIZES for tag in ("h", "fitcap")])
    destination.mkdir(parents=True, exist_ok=False)
    for name in family:
        inp = (HERE / "inputs" / (name + ".inp")).read_text()
        n = int(re.search(r"^nproc\s*=\s*(\d+)", inp, re.M)[1])
        selection = cores[:n]
        require(len(set(selection)) == n and set(selection) <= os.sched_getaffinity(0),
                "choose CPU IDs available on this machine")
        wd = destination / name
        wd.mkdir()
        (wd / "run.inp").write_text(inp)
        xyz = re.search(r"^xyzfile\s*=\s*(\S+)", inp, re.M)[1]
        shutil.copyfile(HERE / "inputs" / xyz, wd / xyz)
        env = dict(os.environ, RAYON_NUM_THREADS=str(n), OPENBLAS_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
        print(name, flush=True)
        cmd = ["timeout", "-k", "5s", "2065s", "/usr/bin/time", "-o", "run.time",
               "-f", r"%e\t%U\t%S\t%M", "taskset", "-c", ",".join(map(str, selection)),
               str(exe), "--json", "run.json", "run.inp"]
        with (wd / "run.log").open("w") as stream:
            subprocess.run(cmd, check=True, stdout=stream, stderr=subprocess.STDOUT,
                           env=env, cwd=wd)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("binary", type=Path)
    ap.add_argument("destination", type=Path)
    ap.add_argument("--mode", choices=("gradients", "hessians"), default="gradients")
    ap.add_argument("--mask", default="0,2,4,6,8,10,12,14")
    args = ap.parse_args()
    run(args.binary, args.destination, args.mode, args.mask)
