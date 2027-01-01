#!/usr/bin/env python3
"""Measure a fresh Behemoth process for each neutral, frozen-core S1 job.

The script has no third-party dependencies. It writes one input, geometry,
log and JSON record per job in a new directory. GNU time reports the peak
resident set of the child in KiB. Wall time includes startup and RHF.
Use --task gradient or --task hessian to request total-state derivatives.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import time
import threading

MOLECULES = ("formaldehyde", "acetone", "acrolein", "benzaldehyde", "naphthalene")
METHODS = ("conventional", "ri-direct", "ri-stored")
ROOT = Path(__file__).resolve().parent


def input_text(name, basis, mode, task, threads, memory):
    """Use the same reference, frozen partition, root and solver tolerances."""
    method = "EOM-CCSD" if mode == "conventional" else "RI-EOM-CCSD"
    lines = [
        f"# Vertical singlet S1 at the supplied {name} geometry.",
        f"# {mode} treatment, {task} request.",
        "",
        f"nproc = {threads}", f"memory = {memory}", "",
        f"method = HF {method}", f"basis = {basis}",
    ]
    if mode != "conventional":
        # Hold the auxiliary basis fixed across the two smallest bases.
        aux = {"sto-3g": "cc-pvdz-rifit", "3-21g": "cc-pvdz-rifit",
               "6-31g": "cc-pvdz-rifit"}.get(basis, "auto")
        lines.append(f"auxbasis = {aux}")
    if task != "energy":
        lines.append("todo = " + task.capitalize())
    lines.extend(["", "charge = 0", "multi = 1", f"xyzfile = {name}.xyz", ""])
    if mode == "ri-direct":
        lines.extend(["@scf", "  direct_scf = plain", "end", ""])
    lines.extend(["@eom", "  roots = 1", "  root = 1", "  spin = singlet",
                  "  frozen_core = auto", "  tolerance = 1e-9", "end", ""])
    return "\n".join(lines)


def parse(log, code, task, mode):
    """Parse only successful S1 energies. Retain guards and failures separately."""
    label = "EOM-CCSD" if mode == "conventional" else "RI-EOM-CCSD"
    row = {}
    if code != 0:
        msg = " ".join(log.strip().splitlines()[-4:])
        why = "timeout" if code == 124 else "failed"
        if re.search(r"exceed\w* (?:the )?max_memory_mb|exceed\w*.*memory (?:limit|budget)", msg, re.I):
            why = "memory_guard"
        return dict(status=why, diagnostic=msg[-520:])
    for pattern, names, cast in [
        (r"occupied orbitals, frozen (\d+) active (\d+) virtual (\d+)",
         ("core", "active", "virtual"), int),
        (r"CCSD ground-state energy\s+([-\d.]+)\s+Hartree", ("ground_Eh",), float),
        (r"RHF reference energy\s+([-\d.]+)\s+Hartree", ("rhf_Eh",), float),
        (r"Singlet excitations \((\d+) iterations\)", ("davidson",), int),
        (r"amplitude iterations (\d+) residual", ("cc_iterations",), int),
        (r"^\s*1\s+([-\d.]+)\s+([-\d.]+)\s+(-[\d.]+)\s+([\deE+.-]+)\s+([\d.]+)\s*\*",
         ("omega_Eh", "S1_eV", "S1_Eh", "residual_Eh", "singles_pct"), float),
        (r"correlation metric rank (\d+)", ("rank",), int),
    ]:
        match = re.search(pattern, log, re.M)
        if match:
            row.update(zip(names, map(cast, match.groups())))
    assert label+" selected Singlet root 1" in log and "S1_eV" in row, log[-1800:]
    assert ("rank" in row) == (mode != "conventional")
    if task == "gradient":
        assert f"Analytical {label} nuclear gradient" in log
    if task in ("hessian", "freq"):
        if "central finite differences of analytical gradients" in log:
            row["route"] = "fd"
        else:
            raise ValueError(f"Unknown Hessian route in {label} output")
    row["nao"] = sum(row[k] for k in ("core", "active", "virtual"))
    return dict(status="ok", **row)


def measure(options, molecule, method, digest):
    """Run one job. Each distinct input uses a fresh directory, without restarts."""
    dest = options.output / f"{molecule}_{options.basis}_{options.task}_{method}"
    dest.mkdir(parents=True)
    name = molecule + ".xyz"
    shutil.copyfile(ROOT / "geometries" / name, dest / name)
    text = input_text(molecule, options.basis, method, options.task, options.threads, options.memory)
    (dest / "job.inp").write_text(text)
    env = dict(os.environ, RAYON_NUM_THREADS=str(options.threads), OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", LC_ALL="C")
    start = time.monotonic()
    with (dest / "job.log").open("w") as out:
        p = subprocess.Popen(["/usr/bin/time", "-f", "%M %U %S", "-o", "usage.txt",
                              str(options.binary), "job.inp"], cwd=dest, env=env,
                             stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        # A blocking wait avoids rounding short times to subprocess polling intervals.
        expired = threading.Event()

        def expire():
            if p.poll() is None:
                expired.set()
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

        watchdog = threading.Timer(options.timeout, expire)
        watchdog.start()
        try:
            code = p.wait()
            if expired.is_set():
                code = 124
        finally:
            watchdog.cancel()
            watchdog.join()
    elapsed = time.monotonic() - start
    data = dict(molecule=molecule, basis=options.basis, method=method, task=options.task,
                nproc=options.threads, memory_mb=options.memory, wall_s=round(elapsed, 4),
                exit_code=code, binary_sha256=digest)
    if code != 124:
        high, user, system = (dest / "usage.txt").read_text().splitlines()[-1].split()
        data.update(rss_KiB=int(high), user_s=float(user), system_s=float(system))
    try:
        data.update(parse((dest / "job.log").read_text(), code, options.task, method))
    except (ValueError, AssertionError, KeyError) as exc:
        data.update(status="inspect", diagnostic=str(exc)[-500:])
    (dest / "result.json").write_text(json.dumps(data, indent=2) + "\n")
    print(dest.name, data["status"], data.get("S1_eV", "n/a"), data["wall_s"],
          round(data.get("rss_KiB", 0) / 1024, 2), data.get("diagnostic", "")[-135:], flush=True)
    return data["status"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("basis", choices=("sto-3g", "3-21g", "6-31g", "def2-svp", "cc-pvdz", "cc-pvtz", "aug-cc-pvdz"))
    parser.add_argument("--molecules", nargs="+", choices=MOLECULES, default=MOLECULES)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS[:2])
    parser.add_argument("--task", choices=("energy", "gradient", "hessian", "freq"), default="energy")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--memory", type=int, default=15000)
    parser.add_argument("--timeout", type=int, default=1800)
    options = parser.parse_args()
    options.binary = options.binary.resolve(strict=True)
    with options.binary.open("rb") as src:
        digest = hashlib.file_digest(src, "sha256").hexdigest()
    stats = []
    for molecule in options.molecules:
        for method in options.methods:
            stats.append(measure(options, molecule, method, digest))
    raise SystemExit(0 if all(s == "ok" for s in stats) else 1)


if __name__ == "__main__":
    main()
