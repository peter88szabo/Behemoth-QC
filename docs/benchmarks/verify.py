"""Recheck the cc-pVDZ comparison using only Python's standard library.

Run from any directory. Requires the sibling data tables and the input catalog
in this checkout. Numerical checks use the precision recoverable from the logs.
Timings are checked for consistency, not reproduced by running a new benchmark.
"""
import csv
import math
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CATALOG = HERE.parents[1] / "validation" / "cc_pvdz_20270102"
NATOMS = {"phe": 23, "oh": 15, "ch2o": 4}


def read(path):
    """Read one UTF-8 table, retaining empty fields as absent observations."""
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, context):
    """Fail with the affected job even when Python runs in optimized mode."""
    if not condition:
        raise ValueError(f"Benchmark validation failed for {context}")


def equal(x, y, context, tol=1e-6):
    """Compare tabulated values at an absolute tolerance in their stated units."""
    require(math.isclose(float(x), float(y), abs_tol=tol, rel_tol=1e-14),
            f"{context} ({x} versus {y})")


def index(rows, *columns):
    """Construct a one-to-one key and reject accidental duplicate observations."""
    data = {tuple(r[k] for k in columns): r for r in rows}
    require(len(data) == len(rows), f"duplicate row for {columns}")
    return data


def vector(rows, atoms):
    """Use atom-major xyz ordering. Require exactly one finite number per component."""
    values = index(rows, "atom", "axis")
    keys = [(str(i), ax) for i in range(1, atoms + 1) for ax in "xyz"]
    require(set(keys) == values.keys(), "incomplete Cartesian gradient")
    array = [float(values[k]["gradient_Eh_bohr"]) for k in keys]
    require(all(map(math.isfinite, array)), "non-finite gradient component")
    return array


def displacement(a, b):
    """Return max and RMS Cartesian gradient differences in microhartree per bohr."""
    require(len(a) == len(b), "gradient lengths")
    delta = [(u - v) * 1e6 for u, v in zip(a, b)]
    return max(map(abs, delta)), math.sqrt(statistics.mean(x * x for x in delta))


def verify_ground(data, jobs):
    """Check reference energies, inter-program signs, derivatives and timing joins."""
    cases = index(data["ground"], "molecule", "method", "cores", "program")
    times = index(data["timers"], "id")
    grids = index(data["grids"], "id")
    require(set(times) == {(r["id"],) for r in cases.values()}, "timer identifiers")
    require({k[0] for k in grids} <= jobs, "grid inputs")
    count = 0
    for (m, method, n, _), r in cases.items():
        name = r["id"]
        ref = cases[m, method, n, "bh"]
        require(name in jobs and int(r["iterations"]) > 0, name)
        equal((float(r["energy_Eh"]) - float(ref["energy_Eh"])) * 1e6,
              r["delta_vs_bh_microEh"], name)
        if r["corr_Eh"]:
            equal(float(r["HF_Eh"]) + float(r["corr_Eh"]), r["energy_Eh"], name, 1e-9)
            require(int(r["n_frozen_occ"]) == {"phe": 12, "oh": 6, "ch2o": 2}[m], name)
        if method.startswith(("pbe0", "wb97x")):
            require(int(grids[name,]["points"]) > 0, name)
        timer = times[name,]
        require(int(timer["iterations"]) == int(r["iterations"]), name)
        equal(timer["process_wall_s"], r["wall_s"], name)
        require(float(r["wall_s"]) > 0, name)
        if timer.get("conventional_steps"):
            require(int(timer["conventional_steps"]) + int(timer["trah_steps"])
                    == int(r["iterations"]), name)
        if r["gradient_s"]:
            here = vector([q for q in data["gradients"] if q["id"] == name], NATOMS[m])
            count += len(here)
            if ref["id"] == "phenylalanine-behemoth-wb97x-8-sp":
                require(not r["max_component_delta_microEh_bohr"] and
                        not r["rms_component_delta_microEh_bohr"], name)
                continue
            base = vector([q for q in data["gradients"] if q["id"] == ref["id"]], NATOMS[m])
            maximum, rms = displacement(here, base)
            equal(maximum, r["max_component_delta_microEh_bohr"], name)
            equal(rms, r["rms_component_delta_microEh_bohr"], name)
    require(count == len(data["gradients"]), "unmatched gradient")
    return cases


def verify_ccsd(data, cases, jobs):
    """Check that the reported CCSD total plus the triples term gives the final energy."""
    records = index(data["ccsd_parts"], "molecule", "program")
    require(len(records) == sum(r["method"] == "ricct" for r in cases.values()),
            "RI-CCSD(T) component coverage")
    for (m, p), row in records.items():
        name = row["id"]
        ref = records[m, "bh"]
        require(name in jobs and int(row["ccsd_iterations"]) > 0, name)
        equal(float(row["ccsd_energy_Eh"]) + float(row["triples_correction_Eh"]),
              cases[m, "ricct", "8", p]["energy_Eh"], name, 3e-9)
        for key, delta in (("ccsd_energy_Eh", "ccsd_delta_microEh"),
                           ("triples_correction_Eh", "triples_delta_microEh")):
            equal((float(row[key]) - float(ref[key])) * 1e6, row[delta], name)


def verify_limits(data, cases, jobs):
    """Keep cutoffs distinct from finished results and check any checkpoint restart."""
    for r in data["gradient_limit"]:
        key = (r["molecule"], r["method"], r["cores"], r["program"])
        energy = cases[key]
        require(r["id"] in jobs and int(r["exit_code"]) != 0, r["id"])
        require(energy["id"] != r["id"] and not energy["gradient_s"], r["id"])
        equal(energy["energy_Eh"], r["scf_energy_Eh"], r["id"], 1e-8)
        require(float(r["SCF_s"]) < float(r["stopped_at_s"]), r["id"])

    launches = index(data["restarts"], "program", "phase")
    for row in launches.values():
        require(row["input_id"] in jobs, row["input_id"])
        require(float(row["wall_s"]) > 0, row["id"])
        if int(row["exit_status"]) != 0:
            require(row.get("stopped") and not row.get("total_Eh"), row["id"])
    for row in data["ground"]:
        if not row["id"].endswith("-restarted"):
            continue
        key = row["program"]
        first = launches[key, "RHF and RI-CCSD"]
        second = launches[key, "Rebuild and (T)"]
        for stage in (first, second):
            require(int(stage["exit_status"]) == 0 and stage["input_id"] == row["id"], stage["id"])
        equal(first["ccsd_Eh"], second["rebuilt_ccsd_Eh"], row["id"], 1e-9)
        equal(float(first["ccsd_Eh"]) + float(second["triples_Eh"]),
              row["energy_Eh"], row["id"], 1e-9)
        equal(float(first["wall_s"]) + float(second["wall_s"]), row["wall_s"], row["id"])
        equal(max(float(s["peak_tree_rss_MiB"]) for s in (first, second)),
              row["peak_tree_rss_MiB"], row["id"])


def verify_grids(data, cases, jobs):
    """Independently recover the refinement comparison for every gradient."""
    fine = index(data["grid_controls"], "molecule", "method", "radial", "program")
    size = 0
    for (m, method, radial, p), row in fine.items():
        name = row["id"]
        require(name in jobs, name)
        baseline = cases[m, method, "8", p]
        ref = fine[m, method, radial, "bh"]
        v = vector([r for r in data["control_gradients"] if r["id"] == name], NATOMS[m])
        bh = vector([r for r in data["control_gradients"] if r["id"] == ref["id"]], NATOMS[m])
        old = vector([r for r in data["gradients"] if r["id"] == baseline["id"]], NATOMS[m])
        equal(displacement(v, bh)[0], row["max_delta_g_microEh_bohr"], name)
        equal(displacement(v, old)[0], row["max_delta_g_vs_timed_grid_microEh_bohr"], name)
        equal((float(row["energy_Eh"]) - float(ref["energy_Eh"])) * 1e6,
              row["delta_vs_BH_microEh"], name)
        size += len(v)
    require(size == len(data["control_gradients"]), "unmatched refined gradient")


def verify_scaling(data, jobs):
    """Recompute speedup, energy reproducibility and gradient component differences."""
    group = index(data["scaling"], "method", "task", "cores")

    def grad(m, c):
        return vector([r for r in data["scaling_gradients"]
                       if r["method"] == m and r["cores"] == c], 23)

    for (m, task, n), r in group.items():
        source = group[m, task, "1"]
        require(r["id"] in jobs, r["id"])
        value = float(source["wall_s"]) / float(r["wall_s"])
        equal(value, r["speedup"], (m, task, n))
        equal(100 * value / int(n), r["parallel_efficiency_pct"], r["id"])
        equal((float(r["energy_Eh"]) - float(source["energy_Eh"])) * 1e6,
              r["energy_vs_1core_microEh"], r["id"])
        if task == "gradient":
            maximum, _ = displacement(grad(m, n), grad(m, "1"))
            equal(maximum, r["max_grad_vs_1core_microEh_bohr"], r["id"])
            equal((float(r["energy_Eh"]) - float(group[m, "energy", n]["energy_Eh"])) * 1e6,
                  r["gradient_minus_energy_microEh"], r["id"])
    require(set(group) == {(m, t, c) for m in ("PBE0", "MP2", "RI-MP2")
                            for t in ("energy", "gradient") for c in ("1", "4", "8")},
            "incomplete scaling measurements")
    subprocess.run([sys.executable, str(CATALOG.parent / "pt2_gradients" / "verify.py")],
                   check=True)


def verify_spectra(data, jobs):
    """Check all paired singlet and triplet roots in eV, meV and oscillator strength."""
    for ds, e, f in (("tddft_roots", "energy_eV", "oscillator_strength"),
                     ("tddft_fine", "eV", "f")):
        roots = index(data[ds], "method", "root", "program")
        for (method, root, p), r in roots.items():
            ref = roots[method, root, "bh"]
            equal((float(r[e]) - float(ref[e])) * 1000, r["delta_meV"], (ds, method, root, p))
            equal(float(r[f]) - float(ref[f]), r["delta_f"], (ds, method, root, p), 1e-9)
            require(int(root) in range(1, 6), r)
    for r in data["tddft"]:
        group = [q for q in data["tddft_roots"] if q["program"] == r["program"]
                 and q["method"] == r["method"]]
        require(r["id"] in jobs and len(group) == 5, r["id"])
        a = [abs(float(q["delta_meV"])) for q in group]
        equal(max(a), r["max_delta_meV"], r["id"])
        equal(statistics.mean(a), r["mae_meV"], r["id"])
    bse = index(data["bse_states"], "molecule", "protocol", "spin", "root")
    require(len(bse) == 240 and len(data["bse"]) == 12, "BSE root counts")
    for r in data["bse"]:
        m, k = r["molecule"], r["protocol"]
        diffs = []
        for spin in "ST":
            for i in range(1, 11):
                row = bse[m, k, spin, str(i)]
                delta = (float(row["behemoth_eV"]) - float(row["quack_eV"])) * 1000
                equal(delta, row["difference_meV"], (m, k, spin, i))
                diffs.append(abs(delta))
        equal(max(diffs), r["max_meV"], (m, k))
        equal(statistics.mean(diffs), r["mae_meV"], (m, k))


def main():
    """Verify every saved input and recompute summary statistics from individual records."""
    subprocess.run([sys.executable, str(CATALOG / "prepare.py"), "--check"], check=True)
    jobs = {k[0] for k in index(read(CATALOG / "jobs.csv"), "id")}
    data = {p.stem: read(p) for p in (HERE / "data").glob("*.csv")}
    cases = verify_ground(data, jobs)
    verify_grids(data, cases, jobs)
    verify_ccsd(data, cases, jobs)
    verify_limits(data, cases, jobs)
    verify_scaling(data, jobs)
    verify_spectra(data, jobs)
    # Check the measured derivatives and the independent energy stencils.
    # No electronic-structure program is launched in the default mode.
    for script in ("verify.py", "measure.py", "force_constants.py", "memory_check.py"):
        subprocess.run([sys.executable, "-B", str(CATALOG.parent / "ri_response" / script)],
                       check=True)
    print(f"Verified {len(cases)} ground-state records, {len(data['scaling'])} scaling "
          "records, DFT gradient comparisons and all paired excitation energies.")


if __name__ == "__main__":
    main()
