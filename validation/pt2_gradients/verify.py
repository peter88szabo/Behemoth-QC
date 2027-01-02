"""Validate the Behemoth analytical gradient benchmark without running jobs.

Use --collect RUNS OUTPUT once to extract the results from native reports,
JSON and GNU time logs. With no arguments, check the distributed CSV files.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import re

from prepare import BOHR, FD, GEOMETRIES, HERE, NATIVE, SCALING, STEP, cases

# The XYZ reader uses this fixed conversion. The displaced structures
# are written in angstroms. Use the actual spacing read by the engine.
XYZ_BOHR_PER_ANGSTROM = 1.8897259886

TABLES = HERE.parents[1] / "docs" / "benchmarks" / "data"
# Number of atoms and chemical core pairs for these neutral cc-pVDZ jobs.
COUNTS = {"formaldehyde": (4, 2), "acetone": (10, 4), "phenylalanine": (23, 12)}


def require(ok, message):
    """Report a broken comparison even under Python optimization."""
    if not ok:
        raise ValueError(message)


def table(file):
    """Load one row per calculation or per atom from a saved CSV file."""
    with file.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(file, rows):
    """Write all digits available to Python without overwriting existing results."""
    with file.open("x", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def report_fields(folder, name, molecule, method, jk):
    """Read the normal CLI report and preserve units and printed precision.

    The hybrid J/K time excludes XC. The RI provider timer overlaps AO
    setup. Timers are reported separately and never added to infer a cost.
    """
    raw = (folder / f"{name}.out").read_text()

    def field(pattern, text=raw):
        match = re.search(pattern, text, re.M)
        require(match, (name, pattern))
        return match[1]

    def value(label):
        return float(field(r"^\s*" + re.escape(label) + r"\s+([0-9.eE+-]+)"))

    ks = method == "RKS B2PLYP"
    if ks:
        block = raw.split("Iter     Total Energy (Eh)")[1].split("SCF successfully")[0]
        iterations = [int(i) for i in re.findall(r"^ +(\d+) +-\d+\.", block, re.M)]
        require(iterations == list(range(1, len(iterations) + 1)) and iterations, name)
        cycles = len(iterations)
    else:
        cycles = int(value("SCF iterations:"))

    energy = value(method.split()[-1] + " total energy")
    reference = value("SCF energy:" if ks else "SCF total energy:")
    jk_name = field(r"^Fock build:\s+RI-JK,.*\(([^)]+)\)")
    require(jk_name == jk, (name, jk_name))
    if "RI basis for ground PT2" in raw:
        pt2 = field(r"^ +RI basis for ground PT2\s+(\S+)")
    else:
        pt2 = ""
    frozen = int(field(r"frozen occupied(?: / spin| orbitals:)\s+(\d+)"))
    rows = re.findall(r"^ +atom +(\d+) +(\S+) +(\S+) +(\S+)", raw.split("nuclear gradient")[-1], re.M)
    require([int(i) for i, *xyz in rows] == list(range(1, COUNTS[molecule][0] + 1)), name)
    symbols = [row.split()[0] for row in (GEOMETRIES / f"{molecule}.xyz").read_text().splitlines()[2:]
               if row.strip()]
    require(len(symbols) == len(rows) and "Total run time (s):" in raw, name)
    data = {"geometry": {"symbols": symbols},
            "gradient_hartree_per_bohr": [list(map(float, xyz)) for _, *xyz in rows],
            "task": "Gradient", "scf_cycles": cycles, "jk_basis": jk, "correlation_basis": pt2,
            "grid_points": int(value("Molecular grid points:")) if ks else "",
            "frozen_occupied_orbitals": frozen, "energy_hartree": energy, "reference_energy_hartree": reference}
    one_e = sum(value(label) for label in ("Overlap matrix", "Kinetic-energy matrix",
                                           "Nuclear-attraction matrix"))
    timings = dict(one_e_s=one_e, ao_transform_s=value("AO representation transformation"),
                   ao_eri_s=value("AO ERI build:"),
                   jk_provider_s=value("RI-JK provider setup"),
                   integral_setup_s=value("Complete molecular-integral setup"),
                   fock_or_jk_s=value("Hybrid J/K construction:" if ks else "Fock construction:"),
                   xc_s=value("Fused XC integration:") if ks else "",
                   scf_iterations_s=value("Complete SCF phase:"),
                   scf_total_s=value("Whole RKS:" if ks else "Whole RHF:"),
                   eri_after_scf_s=(value("Conventional AO ERIs after RI-JK:")
                                    if "Conventional AO ERIs after RI-JK:" in raw else ""),
                   z_residual=value("Z-vector residual"))
    return data, timings


def collect(directory, destination):
    """Retain the reported energy, timings and all lab-frame gradient components."""
    results, gradients = [], []
    for case in cases():
        name, molecule, method, cores, mib, jk = case
        timers = {}
        if name in NATIVE:
            data, timers = report_fields(directory, name, molecule, method, jk)
        else:
            data = json.loads((directory / f"{name}.json").read_text())
        seconds, kib = (directory / f"{name}.time").read_text().split()
        require(data["task"] == "Gradient", name)
        symbols = data["geometry"]["symbols"]
        g = data["gradient_hartree_per_bohr"]
        require(len(symbols) == len(g) == COUNTS[molecule][0], name)
        row = dict(case=name, molecule=molecule, method=method, cores=cores, memory_MiB=mib,
                   address_limit_MiB=8192 if name.endswith("-8g") else "",
                   jk_basis=data["jk_basis"] or "", pt2_basis=data["correlation_basis"] or "",
                   frozen_pairs=data["frozen_occupied_orbitals"], cycles=data["scf_cycles"],
                   grid_points=data["grid_points"], energy_Eh=data["energy_hartree"],
                   reference_Eh=data["reference_energy_hartree"], wall_s=float(seconds),
                   peak_RSS_KiB=int(kib), minus_Eh="", plus_Eh="", span_bohr="", **timers)
        if name in FD:
            ref = (GEOMETRIES / "phenylalanine.xyz").read_text().splitlines()[2:]
            origin = [float(x) * XYZ_BOHR_PER_ANGSTROM for line in ref for x in line.split()[1:]]
            positions = {}
            for direction, sign in (("minus", -1), ("plus", 1)):
                child = json.loads((directory / f"{name}-{direction}.json").read_text())
                require(child["task"] == "Energy" and child["method"] == method.split()[-1], name)
                require(child["frozen_occupied_orbitals"] == row["frozen_pairs"] and
                        child["jk_basis"] == jk and
                        (child["correlation_basis"] or "") == row["pt2_basis"], name)
                require(set(child["orbital_basis"]) == {"cc-pvdz"}, name)
                xyz = [x for atom in child["geometry"]["coordinates_bohr"] for x in atom]
                delta = [y - x for x, y in zip(origin, xyz, strict=True)]
                positions[direction] = xyz[3]
                step = STEP * BOHR * XYZ_BOHR_PER_ANGSTROM
                require(all(abs(dx - (sign * step if i == 3 else 0)) < 1e-12
                            for i, dx in enumerate(delta)), (name, direction))
                row[direction + "_Eh"] = child["energy_hartree"]
            row["span_bohr"] = positions["plus"] - positions["minus"]
        results.append(row)
        for atom, (element, xyz) in enumerate(zip(symbols, g), 1):
            gradients.append(dict(case=name, atom=atom, element=element,
                                  x=xyz[0], y=xyz[1], z=xyz[2]))
    verify(results, gradients, check_tables=False)
    destination.mkdir(parents=True, exist_ok=True)
    write(destination / "measurements.csv", results)
    write(destination / "gradients.csv", gradients)


def verify(results, gradients, check_tables=True):
    """Check fit selection, scaling, the 8 GiB controls and four independent slopes."""
    rows = {r["case"]: r for r in results}
    expected = {case[0] for case in cases()}
    require(rows.keys() == expected and len(rows) == len(results), "missing or duplicate measurement")
    vectors = {key: [] for key in expected}
    symbols = {key: [] for key in expected}
    for r in gradients:
        key = r["case"]
        require(int(r["atom"]) == len(symbols[key]) + 1, key)
        symbols[key].append(r["element"])
        vectors[key].extend(float(r[d]) for d in "xyz")
    for name, molecule, method, n, mib, jk in cases():
        fit = method.endswith(" RI-MP2") or ("B2PLYP" in method and not name.endswith(("exact", "-bare")))
        r = rows[name]
        require((r["method"], r["molecule"], int(r["cores"]), int(r["memory_MiB"])) ==
                (method, molecule, n, mib), name)
        require(r["jk_basis"] == jk and r["pt2_basis"] == ("cc-pvdz-rifit" if fit else ""), name)
        require((len(symbols[name]), int(r["frozen_pairs"])) == COUNTS[molecule], name)
        require(int(r["cycles"]) <= 150, name)
        if molecule != "acetone":
            coords = (GEOMETRIES / f"{molecule}.xyz").read_text().splitlines()[2:]
            require(symbols[name] == [line.split()[0] for line in coords if line.strip()], name)
        require(all(math.isfinite(x) for x in vectors[name]) and math.isfinite(float(r["energy_Eh"])), name)
        require(float(r["wall_s"]) > 0 and int(r["peak_RSS_KiB"]) > 0 and int(r["cycles"]) > 0, name)
        if "B2PLYP" in method:
            require(int(r["grid_points"]) > 0, name)
        if name in NATIVE:
            require(0 < float(r["scf_total_s"]) <= float(r["wall_s"]) + 0.01, name)
            require(0 <= float(r["z_residual"]) < 1e-6, name)
            setup = sum(float(r[k]) for k in ("one_e_s", "ao_transform_s", "jk_provider_s"))
            require(abs(float(r["integral_setup_s"]) - setup) < 1e-5, name)
            require(bool(r["eri_after_scf_s"]) == name.startswith("mp2jkg-"), name)
        if name.endswith("-8g"):
            require(int(r["address_limit_MiB"]) == 8192 and int(r["peak_RSS_KiB"]) < 8192 * 1024, name)

    def compare(first, second):
        a, b = rows[first], rows[second]
        require(symbols[first] == symbols[second], first)
        de = abs(float(a["energy_Eh"]) - float(b["energy_Eh"]))
        dg = max(abs(x - y) for x, y in zip(vectors[first], vectors[second], strict=True))
        require(de < 1e-8 and dg < 1e-7, (first, second, de, dg))
        return de, dg

    # Preserve the physical comparison. The RI numerator and its derivative
    # differ, while orbitals and the frozen space within each pair must agree.
    for ri, conv in (("phe-hf-ri", "phe-hf-mp2"), ("med-hf-ri", "med-hf-mp2"),
                     ("rimp2jkg-8", "mp2jkg-8"), ("phe-auto", "phe-bare"),
                     ("med-ri", "med-bare"), ("auto", "exact")):
        a, b = rows[ri], rows[conv]
        require(a["jk_basis"] == b["jk_basis"] and symbols[ri] == symbols[conv], ri)
        require(abs(float(a["reference_Eh"]) - float(b["reference_Eh"])) < 1e-8, ri)
        require(bool(a["pt2_basis"]) and not b["pt2_basis"], ri)
        if "B2PLYP" in a["method"]:
            require(a["grid_points"] == b["grid_points"], ri)

    for prefix, limited in (("mp2jkg", "conv-8g"), ("rimp2jkg", "ri-8g")):
        for other in (prefix + "-1", prefix + "-4", limited):
            compare(prefix + "-8", other)
    for name in FD:
        r = rows[name]
        require(symbols[name][1] == "O", name)
        span = float(r["span_bohr"])
        require(abs(span - 2 * STEP * BOHR * XYZ_BOHR_PER_ANGSTROM) < 1e-12, name)
        fd = (float(r["plus_Eh"]) - float(r["minus_Eh"])) / span
        error = abs(fd - vectors[name][3])
        require(error < 2e-6, (name, error))
        print(f"{name}, O2 x, finite-difference deviation {error:.3g} Eh/bohr")
    if check_tables:
        scaling = table(TABLES / "scaling.csv")
        all_g = table(TABLES / "scaling_gradients.csv")
        for key in SCALING:
            m = rows[key]
            line = next(r for r in scaling if r["id"] == "phenylalanine-behemoth-" + key)
            require(float(line["peak_tree_RSS_MiB"]) == int(m["peak_RSS_KiB"]) / 1024, key)
            require(int(line["iterations"]) == int(m["cycles"]), key)
            require(int(line["memory_MiB"]) == int(m["memory_MiB"]), key)
            for printed, measured in (("SCF_s", "scf_total_s"), ("JK_s", "fock_or_jk_s"),
                                      ("fit_setup_s", "jk_provider_s"), ("one_e_s", "one_e_s"),
                                      ("all_integral_setup_s", "integral_setup_s"),
                                      ("four_center_after_scf_s", "eri_after_scf_s")):
                require(line[printed] == m[measured], (key, measured))
            for column in ("energy_Eh", "wall_s"):
                require(float(line[column]) == float(m[column]), (key, column))
            series = [float(r["gradient_Eh_bohr"]) for r in all_g
                      if r["method"] == line["method"] and r["cores"] == line["cores"]]
            require(series == vectors[key], key)
    print(f"Verified {len(results)} records and {len(gradients) * 3} Cartesian components.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", nargs=2, type=Path, metavar=("RUNS", "OUTPUT"))
    args = parser.parse_args()
    if args.collect:
        collect(*args.collect)
    else:
        verify(table(HERE / "measurements.csv"), table(HERE / "gradients.csv"))
