"""Check frozen-core RI-JK and perturbative correlation derivatives.

The packaged tables retain the energies at all four displacements of each
Cartesian coordinate. Verification needs only Python 3.10+ and its standard
library. To re-extract tables from a fresh run, give --collect WORK --out DIR.
The independent solvers in reference_pyscf.py and reference_psi4.py do not
read any Behemoth output or orbitals.
"""
import argparse
import csv
import json
from math import isclose, isfinite
from pathlib import Path

HERE = Path(__file__).resolve().parent
DH = [f"{mol}-{method}-{jk}" for mol in ("water", "formaldehyde")
      for method in ("b2plyp", "b2gp-plyp") for jk in ("norijk", "rijk")]
RADICAL = ["amidogen-u", "amidogen-riu"]
EXTRA = ["water-pbe0-2-rijk", "water-sos0-pbe0-2-rijk", "amidogen-b2plyp-norijk"]
CASES = {"pyscf": DH + RADICAL + EXTRA, "psi4": DH}
STEP = 0.0002
ANGSTROM_TO_BOHR = 1.8897259886


def require(cond, detail):
    if not cond:
        raise ValueError(f"Check failed for {detail}")


def equal(x, y, detail):
    require(isclose(float(x), float(y), abs_tol=2e-13, rel_tol=2e-13), detail)


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def expected(name):
    """Fixed order, spin and approximation for a case in this validation."""
    mol = name.split("-")[0]
    xyz = (HERE / "inputs" / (mol + ".xyz")).read_text().splitlines()
    atoms = [row.split() for row in xyz[2:] if row.strip()]
    require(len(atoms) == int(xyz[0]), name)
    freeze = sum(s in ("C", "O", "N") for s, *xyz in atoms)
    jk = name.endswith("-rijk") or name in RADICAL
    method = {"amidogen-u": "MP2", "amidogen-riu": "RI-MP2",
              "water-pbe0-2-rijk": "PBE0-2", "water-sos0-pbe0-2-rijk": "SOS0-PBE0-2"}.get(
        name, "B2GP-PLYP" if "-b2gp-" in name else "B2PLYP")
    return atoms, freeze, method, "def2-universal-jkfit" if jk else "", (
        "" if name == "amidogen-u" else "cc-pvdz-rifit")


def collect(work, out):
    """Read CLI JSON and the independently calculated energy stencils."""
    energies, components, pairs = [], [], []
    for code, jobs in CASES.items():
        for name in jobs:
            b = json.loads((work / "behemoth" / name / "run.json").read_text())
            ref = json.loads((work / code / (name + ".json")).read_text())
            cen = ref["results"]["centre"]
            atoms, core, method, jk, aux = expected(name)
            require(b["method"] == method and b["task"] == "Gradient", name)
            require(b["spin"] == ("Unrestricted" if name.startswith("amidogen-") else "Restricted"), name)
            require(b["orbital_basis"] == ["cc-pvdz"] * len(atoms), name)
            require((b["jk_basis"] or "") == jk and (b["correlation_basis"] or "") == aux, name)
            require(b["frozen_occupied_orbitals"] == core == ref.get("frozen", cen.get("frozen")), name)
            require(ref["case"] == name and len(ref["results"]) == 1 + 12 * len(atoms), name)
            if code == "pyscf":
                require(ref["rijk"] == bool(jk), name)
                scale = {"PBE0-2": 0.5, "SOS0-PBE0-2": 2/3, "B2PLYP": 0.27,
                         "B2GP-PLYP": 0.36, "MP2": 1.0, "RI-MP2": 1.0}[method]
                same = 0.0 if method == "SOS0-PBE0-2" else scale
                equal(scale, ref["pt2_scale"], name)
                equal(same, ref.get("same_spin_weight", scale), name)
                pairs.append(dict(case=name, os=cen["os"], ss=cen["ss"],
                                  coef_os=scale, coef_ss=same))
                for geometry in ref["results"].values():
                    equal(geometry["reference"] + scale * geometry["os"] + same * geometry["ss"],
                          geometry["energy"], name)
                if name in DH + EXTRA:
                    require((ref["radial"], ref["angular"]) == (99, 590), name)
            else:
                opts = ref["options"]
                require(opts["scf_type"] == ("df" if jk else "pk"), name)
                require(opts["mp2_type"] == "df" and opts["df_basis_mp2"] == "cc-pvdz-ri", name)
                require(opts.get("df_basis_scf", "") == jk, name)
                require((opts["dft_radial_points"], opts["dft_spherical_points"]) == (99, 590), name)
                equal(cen["energy"] - cen["pt2"], cen["reference"], name)
            require(b["geometry"]["symbols"] == ref["symbols"] == [a[0] for a in atoms], name)
            data = []
            for i, (symbol, *xyz) in enumerate(atoms):
                for a, axis in enumerate("xyz"):
                    for geo in (b["geometry"], ref):
                        equal(geo["coordinates_bohr"][i][a], float(xyz[a]) * ANGSTROM_TO_BOHR, name)
                    values = [ref["results"][f"{i}-{a}-{h}{sign}"]["energy"]
                              for h in (STEP, STEP / 2.) for sign in "+-"]
                    grad = b["gradient_hartree_per_bohr"][i][a]
                    fd = ref["extrapolated"][i][a]
                    data.append(dict(case=name, reference=code, atom=i+1, element=symbol, axis=axis,
                                     step_bohr=STEP, plus_h=values[0], minus_h=values[1],
                                     plus_half_h=values[2], minus_half_h=values[3],
                                     analytical=grad, numerical=fd, difference=grad-fd))
            components.extend(data)
            de = b["energy_hartree"] - cen["energy"]
            ds = b["reference_energy_hartree"] - cen["reference"]
            energies.append(dict(case=name, reference=code, version=ref["version"], method=method,
                                 frozen=core, jk=jk, pt2=aux, scf_cycles=b["scf_cycles"],
                                 grid_points=b["grid_points"] or "", scf=b["reference_energy_hartree"],
                                 total=b["energy_hartree"], other_scf=cen["reference"],
                                 other_total=cen["energy"], delta_scf=ds, delta_pt2=de-ds,
                                 delta_total=de, max_delta_g=max(abs(c["difference"]) for c in data)))
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "energies.csv", energies)
    write_csv(out / "components.csv", components)
    write_csv(out / "pairs.csv", pairs)
    write_csv(out / "changes.csv", differential_checks(energies, components))


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def differential_checks(energies, components):
    """Isolate an approximation from differences of matched calculations.

    Subtract the same two energies and their derivative vectors inside
    each code. The resulting comparison can reveal an error masked by a
    dominant HF/KS contribution in an absolute total. Keep the geometry,
    frozen count, Cartesian ordering and orbital basis fixed. No tolerance
    is imposed on the physical size or sign of the fitting effect.
    """
    lookup = {(r["case"], r["reference"]): r for r in energies}
    out = []
    changes = [("SCF RI-JK", name.replace("-norijk", "-rijk"), name)
               for name in DH if name.endswith("-norijk")]
    changes.extend([("RI correlation", "amidogen-riu", "amidogen-u"),
                    ("OS and SS weights", "water-sos0-pbe0-2-rijk", "water-pbe0-2-rijk")])
    for change, plus, minus in changes:
        for code in CASES:
            if (plus, code) not in lookup:
                continue
            a, b = [lookup[k, code] for k in (plus, minus)]
            de = float(a["total"]) - float(b["total"])
            de2 = float(a["other_total"]) - float(b["other_total"])
            grads = [{(v["atom"], v["element"], v["axis"]): v for v in components
                      if v["case"] == key and v["reference"] == code} for key in (plus, minus)]
            require(grads[0].keys() == grads[1].keys(), (code, change, plus))
            dg = [float(grads[0][q]["analytical"]) - float(grads[1][q]["analytical"])
                  for q in grads[0]]
            ref = [float(grads[0][q]["numerical"]) - float(grads[1][q]["numerical"])
                   for q in grads[0]]
            error = max(abs(x-y) for x, y in zip(dg, ref, strict=True))
            require(abs(de-de2) < 1e-8 and error < 2e-6, (code, plus, de-de2, error))
            row = dict(reference=code, change=change, plus=plus, minus=minus,
                       energy_shift_Eh=de, reference_shift_Eh=de2, shift_error_Eh=de-de2,
                       max_gradient_shift_Eh_bohr=max(map(abs, dg)),
                       max_shift_error_Eh_bohr=error)
            out.append(row)
    require(len(out) == 10, "eight changes of SCF fit and two changes of PT2")
    return out


def verify(folder):
    """Reconstruct finite differences from energies, check coverage and units."""
    summaries = read_csv(folder / "energies.csv")
    components = read_csv(folder / "components.csv")
    weights = read_csv(folder / "pairs.csv")
    by_name = {r["case"]: r for r in weights}
    require(len(weights) == len(by_name) and set(by_name) == set(CASES["pyscf"]),
            "independent spin pair sums")
    pairs = {(k, r) for r, names in CASES.items() for k in names}
    require(len(summaries) == len(pairs) == 21, "21 comparisons")
    checked = 0
    ref_scf, ref_e, analytical = {}, {}, {}
    for entry in summaries:
        name, ref = key = (entry["case"], entry["reference"])
        require(key in pairs, key)
        pairs.remove(key)
        atoms, core, method, jk, aux = expected(name)
        require(entry["method"] == method and int(entry["frozen"]) == core, key)
        require((entry["jk"], entry["pt2"]) == (jk, aux), key)
        require(int(entry["scf_cycles"]) >= 1, key)
        # Behemoth drops points whose partition weight is exactly zero,
        # even when angular pruning is disabled. Compare retained counts
        # to the nominal rule, without counting padding in another code.
        points = int(entry["grid_points"] or 0)
        if name in DH + EXTRA:
            text = (HERE / "inputs" / (name + ".inp")).read_text()
            require(all(line in text for line in ("radial_points = 99",
                    "angular_points = 590", "pruning = none")), key)
            require(0 < points <= 99 * 590 * len(atoms), key)
        else:
            require(points == 0, key)
        if ref == "pyscf":
            split = by_name[name]
            wanted = {"PBE0-2": (0.5, 0.5), "SOS0-PBE0-2": (2/3, 0.0),
                      "B2PLYP": (0.27, 0.27), "B2GP-PLYP": (0.36, 0.36),
                      "RI-MP2": (1.0, 1.0), "MP2": (1.0, 1.0)}[method]
            equal(split["coef_os"], wanted[0], key)
            equal(split["coef_ss"], wanted[1], key)
            corr = wanted[0]*float(split["os"]) + wanted[1]*float(split["ss"])
            equal(entry["other_total"], float(entry["other_scf"]) + corr, key)
        de = float(entry["total"]) - float(entry["other_total"])
        ds = float(entry["scf"]) - float(entry["other_scf"])
        equal(entry["delta_total"], de, key)
        equal(entry["delta_scf"], ds, key)
        equal(entry["delta_pt2"], de - ds, key)
        # Loose regression limits, not estimates of formal method accuracy.
        require(abs(de) < 1e-7 and abs(de - ds) < 1e-8, key)
        equal(entry["scf"], ref_scf.setdefault(name, entry["scf"]), key)
        equal(entry["total"], ref_e.setdefault(name, entry["total"]), key)
        rows = [c for c in components if (c["case"], c["reference"]) == key]
        require(len(rows) == 3 * len(atoms), key)
        expected_rows = {(i, symbol, a) for i, (symbol, *_) in enumerate(atoms, 1) for a in "xyz"}
        errors = []
        for c in rows:
            dim = (int(c["atom"]), c["element"], c["axis"])
            require(dim in expected_rows, (key, dim))
            expected_rows.remove(dim)
            h = float(c["step_bohr"])
            equal(h, STEP, key)
            gh = (float(c["plus_h"]) - float(c["minus_h"])) / (2 * h)
            gh2 = (float(c["plus_half_h"]) - float(c["minus_half_h"])) / h
            fd = (4 * gh2 - gh) / 3.
            equal(c["numerical"], fd, key)
            g = float(c["analytical"])
            equal(analytical.setdefault((name, dim), g), g, key)
            equal(c["difference"], g-fd, key)
            require(all(map(isfinite, (g, gh, gh2, fd))), (key, dim))
            errors.append(abs(g-fd))
        equal(entry["max_delta_g"], max(errors), key)
        require(max(errors) < 2e-6, key)
        checked += len(rows)
        print(f"{ref:6s} {name:33s} dE {de:+.3e}   max |dg| {max(errors):.3e}")
    require(not pairs and len(components) == checked == 213, "complete Cartesian coverage")
    # The PBE0-2 reference is identical in the two methods. Nonzero SS
    # energy makes its removal, and the change to the OS weight, observable.
    plain, sos = "water-pbe0-2-rijk", "water-sos0-pbe0-2-rijk"
    equal(ref_scf[plain], ref_scf[sos], "PBE0-2 reference")
    for spin in ("os", "ss"):
        require(abs(float(by_name[plain][spin])) > 1e-4, spin)
        equal(by_name[plain][spin], by_name[sos][spin], spin)
    # Recover Behemoth's raw spin contributions from two independent
    # coefficient choices. Both calculations had the same SCF orbitals.
    eos = 1.5 * (float(ref_e[sos]) - float(ref_scf[sos]))
    ess = 2 * (float(ref_e[plain]) - float(ref_scf[plain])) - eos
    for part, value in (("os", eos), ("ss", ess)):
        delta = value - float(by_name[plain][part])
        require(abs(delta) < 1e-8, (part, delta))
        print(f"Water {part.upper()} reconstructed pair difference {delta:.3e} Eh")
    for real, expected_row in zip(read_csv(folder / "changes.csv"),
                                  differential_checks(summaries, components), strict=True):
        for field, value in expected_row.items():
            if isinstance(value, str):
                require(real[field] == value, (real["change"], field))
            else:
                equal(real[field], value, (real["change"], field))
    print(f"Verified {len(summaries)} comparisons, {checked} gradient components and 10 changes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path, help="directory with independent raw calculations")
    parser.add_argument("--out", type=Path, help="new directory for the four CSV tables")
    args = parser.parse_args()
    if args.collect is not None:
        if not args.out or args.out.exists():
            parser.error("--collect needs a new, unused --out directory")
        collect(args.collect, args.out)
    verify(args.out or HERE)
