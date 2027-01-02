"""Materialize one saved cc-pVDZ benchmark in a new directory.

This utility only writes the selected input and geometry. It never launches a
chemistry executable. The hashes describe the files actually used in the test.
"""
import argparse
import csv
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent


def payloads(row):
    """Restore run settings and original QuAcK spacing, then verify every byte."""
    for name in ("job.inp", "job.py", "job.options", "job.methods", "mol.xyz"):
        if not row.get(name):
            continue
        template = (HERE / row[name]).read_bytes()
        body = template
        for field in ("threads", "key", "radial", "angular"):
            body = body.replace(("@@" + field + "@@").encode(), row[field].encode())
        if name in ("job.options", "job.methods"):
            for width in (3, 4):
                body = body.replace(f"@@pad{width}@@".encode(), b" " * width)
        # A few original input generators emitted a final empty line.
        # Keep the repository text tidy and reproduce that line for the hash.
        body += b"\n" * int(row.get("extra_lines_" + name) or 0)
        if hashlib.sha256(body).hexdigest() != row["sha256_" + name]:
            raise ValueError(f"{row['id']} failed its {name} checksum")
        if name == "job.py":
            compile(body, name, "exec")
        yield name, body


def load():
    """Index the catalog by the same identifiers used in the data tables."""
    with (HERE / "jobs.csv").open(newline="", encoding="utf-8") as stream:
        return {r["id"]: r for r in csv.DictReader(stream)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify every saved input")
    parser.add_argument("case", nargs="?", help="Print all identifiers if omitted")
    parser.add_argument("directory", nargs="?", type=Path, help="New directory for the files")
    args = parser.parse_args()
    jobs = load()
    if args.check:
        count = sum(len(list(payloads(r))) for r in jobs.values())
        print(f"Verified {count} files in {len(jobs)} cases")
        return
    if args.case is None:
        print("\n".join(sorted(jobs)))
        return
    if args.case not in jobs:
        parser.error("Unknown case. Run without arguments for the list.")
    files = list(payloads(jobs[args.case]))
    path = args.directory or Path(args.case)
    path.mkdir(parents=True, exist_ok=False)
    for name, body in files:
        (path / name).write_bytes(body)
    print(f"Prepared {args.case} in {path}")


if __name__ == "__main__":
    main()
