"""Materialize the cc-pVDZ gradient and displaced energy inputs in a new directory."""
import argparse
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
CATALOG = HERE.parent / "cc_pvdz_20270102"
GEOMETRIES = CATALOG / "geometries"
UNIVERSAL = "def2-universal-jkfit"
MATCHED = "cc-pvdz-ri-jk_mrcc"
STEP = 1.5e-4  # bohr
BOHR = 0.529177210903  # angstrom

# Native reports include the SCF timers. JSON supplies extra digits for
# the displaced energies, the two 8 GiB controls and the smaller systems.
SCALING = {f"{tag}-{n}" for n in (1, 4, 8) for tag in ("mp2jkg", "rimp2jkg")}
NATIVE = SCALING | {"phe-auto", "phe-bare"}
FD = ("mp2jkg-8", "rimp2jkg-8", "phe-auto", "phe-bare")


def cases():
    """Yield input name, geometry, method, workers, memory in MiB and JK basis.

    The two 8g jobs also use an external Linux address-space limit in the
    reported measurements. The program budget alone is not that limit.
    """
    for n in (1, 4, 8):
        yield f"mp2jkg-{n}", "phenylalanine", "HF-RIJK MP2", n, 26702, UNIVERSAL
        yield f"rimp2jkg-{n}", "phenylalanine", "HF-RIJK RI-MP2", n, 22000, UNIVERSAL
    for key, method in (("conv-8g", "MP2"), ("ri-8g", "RI-MP2")):
        yield key, "phenylalanine", f"HF-RIJK {method}", 8, 8192, UNIVERSAL
    for mol, tag, budget in (("acetone", "med", 12000), ("phenylalanine", "phe", 16384)):
        yield f"{tag}-hf-mp2", mol, "HF MP2", 8, budget, ""
        yield f"{tag}-hf-ri", mol, "HF RI-MP2", 8, budget, ""
    for mol, fitted, exact, budget in (
        ("formaldehyde", "auto", "exact", 4096),
        ("acetone", "med-ri", "med-bare", 12000),
        ("phenylalanine", "phe-auto", "phe-bare", 12288),
    ):
        yield fitted, mol, "RKS B2PLYP", 8, budget, MATCHED
        yield exact, mol, "RKS B2PLYP", 8, budget, MATCHED
    yield "rionly", "formaldehyde", "RKS B2PLYP NoRIJK", 8, 4096, ""


def settings(case):
    """Reuse the catalog verbatim for scaling. The other cases use the
    same SCF tolerances and automatic frozen-core rule.
    """
    key, mol, method, workers, budget, jk = case
    if key in SCALING:
        return (CATALOG / "behemoth" / f"phenylalanine-{key}.inp").read_text()
    aux = "auxbasis = cc-pvdz-rifit\n" if method.endswith(" RI-MP2") else ""
    jk_line = f"  jk_basis = {jk}\n" if jk == UNIVERSAL else ""
    section = "\n@double_hybrid\n  aux = none\nend\n" if key.endswith(("exact", "-bare")) else ""
    return f"""# Frozen-core energy and analytical gradient with cc-pVDZ.

nproc = {workers}
memory = {budget}

method = {method}
basis = cc-pVDZ
{aux}todo = Gradient

charge = 0
multi = 1
xyzfile = {mol}.xyz

verbosity = 1

@scf
{jk_line}  max_iterations = 150
  energy_threshold = 1e-10
  density_threshold = 1e-8
end
{section}"""


def displaced(text, sign):
    """Shift the second oxygen's x coordinate by ±0.00015 bohr in Å."""
    lines = text.splitlines()
    atom, x, y, z = lines[3].split()
    if atom != "O" or sign not in (-1, 1):
        raise ValueError("unexpected phenylalanine coordinates or displacement")
    lines[3] = f"O {float(x) + sign * STEP * BOHR:.15f} {y} {z}"
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    target = parser.parse_args().directory
    target.mkdir(parents=True)
    for name in ("formaldehyde.xyz", "phenylalanine.xyz"):
        shutil.copyfile(GEOMETRIES / name, target / name)
    shutil.copyfile(GEOMETRIES / "phenylalanine.xyz", target / "mol.xyz")
    # Keep the same Cartesian axes as the distributed acetone input.
    template = (HERE.parents[1] / "examples/dft/acetone_pbe0.inp").read_text()
    xyz = template.split("xyz = [", 1)[1].split("]", 1)[0].strip().splitlines()
    if len(xyz) != 10:
        raise ValueError("unexpected acetone input")
    (target / "acetone.xyz").write_text(
        "10\nAcetone (angstrom)\n" + "".join(row.strip() + "\n" for row in xyz)
    )
    coords = (target / "phenylalanine.xyz").read_text()
    for label, sign in (("plus", 1), ("minus", -1)):
        (target / f"phenylalanine-{label}.xyz").write_text(displaced(coords, sign))
    for case in cases():
        name = case[0]
        source = settings(case)
        (target / f"{name}.inp").write_text(source)
        if name in FD:
            for label in ("plus", "minus"):
                child = source.replace("todo = Gradient", "todo = Energy")
                child = "# Displaced energy for the oxygen x derivative.\n" + child.split("\n", 1)[1]
                for geom in ("phenylalanine.xyz", "mol.xyz"):
                    child = child.replace(geom, f"phenylalanine-{label}.xyz")
                (target / f"{name}-{label}.inp").write_text(child)


if __name__ == "__main__":
    main()
