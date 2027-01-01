# Behemoth-QC for Python

Run a Behemoth input file or describe the calculation with Python values. The package includes the Rust driver for electronic structure, excited states, geometry optimization and spectroscopy. It works without a separate command-line installation.

## First calculation

```python
import behemoth as bh

job = dict(
    nproc=2, memory=1024,
    method="HF", basis="sto-3g", todo="Gradient",
    charge=0, multi=1,
    xyz="""
    H  0.000  0.000  0.000
    H  0.000  0.000  0.740
    """,
    scf={"direct_scf": True, "max_iterations": 150},
)

print(bh.make_input(**job))
bh.check(job)
result = bh.run(job)
print(result["energy_hartree"])
print(result["gradient_hartree_per_bohr"])
```

This geometry uses ångströms. The HF energy should be about −1.1167593103 hartree. A nested dictionary such as `scf` controls the corresponding input block. Set `todo=["Opt", "Freq"]` to optimize and compute harmonic frequencies in the same job. Give each job that writes files a separate working directory.

## Use existing inputs

```python
import behemoth as bh

bh.check_file("water.inp")
water = bh.run_file("water.inp", workdir="runs/water")
print(water.stdout)
print(list(water))
print(water.files)
```

`bh.run` also accepts complete multiline input text. The installed engine lists available methods with `bh.catalog("methods")` and explains SCF controls with `bh.input_help("scf")`. Use the [Python guide](https://github.com/peter88szabo/Behemoth-QC/blob/master/docs/python.md) for calculation settings, examples, result fields and error handling. The five [GFN1-xTB convenience functions](https://github.com/peter88szabo/Behemoth-QC/blob/master/docs/methods/gfn1-xtb.md#python-interface) remain available.

## Install locally

Use a virtual environment and a wheel matching your operating system and CPU. Run `python -m pip install path/to/wheel.whl` with the actual wheel path. For a source install run `python -m pip install .` in the workspace root after installing the [native prerequisites](https://github.com/peter88szabo/Behemoth-QC#build-on-linux) and Python development headers. The distribution is named `behemoth-qc` and the import is `behemoth`.
