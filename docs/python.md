# Running Behemoth from Python

**[Python examples and matching inputs](../python_examples/README.md)** · [Native inputs](../examples) · [Methods and capabilities](../README.md#methods) · [Building a wheel](../packaging/README.md#python-wheels) · [GFN1-xTB functions](methods/gfn1-xtb.md#python-interface)

The distribution is called `behemoth-qc`. Import it as `behemoth`. The wheel includes the native calculation driver. You can run an existing input unchanged, write it as multiline text or build it from Python values. All three routes use the same Rust parser, method defaults, derivative selection and numerical routines as the executable. Available methods depend on the features built into the installed extension. Methods that use external programs still need those programs.

## Installation

**Local source** · Install the [native prerequisites](../README.md#build-on-linux) and Python development headers, then run the following command from the repository root in a virtual environment.

```sh
python -m pip install .
```

## Start with an input file

From a checkout, use the same [water HF input](../examples/hf/water_energy.inp) as the command line. The first call validates the input without starting SCF. The second runs the calculation.

```python
import behemoth as bh

path = "examples/hf/water_energy.inp"
print(bh.check_file(path).stdout)
water = bh.run_file(path, workdir="runs/water")
energy = water["energy_hartree"]
```

`run`, `run_file` and `run_args` print the native Behemoth output as the job runs. The report already includes the SCF iterations, energy and timings. Printing `water.stdout` would repeat it. The call also keeps the unrounded energy in `water["energy_hartree"]`.

For a batch job, use `water = bh.run_file(path, stream=False)` to capture both output streams silently. You can save the report with `Path("water.out").write_text(water.stdout, encoding="utf-8")` after importing `Path` from `pathlib`.

Pass a file path to `run_file` or `check_file`. An `xyzfile` next to the input stays accessible when you select a different output directory. You can also use `.kinetics.toml` and `.vibronic.toml` files. For a matrix transport model, use `run_file("model.json")` directly. This JSON workflow has no separate preflight.

## Run a calculation from settings

Here `scf` controls convergence and the integral algorithm. It becomes an `@scf` block. The following H₂ case gives approximately −1.1167593103 hartree. The two gradients along the bond have opposite signs.

```python
import behemoth as bh

h2 = dict(
    nproc=2, memory=1024,
    method="HF", basis="sto-3g", todo="Gradient",
    charge=0, multi=1,
    xyz="""
    H  0.000  0.000  0.000
    H  0.000  0.000  0.740
    """,
    scf={"direct_scf": True, "max_iterations": 150},
)

print(bh.make_input(**h2))
bh.check(h2)
result = bh.run(h2, workdir="runs/h2-gradient")
print(result["energy_hartree"])
print(result["gradient_hartree_per_bohr"])
```

`run(h2)` and `run(**h2)` are equivalent. For a sequence of tasks, pass the usual space-separated `todo` value or a list of tokens. This optimization computes a Hessian at the optimized geometry and analyses the vibrational modes.

```python
optimized = bh.run(dict(h2, todo=["Opt", "Freq"]), workdir="runs/h2-opt")
print(optimized["vibrations"]["frequencies_cm1"])
print(optimized.files)
```

Choose a fresh output directory for each optimization. Native checks protect existing output files. A second run targeting the same files can therefore fail.

## Choose a method and adjust its controls

For water, request two PBE0 singlets in the Tamm–Dancoff approximation. The small basis is useful for checking the interface. Use a basis appropriate to the target states for scientific work.

```python
import behemoth as bh

system = dict(
    nproc=2, memory=1024, basis="sto-3g",
    charge=0, multi=1,
    xyz="""
    O  0.0000   0.0000  0.0000
    H  0.0000   0.7570  0.5860
    H  0.0000  -0.7570  0.5860
    """,
)

tda = bh.run(**system, method="RKS PBE0 NoRIJK", todo="TDA",
             tddft={"roots": 2}, workdir="runs/water-tda")
for state in tda["excitations"]:
    print(state["energy_ev"])
```

Use the same geometry to request two roots per spin channel with BSE@G₀W₀@HF. Identify each transition by spin and root when the two channels are interleaved in energy.

```python
bse = bh.run(**system, method="HF G0W0 BSE",
             bse={"roots": 2, "spin": "both"}, workdir="runs/water-bse")
for state in bse["excitations"]:
    print(state["spin"], state["root"], state["energy_ev"])
print(bse["quasiparticles"]["restricted"]["energies_hartree"])
```

For the supported reference choices and method-specific defaults, see [HF](methods/hf.md), [DFT](methods/dft.md), [TDDFT and TDA](methods/tddft.md), [GW](methods/gw.md) and [BSE](methods/bse.md). The installed driver can also list its own controls and parameter names.

```python
print(bh.input_help("scf"))
print(bh.catalog("methods"))
print(bh.catalog("func"))
print(bh.catalog("basis"))
print(bh.catalog("aux"))
```

| Python input | Native meaning |
|---|---|
| `nproc=2, memory=1024` | Per-calculation processor count and native memory budget in MiB |
| `method=["HF", "CASCI[2e,2o]"]` | Method tokens separated by spaces |
| `todo=["Opt", "Freq"]` | Tasks in the requested order |
| `xyz` as multiline text | Cartesian coordinates in ångström, optionally with atom count and comment |
| `xyz=[("H", 0, 0, 0), ("H", 0, 0, 0.74)]` | One Cartesian row per atom |
| `xyzfile=path` | Read a separate XYZ file |
| `scf={"guess": "sad", "level_shift": 0.2}` | Two entries in `@scf` |
| `blocks={"@casscf": {"weights": [0.5, 0.5], "spin_shift": 0.2}}` | A named block with comma-separated weights and a spin penalty |
| `**{"basis[1]": "6-31g"}` | An indexed native keyword |
| `True`, `False` | Native `true`, `false` |

`make_input` formats the input. Use `check` to validate it. Python adds no convergence thresholds or frozen-core overrides. For a value with special separators, pass the exact native value as a string. For directives spanning multiple lines or repeated sections, supply the whole input as text.

## Run ordinary input text

```python
import behemoth as bh

job = """
# Calculate two active-space electrons in two orbitals.

nproc = 2
memory = 1024

method = HF CASCI[2e,2o]
basis = sto-3g

charge = 0
multi = 1
xyz = [
  H  0.000  0.000  0.000
  H  0.000  0.000  0.740848
]
"""
bh.check(job)
print(bh.run(job)["casci"]["state_energies_hartree"])
```

You can archive the exact input generated from a dictionary with `Path("job.inp").write_text(bh.make_input(**h2), encoding="utf-8")` after importing `Path` from `pathlib`. Supply either complete input text or settings in a single call.

## Read the result

A successful call returns a `Result`. Use `print(result)` for a short summary, `list(result)` for the available fields and `result.data` for the dictionary. The native driver supplies numerical values before rounding the printed report. Each method supplies its own fields. Some diagnostics and large datasets are available only in the report or output files.

| Field or attribute | Meaning |
|---|---|
| `result["energy_hartree"]` | Total energy when the driver reports a single total |
| `result["energies_hartree"]` | Totals keyed by method. For a spectrum or active-space calculation this may contain only the underlying reference energy. |
| `result["gradient_hartree_per_bohr"]` | Energy derivatives in atom order, with x, y and z per atom. Negate them to obtain forces. |
| `result["hessian_hartree_per_bohr2"]` | Cartesian second derivatives |
| `result["vibrations"]["frequencies_cm1"]` | Vibrational wavenumbers in cm⁻¹ |
| `result["excitations"]` | Electronic roots. Inspect each entry for energies and optional oscillator strengths. |
| `result["quasiparticles"]` | GW levels in the computed orbital window, grouped by spin channel |
| `result.stdout`, `result.stderr` | Native report and diagnostic messages |
| `result.driver`, `result.check_only` | Dispatch path and preflight flag |
| `result.workdir`, `result.files` | Working directory and its new or changed top-level entries, as paths |

A [counterpoise job](counterpoise.md) stores complex and interaction energies under `result["counterpoise"]`, grouped by method. The signed basis set superposition error is the uncorrected interaction energy minus the corrected one. A `scan` returns the point index, requested and reached coordinates (ångström or degrees), status and energies at every attempted point. Check each status before fitting a potential.

The `thermal_ks`, `constrained_dft` and `omega_tuning` entries also give direct access to the corresponding JSON traces. Other drivers can return records such as `casscf`, `nevpt2`, `ring_series`, `dynamics`, `kinetics` or `spectroscopy`. The complete report remains available even when a particular table has no dictionary representation. Preserve the output files if you need trajectories, spectra or other arrays written to disk.

## Directories, limits and failure handling

Each job runs in a fresh Python process using the extension from the installed package. It uses no shell and requires no separate Behemoth executable. The calling interpreter keeps its working directory and thread settings. Account for the sum of `nproc` and memory budgets when running several jobs concurrently.

By default, `workdir` is the current directory. For text and keyword input, the driver reads a temporary file inside `workdir`, so relative paths start there. For existing files, native input-relative and explicit output paths still apply. The files list covers only the top level of `workdir`. A directory entry can contain additional files. Use a separate directory per calculation to avoid mixing outputs.

Pass `timeout` in seconds. A failed native calculation raises `CalculationError`, preserving the output and any partial files. A timeout sets `returncode` to `None`. A missing input file raises `FileNotFoundError`. Invalid Python arguments can raise `TypeError` or `ValueError` before launch. Preflight checks input compatibility. Actual convergence depends on the system.

```python
try:
    result = bh.run(h2, workdir="runs/check-gradient", timeout=120)
except bh.CalculationError as error:
    print(error.returncode, error.files)
    raise
```

For flags that are more convenient in command-line form, `bh.run_args(["--list", "xc"])` passes an argument list directly to the same dispatcher. Omit the executable name. The driver resolves relative argument paths from `workdir`.
