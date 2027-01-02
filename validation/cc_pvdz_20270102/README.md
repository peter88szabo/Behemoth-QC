# Reproduce the cc-pVDZ comparisons

[Validation and speed tests](../../docs/benchmarks/README.md) · [Settings](../../docs/benchmarks/protocol.md) · [Job catalog](jobs.csv)

The catalog contains 151 input cases, including refinement and solver controls. The <code>limit</code> group preserves the exact inputs of interrupted or rejected jobs. Those files are provided to diagnose the limits. They have no final energy or completion time in the benchmark. An identifier in a results table selects the exact job. The same geometry is reused within each system. Each input file has its own SHA-256 digest.

The [MP2 and B2PLYP analytical gradient inputs](../pt2_gradients/README.md) include the displaced-energy checks and the separate 8 GiB runs. The six MP2 gradient scaling jobs reuse the entries in this catalog.

## Prepare one input

From this directory, list the identifiers, verify all inputs and prepare a phenylalanine PBE0 analytical gradient in a **new** directory.

```bash
python3 prepare.py
python3 prepare.py --check
python3 prepare.py phenylalanine-behemoth-pbe0jk-8 pbe0-example
cd pbe0-example
behemoth job.inp
```

The preparation step uses only the Python standard library. It expands the stored templates, checks their hashes and refuses to replace an existing directory. It does not launch a calculation. The molecular coordinates are in `mol.xyz`. The Behemoth executable must be on your path for the last command.

## Program-specific runs

Choose a case with the matching program name. Run the command inside the directory created for that case, with the required package or executable installed.

| Program | Example identifier | Command |
| :--- | :--- | :--- |
| Behemoth | `phenylalanine-behemoth-pbe0jk-8` | `behemoth job.inp` |
| PySCF | `phenylalanine-pyscf-pbe0jk-8` | `python job.py` |
| Psi4 | `phenylalanine-psi4-pbe0jk-8` | `python job.py` |
| QuAcK | `formaldehyde-quack-g0w0` | `python job.py` |

For the phenylalanine PySCF RI-CCSD(T) restart, choose `phenylalanine-pyscf-ricct-8-restarted` and execute `python job.py` twice in the **same** directory. The first call writes `ccsd.npz`. The second uses that checkpoint and verifies the CCSD energy before computing (T). Use a new directory when repeating the complete test.

For QuAcK set `QUACK_ROOT` to the compiled checkout containing `PyDuck.py` and the basis data. Its driver uses `job.options` and `job.methods`. A second run needs a fresh directory. For PySCF and Psi4 choose the matching Python environment. Their templates contain the calls that produced the phase timings.

## Repeating timings

Before launching, use the number of threads in `jobs.csv` and pin to distinct physical cores on your machine. The following example matches the eight-core Behemoth run on the original laptop. Adjust the CPU list for your hardware.

```bash
export RAYON_NUM_THREADS=8
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
taskset --cpu-list 0,2,4,6,8,10,12,14 behemoth job.inp
```

The original benchmark used isolated temporary directories, one launch at a time and the [thread settings](../../docs/benchmarks/protocol.md#software-and-hardware) chosen for each program. Compare total elapsed seconds from process launch until exit. A per-kernel timer has a different scope. Check memory and scratch space before running correlated calculations.

**Geometries** · [Phenylalanine](geometries/phenylalanine.xyz) · [Isoprene–OH](geometries/isoprene-oh.xyz) · [Formaldehyde](geometries/formaldehyde.xyz) · [Water](geometries/water.xyz)
