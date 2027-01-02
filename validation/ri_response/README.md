# Reproducing the RI-MP2 and double-hybrid checks

**[Results and method settings](../../docs/benchmarks/ri-response.md)** · **[Inputs and geometries](inputs/)**

## Check the archived data

From this directory use Python 3.10 or later. These four commands read the distributed data using only the standard library. They launch no electronic-structure jobs.

```bash
python3 verify.py
python3 force_constants.py
python3 memory_check.py
python3 measure.py
```

| File | What the check uses |
|---|---|
| [energies.csv](energies.csv) | SCF and total energies in Eₕ, frozen pairs, fits, SCF iterations, XC points and signed differences |
| [pairs.csv](pairs.csv) | Independent PySCF opposite- and same-spin pair energies before weighting, together with the actual coefficients |
| [changes.csv](changes.csv) | Differences at a fixed geometry when only the SCF fit, the correlation fit or the spin weights change |
| [components.csv](components.csv) | Four independent displaced energies for every component of every reference gradient, plus the analytical Behemoth result |
| [hessian.csv](hessian.csv) | 144 analytical force constants, positive and negative displaced gradients, actual separations in bohr and retained point counts |
| [memory.csv](memory.csv) and [force_matrices.csv](force_matrices.csv) | Job budgets, peak process RSS in KiB, timings and every unprojected Cartesian Hessian element at both limits |
| [measurements.csv](measurements.csv) and [gradients.csv](gradients.csv) | Native job timers, total energies and Cartesian gradients in atom order for each core count |
| [radical_pyscf.json](radical_pyscf.json) | Five independent fitted UHF calculations for the isoprene–OH doublet, each with conventional and fitted MP2 correlation |

Atom and matrix indices start at one. Gradient components have units of Eₕ/bohr and follow the sign of the energy derivative. Hessians use Eₕ/bohr². All times are seconds. The native output has fewer printed digits than the structured calculation results. Empty timer cells indicate that a measurement does not apply or was unavailable.

## Repeat the Behemoth calculations

The Bash commands below assume Linux with GNU time, `timeout` and `taskset`. Set `BH` to an absolute path to the release executable. Work outside the source tree. Choose eight allowed logical CPU IDs with one per physical core. The first four IDs define the four-core runs and the first ID defines the single-core runs. The example uses the topology of the measurement machine.

```bash
export BH=/path/to/target/release/behemoth
export DATA="$PWD"
export WORK="$(mktemp -d)"
export CORES=0,2,4,6,8,10,12,14
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$WORK"

python3 "$DATA/calculate.py" "$BH" behemoth --mask "$CORES"
python3 "$DATA/calculate.py" "$BH" matrices --mode hessians --mask "$CORES"
python3 "$DATA/memory_check.py" --collect matrices --out matrix-results
RAYON_NUM_THREADS=4 taskset -c "$CORES" python3 "$DATA/force_constants.py" --run "$BH" --raw displaced --out hessian.csv
python3 "$DATA/measure.py" --run "$BH" --mask "$CORES" --raw native --out native-results
```

`calculate.py` and `force_constants.py` use the structured `--json` interface. `measure.py` runs the ordinary command line, one process at a time. It changes only `nproc` and `todo` in the corresponding gradient input. Each process starts in a fresh directory. Times include process startup, basis and grid construction, the reference SCF and all subsequent work. GNU time reports peak process RSS, which includes library allocations. The input's memory setting controls the program's workspace budget. Available memory and the BLAS backend may affect both use of memory and timing.

The job scripts refuse to reuse a run directory. To extract results again without rerunning calculations, omit `--run`, supply the original `--raw` directory and choose a new `--out` path. The default `measure.py` check uses the archived PySCF radical reference. Supply a fresh one with `--independent` if desired.

## Reproduce the independent checks

Use a Python interpreter with PySCF, NumPy and SciPy for the first loop and a Psi4 interpreter for the second. Use the same `WORK`, `DATA` and single-thread BLAS environment. The two programs can live in different environments. No Behemoth orbitals or integrals enter either reference.

```bash
export PYSCF_PYTHON=/path/to/python-with-pyscf
export PSI4_PYTHON=/path/to/python-with-psi4
cd "$WORK"

for input in "$DATA"/inputs/{water,formaldehyde}-b2*-{norijk,rijk}.inp \
             "$DATA"/inputs/{amidogen-u,amidogen-riu,amidogen-b2plyp-norijk}.inp \
             "$DATA"/inputs/water-{pbe0-2,sos0-pbe0-2}-rijk.inp
do
    case_name="$(basename "$input" .inp)"
    "$PYSCF_PYTHON" "$DATA/reference_pyscf.py" "$case_name" --inputs "$DATA/inputs" --out pyscf
done

for input in "$DATA"/inputs/{water,formaldehyde}-b2*-{norijk,rijk}.inp
do
    case_name="$(basename "$input" .inp)"
    "$PSI4_PYTHON" "$DATA/reference_psi4.py" "$case_name" --inputs "$DATA/inputs" --out psi4
done

python3 "$DATA/verify.py" --collect . --out checked
"$PYSCF_PYTHON" "$DATA/radical_pyscf.py" --inputs "$DATA/inputs" --file radical.json
python3 "$DATA/measure.py" --raw native --out radical-check --independent radical.json
```

The PySCF script builds the spin-resolved MP2 pair sums from AO integrals with an independent Cholesky solve of the Coulomb metric. The Psi4 script calls its named double hybrids with density-fitted MP2. Both retain molecular orientation and use the same ångström-to-bohr conversion as the inputs. `verify.py` checks the two fits, core count, geometry, OS and SS contributions where available, derivative sign and every displacement. Each stencil uses fresh SCF solutions at both signs of both step sizes.

The radical check uses PySCF's native UMP2 and DF-UMP2 solvers on the same converged fitted UHF determinant. Removing the SCF fitting provider before conventional MP2 preserves the orbitals and prevents an implicit reuse of its fitting basis in the correlation step. This larger check samples one oxygen coordinate. The NH₂ checks cover all nine coordinates.
