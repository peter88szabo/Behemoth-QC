# Transport and optional tools

## Two-terminal electronic transport

Run both kinds of transport calculation with the main executable. Cargo installs `behemoth`. The Debian package and portable Linux archive use `behemoth-qc`.

| Input | Command with a Cargo installation | What the program does |
|---|---|---|
| Molecular geometry and `@negf` controls | `behemoth junction.inp` | Build the electronic structure and use the contacts defined in the input. |
| Hamiltonian, overlap and contacts in JSON | `behemoth model.json` | Evaluate the supplied matrices directly, skipping SCF. |

### Matrix model

The matrix calculation writes one JSON result to standard output. To save it, redirect the output to a different file. From a source checkout, run

```sh
cargo build --release --locked --bin behemoth
./target/release/behemoth examples/transport/resonant_level.json > transmission.json
```

The [single-level example](../examples/transport/resonant_level.json) has a resonance at zero energy. With lead broadenings of 0.08 and 0.02 eV its elastic transmission per spin is

$$
T(E)=\frac{0.08\times0.02}{E^2+(0.10/2)^2}.
$$

The zero-energy transmission is 0.64 in either direction. This gives a check on the broadening and spin conventions.

### Molecular junction

For an XYZ geometry and a Gaussian basis, put the contacts, chemical potential, temperature, biases and quadrature controls in the `@negf` section of a molecular input. Run the frozen H₂ example from the same checkout with

```sh
./target/release/behemoth examples/transport/h2_frozen_transport.inp
```

| Molecular input | Purpose |
|---|---|
| [H₂ with a frozen HF Hamiltonian](../examples/transport/h2_frozen_transport.inp) | Compute the current without updating the electron density in the junction |
| [Self-consistent H₂](../examples/transport/h2_self_consistent_transport.inp) | Update the density and electrostatic potential at each bias |
| [H₂ with GW self-energies](../examples/transport/h2_gw_transport.inp) | Iterate the interacting transport equations and inspect the convergence and spectral sum checks |

Atom numbers in the input refer to the order in the geometry. Write a separate output file for each calculation. The examples demonstrate a small junction with idealized contacts. Check the energy window, spacing, broadening, bias dependence and continuity of the current before interpreting calculated transport.

## Optional Python module

Use the [Python calculation guide](python.md) to submit native inputs, set method controls and read results. For GFN1-xTB, the package also offers the five direct functions below. Build the extension from the workspace root
in a virtual environment with the [native prerequisites](../README.md#build-on-linux)
and Python development headers available.

```sh
python -m pip install .
```

For an editable development install, install maturin and run
`maturin develop --release --locked` from the same directory.
See [wheel builds and checks](../packaging/README.md#python-wheels).

Use one line per atom with coordinates in ångströms. You can also pass the contents of a standard XYZ file, including its atom count and comment line.

```python
import behemoth

xyz = """
H  0.000  0.000  0.000
H  0.000  0.000  0.740
"""

energy, gradient = behemoth.xtb_gradient(xyz)
print(energy, gradient)
```

| Call | Return values |
|---|---|
| `xtb_energy` | Internal energy in hartree |
| `xtb_gradient` | Variational energy in hartree and one Cartesian gradient triple per atom in hartree/bohr |
| `xtb_optimize` | Energy, convergence flag, cycle count and final labeled coordinates in ångström |
| `xtb_finite_field_polarizability` | Isotropic polarizability, Cartesian tensor, principal values and an optional atom-based estimate |
| `xtb_finite_field_dipole` | Components in atomic units and debye followed by the two magnitudes |

With fractional occupations, `xtb_gradient` returns the electronic free energy $F = U - TS$ together with its derivative. `xtb_energy` returns the internal energy $U$. To check a gradient by finite differences, use the first value returned by `xtb_gradient` at both displaced geometries. When the entropy contribution vanishes the energies coincide.

The default is neutral and singlet. Set `charge`, `multiplicity` and, if necessary, `spinpol`. The recognized spin options include `rhf`, `rohf`, `uhf` and `total-charge-uhf`. The finite-field step `delta_field` defaults to 0.002 atomic units. The tensor uses separate positive and negative fields along each axis and retains the raw Cartesian derivatives. Check the two off-diagonal entries independently and test the field size. If electronic convergence dominates the difference, a smaller step can amplify it. See [the water check](validation.md#finite-field-properties). For geometry optimization check the convergence flag before using the coordinates.

## Command-line utilities for parameter work

The `tools` feature builds separate programs from the source distribution. The Linux packages include chemistry and transport in one program. To run a TASI single point, use

```sh
cargo build --release --locked --features tools --bin tasi_single_point
./target/release/tasi_single_point --xyz examples/hf/water.xyz
```

`--tasi-params` accepts a JSON or text parameter file. By default the program uses the embedded TASI parameters.

### Historical TASI baselines

The eight CHONClSF snapshots in `parameters/` reproduce earlier fitting stages. Each filename is `tasi_chonclsf_parameters_` followed by the suffix below and `.json`. The production calculation continues to use `tasi_chonclsf_parameters.json`.

| Suffix | Fitting stage |
|---|---|
| `eval311_best` | Default baseline for `tasi_w4_bh9_geometry_fit` |
| `zeta_basis_eval325_best` | Default baseline for `tasi_w4_bh9_parameter_fit` |
| `stage2_fixed_basis_start` | Start of the fixed-basis fit |
| `stage4_geometry_eval3000_best` | Geometry fit |
| `stage4_low_atom_force_eval2093_best` | Reduced atomization weight and force targets |
| `stage5_force_priority_best_objective_eval1000` | Force-priority stage |
| `pre_force_priority_best_objective` | Before the force-priority stage |
| `noatom_bh_re_force_eval500_best` | Barrier, reaction energy and force targets |

When keeping training data in a separate workspace, point `TASI_BASE_PARAMS` at the desired snapshot. From the source root, for example, set

```sh
export TASI_BASE_PARAMS="$PWD/parameters/tasi_chonclsf_parameters_eval311_best.json"
```

This setting selects the starting parameters for a fit. The fitting data, manifests and external training tools are separate inputs.

The dispersion generator needs the expanded GFN1 data, including all D3 reference tables. Run it from the source directory with a fresh output filename.

```sh
./target/release/generate_gfn1_baked_params parameters/xtb/gfn1_behemoth_expanded.json generated_gfn1.rs
cmp generated_gfn1.rs src/hamiltonian/xtb_hamiltonian/gfn1_baked_params.rs
```

### External fitting datasets

Training a model requires a separate prepared working directory. Supply `BEHEMOTH_FIT_ROOT` explicitly when using any of the three fitting programs. The fit root holds the input data, parameter baselines, trusted data preparation scripts and the output directories. Use your own licensed copies of the benchmark data. These data and runner scripts are separate from the molecular input examples.

| Program | Expected paths below the fit root |
|---|---|
| `tasi_w4_bh9_parameter_fit`, `tasi_w4_bh9_geometry_fit` | The TASI manifests and preparation script described below, plus `paramfit/tasi_w4_11_bh9/scripts/run_tasi_single_points.py` and the selected parameter baselines. Geometry fits additionally use baseline structural data. |
| `bh9_cho_parameter_fit` | `validation/KineticsCHO_parameterfit/` with `manifests/bh9_cho_cases.json`, `fit_active_parameters_cho_stage1.json`, `results/single_point_energies.jsonl` and `scripts/run_behemoth_single_points.py` |

The two TASI tools look for the dataset under `paramfit/tasi_w4_11_bh9/`.
Set `TASI_MANIFEST_ROOT` to reuse a separate dataset directory, either as an
absolute path or relative to `BEHEMOTH_FIT_ROOT`. The dataset directory
contains `manifests/w4_11_atomization_cases.json`,
`manifests/bh9_chonclsf_cases.json` and `manifests/single_point_jobs.csv`.
If a manifest is missing, the tools run `scripts/prepare_manifests.py`
from that dataset. Relative XYZ paths in the geometry jobs and the default
`results/xtb_baseline_single_point_energies.jsonl` use the same directory.

By default the tools look for parameter data under `parameters/` and executables under `target/release/` in the fitting workspace. Check each program's options and input paths before starting a fit. The TASI drivers accept executable overrides via `TASI_BIN` and `BEHEMOTH_BIN`.
