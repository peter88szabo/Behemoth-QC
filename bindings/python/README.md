# Behemoth-QC for Python

This package exposes five GFN1-xTB calculations through the same Rust engine as
the Behemoth-QC CLI. It accepts XYZ text in ångström and embeds the standard
GFN1-xTB parameters. The Python distribution is named `behemoth-qc`. Import it
as `behemoth`.

```python
import behemoth

xyz = """
H  0.000  0.000  0.000
H  0.000  0.000  0.740
"""

energy, gradient = behemoth.xtb_gradient(xyz)
print(energy, gradient)
```

| Call | Output |
|---|---|
| `xtb_energy` | Total energy in hartree |
| `xtb_gradient` | Energy and atomic gradients in hartree/bohr |
| `xtb_optimize` | Energy, convergence flag, cycle count and final labelled coordinates in ångström |
| `xtb_finite_field_polarizability` | Isotropic value, Cartesian tensor, principal values and an optional atom-based estimate |
| `xtb_finite_field_dipole` | Components in atomic units and debye followed by the two magnitudes |

The default is a neutral singlet. For each function, pass `charge`,
`multiplicity` and optionally `spinpol` (`rhf`, `rohf`, `uhf` or
`total-charge-uhf`). Check the convergence flag before using an optimized
structure. The finite-field step `delta_field` defaults to 0.002 atomic units.

Install a matching wheel with `python -m pip install path/to/wheel.whl`.
Building from source requires the Behemoth-QC Rust workspace, native build
dependencies and maturin. The Python build starts at the repository root
with `python -m pip install .`. The library and CLI also expose methods
beyond this Python API.
