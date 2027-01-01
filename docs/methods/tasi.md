# TASI

> **Example inputs** &nbsp; **[Water gradient](../../examples/extended/water_tasi_gradient.inp)** · **[Water sTDA](../../examples/extended/water_tasi_stda.inp)**

**[Controls and defaults](#molecular-settings)** · [Periodic controls](#periodic-tasi-controls)

TASI uses a parameterized extended-Hückel Hamiltonian and an internal minimal valence basis. The molecular driver handles closed-shell systems. Use `multi = 1` and omit the Gaussian `basis` field. Check that the selected parameter set covers all elements in the molecule.

| Task | Available calculation |
|---|---|
| Single point and geometry | Energy, analytical gradient and minimum optimization |
| Harmonic analysis | Hessian and frequencies by numerical differentiation of analytical gradients |
| Dynamics | Ground-state NVE and NVT trajectories |
| Excitations | [sTDA](simplified-response.md) vertical spectrum using TASI orbitals |

## Ground-state water calculation

```text
# Compute the TASI energy and analytical nuclear gradient.

nproc = 2
memory = 2048

method = TASI
todo = Gradient

charge = 0
multi = 1
xyz = [
  O 0.000000 0.000000 0.000000
  H 0.000000 0.000000 0.950000
  H 0.895670 0.000000 -0.316663
]
```

Use `todo = Opt` to relax the geometry. For force constants at the resulting minimum use `todo = Opt Freq`. TASI uses its own parameter set. To select a different parameter file from the command line use `--tasi-params FILE`. [GFN1-xTB](gfn1-xtb.md) parameter overrides do not apply.

## Simplified spectrum

```text
# Use TASI orbitals as the reference for three sTDA roots.

nproc = 2
memory = 2048

method = TASI sTDA

charge = 0
multi = 1
xyz = [
  O 0.000000 0.000000 0.000000
  H 0.000000 0.000000 0.950000
  H 0.895670 0.000000 -0.316663
]

@stda
  roots = 3
end
```

The `roots` setting in `@stda` limits the number of excited states. The ground-state gradient is independent of this spectrum. TASI does not provide general orbital-property analysis or excited-state nuclear derivatives.

For crystals, see the [periodic input and command-line settings](#periodic-tasi-controls).

## Molecular settings

Molecular TASI diagonalizes a generalized eigenvalue problem directly. There is no iterative electronic density to converge. To change the Hamiltonian, choose a parameter file explicitly and record it with the calculation.

| Setting | Default | What it controls |
|---|---|---|
| `multi` | `1` | The molecular implementation requires a closed shell. |
| `--tasi-params FILE` | [Bundled parameter set](../../parameters/tasi_chonclsf_parameters.json) | Command-line override for the model parameters. Files ending in `.json` use JSON. Other files use the text format. |
| `@stda` → `roots` | `5` | Number of low excitations requested for `TASI sTDA`. |
| `@stda` → `emax` | `10` eV | Energy range for selecting the response configurations. Increase to test whether a band is sensitive to the selected space. |

## Periodic TASI controls

Supplying a cell selects periodic TASI. Without a cell the calculation is molecular. Write the input keys at the top level, except for the electronic temperature in `@scf`.

| Input key | Command-line flag | Default | What it controls |
|---|---|---|---|
| `lattice` | `--lattice` | No cell | Three comma-separated lengths for an orthorhombic cell or nine components for three lattice vectors in row order. |
| `lattice_units` | `--lattice-units` | `angstrom` | Unit for cell vectors and explicitly supplied real-space cutoffs. Choose `bohr` to enter atomic units. |
| `kmesh` | `--kmesh` | `1,1,1` | Gamma-centred sampling. A single integer applies in all three directions. Increase the mesh until energy differences and forces converge, especially for small gaps. |
| `periodic_overlap_cutoff` | `--periodic-overlap-cutoff` | 20 bohr | Maximum image distance for orbital overlap. Increase to test the real-space truncation. |
| `periodic_repulsion_cutoff` | `--periodic-repulsion-cutoff` | 20 bohr | Maximum image distance for short-range repulsion. |
| `periodic_dispersion_cutoff` | `--periodic-dispersion-cutoff` | 60 bohr | Range of the periodic dispersion sum. Check this separately because dispersion decays more slowly. |
| `@scf` → `electronic_temperature` | `--elec-temp` | `300` K | Fermi occupation temperature. With smearing the differentiated energy is the electronic free energy. Use `0` to remove smearing. |
| `relax` | `--relax` | `both` | For `--opt`, relax atoms and cell together or restrict the changes to `atoms` or `cell`. |
| `pressure` | `--pressure` | `0` GPa | Applied pressure for cell relaxation. A nonzero pressure adds the pressure–volume contribution to the quantity minimized. |

The periodic driver reports energies, forces and stress per unit cell. Molecular frequencies and molecular dynamics are separate workflows.

## References

- **Extended Hückel theory** · R. Hoffmann, [An Extended Hückel Theory. I. Hydrocarbons](https://doi.org/10.1063/1.1734456), *J. Chem. Phys.* **39**, 1397–1412 (1963).
- **Scaled effective one-electron Hamiltonian and parameters** · Gy. Tasi and F. Mizukami, [Scaled Effective One-Electron Method Based on G2 Theory: Results for Aliphatic Alkane Molecules](https://doi.org/10.1021/ci980001z), *J. Chem. Inf. Comput. Sci.* **38**, 632–638 (1998).

---

[All methods](../../README.md#methods) · [Input guide](../input.md) · [Basis sets](../basis.md)
