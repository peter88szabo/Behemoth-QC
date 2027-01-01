# Embedding the molecular engine

Add the package as a path dependency with the crate alias `behemoth` as shown in the [README](../README.md). A checkout with the bundled native sources is sufficient. The job API uses native Rust types, so a client can pass coordinates and inspect gradients directly.

`engine::Calculation` covers the core molecular workflow. The command-line program also accepts inputs that require method-specific settings and return types. Use the corresponding Rust modules for those calculations. For example, `correlation::gw`, `correlation::bse`, `correlation::ac` and `correlation::double_hybrid` expose their own options and results. The command line checks for requests that cannot be represented by the common JSON result.

## Read and validate a calculation

```rust
use behemoth::engine::{Calculation, CalculationResult};

fn calculate(input: &str, filename: &std::path::Path)
    -> Result<CalculationResult, Box<dyn std::error::Error>>
{
    let job = Calculation::from_text(input, filename)?;
    job.validate()?;
    Ok(job.run()?)
}
```

`Calculation::from_file(path)` loads a saved input. `from_text` also accepts an unsaved editor buffer. Supply its intended file path so relative XYZ references can be resolved. `validate` performs preflight without running SCF. `run` repeats the checks and returns an error on unsupported requests or nonconvergence.

## Construct a job in memory

Give one atom per line in ångströms. A standard XYZ file with an atom count and a comment line is also accepted.

```rust
use behemoth::engine::{Calculation, Excitations, Method, SpinChannel};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let xyz = "
        O  0.000000  0.000000   0.000000
        H  0.000000  0.000000   0.950000
        H  0.895670  0.000000  -0.316663
    ";
    let mut job = Calculation::new(Method::functional("PBE0")?, "def2-svp", xyz);
    job.control.threads = 2;
    job.control.memory_mb = 2048;
    job.control.verbosity = 0;
    job.excitations = Some(Excitations {
        roots: 3,
        tda: true,
        channel: SpinChannel::Singlet,
        ..Default::default()
    });
    let result = job.run()?;
    for state in result.excitations {
        println!("{} {:.4} eV", state.root, state.energy_ev);
    }
    Ok(())
}
```

Use `behemoth::basis::available()` to list the installed basis sets including [optional fitting data](basis.md). The constant `behemoth::basis::CATALOGUE` contains the embedded subset. Each entry has a name and a `Role`, either `Orbital` or `Auxiliary`. `Method::named_functionals()` lists the named recipes accepted by `Method::functional`. `Method::common_functionals()` keeps the shorter menu with molecular regression data for both spin treatments. Set `job.spin` explicitly when a reference must be restricted, unrestricted or restricted open-shell. Spin multiplicity is an independent setting.

Use `behemoth::engine::VibronicReplay::from_file("bands.vibronic.toml")?.run()?` to [replay an archive](spectroscopy.md#replay-a-saved-spectrum). The library returns an owned `ReplayedSpectrum`. Only the executable writes the spectral tables.

## Result contract

| Field | Interpretation |
|---|---|
| `energy_hartree` | Total molecular energy for the requested state. A vertical spectrum without a target returns the ground-state reference energy here. |
| `reference_energy_hartree` | Reference energy when returned by the solver |
| `geometry.coordinates_bohr` | Cartesian coordinates in input atom order, in bohr |
| `gradient_hartree_per_bohr` | Energy derivative for each atom, with components x, y and z. A physical force has the opposite sign. |
| `hessian_hartree_per_bohr2` | Cartesian Hessian, in the order x₁, y₁, z₁, x₂, y₂, z₂ and so on |
| `hessian_kind` | Analytical or numerical evaluation used |
| `vibrations` | Harmonic frequencies in cm⁻¹, modes, zero-point energy and optional intensities and thermochemistry |
| `excitations` | One-based roots, excitation energies in Hartree and eV, and transition data when available |
| `trajectory` | Accepted geometries and energies |
| `jk_basis` and `correlation_basis` | Reference and perturbative fitting choices |
| `warnings` | Diagnostic messages to display alongside the result |

`Geometry::to_xyz` converts the stored coordinates to angstroms. A missing optional field means the property was not returned. For example, a force constant calculation need not return an energy gradient. A zero transition strength is not proof of a selection rule if the driver does not compute oscillator strengths for the requested channel.

## Low-level ground-state methods

The correlation modules also include `correlation::dy2` for denominator-dressed second-order methods and `correlation::unoslgpt` for geminal perturbation theory using unrestricted natural orbitals. Use their method-specific options. These module entry points do not imply that every job type has a corresponding input token.

For a complex two-component density with a scalar one-electron Hamiltonian, use `hamiltonian::hartree_fock::generalized_hartree_fock` or, with LibXC, `correlation::dft::noncollinear_lda_energy`. Both require exact retained integrals and spherical orbitals. Occupation is one electron per orbital, with only total electron number constrained. Inspect spin and convergence independently. The noncollinear implementation evaluates a pure local functional on the two eigenvalues of the local spin-density matrix. Its tests check invariance under spin rotations and differentiate the XC energy with respect to the density matrix.

## GUI integration

Run `Calculation::run` on a worker thread and return the structured result to the UI thread. A job creates its own Rayon pool. The high-level driver serializes jobs within a process while it changes global BLAS and memory settings. A separate process is appropriate when independent cancellation is essential. The CLI writes named files for trajectories and JSON. Native clients receive the arrays in memory and choose their own file locations.

The package and its Rust API are in the 0.1 series. Pin the version or revision in downstream applications.

## Harmonic optical spectra

Call `Calculation::derivative_plan()` to validate a request and inspect the planned force constants and optical derivatives before solving. The [spectroscopy options](spectroscopy.md) are shared by files and Rust clients. The `CalculationResult.spectroscopy` field owns the two surfaces and the requested spectra. The returned electronic energy in a two-surface job refers to the selected excited state at its final geometry. `initial_transition` holds the selected state at the ground geometry. The top-level `target_root` is the final one-based root after tracking.

```rust
use behemoth::engine::{Calculation, Task, VibrationalAnalysis};

fn bands(path: &std::path::Path) -> Result<f64, Box<dyn std::error::Error>> {
    // Start from a validated TDDFT/TDA input with a selected singlet.
    let mut job = Calculation::from_file(path)?;
    job.task = Task::Vibronic;
    let mut settings = job.spectroscopy_options();
    settings.vibrations = VibrationalAnalysis::Bands;
    settings.herzberg_teller = true;
    job.spectroscopy = Some(settings);
    let result = job.run()?;
    let spectrum = result.spectroscopy.ok_or("no optical result")?;
    let band = spectrum.absorption.ok_or("no absorption band")?;
    let sum = band.sum.ok_or("request a stick spectrum")?;
    Ok(sum.observable)
}
```

Set `SpectroscopyOptions.excited_guess` to an XYZ string, including the atom count and title, for a second geometry. A file input instead accepts the path of a sibling XYZ file. The `normalmode::vibronic` module exposes the overlap, stick, correlation and coherent Raman calculations for applications with their own harmonic surfaces. Electronic structure and file output are separate. A library job does not create XYZ, table or JSON files.
