<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/behemoth-logo-dark.svg">
    <img src="docs/images/behemoth-logo.svg" alt="Behemoth-QC — Quantum Chemistry" width="480">
  </picture>
</h1>

Behemoth is a Gaussian-basis electronic-structure and molecular-simulation package written in Rust for advancing ground- and excited-state quantum chemistry.


Its scientific focus lies in the development and application of many-body Green’s function methods, response kernels and adiabatic-connection approaches, with particular emphasis on electronic excitations, spectroscopy and photochemistry.

Behemoth began as a simple extended-Hückel semiempirical code. It grew to
include GFN1-xTB, Hartree–Fock, MP2, basic closed-shell LDA/GGA density-functional
theory and RPA. The early code was slow and inefficient. Since 2024, a substantial
revision assisted by artificial intelligence (AI) has made it faster and more
stable, while adding further correlation methods and support for open-shell
systems.

**[Validation and speed tests](docs/benchmarks/README.md)**

**Author:** Peter Szabo

**Affiliations:** KU Leuven and BIRA-IASB, Belgium<br>

**License:** [GPL-3.0-only](LICENSE) 

**Discord:** [Join the Behemoth-QC community](https://discord.gg/ykazEWrdT)

[Methods](#methods) · [Features](#features) · [Installation](#installation) · [First calculation](#first-calculation) · [Example inputs](examples/) · [Input guide](docs/input.md)

## Methods

### Ground-state methods

| Method | Variants and scope | Gradient | Hessian |
|---|---|:---:|:---:|
| [HF](docs/methods/hf.md) | RHF, UHF, high-spin ROHF and HF-3c. [Low-spin ROHF](examples/extended/h2_lowspin_rohf.inp) supports energies only. | ✔ | ✔ |
| [MP2](docs/methods/mp2.md) | MP2, UMP2, RI-MP2 and RI-UMP2 | ✔ | ✔ |
| [CCSD](docs/methods/ccsd-t.md) / [CCSD(T)](docs/methods/ccsd-t.md) | Closed-shell RHF uses four-centre integrals by default. [Cholesky](examples/extended/water_cd_ccsd_t.inp) and [RI](examples/coupled_cluster/water_ri_ccsd_t.inp) are optional. | - | - |
| [UCCSD](docs/methods/uccsd-t.md) / [UCCSD(T)](docs/methods/uccsd-t.md) | UHF or ROHF. **Cholesky and RI only. No conventional four-centre variant.** The default Cholesky threshold (`1e-10`) typically gives energies very close to the four-centre limit. **Check UHF for spin contamination.** | - | - |
| [DFT](docs/methods/dft.md) | RKS and UKS with [functionals grouped by family](docs/methods/dft.md#functional-catalogue), including LDA, GGA, meta-GGA, global hybrids (PBE0, B3LYP) and [range-separated hybrids](examples/dft/range_separated/) (CAM-B3LYP). [ROKS](examples/extended/h2_lowspin_roks.inp) supports energies only. | ✔ | ✔ |
| [Double hybrids](docs/methods/double-hybrids.md) | B2PLYP, B2GP-PLYP, their range-separated variants, DSD and others | ✔ | ✔ |
| [dRPA](docs/methods/drpa.md) | Direct RPA with the plasmon formula. The [ring series](docs/methods/drpa.md#ring-series-controls-in-rpa) gives individual orders at a fixed geometry. | ✔ | - |
| [dRPA-ACFD](docs/methods/drpa-acfd.md) | Direct RPA by integration over imaginary frequencies. [Analytical gradients](examples/gw/water_drpa_acfd_gradient.inp) use the equivalent plasmon formula. | ✔ | - |
| [phRPAx](docs/methods/phrpax.md) | Particle–hole RPA with static exchange, also called RPAx in the literature. Uses the plasmon formula. | - | - |
| [phRPAx-ACFD](docs/methods/phrpax-acfd.md) | Integration over the interaction strength with a Coulomb or [antisymmetrized](examples/gw/water_phrpax_acfd_antisymmetrized.inp) contraction | - | - |
| [Galitskii–Migdal](docs/methods/galitskii-migdal.md) | GalMig-G0Wc with direct RPA screening or [GalMig-phRPAx](examples/gw/water_galmig_phrpax.inp) with static exchange in the screening response | - | - |
| [pCCD](docs/methods/pccd.md) | Pair coupled-cluster doubles with optional orbital optimization | - | - |

**[Frozen core versus all-electron correlation](docs/frozen-core.md)** · How `auto` counts orbitals, [how to unfreeze outer-core electrons](docs/frozen-core.md#unfreeze-outer-core-electrons) and which basis sets to use

**[SCF convergence for difficult HF and DFT calculations](docs/scf.md)** · Initial guesses, level shifting, open-shell solutions and memory limits

---

### Excited-state methods

| Method | Variants and scope | Gradient | Hessian |
|---|---|:---:|:---:|
| [TDDFT](docs/methods/tddft.md) | RKS singlets and triplets or UKS response. Supported LDA, GGA, meta-GGA, global and range-separated hybrid functionals. | ✔ | ✔ |
| [Double-hybrid TDDFT](docs/methods/double-hybrid-tddft.md) | Vertical excitation energies with a perturbative CIS(D) correction | - | - |
| [CIS](docs/methods/cis-tdhf.md) / [TDHF](docs/methods/cis-tdhf.md) | Closed-shell vertical spectra | - | - |
| [Spin-flip CIS](docs/methods/spin-flip-cis.md) | Spin-flip TDA on an open-shell HF reference | - | - |
| [GW](docs/methods/gw.md) | All variants accept neutral molecules with HF or DFT references.<br>G₀W₀, evGW₀ and evGW provide analytical gradients for the ions formed by removing or adding one electron. [qsGW](examples/gw/water_qsgw_bse.inp) has no analytical gradient. | ✔ | - |
| [BSE](docs/methods/bse.md) | Static screening W(0) for singlets and triplets, coupled or TDA.<br>GW variants include G₀W₀, evGW₀, evGW and qsGW.<br>Use [HF](examples/gw/lih_g0w0_bse_tda_gradient.inp), [DFT](examples/gw/water_evgw_bse.inp) or [local-fit MP2](examples/gw/lih_evgw_mp2.inp) as the reference. `@MP2` and qsGW support vertical spectra only. | ✔ | FD |
| [Static cBSE](docs/methods/cbse.md) | Correlation-augmented BSE with restricted PBE or PBE0. [cBSE on qsGW](examples/gw/water_qsgw_cbse.inp) requires fitted integrals and gives vertical spectra only. | ✔ | FD |
| [Dynamical BSE](docs/methods/dynamical-bse.md) | Frequency-dependent correction to vertical excitations | - | - |
| [RPA spectra](docs/methods/rpa-spectra.md) | Direct RPA or [phRPAx](examples/gw/water_phrpax_spectrum.inp) for neutral excitations, with optional TDA | - | - |
| [CC2](docs/methods/cc2.md) | Conventional four-centre integrals or [RI-CC2](examples/excited_states/lih_ri_cc2_gradient.inp) on an RHF reference. Both derivatives are available for the ground state and selected singlet or triplet excited states. | ✔ | ✔ |
| [ADC(2)](docs/methods/adc2.md) | Standard, SCS and SOS, including RI, with the corresponding MP2 ground state | ✔ | ✔ |
| [EOM-CCSD](docs/methods/eom-ccsd.md) | Conventional and RI correlation for singlets and triplets on closed-shell RHF | ✔ | FD |
| [EOM-CCSD\*](docs/methods/eom-ccsd-star.md) | Perturbative triples correction to the excited state | ✔ | FD |
| [sTDA and sTDDFT](docs/methods/simplified-response.md) | Simplified vertical spectra | - | - |

---

### Multireference methods

| Method | Variants and scope | Gradient | Hessian |
|---|---|:---:|:---:|
| [CASCI](docs/methods/casci.md) | Configuration interaction in a fixed active orbital space | - | - |
| [CASSCF](docs/methods/casscf.md) | Orbital optimization, automatic active spaces and [state averaging](examples/multireference/water_sa_casscf.inp) | - | - |
| [NEVPT2](docs/methods/nevpt2.md) | Strongly contracted, partially contracted and quasi-degenerate treatments | - | - |
| [Multireference AC](docs/methods/multireference-ac.md) | AC0, ACn, AC1n and ffAC0 | - | - |

---

### Semiempirical methods

| Method | Variants and scope | Gradient | Hessian |
|---|---|:---:|:---:|
| [GFN1-xTB](docs/methods/gfn1-xtb.md) | Molecular calculations with the built-in valence basis | ✔ | FD |
| [TASI](docs/methods/tasi.md) | Closed-shell molecular calculations with an extended-Hückel Hamiltonian | ✔ | FD |

---

### Choosing a derivative

- `Hessian` and `Freq` use analytical force constants where available. `NumHessian` and `NumFreq` explicitly request gradient differences. A method needs a supported gradient to use this option.
- [MP2 and RI-MP2 gradients](docs/methods/mp2.md#using-an-ri-jk-reference) support conventional and RI-JK references. [Fitted UHF](docs/methods/mp2.md#open-shell-mp2-with-an-ri-jk-reference) also supports UMP2 and RI-UMP2 analytical Hessians and frequencies.
- For TDDFT and [TDA](examples/response/water_tda_pbe0_gradient.inp), the functional, spin, integral treatment and available LibXC derivatives determine [which jobs are supported](docs/validation.md#functional-coverage-for-excitation-energies-and-state-gradients). Double hybrids support [vertical excitations](examples/excited_states/lih_tda_b2plyp_triplet.inp) only.
- Static BSE derivatives require G₀W₀, evGW₀ or evGW on a [supported closed-shell reference](docs/methods.md#surfaces-and-nuclear-derivatives). Select one spin channel and one root with `BSE-full`, `BSE-TDA`, `cBSE-full` or `cBSE-TDA`.
- For vertical BSE on G₀W₀, evGW or qsGW, `@MP2` selects starting orbitals from a local potential fitted to the relaxed MP2 density. See the [BSE reference options](docs/methods.md#bse-and-cbse).

## Features

| Feature | Input or control | What you can calculate |
|---|---|---|
| [Counterpoise correction](docs/counterpoise.md) | `todo = Counterpoise`, `@counterpoise` | Calculate interaction energies with and without the Boys–Bernardi correction for basis set superposition error. [Water dimer input](examples/pt2/water_dimer_counterpoise_mp2.inp) · [Python](python_examples/water_dimer_counterpoise_mp2.py) |
| [Geometry optimization](examples/hf/water_opt.inp) | `Opt`, `Opt Freq` | Find a minimum and optionally check it with harmonic frequencies. |
| [Searches and reaction paths](docs/input.md#tasks) | `ConformerSearch`, `Scan`, `TS`, `IRC`, `RDA`, `NEB` | Search for conformers and transition states, scan coordinates and follow reaction paths. |
| [Vibrations and thermochemistry](examples/dft/force_constants/) | `Hessian`, `Freq` | Cartesian force constants, normal modes, IR intensities where available, zero-point energies and [thermal corrections](docs/input.md#thermochemistry). |
| [Molecular dynamics](examples/dynamics/) | `MD` | Propagate NVE or NVT trajectories with a choice of integrators and thermostats. |
| [Electronic spectra](docs/input.md#electronic-excitations) | `@tddft`, `@bse`, `@cc2`, `@adc2`, `@eom` | Calculate excitation energies and available transition strengths. Select a root to follow a state. |
| [Photochemistry](examples/workflows/) | `Adiabatic` | Vertical gaps at both endpoints and the electronic adiabatic gap in one job. Add `vibrations = zpe` for a harmonic 0–0 energy where supported. |
| [Vibronic spectra](examples/spectroscopy/lih_bands.inp) | `Vibronic`, `Emission` | Absorption and fluorescence bands. `Vibronic` includes Franck–Condon factors, Duschinsky rotation and optional Herzberg–Teller terms. |
| [Spectral replay](docs/spectroscopy.md#replay-a-saved-spectrum) | `*.vibronic.toml` | Recompute band shapes, convergence with vibrational quanta or resonance Raman lines from a saved harmonic calculation. |
| [Raman spectroscopy](docs/spectroscopy.md) | `Raman`, `ResonanceRaman` | Calculate static Raman activities or resonance Raman spectra at selected laser energies. |
| Photophysical kinetics | `*.kinetics.toml` | Propagate populations after a pulse and predict lifetimes and yields from supplied rates. |
| [State crossings](examples/workflows/water_bse_mecp.inp) | `MECI`, `MECP` | Locate same-spin conical intersections with TDDFT or singlet–triplet crossings with static BSE. |
| Orbital analysis | `Population`, `NaturalOrbitals`, `WF2Molden` | Population analysis, natural orbitals and Molden export. |
| [External electric field](docs/electric-field.md) | `electric_field` | Apply a uniform static field to an HF, UHF, RKS or coupled-cluster single point. [Water input](examples/workflows/water_hf_electric_field.inp) |
| [Electric response](examples/gw/water_c6.inp) | `Dipole` or `@bse` settings | Molecular dipoles, static and imaginary-frequency BSE polarizabilities and isotropic C₆ coefficients. |
| [Solvation and embedding](docs/input.md#solvent-and-corrections) | `solvent`, `@qmmm` | C-PCM and COSMO continuum models or explicit solvent in QM/MM calculations. The [external Python driver](src/embedding/wrappers/) returns QM and point-charge gradients. |
| [Electronic transport](docs/tools.md#two-terminal-electronic-transport) | `@negf` or `behemoth model.json` | Two-terminal transmission and current from molecular orbitals or a matrix model. |

For a closed-shell reference, [TDDFT and TDA](docs/spectroscopy.md) support singlet and triplet relaxation, harmonic 0–0 gaps and Franck–Condon probabilities. [Triplet calculations](examples/spectroscopy/formaldehyde_triplet.inp) give spin-free overlaps with zero electric intensity. Resonance Raman uses singlets. Static Raman accepts restricted HF or Kohn–Sham DFT. See the [task guide](docs/input.md#tasks) for method restrictions.

[More examples](examples/extended/) cover constrained DFT, finite electronic temperature, range tuning and Cholesky integrals. See also [effective core potentials](examples/ecp/), [dispersion corrections](examples/dft/dispersion/) and [composite methods](examples/dft/composites/).

## Installation

### Build on Linux

Install a current stable Rust toolchain. On Debian or Ubuntu, run the following commands from the repository root.

```sh
sudo apt install build-essential cmake pkg-config libopenblas-dev libssl-dev python3 perl
cargo build --release --locked
```

The build uses C and C++17 compilers, links against system OpenBLAS and compiles the bundled LibXC and libecpint libraries. The executable embeds the orbital and auxiliary bases and parameter tables.

Optionally, install the command in your home directory.

```sh
cargo install --path . --locked --root "$HOME/.local/behemoth-qc"
"$HOME/.local/behemoth-qc/bin/behemoth" --version
```

The [packaging guide](packaging/README.md) covers the alternative Debian package and portable Linux directory.

### Python installation

The [Python interface](docs/python.md) accepts standard input files, multiline input text and settings passed as Python values. With the native dependencies above and Python development headers installed, run these commands in a virtual environment from the repository root.

```sh
python -m pip install .
python -c 'import behemoth; print(behemoth.__version__)'
```

For prebuilt wheels and local packaging tests, see the
[packaging guide](packaging/README.md#python-wheels). The install commands use
local artifacts. The Python package is prepared separately from the Rust crates.

## First calculation

**[Browse Behemoth input examples](examples/)**

### Energy and dipole of water

From the repository root, check the [water input](examples/hf/water_energy.inp), then run the HF/def2-SVP calculation.

```sh
./target/release/behemoth --check examples/hf/water_energy.inp
./target/release/behemoth --json water.json examples/hf/water_energy.inp
```

The [reference energy](docs/validation.md#workspace-compatibility) is **−75.960756 Eh**. The program reads `water.xyz` from the input directory and writes `water.json` in your working directory. Choose a new output filename for each run.

### Analytical gradient with PBE0

Save this as `water_gradient.inp`. The coordinates are in ångströms.

```text
# Evaluate the PBE0 energy and analytical nuclear gradient of water.

nproc = 2
memory = 2048

method = RKS PBE0
basis = def2-SVP
todo = Gradient

charge = 0
multi = 1
xyz = [
 O    0.000000  0.000000   0.000000
 H    0.000000  0.000000   0.950000
 H    0.895670  0.000000  -0.316663
]
```

```sh
./target/release/behemoth water_gradient.inp
```

To optimize the structure and calculate harmonic frequencies, change the task to `todo = Opt Freq`. Run each optimization in a fresh directory to keep the geometries and trajectory together.

List methods, orbital bases, [fitting sets](docs/basis.md) and named functional recipes. Use `--list xc` to read descriptions grouped by family.

```sh
./target/release/behemoth --list methods
./target/release/behemoth --list basis
./target/release/behemoth --list aux
./target/release/behemoth --list func
./target/release/behemoth --list xc
```

### Python example

**[Browse Python examples and matching command-line inputs](python_examples/README.md)**

Calculate the first five singlet excitation energies of acetone with PBE0/def2-SVP. Coordinates are in ångströms.

```python
import behemoth as bh

result = bh.run(
    nproc=8,
    memory=8000,

    method="RKS PBE0 TDDFT",
    basis="def2-SVP",
    todo="Energy",

    charge=0,
    multi=1,
    xyz="""
    C   0.00000000   0.00000000   0.09952603
    C   0.00000000   1.28064827  -0.69726848
    C   0.00000000  -1.28064827  -0.69726848
    O   0.00000000   0.00000000   1.31378294
    H   0.00000000   2.13623851  -0.02743853
    H   0.00000000  -2.13623851  -0.02743853
    H   0.87875797   1.31458431  -1.34408463
    H  -0.87875797   1.31458431  -1.34408463
    H   0.87875797  -1.31458431  -1.34408463
    H  -0.87875797  -1.31458431  -1.34408463
    """,

    scf={
        "max_iterations": 150,
        "energy_threshold": 1e-10,
        "density_threshold": 1e-8,
    },

    tddft={
        "roots": 5,
    },
)
```

The native report shows the excitation energies and oscillator strengths. The `scf` and `tddft` dictionaries correspond to the `@scf` and `@tddft` blocks in the [matching input](examples/response/acetone_pbe0_tddft.inp).

Use `bh.run_file("water.inp")` to run an existing input. The [Python guide](docs/python.md) covers settings, result fields and convergence failures.

## Use from a Rust application

Add a path dependency to the application's `Cargo.toml`, adjusting the path to the checkout.

```toml
[dependencies]
behemoth = { package = "behemoth-qc", path = "../Behemoth-QC" }
```

```rust
use behemoth::engine::{Calculation, Method, Task};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let xyz = "
        H  0.000  0.000  0.000
        H  0.000  0.000  0.740
    ";
    let mut job = Calculation::new(Method::HartreeFock, "def2-svp", xyz);
    job.task = Task::Gradient;
    job.control.threads = 2;
    let result = job.run()?;
    println!("Energy = {:.12} Eh", result.energy_hartree);
    Ok(())
}
```

See the [library guide](docs/library.md) for running input files, interpreting units and embedding jobs in a GUI.

## Validation

See the [molecular validation guide](docs/validation.md) for the numerical comparisons, test systems, tolerances and limitations. The reference data are included in the Rust package.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=2
cargo test --release --locked --test examples --test transport_cli -- --test-threads=1
cargo test --release --locked --test engine --test cli --test extended_methods --test spectroscopy --test library_molecules --test molecular -- --test-threads=1
cargo test --release --locked --lib -- --test-threads=1
```

The first command validates all shipped inputs and verifies that every file reference resolves inside the example collection. The second runs numerical and command-line checks. The library suite includes more expensive derivative and response tests. Use an optimized build for these.

To solve the shipped inputs, use the slower, opt-in check below. It runs the structured library jobs and the extended command-line jobs, using the thread settings in each input. The `transport_cli` test above checks the matrix example against the analytical transmission.

```sh
cargo test --release --locked --test examples run_shipped_inputs -- --ignored --exact --nocapture
```

## Interface names

| Interface | Name |
|---|---|
| Cargo package | `behemoth-qc` |
| Rust library | `behemoth` |
| Executable built by Cargo | `behemoth` |
| Installed Debian command | `behemoth-qc` |
| Python distribution and import | `behemoth-qc` and `import behemoth` |

The Cargo workspace contains the Rust engine and CLI, the [LibXC and libecpint packages](docs/third-party.md) and the [Python extension](docs/python.md). Rust applications can use the engine directly without linking PyO3.

## License and attribution

Behemoth-QC is distributed under [GPL-3.0-only](LICENSE). The [third-party notices](docs/third-party.md) identify upstream authors and the terms for adapted code, numerical libraries, parameters and basis data.

**Cite Behemoth-QC** using the [software citation](CITATION.cff) or [BibTeX entry](CITATION.bib). Include the version or Git revision and cite the primary papers for the methods, basis sets and libraries you used. Each method guide ends with its references.
