# Harmonic spectroscopy

For the jobs in the table, use `behemoth --check INPUT.inp` to see the optical derivative plan without starting SCF. The same plan appears before the calculation. The default uses analytical ground- and excited-state force constants where available. When the analytical formula is unavailable, the job identifies the numerical fallback. Failure of an available analytical solver stops the job.

Run each calculation in a fresh directory. The executable creates tables and XYZ geometries there, and rejects existing output paths. The original XYZ and any second geometry are read relative to the input file. A library call returns the same quantities in memory.

| Input job | Surfaces | Result | Example |
|---|---|---|---|
| `todo = Adiabatic` | Ground and selected singlet or triplet | Vertical gaps at both geometries and the adiabatic electronic gap | [LiH, PBE0 TDA with RI-JK](../examples/spectroscopy/lih_adiabatic.inp) |
| `todo = Adiabatic` with `vibrations = zpe` in `@adiabatic` | Both | Also frequencies, zero-point energies and the harmonic 0–0 transition | Add the setting to the LiH job |
| `todo = Vibronic` | Both | Also mode mixing, Franck–Condon absorption and emission bands, optional Herzberg–Teller terms | [LiH, PBE0 TDA](../examples/spectroscopy/lih_bands.inp) |
| `todo = Raman` | Ground | Normal modes and static Placzek Raman activities | [Water, HF](../examples/spectroscopy/water_static_raman.inp) |
| `todo = ResonanceRaman` | Both | Vibronic bands and a one-state resonance Raman spectrum at each specified laser energy | [LiH, PBE0 TDDFT with thermal profiles](../examples/spectroscopy/lih_resonance_raman.inp) |

Use the default LibXC build for the two-surface harmonic jobs. They require a restricted, closed-shell gas-phase Kohn–Sham reference, TDDFT or TDA, and a functional with implemented selected-state gradients. Ground-state double hybrids cannot be used here. The static Raman task accepts closed-shell HF or ordinary restricted Kohn–Sham DFT without an excited-state keyword. Verify spin, basis, grid and fitting treatment in the result. In particular, `NoRIJK` uses conventional Coulomb and exchange integrals. Specify `jk_basis` in `@scf` to reproduce a particular RI-JK calculation.

### Triplet energies and spin-free overlaps

Start with [formaldehyde using TDDFT](../examples/spectroscopy/formaldehyde_triplet.inp) or [HNO using TDA](../examples/spectroscopy/hno_triplet_tda.inp). Keep `multi = 1` for the closed-shell ground reference. Select `spin = triplet` in `@tddft` and choose the root within that spin channel. Formaldehyde uses a [pyramidal excited-state guess](../examples/spectroscopy/formaldehyde_triplet_guess.xyz) to allow relaxation out of the plane. Keep this file beside the input.

| Desired result | Settings |
|---|---|
| Relaxation and the electronic gap | `todo = Adiabatic`, no `@vibronic` section |
| Harmonic 0–0 gap | Also set `vibrations = zpe` in `@adiabatic` |
| Mode mixing and overlap probabilities in both directions | `todo = Vibronic` with the default `solver = sticks` |

For the first triplet the adiabatic gap is E(T₁, R₁) − E(S₀, R₀). The harmonic origin adds ZPE(T₁) − ZPE(S₀), using the frequencies of each relaxed well. Check both Hessians for imaginary modes. An unstable response or an imaginary vibrational mode calls for checking the electronic root and the geometry. The calculation never switches to TDA on its own.

Read `FC_probability` to measure the squared nuclear overlap. The spin-free electric dipole cannot connect a pure singlet and a pure triplet, so oscillator strengths and radiative rates are zero even when the overlaps are large. Electric Herzberg–Teller terms, thermal intensity profiles and resonance Raman require a singlet channel. Increase `max_quanta` and `max_states` before interpreting the coverage of the example progressions.


The [correlated-state workflow examples](../examples/workflows/) use `todo = Adiabatic` for electronic transitions. The absorption, relaxation and emission calculation needs gradients, whereas a harmonic origin needs both sets of normal modes. See [method limits](methods.md) before choosing either workflow.

### Crossed-gradient emission

The separate `todo = Emission` command optimizes both states and builds two displaced-oscillator profiles. Absorption uses the excited-state gradient at the ground minimum and the ground modes. Emission uses the ground-state gradient at the excited minimum and the excited modes. The two profiles share the harmonic 0–0 origin. Use `todo = Vibronic` for Duschinsky rotation or Herzberg–Teller intensities.

To try the crossed-gradient calculation, copy [the LiH bands input](../examples/spectroscopy/lih_bands.inp). Change the task to `todo = Emission`, retain the TDDFT and grid settings, and omit the `@adiabatic` and `@vibronic` blocks. The calculation writes `absorption_band.dat` and `emission_band.dat` with photon energies in eV and normalized intensities. Run in a new directory for each comparison. This command uses its own text output and reports the derivative choices at the optimized geometries.

The default `hessian_method = auto` requests an analytical Hessian independently for each surface. A missing analytical derivative requires numerical differentiation on that surface only. Use `hessian_method = full` to request Cartesian differences on both surfaces. The step `emission_hessian_step` is in bohr and defaults to 0.005. In a Rust application, `emission_study_with_hessians` accepts independent, unweighted force constants in hartree/bohr². Only supply the total surface curvature at the corresponding geometry.

## Example

From the checkout after a release build, use a unique output directory.

```sh
root="$PWD"
mkdir lih-spectrum
cd lih-spectrum
"$root/target/release/behemoth" --json spectrum.json "$root/examples/spectroscopy/lih_bands.inp"
```

The example relaxes both surfaces of LiH from a 1.6 Å initial bond. It requests root 1, searches over three singlet roots, and includes the change in transition dipole with nuclear position. The absorption spectrum starts in the ground vibrational level of the electronic ground state. The fluorescence spectrum starts in the ground vibrational level of the selected excited state.

### Electronic endpoints

Let $R_0$ and $R_I$ be the two geometries. Use the same electronic reference at both. The selected energy is $E_I(R)=E_0(R)+\Omega_I(R)$. The reported differences are

$$
\begin{aligned}
E_\mathrm{abs} &= E_I(R_0)-E_0(R_0),\\
E_\mathrm{ad}  &= E_I(R_I)-E_0(R_0),\\
E_\mathrm{em}  &= E_I(R_I)-E_0(R_I),\\
E_{00} &= E_\mathrm{ad} + \tfrac12\sum_k\hbar(\omega_{I,k}-\omega_{0,k}).
\end{aligned}
$$

The first three are electronic. $E_\mathrm{abs}-E_\mathrm{ad}$ is the relaxation energy on the excited surface. $E_\mathrm{ad}-E_\mathrm{em}$ is the ground-state deformation energy. Only the last quantity requires the two sets of force constants. Gaps are in eV, electronic energies and zero-point contributions are in hartree.

The `@tddft` section sets `spin = singlet` or `spin = triplet`, a one-based `root` (default 1 for an optical job) and the number of `roots` in the search. Repeated settings in `@adiabatic` must agree.

| Setting in `@adiabatic` | Default | Meaning |
|---|---|---|
| `ground` | `optimize` | Set `input` to use the provided ground geometry directly |
| `excited` | `optimize` | Set `input` to use the aligned `excited_guess` directly |
| `excited_guess` | Ground endpoint | Optional second XYZ file in Å with identical atom order. Required for `excited = input` |
| `follow` | `overlap` | Match the transition density to its initial value. `index` instead follows energy rank between minima |
| `max_cycles` | Optimizer setting | Positive iteration limit for geometry searches |
| `vibrations` | `off` for `Adiabatic` | `zpe` adds harmonic corrections, `spectra` gives the same bands as `Vibronic` |

`Raman` uses only `ground` and `max_cycles` in this section. Electronic results from unoptimized endpoints represent the requested geometries. Check the forces before interpreting them as minimum-to-minimum differences. A harmonic calculation checks stationarity (largest absolute Cartesian gradient at most $5\times10^{-4}$ hartree/bohr), removes rigid translations and rotations, and rejects imaginary modes or a missing vibrational degree of freedom. If a high-symmetry optimization yields a saddle point, supply a displaced guess and optimize again. Changing root order can signal a different state. Inspect the final root and overlap. Increase the search window or inspect individual states if the match is ambiguous.

### Harmonic model and accuracy controls

Ground-state force constants follow the ordinary Hessian path. By default the excited-state calculation solves coupled response for the selected root. A single analytical endpoint solve can return its force constants and transition-moment derivatives. To compare against centered gradient differences, set `numerical_response = true` in `@vibronic`. The fallback matches both signs of each coordinate displacement to the local unperturbed state and requires two displaced gradient calculations per Cartesian coordinate plus a central reference. Check the state overlaps, especially near crossings.

The modes $L$ obey $L^\mathsf{T}ML=I$. After mass-weighted alignment, the Duschinsky matrix projects ground-state modes onto the excited-state modes. Rows label the excited modes and columns label the ground modes. The returned displacement is dimensionless in the excited coordinates. The zero-quantum probability is the square of the signed overlap. A low singular value flags very different vibrational subspaces. Mode signs and rotations within a degenerate subspace can change individual matrix entries.

For dimensionless initial coordinates $q_k=\sqrt{\omega_k}Q_k$ in atomic units, the electric transition moment is expanded as

$$
\boldsymbol{\mu}(q)=\boldsymbol{\mu}_0+\sum_k\mathbf{m}_k q_k,\qquad
\mathbf{m}_k=\omega_k^{-1/2}\sum_a L_{ak}\frac{\partial\boldsymbol{\mu}}{\partial R_a}.
$$

With `herzberg_teller = on`, analytical response gives the transition-dipole derivative at each minimum. The numerical path differentiates signed transition dipoles at the same displaced points as the force calculation on the excited surface, with a second stencil at the ground minimum. Each expansion aligns the electronic phase through the transition density, including for a dark transition. The two directions have their own initial minimum and expansion. A stick has strength $|\boldsymbol{\mu}_0 F+\sum_k\mathbf{m}_k F_k|^2$, with $F=\langle v_f|0_i\rangle$ and $F_k=\langle v_f|q_k|0_i\rangle$. Keep the signed interference term. The cold absorption oscillator strength is proportional to the photon energy times this strength, the spontaneous emission coefficient to the photon energy cubed times this strength. Only positive photon energies are printed.

| Setting in `@vibronic` | Default | Meaning |
|---|---|---|
| `numerical_response` | `false` | Force numerical excited-state curvature and optical derivatives in the two-surface workflow |
| `step_bohr` | 0.002 | Cartesian displacement in bohr for numerical state force constants and transition moments |
| `herzberg_teller` | `off` | Linear transition moment in addition to the constant Franck–Condon term |
| `solver` | `sticks` | `correlation` generates a time-domain profile. `both` also retains cold sticks |
| `max_quanta` | 6 | Maximum total quanta across all final modes |
| `max_states` | 200000 | Hard upper bound on each complete harmonic ladder |
| `temperature_k` | 0 | Vibrational temperature for correlation profiles |
| `gaussian_cm1` | 50 | Gaussian standard deviation in inverse centimetres for the profile |
| `half_span_cm1` | Automatic | Optional half-window for the transform. A window that loses significant weight is rejected |
| `static_raman` | `off` | Include the ground-state Raman calculation in the band job |
| `field_au` | 0.0001 | Electric field step for static Raman |
| `mode_step_au` | 0.2 | Mass-weighted normal coordinate step for static Raman |
| `laser_ev` | Absent | Comma-separated incident energies for resonance Raman |
| `hwhm_ev` | Absent | Positive homogeneous half-width in eV, required together with `laser_ev` |

For $d$ modes and at most $q$ quanta, a complete ladder contains $\binom{d+q}{q}$ states. Use `solver = correlation` without stick limits for a thermal profile alone. The time-domain profile includes hot bands. Temperatures and Gaussian broadening do not alter the cold line list or the resonance Raman calculation. No truncated list is normalized to hide missing intensity. Check the closure diagnostics, increase `max_quanta` until the observable converges and repeat with a smaller finite-difference step. Reducing the step too far can amplify electronic noise.

### Raman observables

Static Raman uses the derivative of the zero-frequency polarizability along each positive ground-state mode. A two-surface job with analytical optical response computes these derivatives at the ground minimum. A standalone `Raman` job, or a numerical optical job, takes centered electric field differences of the dipole and a second centered difference along each mode. The code checks the symmetry of the response, then forms the Placzek invariants. Activities have units of Å⁴/amu. Only `field_au` and `mode_step_au` belong in `@vibronic` for a standalone `Raman` request.

Resonance Raman uses a coherent Kramers–Heisenberg–Dirac sum over the intermediate vibrational ladder of one electronic state. It reports relative fundamental Stokes intensities with parallel and perpendicular components. The incoming vibrational state is the ground vacuum. Specify `laser_ev` and `hwhm_ev` and keep `solver = sticks` or `both`. Check the omitted-intensity bound at every laser energy. The model omits interference with other electronic surfaces.

## Output

| File | Contents |
|---|---|
| `adiabatic_ground.xyz`, `adiabatic_excited.xyz` | Two aligned endpoints in Å |
| `raman_ground.xyz` | Ground endpoint for a standalone static calculation |
| `absorption_band.dat`, `emission_band.dat` | Photon energy in eV, oscillator strength or Einstein A in s⁻¹, FC probability, total electric strength, Condon, linear, interference and final quanta |
| `absorption_profile.dat`, `emission_profile.dat` | Positive photon wavenumber in cm⁻¹, dipole strength density and optical observable density per cm⁻¹ |
| `raman.dat` | Mode, shift, activity in Å⁴/amu, depolarization ratio and activity in atomic units |
| `resonance_raman.dat` | Laser energy, ground mode, shift, scattered photon energy, total, parallel, perpendicular, Condon and truncation bound |
| `--json FILE` | Structured calculation result including both wells, modes, Duschinsky data, signed moment derivatives, line strengths, diagnostics and Raman tensors when requested |

The vacuum has label `0` in the tables. `1,1,3` means two quanta in the first mode and one in the third. Mode numbers refer to the final surface of a band. The corresponding Rust and JSON field `final_quanta` uses an empty vector for the vacuum. Use the [library interface](library.md) for calculation without these files.

## Replay a saved spectrum

An electronic `Vibronic` calculation stores the two harmonic surfaces, signed mode transformation and transition dipoles when you request `--json`. Replay uses these data to change the spectral settings without repeating the SCF, excited-state solution, optimizations or Hessians. An electronic-only gap or a table of stick positions lacks the required data.

From an empty working directory, run the [LiH input](../examples/spectroscopy/lih_bands.inp) using the installed command and the path to your copy.

```sh
behemoth --json lih.json /path/to/Behemoth-QC/examples/spectroscopy/lih_bands.inp
```

Save the following as `lih.vibronic.toml` next to `lih.json`. Both paths are relative to the control file. Use a new or empty destination for each comparison.

```toml
# Increase the vibrational cutoff and compute a 77 K optical profile.
archive = "lih.json"
directory = "lih-77K"
solver = "both"
max_quanta = 12
max_states = 2000
temperature_k = 77.0
gaussian_cm1 = 60.0
herzberg_teller = true
```

```sh
behemoth --check lih.vibronic.toml
behemoth lih.vibronic.toml
```

`--check` validates the job and its archive without producing a spectrum. The second command writes `spectrum.json`, the requested absorption and emission tables, and optional resonance Raman data. The JSON summary records the effective settings and warnings. A successful run writes `spectrum_status.json` last, listing its outputs. Replay preserves the electronic gap, frequencies, spin channel, mode order and origin probability.

| Setting | Meaning |
|---|---|
| `solver` | `"sticks"` (default) sums cold transitions. `"correlation"` builds a broadened profile. `"both"` computes both. |
| `max_quanta`, `max_states` | Set a total quantum cutoff for `"sticks"` or `"both"`. The state limit defaults to 200,000. The replay guard also estimates the storage for both ladders against 4096 MiB. |
| `write_sticks` | Set to `false` to retain integrated sums without saving individual lines. The recurrence still runs. |
| `temperature_k`, `gaussian_cm1`, `half_span_cm1` | For profiles specify a positive Gaussian width in cm⁻¹. Temperature defaults to 0 K. An optional positive half-span limits the spectral window. |
| `herzberg_teller` | Defaults to the archived model. Set to `false` to use constant dipoles. Setting it to `true` requires the signed dipole derivatives for both wells. |
| `expansion` | `"initial"` uses the initial well in each direction. `"final"` uses the opposite well with both the constant and slope transformed to the initial coordinates. |
| `laser_ev`, `hwhm_ev` | To request resonance Raman fundamentals from the absorption ladder, give a list of positive laser energies such as `[3.4, 3.55]` and a positive half-width, both in eV. |

An earlier `vibronic.json` with signed `J`, dimensionless `K`, frequency lists and local electric or spin-free transition data also works. If an `adiabatic_status.json` manifest accompanies the file, it must identify a completed calculation and list the archive. Replay checks the origin energy against the adiabatic energy plus the difference in harmonic zero-point energies. It also recomputes the vacuum overlap. A triplet archive supports cold spin-free Franck–Condon sticks only. In this case omit the temperature, widths and laser energies and use `solver = "sticks"`.

## References

For `solver = correlation`, the two papers by de Souza and colleagues describe the harmonic propagators used to compute time-dependent spectra. These references concern the vibrational part of the calculation. The electric dipole remains spin-free. For resonance Raman, Behemoth-QC sums over intermediate vibronic states. The last paper gives the corresponding time-dependent treatment.

- **Electronic excitation at fixed nuclear positions** · J. Franck and E. G. Dymond, [Elementary processes of photochemical reactions](https://doi.org/10.1039/tf9262100536), *Trans. Faraday Soc.* **21**, 536 (1926).
- **Vibrational intensity distributions** · E. Condon, [A Theory of Intensity Distribution in Band Systems](https://doi.org/10.1103/PhysRev.28.1182), *Phys. Rev.* **28**, 1182–1201 (1926).
- **Herzberg–Teller coupling** · G. Herzberg and E. Teller, [Schwingungsstruktur der Elektronenübergänge bei mehratomigen Molekülen](https://doi.org/10.1515/zpch-1933-2136), *Z. Phys. Chem. B* **21**, 410–446 (1933).
- **Mixing of normal modes** · F. Duschinsky, [Zur Deutung der Elektronenspektren mehratomiger Moleküle. I. Über das Franck-Condon-Prinzip](https://elchi.eu/about-this-collection/about-ussr-journals/acta-urss-1937/), *Acta Physicochim. URSS* **7**, 551 (1937).
- **Vibronic spectra including mode mixing and transition-moment derivatives** · A. Baiardi, J. Bloino and V. Barone, [General Time Dependent Approach to Vibronic Spectroscopy Including Franck–Condon, Herzberg–Teller, and Duschinsky Effects](https://doi.org/10.1021/ct400450k), *J. Chem. Theory Comput.* **9**, 4097–4115 (2013).
- **Harmonic time correlation for fluorescence** · B. de Souza, F. Neese and R. Izsák, [On the theoretical prediction of fluorescence rates from first principles using the path integral approach](https://doi.org/10.1063/1.5010895), *J. Chem. Phys.* **148**, 034104 (2018).
- **Thermal harmonic propagators, Section 2.2** · B. de Souza, G. Farias, F. Neese and R. Izsák, [Predicting Phosphorescence Rates of Light Organic Molecules Using Time-Dependent Density Functional Theory and the Path Integral Approach to Dynamics](https://doi.org/10.1021/acs.jctc.8b00841), *J. Chem. Theory Comput.* **15**, 1896–1904 (2019).
- **Resonance Raman theory** · A. Baiardi, J. Bloino and V. Barone, [A general time-dependent route to Resonance-Raman spectroscopy including Franck-Condon, Herzberg-Teller and Duschinsky effects](https://doi.org/10.1063/1.4895534), *J. Chem. Phys.* **141**, 114108 (2014).
