pub(super) const OPT: &str = r#"Geometry optimization, scans and frequencies
Usage: behemoth --help opt

For an electronic adiabatic transition, see --help adiabatic.

Task                       Executable support / restrictions
  --opt                    Minimum optimization: xTB, closed-shell TASI,
                           HF/UHF/ROHF, MP2/UMP2 and RI variants, supported RKS/UKS
  --scan                   Gaussian gradient-capable methods, exact J/K
  --rda / --opt-poormans-neb  xTB or Gaussian gradient-capable methods
  --opt-ts / --opt-irc      GFN1-xTB
  --meci                    Two same-spin excited roots with TDDFT
  --mecp                    Static BSE singlet-triplet crossing
                            See --help response
  --conformer-search       xTB, TASI, RKS/UKS; not HF or MP2
  --hessian / --freq       Cartesian Hessian / harmonic vibrational analysis
  --numhessian             Print a numerical Hessian from Cartesian gradients
  --numfreq                Force numerical frequencies without matrix output
                           todo = Hessian            analytical when available
                           todo = NumHessian         numerical even on supported models
                           todo = Freq               analytical when available, numerical otherwise
                           todo = NumFreq            numerical modes and IR
                           todo = Hessian NumFreq    numerical matrix, modes and IR
                           todo = Opt Freq           optimize then use the default Hessian
                           todo = Opt NumFreq        optimize then use a numerical Hessian
  --hessian-method auto|full|coloured
                               auto (default) uses analytical Hessians and
                               dipole derivatives for field-free, unembedded
                               RHF/UHF/high-spin ROHF (CPHF) and LibXC
                               LDA, GGA and tau-meta-GGA RKS/UKS (CPKS).
                               Exact and RI-JK support global and fixed-omega
                               separated hybrids, including ground-state
                               VV10 response for wB97M-V and wB97X-V.
                               Includes CHG, D3/D4, gCP/SRB and 3c recipes.
                               MP2, UMP2, RI-MP2 and RI-UMP2 have analytical
                               Hessians and relaxed dipole derivatives.
                               Other gradient models use central differences.
                               full displaces one coordinate per gradient
                               pair: 6 N_atoms evaluations, no assumptions. coloured
                               displaces every atom of one colour together, so atoms
                               that share no neighbour within the cutoff are probed
                               in one call; the coupling beyond the cutoff is neglected
                               and how much was neglected is measured and printed.
                               Pays off as the molecule outgrows the cutoff; a molecule
                               inside it costs exactly the same as full.
  --hessian-cutoff A           Distance beyond which the coloured Hessian assumes no
                               coupling, in Angstrom (default 8.0).
                               Input file: hessian_method = coloured, hessian_cutoff = 8.0
                           --freq adds frequencies/thermochemistry

RI-JK supports --opt, --hessian and --freq for gradient-capable HF and KS references.
RI-JK scans, paths and conformer search remain disabled.
Lowspin-roks/lowspin-rohf have no nuclear gradients.
Choose one optimizer task. Each geometry workflow checks its own prerequisites.

Minimum optimization
  --xyz FILE
  --opt-coord cartesian|internal|pulay-redundant-internal  Default internal
  Input: todo = Opt; @opt accepts coordinates (aliases coordinate / coord).


Transition state and IRC (GFN1-xTB)
  todo = TS-opt                Transition-state search from a TS-like geometry
  todo = IRC                   Intrinsic reaction coordinate from it
  @opt
    ts_trust_radius = 0.1      also ts_trust_radius_min, ts_trust_radius_max,
    irc_steps = 50             ts_initial_hessian, ts_mode_tracking,
  end                          ts_model_negative_curvature, ts_hessian_recalc_interval,
                               ts_max_rejected_steps, ts_eckart = true|false
  @opt also accepts index_base, reaction_bond, reaction_angle, reaction_dihedral,
  reaction_coordinate, reaction_transfer, extra_bond, extra_angle, extra_dihedral,
  neb_images and neb_maxiter. Atom numbering starts at 1 by default.
  Ab initio minima support Cartesian, internal and Pulay-redundant-internal
  coordinates; xTB, TASI and continuum-solvent minima use internal ones.
  --opt --freq evaluates the chosen Hessian at the converged final geometry.
  --opt --moldyn starts MD there. Unconverged optimization stops follow-up jobs.
  The full numerical route uses 6N gradient calls with a 0.005 bohr step.
  Its IR intensities use dipole differences where available.

Scans
  --scan-coordinate bond|angle|dihedral
  --scan-atoms i,j[,k[,l]]   Atom indices, default one-based (--index-base 0|1)
  --scan-start X --scan-end X
  --scan-points N           Including endpoints; default 11
  --scan-mode rigid|relaxed Default relaxed
  --scan-max-cycles N       Optimization steps per point (default 50)
  --scan-move-fragment BOOL Move the connected fragment in rigid scans (default false)
  --scan-bond-motion second|first|symmetric  Rigid bond movement (default second)
  --opt-coord internal|pulay-redundant-internal  Relaxed scan coordinates
  --scan-stop-on-failure BOOL Stop at an unconverged point (default false)
  --scan-constraints SPEC   Fixed coordinates for relaxed scans, separated by semicolons
                           Example: bond:1,2:0.96;angle:2,1,3:104.5
  Bond targets: Angstrom; angle/dihedral targets: degrees.
  Input @scan: coordinate, atoms, start, end, points, mode, max_cycles,
               move_fragment, bond_motion, coordinates, stop_on_failure, constraints.
  Rigid bond, angle and dihedral scans move the last selected atom or its fragment.
  Relaxed scans retain other fixed coordinates. Completed points are saved immediately.
  Unconverged points are labelled in the trajectory and cause a nonzero final exit.

Paths / xTB transition states
  --xyz_reactant FILE --xyz_product FILE   Endpoints for RDA / poor-man's NEB
  --neb-images N --neb-maxiter N          Defaults 9 / 50
  --reaction-bond i,j / --reaction-angle i,j,k / --reaction-dihedral i,j,k,l
  --reaction-transfer donor,H,acceptor
  --reaction-coordinate kind:atoms[:weight]  Repeatable mixed coordinate
  --extra-bond / --extra-angle / --extra-dihedral  Extra coordinate support
  --irc-steps N                           Steps per direction; default 50
  --ts-max-cycles N                      Maximum TS optimization steps (default 100)
  --ts-initial-hessian exact|model        Default exact (finite differences)
  --ts-hessian-recalc-interval N          0 disables repeated Hessian builds
  See --help response for remaining TS trust-radius and mode-tracking keywords.

Conformer search
  --conformer-search; configure @conformer_search in an input file.
  This uses torsion-space genetic search plus local geometry optimization.

Examples (8 threads)
  behemoth --xyz molecule.xyz --method rks --xc pbe --basis def2-svp --opt --nproc 8
  behemoth --xyz water.xyz --method hf --basis def2-svp --scan --scan-coordinate angle --scan-atoms 2,1,3 --scan-start 95 --scan-end 115 --scan-points 9 --nproc 8
  behemoth --xyz optimized.xyz --method rks --xc pbe --basis def2-svp --freq --nproc 8
  behemoth --xyz triplet.xyz --method rks --xc pbe0 --basis cc-pvdz --tddft --tddft-spin triplet --tddft-root 1 --tddft-hessian-solver matrix_free --freq --nproc 8

Related: --help dft, --help hf, --help mp2, --help grid, --help scf.
Return to sections: --help.
"#;

pub(super) const DYNAMICS: &str = r#"Molecular dynamics
Usage: behemoth --help dynamics   (aliases: --help md, --help moldyn)

Implemented force models
  GFN1-xTB; closed-shell TASI; Gaussian HF/UHF/ROHF, MP2/UMP2 and their RI variants, and
  supported RKS/UKS with analytical gradients.
  RI-JK MD is enabled for gradient-capable HF and KS references.
  Lowspin-roks/lowspin-rohf lack MD forces.
  Follow a single electronic surface throughout the trajectory.

Main keywords
  --moldyn NVE|NVT          Ensemble (NVE if no value follows --moldyn)
  --timestep_fs X           Time step, fs; default 0.5
  --maxstep N               Number of steps; default 500
  --integrator NAME         verlet (default), rk4, symplectic4, symplectic6,
                            symplectic8, predictorcorrector2, predictorcorrector4
  --init_temp K             Initial velocity temperature
  --NVT_temp K              Thermostat target; default 300 K
  --NVT_thermostat NAME      langevin, andersen, andersencollective, nosehoover (chain),
                             gle, nosehooverglobal, berendsen
                             Canonical in both moments: langevin, andersen,
                             andersencollective, nosehoover, gle. The last two
                             hold the mean only -- berendsen by construction,
                             nosehooverglobal because one thermostat variable is
                             not ergodic; use the chain instead.
  --NVT_termostat_parameter X  Thermostat-specific parameter; default 1.0
                              Note the CLI spelling: "termostat".
  --nproc 8                 Threads (set explicitly for comparable timings)
  --opt --moldyn NVE|NVT    Optimize first, then start MD at the converged geometry
  MD cannot be combined with --gradient/--hessian/--freq in one invocation.

Initialization and numerical checks
  NVE starts at zero velocity unless --init_temp is set.
  NVT starts at --init_temp, otherwise --NVT_temp.
  Thermal velocities are sampled, center-of-mass motion removed and rescaled.
  Optimize the starting structure; converge SCF, time step and (for DFT) grid.
  Each force evaluation rebuilds/reconverges at the current geometry, includes
  full XC grid response, and reevaluates dispersion/gCP/SRB corrections.
  Failed electronic gradients stop the trajectory; no stale force is reused.
  Independent SCF starts do not guarantee electronic-state/root continuity
  near degeneracies or crossings; check state stability before production MD.
  For tau-meta-GGA forces, start with fine + tight_adaptive and compare
  unpruned/denser references. No pruning mode guarantees a trajectory-wide
  force-error bound. Check representative snapshots and NVE energy drift.
  --help grid separates resolution from pruning; neither changes the basis.
  --xtb-md-initial-guess and --xtb-md-scf-diagnostics affect xTB only.
  --help all lists its history-predictor/fallback tuning keywords.

Input @mdrun keys
  ensemble; timestep (alias timestep_fs); steps (alias maxstep) OR time;
  integrator; initial_temperature (alias init_temp);
  temperature (alias target_temperature); thermostat; thermostat_parameter;
  trajectory_interval (alias frame_interval); md_scf_guess;
  print_interval (alias print_every): energy line every N steps, default 10.
  Time is in fs (unit suffix accepted); time must be an integer number of
  steps. Do not set both steps and time.

  md_scf_guess = target:scheme   seeds each step's SCF from the previous
  steps instead of rebuilding a guess from atoms, roughly 2x faster for
  ab-initio dynamics. Default density:aspc-8. A bare scheme name keeps the
  default target. FOR ORDINARY AB-INITIO MD, LEAVE THIS KEY ALONE: the
  default density:aspc-8 already IS the extrapolation, and is the best
  measured setting. Only `md_scf_guess = none` turns extrapolation off.
    targets  density  the AO density matrix. Default: best measured energy
                      conservation, and the only target that keeps improving
                      as the window grows
             fock     the Fock/Kohn-Sham matrix, diagonalised for the guess.
                      Idempotent start, but measured ~10x worse than density
             orbitals occupied MOs, projected and re-orthonormalised. The
                      only target that follows the basis as atoms move; use
                      it for heavy atoms or large timesteps, and keep the
                      window short (orbitals:aspc-4) because this target
                      degrades with a longer one
             aligned  as orbitals, but gauge-fixed by an orthogonal rotation
                      (Procrustes) instead of a projection. Better than
                      orbitals at every window measured, but still degrades;
                      both trail density
    schemes  none          build a fresh guess every step; use to rule the
                           guess out when debugging a trajectory
             previous      reuse the last matrix. DO NOT USE FOR NVE: it is
                           not time-reversible and leaks total energy 5300x
                           faster than using no guess at all
             linear        = poly-2-1; not time-reversible, so it drifts
             quadratic     exact interpolation, no odd-order cancellation
             cubic         as above
             aspc[-M]      time-reversible over M steps (default M=8). THE
                           RIGHT ANSWER FOR DYNAMICS. Drift falls with M:
                           -7.5, -3.2, -1.0, -0.3 nHa/step at M=4,6,8,10
             poly-M-N      exact to order N instead of spending the spare
                           coefficients on time-reversal symmetry
             pulay[-M-N]   least-squares fit (default 4-2). Steady and fast
                           but not time-reversible: optimisation, scans and
                           thermostatted NVT only
             gext[-M]      coefficients refitted from the current overlap
                           every step, so uneven or retried timesteps are
                           handled; not time-reversible
             niklasson[-M] time-reversible propagation, UNDAMPED (density or
                           fock only). It cannot forget a bad SCF step and
                           diverges on open shells. Use xlbomd instead
             xlbomd[-K]    extended-Lagrangian BOMD with dissipation, K=3..9
                           (density target only). Propagates an auxiliary
                           density instead of extrapolating. THE SCHEME FOR
                           OPEN SHELLS and for any run with a loosened SCF:
                           on a radical it gave 2.8x and +8 nHa/step where
                           aspc-8 gave +253 and undamped niklasson gave 7e7
  Open shells (UHF/UKS) are supported: alpha and beta are carried as
  independent spin channels. A loosely converged UHF/UKS hops between
  symmetry-broken solutions, which wrecks energy conservation for every
  EXTRAPOLATION scheme -- if you loosen the SCF for a radical, use
  density:xlbomd-9, which is built for exactly that and was the fastest
  setting measured. With a converged SCF any scheme is safe and fock:aspc-8
  was fastest (2.6x).

  Quick guide: NVE production -> the default (density:aspc-8), no line
  needed. Radicals -> density:xlbomd-9. Optimisation -> density:pulay.
  Uneven timesteps -> density:gext. Heavy atoms -> orbitals:aspc-4.

Input-file example (run: behemoth calculation.inp):
  method = RKS-RIJK r2scan-3c
  multi = 1
  nproc = 8
  todo = MD
  xyzfile = "optimized.xyz"
  @grid
    level = fine
    pruning = tight_adaptive
  end
  @mdrun
    ensemble = NVE
    timestep = 0.5
    steps = 100
    initial_temperature = 300
    integrator = verlet
  end

CLI example (8 threads)
  behemoth --xyz optimized.xyz --moldyn NVT --init_temp 300 --NVT_temp 300 --NVT_thermostat langevin --timestep_fs 0.5 --maxstep 100 --nproc 8

Related: --help dft, --help grid, --help scf, --help opt; --help for sections.
"#;

pub(super) const QMMM: &str = r#"Explicit-solvent QM/MM: droplets, periodic cells, averaged spectra
Usage: behemoth --help qmmm   (also --help solvent)

A quantum solute in classical solvent. The solvent's charges are embedded in
the QM Hamiltonian and its own force field supplies the intramolecular and
solvent-solvent terms. Two boundaries are available and they are alternatives:

  DROPLET (default)   A finite cluster held together by a flat-bottom wall.
                      No Ewald sum, no bulk dielectric outside the wall, so a
                      solvatochromic shift should be checked against solvent
                      count before it is quoted.
  PERIODIC CUBE       --qmmm-periodic, --qmmm-cell, or --qmmm-config. Ewald
                      electrostatics, minimum-image cutoffs, no surface at all.
                      Its box must be relaxed at constant pressure first; see
                      the stages below.

ONE SOLVENT PER SYSTEM. Mixtures are not supported: a run is 20 methanols or
20 hexanes, never ten of each, and no co-solvent can be added to water.

Stages -- each writes a checkpoint and can start from one
  todo = qmmm-relax-volume   PERIODIC ONLY, AND FIRST. Constant-pressure
                             dynamics that settles the box; writes
                             <prefix>_volume.chk carrying the relaxed cell
  todo = qmmm-relax          Place the solvent and minimize it
  todo = qmmm-equilibrate    Thermostatted dynamics; writes <prefix>_equilibrated.chk
  todo = qmmm-production     Continue from a checkpoint; writes the trajectory
  todo = qmmm-spectra        Embedded response along that trajectory
  todo = qmmm-properties     Ground-state properties along it, no response
  todo = mm-...              Any of the above with no QM region at all:
                             pure classical solvent. Omit xyzfile entirely

A PERIODIC RUN ALWAYS RELAXES ITS VOLUME FIRST. Equilibration refuses to start
from a box that has not been, and says so. The reason is that no route to a
starting box knows the right density: a molecule count plus a tabulated liquid
density ignores the solute, a box length is the user's choice, and an imported
configuration was equilibrated for another program's force field. A density a
few percent off shifts every solvation energy and every excitation measured
afterwards. Droplets skip this stage -- they have no volume to relax.

Three ways to start a periodic system
  --qmmm-molecules N --qmmm-periodic   Count chosen; the box follows from the
                                       solvent's liquid density and the
                                       solute's own excluded volume
  --qmmm-cell L                        Box chosen; the count follows from it
  --qmmm-config FILE                   Whole configuration read from a file

Options (also settable as keys in an @qmmm section)
  --qmmm-solvent NAME        water, an OPLS-AA solvent, or trappe:<solvent>;
                             default water. Lists below.
  --qmmm-molecules N         How many solvent molecules (alias --qmmm-waters)
  --qmmm-periodic            Periodic cube instead of a droplet; the box length
                             follows from --qmmm-molecules
  --qmmm-cell L              Periodic cube of side L Angstrom; the molecule
                             count follows from it. Implies --qmmm-periodic
  --qmmm-config FILE         Read the whole system -- solute and solvent
                             together -- from an XYZ or PDB file. Implies a
                             periodic run. See FILE IMPORT below
  --qmmm-margin A            Padding round the bounding box when an imported
                             file declares no cell of its own; default 6 A
  --qmmm-pressure P          Barostat target pressure in bar; default 1
  --qmmm-barostat-moves N    Volume moves to attempt; default 60
  --qmmm-barostat-frequency N  Dynamics steps between volume moves; default 20.
                             Use a memoryless thermostat here (langevin,
                             andersen): each segment starts a fresh one, which
                             discards a Nose-Hoover chain's bath variable
  --qmmm-seed N              Placement seed; makes a droplet reproducible
  --qmmm-radius A            Placement sphere radius; default from liquid density
  --qmmm-wall-radius A       Wall radius; default placement radius + 0.5 A
  --qmmm-wall-k X            Wall stiffness, Hartree/bohr^2; 0 disables it
  --qmmm-relax-cycles N      Minimization cycles before dynamics
  --qmmm-checkpoint FILE     Start this stage from a saved state
  --qmmm-trajectory FILE     Trajectory to write, or to read for spectra
  --qmmm-discard N           Frames to skip before sampling spectra
  --qmmm-stride N            Sample every Nth frame
  --qmmm-sigma-ev X          Gaussian broadening of the ensemble spectrum
  --qmmm-response R          tda (default), tddft, stda, stddft. The simplified
                             pair needs a global hybrid and costs a fraction of
                             the exact ones per frame
  --qmmm-emax-ev X           Configuration window for stda/stddft, eV
  --qmmm-properties-list L   Properties per frame: dipole, polarizability,
                             bond_order, charges, or all. In an @qmmm section
                             the key is simply `properties`
  --qmmm-classical           No QM region: pure classical solvent
  --qmmm-prefix NAME         Prefix for every file the stages write

=========================================================================
WATER -- SPC/Fw.  --qmmm-solvent water
=========================================================================
  The only water model. Flexible. Not available under either organic force
  field below, and they carry no water of their own.

=========================================================================
OPLS-AA, all-atom -- 25 solvents.  Use the bare name:  --qmmm-solvent acetone
=========================================================================
  alcohols    methanol, ethanol, propan-1-ol, propan-2-ol,
              2-methylpropan-2-ol
  carbonyls   acetaldehyde, propanal, acetone, butanone
  ethers      dimethyl-ether, ethyl-methyl-ether, diethyl-ether,
              dimethoxymethane
  aromatics   benzene, toluene, phenol
  alkanes     ethane, propane, cyclohexane, hexane
  acid        acetic-acid
  sulfur      dimethyl-sulfide, ethyl-methyl-sulfide, ethanethiol,
              propane-1-thiol

  Every atom is an interaction site, so hydrogens have real positions, which
  matters when the solute hydrogen bonds to the solvent. Flexible bonds: use a
  timestep of 0.5 fs or shorter.
  Jorgensen, Maxwell and Tirado-Rives, JACS 118, 11225 (1996).

=========================================================================
TraPPE-UA, united-atom -- 21 solvents.  Prefix:  --qmmm-solvent trappe:hexane
=========================================================================
  alcohols    methanol, ethanol, propan-1-ol, propan-2-ol,
              2-methylpropan-2-ol
  carbonyls   acetaldehyde, propanal, acetone, butanone
  ethers      dimethyl-ether, ethyl-methyl-ether, diethyl-ether
  alkanes     methane, ethane, propane, butane, pentane, hexane,
              2-methylpropane, 2,2-dimethylpropane, cyclohexane

  Each carbon and its hydrogens are one site, so hexane is 6 sites rather than
  20 and a droplet costs far less. Bond lengths are rigid, held by
  SHAKE/RATTLE, so 1.0 fs works. No explicit hydrogens on carbon at all.
  Martin and Siepmann, JPC B 102, 2569 (1998); Chen, Potoff and Siepmann,
  JPC B 105, 3093 (2001); Stubbs, Potoff and Siepmann, JPC B 108, 17596 (2004).

=========================================================================
Which force field has what
=========================================================================
  In both (16)        methanol, ethanol, propan-1-ol, propan-2-ol,
                      2-methylpropan-2-ol, acetaldehyde, propanal, acetone,
                      butanone, dimethyl-ether, ethyl-methyl-ether,
                      diethyl-ether, ethane, propane, cyclohexane, hexane
  OPLS-AA only (9)    benzene, toluene, phenol, acetic-acid, dimethoxymethane,
                      dimethyl-sulfide, ethyl-methyl-sulfide, ethanethiol,
                      propane-1-thiol
  TraPPE-UA only (5)  methane, butane, pentane, 2-methylpropane,
                      2,2-dimethylpropane

  The 16 shared ones are the same liquid under two different force fields, so
  the same droplet can be run both ways and compared.

FILE IMPORT -- --qmmm-config FILE
=========================================================================
  Reads a complete QM/MM system rather than building one. The file's leading
  atoms must be the QM molecule, in the order of the --xyz geometry, and the
  rest whole solvent molecules written one after another. That is checked
  element by element and refused if it does not match: a partition guessed
  from distances or residue names would be wrong silently.

  Where the box comes from, in order of preference
    Extended XYZ    Lattice="ax ay az bx by bz cx cy cz" on the comment line,
                    the convention ASE writes. Cubic only; a skewed or
                    orthorhombic lattice is refused, not squared off
    PDB CRYST1      Its a b c alpha beta gamma fields. Cubic only, same rule
    Neither         Estimated, and reported as an estimate. A configuration
                    no more spread out than a liquid of that many molecules is
                    a periodic box that lost its lattice, and is sized from the
                    solvent's liquid density. A more dilute one is a cluster,
                    and gets its own bounding box plus --qmmm-margin -- the
                    liquid box would be smaller than it, and wrapping into that
                    would superimpose molecules

  Either way the volume is relaxed before anything is measured -- an imported
  configuration has no special claim to the right density.

  The frames this code writes carry Lattice on the comment line, so a frame of
  one run can be handed straight back to --qmmm-config as the start of another.

=========================================================================
  Parameter provenance is recorded per solvent. Two deliberate choices: the
  OPLS-AA sulfur charges here are the 1996 paper's, not the later revision
  circulating files carry, and its alkane torsions are likewise the 1996 ones.

Input example -- droplet
  method = XTB
  todo = qmmm-equilibrate
  xyzfile = propanal.xyz
  @qmmm
    solvent = methanol          # or trappe:methanol for the united-atom model
    molecules = 20
    seed = 7
    prefix = propanal_meoh
  end
  @mdrun
    ensemble = nvt
    timestep = 0.5
    steps = 4000
    temperature = 300
    thermostat = langevin
    thermostat_parameter = 0.02
    trajectory_interval = 200   # one frame per spectrum; no need for more

Input example -- periodic, stage 0 of 4
  method = XTB
  todo = qmmm-relax-volume
  xyzfile = propanal.xyz
  @qmmm
    solvent = water
    molecules = 200
    periodic = true
    pressure = 1.0              # bar
    barostat_moves = 60
    barostat_frequency = 20
    prefix = propanal_pbc
  end
  @mdrun
    ensemble = nvt              # required: the segments are thermostatted
    timestep = 0.5
    steps = 20
    temperature = 300
    thermostat = langevin
    thermostat_parameter = 0.02
  end

  Then equilibrate at the relaxed box, which the checkpoint carries:
    @qmmm
      checkpoint = propanal_pbc_volume.chk
      prefix = propanal_pbc
    end

  To start from a file instead, replace molecules/periodic with
    config = solvated.xyz       # or solvated.pdb
  and run the same four stages.

OUTPUT
=========================================================================
  Every dynamics stage writes <prefix>_<stage>.chk (the restart state, with
  velocities and full precision) and <prefix>_<stage>.pdb (CRYST1 for the
  cell, one residue per molecule, for viewing).

  qmmm-spectra writes one file per sampled frame in <prefix>_frames/, an
  index.dat beside them, and the ensemble <prefix>_sticks.dat and
  <prefix>_spectrum.dat.

  qmmm-properties writes one file per frame in <prefix>_properties/ and the
  ensemble averages in <prefix>_properties.dat, each quantity as
  mean / stddev / min / max. Those stddevs are the physical spread over the
  frames, not the uncertainty of the mean -- the trajectory is correlated, so
  do not divide them by sqrt(N).

  Both per-frame directories are the resume points: a run that dies partway
  keeps what it finished, and a rerun does only the rest.

PERFORMANCE
=========================================================================
  The classical kernels -- Ewald, Lennard-Jones, the solute-solvent cross
  term -- run on every core `nproc` allows, through a cell list under
  periodic boundaries, so cost is linear in the number of solvent molecules
  at a fixed cutoff. Results are reproducible bit for bit at a fixed nproc;
  changing nproc changes the summation order and so the last bits.

  Electrostatics are Ewald. Above 400 charges the reciprocal sum switches
  automatically to particle-mesh Ewald (N log N instead of N^1.5), with the
  mesh sized to reproduce the direct sum to its own accuracy. Same energy
  either way; only the cost differs.

  A long-range Lennard-Jones correction is applied under periodic boundaries
  and reported as "LJ tail" in the energy breakdown. It depends only on the
  volume and is what makes a barostat density comparable with published
  values, which all include it.

Related: --help cpcm (continuum solvation), --help dynamics, --help response.
"#;

pub(super) const CPCM: &str = r#"Continuum solvation: COSMO and C-PCM
Usage: behemoth --help cpcm   (also --help continuum, --help cosmo)

The solvent as a structureless dielectric. A cavity is carved around the
solute and the dielectric's response is carried by apparent point charges on
that surface, which polarize the wavefunction and are polarized by it in turn.

Electrostatics only: no cavitation, dispersion or repulsion term is included,
so the printed energies are not complete solvation free energies and should
not be compared with experiment on their own.

Options
  --cpcm                     Enable with C-PCM scaling (the default model)
  --cosmo                    Enable with COSMO scaling
  --solvent NAME             Named solvent, sets eps from the table below
  --cpcm-epsilon X           Any dielectric constant, overriding --solvent
  --cpcm-points N            Lebedev points per atomic sphere; default 302
  --cpcm-radius-scale X      Factor on the Bondi radii; default 1.2
  --cpcm-scaling cpcm|cosmo  Same as --cpcm / --cosmo
  --cpcm-max-iterations N    Outer self-consistency limit; default 25

  @cpcm
    solvent = chloroform     # or: epsilon = 4.71
    scaling = cosmo
    points = 590
    radius_scale = 1.2
  end

=========================================================================
COSMO and C-PCM are the same model with one different constant
=========================================================================
  Both first solve the screening for a perfect conductor, where the total
  potential vanishes on the cavity surface. A real solvent is not a conductor,
  so those charges are scaled by an empirical f(eps). That factor is the only
  difference:

    C-PCM   f = (eps - 1) / eps           exact for a net CHARGE  (Born)
    COSMO   f = (eps - 1) / (eps + 0.5)   exact for a DIPOLE      (Onsager)

  Both limits are exact results, not fits. Klamt took 0.5 as a compromise
  between them; C-PCM's 0 is monopole-exact and makes the surface charge obey
  Gauss's law. Neither is generally better: one is exact for ions, the other
  for neutral dipolar solutes.

  Whether it matters is decided by the solvent, since both tend to 1 as eps
  grows (water solute, HF/def2-SVP, kcal/mol):

    water   eps 78.39   C-PCM -6.644   COSMO -6.598    0.7% apart
    hexane  eps  1.88   C-PCM -2.991   COSMO -2.340     22% apart

  In polar solvents the choice is below the difference between two codes; in
  weakly polar ones it is the largest single decision in the calculation.
  C-PCM is the default and is what ORCA, Gaussian and Psi4 mean by "CPCM".

=========================================================================
Tabulated solvents (--solvent NAME)
=========================================================================
  water 78.39        methanol 32.61      ethanol 24.85     propan-1-ol 20.52
  propan-2-ol 19.26  2-methylpropan-2-ol 12.47             acetone 20.49
  butanone 18.25     acetaldehyde 21.0   propanal 18.5     acetonitrile 35.69
  dimethyl-sulfoxide 46.83               dimethyl-ether 5.02
  ethyl-methyl-ether 4.34                diethyl-ether 4.24
  tetrahydrofuran 7.43                   dichloromethane 8.93
  chloroform 4.71    benzene 2.27        toluene 2.37      cyclohexane 2.02
  hexane 1.88        acetic-acid 6.25    phenol 12.4       vacuum 1.0

  These are 298 K values. For an unlisted solvent, another temperature, or a
  deliberately non-physical dielectric, give --cpcm-epsilon directly;
  `--solvent chloroform` and `--cpcm-epsilon 4.71` are bit-identical.

Cavity and method
  Union of atomic spheres at Bondi radii x 1.2 (hydrogen 1.10 A), tessellated
  with a Lebedev grid, buried points dropped. Surface elements are spherical
  Gaussians (York and Karplus), which keeps the conductor matrix positive
  definite where two spheres nearly touch; point charges there would fail
  outright. An outer loop converges the surface charges around the SCF.
  Ground-state energies and gradients support RHF and RKS.

Equilibrium excited states
  Use a single @cpcm or @solvation section. For example, combine the section
  above with these settings for the second singlet in solution.

  method = RKS PBE0 TDDFT
  todo = engrad
  @tddft
    roots = 3
    root = 2
    ri_aux = true
  end

  TDDFT and TDDFT-TDA support gradients, engrad, minimum optimization,
  Hessian and Freq for RKS singlets and triplets and spin-conserving UKS
  states. The static dielectric polarizes the reference and responds to
  the charge transition density, which vanishes for an RKS triplet.
  The state energy is G_0 + omega in Eh. Analytical derivatives include
  motion of the cavity and relaxation of the surface charges. Choose
  epsilon > 1 and converge the reaction field. Standalone solvent spectra,
  optical response and simultaneous point-charge embedding are unavailable.

Ground-state validation against ORCA and Psi4 gave 0.3-0.8% differences on
neutral and anionic solutes.

Related: --help solvent (explicit QM/MM droplets), --help dft, --help hf.
"#;

pub(super) const SCF: &str = r#"SCF convergence and guesses
Usage: behemoth --help scf

  --list scf                  Detailed threshold tiers and solver option catalog
  --scf-convergence TIER       Named tier (alias --scf-conv); StandardSCF default
  --scf-guess NAME             sad (default), core, diagonal, minao, huckel, gfn1-xtb
  --scf-mixer diis|broyden     Gaussian SCF defaults to adaptive DIIS
  --scf-maxiter N              Ab-initio/DFT iteration limit
  --scf-ethresh X              Energy-change threshold (Eh)
  --scf-qconv X                RMS density change for HF/DFT; charge RMS for xTB
  --scf-gconv X                Orbital-gradient threshold for Gaussian SCF;
                              this is NOT the nuclear force convergence
  --scf-damping X              Density/charge mixing parameter
  --scf-diis-max N             Mixer history size
  --scf-level-shift X          Temporary virtual-orbital shift in Eh (default 0)
  --minus-1electron-guess      Project an extra SCF with one fewer electron for
                               high-spin ROHF or UKS without range separation.
  --minus-1electron-guess-basis NAME
                               Basis for that extra SCF (default def2-SVP)
  Explicit thresholds and iteration limits override the named tier.
  --no-scf-fallback            Disable the direct-minimisation rescue.
                               In @scf use `scf_fallback = false`.
  --no-scf-stall-detection     Let a failed SCF run to its full iteration budget
                               before the rescue engages, instead of detecting
                               the failure early. Set scf_stall_detection = false in @scf.
  --scf-stall-<parameter> V    Tune one stall-detector threshold. The parameter
                               names are rescue-after, window, progress-ratio,
                               endgame-threshold, endgame-window,
                               plateau-energy-gain, plateau-density-factor,
                               excursion-minimum, divergence-swing and
                               divergence-count. In @scf use the same names with
                               underscores, e.g. `scf_stall_progress_ratio = 2.5`.

Difficult HF and Kohn-Sham calculations
  * If residuals decrease steadily, raise max_iterations. If occupations
    alternate, try level_shift = 0.2 inside @scf and check the final state.
  * For a different starting density, change guess inside @scf. Use gfn1-xtb
    only for a closed shell. For a neutral doublet in ROHF or supported UKS,
    minus_1electron_guess = true inside @scf starts from the singlet cation.
    Set minus_1electron_guess_basis inside @scf. Keep the target charge
    and multiplicity. UHF does not build this cation guess.
  * In @scf, scf_fallback = true (default) enables direct
    orbital minimisation on supported jobs. This may cost several Fock
    builds per step. Check convergence and spin after any restart.

Integral storage
  HF normally stores four-centre integrals. DFT defaults to RI-JK where
  supported. NoRIJK requests conventional J/K. If the four-centre array
  is too large, set direct_scf = true inside @scf for HF, pure DFT or
  global hybrids. The final J/K is conventional. With direct_scf = true, set ri_aux = false
  to avoid fitted iterations entirely. Omit explicit RIJK and jk_basis.

Input @scf keywords
  convergence (tier), guess (initial_guess), level_shift (shift),
  mixer, max_iterations (maxiter), energy_threshold (ethresh),
  density_threshold (charge_threshold / qconv), gradient_threshold (gconv),
  damping, diis_max (diis_subspace), kalman (experimental RHF).
  Gaussian references: direct_scf, rijk or norijk, two_electron, jk_basis,
  eri_engine, ecp_backend, minus_1electron_guess, minus_1electron_guess_basis,
  scf_fallback, scf_stall_detection and the scf_stall_* thresholds above.
  UHF only: guess_mix (mix), uhf_stability (stability).
  xTB only: emergency_damping, electronic_temperature (elec_temp).

Advanced solvers
  --scf-kalman MODE[,KEY=VALUE...]   Experimental Gaussian RHF controls
  --roks-solver sgm|gfdiis|bfgs      Lowspin-ROKS/ROHF orbital optimization
  --list scf documents the low-spin solver thresholds/history/trust options.

Example for conventional integrals with limited memory
  @scf
    direct_scf = true
  end

Example for oscillating occupations
  @scf
    guess = sad
    level_shift = 0.2
    max_iterations = 150
  end

Examples (8 threads)
  behemoth --xyz water.xyz --method hf --basis def2-svp --scf-convergence fussyscf --scf-guess sad --nproc 8
  behemoth --xyz radical.xyz --method uks --xc r2scan-3c --multi 2 --scf-mixer diis --scf-maxiter 200 --nproc 8

Related: --help hf, --help dft, --help mp2, --help dynamics; --help for sections.
"#;

pub(super) const PROPERTIES: &str = r#"Properties, orbitals and gradient export
Usage: behemoth --help properties

Uniform static field for HF, UHF, RKS and coupled-cluster energies
  electric_field = 0.0, 0.0, 0.001   Top-level input line, Fx,Fy,Fz in a.u.
  See --help electric-field for supported references and a water input.

  --population                 Mulliken/Lowdin/Mayer analysis
  --localize boys|pipekmezey    Occupied-orbital localization
  --natorb                     Natural orbitals and occupations
  --wf2molden                  canonicalMO.molden and naturalMO.molden
Population/localization: xTB and ordinary Gaussian SCF references.
Natural orbitals/Molden: Gaussian HF/DFT/MP2-family references; not xTB/TASI
or lowspin-roks/lowspin-rohf. MP2/RI-MP2 --natorb additionally diagonalizes
the relaxed correlated density; other orbital analyses use the SCF reference.
For MP2-family property reporting, use the single-point energy path;
do not assume every property is also printed with --gradient.

  --electric_properties       xTB approximate dipole/polarizability
  --finite-field-dipole        xTB finite-field energy derivatives
  --finite-field-polarizability  xTB finite-field dipole derivatives
  --field F                   Field step in atomic units; default 0.002
These property TASK FLAGS are not wired for Gaussian HF/DFT/MP2.

Embedding and machine-readable gradients
  --engrad                    Energy + analytical gradients to input.engrad
                              (or geometry.engrad for a --xyz calculation)
  --point-charges FILE         Count then q x y z rows; coordinates Angstrom
  --embedding                 Explicit marker; requires --point-charges
  --pcgrad FILE               External-charge gradients, Hartree/bohr;
                              requires --point-charges and --gradient/--engrad
Gaussian HF/UHF/ROHF/RKS/UKS, GFN1-xTB and TASI are exposed here; not MP2.
xTB point-charge embedding currently requires closed-shell RHF.
Fixed Gaussian charges support vertical spectra and single-point gradients
for fitted TDDFT/TDA. The QM and external files give d(E0 + omega)/dR in
Hartree/bohr for the chosen state. Optimization, MD, frequencies, emission
and MECI cannot use these charges. GW-family and dRPA gradients support
neither fixed charges nor --engrad.
Input equivalents: todo = Engrad Embedding; point_charges = FILE; pcgrad = FILE.

Related: --help response, --help casci, --help input; --help for sections.
"#;

pub(super) const CASCI: &str = r#"CASCI active-space states
Usage: behemoth --help casci

Input-file controls
  method = HF CASCI[4e,6o]     Four active electrons in six spatial orbitals
  @casci
    ri_aux = false           true for RI-C, active Hamiltonian only
    solver = davidson          davidson | dense
    roots = 3
    leading_determinants = 5
  end
Alternatively use method = HF CASCI and electron/orbital counts inside @casci.
active_orbitals = [ ... ] selects one-based, possibly non-contiguous MOs;
its length must equal the declared active orbital count.
Other @casci keys: davidson_tolerance, davidson_max_iterations,
davidson_verbose, print.

Reference methods: RHF, common-orbital ROHF, RKS and UKS.
UHF-CASCI is not connected; choose ROHF or UKS as appropriate.
The method's exact/RIJK reference backend is independent of @casci integrals.
Top-level auxbasis chooses RI/RIJK-CASCI fitting; omit or use auto for defaults.
Do not place auxbasis inside @casci. No orbital optimization: for that see --help casscf.
Single-point energies/states only; no gradients, optimization, Hessian or MD.
leading_determinants controls printing, not truncation of the CI space.
Related: --help input, --help hf, --help dft, --help basis; --help for sections.
"#;

pub(super) const XTB: &str = r#"GFN1-xTB and TASI
Usage: behemoth --help xtb

GFN1-xTB is the default method; --method xtb selects it explicitly.
  --charge N --multi N
  --spinpol rhf|rohf|uhf|total-charge-uhf
  --gfn1-json-params FILE       Override editable GFN1 parameter data
  --energy --gradient --opt --hessian --freq
  --moldyn NVE|NVT              Ground-state MD; see --help dynamics
  --population --localize boys|pipekmezey
  --electric_properties --finite-field-dipole --finite-field-polarizability
  --xtb-apsg --xtb-rpa --xtb-tda --stda   See --help response for different models
Default spin treatment: RHF for singlets, ROHF for open shells.
This --spinpol control is not a replacement for Gaussian --method rks/uks.
Parameter data: parameters/xtb/gfn1_behemoth_parameters.json.

TASI: --method tasi [--tasi-params FILE]
  Method-internal minimal basis; default parameters:
  parameters/tasi_chonclsf_parameters.json
  Top-level closed-shell energy, gradient, minimum optimization, Hessian,
  frequencies, NVE/NVT MD and sTDA paths. General orbital properties are not wired.
  TASI is not GFN1-xTB; xTB parameter overrides do not apply.

per-TASI (periodic): --method tasi --lattice A[,B,C,...]
  A lattice makes the calculation periodic; there is no separate periodic flag.
  Three numbers are an orthorhombic cell, nine are three row vectors. Both the
  lattice and the cutoffs are read in --lattice-units (angstrom by default,
  matching the geometry).
  --periodic-overlap-cutoff / --periodic-repulsion-cutoff drop lattice images
  beyond a distance; both default to 20 bohr, which is converged for every
  element TASI covers because both sums decay exponentially.
  --elec-temp sets the Fermi smearing; with smearing on the reported total is a
  free energy E - TS, which is the quantity the gradient differentiates.
  --kmesh N or --kmesh NX,NY,NZ sets the Brillouin-zone sampling; one integer
  is an isotropic mesh, three let a chain or slab skip its aperiodic
  directions. Gamma-centred, with -k folded onto k by time reversal. Without
  it only the Gamma point is sampled, which opens a gap at k = 0 that is an
  artifact of sampling one point: fine for an insulator, wrong for a metal.
  Energies, forces and stress are per unit cell.
  --opt relaxes atoms and cell together; --relax atoms|cell|both restricts it.
  Atomic variables are fractional, so a cell step carries the molecules with
  it. Forces and stress converge against separate thresholds, since they are
  different physical quantities.
  --pressure P (GPa) minimizes the enthalpy E + pV instead of the energy.
  Limitations: no symmetry beyond time reversal, and no frequencies or MD on
  the periodic path.

No external --basis is needed for either method.
--help scf explains convergence; --help opt explains geometry task limits.
Related: --help properties, --help response; --help returns the section index.
"#;
