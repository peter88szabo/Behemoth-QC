//! Manual sections for CASSCF and SC-NEVPT2 (`--help casscf`, `--help nevpt2`).

pub(super) const CASSCF: &str = r#"CASSCF: complete-active-space self-consistent field
Usage: behemoth --help casscf      (also: --help cas)

Minimal input (RHF reference: method = HF or HF-RIJK, multi = 1; ROHF for multi > 1)
  nproc = 8
  memory = 8000                         MB; also the CASSCF/NEVPT2 memory limit
  method = HF CASSCF[6e,6o]             or CASSCF[6el,6orb]; a bare [6,6] is refused
  basis = cc-pVDZ
  xyzfile = molecule.xyz
  @casscf                               optional: the settings below, written
    stability = report                  without the casscf_ prefix
  end
CASSCF follows the reference on the method line (NEVPT2, AC0, ACn or ffAC0
after it); `todo` holds jobs only.
The active space is the frontier: electrons/2 occupied RHF orbitals plus the
lowest virtuals. Two other ways to give it:

  Hand-chosen orbitals (after looking at the orbitals / a previous run)
    method = HF CASSCF
    @casscf
      active_space = [10-12, 13-15, 17, 19, 21]
    end                                 one-based MOs as printed; ranges and single
                                        orbitals mix; the electrons follow (2 per listed
                                        occupied orbital); with CASSCF[Ne,Mo] as well the
                                        counts are checked against the list

  Chosen by orbital-optimised pCCD (PyBEST's OO-pCCD, chemical frozen core)
    method = HF CASSCF[auto,10e,10o]    at most 10 electrons in 10 orbitals (bare
                                        CASSCF[auto]: at most 12e,12o); in @casscf:
    auto_threshold = 0.02               tau: an orbital with tau < n_p < 2 - tau seeds the CAS
    auto_partners = 0.9                 eta: share of a seed's occupation flow its partners carry
    auto_partner_weight = flow          flow (|lambda t|) | mutual_information
    auto_include = [33, 41]             orbitals added regardless (e.g. for excited states)
  The response occupations n_p of the OO-pCCD orbitals pick the orbitals; the
  electrons are 2 per active occupied orbital (never a rounded sum of n_p).
  Above the limit the orbitals are ranked by d_p = min(n_p, 2 - n_p) and cut
  only at a gap: neighbours within 10% stay together (pi_x/pi_y, a run of
  similar sigma bonds), so the space is never filled with arbitrary members of
  a near-continuum. The output prints the occupation spectrum, entropies and
  mutual information, Delta N = sum_A n_p - N_act, the orbitals the limit
  dropped with the limit that would admit them, and the selection at
  tau = 0.01/0.02/0.05. CASSCF starts from the OO-pCCD orbitals (saved to
  <input>.pccd.orbitals). Closed-shell references only. A ground-state pCCD
  cannot see orbitals only excited states need: add them with
  @casscf auto_include.
  Cost: the OO-pCCD step dominates (dHPALD/cc-pVDZ: 77 iterations, ~290 s of a
  327 s run; N2/cc-pVDZ: 1 s).

Stability check (ON by default; settings in @casscf)
  stability = restart                   restart (default) | report | off
  stability_algorithm = relative        relative (default) | plain | screened: how a minimum
                                        is confirmed (relative: residual 10% of the lowest
                                        eigenvalue; 20-30% cheaper than plain, same results)

  What it tests
    Whether the converged CASSCF result is a MINIMUM of the energy or only a
    SADDLE POINT. CASSCF stops where the orbital gradient is zero, and that
    is also true at a saddle: there some orbital rotation still lowers the
    energy. CASSCF is variational, so the lower solution is the better one.

  What it computes
    The lowest eigenvalue lambda of the CI-relaxed orbital Hessian: the
    curvature of the energy when the orbitals rotate AND the CI is
    re-optimised. (With the CI held fixed the Hessian is always stiffer, so
    it could call a saddle a minimum.)
    1. Hessian x vector products by finite differences: rotate the converged
       orbitals by a small step, C exp(h v) with h = 1e-4, re-solve the CI
       there, and form  H v ~ [ g(rotated) - g(C) ] / h  (g = orbital gradient).
    2. A Davidson eigensolver on these products finds lambda, starting from
       the three softest orbital rotations, preconditioned by the analytic
       Hessian diagonal; typically 3-25 products, each one CI solve + gradient.
    3. lambda > -1e-4  -> minimum: done.
       lambda < -1e-4  -> SADDLE POINT. Davidson stops as soon as its lowest
       estimate (an upper bound to lambda) is clearly negative.

  How it restarts, and from which guess (@casscf stability = restart)
    The new start is the saddle's own orbitals rotated along the negative-
    curvature eigenvector d:  C' = C exp(+/- 0.2 d / max|d|)  (largest single
    rotation 0.2 rad). Both signs are tried with one CI solve each; the lower
    energy is kept. The full CASSCF optimisation then reruns from C' (CI
    started from the saddle's CI vector), and the check is repeated - up to
    4 restarts, until a minimum is confirmed.

  Example (naphthalene CAS(10,10)/cc-pVDZ):
    stability: lowest ... eigenvalue -3.97e-3 (3 products) -> SADDLE POINT
    stability: restarting from -383.4745800 Eh, 8.0e-5 below the saddle
    stability: lowest ... eigenvalue +3.21e-2 (25 products) -> minimum
    total energy  -383.5057431 Eh            (31 mEh below the saddle)
  The plain optimisers stop on saddles in real cases: 31 mEh above the
  minimum for naphthalene CAS(10,10), 0.065 mEh for N2 CAS(12,12), and
  several PySCF/ORCA reference values in the examples are saddles too.

  What it does NOT guarantee
    The result is a LOCAL minimum, not necessarily the lowest of all CASSCF
    solutions: which minimum is reached still depends on the starting
    orbitals. initguess = MP2-natorb and the stability check work together:
    a better start, and no stopping on a saddle.

  Cost and switching it off
    Each product costs a CI solve and a gradient; WITHOUT THE CHECK CASSCF
    CAN BE 2-3x FASTER. @casscf stability = off skips it (the result may be a
    saddle); report only checks and says whether the result is a saddle.
    The output states which mode is active, and the timings line shows how
    much of the CASSCF wall time the check took.

  What to test
    - Any CASSCF run: look for "-> SADDLE POINT" / "-> minimum" in the output.
    - Same input with @casscf stability = off: compare energy and time.
    - @casscf stability = report: is my result a saddle? (no restart)

Starting orbitals (in @casscf)
  initguess = rhf                       rhf (default; ROHF orbitals for open shells) | MP2-natorb |
                                        UHF-natorb | UMP2-natorb | read_from_file
    MP2-natorb   natural orbitals of the unrelaxed all-electron MP2 density (as
                 ORCA's %mp2 natorbs); often reaches a lower state in fewer
                 iterations; written to <input>.mp2nat.orbitals
    UHF-natorb      natural orbitals of the UHF spin-summed density; for open
                    shells (one set of orbitals from an unrestricted run);
                    written to <input>.uhfnat.orbitals
    UMP2-natorb     natural orbitals of the unrelaxed UMP2 spin-summed density;
                    the open-shell MP2-natorb; written to <input>.ump2nat.orbitals
    read_from_file  reads initguess_file (default <input>.mp2nat.orbitals)
  initguess_file = run.casscf.orbitals  every CASSCF writes <input>.casscf.orbitals
  Orbital files are plain text, checked against the basis (C^T S C = 1; a
  nearby geometry is re-orthonormalised). <input>.casscf.orbitals is the whole
  CASSCF wavefunction (like ORCA's .gbw): orbitals, the inactive and active MO
  numbers, and the CI vectors of every root and spin block. Read back without
  an explicit @casscf active_orbitals list, its CAS is used when the CAS size
  matches, wherever those orbitals sit.
  Every CASSCF run also writes <input>.casscf_canonicalMO.molden and
  <input>.casscf_naturalMO.molden and prints which MOs form the CAS (one-based,
  as numbered in those files) with each active orbital's occupation, energy
  and Mulliken composition by atom and l.

Integrals (in @casscf)
  integrals = exact                     exact (default) | cholesky | ri
    cholesky   pivoted Cholesky vectors; computed straight from shell quartets
               (no four-index array) when the reference is HF-RIJK
    ri         RI factors; with method = HF-RIJK nothing four-index is built
  cholesky_threshold = 1e-8             Eh; error ~ threshold (1e-8: ~2e-8 Eh)
  auxiliary_basis = def2-universal-jkfit
  Naphthalene/cc-pVDZ CAS(10,10), 4 cores, s per iteration: exact 2.73,
  Cholesky 0.74, RI 0.48; memory 1.9 / 0.9 / 0.5 GB; RI error 1.6e-4 Eh.

Orbital optimisation (in @casscf)
  orbital_solver = super_ci_qn          super_ci_qn (default, OpenMolcas SX+QUNE) |
                                        super_ci | trust_newton | augmented_hessian |
                                        steihaug_cg | lbfgs | bfgs
  max_iterations = 100
  gradient_threshold = 1e-5             largest orbital-gradient element
  energy_threshold = 1e-9               Eh
  frozen_core                           none (default for rotations) | auto | N |
                                        unfreeze(Ne). See --help frozen-core.
  hessian_product = forward             forward | central (Hessian-based solvers)
  trust_radius = 0.5
  verbosity = 1

State averaging and spin (in @casscf)
  weights = [1.0, 1.0, 2.0]             states of one spin; normalised
  multiplicities = 1,3                  several spins at once (ORCA mult/nroots/bweight)
  roots = 2,1
  block_weights = 2,1                   optional; default equal
  spin_shift = 0.2                      S^2 level shift in Eh (PySCF fix_spin_), determinant CI only
                                        (unused with the CSF default, which is spin-pure by
                                        construction); off disables. Keeps every CI root at the requested multiplicity;
                                        <S^2>, S and the requested multiplicity are printed per state
                                        and a WARNING flags a wrong-spin root
  ci_basis = csf                        csf (default) | determinants. csf = spin-adapted CI
                                        (OpenMolcas-style genealogical CSFs, sigma in determinants):
                                        exact S^2, no shift needed, smaller and faster CI; with
                                        multiplicities one CSF CI per multiplicity.
                                        determinants = the earlier CI (spin_shift applies)
  ci_pspace = 400                       cold CI solves start from the eigenvectors of H in a P space
                                        of ~400 functions, the lowest configurations (OpenMolcas/PySCF),
                                        so roots of every symmetry are present; 0 = unit vectors
  ci_preconditioner = pspace            CSF Davidson preconditioned with the explicit P-space block
                                        (Olsen/PySCF pspace preconditioner; default) | diagonal
  root_check = on                       after a cold CI solve, probe for a root the start missed
                                        and re-solve; after convergence, one cold CI at the final
                                        orbitals, re-optimising if lower roots appear (default on)
  root_tracking = on                    follow roots by CI overlap (default off)
  State-averaged runs print transition dipoles and oscillator strengths.

Output: per-iteration energy and gradient, natural occupations, canonical
orbital energies, timings per stage (transform, CI, densities, gradient,
stability, wall), and the stability verdict.
Examples: examples/multireference/*casscf*.inp, CASSCF_INPUT_EXAMPLES.md
Related: --help nevpt2, --help casci, --help hf, --help basis
"#;

pub(super) const NEVPT2: &str = r#"SC-NEVPT2: strongly contracted N-electron valence perturbation theory
Usage: behemoth --help nevpt2      (also: --help sc-nevpt2)

Input: NEVPT2 after CASSCF on the method line; its settings in @nevpt2,
written without the nevpt2_ prefix
  method = HF CASSCF[6e,6o] NEVPT2
  @nevpt2
    roots = 3
  end
SC-NEVPT2 (Angeli et al. 2001/2002) on the converged CASSCF: all eight
perturber classes, Dyall H0, printed class by class next to E(2) and
E(total). Validated against PySCF mrpt.NEVPT to 5e-9-2e-8 Eh, per root.

FROZEN CORE -- on by default; keep it (in @nevpt2)
  frozen_core = auto                    auto (default) | none | N | unfreeze(Ne)
  Set this independently of @casscf. N counts frozen pairs. unfreeze(Ne)
  counts electrons restored from the core. See --help frozen-core.
  With auto and a valence basis the chemical core is
  not correlated; it stays in the inactive Fock operator, so it still screens
  the valence. Valence basis sets cannot describe core correlation. Measured,
  dHPALD SA(16)-CASSCF(10,10)/cc-pVDZ, 8 core orbitals: the 15 NEVPT2
  excitation energies move by -2.3..+3.9 meV, E(2) by 19.6 mEh of core
  correlation, and each root runs 1.3x faster (9.3 s -> 7.2 s).
  Use a suitable core-valence basis when correlating the core.

Roots of a state average (in @nevpt2)
  roots = 1                             default: the lowest root only
  roots = 3                             the 3 lowest roots, each separately, then a
                                        table of CASSCF and NEVPT2 excitation energies
    A state average may carry more roots than are wanted at second order
    (extra roots stabilise the orbital optimisation); only the lowest
    roots are corrected, each costing about one NEVPT2.
  orbital_energies = state_specific     default | state_averaged
    state_specific  each root's inactive and virtual orbitals diagonalise
                    F^I + F^A of that root's own density, as Angeli defines
                    the Dyall H0 (PySCF NEVPT(mc, root=i), OpenMolcas NEVPT2)
    state_averaged  every root uses the state-averaged density's orbitals;
                    differs by up to ~5 mEh here, and misplaces charge-
                    transfer states (Lang, Sivalingam, Neese 2020)
  The Fock matrices are built from the same three-index factors as the
  integrals; the active orbitals are never rotated into the core (unlike
  PySCF's handling of occupations of exactly 2 or 0).

Contraction (in @nevpt2)
  variant = sc                          default: strongly contracted (SC-NEVPT2)
  variant = pc                          partially contracted (PC-NEVPT2; ORCA's FIC-NEVPT2)
    PC diagonalises the Dyall Hamiltonian among every active-index function
    of a class (Angeli, Cimiraglia, Malrieu 2002, sec. IV) instead of keeping
    one perturber per label: lower than SC in every class (closer to the
    uncontracted limit; 1-5 mEh contraction error of SC, Sokolov-Chan 2016),
    invariant to rotations among degenerate inactive/virtual orbitals.
    Metric eigenvalues below 1e-6 are linear dependencies (ORCA, Angeli).
    The two single-external classes (n^3 functions each) are built in the
    N-electron space at the cost of a 3-body density (n^6 N_det); N2
    CAS(10,10): SC 1.6 s, PC 17.6 s. Validated against ORCA 6.1.1 FIC-NEVPT2
    class by class (closed shell 4e-8, open shell 3e-8 Eh). QD with PC is not
    implemented (ORCA 6.1.1 offers QD only with SC as well).

Quasi-degenerate NEVPT2 (in @nevpt2)
  qd = on                               QD-NEVPT2 over the lowest roots (roots = N)
    Effective Hamiltonian H_nm = d_nm E_m + sum_l <V_l n|V_l m>/(E_m - E_l(m))
    (Angeli et al. 2004), each column in its own root's orbitals, made
    Hermitian as (H + H^T)/2 (Van Vleck; Lang, Sivalingam, Neese 2020; ORCA
    QDType QD_VanVleck) and diagonalised. Prints both matrices, the QD
    energies next to the state-specific ones, and each QD state's weights on
    the CASSCF roots. Use it where states mix (avoided crossings); validated
    against ORCA 6.1.1: H_eff to 1e-6, QD shifts to 1e-11 Eh.

Spectra (every NEVPT2 run, printed at the very end)
  The CASSCF absorption table (excitation energies, oscillator strengths,
  transition dipoles), then, when @nevpt2 roots > 1, the same table for the
  NEVPT2 states:
    SC-NEVPT2  CASSCF transition dipoles with SC-NEVPT2 energies (ORCA's
               "CASSCF (NEVPT2 diagonal energies)")
    QD-NEVPT2  dipoles of the QD-mixed states, D' = U^T D U (permanent dipoles
               of the roots included), with QD-NEVPT2 energies
  f = (2/3) dE |D|^2, length gauge, from the lowest state of each
  multiplicity at that level of theory. Closed and open shell; validated
  against ORCA 6.1.1 (f to 4e-8, D to every printed digit).

Integrals (settings in @nevpt2)
  NEVPT2 works on three-index factors. Without other settings it reuses the
  CASSCF factors (@casscf integrals = cholesky or ri), or decomposes the
  exact integrals to 1e-6 when CASSCF ran on them.
  cholesky_threshold = 1e-6             its own Cholesky vectors (needs the four-index integrals)
  auxiliary_basis = cc-pvdz-rifit       RI-C fitting basis; after RI CASSCF the
                                        <basis>-rifit companion is chosen automatically
Densities (in @nevpt2)
  densities = blocked                   blocked (default) | full
    blocked  sums over blocks of determinants; nothing full-length but Psi
             (N2 CAS(12,12): 0.5 GB instead of 16 GB, and 20% faster)
    full     the earlier full-length build; far more memory

Notes
  - State averages over several multiplicities are not implemented.
  - Degenerate inactive/virtual orbitals are put in a fixed convention (per
    root), so
    E(2) does not depend on the thread count. SC-NEVPT2 itself is not
    invariant to rotations among degenerate orbitals: PySCF and ORCA may
    differ by ~1e-6-1e-5 Eh in the Srs(-2) class for such molecules.
  - The CASSCF stability restart (default on) decides which CASSCF state
    NEVPT2 corrects; see --help casscf.
Speed, N2/cc-pVDZ CAS(12,12), 4 cores: NEVPT2 50 s (PySCF 322 s, ORCA 162 s).
Examples: examples/multireference/*nevpt2*.inp
Related: --help casscf, --help mp2, --help basis
"#;
