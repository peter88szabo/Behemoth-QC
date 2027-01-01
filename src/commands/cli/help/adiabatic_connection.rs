//! Manual section for the multireference adiabatic connection (`--help ac`).

pub(super) const AC: &str = r#"AC0 / ACn / AC1n / ffAC0: multireference adiabatic connection on a CASSCF reference
Usage: behemoth --help ac      (also: --help ac0, --help acn, --help ffac0)

Dynamic correlation on top of a CASSCF state (any multiplicity) from
its 1- and 2-RDMs and the extended random-phase approximation (ERPA), with the
Dyall zeroth-order Hamiltonian and the RDMs fixed along the coupling path
(Pernal, PRL 120, 013001 (2018); Drwal et al., JPCL 13, 4570 (2022)). No 3- or
4-RDM is needed, and no four-index integral array: everything runs on the
Cholesky or RI factors.

  method = HF CASSCF[6e,6o] AC0       linearised integrand, analytic (cheap)
  method = HF CASSCF[6e,6o] ACn       AC0, plus the Taylor series in alpha to @ac order,
                                      by imaginary-frequency response; AC1n is printed beside it
  method = HF CASSCF[6e,6o] ffAC0     AC0 with its class-IIIa term -- the (vo)(aa) particle-hole
                                      response, integrals <va|oa> -- replaced by its
                                      particle-particle dual (Tucholska, Guo, Pernal, JPCL 15,
                                      12001 (2024); JCTC 22, 912 (2026)). Both AC0 and ffAC0 are
                                      printed; the replacement costs a few GEMMs. Reproduces the
                                      published N2 CAS(6,6)/cc-pVDZ class values (JPCL SI Table S2)

Settings: an @ac block, written without the ac_ prefix, e.g.
  @ac
    order = 6
    frozen_core = auto
  end
Each setting with its default:
  order = 10                     highest Taylor order. First order reproduces AC0
                                 within the frequency quadrature accuracy.
  order_tolerance = 1e-6         energy tolerance in Eh. ACn and AC1n each need at
                                 least four orders, two small increments and a small
                                 estimated tail. Verbosity 2 prints partial sums.
  frequency_points = 18          Gauss-Legendre points, w = x/(1-x) (GammCor's grid);
                                 48 makes ACn(1) = AC0 to 1e-14
  screening = gammcor            gammcor (default) | metric: which near-null metric
                                 particle-hole pairs leave the response space
  thr_sel_act = 1e-8             gammcor: active-active (n_q - n_p)/n_p
  thr_q_inact = 1e-4             gammcor: |n_p + n_q - 2| (nearly full active with inactive)
  thr_q_virt = 1e-7              gammcor: n_p + n_q (nearly empty active with virtual)
  metric_threshold = 1e-6        metric: n_q - n_p
  cholesky_threshold = 1e-6      own Cholesky vectors; default: reuse the CASSCF factors
                                 (after an exact-integral CASSCF: decompose to 1e-6)
  Spin: singlet roots run spin-free; any root with <S^2> > 0 (method = ROHF,
  multi = 2, 3, ...) runs in spin orbitals automatically -- natural spin
  orbitals, alpha/beta Fock matrices, the same AC0 / ACn / AC1n / ffAC0. The
  spin-orbital ERPA is not spin-adapted: the M_s components of one multiplet
  can differ (CH2 triplet: 0.01 eV); the open-shell CASSCF's high-spin sector
  is the one to use.
  frozen_core = auto             auto | none | N | unfreeze(Ne)
                                 See --help frozen-core for counts and bases.
  roots = 1                      state-specific AC on the N lowest roots of a state-averaged
                                 CASSCF (@casscf weights), each with its own RDMs, natural
                                 orbitals and Fock matrix; excitation energies (eV) of every
                                 computed variant are printed as one table. Active-active
                                 negative excitations of an excited root are discarded, as
                                 in GammCor (the count is printed). The run ends with the
                                 absorption spectra: CASSCF transition dipoles with the AC0,
                                 ffAC0, ACn and AC1n energies (f = 2/3 dE |D|^2), beside the
                                 SC-NEVPT2 one when @nevpt2 roots > 1. Each variant needs
                                 validated energies for all roots. Gaps reference root 0.
                                 Absorption begins at the lowest corrected state of each
                                 multiplicity, including in singlet + triplet averages.
  verbosity = 1                  2: per-order and per-sector tables

FROZEN CORE -- on by default; keep it
  With auto and a valence basis, ERPA skips pairs involving a frozen
  orbital. This corresponds to GammCor's IFlCore = 0 with NCORE. The
  ffAC0 particle-particle sum also skips those pairs. The orbitals
  contribute to the reference energy, Fock operator and densities.
  Measured on dHPALD SA(16)-CASSCF(10,10)/cc-pVDZ, 8 core
  orbitals: the response space shrinks 4193 -> 3201 pairs, AC0/ffAC0/ACn/AC1n
  excitation energies move by at most 3.2 meV, and AC runs 2.1x faster
  (142 s -> 67 s per root; ACn is cubic in the pairs). Frozen AC0 equals
  frozen MP2 to 6e-11 Eh on an RHF reference. Keep auto for a valence
  basis. Use a core-valence orbital basis to study core correlation.

What to expect
  - AC0 depends on the pair screening at the 0.1 mEh level (N2 CAS(6,6)/cc-pVDZ:
    0.3 mEh between @ac thr_q_inact = 1e-2 and a bare metric bound). The number
    of dropped pairs is always printed.
  - Near-null metric pairs (an active orbital with occupation ~2 paired with an
    inactive one, ~0 with a virtual) can make the finite-alpha response unstable;
    AC0 and ACn avoid solving at finite alpha, but ACn then converges slowly.
  - NEVPT2 and AC are alternatives: never add the two corrections.
  - Validated: ERPA kernels against brute-force commutators (3e-13); AC0 against
    GammCor (historical all-electron N2 test). The distributed N2 example
    freezes the two 1s orbitals and gives AC0 = -0.15094128 Eh.

Not yet: finite-alpha production phAC, gradients.
Example: examples/multireference/n2_casscf_ac.inp
"#;
