use crate::normalmode::inertia::get_brot;

const PI: f64 = std::f64::consts::PI;
const PI_SQ: f64 = PI * PI;
const TWOPI: f64 = 2.0 * PI;

const CLIGHT: f64 = 137.035999084;
// Unified atomic mass unit in electron masses (CODATA 2018: 1/m_e[u] with
// m_e = 5.48579909065e-4 u). The previous value here, 1836.15267343, is the
// *proton*-to-electron mass ratio, not the amu-to-electron-mass ratio (a
// proton is ~0.73% heavier than 1 u) — using it made every translational
// partition function, and hence S_trans/U_trans/H_trans/F_trans/G_trans,
// systematically wrong by that same ~0.73%. The correct constant is used
// consistently elsewhere in this project (`C3` in `normalmode/mod.rs`,
// `AMU_TO_ELECTRON_MASS` in `normalmode/ir_intensity.rs`, `AMU_TO_EMASS` in
// `moldyn/mod.rs`).
const AMU_TO_ELECMASS: f64 = 1_822.888_486_209;

const HPLANCK_AU: f64 = TWOPI;
const HPLANCK_AU_SQ: f64 = TWOPI * TWOPI;

// CODATA 2018-derived values (Hartree energy 4.3597447222071e-18 J, Avogadro
// constant 6.02214076e23 /mol — both SI-exact or CODATA-recommended); the
// previous 5-significant-figure roundings (2625.5, 627.51) differed from
// these by ~1.4e-7 and ~8.4e-7 relative respectively — utterly negligible on
// their own, but tightened here to match the precision already used for the
// same constants elsewhere in this project (e.g. `HARTREE_TO_KCAL` in
// `src/bin/*_parameter_fit.rs`, `src/optimizer/irc/mod.rs`).
const AU_TO_KJ: f64 = 2625.499_639_479_163;
const AU_TO_KCAL: f64 = 627.509_474_062_897_4;

const RGAS_AU: f64 = 8.31446261815324 / 1000.0 / AU_TO_KJ; // Hartree/mol/K
const CM1_TO_K: f64 = 1.438_776_877_503_934; // hc/kB per cm^-1, in K
const CM1_TO_HARTREE: f64 = 4.556_335_252_913_159e-6; // hc per cm^-1, in Hartree
const CM1_TO_KCAL: f64 = CM1_TO_HARTREE * AU_TO_KCAL;
const PASCAL_TO_AU: f64 = 3.398_930_921_744_024e-14; // 1 Pa in Hartree/bohr^3

// SI constants needed ONLY for Grimme free-rotor entropy (dimensionless inside ln)
const PLANCK_SI: f64 = 6.62607015e-34; // J*s
const BOLTZMANN_SI: f64 = 1.380649e-23; // J/K
const RGAS_SI: f64 = 8.31446261815324; // J/mol/K
const CLIGHT_SI: f64 = 2.99792458e8; // m/s

// 1 Hartree/mol = AU_TO_KJ kJ/mol = AU_TO_KJ*1000 J/mol
const J_PER_HARTREE_PER_MOL: f64 = AU_TO_KJ * 1000.0;

// Grimme default average moment of inertia (kg*m^2)
const GRIMME_BAV_SI: f64 = 1.0e-44;

// Damping exponent in Grimme qRRHO
const GRIMME_ALPHA: f64 = 4.0;

#[derive(Debug, Clone)]
pub struct ThermoResults {
    pub pfelec: f64,
    pub pftrans: f64,
    pub pfrot: f64,
    pub pfvib: f64,
    pub pftot: f64,

    pub uelec: f64,
    pub utrans: f64,
    pub urot: f64,
    pub uvib: f64,
    pub utherm: f64,
    pub utot: f64,

    pub helec: f64,
    pub htrans: f64,
    pub hrot: f64,
    pub hvib: f64,
    pub htherm: f64,
    pub htot: f64,

    pub felec: f64,
    pub ftrans: f64,
    pub frot: f64,
    pub fvib: f64,
    pub ftherm: f64,
    pub ftot: f64,

    pub gelec: f64,
    pub gtrans: f64,
    pub grot: f64,
    pub gvib: f64,
    pub gtherm: f64,
    pub gtot: f64,

    pub selec: f64,
    pub strans: f64,
    pub srot: f64,
    pub svib: f64,
    pub stherm: f64,
    pub stot: f64,

    pub cvelec: f64,
    pub cvtrans: f64,
    pub cvrot: f64,
    pub cvvib: f64,
    pub cvtherm: f64,
    pub cvtot: f64,

    pub cpelec: f64,
    pub cptrans: f64,
    pub cprot: f64,
    pub cpvib: f64,
    pub cptherm: f64,
    pub cptot: f64,

    pub zpe: f64,
    /// Rotational symmetry number used in `q_rot`.
    pub symmetry_number: f64,
}

pub fn freqs_au_to_cm1(freqs_au: &[f64]) -> Vec<f64> {
    let c1 = 1.0 / 0.529_177_210_903; // Angstrom -> bohr
    let c9 = 1.0e8 * c1; // frequency in cm^-1 -> bohr^-1
    freqs_au
        .iter()
        .map(|&omega| omega / CLIGHT * c9 / (std::f64::consts::PI * 2.0))
        .collect()
}

/// Electronic contributions per mole (Hartree, Hartree/K), from levels (energy above the ground level in cm-1,
/// degeneracy), with x_j = eps_j / (k_B T):
///   q = sum_j g_j e^(-x_j),  U = H = RT `<x>`,  F = G = -RT ln q,  S = (U - F)/T,  Cv = Cp = R (`<x^2>` - `<x>`^2),
/// where `<f>` = sum_j g_j f(x_j) e^(-x_j) / q (canonical averages over the levels).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElectronicContributions {
    pub partition_function: f64,
    pub internal_energy: f64,
    pub free_energy: f64,
    pub entropy: f64,
    pub heat_capacity: f64,
}

pub fn electronic_contributions(levels: &[(f64, f64)], temp: f64) -> ElectronicContributions {
    let rt = RGAS_AU * temp;
    let (mut q, mut sum_x, mut sum_x2) = (0.0, 0.0, 0.0);
    for &(eps, g) in levels {
        let x = CM1_TO_K * eps / temp;
        let w = g * (-x).exp();
        q += w;
        sum_x += w * x;
        sum_x2 += w * x * x;
    }
    let (mean, mean_sq) = (sum_x / q, sum_x2 / q);
    let internal_energy = rt * mean;
    let free_energy = -rt * q.ln();
    ElectronicContributions {
        partition_function: q,
        internal_energy,
        free_energy,
        entropy: (internal_energy - free_energy) / temp,
        heat_capacity: RGAS_AU * (mean_sq - mean * mean),
    }
}

/// `eval_thermo_with_electronic_levels` with the ground level alone, of degeneracy `multiplicity` (1 if not positive).
#[allow(clippy::too_many_arguments)]
pub fn eval_thermo(
    freqs_cm1: &[f64],
    brot_cm1: &[f64],
    symmetry_number: f64,
    mass_amu_total: f64,
    multiplicity: f64,
    temp: f64,
    pressure: f64,
    freq_cutoff: f64,
) -> ThermoResults {
    let ground = [(0.0, if multiplicity > 0.0 { multiplicity } else { 1.0 })];
    eval_thermo_with_electronic_levels(freqs_cm1, brot_cm1, symmetry_number, mass_amu_total, &ground, temp, pressure, freq_cutoff)
}

/// Thermochemistry with electronic levels (energy above the ground level in cm-1, degeneracy; `electronic_contributions`).
/// `symmetry_number` is the rotational symmetry number `sigma`
/// (`super::inertia::rotational_symmetry_number`); it divides `q_rot`.
#[allow(clippy::too_many_arguments)]
pub fn eval_thermo_with_electronic_levels(
    freqs_cm1: &[f64],
    brot_cm1: &[f64],
    symmetry_number: f64,
    mass_amu_total: f64,
    electronic_levels: &[(f64, f64)],
    temp: f64,
    pressure: f64,
    freq_cutoff: f64,
) -> ThermoResults {
    let mut thermo = ThermoResults {
        pfelec: 1.0,
        pftrans: 1.0,
        pfrot: 1.0,
        pfvib: 1.0,
        pftot: 1.0,
        uelec: 0.0,
        utrans: 0.0,
        urot: 0.0,
        uvib: 0.0,
        utherm: 0.0,
        utot: 0.0,
        helec: 0.0,
        htrans: 0.0,
        hrot: 0.0,
        hvib: 0.0,
        htherm: 0.0,
        htot: 0.0,
        felec: 0.0,
        ftrans: 0.0,
        frot: 0.0,
        fvib: 0.0,
        ftherm: 0.0,
        ftot: 0.0,
        gelec: 0.0,
        gtrans: 0.0,
        grot: 0.0,
        gvib: 0.0,
        gtherm: 0.0,
        gtot: 0.0,
        selec: 0.0,
        strans: 0.0,
        srot: 0.0,
        svib: 0.0,
        stherm: 0.0,
        stot: 0.0,
        cvelec: 0.0,
        cvtrans: 0.0,
        cvrot: 0.0,
        cvvib: 0.0,
        cvtherm: 0.0,
        cvtot: 0.0,
        cpelec: 0.0,
        cptrans: 0.0,
        cprot: 0.0,
        cpvib: 0.0,
        cptherm: 0.0,
        cptot: 0.0,
        zpe: 0.0,
        symmetry_number: if symmetry_number >= 1.0 { symmetry_number } else { 1.0 },
    };

    all_electronic(&mut thermo, electronic_levels, temp);
    all_translation(&mut thermo, mass_amu_total, pressure, temp);
    all_rotations(&mut thermo, brot_cm1, symmetry_number, temp);
    all_vibrations(&mut thermo, freqs_cm1, temp, freq_cutoff);

    thermo.utherm = thermo.uelec + thermo.utrans + thermo.urot + thermo.uvib;
    thermo.htherm = thermo.helec + thermo.htrans + thermo.hrot + thermo.hvib;
    thermo.stherm = thermo.selec + thermo.strans + thermo.srot + thermo.svib;
    thermo.ftherm = thermo.felec + thermo.ftrans + thermo.frot + thermo.fvib;
    thermo.gtherm = thermo.gelec + thermo.gtrans + thermo.grot + thermo.gvib;
    thermo.cvtherm = thermo.cvelec + thermo.cvtrans + thermo.cvrot + thermo.cvvib;
    thermo.cptherm = thermo.cpelec + thermo.cptrans + thermo.cprot + thermo.cpvib;

    thermo.utot = thermo.utherm + thermo.zpe;
    thermo.htot = thermo.htherm + thermo.zpe;
    thermo.ftot = thermo.ftherm + thermo.zpe;
    thermo.gtot = thermo.gtherm + thermo.zpe;

    thermo.stot = thermo.stherm;
    thermo.cvtot = thermo.cvtherm;
    thermo.cptot = thermo.cptherm;

    thermo.pftot = thermo.pfelec * thermo.pftrans * thermo.pfrot * thermo.pfvib;
    thermo
}

pub fn print_thermo(thermo: &ThermoResults, temp: f64, freq_cutoff: f64, elec_energy: Option<f64>) {
    let print_uhfg = |label: &str, u: f64, h: f64, f: f64, g: f64| {
        println!(
            "{:<14} {:>12.6}  {:>12.6}  {:>12.6}  {:>12.6}",
            label, u, h, f, g
        );
    };
    let print_scc = |label: &str, s: f64, cv: f64, cp: f64| {
        println!("{:<14} {:>12.6}  {:>12.6}  {:>12.6}", label, s, cv, cp);
    };

    println!();
    println!("========================= Thermochemistry =========================");
    println!("T = {:.2} K", temp);
    println!(
        "ZPE: {:>12.6} Eh  ({:>10.3} kcal/mol)",
        thermo.zpe,
        thermo.zpe * CM1_TO_KCAL / CM1_TO_HARTREE
    );
    println!("qRRHO cutoff: {:.1} cm-1", freq_cutoff);
    println!("Rotational symmetry number: {}", thermo.symmetry_number);

    println!();
    println!("---- Energy Contributions (Eh) ----");
    println!(
        "{:<14} {:>12}  {:>12}  {:>12}  {:>12}",
        "", "U", "H", "F", "G"
    );
    print_uhfg(
        "Electronic",
        thermo.uelec,
        thermo.helec,
        thermo.felec,
        thermo.gelec,
    );
    print_uhfg(
        "Trans",
        thermo.utrans,
        thermo.htrans,
        thermo.ftrans,
        thermo.gtrans,
    );
    print_uhfg("Rot", thermo.urot, thermo.hrot, thermo.frot, thermo.grot);
    print_uhfg("Vib", thermo.uvib, thermo.hvib, thermo.fvib, thermo.gvib);
    print_uhfg(
        "Thermal",
        thermo.utherm,
        thermo.htherm,
        thermo.ftherm,
        thermo.gtherm,
    );
    println!("{:-<66}", "");
    print_uhfg(
        "Total(Eh)",
        thermo.utot,
        thermo.htot,
        thermo.ftot,
        thermo.gtot,
    );
    print_uhfg(
        "Total(kcal/mol)",
        thermo.utot * AU_TO_KCAL,
        thermo.htot * AU_TO_KCAL,
        thermo.ftot * AU_TO_KCAL,
        thermo.gtot * AU_TO_KCAL,
    );

    println!();
    if let Some(e_elec) = elec_energy {
        println!("Electronic energy (Eh): {:>12.6}", e_elec);
        println!("Electronic + ZPE (Eh): {:>12.6}", e_elec + thermo.zpe);
        println!(
            "{:<14} {:>12}  {:>12}  {:>12}  {:>12}",
            "Total+E_elec", "U", "H", "F", "G"
        );
        print_uhfg(
            "Eh",
            e_elec + thermo.utot,
            e_elec + thermo.htot,
            e_elec + thermo.ftot,
            e_elec + thermo.gtot,
        );
    } else {
        println!("Electronic energy (Eh): n/a");
    }

    println!();
    println!("---- Entropy & Heat Capacities (Eh/K) ----");
    println!("{:<14} {:>12}  {:>12}  {:>12}", "", "S", "Cv", "Cp");
    print_scc("Electronic", thermo.selec, thermo.cvelec, thermo.cpelec);
    print_scc("Trans", thermo.strans, thermo.cvtrans, thermo.cptrans);
    print_scc("Rot", thermo.srot, thermo.cvrot, thermo.cprot);
    print_scc("Vib", thermo.svib, thermo.cvvib, thermo.cpvib);
    print_scc("Thermal", thermo.stherm, thermo.cvtherm, thermo.cptherm);
    println!("{:-<49}", "");
    print_scc("Total", thermo.stot, thermo.cvtot, thermo.cptot);
    println!(
        "S_total*T = {:>10.3} kcal/mol",
        thermo.stot * temp * AU_TO_KCAL
    );
}

/// Rotational symmetry number of a geometry in bohr (see
/// [`crate::normalmode::inertia::rotational_symmetry_number`]).
pub fn symmetry_number_from_coords(xyz_bohr: &[[f64; 3]], mass_amu: &[f64]) -> f64 {
    crate::normalmode::inertia::rotational_symmetry_number(xyz_bohr, mass_amu) as f64
}

pub fn brot_from_coords(xyz_bohr: &[[f64; 3]], mass_amu: &[f64]) -> Vec<f64> {
    let bohr_to_ang = 0.529_177_210_9;
    let mut xyz_ang = Vec::with_capacity(xyz_bohr.len());
    for c in xyz_bohr {
        xyz_ang.push([c[0] * bohr_to_ang, c[1] * bohr_to_ang, c[2] * bohr_to_ang]);
    }
    let brot = get_brot(&xyz_ang, &mass_amu.to_vec());
    vec![brot[0], brot[1], brot[2]]
}

fn all_electronic(thermo: &mut ThermoResults, electronic_levels: &[(f64, f64)], temp: f64) {
    let e = electronic_contributions(electronic_levels, temp);
    thermo.pfelec = e.partition_function;
    thermo.felec = e.free_energy;
    thermo.uelec = e.internal_energy;
    thermo.helec = e.internal_energy;
    thermo.selec = e.entropy;
    thermo.gelec = e.free_energy;
    thermo.cvelec = e.heat_capacity;
    thermo.cpelec = e.heat_capacity;
}

fn all_translation(thermo: &mut ThermoResults, mass_amu_total: f64, pressure: f64, temp: f64) {
    let RT = RGAS_AU * temp;
    let mass = mass_amu_total * AMU_TO_ELECMASS;

    let mut lam = f64::sqrt(TWOPI * mass * RT / HPLANCK_AU_SQ);
    lam = lam * lam * lam;

    let vol = RT / (pressure * PASCAL_TO_AU);
    let q0 = lam * vol;
    let pf = std::f64::consts::E * q0;

    let F = -RT * pf.ln();
    let U = 1.5 * RT;
    let H = 2.5 * RT;
    let S = (U - F) / temp;
    let G = H - temp * S;

    thermo.pftrans = pf;
    thermo.ftrans = F;
    thermo.utrans = U;
    thermo.htrans = H;
    thermo.strans = S;
    thermo.gtrans = G;

    thermo.cvtrans = 1.5 * RGAS_AU;
    thermo.cptrans = 2.5 * RGAS_AU;
}

/// Rigid-rotor partition function and its contributions.
///
/// A zero moment of inertia has an infinite (or, from roundoff, huge or
/// negative) rotational constant, not a zero one: `get_brot` divides by the
/// moment. Constants above 1e4 cm-1 (moments below ~0.002 amu A^2; H2's is
/// 0.28) count as zero moments. Three of them: an atom, no rotation. One: a
/// linear rotor, `q = T / (sigma theta)`, `U = RT`. None: the nonlinear rotor.
/// A single supplied constant is read as a linear rotor.
fn all_rotations(thermo: &mut ThermoResults, brot: &[f64], symmetry_number: f64, temp: f64) {
    let RT = RGAS_AU * temp;
    let sigma = if symmetry_number >= 1.0 { symmetry_number } else { 1.0 };
    let finite: Vec<f64> = brot.iter().copied().filter(|b| b.is_finite() && *b > 1.0e-12 && *b < 1.0e4).collect();

    if finite.is_empty() {
        thermo.pfrot = 1.0;
        thermo.frot = 0.0;
        thermo.urot = 0.0;
        thermo.hrot = 0.0;
        thermo.srot = 0.0;
        thermo.grot = 0.0;
        thermo.cvrot = 0.0;
        thermo.cprot = 0.0;
        return;
    }

    let (pf, dof) = if finite.len() < 3 {
        // Linear: the two equal constants perpendicular to the axis.
        let brot_cm1 = finite.iter().sum::<f64>() / finite.len() as f64;
        let theta_r = brot_cm1 * CM1_TO_K;
        ((temp / theta_r) / sigma, 2.0)
    } else {
        let a = finite[0] * CM1_TO_K;
        let b = finite[1] * CM1_TO_K;
        let c = finite[2] * CM1_TO_K;
        let q = f64::sqrt(PI) * temp.powf(1.5) / f64::sqrt(a * b * c) / sigma;
        (q, 3.0)
    };

    let F = -RT * pf.ln();
    let U = 0.5 * dof * RT;
    let H = U;
    let S = (U - F) / temp;
    let G = F;

    thermo.pfrot = pf;
    thermo.frot = F;
    thermo.urot = U;
    thermo.hrot = H;
    thermo.srot = S;
    thermo.grot = G;

    thermo.cvrot = 0.5 * dof * RGAS_AU;
    thermo.cprot = thermo.cvrot;
}

fn all_vibrations(thermo: &mut ThermoResults, freqs_cm1: &[f64], temp: f64, freq_cutoff: f64) {
    let RT = RGAS_AU * temp;

    let mut Uvib = 0.0;
    let mut Hvib = 0.0;
    let mut Fvib = 0.0;
    let mut Svib = 0.0;
    let mut Cvib = 0.0;
    let mut PFvib = 1.0;
    let mut zpe = 0.0;

    for &omega_cm1 in freqs_cm1 {
        if omega_cm1 <= 0.0 {
            continue;
        }

        zpe += 0.5 * omega_cm1 * CM1_TO_HARTREE;

        // `f64::exp(x) - 1.0` loses all precision by catastrophic
        // cancellation once x drops below ~1e-13 (as happens whenever a
        // "zero" TR mode's floating-point Eckart residual leaks through the
        // `> 0.0` frequency filter on the positive side), silently turning
        // U_mode/Cv_mode into +inf and poisoning every downstream
        // thermochemistry total. `exp_m1` is accurate for all x, including
        // this regime, and correctly recovers the finite classical
        // (equipartition) limit as x -> 0 instead of diverging.
        let x = (CM1_TO_K * omega_cm1) / temp;
        let ex_m1 = x.exp_m1();
        let ex = ex_m1 + 1.0;
        let U_mode = omega_cm1 * CM1_TO_HARTREE / ex_m1;
        let H_mode = U_mode;

        let Cv_mode = RGAS_AU * x * x * ex / (ex_m1 * ex_m1);

        // Grimme qRRHO mixing (Chem. Eur. J. 18, 9955 (2012)) for EVERY mode; the damping
        // w -> 1 makes high modes pure RRHO smoothly, and freq_cutoff = 0 gives RRHO.
        let S_mode = grimme_entropy_qrrho(omega_cm1, freq_cutoff, temp);

        let F_mode = U_mode - temp * S_mode;
        let PF_mode = f64::exp(-F_mode / RT);

        Uvib += U_mode;
        Hvib += H_mode;
        Svib += S_mode;
        Fvib += F_mode;
        Cvib += Cv_mode;
        PFvib *= PF_mode;
    }

    thermo.uvib = Uvib;
    thermo.hvib = Hvib;
    thermo.svib = Svib;
    thermo.fvib = Fvib;
    thermo.gvib = Fvib;

    thermo.cvvib = Cvib;
    thermo.cpvib = Cvib;
    thermo.pfvib = PFvib;
    thermo.zpe = zpe;
}

fn entropy_vib_rrho(omega_cm1: f64, temp: f64) -> f64 {
    if omega_cm1 <= 0.0 {
        return 0.0;
    }
    let x = (CM1_TO_K * omega_cm1) / temp;
    if x < 1.0e-12 {
        // The RRHO entropy genuinely diverges (+inf) as x -> 0 (the
        // `-ln(1 - exp(-x))` term ~ -ln(x)); this is a real feature of the
        // harmonic approximation for a vanishing frequency, not a floating-
        // point artifact, and is exactly why `grimme_entropy_qrrho` exists
        // for genuinely soft real modes. Below this threshold `x` is
        // indistinguishable from the floating-point residual of an
        // Eckart-projected translation/rotation, so contribute 0 rather
        // than +inf.
        return 0.0;
    }
    let term = x / x.exp_m1() - f64::ln(-(-x).exp_m1());
    RGAS_AU * term
}

fn entropy_free_rotor(omega_cm1: f64, temp: f64, bav_si: f64) -> f64 {
    if omega_cm1 <= 0.0 {
        return 0.0;
    }

    let omega_m1 = omega_cm1 * 100.0;
    let nu_s1 = CLIGHT_SI * omega_m1;
    let mu = PLANCK_SI / (8.0 * PI_SQ * nu_s1);
    let mu_prime = mu * bav_si / (mu + bav_si);

    let factor = 8.0 * PI.powi(3) * mu_prime * BOLTZMANN_SI * temp / (PLANCK_SI * PLANCK_SI);

    let s_si = RGAS_SI * (0.5 + 0.5 * factor.ln());
    s_si / J_PER_HARTREE_PER_MOL
}

fn grimme_damp(omega_cm1: f64, freq_cutoff_cm1: f64) -> f64 {
    let ratio = freq_cutoff_cm1 / omega_cm1;
    1.0 / (1.0 + ratio.powf(GRIMME_ALPHA))
}

fn grimme_entropy_qrrho(omega_cm1: f64, freq_cutoff_cm1: f64, temp: f64) -> f64 {
    if omega_cm1 <= 0.0 {
        return 0.0;
    }
    let w = grimme_damp(omega_cm1, freq_cutoff_cm1);
    let s_rrho = entropy_vib_rrho(omega_cm1, temp);
    let s_fr = entropy_free_rotor(omega_cm1, temp, GRIMME_BAV_SI);
    w * s_rrho + (1.0 - w) * s_fr
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_electronic_level_gives_the_degeneracy_factor() {
        // q = g0, F = -RT ln g0, U = H = Cv = 0, S = R ln g0: the former multiplicity model.
        let t = 298.15;
        let e = electronic_contributions(&[(0.0, 3.0)], t);
        assert_eq!(e.partition_function, 3.0);
        assert!((e.free_energy + RGAS_AU * t * 3.0_f64.ln()).abs() < 1e-18);
        assert_eq!((e.internal_energy, e.heat_capacity), (0.0, 0.0));
        assert!((e.entropy - RGAS_AU * 3.0_f64.ln()).abs() < 1e-18);
    }

    #[test]
    fn two_electronic_levels_follow_the_level_sums() {
        // OH X 2Pi: 2Pi_3/2 (g = 2) and 2Pi_1/2 at 139.7 cm-1 (g = 2), at 300 K; x = CM1_TO_K eps / T
        let (t, eps) = (300.0, 139.7);
        let x = CM1_TO_K * eps / t;
        let q = 2.0 + 2.0 * (-x).exp();
        let mean = 2.0 * x * (-x).exp() / q;
        let mean_sq = 2.0 * x * x * (-x).exp() / q;
        let rt = RGAS_AU * t;
        let e = electronic_contributions(&[(0.0, 2.0), (eps, 2.0)], t);
        assert!((e.partition_function - q).abs() < 1e-14);
        assert!((e.internal_energy - rt * mean).abs() < 1e-18);
        assert!((e.free_energy + rt * q.ln()).abs() < 1e-18);
        assert!((e.entropy - (rt * mean + rt * q.ln()) / t).abs() < 1e-18);
        assert!((e.heat_capacity - RGAS_AU * (mean_sq - mean * mean)).abs() < 1e-18);
        let hot = electronic_contributions(&[(0.0, 2.0), (eps, 2.0)], 1.0e7);
        assert!((hot.partition_function - 4.0).abs() < 1e-4);
        let cold = electronic_contributions(&[(0.0, 2.0), (eps, 2.0)], 2.0);
        assert!((cold.partition_function - 2.0).abs() < 1e-20 && cold.internal_energy.abs() < 1e-25 && cold.heat_capacity.abs() < 1e-25);
    }

    #[test]
    fn thermochemistry_with_electronic_levels_sums_them_and_one_level_is_the_multiplicity() {
        let levels = [(0.0, 2.0), (139.7, 2.0)];
        let with = eval_thermo_with_electronic_levels(&[3737.8], &[18.91], 1.0, 17.0027, &levels, 300.0, 101_325.0, 0.0);
        let e = electronic_contributions(&levels, 300.0);
        assert_eq!((with.pfelec, with.uelec, with.helec, with.selec, with.cvelec, with.cpelec), (e.partition_function, e.internal_energy, e.internal_energy, e.entropy, e.heat_capacity, e.heat_capacity));
        let one = eval_thermo_with_electronic_levels(&[3737.8], &[18.91], 1.0, 17.0027, &[(0.0, 2.0)], 300.0, 101_325.0, 0.0);
        let plain = eval_thermo(&[3737.8], &[18.91], 1.0, 17.0027, 2.0, 300.0, 101_325.0, 0.0);
        assert_eq!((one.pfelec, one.gtot, one.stot), (plain.pfelec, plain.gtot, plain.stot));
    }

    #[test]
    fn qrrho_entropy_mixes_every_mode() {
        // Grimme, Chem. Eur. J. 18, 9955 (2012): S = w S_RRHO + (1-w) S_free-rotor for every
        // mode, w = 1/(1+(nu0/nu)^4), mu' = mu Bav/(mu + Bav). Reference values evaluated
        // independently from these formulas at T = 298.15 K, nu0 = 100 cm-1, Bav = 1e-44 kg m^2.
        // Just above the cutoff the pure RRHO value would be 14.452781 (100.001) and
        // 11.180604 (150) J/mol/K.
        for (nu, s_ref) in [(100.001, 13.198430), (150.0, 11.028562)] {
            let thermo = eval_thermo(&[nu], &[1.0, 0.5, 0.25], 1.0, 18.0, 1.0, 298.15, 101_325.0, 100.0);
            let s_vib = thermo.svib * 1000.0 * AU_TO_KJ; // J/mol/K
            assert!(
                (s_vib - s_ref).abs() < 2.0e-3,
                "nu = {nu}: S_vib = {s_vib:.6} J/mol/K, reference = {s_ref:.6} J/mol/K"
            );
        }
    }
}
