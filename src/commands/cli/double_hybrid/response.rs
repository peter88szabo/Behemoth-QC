//! State-specific GGA double hybrids. Use the same frozen partition,
//! parent spin sector and a single unperturbed reference geometry.
//! A DH name with TDDFT can never take the ground-only PT2 path.
use super::{Cli, MethodChoice, TwoElectronChoice};
use anyhow::{bail, ensure, Result};
use behemoth::hamiltonian::tddft::{ExactResponseSolver, ExactSpinChannel, StateHessianSolver};
#[cfg(feature = "libxc")]
use {
    super::{DoubleHybridMethod, DoubleHybridOptions, Molecule, RksOptions},
    crate::advanced::cli::energy_ledger,
    behemoth::{
        correlation::double_hybrid::excited::{
            self, Amplitudes, Options, Scaling, Spin, State,
        },
    },
};

/// Independent of the optional libxc feature, so disabled builds can
/// still diagnose the user's input.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum PairInput {
    #[default]
    Raw,
    Unit,
    Plus,
}

/// Input overrides are effective coefficients. The slots are U_OS, U_SS,
/// T_OS, T_SS, in that order. Unspecified slots use the functional's
/// corresponding ground-state PT2 coefficient. No second prefactor.
#[derive(Clone, Debug, Default)]
pub(crate) struct ResponseControls {
    pub(crate) aux: Option<String>,
    /// Validated automatic choice at the input geometry. Kept apart from
    /// the user's literal so an implicit default never counts as a keyword.
    pub(crate) resolved_aux: Option<String>,
    pub(crate) freeze_parent: Option<bool>,
    pub(crate) amplitudes: Option<PairInput>,
    pub(crate) coefficients: [Option<f64>; 4],
}

impl ResponseControls {
    /// Correlation fitting also defines a consistent S0 energy and derivatives.
    pub(crate) fn requested(&self) -> bool {
        self.aux.is_some() || self.state_only()
    }
    /// Amplitude and state controls have no meaning in a ground-state job.
    pub(crate) fn state_only(&self) -> bool {
        self.freeze_parent.is_some()
            || self.amplitudes.is_some()
            || self.coefficients.iter().any(Option::is_some)
    }

    /// Keep the file and command-line spellings on one conversion path.
    pub(crate) fn set(&mut self, flag: &str, value: &str) -> Result<()> {
        let slot = match flag {
            "--double-hybrid-freeze-parent" => {
                self.freeze_parent = Some(crate::advanced::cli::input::parse_input_bool(value)?);
                return Ok(());
            }
            "--double-hybrid-aux" => {
                ensure!(
                    !value.trim().is_empty(),
                    "@double_hybrid aux requires a correlation fitting basis"
                );
                self.aux = Some(value.trim().to_owned());
                return Ok(());
            }
            "--double-hybrid-amplitudes" => {
                self.amplitudes = Some(match value.trim().to_ascii_lowercase().as_str() {
                    "raw" => PairInput::Raw,
                    "unit" => PairInput::Unit,
                    "x+y" | "plus" => PairInput::Plus,
                    _ => bail!("@double_hybrid amplitudes must be raw, unit or x+y"),
                });
                return Ok(());
            }
            "--double-hybrid-direct-os" => 0,
            "--double-hybrid-direct-ss" => 1,
            "--double-hybrid-indirect-os" => 2,
            "--double-hybrid-indirect-ss" => 3,
            _ => bail!("unknown double-hybrid option {flag}"),
        };
        let v = value.trim().parse::<f64>()?;
        ensure!(v.is_finite(), "{flag} must be finite");
        self.coefficients[slot] = Some(v);
        Ok(())
    }
}

/// The orbital and transition multipliers must differentiate the same
/// JK operator. Validate this before the SCF and reject solvent or other
/// models that would require additional stationary equations.
pub(super) fn validate(cli: &Cli) -> Result<()> {
    let request = &cli.exact_response;
    let o = request.resolved_options(cli);
    ensure!(
        cfg!(feature = "libxc"),
        "TD double hybrids require the libxc feature"
    );
    ensure!(cli.method==MethodChoice::Rks && cli.multiplicity==1
        && matches!(o.spin_channel,ExactSpinChannel::Singlet|ExactSpinChannel::Triplet)
        && !request.spin_flip,"TD double hybrids require a closed-shell RKS determinant and @tddft spin = singlet or triplet");
    ensure!(
        !cli.direct_scf && !cli.direct_scf_plain,
        "TD double hybrids use stored exact integrals or an explicitly fitted RI-JK reference"
    );
    if cli.two_electron == TwoElectronChoice::Rijk {
        ensure!(o.integral_source.is_fitted() &&
            o.integral_source.name().eq_ignore_ascii_case(&cli.jk_basis),
            "TD double hybrids on RI-JK require integrals = fitted in @tddft with the same JK basis (--tddft-ri)");
    } else {
        ensure!(cli.two_electron==TwoElectronChoice::Exact && !o.integral_source.is_fitted(),
            "Use exact TD integrals with a conventional reference or RKS-RIJK with integrals = fitted");
    }
    ensure!(
        matches!(
            o.solver,
            ExactResponseSolver::Dense | ExactResponseSolver::Auto
        ) && o.hessian_solver != StateHessianSolver::MatrixFree,
        "TD double hybrids use the dense parent response solver. Select auto or dense"
    );
    ensure!(request.degenerate_roots == 1 && !cli.gradient && !cli.hessian && !cli.freq
        && !cli.opt && !cli.opt_meci && !cli.opt_spincrossing && !cli.emission
        && cli.moldyn.is_none() && !cli.scan && !cli.conformer_search
        && !cli.has_new_optimizer_task(),
        "TD double hybrids support vertical excitation energies only");
    ensure!(request.follow_read.is_none() && request.follow_write.is_none(),
        "a vertical double-hybrid spectrum has no trajectory to track");
    ensure!(
        !cli.electric_properties
            && !cli.finite_field_dipole
            && !cli.finite_field_polarizability
            && cli.point_charge_file.is_none()
            && cli.counterpoise.is_none(),
        "TD double hybrids require a field-free isolated molecule"
    );
    ensure!(
        !cli.population && !cli.natural_orbitals && !cli.wf2molden && cli.localize.is_none(),
        "TD double-hybrid state analysis and orbital export are unavailable"
    );
    Ok(())
}

#[cfg(feature = "libxc")]
fn model(
    cli: &Cli,
    method: DoubleHybridMethod,
    pt: DoubleHybridOptions,
) -> Result<Options> {
    let request = &cli.exact_response;
    let o = request.resolved_options(cli);
    let spin = match o.spin_channel {
        ExactSpinChannel::Singlet => Spin::Singlet,
        ExactSpinChannel::Triplet => Spin::Triplet,
        _ => bail!("select singlet or triplet for a restricted TD double hybrid"),
    };
    let input = &cli.double_hybrid_response;
    let pair_auxiliary = super::pair_basis(cli)?;
    let amplitudes = match input.amplitudes.unwrap_or_default() {
        PairInput::Raw => Amplitudes::Raw,
        PairInput::Unit => Amplitudes::Unit,
        PairInput::Plus => Amplitudes::Plus,
    };
    let (os, ss) = method.pt2_coefficients();
    let [a, b, c, d] = input.coefficients;
    let scaling = input
        .coefficients
        .iter()
        .any(Option::is_some)
        .then_some(Scaling {
            direct: [a.unwrap_or(os), b.unwrap_or(ss)],
            indirect: [c.unwrap_or(os), d.unwrap_or(ss)],
        });
    Ok(Options {
        pairs: pt,
        spin,
        tda: request.tda,
        amplitudes,
        scaling,
        pair_auxiliary,
        freeze_parent: input.freeze_parent.unwrap_or(false),
    })
}

/// Label the electronic model and parent branch in vertical spectra.
#[cfg(feature = "libxc")]
fn label(method: DoubleHybridMethod, opt: &Options) -> String {
    let kind = if opt.tda { "TDA" } else { "TD" };
    let fit = if opt.pair_auxiliary.is_some() {
        " [RI pairs]"
    } else {
        ""
    };
    format!("{kind}-{} {:?}{fit}", method.name(), opt.spin)
}

#[cfg(feature = "libxc")]
fn parent_pair(
    x: &ndarray::Array2<f64>,
    y: &ndarray::Array2<f64>,
) -> Option<behemoth::hamiltonian::tddft::dominant::DominantConfiguration> {
    let mut norm = 0.0;
    let mut best = (0, 0, 0.0);
    for ((i, a), &forward) in x.indexed_iter() {
        let weight = (forward + y[(i, a)]).powi(2);
        norm += weight;
        if weight > best.2 {
            best = (i, a, weight);
        }
    }
    if norm <= 0.0 || !norm.is_finite() {
        return None;
    }
    let (i, a, weight) = best;
    Some(
        behemoth::hamiltonian::tddft::dominant::DominantConfiguration {
            spin: None,
            occupied: i,
            virtual_orbital: x.nrows() + a,
            below_homo: x.nrows() - 1 - i,
            above_lumo: a,
            weight: weight / norm,
        },
    )
}

/// Check that a large X does not determine the label if Y cancels it.
/// The first occupied row represents a hole removed by freeze_parent.
#[cfg(all(test, feature = "libxc"))]
#[test]
fn double_hybrid_parent_pair_includes_y_and_frozen_rows() {
    let x = ndarray::array![[0., 0.], [0., 2.], [3., 0.]];
    let y = ndarray::array![[0., 0.], [0., 0.], [-2., 0.]];
    let pair = parent_pair(&x, &y).unwrap();
    assert_eq!(pair.label(), "H-1 -> L+1");
    assert_eq!((pair.occupied, pair.virtual_orbital), (1, 4));
    assert!((pair.weight - 0.8).abs() < 1e-14);
    assert!(parent_pair(&x, &(-&x)).is_none());
}

/// Emit the signed U and T contributions for each state. Keeping the
/// reference and each perturbative component separate also makes a
/// spin-scaling run reproducible from the raw per-spin energies.
#[cfg(feature = "libxc")]
fn report(name: &str, opt: &Options, states: &[State]) {
    crate::advanced::records::collect(|out| {
        out.insert("spectrum_method".into(), serde_json::json!(name));
        out.insert("ground_energy_hartree".into(), serde_json::json!(states[0].ground));
        let rows = states.iter().map(|s| {
            serde_json::json!({
                "root": s.root, "spin": format!("{:?}", opt.spin),
                "energy_hartree": s.excitation,
                "energy_ev": s.excitation * crate::advanced::HARTREE_TO_EV,
                "parent_energy_hartree": s.parent,
                "total_energy_hartree": s.total,
            })
        }).collect();
        out.insert("excitations".into(), serde_json::Value::Array(rows));
    });
    let s = &states[0];
    println!("\n{name}  perturbative CIS(D) on the uncorrected hybrid roots");
    println!(
        "  Amplitudes {:?}   frozen occupied in pairs {}   dense parent response",
        opt.amplitudes, s.frozen_occupied
    );
    println!(
        "  Frozen occupied in parent response {}",
        if opt.freeze_parent {
            s.frozen_occupied
        } else {
            0
        }
    );
    if let Some(aux) = &opt.pair_auxiliary {
        println!("  RI basis for ground PT2, U and T = {aux}.");
    } else {
        println!("  Ground PT2, U and T use conventional pair integrals.");
    }
    println!(
        "  Variational reference        {:20.12} Hartree",
        s.reference
    );
    println!(
        "  Geometry-only corrections    {:20.12} Hartree",
        s.geometry
    );
    println!("  PT2 / U / T coefficients         OS            SS");
    for (row, [os, ss]) in ["Ground PT2", "Direct U", "Indirect T"]
        .into_iter()
        .zip(s.coefficients)
    {
        println!("    {row:<22} {os:13.8} {ss:13.8}");
    }
    println!(
        "  Ground PT2 unscaled OS, SS   {:16.10} {:16.10} Hartree",
        s.ground_pairs[0], s.ground_pairs[1]
    );
    println!(
        "  Scaled ground PT2            {:20.12} Hartree",
        s.ground - s.reference - s.geometry
    );
    println!("  Ground total energy          {:20.12} Hartree", s.ground);
    println!("\n  Parent order. Excitations in eV, final column in Hartree");
    println!(
        "  Root       Parent        Direct U     Indirect T       Corrected          Total E_I"
    );
    let ev = crate::advanced::HARTREE_TO_EV;
    for s in states {
        let scale = |u: [f64; 2], c: [f64; 2]| ev * (u[0] * c[0] + u[1] * c[1]);
        println!(
            "  {:4} {:14.8} {:14.8} {:14.8} {:15.8} {:20.12}",
            s.root,
            ev * s.parent,
            scale(s.direct, s.coefficients[1]),
            scale(s.indirect, s.coefficients[2]),
            ev * s.excitation,
            s.total
        );
    }
    println!("  Parent metric diagnostics. Energy separations in Hartree");
    println!("  Root        ||X||         ||Y||       nearest parent          min D");
    for s in states {
        let length = |a: &ndarray::Array2<f64>| a.iter().map(|x| x * x).sum::<f64>().sqrt();
        let gap = s
            .nearest_parent
            .map_or_else(|| "n/a".to_owned(), |d| format!("{d:.7e}"));
        println!(
            "  {:4} {:14.9} {:14.9} {:>19} {:14.7e}",
            s.root,
            length(&s.x),
            length(&s.y),
            gap,
            s.min_denominator
        );
        if s.nearest_parent.is_some_and(|d| d <= 1e-8) {
            println!("  Warning, unresolved parent root {}. Its correction can depend on the choice of eigenvectors in the degenerate subspace.", s.root);
        }
    }
    println!("  Unscaled pair channels and smallest absolute shifted denominator in Hartree");
    println!("  Root         U_OS           U_SS            T_OS            T_SS         min|D-w|");
    for s in states {
        println!(
            "  {:4} {:15.10} {:15.10} {:15.10} {:15.10} {:13.6e}",
            s.root,
            s.direct[0],
            s.direct[1],
            s.indirect[0],
            s.indirect[1],
            s.min_shifted_denominator
        );
    }
    println!("  Root    Dominant parent pair    Weight in |X+Y|^2");
    for s in states {
        if let Some(pair) = parent_pair(&s.x, &s.y) {
            println!(
                "  {:4}    {:<21}   {:.6}",
                s.root,
                pair.label(),
                pair.weight
            );
        }
        // A soft coupled mode can have large X and Y even with perfectly
        // regular pair denominators. Do not silently sort, discard the
        // mode or switch to TDA when the perturbative model breaks down.
        if (s.excitation - s.parent).abs() >= s.parent {
            println!("  Warning, the doubles shift for root {} is at least as large as the parent gap. Check the parent stability and perturbative validity.", s.root);
        }
    }
    if states.windows(2).any(|p| p[0].excitation > p[1].excitation) {
        println!("  Warning, the doubles correction changes the energy ordering. Root numbers still refer to the parent.");
    }
}

#[cfg(feature = "libxc")]
pub(super) fn run(
    m: &mut Molecule,
    cli: &Cli,
    method: DoubleHybridMethod,
    scf: RksOptions,
    pt: DoubleHybridOptions,
) -> Result<()> {
    let request = &cli.exact_response;
    let root = request.root;
    let opt = model(cli, method, pt)?;
    let name = label(method, &opt);
    if cli.two_electron == TwoElectronChoice::Rijk {
        println!("  RI-JK orbital and TD parent basis  {}", cli.jk_basis);
    }
    if let Some(omega) = method.omega() {
        println!(
            "  {} fixed omega = {omega:.4} bohr^-1   HF exchange SR {:.2} LR 1.00",
            method.name(),
            method.exact_exchange()
        );
        println!("  Short-range B88 (ITYH), LYP and full-range PT2/CIS(D)");
    }
        let n = request.options.number_of_roots.unwrap_or(root);
        let states = excited::spectrum(m, method, &scf, &opt, n)?;
        report(&name, &opt, &states);
        energy_ledger::record(method.name(), states[0].ground);
    Ok(())
}
