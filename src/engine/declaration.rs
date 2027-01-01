//! Interpret a method line and a sequence of requested operations.
//! Never silently ignore an unknown model, modifier or solver.

use super::{method::normalize, Calculation, Excitations, Method, Spin, Task};
use anyhow::{bail, ensure, Context, Result};

fn tokens(line: &str) -> impl Iterator<Item = &str> {
    line.split(|c: char| c.is_whitespace() || c == ',')
        .filter(|s| !s.is_empty())
}

pub(super) fn set_fit(old: &mut Option<bool>, value: bool) -> Result<()> {
    ensure!(
        old.is_none_or(|v| v == value),
        "contradictory integral settings"
    );
    *old = Some(value);
    Ok(())
}

pub(super) fn parse(line: &str, functional: Option<&str>, tasks: &str) -> Result<Calculation> {
    let mut spin = Spin::Auto;
    let mut choice = None;
    let mut model = None;
    let mut fit = None;
    let mut td = None;
    let mut opt = None;
    let mut optical = None;
    let (mut hessian, mut freq, mut numerical, mut grad, mut thermo) =
        (false, false, false, false, false);
    let mut dipole = false;
    let mut orbitals = false;
    for tok in tokens(line) {
        let key = normalize(tok);
        let keyword = if let Some(pref) = key.strip_suffix("norijk") {
            set_fit(&mut fit, false)?;
            pref
        } else if let Some(pref) = key.strip_suffix("rijk") {
            set_fit(&mut fit, true)?;
            pref
        } else {
            key.as_str()
        };
        if keyword.is_empty() {
            continue;
        }
        match keyword {
            "rhf" | "hf" | "uhf" | "rohf" | "dft" | "rks" | "uks" => {
                ensure!(choice.is_none(), "multiple SCF references");
                spin = match keyword {
                    "rhf" | "rks" => Spin::Restricted,
                    "uks" | "uhf" => Spin::Unrestricted,
                    "rohf" => Spin::RestrictedOpenShell,
                    _ => Spin::Auto,
                };
                choice = Some(matches!(keyword, "rks" | "uks" | "dft"));
            }
            "tdhf" | "cis" | "tdhftda" | "tddft" | "tddfttda" | "tda" => {
                set_response(keyword, &mut td, &mut choice)?;
            }
            _ => {
                ensure!(
                    model.is_none(),
                    "multiple electronic models in method '{line}'"
                );
                let method = tok.parse::<Method>()?;
                if matches!(
                    keyword,
                    "ump2" | "riump2" | "uccsd" | "uccsd(t)" | "riuccsd" | "riuccsd(t)"
                ) {
                    ensure!(
                        spin == Spin::Auto || spin == Spin::Unrestricted,
                        "incompatible open-shell reference"
                    );
                    spin = Spin::Unrestricted;
                }
                model = Some(method);
            }
        }
    }
    for tok in tokens(tasks) {
        let k = normalize(tok);
        match k.as_str() {
            "energy" | "sp" | "singlepoint" => {}
            "adiabatic" | "vibronic" | "raman" | "resonanceraman" => {
                ensure!(optical.is_none(), "choose one spectroscopy task");
                optical = Some(match k.as_str() {
                    "adiabatic" => Task::Adiabatic,
                    "vibronic" => Task::Vibronic,
                    "raman" => Task::Raman,
                    _ => Task::ResonanceRaman,
                });
            }
            "grad" | "gradient" | "engrad" | "force" | "forces" => grad = true,
            "hess" | "hessian" | "numhess" | "numhessian" => {
                hessian = true;
                numerical |= k.starts_with("num");
            }
            "freq" | "frequencies" | "frequency" | "numfreq" => {
                freq = true;
                numerical |= k == "numfreq";
            }
            "thermo" | "thermochemistry" => {
                freq = true;
                thermo = true;
            }
            "opt" | "optimize" | "optimization" | "ts" | "optts" | "tsopt" | "irc" => {
                ensure!(opt.is_none(), "choose a single geometry job");
                opt = Some(match k.as_str() {
                    "ts" | "optts" | "tsopt" => Task::TransitionState,
                    "irc" => Task::Irc,
                    _ => Task::Optimize,
                });
            }
            "dipole" => dipole = true,
            "orbitals" => orbitals = true,
            "tda" | "tddft" | "tddfttda" | "cis" | "tdhf" | "tdhftda" => {
                set_response(&k, &mut td, &mut choice)?
            }
            _ => bail!("unsupported task '{tok}'"),
        }
    }
    if let Some(f) = functional {
        ensure!(
            model.is_none(),
            "supply the functional once, inline or as a separate keyword"
        );
        model = Some(Method::functional(f)?);
        ensure!(
            model.as_ref().is_some_and(Method::uses_dft),
            "expected a DFT functional"
        );
    }
    let method = match model {
        Some(m) => m,
        None if choice == Some(false) => Method::HartreeFock,
        None if choice == Some(true) => bail!("RKS, UKS and DFT need a functional"),
        None => bail!("no electronic method specified"),
    };
    if let Some(dft) = choice {
        ensure!(
            dft == method.uses_dft() && !matches!(method, Method::Gfn1Xtb),
            "SCF reference and electronic model disagree"
        );
    }
    let mut job = Calculation::new(method, "", "");
    job.spin = spin;
    job.control.ri_jk = fit;
    job.control.numerical_hessian = numerical;
    job.control.dipole = dipole;
    job.control.orbitals = orbitals;
    // Vibrational jobs include the ideal-gas correction unless disabled.
    job.control.thermochemistry = freq || thermo;
    job.task = if let Some(task) = optical {
        ensure!(
            !grad && !freq && !hessian && !dipole && !orbitals && opt.is_none(),
            "spectroscopy is a standalone task, use @adiabatic to select relaxation"
        );
        task
    } else if freq || hessian {
        ensure!(
            opt != Some(Task::Irc),
            "an IRC and frequency job need separate inputs"
        );
        job.control.relax = opt;
        if freq {
            Task::Frequencies
        } else {
            Task::Hessian
        }
    } else if let Some(t) = opt {
        t
    } else if grad {
        Task::Gradient
    } else {
        Task::Energy
    };
    if let Some(tda) = td {
        job.excitations = Some(Excitations {
            tda,
            ..Default::default()
        });
    }
    Ok(job)
}

fn set_response(value: &str, td: &mut Option<bool>, choice: &mut Option<bool>) -> Result<()> {
    if value != "tda" {
        let dft = matches!(value, "tddft" | "tddfttda");
        ensure!(
            choice.is_none_or(|ref_| ref_ == dft),
            "incompatible excitation and reference model"
        );
        *choice = Some(dft);
    }
    *td = Some(td.unwrap_or(false) || value == "cis" || value.ends_with("tda"));
    Ok(())
}
