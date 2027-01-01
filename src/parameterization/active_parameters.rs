use anyhow::{anyhow, ensure, Result};

use crate::hamiltonian::xtb_hamiltonian::XtbParams;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Element {
    H,
    C,
    N,
    O,
    S,
    Cl,
}

impl Element {
    pub fn symbol(self) -> &'static str {
        match self {
            Self::H => "H",
            Self::C => "C",
            Self::N => "N",
            Self::O => "O",
            Self::S => "S",
            Self::Cl => "Cl",
        }
    }

    pub fn atom_type(self, params: &XtbParams) -> Result<usize> {
        params.attyp_from_label(self.symbol())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AtomicParamName {
    RepulsionAlpha,
    EffectiveCharge,
    DispersionSqrtQa,
    DispersionRcov,
    Gamma,
    ShellLevel { shell: usize },
    ShellEta { shell: usize },
    ShellKcn { shell: usize },
    ShellKpoly { shell: usize },
    ShellRcov { shell: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PairParamName {
    RepulsionScale,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GlobalParamName {
    RepulsionKexp,
    DispersionA1,
    DispersionA2,
    DispersionS8,
    ElectronegativityScale,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ActiveParam {
    Atomic {
        element: Element,
        name: AtomicParamName,
    },
    Pairwise {
        a: Element,
        b: Element,
        name: PairParamName,
    },
    Global {
        name: GlobalParamName,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ParameterTransform {
    Additive,
    MultiplicativeLog,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScaledActiveParam {
    pub parameter: ActiveParam,
    pub scale: f64,
    pub transform: ParameterTransform,
    pub prior_weight: f64,
}

impl ScaledActiveParam {
    pub fn additive(parameter: ActiveParam, scale: f64) -> Self {
        Self {
            parameter,
            scale,
            transform: ParameterTransform::Additive,
            prior_weight: 1.0,
        }
    }

    pub fn multiplicative_log(parameter: ActiveParam, log_scale: f64) -> Self {
        Self {
            parameter,
            scale: log_scale,
            transform: ParameterTransform::MultiplicativeLog,
            prior_weight: 1.0,
        }
    }
}

pub fn build_params_from_u(
    base: &XtbParams,
    active: &[ScaledActiveParam],
    u: &[f64],
) -> Result<XtbParams> {
    ensure!(
        active.len() == u.len(),
        "active parameter count ({}) and optimizer vector length ({}) differ",
        active.len(),
        u.len()
    );

    let mut params = base.clone();
    for (entry, &value) in active.iter().zip(u.iter()) {
        ensure!(value.is_finite(), "optimizer variable is not finite");
        apply_scaled_parameter(&mut params, entry, value)?;
    }
    Ok(params)
}

fn apply_scaled_parameter(params: &mut XtbParams, entry: &ScaledActiveParam, u: f64) -> Result<()> {
    match entry.parameter {
        ActiveParam::Atomic { element, name } => {
            let at = element.atom_type(params)?;
            apply_atomic_parameter(params, at, name, entry, u)
        }
        ActiveParam::Pairwise { a, b, name } => {
            let ia = a.atom_type(params)?;
            let ib = b.atom_type(params)?;
            apply_pair_parameter(params, ia, ib, name, entry, u)
        }
        ActiveParam::Global { name } => apply_global_parameter(params, name, entry, u),
    }
}

fn transformed(base: f64, entry: &ScaledActiveParam, u: f64) -> f64 {
    match entry.transform {
        ParameterTransform::Additive => base + entry.scale * u,
        ParameterTransform::MultiplicativeLog => base * (entry.scale * u).exp(),
    }
}

fn apply_atomic_parameter(
    params: &mut XtbParams,
    at: usize,
    name: AtomicParamName,
    entry: &ScaledActiveParam,
    u: f64,
) -> Result<()> {
    match name {
        AtomicParamName::RepulsionAlpha => {
            params.alpha[at] = transformed(params.alpha[at], entry, u)
        }
        AtomicParamName::EffectiveCharge => {
            params.zeff[at] = transformed(params.zeff[at], entry, u)
        }
        AtomicParamName::DispersionSqrtQa => {
            params.sqrt_qa[at] = transformed(params.sqrt_qa[at], entry, u)
        }
        AtomicParamName::DispersionRcov => {
            params.rcov_disp[at] = transformed(params.rcov_disp[at], entry, u)
        }
        AtomicParamName::Gamma => {
            let new_value = transformed(params.at_gamma[at], entry, u);
            params.at_gamma[at] = new_value;
            for shell in &mut params.basis[at] {
                shell.gamma = new_value;
            }
        }
        AtomicParamName::ShellLevel { shell } => {
            let sh = params
                .basis
                .get_mut(at)
                .and_then(|shells| shells.get_mut(shell))
                .ok_or_else(|| anyhow!("missing shell {} for atom type {}", shell, at + 1))?;
            sh.ha = transformed(sh.ha, entry, u);
        }
        AtomicParamName::ShellEta { shell } => {
            let sh = params
                .basis
                .get_mut(at)
                .and_then(|shells| shells.get_mut(shell))
                .ok_or_else(|| anyhow!("missing shell {} for atom type {}", shell, at + 1))?;
            sh.eta_sc = transformed(sh.eta_sc, entry, u);
        }
        AtomicParamName::ShellKcn { shell } => {
            let sh = params
                .basis
                .get_mut(at)
                .and_then(|shells| shells.get_mut(shell))
                .ok_or_else(|| anyhow!("missing shell {} for atom type {}", shell, at + 1))?;
            sh.k_cn = transformed(sh.k_cn, entry, u);
        }
        AtomicParamName::ShellKpoly { shell } => {
            let sh = params
                .basis
                .get_mut(at)
                .and_then(|shells| shells.get_mut(shell))
                .ok_or_else(|| anyhow!("missing shell {} for atom type {}", shell, at + 1))?;
            sh.k_poly = transformed(sh.k_poly, entry, u);
        }
        AtomicParamName::ShellRcov { shell } => {
            let sh = params
                .basis
                .get_mut(at)
                .and_then(|shells| shells.get_mut(shell))
                .ok_or_else(|| anyhow!("missing shell {} for atom type {}", shell, at + 1))?;
            sh.rcov = transformed(sh.rcov, entry, u);
        }
    }
    Ok(())
}

fn apply_pair_parameter(
    params: &mut XtbParams,
    ia: usize,
    ib: usize,
    name: PairParamName,
    entry: &ScaledActiveParam,
    u: f64,
) -> Result<()> {
    match name {
        PairParamName::RepulsionScale => {
            let n = params.nattyp;
            let ab = ia * n + ib;
            let ba = ib * n + ia;
            let new_value = transformed(params.pair_param[ab], entry, u);
            params.pair_param[ab] = new_value;
            params.pair_param[ba] = new_value;
        }
    }
    Ok(())
}

fn apply_global_parameter(
    params: &mut XtbParams,
    name: GlobalParamName,
    entry: &ScaledActiveParam,
    u: f64,
) -> Result<()> {
    match name {
        GlobalParamName::RepulsionKexp => params.kf = transformed(params.kf, entry, u),
        GlobalParamName::DispersionA1 => params.a1 = transformed(params.a1, entry, u),
        GlobalParamName::DispersionA2 => params.a2 = transformed(params.a2, entry, u),
        GlobalParamName::DispersionS8 => params.s8 = transformed(params.s8, entry, u),
        GlobalParamName::ElectronegativityScale => params.k_en = transformed(params.k_en, entry, u),
    }
    Ok(())
}
