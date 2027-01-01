//! Shared multipole-enhanced xTB response-kernel building blocks.
//!
//! The transition multipoles are built from exact contracted AO multipole
//! integrals. For atom resolution, each AO-pair contribution is assigned to the
//! atom of the AO pair in a Mulliken-style partition; heteroatomic AO pairs are
//! split equally between the two atoms. This keeps the l=0 limit compatible with
//! ordinary transition charges while using exact AO dipole/quadrupole integrals.

use anyhow::{ensure, Result};
use ndarray::{Array2, Array4};

pub(crate) const BOHR_TO_ANGSTROM: f64 = 0.529_177_210_903;

#[derive(Debug, Clone, Copy)]
pub(crate) struct MultipoleKernelOptions {
    pub(crate) lmax: usize,
    pub(crate) lambda_dipole: f64,
    pub(crate) lambda_quadrupole: f64,
    pub(crate) distance_floor_bohr: f64,
    pub(crate) exchange_alpha_inv_angstrom: f64,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Component {
    pub(crate) powers: [usize; 3],
    pub(crate) order: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct MultipoleKernelWorkspace {
    pub(crate) components: Vec<Component>,
    pub(crate) q_multipole: Array4<f64>,
    pub(crate) t_multipole: Array4<f64>,
}

pub(crate) fn build_multipole_workspace(
    overlap: &Array2<f64>,
    coefficients: &Array2<f64>,
    ao_to_atom: &[usize],
    atom_coords_bohr: &[[f64; 3]],
    gamma_atom: &Array2<f64>,
    atom_multipoles: Option<&[Vec<Array2<f64>>]>,
    options: &MultipoleKernelOptions,
) -> Result<MultipoleKernelWorkspace> {
    let (nao, norb) = coefficients.dim();
    ensure!(
        overlap.dim() == (nao, nao),
        "overlap shape mismatch in multipole-kernel builder"
    );
    ensure!(
        ao_to_atom.len() >= nao,
        "AO-to-atom map is too short in multipole-kernel builder"
    );
    let natoms = atom_coords_bohr.len();
    ensure!(
        gamma_atom.dim() == (natoms, natoms),
        "gamma matrix shape mismatch in multipole-kernel builder"
    );
    ensure!(
        options.lmax <= 2,
        "multipole-kernel builder currently supports lmax up to 2"
    );

    let components = components(options.lmax);
    let q_nested = if let Some(atom_multipoles) = atom_multipoles {
        transition_multipoles_from_exact_ao(
            coefficients,
            ao_to_atom,
            atom_multipoles,
            natoms,
            &components,
        )?
    } else {
        transition_multipoles_from_overlap_partition(
            overlap,
            coefficients,
            ao_to_atom,
            atom_coords_bohr,
            &components,
        )?
    };
    let q_multipole = pack_multipoles(&q_nested, norb);
    let t_multipole = build_t_multipole(atom_coords_bohr, gamma_atom, &components, options);
    Ok(MultipoleKernelWorkspace {
        components,
        q_multipole,
        t_multipole,
    })
}

pub(crate) fn contract_multipole_value(
    workspace: &MultipoleKernelWorkspace,
    atom_coords_bohr: &[[f64; 3]],
    options: &MultipoleKernelOptions,
    p_left: usize,
    q_left: usize,
    p_right: usize,
    q_right: usize,
    exchange_damped: bool,
) -> f64 {
    let natoms = atom_coords_bohr.len();
    let ncomp = workspace.components.len();
    let mut value = 0.0;
    for a in 0..natoms {
        for b in 0..natoms {
            let damping = if exchange_damped {
                exchange_damping(atom_coords_bohr[a], atom_coords_bohr[b], options)
            } else {
                1.0
            };
            if damping == 0.0 {
                continue;
            }
            for m in 0..ncomp {
                for n in 0..ncomp {
                    value += workspace.q_multipole[(a, m, p_left, q_left)]
                        * workspace.t_multipole[(a, b, m, n)]
                        * damping
                        * workspace.q_multipole[(b, n, p_right, q_right)];
                }
            }
        }
    }
    value
}

pub(crate) fn local_atom_weights(
    overlap: &Array2<f64>,
    coefficients: &Array2<f64>,
    ao_to_atom: &[usize],
    natoms: usize,
) -> Result<Array2<f64>> {
    let (nao, norb) = coefficients.dim();
    let mut weights = Array2::<f64>::zeros((natoms, norb));
    for mu in 0..nao {
        let atom_mu = ao_to_atom[mu];
        ensure!(atom_mu < natoms, "AO-to-atom index out of range");
        for nu in 0..nao {
            let s_mn = overlap[(mu, nu)];
            if s_mn.abs() < 1.0e-16 {
                continue;
            }
            for p in 0..norb {
                weights[(atom_mu, p)] += coefficients[(mu, p)] * s_mn * coefficients[(nu, p)];
            }
        }
    }
    Ok(weights)
}

pub(crate) fn symmetrize_tensor(v: &mut Array4<f64>) {
    let n = v.dim().0;
    let original = v.clone();
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    v[(p, q, r, s)] = 0.25
                        * (original[(p, q, r, s)]
                            + original[(q, p, s, r)]
                            + original[(r, s, p, q)]
                            + original[(s, r, q, p)]);
                }
            }
        }
    }
}

fn components(lmax: usize) -> Vec<Component> {
    let mut out = vec![Component {
        powers: [0, 0, 0],
        order: 0,
    }];
    if lmax >= 1 {
        out.extend([
            Component {
                powers: [1, 0, 0],
                order: 1,
            },
            Component {
                powers: [0, 1, 0],
                order: 1,
            },
            Component {
                powers: [0, 0, 1],
                order: 1,
            },
        ]);
    }
    if lmax >= 2 {
        out.extend([
            Component {
                powers: [2, 0, 0],
                order: 2,
            },
            Component {
                powers: [1, 1, 0],
                order: 2,
            },
            Component {
                powers: [1, 0, 1],
                order: 2,
            },
            Component {
                powers: [0, 2, 0],
                order: 2,
            },
            Component {
                powers: [0, 1, 1],
                order: 2,
            },
            Component {
                powers: [0, 0, 2],
                order: 2,
            },
        ]);
    }
    out
}

fn build_t_multipole(
    atom_coords: &[[f64; 3]],
    gamma_atom: &Array2<f64>,
    components: &[Component],
    options: &MultipoleKernelOptions,
) -> Array4<f64> {
    let natoms = atom_coords.len();
    let ncomp = components.len();
    let mut out = Array4::<f64>::zeros((natoms, natoms, ncomp, ncomp));
    for a in 0..natoms {
        for b in 0..natoms {
            for (m, cm) in components.iter().enumerate() {
                for (n, cn) in components.iter().enumerate() {
                    if cm.order != cn.order {
                        continue;
                    }
                    let scale = component_scale(cm.order, options);
                    if scale == 0.0 {
                        continue;
                    }
                    out[(a, b, m, n)] = scale
                        * multipole_interaction_kernel(
                            atom_coords[a],
                            atom_coords[b],
                            gamma_atom[(a, b)],
                            *cm,
                            *cn,
                            options.distance_floor_bohr,
                        );
                }
            }
        }
    }
    out
}

fn transition_multipoles_from_exact_ao(
    coefficients: &Array2<f64>,
    ao_to_atom: &[usize],
    atom_multipoles: &[Vec<Array2<f64>>],
    natoms: usize,
    components: &[Component],
) -> Result<Vec<Vec<Array2<f64>>>> {
    let (nao, norb) = coefficients.dim();
    ensure!(
        atom_multipoles.len() == natoms,
        "exact AO multipole atom count mismatch"
    );
    for (atom, by_component) in atom_multipoles.iter().enumerate() {
        ensure!(
            by_component.len() >= components.len(),
            "exact AO multipoles for atom {} do not cover requested lmax",
            atom + 1
        );
        for matrix in by_component.iter().take(components.len()) {
            ensure!(
                matrix.dim() == (nao, nao),
                "exact AO multipole matrix shape mismatch"
            );
        }
    }

    let mut out = (0..natoms)
        .map(|_| {
            components
                .iter()
                .map(|_| Array2::<f64>::zeros((norb, norb)))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();

    for mu in 0..nao {
        let atom_mu = ao_to_atom[mu];
        ensure!(atom_mu < natoms, "AO-to-atom index out of range");
        for nu in 0..nao {
            let atom_nu = ao_to_atom[nu];
            ensure!(atom_nu < natoms, "AO-to-atom index out of range");
            for (m, _) in components.iter().enumerate() {
                if atom_mu == atom_nu {
                    add_exact_ao_pair(
                        &mut out,
                        coefficients,
                        atom_mu,
                        m,
                        mu,
                        nu,
                        atom_multipoles[atom_mu][m][(mu, nu)],
                    );
                } else {
                    add_exact_ao_pair(
                        &mut out,
                        coefficients,
                        atom_mu,
                        m,
                        mu,
                        nu,
                        0.5 * atom_multipoles[atom_mu][m][(mu, nu)],
                    );
                    add_exact_ao_pair(
                        &mut out,
                        coefficients,
                        atom_nu,
                        m,
                        mu,
                        nu,
                        0.5 * atom_multipoles[atom_nu][m][(mu, nu)],
                    );
                }
            }
        }
    }
    Ok(out)
}

fn add_exact_ao_pair(
    out: &mut [Vec<Array2<f64>>],
    coefficients: &Array2<f64>,
    atom: usize,
    component: usize,
    mu: usize,
    nu: usize,
    integral: f64,
) {
    if integral.abs() < 1.0e-16 {
        return;
    }
    let norb = coefficients.ncols();
    for p in 0..norb {
        let c_mu_p = coefficients[(mu, p)];
        for q in 0..norb {
            out[atom][component][(p, q)] += c_mu_p * integral * coefficients[(nu, q)];
        }
    }
}

fn transition_multipoles_from_overlap_partition(
    overlap: &Array2<f64>,
    coefficients: &Array2<f64>,
    ao_to_atom: &[usize],
    atom_coords: &[[f64; 3]],
    components: &[Component],
) -> Result<Vec<Vec<Array2<f64>>>> {
    let (nao, norb) = coefficients.dim();
    let natoms = atom_coords.len();
    let mut out = (0..natoms)
        .map(|_| {
            components
                .iter()
                .map(|_| Array2::<f64>::zeros((norb, norb)))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();

    for mu in 0..nao {
        let atom_mu = ao_to_atom[mu];
        ensure!(atom_mu < natoms, "AO-to-atom index out of range");
        for nu in 0..nao {
            let atom_nu = ao_to_atom[nu];
            ensure!(atom_nu < natoms, "AO-to-atom index out of range");
            let s_mn = overlap[(mu, nu)];
            if s_mn.abs() < 1.0e-16 {
                continue;
            }
            let pair_center = midpoint(atom_coords[atom_mu], atom_coords[atom_nu]);
            for p in 0..norb {
                let c_mu_p = coefficients[(mu, p)];
                for q in 0..norb {
                    let base = c_mu_p * s_mn * coefficients[(nu, q)];
                    if atom_mu == atom_nu {
                        add_overlap_pair_multipole(
                            &mut out,
                            atom_mu,
                            components,
                            pair_center,
                            atom_coords,
                            p,
                            q,
                            base,
                        );
                    } else {
                        add_overlap_pair_multipole(
                            &mut out,
                            atom_mu,
                            components,
                            pair_center,
                            atom_coords,
                            p,
                            q,
                            0.5 * base,
                        );
                        add_overlap_pair_multipole(
                            &mut out,
                            atom_nu,
                            components,
                            pair_center,
                            atom_coords,
                            p,
                            q,
                            0.5 * base,
                        );
                    }
                }
            }
        }
    }
    Ok(out)
}

fn pack_multipoles(q: &[Vec<Array2<f64>>], norb: usize) -> Array4<f64> {
    let natoms = q.len();
    let ncomp = q.first().map_or(0, Vec::len);
    let mut out = Array4::<f64>::zeros((natoms, ncomp, norb, norb));
    for a in 0..natoms {
        for m in 0..ncomp {
            for p in 0..norb {
                for r in 0..norb {
                    out[(a, m, p, r)] = q[a][m][(p, r)];
                }
            }
        }
    }
    out
}

fn add_overlap_pair_multipole(
    out: &mut [Vec<Array2<f64>>],
    atom: usize,
    components: &[Component],
    pair_center: [f64; 3],
    atom_coords: &[[f64; 3]],
    p: usize,
    q: usize,
    value: f64,
) {
    for (m, component) in components.iter().enumerate() {
        let local = [
            pair_center[0] - atom_coords[atom][0],
            pair_center[1] - atom_coords[atom][1],
            pair_center[2] - atom_coords[atom][2],
        ];
        out[atom][m][(p, q)] += value * monomial(local, component.powers);
    }
}

fn component_scale(order: usize, options: &MultipoleKernelOptions) -> f64 {
    match order {
        0 => 1.0,
        1 => options.lambda_dipole,
        2 => options.lambda_quadrupole,
        _ => 0.0,
    }
}

fn exchange_damping(ra: [f64; 3], rb: [f64; 3], options: &MultipoleKernelOptions) -> f64 {
    let r = distance_bohr(ra, rb) * BOHR_TO_ANGSTROM;
    (-options.exchange_alpha_inv_angstrom * r).exp()
}

fn multipole_interaction_kernel(
    ra: [f64; 3],
    rb: [f64; 3],
    gamma: f64,
    left: Component,
    right: Component,
    floor: f64,
) -> f64 {
    let r = [ra[0] - rb[0], ra[1] - rb[1], ra[2] - rb[2]];
    let r2 = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).max(floor * floor);
    let order = left.order + right.order;
    if order == 0 {
        return gamma;
    }
    let direction = monomial(r, add_powers(left.powers, right.powers));
    let damping = r2.powf(-0.5 * order as f64);
    let sign = if right.order % 2 == 0 { 1.0 } else { -1.0 };
    sign * gamma * direction * damping
}

fn distance_bohr(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn midpoint(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        0.5 * (a[0] + b[0]),
        0.5 * (a[1] + b[1]),
        0.5 * (a[2] + b[2]),
    ]
}

fn monomial(x: [f64; 3], powers: [usize; 3]) -> f64 {
    x[0].powi(powers[0] as i32) * x[1].powi(powers[1] as i32) * x[2].powi(powers[2] as i32)
}

fn add_powers(a: [usize; 3], b: [usize; 3]) -> [usize; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_lmax_zero_matches_mulliken_partition() -> Result<()> {
        let overlap = Array2::eye(2);
        let coeff = Array2::eye(2);
        let gamma = Array2::from_elem((2, 2), 0.5);
        let exact = vec![vec![overlap.clone()], vec![overlap.clone()]];
        let options = MultipoleKernelOptions {
            lmax: 0,
            lambda_dipole: 1.0,
            lambda_quadrupole: 1.0,
            distance_floor_bohr: 1.0e-4,
            exchange_alpha_inv_angstrom: 2.0,
        };
        let workspace = build_multipole_workspace(
            &overlap,
            &coeff,
            &[0, 1],
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            &gamma,
            Some(&exact),
            &options,
        )?;
        assert_eq!(workspace.components.len(), 1);
        assert!((workspace.q_multipole[(0, 0, 0, 0)] - 1.0).abs() < 1.0e-12);
        assert!((workspace.q_multipole[(1, 0, 1, 1)] - 1.0).abs() < 1.0e-12);
        assert!(workspace.q_multipole[(0, 0, 1, 1)].abs() < 1.0e-12);
        Ok(())
    }
}
