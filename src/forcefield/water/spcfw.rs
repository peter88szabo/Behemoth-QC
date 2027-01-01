//! SPC/Fw energy and gradient over a set of waters inside a larger geometry.
//!
//! Intramolecular terms are the two harmonic O--H stretches and the harmonic
//! H--O--H bend of Eq. (1); intermolecular terms are Coulomb between all
//! site pairs of different waters and Lennard-Jones between oxygens, Eq. (2).
//! Nothing is evaluated within a molecule beyond the bonded terms, and no
//! pair is visited twice. Every pair is evaluated directly: at the water
//! counts this engine targets (tens, not thousands) a neighbour list would cost
//! more bookkeeping than it saves.
//!
//! Coordinates are bohr; the gradient buffer covers the *whole* geometry and
//! is accumulated into, so a caller can add QM/MM terms to the same buffer.

use anyhow::{ensure, Result};

use crate::forcefield::pairs::{accumulate_pair, intermolecular_pairs, site_places};
use crate::forcefield::parallel::add_gradient;

use super::parameters::SpcFwParameters;
use super::topology::WaterTopology;
use crate::forcefield::lennard_jones::LennardJonesPair;

/// Energy breakdown in Hartree.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SpcFwEnergy {
    pub stretch: f64,
    pub bend: f64,
    pub coulomb: f64,
    pub lennard_jones: f64,
}

/// Term-by-term sum, so a kernel split across threads can add its stripes
/// back together without flattening the breakdown into one number.
impl std::ops::AddAssign for SpcFwEnergy {
    fn add_assign(&mut self, other: Self) {
        self.stretch += other.stretch;
        self.bend += other.bend;
        self.coulomb += other.coulomb;
        self.lennard_jones += other.lennard_jones;
    }
}

impl SpcFwEnergy {
    pub fn total(&self) -> f64 {
        self.stretch + self.bend + self.coulomb + self.lennard_jones
    }
}

#[inline]
fn position(x: &[f64], i: usize) -> [f64; 3] {
    [x[3 * i], x[3 * i + 1], x[3 * i + 2]]
}

#[inline]
fn separation(x: &[f64], i: usize, j: usize) -> [f64; 3] {
    let a = position(x, i);
    let b = position(x, j);
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add(grad: &mut [f64], i: usize, g: [f64; 3]) {
    grad[3 * i] += g[0];
    grad[3 * i + 1] += g[1];
    grad[3 * i + 2] += g[2];
}

/// `0.5 k (r - r0)^2` between atoms `i` and `j`.
fn harmonic_stretch(x: &[f64], grad: &mut [f64], i: usize, j: usize, k: f64, r0: f64) -> Result<f64> {
    let d = separation(x, i, j);
    let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    ensure!(r > 0.0, "SPC/Fw stretch between coincident atoms {i} and {j}");
    let dr = r - r0;
    let scale = k * dr / r;
    add(grad, i, [scale * d[0], scale * d[1], scale * d[2]]);
    add(grad, j, [-scale * d[0], -scale * d[1], -scale * d[2]]);
    Ok(0.5 * k * dr * dr)
}

/// `0.5 k (theta - theta0)^2` for the angle `i--j--k` centred on `j`.
///
/// Harmonic in the angle itself, as the model specifies; the derivative goes
/// through `d theta = -d(cos theta) / sin theta`, which is well conditioned
/// for the bent geometries a water can reach.
fn harmonic_bend(
    x: &[f64],
    grad: &mut [f64],
    i: usize,
    j: usize,
    k: usize,
    force_constant: f64,
    theta0: f64,
) -> Result<f64> {
    let u = separation(x, i, j);
    let v = separation(x, k, j);
    let lu = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
    let lv = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    ensure!(lu > 0.0 && lv > 0.0, "SPC/Fw bend with a zero-length bond at atom {j}");
    let cos_t = ((u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / (lu * lv)).clamp(-1.0, 1.0);
    let sin_t = (1.0 - cos_t * cos_t).sqrt();
    ensure!(
        sin_t > 1.0e-10,
        "SPC/Fw bend at atom {j} is linear; the harmonic angle derivative is undefined there"
    );
    let theta = cos_t.acos();
    let dtheta = theta - theta0;
    let energy = 0.5 * force_constant * dtheta * dtheta;
    // dE/d(cos) = dE/dtheta * dtheta/dcos = k dtheta * (-1/sin)
    let de_dcos = -force_constant * dtheta / sin_t;
    let mut gi = [0.0; 3];
    let mut gk = [0.0; 3];
    for a in 0..3 {
        let dcos_du = v[a] / (lu * lv) - cos_t * u[a] / (lu * lu);
        let dcos_dv = u[a] / (lu * lv) - cos_t * v[a] / (lv * lv);
        gi[a] = de_dcos * dcos_du;
        gk[a] = de_dcos * dcos_dv;
    }
    add(grad, i, gi);
    add(grad, k, gk);
    add(grad, j, [-(gi[0] + gk[0]), -(gi[1] + gk[1]), -(gi[2] + gk[2])]);
    Ok(energy)
}

/// Evaluates SPC/Fw for every water in `topology` at coordinates `x` (bohr,
/// flat, the full geometry), accumulating into `grad` (Hartree/bohr, same
/// layout). Atoms outside the topology are untouched.
pub fn spcfw_energy_and_gradient(
    x: &[f64],
    topology: &WaterTopology,
    p: &SpcFwParameters,
    grad: &mut [f64],
) -> Result<SpcFwEnergy> {
    spcfw_energy_and_gradient_in(x, topology, p, None, grad)
}

/// As [`spcfw_energy_and_gradient`], in a periodic cell when one is given.
/// Under periodicity the intermolecular Coulomb is left to Ewald.
pub fn spcfw_energy_and_gradient_in(
    x: &[f64],
    topology: &WaterTopology,
    p: &SpcFwParameters,
    periodicity: Option<crate::forcefield::periodic::Periodicity<'_>>,
    grad: &mut [f64],
) -> Result<SpcFwEnergy> {
    ensure!(
        x.len() == grad.len() && x.len() % 3 == 0,
        "SPC/Fw coordinate and gradient buffers must be equal 3N-length slices"
    );
    let waters = topology.waters();
    let mut energy = SpcFwEnergy::default();

    for &[o, h1, h2] in waters {
        energy.stretch += harmonic_stretch(x, grad, o, h1, p.k_bond, p.r0)?;
        energy.stretch += harmonic_stretch(x, grad, o, h2, p.k_bond, p.r0)?;
        energy.bend += harmonic_bend(x, grad, h1, o, h2, p.k_angle, p.theta0)?;
    }

    // Intermolecular. Every pair of sites on different molecules, from the
    // shared cell-list walk; under periodicity the Coulomb part is Ewald's,
    // so only the oxygen-oxygen Lennard-Jones survives there.
    let charge = |slot: usize| if slot == 0 { p.q_o } else { p.q_h };
    let oo = LennardJonesPair { sigma: p.sigma_oo, epsilon: p.epsilon_oo };
    let molecules: Vec<Vec<usize>> = waters.iter().map(|w| w.to_vec()).collect();
    let periodic = periodicity.is_some();
    // Under periodicity Coulomb is Ewald's and only oxygen carries a
    // Lennard-Jones well, so only oxygens go into the walk: a ninth of the
    // pairs, and none of the wasted minimum-image arithmetic on hydrogens.
    let mut sites = site_places(&molecules);
    if periodic {
        sites.retain(|s| s.slot == 0);
    }
    let (inter, inter_gradient) = intermolecular_pairs::<SpcFwEnergy, _>(
        x,
        &sites,
        periodicity,
        |a, b, d, r2, e, g| {
            ensure!(r2 > 0.0, "SPC/Fw sites {} and {} coincide", a.atom, b.atom);
            if !periodic {
                let r = r2.sqrt();
                let qq = charge(a.slot) * charge(b.slot);
                e.coulomb += qq / r;
                let scale = -qq / (r2 * r);
                accumulate_pair(g, a.atom, b.atom, [scale * d[0], scale * d[1], scale * d[2]]);
            }
            if a.slot == 0 && b.slot == 0 {
                let mut gi = [0.0; 3];
                let mut gj = [0.0; 3];
                e.lennard_jones += oo.energy_and_gradient(d, &mut gi, &mut gj)?;
                accumulate_pair(g, a.atom, b.atom, gi);
            }
            Ok(())
        },
    )?;
    energy += inter;
    add_gradient(grad, &inter_gradient);
    Ok(energy)
}
