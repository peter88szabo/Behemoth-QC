//! Contributions of the projected PBE correlation kernel to cBSE gradients.
//! Units are hartree for orbital rotations and hartree/bohr for forces.
use crate::correlation::{bse::BseSpin, dft::RksResult, gw::OrbitalWindow};
use crate::molecule::Molecule;
use anyhow::{ensure, Result};
use ndarray::Array2;

type Mat = Array2<f64>;

/// Coefficient of δC=CU and explicit movement of the atomic quadrature.
pub(super) struct Local {
    pub rotation: Mat,
    pub explicit: Vec<[f64; 3]>,
}
impl Local {
    /// Add just the explicit nuclear contribution in Eh/bohr. The orbital
    /// part is already included in the quasiparticle or SCF adjoint.
    pub fn add_explicit(&self, g: &mut [[f64; 3]]) {
        debug_assert_eq!(self.explicit.len(), g.len());
        for (total, part) in g.iter_mut().flatten().zip(self.explicit.iter().flatten()) {
            *total += part;
        }
    }
}

/// Differentiate (X+Y)^T f_c (X+Y) once at fixed normalized amplitudes.
/// The response solve below accounts for relaxed reference orbitals.
#[cfg(feature = "libxc")]
#[allow(clippy::too_many_arguments)]
pub(super) fn local(
    mol: &Molecule,
    reference: &RksResult,
    spin: BseSpin,
    c: &Mat,
    window: &OrbitalWindow,
    kernel: Option<Mat>,
    x: &Mat,
    y: Option<&Mat>,
    state: usize,
    memory: usize,
) -> Result<Option<Local>> {
    use crate::correlation::dft::hessian::cbse_force::OpticalGrid;
    let Some(kernel) = kernel else {
        return Ok(None);
    };
    let mut plus = x.row(state).to_owned();
    if let Some(y) = y {
        plus += &y.row(state);
    }
    let expected = plus.dot(&kernel.dot(&plus));
    drop(kernel);
    let mut z = Mat::zeros((c.ncols(), c.ncols()));
    for (i, p) in window.active_occupied().enumerate() {
        for (a, q) in window.active_virtual().enumerate() {
            let t = 0.5 * plus[i * window.active_virtual_count() + a];
            z[(p, q)] = t;
            z[(q, p)] = t;
        }
    }
    let grid = OpticalGrid::new(
        mol,
        reference,
        c,
        window.occupied_orbitals(),
        z,
        spin == BseSpin::Triplet,
        memory,
    )?;
    // X and (in the coupled solver) Y remain live through the force pass.
    let force = grid.force(8 * (x.len() + y.map_or(0, |a| a.len())))?;
    ensure!(
        (force.value - expected).abs() < 5e-9 * (1. + expected.abs()),
        "inconsistent projected PBE curvature (grid {:.12e}, optical {:.12e} Eh)",
        force.value,
        expected
    );
    Ok(Some(Local {
        rotation: force.rotation,
        explicit: force.explicit,
    }))
}

/// Keep the ordinary and pure screening methods available without LibXC.
#[cfg(not(feature = "libxc"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn local(
    _: &Molecule,
    _: &RksResult,
    _: BseSpin,
    _: &Mat,
    _: &OrbitalWindow,
    kernel: Option<Mat>,
    _: &Mat,
    _: Option<&Mat>,
    _: usize,
    _: usize,
) -> Result<Option<Local>> {
    ensure!(
        kernel.is_none(),
        "PBE optical forces require the libxc feature"
    );
    Ok(None)
}
