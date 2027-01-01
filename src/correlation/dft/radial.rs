//! Atom-scaled radial quadrature for molecular DFT grids.
//!
//! A radial rule maps a finite set of nodes to radii from zero to infinity and
//! supplies dr weights. The molecular-grid builder multiplies each weight by
//! r squared and by a solid-angle-normalized Lebedev weight. Keeping that
//! convention here avoids a hidden four-pi factor.
//!
//! The initial rule is the M4 transformation from O. Treutler and R. Ahlrichs,
//! Journal of Chemical Physics 102, 346-354 (1995).

use anyhow::{bail, Result};
use std::f64::consts::{LN_2, PI};

/// Radial quadrature available to an atom-centred molecular grid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RadialScheme {
    /// Atom-scaled Treutler-Ahlrichs M4 mapping.
    #[default]
    TreutlerAhlrichsM4,
}

impl RadialScheme {
    /// Label printed in DFT calculation diagnostics.
    pub const fn name(self) -> &'static str {
        match self {
            Self::TreutlerAhlrichsM4 => "Treutler-Ahlrichs M4",
        }
    }
}

/// One positive radius and its one-dimensional dr quadrature weight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RadialPoint {
    /// Distance from the generating nucleus in bohr.
    pub radius: f64,
    /// Weight for integration over dr, before multiplication by r squared.
    pub weight: f64,
}

/// Constructs an ascending atom-specific radial rule.
///
/// nuclear_charge selects the scale parameter published for each element. The
/// first implementation supports H through Ra; the heavy-element extension follows the
/// tabulation in PySCF dft/radi.py. Unsupported elements are rejected
/// explicitly rather than silently receiving an arbitrary radius.
pub fn radial_grid(
    scheme: RadialScheme,
    point_count: usize,
    nuclear_charge: u8,
) -> Result<Vec<RadialPoint>> {
    if point_count == 0 {
        bail!("a DFT radial grid requires at least one point");
    }
    match scheme {
        RadialScheme::TreutlerAhlrichsM4 => treutler_ahlrichs_m4(point_count, nuclear_charge),
    }
}

/// Applies the M4 change of variables to Chebyshev angular nodes.
fn treutler_ahlrichs_m4(point_count: usize, nuclear_charge: u8) -> Result<Vec<RadialPoint>> {
    let charge = nuclear_charge as usize;
    let xi = TREUTLER_AHLRICHS_XI
        .get(charge)
        .copied()
        .filter(|value| *value > 0.0)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Treutler-Ahlrichs radial scaling is available for H through Ra, not Z={nuclear_charge}"
            )
        })?;

    let step = PI / (point_count + 1) as f64;
    let scale = xi / LN_2;
    let mut points = Vec::with_capacity(point_count);
    for index in 0..point_count {
        let angle = (index + 1) as f64 * step;
        let x = angle.cos();
        let one_plus_x = 1.0 + x;
        let one_minus_x = 1.0 - x;
        let logarithm = (0.5 * one_minus_x).ln();
        let powered = one_plus_x.powf(0.6);
        let radius = -scale * powered * logarithm;
        let derivative = step
            * angle.sin()
            * scale
            * powered
            * (-0.6 * logarithm / one_plus_x + 1.0 / one_minus_x);
        points.push(RadialPoint {
            radius,
            weight: derivative,
        });
    }

    // The transformed Chebyshev loop visits infinity toward zero. Ascending
    // radii give predictable shell order and make radial pruning easier later.
    points.reverse();
    debug_assert!(points
        .windows(2)
        .all(|pair| pair[0].radius < pair[1].radius));
    Ok(points)
}

/// Element-dependent M4 scale parameters for ghost and H through Ra.
///
/// Index zero is unused. H-Kr values are from Table I in the cited publication.
/// Rb-Ra use the extension tabulated in PySCF dft/radi.py:
/// <https://github.com/pyscf/pyscf/blob/master/pyscf/dft/radi.py>.
/// These positive scale factors place quadrature nodes; they are not ECP core
/// charges or relativistic corrections. Grid convergence must still be checked.
const TREUTLER_AHLRICHS_XI: [f64; 89] = [
    0.0, 0.8, 0.9, 1.8, 1.4, 1.3, 1.1, 0.9, 0.9, 0.9, 0.9, 1.4, 1.3, 1.3, 1.2, 1.1, 1.0, 1.0, 1.0,
    1.5, 1.4, 1.3, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.1, 1.1, 1.1, 1.1, 1.0, 0.9, 0.9, 0.9, 0.9,
    2.0, 1.7, 1.5, 1.5, 1.35, 1.35, 1.25, 1.2, 1.25, 1.3, 1.5, 1.5, 1.3, 1.2, 1.2, 1.15, 1.15, 1.15, 2.5, 2.2, 2.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 2.5, 2.1,
];
