//! Test a selected cBSE force against independent vertical energy differences.
//! Water has no symmetry-enforced degeneracy in this distorted geometry.
//! The fixed amplitudes and both displacements use the same frozen O 1s core.
use super::*;
use crate::correlation::bse::closed_shell_kohn_sham_bse_tda;
use crate::correlation::dft::{RksOptions, RksResult};
use crate::correlation::gw::closed_shell_kohn_sham_bse_gradient;

const XC: &str = "hyb_gga_xc_pbeh";

fn reference(h: f64) -> Result<(Molecule, RksResult, RksOptions)> {
    let mut m = Molecule::new(&water_xyz(&displaced(1, 1, h))).basis("sto-3g");
    let mut opt = kohn_sham::rks_options();
    opt.grid.radial_points = 35;
    opt.grid.angular_points = 110;
    let r = m.density_functional_closed_shell_libxc(&opt, XC)?;
    Ok((m, r, opt))
}

/// The vertical code projects the original KS poles. The gradient takes
/// the derivative of an independent static inverse in the evGW case.
/// Compare excitation energies in Eh and force components in Eh/bohr.
#[test]
fn cbse_both_multiplicities_and_screening_limits() -> Result<()> {
    let (mut center, r, o) = reference(0.)?;
    let (mut plus, rp, _) = reference(STEP_BOHR)?;
    let (mut minus, rm, _) = reference(-STEP_BOHR)?;
    for method in ["G0W0", "evGW", "evGW0"] {
        for tda in [false, true] {
            let mut gw = gw_options(QuasiparticleSolver::Newton, 1);
            gw.g0w0.regularisation = SelfEnergyRegularisation::Srg { flow: 50. };
            let op = BseOptions {
                gw,
                cbse: true,
                triplet: true,
                singlet: true,
                tamm_dancoff: tda,
                roots: 0,
                self_consistency: (method != "G0W0").then(|| tight_evgw(method == "evGW0")),
                kernel_broadening: 0.013,
                ..Default::default()
            };
            let vertical = |m: &mut Molecule, ks: &RksResult| -> Result<[f64; 2]> {
                let b = closed_shell_kohn_sham_bse_tda(m, ks, &op)?;
                assert!(b.self_consistency.as_ref().is_none_or(|it| it.converged));
                Ok([
                    b.singlet.unwrap().excitations[0],
                    b.triplet.unwrap().excitations[0],
                ])
            };
            let x = vertical(&mut center, &r)?;
            let p = vertical(&mut plus, &rp)?;
            let m = vertical(&mut minus, &rm)?;
            for (i, spin) in [BseSpin::Singlet, BseSpin::Triplet].into_iter().enumerate() {
                let result = closed_shell_kohn_sham_bse_gradient(
                    &mut center,
                    &r,
                    &o,
                    XC,
                    &op,
                    GwIntegralSource::Exact,
                    spin,
                    0,
                    &GwGradientOptions::default(),
                )?;
                let fd = (p[i] - m[i]) / (2. * STEP_BOHR);
                let actual = result.gradient[1][1];
                assert!(
                    (result.excitation_energy - x[i]).abs() < 2e-9,
                    "{method} {spin:?} TDA={tda} energy mismatch"
                );
                assert!(
                    (actual - fd).abs() < 3e-7,
                    "{method} {spin:?} TDA={tda} analytical {actual:.11} numerical {fd:.11}"
                );
            }
        }
    }
    Ok(())
}
