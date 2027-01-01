//! Check the default on a moving, deliberately coarse quadrature.
//! Energy variations and nuclear gradients are in Eh and Eh/bohr.

use super::RksOptions;
use crate::correlation::dft::GridPruning;
use crate::molecule::Molecule;
use anyhow::Result;

/// The two charge states exercise a closed shell (HeH⁺) and a true
/// doublet (HeH) with the same basis. The input is in angstrom and
/// the displacement is added to both coordinate arrays in bohr.
fn geometry(uks: bool, dz: f64) -> Molecule {
    let mut m = Molecule::new(
        "2
Polar diatomic
He 0 0 0
H 0 0 1.0
",
    )
    .charge(if uks { 0 } else { 1 })
    .multi(if uks { 2 } else { 1 })
    .basis("6-31g");
    m.xyz[1][2] += dz;
    m.atom[1].coord[2] += dz;
    m
}

/// Fixed topology isolates point and Becke-weight derivatives. Rebuilding
/// at each displacement prevents a frozen point cloud from passing this
/// check. The fine quadrature has its own discrete energy and derivative.
fn check(uks: bool, functional: &str, radial: usize, angular: usize) -> Result<()> {
    let mut options = RksOptions {
        energy_tolerance: 1e-12,
        density_tolerance: 1e-10,
        orbital_gradient_tolerance: 1e-10,
        verbosity: 0,
        ..Default::default()
    };
    assert!(
        options.grid_response,
        "library forces must include grid motion by default"
    );
    options.grid.radial_points = radial;
    options.grid.angular_points = angular;
    options.grid.pruning = GridPruning::None;
    options.grid.weight_cutoff = 0.0;
    let energy = |dz| -> Result<f64> {
        let mut m = geometry(uks, dz);
        Ok(if uks {
            m.density_functional_unrestricted_libxc(&options, functional)?
                .total_energy
        } else {
            m.density_functional_closed_shell_libxc(&options, functional)?
                .total_energy
        })
    };
    let gradient = |opt: &RksOptions| -> Result<Vec<[f64; 3]>> {
        let mut m = geometry(uks, 0.0);
        Ok(if uks {
            m.density_functional_unrestricted_libxc_gradient(opt, functional)?
                .gradient
        } else {
            m.density_functional_closed_shell_libxc_gradient(opt, functional)?
                .gradient
        })
    };
    let h = 2e-4;
    let numerical = (energy(h)? - energy(-h)?) / (2.0 * h);
    let g = gradient(&options)?;
    let delta = (g[1][2] - numerical).abs();
    let sum = (g[0][2] + g[1][2]).abs();
    println!("GRIDDEFAULT uks={uks} {functional} {radial}/{angular} analytic={:.10} fd={numerical:.10} error={delta:.3e} net={sum:.3e}",g[1][2]);
    assert!(
        delta < 3e-6 && sum < 1e-7,
        "uks={uks} {functional} grid {radial}/{angular}, error {delta} net {sum}"
    );

    if radial == 22 && functional == "gga_x_pbe+gga_c_pbe" {
        // The CLI sets this flag explicitly. Use the same convention
        // here and keep the old, approximate bare-library path testable.
        let mut explicit = options.clone();
        explicit.grid_response = true;
        assert!((gradient(&explicit)?[1][2] - g[1][2]).abs() < 1e-10);
        explicit.grid_response = false;
        let frozen = gradient(&explicit)?[1][2];
        println!(
            "GRIDDEFAULT fixed uks={uks} analytic={frozen:.10} error={:.3e}",
            (frozen - numerical).abs()
        );
        assert!(
            (frozen - numerical).abs() > 1e-5,
            "coarse control is insensitive to grid motion"
        );
    }
    Ok(())
}

/// LDA needs the motion of the sampled density, GGA adds its gradient,
/// and meta-GGA adds kinetic-energy density. Exchange in a global hybrid
/// is independent of the XC grid. Test its semilocal part as well.
#[test]
fn default_grid_response_differentiates_the_discrete_energy() -> Result<()> {
    for uks in [false, true] {
        for spec in [
            "lda_x+lda_c_vwn",
            "gga_x_pbe+gga_c_pbe",
            "hyb_gga_xc_pbeh",
            "mgga_x_tpss+mgga_c_tpss",
        ] {
            check(uks, spec, 22, 50)?;
            check(uks, spec, 50, 302)?;
        }
    }
    Ok(())
}
