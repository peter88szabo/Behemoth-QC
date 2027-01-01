//! Generic Cartesian checks for analytical-gradient objectives.
//! The numerical curvature is assembled from gradients at displaced geometries.
use anyhow::Result;
use ndarray::Array2;
use behemoth::molecule::Molecule;
use behemoth::normalmode::fd_hessian_coloured::{assemble_numerical_hessian, HessianAssembly};
use behemoth::optimizer::Objective;

use super::Cli;

/// Inverse of the historical XYZ reader scale, also exported for charge
/// sites. Use this precise reciprocal for geometry restarts. Rounding
/// to the CODATA conversion can shift a gradient near a projection cutoff.
pub(crate) use behemoth::embedding::BOHR_TO_ANGSTROM as XYZ_BOHR_TO_ANGSTROM;

/// Export the unprojected Cartesian derivative of the same total energy
/// used in the optimization. The ENGRAD protocol uses dE/dR in Eh/bohr,
/// with atoms in input order. Projected optimizer forces are unsuitable.
pub(crate) fn print_gradient(cli: &Cli, energy: f64, flat: &[f64]) -> Result<()> {
    anyhow::ensure!(flat.len() % 3 == 0, "Incomplete Cartesian gradient");
    let gradient = flat
        .chunks_exact(3)
        .map(|g| [g[0], g[1], g[2]])
        .collect::<Vec<_>>();
    crate::advanced::print_atomic_gradient("Final nuclear gradient", &gradient);
    super::embedding::write_engrad(cli, energy, &gradient)
}

/// Form the Cartesian Hessian (Eh/bohr²) by central differences of
/// analytical gradients at displacements of ±step bohr. Keep the same
/// electronic objective and grid plan for every member of the stencil.
fn gradient_hessian(
    mol: &Molecule,
    objective: &mut impl Objective,
    step: f64,
    verbosity: u8,
    assembly: HessianAssembly,
) -> Result<Array2<f64>> {
    let x = mol.xyz.iter().flatten().copied().collect::<Vec<_>>();
    assemble_numerical_hessian(&x, step, verbosity, assembly, |q| {
        let mut gradient = vec![0.0; q.len()];
        objective.gradient(q, &mut gradient)?;
        Ok(gradient)
    })
}

/// Check the vibrational curvature of a supplied IRC structure before
/// either branch starts. A negative roundoff eigenvalue in the rigid
/// subspace of a minimum must never define the downhill direction. Pass
/// this same unweighted Cartesian Hessian to the mass-weighted IRC solver
/// so the check requires no extra gradient evaluations.
pub(crate) fn irc_hessian(
    mol: &Molecule,
    objective: &mut impl Objective,
    step: f64,
    verbosity: u8,
) -> Result<Array2<f64>> {
    let h = gradient_hessian(mol, objective, step, verbosity, HessianAssembly::Dense)?;
    verify_saddle(mol, &h)?;
    Ok(h)
}

/// Report the Hessian or frequencies on the optimization surface. Keep
/// the central energy (Eh) for thermochemistry. A relaxed state dipole
/// derivative is unavailable, so the frequency table omits IR strengths.
pub(crate) fn hessian(
    mol: &Molecule,
    cli: &Cli,
    label: &str,
    energy: f64,
    objective: &mut super::AoOptimizerObjective,
) -> Result<()> {
    let step = crate::advanced::NUMERICAL_HESSIAN_STEP_BOHR;
    println!("{label} numerical Hessian from analytical gradients (step {step:.1e} bohr)");
    let h = gradient_hessian(
        mol,
        objective,
        step,
        cli.verbosity,
        crate::advanced::hessian_assembly_from_cli(cli),
    )?;
    crate::advanced::report_hessian_and_frequencies(mol, cli, energy, &h, None)
}

/// Require exactly one physically significant downhill vibrational mode
/// after mass weighting and projecting out translations and rotations.
/// The 5 cm^-1 tolerance matches the thermochemistry classifier. An
/// internal-coordinate Hessian alone can miss an out-of-plane distortion
/// at a planar geometry. The Cartesian Hessian is in Eh/bohr², the
/// molecular masses in amu and the positions in bohr.
pub(crate) fn verify_saddle(mol: &Molecule, hessian: &Array2<f64>) -> Result<()> {
    use behemoth::normalmode::{normal_modes, thermofuncs::freqs_au_to_cm1};

    let x = mol.xyz.iter().flatten().copied().collect::<Vec<_>>();
    let modes = normal_modes(&mol.mass, hessian, crate::advanced::detect_linear(&x, 1.0e-6), &x)?;
    let freqs = freqs_au_to_cm1(&modes.frequencies_au);
    let imaginary: Vec<_> = freqs.into_iter().filter(|&v| v < -5.0).collect();
    println!(
        "  Imaginary vibrational modes below -5 cm^-1 : {}",
        imaginary.len()
    );
    anyhow::ensure!(imaginary.len() == 1,
        "Expected a first-order saddle, found {} significant imaginary modes ({imaginary:.2?} cm^-1). Check the candidate geometry and the reaction coordinate.",
        imaginary.len());
    println!("  Imaginary frequency : {:.2}i cm^-1", -imaginary[0]);
    Ok(())
}
