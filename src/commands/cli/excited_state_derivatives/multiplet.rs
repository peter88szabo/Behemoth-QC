//! Matrix output for a whole degenerate excited-state subspace.
//! Each quantity transforms by orthogonal similarity within the subspace.
//! Keep all off-diagonal elements so a vibronic calculation can retain
//! the couplings. A single smooth branch need not exist.
use super::{Cli, ExcitedSurface, Molecule};
use anyhow::{ensure, Result};
use std::io::{BufWriter, Write};
use behemoth::hamiltonian::tddft::degenerate_excited_state_hessian;
use behemoth::normalmode::ir_intensity::{ir_intensities_analytic, reduced_masses_amu};
use behemoth::normalmode::normal_modes;

/// Evaluate the full matrix expansion at one geometry. The Cartesian
/// coordinate index is atom-major, xyz within each atom. Rows include
/// the identity part (ground-state energy, dispersion, etc.) only on
/// the diagonal. Avoid producing single-state thermochemical results
/// at a possible conical intersection.
pub(super) fn run(
    surface: &ExcitedSurface,
    molecule: &Molecule,
    cli: &Cli,
    mode: &str,
) -> Result<()> {
    ensure!(
        surface.analytical(molecule, cli),
        "degenerate_roots requires a supported analytical state Hessian at this geometry"
    );
    let count = cli.exact_response.degenerate_roots;
    let solvent = surface.hessian_solvent(molecule)?;
    let mut block = degenerate_excited_state_hessian(
        &mut molecule.clone(),
        &surface.options,
        &surface.response,
        &surface.specification,
        surface.root,
        count,
        cli.freq,
        solvent.as_ref(),
    )?;
    let correction = crate::advanced::dft_corrections_from_cli(cli, molecule)?;
    if correction != Default::default() {
        let (energy, dg) = super::super::optimization::finish_geometry_point(
            cli,
            molecule,
            block.energy,
            vec![[0.; 3]; molecule.natoms],
        )?;
        block.energy = energy;
        let dh = behemoth::dispersion::molecular_correction_hessian(molecule, &correction)?;
        for d in &mut block.elements[..count] {
            d.hessian += &dh;
            for (g, x) in d.gradient.iter_mut().zip(dg.iter().flatten()) {
                *g += *x;
            }
        }
    }
    let first = surface.root + 1;
    println!(
        "\n{mode} analytical degenerate Hessian for {} roots {} through {}",
        surface.specification,
        first,
        first + count - 1
    );
    println!(
        "  Common total energy                     {:.12} Eh",
        block.energy
    );
    println!(
        "  Electronic Hessian solver               {:?}",
        block.solver
    );
    println!(
        "  Maximum CPKS and eigenpair residuals    {:.4e} {:.4e}",
        block.residuals[0], block.residuals[1]
    );
    println!(
        "  Amplitude residual and adjoint mismatch {:.4e} {:.4e}",
        block.residuals[2], block.residuals[3]
    );
    println!(
        "  Complete block, elapsed seconds         {:.3}",
        block.total_seconds
    );
    println!("  The chosen electronic basis in this subspace is arbitrary. Keep all matrix elements together.");
    println!("  Indices are one-based. Cartesian rows follow the input atom order, x y z.");
    println!("  g in Eh/bohr, H in Eh/bohr^2, mu in e bohr and dmu in e.");
    // Emit round-trippable electronic blocks in the normal output. The
    // full Cartesian matrices avoid a second packed indexing convention.
    {
        let mut out = BufWriter::new(std::io::stdout().lock());
        for el in &block.elements {
            writeln!(
                out,
                "BEGIN STATE BLOCK {} {}",
                first + el.pair[0],
                first + el.pair[1]
            )?;
            writeln!(
                out,
                "mu {:.16e} {:.16e} {:.16e}",
                el.dipole[0], el.dipole[1], el.dipole[2]
            )?;
            for (i, &g) in el.gradient.iter().enumerate() {
                writeln!(out, "g {} {g:.16e}", i + 1)?;
                if let Some(d) = &el.dipole_derivatives {
                    writeln!(
                        out,
                        "dmu {} {:.16e} {:.16e} {:.16e}",
                        i + 1,
                        d[(i, 0)],
                        d[(i, 1)],
                        d[(i, 2)]
                    )?;
                }
                write!(out, "H {}", i + 1)?;
                for &h in el.hessian.row(i) {
                    write!(out, " {h:.16e}")?;
                }
                writeln!(out)?;
            }
            writeln!(out, "END STATE BLOCK")?;
        }
        out.flush()?;
    }
    if cli.freq {
        // Only the trace divided by the dimension defines a smooth surface
        // in general. Squaring the mean dipole derivative is a diagnostic
        // of this centroid and cannot be interpreted as mean intensity.
        let mean = block.centroid();
        println!("\nCentroid diagnostics only. Individual branches may split at first order.");
        println!(
            "Modes use the mean energy and IR uses the derivative of the mean permanent dipole."
        );
        println!("A vibronic spectrum requires the electronic couplings printed above.");
        let max_g = mean.gradient.iter().map(|g| g.abs()).fold(0., f64::max);
        println!("  Maximum centroid gradient {max_g:.4e} Eh/bohr");
        if max_g > 5e-4 {
            println!("  Warning: the centroid is away from a stationary geometry.");
        }
        let xyz = molecule.xyz.iter().flatten().copied().collect::<Vec<_>>();
        let linear = behemoth::molecule::detect_linear(&xyz, 1e-6);
        let nm = normal_modes(&molecule.mass, &mean.hessian, linear, &xyz)?;
        let mass = reduced_masses_amu(&molecule.mass, &nm.modes)?;
        let ir = mean
            .dipole_derivatives
            .as_ref()
            .map(|d| ir_intensities_analytic(&nm.modes, d))
            .transpose()?;
        super::print_state_frequencies(
            "Centroid of degenerate subspace",
            &nm.frequencies_au,
            linear,
            &mass,
            ir.as_deref(),
        )?;
    }
    Ok(())
}
