//! Normal input-file transport dispatch and matching molecular XC preparation.

use super::{Cli, FunctionalChoice};
use anyhow::{bail, ensure, Context, Result};
use ndarray::Array2;
use behemoth::correlation::dft::functionals::{Pbe, Spw92, Svwn5};
use behemoth::correlation::dft::{
    MolecularGrid, PreparedGgaXcIntegrator, PreparedXcIntegrator, SpinXcIntegrationResult,
};
use behemoth::molecule::Molecule;
use behemoth::reference::{OrbitalReference, ReferenceMethod};
use behemoth::transport::calculation_input::TransportMethod;

type XcCallback = Box<dyn FnMut(&Array2<f64>, &Array2<f64>) -> Result<SpinXcIntegrationResult>>;

/// Prepare the same spin-dependent functional and quadrature as the molecular
/// reference. Frozen XC is an explicit Hartree-only model. Semilocal response
/// does not silently omit hybrid Fock exchange; that combination is rejected.
fn prepare_xc(
    molecule: &Molecule,
    cli: &Cli,
    reference: &OrbitalReference<'_>,
    allow_frozen: bool,
) -> Result<XcCallback> {
    let input = cli.negf.as_ref().context("missing transport input")?;
    if allow_frozen
        && input
            .open
            .as_ref()
            .context("missing open-system settings")?
            .frozen_xc
    {
        return Ok(Box::new(|alpha, beta| {
            Ok(SpinXcIntegrationResult {
                xc_energy: 0.0,
                integrated_alpha_electrons: 0.0,
                integrated_beta_electrons: 0.0,
                alpha_xc_matrix: Array2::zeros(alpha.dim()),
                beta_xc_matrix: Array2::zeros(beta.dim()),
                timings: Default::default(),
            })
        }));
    }
    ensure!(matches!(reference.method,ReferenceMethod::Rks|ReferenceMethod::Uks),"self-consistent semilocal NEGF needs an RKS/UKS reference; xc_response=frozen explicitly selects Hartree-only feedback");
    let representation = reference
        .basis_representation
        .context("missing Gaussian AO representation")?;
    let grid = MolecularGrid::build(molecule, &cli.dft_grid)?;
    let budget = cli.max_memory_mb.unwrap_or(2000);
    let requested = cli.functional.as_deref().unwrap_or("svwn5");
    let native = crate::advanced::parse_native_xc(requested);
    if native == Some(FunctionalChoice::Pbe) {
        let integrator = PreparedGgaXcIntegrator::new(molecule, representation, grid, Pbe, budget)?;
        return Ok(Box::new(move |a, b| {
            integrator.integrate_unrestricted(a, b)
        }));
    }
    if native == Some(FunctionalChoice::Svwn5Legacy) {
        let integrator = PreparedXcIntegrator::new(molecule, representation, grid, Svwn5, budget)?;
        return Ok(Box::new(move |a, b| {
            integrator.integrate_unrestricted(a, b)
        }));
    }
    if native == Some(FunctionalChoice::SlaterPw92Legacy) {
        let integrator = PreparedXcIntegrator::new(molecule, representation, grid, Spw92, budget)?;
        return Ok(Box::new(move |a, b| {
            integrator.integrate_unrestricted(a, b)
        }));
    }
    #[cfg(feature = "libxc")]
    {
        use behemoth::correlation::dft::functionals::{
            libxc_semilocal_family, LibxcAssembledGga, LibxcAssembledLda, LibxcAssembledMgga,
            LibxcSemilocalFamily,
        };
        use behemoth::correlation::dft::PreparedMggaXcIntegrator;
        let spec = match native {
            Some(FunctionalChoice::Svwn5) => "lda_x+lda_c_vwn",
            Some(FunctionalChoice::SlaterPw92) => "lda_x+lda_c_pw",
            _ => crate::advanced::named_libxc_method(requested)
                .unwrap_or_else(|| requested.strip_prefix("libxc:").unwrap_or(requested)),
        };
        match libxc_semilocal_family(spec)? {
            LibxcSemilocalFamily::Lda=>{let integrator=PreparedXcIntegrator::new(molecule,representation,grid,LibxcAssembledLda::parse(spec)?,budget)?;Ok(Box::new(move |a,b|integrator.integrate_unrestricted(a,b)))},
            LibxcSemilocalFamily::Gga=>{let integrator=PreparedGgaXcIntegrator::new(molecule,representation,grid,LibxcAssembledGga::parse(spec)?,budget)?;Ok(Box::new(move |a,b|integrator.integrate_unrestricted(a,b)))},
            LibxcSemilocalFamily::Mgga=>{let integrator=PreparedMggaXcIntegrator::new(molecule,representation,grid,LibxcAssembledMgga::parse(spec)?,budget)?;Ok(Box::new(move |a,b|integrator.integrate_unrestricted(a,b)))},
            _=>bail!("open NEGF semilocal response does not include hybrid exchange; use a semilocal reference or explicitly choose xc_response=frozen"),
        }
    }
    #[cfg(not(feature = "libxc"))]
    {
        bail!("this transport functional requires the libxc feature; native legacy LDA/PBE remain available")
    }
}

/// Persist only completed open-SCF bias points before attempting the next one.
/// Write and flush a temporary sibling before atomically replacing the previous
/// checkpoint, so timeout/interrupt cannot leave a half-written JSON report.
/// This preserves converged observables, not a restart state for an unfinished
/// SCF iteration. The final output remains separate and requires full success.
fn write_checkpoint(output: &std::path::Path, report: &serde_json::Value) -> Result<()> {
    use std::io::Write;
    let checkpoint = output.with_extension("checkpoint.json");
    let temporary = checkpoint.with_extension(format!("json.tmp-{}", std::process::id()));
    let saved = (|| -> Result<()> {
        let file = std::fs::File::create(&temporary)?;
        let mut writer = std::io::BufWriter::new(file);
        serde_json::to_writer_pretty(&mut writer, report)?;
        writer.flush()?;
        writer.get_ref().sync_all()?;
        drop(writer);
        std::fs::rename(&temporary, &checkpoint)?;
        Ok(())
    })();
    if saved.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    saved.with_context(|| format!("saving converged NEGF points to {}", checkpoint.display()))?;
    println!("  saved converged NEGF points: {}", checkpoint.display());
    Ok(())
}

/// Run the requested transport calculation and write one reproducible report
/// in the calculation directory. Failed convergence propagates as an error;
/// no final result file is emitted from an unconverged open-system iteration.
pub(crate) fn run(molecule: &Molecule, cli: &Cli, reference: &OrbitalReference<'_>) -> Result<()> {
    let Some(input) = &cli.negf else {
        return Ok(());
    };
    let resolved = behemoth::transport::contact_selection::resolve(input, molecule, reference)?;
    let input = &resolved;
    println!("\n--- NEGF transport: {:?} ---", input.method);
    let report = match input.method {
        TransportMethod::Frozen => {
            behemoth::transport::reference_runner::frozen_reference(input, reference)?
        }
        TransportMethod::SelfConsistent => {
            behemoth::transport::molecular_scf::self_consistent_reference_with_checkpoint(
                input,
                molecule,
                reference,
                prepare_xc(molecule, cli, reference, true)?,
                |report| write_checkpoint(&input.output, report),
            )?
        }
        TransportMethod::Gw => behemoth::transport::molecular_gw::molecular_gw(
            input,
            molecule,
            reference,
            cli.max_memory_mb.unwrap_or(2000),
            prepare_xc(molecule, cli, reference, false)?,
        )?,
    };
    let file = std::fs::File::create(&input.output)
        .with_context(|| format!("creating NEGF output {}", input.output.display()))?;
    serde_json::to_writer_pretty(std::io::BufWriter::new(file), &report)?;
    crate::advanced::records::collect(|out| {
        out.insert("transport".into(), report);
    });
    println!("wrote transport results: {}", input.output.display());
    Ok(())
}
