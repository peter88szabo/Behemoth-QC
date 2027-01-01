//! Shared, human-readable section formatting for electronic-structure jobs.

/// Common width used by human-readable section headings.
///
/// Iteration tables may be wider when their columns require it, but prose
/// headings should frame their content instead of spanning a terminal window.
pub(crate) const REPORT_WIDTH: usize = 76;

const MAJOR_RULE: &str =
    "============================================================================";

/// Detailed wall times measured before an SCF iteration begins.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct MolecularIntegralTimings<'a> {
    pub overlap_seconds: f64,
    pub kinetic_seconds: f64,
    pub nuclear_attraction_seconds: f64,
    pub basis_transformation_seconds: f64,
    pub eri_label: &'a str,
    pub eri_seconds: f64,
}

impl MolecularIntegralTimings<'_> {
    fn total_seconds(self) -> f64 {
        self.overlap_seconds
            + self.kinetic_seconds
            + self.nuclear_attraction_seconds
            + self.basis_transformation_seconds
            + self.eri_seconds
    }
}

/// Starts a visually isolated major calculation phase.
pub(crate) fn print_major_section(title: &str) {
    println!();
    println!("{MAJOR_RULE}");
    println!("{title:^REPORT_WIDTH$}");
    println!("{MAJOR_RULE}");
    println!();
}

/// Reports completion of the AO molecular-integral setup before SCF starts.
pub(crate) fn print_molecular_integral_timings(timings: MolecularIntegralTimings<'_>) {
    println!();
    println!("{MAJOR_RULE}");
    println!("{:^REPORT_WIDTH$}", "Molecular integrals completed");
    println!("{MAJOR_RULE}");
    println!(
        "  Overlap matrix                         {:>12.6} s",
        timings.overlap_seconds
    );
    println!(
        "  Kinetic-energy matrix                  {:>12.6} s",
        timings.kinetic_seconds
    );
    println!(
        "  Nuclear-attraction matrix              {:>12.6} s",
        timings.nuclear_attraction_seconds
    );
    println!(
        "  AO representation transformation       {:>12.6} s",
        timings.basis_transformation_seconds
    );
    println!(
        "  {:<38} {:>12.6} s",
        timings.eri_label, timings.eri_seconds
    );
    println!("  ----------------------------------------------------------------------");
    println!(
        "  Complete molecular-integral setup       {:>12.6} s",
        timings.total_seconds()
    );
    println!("{MAJOR_RULE}");
    println!();
}

/// Prints an unmistakable centered success marker after an SCF table.
pub(crate) fn print_scf_converged_banner(method: &str, iterations: usize) {
    println!();
    println!("{:^REPORT_WIDTH$}", "SCF successfully converged");
    println!(
        "{:^REPORT_WIDTH$}",
        format!("{method} completed in {iterations} iterations")
    );
    println!();
}
