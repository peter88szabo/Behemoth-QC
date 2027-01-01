//! Energy accounting for ground-state double hybrids, in Hartree.
use super::method::DoubleHybridMethod;

/// The SCF reference energy is kept separate from the final double-hybrid
/// total. Its density/orbitals are unrelaxed with respect to the PT2 term.
#[derive(Clone, Debug)]
pub struct DoubleHybridEnergy {
    pub method: DoubleHybridMethod,
    /// Variational hybrid reference including nuclei, but excluding PT2 and
    /// geometry-only corrections. Equal to the returned SCF total energy.
    pub reference_energy: f64,
    /// Unscaled KS-orbital doubles contributions, not HF-reference MP2.
    pub opposite_spin: f64,
    pub same_spin: f64,
    pub scaled_pt2: f64,
    /// Geometry-only CHG/D3/D4 correction; zero for an uncorrected recipe.
    pub dispersion_energy: f64,
    /// Explicitly requested basis correction, kept out of the SCF reference.
    pub gcp_energy: f64,
    pub total_energy: f64,
    /// Number of frozen spatial core orbitals (per spin in UKS).
    pub frozen_occupied: usize,
    pub smallest_denominator: f64,
    pub pt2_seconds: f64,
}

impl DoubleHybridEnergy {
    /// Print both unscaled spin components and their effective coefficients so
    /// reference-code comparisons can diagnose scaling/double-counting errors.
    pub fn print(&self) {
        let (c_os, c_ss) = self.method.pt2_coefficients();
        println!("\nDOUBLE-HYBRID ENERGY ({})", self.method.name());
        println!(
            "  Reference SCF energy / Eh : {:22.14}",
            self.reference_energy
        );
        println!("  Frozen occupied / spin   : {}", self.frozen_occupied);
        if let Some(omega) = self.method.omega() {
            println!(
                "  Exact exchange SR / LR   : {:.8} / 1.00000000  omega = {omega:.4} bohr^-1",
                self.method.exact_exchange()
            );
        } else {
            println!(
                "  Exact exchange fraction  : {:.8}",
                self.method.exact_exchange()
            );
        }
        println!(
            "  DFT correlation fraction : {:.8}",
            self.method.semilocal_correlation()
        );
        println!("  PT2 OS coefficient       : {:.8}", c_os);
        println!("  PT2 SS coefficient       : {:.8}", c_ss);
        println!("  Unscaled PT2 OS / Eh     : {:22.14}", self.opposite_spin);
        println!("  Unscaled PT2 SS / Eh     : {:22.14}", self.same_spin);
        println!("  Scaled PT2 / Eh          : {:22.14}", self.scaled_pt2);
        if let Some(recipe) = self.method.dispersion_description() {
            println!("  Dispersion recipe       : {}", recipe);
        }
        println!(
            "  Dispersion energy / Eh  : {:22.14}",
            self.dispersion_energy
        );
        if self.gcp_energy != 0.0 {
            println!("  gCP energy / Eh         : {:22.14}", self.gcp_energy);
        }
        println!("  Double-hybrid total / Eh : {:22.14}", self.total_energy);
        println!("  PT2 elapsed / s         : {:.3}", self.pt2_seconds);
        println!("  Orbitals and density are the hybrid-SCF reference (no PT2 relaxation).\n");
    }
}
