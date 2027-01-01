//! Wall-clock breakdown of an excited-state gradient, reported by default.
//!
//! An excited-state gradient is not one calculation but a chain of them, and
//! until this existed the chain reported a single total. That total cannot
//! answer the only question anyone asks of it -- *where did the time go* --
//! because the answer moves between the reference SCF, the Casida solve, the
//! Z-vector equation and the two-particle contraction depending on system
//! size, functional rung and integral backend.
//!
//! Two decisions are deliberate. The reference SCF's and ground-state
//! gradient's own breakdowns are carried **verbatim** rather than summarised,
//! so a comparison against another program can be made phase by phase instead
//! of only on the total. And the report is printed unconditionally rather than
//! behind a verbosity flag: a timing that appears only when asked for is one
//! nobody compares.

use crate::correlation::dft::RksTimings;

/// The ground-state nuclear gradient's own breakdown, copied out before the
/// reference result is taken apart.
///
/// Small and `Copy` on purpose: the unrestricted driver destructures its
/// `UksGradientResult` into the pieces `assemble` needs, so by the time the
/// timings are wanted the result no longer exists to borrow from.
#[derive(Clone, Copy, Debug, Default)]
pub struct GroundGradientTimings {
    pub one_electron_seconds: f64,
    pub two_electron_seconds: f64,
    pub xc_seconds: f64,
    pub pulay_seconds: f64,
    pub nuclear_repulsion_seconds: f64,
    pub gradient_seconds: f64,
    pub wall_time_seconds: f64,
}

impl GroundGradientTimings {
    pub fn from_unrestricted(ground: &crate::correlation::dft::UksGradientResult) -> Self {
        Self {
            one_electron_seconds: ground.one_electron_gradient_seconds,
            two_electron_seconds: ground.two_electron_gradient_seconds,
            xc_seconds: ground.xc_gradient_seconds,
            pulay_seconds: ground.pulay_gradient_seconds,
            nuclear_repulsion_seconds: ground.nuclear_repulsion_gradient_seconds,
            gradient_seconds: ground.gradient_seconds,
            wall_time_seconds: ground.wall_time_seconds,
        }
    }
}

/// Every stage of an excited-state gradient, in seconds.
#[derive(Clone, Debug, Default)]
pub struct ExcitedStateGradientTimings {
    // -- ground state, energy ------------------------------------------------
    /// The reference SCF's own breakdown, exactly as the ground state reports.
    pub ground_state: RksTimings,
    /// SCF cycles the reference took.
    pub ground_state_iterations: usize,

    // -- ground state, gradient ---------------------------------------------
    pub ground_one_electron_gradient_seconds: f64,
    pub ground_two_electron_gradient_seconds: f64,
    pub ground_xc_gradient_seconds: f64,
    pub ground_pulay_gradient_seconds: f64,
    pub ground_nuclear_repulsion_gradient_seconds: f64,
    /// The ground-state nuclear gradient, complete.
    pub ground_gradient_seconds: f64,
    /// Reference SCF plus its gradient, wall clock.
    pub ground_total_seconds: f64,

    // -- excited state, energy ----------------------------------------------
    /// Response two-electron integral preparation.
    pub response_integral_seconds: f64,
    /// Building the response operator: kernel setup, quadrature preparation.
    pub operator_setup_seconds: f64,
    /// The Casida eigenvalue problem itself.
    pub casida_solve_seconds: f64,
    /// Which form of it was solved.
    pub casida_mode: &'static str,
    /// Iterations the Casida solve took. Without it a slow solve and a
    /// slowly-converging one are indistinguishable, and they need opposite
    /// fixes: cheaper applications versus a better preconditioner.
    pub casida_iterations: usize,
    /// None for direct diagonalization. Low-memory Davidson applies this
    /// cap per root and reports the total iteration count across roots.
    pub casida_iteration_limit: Option<usize>,
    /// Maximum residual over every solved root, and its target (Eh).
    pub casida_residual: f64,
    pub casida_tolerance: f64,
    /// Relative convergence target of the Z-vector solve.
    pub zvector_tolerance: f64,
    /// Quadrature points, which scale every exchange-correlation term and are
    /// the first thing to check when comparing against another program.
    pub grid_points: usize,

    // -- excited state, gradient --------------------------------------------
    /// The Z-vector equation and the relaxed difference density.
    pub z_vector_seconds: f64,
    /// The energy-weighted density.
    pub energy_weighted_seconds: f64,
    /// Both excited-state exchange-correlation gradient terms, including the
    /// quadrature weight derivative.
    pub excited_xc_gradient_seconds: f64,
    /// One-electron, Pulay and two-particle contractions.
    pub two_particle_gradient_seconds: f64,
    /// Continuum solvation's excited-state terms; zero in the gas phase.
    pub solvation_seconds: f64,
    /// Transition dipole, natural transition orbitals, charge-transfer
    /// distance.
    pub properties_seconds: f64,

    /// Everything, wall clock.
    pub total_seconds: f64,
}

impl ExcitedStateGradientTimings {
    /// Coulomb, exact exchange and the numerical `Vxc`: the cost of forming
    /// Fock matrices, accumulated over every SCF build.
    pub fn fock_build_seconds(&self) -> f64 {
        let g = &self.ground_state;
        g.coulomb_build_seconds
            + g.exact_exchange_build_seconds
            + g.xc_matrix_seconds
            + g.fused_xc_seconds
            + g.tau_matrix_seconds
    }

    /// Reaching the excitation energy: integrals, operator, Casida solve.
    pub fn excited_energy_seconds(&self) -> f64 {
        self.response_integral_seconds + self.operator_setup_seconds + self.casida_solve_seconds
    }

    /// Everything from the converged response to the finished gradient.
    pub fn excited_gradient_seconds(&self) -> f64 {
        self.z_vector_seconds
            + self.energy_weighted_seconds
            + self.excited_xc_gradient_seconds
            + self.two_particle_gradient_seconds
            + self.solvation_seconds
            + self.properties_seconds
    }

    /// The excited-state cost proper, energy plus gradient.
    pub fn excited_total_seconds(&self) -> f64 {
        self.excited_energy_seconds() + self.excited_gradient_seconds()
    }

    /// Prints the full breakdown.
    pub fn report(&self) {
        let g = &self.ground_state;
        let row = |label: &str, seconds: f64| {
            println!("  {label:<30} {seconds:12.3} s");
        };
        println!();
        println!("Timings");
        println!("======================================================");
        println!("GROUND STATE -- energy   [{} grid points]", self.grid_points);
        row("One-electron integrals", g.one_electron_integral_seconds);
        row("AO ERI build", g.ao_eri_build_seconds);
        row("Molecular grid", g.molecular_grid_seconds);
        row("AO grid preparation", g.ao_grid_preparation_seconds);
        row("Initial guess", g.initial_guess_seconds);
        row("Coulomb build", g.coulomb_build_seconds);
        row("Exact-exchange build", g.exact_exchange_build_seconds);
        row("AO evaluation", g.ao_evaluation_seconds);
        row("Density integration", g.density_integration_seconds);
        row("Functional evaluation", g.functional_seconds);
        row("XC matrix quadrature", g.xc_matrix_seconds);
        row("Fused XC", g.fused_xc_seconds);
        row("Tau matrix quadrature", g.tau_matrix_seconds);
        row("  [Fock build, total]", self.fock_build_seconds());
        row("Fock diagonalization", g.fock_diagonalization_seconds);
        row("SCF residual", g.scf_residual_seconds);
        row("SCF acceleration", g.scf_acceleration_seconds);
        row("SCF density construction", g.scf_density_seconds);
        println!(
            "  {:<30} {:12.3} s   ({} iterations)",
            "SCF, complete", g.scf_seconds, self.ground_state_iterations
        );
        println!("------------------------------------------------------");
        println!("GROUND STATE -- gradient");
        row("One-electron gradient", self.ground_one_electron_gradient_seconds);
        row("Two-electron ERI gradient", self.ground_two_electron_gradient_seconds);
        row("Exchange-correlation gradient", self.ground_xc_gradient_seconds);
        row("Pulay overlap gradient", self.ground_pulay_gradient_seconds);
        row("Nuclear repulsion gradient", self.ground_nuclear_repulsion_gradient_seconds);
        row("Gradient, complete", self.ground_gradient_seconds);
        println!("------------------------------------------------------");
        row("GROUND STATE, TOTAL", self.ground_total_seconds);
        println!("======================================================");
        println!("EXCITED STATE -- energy");
        row("Response integrals", self.response_integral_seconds);
        row("Response operator setup", self.operator_setup_seconds);
        let work = match self.casida_iteration_limit {
            Some(cap) => {
                let unit = if self.casida_mode.contains("low-memory") {
                    " per root"
                } else {
                    ""
                };
                format!("{} iterations, limit {cap}{unit}", self.casida_iterations)
            }
            None => "direct".to_owned(),
        };
        println!(
            "  {:<30} {:12.3} s   [{}, {}]",
            "Casida solve", self.casida_solve_seconds, self.casida_mode, work
        );
        println!(
            "  Maximum response residual {:.3e} Eh, target {:.3e} Eh, Z-vector target {:.3e}",
            self.casida_residual, self.casida_tolerance, self.zvector_tolerance
        );
        row("Excitation energy, subtotal", self.excited_energy_seconds());
        println!("------------------------------------------------------");
        println!("EXCITED STATE -- gradient");
        row("Z-vector / relaxed density", self.z_vector_seconds);
        row("Energy-weighted density", self.energy_weighted_seconds);
        row("Excited-state XC gradient", self.excited_xc_gradient_seconds);
        row("Two-particle gradient", self.two_particle_gradient_seconds);
        if self.solvation_seconds > 0.0 {
            row("Continuum solvation", self.solvation_seconds);
        }
        row("Properties", self.properties_seconds);
        row("Excited gradient, subtotal", self.excited_gradient_seconds());
        println!("------------------------------------------------------");
        row("EXCITED STATE, TOTAL", self.excited_total_seconds());
        println!("======================================================");
        println!("  {:<30} {:12.3} s", "TOTAL", self.total_seconds);
        println!("======================================================");
    }
}
