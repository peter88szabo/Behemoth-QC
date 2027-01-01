//! Job lifetime and resource management.
//! Different jobs can have different thread and memory budgets. BLAS thread
//! settings are process-wide, so high-level jobs acquire one shared guard.

use super::{Calculation, CalculationResult, Method, Task};
use crate::molecule::Molecule;
use crate::numeric::{blas_threads::CappedBlasThreads, memory};
use anyhow::{bail, ensure, Context, Result};
use std::sync::Mutex;
use std::time::Instant;

static JOB: Mutex<()> = Mutex::new(());

struct MemoryLimit(usize);
impl Drop for MemoryLimit {
    fn drop(&mut self) {
        let _ = memory::set_max_memory_mb(self.0);
    }
}

impl Calculation {
    /// Prepare and run one calculation. Returns an error on nonconvergence
    /// instead of reporting the last trial point as a stationary result.
    pub fn run(&self) -> Result<CalculationResult> {
        let _guard = JOB.lock().unwrap_or_else(|e| e.into_inner());
        let start = Instant::now();
        let mut m = self.prepare()?;
        let _memory = MemoryLimit(memory::default_max_memory_mb());
        memory::set_max_memory_mb(self.control.memory_mb)?;
        let _blas = CappedBlasThreads::acquire(1);
        let workers = rayon::ThreadPoolBuilder::new()
            .num_threads(self.control.threads)
            .build()
            .context("failed to start calculation workers")?;
        let mut result = workers.install(|| {
            if self.task.is_spectroscopy() {
                return self.run_spectroscopy(&mut m);
            }
            let relaxed = if let Some(task) = self.control.relax {
                let mut pre = self.clone();
                pre.control.relax = None;
                pre.task = task;
                Some(pre.optimize(&mut m)?)
            } else {
                None
            };
            // Replan once at this geometry, including after optimization.
            // Numerical displacements must reuse the reference quadrature.
            let _grid = crate::correlation::dft::TrajectoryGridFreeze::for_calculation();
            let mut r = match self.task {
                Task::Hessian | Task::Frequencies => self.ground_force_constants(&mut m),
                Task::Optimize | Task::TransitionState | Task::Irc => self.optimize(&mut m),
                task => self.single(&mut m, task),
            }?;
            if let Some(opt) = relaxed {
                r.trajectory = opt.trajectory;
                r.gradient_hartree_per_bohr = opt.gradient_hartree_per_bohr;
                r.warnings.extend(opt.warnings);
            }
            Ok::<_, anyhow::Error>(r)
        })?;
        #[cfg(feature = "libxc")]
        self.note_xc_approximation(&mut result)?;
        if self.control.xtb_total_charge {
            result
                .warnings
                .push("GFN1-xTB uses total-charge UHF spin polarization".into());
        }
        result.elapsed_seconds = start.elapsed().as_secs_f64();
        Ok(result)
    }

    pub(super) fn single(&self, m: &mut Molecule, task: Task) -> Result<CalculationResult> {
        let r = if self.control.solvent.is_some() {
            self.solvated(m, task)?
        } else if self.excitations.is_some() {
            self.spectrum(m, task)?
        } else {
            match self.method {
                Method::HartreeFock | Method::Hf3c => self.hf(m, task)?,
                Method::Mp2 { .. } | Method::Ccsd { .. } | Method::DirectRpa => {
                    self.correlated(m, task)?
                }
                #[cfg(feature = "libxc")]
                Method::DoubleHybrid(method) => self.dh(m, task, method)?,
                #[cfg(feature = "libxc")]
                Method::Dft(_) => self.ks(m, task)?,
                #[cfg(not(feature = "libxc"))]
                Method::Dft(_) | Method::DoubleHybrid(_) => bail!("DFT requires the libxc feature"),
                Method::Gfn1Xtb => self.xtb(m, task)?,
            }
        };
        ensure!(r.energy_hartree.is_finite(), "non-finite total energy");
        if task == Task::Gradient {
            let g = r
                .gradient_hartree_per_bohr
                .as_ref()
                .context("missing gradient")?;
            ensure!(
                g.len() == m.natoms && g.iter().flatten().all(|v| v.is_finite()),
                "invalid molecular gradient"
            );
        }
        Ok(r)
    }
}
