//! Ownership of geometry-dependent angular quadrature during one calculation.
//!
//! Finite differences of gradients and MD require a smooth surface. Selecting
//! different Lebedev orders at R + h and R − h adds a quadrature jump divided
//! by 2h to the Hessian. Only the orders are fixed here. Points follow the
//! nuclei and the Becke fractions and their derivatives use the current R.
//!
//! A standalone grid build plans at its own coordinates. Related builds opt
//! into a scope on their driving thread. Independent optimizers running in
//! parallel therefore cannot choose one another's initial geometry. The
//! immutable per-atom plans are handed to Rayon before parallel grid assembly.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use super::grid_pruning::{AtomAngularPlan, GridPruning};
use super::molecular_grid::MolecularGridOptions;

// Keep the actual validated settings. Display labels round thresholds and
// omit the radial rule and Becke size correction. Coordinates are omitted
// deliberately *within* a scope so a displacement retains its reference plan.
struct FrozenPlan {
    options: MolecularGridOptions,
    elements: Vec<u8>,
    atoms: Arc<[AtomAngularPlan]>,
}

/// A trajectory explicitly requests freezing even for adaptive pruning or
/// AMG with its automatic freeze disabled. Ordinary calculations honour the
/// AMG switch. Usually there is just one grid, sometimes also a coarse guess.
pub(super) struct GridPlans {
    force_freeze: bool,
    entries: RefCell<Vec<FrozenPlan>>,
}

thread_local! {
    static SCOPES: RefCell<Vec<Rc<GridPlans>>> = const { RefCell::new(Vec::new()) };
}

/// Holds one integration topology per set of grid options and ordered elements.
///
/// Keep the guard alive on the thread that calls `MolecularGrid::build` or
/// the electronic evaluator, including inside a worker when distributing
/// independent calculations. Each `engage` starts fresh. Dropping the guard
/// releases that calculation's plans, including on early return or unwind.
/// The `Rc` prevents accidentally dropping a guard on a different thread.
#[must_use = "keep the guard alive for the related grid builds"]
pub struct TrajectoryGridFreeze {
    plans: Rc<GridPlans>,
}

impl TrajectoryGridFreeze {
    /// Start a fresh trajectory, optimization or scan. Explicit freezing
    /// applies to both geometry-dependent pruning schemes.
    pub fn engage() -> Self {
        Self::start(true)
    }

    /// Start a new independent calculation, respecting `amg_freeze`. A
    /// single-point job can use this to reuse the reference plan in later
    /// response and derivative evaluations without affecting the next job.
    pub fn for_calculation() -> Self {
        Self::start(false)
    }

    /// Use the enclosing reference grid when available. Standalone numerical
    /// drivers otherwise keep the first callback's plan until they return.
    pub(crate) fn if_unscoped() -> Option<Self> {
        SCOPES
            .with(|scopes| scopes.borrow().is_empty())
            .then(Self::for_calculation)
    }

    fn start(force_freeze: bool) -> Self {
        let plans = Rc::new(GridPlans {
            force_freeze,
            entries: RefCell::new(Vec::new()),
        });
        SCOPES.with(|scopes| scopes.borrow_mut().push(Rc::clone(&plans)));
        Self { plans }
    }
}

impl Drop for TrajectoryGridFreeze {
    fn drop(&mut self) {
        // Remove this guard by identity. If A ends before nested B, dropping
        // B must never revive A or its obsolete geometry.
        let _ = SCOPES.try_with(|scopes| {
            scopes.borrow_mut().retain(|p| !Rc::ptr_eq(p, &self.plans));
        });
    }
}

impl GridPlans {
    /// Capture the active scope on the driver only. Static schemes never
    /// cache, and no borrow of thread-local state spans a Rayon call.
    pub(super) fn active(pruning: GridPruning) -> Option<Rc<Self>> {
        let scope = SCOPES.with(|scopes| scopes.borrow().last().cloned())?;
        match pruning {
            GridPruning::Amg { freeze: true, .. } => Some(scope),
            GridPruning::Amg { .. } | GridPruning::Adaptive { .. } if scope.force_freeze => {
                Some(scope)
            }
            _ => None,
        }
    }

    /// Return the complete angular plans, including the original ceiling,
    /// smoothing and valence-floor counts, for an exactly matching grid.
    pub(super) fn find(
        &self,
        options: &MolecularGridOptions,
        elements: &[u8],
    ) -> Option<Arc<[AtomAngularPlan]>> {
        self.entries
            .borrow()
            .iter()
            .find(|plan| plan.options == *options && plan.elements == elements)
            .map(|plan| Arc::clone(&plan.atoms))
    }

    /// Publish only a successfully assembled grid. The cache is private to
    /// this calling thread. Point coordinates and weights are never cached.
    pub(super) fn remember(
        &self,
        options: &MolecularGridOptions,
        elements: Vec<u8>,
        atoms: impl Iterator<Item = AtomAngularPlan>,
    ) {
        self.entries.borrow_mut().push(FrozenPlan {
            options: options.clone(),
            elements,
            atoms: atoms.collect(),
        });
    }
}

#[cfg(test)]
#[path = "grid_trajectory_freeze_tests.rs"]
mod tests;
