//! - Internal-coordinate BFGS optimizer with step limiting
//!   “best fit” conversion from internal steps `dq` to Cartesian updates `dx`.
//! - A generic `Objective` trait so *any* energy/gradient provider can be used.
//! - An optional finite-difference wrapper for cases where you only have energies.
//!
//! Method-specific gradient evaluation remains in the Hamiltonian and
//! correlation modules. `AnalyticGradientObjective` adapts those combined
//! energy/gradient drivers to this method-independent optimizer interface.

pub mod analytic_gradient;
pub mod branching_plane;
pub mod conical_intersection;
#[cfg(test)]
#[path = "conical_intersection_tests.rs"]
mod conical_intersection_tests;
pub mod conformer_search;
pub mod constrained;
pub mod finite_diff;
pub mod geom_opt;
pub mod internal_coords;
pub mod irc;
pub mod minimum_cartesian;
pub mod minimum_redundant;
pub mod rda;
pub mod redundant_internals;
pub mod scan;
pub mod spin_crossing;
pub mod tasi_eht;
pub mod traits;
pub mod transition_state;
pub mod xtb_gfn1;

pub use analytic_gradient::AnalyticGradientObjective;
pub use conical_intersection::{
    converge_to_intersection, optimize_conical_intersection, ConicalIntersectionResult,
    IntersectionPair, MacroIteration, PenaltyFunctionObjective, PenaltyOptions,
};
pub use conformer_search::{
    discover_torsions, genetic_conformer_search, genetic_conformer_search_parallel,
    print_conformer_search_result, write_conformer_search_files, Conformer, ConformerSearchOptions,
    ConformerSearchResult, ConformerSearchStatistics, PreparedTorsion, SelectionMode,
    TerminationReason, TorsionKind,
};
pub use constrained::{
    optimize_constrained_internals, optimize_constrained_with_internals, relaxed_constraint_scan,
    ConstrainedCoordinateMode, ConstrainedOptimizationOptions, ConstrainedOptimizationResult,
    ConstraintCoordinate, ConstraintTarget, RelaxedScanOptions, RelaxedScanPoint,
    RelaxedScanResult,
};
pub use finite_diff::FiniteDifference;
pub use geom_opt::{
    geom_opt_internal_bfgs, geom_opt_internal_bfgs_with_internals, GeomOptOptions, GeomOptResult,
};
pub use internal_coords::internal_coords_from_bonds;
pub use irc::{
    follow_irc, IrcBranch, IrcCoordinateMode, IrcOptions, IrcPoint, IrcPredictor, IrcResult,
};
pub use minimum_cartesian::{
    minimize_cartesian, CartesianMinimumMethod, CartesianMinimumOptions, CartesianMinimumResult,
};
pub use minimum_redundant::{
    minimize_internal, InitialInternalHessianModel, InternalCoordinateMode, InternalMinimumMethod,
    InternalMinimumOptions, InternalMinimumResult,
};
pub use rda::{
    generate_rda_ts_guess, RdaConditionalCoordinates, RdaDistanceMode, RdaGuessResult, RdaOptions,
    RdaPoint,
};
pub use redundant_internals::{build_redundant_internals, RedundantInternalSystem};
pub use scan::{
    bond_angle_degrees, bond_distance_angstrom, rigid_angle_scan, rigid_angle_scan_method,
    rigid_bond_scan, rigid_bond_scan_method, AngleScanOptions, AngleScanPoint, AngleScanResult,
    BondScanMoveMode, BondScanOptions, BondScanPoint, BondScanResult,
};
pub use spin_crossing::{
    optimize_spin_crossing, optimize_spin_crossing_pair, SpinCrossingCoordinateMode, SpinCrossingMethod, SpinCrossingOptions,
    SpinCrossingPoint, SpinCrossingResult,
};
pub use tasi_eht::TasiEhtObjective;
pub use traits::Objective;
pub use transition_state::{
    optimize_transition_state, InternalReferenceKind, TSModeDiagnostics,
    TransitionStateCoordinateMode, TransitionStateInitialHessian, TransitionStateModeTracking,
    TransitionStateOptions, TransitionStateReactionMode, TransitionStateResult,
    WeightedInternalReference,
};
pub use xtb_gfn1::XtbGfn1Objective;
