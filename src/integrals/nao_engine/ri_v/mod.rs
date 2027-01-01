//! Global Coulomb-metric resolution of the identity (RI-V).

pub mod contract;
pub mod metric;
pub mod three_center;

pub mod exchange_gradient;
pub mod gradient;
pub use exchange_gradient::exchange_gradient_spin;
pub use gradient::coulomb_gradient_contracted;
pub use metric::{CoulombMetric, MetricOptions};
pub use three_center::ThreeCenterTensor;
