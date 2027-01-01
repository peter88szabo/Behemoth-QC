pub mod overlap;
//pub mod overlap_primitive_naive;
//pub mod overlap_primitive_mcmurchie;
//pub mod overlap_primitive_obarasaika;
pub mod overlap_and_grad_primitive_hybride_obarasaika;
pub mod overlap_primitive_hybride_obarasaika;

pub mod ao_to_mo;
pub mod cholesky_eri;
pub(crate) mod mo_factors;
pub(crate) mod quadrature;
pub mod ri_to_mo;
pub mod cartesian_to_spherical;
pub(crate) mod molecular_spherical_basis;
pub mod ri_auxiliary_basis;
pub mod ri_j;
pub mod ri_jk;
pub mod ri_jk_gradient;
pub(crate) mod ri_metric;
pub mod ri_three_center;
pub(crate) mod ri_three_center_gradient;

pub(crate) mod eri_gradient;
pub mod eri_mcmurchie;
pub mod eri_mcmurchie_primitive;
pub mod eri_obara_saika;
pub mod eri_obara_saika_and_grad;
pub(crate) mod eri_obara_saika_gradient_primitive;
pub(crate) mod eri_obara_saika_hybrid_gradient;
pub mod eri_obara_saika_primitive;
pub mod eri_spherical;
pub mod eri_spherical_and_grad;
pub mod gaussian_operator;
pub mod gaussian_operator_and_grad;
pub mod hessian;
pub mod nuclear;
pub mod ecp;
pub mod nuclear_ao_pair_value_and_grad;
pub mod nuclear_attraction_erf;
pub mod nuclear_attraction_erf_and_grad;
pub mod nuclear_attraction_erf_primitive;
pub mod nuclear_attraction_erf_primitive_and_grad;
pub(crate) mod nuclear_attraction_gradient_explicit;
pub mod nuclear_primitive_mcmurchie;
pub mod nuclear_primitive_obarasaika;
pub mod nuclear_primitive_obarasaika_and_grad;

pub mod kinetic;
pub mod kinetic_ao_pair_value_and_grad;
pub mod kinetic_primitive_obarasaika;
pub mod kinetic_primitive_obarasaika_and_grad;
pub(crate) mod one_electron_derivative_contraction;

pub mod multipole;
pub mod multipole_primitive_mcmurchie;
pub mod range_separated;
pub mod range_separated_molecular;
pub mod range_separated_factors;
pub mod factorized_jk;
#[cfg(all(test, any(feature = "openblas", feature = "intel-mkl")))]
mod range_separated_factors_tests;
pub mod range_separated_gradient;
#[cfg(test)]
mod range_separated_gradient_tests;
#[cfg(test)]
mod range_separated_tests;
pub mod eri_z_transform;
pub mod nao_engine;
pub mod slater_ao;
