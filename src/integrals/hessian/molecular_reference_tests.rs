//! Cross-check all explicit Hessian terms and the AO first derivatives
//! needed for CPKS. PySCF supplies the same fixed P and W to both paths.
//! Generate the JSON files with validation/integral_hessian/molecular_reference.py.

use super::{
    restricted_integral_derivatives, unrestricted_integral_derivatives, IntegralHessian,
    IntegralHessianOptions,
};
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation::Spherical;
use crate::integrals::range_separated::CoulombKernel;
use crate::molecule::{Molecule, Primitive};
use crate::utils::{generate_lshells::generate_lshells, orbitaltype::OrbitalType};
use ndarray::Array2;
use serde::Deserialize;

type Matrix = Vec<Vec<f64>>;

#[derive(Deserialize)]
struct Reference {
    name: String,
    elements: Vec<String>,
    coords: Vec<[f64; 3]>,
    shells: Vec<(usize, usize, Vec<f64>, Vec<f64>)>,
    kernel: Option<[f64; 3]>,
    density: Vec<Matrix>,
    weighted: Matrix,
    core: Matrix,
    overlap: Matrix,
    nuclear: Matrix,
    coulomb: Matrix,
    exchange: Matrix,
    first: Vec<Vec<Matrix>>,
}

/// Use the normalized contraction coefficients and exact bohr geometry
/// of the external calculation. Unpack each general contraction as an
/// individual shell, preserving PySCF's AO ordering.
fn molecule(data: &Reference) -> Molecule {
    use std::fmt::Write as _;
    let mut xyz = crate::utils::xyzparser::xyz_header(data.coords.len(), &data.name);
    for (element, [x, y, z]) in data.elements.iter().zip(&data.coords) {
        writeln!(xyz, "{element} {x} {y} {z}").unwrap();
    }
    let mut mol = Molecule::new(&xyz);
    for (a, &r) in mol.atom.iter_mut().zip(&data.coords) {
        a.coord = r;
        a.basis.shells.clear();
    }
    for (atom, l, e, c) in &data.shells {
        let orbital = [
            OrbitalType::S,
            OrbitalType::P,
            OrbitalType::D,
            OrbitalType::F,
        ][*l]
            .clone();
        let lshells = generate_lshells(&orbital);
        mol.atom[*atom].basis.shells.push(Primitive {
            orbital,
            shellsize: lshells.len() as isize,
            lshells,
            exponents: e.clone(),
            coefficients: c.clone(),
            ..Primitive::default()
        });
    }
    mol
}

/// Unpack a row-major rectangular reference array.
fn matrix(x: &Matrix) -> Array2<f64> {
    Array2::from_shape_fn((x.len(), x[0].len()), |(i, j)| x[i][j])
}

/// Compare every element, independently catching NaNs and layout errors.
fn error(x: &Array2<f64>, y: &Matrix) -> f64 {
    assert_eq!(x.dim(), (y.len(), y[0].len()));
    x.indexed_iter()
        .map(|((i, j), v)| {
            let d = (v - y[i][j]).abs();
            assert!(d.is_finite());
            d
        })
        .fold(0., f64::max)
}

/// Analytical N-N, core, Pulay, J and signed K partial Hessian checks.
/// The AO planes use an independent fourth-order difference of values,
/// so their roundoff tolerance is looser.
fn check<const S: usize>(x: IntegralHessian<S>, r: &Reference) {
    let mut max_err = 0f64;
    for (label, a, b) in [
        ("nuclear", &x.one.nuclear, &r.nuclear),
        ("core", &x.one.core, &r.core),
        ("overlap", &x.one.overlap, &r.overlap),
        ("coulomb", &x.coulomb, &r.coulomb),
        ("exchange", &x.exchange, &r.exchange),
    ] {
        let e = error(a, b);
        println!("{} {label} max_abs={e:.6e}", r.name);
        max_err = max_err.max(e);
    }
    let mut first = vec![0f64; 2 + S];
    for (q, plane) in r.first.iter().enumerate() {
        first[0] = first[0].max(error(&x.one.overlap_first[q], &plane[0]));
        first[1] = first[1].max(error(&x.one.core_first[q], &plane[1]));
        for spin in 0..S {
            first[2 + spin] =
                first[2 + spin].max(error(&x.two_electron_first[spin][q], &plane[2 + spin]));
        }
    }
    println!("{} first derivatives S h G(spin) {first:?}", r.name);
    let total = x.explicit_hessian();
    let mut translation = 0f64;
    let mut symmetry = 0f64;
    for i in 0..total.nrows() {
        for j in 0..total.ncols() {
            symmetry = symmetry.max((total[(i, j)] - total[(j, i)]).abs());
        }
        for axis in 0..3 {
            let sum = (axis..total.ncols())
                .step_by(3)
                .map(|j| total[(i, j)])
                .sum::<f64>();
            translation = translation.max(sum.abs());
        }
    }
    println!(
        "{} symmetry={symmetry:.6e} translation={translation:.6e}",
        r.name
    );
    assert!(max_err < 3e-10, "integral Hessian error {max_err}");
    assert!(first.iter().all(|&x| x < 5e-10));
    assert!(translation < 5e-11 && symmetry < 5e-11);
}

/// Recreate the integral contribution on the external reference density.
/// No SCF call, AO reoptimization, or numerical differentiation enters
/// the Rust calculation.
fn compare(name: &str) {
    let r: Reference =
        serde_json::from_slice(&std::fs::read(format!("{name}.json")).unwrap()).unwrap();
    let mol = molecule(&r);
    let mut options = IntegralHessianOptions::new(Spherical, 0.25);
    if let Some([omega, short_range, long_range]) = r.kernel {
        options.exchange = CoulombKernel::Separated {
            omega,
            short_range,
            long_range,
        };
    }
    let p = matrix(&r.density[0]);
    let w = matrix(&r.weighted);
    if r.density.len() == 1 {
        check(
            restricted_integral_derivatives(&mol, &p, &w, options).unwrap(),
            &r,
        );
    } else {
        let beta = matrix(&r.density[1]);
        check(
            unrestricted_integral_derivatives(&mol, [&p, &beta], &w, options).unwrap(),
            &r,
        );
    }
}

#[test]
#[ignore = "run validation/integral_hessian/molecular_reference.py in the validation directory first"]
fn water_pbe0_cc_pvdz() {
    compare("water_pbe0");
}

#[test]
#[ignore = "run validation/integral_hessian/molecular_reference.py in the validation directory first"]
fn oh_uks_pbe0_cc_pvdz() {
    compare("oh_pbe0");
}

#[test]
#[ignore = "run validation/integral_hessian/molecular_reference.py in the validation directory first"]
fn ammonia_range_separated_exchange() {
    compare("nh3_rsh");
}
