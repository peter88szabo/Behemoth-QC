//! Independent PySCF/libcint data. The generator and the small permanent
//! fixture live in validation/integral_hessian. PySCF is never linked to
//! Behemoth. The extended test reads all components from its run directory.

use super::{
    nuclear_attraction, overlap_kinetic, EriHessianEngine, IntegralDerivatives,
    MetricHessianEngine, ThreeCenterHessianEngine,
};
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation::Spherical;
use crate::integrals::cartesian_to_spherical::{transform_four_index, FourIndexSphericalScratch};
use crate::integrals::eri_obara_saika::{
    os_shell_from_normalized_ao, CartTable, ContractedGaussian,
};
use crate::integrals::range_separated::CoulombKernel;
use std::collections::BTreeMap;

/// Rotate a d-p AO pair with two identity axes. The one-electron engine
/// itself returns individually normalized Cartesian functions.
fn pure_pair<const N: usize, const H: usize>(
    x: &[IntegralDerivatives<N, H>],
) -> Vec<IntegralDerivatives<N, H>> {
    let mut result = vec![IntegralDerivatives::default(); 15];
    transform_four_index(
        [2, 1, 0, 0],
        x,
        &mut FourIndexSphericalScratch::default(),
        &mut result,
    );
    result
}

/// Compare complete ordered 3x3 blocks. Fail on any component, including
/// a non-finite result. Report maxima separately for each operator.
fn compare(contents: &str, expected: usize) {
    let r = [
        [-0.2, 0.1, 0.5],
        [1.3, 0.7, -0.4],
        [0.2, -0.8, 1.3],
        [0.6, 0.1, 0.3],
    ];
    let e = [[0.91], [0.57], [1.07], [0.42]];
    let l = [[2, 0, 0], [1, 0, 0], [3, 0, 0], [0; 3]];
    let shell = [0, 1, 2, 3]
        .map(|i| os_shell_from_normalized_ao(ContractedGaussian::new(&r[i], &l[i], &e[i], &[1.])));
    let table = CartTable::new(2);
    let mut overlap = Vec::new();
    let mut kinetic = Vec::new();
    let mut potential = Vec::new();
    for a in table.shell(2) {
        let u = table.comp[a].map(isize::from);
        let x = ContractedGaussian::new(&r[0], &u, &e[0], &[1.]);
        for b in table.shell(1) {
            let v = table.comp[b].map(isize::from);
            let y = ContractedGaussian::new(&r[1], &v, &e[1], &[1.]);
            let (s, t) = overlap_kinetic(x, y);
            overlap.push(s);
            kinetic.push(t);
            potential.push(nuclear_attraction(x, y, r[2], 1.));
        }
    }
    let s = pure_pair(&overlap);
    let t = pure_pair(&kinetic);
    let v = pure_pair(&potential);
    let mut metric = MetricHessianEngine::new();
    let m = metric
        .shell_block([&shell[0], &shell[1]], Spherical)
        .unwrap();
    let mut three = ThreeCenterHessianEngine::new();
    let b = three
        .shell_block([&shell[0], &shell[1], &shell[2]], Spherical)
        .unwrap();
    let mut engine = EriHessianEngine::new();
    let mut eri = |kernel| {
        engine
            .shell_block_with_kernel(shell.each_ref(), Spherical, kernel)
            .unwrap()
            .to_vec()
    };
    let full = eri(CoulombKernel::Full);
    let long = eri(CoulombKernel::Separated {
        omega: 0.36,
        short_range: 0.,
        long_range: 1.,
    });
    let short = eri(CoulombKernel::Separated {
        omega: 0.36,
        short_range: 1.,
        long_range: 0.,
    });
    let mut stats = BTreeMap::new();
    for row in contents.lines() {
        let mut f = row.split(',');
        let op = f.next().unwrap();
        let [a, c, k] = std::array::from_fn(|_| f.next().unwrap().parse::<usize>().unwrap());
        for i in 0..3 {
            for j in 0..3 {
                let reference = f.next().unwrap().parse::<f64>().unwrap();
                let actual = match op {
                    "S" => s[k].second_derivative(a, i, c, j),
                    "T" => t[k].second_derivative(a, i, c, j),
                    "V" => v[k].second_derivative(a, i, c, j),
                    "M" => m[k].second_derivative(a, i, c, j),
                    "B" => b[k].second_derivative(a, i, c, j),
                    "ERI" => full[k].second_derivative(a, i, c, j),
                    "LR" => long[k].second_derivative(a, i, c, j),
                    "SR" => short[k].second_derivative(a, i, c, j),
                    _ => panic!("unknown operation {op}"),
                };
                let delta = (actual - reference).abs();
                assert!(
                    delta < 3e-11,
                    "{op} AO {k}, ({a},{i}) ({c},{j}): {actual} vs {reference}"
                );
                let counts = stats.entry(op).or_insert((0usize, 0f64));
                counts.0 += 1;
                counts.1 = counts.1.max(delta);
            }
        }
        assert!(f.next().is_none());
    }
    assert_eq!(stats.len(), 8);
    assert_eq!(stats.values().map(|p| p.0).sum::<usize>(), expected);
    for (op, (n, max)) in stats {
        println!("libcint {op} n={n} max_abs={max:.5e}");
    }
}

#[test]
fn libcint_spherical_sample() {
    compare(
        include_str!("../../../validation/integral_hessian/libcint_sample.csv"),
        432,
    );
}

#[test]
#[ignore = "run validation/integral_hessian/pyscf_reference.py in the validation directory first"]
fn libcint_complete_shells() {
    compare(&std::fs::read_to_string("libcint_full.csv").unwrap(), 35640);
}
