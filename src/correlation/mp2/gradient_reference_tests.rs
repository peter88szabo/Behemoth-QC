//! Same-size RHF wavefunctions must not be mixed with new derivative
//! integrals. These tests use all three public correlation gradient paths.

use super::frozen_core::{
    closed_shell_frozen_core_mp2_gradient, FrozenCoreMp2Options, FrozenCoreSelection,
};
use super::{Mp2GradientOptions, Mp2Options};
use crate::correlation::ri_mp2::RiMp2Options;
use crate::embedding::{LengthUnit, PointChargeEnvironment};
use crate::hamiltonian::hartree_fock::{RhfBasisRepresentation, RhfOptions, RhfResult};
use crate::molecule::Molecule;

/// Two occupied orbitals allow either all-electron or one frozen orbital.
fn lih() -> Molecule {
    Molecule::new(
        "\
Li 0 0 0
H 0 0 1.6",
    )
    .charge(0)
    .multi(1)
    .basis("sto-3g")
}

/// Generate fresh packed ERIs and canonical orbitals for the supplied molecule.
fn solve(m: &mut Molecule) -> RhfResult {
    let r = m
        .hartree_fock_closed_shell(&RhfOptions {
            max_memory_mb: 512,
            verbosity: 0,
            ..Default::default()
        })
        .unwrap();
    assert!(r.converged);
    r
}

/// Check the reason, not just the error flag. This catches late failures in
/// fitting or orbital selection that could otherwise mask an unchecked path.
fn reject(m: &mut Molecule, r: &RhfResult, reason: &str) {
    let g = Mp2GradientOptions {
        verbosity: 0,
        ..Default::default()
    };
    let check = |error: Option<anyhow::Error>| {
        let error = error.expect("accepted incompatible RHF reference");
        assert!(error.to_string().contains(reason), "{error:#}");
    };
    for n in [0, 1] {
        let p = Mp2Options {
            verbosity: 0,
            max_memory_mb: 512,
            frozen_occupied_orbitals: n,
            ..Default::default()
        };
        check(r.closed_shell_mp2_gradient(m, &p, &g).err());
        let frozen = FrozenCoreMp2Options {
            selection: FrozenCoreSelection::LowestOccupied(n),
            verbosity: 0,
            max_memory_mb: 512,
            ..Default::default()
        };
        check(closed_shell_frozen_core_mp2_gradient(m, r, &frozen, &g).err());
    }
    let p = RiMp2Options {
        verbosity: 0,
        max_memory_mb: 512,
        ..Default::default()
    };
    check(r.closed_shell_frozen_core_ri_mp2_gradient(m, &p, &g).err());
}

#[test]
fn same_dimensions_cannot_certify_a_reference() {
    let mut m = lih();
    let r = solve(&mut m);
    let mut d = m.clone();
    d.atom[1].coord[2] += 0.04;
    reject(&mut d, &r, "geometry");
    let mut basis = m.clone();
    basis.atom[0].basis.shells[0].exponents[0] *= 1.01;
    reject(&mut basis, &r, "basis");
    reject(&mut m.clone().charge(2), &r, "charge");
    reject(&mut m.clone().multi(3), &r, "multiplicity");
    let mut ao = r.clone();
    ao.basis_representation = match ao.basis_representation {
        RhfBasisRepresentation::Cartesian => RhfBasisRepresentation::Spherical,
        RhfBasisRepresentation::Spherical => RhfBasisRepresentation::Cartesian,
    };
    reject(&mut m, &ao, "AO representation");
    let mut invalid = r.clone();
    invalid.occupied_orbitals = 1;
    reject(&mut m, &invalid, "closed-shell");
    invalid = r;
    invalid.orbital_energies.pop();
    reject(&mut m, &invalid, "dimensions");
}

#[test]
fn external_potentials_cannot_be_added_removed_or_silently_ignored() {
    let mut m = lih();
    let gas = solve(&mut m);
    for uniform in [false, true] {
        let mut embedded = m.clone();
        if uniform {
            embedded.method.elec_field[2] = 0.005;
        } else {
            embedded.method.coulomb_embedding = Some(
                PointChargeEnvironment::from_text(
                    "1
0.1 3.0 -2 1",
                    LengthUnit::Bohr,
                )
                .unwrap(),
            );
        }
        reject(&mut embedded, &gas, "external field");
        let r = solve(&mut embedded);
        reject(&mut m, &r, "external field");
        reject(&mut embedded, &r, "do not support");
    }
}
