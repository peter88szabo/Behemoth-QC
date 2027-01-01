//! UNOSLGPT2 against the brute-force determinant-space reference.

use ndarray::Array2;

use super::brute_force::brute_force;
use super::integrals::MoIntegrals;
use super::options::{OccupiedOrbitalChoice, VirtualPartitioning};
use super::orbitals::{doubly_occupied, rotate_doubly_occupied};
use super::partition::{partition_from_uhf, GeminalPartition};
use super::pt2::Pt2;
use super::reference::{solve_reference, SlgReference};
use super::result::SecondOrderParts;
use crate::hamiltonian::hartree_fock::{
    unrestricted_hartree_fock, RhfBasisRepresentation, RhfEriAlgorithm, RhfOptions, UhfResult,
};
use crate::molecule::Molecule;
use crate::numeric::linalg::{Backend, LinAlg};

fn uhf_singlet(xyz: &str, basis: &str, mix: bool) -> (Molecule, UhfResult) {
    let mut molecule = Molecule::new(xyz).charge(0).multi(1).basis(basis);
    let options = RhfOptions {
        basis_representation: RhfBasisRepresentation::Spherical,
        eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
        uhf_guess_mix: mix,
        energy_tolerance: 1.0e-11,
        density_tolerance: 1.0e-9,
        verbosity: 0,
        ..RhfOptions::default()
    };
    let uhf = unrestricted_hartree_fock(&mut molecule, &options).unwrap();
    (molecule, uhf)
}

struct Internal {
    partition: GeminalPartition,
    ints: MoIntegrals,
    reference: SlgReference,
    parts: SecondOrderParts,
}

fn run(
    molecule: &mut Molecule,
    uhf: &UhfResult,
    threshold: f64,
    choice: OccupiedOrbitalChoice,
    triplet: bool,
) -> Internal {
    let linalg = LinAlg::new(Backend::Auto).unwrap();
    let mut partition = partition_from_uhf(uhf, threshold, &linalg).unwrap();
    let options = RhfOptions {
        basis_representation: RhfBasisRepresentation::Spherical,
        eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
        ..RhfOptions::default()
    };
    let factors = crate::integrals::cholesky_eri::direct::cholesky_direct(molecule, &options, 1.0e-12).unwrap();
    let triplet_geminal = triplet.then(|| {
        partition
            .split_subspaces()
            .into_iter()
            .min_by(|&a, &b| partition.overlaps[a].partial_cmp(&partition.overlaps[b]).unwrap())
            .expect("a split pair")
    });
    let build = |p: &GeminalPartition| {
        MoIntegrals::new(&factors, &uhf.core_hamiltonian, &p.coefficients, p.n_geminal, true, &linalg).unwrap()
    };
    let mut ints = build(&partition);
    let mut reference =
        solve_reference(&partition, &ints, triplet_geminal, None, 300, 1.0e-12, 1.0e-10, &linalg).unwrap();
    if doubly_occupied(&partition).len() >= 2 {
        let fock_sum = &reference.fock[0] + &reference.fock[1];
        let dipoles = match choice {
            OccupiedOrbitalChoice::Boys => {
                let cartesian = molecule.build_dipole_matrices();
                let basis = crate::integrals::molecular_spherical_basis::MolecularSphericalBasis::new(molecule);
                Some([
                    basis.transform_operator(&cartesian[0]).unwrap(),
                    basis.transform_operator(&cartesian[1]).unwrap(),
                    basis.transform_operator(&cartesian[2]).unwrap(),
                ])
            }
            OccupiedOrbitalChoice::PseudoCanonical => None,
        };
        rotate_doubly_occupied(&mut partition, choice, &fock_sum, dipoles.as_ref(), &linalg).unwrap();
        ints = build(&partition);
        let initial: Vec<Array2<f64>> = reference.geminals.iter().map(|g| g.coefficients.clone()).collect();
        reference =
            solve_reference(&partition, &ints, triplet_geminal, Some(&initial), 300, 1.0e-12, 1.0e-10, &linalg)
                .unwrap();
    }
    let parts = {
        let pt2 = Pt2::new(&ints, &reference, partition.owner(), true, &linalg).unwrap();
        pt2.evaluate(VirtualPartitioning::V1, true)
    };
    Internal {
        partition,
        ints,
        reference,
        parts,
    }
}

fn check_against_brute_force(label: &str, run: &Internal) {
    let chem = run.ints.full_chem();
    let v1 = brute_force(&chem, &run.ints.h, &run.partition, &run.reference, false);
    let v2 = brute_force(&chem, &run.ints.h, &run.partition, &run.reference, true);
    let p = &run.parts;
    println!(
        "{label}: split {} of {} pairs, n_g {}, n_v {}; E_SLG {:.10} (brute {:.10}); \
         E2 static {:.10} ({:.10}), one V {:.10} ({:.10}), two V V1 {:.10} ({:.10}), V2 {:.10} ({:.10})",
        run.partition.split_subspaces().len(),
        run.reference.geminals.len(),
        run.partition.n_geminal,
        run.partition.n_virtual(),
        run.reference.energy,
        v1.slg_energy,
        p.static_part,
        v1.e2_static,
        p.one_virtual,
        v1.e2_one_virtual,
        p.two_virtual_v1.unwrap(),
        v1.e2_two_virtual,
        p.two_virtual_v2.unwrap(),
        v2.e2_two_virtual,
    );
    for (case, e) in &p.by_case {
        println!("    case {case:>4}: {e:+.3e}");
    }
    assert!((v1.norm - 1.0).abs() < 1.0e-10, "{label}: SLG norm {}", v1.norm);
    assert!((run.reference.energy - v1.slg_energy).abs() < 1.0e-9, "{label}: SLG energy");
    assert!(v1.zero_order_residual < 1.0e-8, "{label}: H0 SLG != E0 SLG ({:.3e})", v1.zero_order_residual);
    assert!((p.static_part - v1.e2_static).abs() < 1.0e-9, "{label}: static E2");
    assert!((p.one_virtual - v1.e2_one_virtual).abs() < 1.0e-9, "{label}: one-virtual E2");
    assert!((p.one_virtual - v2.e2_one_virtual).abs() < 1.0e-9, "{label}: one-virtual E2 (V2 H0)");
    assert!((p.two_virtual_v1.unwrap() - v1.e2_two_virtual).abs() < 1.0e-9, "{label}: two-virtual E2, V1");
    assert!((p.two_virtual_v2.unwrap() - v2.e2_two_virtual).abs() < 1.0e-9, "{label}: two-virtual E2, V2");
}

/// Square-ish H4 (paper's path, 85 degrees on a 1 bohr circle): two split
/// pairs, so every category without single-orbital restrictions appears.
#[test]
fn h4_matches_the_determinant_space_reference() {
    let xyz = "4
H4
H 0.39016 0.35752 0.0
H -0.39016 0.35752 0.0
H -0.39016 -0.35752 0.0
H 0.39016 -0.35752 0.0
";
    let (mut molecule, uhf) = uhf_singlet(xyz, "6-31g", true);
    println!("H4 UHF E = {:.10}, <S^2> = {:.4}", uhf.total_energy, uhf.spin_squared);
    for triplet in [false, true] {
        // A low threshold splits both pairs, so every category appears.
        let run = run(&mut molecule, &uhf, 1.0e-6, OccupiedOrbitalChoice::PseudoCanonical, triplet);
        assert_eq!(run.partition.split_subspaces().len(), 2, "both H4 pairs should be split");
        for g in &run.reference.geminals {
            let roots: Vec<String> = g
                .states
                .iter()
                .map(|(e, c)| format!("{e:.6} t={:.3}", super::reference::triplet_weight(c)))
                .collect();
            println!("   root {} of [{}]; S2 {:.4}", g.reference_root, roots.join(", "), run.reference.spin_squared());
        }
        check_against_brute_force(if triplet { "H4 triplet" } else { "H4 singlet" }, &run);
    }
}

/// Broken-symmetry singlet O2 in a minimal basis: split and doubly occupied
/// subspaces together, both choices of the doubly occupied orbitals.
#[test]
fn o2_minimal_basis_matches_the_determinant_space_reference() {
    let xyz = "2
O2
O 0.0 0.0 0.0
O 0.0 0.0 1.21563
";
    let (mut molecule, uhf) = uhf_singlet(xyz, "sto-3g", true);
    println!("O2 UHF E = {:.10}, <S^2> = {:.4}", uhf.total_energy, uhf.spin_squared);
    for choice in [OccupiedOrbitalChoice::PseudoCanonical, OccupiedOrbitalChoice::Boys] {
        let run = run(&mut molecule, &uhf, 0.005, choice, false);
        assert!(!run.partition.split_subspaces().is_empty(), "O2 should have a split pair");
        check_against_brute_force(&format!("O2 {choice:?}"), &run);
    }
}

/// A closed-shell molecule without split pairs: only one-orbital subspaces.
#[test]
fn water_without_split_pairs_matches_the_reference() {
    let xyz = "3
water
O 0.0 0.0 0.11730
H 0.0 0.75720 -0.46920
H 0.0 -0.75720 -0.46920
";
    let (mut molecule, uhf) = uhf_singlet(xyz, "sto-3g", false);
    let run = run(&mut molecule, &uhf, 0.02, OccupiedOrbitalChoice::PseudoCanonical, false);
    assert!(run.partition.split_subspaces().is_empty());
    // Without split pairs the SLG energy is the RHF energy.
    assert!((run.reference.energy + uhf.nuclear_repulsion_energy - uhf.total_energy).abs() < 1.0e-9);
    check_against_brute_force("water", &run);
}

/// Diagnostic: the singlet H4 reference from a spin-pure start against the
/// UHF start (both split pairs).
#[test]
#[ignore]
fn h4_singlet_start_against_uhf_start() {
    let xyz = "4
H4
H 0.39016 0.35752 0.0
H -0.39016 0.35752 0.0
H -0.39016 -0.35752 0.0
H 0.39016 -0.35752 0.0
";
    let (mut molecule, uhf) = uhf_singlet(xyz, "6-31g", true);
    let linalg = LinAlg::new(Backend::Auto).unwrap();
    for threshold in [0.02, 1.0e-6] {
        let partition = partition_from_uhf(&uhf, threshold, &linalg).unwrap();
        let options = RhfOptions {
            basis_representation: RhfBasisRepresentation::Spherical,
            eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
            ..RhfOptions::default()
        };
        let factors = crate::integrals::cholesky_eri::direct::cholesky_direct(&mut molecule, &options, 1.0e-12).unwrap();
        let ints = MoIntegrals::new(&factors, &uhf.core_hamiltonian, &partition.coefficients, partition.n_geminal, false, &linalg).unwrap();
        println!("threshold {threshold}: overlaps {:?}", partition.overlaps);
        let from_uhf = solve_reference(&partition, &ints, None, None, 500, 1.0e-12, 1.0e-10, &linalg).unwrap();
        let singlet: Vec<Array2<f64>> = partition
            .subspaces
            .iter()
            .zip(&partition.overlaps)
            .map(|(o, &l)| {
                if o.len() == 1 {
                    Array2::from_elem((1, 1), 1.0)
                } else {
                    let a = 0.5 * l.acos();
                    let (s, c) = a.sin_cos();
                    let n = (c.powi(4) + s.powi(4)).sqrt();
                    Array2::from_shape_vec((2, 2), vec![c * c / n, 0.0, 0.0, -s * s / n]).unwrap()
                }
            })
            .collect();
        let from_singlet = solve_reference(&partition, &ints, None, Some(&singlet), 500, 1.0e-12, 1.0e-10, &linalg).unwrap();
        println!(
            "  from UHF:     E_SLG {:.10}  S2 {:.4}  ({} it)\n  from singlet: E_SLG {:.10}  S2 {:.4}  ({} it)",
            from_uhf.energy + uhf.nuclear_repulsion_energy,
            from_uhf.spin_squared(),
            from_uhf.iterations,
            from_singlet.energy + uhf.nuclear_repulsion_energy,
            from_singlet.spin_squared(),
            from_singlet.iterations
        );
    }
}

/// Validation against the paper's Table VII (O2, 6-31G): prints our numbers
/// next to the paper's. Run with `--ignored --nocapture`.
#[test]
#[ignore]
fn paper_o2_631g_table_vii() {
    use super::options::UnoslgptOptions;
    for (label, r, triplet) in [("triplet", 1.20752, true), ("singlet", 1.21563, false)] {
        let xyz = format!(
            "2
O2
O 0.0 0.0 0.0
O 0.0 0.0 {r}
"
        );
        let (mut molecule, uhf) = uhf_singlet(&xyz, "6-31g", true);
        let linalg = LinAlg::new(Backend::Auto).unwrap();
        let partition = partition_from_uhf(&uhf, 0.0, &linalg).unwrap();
        let weak: Vec<String> = partition.overlaps.iter().map(|l| format!("{:.2e}", 1.0 - l)).collect();
        println!("O2 {label} R = {r}: UHF E = {:.6}, <S2> = {:.4}; weak UNO occupations {:?}", uhf.total_energy, uhf.spin_squared, weak);
        let mut sorted: Vec<f64> = partition.overlaps.iter().map(|l| 1.0 - l).collect();
        sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
        for (count, frozen) in [(1usize, 0usize), (1, 2), (3, 0), (3, 2)] {
            // Threshold halfway (geometrically) between the count-th and the next.
            let threshold = (sorted[count - 1] * sorted[count].max(1.0e-14)).sqrt();
            let options = UnoslgptOptions {
                split_threshold: threshold,
                triplet,
                report_both_partitionings: true,
                integrals: super::options::UnoslgptIntegrals::Cholesky(1.0e-10),
                max_iterations: 3000,
                frozen_core_pairs: frozen,
                verbosity: 0,
                ..UnoslgptOptions::default()
            };
            let result = super::unoslgpt(&mut molecule, &uhf, &options).unwrap();
            println!(
                "  {count} geminal(s), {frozen} frozen (threshold {threshold:.2e}, split {}): UNOSLG {:.6}  static {:.6}  V1 {:.6}  V2 {:.6}  <S2>_SLG {:.3}",
                result.split_pairs,
                result.slg_energy,
                result.static_energy,
                result.total_energy_v1.unwrap(),
                result.total_energy_v2.unwrap(),
                result.slg_spin_squared
            );
            let sum = |names: &[&str]| -> f64 {
                result.second_order.by_case.iter().filter(|(k, _)| names.contains(&k.as_str())).map(|(_, e)| e).sum()
            };
            let iv = sum(&["17", "18", "19"]);
            let iv_v = sum(&["14V", "15V", "16V", "17V"]);
            println!(
                "      category IV {:.2} mEh, IV_V {:.2} mEh; without IV_V: V1 {:.6}; without IV and IV_V: static {:.6} V1 {:.6}",
                iv * 1000.0,
                iv_v * 1000.0,
                result.total_energy_v1.unwrap() - iv_v,
                result.static_energy - iv,
                result.total_energy_v1.unwrap() - iv_v - iv
            );
        }
    }
    println!("paper (E_T / E_S): 1 gem UNOSLG -149.527879/-149.494298 V1 -149.719013/-149.681637 V2 -149.704619/-149.666915");
    println!("                   3 gem UNOSLG -149.531307/-149.497527 static -149.573197/-149.535171 V1 -149.747758/-149.708646 V2 -149.739058/-149.699734");
    println!("                   6 gem UNOSLG -149.556452/-149.523656 static -149.692886/-149.654879 V1 -149.764674/-149.727421 V2 -149.763853/-149.726543");
}

#[test]
#[ignore]
fn o2_631g_split_geminal_roots() {
    for (label, r, triplet) in [("triplet", 1.20752, true), ("singlet", 1.21563, false)] {
        let xyz = format!(
            "2
O2
O 0.0 0.0 0.0
O 0.0 0.0 {r}
"
        );
        let (mut molecule, uhf) = uhf_singlet(&xyz, "6-31g", true);
        let run = run(&mut molecule, &uhf, 0.05, OccupiedOrbitalChoice::PseudoCanonical, triplet);
        for g in run.reference.geminals.iter().filter(|g| g.dimension() == 2) {
            println!("{label}: reference root {}", g.reference_root);
            for (e, c) in &g.states {
                println!(
                    "   E {:.6}  t {:.3}  os {:.3}  C = [{:+.4} {:+.4}; {:+.4} {:+.4}]",
                    e,
                    super::reference::triplet_weight(c),
                    super::reference::open_singlet_weight(c),
                    c[(0, 0)], c[(0, 1)], c[(1, 0)], c[(1, 1)]
                );
            }
            println!("   heff alpha {:?}\n   heff beta  {:?}", g.heff[0].as_slice().unwrap(), g.heff[1].as_slice().unwrap());
        }
        println!("   E_SLG total {:.6}", run.reference.energy + uhf.nuclear_repulsion_energy);
    }
}

/// H4/6-31G against full CI: the error of UNOSLG and UNOSLGPT2.
#[test]
#[ignore]
fn h4_631g_against_full_ci() {
    let xyz = "4
H4
H 0.39016 0.35752 0.0
H -0.39016 0.35752 0.0
H -0.39016 -0.35752 0.0
H 0.39016 -0.35752 0.0
";
    let (mut molecule, uhf) = uhf_singlet(xyz, "6-31g", true);
    let enuc = uhf.nuclear_repulsion_energy;
    for threshold in [0.02, 1.0e-6] {
        for triplet in [false, true] {
            let run = run(&mut molecule, &uhf, threshold, OccupiedOrbitalChoice::PseudoCanonical, triplet);
            if threshold == 0.02 && !triplet {
                let fci = super::brute_force::full_ci(&run.ints.full_chem(), &run.ints.h, 2, 6);
                for (e, s2) in &fci {
                    println!("FCI root {:.8}  <S2> {:.3}", e + enuc, s2);
                }
            }
            let p = &run.parts;
            let slg = run.reference.energy + enuc;
            println!(
                "threshold {threshold:.0e} {}: SLG {:.8} <S2> {:.3}; static {:.8}; V1 {:.8}; V2 {:.8}",
                if triplet { "triplet" } else { "singlet" },
                slg,
                run.reference.spin_squared(),
                slg + p.static_part,
                slg + p.static_part + p.one_virtual + p.two_virtual_v1.unwrap(),
                slg + p.static_part + p.one_virtual + p.two_virtual_v2.unwrap()
            );
        }
    }
}
