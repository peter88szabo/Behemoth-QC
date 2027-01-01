//! The counterpoise workflow (`counterpoise`): fragment syntax, the 2N+1
//! calculations with their ghost atoms, and the energy combination.

use super::counterpoise::{parse_fragments, parse_integer_list, plan, run, CounterpoiseRequest};

const WATER_DIMER: &str = "6
S66-01
O -1.551007 -0.114520 0.000000
H -1.934259 0.762503 0.000000
H -0.599677 0.040712 0.000000
O 1.350625 0.111469 0.000000
H 1.680398 -0.373741 -0.758561
H 1.680398 -0.373741 0.758561
";

fn request(fragments: &str) -> CounterpoiseRequest {
    CounterpoiseRequest { fragments: parse_fragments(fragments).unwrap(), charges: None, multiplicities: None }
}

#[test]
fn fragments_parse_from_bracketed_lists() {
    assert_eq!(parse_fragments("[1-3] [4-6]").unwrap(), vec![vec![0, 1, 2], vec![3, 4, 5]]);
    assert_eq!(parse_fragments("[1,3, 5-6] [2 4]").unwrap(), vec![vec![0, 2, 4, 5], vec![1, 3]]);
    assert_eq!(parse_fragments("[1-2], [3]; [4]").unwrap(), vec![vec![0, 1], vec![2], vec![3]]);
}

#[test]
fn malformed_fragments_are_refused() {
    for text in ["1-3 4-6", "[1-3]", "[1-3] [3-4]", "[0-2] [3]", "[1-3] []", "[3-1] [4]", "[1-3 [4]"] {
        assert!(parse_fragments(text).is_err(), "{text}");
    }
}

#[test]
fn integer_lists_accept_spaces_and_commas() {
    assert_eq!(parse_integer_list::<isize>("0 -1, 1", "charges").unwrap(), vec![0, -1, 1]);
    assert!(parse_integer_list::<usize>("1 x", "multiplicities").is_err());
}

#[test]
fn plan_has_the_complex_and_each_fragment_in_both_bases() {
    let plan = plan(&request("[1-3] [4-6]"), WATER_DIMER, 0, 1).unwrap();
    let titles: Vec<&str> = plan.calculations.iter().map(|c| c.title.as_str()).collect();
    assert_eq!(
        titles,
        ["the complex", "fragment 1 in the complex basis", "fragment 2 in the complex basis", "fragment 1 in its own basis", "fragment 2 in its own basis"]
    );
    let ghost_lines = |xyz: &str| xyz.lines().filter(|line| line.starts_with("Gh(")).count();
    assert_eq!(plan.calculations.iter().map(|c| ghost_lines(&c.xyz)).collect::<Vec<_>>(), [0, 3, 3, 0, 0]);
    assert_eq!(plan.calculations[1].ghosts, [3, 4, 5]);
    assert!(plan.calculations[2].xyz.contains("Gh(O)  -1.551007"), "{}", plan.calculations[2].xyz);
    assert_eq!((plan.calculations[4].atoms.clone(), plan.calculations[4].own_basis), (vec![3, 4, 5], true));
    assert!(plan.calculations[4].xyz.starts_with("3
"));
}

#[test]
fn plan_refuses_incomplete_fragments_and_unbalanced_charges() {
    assert!(plan(&request("[1-3] [4-5]"), WATER_DIMER, 0, 1).is_err());
    assert!(plan(&request("[1-3] [4-6]"), WATER_DIMER, 1, 1).is_err(), "a charged complex needs fragment charges");
    let charged = CounterpoiseRequest { charges: Some(vec![1, 0]), ..request("[1-3] [4-6]") };
    assert!(plan(&charged, WATER_DIMER, 0, 1).is_err(), "fragment charges must add up to the complex charge");
    let ghosted = WATER_DIMER.replace("O 1.350625", "Gh(O) 1.350625");
    assert!(plan(&request("[1-3] [4-6]"), &ghosted, 0, 1).is_err(), "the input must not carry ghosts");
}

#[test]
fn energies_combine_into_corrected_and_uncorrected_interactions() {
    let plan = plan(&request("[1-3] [4-6]"), WATER_DIMER, 0, 1).unwrap();
    // complex, A and B in the complex basis, A and B in their own basis; `X` only in the complex.
    let energies = [-152.10, -76.03, -76.04, -76.02, -76.035];
    let mut calls = 0;
    let result = run(&plan, |_| {
        let mut out = vec![("HF".to_string(), energies[calls])];
        if calls == 0 {
            out.push(("X".to_string(), 1.0));
        }
        calls += 1;
        Ok(out)
    })
    .unwrap();
    assert_eq!(result.wall_times.len(), 5);
    let interactions = result.interaction_energies();
    assert_eq!(interactions.len(), 1, "a label missing from one calculation is not combined");
    let hf = &interactions[0];
    assert!((hf.corrected - (-152.10 + 76.03 + 76.04)).abs() < 1e-12);
    assert!((hf.uncorrected - (-152.10 + 76.02 + 76.035)).abs() < 1e-12);
    assert!((hf.bsse() - (hf.uncorrected - hf.corrected)).abs() < 1e-15);
}
