//! Parse standard method blocks rather than invoking the policy parser
//! directly. No SCF is needed to verify the meaning of these controls.
use super::Cli;
use anyhow::Result;
use behemoth::correlation::frozen_core::FrozenCorePolicy;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Route an ordinary molecular input through the real file reader. Each
/// invocation gets its own file even when the test harness runs in parallel.
/// Use a basis with a bundled RI partner to exercise automatic fit selection.
/// This is a parser test only. The numerical core-correlation example uses
/// Kr/cc-pwCVDZ-PP with conventional integrals.
fn read_input(method: &str, block: &str) -> Result<Cli> {
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "behemoth_core_{}_{}.inp",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let text = format!(
        "nproc = 1
memory = 2048

method = {method}
basis = cc-pVDZ

charge = 0
multi = 1
xyz = [
  Ar 0 0 0
]

{block}
"
    );
    std::fs::write(&path, text)?;
    let result = Cli::from_input_file(path.to_str().unwrap());
    std::fs::remove_file(path)?;
    result
}

/// The same explicit electron release must reach conventional and fitted
/// jobs, even in the pCCD path which has a separate all-electron switch.
#[test]
fn method_blocks_preserve_pair_and_electron_units() -> Result<()> {
    for (spelling, expected) in [
        ("auto", FrozenCorePolicy::ChemicalCore),
        ("1", FrozenCorePolicy::LowestOccupied(1)),
        ("unfreeze(6e)", FrozenCorePolicy::UnfreezeElectrons(6)),
    ] {
        let block = |name| {
            format!(
                "@{name}
  frozen_core = {spelling}
end"
            )
        };
        for method in ["HF MP2", "HF RI-MP2"] {
            assert_eq!(read_input(method, &block("mp2"))?.mp2_frozen_core, expected);
        }
        assert_eq!(
            read_input("HF CCSD", &block("ccsd"))?.ccsd.frozen_core,
            expected
        );
        assert_eq!(
            read_input("HF pCCD", &block("pccd"))?.pccd.frozen_core,
            expected
        );
        assert_eq!(
            read_input("HF dRPA-ring-series", &block("rpa"))?
                .gw
                .frozen_core_policy,
            expected
        );
        assert_eq!(
            read_input("HF G0W0", &block("gw"))?.gw.frozen_core_policy,
            expected
        );
    }
    let odd = read_input(
        "HF MP2",
        "@mp2
  frozen_core = unfreeze(3e)
end",
    )
    .err()
    .expect("an unpaired release cannot define a common spatial core");
    assert!(format!("{odd:#}").contains("even number"), "{odd:#}");
    Ok(())
}

/// Changing the main order alone must not multiply the cost of the
/// independent recursion or change the quadrature resolution.
#[test]
fn ring_orders_are_independent_of_quadrature_checks_and_mapping() -> Result<()> {
    let parse =
        |text| read_input("HF dRPA-ring-series", text).map(|cli| cli.gw.ring_series_options);
    let default = parse("")?;
    assert_eq!(default.max_order, 60);
    let high = parse(
        "@rpa
  orders = 500
end",
    )?;
    assert_eq!(high.max_order, 500);
    assert_eq!(high.frequency_points, 200);
    assert!(high.check_grid);
    assert_eq!((high.map_order, high.recursion_order), (40, 40));
    let limited = parse(
        "@rpa
  orders = 8
  map_order = 40
  recursion_order = 4
  frequency_points = 32
end",
    )?;
    assert_eq!(limited.max_order, 8);
    assert_eq!((limited.map_order, limited.recursion_order), (40, 4));
    assert_eq!(limited.frequency_points, 32);
    limited.validate()?;
    let mut invalid = limited;
    invalid.recursion_order = 1;
    assert!(invalid.validate().is_err());
    invalid.recursion_max = 0;
    invalid.validate()?;
    Ok(())
}
