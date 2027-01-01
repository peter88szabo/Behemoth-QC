//! Native scan controls shared by CLI flags and the @scan input section.
use super::{Cli, ScanCoordinateChoice as Coordinate, ScanModeChoice};
use anyhow::{bail, Result};
use behemoth::optimizer::constrained::{ConstraintCoordinate, ConstraintTarget};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum BondMotion {
    #[default]
    Second,
    First,
    Symmetric,
}
pub(crate) fn parse_bond_motion(raw: &str) -> Result<BondMotion> {
    match raw {
        "second" => Ok(BondMotion::Second),
        "first" => Ok(BondMotion::First),
        "symmetric" => Ok(BondMotion::Symmetric),
        _ => bail!("--scan-bond-motion requires first, second or symmetric"),
    }
}
#[derive(Debug, Clone)]
pub(crate) struct FixedCoordinate {
    pub coordinate: Coordinate,
    pub atoms: String,
    pub value: f64,
}
#[derive(Debug, Clone)]
pub(crate) struct Controls {
    pub max_cycles: usize,
    pub move_fragment: bool,
    pub bond_motion: BondMotion,
    pub stop_on_failure: bool,
    pub fixed: Vec<FixedCoordinate>,
}
impl Default for Controls {
    fn default() -> Self {
        Self {
            max_cycles: 50,
            move_fragment: false,
            bond_motion: Default::default(),
            stop_on_failure: false,
            fixed: vec![],
        }
    }
}
pub(crate) fn parse_bool(raw: &str) -> Result<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "yes" | "1" => Ok(true),
        "false" | "no" | "0" => Ok(false),
        _ => bail!("expected true or false, got `{raw}`"),
    }
}
pub(crate) fn parse_fixed(raw: &str) -> Result<Vec<FixedCoordinate>> {
    raw.split(';')
        .filter(|s| !s.trim().is_empty())
        .map(|item| {
            let fields: Vec<_> = item.split(':').map(str::trim).collect();
            if fields.len() != 3 {
                bail!("fixed scan coordinates use kind:atoms:value, e.g. bond:1,2:0.96");
            }
            let coordinate = super::parse_scan_coordinate(fields[0])?;
            let value = fields[2].parse()?;
            coordinate.validate_value(value)?;
            Ok(FixedCoordinate {
                coordinate,
                atoms: fields[1].into(),
                value,
            })
        })
        .collect()
}
impl Coordinate {
    pub(crate) fn count(self) -> usize {
        match self {
            Self::Bond => 2,
            Self::Angle => 3,
            Self::Dihedral => 4,
        }
    }
    pub(crate) fn target(self, a: &[usize], value: f64) -> ConstraintTarget {
        match self {
            Self::Bond => ConstraintTarget::bond_angstrom([a[0], a[1]], value),
            Self::Angle => ConstraintTarget::angle_degree([a[0], a[1], a[2]], value),
            Self::Dihedral => ConstraintTarget::dihedral_degree([a[0], a[1], a[2], a[3]], value),
        }
    }
    pub(crate) fn validate_value(self, value: f64) -> Result<()> {
        if !value.is_finite()
            || (self == Self::Bond && value <= 0.)
            || (self == Self::Angle && (value <= 0. || value >= 180.))
        {
            bail!("invalid {self:?} scan value {value}");
        }
        Ok(())
    }
}
pub(crate) fn validate(cli: &Cli, c: Coordinate) -> Result<()> {
    c.validate_value(cli.scan_start.unwrap())?;
    c.validate_value(cli.scan_end.unwrap())?;
    if cli.scan_start == cli.scan_end {
        bail!("scan start and end must differ");
    }
    if cli.scan_controls.max_cycles == 0 {
        bail!("--scan-max-cycles must be positive");
    }
    if cli.scan_mode == ScanModeChoice::Rigid && !cli.scan_controls.fixed.is_empty() {
        bail!("fixed coordinates require a relaxed scan");
    }
    Ok(())
}
#[derive(Clone)]
pub(super) struct GeometryOptions {
    pub coordinate: Coordinate,
    pub start: f64,
    pub move_fragment: bool,
    pub bond_motion: BondMotion,
}
#[derive(Clone)]
pub(super) struct Prepared {
    pub atoms: Vec<usize>,
    pub fixed: Vec<ConstraintTarget>,
}
pub(super) fn prepare(cli: &Cli, natoms: usize) -> Result<Prepared> {
    let c = cli.scan_coordinate.unwrap();
    let atoms = crate::advanced::parse_atom_tuple_spec(
        cli.scan_atoms.as_deref().unwrap(),
        c.count(),
        cli.index_base,
        natoms,
        "--scan-atoms",
    )?;
    let mut seen = vec![canonical(&atoms)];
    let mut fixed = vec![];
    for item in &cli.scan_controls.fixed {
        let a = crate::advanced::parse_atom_tuple_spec(
            &item.atoms,
            item.coordinate.count(),
            cli.index_base,
            natoms,
            "--scan-constraints",
        )?;
        let key = canonical(&a);
        if seen.contains(&key) {
            bail!("a coordinate cannot be both scanned and fixed, or fixed twice");
        }
        seen.push(key);
        fixed.push(item.coordinate.target(&a, item.value));
    }
    Ok(Prepared { atoms, fixed })
}
fn canonical(a: &[usize]) -> Vec<usize> {
    let mut r = a.to_vec();
    r.reverse();
    if a < r.as_slice() {
        a.to_vec()
    } else {
        r
    }
}
pub(super) fn constraint_atoms(c: ConstraintCoordinate) -> (Coordinate, Vec<usize>) {
    match c {
        ConstraintCoordinate::Bond(a) => (Coordinate::Bond, a.to_vec()),
        ConstraintCoordinate::Angle(a) => (Coordinate::Angle, a.to_vec()),
        ConstraintCoordinate::Dihedral(a) => (Coordinate::Dihedral, a.to_vec()),
    }
}
