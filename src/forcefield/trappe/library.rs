//! The built-in TraPPE-UA solvent library.
//!
//! Each entry names its united-atom site types, its connectivity and a
//! reference geometry. Parameters come from `super::parameters` and
//! `super::bonded`, which are the published papers.
//!
//! Reference geometries are *constructed from the model's own internal
//! coordinates* -- its fixed bond lengths and equilibrium bend angles --
//! rather than imported from elsewhere. Since TraPPE constrains its bonds, a
//! template whose bonds were not exactly at `r0` would start every run by
//! violating its own constraints; building them this way makes that impossible
//! by construction, and a test asserts it.
//!
//! Molecular volumes size the sphere a droplet is first packed into. They are
//! only used for that initial placement, which is then relaxed and
//! equilibrated.

use anyhow::{bail, Result};

use super::template::TrappeTemplate;

/// A TraPPE-UA solvent as declared.
pub struct TrappeSpec {
    pub name: &'static str,
    pub types: &'static [&'static str],
    pub bonds: &'static [(usize, usize)],
    pub geometry_angstrom: &'static [[f64; 3]],
    pub molecular_volume_angstrom3: f64,
    pub provenance: &'static str,
}

/// Every TraPPE-UA solvent this implementation ships.
pub const TRAPPE_SOLVENTS: &[TrappeSpec] = &[
    TrappeSpec {
        name: "2,2-dimethylpropane",
        types: &["C", "CH3", "CH3", "CH3", "CH3"],
        bonds: &[(0, 1), (0, 2), (0, 3), (0, 4)],
        geometry_angstrom: &[[0.0000000000, 0.0000000000, 0.0000000000], [0.8891194146, 0.8891194146, 0.8891194146], [0.8891194146, -0.8891194146, -0.8891194146], [-0.8891194146, 0.8891194146, -0.8891194146], [-0.8891194146, -0.8891194146, 0.8891194146]],
        molecular_volume_angstrom3: 200.0,
        provenance: "parts 1 and 5; alkane parameters cross-checked against the GROMACS trappeua distribution",
    },
    TrappeSpec {
        name: "2-methylpropan-2-ol",
        types: &["C_OH", "CH3", "CH3", "CH3", "O_OH", "H_OH"],
        bonds: &[(0, 1), (0, 2), (0, 3), (0, 4), (4, 5)],
        geometry_angstrom: &[[0.0000000000, 0.0000000000, 0.0000000000], [1.4519368598, 0.0000000000, -0.5133024013], [-0.7259684299, 1.2574142053, -0.5133024013], [-0.7259684299, -1.2574142053, -0.5133024013], [0.0000000000, 0.0000000000, 1.4300000000], [-0.8961658542, 0.0000000000, 1.7298529003]],
        molecular_volume_angstrom3: 150.9,
        provenance: "part 5 (Chen, Potoff and Siepmann 2001) Table 1; torsions cross-checked against the GROMACS trappeua distribution",
    },
    TrappeSpec {
        name: "2-methylpropane",
        types: &["CH", "CH3", "CH3", "CH3"],
        bonds: &[(0, 1), (0, 2), (0, 3)],
        geometry_angstrom: &[[0.0000000000, 0.0000000000, 0.0000000000], [1.4278631360, 0.0000000000, -0.5768941539], [-0.7139315680, 1.2365657489, -0.5768941539], [-0.7139315680, -1.2365657489, -0.5768941539]],
        molecular_volume_angstrom3: 175.1,
        provenance: "parts 1 and 5; alkane parameters cross-checked against the GROMACS trappeua distribution",
    },
    TrappeSpec {
        name: "acetaldehyde",
        types: &["CH3_ALD", "CH_ALD", "O_ALD"],
        bonds: &[(0, 1), (1, 2)],
        geometry_angstrom: &[[0.0000000000, 0.0000000000, 0.0000000000], [1.5200000000, 0.0000000000, 0.0000000000], [2.1540687219, 1.0387713203, 0.0000000000]],
        molecular_volume_angstrom3: 96.2,
        provenance: "part 6 (Stubbs, Potoff and Siepmann 2004) Tables 1 and 2; not covered by the GROMACS distribution, so on the transcription alone",
    },
    TrappeSpec {
        name: "acetone",
        types: &["CH3", "C_KET", "CH3", "O_KET"],
        bonds: &[(0, 1), (1, 2), (1, 3)],
        geometry_angstrom: &[[0.0000000000, 0.0000000000, 0.0000000000], [1.5200000000, 0.0000000000, 0.0000000000], [2.2147888491, 1.3519128874, 0.0000000000], [2.1603208375, -1.0490139299, -0.0000000000]],
        molecular_volume_angstrom3: 121.2,
        provenance: "part 6 (Stubbs, Potoff and Siepmann 2004) Tables 1 and 2; not covered by the GROMACS distribution, so on the transcription alone",
    },
    TrappeSpec {
        name: "butane",
        types: &["CH3", "CH2", "CH2", "CH3"],
        bonds: &[(0, 1), (1, 2), (2, 3)],
        geometry_angstrom: &[[0.0000000000, 0.0000000000, 0.0000000000], [1.5400000000, 0.0000000000, 0.0000000000], [2.1663744303, 1.4068600048, 0.0000000000], [3.7063744303, 1.4068600048, 0.0000000000]],
        molecular_volume_angstrom3: 164.0,
        provenance: "parts 1 and 5; alkane parameters cross-checked against the GROMACS trappeua distribution",
    },
    TrappeSpec {
        name: "butanone",
        types: &["CH3", "C_KET", "CH2", "CH3", "O_KET"],
        bonds: &[(0, 1), (1, 2), (2, 3), (1, 4)],
        geometry_angstrom: &[[0.0000000000, 0.0000000000, 0.0000000000], [1.5200000000, 0.0000000000, 0.0000000000], [2.2147888491, 1.3519128874, 0.0000000000], [3.7523876260, 1.2659477697, 0.0000000000], [2.1603208375, -1.0490139299, -0.0000000000]],
        molecular_volume_angstrom3: 148.8,
        provenance: "part 6 (Stubbs, Potoff and Siepmann 2004) Tables 1 and 2; not covered by the GROMACS distribution, so on the transcription alone",
    },
    TrappeSpec {
        name: "cyclohexane",
        types: &["CH2", "CH2", "CH2", "CH2", "CH2", "CH2"],
        bonds: &[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 5)],
        geometry_angstrom: &[[1.4913565687, 0.0000000000, 0.1919997297], [0.7456782844, 1.2915526746, -0.1919997297], [-0.7456782844, 1.2915526746, 0.1919997297], [-1.4913565687, 0.0000000000, -0.1919997297], [-0.7456782844, -1.2915526746, 0.1919997297], [0.7456782844, -1.2915526746, -0.1919997297]],
        molecular_volume_angstrom3: 185.1,
        provenance: "parts 1 and 5; alkane parameters cross-checked against the GROMACS trappeua distribution",
    },
    TrappeSpec {
        name: "diethyl-ether",
        types: &["CH3", "CH2_OE", "O_ETHER", "CH2_OE", "CH3"],
        bonds: &[(0, 1), (1, 2), (2, 3), (3, 4)],
        geometry_angstrom: &[[0.0000000000, 0.0000000000, 0.0000000000], [1.5400000000, 0.0000000000, 0.0000000000], [2.0681952967, 1.3073292349, 0.0000000000], [3.4781952967, 1.3073292349, 0.0000000000], [4.0550894506, 2.7351923710, -0.0000000000]],
        molecular_volume_angstrom3: 173.5,
        provenance: "part 6 (Stubbs, Potoff and Siepmann 2004) Tables 1 and 2; not covered by the GROMACS distribution, so on the transcription alone",
    },
    TrappeSpec {
        name: "dimethyl-ether",
        types: &["CH3_OE", "O_ETHER", "CH3_OE"],
        bonds: &[(0, 1), (1, 2)],
        geometry_angstrom: &[[0.0000000000, 0.0000000000, 0.0000000000], [1.4100000000, 0.0000000000, 0.0000000000], [1.9381952967, 1.3073292349, 0.0000000000]],
        molecular_volume_angstrom3: 105.5,
        provenance: "part 6 (Stubbs, Potoff and Siepmann 2004) Tables 1 and 2; not covered by the GROMACS distribution, so on the transcription alone",
    },
    TrappeSpec {
        name: "ethane",
        types: &["CH3", "CH3"],
        bonds: &[(0, 1)],
        geometry_angstrom: &[[0.0000000000, 0.0000000000, 0.0000000000], [1.5400000000, 0.0000000000, 0.0000000000]],
        molecular_volume_angstrom3: 92.8,
        provenance: "parts 1 and 5; alkane parameters cross-checked against the GROMACS trappeua distribution",
    },
    TrappeSpec {
        name: "ethanol",
        types: &["CH3", "CH2_OH", "O_OH", "H_OH"],
        bonds: &[(0, 1), (1, 2), (2, 3)],
        geometry_angstrom: &[[0.0000000000, 0.0000000000, 0.0000000000], [1.5400000000, 0.0000000000, 0.0000000000], [2.0166379440, 1.3482270841, 0.0000000000], [2.9615025219, 1.3322292877, 0.0000000000]],
        molecular_volume_angstrom3: 97.5,
        provenance: "part 5 (Chen, Potoff and Siepmann 2001) Table 1; torsions cross-checked against the GROMACS trappeua distribution",
    },
    TrappeSpec {
        name: "ethyl-methyl-ether",
        types: &["CH3", "CH2_OE", "O_ETHER", "CH3_OE"],
        bonds: &[(0, 1), (1, 2), (2, 3)],
        geometry_angstrom: &[[0.0000000000, 0.0000000000, 0.0000000000], [1.5400000000, 0.0000000000, 0.0000000000], [2.0681952967, 1.3073292349, 0.0000000000], [3.4781952967, 1.3073292349, 0.0000000000]],
        molecular_volume_angstrom3: 140.5,
        provenance: "part 6 (Stubbs, Potoff and Siepmann 2004) Tables 1 and 2; not covered by the GROMACS distribution, so on the transcription alone",
    },
    TrappeSpec {
        name: "hexane",
        types: &["CH3", "CH2", "CH2", "CH2", "CH2", "CH3"],
        bonds: &[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)],
        geometry_angstrom: &[[0.0000000000, 0.0000000000, 0.0000000000], [1.5400000000, 0.0000000000, 0.0000000000], [2.1663744303, 1.4068600048, 0.0000000000], [3.7063744303, 1.4068600048, 0.0000000000], [4.3327488607, 2.8137200095, 0.0000000000], [5.8727488607, 2.8137200095, 0.0000000000]],
        molecular_volume_angstrom3: 216.6,
        provenance: "parts 1 and 5; alkane parameters cross-checked against the GROMACS trappeua distribution",
    },
    TrappeSpec {
        name: "methane",
        types: &["CH4"],
        bonds: &[],
        geometry_angstrom: &[[0.0000000000, 0.0000000000, 0.0000000000]],
        molecular_volume_angstrom3: 63.0,
        provenance: "part 1 (Martin and Siepmann 1998) Table 1",
    },
    TrappeSpec {
        name: "methanol",
        types: &["CH3_OH", "O_OH", "H_OH"],
        bonds: &[(0, 1), (1, 2)],
        geometry_angstrom: &[[0.0000000000, 0.0000000000, 0.0000000000], [1.4300000000, 0.0000000000, 0.0000000000], [1.7298529003, 0.8961658542, 0.0000000000]],
        molecular_volume_angstrom3: 68.3,
        provenance: "part 5 (Chen, Potoff and Siepmann 2001) Table 1; torsions cross-checked against the GROMACS trappeua distribution",
    },
    TrappeSpec {
        name: "pentane",
        types: &["CH3", "CH2", "CH2", "CH2", "CH3"],
        bonds: &[(0, 1), (1, 2), (2, 3), (3, 4)],
        geometry_angstrom: &[[0.0000000000, 0.0000000000, 0.0000000000], [1.5400000000, 0.0000000000, 0.0000000000], [2.1663744303, 1.4068600048, 0.0000000000], [3.7063744303, 1.4068600048, 0.0000000000], [4.3327488607, 2.8137200095, 0.0000000000]],
        molecular_volume_angstrom3: 189.0,
        provenance: "parts 1 and 5; alkane parameters cross-checked against the GROMACS trappeua distribution",
    },
    TrappeSpec {
        name: "propan-1-ol",
        types: &["CH3", "CH2", "CH2_OH", "O_OH", "H_OH"],
        bonds: &[(0, 1), (1, 2), (2, 3), (3, 4)],
        geometry_angstrom: &[[0.0000000000, 0.0000000000, 0.0000000000], [1.5400000000, 0.0000000000, 0.0000000000], [2.1663744303, 1.4068600048, 0.0000000000], [3.5919072762, 1.2939170752, 0.0000000000], [3.9616036086, 2.1636007084, 0.0000000000]],
        molecular_volume_angstrom3: 126.2,
        provenance: "part 5 (Chen, Potoff and Siepmann 2001) Table 1; torsions cross-checked against the GROMACS trappeua distribution",
    },
    TrappeSpec {
        name: "propan-2-ol",
        types: &["CH3", "CH_OH", "CH3", "O_OH", "H_OH"],
        bonds: &[(0, 1), (1, 2), (1, 3), (3, 4)],
        geometry_angstrom: &[[0.0000000000, 0.0000000000, 0.0000000000], [1.5400000000, 0.0000000000, 0.0000000000], [2.1168941539, 1.4278631360, 0.0000000000], [1.9864754758, -0.6944583837, -1.1675989049], [1.6251065258, -1.5675251251, -1.1537444069]],
        molecular_volume_angstrom3: 125.4,
        provenance: "part 5 (Chen, Potoff and Siepmann 2001) Table 1; torsions cross-checked against the GROMACS trappeua distribution",
    },
    TrappeSpec {
        name: "propanal",
        types: &["CH3", "CH2_ALD", "CH_ALD", "O_ALD"],
        bonds: &[(0, 1), (1, 2), (2, 3)],
        geometry_angstrom: &[[0.0000000000, 0.0000000000, 0.0000000000], [1.5400000000, 0.0000000000, 0.0000000000], [2.1582396975, 1.3885890956, 0.0000000000], [3.3651035021, 1.5453333367, 0.0000000000]],
        molecular_volume_angstrom3: 122.7,
        provenance: "part 6 (Stubbs, Potoff and Siepmann 2004) Tables 1 and 2; not covered by the GROMACS distribution, so on the transcription alone",
    },
    TrappeSpec {
        name: "propane",
        types: &["CH3", "CH2", "CH3"],
        bonds: &[(0, 1), (1, 2)],
        geometry_angstrom: &[[0.0000000000, 0.0000000000, 0.0000000000], [1.5400000000, 0.0000000000, 0.0000000000], [2.1663744303, 1.4068600048, 0.0000000000]],
        molecular_volume_angstrom3: 126.3,
        provenance: "parts 1 and 5; alkane parameters cross-checked against the GROMACS trappeua distribution",
    },
];

/// Builds the named solvent's template, deriving every bend, torsion and
/// exclusion from its connectivity.
pub fn trappe_template(name: &str) -> Result<TrappeTemplate> {
    let key = name.trim().to_ascii_lowercase().replace([' ', '_'], "-");
    let Some(spec) = TRAPPE_SOLVENTS.iter().find(|s| s.name == key) else {
        let known: Vec<&str> = TRAPPE_SOLVENTS.iter().map(|s| s.name).collect();
        bail!("no TraPPE-UA template for solvent `{name}`; available: {}", known.join(", "));
    };
    TrappeTemplate::build(spec.name, spec.types, spec.bonds, spec.geometry_angstrom, spec.provenance)
}
