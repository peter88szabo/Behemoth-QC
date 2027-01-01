//! The built-in OPLS-AA solvent library.
//!
//! Behemoth-QC converted the OPLSAA-DB connectivity and geometries to Rust
//! records and assigned the paper's parameters as described below. See
//! LICENSES/Apache-2.0.txt for the original database terms.
//!
//! Each entry names its OPLS atom types, its connectivity and a reference
//! geometry. Charges and Lennard-Jones parameters come from
//! [`super::parameters`], which is the 1996 paper; nothing is taken from a
//! derived file without being checked against it.
//!
//! # How these were assembled, and what was verified
//!
//! Connectivity and reference geometries come from the OPLSAA-DB collection of
//! per-molecule topologies (Apache-2.0). Every atom type used here was checked
//! against the paper's Supporting Information tables before the entry was
//! admitted: all twenty non-sulfur solvents reproduce the paper's charges
//! exactly, and each molecule is verified neutral.
//!
//! The four sulfur solvents are the exception and are marked as such in their
//! provenance. The derived files carry a post-1996 revision
//! (`S(RSH) = -0.335, H(S) = +0.155` against the paper's `-0.435 / +0.255`),
//! so only their connectivity and geometry are used and the charges come from
//! the paper. Both sets are internally consistent and both give a neutral
//! molecule; they are simply different revisions, and mixing them silently is
//! what this note exists to prevent.
//!
//! Entries absent for a reason: methanol has no neutral entry in that
//! collection (its methanol identifier is methoxide), so it is built from the
//! paper's types and standard internal coordinates; butane and isobutane
//! appear there only with united-atom types, which this all-atom
//! implementation does not accept.

use anyhow::{bail, Result};

use super::template::SolventTemplate;

/// A solvent as declared: types, bonds and a reference geometry in Angstrom.
pub struct SolventSpec {
    pub name: &'static str,
    pub types: &'static [u16],
    pub bonds: &'static [(usize, usize)],
    pub geometry_angstrom: &'static [[f64; 3]],
    /// Volume one molecule occupies in the liquid, cubic Angstrom. Used only
    /// to size the sphere a droplet is first packed into, which is then
    /// relaxed and equilibrated, so it needs to be about right rather than
    /// exact. Values are the paper's own computed molecular volumes (Tables 9
    /// and 10) where it reports them; benzene, toluene and hexane are not
    /// among its simulated liquids and use experimental molar volumes at
    /// 25 C instead.
    pub molecular_volume_angstrom3: f64,
    pub provenance: &'static str,
}

/// Every solvent this implementation ships.
pub const SOLVENTS: &[SolventSpec] = &[
    SolventSpec {
        name: "2-methylpropan-2-ol",
        molecular_volume_angstrom3: 150.9,
        types: &[154, 155, 159, 135, 135, 135, 140, 140, 140, 140, 140, 140, 140, 140, 140],
        bonds: &[(0, 1), (0, 2), (2, 3), (2, 4), (2, 5), (3, 6), (3, 7), (3, 8), (4, 9), (4, 10), (4, 11), (5, 12), (5, 13), (5, 14)],
        geometry_angstrom: &[[1.0000, 1.0000, 0.0000], [0.0550, 1.0000, 0.0000], [1.4640, 1.0000, -1.3300], [2.9970, 1.0020, -1.2690], [0.9330, 2.2680, -2.0110], [0.9330, -0.2680, -2.0110], [3.4330, 1.0010, -2.2680], [3.3710, 1.8810, -0.7430], [3.3730, 0.1240, -0.7430], [1.2640, 2.3220, -3.0490], [-0.1570, 2.2930, -2.0280], [1.2760, 3.1670, -1.4960], [1.2640, -0.3220, -3.0490], [1.2760, -1.1670, -1.4960], [-0.1570, -0.2930, -2.0280]],
        provenance: "charges and Lennard-Jones: paper Tables 1/2/5, verified against OPLSAA-DB M_6386; connectivity and geometry: OPLSAA-DB M_6386",
    },
    SolventSpec {
        name: "acetaldehyde",
        molecular_volume_angstrom3: 96.2,
        types: &[277, 278, 135, 279, 282, 282, 282],
        bonds: &[(0, 1), (0, 2), (0, 3), (2, 4), (2, 5), (2, 6)],
        geometry_angstrom: &[[1.0000, 1.0000, 0.0000], [-0.2280, 1.0000, 0.0000], [1.7710, 1.0000, -1.3110], [1.6040, 1.0010, 0.9070], [1.0820, 1.0000, -2.1550], [2.4010, 0.1130, -1.3750], [2.4010, 1.8870, -1.3750]],
        provenance: "charges and Lennard-Jones: paper Tables 1/2/5, verified against OPLSAA-DB M_177; connectivity and geometry: OPLSAA-DB M_177",
    },
    SolventSpec {
        name: "acetic-acid",
        molecular_volume_angstrom3: 94.1,
        types: &[267, 269, 268, 135, 270, 140, 140, 140],
        bonds: &[(0, 1), (0, 2), (0, 3), (2, 4), (3, 5), (3, 6), (3, 7)],
        geometry_angstrom: &[[1.0000, 1.0000, 0.0000], [-0.2250, 1.0000, 0.0000], [1.7370, 1.0000, -1.1390], [1.8580, 1.0020, 1.2550], [1.1490, 1.0000, -1.8780], [1.2280, 1.0030, 2.1450], [2.4920, 1.8880, 1.2790], [2.4920, 0.1160, 1.2820]],
        provenance: "charges and Lennard-Jones: paper Tables 1/2/5, verified against OPLSAA-DB M_176; connectivity and geometry: OPLSAA-DB M_176",
    },
    SolventSpec {
        name: "acetone",
        molecular_volume_angstrom3: 121.2,
        types: &[280, 281, 135, 135, 282, 282, 282, 282, 282, 282],
        bonds: &[(0, 1), (0, 2), (0, 3), (2, 4), (2, 5), (2, 6), (3, 7), (3, 8), (3, 9)],
        geometry_angstrom: &[[1.0000, 1.0000, 0.0000], [-0.2270, 1.0000, 0.0000], [1.7880, 1.0000, -1.3010], [1.7880, 1.0020, 1.3010], [1.1080, 1.0000, -2.1520], [2.4190, 0.1130, -1.3600], [2.4190, 1.8870, -1.3600], [1.1080, 1.0030, 2.1520], [2.4190, 1.8890, 1.3590], [2.4190, 0.1150, 1.3610]],
        provenance: "charges and Lennard-Jones: paper Tables 1/2/5, verified against OPLSAA-DB M_180; connectivity and geometry: OPLSAA-DB M_180",
    },
    SolventSpec {
        name: "benzene",
        molecular_volume_angstrom3: 148.0,
        types: &[145, 145, 145, 145, 145, 145, 146, 146, 146, 146, 146, 146],
        bonds: &[(0, 1), (0, 2), (0, 6), (1, 3), (1, 7), (2, 4), (2, 8), (3, 5), (3, 9), (4, 5), (4, 10), (5, 11)],
        geometry_angstrom: &[[1.0000, 1.0000, 0.0000], [-0.4090, 1.0000, 0.0000], [1.7030, 1.0000, -1.2210], [-1.1120, 1.0000, -1.2210], [0.9970, 1.0000, -2.4400], [-0.4060, 1.0000, -2.4400], [1.5390, 1.0010, 0.9360], [-0.9480, 0.9990, 0.9360], [2.7840, 1.0010, -1.2210], [-2.1930, 0.9990, -1.2210], [1.5360, 1.0010, -3.3760], [-0.9450, 0.9990, -3.3760]],
        provenance: "charges and Lennard-Jones: paper Tables 1/2/5, verified against OPLSAA-DB M_241; connectivity and geometry: OPLSAA-DB M_241",
    },
    SolventSpec {
        name: "butanone",
        molecular_volume_angstrom3: 148.8,
        types: &[136, 280, 281, 135, 135, 282, 282, 282, 282, 282, 140, 140, 140],
        bonds: &[(0, 1), (0, 4), (0, 5), (0, 6), (1, 2), (1, 3), (3, 7), (3, 8), (3, 9), (4, 10), (4, 11), (4, 12)],
        geometry_angstrom: &[[1.0000, 1.0000, 0.0000], [-0.5300, 1.0000, 0.0000], [-1.1830, 1.0000, 1.0410], [-1.2190, 1.0020, -1.3560], [1.6110, 1.0000, 1.4110], [1.3430, 0.1230, -0.5500], [1.3430, 1.8770, -0.5500], [-2.3020, 1.0000, -1.2260], [-0.9360, 1.8890, -1.9220], [-0.9360, 0.1160, -1.9240], [2.6990, 0.9990, 1.3640], [1.3000, 0.1190, 1.9750], [1.3000, 1.8810, 1.9750]],
        provenance: "charges and Lennard-Jones: paper Tables 1/2/5, verified against OPLSAA-DB M_6569; connectivity and geometry: OPLSAA-DB M_6569",
    },
    SolventSpec {
        name: "cyclohexane",
        molecular_volume_angstrom3: 185.1,
        types: &[136, 136, 136, 136, 136, 136, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140, 140],
        bonds: &[(0, 1), (0, 5), (0, 6), (0, 12), (1, 2), (1, 7), (1, 13), (2, 3), (2, 8), (2, 14), (3, 4), (3, 9), (3, 15), (4, 5), (4, 10), (4, 16), (5, 11), (5, 17)],
        geometry_angstrom: &[[1.0000, 1.0000, 0.0000], [-0.5380, 1.0000, 0.0000], [-1.0950, 1.0000, 1.4330], [-0.5330, -0.1760, 2.2490], [1.0040, -0.1740, 2.2440], [1.5570, -0.1760, 0.8190], [1.3710, 0.9530, -1.0240], [-0.9090, 1.8680, -0.5470], [-2.1840, 0.9530, 1.4080], [-0.9050, -0.1290, 3.2730], [1.3790, -1.0420, 2.7890], [2.6460, -0.1290, 0.8430], [1.3650, 1.9400, 0.4170], [-0.9020, 0.1210, -0.5330], [-0.8380, 1.9400, 1.9240], [-0.8980, -1.1160, 1.8320], [1.3690, 0.7050, 2.7770], [1.3010, -1.1160, 0.3280]],
        provenance: "charges and Lennard-Jones: paper Tables 1/2/5, verified against OPLSAA-DB M_8078; connectivity and geometry: OPLSAA-DB M_8078",
    },
    SolventSpec {
        name: "diethyl-ether",
        molecular_volume_angstrom3: 173.5,
        types: &[180, 182, 182, 135, 185, 185, 140, 140, 140, 135, 185, 185, 140, 140, 140],
        bonds: &[(0, 1), (0, 2), (1, 3), (1, 4), (1, 5), (2, 9), (2, 10), (2, 11), (3, 6), (3, 7), (3, 8), (9, 12), (9, 13), (9, 14)],
        geometry_angstrom: &[[1.0000, 1.0000, 0.0000], [-0.4170, 1.0000, 0.0000], [1.5500, 1.0000, -1.3060], [-0.8990, 0.9980, 1.4510], [-0.7950, 1.8810, -0.5200], [-0.7950, 0.1190, -0.5200], [-1.9880, 0.9990, 1.5010], [-0.5370, 1.8790, 1.9820], [-0.5370, 0.1160, 1.9800], [3.0750, 1.0020, -1.1870], [1.2170, 1.8820, -1.8560], [1.2170, 0.1180, -1.8560], [3.4230, 0.1210, -0.6470], [3.4210, 1.8840, -0.6480], [3.5430, 1.0010, -2.1710]],
        provenance: "charges and Lennard-Jones: paper Tables 1/2/5, verified against OPLSAA-DB M_3283; connectivity and geometry: OPLSAA-DB M_3283",
    },
    SolventSpec {
        name: "dimethoxymethane",
        molecular_volume_angstrom3: 147.1,
        types: &[186, 189, 181, 186, 190, 190, 181, 185, 185, 185, 185, 185, 185],
        bonds: &[(0, 1), (0, 2), (1, 3), (1, 4), (1, 5), (2, 10), (2, 11), (2, 12), (3, 6), (6, 7), (6, 8), (6, 9)],
        geometry_angstrom: &[[1.0000, 1.0000, 0.0000], [-0.3910, 1.0000, 0.0000], [1.5630, 1.0000, -1.3040], [-0.9180, -0.1760, -0.5220], [-0.7600, 1.8420, -0.5890], [-0.7400, 1.1470, 1.0240], [-0.6420, -1.3180, 0.2750], [-1.0600, -1.2140, 1.2770], [0.4310, -1.4940, 0.3620], [-1.0830, -2.2010, -0.1880], [2.6500, 1.0010, -1.2310], [1.2570, 1.8820, -1.8680], [1.2720, 0.1100, -1.8630]],
        provenance: "charges and Lennard-Jones: paper Tables 1/2/5, verified against OPLSAA-DB M_8020; connectivity and geometry: OPLSAA-DB M_8020",
    },
    SolventSpec {
        name: "dimethyl-ether",
        molecular_volume_angstrom3: 105.5,
        types: &[180, 181, 181, 185, 185, 185, 185, 185, 185],
        bonds: &[(0, 1), (0, 2), (1, 3), (1, 4), (1, 5), (2, 6), (2, 7), (2, 8)],
        geometry_angstrom: &[[1.0000, 1.0000, 0.0000], [-0.4170, 1.0000, 0.0000], [1.5420, 1.0000, -1.3090], [-0.7830, 0.9990, 1.0270], [-0.8110, 1.8860, -0.4990], [-0.8110, 0.1140, -0.4990], [2.6300, 1.0010, -1.2550], [1.2310, 1.8860, -1.8640], [1.2310, 0.1140, -1.8640]],
        provenance: "charges and Lennard-Jones: paper Tables 1/2/5, verified against OPLSAA-DB M_8254; connectivity and geometry: OPLSAA-DB M_8254",
    },
    SolventSpec {
        name: "dimethyl-sulfide",
        molecular_volume_angstrom3: 124.5,
        types: &[202, 209, 209, 140, 140, 140, 140, 140, 140],
        bonds: &[(0, 1), (0, 2), (1, 3), (1, 4), (1, 5), (2, 6), (2, 7), (2, 8)],
        geometry_angstrom: &[[1.0000, 1.0000, 0.0000], [-0.8130, 1.0000, 0.0000], [1.3160, 1.0000, -1.7850], [-1.1870, 0.9990, 1.0240], [-1.1960, 1.8860, -0.5070], [-1.1960, 0.1140, -0.5070], [2.3900, 1.0010, -1.9750], [0.8840, 1.8860, -2.2510], [0.8840, 0.1140, -2.2510]],
        provenance: "charges and Lennard-Jones: paper Table 2 (NOT the revised values in derived files); connectivity and geometry: OPLSAA-DB M_1068",
    },
    SolventSpec {
        name: "ethane",
        molecular_volume_angstrom3: 92.8,
        types: &[135, 135, 140, 140, 140, 140, 140, 140],
        bonds: &[(0, 1), (0, 5), (0, 6), (0, 7), (1, 2), (1, 3), (1, 4)],
        geometry_angstrom: &[[1.0000, 1.0000, 0.0000], [-0.5310, 1.0000, 0.0000], [-0.9220, 1.0000, 1.0180], [-0.9220, 0.1180, -0.5080], [-0.9220, 1.8820, -0.5080], [1.3910, 0.9990, -1.0180], [1.3910, 0.1190, 0.5090], [1.3910, 1.8810, 0.5090]],
        provenance: "charges and Lennard-Jones: paper Tables 1/2/5, verified against OPLSAA-DB M_6324; connectivity and geometry: OPLSAA-DB M_6324",
    },
    SolventSpec {
        name: "ethanethiol",
        molecular_volume_angstrom3: 120.7,
        types: &[200, 204, 206, 135, 140, 140, 140, 140, 140],
        bonds: &[(0, 1), (0, 2), (2, 3), (2, 4), (2, 5), (3, 6), (3, 7), (3, 8)],
        geometry_angstrom: &[[1.0000, 1.0000, 0.0000], [-0.3370, 1.0000, 0.0000], [1.2020, 1.0000, -1.8000], [2.6980, 1.0020, -2.1220], [0.7140, 0.1200, -2.2200], [0.7140, 1.8800, -2.2200], [2.8640, 1.0010, -3.2000], [3.1870, 1.8840, -1.7080], [3.1890, 0.1210, -1.7080]],
        provenance: "charges and Lennard-Jones: paper Table 2 (NOT the revised values in derived files); connectivity and geometry: OPLSAA-DB M_6343",
    },
    SolventSpec {
        name: "ethanol",
        molecular_volume_angstrom3: 97.5,
        types: &[154, 155, 157, 135, 140, 140, 140, 140, 140],
        bonds: &[(0, 1), (0, 2), (2, 3), (2, 4), (2, 5), (3, 6), (3, 7), (3, 8)],
        geometry_angstrom: &[[1.0000, 1.0000, 0.0000], [0.0540, 1.0000, 0.0000], [1.4620, 1.0000, -1.3340], [2.9920, 1.0020, -1.3270], [1.0800, 1.8800, -1.8530], [1.0800, 0.1200, -1.8530], [3.3860, 1.0010, -2.3440], [3.3810, 1.8840, -0.8180], [3.3840, 0.1210, -0.8170]],
        provenance: "charges and Lennard-Jones: paper Tables 1/2/5, verified against OPLSAA-DB M_702; connectivity and geometry: OPLSAA-DB M_702",
    },
    SolventSpec {
        name: "ethyl-methyl-ether",
        molecular_volume_angstrom3: 140.5,
        types: &[180, 182, 181, 135, 185, 185, 140, 140, 140, 185, 185, 185],
        bonds: &[(0, 1), (0, 2), (1, 3), (1, 4), (1, 5), (2, 9), (2, 10), (2, 11), (3, 6), (3, 7), (3, 8)],
        geometry_angstrom: &[[1.0000, 1.0000, 0.0000], [-0.4170, 1.0000, 0.0000], [1.5450, 1.0000, -1.3090], [-0.8990, 0.9980, 1.4510], [-0.7950, 1.8820, -0.5200], [-0.7950, 0.1180, -0.5200], [-1.9880, 0.9990, 1.5010], [-0.5370, 1.8790, 1.9820], [-0.5370, 0.1160, 1.9800], [2.6330, 1.0010, -1.2510], [1.2370, 1.8870, -1.8640], [1.2370, 0.1130, -1.8640]],
        provenance: "charges and Lennard-Jones: paper Tables 1/2/5, verified against OPLSAA-DB M_10903; connectivity and geometry: OPLSAA-DB M_10903",
    },
    SolventSpec {
        name: "ethyl-methyl-sulfide",
        molecular_volume_angstrom3: 153.1,
        types: &[202, 209, 210, 140, 140, 140, 135, 140, 140, 140, 140, 140],
        bonds: &[(0, 1), (0, 2), (1, 3), (1, 4), (1, 5), (2, 6), (2, 7), (2, 8), (6, 9), (6, 10), (6, 11)],
        geometry_angstrom: &[[1.0000, 1.0000, 0.0000], [-0.8130, 1.0000, 0.0000], [1.3180, 1.0000, -1.7840], [-1.1860, 0.9990, 1.0240], [-1.1960, 1.8860, -0.5070], [-1.1960, 0.1140, -0.5070], [2.8080, 1.0020, -2.1280], [0.8390, 1.8760, -2.2230], [0.8390, 0.1240, -2.2230], [2.9620, 1.0000, -3.2070], [3.3000, 1.8830, -1.7170], [3.3020, 0.1220, -1.7160]],
        provenance: "charges and Lennard-Jones: paper Table 2 (NOT the revised values in derived files); connectivity and geometry: OPLSAA-DB M_12230",
    },
    SolventSpec {
        name: "hexane",
        molecular_volume_angstrom3: 216.6,
        types: &[136, 136, 136, 136, 140, 140, 140, 140, 135, 140, 140, 135, 140, 140, 140, 140, 140, 140, 140, 140],
        bonds: &[(0, 1), (0, 3), (0, 4), (0, 5), (1, 2), (1, 6), (1, 7), (2, 8), (2, 9), (2, 10), (3, 11), (3, 12), (3, 13), (8, 14), (8, 15), (8, 16), (11, 17), (11, 18), (11, 19)],
        geometry_angstrom: &[[1.0000, 1.0000, 0.0000], [-0.5350, 1.0000, 0.0000], [-1.1220, 1.0000, 1.4190], [1.5870, 0.9980, -1.4190], [1.3630, 1.8740, 0.5440], [1.3630, 0.1260, 0.5440], [-0.8980, 1.8730, -0.5450], [-0.8980, 0.1260, -0.5430], [-2.6550, 1.0020, 1.4190], [-0.7610, 1.8730, 1.9640], [-0.7610, 0.1270, 1.9640], [3.1200, 1.0000, -1.4190], [1.2270, 0.1240, -1.9620], [1.2270, 1.8710, -1.9650], [-3.0440, 1.0000, 2.4380], [-3.0480, 1.8850, 0.9130], [-3.0500, 0.1200, 0.9130], [3.5080, 0.9970, -2.4380], [3.5130, 1.8830, -0.9150], [3.5150, 0.1190, -0.9120]],
        provenance: "charges and Lennard-Jones: paper Tables 1/2/5, verified against OPLSAA-DB M_8058; connectivity and geometry: OPLSAA-DB M_8058",
    },
    SolventSpec {
        name: "methanol",
        molecular_volume_angstrom3: 68.3,
        types: &[157, 156, 156, 156, 154, 155],
        bonds: &[(0, 1), (0, 2), (0, 3), (0, 4), (4, 5)],
        geometry_angstrom: &[[0.0000, 0.0000, 0.0000], [1.0275, 0.0000, -0.3638], [-0.5137, 0.8898, -0.3638], [-0.5137, -0.8898, -0.3638], [0.0000, 0.0000, 1.4100], [0.8962, 0.0000, 1.7099]],
        provenance: "types and charges: paper Table 1; geometry: standard internal coordinates (C-O 1.410, O-H 0.945, C-H 1.090 A)",
    },
    SolventSpec {
        name: "phenol",
        molecular_volume_angstrom3: 148.8,
        types: &[166, 145, 145, 145, 145, 145, 167, 146, 146, 146, 146, 146, 168],
        bonds: &[(0, 1), (0, 2), (0, 6), (1, 3), (1, 7), (2, 4), (2, 8), (3, 5), (3, 9), (4, 5), (4, 10), (5, 11), (6, 12)],
        geometry_angstrom: &[[1.0000, 1.0000, 0.0000], [-0.4100, 1.0000, 0.0000], [1.7030, 1.0000, -1.2200], [-1.1120, 1.0000, -1.2220], [0.9980, 1.0000, -2.4390], [-0.4050, 1.0000, -2.4410], [1.6900, 1.0010, 1.1760], [-0.9620, 0.9990, 0.9280], [2.7830, 1.0010, -1.2170], [-2.1920, 0.9990, -1.2230], [1.5400, 1.0010, -3.3730], [-0.9440, 0.9990, -3.3780], [1.1350, 1.0020, 1.9390]],
        provenance: "charges and Lennard-Jones: paper Tables 1/2/5, verified against OPLSAA-DB M_996; connectivity and geometry: OPLSAA-DB M_996",
    },
    SolventSpec {
        name: "propan-1-ol",
        molecular_volume_angstrom3: 126.2,
        types: &[154, 155, 157, 136, 135, 140, 140, 140, 140, 140, 140, 140],
        bonds: &[(0, 1), (0, 2), (2, 3), (2, 5), (2, 6), (3, 4), (3, 7), (3, 8), (4, 9), (4, 10), (4, 11)],
        geometry_angstrom: &[[1.0000, 1.0000, 0.0000], [0.0540, 1.0000, 0.0000], [1.4600, 1.0000, -1.3330], [2.9930, 1.0020, -1.3300], [3.5840, 1.0000, -2.7450], [1.0750, 0.1190, -1.8500], [1.0750, 1.8810, -1.8500], [3.3580, 0.1300, -0.7860], [3.3560, 1.8750, -0.7870], [4.6730, 1.0030, -2.7080], [3.2680, 1.8810, -3.3040], [3.2700, 0.1170, -3.3020]],
        provenance: "charges and Lennard-Jones: paper Tables 1/2/5, verified against OPLSAA-DB M_1031; connectivity and geometry: OPLSAA-DB M_1031",
    },
    SolventSpec {
        name: "propan-2-ol",
        molecular_volume_angstrom3: 125.4,
        types: &[158, 135, 135, 154, 140, 140, 140, 140, 140, 140, 140, 155],
        bonds: &[(0, 1), (0, 2), (0, 3), (0, 4), (1, 5), (1, 6), (1, 7), (2, 8), (2, 9), (2, 10), (3, 11)],
        geometry_angstrom: &[[1.0000, 1.0000, 0.0000], [-0.5320, 1.0000, 0.0000], [1.5820, 1.0000, -1.4170], [1.4520, 2.1620, 0.6590], [1.3660, 0.1250, 0.5400], [-0.9320, 0.9990, 1.0140], [-0.9210, 0.1170, -0.5080], [-0.9280, 1.8770, -0.5140], [2.6730, 1.0010, -1.3910], [1.2570, 1.8760, -1.9790], [1.2710, 0.1140, -1.9690], [1.1610, 2.1410, 1.5590]],
        provenance: "charges and Lennard-Jones: paper Tables 1/2/5, verified against OPLSAA-DB M_3776; connectivity and geometry: OPLSAA-DB M_3776",
    },
    SolventSpec {
        name: "propanal",
        molecular_volume_angstrom3: 122.7,
        types: &[277, 278, 136, 279, 135, 282, 282, 140, 140, 140],
        bonds: &[(0, 1), (0, 2), (0, 3), (2, 4), (2, 5), (2, 6), (4, 7), (4, 8), (4, 9)],
        geometry_angstrom: &[[1.0000, 1.0000, 0.0000], [-0.2280, 1.0000, 0.0000], [1.7730, 1.0000, -1.3140], [1.6030, 1.0010, 0.9080], [2.8020, 2.1380, -1.3730], [1.0650, 1.0920, -2.1380], [2.2700, 0.0360, -1.4210], [3.3410, 2.1190, -2.3210], [2.3180, 3.1110, -1.2870], [3.5370, 2.0540, -0.5720]],
        provenance: "charges and Lennard-Jones: paper Tables 1/2/5, verified against OPLSAA-DB M_527; connectivity and geometry: OPLSAA-DB M_527",
    },
    SolventSpec {
        name: "propane",
        molecular_volume_angstrom3: 126.3,
        types: &[136, 135, 135, 140, 140, 140, 140, 140, 140, 140, 140],
        bonds: &[(0, 1), (0, 2), (0, 9), (0, 10), (1, 3), (1, 4), (1, 5), (2, 6), (2, 7), (2, 8)],
        geometry_angstrom: &[[1.0000, 1.0000, 0.0000], [-0.5330, 1.0000, 0.0000], [1.5860, 1.0000, -1.4160], [-0.9210, 0.9990, 1.0190], [-0.9270, 1.8820, -0.5060], [-0.9270, 0.1180, -0.5060], [2.6760, 1.0010, -1.3860], [1.2700, 1.8820, -1.9750], [1.2700, 0.1180, -1.9750], [1.3620, 0.1260, 0.5430], [1.3620, 1.8720, 0.5460]],
        provenance: "charges and Lennard-Jones: paper Tables 1/2/5, verified against OPLSAA-DB M_6334; connectivity and geometry: OPLSAA-DB M_6334",
    },
    SolventSpec {
        name: "propane-1-thiol",
        molecular_volume_angstrom3: 148.2,
        types: &[200, 204, 206, 136, 140, 140, 135, 140, 140, 140, 140, 140],
        bonds: &[(0, 1), (0, 2), (2, 3), (2, 4), (2, 5), (3, 6), (3, 7), (3, 8), (6, 9), (6, 10), (6, 11)],
        geometry_angstrom: &[[1.0000, 1.0000, 0.0000], [-0.3370, 1.0000, 0.0000], [1.1980, 1.0000, -1.8000], [2.6970, 1.0020, -2.1260], [0.7070, 0.1190, -2.2150], [0.7070, 1.8810, -2.2150], [2.9710, 1.0000, -3.6350], [3.1660, 1.8760, -1.6730], [3.1680, 0.1290, -1.6720], [2.5430, 1.8810, -4.1150], [4.0430, 1.0030, -3.8330], [2.5460, 0.1170, -4.1120]],
        provenance: "charges and Lennard-Jones: paper Table 2 (NOT the revised values in derived files); connectivity and geometry: OPLSAA-DB M_7848",
    },
    SolventSpec {
        name: "toluene",
        molecular_volume_angstrom3: 176.5,
        types: &[145, 145, 145, 145, 145, 145, 148, 146, 146, 146, 146, 146, 140, 140, 140],
        bonds: &[(0, 1), (0, 2), (0, 6), (1, 3), (1, 7), (2, 4), (2, 8), (3, 5), (3, 9), (4, 5), (4, 10), (5, 11), (6, 12), (6, 13), (6, 14)],
        geometry_angstrom: &[[1.0000, 1.0000, 0.0000], [-0.4110, 1.0000, 0.0000], [1.6980, 1.0000, -1.2250], [-1.1150, 1.0000, -1.2200], [0.9890, 1.0000, -2.4420], [-0.4120, 1.0000, -2.4400], [1.7670, 1.0020, 1.3060], [-0.9570, 0.9990, 0.9320], [2.7790, 1.0010, -1.2340], [-2.1960, 0.9990, -1.2170], [1.5260, 1.0010, -3.3790], [-0.9540, 0.9990, -3.3750], [1.0930, 1.0030, 2.1640], [2.4000, 0.1160, 1.3720], [2.4000, 1.8870, 1.3700]],
        provenance: "charges and Lennard-Jones: paper Tables 1/2/5, verified against OPLSAA-DB M_1140; connectivity and geometry: OPLSAA-DB M_1140",
    },
];

/// Builds the named solvent's template, deriving every bonded term and
/// exclusion from its connectivity.
pub fn solvent_template(name: &str) -> Result<SolventTemplate> {
    let key = name.trim().to_ascii_lowercase().replace([' ', '_'], "-");
    let Some(spec) = SOLVENTS.iter().find(|s| s.name == key) else {
        let known: Vec<&str> = SOLVENTS.iter().map(|s| s.name).collect();
        bail!("no OPLS-AA template for solvent `{name}`; available: {}", known.join(", "));
    };
    SolventTemplate::build(spec.name, spec.types, spec.bonds, spec.geometry_angstrom, spec.provenance)
}
