#[derive(Debug, Clone, PartialEq)]
pub struct FitStructure {
    pub id: String,
    pub charge: i32,
    pub spin_multiplicity: usize,
    pub atoms: Vec<String>,
    pub coordinates_bohr: Vec<[f64; 3]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReactionFamily {
    HAbstraction,
    O2Addition,
    Ro2Isomerization,
    Ro2Decomposition,
    Ho2Ro2,
    Ro2Ro2,
    OxygenatedFunctionalGroup,
    BarrierlessEntrance,
    Other,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ReactionCase {
    pub id: String,
    pub family: ReactionFamily,
    pub reactants: Vec<FitStructure>,
    pub products: Vec<FitStructure>,
    pub ts: Option<FitStructure>,
    pub path_points: Vec<PathPoint>,
    pub reference: ReferenceData,
    pub weight: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PathPoint {
    pub structure: FitStructure,
    pub reference_delta_kcal: Option<f64>,
    pub weight: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ForceBlock {
    pub structure: FitStructure,
    pub forces_hartree_per_bohr: Vec<[f64; 3]>,
    pub weight: f64,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct ReferenceData {
    pub barrier_kcal: Option<f64>,
    pub reaction_energy_kcal: Option<f64>,
    pub path_energies_kcal: Vec<f64>,
    pub forces: Vec<ForceBlock>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnergyResult {
    pub energy_hartree: f64,
    pub converged: bool,
    pub n_scf_iter: usize,
}
