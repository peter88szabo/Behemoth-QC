#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum OrbitalType {
    S,
    P,
    D,
    F,
    G,
    H,
    I,
    Unknown(String),
}

impl Default for OrbitalType {
    fn default() -> Self {
        OrbitalType::S
    }
}

