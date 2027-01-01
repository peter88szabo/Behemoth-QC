//! Per-molecule ECP engine choice; no process-global switches or hidden fallback.
use anyhow::{bail, Result};

/// The two independent integral engines evaluate the same scalar Hamiltonian.
/// Auto retains libecpint when compiled in and uses Rust in builds without it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EcpBackend {
    #[default]
    Auto,
    Libecpint,
    NativeRust,
}
impl EcpBackend {
    /// Resolve a build-dependent default. An explicit unavailable library is
    /// an error; it never silently changes the requested validation backend.
    pub fn resolved(self) -> Result<Self> {
        match self {
            Self::Auto => Ok(if cfg!(feature = "libecpint") {
                Self::Libecpint
            } else {
                Self::NativeRust
            }),
            Self::Libecpint if !cfg!(feature = "libecpint") => bail!(
                "ecp_backend=libecpint requires the libecpint Cargo feature; use native or auto"
            ),
            explicit => Ok(explicit),
        }
    }
    /// Stable human-readable backend name for calculation provenance.
    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Libecpint => "libecpint",
            Self::NativeRust => "native Rust",
        }
    }
}
impl std::str::FromStr for EcpBackend {
    type Err = anyhow::Error;
    fn from_str(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "libecpint" => Ok(Self::Libecpint),
            "native" | "rust" | "native_rust" => Ok(Self::NativeRust),
            _ => bail!("unknown ECP backend `{value}`; choose auto, native, or libecpint"),
        }
    }
}
