//! Common report of how an SCF builds its Coulomb and exchange matrices.

/// Use of RI-JK (def2-universal-jkfit) inside an integral-direct SCF.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RijkInDirect {
    /// RI-JK iterations carry an exact correction (see `fitted_correction`).
    Driven,
    /// The converged RI-JK density is the initial guess.
    InitialDensity,
    /// Four-centre builds only.
    Off,
}

/// The Fock-build method actually used by an SCF.
#[derive(Clone, Copy, Debug)]
pub(crate) enum FockBuild<'a> {
    /// Packed four-centre AO integrals kept in memory.
    Stored,
    /// Factorised range-separated integrals.
    Factorized,
    /// Density-fitted J and K in the named auxiliary basis.
    Fitted(&'a str),
    /// Four-centre integrals recomputed for density differences. `automatic`
    /// tells that the program chose this for lack of memory.
    Direct { automatic: bool, rijk: RijkInDirect },
}

impl FockBuild<'_> {
    /// Report lines as (label, text).
    pub(crate) fn lines(&self) -> Vec<(&'static str, String)> {
        let method = "Fock build:";
        match self {
            Self::Stored => vec![(method, "stored four-centre integrals (exact)".into())],
            Self::Factorized => vec![(method, "factorised range-separated integrals".into())],
            Self::Fitted(basis) => vec![(method, format!("RI-JK, density-fitted J and K ({basis})"))],
            Self::Direct { automatic, rijk } => {
                let mut lines = vec![(
                    method,
                    "integral-direct, incremental (exact, integrals not stored)".to_string(),
                )];
                if *automatic {
                    lines.push(("Direct build chosen:", "automatically, stored integrals exceed the memory limit".into()));
                }
                lines.push((
                    "RI-JK in direct SCF:",
                    match rijk {
                        RijkInDirect::Driven => {
                            "yes (def2-universal-jkfit), with exact correction builds"
                        }
                        RijkInDirect::InitialDensity => {
                            "yes (def2-universal-jkfit), for the initial density"
                        }
                        RijkInDirect::Off => "no, plain direct builds",
                    }
                    .into(),
                ));
                lines
            }
        }
    }

    /// Prints the report in the two-column layout of the SCF headers.
    pub(crate) fn print(&self) {
        for (label, text) in self.lines() {
            println!("{label:<28}{text}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_report_names_the_role_of_rijk() {
        let text = |rijk| {
            FockBuild::Direct { automatic: false, rijk }
                .lines()
                .into_iter()
                .map(|(label, text)| format!("{label} {text}"))
                .collect::<Vec<_>>()
                .join("\n")
        };
        assert!(text(RijkInDirect::Driven).contains("RI-JK in direct SCF: yes"));
        assert!(text(RijkInDirect::Off).contains("RI-JK in direct SCF: no, plain"));
        assert!(!text(RijkInDirect::Off).contains("automatically"));
        assert!(FockBuild::Stored.lines()[0].1.contains("stored"));
    }
}
