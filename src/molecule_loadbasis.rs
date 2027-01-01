use crate::molecule::AODataFlat;
use crate::molecule::Molecule;
use crate::molecule::Primitive;
use crate::utils::generate_cartesian_ao_labels::get_cartesian_label;
use crate::utils::generate_lshells::generate_lshells;
use anyhow::Context;
use crate::utils::read_basis::parse_qchem_basis;
use crate::utils::read_basis::RawPrimitive; // simplified raw structure

#[allow(dead_code)]

impl Molecule {
    pub fn basis(mut self, basis: &str) -> Self {
        let basis_names = vec![basis.to_string(); self.atom.len()];
        self = self
            .basis_by_atom(&basis_names)
            .unwrap_or_else(|error| panic!("could not load basis `{basis}`: {error:#}"));
        self
    }

    /// Assigns an independently selected orbital basis to each atom. This is
    /// the mixed-basis counterpart of [`Molecule::basis`]; atom order follows
    /// the molecular geometry and errors are returned rather than hidden.
    pub fn basis_by_atom(mut self, basis_names: &[String]) -> anyhow::Result<Self> {
        anyhow::ensure!(
            basis_names.len() == self.atom.len(),
            "atom-wise basis list has {} entries for a {}-atom molecule",
            basis_names.len(),
            self.atom.len()
        );
        let mut labels = Vec::new();

        for (atom_index, (atom, basis)) in self.atom.iter_mut().zip(basis_names.iter()).enumerate()
        {
            let basis_file = basis.to_ascii_lowercase().replace('*', "_st");
            let text = crate::basis::data(&basis_file, crate::basis::Role::Orbital)
                .with_context(|| format!("orbital basis for atom {} ({})", atom_index + 1, atom.element))?;
            // Orbital bases and ECPs are paired in the same library file. A
            // ghost retains its orbital basis only, never the core potential.
            atom.ecp = if atom.ghost {
                None
            } else {
                crate::integrals::ecp::parse_ecp_for_element(text, &atom.element)?
            };
            if let Some(ecp) = &atom.ecp {
                anyhow::ensure!(
                    ecp.core_electrons < atom.nproton,
                    "ECP {} removes too many electrons from {}",
                    ecp.name,
                    atom.element
                );
                self.method.ecp_backend.resolved()?;
            }
            // Read raw basis primitives for this element
            let raw_primitives: Vec<RawPrimitive> =
                parse_qchem_basis(text, &basis_file, "basis", &atom.element)?;
            anyhow::ensure!(
                !raw_primitives.is_empty(),
                "orbital basis `{}` contains no functions for atom {} ({})",
                basis,
                atom_index + 1,
                atom.element
            );

            let mut basis_shells = Vec::new();

            for raw in raw_primitives {
                let lshells = generate_lshells(&raw.orbital);
                let shellsize = lshells.len() as isize;

                // Generate AO labels like H(1s), O(2px), etc.
                for lvec in &lshells {
                    let label = get_cartesian_label(lvec); // e.g. "s", "px", "dxy"
                    labels.push(format!("{}({}{})", atom.element, raw.nshell, label));
                }

                let prim = Primitive {
                    orbital: raw.orbital,
                    nshell: raw.nshell,
                    exponents: raw.exponents,
                    coefficients: raw.coefficients,
                    shellsize,
                    lshells,
                };

                basis_shells.push(prim);
            }

            atom.basis.shells = basis_shells;
            atom.basis.name = basis_file.to_string();

            atom.nao = atom
                .basis
                .shells
                .iter()
                .map(|shell| shell.shellsize as usize)
                .sum();
        }

        self.ao_labels = labels;
        Ok(self)
    }

    pub fn flatten_atom_orbital_info_for_hamiltonian(&mut self) {
        self.ao_data_flat.clear();

        for (iatom, atom) in self.atom.iter().enumerate() {
            let center = atom.coord;

            for shell in &atom.basis.shells {
                let exps = &shell.exponents;
                let coeffs = &shell.coefficients;
                let nshell = shell.nshell;
                let orbital = &shell.orbital;

                for l in &shell.lshells {
                    self.ao_data_flat.push(AODataFlat {
                        lquant: l.clone(),
                        exps: exps.clone(),
                        coeffs: coeffs.clone(),
                        center,
                        nshell,
                        orbital: format!("{:?}", orbital),
                        atomindex: iatom,
                    });
                }
            }
        }
    }
}
