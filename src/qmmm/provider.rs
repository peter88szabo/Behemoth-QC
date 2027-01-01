//! The combined QM/MM energy and gradient.
//!
//! ```text
//! E = E_QM_embedded(Q; q_S at R_S) + E_solvent(S) + E_LJ(Q, S)
//! ```
//!
//! Electrostatics between the solute and the solvent live entirely inside the
//! embedded QM energy, whose method gradient supplies both the QM-atom and the
//! charge-site derivatives; they are counted once. The solvent model supplies
//! its own internal terms; the cross Lennard-Jones term supplies
//! solute--solvent repulsion and dispersion, between solute atoms and every
//! Lennard-Jones site the solvent has -- oxygen only for SPC/Fw water, every
//! heavy site and hydrogen with a well depth for OPLS-AA. Nothing is inferred:
//! the same provider serves relaxation and dynamics so there is one energy
//! definition.

use anyhow::{bail, ensure, Context, Result};

use crate::correlation::dft::RksOptions;
#[cfg(feature = "libxc")]
use crate::embedding::{LengthUnit, PointCharge, PointChargeEnvironment};
use crate::forcefield::periodic::{
    ewald_energy_and_gradient, EwaldParameters, Periodicity, PeriodicCell,
};
use crate::forcefield::solute_nonbonded::dreiding_site;
use crate::forcefield::{LennardJonesPair, MixingRule};
use crate::hamiltonian::xtb_hamiltonian::{
    gfn1_energy_gradient_closed_shell, ExternalPointCharge, PointChargeEmbedding,
    PointChargeHardness, XtbParams,
};
use crate::molecule::Molecule;

use super::boundary::DropletWall;
use super::partition::QmmmPartition;

const BOHR_TO_ANGSTROM: f64 = 0.529_177_210_903;

/// Which electronic-structure method evaluates the embedded solute.
pub enum QmBackend {
    /// GFN1-xTB with its damped point-charge embedding. Fast enough to drive
    /// sampling; closed-shell only.
    Gfn1 { params: XtbParams },
    /// Restricted Kohn--Sham with Coulomb embedding, through LibXC. The
    /// spectrum-quality reference; used for validation and short runs.
    Dft { options: RksOptions, functional: String },
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct QmmmEnergy {
    /// Complete embedded QM energy, including its interaction with the charges.
    pub qm_embedded: f64,
    /// Solvent-internal energy from its own force field.
    pub solvent: f64,
    /// Solute--solvent Lennard-Jones.
    pub cross_lj: f64,
    /// Droplet wall, zero without one.
    pub boundary: f64,
    /// Periodic Coulomb of the solvent charges, zero without a cell. Under
    /// periodicity this replaces the solvent model's own intermolecular
    /// Coulomb, which the kernels then omit.
    pub ewald: f64,
    /// Long-range Lennard-Jones correction for the truncated periodic sum,
    /// zero without a cell. Depends only on the volume, so it carries no
    /// force but does enter a barostat's volume moves.
    pub dispersion_tail: f64,
}

impl QmmmEnergy {
    pub fn total(&self) -> f64 {
        self.qm_embedded + self.solvent + self.cross_lj + self.boundary + self.ewald + self.dispersion_tail
    }
}

pub struct QmmmEvaluation {
    pub energy: QmmmEnergy,
    /// Full-geometry gradient, Hartree/bohr, flat `3N`.
    pub gradient: Vec<f64>,
}

pub struct QmmmSystem {
    partition: QmmmPartition,
    qm_molecule: Molecule,
    backend: QmBackend,
    /// Per QM atom, its pair parameters against each solvent Lennard-Jones
    /// site, in `solvent.lj_sites()` order. Built once: the topology is fixed,
    /// so the mixing rule never has to run again.
    cross_pairs: Vec<Vec<LennardJonesPair>>,
    wall: Option<DropletWall>,
    cell: Option<PeriodicCell>,
    /// Target Ewald accuracy as `10^-precision` Hartree.
    ewald_precision: f64,
    /// `(volume, tail energy)` from the last evaluation, valid while the
    /// cell is unchanged.
    dispersion_tail_cache: Option<(f64, f64)>,
}

impl QmmmSystem {
    /// `x` is the full geometry in bohr; the QM molecule is built from its QM
    /// subset with the given charge and multiplicity. For the DFT backend
    /// `basis` names the orbital basis; GFN1 ignores it.
    pub fn new(
        partition: QmmmPartition,
        x: &[f64],
        charge: isize,
        multiplicity: usize,
        basis: Option<&str>,
        backend: QmBackend,
    ) -> Result<Self> {
        ensure!(x.len() == 3 * partition.natoms(), "geometry length does not match the partition");
        // A classical run has no QM region at all. The molecule is still
        // built -- one atom of hydrogen, never evaluated -- because the field
        // is not optional and an Option here would put a match on every
        // access for a case that is checked once. `evaluate_qm` returns before
        // it is ever looked at.
        let classical_only = partition.qm_atoms().is_empty();
        if classical_only {
            ensure!(
                charge == 0,
                "a classical run has no QM region to carry a charge, but charge {charge} was given"
            );
            ensure!(
                multiplicity == 1,
                "a classical run has no QM region to carry a multiplicity, but {multiplicity} was given"
            );
        }
        use std::fmt::Write as _;
        let mut xyz = crate::utils::xyzparser::xyz_header(partition.qm_atoms().len().max(1), "QM region");
        if classical_only {
            writeln!(xyz, "H 0.0 0.0 0.0").unwrap();
        }
        for &i in partition.qm_atoms() {
            writeln!(
                xyz,
                "{} {:.12} {:.12} {:.12}",
                partition.elements()[i],
                x[3 * i] * BOHR_TO_ANGSTROM,
                x[3 * i + 1] * BOHR_TO_ANGSTROM,
                x[3 * i + 2] * BOHR_TO_ANGSTROM
            )
            .unwrap();
        }
        let mut qm_molecule = Molecule::new(&xyz).charge(charge).multi(multiplicity);
        if let (QmBackend::Dft { .. }, Some(basis)) = (&backend, basis) {
            qm_molecule = qm_molecule.basis(basis);
        } else if matches!(backend, QmBackend::Dft { .. }) {
            bail!("the DFT backend needs an orbital basis");
        }
        // DREIDING supplies the solute sites; the solvent supplies its own.
        // Both are combined with DREIDING's geometric rule, which is also
        // OPLS-AA's own rule, so no third convention enters here.
        let solvent_sites = partition.solvent().lj_sites();
        let cross_pairs = partition
            .qm_atoms()
            .iter()
            .map(|&i| {
                let solute = dreiding_site(&partition.elements()[i])?;
                Ok(solvent_sites
                    .iter()
                    .map(|s| {
                        let (sigma, epsilon) = MixingRule::Geometric.combine(solute, (s.sigma, s.epsilon));
                        LennardJonesPair { sigma, epsilon }
                    })
                    .collect())
            })
            .collect::<Result<Vec<Vec<_>>>>()?;
        let mut system = Self {
            partition,
            qm_molecule,
            backend,
            cross_pairs,
            wall: None,
            cell: None,
            ewald_precision: 6.0,
            dispersion_tail_cache: None,
        };
        system.set_qm_coordinates(x);
        Ok(system)
    }

    /// Confines the solvent; see [`DropletWall`]. With a wall the system is
    /// under an external force, so dynamics must not remove centre-of-mass
    /// motion as if momentum were conserved.
    pub fn with_droplet_wall(mut self, wall: DropletWall) -> Self {
        debug_assert!(self.cell.is_none(), "a periodic cell needs no wall");
        self.wall = Some(wall);
        self
    }

    pub fn droplet_wall(&self) -> Option<DropletWall> {
        self.wall
    }

    /// Places the system in a periodic cell. A cell and a droplet wall are
    /// alternatives, never both: a periodic system has no surface for a wall
    /// to confine, and imposing one would make the box a droplet again.
    pub fn with_periodic_cell(mut self, cell: PeriodicCell) -> Result<Self> {
        ensure!(
            self.wall.is_none(),
            "a periodic cell and a droplet wall cannot both be used: the cell has no surface to confine"
        );
        self.cell = Some(cell);
        Ok(self)
    }

    pub fn periodic_cell(&self) -> Option<PeriodicCell> {
        self.cell
    }

    /// Replaces the cell in place. A barostat proposes a volume, evaluates the
    /// energy in it, and puts the old one back when the move is rejected, so
    /// this has to be cheap and must not rebuild the system.
    pub fn set_periodic_cell(&mut self, cell: PeriodicCell) -> Result<()> {
        ensure!(
            self.wall.is_none(),
            "a periodic cell and a droplet wall cannot both be used"
        );
        self.cell = Some(cell);
        Ok(())
    }

    /// Sets the Ewald accuracy target, as `10^-precision` Hartree.
    pub fn with_ewald_precision(mut self, precision: f64) -> Result<Self> {
        ensure!(precision > 0.0, "the Ewald precision exponent must be positive, got {precision}");
        self.ewald_precision = precision;
        Ok(self)
    }

    pub fn partition(&self) -> &QmmmPartition {
        &self.partition
    }

    pub fn qm_molecule_mut(&mut self) -> &mut Molecule {
        &mut self.qm_molecule
    }

    fn set_qm_coordinates(&mut self, x: &[f64]) {
        for (local, &global) in self.partition.qm_atoms().iter().enumerate() {
            let c = [x[3 * global], x[3 * global + 1], x[3 * global + 2]];
            self.qm_molecule.xyz[local] = c;
            self.qm_molecule.atom[local].coord = c;
        }
    }

    /// The solvent point charges as the QM region sees them.
    ///
    /// Without a cell these are simply the charges where they are. With one,
    /// each solvent molecule is taken at its nearest periodic image of the QM
    /// centroid -- imaged *as a whole*, from its first site, so the molecule
    /// arrives intact rather than with its atoms scattered across the box.
    ///
    /// This is the approximation in the periodic QM/MM coupling and is worth
    /// being explicit about: the QM density interacts with one image of each
    /// solvent molecule, not with the full periodic lattice, and its own
    /// periodic images are absent. Treating those rigorously needs the QM
    /// density inside the Ewald sum, which is a substantially larger piece of
    /// work. For a box comfortably larger than the solute the neglected terms
    /// are small, but they are neglected, not cancelled.
    fn embedding_charges(&self, x: &[f64]) -> Vec<(f64, [f64; 3])> {
        self.partition
            .embedding_sites(x, self.cell.map(|c| c.length()))
    }

    /// Embedded QM energy, QM-atom gradient (local order) and site gradient
    /// (in `partition.charge_sites()` order).
    fn evaluate_qm(&mut self, x: &[f64]) -> Result<(f64, Vec<[f64; 3]>, Vec<[f64; 3]>)> {
        // An empty QM region is a supported state, not an accident: it is how
        // a purely classical run of the same solvent, box, wall and barostat
        // is expressed. There is no wavefunction to converge and no charge to
        // embed, so the QM term is zero and every gradient it would have
        // contributed is absent rather than zero-length-by-luck. Returning
        // here also keeps a zero-atom molecule from ever reaching a backend.
        if self.partition.qm_atoms().is_empty() {
            return Ok((0.0, Vec::new(), Vec::new()));
        }
        self.set_qm_coordinates(x);
        let charges: Vec<(f64, [f64; 3])> = self.embedding_charges(x);

        match &self.backend {
            QmBackend::Gfn1 { params } => {
                self.qm_molecule.method.point_charge_embedding = Some(PointChargeEmbedding::xtb_damped(
                    charges
                        .iter()
                        .map(|&(charge, position_bohr)| ExternalPointCharge {
                            charge,
                            position_bohr,
                            // xtb's own convention for an external charge with
                            // no stated hardness; an element-derived hardness
                            // would be a different model needing its own validation.
                            hardness: PointChargeHardness::DefaultPointCharge,
                        })
                        .collect(),
                ));
                let (energy, flat) = gfn1_energy_gradient_closed_shell(&self.qm_molecule, params, 0)
                    .context("embedded GFN1 gradient failed")?;
                let qm: Vec<[f64; 3]> = flat.chunks(3).map(|c| [c[0], c[1], c[2]]).collect();
                let mm = energy
                    .point_charge_gradient
                    .clone()
                    .context("GFN1 returned no point-charge gradient although charges were set")?;
                Ok((energy.total_free_energy_or_internal(), qm, mm))
            }
            #[cfg(not(feature = "libxc"))]
            QmBackend::Dft { .. } => bail!("embedded DFT gradients require the libxc feature"),
            #[cfg(feature = "libxc")]
            QmBackend::Dft { options, functional } => {
                let env = PointChargeEnvironment::new(
                    charges
                        .iter()
                        .map(|&(q, p)| PointCharge::new(q, p, LengthUnit::Bohr))
                        .collect::<Result<Vec<_>>>()?,
                );
                self.qm_molecule.method.coulomb_embedding = Some(env);
                let result = self
                    .qm_molecule
                    .density_functional_closed_shell_libxc_gradient(options, functional)
                    .context("embedded DFT gradient failed")?;
                let mm = result
                    .embedding
                    .as_ref()
                    .map(|e| e.point_charge_gradient.clone())
                    .context("DFT returned no point-charge gradient although charges were set")?;
                Ok((result.rks.total_energy, result.gradient, mm))
            }
        }
    }

    /// Total energy and full-geometry gradient at `x` (bohr).
    pub fn evaluate(&mut self, x: &[f64]) -> Result<QmmmEvaluation> {
        // Profiling is a no-op unless BEHEMOTH_PROFILE_MM is set.
        let start = crate::profile::enabled().then(std::time::Instant::now);
        let out = self.evaluate_inner(x);
        if let Some(t) = start {
            crate::profile::timed(crate::profile::Kernel::Evaluate, || ());
            // `timed` above counted a call; charge the real duration by hand.
            crate::profile::charge(crate::profile::Kernel::Evaluate, t.elapsed());
        }
        out
    }

    fn evaluate_inner(&mut self, x: &[f64]) -> Result<QmmmEvaluation> {
        use crate::profile::{timed, Kernel};
        let n = self.partition.natoms();
        ensure!(x.len() == 3 * n, "geometry length does not match the partition");
        let mut gradient = vec![0.0; 3 * n];

        let (qm_energy, qm_gradient, site_gradient) = timed(Kernel::Qm, || self.evaluate_qm(x))?;
        for (local, &global) in self.partition.qm_atoms().iter().enumerate() {
            for k in 0..3 {
                gradient[3 * global + k] += qm_gradient[local][k];
            }
        }
        for (&site, g) in self.partition.charge_sites().iter().zip(&site_gradient) {
            for k in 0..3 {
                gradient[3 * site + k] += g[k];
            }
        }

        let periodicity = self.cell.as_ref().map(Periodicity::new);
        let solvent = timed(Kernel::Solvent, || {
            self.partition.solvent().energy_and_gradient_in(x, periodicity, &mut gradient)
        })?;

        // Solute-solvent Lennard-Jones, one stripe of solvent sites per
        // thread. The solute is small and the solvent is not, so the work is
        // cut across the solvent side.
        let solvent_sites = self.partition.solvent().lj_sites();
        let cutoff2 = periodicity.map(|p| p.lennard_jones_cutoff * p.lennard_jones_cutoff);
        let qm_atoms = self.partition.qm_atoms();
        let cross_pairs = &self.cross_pairs;
        let (cross_lj, cross_gradient) = timed(Kernel::CrossLj, || {
            if qm_atoms.is_empty() {
                // A classical run: nothing to cross with, and forking the
                // pool to find that out cost a millisecond a step.
                return Ok((0.0, Vec::new()));
            }
            crate::forcefield::striped_reduce::<f64, _>(solvent_sites.len(), gradient.len(), |site_index, e, g| {
                let site = solvent_sites[site_index];
                let s = site.atom;
                for (local, &q) in qm_atoms.iter().enumerate() {
                    let d = crate::forcefield::periodic::separation(periodicity, x, q, s);
                    if cutoff2.is_some_and(|c| d[0] * d[0] + d[1] * d[1] + d[2] * d[2] > c) {
                        continue;
                    }
                    let mut gq = [0.0; 3];
                    let mut gs = [0.0; 3];
                    *e += cross_pairs[local][site_index].energy_and_gradient(d, &mut gq, &mut gs)?;
                    for k in 0..3 {
                        g[3 * q + k] += gq[k];
                        g[3 * s + k] += gs[k];
                    }
                }
                Ok(())
            })
        })?;
        if !cross_gradient.is_empty() {
            crate::forcefield::parallel::add_gradient(&mut gradient, &cross_gradient);
        }

        // The Lennard-Jones tail beyond the cutoff, solvent-solvent and
        // solute-solvent alike, each pair mixed by the rule its direct sum
        // used. A configuration-independent number, but one the barostat
        // sees on every volume move.
        let tail_cache_update: std::cell::Cell<Option<(f64, f64)>> = std::cell::Cell::new(None);
        let dispersion_tail = timed(Kernel::DispersionTail, || -> Result<f64> {
            let (Some(cell), Some(p)) = (&self.cell, periodicity) else {
                return Ok(0.0);
            };
            // Depends on the volume and the site list alone, so it is
            // recomputed only when the cell changes -- a barostat move --
            // and reused across every step in between.
            if let Some((volume, tail)) = self.dispersion_tail_cache {
                if volume == cell.volume() {
                    return Ok(tail);
                }
            }
            let solvent = self.partition.solvent();
            let mut sites: Vec<(f64, f64)> = Vec::with_capacity(qm_atoms.len() + solvent_sites.len());
            for &q in qm_atoms {
                sites.push(dreiding_site(&self.partition.elements()[q])?);
            }
            let n_solute = sites.len();
            sites.extend(solvent_sites.iter().map(|s| (s.sigma, s.epsilon)));
            let solvent_rule = solvent.mixing_rule();
            let tail = crate::forcefield::dispersion_tail_energy(
                &sites,
                |i, j| {
                    let rule = if i >= n_solute && j >= n_solute { solvent_rule } else { MixingRule::Geometric };
                    rule.combine(sites[i], sites[j])
                },
                p.lennard_jones_cutoff,
                cell.volume(),
            );
            tail_cache_update.set(Some((cell.volume(), tail)));
            Ok(tail)
        })?;
        if let Some(entry) = tail_cache_update.get() {
            self.dispersion_tail_cache = Some(entry);
        }

        // Solvent-solvent electrostatics under periodicity, over every image.
        let ewald = timed(Kernel::Ewald, || match &self.cell {
            Some(cell) => {
                let charges = self.partition.solvent().ewald_charges();
                let excluded = self.partition.solvent().intramolecular_pairs();
                // Parameters are chosen from the cell and the charge count, so
                // the splitting is never something a caller has to tune.
                let parameters = EwaldParameters::for_system(cell, charges.len(), self.ewald_precision);
                ewald_energy_and_gradient(x, &charges, &excluded, cell, parameters, &mut gradient)
            }
            None => Ok(0.0),
        })?;

        let boundary = timed(Kernel::Wall, || match self.wall {
            Some(wall) => wall.energy_and_gradient(x, &self.partition, &mut gradient),
            None => Ok(0.0),
        })?;

        Ok(QmmmEvaluation {
            energy: QmmmEnergy { qm_embedded: qm_energy, solvent, cross_lj, boundary, ewald, dispersion_tail },
            gradient,
        })
    }
}

