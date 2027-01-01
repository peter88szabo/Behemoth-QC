use crate::molecule::Molecule;
use crate::molecule_integrals::PackedAoEri;

use super::options::{RhfBasisRepresentation, RhfEriAlgorithm, RhfOptions};

/// Check the retained packed AO pairs and SCF matrices before constructing
/// four-centre integrals after a fitted SCF. The result is free MiB for
/// an AO-to-MO transform or the CCSD solver. Use the same conservative
/// 32-matrix allowance as the conventional double-hybrid PT2 path.
pub(crate) fn correlation_scratch_mb(nao: usize, max_memory_mb: usize) -> anyhow::Result<usize> {
    use crate::numeric::memory::{packed_eri_bytes, MemoryBudget};
    let budget = MemoryBudget::from_megabytes(max_memory_mb)?;
    let matrices = nao.checked_mul(nao).and_then(|n| n.checked_mul(32 * 8));
    let retained = packed_eri_bytes(nao)
        .and_then(|p| matrices.and_then(|m| p.checked_add(m)))
        .ok_or_else(|| anyhow::anyhow!("conventional correlation memory estimate overflow"))?;
    let available = budget.remaining_after(retained) / (1024 * 1024);
    anyhow::ensure!(
        available > 0,
        "conventional correlation at {nao} AOs needs at least {} MiB for retained AO integrals, reference and scratch (budget {max_memory_mb} MiB)",
        retained.div_ceil(1024 * 1024) + 1
    );
    Ok(available)
}

/// Supply ordinary (mu nu|rho sigma) in Eh for an explicitly conventional
/// correlation step when the SCF used RI-JK. Only the two-body integrals
/// are rebuilt. Keep the fitted SCF energy, orbitals and eigenvalues.
/// The returned scratch limit already excludes the retained AO allocation.
pub fn conventional_eris_after_rijk(
    molecule: &mut Molecule,
    options: &RhfOptions,
    nao: usize,
) -> anyhow::Result<(PackedAoEri, usize)> {
    let scratch = correlation_scratch_mb(nao, options.max_memory_mb)?;
    let started = std::time::Instant::now();
    let ao = build_packed_eris_for_reference(molecule, options);
    anyhow::ensure!(ao.number_of_aos() == nao, "RI-JK and conventional correlation AO dimensions differ");
    if options.verbosity > 0 {
        println!("  Conventional AO ERIs after RI-JK: {:.6} s", started.elapsed().as_secs_f64());
    }
    Ok((ao, scratch))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reserve the same symmetric AO tensor in each mixed energy path.
    #[test]
    fn rijk_reference_checks_storage_before_allocation() {
        assert!(correlation_scratch_mb(223, 1024).is_err());
        assert!(correlation_scratch_mb(usize::MAX, 4096).is_err());
        assert_eq!(correlation_scratch_mb(24, 128).unwrap(), 127);
    }
}

/// Builds packed AO ERIs matching `options`' basis representation and ERI
/// algorithm -- the same construction every RHF/UHF/ROHF/RKS/UKS driver in
/// this crate already uses internally (see e.g.
/// `crate::correlation::dft::rks::scf::build_packed_eris`), exposed here as
/// a public entry point for callers (in particular the `--method ump2` CLI
/// path) that need to rebuild ERIs matching a result which -- unlike
/// [`crate::hamiltonian::hartree_fock::RhfResult`] -- does not retain them
/// itself (`UhfResult` has no packed-ERI field).
///
/// Exists specifically so external callers never have a reason to fall back
/// to `Molecule::build_packed_eri()`'s Cartesian-only, McMurchie-Davidson
/// default: that path is markedly slower on realistic basis sets (confirmed
/// on isoprene-OH/def2-SVP: 24s+ of integral setup alone, versus the
/// spherical Hybrid-OS path every other method here uses) and should never
/// be the one silently reached for just because the properly-configured
/// path was `pub(crate)`-only.
pub fn build_packed_eris_for_reference(
    molecule: &mut Molecule,
    options: &RhfOptions,
) -> PackedAoEri {
    let spherical = matches!(
        options.basis_representation,
        RhfBasisRepresentation::Spherical
    );
    match options.eri_algorithm {
        // No spherical McMurchie-Davidson packed builder exists, so a spherical
        // basis has to reach the Hybrid-OS spherical one -- exactly the
        // fallback `hamiltonian::hartree_fock::scf` takes for this same
        // combination. Without this arm the default algorithm silently returns
        // Cartesian integrals whatever `basis_representation` says, which is a
        // shape mismatch rather than a small numerical difference: cc-pVDZ
        // water is 25 Cartesian atomic orbitals against 24 spherical.
        RhfEriAlgorithm::McMurchieDavidson if spherical => molecule
            .prepare_hybrid_obara_saika_integrals(
                options.eri_screening_tolerance,
                options.eri_shell_screening,
            )
            .build_packed_eri_spherical(),
        RhfEriAlgorithm::McMurchieDavidson => molecule.build_packed_eri(),
        RhfEriAlgorithm::ObaraSaika => {
            let mut prepared = molecule.prepare_obara_saika_integrals(
                options.eri_screening_tolerance,
                options.eri_shell_screening,
            );
            if spherical {
                prepared.build_packed_eri_spherical()
            } else {
                prepared.build_packed_eri()
            }
        }
        RhfEriAlgorithm::HybridObaraSaika => {
            let mut prepared = molecule.prepare_hybrid_obara_saika_integrals(
                options.eri_screening_tolerance,
                options.eri_shell_screening,
            );
            if spherical {
                prepared.build_packed_eri_spherical()
            } else {
                prepared.build_packed_eri()
            }
        }
    }
}

/// [`build_packed_eris_for_reference`] for a caller that has a result rather
/// than the options that produced it.
///
/// `UhfResult`, `RohfResult` and the unrestricted Kohn-Sham results all retain
/// `basis_representation` but not the full [`RhfOptions`], and the
/// representation is the only field that changes the *dimension* of the
/// integrals: Cartesian cc-pVDZ water has 25 atomic orbitals where spherical
/// has 24. Getting it wrong is not a small numerical difference but an
/// immediate shape mismatch against the reference's coefficients, so this
/// takes the one field that must match and leaves the rest at the defaults
/// every driver in this crate already uses.
pub fn build_packed_eris_for_representation(
    molecule: &mut Molecule,
    basis_representation: RhfBasisRepresentation,
) -> PackedAoEri {
    build_packed_eris_for_reference(
        molecule,
        &RhfOptions {
            basis_representation,
            ..RhfOptions::default()
        },
    )
}
