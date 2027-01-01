//! Numerical Hessian by graph colouring: many columns per gradient call.
//!
//! # The observation
//!
//! A finite difference of the analytic gradient never yields a Hessian
//! *entry*; it yields a Hessian--vector product,
//!
//! ```text
//! H d  ~  [ g(x + h d) - g(x - h d) ] / 2h .
//! ```
//!
//! The dense method in [`super::fd_hessian`] chooses `d = e_j`, one column at a
//! time, which costs `6 N_atoms` gradient evaluations. But the Hessian of a
//! molecule is nearly block-sparse: the `3x3` block coupling two atoms decays
//! with their distance, and beyond a cutoff it is small. If two columns `j`
//! and `k` have no row in which both are nonzero, then `d = e_j + e_k` probes
//! both at once and `(Hd)_i` is unambiguously `H_ij` or `H_ik`, whichever is
//! the one that exists. Group the columns so that no two in a group share a
//! row -- a proper colouring of the column-intersection graph -- and one
//! gradient pair per colour recovers every retained entry **exactly**. This is
//! the Curtis--Powell--Reid construction (1974); the graph formulation is
//! Gebremedhin, Manne and Pothen (2005).
//!
//! # Atom level, not coordinate level
//!
//! The three coordinates of one atom always conflict with each other (they
//! share that atom's whole row block), so the colouring is done on atoms and
//! each atom colour becomes three coordinate colours, one per axis. Two atoms
//! conflict when they share a neighbour within the cutoff -- a *distance-2*
//! relation on the interaction graph, which includes being neighbours
//! directly. For a molecule with local connectivity the number of atom colours
//! saturates at a size-independent constant, so the cost of a Hessian becomes
//! `O(1)` gradient calls rather than `O(N_atoms)`.
//!
//! # What the cutoff costs, measured rather than assumed
//!
//! Long-range electrostatics and dispersion make a Hessian formally dense, so
//! the pattern is an approximation -- and it is worth being precise about how
//! the error enters, because it is not only in the entries that were dropped.
//! When colour `k` displaces atoms `b1, b2, ...` together, the row of atom `a`
//! owned by `b1` reads `H(a,b1) + sum over the other members of H(a,b')`: the
//! far-field coupling of every *other* same-colour atom **aliases onto the
//! retained entry**. Entries are exact only when the far field is genuinely
//! zero. This is intrinsic to probing several columns per gradient call under
//! any cutoff.
//!
//! The implementation does not have to guess how large that aliasing is. A
//! row that **no** atom of the current colour interacts with should read zero,
//! and whatever it actually reads is one such far-field sum. Those orphan
//! entries are accumulated and reported: their RMS and maximum are the scale
//! of the contamination in the retained entries too, since both are sums of
//! the same neglected couplings. If they are not small, the cutoff was too
//! short, and the number says by how much.
//!
//! # When it does not help
//!
//! A molecule that fits inside the cutoff conflicts everywhere: every atom is
//! its own colour and the cost is exactly the dense method's. That is the
//! correct answer, not a failure -- the method pays off as the molecule
//! outgrows the cutoff, which is also when the dense method becomes painful.

use anyhow::{bail, ensure, Result};
use ndarray::Array2;

/// How a finite-difference Hessian is assembled from analytic gradients.
///
/// Lives in the library so that every method with a gradient -- ab initio,
/// GFN1-xTB -- routes through one dispatcher and prints one summary,
/// rather than each driver reimplementing the choice.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HessianAssembly {
    /// One coordinate per gradient pair, `6 N_atoms` evaluations, no assumptions.
    Dense,
    /// One colour per gradient pair, exact within the cutoff, far field
    /// measured and reported.
    Coloured { cutoff_bohr: f64 },
}

impl Default for HessianAssembly {
    fn default() -> Self {
        Self::Dense
    }
}

/// Assembles a numerical Hessian by whichever scheme was chosen, printing the
/// coloured scheme's accounting when it was used.
pub fn assemble_numerical_hessian<F>(
    coords_bohr: &[f64],
    step_bohr: f64,
    verbosity: u8,
    assembly: HessianAssembly,
    gradient_fn: F,
) -> Result<Array2<f64>>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>>,
{
    match assembly {
        HessianAssembly::Dense => {
            super::fd_hessian::numerical_hessian_from_gradients(coords_bohr, step_bohr, verbosity, gradient_fn)
        }
        HessianAssembly::Coloured { cutoff_bohr } => {
            let result = coloured_numerical_hessian(
                coords_bohr,
                &ColouredHessianOptions {
                    cutoff_bohr,
                    step_bohr,
                    verbosity,
                },
                gradient_fn,
            )?;
            const BOHR_TO_ANGSTROM: f64 = 0.529_177_210_903;
            println!();
            println!("Coloured numerical Hessian summary");
            println!("Atom colours:                 {}", result.colours);
            println!(
                "Gradient evaluations:         {} (dense method: {})",
                result.gradient_evaluations, result.dense_evaluations
            );
            println!(
                "Atom pairs retained:          {}/{} within {:.2} Angstrom",
                result.retained_pairs,
                result.total_pairs,
                cutoff_bohr * BOHR_TO_ANGSTROM
            );
            if result.far_field_count > 0 {
                println!(
                    "Neglected far-field coupling: RMS {:.3e}, max {:.3e} Hartree/bohr^2 over {} \
                     measured entries",
                    result.far_field_rms, result.far_field_max, result.far_field_count
                );
            } else {
                println!("Neglected far-field coupling: none (every atom pair within the cutoff)");
            }
            Ok(result.hessian)
        }
    }
}

/// Controls the coloured finite-difference Hessian.
#[derive(Clone, Copy, Debug)]
pub struct ColouredHessianOptions {
    /// Atoms farther apart than this are assumed not to couple, in bohr.
    pub cutoff_bohr: f64,
    /// Central-difference displacement, in bohr.
    pub step_bohr: f64,
    /// Zero is silent; one reports each colour and the summary.
    pub verbosity: u8,
}

/// The Hessian and the accounting that says what it cost and what it missed.
#[derive(Clone, Debug)]
pub struct ColouredHessian {
    pub hessian: Array2<f64>,
    /// Atom colours; coordinate colours are three times this.
    pub colours: usize,
    /// Gradient evaluations actually made: `6 x colours`.
    pub gradient_evaluations: usize,
    /// What the dense method would have made: `6 x atoms`.
    pub dense_evaluations: usize,
    /// Atom pairs retained by the cutoff, out of all unordered pairs
    /// including each atom with itself.
    pub retained_pairs: usize,
    pub total_pairs: usize,
    /// Root-mean-square of the far-field entries the pattern assumed zero,
    /// in Hartree/bohr^2, measured from the rows no colour member touched.
    pub far_field_rms: f64,
    /// Largest such entry.
    pub far_field_max: f64,
    /// How many far-field entries were measured.
    pub far_field_count: usize,
}

/// Central-difference Hessian from one gradient pair per colour.
///
/// `gradient_fn` has the same contract as in [`super::fd_hessian`]: it receives
/// flattened `x0,y0,z0,x1,...` coordinates in bohr and returns the flattened
/// Cartesian gradient in Hartree/bohr.
pub fn coloured_numerical_hessian<F>(
    coords_bohr: &[f64],
    options: &ColouredHessianOptions,
    mut gradient_fn: F,
) -> Result<ColouredHessian>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>>,
{
    ensure!(
        options.step_bohr.is_finite() && options.step_bohr > 0.0,
        "coloured Hessian step must be finite and positive"
    );
    ensure!(
        options.cutoff_bohr.is_finite() && options.cutoff_bohr > 0.0,
        "coloured Hessian cutoff must be finite and positive"
    );
    let n = coords_bohr.len();
    ensure!(
        n > 0 && n % 3 == 0 && coords_bohr.iter().all(|x| x.is_finite()),
        "coloured Hessian requires nonempty finite Cartesian coordinates in groups of three"
    );
    // Preserve the reference AMG orders across all colours and both signs.
    let _grid = crate::correlation::dft::TrajectoryGridFreeze::if_unscoped();
    let atoms = n / 3;

    let interacts = interaction_pattern(coords_bohr, options.cutoff_bohr);
    let colour = colour_atoms(&interacts);
    let colours = colour.iter().copied().max().map_or(0, |c| c + 1);

    let retained_pairs = (0..atoms)
        .flat_map(|a| (a..atoms).map(move |b| (a, b)))
        .filter(|&(a, b)| interacts[a][b])
        .count();
    let total_pairs = atoms * (atoms + 1) / 2;

    if options.verbosity > 0 {
        println!(
            "Coloured numerical Hessian: {atoms} atoms, {colours} colours, cutoff {:.2} bohr, \
             {retained_pairs}/{total_pairs} atom pairs retained",
            options.cutoff_bohr
        );
    }

    let mut hessian = Array2::<f64>::zeros((n, n));
    let mut far_field_sum_sq = 0.0f64;
    let mut far_field_max = 0.0f64;
    let mut far_field_count = 0usize;
    let mut evaluations = 0usize;

    for k in 0..colours {
        let members: Vec<usize> = (0..atoms).filter(|&a| colour[a] == k).collect();
        for axis in 0..3 {
            if options.verbosity > 0 {
                println!(
                    "Coloured numerical Hessian: colour {}/{colours}, axis {}, {} atoms displaced together",
                    k + 1,
                    ['x', 'y', 'z'][axis],
                    members.len()
                );
            }

            // Every member of the colour moves along this axis at once.
            let mut plus = coords_bohr.to_vec();
            let mut minus = coords_bohr.to_vec();
            for &b in &members {
                plus[3 * b + axis] += options.step_bohr;
                minus[3 * b + axis] -= options.step_bohr;
            }
            let gradient_plus = checked_gradient(&mut gradient_fn, &plus, n)?;
            let gradient_minus = checked_gradient(&mut gradient_fn, &minus, n)?;
            evaluations += 2;

            // Scatter. Row (a, beta) belongs to exactly one member's column if
            // that member interacts with a -- the colouring guarantees at most
            // one -- and to the far field if none does.
            for a in 0..atoms {
                let owner: Vec<usize> = members
                    .iter()
                    .copied()
                    .filter(|&b| interacts[a][b])
                    .collect();
                if owner.len() > 1 {
                    bail!(
                        "coloured Hessian invariant violated: atoms {:?} share colour {k} but all \
                         interact with atom {a}",
                        owner
                    );
                }
                for beta in 0..3 {
                    let row = 3 * a + beta;
                    let value = (gradient_plus[row] - gradient_minus[row]) / (2.0 * options.step_bohr);
                    ensure!(
                        value.is_finite(),
                        "coloured Hessian overflow at row {row}, colour {k}, axis {axis}"
                    );
                    match owner.first() {
                        Some(&b) => hessian[(row, 3 * b + axis)] = value,
                        None => {
                            far_field_sum_sq += value * value;
                            far_field_max = far_field_max.max(value.abs());
                            far_field_count += 1;
                        }
                    }
                }
            }
        }
    }

    symmetrize(&mut hessian);
    let far_field_rms = if far_field_count > 0 {
        (far_field_sum_sq / far_field_count as f64).sqrt()
    } else {
        0.0
    };

    if options.verbosity > 0 {
        println!(
            "Coloured numerical Hessian: {evaluations} gradient evaluations against {} for the \
             dense method",
            6 * atoms
        );
        if far_field_count > 0 {
            println!(
                "Coloured numerical Hessian: neglected far-field coupling, measured on \
                 {far_field_count} entries: RMS {far_field_rms:.3e}, max {far_field_max:.3e} \
                 Hartree/bohr^2"
            );
        }
    }

    Ok(ColouredHessian {
        hessian,
        colours,
        gradient_evaluations: evaluations,
        dense_evaluations: 6 * atoms,
        retained_pairs,
        total_pairs,
        far_field_rms,
        far_field_max,
        far_field_count,
    })
}

/// Which atom pairs are assumed to couple: within the cutoff, or the same atom.
fn interaction_pattern(coords_bohr: &[f64], cutoff_bohr: f64) -> Vec<Vec<bool>> {
    let atoms = coords_bohr.len() / 3;
    let cutoff_sq = cutoff_bohr * cutoff_bohr;
    let mut pattern = vec![vec![false; atoms]; atoms];
    for a in 0..atoms {
        for b in a..atoms {
            let dx = coords_bohr[3 * a] - coords_bohr[3 * b];
            let dy = coords_bohr[3 * a + 1] - coords_bohr[3 * b + 1];
            let dz = coords_bohr[3 * a + 2] - coords_bohr[3 * b + 2];
            let close = dx * dx + dy * dy + dz * dz <= cutoff_sq;
            pattern[a][b] = close;
            pattern[b][a] = close;
        }
    }
    pattern
}

/// Greedy largest-first colouring of the distance-2 conflict graph.
///
/// Two atoms conflict when some atom interacts with both, which includes the
/// case of interacting directly. Largest-first ordering is the standard cheap
/// heuristic; an optimal colouring is NP-hard and gains a small constant at
/// most, which is not worth a gradient evaluation of anyone's time.
fn colour_atoms(interacts: &[Vec<bool>]) -> Vec<usize> {
    let atoms = interacts.len();
    let conflicts = |a: usize, b: usize| (0..atoms).any(|c| interacts[c][a] && interacts[c][b]);

    let mut degree: Vec<(usize, usize)> = (0..atoms)
        .map(|a| ((0..atoms).filter(|&b| b != a && conflicts(a, b)).count(), a))
        .collect();
    degree.sort_by(|left, right| right.0.cmp(&left.0).then(left.1.cmp(&right.1)));

    let mut colour = vec![usize::MAX; atoms];
    for &(_, a) in &degree {
        let mut taken = vec![false; atoms];
        for b in 0..atoms {
            if b != a && colour[b] != usize::MAX && conflicts(a, b) {
                taken[colour[b]] = true;
            }
        }
        colour[a] = (0..atoms).find(|&c| !taken[c]).expect("a free colour always exists");
    }
    colour
}

fn checked_gradient<F>(gradient_fn: &mut F, coords: &[f64], n: usize) -> Result<Vec<f64>>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>>,
{
    let gradient = gradient_fn(coords)?;
    ensure!(
        gradient.len() == n,
        "coloured Hessian gradient callback returned {} components, expected {n}",
        gradient.len()
    );
    ensure!(
        gradient.iter().all(|g| g.is_finite()),
        "coloured Hessian received a non-finite gradient"
    );
    Ok(gradient)
}

fn symmetrize(hessian: &mut Array2<f64>) {
    let n = hessian.nrows();
    for i in 0..n {
        for j in 0..i {
            let value = 0.5 * (hessian[(i, j)] + hessian[(j, i)]);
            hessian[(i, j)] = value;
            hessian[(j, i)] = value;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Atoms on a line at unit spacing, so a cutoff selects how many
    /// neighbours couple.
    fn chain(atoms: usize) -> Vec<f64> {
        (0..atoms)
            .flat_map(|a| [a as f64, 0.1 * (a % 2) as f64, 0.0])
            .collect()
    }

    /// A symmetric block matrix coupling atoms by a decaying weight, with an
    /// optional far-field tail beyond `range`.
    fn block_matrix(atoms: usize, range: usize, tail: f64) -> Array2<f64> {
        let n = 3 * atoms;
        let mut a = Array2::<f64>::zeros((n, n));
        for p in 0..atoms {
            for q in 0..atoms {
                let distance = p.abs_diff(q);
                let weight = if distance == 0 {
                    4.0
                } else if distance <= range {
                    1.0 / distance as f64
                } else {
                    tail
                };
                for i in 0..3 {
                    for j in 0..3 {
                        let coupling = if i == j { weight } else { 0.1 * weight };
                        a[(3 * p + i, 3 * q + j)] = coupling;
                    }
                }
            }
        }
        a
    }

    fn quadratic_gradient(a: &Array2<f64>) -> impl FnMut(&[f64]) -> Result<Vec<f64>> + '_ {
        move |x: &[f64]| Ok(a.dot(&ndarray::Array1::from(x.to_vec())).to_vec())
    }

    #[test]
    fn recovers_a_banded_hessian_exactly_with_far_fewer_evaluations() {
        // Twelve atoms on a line, nearest-neighbour coupling only. The distance-2
        // conflict graph of a path needs three colours, so the whole Hessian
        // costs 18 gradient evaluations against 72 for the dense method -- and
        // every retained entry is exact, not approximate.
        let atoms = 12;
        let coords = chain(atoms);
        let a = block_matrix(atoms, 1, 0.0);
        let result = coloured_numerical_hessian(
            &coords,
            &ColouredHessianOptions {
                cutoff_bohr: 1.5,
                step_bohr: 1.0e-4,
                verbosity: 0,
            },
            quadratic_gradient(&a),
        )
        .unwrap();

        assert_eq!(result.colours, 3, "a path graph needs three colours at distance two");
        assert_eq!(result.gradient_evaluations, 18);
        assert_eq!(result.dense_evaluations, 72);
        for i in 0..3 * atoms {
            for j in 0..3 * atoms {
                assert!(
                    (result.hessian[(i, j)] - a[(i, j)]).abs() < 1.0e-6,
                    "H[{i},{j}] = {} against {}",
                    result.hessian[(i, j)],
                    a[(i, j)]
                );
            }
        }
        assert!(
            result.far_field_max < 1.0e-6,
            "no far field was planted, but {:.3e} was measured",
            result.far_field_max
        );
    }

    #[test]
    fn the_neglected_far_field_is_measured_not_assumed() {
        // Plant a coupling beyond the cutoff. The retained block stays exact,
        // and the orphan rows report the planted value -- the diagnostic that
        // tells a user their cutoff was too short.
        let atoms = 10;
        let coords = chain(atoms);
        let tail = 3.0e-3;
        let a = block_matrix(atoms, 1, tail);
        let result = coloured_numerical_hessian(
            &coords,
            &ColouredHessianOptions {
                cutoff_bohr: 1.5,
                step_bohr: 1.0e-4,
                verbosity: 0,
            },
            quadratic_gradient(&a),
        )
        .unwrap();

        // The near field is NOT exact once a far field exists: each retained
        // entry carries the tail of every other same-colour atom. The error is
        // therefore bounded by the number of same-colour partners times the
        // tail, and is of the same order as what the orphan rows report.
        let members_per_colour = atoms.div_ceil(result.colours);
        let mut worst_near_field_error = 0.0f64;
        for p in 0..atoms {
            for q in p.saturating_sub(1)..(p + 2).min(atoms) {
                for i in 0..3 {
                    for j in 0..3 {
                        let (row, col) = (3 * p + i, 3 * q + j);
                        let error = (result.hessian[(row, col)] - a[(row, col)]).abs();
                        worst_near_field_error = worst_near_field_error.max(error);
                    }
                }
            }
        }
        assert!(
            worst_near_field_error > 1.0e-6,
            "a planted far field must contaminate the retained entries, but they came out exact"
        );
        assert!(
            worst_near_field_error <= members_per_colour as f64 * tail + 1.0e-6,
            "near-field contamination {:.3e} exceeds the {} x {tail:.1e} bound",
            worst_near_field_error,
            members_per_colour
        );
        // The orphan rows measure the same quantity, so the reported far-field
        // maximum bounds the contamination the user cannot otherwise see.
        assert!(result.far_field_count > 0);
        assert!(
            result.far_field_max >= tail - 1.0e-6,
            "planted a tail of {tail:.1e} but measured at most {:.3e}",
            result.far_field_max
        );
        assert!(
            worst_near_field_error <= result.far_field_max + 1.0e-6,
            "the reported far field {:.3e} does not bound the near-field error {:.3e}",
            result.far_field_max,
            worst_near_field_error
        );
    }

    #[test]
    fn a_molecule_inside_the_cutoff_costs_exactly_the_dense_method() {
        // Every atom conflicts with every other, so every atom is its own
        // colour and the count degenerates to 6 N -- which is the honest answer
        // for a small molecule, not a defect.
        let atoms = 5;
        let coords = chain(atoms);
        let a = block_matrix(atoms, atoms, 0.0);
        let result = coloured_numerical_hessian(
            &coords,
            &ColouredHessianOptions {
                cutoff_bohr: 100.0,
                step_bohr: 1.0e-4,
                verbosity: 0,
            },
            quadratic_gradient(&a),
        )
        .unwrap();
        assert_eq!(result.colours, atoms);
        assert_eq!(result.gradient_evaluations, result.dense_evaluations);
        assert_eq!(result.retained_pairs, result.total_pairs);
        assert_eq!(result.far_field_count, 0);
        for i in 0..3 * atoms {
            for j in 0..3 * atoms {
                assert!((result.hessian[(i, j)] - a[(i, j)]).abs() < 1.0e-6);
            }
        }
    }

    #[test]
    fn no_two_conflicting_atoms_share_a_colour() {
        // The invariant the whole method rests on, checked on a geometry with
        // irregular neighbourhoods rather than a tidy chain.
        let coords: Vec<f64> = (0..20)
            .flat_map(|a| {
                let t = a as f64;
                [t * 0.7, (t * 1.3).sin() * 1.5, (t * 0.9).cos() * 1.2]
            })
            .collect();
        let interacts = interaction_pattern(&coords, 2.0);
        let colour = colour_atoms(&interacts);
        let atoms = interacts.len();
        for a in 0..atoms {
            for b in (a + 1)..atoms {
                let share_neighbour = (0..atoms).any(|c| interacts[c][a] && interacts[c][b]);
                if share_neighbour {
                    assert_ne!(colour[a], colour[b], "atoms {a} and {b} conflict but share a colour");
                }
            }
        }
    }

    #[test]
    fn rejects_bad_inputs() {
        let good = ColouredHessianOptions {
            cutoff_bohr: 2.0,
            step_bohr: 1.0e-3,
            verbosity: 0,
        };
        let ok = |_: &[f64]| Ok(vec![0.0; 3]);
        assert!(coloured_numerical_hessian(&[0.0, 0.0], &good, ok).is_err(), "not a multiple of three");
        assert!(coloured_numerical_hessian(&[f64::NAN, 0.0, 0.0], &good, ok).is_err());
        let bad_step = ColouredHessianOptions { step_bohr: 0.0, ..good };
        assert!(coloured_numerical_hessian(&[0.0, 0.0, 0.0], &bad_step, ok).is_err());
        let bad_cutoff = ColouredHessianOptions { cutoff_bohr: -1.0, ..good };
        assert!(coloured_numerical_hessian(&[0.0, 0.0, 0.0], &bad_cutoff, ok).is_err());
        assert!(coloured_numerical_hessian(&[0.0; 3], &good, |_| Ok(vec![0.0])).is_err());
        assert!(coloured_numerical_hessian(&[0.0; 3], &good, |_| Ok(vec![f64::NAN; 3])).is_err());
    }
}
