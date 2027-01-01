//! Configuration state functions (CSFs) for the active-space CI.
//!
//! # What a CSF is here
//!
//! A determinant `|a, b>` (alpha string `a`, beta string `b`) belongs to the
//! spatial configuration `(d, o)`: `d = a & b` doubly occupied orbitals and
//! `o = a ^ b` singly occupied ("open") ones. `S^2` never changes the spatial
//! configuration, so the eigenfunctions of `S^2` can be built configuration by
//! configuration. A CSF is one such eigenfunction: a fixed linear combination
//! of the determinants of one configuration with total spin `S` and the
//! sector's projection `M = (n_alpha - n_beta) / 2`. The CSFs of all
//! configurations span exactly the spin-`S`, `M` subspace of the CAS
//! determinant space, and the Hamiltonian is block diagonal in `S`, so the CI
//! problem restricted to them has only spin-`S` roots: no penalty, no shift,
//! no wrong-spin root to discard.
//!
//! This is the structure of OpenMolcas's RASSCF CI (LUCIA heritage): the
//! sigma vector is formed in determinants and the CI vector is transformed
//! CSF -> determinant before and determinant -> CSF after (`CSDTVC`), with
//! the CSF coefficients of one open-shell pattern computed once and shared by
//! every configuration with that many open shells (`CSFDET`). See
//! `OpenMolcas/src/lucia_util/csdtvc.f` and `csfdet.f`.
//!
//! # The spin couplings (genealogical, Yamanouchi-Kotani)
//!
//! Write the open-shell part of a determinant in **orbital order**: open
//! orbitals `o_1 < o_2 < ... < o_k`, each with spin `sigma_i`. In that order
//! the spin operators act exactly as on `k` distinguishable spin-1/2 sites
//! (`S+ = sum_p a+_{p alpha} a_{p beta}` replaces one creator in place and is
//! even, so it commutes past every other orbital's creators). The CSFs are
//! then the textbook genealogical functions: a branching path
//! `S_1 = 1/2, S_i = S_{i-1} +- 1/2 >= 0, S_k = S`, with coefficient
//!
//! ```text
//! C(path, sigma) = prod_i < S_{i-1} M_{i-1}; 1/2 m_i | S_i M_i >
//!
//! S_i = S' + 1/2:  m = +1/2:  sqrt((S' + M_i + 1/2) / (2S' + 1))
//!                  m = -1/2:  sqrt((S' - M_i + 1/2) / (2S' + 1))
//! S_i = S' - 1/2:  m = +1/2: -sqrt((S' - M_i + 1/2) / (2S' + 1))
//!                  m = -1/2:  sqrt((S' + M_i + 1/2) / (2S' + 1))
//! ```
//!
//! (`S' = S_{i-1}`, `M_i` the running projection after site `i`; Pauncz,
//! *Spin Eigenfunctions*, ch. 3). There are
//! `f(k, S) = C(k, k/2 - S) - C(k, k/2 - S - 1)` of them.
//!
//! # The phase to Behemoth's determinants
//!
//! Behemoth's determinant is `prod_{p in a, ascending} a+_{p alpha}
//! prod_{q in b, ascending} a+_{q beta} |0>` (all alpha creators first). The
//! orbital-ordered form puts each beta creator `q` directly after the alpha
//! creator of the same orbital, passing every alpha creator `p > q`, so
//!
//! ```text
//! |a, b> = (-1)^{#{(p in a, q in b) : p > q}} |orbital-ordered>
//! ```
//!
//! (the doubly occupied pairs are even and can sit anywhere). The transform
//! is therefore `T[det, csf] = sign(det) * C(path, pattern(det))`, with
//! orthonormal columns; the tests check that every column is an `S^2`
//! eigenvector with the [`super::spin_penalty::SpinSquared`] operator the
//! determinant CI itself uses.
//!
//! # Cost
//!
//! `T c` and `T^T x` cost `sum_config n_det(config) f(k_config, S)`, a small
//! multiple of the determinant count, against the `n_act^4 n_det` of one
//! sigma build. The basis depends only on `(n_act, n_alpha, n_beta, S)`, so it
//! is built once per process and cached ([`CsfBasis::cached`]): a CASSCF run
//! solves the CI tens of times in the same space.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{ensure, Result};
use ndarray::{Array1, Array2};
use rayon::prelude::*;

use crate::correlation::xtb_correlation_methods::casci::determinant::generate_bitstrings;

/// Marks a determinant whose configuration has no CSF of the target spin
/// (fewer than `2S` open shells).
const NO_CONFIGURATION: u32 = u32::MAX;

/// The genealogical CSFs of `k` open shells with total spin `S`, projection
/// `M`.
#[derive(Debug, Clone)]
struct OpenShellCouplings {
    /// `coefficients[(row, csf)]`; `row` indexes the spin patterns (bit `i`
    /// set = open orbital `i` carries an alpha electron), `csf` the paths.
    /// Row-major, so `T c` reads one contiguous row per determinant.
    coefficients: Array2<f64>,
    /// Pattern bits -> row.
    row_of: HashMap<u64, u32>,
}

impl OpenShellCouplings {
    /// `k` open shells, `2S = twice_spin`, `2M = twice_projection`.
    fn build(k: usize, twice_spin: usize, twice_projection: i64) -> Result<Option<Self>> {
        if twice_spin > k || (k - twice_spin) % 2 != 0 {
            return Ok(None);
        }
        // alpha electrons among the open shells: (k + 2M) / 2
        let open_alpha = (k as i64 + twice_projection) / 2;
        if open_alpha < 0 || open_alpha as usize > k {
            return Ok(None);
        }
        let patterns = generate_bitstrings(k, open_alpha as usize)?;
        let paths = branching_paths(k, twice_spin);
        if paths.is_empty() {
            return Ok(None);
        }
        let mut coefficients = Array2::<f64>::zeros((patterns.len(), paths.len()));
        for (row, &pattern) in patterns.iter().enumerate() {
            for (column, path) in paths.iter().enumerate() {
                coefficients[(row, column)] = genealogical_coefficient(path, pattern);
            }
        }
        let row_of = patterns.iter().enumerate().map(|(row, &p)| (p, row as u32)).collect();
        Ok(Some(Self { coefficients, row_of }))
    }

    fn n_csf(&self) -> usize {
        self.coefficients.ncols()
    }
}

/// Every branching path of `k` sites ending at `2S = twice_spin`, as the
/// running `2 S_i` after each site.
fn branching_paths(k: usize, twice_spin: usize) -> Vec<Vec<usize>> {
    fn extend(path: &mut Vec<usize>, k: usize, target: usize, out: &mut Vec<Vec<usize>>) {
        let current = path.last().copied().unwrap_or(0);
        let remaining = k - path.len();
        if remaining == 0 {
            if current == target {
                out.push(path.clone());
            }
            return;
        }
        // the end point must stay reachable in the remaining steps
        for next in [current + 1, current.wrapping_sub(1)] {
            if next == usize::MAX || next.abs_diff(target) > remaining - 1 {
                continue;
            }
            path.push(next);
            extend(path, k, target, out);
            path.pop();
        }
    }
    let mut out = Vec::new();
    extend(&mut Vec::with_capacity(k), k, twice_spin, &mut out);
    out
}

/// `C(path, pattern)`: the product of the one-site Clebsch-Gordan
/// coefficients along the path (formulas in the module docs, in units of 1/2).
fn genealogical_coefficient(path: &[usize], pattern: u64) -> f64 {
    let mut value = 1.0;
    let mut previous_twice_spin = 0_i64;
    let mut twice_projection = 0_i64;
    for (site, &twice_spin) in path.iter().enumerate() {
        let alpha = pattern & (1_u64 << site) != 0;
        twice_projection += if alpha { 1 } else { -1 };
        let twice_spin = twice_spin as i64;
        if twice_projection.abs() > twice_spin {
            return 0.0;
        }
        // (S' +- M_i + 1/2) / (2S' + 1), with S' = previous/2, M_i = tm/2
        let denominator = (previous_twice_spin + 1) as f64;
        let plus = (previous_twice_spin + twice_projection + 1) as f64 / (2.0 * denominator);
        let minus = (previous_twice_spin - twice_projection + 1) as f64 / (2.0 * denominator);
        let factor = match (twice_spin > previous_twice_spin, alpha) {
            (true, true) => plus.sqrt(),
            (true, false) => minus.sqrt(),
            (false, true) => -minus.sqrt(),
            (false, false) => plus.sqrt(),
        };
        value *= factor;
        if value == 0.0 {
            return 0.0;
        }
        previous_twice_spin = twice_spin;
    }
    value
}

/// Number of genealogical CSFs of `k` open shells with spin `S`:
/// `C(k, k/2 - S) - C(k, k/2 - S - 1)`.
pub fn csf_count(k: usize, twice_spin: usize) -> usize {
    if twice_spin > k || (k - twice_spin) % 2 != 0 {
        return 0;
    }
    let lower = (k - twice_spin) / 2;
    let binomial = |n: usize, r: usize| -> usize {
        (0..r).fold(1_usize, |acc, i| acc * (n - i) / (i + 1))
    };
    binomial(k, lower) - if lower == 0 { 0 } else { binomial(k, lower - 1) }
}

/// Number of spin-`S` CSFs of `n_electrons` in `n_orbitals` (Weyl-Paldus):
/// `(2S+1)/(n+1) C(n+1, N/2 - S) C(n+1, N/2 + S + 1)`; for reporting, without
/// building the basis.
pub fn weyl_dimension(n_orbitals: usize, n_electrons: usize, twice_spin: usize) -> u128 {
    if twice_spin > n_electrons || (n_electrons - twice_spin) % 2 != 0 {
        return 0;
    }
    let binomial = |n: usize, r: usize| -> u128 {
        if r > n {
            return 0;
        }
        (0..r).fold(1_u128, |acc, i| acc * (n - i) as u128 / (i + 1) as u128)
    };
    let lower = (n_electrons - twice_spin) / 2;
    let upper = (n_electrons + twice_spin) / 2 + 1;
    (twice_spin as u128 + 1) * binomial(n_orbitals + 1, lower) * binomial(n_orbitals + 1, upper) / (n_orbitals as u128 + 1)
}

/// The CSF basis of one `(n_act, n_alpha, n_beta, S)` determinant space and
/// its transformation `T` (determinants x CSFs, orthonormal columns).
#[derive(Debug)]
pub struct CsfBasis {
    /// `2S`.
    pub twice_spin: usize,
    pub n_determinants: usize,
    pub n_csf: usize,
    /// Spatial configurations with at least one CSF of this spin.
    pub n_configurations: usize,
    /// Indexed by the number of open shells `k`.
    couplings: Vec<Option<OpenShellCouplings>>,
    /// Per determinant: its configuration (or [`NO_CONFIGURATION`]), its row
    /// in that configuration's coupling table, and the phase to the
    /// orbital-ordered form.
    det_configuration: Vec<u32>,
    det_row: Vec<u32>,
    det_sign: Vec<i8>,
    /// Per configuration: number of open shells, first CSF.
    configuration_open: Vec<u8>,
    configuration_offset: Vec<usize>,
    /// Determinants grouped by configuration (`members[member_offset[c]..member_offset[c+1]]`).
    member_offset: Vec<usize>,
    members: Vec<u32>,
    /// Per CSF: its configuration and its column in the coupling table.
    csf_configuration: Vec<u32>,
    csf_column: Vec<u32>,
}

impl CsfBasis {
    /// Builds the basis for `n_orbitals` active orbitals, `n_alpha >= n_beta`
    /// electrons, total spin `S = twice_spin / 2`. The determinant order is
    /// the CI's: alpha string outer, beta inner, both in
    /// [`generate_bitstrings`] order.
    pub fn build(n_orbitals: usize, n_alpha: usize, n_beta: usize, twice_spin: usize) -> Result<Self> {
        ensure!(n_orbitals <= 64, "the CSF basis handles at most 64 active orbitals");
        let twice_projection = n_alpha as i64 - n_beta as i64;
        ensure!(
            twice_spin as i64 >= twice_projection.abs() && (twice_spin as i64 - twice_projection) % 2 == 0,
            "no spin S = {} state has M_s = {} ({} alpha, {} beta electrons)",
            twice_spin as f64 / 2.0,
            twice_projection as f64 / 2.0,
            n_alpha,
            n_beta
        );
        let couplings: Vec<Option<OpenShellCouplings>> = (0..=n_orbitals)
            .map(|k| OpenShellCouplings::build(k, twice_spin, twice_projection))
            .collect::<Result<_>>()?;

        let alpha = generate_bitstrings(n_orbitals, n_alpha)?;
        let beta = generate_bitstrings(n_orbitals, n_beta)?;
        let n_determinants = alpha.len() * beta.len();
        ensure!(n_determinants < u32::MAX as usize, "{n_determinants} determinants exceed the CSF index range");

        // Per determinant (in parallel over alpha strings): configuration key,
        // pattern row and phase.
        let per_alpha: Vec<Vec<(u64, u64, u32, i8)>> = alpha
            .par_iter()
            .map(|&a| {
                beta.iter()
                    .map(|&b| {
                        let doubly = a & b;
                        let open = a ^ b;
                        let k = open.count_ones() as usize;
                        let Some(coupling) = &couplings[k] else {
                            return (doubly, open, u32::MAX, 0_i8);
                        };
                        let pattern = compress(a & open, open);
                        let row = coupling.row_of[&pattern];
                        (doubly, open, row, orbital_order_sign(a, b))
                    })
                    .collect()
            })
            .collect();

        // Number the configurations in order of first appearance.
        let mut index: HashMap<(u64, u64), u32> = HashMap::new();
        let mut configuration_open = Vec::new();
        let mut configuration_offset = vec![0usize];
        let mut det_configuration = vec![NO_CONFIGURATION; n_determinants];
        let mut det_row = vec![0u32; n_determinants];
        let mut det_sign = vec![0i8; n_determinants];
        for (ia, row) in per_alpha.iter().enumerate() {
            for (ib, &(doubly, open, pattern_row, sign)) in row.iter().enumerate() {
                if pattern_row == u32::MAX {
                    continue;
                }
                let det = ia * beta.len() + ib;
                let next = configuration_open.len() as u32;
                let configuration = *index.entry((doubly, open)).or_insert_with(|| {
                    let k = open.count_ones() as usize;
                    configuration_open.push(k as u8);
                    let n_csf = couplings[k].as_ref().map_or(0, OpenShellCouplings::n_csf);
                    configuration_offset.push(configuration_offset.last().unwrap() + n_csf);
                    next
                });
                det_configuration[det] = configuration;
                det_row[det] = pattern_row;
                det_sign[det] = sign;
            }
        }
        drop(per_alpha);
        let n_configurations = configuration_open.len();
        let n_csf = *configuration_offset.last().unwrap();
        ensure!(n_csf > 0, "the active space has no spin S = {} state", twice_spin as f64 / 2.0);

        // Group the determinants by configuration (counting sort).
        let mut member_offset = vec![0usize; n_configurations + 1];
        for &c in &det_configuration {
            if c != NO_CONFIGURATION {
                member_offset[c as usize + 1] += 1;
            }
        }
        for c in 0..n_configurations {
            member_offset[c + 1] += member_offset[c];
        }
        let mut fill = member_offset.clone();
        let mut members = vec![0u32; member_offset[n_configurations]];
        for (det, &c) in det_configuration.iter().enumerate() {
            if c != NO_CONFIGURATION {
                members[fill[c as usize]] = det as u32;
                fill[c as usize] += 1;
            }
        }

        let mut csf_configuration = vec![0u32; n_csf];
        let mut csf_column = vec![0u32; n_csf];
        for c in 0..n_configurations {
            for (column, csf) in (configuration_offset[c]..configuration_offset[c + 1]).enumerate() {
                csf_configuration[csf] = c as u32;
                csf_column[csf] = column as u32;
            }
        }

        Ok(Self {
            twice_spin,
            n_determinants,
            n_csf,
            n_configurations,
            couplings,
            det_configuration,
            det_row,
            det_sign,
            configuration_open,
            configuration_offset,
            member_offset,
            members,
            csf_configuration,
            csf_column,
        })
    }

    /// The basis from a process-wide cache, building it on first use.
    ///
    /// A CASSCF run solves the CI in the same space at every macro-iteration,
    /// the stability check and the final natural-orbital step; the basis
    /// depends only on the space, so it is built once.
    pub fn cached(n_orbitals: usize, n_alpha: usize, n_beta: usize, twice_spin: usize) -> Result<Arc<Self>> {
        type Key = (usize, usize, usize, usize);
        static CACHE: OnceLock<Mutex<HashMap<Key, Arc<CsfBasis>>>> = OnceLock::new();
        let key = (n_orbitals, n_alpha, n_beta, twice_spin);
        let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Some(basis) = cache.lock().expect("CSF cache lock").get(&key) {
            return Ok(Arc::clone(basis));
        }
        let basis = Arc::new(Self::build(n_orbitals, n_alpha, n_beta, twice_spin)?);
        let mut guard = cache.lock().expect("CSF cache lock");
        // keep the cache small: a run uses one or two spaces
        if guard.len() >= 8 {
            guard.clear();
        }
        guard.insert(key, Arc::clone(&basis));
        Ok(basis)
    }

    fn coupling(&self, configuration: usize) -> &OpenShellCouplings {
        self.couplings[self.configuration_open[configuration] as usize]
            .as_ref()
            .expect("a numbered configuration has CSFs")
    }

    /// `x = T c`: CSF coefficients to determinant coefficients.
    pub fn to_determinants(&self, c: &[f64]) -> Vec<f64> {
        assert_eq!(c.len(), self.n_csf, "CSF vector length");
        let mut x = vec![0.0; self.n_determinants];
        x.par_iter_mut().enumerate().for_each(|(det, out)| {
            let configuration = self.det_configuration[det];
            if configuration == NO_CONFIGURATION {
                return;
            }
            let configuration = configuration as usize;
            let row = self.coupling(configuration).coefficients.row(self.det_row[det] as usize);
            let start = self.configuration_offset[configuration];
            let block = &c[start..start + row.len()];
            let value: f64 = row.iter().zip(block).map(|(t, v)| t * v).sum();
            *out = f64::from(self.det_sign[det]) * value;
        });
        x
    }

    /// `c = T^T x`: determinant coefficients to CSF coefficients (the
    /// projection onto the spin-`S` subspace, in CSF coordinates).
    pub fn to_csfs(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.n_determinants, "determinant vector length");
        self.over_members(|det, weight| weight * x[det])
    }

    /// `sum_{det in config} T[det, csf] * f(det, T[det, csf])` for every CSF.
    fn over_members(&self, f: impl Fn(usize, f64) -> f64 + Sync) -> Vec<f64> {
        let mut c = vec![0.0; self.n_csf];
        c.par_iter_mut().enumerate().for_each(|(csf, out)| {
            let configuration = self.csf_configuration[csf] as usize;
            let column = self.csf_column[csf] as usize;
            let coefficients = &self.coupling(configuration).coefficients;
            let mut sum = 0.0;
            for &det in &self.members[self.member_offset[configuration]..self.member_offset[configuration + 1]] {
                let det = det as usize;
                let t = f64::from(self.det_sign[det]) * coefficients[(self.det_row[det] as usize, column)];
                sum += f(det, t);
            }
            *out = sum;
        });
        c
    }

    /// Diagonal preconditioner in the CSF basis, `sum_det T[det,csf]^2 H_det,det`.
    ///
    /// Not the exact `<CSF|H|CSF>` (the spin-exchange couplings between the
    /// determinants of one configuration are left out), which Davidson does
    /// not need. OpenMolcas (`CSDIAG`) gives every CSF of a configuration the
    /// plain average of its determinants' diagonals; this weights them by the
    /// CSF's own coefficients at the same cost.
    pub fn diagonal(&self, determinant_diagonal: &Array1<f64>) -> Array1<f64> {
        assert_eq!(determinant_diagonal.len(), self.n_determinants, "diagonal length");
        Array1::from(self.over_members(|det, t| t * t * determinant_diagonal[det]))
    }

    /// `T C` column by column.
    pub fn columns_to_determinants(&self, c: &Array2<f64>) -> Array2<f64> {
        let mut out = Array2::<f64>::zeros((self.n_determinants, c.ncols()));
        for (j, column) in c.columns().into_iter().enumerate() {
            out.column_mut(j).assign(&Array1::from(self.to_determinants(&column.to_vec())));
        }
        out
    }

    /// `T^T X` column by column.
    pub fn columns_to_csfs(&self, x: &Array2<f64>) -> Array2<f64> {
        let mut out = Array2::<f64>::zeros((self.n_csf, x.ncols()));
        for (j, column) in x.columns().into_iter().enumerate() {
            out.column_mut(j).assign(&Array1::from(self.to_csfs(&column.to_vec())));
        }
        out
    }

    /// Number of open shells of the configuration of CSF `csf`.
    pub fn open_shells_of(&self, csf: usize) -> usize {
        self.configuration_open[self.csf_configuration[csf] as usize] as usize
    }

    /// Determinant indices of configuration `c`.
    pub fn configuration_members(&self, c: usize) -> &[u32] {
        &self.members[self.member_offset[c]..self.member_offset[c + 1]]
    }

    /// The CSF index range of configuration `c`.
    pub fn configuration_csfs(&self, c: usize) -> std::ops::Range<usize> {
        self.configuration_offset[c]..self.configuration_offset[c + 1]
    }

    /// The dense block of `T` for configuration `c`: rows follow
    /// [`Self::configuration_members`], columns [`Self::configuration_csfs`].
    pub fn configuration_transform(&self, c: usize) -> Array2<f64> {
        let coefficients = &self.coupling(c).coefficients;
        let members = self.configuration_members(c);
        Array2::from_shape_fn((members.len(), coefficients.ncols()), |(m, j)| {
            let det = members[m] as usize;
            f64::from(self.det_sign[det]) * coefficients[(self.det_row[det] as usize, j)]
        })
    }
}

/// The alpha and beta strings of every determinant index, in the CI's order
/// (alpha outer, beta inner).
pub fn determinant_strings(n_orbitals: usize, n_alpha: usize, n_beta: usize) -> Result<(Vec<u64>, Vec<u64>)> {
    Ok((generate_bitstrings(n_orbitals, n_alpha)?, generate_bitstrings(n_orbitals, n_beta)?))
}

/// The bits of `value` at the set positions of `mask`, packed to the bottom
/// (a software `pext`): bit `i` of the result is the `i`-th set bit of `mask`.
fn compress(value: u64, mask: u64) -> u64 {
    let mut out = 0_u64;
    let mut remaining = mask;
    let mut bit = 0;
    while remaining != 0 {
        let lowest = remaining & remaining.wrapping_neg();
        if value & lowest != 0 {
            out |= 1_u64 << bit;
        }
        bit += 1;
        remaining &= remaining - 1;
    }
    out
}

/// `(-1)^{#{(p in a, q in b) : p > q}}`: the phase from Behemoth's
/// alpha-first determinant to the orbital-ordered product.
fn orbital_order_sign(a: u64, b: u64) -> i8 {
    let mut crossings = 0_u32;
    let mut remaining = b;
    while remaining != 0 {
        let q = remaining.trailing_zeros();
        // alpha orbitals strictly above q
        let above = if q >= 63 { 0 } else { a & !((1_u64 << (q + 1)) - 1) };
        crossings += above.count_ones();
        remaining &= remaining - 1;
    }
    if crossings % 2 == 0 {
        1
    } else {
        -1
    }
}
