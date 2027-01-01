//! A self-contained radix-2 fast Fourier transform, for particle-mesh Ewald.
//!
//! Behemoth has two transforms already and neither suits this. The FFTW
//! bindings in the numerical-orbital Poisson solver are real and fast but sit
//! behind an optional feature, so a default build would silently lose PME;
//! and `crate::rustfft` is a naive `O(n^2)` DFT shim used for a small power
//! spectrum, which would defeat the entire point of a mesh method. So this is
//! the third: small, always available, and fast enough that the transform is
//! never the bottleneck on a PME mesh.
//!
//! It is the textbook iterative Cooley-Tukey -- a bit-reversal permutation
//! followed by `log2(n)` butterfly stages -- with the two things that make
//! the difference between a toy and a usable transform:
//!
//! * **Twiddle factors are precomputed once** into a table shared by every
//!   line of every axis. A naive implementation calls `sin_cos` inside the
//!   innermost loop, `(n/2) log n` times per transform, and the
//!   trigonometry then costs more than the arithmetic it serves.
//! * **The bit-reversal permutation is precomputed** rather than rederived
//!   per call.
//!
//! Radix two only, so **every mesh dimension must be a power of two** --
//! which is what PME implementations conventionally choose anyway, and
//! [`next_power_of_two_mesh`] rounds a requested size up to one.
//!
//! The 3D transform is exact rather than approximate: a multidimensional DFT
//! separates into one transform per axis. Those lines are independent, so
//! they run across the thread pool; because each line writes only its own
//! memory there is no reduction and no summation order to vary, and the
//! result is bit-identical whatever the thread count.

use anyhow::{ensure, Result};
use rayon::prelude::*;

/// A complex number, kept local so the FFT depends on nothing.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}

impl Complex {
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };

    #[inline]
    pub fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    pub fn norm_squared(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
}

/// Direction of a transform.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    /// `sum_n x_n exp(-2 pi i k n / N)`.
    Forward,
    /// `sum_k X_k exp(+2 pi i k n / N)`, **unnormalized**: a forward followed
    /// by an inverse multiplies by `N`. PME folds that factor into its own
    /// prefactors rather than paying for a division here.
    Inverse,
}

/// Rounds `wanted` up to the next size with only 2, 3, 5 and 7 as prime
/// factors -- the sizes a mixed-radix transform handles efficiently.
///
/// Powers of two alone are a coarse ladder: 32, 64, 128. Allowing 3, 5 and 7
/// fills it in with 36, 40, 42, 45, 48, 50, 54, 56, 60, so a mesh can be
/// sized by the accuracy it needs rather than rounded up to twice what it
/// needs. Only useful with a mixed-radix backend; see [`Backend::accepts`].
pub fn next_smooth_mesh(wanted: usize) -> usize {
    let smooth = |mut n: usize| {
        for p in [2usize, 3, 5, 7] {
            while n % p == 0 {
                n /= p;
            }
        }
        n == 1
    };
    let mut n = wanted.max(1);
    while !smooth(n) {
        n += 1;
    }
    n
}

/// Rounds `wanted` up to a power of two, the mesh sizes this transform takes.
pub fn next_power_of_two_mesh(wanted: usize) -> usize {
    wanted.max(1).next_power_of_two()
}

/// A planned transform of one length: twiddles and permutation precomputed.
///
/// Build it once and reuse it for every line. On a cubic mesh all `3 n^2`
/// lines share a single plan.
pub struct Fft {
    n: usize,
    /// Forward twiddles, stage by stage: for `half = 1, 2, 4, ... n/2`, the
    /// factors `exp(-i pi j / half)` for `j in 0..half`, laid end to end.
    /// `n - 1` entries in total.
    twiddles: Vec<Complex>,
    /// Destination of each index under the bit-reversal permutation.
    reversal: Vec<u32>,
}

impl Fft {
    pub fn new(n: usize) -> Result<Self> {
        ensure!(
            n.is_power_of_two(),
            "this FFT is radix two, so its length must be a power of two, not {n}"
        );
        ensure!(n <= u32::MAX as usize, "FFT length {n} is absurd");

        let mut twiddles = Vec::with_capacity(n.saturating_sub(1));
        let mut half = 1;
        while half < n {
            let step = -std::f64::consts::PI / half as f64;
            for j in 0..half {
                let (sin, cos) = (step * j as f64).sin_cos();
                twiddles.push(Complex::new(cos, sin));
            }
            half <<= 1;
        }

        let bits = n.trailing_zeros();
        let reversal = (0..n)
            .map(|i| (i as u32).reverse_bits() >> (32 - bits.max(1)) & (n as u32 - 1).max(0))
            .collect::<Vec<u32>>();

        Ok(Self { n, twiddles, reversal })
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Transforms `data` in place. `data.len()` must be the planned length.
    pub fn run(&self, data: &mut [Complex], direction: Direction) {
        debug_assert_eq!(data.len(), self.n);
        let n = self.n;
        if n <= 1 {
            return;
        }
        for i in 0..n {
            let j = self.reversal[i] as usize;
            if i < j {
                data.swap(i, j);
            }
        }
        // The inverse transform is the forward one with conjugated twiddles,
        // so one table serves both.
        let conjugate = matches!(direction, Direction::Inverse);
        let mut half = 1;
        let mut offset = 0;
        while half < n {
            let table = &self.twiddles[offset..offset + half];
            let length = half * 2;
            for start in (0..n).step_by(length) {
                for j in 0..half {
                    let t = table[j];
                    let (tr, ti) = if conjugate { (t.re, -t.im) } else { (t.re, t.im) };
                    let upper = data[start + j + half];
                    let ur = upper.re * tr - upper.im * ti;
                    let ui = upper.re * ti + upper.im * tr;
                    let lower = data[start + j];
                    data[start + j] = Complex::new(lower.re + ur, lower.im + ui);
                    data[start + j + half] = Complex::new(lower.re - ur, lower.im - ui);
                }
            }
            offset += half;
            half = length;
        }
    }
}

/// In-place 1D transform, planning on the spot. Convenient for a one-off;
/// use [`Fft`] when transforming many lines of the same length.
pub fn transform(data: &mut [Complex], direction: Direction) -> Result<()> {
    let plan = Fft::new(data.len())?;
    plan.run(data, direction);
    Ok(())
}

/// Which transform a mesh uses.
///
/// Both compute the same thing. The in-tree transform is radix two, so mesh
/// sizes step 16, 32, 64; `rustfft` is mixed radix and SIMD-optimised, so it
/// takes any size and can land on 40 or 48 where the in-tree one must jump to
/// 64. Selectable at runtime rather than by feature so the two can be
/// measured against each other in one binary, with `BEHEMOTH_FFT=intree` or
/// `=rustfft`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    InTree,
    RustFft,
}

impl Backend {
    /// The default, overridable by `BEHEMOTH_FFT`.
    ///
    /// `rustfft` is the default because it is measurably faster at every mesh
    /// size PME uses -- 1.5x at 32, 2.2x at 64 -- and because it is mixed
    /// radix, which lets the mesh be sized by what accuracy needs instead of
    /// jumping to the next power of two. The in-tree transform remains as a
    /// dependency-free fallback and as the independent implementation the
    /// other is checked against.
    pub fn from_environment() -> Self {
        match std::env::var("BEHEMOTH_FFT").as_deref() {
            Ok("intree") => Self::InTree,
            _ => Self::RustFft,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::InTree => "in-tree radix-2",
            Self::RustFft => "rustfft",
        }
    }

    /// Whether this backend can transform a length. The in-tree one is radix
    /// two only; `rustfft` takes anything.
    pub fn accepts(self, n: usize) -> bool {
        match self {
            Self::InTree => n.is_power_of_two(),
            Self::RustFft => n >= 1,
        }
    }
}

/// A planned transform of one length for whichever backend is in use.
enum Plan {
    InTree(Fft),
    RustFft {
        forward: std::sync::Arc<dyn rustfft::Fft<f64>>,
        inverse: std::sync::Arc<dyn rustfft::Fft<f64>>,
    },
}

impl Plan {
    fn new(n: usize, backend: Backend) -> Result<Self> {
        match backend {
            Backend::InTree => Ok(Self::InTree(Fft::new(n)?)),
            Backend::RustFft => {
                let mut planner = rustfft::FftPlanner::<f64>::new();
                Ok(Self::RustFft {
                    forward: planner.plan_fft_forward(n),
                    inverse: planner.plan_fft_inverse(n),
                })
            }
        }
    }

    #[inline]
    fn run(&self, data: &mut [Complex], direction: Direction) {
        match self {
            Self::InTree(fft) => fft.run(data, direction),
            Self::RustFft { forward, inverse } => {
                // `Complex` here and rustfft's `num_complex::Complex<f64>` are
                // both `#[repr(C)]` pairs of f64 in the same order, so the
                // buffer is reinterpreted rather than copied. The assertions
                // below are compile-time and cost nothing at runtime.
                const _: () = assert!(std::mem::size_of::<Complex>() == std::mem::size_of::<rustfft::num_complex::Complex<f64>>());
                const _: () = assert!(std::mem::align_of::<Complex>() == std::mem::align_of::<rustfft::num_complex::Complex<f64>>());
                let view = unsafe {
                    std::slice::from_raw_parts_mut(
                        data.as_mut_ptr() as *mut rustfft::num_complex::Complex<f64>,
                        data.len(),
                    )
                };
                match direction {
                    Direction::Forward => forward.process(view),
                    Direction::Inverse => inverse.process(view),
                }
            }
        }
    }
}

/// A cubic complex mesh, stored as `index = (a * n + b) * n + c`.
pub struct Mesh {
    pub n: usize,
    pub data: Vec<Complex>,
    plan: Plan,
}

impl Mesh {
    /// A mesh using the backend `BEHEMOTH_FFT` selects.
    pub fn zeros(n: usize) -> Result<Self> {
        Self::zeros_with(n, Backend::from_environment())
    }

    pub fn zeros_with(n: usize, backend: Backend) -> Result<Self> {
        ensure!(
            backend.accepts(n),
            "the {} FFT cannot transform a mesh side of {n}",
            backend.name()
        );
        Ok(Self { n, data: vec![Complex::ZERO; n * n * n], plan: Plan::new(n, backend)? })
    }

    #[inline]
    pub fn index(&self, a: usize, b: usize, c: usize) -> usize {
        (a * self.n + b) * self.n + c
    }

    #[inline]
    pub fn at(&self, a: usize, b: usize, c: usize) -> Complex {
        self.data[self.index(a, b, c)]
    }

    /// Transforms all three axes in place, across the thread pool.
    ///
    /// Each axis is `n^2` independent lines. The last axis is contiguous and
    /// transforms in place; the other two are strided, so each task gathers
    /// its line into a small private buffer, transforms it and scatters it
    /// back. The gather costs a pass over the line but hands the butterflies
    /// contiguous memory, which more than pays for itself on the strided
    /// axes.
    ///
    /// No task touches another's memory, so there is no reduction and the
    /// result does not depend on the thread count.
    pub fn transform(&mut self, direction: Direction) -> Result<()> {
        let n = self.n;
        let plan = &self.plan;

        // Axis 2: contiguous rows, transformed where they lie.
        self.data
            .par_chunks_mut(n)
            .for_each(|row| plan.run(row, direction));

        // Axes 1 and 0: strided. Split the mesh into independent slabs so
        // each task owns a disjoint region of the buffer.
        //
        // Axis 1 varies the middle index, so a slab of constant `a` holds
        // every line it needs: n*n contiguous elements.
        self.data.par_chunks_mut(n * n).for_each(|slab| {
            let mut line = vec![Complex::ZERO; n];
            for c in 0..n {
                for b in 0..n {
                    line[b] = slab[b * n + c];
                }
                plan.run(&mut line, direction);
                for b in 0..n {
                    slab[b * n + c] = line[b];
                }
            }
        });

        // Axis 0 varies the outermost index, so its lines cut across every
        // slab. Gather each line into a transposed buffer, transform it
        // there, and scatter back. Both copies are strided by n^2 and so
        // cache-hostile; doing them serially cost more than both transforms
        // of the other axes together. Each direction is instead cut into
        // tasks that own disjoint destination lines and read the shared
        // source, which needs no locking and no unsafe.
        let mut transposed = vec![Complex::ZERO; n * n * n];
        {
            let source = &self.data;
            transposed.par_chunks_mut(n).enumerate().for_each(|(bc, line)| {
                for a in 0..n {
                    line[a] = source[a * n * n + bc];
                }
                plan.run(line, direction);
            });
        }
        {
            let source = &transposed;
            self.data.par_chunks_mut(n * n).enumerate().for_each(|(a, slab)| {
                for bc in 0..(n * n) {
                    slab[bc] = source[bc * n + a];
                }
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reference every FFT must reproduce: the definition itself.
    fn naive_dft(input: &[Complex], direction: Direction) -> Vec<Complex> {
        let n = input.len();
        let sign = match direction {
            Direction::Forward => -1.0,
            Direction::Inverse => 1.0,
        };
        (0..n)
            .map(|k| {
                let mut acc = Complex::ZERO;
                for (m, &x) in input.iter().enumerate() {
                    let angle = sign * 2.0 * std::f64::consts::PI * (k * m) as f64 / n as f64;
                    let (sin, cos) = angle.sin_cos();
                    acc = Complex::new(
                        acc.re + x.re * cos - x.im * sin,
                        acc.im + x.re * sin + x.im * cos,
                    );
                }
                acc
            })
            .collect()
    }

    fn pseudorandom(n: usize, seed: u64) -> Vec<Complex> {
        let mut state = seed;
        let mut next = || {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        (0..n).map(|_| Complex::new(next(), next())).collect()
    }

    #[test]
    fn the_fast_transform_matches_the_definition() {
        for n in [1usize, 2, 4, 8, 16, 64, 256] {
            for direction in [Direction::Forward, Direction::Inverse] {
                let input = pseudorandom(n, 42 + n as u64);
                let expected = naive_dft(&input, direction);
                let mut got = input.clone();
                transform(&mut got, direction).unwrap();
                for (i, (g, e)) in got.iter().zip(&expected).enumerate() {
                    let tolerance = 1e-9 * (n as f64);
                    assert!(
                        (g.re - e.re).abs() < tolerance && (g.im - e.im).abs() < tolerance,
                        "n={n} {direction:?} element {i}: {g:?} vs {e:?}"
                    );
                }
            }
        }
    }

    /// Forward then inverse must return the input times `n`, which is the
    /// normalization convention PME relies on.
    #[test]
    fn a_round_trip_scales_by_the_length() {
        for n in [2usize, 8, 128] {
            let input = pseudorandom(n, 7);
            let mut data = input.clone();
            transform(&mut data, Direction::Forward).unwrap();
            transform(&mut data, Direction::Inverse).unwrap();
            for (i, (got, original)) in data.iter().zip(&input).enumerate() {
                let expected = Complex::new(original.re * n as f64, original.im * n as f64);
                assert!(
                    (got.re - expected.re).abs() < 1e-9 * n as f64
                        && (got.im - expected.im).abs() < 1e-9 * n as f64,
                    "n={n} element {i}: {got:?} vs {expected:?}"
                );
            }
        }
    }

    /// A length that is not a power of two must be refused, not silently
    /// transformed wrongly.
    #[test]
    fn a_non_power_of_two_length_is_refused() {
        let mut data = vec![Complex::ZERO; 6];
        assert!(transform(&mut data, Direction::Forward).is_err());
        assert_eq!(next_power_of_two_mesh(6), 8);
        assert_eq!(next_power_of_two_mesh(32), 32);
        assert_eq!(next_power_of_two_mesh(33), 64);
    }

    /// The 3D transform must equal a direct 3D DFT, checked on a mesh small
    /// enough to afford one.
    #[test]
    fn the_three_dimensional_transform_matches_a_direct_one() {
        let n = 8;
        let values = pseudorandom(n * n * n, 3);
        let mut mesh = Mesh::zeros(n).unwrap();
        mesh.data.copy_from_slice(&values);
        mesh.transform(Direction::Forward).unwrap();

        // Every one of the 512 output points, against the definition, in both
        // directions. A sample of points would miss an error confined to one
        // axis pass -- the strided passes gather and scatter, and a wrong
        // stride corrupts a pattern of points, not all of them.
        let two_pi = 2.0 * std::f64::consts::PI;
        let mut checked = 0;
        for ka in 0..n {
        for kb in 0..n {
        for kc in 0..n {
            let mut expected = Complex::ZERO;
            for a in 0..n {
                for b in 0..n {
                    for c in 0..n {
                        let angle = -two_pi
                            * ((ka * a) as f64 + (kb * b) as f64 + (kc * c) as f64)
                            / n as f64;
                        let (sin, cos) = angle.sin_cos();
                        let v = values[(a * n + b) * n + c];
                        expected = Complex::new(
                            expected.re + v.re * cos - v.im * sin,
                            expected.im + v.re * sin + v.im * cos,
                        );
                    }
                }
            }
            let got = mesh.at(ka, kb, kc);
            assert!(
                (got.re - expected.re).abs() < 1e-8 && (got.im - expected.im).abs() < 1e-8,
                "({ka},{kb},{kc}): {got:?} vs {expected:?}"
            );
            checked += 1;
        }
        }
        }
        assert_eq!(checked, n * n * n, "every point must be checked");

        // And the inverse direction, on the transformed data, must return the
        // original scaled by the point count -- at every point.
        mesh.transform(Direction::Inverse).unwrap();
        let points = (n * n * n) as f64;
        for (i, (got, original)) in mesh.data.iter().zip(&values).enumerate() {
            assert!(
                (got.re - original.re * points).abs() < 1e-8 * points
                    && (got.im - original.im * points).abs() < 1e-8 * points,
                "inverse at point {i}: {got:?} vs {:?}",
                Complex::new(original.re * points, original.im * points)
            );
        }
    }

    /// Both backends must agree, and agree with the definition. This is what
    /// makes the choice between them a performance decision only.
    #[test]
    fn the_two_backends_agree() {
        let n = 16;
        let values = pseudorandom(n * n * n, 19);
        let run = |backend: Backend| {
            let mut mesh = Mesh::zeros_with(n, backend).unwrap();
            mesh.data.copy_from_slice(&values);
            mesh.transform(Direction::Forward).unwrap();
            mesh.data
        };
        let ours = run(Backend::InTree);
        let theirs = run(Backend::RustFft);
        let mut worst = 0.0f64;
        for (a, b) in ours.iter().zip(&theirs) {
            worst = worst.max((a.re - b.re).abs()).max((a.im - b.im).abs());
        }
        assert!(worst < 1e-9, "the two FFT backends differ by {worst:.3e}");

        // And the inverse, so the pair is checked in both directions.
        let round = |backend: Backend| {
            let mut mesh = Mesh::zeros_with(n, backend).unwrap();
            mesh.data.copy_from_slice(&values);
            mesh.transform(Direction::Forward).unwrap();
            mesh.transform(Direction::Inverse).unwrap();
            mesh.data
        };
        let points = (n * n * n) as f64;
        for (got, original) in round(Backend::RustFft).iter().zip(&values) {
            assert!((got.re - original.re * points).abs() < 1e-6 * points);
            assert!((got.im - original.im * points).abs() < 1e-6 * points);
        }
    }

    /// Only `rustfft` takes a mesh that is not a power of two; the in-tree
    /// transform must refuse rather than mis-transform it.
    #[test]
    fn only_rustfft_accepts_a_non_power_of_two_mesh() {
        assert!(Mesh::zeros_with(48, Backend::InTree).is_err());
        let mut mesh = Mesh::zeros_with(48, Backend::RustFft).unwrap();
        mesh.data[0] = Complex::new(1.0, 0.0);
        mesh.transform(Direction::Forward).unwrap();
        // A delta at the origin transforms to one everywhere.
        for value in &mesh.data {
            assert!((value.re - 1.0).abs() < 1e-12 && value.im.abs() < 1e-12);
        }
    }

    /// A 3D round trip must scale by the point count and, because the lines
    /// are independent, give the same bits however the pool is scheduled.
    #[test]
    fn a_three_dimensional_round_trip_is_exact_and_reproducible() {
        let n = 16;
        let values = pseudorandom(n * n * n, 11);
        let run = || {
            let mut mesh = Mesh::zeros(n).unwrap();
            mesh.data.copy_from_slice(&values);
            mesh.transform(Direction::Forward).unwrap();
            mesh.transform(Direction::Inverse).unwrap();
            mesh.data
        };
        let first = run();
        let second = run();
        assert_eq!(first, second, "the transform must not depend on thread scheduling");
        let points = (n * n * n) as f64;
        for (got, original) in first.iter().zip(&values) {
            assert!((got.re - original.re * points).abs() < 1e-6 * points);
            assert!((got.im - original.im * points).abs() < 1e-6 * points);
        }
    }
}

#[cfg(test)]
mod benchmarks {
    use super::*;
    use std::time::Instant;

    fn pseudorandom_mesh(points: usize, seed: u64) -> Vec<Complex> {
        let mut state = seed;
        let mut next = || {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        (0..points).map(|_| Complex::new(next(), next())).collect()
    }

    /// Times the two backends on the mesh sizes PME actually uses.
    ///
    /// A PME step does one forward and one inverse transform, so the figure
    /// that matters is a forward-plus-inverse pair.
    #[test]
    #[ignore = "benchmark, run on demand"]
    fn compare_fft_backends() {
        println!(
            "\n{:>6} {:>12} {:>14} {:>14} {:>10}",
            "mesh", "points", "in-tree ms", "rustfft ms", "ratio"
        );
        for n in [16usize, 24, 32, 40, 48, 64, 96, 128] {
            let points = n * n * n;
            let values = pseudorandom_mesh(points, 5);
            let repeats = (2_000_000 / points).max(3);

            let time = |backend: Backend| -> Option<f64> {
                if !backend.accepts(n) {
                    return None;
                }
                let mut mesh = Mesh::zeros_with(n, backend).unwrap();
                // One untimed pair to warm caches and let any planner settle.
                mesh.data.copy_from_slice(&values);
                mesh.transform(Direction::Forward).unwrap();
                mesh.transform(Direction::Inverse).unwrap();

                let start = Instant::now();
                for _ in 0..repeats {
                    mesh.data.copy_from_slice(&values);
                    mesh.transform(Direction::Forward).unwrap();
                    mesh.transform(Direction::Inverse).unwrap();
                }
                Some(start.elapsed().as_secs_f64() * 1e3 / repeats as f64)
            };

            let ours = time(Backend::InTree);
            let theirs = time(Backend::RustFft).unwrap();
            match ours {
                Some(ours) => println!(
                    "{n:>6} {points:>12} {ours:>14.3} {theirs:>14.3} {:>10.2}x",
                    ours / theirs
                ),
                None => println!(
                    "{n:>6} {points:>12} {:>14} {theirs:>14.3} {:>10}",
                    "n/a (radix 2)", "-"
                ),
            }
        }
        println!("  (forward + inverse pair, {} threads)", rayon::current_num_threads());
    }
}
