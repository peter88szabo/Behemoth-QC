# HermitianToeplitz in Behemoth

The optional Cargo feature `hermitian-toeplitz` builds the C++20 solver
from [tirimatangi/HermitianToeplitz at 46a2bd0](https://github.com/tirimatangi/HermitianToeplitz/tree/46a2bd0a2cfb7627234da14a4a4f0998e3276edc).
The [upstream Unlicense](LICENSE) is included. This snapshot contains only
the four required headers and license. The upstream header set already
includes MultiArena. A build requires no separate installation or download.

| File in the upstream tree | Original Git blob |
|---|---|
| `LICENSE` | `fdddb29aa445bf3d6a5d843d6dd77e10a9f99657` |
| `cpp/include/HermitianToeplitzSolver.h` | `145e9b7d0a99ba7a9ddca5ce756cdbe8bd1464c6` |
| `cpp/include/MultiArena.h` | `cd8aa55483f82bd1add8b19f8355603bfd625d34` |
| `cpp/include/toeplitz_conv.h` | `6e3cb432b983ef9d46e9acc7843069ba77f4e1c9` |
| `cpp/include/toeplitz_fft.h` | `3f14bc90cc05354a09ffb1d70396c7f7eea973c6` |

## Local changes

In `HermitianToeplitzSolver.h`, check positivity of the Schur pivots, both
reflection coefficients of the degree-two recursion and the final divisor.
The original accepted the real first row `[1, 0.9, -0.5]` although its
3 × 3 determinant is negative. The second reflection coefficient has
magnitude greater than one. Preserve the regression test when updating the
snapshot.

In `MultiArena.h`, allocate a replacement vector before destroying the old
member and require a non-throwing move. A failed workspace allocation can
then unwind through live members and reach the error handler in the bridge.
In `toeplitz_fft.h`, return zero for a zero-bit reversal. The 64-point
permutation has no middle bits and previously shifted a 32-bit value by
32. The convolution header is unchanged.

The [C++ bridge](../../native/hermitian_toeplitz/bridge.cpp) builds separately
from libecpint. Each call owns its native workspace. On success it copies the
result back to the caller. C++ exceptions never cross the C ABI.

## Rust interface

Enable the feature when building the library or running its tests.

```sh
cargo build --locked --features hermitian-toeplitz --lib
cargo test --locked --features hermitian-toeplitz --lib toeplitz -- --test-threads=1
```

In [`numeric::toeplitz`](../../src/numeric/toeplitz.rs), use
`solve_real_in_place` for `f64` or `solve_complex_in_place` for
`numeric::complex_linalg::Complex`. The first slice holds the first row
of a known positive-definite Hermitian Toeplitz matrix. Concatenate RHS
columns in the second slice. The solution overwrites those columns only
on success. For example, the following solves for two unit vectors.

```rust
use Behemoth::numeric::toeplitz::solve_real_in_place;

fn main() -> anyhow::Result<()> {
    let row = [2.0, -0.5, 0.0];
    let mut rhs = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    solve_real_in_place(&row, &mut rhs)?;
    println!("{rhs:?}");
    Ok(())
}
```

The order must be `2^p + 1` for `1 <= p <= 22`. The upper bound protects
the 32-bit product in the vendored allocator. Budget 960 bytes per
`n - 1` element for its arenas, plus 16 bytes per entry of the first row
and packed RHS for native complex buffers, allocator overhead and caller
storage. At order 8193 the arena pool alone occupies 7.5 MiB. Combine
columns that share the same matrix to amortize the factorization.

The API never pads or regularizes an operator. Inspect conditioning and
residuals for the physical problem. Enabling this feature alone keeps
all electronic-structure solver choices unchanged.
