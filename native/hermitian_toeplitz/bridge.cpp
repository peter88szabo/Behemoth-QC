// C ABI for the header-only double-precision generalized Schur solver.
// Neither C++ objects nor exceptions cross the Rust boundary. The first
// row fixes T(0,j), and each successive group of n RHS values is one column.
#include <HermitianToeplitzSolver.h>

namespace {
using Complex = std::complex<double>;

// Matches Rust num_complex::Complex<f64> (repr(C)). Never alias a Rust
// allocation as an array of live std::complex objects.
struct C64 {
    double re, im;
};

inline Complex unpack(C64 z) { return {z.re, z.im}; }
inline Complex unpack(double x) { return {x, 0.0}; }
inline void pack(C64& dst, Complex z) { dst = {z.real(), z.imag()}; }
inline void pack(double& dst, Complex z) { dst = z.real(); }

inline bool finite(Complex z) {
    return std::isfinite(z.real()) && std::isfinite(z.imag());
}

// Rust bounds both lengths and the arena byte count before entering C++.
// Keep the workspace local so simultaneous Behemoth workers never share
// the upstream non-reentrant solver. Batch all columns into one Schur solve.
// On failure return a static diagnostic and leave the caller's RHS intact.
template <typename Scalar>
const char* solve(const Scalar* row, std::uint32_t n,
                  Scalar* rhs, std::uint32_t count) noexcept {
    try {
        std::vector<Complex> t(n), xy(count);
        std::transform(row, row + n, t.begin(), [](Scalar x) { return unpack(x); });
        std::transform(rhs, rhs + count, xy.begin(), [](Scalar x) { return unpack(x); });
        if (!std::all_of(t.begin(), t.end(), finite) || !std::all_of(xy.begin(), xy.end(), finite))
            return "non-finite matrix or right-hand side";
        if (t[0].imag() != 0.0 || t[0].real() <= 0.0)
            return "the diagonal must be real and positive";

        HermitianToeplitz::Solver<double> solver;
        solver.solve(t, xy);
        if (!std::all_of(xy.begin(), xy.end(), finite))
            return "non-finite solution, check definiteness and conditioning";
        for (std::size_t i = 0; i < xy.size(); ++i)
            pack(rhs[i], xy[i]);
        return nullptr;
    } catch (const std::domain_error&) {
        return "matrix failed the Schur positive-definiteness check";
    } catch (const std::bad_alloc&) {
        return "unable to allocate solver workspace";
    } catch (...) {
        return "unexpected exception in the C++ solver";
    }
}
} // namespace

// Real symmetric inputs use the same solver with zero imaginary components.
extern "C" const char* behemoth_toeplitz_real(const double* row, std::uint32_t n,
                                             double* rhs, std::uint32_t count) noexcept {
    return solve(row, n, rhs, count);
}

// Complex Hermitian inputs retain the supplied upper-row phases.
extern "C" const char* behemoth_toeplitz_complex(const C64* row, std::uint32_t n,
                                                C64* rhs, std::uint32_t count) noexcept {
    return solve(row, n, rhs, count);
}
