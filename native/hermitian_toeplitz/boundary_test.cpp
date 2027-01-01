// Standalone Linux bridge check. Run with a 64 MiB virtual-memory limit
// and UndefinedBehaviorSanitizer enabled.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

extern "C" const char* behemoth_toeplitz_real(const double*, std::uint32_t,
                                             double*, std::uint32_t) noexcept;

// Two independent RHS for a positive definite dimensionless tridiagonal
// matrix. At n=131073 the inputs fit, but the 120 MiB arena cannot fit.
// Check the return value, unchanged inputs and a subsequent successful call.
int main() {
    for (std::uint32_t n : {3u, 5u, 17u, 33u, 257u, 8193u, 131073u, 129u}) {
        std::vector<double> a(n), b(n * 2);
        a[0] = 1;
        a[1] = -0.15;
        for (std::uint32_t i = 0; i < 2 * n; ++i)
            b[i] = std::cos(double(i) / n);
        const auto original = b;
        const char* error = behemoth_toeplitz_real(a.data(), n, b.data(), b.size());
        if (n == 131073) {
            if (!error || std::strcmp(error, "unable to allocate solver workspace") ||
                b != original)
                return 1;
            std::cout << n << " " << error << " (expected), preserved both RHS\n";
            continue;
        }
        if (error) return 2;
        double worst = 0;
        for (std::uint32_t i = 0; i < 2 * n; ++i) {
            double d = b[i] - original[i];
            if (i % n > 0) d -= 0.15 * b[i - 1];
            if (i % n + 1 < n) d -= 0.15 * b[i + 1];
            if (!std::isfinite(d)) return 3;
            worst = std::max(worst, std::abs(d));
        }
        if (worst > 1e-10) return 4;
        std::cout << n << " max residual " << worst << "\n";
    }
}
