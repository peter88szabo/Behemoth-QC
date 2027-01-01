// Behemoth's C ABI for the bundled libecpint scalar operator (atomic units).
// Exceptions are converted to error strings; none may unwind across Rust FFI.
#include <libecpint/ecpint.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

extern "C" {
struct BehemothShell {
    double center[3];
    int angular;
    std::size_t atom, count;
    const double *exponents, *coefficients;
};
struct BehemothEcpTerm { int power, angular; double exponent, coefficient; };
struct BehemothEcp {
    double center[3];
    std::size_t atom, count;
    const BehemothEcpTerm *terms;
};

// Calculate the complete Cartesian ECP correction, excluding -Z_eff/r.
// Gaussian coefficients already contain primitive normalization for x^L;
// Rust supplies component rescaling and its own Cartesian order afterwards.
// ECP radial powers follow Gaussian/Q-Chem n: c*r^(n-2)*exp(-a*r^2).
// For deriv=1 return [atom,xyz,AO,AO] derivatives, accumulating Gaussian-centre
// and ECP-centre motion separately even when their atoms coincide.
int behemoth_ecp_compute(std::size_t nshell, const BehemothShell *raw_shells,
                        std::size_t necp, const BehemothEcp *raw_ecps,
                        std::size_t natom, std::size_t nao, int deriv,
                        double *output, char *error, std::size_t error_size) noexcept {
    try {
        if (deriv < 0 || deriv > 2) throw std::invalid_argument("ECP derivative order must be 0, 1 or 2");
        std::vector<libecpint::GaussianShell> shells;
        std::vector<std::size_t> offsets;
        int max_l = 0, max_u = 0;
        std::size_t offset = 0;
        for (std::size_t i = 0; i < nshell; ++i) {
            const auto &s = raw_shells[i];
            if (s.atom >= natom || s.angular < 0 || s.angular + deriv > LIBECPINT_MAX_L)
                throw std::invalid_argument("ECP Gaussian shell atom/angular momentum out of range");
            shells.emplace_back(std::array<double,3>{s.center[0],s.center[1],s.center[2]}, s.angular);
            for (std::size_t p = 0; p < s.count; ++p) shells.back().addPrim(s.exponents[p], s.coefficients[p]);
            offsets.push_back(offset);
            offset += shells.back().ncartesian();
            max_l = std::max(max_l, s.angular);
        }
        if (offset != nao) throw std::invalid_argument("ECP Cartesian shell dimensions disagree");
        std::vector<libecpint::ECP> ecps;
        for (std::size_t c = 0; c < necp; ++c) {
            const auto &u = raw_ecps[c];
            if (u.atom >= natom) throw std::invalid_argument("ECP centre atom out of range");
            ecps.emplace_back(u.center);
            for (std::size_t p = 0; p < u.count; ++p) {
                const auto &v = u.terms[p];
                ecps.back().addPrimitive(v.power, v.angular, v.exponent, v.coefficient, false);
            }
            ecps.back().sort();
            max_u = std::max(max_u, ecps.back().getL());
        }
        const std::size_t coordinates = 3*natom;
        const std::size_t planes = deriv == 0 ? 1 : (deriv == 1 ? coordinates : coordinates*coordinates);
        if (nao && (nao > std::numeric_limits<std::size_t>::max()/nao ||
                     planes > std::numeric_limits<std::size_t>::max()/(nao*nao)))
            throw std::invalid_argument("ECP output dimensions overflow");
        std::fill(output, output + planes*nao*nao, 0.0);
        libecpint::ECPIntegral engine(max_l, max_u, deriv, 1e-14);
        for (std::size_t c = 0; c < necp; ++c) {
            for (std::size_t a = 0; a < nshell; ++a) {
                for (std::size_t b = 0; b <= a; ++b) {
                    // Copy upper shell blocks to their transposes. Within a
                    // diagonal shell block each returned component is used once.
                    auto accumulate = [&](const libecpint::TwoIndex<double>& values, std::size_t plane) {
                        for (int i = 0; i < shells[a].ncartesian(); ++i)
                            for (int j = 0; j < shells[b].ncartesian(); ++j) {
                                const std::size_t mu = offsets[a]+i, nu = offsets[b]+j;
                                double v = values(i,j);
                                if (!std::isfinite(v)) throw std::runtime_error("Nonfinite ECP integral");
                                output[(plane*nao+mu)*nao+nu] += v;
                                if (a != b) output[(plane*nao+nu)*nao+mu] += v;
                            }
                    };
                    if (deriv == 0) {
                        libecpint::TwoIndex<double> values;
                        engine.compute_shell_pair(ecps[c],shells[a],shells[b],values);
                        accumulate(values,0);
                    } else if (deriv == 1) {
                        std::array<libecpint::TwoIndex<double>,9> values;
                        engine.compute_shell_pair_derivative(ecps[c],shells[a],shells[b],values);
                        for (std::size_t axis = 0; axis < 3; ++axis) {
                            accumulate(values[axis],3*raw_shells[a].atom+axis);
                            accumulate(values[3+axis],3*raw_shells[b].atom+axis);
                            accumulate(values[6+axis],3*raw_ecps[c].atom+axis);
                        }
                    } else {
                        // Libecpint packs AA,AB,AC,BB,BC,CC. Same-role blocks
                        // have six Cartesian pairs; mixed roles have nine.
                        // Mapping both role orientations is essential when two
                        // roles belong to the same atom: mixed diagonal terms
                        // then contribute twice to its nuclear Hessian.
                        std::array<libecpint::TwoIndex<double>,45> values;
                        engine.compute_shell_pair_second_derivative(ecps[c],shells[a],shells[b],values);
                        const std::size_t owners[3]={raw_shells[a].atom,raw_shells[b].atom,raw_ecps[c].atom};
                        std::size_t p=0;
                        for (int u=0;u<3;++u) for (int v=u;v<3;++v)
                            for (int q=0;q<3;++q) for (int t=(u==v?q:0);t<3;++t) {
                                const std::size_t x=3*owners[u]+q, y=3*owners[v]+t;
                                accumulate(values[p],x*coordinates+y);
                                if (u!=v || q!=t) accumulate(values[p],y*coordinates+x);
                                ++p;
                            }
                    }
                }
            }
        }
        return 0;
    } catch (const std::exception &exception) {
        if (error_size) std::snprintf(error,error_size,"%s",exception.what());
    } catch (...) {
        if (error_size) std::snprintf(error,error_size,"Unknown exception in libecpint");
    }
    return 1;
}
}
