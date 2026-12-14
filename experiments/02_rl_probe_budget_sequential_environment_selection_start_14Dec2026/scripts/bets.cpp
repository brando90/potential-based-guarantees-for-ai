// Invert two one-sided finite-population betting tests. Each row is one
// permutation of one bounded coordinate, with no observations shared across arms.
#include <algorithm>

namespace {
double lower_bound(const double* x, int N, int n, double critical) {
    // For each candidate total v, capital is a decreasing function of v.
    // The midpoints have strictly positive remaining candidate mass.
    // At a singular endpoint keep the feasible endpoint (conservative).
    double before[256], numerator[256];
    double seen = 0;
    for (int j = 0; j < n; ++j) {
        before[j] = seen;
        numerator[j] = 0.35 * x[j] * (N-j);
        seen += x[j];
    }
    double lo = seen, hi = seen + (N-n);
    if (n == N) return seen/N;
    // Return the OUTER endpoint, resolution <= 2^-16 in normalized units.
    for (int it = 0; it < 16; ++it) {
        const double v = 0.5*(lo+hi);
        double capital = 1;
        for (int j = 0; j < n; ++j)
            capital *= 0.65 + numerator[j]/(v-before[j]);
        if (capital > critical*(1+1e-9)) lo = v;
        else hi = v;
    }
    return std::max(0.0, lo/N - 1e-12);
}
}

extern "C" void bounds(const double* rows, int count, int N, int n,
                       double critical, double* output) {
    for (int r=0; r<count; ++r) {
        const double* x = rows + r*N;
        double opposite[256];
        for (int j=0; j<n; ++j) opposite[j] = 1-x[j];
        output[2*r] = lower_bound(x, N, n, critical);
        output[2*r+1] = 1 - lower_bound(opposite, N, n, critical);
    }
}
