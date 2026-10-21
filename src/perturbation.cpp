#include "perturbation.hpp"

#include <cmath>
#include <complex>

void computeReferenceOrbit(ReferenceOrbit& orbit, const BigFixed& cr, const BigFixed& ci,
                           int maxIter, int limbs) {
    orbit.cr = cr.withLimbs(limbs);
    orbit.ci = ci.withLimbs(limbs);
    orbit.maxIter = maxIter;
    orbit.z.clear();
    orbit.z.reserve(2 * (static_cast<size_t>(maxIter) + 1));

    BigFixed zr(0.0, limbs), zi(0.0, limbs);
    orbit.z.push_back(0.0);
    orbit.z.push_back(0.0);
    for (int n = 0; n < maxIter; ++n) {
        const BigFixed zr2 = zr * zr;
        const BigFixed zi2 = zi * zi;
        const BigFixed zri = zr * zi;
        zr = zr2 - zi2 + orbit.cr;
        zi = zri.doubled() + orbit.ci;

        const double dr = zr.toDouble(), di = zi.toDouble();
        orbit.z.push_back(dr);
        orbit.z.push_back(di);
        if (dr * dr + di * di > kBailout * kBailout) break;  // pixels rebase past the end
    }
}

SeriesApprox computeSeriesApprox(const ReferenceOrbit& orbit, double dmax, double pixelStep, int maxIter) {
    using C = std::complex<double>;
    SeriesApprox sa;
    sa.dmax = dmax;

    const uint32_t len = orbit.length();
    if (len < 3 || dmax <= 0.0) return sa;

    // Keep the dropped 5th-order term far below the per-pixel resolution of the
    // first-order term: |d| < 1e-3 * |a| * (pixelStep / dmax).
    const double rel = 1e-3 * pixelStep / dmax;

    C a{}, b{}, c{}, d{};
    // The kernel needs Z[skip + 1], and the series is only valid while no pixel
    // can have escaped: |Z_n| + |delta_n| < 2 guarantees that.
    const uint32_t limit = std::min<uint32_t>(len - 2, static_cast<uint32_t>(maxIter) - 1);
    for (uint32_t n = 0; n < limit; ++n) {
        const C Z(orbit.z[2 * n], orbit.z[2 * n + 1]);
        const C twoZ = 2.0 * Z;
        const C na = twoZ * a + dmax;
        const C nb = twoZ * b + a * a;
        const C nc = twoZ * c + 2.0 * a * b;
        const C nd = twoZ * d + 2.0 * a * c + b * b;

        const C Znext(orbit.z[2 * (n + 1)], orbit.z[2 * (n + 1) + 1]);
        const double bound = std::abs(na) + std::abs(nb) + std::abs(nc) + std::abs(nd);
        const bool finite = std::isfinite(bound);
        if (!finite || std::abs(nd) > rel * std::abs(na) || std::abs(Znext) + bound >= 2.0) break;

        a = na, b = nb, c = nc, d = nd;
        sa.skip = n + 1;
    }

    const C coeffs[4] = {a, b, c, d};
    for (int i = 0; i < 4; ++i) {
        sa.coeffs[2 * i] = coeffs[i].real();
        sa.coeffs[2 * i + 1] = coeffs[i].imag();
    }
    return sa;
}
