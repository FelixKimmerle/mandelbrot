#pragma once
// Host side of perturbation rendering: a high-precision reference orbit and
// the series approximation that lets every pixel skip its first iterations.
#include <cstdint>
#include <vector>

#include "bigfixed.hpp"

constexpr double kBailout = 256.0;  // shared with the GPU kernels (smooth colouring)

struct ReferenceOrbit {
    BigFixed cr, ci;          // reference point c_ref
    std::vector<double> z;    // Z_0 = 0, Z_1 = c_ref, ... interleaved (re, im), as double
    int maxIter = 0;          // iteration limit the orbit was computed for
    double scale = 0.0;       // view height when it was computed

    uint32_t length() const { return static_cast<uint32_t>(z.size() / 2); }
};

// Iterates Z_{n+1} = Z_n^2 + c_ref in fixed point until escape or maxIter.
void computeReferenceOrbit(ReferenceOrbit& orbit, const BigFixed& cr, const BigFixed& ci,
                           int maxIter, int limbs);

// delta_n ~= a u + b u^2 + c u^3 + d u^4 with u = dc / dmax, |u| <= 1. Scaling by
// dmax keeps the coefficients in double range at any zoom depth.
struct SeriesApprox {
    uint32_t skip = 0;     // iterations every pixel can skip (0 = disabled)
    double coeffs[8]{};    // a, b, c, d as (re, im) pairs
    double dmax = 1.0;
};

// pixelStep: grid cell size; the truncation error is kept well below what
// separates neighbouring pixels at the skipped-to iteration.
SeriesApprox computeSeriesApprox(const ReferenceOrbit& orbit, double dmax, double pixelStep, int maxIter);
