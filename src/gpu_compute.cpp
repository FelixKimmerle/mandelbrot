// Compiled as CUDA or HIP (see CMakeLists.txt).
#include "gpu_compute.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include "gpu_compat.hpp"

namespace {

constexpr double kBailoutSq = 256.0 * 256.0;  // large radius -> smooth escape values (see perturbation.hpp)

// Border tracing works on square tiles, subdivided from kTileStart down to kTileMin.
constexpr int kTileStart = 64;
constexpr int kTileMin = 8;
constexpr int kTileThreads = 64;

// Everything the per-cell iteration needs, passed by value to the kernels.
struct KernelParams {
    int gridW, gridH;
    double stepX, stepY;
    int maxIter;
    double originX, originY;
    // perturbation
    int perturbation;
    const double2* refOrbit;
    uint32_t refLength;
    double refDeltaX, refDeltaY;
    uint32_t seriesSkip;
    double2 seriesCoeffs[4];
    double seriesInvDmax;
};

// ---------------------------------------------------------------------------
// Per-cell iteration
// ---------------------------------------------------------------------------
__device__ inline float smoothValue(int n, double magSq) {
    const float logZn = 0.5f * logf(static_cast<float>(magSq));
    return static_cast<float>(n) + 1.0f - log2f(logZn / 0.69314718f);
}

// Plain double-precision iteration; good down to a view height of ~1e-13.
__device__ float iterateDirect(const KernelParams& p, int x, int y) {
    // Sample at cell centers so the field lines up with the nearest-filtered blit.
    const double cr = p.originX + (x + 0.5) * p.stepX;
    const double ci = p.originY - (y + 0.5) * p.stepY;

    double zr = 0.0, zi = 0.0, zr2 = 0.0, zi2 = 0.0;
    for (int n = 1; n <= p.maxIter; ++n) {
        zi = 2.0 * zr * zi + ci;
        zr = zr2 - zi2 + cr;
        zr2 = zr * zr;
        zi2 = zi * zi;
        if (zr2 + zi2 > kBailoutSq) return smoothValue(n, zr2 + zi2);
    }
    return -1.0f;  // interior marker, skipped by marching squares
}

// Perturbation around a high-precision reference orbit Z:
//   z_n = Z_m + delta_n,  delta_{n+1} = (2 Z_m + delta_n) delta_n + dc
// with Zhuoran's rebasing: whenever |z| < |delta| (or the reference runs out)
// continue from the start of the reference with delta = z. That avoids the
// classic perturbation glitches without needing secondary references.
__device__ float iteratePerturbation(const KernelParams& p, int x, int y) {
    const double dcr = p.refDeltaX + (x + 0.5) * p.stepX;
    const double dci = p.refDeltaY - (y + 0.5) * p.stepY;
    const double2* Z = p.refOrbit;

    double dr = 0.0, di = 0.0;
    int n = 0;
    uint32_t m = 0;
    if (p.seriesSkip > 0) {
        // delta_skip = u (a + u (b + u (c + u d))), u = dc / dmax
        const double ur = dcr * p.seriesInvDmax, ui = dci * p.seriesInvDmax;
        double sr = p.seriesCoeffs[3].x, si = p.seriesCoeffs[3].y;
        for (int k = 2; k >= 0; --k) {
            const double tr = sr * ur - si * ui, ti = sr * ui + si * ur;
            sr = tr + p.seriesCoeffs[k].x;
            si = ti + p.seriesCoeffs[k].y;
        }
        dr = sr * ur - si * ui;
        di = sr * ui + si * ur;
        n = static_cast<int>(p.seriesSkip);
        m = p.seriesSkip;
    }

    while (n < p.maxIter) {
        const double2 Zm = Z[m];
        const double tr = 2.0 * Zm.x + dr, ti = 2.0 * Zm.y + di;
        const double ndr = tr * dr - ti * di + dcr;
        const double ndi = tr * di + ti * dr + dci;
        dr = ndr;
        di = ndi;
        ++m;
        ++n;

        const double2 Zn = Z[m];
        const double zr = Zn.x + dr, zi = Zn.y + di;
        const double magSq = zr * zr + zi * zi;
        if (magSq > kBailoutSq) return smoothValue(n, magSq);
        if (magSq < dr * dr + di * di || m >= p.refLength - 1) {
            dr = zr;
            di = zi;
            m = 0;
        }
    }
    return -1.0f;
}

__device__ inline float iterateCell(const KernelParams& p, int x, int y) {
    return p.perturbation ? iteratePerturbation(p, x, y) : iterateDirect(p, x, y);
}

// Returns the field value, iterating the cell first if it is still unknown (NaN).
__device__ inline float ensureCell(const KernelParams& p, float* field, uint8_t* flags, int x, int y,
                                   uint32_t& computed) {
    const int idx = y * p.gridW + x;
    float v = field[idx];
    if (isnan(v)) {
        v = iterateCell(p, x, y);
        field[idx] = v;
        flags[idx] = gpu::kCellComputed;
        ++computed;
    }
    return v;
}

__device__ inline void addComputed(uint32_t* counter, uint32_t count) {
    if (count) atomicAdd(counter, count);
}

// ---------------------------------------------------------------------------
// Field update passes
// ---------------------------------------------------------------------------

// Starts the new field: cells still visible after a pan are shifted over from
// the previous frame (keeping their original source for the debug view),
// everything else is marked unknown (NaN).
__global__ void prepare_kernel(const float* __restrict__ prev, float* __restrict__ field,
                               const uint8_t* __restrict__ prevFlags, uint8_t* __restrict__ flags,
                               int gridW, int gridH, int reuse, int dx, int dy) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= gridW || y >= gridH) return;

    const int ox = x + dx, oy = y + dy;
    const int idx = y * gridW + x;
    if (reuse && ox >= 0 && ox < gridW && oy >= 0 && oy < gridH) {
        field[idx] = prev[oy * gridW + ox];
        flags[idx] = prevFlags[oy * gridW + ox] | gpu::kCellCarried;
    } else {
        field[idx] = __int_as_float(0x7fc00000);  // NaN: not computed yet
        flags[idx] = gpu::kCellComputed;
    }
}

// Brute force: iterate every unknown cell in rows [rowBegin, rowEnd).
__global__ void compute_rows_kernel(KernelParams p, float* __restrict__ field, uint8_t* __restrict__ flags,
                                    int rowBegin, int rowEnd, uint32_t* computedCounter) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = rowBegin + blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t computed = 0;
    if (x < p.gridW && y < rowEnd) ensureCell(p, field, flags, x, y, computed);
    addComputed(computedCounter, computed);
}

// Border tracing (Mariani-Silver on the GPU), one block per tile.
// The ring of the tile is iterated first. Because the filled Mandelbrot set
// (and every filled level set {|z_n| <= R}) has no holes, a tile whose whole
// ring is interior must be interior everywhere: it is filled without iterating.
// Otherwise the tile is split into 4 children for the next level, and at the
// smallest level the remaining cells are iterated directly.
// Only interior regions are filled: the smooth escape values vary inside
// escape bands, so filling those would break the contours.
// Tiles are anchored to the content (tileOriginX/Y may be negative), not to the
// window: after a pan the carried-over cells and the new strip share one tiling,
// so outlines iterated in earlier frames are reused instead of new slivers
// being cut along the window-fixed tile grid. Tiles are clipped to the rows
// [rowBegin, rowEnd) and the grid width; list entries hold unclipped corners.
__global__ void border_trace_kernel(KernelParams p, float* __restrict__ field, uint8_t* __restrict__ flags,
                                    int rowBegin, int rowEnd, int tileSize, int tilesX,
                                    int tileOriginX, int tileOriginY,
                                    const int2* __restrict__ inList, const uint32_t* __restrict__ inCount,
                                    int2* __restrict__ outList, uint32_t* __restrict__ outCount,
                                    int lastLevel, uint32_t* computedCounter) {
    __shared__ int ringInterior;
    int2 tile;
    if (inList) {
        if (blockIdx.x >= *inCount) return;
        tile = inList[blockIdx.x];
    } else {
        tile = make_int2(tileOriginX + static_cast<int>(blockIdx.x % tilesX) * tileSize,
                         tileOriginY + static_cast<int>(blockIdx.x / tilesX) * tileSize);
    }
    const int x0 = max(tile.x, 0), y0 = max(tile.y, rowBegin);
    const int x1 = min(tile.x + tileSize, p.gridW), y1 = min(tile.y + tileSize, rowEnd);
    if (x0 >= x1 || y0 >= y1) return;
    const int w = x1 - x0, h = y1 - y0;

    if (threadIdx.x == 0) ringInterior = 1;
    __syncthreads();

    uint32_t computed = 0;
    const bool thin = w <= 2 || h <= 2;  // the ring is the whole tile
    const int ringCount = thin ? w * h : 2 * w + 2 * (h - 2);
    for (int i = threadIdx.x; i < ringCount; i += blockDim.x) {
        int px, py;
        if (thin) {
            px = x0 + i % w;
            py = y0 + i / w;
        } else if (i < w) {
            px = x0 + i;
            py = y0;
        } else if (i < 2 * w) {
            px = x0 + (i - w);
            py = y1 - 1;
        } else {
            const int j = i - 2 * w;
            px = (j & 1) ? x1 - 1 : x0;
            py = y0 + 1 + (j >> 1);
        }
        if (ensureCell(p, field, flags, px, py, computed) >= 0.0f) ringInterior = 0;
    }
    __syncthreads();

    if (!thin) {
        const int innerW = w - 2, innerH = h - 2;
        if (ringInterior) {
            for (int i = threadIdx.x; i < innerW * innerH; i += blockDim.x) {
                const int idx = (y0 + 1 + i / innerW) * p.gridW + (x0 + 1 + i % innerW);
                if (isnan(field[idx])) {
                    field[idx] = -1.0f;
                    flags[idx] = gpu::kCellFilled;
                }
            }
        } else if (!lastLevel) {
            if (threadIdx.x < 4) {
                const int half = tileSize / 2;
                const int cx = tile.x + (threadIdx.x & 1) * half;
                const int cy = tile.y + (threadIdx.x >> 1) * half;
                if (cx < x1 && cx + half > x0 && cy < y1 && cy + half > y0) {
                    outList[atomicAdd(outCount, 1u)] = make_int2(cx, cy);
                }
            }
        } else {
            for (int i = threadIdx.x; i < innerW * innerH; i += blockDim.x) {
                ensureCell(p, field, flags, x0 + 1 + i % innerW, y0 + 1 + i / innerW, computed);
            }
        }
    }
    addComputed(computedCounter, computed);
}

// Symmetry: the set is mirror-symmetric about the real axis. With the grid
// snapped so that row y and row (mirrorSum - y) are exact mirror images, the
// unknown cells in rows [rowBegin, rowEnd) are copied instead of iterated.
__global__ void mirror_kernel(float* __restrict__ field, uint8_t* __restrict__ flags, int gridW,
                              int rowBegin, int rowEnd, int mirrorSum) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = rowBegin + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= gridW || y >= rowEnd) return;
    const int idx = y * gridW + x;
    if (!isnan(field[idx])) return;  // carried over from the last frame already
    field[idx] = field[(mirrorSum - y) * gridW + x];
    flags[idx] = gpu::kCellMirrored;
}

// ---------------------------------------------------------------------------
// Colour
// ---------------------------------------------------------------------------
__device__ uint32_t palette(float v) {
    // Cosine palette (iq), cyclic in the smooth iteration count.
    const float t = 0.035f * v;
    const float twoPi = 6.2831853f;
    float r = 0.5f + 0.5f * cosf(twoPi * (t + 0.00f));
    float g = 0.5f + 0.5f * cosf(twoPi * (t + 0.10f));
    float b = 0.5f + 0.5f * cosf(twoPi * (t + 0.20f));
    return packRGBA(static_cast<uint32_t>(r * 255.0f), static_cast<uint32_t>(g * 255.0f),
                    static_cast<uint32_t>(b * 255.0f), 255u);
}

__device__ uint32_t debugColor(float v, uint8_t flags, bool highlightNew) {
    // Grey-scale structure, tinted by how the value was originally obtained.
    const float l = v < 0.0f ? 0.15f : 0.35f + 0.25f * (0.5f + 0.5f * cosf(0.2f * v));
    float r = l, g = l, b = l;
    switch (flags & gpu::kCellSourceMask) {
        case gpu::kCellComputed: r += 0.45f; g += 0.35f; break;  // yellow: iterated
        case gpu::kCellFilled:   g += 0.45f; break;              // green: border tracing fill
        case gpu::kCellMirrored: r += 0.5f; b += 0.3f; break;    // magenta: symmetry
    }
    if (highlightNew && !(flags & gpu::kCellCarried)) {
        // While panning: the strip that scrolled in this frame, pulled towards cyan.
        r = 0.4f * fminf(r, 1.0f) + 0.6f * 0.2f;
        g = 0.4f * fminf(g, 1.0f) + 0.6f * 0.9f;
        b = 0.4f * fminf(b, 1.0f) + 0.6f * 1.0f;
    }
    return packRGBA(static_cast<uint32_t>(fminf(r, 1.0f) * 255.0f), static_cast<uint32_t>(fminf(g, 1.0f) * 255.0f),
                    static_cast<uint32_t>(fminf(b, 1.0f) * 255.0f), 255u);
}

__global__ void colorize_kernel(const float* __restrict__ field, const uint8_t* __restrict__ flags,
                                uint32_t* __restrict__ pixels, int count, int debug, int highlightNew) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float v = field[i];
    if (debug) {
        pixels[i] = debugColor(v, flags[i], highlightNew != 0);
    } else {
        pixels[i] = v < 0.0f ? packRGBA(0, 0, 0, 255) : palette(v);
    }
}

// ---------------------------------------------------------------------------
// Marching squares with asymptotic decider
//
// Corner / edge numbering (image space, y grows downwards):
//   v0 --e0-- v1
//   |          |
//   e3        e1
//   |          |
//   v3 --e2-- v2
// ---------------------------------------------------------------------------
__constant__ int c_numVertices[16] = {
    0, 2, 2, 2, 2, 4, 2, 2, 2, 2, 4, 2, 2, 2, 2, 0
};

__constant__ int c_edgeTable[16][4] = {
    {-1,-1,-1,-1}, {3,0,-1,-1}, {0,1,-1,-1}, {3,1,-1,-1},
    {1,2,-1,-1},   {-1,-1,-1,-1},{0,2,-1,-1}, {3,2,-1,-1},
    {2,3,-1,-1},   {0,2,-1,-1}, {-1,-1,-1,-1}, {1,2,-1,-1},
    {1,3,-1,-1},   {0,1,-1,-1}, {3,0,-1,-1}, {-1,-1,-1,-1}
};

__device__ float2 interpolateEdge(int edge, float x0, float y0, float dx, float dy,
                                  float v0, float v1, float v2, float v3, float iso) {
    float t;
    switch (edge) {
        case 0: t = (iso - v0) / (v1 - v0); return make_float2(x0 + t * dx, y0);
        case 1: t = (iso - v1) / (v2 - v1); return make_float2(x0 + dx, y0 + t * dy);
        case 2: t = (iso - v3) / (v2 - v3); return make_float2(x0 + t * dx, y0 + dy);
        case 3: t = (iso - v0) / (v3 - v0); return make_float2(x0, y0 + t * dy);
    }
    return make_float2(x0, y0);
}

// Samples sit at cell centres, so the outermost ones are half a cell inside the
// window. A ring of extra samples one cell outside the grid lets the contours
// run all the way to the window edge. Layout: top row (y = -1, x = -1..W),
// bottom row (y = H, x = -1..W), left column (x = -1, y = 0..H-1), right column.
__host__ __device__ inline int ringSize(int W, int H) { return 2 * (W + 2) + 2 * H; }

__device__ inline void ringCoord(int i, int W, int H, int& x, int& y) {
    if (i < W + 2) { x = i - 1; y = -1; return; }
    i -= W + 2;
    if (i < W + 2) { x = i - 1; y = H; return; }
    i -= W + 2;
    if (i < H) { x = -1; y = i; return; }
    x = W;
    y = i - H;
}

__device__ inline int ringIndex(int x, int y, int W, int H) {
    if (y < 0) return x + 1;
    if (y >= H) return (W + 2) + x + 1;
    if (x < 0) return 2 * (W + 2) + y;
    return 2 * (W + 2) + H + y;
}

__global__ void ring_kernel(KernelParams p, float* __restrict__ ring) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ringSize(p.gridW, p.gridH)) return;
    int x, y;
    ringCoord(i, p.gridW, p.gridH, x, y);
    ring[i] = iterateCell(p, x, y);  // cell-centre formula extends past the grid
}

// Each contour segment is drawn as one instance of a 4-vertex triangle strip
// (a quad expanded in the vertex shader), so the kernel counts instances.
__global__ void reset_draw_cmd_kernel(DrawIndirectCmd* cmd) {
    *cmd = DrawIndirectCmd{4u, 0u, 0u, 0u};
}

// One thread per contouring cell between four samples. The cells span the
// grid plus the outer ring: x, y in [-1, W-1] x [-1, H-1].
__global__ void marching_squares_kernel(const float* __restrict__ field, const float* __restrict__ ring,
                                        int gridW, int gridH, float isoValue, uint32_t color,
                                        LineVertex* __restrict__ outVertices,
                                        DrawIndirectCmd* __restrict__ indirectCmd,
                                        uint32_t maxSegments, float interiorValue) {
    int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x) - 1;
    int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y) - 1;
    if (x >= gridW || y >= gridH) return;

    // Interior cells (-1) did not escape within maxIter iterations, so their
    // escape count is at least maxIter: contour them with that value instead of
    // skipping the cell. Skipping would cut the isoline wherever it passes an
    // interior cell; this way every isoline stays closed (or leaves the window).
    auto load = [&](int sx, int sy) {
        const bool inside = sx >= 0 && sx < gridW && sy >= 0 && sy < gridH;
        const float v = inside ? field[sy * gridW + sx] : ring[ringIndex(sx, sy, gridW, gridH)];
        return v < 0.0f ? interiorValue : v;
    };
    const float v0 = load(x, y);
    const float v1 = load(x + 1, y);
    const float v2 = load(x + 1, y + 1);
    const float v3 = load(x, y + 1);

    int mask = 0;
    if (v0 >= isoValue) mask |= 1;
    if (v1 >= isoValue) mask |= 2;
    if (v2 >= isoValue) mask |= 4;
    if (v3 >= isoValue) mask |= 8;

    const int numVerts = c_numVertices[mask];
    if (numVerts == 0) return;

    int edges[4];
    if (mask == 5 || mask == 10) {
        // Asymptotic decider: value of the bilinear interpolant at its saddle point.
        // The denominator cannot vanish for ambiguous cases (both diagonals straddle iso).
        const float saddle = (v0 * v2 - v1 * v3) / (v0 + v2 - v1 - v3);
        const bool centerHigh = saddle >= isoValue;
        // Mask 5 (v0,v2 high): center high joins them -> cut off low corners v1, v3.
        // Mask 10 (v1,v3 high): center high joins them -> cut off low corners v0, v2.
        const bool cutCorners13 = (mask == 5) == centerHigh;
        if (cutCorners13) { edges[0] = 0; edges[1] = 1; edges[2] = 2; edges[3] = 3; }
        else              { edges[0] = 3; edges[1] = 0; edges[2] = 1; edges[3] = 2; }
    } else {
        edges[0] = c_edgeTable[mask][0];
        edges[1] = c_edgeTable[mask][1];
    }

    // The vertex buffer may be smaller than the worst case (large grids): keep
    // whatever segments fit and clamp the instance count afterwards.
    const uint32_t numSegs = static_cast<uint32_t>(numVerts / 2);
    const uint32_t baseSeg = atomicAdd(&indirectCmd->instanceCount, numSegs);
    if (baseSeg >= maxSegments) {
        atomicMin(&indirectCmd->instanceCount, maxSegments);
        return;
    }
    const uint32_t room = maxSegments - baseSeg;
    const uint32_t writableSegs = room < numSegs ? room : numSegs;
    if (writableSegs < numSegs) atomicMin(&indirectCmd->instanceCount, maxSegments);
    const uint32_t baseIdx = baseSeg * 2;
    const int writable = static_cast<int>(writableSegs * 2);

    // Grid point (x, y) sits at the center of pixel (x, y) in NDC.
    const float dx = 2.0f / gridW;
    const float dy = 2.0f / gridH;
    const float x0 = -1.0f + (x + 0.5f) * dx;
    const float y0 = -1.0f + (y + 0.5f) * dy;

    for (int i = 0; i < writable; ++i) {
        const float2 pos = interpolateEdge(edges[i], x0, y0, dx, dy, v0, v1, v2, v3, isoValue);
        outVertices[baseIdx + i] = LineVertex{pos.x, pos.y, color};
    }
}

}  // namespace

namespace gpu {

struct Compute::Impl {
    gpuStream_t stream = nullptr;
    struct ImportedBuffer {
        gpuExternalMemory_t memory;
        void* ptr;
    };
    std::vector<ImportedBuffer> buffers;
    gpuExternalSemaphore_t vulkanDone = nullptr;
    gpuExternalSemaphore_t computeDone = nullptr;

    // Escape-value field, double buffered so a pan can copy from last frame.
    float* field[2] = {nullptr, nullptr};
    int current = 0;
    uint8_t* flagBuffers[2] = {nullptr, nullptr};  // follow `current` like the field
    size_t cellCapacity = 0;

    // Border tracing work lists (tile corners) + their counters.
    int2* tileLists[2] = {nullptr, nullptr};
    size_t tileCapacity = 0;
    uint32_t* counters = nullptr;  // [0], [1]: tile list sizes, [2]: computed cells

    double2* refOrbit = nullptr;
    uint32_t refCapacity = 0;
    uint32_t refLength = 0;

    uint32_t* statsHost = nullptr;  // pinned, receives counters[2] after each frame

    // Samples just outside the grid, for contours up to the window edge.
    float* ring = nullptr;
    size_t ringCapacity = 0;
    bool ringValid = false;
};

Compute::Compute() : impl_(std::make_unique<Impl>()) {}

Compute::~Compute() { shutdown(); }

void Compute::shutdown() {
    Impl& s = *impl_;
    if (s.stream) GPU_CHECK(gpuStreamSynchronize(s.stream));
    // Teardown: errors are not actionable anymore, so they are ignored.
    for (float* f : s.field) if (f) (void)gpuFree(f);
    for (int2* l : s.tileLists) if (l) (void)gpuFree(l);
    if (s.ring) (void)gpuFree(s.ring);
    for (uint8_t* f : s.flagBuffers) if (f) (void)gpuFree(f);
    if (s.counters) (void)gpuFree(s.counters);
    if (s.refOrbit) (void)gpuFree(s.refOrbit);
    if (s.statsHost) (void)gpuFreeHost(s.statsHost);
    if (s.vulkanDone) (void)gpuDestroyExternalSemaphore(s.vulkanDone);
    if (s.computeDone) (void)gpuDestroyExternalSemaphore(s.computeDone);
    for (const auto& b : s.buffers) {
        (void)gpuFree(b.ptr);  // mapped pointers must be freed before the memory object
        (void)gpuDestroyExternalMemory(b.memory);
    }
    if (s.stream) (void)gpuStreamDestroy(s.stream);
    s = Impl{};
}

int Compute::findDeviceByUuid(const uint8_t uuid[16]) {
    int count = 0;
    if (gpuGetDeviceCount(&count) != gpuSuccess) return -1;
    for (int i = 0; i < count; ++i) {
        gpuDeviceProp_t prop{};
        if (gpuGetDeviceProperties(&prop, i) != gpuSuccess) continue;
        if (std::memcmp(prop.uuid.bytes, uuid, 16) == 0) return i;
    }
    return -1;
}

int Compute::findDeviceByPciBus(uint32_t domain, uint32_t bus, uint32_t device) {
    int count = 0;
    if (gpuGetDeviceCount(&count) != gpuSuccess) return -1;
    for (int i = 0; i < count; ++i) {
        gpuDeviceProp_t prop{};
        if (gpuGetDeviceProperties(&prop, i) != gpuSuccess) continue;
        if (static_cast<uint32_t>(prop.pciDomainID) == domain &&
            static_cast<uint32_t>(prop.pciBusID) == bus &&
            static_cast<uint32_t>(prop.pciDeviceID) == device)
            return i;
    }
    return -1;
}

void Compute::selectDevice(int device) {
    GPU_CHECK(gpuSetDevice(device));
    gpuDeviceProp_t prop{};
    GPU_CHECK(gpuGetDeviceProperties(&prop, device));
    std::printf("Compute device %d: %s (warp size %d)\n", device, prop.name, prop.warpSize);
    GPU_CHECK(gpuStreamCreate(&impl_->stream));
    GPU_CHECK(gpuMalloc(&impl_->counters, 4 * sizeof(uint32_t)));
    GPU_CHECK(gpuHostAlloc(reinterpret_cast<void**>(&impl_->statsHost), sizeof(uint32_t)));
    *impl_->statsHost = 0;
}

void* Compute::importBuffer(NativeHandle handle, uint64_t allocationSize, uint64_t bufferSize) {
    gpuExternalMemoryHandleDesc desc{};
#ifdef _WIN32
    desc.type = gpuExternalMemoryHandleTypeOpaqueWin32;
    desc.handle.win32.handle = handle;
#else
    desc.type = gpuExternalMemoryHandleTypeOpaqueFd;
    desc.handle.fd = handle;
#endif
    desc.size = allocationSize;
    desc.flags = gpuExternalMemoryDedicated;  // Vulkan side uses VkMemoryDedicatedAllocateInfo

    gpuExternalMemory_t mem = nullptr;
    GPU_CHECK(gpuImportExternalMemory(&mem, &desc));

    gpuExternalMemoryBufferDesc bufDesc{};
    bufDesc.offset = 0;
    bufDesc.size = bufferSize;
    void* ptr = nullptr;
    GPU_CHECK(gpuExternalMemoryGetMappedBuffer(&ptr, mem, &bufDesc));
    impl_->buffers.push_back({mem, ptr});
    return ptr;
}

void Compute::releaseBuffer(void* devicePtr) {
    auto& buffers = impl_->buffers;
    for (auto it = buffers.begin(); it != buffers.end(); ++it) {
        if (it->ptr != devicePtr) continue;
        GPU_CHECK(gpuStreamSynchronize(impl_->stream));
        GPU_CHECK(gpuFree(it->ptr));
        GPU_CHECK(gpuDestroyExternalMemory(it->memory));
        buffers.erase(it);
        return;
    }
}

static gpuExternalSemaphore_t importSemaphore(NativeHandle handle) {
    gpuExternalSemaphoreHandleDesc desc{};
#ifdef _WIN32
    desc.type = gpuExternalSemaphoreHandleTypeOpaqueWin32;
    desc.handle.win32.handle = handle;
#else
    desc.type = gpuExternalSemaphoreHandleTypeOpaqueFd;
    desc.handle.fd = handle;
#endif
    gpuExternalSemaphore_t sem = nullptr;
    GPU_CHECK(gpuImportExternalSemaphore(&sem, &desc));
    return sem;
}

void Compute::importSemaphores(NativeHandle vulkanDone, NativeHandle computeDone) {
    impl_->vulkanDone = importSemaphore(vulkanDone);
    impl_->computeDone = importSemaphore(computeDone);
}

void Compute::uploadReferenceOrbit(const double* z, uint32_t length) {
    Impl& s = *impl_;
    // Rare (only when the reference point changes): simply wait for frames
    // still reading the old orbit.
    GPU_CHECK(gpuStreamSynchronize(s.stream));
    if (length > s.refCapacity) {
        if (s.refOrbit) GPU_CHECK(gpuFree(s.refOrbit));
        GPU_CHECK(gpuMalloc(&s.refOrbit, length * sizeof(double2)));
        s.refCapacity = length;
    }
    GPU_CHECK(gpuMemcpy(s.refOrbit, z, length * sizeof(double2), gpuMemcpyHostToDevice));
    s.refLength = length;
}

uint32_t Compute::lastComputedCells() const {
    return impl_->statsHost ? *static_cast<volatile uint32_t*>(impl_->statsHost) : 0u;
}

void Compute::dispatch(const FrameParams& p, uint32_t* pixels, LineVertex* vertices,
                       uint32_t maxSegments, DrawIndirectCmd* drawCmd, bool waitForVulkan) {
    Impl& s = *impl_;
    const int W = static_cast<int>(p.gridW), H = static_cast<int>(p.gridH);

    const size_t cells = static_cast<size_t>(W) * H;
    // Smallest tiles covering the grid, plus a partial tile on every side (anchoring) and per row range.
    const size_t tiles = static_cast<size_t>((W + kTileMin - 1) / kTileMin + 2) * ((H + kTileMin - 1) / kTileMin + 4);
    const size_t ringCount = static_cast<size_t>(ringSize(W, H));
    if (cells > s.cellCapacity || tiles > s.tileCapacity || ringCount > s.ringCapacity) {
        GPU_CHECK(gpuStreamSynchronize(s.stream));
        if (ringCount > s.ringCapacity) {
            if (s.ring) GPU_CHECK(gpuFree(s.ring));
            GPU_CHECK(gpuMalloc(&s.ring, ringCount * sizeof(float)));
            s.ringCapacity = ringCount;
            s.ringValid = false;
        }
        if (cells > s.cellCapacity) {
            for (float*& f : s.field) {
                if (f) GPU_CHECK(gpuFree(f));
                GPU_CHECK(gpuMalloc(&f, cells * sizeof(float)));
            }
            for (uint8_t*& f : s.flagBuffers) {
                if (f) GPU_CHECK(gpuFree(f));
                GPU_CHECK(gpuMalloc(&f, cells));
            }
            s.cellCapacity = cells;
        }
        if (tiles > s.tileCapacity) {
            for (int2*& l : s.tileLists) {
                if (l) GPU_CHECK(gpuFree(l));
                GPU_CHECK(gpuMalloc(&l, tiles * sizeof(int2)));
            }
            s.tileCapacity = tiles;
        }
    }

    if (waitForVulkan && s.vulkanDone) {
        gpuExternalSemaphoreWaitParams waitParams{};
        GPU_CHECK(gpuWaitExternalSemaphoresAsync(&s.vulkanDone, &waitParams, 1, s.stream));
    }

    KernelParams kp{};
    kp.gridW = W;
    kp.gridH = H;
    kp.stepX = p.stepX;
    kp.stepY = p.stepY;
    kp.maxIter = p.maxIter;
    kp.originX = p.originX;
    kp.originY = p.originY;
    kp.perturbation = p.perturbation && s.refOrbit && s.refLength >= 2;
    kp.refOrbit = s.refOrbit;
    kp.refLength = s.refLength;
    kp.refDeltaX = p.refDeltaX;
    kp.refDeltaY = p.refDeltaY;
    kp.seriesSkip = std::min(p.seriesSkip, s.refLength >= 2 ? s.refLength - 2 : 0u);
    for (int i = 0; i < 4; ++i) kp.seriesCoeffs[i] = make_double2(p.seriesCoeffs[2 * i], p.seriesCoeffs[2 * i + 1]);
    kp.seriesInvDmax = p.seriesInvDmax;

    const dim3 block2d(16, 16);
    auto grid2d = [&](int w, int h) { return dim3((w + 15) / 16, (h + 15) / 16); };
    uint32_t* computedCounter = s.counters + 2;
    GPU_CHECK(gpuMemsetAsync(computedCounter, 0, sizeof(uint32_t), s.stream));

    // 1. New field: shift over what is still visible, the rest becomes unknown.
    const float* prev = s.field[s.current];
    const uint8_t* prevFlags = s.flagBuffers[s.current];
    s.current ^= 1;
    float* field = s.field[s.current];
    uint8_t* flags = s.flagBuffers[s.current];
    prepare_kernel<<<grid2d(W, H), block2d, 0, s.stream>>>(prev, field, prevFlags, flags, W, H,
                                                           p.reuse ? 1 : 0, p.reuseDx, p.reuseDy);

    if (p.computeNeeded) {
        // 2. Iterate the unknown cells of the rows that are not mirrored.
        for (int r = 0; r < p.computeRowCount; ++r) {
            const int rowBegin = p.computeRows[r].begin, rowEnd = p.computeRows[r].end;
            if (rowEnd <= rowBegin) continue;
            if (!p.borderTracing) {
                compute_rows_kernel<<<grid2d(W, rowEnd - rowBegin), block2d, 0, s.stream>>>(
                    kp, field, flags, rowBegin, rowEnd, computedCounter);
                continue;
            }
            // First content-anchored tile row at or above rowBegin (offsets are in (-64, 0]).
            const int originX = p.tileOffsetX;
            const int originY = p.tileOffsetY + (rowBegin - p.tileOffsetY) / kTileStart * kTileStart;
            const int tilesX = (W - originX + kTileStart - 1) / kTileStart;
            const int tilesY = (rowEnd - originY + kTileStart - 1) / kTileStart;
            size_t blocks = static_cast<size_t>(tilesX) * tilesY;
            const int2* inList = nullptr;
            const uint32_t* inCount = nullptr;
            int out = 0;
            for (int tileSize = kTileStart; tileSize >= kTileMin; tileSize /= 2) {
                const bool last = tileSize == kTileMin;
                GPU_CHECK(gpuMemsetAsync(s.counters + out, 0, sizeof(uint32_t), s.stream));
                border_trace_kernel<<<static_cast<unsigned>(blocks), kTileThreads, 0, s.stream>>>(
                    kp, field, flags, rowBegin, rowEnd, tileSize, tilesX, originX, originY, inList, inCount,
                    s.tileLists[out], s.counters + out, last ? 1 : 0, computedCounter);
                inList = s.tileLists[out];
                inCount = s.counters + out;
                out ^= 1;
                blocks = std::min(blocks * 4, s.tileCapacity);  // upper bound, extra blocks exit early
            }
        }
        // 3. Copy the mirrored rows.
        if (p.mirrorSum >= 0 && p.mirrored.end > p.mirrored.begin) {
            mirror_kernel<<<grid2d(W, p.mirrored.end - p.mirrored.begin), block2d, 0, s.stream>>>(
                field, flags, W, p.mirrored.begin, p.mirrored.end, p.mirrorSum);
        }
    }

    // 4. Colour + contours.
    colorize_kernel<<<static_cast<unsigned>((cells + 255) / 256), 256, 0, s.stream>>>(
        field, flags, pixels, static_cast<int>(cells), p.debugView ? 1 : 0, p.reuse ? 1 : 0);
    reset_draw_cmd_kernel<<<1, 1, 0, s.stream>>>(drawCmd);
    if (p.contours) {
        if (p.computeNeeded || !s.ringValid) {
            ring_kernel<<<static_cast<unsigned>((ringCount + 63) / 64), 64, 0, s.stream>>>(kp, s.ring);
            s.ringValid = true;
        }
        marching_squares_kernel<<<grid2d(W + 1, H + 1), block2d, 0, s.stream>>>(
            field, s.ring, W, H, p.isoValue, p.lineColor, vertices, drawCmd, maxSegments,
            static_cast<float>(p.maxIter));
    } else if (p.computeNeeded) {
        s.ringValid = false;  // the view changed while nobody kept the ring up to date
    }
    GPU_CHECK(gpuGetLastError());
    GPU_CHECK(gpuMemcpyAsync(s.statsHost, computedCounter, sizeof(uint32_t), gpuMemcpyDeviceToHost, s.stream));

    if (s.computeDone) {
        gpuExternalSemaphoreSignalParams signalParams{};
        GPU_CHECK(gpuSignalExternalSemaphoresAsync(&s.computeDone, &signalParams, 1, s.stream));
    }
}

void Compute::synchronize() {
    if (impl_->stream) GPU_CHECK(gpuStreamSynchronize(impl_->stream));
}

}  // namespace gpu
