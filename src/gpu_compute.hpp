#pragma once
// Plain C++ interface to the CUDA/HIP side. Safe to include from host-only
// translation units (no CUDA/HIP headers leak through).
#include <cstdint>
#include <memory>

#include "shared_types.hpp"

#ifndef GPU_EXTERNAL_SEMAPHORES
    #define GPU_EXTERNAL_SEMAPHORES 1
#endif

namespace gpu {

// OS handle exported from Vulkan.
// Linux: opaque file descriptor, ownership passes to the GPU runtime on a
//        successful import (do not close it).
// Windows: opaque NT HANDLE, the caller keeps ownership and must CloseHandle.
#ifdef _WIN32
using NativeHandle = void*;
#else
using NativeHandle = int;
#endif

// How a cell's value was originally obtained, shown by the debug view. The
// source survives when a cell is carried over into later frames (pan / still
// view); kCellCarried marks that it was not produced in the current frame.
enum CellSource : uint8_t {
    kCellComputed = 0,   // iterated
    kCellFilled = 1,     // border tracing: inside an all-interior rectangle
    kCellMirrored = 2,   // copied from its mirror row across the real axis
    kCellSourceMask = 0x3,
    kCellCarried = 0x80, // taken over from the previous frame
};

struct RowRange {
    int begin = 0, end = 0;  // [begin, end)
};

struct FrameParams {
    uint32_t gridW = 0, gridH = 0;
    double stepX = 0.0, stepY = 0.0;  // complex units per cell (stepY > 0 moves downwards)
    int maxIter = 256;

    // --- Direct double-precision iteration
    double originX = 0.0, originY = 0.0;  // complex coordinate of the grid's top-left corner

    // --- Perturbation (reference orbit uploaded with uploadReferenceOrbit())
    bool perturbation = false;
    double refDeltaX = 0.0, refDeltaY = 0.0;  // grid top-left corner minus c_ref
    uint32_t seriesSkip = 0;                  // iterations skipped via series approximation
    double seriesCoeffs[8]{};                 // a, b, c, d as (re, im)
    double seriesInvDmax = 0.0;

    // --- Incremental update
    bool computeNeeded = true;     // false: field is fully valid already (only recolour/contour)
    bool reuse = false;            // copy cells from the previous frame's field
    int reuseDx = 0, reuseDy = 0;  // new cell (x, y) == old cell (x + dx, y + dy)

    // --- Symmetry: rows in `mirrored` copy row (mirrorSum - y); `computeRows` are iterated
    RowRange computeRows[2];
    int computeRowCount = 1;
    RowRange mirrored;
    int mirrorSum = -1;

    bool borderTracing = true;
    // Border-tracing tile grid anchored to the content: grid coordinate of a
    // tile corner, in (-64, 0]. Follows the cells when the view pans.
    int tileOffsetX = 0, tileOffsetY = 0;

    // --- Display
    float isoValue = 10.0f;
    uint32_t lineColor = 0;
    bool contours = true;
    bool debugView = false;
};

class Compute {
public:
    Compute();
    ~Compute();
    Compute(const Compute&) = delete;
    Compute& operator=(const Compute&) = delete;

    // Index of the CUDA/HIP device with the given UUID, or -1.
    static int findDeviceByUuid(const uint8_t uuid[16]);

    // Fallback for drivers whose Vulkan UUID differs from the compute runtime's
    // (e.g. Mesa RADV vs. ROCm). Returns the device index or -1.
    static int findDeviceByPciBus(uint32_t domain, uint32_t bus, uint32_t device);

    void selectDevice(int device);

    // Imports a dedicated, exported Vulkan allocation and returns the mapped device pointer.
    void* importBuffer(NativeHandle handle, uint64_t allocationSize, uint64_t bufferSize);

    // Waits for outstanding work and drops an imported buffer. Call before the
    // Vulkan side frees the memory.
    void releaseBuffer(void* devicePtr);

    // vulkanDone: signaled by Vulkan once it stopped reading the shared buffers.
    // computeDone: signaled by the GPU runtime once a frame has been written.
    void importSemaphores(NativeHandle vulkanDone, NativeHandle computeDone);

    // Interleaved (re, im) doubles, Z_0 .. Z_{length-1}.
    void uploadReferenceOrbit(const double* z, uint32_t length);

    // `vertices` holds pairs of LineVertex (one pair per segment), room for
    // maxSegments segments; drawCmd receives {4, segmentCount, 0, 0}.
    // Enqueues one frame asynchronously: [wait vulkanDone] -> field update ->
    // colour -> marching squares -> [signal computeDone]. Never blocks the CPU.
    // Without imported semaphores the caller must order work itself (see synchronize()).
    void dispatch(const FrameParams& params, uint32_t* pixels, LineVertex* vertices,
                  uint32_t maxSegments, DrawIndirectCmd* drawCmd, bool waitForVulkan);

    // Number of cells iterated by a recent frame (read asynchronously, may lag a frame).
    uint32_t lastComputedCells() const;

    void synchronize();

    // Waits for outstanding work and releases all imported objects. Call
    // before freeing the Vulkan memory/semaphores they alias. Idempotent.
    void shutdown();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace gpu
