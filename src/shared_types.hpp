#pragma once
// Types shared between the GPU kernels and the Vulkan host code.
// Layouts must match the Vulkan vertex input / VkDrawIndirectCommand.
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__HIP__)
    #define GPU_HD __host__ __device__
#else
    #define GPU_HD
#endif

struct LineVertex {
    float x, y;      // NDC
    uint32_t color;  // R8G8B8A8_UNORM (byte 0 = R)
};

struct DrawIndirectCmd {  // == VkDrawIndirectCommand
    uint32_t vertexCount;
    uint32_t instanceCount;
    uint32_t firstVertex;
    uint32_t firstInstance;
};

static_assert(sizeof(LineVertex) == 12, "LineVertex layout");
static_assert(sizeof(DrawIndirectCmd) == 16, "DrawIndirectCmd layout");

GPU_HD inline uint32_t packRGBA(uint32_t r, uint32_t g, uint32_t b, uint32_t a) {
    return r | (g << 8) | (b << 16) | (a << 24);
}
