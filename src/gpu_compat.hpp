#pragma once
// Bridges the CUDA and HIP runtime APIs (including external memory/semaphore
// interop). Only include from translation units built by nvcc / hip-clang.
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__HIP__) || defined(__HIPCC__)
    #include <hip/hip_runtime.h>
    #define gpuSuccess hipSuccess
    #define gpuError_t hipError_t
    #define gpuGetErrorString hipGetErrorString
    #define gpuGetLastError hipGetLastError
    #define gpuDeviceProp_t hipDeviceProp_t
    #define gpuGetDeviceProperties hipGetDeviceProperties
    #define gpuGetDeviceCount hipGetDeviceCount
    #define gpuSetDevice hipSetDevice
    #define gpuMalloc hipMalloc
    #define gpuFree hipFree
    #define gpuMemcpy hipMemcpy
    #define gpuMemcpyHostToDevice hipMemcpyHostToDevice
    #define gpuMemcpyDeviceToHost hipMemcpyDeviceToHost
    #define gpuDeviceSynchronize hipDeviceSynchronize
    #define gpuStream_t hipStream_t
    #define gpuStreamCreate hipStreamCreate
    #define gpuStreamDestroy hipStreamDestroy
    #define gpuStreamSynchronize hipStreamSynchronize
    #define gpuMemsetAsync hipMemsetAsync
    #define gpuMemcpyAsync hipMemcpyAsync
    #define gpuHostAlloc(ptr, size) hipHostMalloc(ptr, size, hipHostMallocDefault)
    #define gpuFreeHost hipHostFree

    #define gpuExternalMemory_t hipExternalMemory_t
    #define gpuExternalMemoryHandleDesc hipExternalMemoryHandleDesc
    #define gpuExternalMemoryBufferDesc hipExternalMemoryBufferDesc
    #define gpuExternalMemoryHandleTypeOpaqueFd hipExternalMemoryHandleTypeOpaqueFd
    #define gpuExternalMemoryHandleTypeOpaqueWin32 hipExternalMemoryHandleTypeOpaqueWin32
    #define gpuExternalMemoryDedicated hipExternalMemoryDedicated
    #define gpuImportExternalMemory hipImportExternalMemory
    #define gpuExternalMemoryGetMappedBuffer hipExternalMemoryGetMappedBuffer
    #define gpuDestroyExternalMemory hipDestroyExternalMemory

    #define gpuExternalSemaphore_t hipExternalSemaphore_t
    #define gpuExternalSemaphoreHandleDesc hipExternalSemaphoreHandleDesc
    #define gpuExternalSemaphoreWaitParams hipExternalSemaphoreWaitParams
    #define gpuExternalSemaphoreSignalParams hipExternalSemaphoreSignalParams
    #define gpuExternalSemaphoreHandleTypeOpaqueFd hipExternalSemaphoreHandleTypeOpaqueFd
    #define gpuExternalSemaphoreHandleTypeOpaqueWin32 hipExternalSemaphoreHandleTypeOpaqueWin32
    #define gpuImportExternalSemaphore hipImportExternalSemaphore
    #define gpuWaitExternalSemaphoresAsync hipWaitExternalSemaphoresAsync
    #define gpuSignalExternalSemaphoresAsync hipSignalExternalSemaphoresAsync
    #define gpuDestroyExternalSemaphore hipDestroyExternalSemaphore

#elif defined(__CUDACC__)
    #include <cuda_runtime.h>
    #define gpuSuccess cudaSuccess
    #define gpuError_t cudaError_t
    #define gpuGetErrorString cudaGetErrorString
    #define gpuGetLastError cudaGetLastError
    #define gpuDeviceProp_t cudaDeviceProp
    #define gpuGetDeviceProperties cudaGetDeviceProperties
    #define gpuGetDeviceCount cudaGetDeviceCount
    #define gpuSetDevice cudaSetDevice
    #define gpuMalloc cudaMalloc
    #define gpuFree cudaFree
    #define gpuMemcpy cudaMemcpy
    #define gpuMemcpyHostToDevice cudaMemcpyHostToDevice
    #define gpuMemcpyDeviceToHost cudaMemcpyDeviceToHost
    #define gpuDeviceSynchronize cudaDeviceSynchronize
    #define gpuStream_t cudaStream_t
    #define gpuStreamCreate cudaStreamCreate
    #define gpuStreamDestroy cudaStreamDestroy
    #define gpuStreamSynchronize cudaStreamSynchronize
    #define gpuMemsetAsync cudaMemsetAsync
    #define gpuMemcpyAsync cudaMemcpyAsync
    #define gpuHostAlloc(ptr, size) cudaMallocHost(ptr, size)
    #define gpuFreeHost cudaFreeHost

    #define gpuExternalMemory_t cudaExternalMemory_t
    #define gpuExternalMemoryHandleDesc cudaExternalMemoryHandleDesc
    #define gpuExternalMemoryBufferDesc cudaExternalMemoryBufferDesc
    #define gpuExternalMemoryHandleTypeOpaqueFd cudaExternalMemoryHandleTypeOpaqueFd
    #define gpuExternalMemoryHandleTypeOpaqueWin32 cudaExternalMemoryHandleTypeOpaqueWin32
    #define gpuExternalMemoryDedicated cudaExternalMemoryDedicated
    #define gpuImportExternalMemory cudaImportExternalMemory
    #define gpuExternalMemoryGetMappedBuffer cudaExternalMemoryGetMappedBuffer
    #define gpuDestroyExternalMemory cudaDestroyExternalMemory

    #define gpuExternalSemaphore_t cudaExternalSemaphore_t
    #define gpuExternalSemaphoreHandleDesc cudaExternalSemaphoreHandleDesc
    #define gpuExternalSemaphoreWaitParams cudaExternalSemaphoreWaitParams
    #define gpuExternalSemaphoreSignalParams cudaExternalSemaphoreSignalParams
    #define gpuExternalSemaphoreHandleTypeOpaqueFd cudaExternalSemaphoreHandleTypeOpaqueFd
    #define gpuExternalSemaphoreHandleTypeOpaqueWin32 cudaExternalSemaphoreHandleTypeOpaqueWin32
    #define gpuImportExternalSemaphore cudaImportExternalSemaphore
    #define gpuWaitExternalSemaphoresAsync cudaWaitExternalSemaphoresAsync
    #define gpuSignalExternalSemaphoresAsync cudaSignalExternalSemaphoresAsync
    #define gpuDestroyExternalSemaphore cudaDestroyExternalSemaphore
#else
    #error "gpu_compat.hpp must be compiled as CUDA or HIP"
#endif

#define GPU_CHECK(call)                                                         \
    do {                                                                        \
        gpuError_t err = call;                                                  \
        if (err != gpuSuccess) {                                                \
            fprintf(stderr, "GPU Error at %s:%d -> %s\n", __FILE__, __LINE__,   \
                    gpuGetErrorString(err));                                    \
            std::exit(EXIT_FAILURE);                                            \
        }                                                                       \
    } while (0)
