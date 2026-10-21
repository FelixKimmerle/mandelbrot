cmake_minimum_required(VERSION 3.24)
project(MandelbrotGPU LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ---------------------------------------------------------------------------
# GPU backend selection: AUTO picks HIP when a ROCm / HIP SDK install is found
# (/opt/rocm on Linux, %HIP_PATH% on Windows), otherwise CUDA.
# ---------------------------------------------------------------------------
set(GPU_BACKEND "AUTO" CACHE STRING "GPU compute backend: AUTO, HIP or CUDA")
set_property(CACHE GPU_BACKEND PROPERTY STRINGS AUTO HIP CUDA)

if(DEFINED ENV{ROCM_PATH})
    set(_rocm_root "$ENV{ROCM_PATH}")
elseif(DEFINED ENV{HIP_PATH})
    set(_rocm_root "$ENV{HIP_PATH}")
elseif(EXISTS "/opt/rocm")
    set(_rocm_root "/opt/rocm")
endif()

if(GPU_BACKEND STREQUAL "AUTO")
    if(_rocm_root)
        set(GPU_BACKEND "HIP")
    else()
        set(GPU_BACKEND "CUDA")
    endif()
endif()

# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------
find_package(Vulkan REQUIRED COMPONENTS glslc)

include(FetchContent)
set(SDL_SHARED OFF CACHE BOOL "" FORCE)
set(SDL_STATIC ON CACHE BOOL "" FORCE)
set(SDL_TEST_LIBRARY OFF CACHE BOOL "" FORCE)
set(SDL_EXAMPLES OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    SDL3
    GIT_REPOSITORY https://github.com/libsdl-org/SDL.git
    GIT_TAG        release-3.4.18
    GIT_SHALLOW    TRUE
    SYSTEM
)
FetchContent_MakeAvailable(SDL3)

# ---------------------------------------------------------------------------
# Shaders: compiled to SPIR-V and embedded as C initializer lists
# ---------------------------------------------------------------------------
set(SHADER_SOURCES
    ${CMAKE_SOURCE_DIR}/shaders/line.vert
    ${CMAKE_SOURCE_DIR}/shaders/line.frag
)
set(SHADER_OUT_DIR ${CMAKE_BINARY_DIR}/shaders)
file(MAKE_DIRECTORY ${SHADER_OUT_DIR})
set(SHADER_OUTPUTS)
foreach(shader ${SHADER_SOURCES})
    get_filename_component(name ${shader} NAME)
    set(out ${SHADER_OUT_DIR}/${name}.spv.inc)
    add_custom_command(
        OUTPUT  ${out}
        COMMAND Vulkan::glslc --target-env=vulkan1.3 -mfmt=c -o ${out} ${shader}
        DEPENDS ${shader}
        COMMENT "Compiling shader ${name}"
        VERBATIM
    )
    list(APPEND SHADER_OUTPUTS ${out})
endforeach()
add_custom_target(shaders DEPENDS ${SHADER_OUTPUTS})

# ---------------------------------------------------------------------------
# GPU compute library (the only translation unit built by nvcc / hip-clang).
# main.cpp stays plain C++ so SDL/Vulkan/Windows headers never pass through
# the device compiler.
# ---------------------------------------------------------------------------
set(GPU_SOURCES src/gpu_compute.cpp)

if(GPU_BACKEND STREQUAL "HIP")
    set(GPU_ARCH "gfx1201" CACHE STRING "HIP offload architecture(s)")
    message(STATUS "Targeting AMD ROCm/HIP (${GPU_ARCH}) from ${_rocm_root}")
    list(APPEND CMAKE_PREFIX_PATH "${_rocm_root}")

    if(NOT DEFINED CMAKE_HIP_COMPILER)
        if(WIN32)
            set(_hip_clang "${_rocm_root}/bin/clang++.exe")
        else()
            set(_hip_clang "${_rocm_root}/lib/llvm/bin/clang++")
        endif()
        if(EXISTS "${_hip_clang}")
            set(CMAKE_HIP_COMPILER "${_hip_clang}")
        endif()
    endif()
    # Arch ships clang under /opt/rocm/lib/llvm, from where it guesses the ROCm
    # root wrongly (/opt/rocm/lib) and fails to link -lamdhip64. Be explicit.
    set(CMAKE_HIP_FLAGS_INIT "--rocm-path=${_rocm_root}")
    if(NOT DEFINED CMAKE_HIP_COMPILER_ROCM_ROOT)
        set(CMAKE_HIP_COMPILER_ROCM_ROOT "${_rocm_root}")
    endif()
    set(CMAKE_HIP_ARCHITECTURES ${GPU_ARCH})
    set(CMAKE_HIP_STANDARD 20)
    enable_language(HIP)
    find_package(hip REQUIRED)

    set_source_files_properties(${GPU_SOURCES} PROPERTIES LANGUAGE HIP)
    add_library(gpu_compute STATIC ${GPU_SOURCES})
    target_link_libraries(gpu_compute PUBLIC hip::host)
elseif(GPU_BACKEND STREQUAL "CUDA")
    # CUDA 13 dropped Pascal; sm_61 needs a CUDA 12.x toolkit.
    set(GPU_ARCH "61" CACHE STRING "CUDA architecture(s)")
    message(STATUS "Targeting NVIDIA CUDA (sm_${GPU_ARCH})")
    set(CMAKE_CUDA_ARCHITECTURES ${GPU_ARCH})
    set(CMAKE_CUDA_STANDARD 20)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)

    set_source_files_properties(${GPU_SOURCES} PROPERTIES LANGUAGE CUDA)
    add_library(gpu_compute STATIC ${GPU_SOURCES})
    target_link_libraries(gpu_compute PUBLIC CUDA::cudart)
else()
    message(FATAL_ERROR "Unknown GPU_BACKEND '${GPU_BACKEND}' (expected AUTO, HIP or CUDA)")
endif()
target_include_directories(gpu_compute PUBLIC src)

# Async GPU<->Vulkan sync through exported binary semaphores. ROCm on Linux
# (<= 7.2) does not implement hipImportExternalSemaphore yet (it asserts), so
# that configuration falls back to CPU-side fence/stream synchronization.
if(GPU_BACKEND STREQUAL "HIP" AND NOT WIN32)
    set(_ext_sem_default OFF)
else()
    set(_ext_sem_default ON)
endif()
option(GPU_EXTERNAL_SEMAPHORES "Use Vulkan external semaphores for GPU sync" ${_ext_sem_default})
message(STATUS "External semaphores: ${GPU_EXTERNAL_SEMAPHORES}")
target_compile_definitions(gpu_compute PUBLIC GPU_EXTERNAL_SEMAPHORES=$<BOOL:${GPU_EXTERNAL_SEMAPHORES}>)

# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------
add_executable(gpu_app src/main.cpp src/perturbation.cpp)
add_dependencies(gpu_app shaders)
target_include_directories(gpu_app PRIVATE ${SHADER_OUT_DIR})
target_link_libraries(gpu_app PRIVATE gpu_compute Vulkan::Vulkan SDL3::SDL3)

if(MSVC)
    target_compile_options(gpu_app PRIVATE /W4 /utf-8)
else()
    target_compile_options(gpu_app PRIVATE -Wall -Wextra -Wno-missing-field-initializers)
endif()
