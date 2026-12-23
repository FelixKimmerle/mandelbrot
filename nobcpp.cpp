// Build script of mandelbrot (https://github.com/FelixKimmerle/nobcpp):
//
//     c++ -std=c++20 -o nobcpp nobcpp.cpp     once, it rebuilds itself afterwards
//     ./nobcpp release run                    build and start build/release/gpu_app
//     ./nobcpp release run -- --debug         arguments for the app go after --
//     ./nobcpp run                            debug build, with the Vulkan validation layer
//
// Options of this script (./nobcpp help lists them):
//     --gpu=auto|hip|cuda          auto: HIP if ROCm is installed, else CUDA
//     --gpu-arch=gfx1201|sm_61     several are possible: --gpu-arch=sm_61,sm_86
//     --external-semaphores        sync GPU and Vulkan through shared semaphores, off for
//     --no-external-semaphores     HIP on Linux and on otherwise
#include "nobcpp.hpp"

#include <cstdlib>
#include <filesystem>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace
{
    namespace fs = std::filesystem;

    // Root of a GPU toolkit: from the environment variables, else the usual install places.
    // Empty if it isn't installed.
    fs::path find_toolkit(const std::vector<const char*>& envs, const std::vector<const char*>& places,
                          const std::string& compiler)
    {
        std::vector<fs::path> candidates;
        for (const char* env : envs)
        {
            if (const char* value = std::getenv(env); value && *value)
            {
                candidates.push_back(value);
            }
        }
        candidates.insert(candidates.end(), places.begin(), places.end());
        for (const fs::path& root : candidates)
        {
            if (fs::exists(root / "bin" / compiler) || fs::exists(root / "bin" / (compiler + ".exe")))
            {
                return root;
            }
        }
        return {};
    }

    std::vector<std::string> split(const std::string& list, char separator)
    {
        std::vector<std::string> parts;
        std::istringstream stream(list);
        for (std::string part; std::getline(stream, part, separator);)
        {
            if (!part.empty())
            {
                parts.push_back(part);
            }
        }
        return parts;
    }

    nob::Language hip_language(const fs::path& rocm, const std::string& archs)
    {
        std::vector<std::string> flags = {"-x", "hip"};
        for (const std::string& arch : split(archs, ','))
        {
            flags.push_back("--offload-arch=" + arch);
        }
        return {.extensions = {".cu"}, .compiler = {(rocm / "bin/hipcc").string()}, .flags = flags};
    }

    nob::Language cuda_language(const fs::path& cuda, const std::string& archs)
    {
        std::vector<std::string> flags;
        for (const std::string& arch : split(archs, ','))
        {
            // PTX and machine code, the PTX lets newer GPUs run it too
            const std::string number = arch.starts_with("sm_") ? arch.substr(3) : arch;
            flags.push_back("--generate-code=arch=compute_" + number + ",code=[compute_" + number + ",sm_" + number + "]");
        }
        // nvcc rejects host compilers newer than it knows, CUDAHOSTCXX names an older one.
        std::vector<std::string> compiler = {(cuda / "bin/nvcc").string()};
        if (const char* host = std::getenv("CUDAHOSTCXX"); host && *host)
        {
            compiler.insert(compiler.end(), {"-ccbin", host});
        }
        return {.extensions = {".cu"}, .compiler = compiler, .flags = flags};
    }
} // namespace

int main(int argc, char** argv)
{
    nob::rebuild_self(__FILE__, argc, argv, {"nobcpp.hpp"});

    nob::Build b(argc, argv);
    b.flags.std = 20;
    b.flags.warnings = nob::Warnings::Extra;

    // ------------------------------------------------------------------ GPU toolkit
    const fs::path rocm = find_toolkit({"ROCM_PATH", "HIP_PATH"}, {"/opt/rocm"}, "hipcc");
    const fs::path cuda = find_toolkit({"CUDA_PATH", "CUDA_HOME"}, {"/usr/local/cuda", "/opt/cuda"}, "nvcc");

    std::string gpu = b.option("gpu", "auto", "GPU backend: auto, hip or cuda");
    if (gpu == "auto")
    {
        gpu = rocm.empty() ? "cuda" : "hip";
    }
    if (gpu != "hip" && gpu != "cuda")
    {
        nob::console().error("--gpu=" + gpu + ": expected auto, hip or cuda");
        return 1;
    }
    const bool hip = gpu == "hip";
    const fs::path toolkit = hip ? rocm : cuda;

    std::string arch = b.option("gpu-arch", "", "GPU architectures, separated by commas (default: gfx1201 or sm_61)");
    if (arch.empty())
    {
        arch = hip ? "gfx1201" : "sm_61"; // CUDA 13 dropped Pascal, sm_61 needs CUDA 12.x
    }

    // ROCm on Linux (<= 7.2) doesn't implement hipImportExternalSemaphore yet (it asserts),
    // the app then waits on the CPU instead.
    const bool external_semaphores = b.flag("external-semaphores", !hip || nob::target_windows,
                                            "sync GPU compute and Vulkan through shared semaphores");
    if (toolkit.empty())
    {
        nob::console().warning(hip ? "ROCm/HIP not found: install rocm-hip-sdk or set ROCM_PATH"
                                   : "no GPU toolkit found: install ROCm (or set ROCM_PATH) or CUDA (or set CUDA_PATH)");
    }

    // ------------------------------------------------------------------ GPU compute library
    // The only file for hipcc / nvcc. The app stays plain C++, so SDL, Vulkan and Windows
    // headers never pass through the device compiler.
    b.add_language(hip ? hip_language(toolkit, arch) : cuda_language(toolkit, arch));
    auto compute = b.static_lib("gpu_compute");
    compute->add_source("src/gpu_compute.cu");
    compute->include_dir("src");
    compute->define(std::string("GPU_EXTERNAL_SEMAPHORES=") + (external_semaphores ? "1" : "0"), /*is_public=*/true);
    compute->flags.opt = nob::Opt::O3; // the kernels are always optimized, without -g
    compute->flags.debug_info = false;

    const fs::path lib_dir = toolkit / (hip || !fs::exists(toolkit / "lib64") ? "lib" : "lib64");
    compute->public_flags.link_flags.push_back("-L" + lib_dir.string());
    compute->public_flags.link_flags.push_back("-Wl,-rpath," + lib_dir.string());
    compute->link_lib(hip ? "amdhip64" : "cudart");

    // ------------------------------------------------------------------ Vulkan and SDL3
    std::string glslc = "glslc";
    std::shared_ptr<nob::Target> vulkan;
    if (b.has_pkg_config("vulkan"))
    {
        vulkan = b.pkg_config("vulkan");
    }
    else
    {
        // Windows: the installer of the Vulkan SDK sets VULKAN_SDK.
        vulkan = b.header_lib("vulkan_loader");
        const char* sdk_env = std::getenv("VULKAN_SDK");
        if (const fs::path sdk = sdk_env ? sdk_env : ""; nob::target_windows && !sdk.empty())
        {
            glslc = (sdk / "Bin" / "glslc.exe").string();
            vulkan->system_include_dir(sdk / "Include");
            vulkan->link_lib((sdk / "Lib" / "vulkan-1.lib").string());
        }
        else
        {
            vulkan->link_lib("vulkan");
        }
    }

    auto sdl = b.cmake(b.fetch("SDL3", {.git = "https://github.com/libsdl-org/SDL", .ref = "release-3.4.18"}),
                       {.targets = {"SDL3::SDL3-static"},
                        .options = {"SDL_SHARED=OFF", "SDL_STATIC=ON", "SDL_TEST_LIBRARY=OFF", "SDL_EXAMPLES=OFF"}});

    // ------------------------------------------------------------------ Application
    auto app = b.executable("gpu_app");
    app->add_source("src/main.cpp").add_source("src/perturbation.cpp");
    app->link(compute).link(vulkan).link(sdl);
    app->flags.compile_flags.push_back("-Wno-missing-field-initializers"); // Vulkan's structs

    // Shaders: compiled to SPIR-V and embedded as C initializer lists.
    const fs::path shader_dir = b.output_dir() / "shaders";
    for (const std::string name : {"line.vert", "line.frag"})
    {
        const std::string shader = "shaders/" + name;
        const fs::path spirv = shader_dir / (name + ".spv.inc");
        app->add_command({glslc, "--target-env=vulkan1.3", "-mfmt=c", "-o", spirv.string(), shader}, {shader}, {spirv});
    }
    app->include_dir(shader_dir, /*is_public=*/false);

    return b.run();
}
