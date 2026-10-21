// SDL3 + Vulkan host application. Plain C++: all CUDA/HIP work lives behind gpu_compute.hpp.
#ifdef _WIN32
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
    #include <vulkan/vulkan.h>
    #include <vulkan/vulkan_win32.h>
#else
    #include <vulkan/vulkan.h>
#endif

#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>
#include <SDL3/SDL_vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <vector>

#include "gpu_compute.hpp"
#include "perturbation.hpp"

namespace {

const uint32_t kLineVertSpv[] =
#include "line.vert.spv.inc"
;
const uint32_t kLineFragSpv[] =
#include "line.frag.spv.inc"
;

#ifdef _WIN32
constexpr VkExternalMemoryHandleTypeFlagBits kMemHandleType =
    VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
constexpr VkExternalSemaphoreHandleTypeFlagBits kSemHandleType =
    VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
const char* const kExternalMemoryExt = VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME;
const char* const kExternalSemaphoreExt = VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME;
#else
constexpr VkExternalMemoryHandleTypeFlagBits kMemHandleType =
    VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
constexpr VkExternalSemaphoreHandleTypeFlagBits kSemHandleType =
    VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
const char* const kExternalMemoryExt = VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME;
const char* const kExternalSemaphoreExt = VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME;
#endif

constexpr bool kExternalSemaphores = GPU_EXTERNAL_SEMAPHORES;

constexpr VkFormat kGridFormat = VK_FORMAT_R8G8B8A8_UNORM;  // matches packRGBA()

// Worst-case contour storage grows with the grid (48 bytes per cell), which
// gets large at full resolution. Real isolines touch only a small fraction of
// cells, so cap the buffer; the kernel clamps the draw count if it ever fills.
constexpr uint32_t kMaxSegmentCapacity = 4u << 20;  // 96 MiB

// Contours are drawn as screen-space quads (not Vulkan lines), so any width works.
constexpr float kContourLineWidth = 2.0f;  // pixels

struct LinePushConstants {  // matches line.vert
    float viewportW, viewportH;
    float halfWidth;
};

#define VK_CHECK(call)                                                              \
    do {                                                                            \
        VkResult res_ = (call);                                                     \
        if (res_ != VK_SUCCESS) {                                                   \
            std::fprintf(stderr, "Vulkan error %d at %s:%d: %s\n", static_cast<int>(res_), \
                         __FILE__, __LINE__, #call);                                \
            std::exit(EXIT_FAILURE);                                                \
        }                                                                           \
    } while (0)

[[noreturn]] void fatal(const char* msg) {
    std::fprintf(stderr, "Fatal: %s\n", msg);
    std::exit(EXIT_FAILURE);
}

struct SharedBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* devicePtr = nullptr;  // same memory, as seen by CUDA/HIP
};

// Perturbation kicks in (Auto mode) below this view height, where plain
// double iteration starts to show pixelation.
constexpr double kAutoPerturbationScale = 1e-10;
constexpr double kMinScale = 1e-280;  // deltas are doubles: stay clear of underflow
constexpr double kMaxScale = 8.0;

struct View {
    BigFixed centerX{-0.6}, centerY{0.0};  // arbitrary precision for deep zooms
    double scale = 2.6;                    // visible height in the complex plane
    int maxIter = 256;
    float isoValue = 10.0f;
    bool contours = false;  // isolines (marching squares) are skipped entirely when off
};

enum class PerturbationMode { Auto, Off, On };

// Plotting optimizations, each toggleable at runtime to compare.
struct Options {
    bool symmetry = true;       // mirror rows across the real axis
    bool reuse = true;          // keep cells that stay visible while panning
    bool borderTracing = true;  // fill all-interior rectangles without iterating
    bool series = true;         // series approximation (perturbation only)
    PerturbationMode perturbation = PerturbationMode::Auto;
    bool debugView = false;     // colour cells by how they were obtained
};

// Low-res mode: size of one grid cell in screen pixels (Ctrl + wheel changes it).
constexpr int kDefaultCellPx = 10;
constexpr int kMaxCellPx = 256;

struct LaunchSettings {
    uint32_t gridW = 128, gridH = 128;  // fixed low-res grid (only with fixedGrid)
    bool fixedGrid = false;             // grid size given on the command line
    int cellPx = kDefaultCellPx;
    bool fullRes = true;
    View view;
    Options options;
    double panX = 0.0, panY = 0.0;  // automatic pan, window pixels per frame
    double zoom = 1.0;              // automatic zoom factor per frame (< 1 zooms in)
    int frames = 0;                 // quit after this many frames (0 = run until closed)
    bool stats = false;             // print the status line to stdout
};

// What the field on the GPU currently holds, to decide what can be reused.
struct FieldCache {
    bool valid = false;
    BigFixed originX, originY;
    double stepX = 0.0, stepY = 0.0;
    uint32_t gridW = 0, gridH = 0;
    int maxIter = 0;
    bool perturbation = false;
    int64_t cellX = 0, cellY = 0;  // absolute cell index of grid cell (0, 0) since the last fresh frame
};

// Grid coordinate in (-period, 0] where a period-aligned tile starts, given
// the absolute cell index of grid cell 0: (cell + x) % period == 0.
static int tileOffset(int64_t cell, int period) {
    return -static_cast<int>(((cell % period) + period) % period);
}

class App {
public:
    explicit App(const LaunchSettings& s)
        : lowResW_(s.gridW), lowResH_(s.gridH), gridW_(s.gridW), gridH_(s.gridH), fixedGrid_(s.fixedGrid),
          cellPx_(s.cellPx), fullRes_(s.fullRes),
          view_(s.view), options_(s.options), settings_(s) {}
    ~App() { cleanup(); }

    void init();
    void run();

private:
    // Setup
    void createInstance();
    void pickPhysicalDevice();
    void createDevice();
    void createSwapchain();
    void destroySwapchain();
    void recreateSwapchain();
    void createGridImage();
    void createGridResources();
    void destroyGridResources();
    void syncGridSize();
    void desiredGridSize(uint32_t& w, uint32_t& h) const;
    void stepCellSize(int steps);
    void createSyncObjects();
    void createPipeline();
    void createFrameResources();
    void cleanup();

    SharedBuffer createSharedBuffer(VkDeviceSize size, VkBufferUsageFlags usage);
    VkSemaphore createExportableSemaphore(gpu::NativeHandle& handleOut);
    uint32_t findMemoryType(uint32_t typeBits, VkMemoryPropertyFlags props) const;

    // Per frame
    bool handleEvent(const SDL_Event& e);
    void drawFrame();
    void planFrame(gpu::FrameParams& params);
    void ensureReferenceOrbit(double aspect);
    void recordCommandBuffer(VkCommandBuffer cmd, uint32_t imageIndex);
    void updateTitle(double fps);
    void applyAutoMotion();

    uint32_t lowResW_, lowResH_;  // fixed low-res grid size (command line)
    uint32_t gridW_, gridH_;      // current compute grid
    bool fixedGrid_ = false;      // low-res uses lowResW_ x lowResH_ instead of cellPx_
    int cellPx_ = kDefaultCellPx; // low-res cell size in screen pixels
    double cellWheel_ = 0.0;      // fractional Ctrl+wheel steps (touchpads)
    bool fullRes_ = false;        // grid follows the swapchain extent (1:1 pixels)
    View view_;
    Options options_;
    LaunchSettings settings_;
    FieldCache cache_;
    ReferenceOrbit reference_;
    bool referenceValid_ = false;
    bool lastPerturbation_ = false;
    uint32_t lastSeriesSkip_ = 0;
    bool dragging_ = false;

    SDL_Window* window_ = nullptr;
    VkInstance instance_ = VK_NULL_HANDLE;
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    uint32_t queueFamily_ = 0;
    VkQueue queue_ = VK_NULL_HANDLE;
    bool validation_ = false;

#ifdef _WIN32
    PFN_vkGetMemoryWin32HandleKHR pfnGetMemoryHandle_ = nullptr;
    PFN_vkGetSemaphoreWin32HandleKHR pfnGetSemaphoreHandle_ = nullptr;
#else
    PFN_vkGetMemoryFdKHR pfnGetMemoryHandle_ = nullptr;
    PFN_vkGetSemaphoreFdKHR pfnGetSemaphoreHandle_ = nullptr;
#endif

    // Swapchain
    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    VkFormat swapchainFormat_ = VK_FORMAT_UNDEFINED;
    VkExtent2D swapchainExtent_{};
    std::vector<VkImage> swapchainImages_;
    std::vector<VkImageView> swapchainViews_;
    std::vector<VkSemaphore> renderFinished_;  // per swapchain image
    bool swapchainDirty_ = false;

    // Intermediate image at grid resolution, blitted to the swapchain
    VkImage gridImage_ = VK_NULL_HANDLE;
    VkDeviceMemory gridMemory_ = VK_NULL_HANDLE;

    // Interop
    gpu::Compute compute_;
    SharedBuffer pixelBuffer_, vertexBuffer_, indirectBuffer_;
    uint32_t maxSegments_ = 0;
    VkSemaphore vulkanDone_ = VK_NULL_HANDLE;   // Vulkan -> GPU runtime
    VkSemaphore computeDone_ = VK_NULL_HANDLE;  // GPU runtime -> Vulkan
    bool vulkanDonePending_ = false;            // vulkanDone signaled but not yet waited on

    // Pipeline
    VkPipelineLayout pipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline linePipeline_ = VK_NULL_HANDLE;

    // Frame
    VkCommandPool commandPool_ = VK_NULL_HANDLE;
    VkCommandBuffer commandBuffer_ = VK_NULL_HANDLE;
    VkSemaphore imageAvailable_ = VK_NULL_HANDLE;
    VkFence inFlight_ = VK_NULL_HANDLE;
};

// ---------------------------------------------------------------------------
// Setup
// ---------------------------------------------------------------------------
void App::init() {
    if (!SDL_Init(SDL_INIT_VIDEO)) fatal(SDL_GetError());
    window_ = SDL_CreateWindow("Mandelbrot GPU", 1280, 800,
                               SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE |
                                   SDL_WINDOW_HIGH_PIXEL_DENSITY);
    if (!window_) fatal(SDL_GetError());

    createInstance();
    if (!SDL_Vulkan_CreateSurface(window_, instance_, nullptr, &surface_)) fatal(SDL_GetError());
    pickPhysicalDevice();
    createDevice();
    createSwapchain();
    desiredGridSize(gridW_, gridH_);
    createGridResources();
    createSyncObjects();
    createPipeline();
    createFrameResources();
}

void App::createInstance() {
    Uint32 sdlExtCount = 0;
    const char* const* sdlExts = SDL_Vulkan_GetInstanceExtensions(&sdlExtCount);
    if (!sdlExts) fatal(SDL_GetError());
    std::vector<const char*> extensions(sdlExts, sdlExts + sdlExtCount);

    std::vector<const char*> layers;
#ifndef NDEBUG
    uint32_t layerCount = 0;
    vkEnumerateInstanceLayerProperties(&layerCount, nullptr);
    std::vector<VkLayerProperties> available(layerCount);
    vkEnumerateInstanceLayerProperties(&layerCount, available.data());
    for (const auto& l : available) {
        if (std::strcmp(l.layerName, "VK_LAYER_KHRONOS_validation") == 0) {
            layers.push_back("VK_LAYER_KHRONOS_validation");
            validation_ = true;
        }
    }
#endif

    VkApplicationInfo appInfo{
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "Mandelbrot GPU",
        .applicationVersion = VK_MAKE_VERSION(1, 0, 0),
        .pEngineName = "none",
        .engineVersion = VK_MAKE_VERSION(1, 0, 0),
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ci{
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &appInfo,
        .enabledLayerCount = static_cast<uint32_t>(layers.size()),
        .ppEnabledLayerNames = layers.data(),
        .enabledExtensionCount = static_cast<uint32_t>(extensions.size()),
        .ppEnabledExtensionNames = extensions.data(),
    };
    VK_CHECK(vkCreateInstance(&ci, nullptr, &instance_));
    if (validation_) std::printf("Vulkan validation layer enabled\n");
}

static bool hasDeviceExtensions(VkPhysicalDevice dev, const std::vector<const char*>& required) {
    uint32_t count = 0;
    vkEnumerateDeviceExtensionProperties(dev, nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> exts(count);
    vkEnumerateDeviceExtensionProperties(dev, nullptr, &count, exts.data());
    for (const char* name : required) {
        bool found = std::any_of(exts.begin(), exts.end(), [&](const VkExtensionProperties& e) {
            return std::strcmp(e.extensionName, name) == 0;
        });
        if (!found) return false;
    }
    return true;
}

void App::pickPhysicalDevice() {
    uint32_t count = 0;
    vkEnumeratePhysicalDevices(instance_, &count, nullptr);
    std::vector<VkPhysicalDevice> devices(count);
    vkEnumeratePhysicalDevices(instance_, &count, devices.data());

    std::vector<const char*> required = {VK_KHR_SWAPCHAIN_EXTENSION_NAME, kExternalMemoryExt};
    if (kExternalSemaphores) required.push_back(kExternalSemaphoreExt);

    for (VkPhysicalDevice dev : devices) {
        const bool hasPciInfo = hasDeviceExtensions(dev, {VK_EXT_PCI_BUS_INFO_EXTENSION_NAME});
        VkPhysicalDevicePCIBusInfoPropertiesEXT pciProps{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
        VkPhysicalDeviceIDProperties idProps{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES,
                                             .pNext = hasPciInfo ? &pciProps : nullptr};
        VkPhysicalDeviceProperties2 props{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                                          .pNext = &idProps};
        vkGetPhysicalDeviceProperties2(dev, &props);
        const char* name = props.properties.deviceName;

        if (props.properties.apiVersion < VK_API_VERSION_1_3) continue;
        if (!hasDeviceExtensions(dev, required)) continue;

        // The Vulkan device must be the very same GPU the compute runtime uses.
        // UUIDs match on NVIDIA; Mesa RADV and ROCm disagree, so fall back to the PCI address.
        int computeDevice = gpu::Compute::findDeviceByUuid(idProps.deviceUUID);
        if (computeDevice < 0 && hasPciInfo) {
            computeDevice = gpu::Compute::findDeviceByPciBus(pciProps.pciDomain, pciProps.pciBus,
                                                             pciProps.pciDevice);
        }
        if (computeDevice < 0) {
            std::printf("Skipping %s (no matching CUDA/HIP device)\n", name);
            continue;
        }

        uint32_t qfCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(dev, &qfCount, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qfCount);
        vkGetPhysicalDeviceQueueFamilyProperties(dev, &qfCount, qfs.data());
        for (uint32_t i = 0; i < qfCount; ++i) {
            VkBool32 present = VK_FALSE;
            vkGetPhysicalDeviceSurfaceSupportKHR(dev, i, surface_, &present);
            if ((qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && present) {
                physical_ = dev;
                queueFamily_ = i;
                std::printf("Vulkan device: %s\n", name);
                compute_.selectDevice(computeDevice);
                return;
            }
        }
    }
    fatal("no Vulkan 1.3 device with external memory/semaphore support matches a CUDA/HIP device");
}

void App::createDevice() {
    const float priority = 1.0f;
    VkDeviceQueueCreateInfo qci{
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = queueFamily_,
        .queueCount = 1,
        .pQueuePriorities = &priority,
    };
    VkPhysicalDeviceVulkan13Features f13{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .synchronization2 = VK_TRUE,
        .dynamicRendering = VK_TRUE,
    };
    std::vector<const char*> exts = {VK_KHR_SWAPCHAIN_EXTENSION_NAME, kExternalMemoryExt};
    if (kExternalSemaphores) exts.push_back(kExternalSemaphoreExt);
    VkDeviceCreateInfo ci{
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &f13,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = static_cast<uint32_t>(exts.size()),
        .ppEnabledExtensionNames = exts.data(),
    };
    VK_CHECK(vkCreateDevice(physical_, &ci, nullptr, &device_));
    vkGetDeviceQueue(device_, queueFamily_, 0, &queue_);

#ifdef _WIN32
    pfnGetMemoryHandle_ = reinterpret_cast<PFN_vkGetMemoryWin32HandleKHR>(
        vkGetDeviceProcAddr(device_, "vkGetMemoryWin32HandleKHR"));
    pfnGetSemaphoreHandle_ = reinterpret_cast<PFN_vkGetSemaphoreWin32HandleKHR>(
        vkGetDeviceProcAddr(device_, "vkGetSemaphoreWin32HandleKHR"));
#else
    pfnGetMemoryHandle_ =
        reinterpret_cast<PFN_vkGetMemoryFdKHR>(vkGetDeviceProcAddr(device_, "vkGetMemoryFdKHR"));
    pfnGetSemaphoreHandle_ = reinterpret_cast<PFN_vkGetSemaphoreFdKHR>(
        vkGetDeviceProcAddr(device_, "vkGetSemaphoreFdKHR"));
#endif
    if (!pfnGetMemoryHandle_ || (kExternalSemaphores && !pfnGetSemaphoreHandle_)) fatal("external handle export functions missing");
}

uint32_t App::findMemoryType(uint32_t typeBits, VkMemoryPropertyFlags props) const {
    VkPhysicalDeviceMemoryProperties mem;
    vkGetPhysicalDeviceMemoryProperties(physical_, &mem);
    for (uint32_t i = 0; i < mem.memoryTypeCount; ++i) {
        if ((typeBits & (1u << i)) && (mem.memoryTypes[i].propertyFlags & props) == props) return i;
    }
    fatal("no suitable memory type");
}

void App::createSwapchain() {
    VkSurfaceCapabilitiesKHR caps;
    VK_CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical_, surface_, &caps));
    if (!(caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT))
        fatal("swapchain images cannot be blit targets");

    uint32_t formatCount = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(physical_, surface_, &formatCount, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(formatCount);
    vkGetPhysicalDeviceSurfaceFormatsKHR(physical_, surface_, &formatCount, formats.data());
    // Prefer UNORM: the palette is authored in sRGB already and a blit into an
    // SRGB image would encode it a second time.
    VkSurfaceFormatKHR chosen = formats[0];
    for (const auto& f : formats) {
        if ((f.format == VK_FORMAT_B8G8R8A8_UNORM || f.format == VK_FORMAT_R8G8B8A8_UNORM) &&
            f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            chosen = f;
            break;
        }
    }

    int w = 0, h = 0;
    SDL_GetWindowSizeInPixels(window_, &w, &h);
    VkExtent2D extent = caps.currentExtent;
    if (extent.width == UINT32_MAX) {
        extent.width = std::clamp(static_cast<uint32_t>(w), caps.minImageExtent.width, caps.maxImageExtent.width);
        extent.height = std::clamp(static_cast<uint32_t>(h), caps.minImageExtent.height, caps.maxImageExtent.height);
    }

    uint32_t imageCount = caps.minImageCount + 1;
    if (caps.maxImageCount > 0) imageCount = std::min(imageCount, caps.maxImageCount);

    VkSwapchainKHR old = swapchain_;
    VkSwapchainCreateInfoKHR ci{
        .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
        .surface = surface_,
        .minImageCount = imageCount,
        .imageFormat = chosen.format,
        .imageColorSpace = chosen.colorSpace,
        .imageExtent = extent,
        .imageArrayLayers = 1,
        .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .preTransform = caps.currentTransform,
        .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
        .presentMode = VK_PRESENT_MODE_FIFO_KHR,
        .clipped = VK_TRUE,
        .oldSwapchain = old,
    };
    VK_CHECK(vkCreateSwapchainKHR(device_, &ci, nullptr, &swapchain_));
    if (old) vkDestroySwapchainKHR(device_, old, nullptr);

    if (swapchainFormat_ != VK_FORMAT_UNDEFINED && swapchainFormat_ != chosen.format)
        fatal("swapchain format changed on recreation");
    swapchainFormat_ = chosen.format;
    swapchainExtent_ = extent;

    uint32_t count = 0;
    vkGetSwapchainImagesKHR(device_, swapchain_, &count, nullptr);
    swapchainImages_.resize(count);
    vkGetSwapchainImagesKHR(device_, swapchain_, &count, swapchainImages_.data());

    swapchainViews_.resize(count);
    renderFinished_.resize(count);
    for (uint32_t i = 0; i < count; ++i) {
        VkImageViewCreateInfo vci{
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = swapchainImages_[i],
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = swapchainFormat_,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
        };
        VK_CHECK(vkCreateImageView(device_, &vci, nullptr, &swapchainViews_[i]));
        VkSemaphoreCreateInfo sci{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VK_CHECK(vkCreateSemaphore(device_, &sci, nullptr, &renderFinished_[i]));
    }
}

void App::destroySwapchain() {
    for (auto v : swapchainViews_) vkDestroyImageView(device_, v, nullptr);
    for (auto s : renderFinished_) vkDestroySemaphore(device_, s, nullptr);
    swapchainViews_.clear();
    renderFinished_.clear();
    swapchainImages_.clear();
}

void App::recreateSwapchain() {
    vkDeviceWaitIdle(device_);
    destroySwapchain();
    createSwapchain();  // passes the old swapchain as oldSwapchain, then destroys it
    swapchainDirty_ = false;
}

void App::createGridImage() {
    VkFormatProperties fp;
    vkGetPhysicalDeviceFormatProperties(physical_, kGridFormat, &fp);
    if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT)) fatal("low-res format not blittable");

    VkImageCreateInfo ci{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = kGridFormat,
        .extent = {gridW_, gridH_, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VK_CHECK(vkCreateImage(device_, &ci, nullptr, &gridImage_));
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(device_, gridImage_, &req);
    VkMemoryAllocateInfo ai{
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = findMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
    };
    VK_CHECK(vkAllocateMemory(device_, &ai, nullptr, &gridMemory_));
    VK_CHECK(vkBindImageMemory(device_, gridImage_, gridMemory_, 0));
}

SharedBuffer App::createSharedBuffer(VkDeviceSize size, VkBufferUsageFlags usage) {
    SharedBuffer sb;
    sb.size = size;

    VkExternalMemoryBufferCreateInfo extInfo{
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        .handleTypes = kMemHandleType,
    };
    VkBufferCreateInfo bci{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = &extInfo,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VK_CHECK(vkCreateBuffer(device_, &bci, nullptr, &sb.buffer));

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device_, sb.buffer, &req);

    // Dedicated allocations are the most portable choice for interop (some
    // drivers require them); the import side sets the matching "dedicated" flag.
    VkMemoryDedicatedAllocateInfo dedicated{
        .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
        .buffer = sb.buffer,
    };
    VkExportMemoryAllocateInfo exportInfo{
        .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
        .pNext = &dedicated,
        .handleTypes = kMemHandleType,
    };
    VkMemoryAllocateInfo ai{
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &exportInfo,
        .allocationSize = req.size,
        .memoryTypeIndex = findMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
    };
    VK_CHECK(vkAllocateMemory(device_, &ai, nullptr, &sb.memory));
    VK_CHECK(vkBindBufferMemory(device_, sb.buffer, sb.memory, 0));

#ifdef _WIN32
    VkMemoryGetWin32HandleInfoKHR gi{
        .sType = VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR,
        .memory = sb.memory,
        .handleType = kMemHandleType,
    };
    HANDLE handle = nullptr;
    VK_CHECK(pfnGetMemoryHandle_(device_, &gi, &handle));
    sb.devicePtr = compute_.importBuffer(handle, req.size, size);
    CloseHandle(handle);
#else
    VkMemoryGetFdInfoKHR gi{
        .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
        .memory = sb.memory,
        .handleType = kMemHandleType,
    };
    int fd = -1;
    VK_CHECK(pfnGetMemoryHandle_(device_, &gi, &fd));
    sb.devicePtr = compute_.importBuffer(fd, req.size, size);  // runtime now owns fd
#endif
    return sb;
}

VkSemaphore App::createExportableSemaphore(gpu::NativeHandle& handleOut) {
    VkExportSemaphoreCreateInfo exportInfo{
        .sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO,
        .handleTypes = kSemHandleType,
    };
    VkSemaphoreCreateInfo ci{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &exportInfo};
    VkSemaphore sem;
    VK_CHECK(vkCreateSemaphore(device_, &ci, nullptr, &sem));
#ifdef _WIN32
    VkSemaphoreGetWin32HandleInfoKHR gi{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_WIN32_HANDLE_INFO_KHR,
        .semaphore = sem,
        .handleType = kSemHandleType,
    };
#else
    VkSemaphoreGetFdInfoKHR gi{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR,
        .semaphore = sem,
        .handleType = kSemHandleType,
    };
#endif
    VK_CHECK(pfnGetSemaphoreHandle_(device_, &gi, &handleOut));
    return sem;
}

void App::createGridResources() {
    createGridImage();

    // Worst case: every contouring cell (grid + outer sample ring) is a saddle
    // case with two segments.
    const uint64_t worstCase = uint64_t(gridW_ + 1) * (gridH_ + 1) * 2;
    maxSegments_ = static_cast<uint32_t>(std::min<uint64_t>(worstCase, kMaxSegmentCapacity));

    pixelBuffer_ = createSharedBuffer(VkDeviceSize(gridW_) * gridH_ * sizeof(uint32_t),
                                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    vertexBuffer_ = createSharedBuffer(VkDeviceSize(maxSegments_) * 2 * sizeof(LineVertex),
                                       VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    indirectBuffer_ = createSharedBuffer(sizeof(DrawIndirectCmd), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);

    std::printf("Compute grid %ux%u (%s), contour capacity %u segments\n", gridW_, gridH_,
                fullRes_ ? "full res" : "low res", maxSegments_);
}

// Caller must make sure neither Vulkan nor the GPU runtime still uses them.
void App::destroyGridResources() {
    for (SharedBuffer* sb : {&pixelBuffer_, &vertexBuffer_, &indirectBuffer_}) {
        if (sb->devicePtr) compute_.releaseBuffer(sb->devicePtr);
        vkDestroyBuffer(device_, sb->buffer, nullptr);
        vkFreeMemory(device_, sb->memory, nullptr);
        *sb = SharedBuffer{};
    }
    vkDestroyImage(device_, gridImage_, nullptr);
    vkFreeMemory(device_, gridMemory_, nullptr);
    gridImage_ = VK_NULL_HANDLE;
    gridMemory_ = VK_NULL_HANDLE;
}

// Reallocates the grid-sized resources when the mode or (in full-res mode)
// the window size changed.
void App::desiredGridSize(uint32_t& w, uint32_t& h) const {
    const uint32_t ew = swapchainExtent_.width, eh = swapchainExtent_.height;
    if (fullRes_) {
        w = ew;
        h = eh;
    } else if (fixedGrid_) {
        w = lowResW_;
        h = lowResH_;
    } else {
        // Square cells of ~cellPx_ screen pixels (the blit spreads the rounding).
        w = std::max(2u, static_cast<uint32_t>(std::lround(double(ew) / cellPx_)));
        h = std::max(2u, static_cast<uint32_t>(std::lround(double(eh) / cellPx_)));
    }
}

// Ctrl + wheel: positive steps make cells bigger ("zoom into the pixels"),
// negative steps finer; the finest step is full resolution.
void App::stepCellSize(int steps) {
    if (fixedGrid_ && !fullRes_) {
        // Continue from the current cell size instead of the command-line grid.
        cellPx_ = std::max(2, static_cast<int>(std::lround(double(swapchainExtent_.width) / gridW_)));
    }
    fixedGrid_ = false;
    const int maxCell = std::clamp(static_cast<int>(std::min(swapchainExtent_.width, swapchainExtent_.height)) / 2,
                                   2, kMaxCellPx);
    for (; steps > 0; --steps) {
        if (fullRes_) {
            fullRes_ = false;
            cellPx_ = 2;
        } else {
            cellPx_ = std::min(maxCell, std::max(cellPx_ + 1, static_cast<int>(std::lround(cellPx_ * 1.25))));
        }
    }
    for (; steps < 0 && !fullRes_; ++steps) {
        cellPx_ = std::min(cellPx_ - 1, static_cast<int>(std::lround(cellPx_ / 1.25)));
        if (cellPx_ <= 1) {
            fullRes_ = true;
            cellPx_ = 2;  // where F / the next Ctrl+wheel step comes back to
        }
    }
}

void App::syncGridSize() {
    uint32_t w = 0, h = 0;
    desiredGridSize(w, h);
    if (w < 2 || h < 2 || (w == gridW_ && h == gridH_)) return;

    vkDeviceWaitIdle(device_);
    compute_.synchronize();
    destroyGridResources();
    gridW_ = w;
    gridH_ = h;
    createGridResources();
}

void App::createSyncObjects() {
    if (kExternalSemaphores) {
        gpu::NativeHandle vkDoneHandle{}, computeDoneHandle{};
        vulkanDone_ = createExportableSemaphore(vkDoneHandle);
        computeDone_ = createExportableSemaphore(computeDoneHandle);
        compute_.importSemaphores(vkDoneHandle, computeDoneHandle);
#ifdef _WIN32
        CloseHandle(vkDoneHandle);
        CloseHandle(computeDoneHandle);
#endif
    }

    std::printf("GPU sync: %s\n", kExternalSemaphores ? "external semaphores" : "CPU (fence + stream)");
}

void App::createPipeline() {
    auto makeModule = [&](const uint32_t* code, size_t bytes) {
        VkShaderModuleCreateInfo ci{
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = bytes,
            .pCode = code,
        };
        VkShaderModule m;
        VK_CHECK(vkCreateShaderModule(device_, &ci, nullptr, &m));
        return m;
    };
    VkShaderModule vert = makeModule(kLineVertSpv, sizeof(kLineVertSpv));
    VkShaderModule frag = makeModule(kLineFragSpv, sizeof(kLineFragSpv));

    VkPipelineShaderStageCreateInfo stages[] = {
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vert, .pName = "main"},
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = frag, .pName = "main"},
    };

    // One instance per segment: both endpoints come from the same instance record.
    VkVertexInputBindingDescription binding{0, 2 * sizeof(LineVertex), VK_VERTEX_INPUT_RATE_INSTANCE};
    VkVertexInputAttributeDescription attrs[] = {
        {0, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(LineVertex, x)},
        {1, 0, VK_FORMAT_R8G8B8A8_UNORM, offsetof(LineVertex, color)},
        {2, 0, VK_FORMAT_R32G32_SFLOAT, sizeof(LineVertex) + offsetof(LineVertex, x)},
    };
    VkPipelineVertexInputStateCreateInfo vertexInput{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1,
        .pVertexBindingDescriptions = &binding,
        .vertexAttributeDescriptionCount = static_cast<uint32_t>(std::size(attrs)),
        .pVertexAttributeDescriptions = attrs,
    };
    VkPipelineInputAssemblyStateCreateInfo inputAssembly{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
    };
    VkPipelineViewportStateCreateInfo viewportState{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .scissorCount = 1,
    };
    VkPipelineRasterizationStateCreateInfo raster{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .lineWidth = 1.0f,
    };
    VkPipelineMultisampleStateCreateInfo multisample{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };
    VkPipelineColorBlendAttachmentState blendAttachment{
        .blendEnable = VK_FALSE,
        .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                          VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
    };
    VkPipelineColorBlendStateCreateInfo blend{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &blendAttachment,
    };
    VkDynamicState dynStates[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = static_cast<uint32_t>(std::size(dynStates)),
        .pDynamicStates = dynStates,
    };
    VkPipelineRenderingCreateInfo renderingInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = 1,
        .pColorAttachmentFormats = &swapchainFormat_,
    };

    VkPushConstantRange pushRange{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(LinePushConstants)};
    VkPipelineLayoutCreateInfo layoutInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pushRange,
    };
    VK_CHECK(vkCreatePipelineLayout(device_, &layoutInfo, nullptr, &pipelineLayout_));

    VkGraphicsPipelineCreateInfo ci{
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = &renderingInfo,
        .stageCount = 2,
        .pStages = stages,
        .pVertexInputState = &vertexInput,
        .pInputAssemblyState = &inputAssembly,
        .pViewportState = &viewportState,
        .pRasterizationState = &raster,
        .pMultisampleState = &multisample,
        .pColorBlendState = &blend,
        .pDynamicState = &dynamic,
        .layout = pipelineLayout_,
    };
    VK_CHECK(vkCreateGraphicsPipelines(device_, VK_NULL_HANDLE, 1, &ci, nullptr, &linePipeline_));

    vkDestroyShaderModule(device_, vert, nullptr);
    vkDestroyShaderModule(device_, frag, nullptr);
}

void App::createFrameResources() {
    VkCommandPoolCreateInfo pci{
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = queueFamily_,
    };
    VK_CHECK(vkCreateCommandPool(device_, &pci, nullptr, &commandPool_));
    VkCommandBufferAllocateInfo ai{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = commandPool_,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VK_CHECK(vkAllocateCommandBuffers(device_, &ai, &commandBuffer_));

    VkSemaphoreCreateInfo sci{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VK_CHECK(vkCreateSemaphore(device_, &sci, nullptr, &imageAvailable_));
    VkFenceCreateInfo fci{.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, .flags = VK_FENCE_CREATE_SIGNALED_BIT};
    VK_CHECK(vkCreateFence(device_, &fci, nullptr, &inFlight_));
}

void App::cleanup() {
    if (device_) {
        vkDeviceWaitIdle(device_);
        compute_.shutdown();

        vkDestroyFence(device_, inFlight_, nullptr);
        vkDestroySemaphore(device_, imageAvailable_, nullptr);
        vkDestroyCommandPool(device_, commandPool_, nullptr);
        vkDestroyPipeline(device_, linePipeline_, nullptr);
        vkDestroyPipelineLayout(device_, pipelineLayout_, nullptr);
        vkDestroySemaphore(device_, vulkanDone_, nullptr);
        vkDestroySemaphore(device_, computeDone_, nullptr);
        destroyGridResources();
        destroySwapchain();
        vkDestroySwapchainKHR(device_, swapchain_, nullptr);
        vkDestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
    }
    if (instance_) {
        if (surface_) SDL_Vulkan_DestroySurface(instance_, surface_, nullptr);
        vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
    if (window_) {
        SDL_DestroyWindow(window_);
        window_ = nullptr;
        SDL_Quit();
    }
}

// ---------------------------------------------------------------------------
// Frame
// ---------------------------------------------------------------------------
static VkBufferMemoryBarrier2 queueOwnershipBarrier(VkBuffer buffer, bool acquire, uint32_t family,
                                                    VkPipelineStageFlags2 stage, VkAccessFlags2 access) {
    // The CUDA/HIP runtime acts as an external queue family: acquire the
    // buffers before use and release them back afterwards.
    VkBufferMemoryBarrier2 b{
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
        .srcQueueFamilyIndex = acquire ? VK_QUEUE_FAMILY_EXTERNAL : family,
        .dstQueueFamilyIndex = acquire ? family : VK_QUEUE_FAMILY_EXTERNAL,
        .buffer = buffer,
        .offset = 0,
        .size = VK_WHOLE_SIZE,
    };
    if (acquire) {
        b.dstStageMask = stage;
        b.dstAccessMask = access;
    } else {
        b.srcStageMask = stage;
    }
    return b;
}

static VkImageMemoryBarrier2 imageBarrier(VkImage image, VkImageLayout oldLayout, VkImageLayout newLayout,
                                          VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                                          VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) {
    return VkImageMemoryBarrier2{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask = srcStage,
        .srcAccessMask = srcAccess,
        .dstStageMask = dstStage,
        .dstAccessMask = dstAccess,
        .oldLayout = oldLayout,
        .newLayout = newLayout,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = image,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
}

static void pipelineBarrier(VkCommandBuffer cmd, const VkBufferMemoryBarrier2* buffers, uint32_t bufferCount,
                            const VkImageMemoryBarrier2* images, uint32_t imageCount) {
    VkDependencyInfo dep{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .bufferMemoryBarrierCount = bufferCount,
        .pBufferMemoryBarriers = buffers,
        .imageMemoryBarrierCount = imageCount,
        .pImageMemoryBarriers = images,
    };
    vkCmdPipelineBarrier2(cmd, &dep);
}

void App::recordCommandBuffer(VkCommandBuffer cmd, uint32_t imageIndex) {
    const VkImage swapImage = swapchainImages_[imageIndex];
    const uint32_t displayW = swapchainExtent_.width;
    const uint32_t displayH = swapchainExtent_.height;

    VkCommandBufferBeginInfo beginInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    VK_CHECK(vkBeginCommandBuffer(cmd, &beginInfo));

    // 1. Acquire interop buffers, prepare the low-res image as a copy target.
    {
        VkBufferMemoryBarrier2 buffers[] = {
            queueOwnershipBarrier(pixelBuffer_.buffer, true, queueFamily_, VK_PIPELINE_STAGE_2_COPY_BIT,
                                  VK_ACCESS_2_TRANSFER_READ_BIT),
            queueOwnershipBarrier(vertexBuffer_.buffer, true, queueFamily_,
                                  VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT,
                                  VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT),
            queueOwnershipBarrier(indirectBuffer_.buffer, true, queueFamily_,
                                  VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT),
        };
        VkImageMemoryBarrier2 images[] = {
            imageBarrier(gridImage_, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_COPY_BIT,
                         VK_ACCESS_2_TRANSFER_WRITE_BIT),
            // Chained to the imageAvailable wait (ALL_TRANSFER stage).
            imageBarrier(swapImage, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_BLIT_BIT,
                         VK_ACCESS_2_TRANSFER_WRITE_BIT),
        };
        pipelineBarrier(cmd, buffers, 3, images, 2);
    }

    // 2. Shared pixel buffer -> low-res image.
    VkBufferImageCopy copyRegion{};
    copyRegion.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copyRegion.imageExtent = {gridW_, gridH_, 1};
    vkCmdCopyBufferToImage(cmd, pixelBuffer_.buffer, gridImage_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                           &copyRegion);

    {
        VkImageMemoryBarrier2 b = imageBarrier(
            gridImage_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_BLIT_BIT,
            VK_ACCESS_2_TRANSFER_READ_BIT);
        pipelineBarrier(cmd, nullptr, 0, &b, 1);
    }

    // 3. Nearest-neighbour upscale to the swapchain: each grid cell stays a crisp
    //    block (a plain 1:1 copy in full-res mode).
    VkImageBlit blitRegion{};
    blitRegion.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blitRegion.srcOffsets[1] = {static_cast<int32_t>(gridW_), static_cast<int32_t>(gridH_), 1};
    blitRegion.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blitRegion.dstOffsets[1] = {static_cast<int32_t>(displayW), static_cast<int32_t>(displayH), 1};
    vkCmdBlitImage(cmd, gridImage_, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, swapImage,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blitRegion, VK_FILTER_NEAREST);

    {
        VkImageMemoryBarrier2 b = imageBarrier(
            swapImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        pipelineBarrier(cmd, nullptr, 0, &b, 1);
    }

    // 4. Isolines on top: one quad instance per segment, the segment count comes
    //    straight from the GPU via indirect draw.
    VkRenderingAttachmentInfo colorAttachment{
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = swapchainViews_[imageIndex],
        .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
    };
    VkRenderingInfo renderingInfo{
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea = {{0, 0}, {displayW, displayH}},
        .layerCount = 1,
        .colorAttachmentCount = 1,
        .pColorAttachments = &colorAttachment,
    };
    vkCmdBeginRendering(cmd, &renderingInfo);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, linePipeline_);
    VkViewport viewport{0.0f, 0.0f, static_cast<float>(displayW), static_cast<float>(displayH), 0.0f, 1.0f};
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    VkRect2D scissor{{0, 0}, {displayW, displayH}};
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    VkDeviceSize offsets[] = {0};
    vkCmdBindVertexBuffers(cmd, 0, 1, &vertexBuffer_.buffer, offsets);
    const LinePushConstants pc{float(displayW), float(displayH), 0.5f * kContourLineWidth};
    vkCmdPushConstants(cmd, pipelineLayout_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), &pc);
    vkCmdDrawIndirect(cmd, indirectBuffer_.buffer, 0, 1, sizeof(DrawIndirectCmd));
    vkCmdEndRendering(cmd);

    // 5. Present layout + hand the buffers back to CUDA/HIP.
    {
        VkBufferMemoryBarrier2 buffers[] = {
            queueOwnershipBarrier(pixelBuffer_.buffer, false, queueFamily_, VK_PIPELINE_STAGE_2_COPY_BIT, 0),
            queueOwnershipBarrier(vertexBuffer_.buffer, false, queueFamily_,
                                  VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT, 0),
            queueOwnershipBarrier(indirectBuffer_.buffer, false, queueFamily_,
                                  VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, 0),
        };
        VkImageMemoryBarrier2 b = imageBarrier(
            swapImage, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE);
        pipelineBarrier(cmd, buffers, 3, &b, 1);
    }

    VK_CHECK(vkEndCommandBuffer(cmd));
}

void App::ensureReferenceOrbit(double aspect) {
    // The reference may sit anywhere near the view (rebasing copes with that),
    // so it survives pans and small zooms; recompute when it drifts out of
    // view, the zoom changed a lot (precision) or the iteration limit changed.
    const bool stale = !referenceValid_ || reference_.maxIter != view_.maxIter ||
                       view_.scale < reference_.scale * 0.25 || view_.scale > reference_.scale * 4.0 ||
                       std::fabs((view_.centerX - reference_.cr).toDouble()) > view_.scale * aspect ||
                       std::fabs((view_.centerY - reference_.ci).toDouble()) > view_.scale;
    if (!stale) return;

    const uint64_t t0 = SDL_GetTicksNS();
    const int limbs = BigFixed::limbsForScale(view_.scale);
    computeReferenceOrbit(reference_, view_.centerX, view_.centerY, view_.maxIter, limbs);
    reference_.scale = view_.scale;
    compute_.uploadReferenceOrbit(reference_.z.data(), reference_.length());
    referenceValid_ = true;
    std::printf("Reference orbit: %u iterations, %d bits, %.1f ms\n", reference_.length() - 1,
                (limbs - 1) * 32, (SDL_GetTicksNS() - t0) / 1e6);
}

void App::planFrame(gpu::FrameParams& p) {
    // Map the grid onto the complex plane keeping the window's aspect ratio
    // (grid cells become non-square instead of the fractal getting stretched).
    const double aspect = double(swapchainExtent_.width) / double(swapchainExtent_.height);
    const double spanX = view_.scale * aspect;
    const int W = static_cast<int>(gridW_), H = static_cast<int>(gridH_);
    p.gridW = gridW_;
    p.gridH = gridH_;
    p.stepX = spanX / gridW_;
    p.stepY = view_.scale / gridH_;
    p.maxIter = view_.maxIter;
    p.isoValue = view_.isoValue;
    p.lineColor = packRGBA(255, 0, 255, 255);
    p.contours = view_.contours;
    p.borderTracing = options_.borderTracing;
    p.debugView = options_.debugView;

    const bool perturbation = options_.perturbation == PerturbationMode::On ||
                              (options_.perturbation == PerturbationMode::Auto && view_.scale < kAutoPerturbationScale);

    // --- Grid placement. The grid only ever moves by whole cells relative to
    // the cached field, so cells that stay visible can be copied over exactly.
    // The view lags behind the requested position by less than half a cell.
    const BigFixed desiredX = view_.centerX - 0.5 * spanX;
    const BigFixed desiredY = view_.centerY + 0.5 * view_.scale;
    BigFixed originX = desiredX, originY = desiredY;
    p.reuse = false;
    const bool cacheMatches = cache_.valid && cache_.gridW == gridW_ && cache_.gridH == gridH_ &&
                              cache_.stepX == p.stepX && cache_.stepY == p.stepY &&
                              cache_.maxIter == p.maxIter && cache_.perturbation == perturbation;
    if (options_.reuse && cacheMatches) {
        const double sx = std::round((desiredX - cache_.originX).toDouble() / p.stepX);
        const double sy = std::round((desiredY - cache_.originY).toDouble() / p.stepY);
        if (std::fabs(sx) < W && std::fabs(sy) < H) {
            originX = cache_.originX + sx * p.stepX;
            originY = cache_.originY + sy * p.stepY;
            p.reuse = true;
            p.reuseDx = static_cast<int>(sx);
            p.reuseDy = -static_cast<int>(sy);  // rows grow downwards, imaginary axis upwards
        }
    }
    // Absolute cell position, so border-tracing tiles can stay aligned with the content.
    const int64_t cellX = p.reuse ? cache_.cellX + p.reuseDx : 0;
    const int64_t cellY = p.reuse ? cache_.cellY + p.reuseDy : 0;
    p.tileOffsetX = tileOffset(cellX, 64);
    p.tileOffsetY = tileOffset(cellY, 64);
    if (!p.reuse && options_.symmetry) {
        // Snap the top edge to a multiple of the cell height: then the real
        // axis falls exactly on a row boundary and rows mirror onto rows.
        const double k = originY.toDouble() / p.stepY;
        if (std::fabs(k) < 1e9) originY = BigFixed(std::round(k) * p.stepY);
    }
    p.computeNeeded = !(p.reuse && p.reuseDx == 0 && p.reuseDy == 0);

    // --- Symmetry. Row y has imaginary part stepY * (k - y - 0.5) with
    // k = originY / stepY, so with integer k row y mirrors row 2k - 1 - y.
    p.computeRowCount = 1;
    p.computeRows[0] = {0, H};
    p.mirrored = {0, 0};
    p.mirrorSum = -1;
    if (options_.symmetry) {
        const double k = originY.toDouble() / p.stepY;
        const double kr = std::round(k);
        if (kr >= 1.0 && kr <= H && std::fabs(k - kr) < 1e-4) {
            const int sum = 2 * static_cast<int>(kr) - 1;
            const int begin = sum / 2 + 1;               // first row below the axis
            const int end = std::min(sum, H - 1) + 1;    // rows whose mirror is visible
            if (begin < end) {
                p.mirrorSum = sum;
                p.mirrored = {begin, end};
                p.computeRows[0] = {0, begin};
                p.computeRows[1] = {end, H};
                p.computeRowCount = 2;
            }
        }
    }

    // --- Iteration mode.
    p.perturbation = perturbation;
    p.seriesSkip = 0;
    if (perturbation) {
        ensureReferenceOrbit(aspect);
        p.refDeltaX = (originX - reference_.cr).toDouble();
        p.refDeltaY = (originY - reference_.ci).toDouble();
        if (options_.series && p.computeNeeded) {
            double dmax = 0.0;
            for (double cx : {p.refDeltaX, p.refDeltaX + W * p.stepX}) {
                for (double cy : {p.refDeltaY, p.refDeltaY - H * p.stepY}) dmax = std::max(dmax, std::hypot(cx, cy));
            }
            const SeriesApprox sa =
                computeSeriesApprox(reference_, dmax, std::min(p.stepX, p.stepY), view_.maxIter);
            p.seriesSkip = sa.skip;
            std::copy(std::begin(sa.coeffs), std::end(sa.coeffs), p.seriesCoeffs);
            p.seriesInvDmax = 1.0 / dmax;
            lastSeriesSkip_ = sa.skip;
        } else if (!options_.series) {
            lastSeriesSkip_ = 0;
        }
    } else {
        p.originX = originX.toDouble();
        p.originY = originY.toDouble();
    }
    lastPerturbation_ = perturbation;

    cache_ = FieldCache{true, originX, originY, p.stepX, p.stepY, gridW_, gridH_, p.maxIter, perturbation, cellX, cellY};
}

void App::drawFrame() {
    VK_CHECK(vkWaitForFences(device_, 1, &inFlight_, VK_TRUE, UINT64_MAX));

    uint32_t imageIndex = 0;
    VkResult acquire = vkAcquireNextImageKHR(device_, swapchain_, UINT64_MAX, imageAvailable_,
                                             VK_NULL_HANDLE, &imageIndex);
    if (acquire == VK_ERROR_OUT_OF_DATE_KHR) {
        recreateSwapchain();
        return;
    }
    if (acquire != VK_SUCCESS && acquire != VK_SUBOPTIMAL_KHR) VK_CHECK(acquire);
    if (acquire == VK_SUBOPTIMAL_KHR) swapchainDirty_ = true;
    VK_CHECK(vkResetFences(device_, 1, &inFlight_));

    gpu::FrameParams params;
    planFrame(params);

    // With semaphores everything stays on the GPU timeline: wait vulkanDone
    // (previous frame's reads) -> kernels -> signal computeDone. Without them,
    // the fence wait above already guarantees Vulkan is done reading, and the
    // CPU waits for the kernels before submitting.
    compute_.dispatch(params, static_cast<uint32_t*>(pixelBuffer_.devicePtr),
                      static_cast<LineVertex*>(vertexBuffer_.devicePtr), maxSegments_,
                      static_cast<DrawIndirectCmd*>(indirectBuffer_.devicePtr), vulkanDonePending_);
    if (!kExternalSemaphores) compute_.synchronize();

    VK_CHECK(vkResetCommandBuffer(commandBuffer_, 0));
    recordCommandBuffer(commandBuffer_, imageIndex);

    VkSemaphoreSubmitInfo waits[] = {
        {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = imageAvailable_,
         .stageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT},
        {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = computeDone_,
         .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT},
    };
    VkSemaphoreSubmitInfo signals[] = {
        {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = renderFinished_[imageIndex],
         .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT},
        {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = vulkanDone_,
         .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT},
    };
    VkCommandBufferSubmitInfo cmdInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
        .commandBuffer = commandBuffer_,
    };
    VkSubmitInfo2 submit{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .waitSemaphoreInfoCount = kExternalSemaphores ? 2u : 1u,
        .pWaitSemaphoreInfos = waits,
        .commandBufferInfoCount = 1,
        .pCommandBufferInfos = &cmdInfo,
        .signalSemaphoreInfoCount = kExternalSemaphores ? 2u : 1u,
        .pSignalSemaphoreInfos = signals,
    };
    VK_CHECK(vkQueueSubmit2(queue_, 1, &submit, inFlight_));
    vulkanDonePending_ = kExternalSemaphores;

    VkPresentInfoKHR present{
        .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores = &renderFinished_[imageIndex],
        .swapchainCount = 1,
        .pSwapchains = &swapchain_,
        .pImageIndices = &imageIndex,
    };
    VkResult pres = vkQueuePresentKHR(queue_, &present);
    if (pres == VK_ERROR_OUT_OF_DATE_KHR || pres == VK_SUBOPTIMAL_KHR) {
        swapchainDirty_ = true;
    } else {
        VK_CHECK(pres);
    }
}

bool App::handleEvent(const SDL_Event& e) {
    switch (e.type) {
        case SDL_EVENT_QUIT:
            return false;
        case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
            swapchainDirty_ = true;
            break;
        case SDL_EVENT_KEY_DOWN: {
            const bool fine = (e.key.mod & SDL_KMOD_SHIFT) != 0;
            switch (e.key.key) {
                case SDLK_ESCAPE: return false;
                case SDLK_UP: view_.isoValue += fine ? 0.1f : 1.0f; break;
                case SDLK_DOWN: view_.isoValue = std::max(0.0f, view_.isoValue - (fine ? 0.1f : 1.0f)); break;
                case SDLK_PAGEUP: view_.maxIter = std::min(view_.maxIter * 2, 1 << 20); break;
                case SDLK_PAGEDOWN: view_.maxIter = std::max(view_.maxIter / 2, 16); break;
                case SDLK_C: view_.contours = !view_.contours; break;
                case SDLK_F: fullRes_ = !fullRes_; break;  // applied by syncGridSize()
                case SDLK_R: {
                    const bool contours = view_.contours;  // a display toggle, not part of the view
                    view_ = View{};
                    view_.contours = contours;
                    break;
                }
                case SDLK_D: options_.debugView = !options_.debugView; break;
                // Toggling an optimization drops the cached field, so the
                // effect (and the debug colours) show up immediately.
                case SDLK_1: options_.symmetry = !options_.symmetry; cache_.valid = false; break;
                case SDLK_2: options_.reuse = !options_.reuse; cache_.valid = false; break;
                case SDLK_3: options_.borderTracing = !options_.borderTracing; cache_.valid = false; break;
                case SDLK_4: options_.series = !options_.series; cache_.valid = false; break;
                case SDLK_P:
                    options_.perturbation = options_.perturbation == PerturbationMode::Auto ? PerturbationMode::Off
                                          : options_.perturbation == PerturbationMode::Off  ? PerturbationMode::On
                                                                                            : PerturbationMode::Auto;
                    break;
                default: break;
            }
            break;
        }
        case SDL_EVENT_MOUSE_BUTTON_DOWN:
            if (e.button.button == SDL_BUTTON_LEFT) dragging_ = true;
            break;
        case SDL_EVENT_MOUSE_BUTTON_UP:
            if (e.button.button == SDL_BUTTON_LEFT) dragging_ = false;
            break;
        case SDL_EVENT_MOUSE_MOTION:
            if (dragging_) {
                int w = 0, h = 0;
                SDL_GetWindowSize(window_, &w, &h);
                if (w > 0 && h > 0) {
                    const double aspect = double(w) / double(h);
                    view_.centerX -= e.motion.xrel / w * view_.scale * aspect;
                    view_.centerY += e.motion.yrel / h * view_.scale;
                }
            }
            break;
        case SDL_EVENT_MOUSE_WHEEL: {
            if (SDL_GetModState() & SDL_KMOD_CTRL) {
                // Change the low-res cell size; the view itself stays where it is.
                cellWheel_ += e.wheel.y;  // same direction as zooming: up = bigger cells
                const int steps = static_cast<int>(cellWheel_);
                cellWheel_ -= steps;
                if (steps) stepCellSize(steps);  // applied by syncGridSize()
                break;
            }
            int w = 0, h = 0;
            SDL_GetWindowSize(window_, &w, &h);
            if (w <= 0 || h <= 0) break;
            const double aspect = double(w) / double(h);
            // Zoom around the cursor: keep the point under it fixed.
            const double fx = e.wheel.mouse_x / w - 0.5;
            const double fy = e.wheel.mouse_y / h - 0.5;
            const double oldScale = view_.scale;
            view_.scale = std::clamp(oldScale * std::pow(0.85, e.wheel.y), kMinScale, kMaxScale);
            view_.centerX += fx * aspect * (oldScale - view_.scale);
            view_.centerY -= fy * (oldScale - view_.scale);
            break;
        }
        default:
            break;
    }
    return true;
}

void App::updateTitle(double fps) {
    const char* mode = options_.perturbation == PerturbationMode::Auto ? "auto"
                     : options_.perturbation == PerturbationMode::Off  ? "off"
                                                                       : "on";
    char iteration[64];
    if (lastPerturbation_) {
        std::snprintf(iteration, sizeof(iteration), "perturbation[%s] skip %u", mode, lastSeriesSkip_);
    } else {
        std::snprintf(iteration, sizeof(iteration), "double[%s]", mode);
    }
    const double computed = 100.0 * compute_.lastComputedCells() / (double(gridW_) * gridH_);
    char res[48];
    if (fullRes_) std::snprintf(res, sizeof(res), "full-res");
    else if (fixedGrid_) std::snprintf(res, sizeof(res), "low-res");
    else std::snprintf(res, sizeof(res), "low-res %dpx", cellPx_);
    char title[384];
    std::snprintf(title, sizeof(title),
                  "Mandelbrot GPU | %s %ux%u | zoom %.3g | iter %d | iso %.1f | %s | computed %.1f%% | "
                  "%s%s%s%s| %.0f fps",
                  res, gridW_, gridH_, 2.6 / view_.scale, view_.maxIter,
                  view_.isoValue, iteration, computed, options_.symmetry ? "sym " : "",
                  options_.reuse ? "reuse " : "", options_.borderTracing ? "border " : "",
                  options_.series ? "series " : "", fps);
    SDL_SetWindowTitle(window_, title);
    if (settings_.stats) std::printf("%s\n", title);
}

void App::applyAutoMotion() {
    if (settings_.panX != 0.0 || settings_.panY != 0.0) {
        const double aspect = double(swapchainExtent_.width) / double(swapchainExtent_.height);
        view_.centerX += settings_.panX / swapchainExtent_.width * view_.scale * aspect;
        view_.centerY -= settings_.panY / swapchainExtent_.height * view_.scale;
    }
    if (settings_.zoom != 1.0) view_.scale = std::clamp(view_.scale * settings_.zoom, kMinScale, kMaxScale);
}

void App::run() {
    std::printf(
        "Controls: drag = pan, wheel = zoom, Up/Down = isovalue (Shift: fine),\n"
        "          PgUp/PgDn = max iterations, C = toggle contours, F = low/full res,\n"
        "          Ctrl+wheel = low-res cell size (zoom into the grid cells),\n"
        "          1 = symmetry, 2 = pan reuse, 3 = border tracing, 4 = series approximation,\n"
        "          P = perturbation auto/off/on, D = debug view, R = reset, Esc = quit\n");

    bool running = true;
    uint64_t lastTitle = SDL_GetTicksNS();
    int frames = 0, totalFrames = 0;
    while (running) {
        SDL_Event e;
        while (SDL_PollEvent(&e)) running = running && handleEvent(e);
        if (!running) break;

        if (SDL_GetWindowFlags(window_) & SDL_WINDOW_MINIMIZED) {
            SDL_WaitEvent(nullptr);
            continue;
        }
        if (swapchainDirty_) recreateSwapchain();
        if (swapchainExtent_.width == 0 || swapchainExtent_.height == 0) {
            SDL_WaitEvent(nullptr);
            continue;
        }
        syncGridSize();

        applyAutoMotion();
        drawFrame();

        ++frames;
        ++totalFrames;
        const bool done = settings_.frames > 0 && totalFrames >= settings_.frames;
        const uint64_t now = SDL_GetTicksNS();
        if (now - lastTitle >= 500'000'000ull || done) {
            if (done) compute_.synchronize();  // final stats
            updateTitle(frames * 1e9 / double(now - lastTitle));
            frames = 0;
            lastTitle = now;
        }
        if (done) break;
    }
}

}  // namespace

static void printUsage(const char* exe) {
    std::fprintf(stderr,
                 "usage: %s [gridW [gridH]] [options]\n"
                 "  gridW/gridH            fixed low-res grid size, 2..8192; starts in low-res mode\n"
                 "                         (default: square cells, see --cell)\n"
                 "  --low-res              start in low-res mode (default: full resolution)\n"
                 "  --full                 start in full resolution even if a grid size is given\n"
                 "  --cell PX              start in low-res mode with PX-pixel cells (default 10)\n"
                 "  --center RE IM         view center, plain decimals with any number of digits\n"
                 "  --scale S              visible height in the complex plane (default 2.6)\n"
                 "  --iter N               maximum iterations (default 256)\n"
                 "  --iso V                contour isovalue (default 10)\n"
                 "  --contours             start with contour lines on (toggle: C)\n"
                 "  --perturbation MODE    auto | off | on (default auto)\n"
                 "  --no-symmetry --no-reuse --no-border-tracing --no-series\n"
                 "                         disable individual optimizations\n"
                 "  --debug                start with the debug view (cell origin colours)\n"
                 "  --pan DX DY            pan automatically by DX/DY window pixels per frame\n"
                 "  --zoom F               zoom automatically by factor F per frame (0.98 = in)\n"
                 "  --frames N             quit after N frames\n"
                 "  --stats                print the status line to stdout\n",
                 exe);
}

int main(int argc, char** argv) {
    LaunchSettings s;
    std::vector<uint32_t> sizes;
    bool bad = false;
    bool forceFull = false;
    auto number = [&](int& i) -> double {
        if (i + 1 >= argc) {
            bad = true;
            return 0.0;
        }
        char* end = nullptr;
        const double v = std::strtod(argv[++i], &end);
        bad |= *end != '\0';
        return v;
    };
    auto bigNumber = [&](int& i) -> BigFixed {
        if (i + 1 >= argc) {
            bad = true;
            return BigFixed(0.0);
        }
        const auto v = BigFixed::parse(argv[++i]);
        bad |= !v;
        return v.value_or(BigFixed(0.0));
    };

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--full") forceFull = true;
        else if (arg == "--low-res") s.fullRes = false;
        else if (arg == "--cell") { s.cellPx = static_cast<int>(number(i)); s.fullRes = false; }
        else if (arg == "--center") { s.view.centerX = bigNumber(i); s.view.centerY = bigNumber(i); }
        else if (arg == "--scale") s.view.scale = number(i);
        else if (arg == "--iter") s.view.maxIter = static_cast<int>(number(i));
        else if (arg == "--iso") s.view.isoValue = static_cast<float>(number(i));
        else if (arg == "--contours") s.view.contours = true;
        else if (arg == "--perturbation" && i + 1 < argc) {
            const std::string_view m = argv[++i];
            if (m == "auto") s.options.perturbation = PerturbationMode::Auto;
            else if (m == "off") s.options.perturbation = PerturbationMode::Off;
            else if (m == "on") s.options.perturbation = PerturbationMode::On;
            else bad = true;
        }
        else if (arg == "--no-symmetry") s.options.symmetry = false;
        else if (arg == "--no-reuse") s.options.reuse = false;
        else if (arg == "--no-border-tracing") s.options.borderTracing = false;
        else if (arg == "--no-series") s.options.series = false;
        else if (arg == "--debug") s.options.debugView = true;
        else if (arg == "--pan") { s.panX = number(i); s.panY = number(i); }
        else if (arg == "--zoom") s.zoom = number(i);
        else if (arg == "--frames") s.frames = static_cast<int>(number(i));
        else if (arg == "--stats") s.stats = true;
        else if (!arg.empty() && arg[0] != '-') {
            char* end = nullptr;
            const unsigned long v = std::strtoul(argv[i], &end, 10);
            bad |= *end != '\0' || sizes.size() >= 2;
            sizes.push_back(static_cast<uint32_t>(v));
        } else {
            bad = true;
        }
    }
    if (sizes.size() == 1) s.gridW = s.gridH = sizes[0];
    if (sizes.size() >= 2) s.gridW = sizes[0], s.gridH = sizes[1];
    if (!sizes.empty()) {
        s.fixedGrid = true;
        s.fullRes = false;  // asking for a grid size means wanting to see it
    }
    if (forceFull) s.fullRes = true;
    bad |= s.gridW < 2 || s.gridH < 2 || s.gridW > 8192 || s.gridH > 8192;
    bad |= s.cellPx < 2 || s.cellPx > kMaxCellPx;
    bad |= !(s.view.scale >= kMinScale && s.view.scale <= kMaxScale) || s.view.maxIter < 1 || s.zoom <= 0.0;
    if (bad) {
        printUsage(argv[0]);
        return EXIT_FAILURE;
    }

    App app(s);
    app.init();
    app.run();
    return EXIT_SUCCESS;
}
