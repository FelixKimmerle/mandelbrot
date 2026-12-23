# Mandelbrot GPU

![Deep zoom into the seahorse valley at 2.6e28× magnification](images/deep_zoom.jpg)
*Seahorse valley at 2.6·10²⁸× magnification, rendered with perturbation and series approximation.*

A Mandelbrot renderer that computes the fractal with **CUDA** (NVIDIA) or **HIP/ROCm** (AMD) from a single source file and displays it with **Vulkan** through zero-copy interop. Optionally (`C`, off by default) it draws an isoline (contour) of the smooth escape-time field. The isoline is extracted on the GPU with **marching squares**, and ambiguous saddle cells are resolved with the **asymptotic decider**.

Several of the classic [plotting algorithms](https://en.wikipedia.org/wiki/Plotting_algorithms_for_the_Mandelbrot_set) are implemented on the GPU, and each one can be switched on and off at runtime: **symmetry**, **reuse while panning**, **border tracing**, and **perturbation with series approximation**, which allows deep zooms far beyond `double` precision (tested to 1e-32).

The compute grid is independent of the window size. In **full-res mode** (the default) the grid matches the window pixel for pixel. In **low-res mode** the grid has square cells of a chosen size (10 screen pixels by default; `Ctrl` + mouse wheel changes it). It is upscaled with nearest-neighbour filtering, so each grid cell shows as a crisp block and you can check how the contour passes through the cells:

![Low-res mode with 14-pixel cells: the isoline runs through the grid cells](images/low_res_isolines.png)

## Controls

| Input | Action |
|---|---|
| Left mouse drag | Pan |
| Mouse wheel | Zoom in/out around the cursor |
| `F` | Switch between full resolution (default) and the low-res grid |
| `Ctrl` + mouse wheel | Low-res cell size: up makes cells bigger ("zoom into the pixels"), down makes them finer, down to full resolution. The view itself doesn't move. |
| `Up` / `Down` | Raise / lower the contour isovalue by 1.0 |
| `Shift` + `Up` / `Down` | Raise / lower the isovalue by 0.1 |
| `Page Up` / `Page Down` | Double / halve the maximum iteration count (16 … 1,048,576) |
| `C` | Contour lines on / off (default off). When off, the marching-squares pass doesn't run at all. |
| `1` | Symmetry on / off |
| `2` | Reuse while panning on / off |
| `3` | Border tracing on / off |
| `4` | Series approximation on / off |
| `P` | Perturbation mode: auto → off → on |
| `D` | Debug view: colour cells by how they were obtained (see [Debug view](#debug-view)) |
| `R` | Reset the view (position, zoom, isovalue, iterations); keeps the contour on/off state |
| `Esc` | Quit |

The window title shows the mode, grid size, zoom, iteration count, isovalue, iteration method (with the number of iterations skipped by series approximation), the share of cells actually iterated in the last frame, the active optimizations and the FPS.

### Command line

```
gpu_app [gridW [gridH]] [options]
```

| Argument | Meaning |
|---|---|
| `gridW` | Fixed low-res grid width (2–8192) instead of square cells. If it is the only number given, the grid is square. Giving a size starts in low-res mode; `Ctrl` + wheel switches back to cell-size control. |
| `gridH` | Fixed low-res grid height (default: same as `gridW`) |
| `--low-res` | Start in low-res mode (default: full resolution) |
| `--cell PX` | Start in low-res mode with `PX`-pixel cells (2–256, default 10) |
| `--full` | Start in full resolution even when a grid size is given (the size is used after pressing `F`) |
| `--center RE IM` | View center as plain decimals, any number of digits (full precision for deep zooms) |
| `--scale S` | Visible height in the complex plane (default 2.6, minimum 1e-280) |
| `--iter N` | Maximum iterations (default 256) |
| `--iso V` | Contour isovalue (default 10) |
| `--contours` | Start with contour lines on |
| `--perturbation auto\|off\|on` | Iteration method (default `auto`: perturbation below a view height of 1e-10) |
| `--no-symmetry`, `--no-reuse`, `--no-border-tracing`, `--no-series` | Start with an optimization disabled |
| `--debug` | Start in the debug view |
| `--pan DX DY` | Pan automatically by DX/DY window pixels per frame |
| `--zoom F` | Zoom automatically by factor F per frame around the center (`0.98` zooms in) |
| `--frames N` | Quit after N frames |
| `--stats` | Also print the status line to stdout |

Examples:

```bash
./build/release/gpu_app 64                       # coarse 64×64 grid (low-res mode)
# the isoline image above: 14 px cells in the elephant valley
./build/release/gpu_app --cell 14 --contours --center 0.2925 0.0145 --scale 0.03 --iter 400 --iso 35
./build/release/gpu_app --debug                  # see symmetry + border tracing at work
# deep zoom (2.6e28×) in the seahorse valley
./build/release/gpu_app --iter 50000 --scale 1e-28 \
    --center -0.743643887037158704752191506114774 0.131825904205311970493132056385139
# zoom animation from the full view to 1e-30
./build/release/gpu_app --iter 3000 --zoom 0.95 \
    --center -0.743643887037158704752191506114774 0.131825904205311970493132056385139
```

## Building

### Requirements

- A C++20 compiler. The build system is [nobcpp](https://github.com/FelixKimmerle/nobcpp), a single header in this repository.
- git and CMake, which nobcpp uses to download and build SDL3
- Vulkan SDK / headers + loader, and `glslc` (shaderc) for the shaders
- A GPU with a Vulkan 1.3 driver plus **one** of:
  - **AMD:** ROCm / HIP SDK (tested with ROCm 7.2.4 on an RX 9070 XT, `gfx1201`)
  - **NVIDIA:** CUDA toolkit. The GTX 1080 Ti (Pascal, `sm_61`) needs **CUDA 12.x**, because CUDA 13 dropped Pascal.
- SDL3 is **downloaded automatically** (`release-3.4.18`, linked statically), so it doesn't need to be installed. The first build needs internet access.

On Arch / EndeavourOS:

```bash
sudo pacman -S cmake git vulkan-headers vulkan-icd-loader shaderc
sudo pacman -S rocm-hip-sdk            # AMD
# NVIDIA: CUDA 12.x, e.g. from the AUR or a Distrobox container
```

Optional, for debug builds: `vulkan-validation-layers`.

### Build and run

```bash
c++ -std=c++20 -o nobcpp nobcpp.cpp   # once, it rebuilds itself afterwards
./nobcpp release                      # builds build/release/gpu_app
./nobcpp release run                  # builds and starts it, arguments go after --
```

A debug build (`./nobcpp`, without `release`) turns on the Khronos validation layer automatically when it is installed. The GPU kernels are always optimized.

### Build options

| Option | Default | Description |
|---|---|---|
| `--gpu=` | `auto` | `hip`, `cuda`, or `auto`. `auto` picks HIP if ROCm is found (`$ROCM_PATH`, `$HIP_PATH` or `/opt/rocm`), otherwise CUDA (`$CUDA_PATH`, `$CUDA_HOME`, `/usr/local/cuda` or `/opt/cuda`). |
| `--gpu-arch=` | `gfx1201` (HIP) / `sm_61` (CUDA) | Target GPU architecture(s), e.g. `gfx1100`, `sm_86`, `sm_61,sm_86` |
| `--external-semaphores`, `--no-external-semaphores` | off for HIP on Linux, on otherwise | Sync GPU compute and Vulkan through shared semaphores (see [Synchronization](#synchronization)) |

Example: `./nobcpp release --gpu=cuda --gpu-arch=sm_86`

### Notes per platform

- **CUDA 12 + a new GCC:** CUDA 12.x may reject Arch's current GCC as host compiler. Point it to an older one, e.g. `CUDAHOSTCXX=g++-14 ./nobcpp release`.
- **Windows (not tested yet):** the code has Win32 paths for everything that depends on the OS: `OPAQUE_WIN32` memory and semaphore handles, the `VK_KHR_external_*_win32` extensions, `SDL_main`, and `%HIP_PATH%` detection. Build from a Visual Studio developer prompt with the Vulkan SDK and either the CUDA toolkit or the AMD HIP SDK installed.

## How it works

```
┌───────────────── CUDA / HIP ─────────────────┐      ┌────────────────────── Vulkan ───────────────────────┐
│ field update (reuse, border tracing, mirror) │      │ copy pixel buffer → grid image                       │
│   smooth escape value → field (float)        │      │ blit grid image → swapchain (VK_FILTER_NEAREST)      │
│ colorize: palette     → pixel buffer ────────┼─────►│                                                      │
│ marching_squares_kernel                      │      │ draw contours: vkCmdDrawIndirect, one quad instance  │
│   field → segments    → vertex buffer ───────┼─────►│   per segment, expanded in line.vert                 │
│   atomic count        → indirect draw cmd ───┼─────►│ present                                              │
└──────────────────────────────────────────────┘      └──────────────────────────────────────────────────────┘
          shared VkBuffers (exported memory, imported into CUDA/HIP: zero copy)
```

1. **Shared memory.** Vulkan allocates three device-local buffers (pixels, contour vertices, indirect draw command). Each is a dedicated allocation and is exported as an opaque FD on Linux or a Win32 handle on Windows. The buffers are then imported into CUDA/HIP with `gpuImportExternalMemory`, so both APIs work on the same memory and nothing is copied between them.
2. **Fractal.** The field-update kernels (see [Plotting optimizations](#plotting-optimizations)) iterate grid points with a bailout radius of 256, either directly in `double` or with perturbation. They write a continuous escape value `n + 1 − log2(log|z|)` (or `−1` for interior points) to a float field. `colorize_kernel` turns that into colours from a cosine palette in the pixel buffer.
3. **Contours.** `marching_squares_kernel` handles one grid cell per thread. It builds the 4-bit case index, resolves the ambiguous cases 5 and 10 with the asymptotic decider (the bilinear saddle value `(v0·v2 − v1·v3) / (v0 + v2 − v1 − v3)`), interpolates the edge crossings, and appends segments using an atomic counter. That counter is the `instanceCount` of a `VkDrawIndirectCommand`, so the CPU never reads back how many segments there are. Interior cells are contoured with the value `maxIter` (they did not escape within that many iterations), so isolines close around the set instead of breaking off next to it. Because samples sit at cell centres, the outermost ones are half a cell inside the window; a ring of extra samples just outside the grid lets the isolines run all the way to the window edge.
4. **Display.** Vulkan copies the pixel buffer into an image at grid size and blits it to the swapchain with nearest filtering. Then it draws the contours with dynamic rendering.
5. **Contour lines.** Every segment is drawn as one instance of a 4-vertex triangle strip. `line.vert` turns it into a screen-space quad of constant pixel width (2 px, `kContourLineWidth` in `main.cpp`) and extends it by half the width past both ends, so neighbouring segments overlap. Plain Vulkan line primitives can't do this: in full-res mode most segments are shorter than a pixel, and the line rasterizer drops many of them, so the contour comes out dotted.

## Plotting optimizations

Every frame updates a float field with one smooth escape value per grid cell. Cells start out as *unknown* (NaN). Each optimization fills in some of them more cheaply than iterating, and whatever is still unknown at the end gets iterated. The colours and contours are then derived from the field, so changing only the isovalue, or not moving at all, costs no iterations.

```
prepare (reuse) ──► border tracing / brute force on non-mirrored rows ──► mirror rows ──► colour ──► contours
```

### Symmetry

The set is symmetric about the real axis. When the axis is visible, the grid's top edge is snapped to a whole multiple of the cell height. Row `y` then has imaginary part `stepY·(k − y − ½)` with an integer `k`, so it is an exact mirror image of row `2k − 1 − y`. Only the rows on one side (plus the part whose mirror is off screen) are iterated, and the rest are copied. The image shifts by less than half a cell.

### Reuse while panning

The grid never moves by a fraction of a cell relative to the cached field. A pan becomes an exact shift of whole cells, the cells that stay visible are copied over, and only the strip that scrolled in is iterated (about 1% of a 1280×800 frame for a typical drag). The cache is dropped when the zoom, iteration limit, grid size or iteration method changes. The view lags behind the mouse by less than half a cell, which is invisible at full resolution and shows up as cell-sized steps in low-res mode.

### Border tracing

This is a Mariani–Silver style subdivision, run in parallel on the GPU. The grid is cut into 64×64 tiles, one thread block per tile, and each block iterates only the ring of cells around its tile:
- If the whole ring is **interior** (didn't escape), the tile is filled as interior without iterating it. This is valid because the filled Mandelbrot set, like every filled level set `{c : |z_n| ≤ R for n ≤ N}`, has no holes: an escaping region inside the tile would have to reach outside through the ring.
- Otherwise the tile is split into four quarters for the next level (64 → 32 → 16 → 8). At 8×8 the remaining cells are iterated directly.

The tiles are anchored to the content, not to the window. Because a pan moves the grid by whole cells, the program tracks the absolute cell position, and the tile grid moves along with the image. A strip that scrolls in completes the existing tiles, and their already-known outlines are reused. The window edge itself is always a tile outline, because nothing beyond it is known. That's why the debug view shows a trail of iterated rows or columns along the direction you panned.

Only interior regions are filled. The classic variant also fills bands with equal integer iteration counts, but that would flatten the smooth escape values the contours and colouring depend on. As with any border tracing, filaments thinner than a pixel can slip between ring samples; in tests about 1 in 100,000 pixels got filled although it escapes.

### Perturbation and series approximation

Below a view height of about 1e-10, neighbouring pixels are no longer distinguishable in `double`. Perturbation iterates only one **reference orbit** `Z_n` in arbitrary precision on the CPU (`BigFixed`, a fixed-point type with 32-bit limbs, its precision chosen from the zoom). Every pixel then iterates just its small difference in `double` on the GPU:

```
z_n = Z_n + δ_n        δ_{n+1} = (2·Z_n + δ_n)·δ_n + δc
```

![Plain double vs. perturbation at a view height of 2e-14](images/double_vs_perturbation.jpg)
*The same 400×250 pixel crop at a view height of 2·10⁻¹⁴: plain `double` (left) can no longer tell neighbouring pixels apart; perturbation (right) resolves them.*

- **Glitches** are avoided with *rebasing* (Zhuoran, 2021). When `|Z_m + δ| < |δ|`, or the reference orbit runs out because it escaped, the pixel continues from the start of the reference with `δ = z`. No secondary reference orbits or glitch detection are needed, and the reference may even lie outside the set.
- **Series approximation** writes `δ_n ≈ a·u + b·u² + c·u³ + d·u⁴` with `u = δc/δmax`. The coefficients follow from the reference orbit (`a' = 2Z·a + δmax`, `b' = 2Z·b + a²`, …), and scaling by `δmax` keeps them in `double` range at any depth. The CPU advances the series as long as the 4th-order term stays far below one pixel's worth of the 1st-order term and no pixel can have escaped yet. Then every pixel starts at that iteration. In the seahorse-valley example above it skips 9,005 of up to 50,000 iterations and cuts the frame time from 2.7 s to 1.85 s.
- **Reference reuse:** the reference orbit is kept while panning and zooming moderately. It is recomputed when it leaves the view, the zoom changes by 4×, or the iteration limit changes (about 25 ms for 50,000 iterations at 192 bits).
- In `auto` mode perturbation switches on below a view height of 1e-10, so it is easy to compare against plain `double` with `P`. At moderate zooms both agree except for chaotic pixels on the boundary.

### Debug view

`D` replaces the palette with a grey version of the field, tinted by how each cell's value was originally obtained. Cells keep that origin when they are carried over into later frames, so a still view keeps showing it:

![Debug view: upper half iterated, lower half mirrored, interior filled by border tracing](images/debug_view.png)

| Colour | Source |
|---|---|
| Yellow | Iterated |
| Green | Filled by border tracing |
| Magenta | Mirrored across the real axis |
| Cyan | While panning: scrolled in this frame (everything else was carried over) |

Toggling an optimization with `1`–`4` drops the cache, so its effect shows up immediately.

## Synchronization

- **External semaphores (CUDA, HIP on Windows):** Vulkan exports two binary semaphores. CUDA/HIP waits on `vulkanDone` before it overwrites the buffers, and signals `computeDone` when it has finished. The Vulkan submit waits on `computeDone`. Everything is ordered on the GPU and the CPU never blocks on the compute work.
- **CPU fallback (HIP on Linux):** ROCm ≤ 7.2 doesn't implement `hipImportExternalSemaphore` on Linux (the call hits an internal assertion; support exists only on ROCm's development branch so far). The app then waits on the frame fence before starting the kernels, and on the HIP stream before submitting to Vulkan. That's correct, but each frame is serialized. When a ROCm release adds the feature, build with `--external-semaphores`.

The interop buffers are formally handed between Vulkan and the external "queue family" (`VK_QUEUE_FAMILY_EXTERNAL`) every frame.

## Device matching

Vulkan and CUDA/HIP have to use the same physical GPU. Devices are matched by UUID first. Mesa's RADV reports a different UUID than ROCm, so the app falls back to the PCI address (`VK_EXT_pci_bus_info`).

## Limits

- Contour storage is capped at 4M segments (96 MiB). Typical isolines use a small fraction of that. If the cap is ever hit, the kernel keeps the segments that fit.
- Switching between low and full resolution, changing the cell size, or resizing the window (except with a fixed grid) waits for the GPU to go idle and reallocates the shared buffers.
- Without perturbation, `double` runs out of precision (blocky artifacts) at a view height of about 1e-13. With perturbation the limit is about 1e-280, where the per-pixel `double` deltas would start to underflow.
- Pixel iteration runs in FP64 in both modes. Pascal and RDNA consumer GPUs have low FP64 throughput, so deep zooms that need tens of thousands of iterations take seconds per full-res frame. Pan reuse and border tracing help most there.
- The reference orbit is computed synchronously on the CPU. With very high iteration limits (hundreds of thousands), recomputing it causes a short stall.

## Project layout

```
nobcpp.cpp            build script: backend detection, SDL3 download, shader compilation
nobcpp.hpp            the build system (https://github.com/FelixKimmerle/nobcpp)
shaders/line.vert     segment → screen-space quad expansion
shaders/line.frag     flat contour colour
src/main.cpp          SDL3 window, Vulkan setup, interop export, frame planning, input, CLI
src/gpu_compute.hpp   plain C++ interface to the compute side (no CUDA/HIP headers)
src/gpu_compute.cu    kernels (iteration, border tracing, mirror, colour, marching squares),
                      external memory/semaphore import (built as CUDA or HIP)
src/perturbation.*    reference orbit + series approximation (host)
src/bigfixed.hpp      arbitrary-precision fixed-point numbers for the view center / reference
src/gpu_compat.hpp    gpu* → cuda* / hip* API mapping
src/shared_types.hpp  LineVertex, DrawIndirectCmd, packRGBA (shared host/device)
```

Only `gpu_compute.cu` goes through nvcc or hipcc. SDL, Vulkan and `windows.h` are compiled by the normal host compiler, which keeps the build simple on Windows with MSVC.
