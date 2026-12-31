<img align="right" width="20%" src="https://github.com/samdauwe/webgpu-native-examples/blob/master/doc/images/webgpu-logo.png">

# WebGPU Native Examples and Demos

[![Build WebAssembly & Deploy to GitHub Pages](https://github.com/samdauwe/webgpu-native-examples/actions/workflows/pages.yml/badge.svg)](https://github.com/samdauwe/webgpu-native-examples/actions/workflows/pages.yml)
&nbsp;

A collection of open-source C99 examples for [WebGPU](https://gpuweb.github.io/gpuweb/) using [Dawn](https://dawn.googlesource.com/dawn) — Google's cross-platform WebGPU implementation. Each example is a single self-contained C source file and targets both native desktop (Linux) and WebAssembly (via [WAjic](https://github.com/schellingb/wajic)).

**[▶ Live WebAssembly demo](https://samdauwe.github.io/webgpu-native-examples/)**

> **Browser requirement:** The WebAssembly examples require a browser with WebGPU support (Chrome 113+ or Edge 113+). Firefox and most mobile browsers are not yet supported.

```mermaid
graph TB
    %% --- ACADEMIC PRESENTATION STYLE CORES ---
    classDef native fill:#E5EEF7,stroke:#4A7BB0,stroke-width:3px,color:#000,font-size:18px,font-weight:bold,padding:15px;
    classDef device fill:#7FAAD4,stroke:#2C4D75,stroke-width:3px,color:#fff,font-size:18px,font-weight:bold,padding:15px;
    classDef pass fill:#9CD095,stroke:#3F7055,stroke-width:3px,color:#000,font-size:18px,font-weight:bold,padding:15px;
    classDef cmd fill:#4E8E81,stroke:#1E4B41,stroke-width:3px,color:#fff,font-size:18px,font-weight:bold,padding:15px;
    classDef resource fill:#B9D3EE,stroke:#3B6290,stroke-width:2px,color:#000,font-size:16px,font-weight:bold,padding:12px;
    classDef config fill:#FFB380,stroke:#C45A33,stroke-width:3px,color:#000,font-size:16px,font-weight:bold,padding:12px;
    classDef queue fill:#FFE285,stroke:#BC942C,stroke-width:3px,color:#000,font-size:18px,font-weight:bold,padding:15px;

    %% --- HIGH-CONTRAST VECTOR LINKS ---
    linkStyle default stroke:#111111,stroke-width:4px;

    %% --- SECTION 1: SYSTEM INITIALIZATION ---
    subgraph TopLayer ["Surface & Driver Initialization"]
        direction LR
        Canvas["HTMLCanvasElement Context"] --- GPUDevice["GPUDevice"]
        GPUDevice --- GPUAdapter["GPUAdapter"]
        GPUAdapter --- NativeAPIs["Native Drivers (D3D12 / Metal / Vulkan)"]
    end
    class NativeAPIs native;
    class Canvas,GPUDevice,GPUAdapter device;

    %% --- SECTION 2: RESOURCE & PIPELINE PIPELINE ---
    subgraph PipelineSubsystem ["Resource & Pipeline Setup"]
        direction TB
        WGSL["WGSL Shader Source"] --> GPUShaderModule["GPUShaderModule"]
        GPUBindGroupLayout["GPUBindGroupLayout"] --> GPUPipelineLayout["GPUPipelineLayout"]
        GPUBindGroupLayout --> GPUBindGroup["GPUBindGroup"]

        GPUPipelineLayout --> GPURenderPipeline["GPURenderPipeline"]
        GPUPipelineLayout --> GPUComputePipeline["GPUComputePipeline"]
        GPUShaderModule --> GPURenderPipeline
        GPUShaderModule --> GPUComputePipeline

        subgraph RenderStates ["Pipeline States Configuration"]
            direction LR
            VState["Vertex"] --- FState["Fragment"] --- PState["Primitive"] --- DSState["Depth/Stencil"]
        end
    end
    class WGSL,GPUBindGroup,GPUBindGroupLayout,VState,FState resource;
    class GPUPipelineLayout,GPURenderPipeline,GPUComputePipeline device;
    class GPUShaderModule,PState,DSState config;

    RenderStates -.-> GPURenderPipeline

    %% --- SECTION 3: COMMAND RECORDING (COMPACT & SPEC COMPLIANT) ---
    subgraph CommandRecording ["Command Generation Engine"]
        direction LR
        GPUCommandEncoder["GPUCommandEncoder"]

        subgraph PassColumns ["Execution Passes"]
            direction TB
            subgraph ComputePass ["Compute Execution Pass"]
                direction LR
                CPEncoder["GPUComputePassEncoder"] --> CP_SetP["Set Pipeline"] --> CP_SetBG["Set BindGroup"] --> CP_Dispatch["Dispatch Workgroups"]
            end

            subgraph RenderPass ["Render Execution Pass"]
                direction LR
                RPEncoder["GPURenderPassEncoder"] --> RP_SetP["Set Pipeline"] --> RP_SetBuf["Set Buffers"] --> RP_SetBG["Set BindGroup"] --> RP_Draw["Draw / DrawIndexed"]
            end
        end

        GPUCommandEncoder -->|beginComputePass| CPEncoder
        GPUCommandEncoder -->|beginRenderPass| RPEncoder

        %% Spec Correction: Pass encoders must explicitly call .end() to transfer control back
        CPEncoder -.->|end| GPUCommandEncoder
        RPEncoder -.->|end| GPUCommandEncoder
    end
    class GPUCommandEncoder cmd;
    class CPEncoder,RPEncoder pass;
    class CP_SetP,CP_SetBG,CP_Dispatch,RP_SetP,RP_SetBuf,RP_SetBG,RP_Draw resource;

    %% --- SECTION 4: HARDWARE EXECUTION ---
    subgraph ExecutionLayer ["GPU Execution Subsystem"]
        direction LR
        GPUCommandBuffer["GPUCommandBuffer"] -->|submit| GPUQueue["GPUQueue"]
    end
    class GPUCommandBuffer device;
    class GPUQueue queue;

    %% --- EXTERNAL ARCHITECTURAL BINDINGS ---
    GPUDevice -->|createCommandEncoder| GPUCommandEncoder
    GPUComputePipeline -.-> CP_SetP
    GPURenderPipeline -.-> RP_SetP
    GPUBindGroup -.-> CP_SetBG
    GPUBindGroup -.-> RP_SetBG
    GPUCommandEncoder -->|finish| GPUCommandBuffer

    %% Overriding specific layout link index weights for dark/light consistency
    linkStyle 16,17,18,19,20,21,22 stroke:#111111,stroke-width:4px;
```

## Table of Contents

+ [Supported Platforms](#Supported-Platforms)
+ [Get the Sources](#Get-the-Sources)
+ [Building for native with Dawn](#Building-for-native-with-Dawn)
+ [Building for WebAssembly with WAjic](#Building-for-WebAssembly-with-WAjic)
+ [Building with Docker](#Building-with-Docker)
+ [Running the examples](#Running-the-examples)
+ [Project Layout](#Project-Layout)
+ [Examples](#Examples)
    + [Basics](#Basics)
    + [glTF](#glTF)
    + [Advanced](#Advanced)
    + [Performance](#Performance)
    + [Physically Based Rendering](#Physically-Based-Rendering)
    + [Deferred](#Deferred)
    + [Compute Shader](#Compute-Shader)
    + [User Interface](#User-Interface)
    + [Effects](#Effects)
    + [Misc](#Misc)
+ [Dependencies](#Dependencies)
+ [Credits](#Credits)
+ [References](#References)
+ [License](#License)

## Supported Platforms

* <img src="./doc/images/linuxlogo.png" alt="" height="16px"> GNU/Linux

## Get the Sources

This repository contains submodules for external dependencies, so when doing a fresh clone you need to clone recursively:

```
$ git clone --recursive https://github.com/samdauwe/webgpu-native-examples.git
```

Existing repositories can be updated manually:

```bash
$ git submodule update --init
```

## Building for native with Dawn

The examples use [Dawn](https://dawn.googlesource.com/dawn), Google's open-source WebGPU implementation.

### Prerequisites

**Fedora:**
```bash
sudo dnf install cmake ninja-build clang lld git python3 \
  libXi-devel libXcursor-devel libXinerama-devel libXrandr-devel \
  libxcb-devel libX11-devel libxkbcommon-devel \
  wayland-devel wayland-protocols-devel \
  vulkan-headers vulkan-loader-devel mesa-vulkan-drivers
```

**Ubuntu/Debian:**
```bash
sudo apt install cmake ninja-build clang lld git python3 \
  libxi-dev libxcursor-dev libxinerama-dev libxrandr-dev \
  libxcb1-dev libx11-dev libxkbcommon-dev \
  libwayland-dev wayland-protocols \
  libvulkan-dev mesa-vulkan-drivers
```

Dawn is built from source (Chrome 159, see `external/dawn`). The first configure
downloads Dawn's own dependencies with its `fetch_dawn_dependencies.py`, so `git`,
`python3` and a network connection are needed. Without `wayland-client.h` the
windows are created through X11 only; with it they follow the session (Wayland or X11).

### Build

```bash
# Debug build (default)
cmake --preset x64-debug
cmake --build --preset x64-debug

# Release build
cmake --preset x64-release
cmake --build --preset x64-release
```

Or without presets:
```bash
cmake -B build/x86_64/debug && cmake --build build/x86_64/debug -j$(nproc)
```

## Building for WebAssembly with WAjic

Selected examples compile to [WebAssembly](https://webassembly.org/) using
[WAjic](https://github.com/schellingb/wajic) — a lightweight C/C++ → WASM toolchain
that produces a ~5 KB runtime. The same C99 source files compile for both native and browser targets.

### Prerequisites

**Fedora:**
```bash
sudo dnf install clang lld binaryen nodejs python3 python3-cryptography
```

**Ubuntu/Debian:**
```bash
sudo apt install clang lld nodejs python3
pip install cryptography
# Install Binaryen >= version_130 from https://github.com/WebAssembly/binaryen/releases
```

The WAjic runtime and system libraries (musl libc / libcxx) are already included under `external/`.

### Build

```bash
# Configure
cmake -S wasm -B build/wasm

# Compile
cmake --build build/wasm --parallel $(nproc)
```

Or use the preset:
```bash
cmake -S wasm --preset wasm && cmake --build --preset wasm
```

Deployable output (`.wasm`, `.html`, `wajic.js`) lands in `dist/wasm/`.

### Serve locally

WebGPU requires HTTPS. A self-signed dev server is included:

```bash
python3 wasm/serve.py
```

Open **https://localhost:8443/** in Chrome 113+ or another WebGPU-capable browser.
Accept the self-signed certificate warning once.

### Adding more examples

Add one line to `wasm/CMakeLists.txt`:

```cmake
add_wajic_example(my_example src/examples/my_example.c)
```

The WASM heap is limited to 256 MB. An example that needs more sets
`HEAP_MAX_<name>` (in bytes), which is written into its HTML page.

## Building with Docker

The Docker image is based on **Fedora** and includes all tools for both native and WebAssembly builds.

```bash
# Build the image
bash ./build.sh -docker_build

# Start a container (mounts the project directory)
bash ./build.sh -docker_run
```

Inside the container:

```bash
# Native build
bash ./build.sh -webgpu_native_examples

# WebAssembly build
bash ./build.sh -webgpu_wasm_examples
```

Deployable WebAssembly output lands in `dist/wasm/`. Serve it with:

```bash
python3 wasm/serve.py
```

## Running the examples

### Linux

After building with the debug preset, executables are in `build/x86_64/debug/`. An `assets/` symlink is created there automatically:

```bash
cd build/x86_64/debug
./triangle
```

For the release preset, executables are in `build/x86_64/release/`.

## Project Layout

```bash
├─ 📂 assets/         # Assets (models, textures, shaders, etc.)
├─ 📂 build/          # CMake build directories (git-ignored)
│  ├─ 📁 x86_64/
│  │  ├─ 📁 debug/    <- native debug executables + assets symlink
│  │  └─ 📁 release/  <- native release executables + assets symlink
│  └─ 📁 wasm/        <- WAjic cmake build intermediaries
├─ 📂 dist/           # Distributable output (git-ignored)
│  ├─ 🔗 assets/      <- symlink → assets/  (shared, no disk duplication)
│  ├─ 📂 native/
│  │  └─ 📂 x86_64/
│  │     ├─ 🔗 debug/    <- symlink → build/x86_64/debug/
│  │     └─ 🔗 release/  <- symlink → build/x86_64/release/
│  └─ 📂 wasm/        <- .wasm + .html + wajic.js + assets symlink
├─ 📂 doc/            # Documentation files
│  └─ 📁 images         # WebGPU diagram, logo
├─ 📂 docker/         # Contains the Dockerfile for building Docker image
├─ 📂 external/       # Dependencies
│  ├─ 📁 cglm           # Highly Optimized Graphics Math (glm) for C
│  ├─ 📁 dawn           # WebGPU implementation (native)
│  ├─ 📁 emscripten     # musl libc / libcxx system libraries (WAjic WASM builds)
│  ├─ 📁 wajic          # WAjic runtime, headers, cmake toolchain
│  └─ 📁 ...            # Other Dependencies (cgltf, cimgui, stb, etc.)
├─ 📂 screenshots/    # Contains screenshots for each functional example
├─ 📂 src/            # Helper functions and examples source code
│  ├─ 📁 core           # Base functions (input, camera, logging, etc.)
│  ├─ 📁 examples       # Examples source code, each example is a single file
│  ├─ 📁 platforms      # Platform dependent functionality
│  └─ 📁 webgpu         # WebGPU related helper functions
│     ├─ 📄 wgpu_common.c        # Native platform layer (Dawn + GLFW)
│     └─ 📄 wgpu_common_wajic.c  # WAjic platform layer (browser canvas + events)
├─ 📂 wasm/           # WAjic WebAssembly build system entry point
│  ├─ 📄 CMakeLists.txt   # Standalone CMake project for WASM targets
│  ├─ 📄 CMakePresets.json # wasm build preset (binaryDir: build/wasm/)
│  └─ 📄 serve.py         # Local HTTPS dev server (serves dist/wasm/)
├─ 📄 .clang-format   # Clang-format file for automatically formatting C code
├─ 📄 .gitmodules     # Used Git submodules
├─ 📄 .gitignore      # Ignore certain files in git repo
├─ 📄 build.sh        # bash script to automate different aspects of the build
├─ 📄 CMakeLists.txt  # CMake build file (native / Dawn)
├─ 📄 CMakePresets.json # Native build presets (x64-debug, x64-release, …)
├─ 📄 LICENSE         # Repository License (Apache-2.0 License)
└─ 📃 README.md       # Read Me!
```

## Examples

### Basics

#### [Clear screen](src/examples/clear_screen.c)

This example shows how to set up a swap chain and clearing the screen. The screen clearing animation shows a fade-in and fade-out effect.

#### [Coordinate system](src/examples/coordinate_system.c)

Illustrates the coordinate systems used in WebGPU. WebGPU’s coordinate systems match DirectX and Metal’s coordinate systems in a graphics pipeline. Y-axis is up in normalized device coordinate (NDC): point(-1.0, -1.0) in NDC is located at the bottom-left corner of NDC. This example has several options for changing relevant pipeline state, and displaying meshes with WebGPU or Vulkan style coordinates.

Render | Depth | Texture
-------|-------|--------
![render_coordinates](https://github.com/samdauwe/webgpu-native-examples/blob/master/doc/images/render_coordinates.png) | ![depth_coordinates](https://github.com/samdauwe/webgpu-native-examples/blob/master/doc/images/depth_coordinates.png) | ![texture_coordinates](https://github.com/samdauwe/webgpu-native-examples/blob/master/doc/images/texture_coordinates.png)

#### [Minimal](src/examples/minimal.c)

Minimalistic render pipeline demonstrating how to render a full-screen colored quad.

#### [Square](src/examples/square.c)

This example shows how to render a static colored square in WebGPU with only using vertex buffers.

#### [Triangle](src/examples/triangle.c)

Basic and verbose example for getting a colored triangle rendered to the screen using WebGPU. This is meant as a starting point for learning WebGPU from the ground up.

#### [Hello Triangle](src/examples/hello_triangle.c)

This example shows rendering a basic triangle.

#### [Two cubes](src/examples/two_cubes.c)

This example shows some of the alignment requirements involved when updating and binding multiple slices of a uniform buffer.

#### [Points](src/examples/points.c)

This example shows how to render points of various sizes using a quad and instancing. You can read more details [here](https://webgpufundamentals.org/webgpu/lessons/webgpu-points.html).

#### [Cameras](src/examples/cameras.c)

This example provides example camera implementations

#### [Clear Water](src/examples/clear_water.c)

Real-time, photoreal shallow-water rendering. Features FFT ocean spectrum, refracted light caustics with chromatic dispersion, physically-based Fresnel reflections and GGX sun glints, interactive ripples (tap the water surface), a procedural pebble seabed, volumetric underwater scattering, and ACES tone-mapping with bloom. Ported from Aurélien Gironnet's single-file WebGL2 demo.

#### [Ocean Scene](src/examples/ocean_scene.c)

A real-time ocean renderer with no assets: a sunset sea with simulated waves, whitecaps, sun glitter and a physically based sky with clouds, seen through a free camera. Features a Tessendorf FFT ocean of six 256x256 cascades (patches from 1103 m down to 0.26 m) driven by a JONSWAP wind sea plus swell, a CDLOD quadtree surface mesh that reaches 160 km with continuous vertex morphing, LEAN-mapped slope moments and anisotropic sun glitter, whitecaps stored on two camera-centred world-space foam maps, a Hillaire-style atmosphere (transmittance, multiple-scattering and sky-view LUTs) with two cloud layers, an environment cube rebuilt every frame, 4x MSAA HDR rendering, an 8-level bloom chain and AgX tone mapping. Drag with the left or right mouse button to look around, WASD to move (Space/E up, Q/C down, Shift = 5x speed), mouse wheel to change the speed, H to hide the GUI. Ported from the [web-ocean](https://github.com/Noniv/web-ocean) WebGPU demo; the row FFT runs in place, the sky-view LUT is only recomputed when needed and the cloud animation no longer jumps every ten minutes.

#### [Painted Ocean Scene](src/examples/painted_ocean_scene.c)

A panoramic view over a coral reef beneath clear turquoise water and a sky of ray-marched clouds, painted entirely by fragment shaders on a single screen-covering triangle: no meshes and no depth buffer. Features a GPU flocking simulation (Craig Reynolds' boids) for the fish and the birds, branching coral marched as distance fields, parallax-shaded seabed with caustics, refraction, ray-marched clouds with their own shadow map, feathered birds and ACES tone mapping. A governor lowers the render resolution to hold 60 fps. Drag to orbit, scroll to zoom, WASD / arrow keys to travel, H to hide the GUI. Ported from the [WebGPU painted ocean scene](https://github.com/shovon/webgpu-painted-ocean-scene) demo; the animation speed is adjustable and defaults to half the original.

#### [Dynamic uniform buffers](src/examples/dynamic_uniform_buffer.c)

Dynamic uniform buffers are used for rendering multiple objects with multiple matrices stored in a single uniform buffer object. Individual matrices are dynamically addressed upon bind group binding time, minimizing the number of required bind groups.

#### [Cubemap texture](src/examples/cubemap.c)

This example shows how to render and sample from a cubemap texture.

#### [Cube Map Textures](src/examples/texture_cubemap.c)

Loads a cubemap texture from 6 individual face images and demonstrates two rendering modes: a skybox that fills the background with the environment map, and a reflective 3D object (sphere, teapot, torusknot, or venus) that samples the cubemap using the reflected view direction. Includes an ImGui panel to toggle the skybox, select the displayed object, and adjust the LOD bias for the reflection. Ported from Sascha Willems' Vulkan "texturecubemap" example.

#### [Cube Map Array Textures](src/examples/texture_cubemap_array.c)

Loads a cubemap array (3 distinct environment maps) from three horizontal-cross PNG images and demonstrates skybox and reflective rendering using `texture_cube_array`. A GUI slider selects which cubemap from the array is shown as skybox and used for reflections on the 3D object. Face extraction from each cross image is performed entirely on the GPU via a fragment-shader render pass. Ported from Sascha Willems' Vulkan "texturecubemaparray" example.

#### [Textured Cube](src/examples/textured_cube.c)

This example shows how to bind and sample textures.

#### [Textured Quad](src/examples/textured_quad.c)

This example shows how to upload a 2D texture to the GPU and display it on a quad with Phong lighting.

#### [3D Textures](src/examples/texture_3d.c)

This example demonstrates procedural 3D texture generation using fractal Perlin noise. A 128x128x128 R8 noise volume is created on the CPU and uploaded as a 3D texture. An animated depth value sweeps through the volume, revealing smoothly changing cross-sections rendered with Phong lighting on a quad.

#### [Equirectangular panorama](src/examples/equirectangular_image.c)

This example shows how to render an equirectangular panorama consisting of a single rectangular image. The equirectangular input can be used for a 360 degrees viewing experience to achieve more realistic surroundings and convincing real-time effects.

#### [Blending](src/examples/blending.c)

This example demonstrates the use of blending in WebGPU. It shows how to configure different blend operations, source factors, and destination factors for both color and alpha channels. The example displays two overlapping images with various blend modes that can be selected through a GUI.

#### [A-Buffer](src/examples/a_buffer.c)

This example demonstrates order independent transparency using a per-pixel linked-list of translucent fragments.

#### [Reversed Z](src/examples/reversed_z.c)

This example shows the use of reversed z technique for better utilization of depth buffer precision. The left column uses regular method, while the right one uses reversed z technique. Both are using depth32float as their depth buffer format. A set of red and green planes are positioned very close to each other. Higher sets are placed further from camera (and are scaled for better visual purpose). To use  reversed z to render your scene, you will need depth store value to be 0.0, depth compare function to be greater, and remap depth range by multiplying an additional matrix to your projection matrix.

#### [Sampler Parameters](src/examples/sampler_parameters.c)

Visualizes what all the sampler parameters do. Shows a textured plane at various scales (rotated, head-on, in perspective, and in vanishing perspective). The bottom-right view shows the raw contents of the 4 mipmap levels of the test texture (16x16, 8x8, 4x4, and 2x2).

#### [Wireframe and Thick-Line Rendering](src/examples/wireframe_vertex_pulling.c)

This example shows how to render a single indexed triangle model as mesh, wireframe, or wireframe with thick lines, without the need to generate additional buffers for line rendering.

Uses <a href="https://xeolabs.com/pdfs/OpenGLInsights.pdf">vertex pulling</a> to let the vertex shader decide which vertices to load, which allows us to render indexed triangle meshes as wireframes or even thick-wireframes.

<ul>
    <li>
        A normal wireframe is obtained by drawing 3 lines (6 vertices) per triangle.
        The vertex shader then uses the index buffer to load the triangle vertices in the order in which we need them to draw lines.
    </li>
    <li>
        A thick wireframe is obtained by rendering each of the 3 lines of a triangle as a quad (comprising 2 triangles).
        For each triangle of the indexed model, we are drawing a total of 3 lines/quads = 6 triangles = 18 vertices.
        Each of these 18 vertices belongs to one of three lines, and each vertex shader invocation loads the start and end of the corresponding line. The line is then projected to screen space, and the orthogonal of the screen-space line direction is used to shift the vertices of each quad into the appropriate directions to obtain a thick line.
    </li>
</ul>

#### [Wireframe](src/examples/wireframe.c)

This example demonstrates drawing a wireframe from triangles in 2 ways. Both use the vertex and index buffers as storage buffers and the use \`@builtin vertex_index)\` to index the vertex data. One method generates 6 vertices per triangle and uses line-list to draw lines. The other method draws triangles with a fragment shader that uses barycentric coordinates to draw edges as detailed [here](https://web.archive.org/web/20130424093557/http://codeflow.org/entries/2012/aug/02/easy-wireframe-display-with-barycentric-coordinates/).


#### [Out-of-bounds Viewport](src/examples/out_of_bounds_viewport.c)

WebGPU doesn't let you set the viewport’s values to be out-of-bounds. Therefore, the viewport’s values need to be clamped to the screen-size, which means the viewport values can’t be defined in a way that makes the viewport go off the screen. This example shows how to render a viewport out-of-bounds.

#### [Stencil mask](src/examples/stencil_mask.c)

Demonstrates using the stencil buffer for masking. It draws the 6 faces of a rotating cube into the stencil buffer, each with a different stencil value. Then it draws different scenes of animated objects where the stencil value matches, creating a cube-shaped window into different worlds.

#### [Stencil buffer outlines](src/examples/stencil_buffer.c)

Uses the stencil buffer and its compare functionality for rendering a 3D model with dynamic outlines. The model is first rendered with toon shading while filling the stencil buffer. A second pass then renders the model slightly extruded along its normals, but only where the stencil value was not set, creating a visible outline effect.

### glTF

These samples show how implement different features of the [glTF 2.0 3D format](https://www.khronos.org/gltf/) 3D transmission file format in detail.

#### [Skinned mesh (GLTF skinning)](src/examples/skinned_mesh.c)

Demonstrates basic GLTF loading and mesh skinning, ported from [webgl-skinning](https://webgl2fundamentals.org/webgl/lessons/webgl-skinning.html). Mesh data, per-vertex attributes, and skin inverseBindMatrices are taken from the JSON parsed from the binary output of the .glb file. Animations are generated programmatically, with animated joint matrices updated and passed to shaders per frame via uniform buffers.

#### [Clustered Forward Shading](src/examples/clustered_shading.c)

A clustered forward shading renderer using WebGPU compute shaders for light culling, with PBR (Physically Based Rendering) materials loaded from the Sponza glTF scene. Uses a 32x18x48 cluster grid to efficiently assign up to 1024 lights to screen-space tiles, with configurable debug visualizations for depth, depth slices, cluster distances, and lights per cluster. Ported from [this JavaScript implementation](https://github.com/toji/webgpu-clustered-shading) to native code.

### Advanced

#### [MSAA line](src/examples/msaa_line.c)

This example shows how to achieve [multisample anti-aliasing](https://en.wikipedia.org/wiki/Multisample_anti-aliasing)(MSAA) in WebGPU. The render pipeline is created with a sample count > 1. A new texture with a sample count > 1 is created and set as the color attachment instead of the swapchain. The swapchain is now specified as a resolve_target.

#### [Multisampling](src/examples/multi_sampling.c)

Demonstrates multisampled anti-aliasing (MSAA) using resolve attachments. Renders a glTF model (Voyager spacecraft) with 4× MSAA — the multisampled color attachment is automatically resolved to the swapchain image at the end of the render pass. Per-material textures are uploaded from the embedded glTF data and applied via Blinn-Phong shading. Includes a GUI checkbox for a sample rate shading toggle.

#### [Pipelines](src/examples/pipelines.c)

Demonstrates using different graphics pipelines within a single render pass. The treasure_smooth glTF model is rendered three times side-by-side in separate viewports with different shading techniques: Phong shading (left), toon shading (center), and wireframe rendering (right). The wireframe viewport uses a line-list topology with an edge-extracted index buffer since WebGPU does not support polygon fill mode line.

#### [Cube reflection](src/examples/cube_reflection.c)

This example shows how to create a basic reflection pipeline.

#### [Shadow mapping](src/examples/shadow_mapping.c)

This example shows how to sample from a depth texture to render shadows from a directional light source.

#### [Projected Shadow Mapping](src/examples/projected_shadow_mapping.c)

This example demonstrates projected shadow mapping with a single animated point light. A 2048x2048 depth-only shadow map is rendered in an offscreen pass, then projected onto the scene in the main pass using a bias matrix for WebGPU NDC. Includes PCF (Percentage Closer Filtering) via pipeline override constants, scene selection between two glTF models, and a debug fullscreen quad for visualizing the linearized shadow map depth. Ported from the Vulkan [Shadow mapping](src/examples/Vulkan/examples/shadowmapping/) example.

#### [Cascaded Shadow Mapping](src/examples/cascaded_shadow_mapping.c)

This example implements cascaded shadow mapping (CSM) for directional light sources. The camera frustum is split into four sub-frustums using the GPU Gems 3 logarithmic/uniform hybrid partitioning scheme, each receiving its own full-resolution depth layer in a 2048x2048 layered depth texture array. The fragment shader selects the appropriate cascade based on view-space depth and samples the shadow map via textureLoad. Includes an ImGui overlay with controls for the split lambda, cascade coloring, PCF toggle, and a debug depth map display per cascade. Ported from the Vulkan [Cascaded shadow mapping](src/examples/Vulkan/examples/shadowmappingcascade/) example.

#### [Point Light Shadows](src/examples/point_light_shadows.c)

This example demonstrates omnidirectional shadow mapping from a point light source using a dynamic cube map. The scene is rendered six times from the light's perspective into each face of a 1024x1024 R32Float cube map, storing the linear distance from the light to each fragment. In the main scene pass, the cube map is sampled using the world-space light-to-fragment direction vector to determine shadowing. The point light orbits in a small circle, producing animated shadows on all surrounding geometry. Includes a debug mode to visualize all six cube map faces. Ported from the Vulkan [Omnidirectional shadow mapping](src/examples/Vulkan/examples/shadowmappingomni/) example.

#### [Pipeline Constants](src/examples/pipeline_constants.c)

Demonstrates using WebGPU pipeline override constants (WGSL `override`) to create multiple render pipelines from a single "uber" shader. A glTF scene is rendered three times side-by-side in separate viewports, each using a different lighting model selected at pipeline creation time via `WGPUConstantEntry`: Phong shading (left), toon shading with configurable desaturation (center), and textured lighting using a metalplate colormap (right). This is the WebGPU equivalent of Vulkan specialization constants (`VkSpecializationInfo`). Ported from the Vulkan [Specialization constants](src/examples/Vulkan/examples/specializationconstants/) example.

#### [Primitive Picking](src/examples/primitive_picking.c)

This example demonstrates primitive picking by computing a primitive ID from vertex_index (since primitive_id builtin requires experimental extensions). Each primitive's unique ID is rendered to a texture, which is then read at the current cursor/touch location to determine which primitive has been selected. That primitive is highlighted in yellow when rendering the next frame.

#### [Screenshot](src/examples/screenshot.c)

Demonstrates how to capture the current framebuffer and save it to disk as a PPM image. The scene renders a Chinese Dragon glTF model with Phong shading (per-vertex color plus ambient/diffuse/specular lighting computed in view space). Each frame the scene is rendered to an offscreen RGBA8Unorm texture with `CopySrc` usage, which is then blitted to the swapchain via a fullscreen triangle. Pressing the "Take Screenshot" GUI button triggers a `CopyTextureToBuffer` into a CPU-mappable staging buffer; the buffer is mapped asynchronously via `wgpuBufferMapAsync` and the pixel data is written out as `screenshot.ppm` without blocking the render loop.

#### [Offscreen Rendering](src/examples/offscreen.c)

Demonstrates offscreen rendering and real-time mirror reflections. A Chinese Dragon glTF model is rendered into a fixed 512×512 RGBA8Unorm offscreen framebuffer with a Y-flipped model matrix (scale Y by −1) to produce a reflection image. In the main pass, the mirror plane samples the offscreen texture via projective texturing with a 7×7 box blur for a soft-edge effect; the lit dragon is then rendered above the plane. A debug mode (toggled via ImGui checkbox) replaces the scene with a fullscreen triangle displaying the raw offscreen texture. Ported from the Vulkan [Offscreen rendering](src/examples/Vulkan/examples/offscreen/) example.

#### [Bloom (Fullscreen Blur)](src/examples/bloom.c)

This example implements a bloom post-processing effect using a separable two-pass Gaussian blur. A glTF model's emissive (glow) parts are first rendered to an offscreen texture, then blurred vertically and horizontally via fullscreen passes with additive blending. The final scene composites the blurred glow on top of the Phong-lit model and a cubemap skybox. Includes ImGui controls for toggling bloom and adjusting blur intensity.

#### [Radial Blur](src/examples/radial_blur.c)

Demonstrates a fullscreen radial blur post-processing effect. The scene is rendered into an offscreen framebuffer where bright emitters are detected by vertex color. A fullscreen triangle then applies a 32-sample radial blur to the offscreen texture and composites it onto the Phong-lit scene with additive blending. Includes ImGui controls for toggling the blur, adjusting blur scale, strength, and radial origin.

#### [Input Attachments](src/examples/input_attachments.c)

Demonstrates the WebGPU equivalent of Vulkan input attachments: reading attachment contents from a previous render pass at the same pixel position. A glTF model is rendered with toon shading to offscreen color and depth textures in the first pass. A fullscreen triangle in the second pass reads those textures and applies either brightness/contrast adjustment (color attachment) or depth range visualization (depth attachment). Includes ImGui controls for selecting the attachment and adjusting post-processing parameters.

#### [Order Independent Transparency (OIT)](src/examples/oit.c)

Implements order-independent transparency using per-pixel linked lists built with atomic storage buffer operations. In the geometry pass, each fragment allocates a node in a global linked-list buffer via `atomicAdd` and chains it to the pixel's head index via `atomicExchange`, storing its color and depth — no color attachment is needed, only storage writes. A compute pass clears the head-index buffer to 0xFFFFFFFF before each frame. The compositing pass renders a fullscreen triangle whose fragment shader walks each pixel's linked list, insertion-sorts fragments by depth (back-to-front), and blends them to produce the final color. The scene renders 125 semi-transparent red spheres in a 5×5×5 grid plus 2 semi-transparent blue cubes, supporting up to 20 fragments per pixel. Includes ImGui overlay with resolution and node-count diagnostics. Ported from the Vulkan [Order Independent Transparency](src/examples/Vulkan/examples/oit/) example.

### Performance

#### [Instancing](src/examples/instanced_cube.c)

Uses the instancing feature for rendering (many) instances of the same mesh from a single vertex buffer with variable parameters.

#### [Instanced Mesh Rendering](src/examples/instancing.c)

Renders 8192 asteroid rocks orbiting a lava planet using GPU instancing. Each rock instance uses a separate per-instance vertex buffer containing world position, rotation seed, uniform scale, and a texture array layer index. Three render pipelines handle: a procedural star field backdrop (fullscreen triangle, no vertex buffers), the lava planet (single 2D texture), and the instanced rocks (5-layer 2D texture array). Per-instance local spin and global orbital speed are driven by the uniform buffer and can be paused via ImGui. Ported from the Vulkan [Instancing](src/examples/Vulkan/examples/instancing/) example.

#### [Texture Arrays and Instanced Rendering](src/examples/texture_array.c)

Demonstrates loading a 2D texture array and rendering multiple cube instances in a single draw call, where each instance samples a different layer of the array texture. The texture array is loaded from a vertically-stacked PNG atlas (7 layers × 256×256 RGBA, converted from the original KTX source). Per-instance model matrices and texture layer indices are packed into a single uniform buffer read by the vertex shader via `@builtin(instance_index)`. Ported from the Vulkan [Texture arrays](src/examples/Vulkan/examples/texturearray/) example.

#### [Timestamp query](src/examples/timestamp_query.c)

This example demonstrates using Timestamp Queries to measure the duration of a render pass.

#### [Occlusion queries](src/examples/occlusion_query.c)

This example demonstrates using Occlusion Queries.

#### [Render bundles](src/examples/render_bundles.c)

This example shows how to use render bundles. It renders a large number of meshes individually as a proxy for a more complex scene in order to demonstrate the reduction in time spent to issue render commands. (Typically a scene like this would make use of instancing to reduce draw overhead.)

### Physically Based Rendering

Physical based rendering as a lighting technique that achieves a more realistic and dynamic look by applying approximations of bidirectional reflectance distribution functions based on measured real-world material parameters and environment lighting.

#### [PBR image based lighting - OBJ Loader](src/examples/obj_pbr_ibl.c)

Physically Based Rendering with Image Based Lighting using OBJ model loader.

#### [glTF PBR Viewer](src/examples/gltf_viewer.c)

A physically based glTF 2.0 model viewer with Image Based Lighting. Loads a glTF binary (.glb) model and an HDR environment map, generates IBL textures (irradiance, prefiltered specular, BRDF LUT) on the GPU, and renders the model with a metallic-roughness PBR workflow. Features orbit camera controls (tumble, pan, zoom), normal mapping, emissive, occlusion, alpha mask/blend modes with transparent mesh depth-sorting, and environment skybox rendering with PBR Neutral tone mapping.

### Deferred

These examples use a [deferred shading](https://en.wikipedia.org/wiki/Deferred_shading) setup.

#### [Deferred rendering basics](src/examples/deferred_rendering.c)

This example shows how to do deferred rendering with webgpu. Render geometry info to multiple targets in the gBuffers in the first pass. In this sample we have 2 gBuffers for normals and albedo, along with a depth texture. And then do the lighting in a second pass with per fragment data read from gBuffers so it's independent of scene complexity. World-space positions are reconstructed from the depth texture and camera matrix. We also update light position in a compute shader, where further operations like tile/cluster culling could happen. The debug view shows the depth buffer on the left (flipped and scaled a bit to make it more visible), the normal G buffer in the middle, and the albedo G-buffer on the right side of the screen.

#### [Deferred shading](src/examples/deferred_shading.c)

This example Renders the scene into three off-screen render targets (position, normal, albedo+specular) which are then sampled in a composition pass that evaluates 6 animated point lights per pixel using Blinn-Phong shading. Debug visualization modes allow inspecting individual G-Buffer channels.

#### [Deferred shadows](src/examples/deferred_shadows.c)

This example extends deferred shading with shadow mapping from three animated spot lights. Shadow maps are stored in a layered depth texture array, with each layer rendered in a separate depth-only pass. The composition pass applies PCF-filtered shadow sampling combined with spot light attenuation. Debug visualization modes allow inspecting shadow maps and individual G-Buffer channels.

#### [Deferred multi sampling](src/examples/deferred_multi_sampling.c)

Adds multi sampling to a deferred renderer using manual resolve in the fragment shader. The G-Buffer pass renders to multisampled color attachments (position, normal, albedo) that are automatically resolved. The composition pass supports two modes: MSAA mode reads multisampled textures directly with per-sample shading, while the non-MSAA mode uses the resolved textures. Debug visualization modes allow inspecting individual G-Buffer channels and specular highlights.

#### [Screen Space Ambient Occlusion](src/examples/ssao.c)

Implements a four-pass deferred Screen Space Ambient Occlusion (SSAO) pipeline. The first pass renders the Sponza scene into a G-Buffer with position (RGBA32Float), normal, and albedo attachments. The second pass generates the SSAO term by sampling 64 hemisphere kernel samples per fragment using a randomized tangent-space rotation from an 8×8 noise texture. The third pass applies a 5×5 box blur to smooth the raw occlusion. The final composition pass combines Lambertian lighting with the blurred ambient occlusion factor. GUI controls allow toggling SSAO on/off, enabling the blur pass, and viewing the raw SSAO output. Ported from the Vulkan [SSAO example](https://github.com/SaschaWillems/VulkanSamples/tree/master/examples/ssao).

#### [Subpasses](src/examples/subpasses.c)

Demonstrates a deferred rendering pipeline combined with a forward transparency pass, ported from the Vulkan [subpasses example](https://github.com/SaschaWillems/Vulkan/tree/master/examples/subpasses). Because WebGPU has no subpass concept, the three Vulkan subpasses are mapped to three separate render passes. The first pass fills a G-Buffer with world-space position (RGBA16Float, linearized depth in alpha), normals (RGBA16Float), and vertex albedo (RGBA8Unorm). The second pass evaluates 64 randomized point lights per pixel in a fullscreen deferred composition step, reading the G-Buffer via `textureLoad()` — the WebGPU equivalent of `subpassLoad()`. The third pass renders alpha-blended glass geometry in a forward pass, discarding fragments occluded by opaque geometry using the linearized depth stored in the G-Buffer position alpha channel. A GUI panel lists the three passes and provides a button to randomize the point lights.

### Compute Shader

#### [Animometer](src/examples/animometer.c)

A WebGPU port of the Animometer MotionMark benchmark.

#### [Compute boids](src/examples/compute_boids.c)

A GPU compute particle simulation that mimics the flocking behavior of birds. A compute shader updates two ping-pong buffers which store particle data. The data is used to draw instanced particles.

#### [Cloth simulation](src/examples/compute_cloth.c)

Mass-spring-damper cloth simulation using compute shaders. A 60×60 grid of particles connected by structural and shear springs is simulated with Verlet integration. The cloth drapes over a sphere and can be affected by wind. Normals are recalculated on the GPU each frame.

#### [Image blur](src/examples/image_blur.c)

This example shows how to blur an image using a compute shader in WebGPU.

#### [Image processing](src/examples/compute_shader.c)

Uses a compute shader to apply different convolution kernels (and effects) on an input image in realtime.

#### [GPU particle system](src/examples/compute_particles.c)

Attraction based 2D GPU particle system using compute shaders. Particle data is stored in a shader storage buffer and updated on the GPU using attraction/repulsion forces. Particles are rendered as instanced billboard quads with additive blending and animated gradient coloring.

#### [GPU particle system easing](src/examples/compute_particles_easing.c)

Particle system using compute shaders. Particle data is stored in a shader storage buffer, particle movement is implemented using easing functions.

#### [GPU particle system - WebGPU logo](src/examples/compute_particles_webgpu_logo.c)

This example demonstrates rendering of particles simulated with compute shaders.

#### [N-body simulation](src/examples/n_body_simulation.c)

A simple N-body simulation based particle system implemented using WebGPU.

#### [Compute N-body](src/examples/compute_n_body.c)

N-body gravity simulation using compute shaders. Uses two compute passes (force calculation with shared memory tiling and integration) to simulate 24,576 particles attracted to six fixed points. Particles are rendered as instanced camera-facing billboard quads with a gradient color ramp.

#### [Ray tracing](src/examples/compute_ray_tracing.c)

Simple GPU ray tracer with shadows and reflections using a compute shader. No scene geometry is rendered in the graphics pass.

#### [Cornell Box](src/examples/cornell_box.c)

A classic Cornell box, using a lightmap generated using software ray-tracing.

#### [Raytracer](src/examples/raytracer.c)

WebGPU demo featuring realtime path tracing via WebGPU compute shaders.

### User Interface

#### [Text rendering MSDF](src/examples/text_rendering_msdf.c)

This example uses multichannel signed distance fields (MSDF) to render text. MSDF fonts are more complex to implement than using Canvas 2D to generate text, but the resulting text looks smoother while using less memory than the Canvas 2D approach, especially at high zoom levels. They can be used to render larger amounts of text efficiently.

The font texture is generated using [Don McCurdy's MSDF font generation tool](https://msdf-bmfont.donmccurdy.com/), which is built on [Viktor Chlumský's msdfgen library](https://github.com/Chlumsky/msdfgen).

#### [ImGui overlay](src/examples/imgui_overlay.c)

Generates and renders a complex user interface with multiple windows, controls and user interaction on top of a 3D scene. The UI is generated using [Dear ImGUI](https://github.com/ocornut/imgui) and updated each frame.

#### [Text Overlay](src/examples/text_overlay.c)

Renders a 2D text overlay on top of a 3D scene using bitmap glyph data from a [stb font file](https://nothings.org/stb/font/). The font bitmap is uploaded as an R8 texture and used for displaying text (title, frame timing, device info, model-view matrix, projected labels) in a separate render pass that loads the existing framebuffer content. A torus knot glTF model with Phong shading serves as the background scene. Ported from the Vulkan [Text rendering](src/examples/Vulkan/examples/textoverlay/) example.

### Effects

#### [CPU Based Particle System](src/examples/particle_system.c)

Simulates a campfire as a CPU-based particle system with two particle types (flame and smoke). Particles are updated every frame on the CPU and uploaded to a dynamic GPU vertex buffer. Each particle is rendered as an instanced billboard quad with rotation and size animation. A normal-mapped fireplace model serves as the environment, lit by an animated point light.

#### [Normal Mapping](src/examples/normal_map.c)

This example demonstrates multiple different methods that employ fragment shaders to achieve additional perceptual depth on the surface of a cube mesh. Demonstrated methods include normal mapping, parallax mapping, and steep parallax mapping.

#### [Post-processing](src/examples/post_processing.c)

This example shows how to use a post-processing effect to blend between two scenes. This example has been ported from [this JavaScript implementation](https://github.com/gnikoloff/webgpu-dojo/tree/master/src/examples/postprocessing-01) to native code.

#### [Spherical Environment Mapping](src/examples/spherical_env_mapping.c)

Demonstrates spherical environment mapping (matcap shading) on a glTF Chinese Dragon model. Six different material capture textures are stored in a 2D texture array, loaded from a vertically‑stacked PNG atlas. The eye‑space reflection vector is projected onto a sphere to index into the matcap texture, and a GUI slider allows switching between materials at runtime. Ported from the Vulkan [Spherical environment mapping](src/examples/Vulkan/examples/sphericalenvmapping/) example.

#### [After the Flood](src/examples/after_the_flood.c)

A walk through a half-submerged concrete city under an overcast sky, inspired by PlayCanvas' WebGL 2.0 demo [After the Flood](https://playcanv.as/e/p/44MRmJRU/). The whole world (buildings, terrain, trees, materials, lightmaps and sky) is generated at start-up from code, with textures synthesised and BC-compressed by compute shaders and lighting baked into lightmaps on the GPU. Rendering uses GPU-driven cluster culling with a hierarchical depth buffer, planar water reflections with ripples, shadow maps, volumetric fog and light shafts, bloom and HDR tone mapping. Find the red phone booth to trigger the ending flight to the lighthouse.

Controls: <kbd>W</kbd><kbd>A</kbd><kbd>S</kbd><kbd>D</kbd> walk, mouse look, <kbd>Shift</kbd> faster, <kbd>0</kbd>–<kbd>9</kbd> toggle rendering features, <kbd>F</kbd> fly, <kbd>M</kbd> menu (quality levels), <kbd>Esc</kbd> release the mouse. Requires BC texture compression and renderable `rg11b10ufloat` support.

#### [Abyssal Garden](src/examples/abyssal_garden.c)

A dreamy underwater world to swim through: swaying kelp forests, sunbeams, a sunken ship, a stone whale fluke, manta rays, fish schools and a purple grotto. Everything is generated by code (no images, models or other asset files): a compute shader sculpts the seabed, which is meshed with surface nets and decorated on the CPU with about two million kelp leaves and plants, rocks, sponges and corals. Rendering covers an animated water texture, 4x MSAA with reversed Z, a static shadow map, half-resolution volumetric light shafts, a bloom chain and dynamic resolution for 60 fps. The pipelines are compiled asynchronously, so the loading screen stays responsive. A C99 port of [Abyssal Garden](https://github.com/Noniv/abyssal-garden) by Maksymilian Dendura (MIT).

Controls: <kbd>W</kbd><kbd>A</kbd><kbd>S</kbd><kbd>D</kbd> swim, mouse look, <kbd>Q</kbd>/<kbd>E</kbd> down/up, <kbd>Shift</kbd> faster, <kbd>1</kbd>–<kbd>6</kbd> viewpoints, <kbd>H</kbd> statistics, <kbd>Esc</kbd> menu (Low, Medium and High detail).

### Misc

#### [WebGPU Gears](src/examples/gears.c)

WebGPU interpretation of [glxgears](https://linuxreviews.org/Glxgears). Procedurally generates and animates multiple gears.

#### [Video uploading](src/examples/video_uploading.c)

This example shows how to upload video frame to WebGPU.

giraffe by [Taryn Elliott](https://www.pexels.com/video/giraffe-walking-in-the-forest-5214261/).
lake by [Fabio Casati](https://commons.wikimedia.org/wiki/File:Video_360%C2%B0._Timelapse._Bled_Lake_in_Slovenia..webm), [CC BY 3.0](https://creativecommons.org/licenses/by/3.0)

#### [Shadertoy](src/examples/shadertoy.c)

Minimal "[Shadertoy](https://www.shadertoy.com/) launcher" using WebGPU, demonstrating how to load an example Shadertoy shader '[Seascape](https://www.shadertoy.com/view/Ms2SD1)'.

#### [Gerstner Waves](src/examples/gerstner_waves.c)

WebGPU implementation of the [Gerstner Waves algorithm](https://en.wikipedia.org/wiki/Trochoidal_wave). This example has been ported from [this JavaScript implementation](https://github.com/artemhlezin/webgpu-gerstner-waves) to native code.

#### [Terrain Mesh](src/examples/terrain_mesh.c)

This example shows how to render an infinite landscape for the camera to meander around in. The terrain consists of a tiled planar mesh that is displaced with a heightmap. More technical details can be found on [this page](https://metalbyexample.com/webgpu-part-two/) and [this one](https://blogs.igalia.com/itoral/2016/10/13/opengl-terrain-renderer-rendering-the-terrain-mesh/).

#### [Terrain Tessellation](src/examples/terrain_tessellation.c)

Renders a terrain with height-map based vertex displacement, multi-layered texturing and distance fog. Since WebGPU has no tessellation shaders, a GPU compute shader samples the heightmap and computes Sobel-filter normals per vertex each frame, mimicking the Vulkan TCS/TES pipeline. A tessellation toggle switches between a fine 256×256 grid and a coarse 64×64 grid while keeping full displacement. Includes a skysphere, a wireframe toggle and an interactive GUI. Ported from the Vulkan [Dynamic terrain tessellation](src/examples/Vulkan/examples/terraintessellation/) example.

#### [Pseudorandom number generation (PRNG)](src/examples/prng.c)

A WebGPU example demonstrating pseudorandom number generation on the GPU. A [32-bit PCG hash](https://www.reedbeta.com/blog/hash-functions-for-gpu-rendering/) is used which is fast enough to be useful for real-time, while also being high-quality enough for almost any graphics use-case.

#### [Conway's Game of Life](src/examples/game_of_life.c)

This example shows how to make Conway's game of life. First, use compute shader to calculate how cells grow or die. Then use render pipeline to draw cells by using instance mesh.

#### [Conway Game Of Life](src/examples/conway.c)

A binary Conway [game of life](https://en.wikipedia.org/wiki/Conway%27s_Game_of_Life). This example has been ported from [this JavaScript implementation](https://github.com/Palats/webgpu/blob/main/src/demos/conway.ts) to native code.

#### [Conway Game Of Life With Paletted Blurring Over Time](src/examples/conway_paletted_blurring.c)

A conway [game of life](https://en.wikipedia.org/wiki/Conway%27s_Game_of_Life) with paletted blurring over time. This example has been ported from [this JavaScript implementation](https://github.com/Palats/webgpu/blob/main/src/demos/conway2.ts) to native code.

#### [Compute Metaballs](src/examples/compute_metaballs.c)

WebGPU demo featuring marching cubes and bloom post-processing via compute shaders, physically based shading, deferred rendering, gamma correction and shadow mapping. This example has been ported from [this TypeScript implementation](https://github.com/gnikoloff/webgpu-compute-metaballs) to native code. More implementation details can be found in [this blog post](https://archive.georgi-nikolov.com/project/webgpu-metaballs).

#### [Metaballs](src/examples/metaballs.c)

Real-time metaball rendering using marching cubes on the CPU, with tri-planar texture mapping on the GPU. Animated blobs that merge and split are rendered with selectable textures (lava, slime, water) inside a point-lit dungeon environment loaded from glTF, with instanced light sprites and an interactive orbit camera. This example has been ported from [this JavaScript implementation](https://github.com/toji/webgpu-metaballs) to native code.

#### [Momentous](src/examples/momentous.c)

GPU-driven particle system reimplementation of the particle effect from "fr-059: momentum" by Farbrausch/ryg. 48 K small cubes are integrated on the GPU each frame using verlet integration driven by a procedurally generated divergence-free 3-D force field, creating an organic, flowing motion. Each cube is oriented along its velocity direction and lit using a tri-light shading model with derivative-based faceted normals. This example has been ported from [this D3D10 implementation](https://github.com/rygorous/momentous) to native WebGPU.

#### [Dunes Rendering](src/examples/dunes.c)

Demonstrates a procedurally animated desert dunes scene using the WebGPU graphics API. Features multi-textured terrain with slope-based shading and wind-driven sand animation, palm trees with alpha-tested transparency, two animated birds with morph-target frame interpolation, a dust particle system with soft-edge depth compositing, a sky sphere, and an additive-blended sun flare. Four time-of-day presets are provided (Night, Day, Sunset, Sunrise) with automatic camera rotation or random viewpoint cycling modes. Ported from the [WebGL Dunes demo](https://github.com/keaukraine/webgl-dunes).

#### [Floating Rock Pillars](src/examples/rock_pillars.c)

Demonstrates an animated floating islands scene rendered with WebGPU. Features five groups of instanced rock pillars with vertex lighting and grass blending, instanced alpha-tested foliage (ferns and pine trees), a morph-animated bird system with flock simulation, billboard cloud/smoke particles with soft-particle depth compositing, a cubemap skybox and height-based fog that blends into the sky colour, and procedurally placed instances along a parametric spline path. Four time-of-day presets (Sunrise, Day, Sunset, Night) and a rotating spline camera are provided. Ported from the [WebGL Rock Pillars demo](https://github.com/keaukraine/webgl-rock-pillars).

#### [Fluid Simulation](src/examples/fluid_simulation.c)

WebGPU demo featuring an implementation of Jos Stam's ["Real-Time Fluid Dynamics for Games" paper](https://www.dgp.toronto.edu/public_user/stam/reality/Research/pdf/GDC03.pdf). This example has been ported from [this JavaScript implementation](https://github.com/indiana-dev/WebGPU-Fluid-Simulation) to native code.

#### [Fur Rendering](src/examples/fur.c)

Demonstrates GPU-accelerated fur/grass rendering using the "shell fur" technique. The model geometry is rendered in multiple instanced passes, each displacing vertices outward along the surface normals by an increasing amount, creating layered fur shells. A sinusoidal wave animation driven by time and per-vertex random coefficients simulates wind-blown movement. Five fur presets are provided (Leopard, Cow, Chick, Timber Wolf, Moss) with interactive controls for layer count and thickness. Ported from the [WebGL 2 Fur demo](https://github.com/keaukraine/webgl-fur).

#### [Vertex Buffer](src/examples/vertex_buffer.c)

This example shows how to map a GPU buffer and use the function wgpuBufferGetMappedRange. This example is based on the [vertex_buffer](https://github.com/juj/wasm_webgpu/blob/main/samples/vertex_buffer/vertex_buffer.c) test case.

#### [Spaceship Generator](src/examples/spaceship_generator.c)

Procedurally generated spaceships flying through a procedurally generated space skybox. The ship generator is a port of the Blender script [SpaceshipGenerator](https://github.com/a1studmuffin/SpaceshipGenerator): it reproduces Python's seeded random numbers and Blender's mesh editing, so a seed gives the same ship as the original script (down to fine surface noise). The sky is a port of [space-3d](https://github.com/wwwtyro/space-3d) (point stars, bright stars, nebulae and a sun), matching it pixel for pixel. Rendering uses GPU skybox generation, compute-based image-based lighting, shadow mapping, render bundles and HDR bloom. Drag to orbit, scroll to zoom, press space to hide the GUI. Seeds can be passed as `spaceship_generator [ship_seed] [space_seed]`, or as URL parameters in the WebAssembly build.

#### [Procedural Mesh](src/examples/procedural_mesh.c)

This example shows how to efficiently draw several procedurally generated meshes. The [par_shapes](https://prideout.net/shapes) library is used to generate parametric surfaces and other simple shapes.

#### [Tile Map](src/examples/tile_map.c)

This example shows how to render tile maps using WebGPU. The map is rendered using two textures. One is the tileset, the other is a texture representing the map itself. Each pixel encodes the x/y coords of the tile from the tileset to draw. The example code has been ported from [this JavaScript implementation](https://github.com/toji/webgpu-test/tree/main/webgpu-tilemap) to native code. More implementation details can be found in [this blog post](https://blog.tojicode.com/2012/07/sprite-tile-maps-on-gpu.html).

#### [Blinn-Phong Lighting](src/examples/blinn_phong_lighting.c)

This example demonstrates how to render a torus knot mesh with Blinn-Phong lighting model. A small sphere represents the orbiting light source position. The scene includes diffuse texturing, ambient lighting, and specular highlights using the Blinn-Phong BRDF with point light attenuation and gamma correction. Lighting parameters such as shininess, light flux, and ambient color can be adjusted interactively via the GUI.

#### [Pristine Grid](src/examples/pristine_grid.c)

A simple WebGPU implementation of the "Pristine Grid" technique described in [this wonderful little blog post](https://bgolus.medium.com/the-best-darn-grid-shader-yet-727f9278b9d8). The example code has been ported from [this JavaScript implementation](https://github.com/toji/pristine-grid-webgpu) to native code.

#### [Voxel Airplanes](src/examples/voxel_airplanes.c)

Demonstrates a voxel airplane formation scene using the WebGPU graphics API. Features 9 voxel airplane models with packed normal+color vertices, 6 formation types (Single, Triangle, Large Triangle, Diamond, Cross, Line), animated propellers and plane wonder motion, fly-in/fly-away transitions between planes, scrolling blocky-filtered terrain (13 terrain presets) with noise-masked transitions, wind stripe and cloud billboard effects with additive blending, and a rotating orbit camera. Ported from the [WebGL Voxel Airplanes demo](https://keaukraine.medium.com/voxel-airplanes-3d-webgl-demo-d210d5dfa54e).

#### [Voxel Space](src/examples/voxel_space.c)

This example shows a voxel-based terrain rendering technique using WebGPU compute shaders. The terrain is rendered using a height map and color map, similar to the classic Comanche game. The example code has been ported from [this JavaScript implementation](https://github.com/s-macke/VoxelSpace) to native code.

#### [Shadow](src/examples/shadow.c)

This example demonstrates shadow mapping using a depth texture array. Multiple lights cast shadows on a scene with a plane and rotating cubes. The example code has been ported from [this Rust implementation](https://github.com/gfx-rs/wgpu/blob/trunk/examples/features/src/shadow) to native C99 code.


#### [Water Simulation](src/examples/water_simulation.c)

A real-time interactive water simulation using WebGPU. Simulates realistic water physics, reflections, refractions, and caustics in a tiled pool scene. Features include interactive ripples, a draggable floating sphere, dynamic lighting, and camera controls. Based on [Evan Wallace's WebGL Water demo](https://madebyevan.com/webgl-water/).

#### [Aquarium](src/examples/aquarium.c)

Aquarium is a complete port of the classic WebGL Aquarium to modern WebGPU, showcasing advanced rendering techniques and efficient GPU programming.

#### [Quake 2 Renderer](src/examples/quake2_renderer.c)

A Quake 2 BSP map renderer using native C99 WebGPU. Loads BSP geometry and textures from a Quake 2 PAK archive, renders the world with static lightmaps packed into a single atlas, skybox from PCX environment maps, and animated MD2 models placed at BSP entity locations with frame-by-frame interpolation. Uses PVS (Potentially Visible Set) cluster-based culling combined with distance culling to render only a small sector of the map depending on the player location. Features free-roam camera navigation, wireframe overlay, colored face visualization, collision volume display, and an ImGui debug GUI.

#### [Volume Rendering - 3D Texture](src/examples/volume_rendering_texture_3d.c)

This example shows how to render volumes with WebGPU using a 3D texture. It demonstrates simple direct volume rendering for photometric content through ray marching in a fragment shader, where a full-screen triangle determines the color from ray start and step size values as set in the vertex shader. This implementation employs data from the BrainWeb Simulated Brain Database, with decompression streams, to save disk space and network traffic.

## Dependencies

Just like all software, WebGPU Native Examples and Demos are built on the shoulders of incredible people! Here's a list of the used libraries.

### System ###

* [CMake](https://cmake.org) (>= 3.17)
* [FFmpeg](https://www.ffmpeg.org/) used for video decoding (optional)

### Available as git submodules or folders ###

* [basisu](https://github.com/BinomialLLC/basis_universal): Single File Basis Universal Transcoder.
* [cglm](https://github.com/recp/cglm): Highly Optimized Graphics Math (glm) for C.
* [cgltf](https://github.com/jkuhlmann/cgltf): Single-file glTF 2.0 loader and writer written in C99.
* [cimgui](https://github.com/cimgui/cimgui): c-api for [Dear ImGui](https://github.com/ocornut/imgui)
* [cJSON](https://github.com/DaveGamble/cJSON): Ultralightweight JSON parser in ANSI C.
* [ktx](https://github.com/KhronosGroup/KTX-Software): KTX (Khronos Texture) Library and Tools
* [rply](http://w3.impa.br/~diego/software/rply/): ANSI C Library for PLY file format input and output
* [sc](https://github.com/tezc/sc): Portable, stand-alone C libraries and data structures. (C99)
* [stb](https://github.com/nothings/stb): stb single-file public domain libraries for C/C++

## Credits

A huge thanks to the authors of the following repositories who demonstrated the use of the [WebGPU API](https://webgpu.dev/) and how to create a minimal example framework:
* [wgpu-rs](https://github.com/gfx-rs/wgpu-rs)
* [webgpu-samples](https://github.com/austinEng/webgpu-samples)
* [Vulkan C++ examples and demos](https://github.com/SaschaWillems/Vulkan)
* [Awesome WebGPU](https://github.com/mikbry/awesome-webgpu)
* [Markus Schütz](https://github.com/m-schuetz) ([@m_schuetz](https://twitter.com/m_schuetz))

## References

* [WebGPU - Chrome Platform Status](https://chromestatus.com/feature/6213121689518080#details)
* [What's New in WebGPU - Chrome 149-150](https://developer.chrome.com/blog/new-in-webgpu-149-150?hl=nl#whats-new)

## License

Open-source under [Apache 2.0 license](http://www.tldrlegal.com/license/apache-license-2.0-%28apache-2.0%29).
