cmake_minimum_required(VERSION 3.22)
project(webgpu-native-examples LANGUAGES C CXX)

# Default to a debug build for single-configuration generators.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Debug CACHE STRING "Build type" FORCE)
  set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS
               Debug Release RelWithDebInfo MinSizeRel)
endif()

# Normalized CPU architecture, used for the dist/ layout.
string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" NATIVE_ARCH)
if(NATIVE_ARCH MATCHES "^(amd64|x86_64)$")
  set(NATIVE_ARCH x86_64)
elseif(NATIVE_ARCH MATCHES "^(arm64|aarch64)$")
  set(NATIVE_ARCH arm64)
endif()

# ==============================================================================
# Dependencies
# ==============================================================================

# Google Dawn, the WebGPU implementation, built from source as one shared
# library (webgpu_dawn). Only what the examples need is enabled: no samples,
# tests, command line tools, protobuf based tooling or OpenGL(ES) backend (and
# with it no GLSL writer/validator). The native backend of the platform
# (Vulkan, D3D12 or Metal) keeps its default.
set(DAWN_FETCH_DEPENDENCIES ON) # fetch_dawn_dependencies.py, no depot_tools
set(DAWN_BUILD_MONOLITHIC_LIBRARY SHARED)
set(DAWN_BUILD_SAMPLES OFF)
set(DAWN_BUILD_TESTS OFF)
set(DAWN_BUILD_PROTOBUF OFF)
set(DAWN_ENABLE_DESKTOP_GL OFF)
set(DAWN_ENABLE_OPENGLES OFF)
set(TINT_BUILD_CMD_TOOLS OFF)
set(TINT_BUILD_TESTS OFF)
set(TINT_BUILD_GLSL_VALIDATOR OFF)
# Always use the Vulkan headers Dawn fetched, never an older system copy.
set(CMAKE_DISABLE_FIND_PACKAGE_VulkanHeaders ON)

# On Linux Dawn builds GLFW with X11 and Wayland support. The Wayland part of
# GLFW's native API needs wayland-client.h; without it use X11 only.
if(UNIX AND NOT APPLE)
  find_path(WAYLAND_CLIENT_INCLUDE_DIR wayland-client.h)
  if(NOT WAYLAND_CLIENT_INCLUDE_DIR)
    set(DAWN_USE_WAYLAND OFF)
  endif()
endif()

add_subdirectory(external/dawn EXCLUDE_FROM_ALL)

# cimgui: C wrapper for Dear ImGui
set(IMGUI_STATIC ON CACHE BOOL "Build cimgui as static library")
add_subdirectory(external/cimgui EXCLUDE_FROM_ALL)
if(NOT MSVC AND TARGET cimgui)
  target_compile_options(cimgui PRIVATE -w)
endif()

# ==============================================================================
# Project-wide settings (after the dependencies, which have their own)
# ==============================================================================

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

# Executables land directly in the binary directory. Use the CMake presets
# (CMakePresets.json) for the canonical layout:
#   cmake --preset x64-debug    -> build/x86_64/debug/
#   cmake --preset x64-release  -> build/x86_64/release/
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

include(CheckIPOSupported)
check_ipo_supported(RESULT HAS_IPO OUTPUT IPO_OUTPUT LANGUAGES C)
if(HAS_IPO)
  set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
  set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELWITHDEBINFO ON)
  set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_MINSIZEREL ON)
endif()

# ==============================================================================
# Shared example code
#
# The code every example uses is compiled once into static libraries instead of
# once per executable. Linking only pulls in the objects an example needs.
# ==============================================================================

set(EXAMPLES_COMMON_SOURCES
  src/core/camera.c
  src/core/camera.h
  src/core/gltf_model.c
  src/core/gltf_model.h
  src/core/image_loader.c
  src/core/image_loader.h
  src/core/input.h
  src/webgpu/pbr.c
  src/webgpu/pbr.h
  src/webgpu/wgpu_common.c
  src/webgpu/wgpu_common.h
  src/examples/common_shaders.h
  src/examples/meshes.c
  src/examples/meshes.h
)
set(EXAMPLES_THIRD_PARTY_SOURCES
  external/cJSON/cJSON.c
  external/mikktspace/mikktspace.c
  external/rply/rply.c
)
add_library(examples_common STATIC
  ${EXAMPLES_COMMON_SOURCES}
  ${EXAMPLES_THIRD_PARTY_SOURCES}
)
source_group(TREE "${CMAKE_SOURCE_DIR}/src" PREFIX "src" FILES
  ${EXAMPLES_COMMON_SOURCES})

target_include_directories(examples_common PUBLIC src)
target_include_directories(examples_common SYSTEM PUBLIC
  external/cglm/include
  external/cgltf
  external/cJSON
  external/mikktspace
  external/par
  external/rply
  external/sokol
  external/stb
)
target_compile_options(examples_common PUBLIC
  "$<$<AND:$<COMPILE_LANGUAGE:C>,$<C_COMPILER_ID:MSVC>>:/W4;/fp:fast>"
  "$<$<AND:$<COMPILE_LANGUAGE:C>,$<NOT:$<C_COMPILER_ID:MSVC>>>:-Wall;-Wextra;-pedantic;-ffast-math>"
)
target_compile_definitions(examples_common PUBLIC
  "$<$<C_COMPILER_ID:MSVC>:_CRT_SECURE_NO_WARNINGS>"
)
if(UNIX AND NOT APPLE)
  target_compile_definitions(examples_common PUBLIC _POSIX_C_SOURCE=200809L)
  if(DAWN_USE_X11)
    target_compile_definitions(examples_common PUBLIC _GLFW_X11)
  endif()
  if(DAWN_USE_WAYLAND)
    target_compile_definitions(examples_common PUBLIC _GLFW_WAYLAND)
  endif()
elseif(WIN32)
  target_compile_definitions(examples_common PUBLIC _GLFW_WIN32)
elseif(APPLE)
  target_compile_definitions(examples_common PUBLIC _GLFW_COCOA)
endif()
target_link_libraries(examples_common PUBLIC webgpu_dawn glfw)

# Third-party sources: no warnings.
if(NOT MSVC)
  set_source_files_properties(${EXAMPLES_THIRD_PARTY_SOURCES}
                              PROPERTIES COMPILE_OPTIONS "-w")
endif()

# Dear ImGui based overlay (examples with USE_CIMGUI)
add_library(examples_imgui STATIC
  src/webgpu/imgui_overlay.c
  src/webgpu/imgui_overlay.h
)
target_include_directories(examples_imgui SYSTEM PUBLIC
  external/cimgui
  external/cimgui/imgui
)
target_compile_definitions(examples_imgui PUBLIC CIMGUI_DEFINE_ENUMS_AND_STRUCTS)
target_link_libraries(examples_imgui PUBLIC examples_common cimgui)

# Text overlay (examples with USE_TEXT_OVERLAY)
add_library(examples_text_overlay STATIC
  src/webgpu/text_overlay.c
  src/webgpu/text_overlay.h
)
target_link_libraries(examples_text_overlay PUBLIC examples_common)

# ==============================================================================
# Examples
# ==============================================================================

function(add_example_executable EXAMPLE_NAME)
  cmake_parse_arguments(PARSE_ARGV 1 ARG "USE_CIMGUI;USE_TEXT_OVERLAY" "" "")
  set(EXAMPLE_SOURCE "src/examples/${EXAMPLE_NAME}.c")

  add_executable(${EXAMPLE_NAME} ${EXAMPLE_SOURCE})
  target_link_libraries(${EXAMPLE_NAME} PRIVATE examples_common)
  if(ARG_USE_CIMGUI)
    target_link_libraries(${EXAMPLE_NAME} PRIVATE examples_imgui)
  endif()
  if(ARG_USE_TEXT_OVERLAY)
    target_link_libraries(${EXAMPLE_NAME} PRIVATE examples_text_overlay)
  endif()
  if(UNIX)
    # Find the shared Dawn library next to the executable when deployed.
    target_link_options(${EXAMPLE_NAME} PRIVATE "LINKER:-rpath,./")
  endif()
  # Place the example source under <example>/src/<example>.c in the project tree
  source_group("src" FILES ${EXAMPLE_SOURCE})
endfunction()

add_example_executable(a_buffer USE_CIMGUI)
add_example_executable(after_the_flood USE_CIMGUI)
add_example_executable(animometer USE_CIMGUI)
add_example_executable(aquarium USE_CIMGUI)
add_example_executable(blending USE_CIMGUI)
add_example_executable(blinn_phong_lighting USE_CIMGUI)
add_example_executable(bloom USE_CIMGUI)
add_example_executable(cameras USE_CIMGUI)
add_example_executable(cascaded_shadow_mapping USE_CIMGUI)
add_example_executable(clear_water USE_CIMGUI)
add_example_executable(clear_screen)
add_example_executable(clustered_shading USE_CIMGUI)
add_example_executable(compute_boids USE_CIMGUI)
add_example_executable(compute_cloth USE_CIMGUI)
add_example_executable(compute_metaballs USE_CIMGUI)
add_example_executable(compute_n_body USE_CIMGUI)
add_example_executable(compute_particles_easing)
add_example_executable(compute_particles_webgpu_logo)
add_example_executable(compute_particles USE_CIMGUI)
add_example_executable(compute_ray_tracing USE_CIMGUI)
add_example_executable(compute_shader USE_CIMGUI)
add_example_executable(conway_paletted_blurring)
add_example_executable(conway)
add_example_executable(coordinate_system USE_CIMGUI)
add_example_executable(cornell_box USE_CIMGUI)
add_example_executable(cube_reflection)
add_example_executable(cubemap)
add_example_executable(deferred_multi_sampling USE_CIMGUI)
add_example_executable(deferred_rendering USE_CIMGUI)
add_example_executable(deferred_shading USE_CIMGUI)
add_example_executable(deferred_shadows USE_CIMGUI)
add_example_executable(dynamic_uniform_buffer)
add_example_executable(dunes USE_CIMGUI)
add_example_executable(equirectangular_image)
add_example_executable(fluid_simulation USE_CIMGUI)
add_example_executable(fur USE_CIMGUI)
add_example_executable(game_of_life USE_CIMGUI)
add_example_executable(gears)
add_example_executable(gerstner_waves)
add_example_executable(gltf_viewer USE_CIMGUI)
add_example_executable(hello_triangle)
add_example_executable(image_blur USE_CIMGUI)
add_example_executable(imgui_overlay USE_CIMGUI)
add_example_executable(input_attachments USE_CIMGUI)
add_example_executable(instanced_cube)
add_example_executable(instancing USE_CIMGUI)
add_example_executable(metaballs USE_CIMGUI)
add_example_executable(minimal)
add_example_executable(momentous USE_CIMGUI)
add_example_executable(msaa_line)
add_example_executable(multi_sampling USE_CIMGUI)
add_example_executable(n_body_simulation)
add_example_executable(normal_map USE_CIMGUI)
add_example_executable(obj_pbr_ibl)
add_example_executable(occlusion_query USE_CIMGUI)
add_example_executable(ocean_scene USE_CIMGUI)
add_example_executable(offscreen USE_CIMGUI)
add_example_executable(oit USE_CIMGUI)
add_example_executable(out_of_bounds_viewport USE_CIMGUI)
add_example_executable(painted_ocean_scene USE_CIMGUI)
add_example_executable(parallax_mapping USE_CIMGUI)
add_example_executable(particle_system USE_CIMGUI)
add_example_executable(pipeline_constants USE_CIMGUI)
add_example_executable(pipelines USE_CIMGUI)
add_example_executable(point_light_shadows USE_CIMGUI)
add_example_executable(points USE_CIMGUI)
add_example_executable(post_processing USE_CIMGUI)
add_example_executable(primitive_picking USE_CIMGUI)
add_example_executable(pristine_grid USE_CIMGUI)
add_example_executable(prng)
add_example_executable(procedural_mesh USE_CIMGUI)
add_example_executable(projected_shadow_mapping USE_CIMGUI)
add_example_executable(quake2_renderer USE_CIMGUI)
add_example_executable(radial_blur USE_CIMGUI)
add_example_executable(raytracer)
add_example_executable(render_bundles USE_CIMGUI)
add_example_executable(reversed_z USE_CIMGUI)
add_example_executable(rock_pillars USE_CIMGUI)
add_example_executable(sampler_parameters USE_CIMGUI)
add_example_executable(screenshot USE_CIMGUI)
add_example_executable(shadertoy)
add_example_executable(shadow_mapping)
add_example_executable(shadow)
add_example_executable(skinned_mesh USE_CIMGUI)
add_example_executable(spaceship_generator USE_CIMGUI)
add_example_executable(spherical_env_mapping USE_CIMGUI)
add_example_executable(square)
add_example_executable(ssao USE_CIMGUI)
add_example_executable(stencil_buffer USE_CIMGUI)
add_example_executable(stencil_mask)
add_example_executable(subpasses USE_CIMGUI)
add_example_executable(terrain_mesh)
add_example_executable(terrain_tessellation USE_CIMGUI)
add_example_executable(text_overlay USE_TEXT_OVERLAY)
add_example_executable(text_rendering_msdf)
add_example_executable(texture_3d USE_CIMGUI)
add_example_executable(texture_array USE_CIMGUI)
add_example_executable(texture_cubemap_array USE_CIMGUI)
add_example_executable(texture_cubemap USE_CIMGUI)
add_example_executable(textured_cube)
add_example_executable(textured_quad USE_CIMGUI)
add_example_executable(tile_map)
add_example_executable(timestamp_query USE_CIMGUI)
add_example_executable(triangle)
add_example_executable(two_cubes)
add_example_executable(vertex_buffer)
add_example_executable(video_uploading USE_CIMGUI)
add_example_executable(volume_rendering_texture_3d USE_CIMGUI)
add_example_executable(voxel_airplanes USE_CIMGUI)
add_example_executable(voxel_space)
add_example_executable(water_simulation USE_CIMGUI)
add_example_executable(wireframe_vertex_pulling USE_CIMGUI)
add_example_executable(wireframe USE_CIMGUI)

# ==============================================================================
# Deployment
#
#   <build>/assets           -> symlink to assets/, so examples find their data
#   dist/assets              -> symlink to assets/
#   dist/native/<arch>/<cfg> -> symlink to the build directory
#   dist/wasm/               <- processed .wasm + HTML files (wasm/CMakeLists.txt)
# ==============================================================================

# Symlinks avoid duplicating hundreds of MB of data on every configure. A
# failure (e.g. missing privilege on Windows) is not fatal.
function(link_directory TARGET LINK)
  if(NOT EXISTS "${LINK}")
    get_filename_component(LINK_DIR "${LINK}" DIRECTORY)
    file(MAKE_DIRECTORY "${LINK_DIR}")
    file(CREATE_LINK "${TARGET}" "${LINK}" SYMBOLIC RESULT LINK_RESULT)
    if(NOT LINK_RESULT EQUAL 0)
      message(WARNING "Could not create the link ${LINK}: ${LINK_RESULT}")
    endif()
  endif()
endfunction()

set(DIST_DIR "${CMAKE_SOURCE_DIR}/dist")
string(TOLOWER "${CMAKE_BUILD_TYPE}" BUILD_TYPE_LOWER)
link_directory("${CMAKE_SOURCE_DIR}/assets" "${CMAKE_BINARY_DIR}/assets")
link_directory("${CMAKE_SOURCE_DIR}/assets" "${DIST_DIR}/assets")
link_directory("${CMAKE_BINARY_DIR}"
               "${DIST_DIR}/native/${NATIVE_ARCH}/${BUILD_TYPE_LOWER}")
