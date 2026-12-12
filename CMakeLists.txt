cmake_minimum_required(VERSION 3.22)
set(NAME webgpu-native-examples)
project(${NAME} LANGUAGES C CXX)

# Build type
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Debug)
endif()

# Architecture string.
set(ARCH "${CMAKE_SYSTEM_PROCESSOR}" CACHE STRING "Override CPU architecture")
string(TOLOWER "${ARCH}" ARCH_LOWER)
string(REGEX REPLACE "amd64" "x86_64" KERNEL_ARCH "${ARCH_LOWER}")

if("${KERNEL_ARCH}" STREQUAL "x86_64")
  set(ARCH "x64")
else()
  message(FATAL_ERROR "Unsupported ARCH: ${KERNEL_ARCH}")
endif()

# Build output directory — executables land directly in the cmake binary dir.
# Use CMake presets (CMakePresets.json) for the canonical layout:
#   cmake --preset x64-debug    -> build/x86_64/debug/
#   cmake --preset x64-release  -> build/x86_64/release/
set(BUILD_DIR ${CMAKE_BINARY_DIR})

# Deployment directory for distributable artifacts
set(DIST_DIR "${CMAKE_SOURCE_DIR}/dist")

# Lowercase build type for dist sub-path
string(TOLOWER "${CMAKE_BUILD_TYPE}" BUILD_TYPE_LOWER)

# ==============================================================================
# Dependencies
# ==============================================================================

# cJSON: Ultralightweight JSON parser in ANSI C.
set(CJSON_SOURCES
    external/cJSON/cJSON.c
)

# Google Dawn
set(DAWN_FETCH_DEPENDENCIES ON)
set(DAWN_BUILD_MONOLITHIC_LIBRARY SHARED)
add_subdirectory(external/dawn EXCLUDE_FROM_ALL)

# cimgui: C wrapper for Dear ImGui
set(IMGUI_STATIC ON CACHE BOOL "Build cimgui as static library")
add_subdirectory(external/cimgui EXCLUDE_FROM_ALL)
if(NOT MSVC AND TARGET cimgui)
  target_compile_options(cimgui PRIVATE -w)
endif()

# rply
set(RPLY_SOURCES
    external/rply/rply.c
)

# Suppress warnings for external libraries
if(NOT MSVC)
  set_source_files_properties(
    ${RPLY_SOURCES}
    ${CJSON_SOURCES}
    external/mikktspace/mikktspace.c
    PROPERTIES
    COMPILE_FLAGS "-w"
  )
endif()

# ==============================================================================
# Common headers and sources
# ==============================================================================

set(COMMON_HEADERS
    src/core/camera.h
    src/core/gltf_model.h
    src/core/image_loader.h
    src/core/input.h
    src/webgpu/pbr.h
    src/webgpu/wgpu_common.h
    src/examples/common_shaders.h
    src/examples/meshes.h
)

set(COMMON_SOURCES
    src/core/camera.c
    src/core/gltf_model.c
    src/core/image_loader.c
    src/webgpu/pbr.c
    src/webgpu/wgpu_common.c
    src/examples/meshes.c
    external/mikktspace/mikktspace.c
)

# ==============================================================================
# Function to add example executables
# ==============================================================================
function(add_example_executable EXAMPLE_NAME)
    # Parse optional arguments
    cmake_parse_arguments(ARG "USE_CIMGUI;USE_TEXT_OVERLAY" "" "" ${ARGN})
    set(EXAMPLE_SOURCE "src/examples/${EXAMPLE_NAME}.c")

    # Prepare source list
    set(EXAMPLE_SOURCES
        ${COMMON_HEADERS}
        ${COMMON_SOURCES}
        ${EXAMPLE_SOURCE}
        ${CJSON_SOURCES}
        ${RPLY_SOURCES}
    )

    # Add imgui_overlay sources if using cimgui
    if(ARG_USE_CIMGUI)
        list(APPEND EXAMPLE_SOURCES
            src/webgpu/imgui_overlay.h
            src/webgpu/imgui_overlay.c
        )
    endif()

    # Add text_overlay sources if using text overlay
    if(ARG_USE_TEXT_OVERLAY)
        list(APPEND EXAMPLE_SOURCES
            src/webgpu/text_overlay.h
            src/webgpu/text_overlay.c
        )
    endif()

    add_executable(${EXAMPLE_NAME} ${EXAMPLE_SOURCES})
    set_target_properties(${EXAMPLE_NAME} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${BUILD_DIR}
        C_STANDARD 99
        C_STANDARD_REQUIRED ON
        C_EXTENSIONS OFF
    )
    if(CMAKE_BUILD_TYPE MATCHES "Release|RelWithDebInfo|MinSizeRel")
        set_target_properties(${EXAMPLE_NAME} PROPERTIES
            INTERPROCEDURAL_OPTIMIZATION ON
        )
    endif()
    # ==============================================================================
    # Target compilation options
    # ==============================================================================
    if(MSVC)
        target_compile_options(${EXAMPLE_NAME} PRIVATE /W4 /D_CRT_SECURE_NO_WARNINGS)
        target_compile_options(${EXAMPLE_NAME} PRIVATE /fp:fast)
    else()
        target_compile_options(${EXAMPLE_NAME} PRIVATE -Wall -Wextra -pedantic)
        target_compile_options(${EXAMPLE_NAME} PRIVATE -ffast-math)
    endif()
    if(UNIX AND NOT APPLE)
        target_compile_options(${EXAMPLE_NAME} PRIVATE -D_POSIX_C_SOURCE=200809L)
        target_compile_definitions(${EXAMPLE_NAME} PRIVATE _GLFW_X11)
    endif()
    if(WIN32)
        target_compile_definitions(${EXAMPLE_NAME} PRIVATE _GLFW_WIN32)
    elseif(APPLE)
        target_compile_definitions(${EXAMPLE_NAME} PRIVATE _GLFW_COCOA)
    endif()
    # ==============================================================================
    # Include directories
    # ==============================================================================
    target_include_directories(${EXAMPLE_NAME}
        PRIVATE ${PROJECT_SOURCE_DIR}/src
    )
    # Add cimgui includes if requested (SYSTEM suppresses warnings from 3rd-party headers)
    if(ARG_USE_CIMGUI)
        target_include_directories(${EXAMPLE_NAME} SYSTEM
            PRIVATE ${PROJECT_SOURCE_DIR}/external/cimgui
            PRIVATE ${PROJECT_SOURCE_DIR}/external/cimgui/imgui
        )
        target_compile_definitions(${EXAMPLE_NAME} PRIVATE CIMGUI_DEFINE_ENUMS_AND_STRUCTS)
    endif()
    target_include_directories(${EXAMPLE_NAME} SYSTEM
        PRIVATE external/cglm/include
        PRIVATE external/cgltf
        PRIVATE external/cJSON
        PRIVATE external/mikktspace
        PRIVATE external/par
        PRIVATE external/rply
        PRIVATE external/sokol
        PRIVATE external/stb
    )
    # ==============================================================================
    # Link libraries
    # ==============================================================================
    if(WIN32)
        # nothing to do for now
    else()
        set_target_properties(${EXAMPLE_NAME} PROPERTIES LINK_FLAGS "-Wl,-rpath,./")
    endif()

    target_link_libraries(${EXAMPLE_NAME} PRIVATE
      webgpu_dawn
      webgpu_glfw
      glfw
    )
    # Link cimgui if requested
    if(ARG_USE_CIMGUI)
        target_link_libraries(${EXAMPLE_NAME} PRIVATE cimgui)
    endif()
    # ==============================================================================
    # IDE support
    # ==============================================================================
    # Place the example source under <example>/src/<example>.c in the project tree
    source_group("src" FILES ${EXAMPLE_SOURCE})
endfunction()

# Examples
add_example_executable(a_buffer USE_CIMGUI)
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
# IDE support
# ==============================================================================

source_group(TREE "${CMAKE_SOURCE_DIR}/src" FILES ${HEADERS} ${SOURCES})

# ==============================================================================
# Deployment
# ==============================================================================

# Symlink assets/ into the build directory so examples find textures/models
# without duplicating hundreds of MB of data on every configure.
if(NOT EXISTS "${BUILD_DIR}/assets")
    file(CREATE_LINK "${CMAKE_SOURCE_DIR}/assets" "${BUILD_DIR}/assets" SYMBOLIC)
endif()

# ---------------------------------------------------------------------------
# dist/ layout
#   dist/assets/             -> symlink to project assets/
#   dist/native/x86_64/debug -> symlink to build dir (native executables)
#   dist/wasm/               <- processed .wasm + HTML files (wasm CMakeLists)
# ---------------------------------------------------------------------------
file(MAKE_DIRECTORY "${DIST_DIR}/native/${KERNEL_ARCH}")
if(NOT EXISTS "${DIST_DIR}/assets")
    file(CREATE_LINK "${CMAKE_SOURCE_DIR}/assets" "${DIST_DIR}/assets" SYMBOLIC)
endif()
if(NOT EXISTS "${DIST_DIR}/native/${KERNEL_ARCH}/${BUILD_TYPE_LOWER}")
    file(CREATE_LINK "${CMAKE_BINARY_DIR}"
         "${DIST_DIR}/native/${KERNEL_ARCH}/${BUILD_TYPE_LOWER}" SYMBOLIC)
endif()
