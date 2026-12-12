#include "core/camera.h"
#include "webgpu/imgui_overlay.h"
#include "webgpu/wgpu_common.h"

#include <cglm/cglm.h>

#include <math.h>
#include <stdio.h>
#include <string.h>

/* In WAjic, WGPU handles are uint32_t; redefine NULL to 0 so that handle
 * comparisons like `ASSERT(handle != NULL)` compile without warnings. */
#ifdef __WAJIC__
#ifdef NULL
#undef NULL
#define NULL 0
#endif
#endif

#ifdef __GNUC__
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"
#ifndef CIMGUI_DEFINE_ENUMS_AND_STRUCTS
#define CIMGUI_DEFINE_ENUMS_AND_STRUCTS
#endif
#endif
#include <cimgui.h>
#ifdef __GNUC__
#pragma GCC diagnostic pop
#endif

/* -------------------------------------------------------------------------- *
 * WebGPU Example - Ocean Scene
 *
 * A real-time ocean renderer: a sunset sea with simulated waves, whitecaps,
 * sun glitter and a physically based sky with clouds, seen through a free
 * camera. Everything is procedural, so no asset has to be loaded.
 *
 *  - Tessendorf FFT ocean, six cascades of 256 x 256 samples (patches from
 *    1103 m down to 0.26 m). JONSWAP wind sea with Donelan-Banner spreading
 *    plus a long-crested swell, capillary dispersion, choppy displacement.
 *  - CDLOD quadtree surface mesh (17 levels, 6.25 cm vertex spacing near the
 *    camera, reaching 160 km) with continuous vertex morphing.
 *  - LEAN-mapped slope moments give the roughness at every distance, sun
 *    glitter uses an anisotropic Gaussian slope distribution, and the sky is
 *    reflected from an environment cube rebuilt every frame.
 *  - Whitecaps start where the surface Jacobian folds and live on two
 *    camera-centred world-space foam maps (128 m and 1 km wide).
 *  - Hillaire style atmosphere (transmittance, multiple-scattering and
 *    sky-view LUTs) with a low cumulus layer and an altostratus deck.
 *  - HDR with 4x MSAA, an 8-level bloom chain, AgX tone mapping, dithering.
 *
 * Controls: drag with the left or right mouse button to look around, W A S D
 * to move, Space / E up, Q / C down, Shift = 5x speed, mouse wheel changes the
 * base speed, H hides the settings window.
 *
 * Differences from the JavaScript original (see the comments at the places):
 *  - The row FFT runs in place on the spectrum buffers (-12.6 MB, one less
 *    pair of storage bindings).
 *  - The sky-view LUT is only recomputed when the sun elevation, the haze or
 *    the camera altitude changed (the altitude is constant below 10 m).
 *  - Cloud, gust and foam texture animation runs on a monotonic clock. The
 *    original reused the 600 s wave loop time, so the clouds and gusts jumped
 *    every ten minutes.
 *  - The bloom chain adapts to small windows (the original asked for more mip
 *    levels than a window below 256 pixels has, which is a validation error).
 *  - The composite pass copes with sRGB swap chain formats.
 *  - The environment cube is only refreshed completely when a setting that it
 *    depends on changes, not for every slider.
 *
 * Ref:
 * https://github.com/Noniv/web-ocean
 * -------------------------------------------------------------------------- */

/* -------------------------------------------------------------------------- *
 * WGSL Shaders
 *
 * Every shader is a list of parts that are joined once at start-up, so shared
 * snippets exist only once in the executable and no string literal exceeds
 * what ISO C99 guarantees.
 * -------------------------------------------------------------------------- */

static const char* frame_wgsl[2];
static const char* atmo_core_wgsl[2];
static const char* noise_wgsl[2];
static const char* periodic_wgsl[2];
static const char* sim_struct_wgsl[2];
static const char* sim_init_wgsl[2];
static const char* sim_evolve_wgsl[2];
static const char* fft_core_wgsl[2];
static const char* fft_rows_wgsl[2];
static const char* fft_cols_wgsl[2];
static const char* sim_mips_wgsl[2];
static const char* foam_tex_wgsl[2];
static const char* rgba8_mips_wgsl[2];
static const char* foam_update_wgsl[2];
static const char* array16_mips_wgsl[2];
static const char* atmo_uniform_wgsl[2];
static const char* trans_lut_wgsl[2];
static const char* ms_lut_wgsl[2];
static const char* skyview_lut_wgsl[2];
static const char* sky_render_funcs_wgsl[2];
static const char* sky_cloud_funcs_wgsl[3];
static const char* env_cube_head_wgsl[2];
static const char* env_cube_wgsl[2];
static const char* cube_mips_wgsl[2];
static const char* sun_vis_head_wgsl[2];
static const char* sun_vis_wgsl[2];
static const char* render_bindings_wgsl[2];
static const char* sky_bg_wgsl[2];
static const char* ocean_head_wgsl[2];
static const char* ocean_wgsl[4];
static const char* height_probe_wgsl[2];
static const char* fs_tri_wgsl[2];
static const char* bloom_down_wgsl[2];
static const char* bloom_up_wgsl[2];
static const char* composite_wgsl[2];

/* -------------------------------------------------------------------------- *
 * Constants
 *
 * The values marked (WGSL) are repeated in the shader sources.
 * -------------------------------------------------------------------------- */

/* Wave simulation. */
#define SIM_SIZE 256u                /* (WGSL) FFT resolution per cascade */
#define SIM_MIP_COUNT 9u             /* log2(SIM_SIZE) + 1 */
#define CASCADE_COUNT 6u             /* (WGSL) */
#define SPECTRUM_LOOP_SECONDS 600.0f /* the wave field repeats after this */
#define SIM_UNIFORM_FLOATS 56u
#define SPECTRUM_BYTES                                                         \
  ((uint64_t)SIM_SIZE * SIM_SIZE * CASCADE_COUNT * 4u * sizeof(float))

/* Foam. */
#define FOAM_DETAIL_SIZE 512u
#define FOAM_DETAIL_MIPS 10u
#define FOAM_WORLD_SIZE 1024u /* (WGSL) texels per world-space foam map */
#define FOAM_WORLD_MIPS 11u
#define FOAM_LEVEL_COUNT 2u
#define FOAM_UNIFORM_WORDS 36u

/* Atmosphere. */
#define TRANSMITTANCE_WIDTH 256u /* (WGSL) */
#define TRANSMITTANCE_HEIGHT 64u /* (WGSL) */
#define MULTISCATTER_SIZE 32u    /* (WGSL) */
#define SKY_VIEW_WIDTH 256u      /* (WGSL) */
#define SKY_VIEW_HEIGHT 144u     /* (WGSL) */
#define ENV_SIZE 256u            /* (WGSL) environment cube face size */
#define ENV_MIPS 9u              /* (WGSL) */
#define ENV_FACE_COUNT 6u
#define ENV_FULL_REFRESHES 2u
#define SUN_VISIBILITY_BYTES 16u

/* Frame uniform block, 96 floats (see the Frame struct in the shaders). */
#define FRAME_UNIFORM_FLOATS 96u
#define FRAME_INDEX_PERIOD 192u /* lcm(6 cube faces, 64 dither phases) */

/* Surface mesh (CDLOD). */
#define GRID_QUADS 32u
#define GRID_VERTICES_PER_ROW (GRID_QUADS + 1u)
#define GRID_INDEX_COUNT (GRID_QUADS * GRID_QUADS * 6u)
#define LEAF_SIZE 2.0
#define LOD_BASE_RANGE (8.0 * LEAF_SIZE)
#define LOD_COUNT 17u
#define MAX_VIEW_DISTANCE 160000.0
#define MAX_NODES 8192u
#define HEIGHT_BOUND 4.0      /* vertical bound of the displaced surface */
#define HORIZONTAL_MARGIN 4.0 /* horizontal displacement margin for culling */

/* Post processing. */
#define MSAA_SAMPLE_COUNT 4u
#define HDR_FORMAT WGPUTextureFormat_RGBA16Float
#define DEPTH_FORMAT WGPUTextureFormat_Depth32Float
#define BLOOM_MAX_LEVELS 8u
#define COMPOSITE_UNIFORM_FLOATS 12u

/* Camera. */
#define CAMERA_START_X 0.0f
#define CAMERA_START_Y 2.4f
#define CAMERA_START_Z 0.0f
#define CAMERA_START_PITCH (-5.5f)
#define CAMERA_START_FOV 58.0f
#define CAMERA_START_SPEED 6.0f
#define CAMERA_NEAR 0.05f
#define CAMERA_MIN_Y 1.0f
#define CAMERA_MAX_Y 3000.0f
#define CAMERA_MIN_SPEED 0.5f
#define CAMERA_MAX_SPEED 400.0f
#define CAMERA_SPEED_BOOST 5.0f
#define CAMERA_WHEEL_FACTOR 1.15f
#define CAMERA_LOOK_SENSITIVITY 0.0022f /* radians per pixel */
#define CAMERA_MAX_PITCH 1.5f           /* radians */
#define CAMERA_WATER_CLEARANCE 0.9f
#define CAMERA_WATER_FOLLOW_RATE 12.0f
#define PROBE_PERIOD 8u    /* frames between two water height read-backs */
#define TIMESTAMP_COUNT 4u /* begin and end of the first and last pass */
#define GPU_TIME_LIMIT_MS 1000.0f  /* longer frames are not measurements */
#define WATER_HEIGHT_LIMIT 1000.0f /* metres; larger read-backs are garbage */

#define MAX_FRAME_DELTA 0.1f
#define STATS_INTERVAL 0.5f

#define MAX_TRACKED_VIEWS 128u      /* 114 are used */
#define MAX_TRACKED_BIND_GROUPS 64u /* 51 are used */

/* Sizes of the uniform blocks as declared in the shaders. */
typedef char
  frame_uniform_size_check_t[(FRAME_UNIFORM_FLOATS * 4u == 384u) ? 1 : -1];
typedef char
  sim_uniform_size_check_t[(SIM_UNIFORM_FLOATS * 4u == 224u) ? 1 : -1];
typedef char
  foam_uniform_size_check_t[(FOAM_UNIFORM_WORDS * 4u == 144u) ? 1 : -1];

/* Patch size of every wave cascade in metres: from the open sea down to
 * millimetre ripples that produce the sparkles near the camera. */
static const float cascade_length[CASCADE_COUNT]
  = {1103.0f, 211.3f, 39.7f, 7.43f, 1.393f, 0.2617f};

/* Width in metres of the two world-space foam maps. */
static const float foam_level_size[FOAM_LEVEL_COUNT] = {128.0f, 1024.0f};

/* What a settings slider invalidates. */
typedef enum {
  CHANGE_NONE       = 0u,
  CHANGE_SPECTRUM   = 1u << 0u, /* wave spectrum has to be generated again */
  CHANGE_ATMOSPHERE = 1u << 1u, /* transmittance / multiple scattering LUTs */
  CHANGE_SKY        = 1u << 2u, /* environment cube has to be refreshed */
} change_flags_t;

/* -------------------------------------------------------------------------- *
 * State
 * -------------------------------------------------------------------------- */

typedef struct {
  float wind_speed; /* m/s at 10 m */
  float wind_dir;   /* deg, direction the waves travel (90 = towards +Z) */
  float fetch_km;
  float swell_hs;     /* m, significant height */
  float swell_dir;    /* deg */
  float swell_length; /* m, peak wavelength */
  float swell_spread; /* cos^2s exponent */
  float choppy;
  float turbidity; /* water body brightness (sediment / plankton) */
  float foam;
  float sun_elev; /* deg */
  float sun_azim; /* deg, 0 = straight ahead of the start view */
  float exposure;
  float haze;
  float clouds; /* low cumulus coverage */
  float veil;   /* altostratus deck coverage */
  float bloom;
  float fov; /* deg, vertical */
  int32_t debug_view;
} ocean_settings_t;

typedef struct {
  const char* label;
  float* value;
  float min;
  float max;
  const char* format;
  uint32_t changes; /* change_flags_t */
} slider_t;

typedef struct {
  WGPUTexture color_ms;
  WGPUTexture depth_ms;
  WGPUTexture hdr;
  WGPUTexture bloom;
  WGPUTextureView color_ms_view;
  WGPUTextureView depth_ms_view;
  WGPUTextureView hdr_view;
  WGPUTextureView bloom_views[BLOOM_MAX_LEVELS]; /* one per mip level */
  WGPUBindGroup down_bind_groups[BLOOM_MAX_LEVELS];
  WGPUBindGroup
    up_bind_groups[BLOOM_MAX_LEVELS]; /* index m: level m into m-1 */
  WGPUBindGroup composite_bind_group;
  uint32_t width;
  uint32_t height;
  uint32_t bloom_levels;
} screen_targets_t;

static struct {
  ocean_settings_t settings;
  camera_t camera;

  /* Compute pipelines */
  struct {
    WGPUComputePipeline sim_init;
    WGPUComputePipeline sim_evolve;
    WGPUComputePipeline fft_rows;
    WGPUComputePipeline fft_cols;
    WGPUComputePipeline sim_mips;
    WGPUComputePipeline foam_detail;
    WGPUComputePipeline rgba8_mips;
    WGPUComputePipeline foam_update;
    WGPUComputePipeline array16_mips;
    WGPUComputePipeline transmittance;
    WGPUComputePipeline multiscatter;
    WGPUComputePipeline sky_view;
    WGPUComputePipeline env_cube;
    WGPUComputePipeline cube_mips;
    WGPUComputePipeline sun_visibility;
    WGPUComputePipeline height_probe;
  } compute;

  /* Render pipelines */
  struct {
    WGPURenderPipeline ocean;
    WGPURenderPipeline sky;
    WGPURenderPipeline bloom_down;
    WGPURenderPipeline bloom_up;
    WGPURenderPipeline composite;
  } render;

  /* Buffers */
  struct {
    WGPUBuffer sim_uniform;
    WGPUBuffer foam_uniform;
    WGPUBuffer atmosphere_uniform;
    WGPUBuffer frame_uniform;
    WGPUBuffer composite_uniform;
    WGPUBuffer bloom_uniforms[BLOOM_MAX_LEVELS * 2u];
    WGPUBuffer initial_spectrum; /* h0 */
    WGPUBuffer spectrum_a;       /* evolved spectrum, then FFT in place */
    WGPUBuffer spectrum_b;
    WGPUBuffer sun_visibility;
    WGPUBuffer probe_out;
    WGPUBuffer probe_read;
    WGPUBuffer grid_indices;
    WGPUBuffer instances;
  } buffers;

  /* Textures */
  struct {
    WGPUTexture displacement; /* rgba16f 256^2 x 6 cascades, mipmapped */
    WGPUTexture derivatives;
    WGPUTexture moments;
    WGPUTexture foam_detail;
    WGPUTexture foam_world[2]; /* ping-pong */
    WGPUTexture transmittance;
    WGPUTexture multiscatter;
    WGPUTexture sky_view;
    WGPUTexture env;
  } textures;

  /* Views and samplers that more than one bind group refers to */
  struct {
    WGPUTextureView displacement_full;
    WGPUTextureView derivatives_full;
    WGPUTextureView moments_full;
    WGPUTextureView foam_detail_full;
    WGPUTextureView foam_world_full[2];
    WGPUTextureView transmittance;
    WGPUTextureView sky_view;
    WGPUTextureView env_cube;
    WGPUTextureView env_mips_all[ENV_MIPS];
  } views;
  struct {
    WGPUSampler repeat; /* simulation textures */
    WGPUSampler clamp;
    WGPUSampler aniso;  /* surface shading */
    WGPUSampler linear; /* post processing */
  } samplers;

  /* Bind groups */
  struct {
    WGPUBindGroup sim_init;
    WGPUBindGroup sim_evolve;
    WGPUBindGroup fft_rows;
    WGPUBindGroup fft_cols;
    WGPUBindGroup sim_mips[SIM_MIP_COUNT - 1u];
    WGPUBindGroup foam_update[2];
    WGPUBindGroup foam_world_mips[2][FOAM_WORLD_MIPS - 1u];
    WGPUBindGroup transmittance;
    WGPUBindGroup multiscatter;
    WGPUBindGroup sky_view;
    WGPUBindGroup env_cube;
    WGPUBindGroup sun_visibility;
    WGPUBindGroup cube_mips[ENV_MIPS - 1u];
    WGPUBindGroup height_probe;
    WGPUBindGroup ocean[2];
    WGPUBindGroup sky;
  } bind_groups;

  screen_targets_t screen;

  /* Everything created once is registered here so that shutdown can release
   * it in a loop. */
  WGPUTextureView tracked_views[MAX_TRACKED_VIEWS];
  uint32_t tracked_view_count;
  WGPUBindGroup tracked_bind_groups[MAX_TRACKED_BIND_GROUPS];
  uint32_t tracked_bind_group_count;

  /* Uniform data, written in place every frame. */
  float frame_data[FRAME_UNIFORM_FLOATS];
  float sim_data[SIM_UNIFORM_FLOATS];
  float composite_data[COMPOSITE_UNIFORM_FLOATS];
  union {
    int32_t i[FOAM_UNIFORM_WORDS];
    float f[FOAM_UNIFORM_WORDS];
  } foam_data;
  int32_t foam_previous_texel[FOAM_LEVEL_COUNT][2];
  mat4 view_proj; /* camera-relative, reverse-Z, infinite far plane */

  /* Time */
  double animation_time; /* monotonic: clouds, gusts, foam texture drift */
  float simulation_time; /* wraps at SPECTRUM_LOOP_SECONDS */
  uint32_t frame_index;
  uint64_t last_time;
  float stats_time;
  uint32_t stats_frames;
  float fps;

  /* Per-frame decisions */
  bool is_spectrum_dirty;
  bool is_atmosphere_dirty;
  bool has_foam_history;
  bool has_sky_view;
  float sky_view_key[3]; /* haze, sun elevation, altitude of the last LUT */
  uint32_t env_full_refreshes;
  uint32_t foam_current; /* ping-pong index of the map written this frame */

  /* Water height under the camera, read back from the GPU. */
  float water_height;
  bool is_probe_pending;

  /* GPU time of the whole frame (compute start to composite end). */
  struct {
    bool has_timestamp_query;
    bool is_pending;
    WGPUQuerySet query_set;
    WGPUBuffer resolve_buffer;
    WGPUBuffer read_buffer;
    float gpu_ms;
  } timing;

  /* CDLOD selection */
  struct {
    double ranges[LOD_COUNT];
    double planes[16];
    double cam_x, cam_y, cam_z;
    uint32_t node_count;
    float instances[MAX_NODES * 4u];
  } lod;

  bool keys_down[KEY_NUM];
  bool is_mouse_look;
  bool is_gui_visible;
  bool is_initialized;
} state = {0};

/* -------------------------------------------------------------------------- *
 * Settings
 * -------------------------------------------------------------------------- */

static void reset_settings(void)
{
  state.settings = (ocean_settings_t){
    .wind_speed   = 7.0f,
    .wind_dir     = 118.0f,
    .fetch_km     = 90.0f,
    .swell_hs     = 1.8f,
    .swell_dir    = 94.0f,
    .swell_length = 120.0f,
    .swell_spread = 48.0f,
    .choppy       = 1.25f,
    .turbidity    = 1.6f,
    .foam         = 1.0f,
    .sun_elev     = 2.6f,
    .sun_azim     = 4.0f,
    .exposure     = 1.35f,
    .haze         = 3.0f,
    .clouds       = 0.40f,
    .veil         = 0.36f,
    .bloom        = 0.10f,
    .fov          = CAMERA_START_FOV,
    .debug_view   = 0,
  };
  state.is_spectrum_dirty   = true;
  state.is_atmosphere_dirty = true;
  state.env_full_refreshes  = ENV_FULL_REFRESHES;
}

static void reset_camera(void)
{
  camera_t* camera = &state.camera;
  glm_vec3_copy((vec3){CAMERA_START_X, CAMERA_START_Y, CAMERA_START_Z},
                camera->position);
  glm_vec3_copy((vec3){CAMERA_START_PITCH, 0.0f, 0.0f}, camera->rotation);
  camera->movement_speed = CAMERA_START_SPEED;
}

/* -------------------------------------------------------------------------- *
 * Helpers
 * -------------------------------------------------------------------------- */

static WGPUTextureView track_view(WGPUTextureView view)
{
  ASSERT(state.tracked_view_count < MAX_TRACKED_VIEWS);
  state.tracked_views[state.tracked_view_count++] = view;
  return view;
}

static WGPUBindGroup track_bind_group(WGPUBindGroup bind_group)
{
  ASSERT(state.tracked_bind_group_count < MAX_TRACKED_BIND_GROUPS);
  state.tracked_bind_groups[state.tracked_bind_group_count++] = bind_group;
  return bind_group;
}

static WGPUBuffer create_buffer(WGPUDevice device, WGPUStringView label,
                                uint64_t size, WGPUBufferUsage usage)
{
  return wgpuDeviceCreateBuffer(device, &(WGPUBufferDescriptor){
                                          .label = label,
                                          .usage = usage,
                                          .size  = size,
                                        });
}

static WGPUTexture create_texture(WGPUDevice device, WGPUStringView label,
                                  uint32_t width, uint32_t height,
                                  uint32_t layers, uint32_t mips,
                                  WGPUTextureFormat format,
                                  WGPUTextureUsage usage, uint32_t samples)
{
  return wgpuDeviceCreateTexture(device, &(WGPUTextureDescriptor){
                                           .label     = label,
                                           .usage     = usage,
                                           .dimension = WGPUTextureDimension_2D,
                                           .size      = {width, height, layers},
                                           .format    = format,
                                           .mipLevelCount = mips,
                                           .sampleCount   = samples,
                                         });
}

/* Counts are always explicit: a zero count is invalid in WebGPU. */
static WGPUTextureView create_view(WGPUTexture texture,
                                   WGPUTextureFormat format,
                                   WGPUTextureViewDimension dimension,
                                   uint32_t base_mip, uint32_t mip_count,
                                   uint32_t base_layer, uint32_t layer_count)
{
  return wgpuTextureCreateView(texture, &(WGPUTextureViewDescriptor){
                                          .format          = format,
                                          .dimension       = dimension,
                                          .baseMipLevel    = base_mip,
                                          .mipLevelCount   = mip_count,
                                          .baseArrayLayer  = base_layer,
                                          .arrayLayerCount = layer_count,
                                          .aspect = WGPUTextureAspect_All,
                                        });
}

static WGPUBindGroupEntry bg_buffer(uint32_t binding, WGPUBuffer buffer,
                                    uint64_t size)
{
  return (WGPUBindGroupEntry){
    .binding = binding, .buffer = buffer, .offset = 0, .size = size};
}

static WGPUBindGroupEntry bg_view(uint32_t binding, WGPUTextureView view)
{
  return (WGPUBindGroupEntry){.binding = binding, .textureView = view};
}

static WGPUBindGroupEntry bg_sampler(uint32_t binding, WGPUSampler sampler)
{
  return (WGPUBindGroupEntry){.binding = binding, .sampler = sampler};
}

static WGPUBindGroup create_bind_group(WGPUDevice device,
                                       WGPUBindGroupLayout layout,
                                       WGPUStringView label,
                                       const WGPUBindGroupEntry* entries,
                                       uint32_t entry_count)
{
  WGPUBindGroup bind_group
    = wgpuDeviceCreateBindGroup(device, &(WGPUBindGroupDescriptor){
                                          .label      = label,
                                          .layout     = layout,
                                          .entryCount = entry_count,
                                          .entries    = entries,
                                        });
  wgpuBindGroupLayoutRelease(layout);
  return bind_group;
}

/* Bind group for the (automatic) layout of group 0 of a pipeline. */
#define COMPUTE_BIND_GROUP(device, pipeline, label, ...)                       \
  track_bind_group(create_bind_group(                                          \
    device, wgpuComputePipelineGetBindGroupLayout(pipeline, 0),                \
    STRVIEW(label), (WGPUBindGroupEntry[]){__VA_ARGS__},                       \
    sizeof((WGPUBindGroupEntry[]){__VA_ARGS__}) / sizeof(WGPUBindGroupEntry)))

#define RENDER_BIND_GROUP(device, pipeline, label, ...)                        \
  create_bind_group(device, wgpuRenderPipelineGetBindGroupLayout(pipeline, 0), \
                    STRVIEW(label), (WGPUBindGroupEntry[]){__VA_ARGS__},       \
                    sizeof((WGPUBindGroupEntry[]){__VA_ARGS__})                \
                      / sizeof(WGPUBindGroupEntry))

static void write_buffer(WGPUQueue queue, WGPUBuffer buffer, const void* data,
                         uint64_t size)
{
  wgpuQueueWriteBuffer(queue, buffer, 0, data, size);
}

/* Joins the parts of a shader into one heap string. Only used while the
 * shader modules are created; the caller frees the result. */
static char* join_shader_source(const char* const* const* lists)
{
  size_t total = 1u;
  for (uint32_t l = 0; lists[l]; ++l) {
    for (uint32_t p = 0; lists[l][p]; ++p) {
      total += strlen(lists[l][p]) + 1u;
    }
  }
  char* source = (char*)malloc(total);
  if (!source) {
    return NULL;
  }
  char* cursor = source;
  for (uint32_t l = 0; lists[l]; ++l) {
    for (uint32_t p = 0; lists[l][p]; ++p) {
      const size_t length = strlen(lists[l][p]);
      memcpy(cursor, lists[l][p], length);
      cursor += length;
      *cursor++ = '\n';
    }
  }
  *cursor = '\0';
  return source;
}

static WGPUShaderModule create_module(WGPUDevice device,
                                      const char* const* const* lists)
{
  char* source = join_shader_source(lists);
  if (!source) {
    return NULL;
  }
  WGPUShaderModule module = wgpu_create_shader_module(device, source);
  free(source);
  return module;
}

static WGPUComputePipeline
create_compute_pipeline(WGPUDevice device, WGPUStringView label,
                        const char* const* const* lists)
{
  WGPUShaderModule module      = create_module(device, lists);
  WGPUComputePipeline pipeline = wgpuDeviceCreateComputePipeline(
    device, &(WGPUComputePipelineDescriptor){
              .label   = label,
              .compute = {.module = module, .entryPoint = STRVIEW("main")},
            });
  wgpuShaderModuleRelease(module);
  return pipeline;
}

static WGPUColorTargetState color_target(WGPUTextureFormat format,
                                         const WGPUBlendState* blend)
{
  return (WGPUColorTargetState){
    .format    = format,
    .blend     = blend,
    .writeMask = WGPUColorWriteMask_All,
  };
}

/* Pipeline of a single module with the entry points vs / fs. */
static WGPURenderPipeline create_render_pipeline(
  WGPUDevice device, WGPUStringView label, WGPUShaderModule module,
  const WGPUVertexBufferLayout* vertex_buffer,
  const WGPUColorTargetState* target, const WGPUDepthStencilState* depth,
  uint32_t sample_count)
{
  return wgpuDeviceCreateRenderPipeline(
    device,
    &(WGPURenderPipelineDescriptor){
      .label  = label,
      .vertex = {
        .module      = module,
        .entryPoint  = STRVIEW("vs"),
        .bufferCount = vertex_buffer ? 1u : 0u,
        .buffers     = vertex_buffer,
      },
      .primitive = {
        .topology  = WGPUPrimitiveTopology_TriangleList,
        .frontFace = WGPUFrontFace_CCW,
        .cullMode  = WGPUCullMode_None,
      },
      .depthStencil = depth,
      .multisample = {
        .count = sample_count,
        .mask  = 0xffffffff,
      },
      .fragment = &(WGPUFragmentState){
        .module      = module,
        .entryPoint  = STRVIEW("fs"),
        .targetCount = 1,
        .targets     = target,
      },
    });
}

static bool is_srgb_format(WGPUTextureFormat format)
{
  return format == WGPUTextureFormat_BGRA8UnormSrgb
         || format == WGPUTextureFormat_RGBA8UnormSrgb;
}

/* -------------------------------------------------------------------------- *
 * Samplers
 * -------------------------------------------------------------------------- */

static WGPUSampler create_sampler(WGPUDevice device, WGPUStringView label,
                                  WGPUAddressMode address,
                                  WGPUMipmapFilterMode mipmap,
                                  uint16_t max_anisotropy)
{
  return wgpuDeviceCreateSampler(device,
                                 &(WGPUSamplerDescriptor){
                                   .label         = label,
                                   .addressModeU  = address,
                                   .addressModeV  = address,
                                   .addressModeW  = WGPUAddressMode_ClampToEdge,
                                   .magFilter     = WGPUFilterMode_Linear,
                                   .minFilter     = WGPUFilterMode_Linear,
                                   .mipmapFilter  = mipmap,
                                   .lodMinClamp   = 0.0f,
                                   .lodMaxClamp   = 32.0f,
                                   .maxAnisotropy = max_anisotropy,
                                 });
}

static void init_samplers(wgpu_context_t* wgpu_context)
{
  WGPUDevice device = wgpu_context->device;
  state.samplers.repeat
    = create_sampler(device, STRVIEW("Simulation - Sampler"),
                     WGPUAddressMode_Repeat, WGPUMipmapFilterMode_Linear, 1);
  state.samplers.clamp = create_sampler(device, STRVIEW("Clamp - Sampler"),
                                        WGPUAddressMode_ClampToEdge,
                                        WGPUMipmapFilterMode_Linear, 1);
  state.samplers.aniso
    = create_sampler(device, STRVIEW("Surface - Sampler"),
                     WGPUAddressMode_Repeat, WGPUMipmapFilterMode_Linear, 16);
  state.samplers.linear = create_sampler(
    device, STRVIEW("Post processing - Sampler"), WGPUAddressMode_ClampToEdge,
    WGPUMipmapFilterMode_Nearest, 1);
}

/* -------------------------------------------------------------------------- *
 * Buffers
 * -------------------------------------------------------------------------- */

static void init_buffers(wgpu_context_t* wgpu_context)
{
  WGPUDevice device = wgpu_context->device;
  WGPUQueue queue   = wgpu_context->queue;
  const WGPUBufferUsage uniform
    = WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst;

  state.buffers.sim_uniform
    = create_buffer(device, STRVIEW("Simulation - Uniform buffer"),
                    sizeof(state.sim_data), uniform);
  state.buffers.foam_uniform = create_buffer(
    device, STRVIEW("Foam - Uniform buffer"), sizeof(state.foam_data), uniform);
  state.buffers.atmosphere_uniform
    = create_buffer(device, STRVIEW("Atmosphere - Uniform buffer"),
                    4u * sizeof(float), uniform);
  state.buffers.frame_uniform
    = create_buffer(device, STRVIEW("Frame - Uniform buffer"),
                    sizeof(state.frame_data), uniform);
  state.buffers.composite_uniform
    = create_buffer(device, STRVIEW("Composite - Uniform buffer"),
                    sizeof(state.composite_data), uniform);
  for (uint32_t i = 0; i < ARRAY_SIZE(state.buffers.bloom_uniforms); ++i) {
    state.buffers.bloom_uniforms[i] = create_buffer(
      device, STRVIEW("Bloom - Uniform buffer"), 4u * sizeof(float), uniform);
  }

  /* The spectrum is generated once per parameter change (h0), evolved every
   * frame into A / B, and then transformed in place. */
  state.buffers.initial_spectrum
    = create_buffer(device, STRVIEW("Initial spectrum - Storage buffer"),
                    SPECTRUM_BYTES, WGPUBufferUsage_Storage);
  state.buffers.spectrum_a
    = create_buffer(device, STRVIEW("Spectrum A - Storage buffer"),
                    SPECTRUM_BYTES, WGPUBufferUsage_Storage);
  state.buffers.spectrum_b
    = create_buffer(device, STRVIEW("Spectrum B - Storage buffer"),
                    SPECTRUM_BYTES, WGPUBufferUsage_Storage);

  state.buffers.sun_visibility
    = create_buffer(device, STRVIEW("Sun visibility - Storage buffer"),
                    SUN_VISIBILITY_BYTES, WGPUBufferUsage_Storage);

  /* Water height under the camera: a compute pass fills probe_out, a copy
   * moves it to the mappable buffer a few frames later. */
  state.buffers.probe_out = create_buffer(
    device, STRVIEW("Height probe - Storage buffer"), 4u * sizeof(float),
    WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
  state.buffers.probe_read = create_buffer(
    device, STRVIEW("Height probe - Read-back buffer"), 4u * sizeof(float),
    WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);

  /* One grid of GRID_QUADS^2 quads, drawn once per quadtree node. */
  uint16_t indices[GRID_INDEX_COUNT];
  uint32_t k = 0;
  for (uint32_t j = 0; j < GRID_QUADS; ++j) {
    for (uint32_t i = 0; i < GRID_QUADS; ++i) {
      const uint16_t a = (uint16_t)(i + j * GRID_VERTICES_PER_ROW);
      const uint16_t b = (uint16_t)(a + 1u);
      const uint16_t c = (uint16_t)(a + GRID_VERTICES_PER_ROW);
      const uint16_t d = (uint16_t)(c + 1u);
      indices[k++]     = a;
      indices[k++]     = c;
      indices[k++]     = d;
      indices[k++]     = a;
      indices[k++]     = d;
      indices[k++]     = b;
    }
  }
  state.buffers.grid_indices
    = create_buffer(device, STRVIEW("Grid - Index buffer"), sizeof(indices),
                    WGPUBufferUsage_Index | WGPUBufferUsage_CopyDst);
  write_buffer(queue, state.buffers.grid_indices, indices, sizeof(indices));

  state.buffers.instances = create_buffer(
    device, STRVIEW("Nodes - Instance buffer"), sizeof(state.lod.instances),
    WGPUBufferUsage_Vertex | WGPUBufferUsage_CopyDst);
}

/* -------------------------------------------------------------------------- *
 * Textures
 * -------------------------------------------------------------------------- */

static void init_textures(wgpu_context_t* wgpu_context)
{
  WGPUDevice device = wgpu_context->device;
  const WGPUTextureUsage storage
    = WGPUTextureUsage_TextureBinding | WGPUTextureUsage_StorageBinding;
  const WGPUTextureFormat f16 = WGPUTextureFormat_RGBA16Float;

  /* Simulation outputs: displacement, slope + Jacobian derivatives, and
   * slope moments for LEAN mapping. All are mipmapped every frame. */
  state.textures.displacement
    = create_texture(device, STRVIEW("Displacement - Texture"), SIM_SIZE,
                     SIM_SIZE, CASCADE_COUNT, SIM_MIP_COUNT, f16, storage, 1);
  state.textures.derivatives
    = create_texture(device, STRVIEW("Derivatives - Texture"), SIM_SIZE,
                     SIM_SIZE, CASCADE_COUNT, SIM_MIP_COUNT, f16, storage, 1);
  state.textures.moments
    = create_texture(device, STRVIEW("Moments - Texture"), SIM_SIZE, SIM_SIZE,
                     CASCADE_COUNT, SIM_MIP_COUNT, f16, storage, 1);
  state.views.displacement_full = track_view(create_view(
    state.textures.displacement, f16, WGPUTextureViewDimension_2DArray, 0,
    SIM_MIP_COUNT, 0, CASCADE_COUNT));
  state.views.derivatives_full  = track_view(create_view(
    state.textures.derivatives, f16, WGPUTextureViewDimension_2DArray, 0,
    SIM_MIP_COUNT, 0, CASCADE_COUNT));
  state.views.moments_full      = track_view(
    create_view(state.textures.moments, f16, WGPUTextureViewDimension_2DArray,
                0, SIM_MIP_COUNT, 0, CASCADE_COUNT));

  /* Foam micro-structure (generated once) and the world-space foam maps. */
  state.textures.foam_detail
    = create_texture(device, STRVIEW("Foam detail - Texture"), FOAM_DETAIL_SIZE,
                     FOAM_DETAIL_SIZE, 1, FOAM_DETAIL_MIPS,
                     WGPUTextureFormat_RGBA8Unorm, storage, 1);
  state.views.foam_detail_full = track_view(
    create_view(state.textures.foam_detail, WGPUTextureFormat_RGBA8Unorm,
                WGPUTextureViewDimension_2D, 0, FOAM_DETAIL_MIPS, 0, 1));
  for (uint32_t i = 0; i < 2u; ++i) {
    state.textures.foam_world[i] = create_texture(
      device, STRVIEW("World foam - Texture"), FOAM_WORLD_SIZE, FOAM_WORLD_SIZE,
      FOAM_LEVEL_COUNT, FOAM_WORLD_MIPS, f16, storage, 1);
    state.views.foam_world_full[i] = track_view(create_view(
      state.textures.foam_world[i], f16, WGPUTextureViewDimension_2DArray, 0,
      FOAM_WORLD_MIPS, 0, FOAM_LEVEL_COUNT));
  }

  /* Atmosphere look-up tables. */
  state.textures.transmittance = create_texture(
    device, STRVIEW("Transmittance - Texture"), TRANSMITTANCE_WIDTH,
    TRANSMITTANCE_HEIGHT, 1, 1, f16, storage, 1);
  state.textures.multiscatter = create_texture(
    device, STRVIEW("Multiple scattering - Texture"), MULTISCATTER_SIZE,
    MULTISCATTER_SIZE, 1, 1, f16, storage, 1);
  state.textures.sky_view
    = create_texture(device, STRVIEW("Sky view - Texture"), SKY_VIEW_WIDTH,
                     SKY_VIEW_HEIGHT, 1, 1, f16, storage, 1);
  state.views.transmittance
    = track_view(create_view(state.textures.transmittance, f16,
                             WGPUTextureViewDimension_2D, 0, 1, 0, 1));
  state.views.sky_view = track_view(create_view(
    state.textures.sky_view, f16, WGPUTextureViewDimension_2D, 0, 1, 0, 1));

  /* Sky environment cube with roughness-filtered mips. */
  state.textures.env
    = create_texture(device, STRVIEW("Environment - Texture"), ENV_SIZE,
                     ENV_SIZE, ENV_FACE_COUNT, ENV_MIPS, f16, storage, 1);
  state.views.env_cube = track_view(
    create_view(state.textures.env, f16, WGPUTextureViewDimension_Cube, 0,
                ENV_MIPS, 0, ENV_FACE_COUNT));
  for (uint32_t m = 0; m < ENV_MIPS; ++m) {
    state.views.env_mips_all[m] = track_view(
      create_view(state.textures.env, f16, WGPUTextureViewDimension_2DArray, m,
                  1, 0, ENV_FACE_COUNT));
  }
}

/* -------------------------------------------------------------------------- *
 * Pipelines
 * -------------------------------------------------------------------------- */

static void init_compute_pipelines(wgpu_context_t* wgpu_context)
{
  WGPUDevice device = wgpu_context->device;

  state.compute.sim_init = create_compute_pipeline(
    device, STRVIEW("Spectrum init - Compute pipeline"),
    (const char* const* const[]){sim_struct_wgsl, noise_wgsl, sim_init_wgsl,
                                 NULL});
  state.compute.sim_evolve = create_compute_pipeline(
    device, STRVIEW("Spectrum evolve - Compute pipeline"),
    (const char* const* const[]){sim_struct_wgsl, sim_evolve_wgsl, NULL});
  state.compute.fft_rows = create_compute_pipeline(
    device, STRVIEW("FFT rows - Compute pipeline"),
    (const char* const* const[]){fft_core_wgsl, fft_rows_wgsl, NULL});
  state.compute.fft_cols = create_compute_pipeline(
    device, STRVIEW("FFT columns - Compute pipeline"),
    (const char* const* const[]){fft_core_wgsl, fft_cols_wgsl, NULL});
  state.compute.sim_mips = create_compute_pipeline(
    device, STRVIEW("Simulation mips - Compute pipeline"),
    (const char* const* const[]){sim_mips_wgsl, NULL});
  state.compute.foam_detail = create_compute_pipeline(
    device, STRVIEW("Foam detail - Compute pipeline"),
    (const char* const* const[]){noise_wgsl, periodic_wgsl, foam_tex_wgsl,
                                 NULL});
  state.compute.rgba8_mips = create_compute_pipeline(
    device, STRVIEW("RGBA8 mips - Compute pipeline"),
    (const char* const* const[]){rgba8_mips_wgsl, NULL});
  state.compute.foam_update = create_compute_pipeline(
    device, STRVIEW("Foam update - Compute pipeline"),
    (const char* const* const[]){foam_update_wgsl, NULL});
  state.compute.array16_mips = create_compute_pipeline(
    device, STRVIEW("Array mips - Compute pipeline"),
    (const char* const* const[]){array16_mips_wgsl, NULL});
  state.compute.transmittance = create_compute_pipeline(
    device, STRVIEW("Transmittance - Compute pipeline"),
    (const char* const* const[]){atmo_core_wgsl, atmo_uniform_wgsl,
                                 trans_lut_wgsl, NULL});
  state.compute.multiscatter = create_compute_pipeline(
    device, STRVIEW("Multiple scattering - Compute pipeline"),
    (const char* const* const[]){atmo_core_wgsl, atmo_uniform_wgsl, ms_lut_wgsl,
                                 NULL});
  state.compute.sky_view = create_compute_pipeline(
    device, STRVIEW("Sky view - Compute pipeline"),
    (const char* const* const[]){frame_wgsl, atmo_core_wgsl, skyview_lut_wgsl,
                                 NULL});
  state.compute.env_cube = create_compute_pipeline(
    device, STRVIEW("Environment cube - Compute pipeline"),
    (const char* const* const[]){frame_wgsl, atmo_core_wgsl, env_cube_head_wgsl,
                                 noise_wgsl, sky_render_funcs_wgsl,
                                 sky_cloud_funcs_wgsl, env_cube_wgsl, NULL});
  state.compute.cube_mips = create_compute_pipeline(
    device, STRVIEW("Cube mips - Compute pipeline"),
    (const char* const* const[]){cube_mips_wgsl, NULL});
  state.compute.sun_visibility = create_compute_pipeline(
    device, STRVIEW("Sun visibility - Compute pipeline"),
    (const char* const* const[]){frame_wgsl, atmo_core_wgsl, sun_vis_head_wgsl,
                                 noise_wgsl, sky_render_funcs_wgsl,
                                 sky_cloud_funcs_wgsl, sun_vis_wgsl, NULL});
  state.compute.height_probe = create_compute_pipeline(
    device, STRVIEW("Height probe - Compute pipeline"),
    (const char* const* const[]){frame_wgsl, height_probe_wgsl, NULL});
}

static void init_render_pipelines(wgpu_context_t* wgpu_context)
{
  WGPUDevice device = wgpu_context->device;

  WGPUShaderModule ocean_module = create_module(
    device, (const char* const* const[]){
              frame_wgsl, atmo_core_wgsl, render_bindings_wgsl, ocean_head_wgsl,
              noise_wgsl, sky_render_funcs_wgsl, ocean_wgsl, NULL});
  WGPUShaderModule sky_module = create_module(
    device, (const char* const* const[]){
              frame_wgsl, atmo_core_wgsl, render_bindings_wgsl, noise_wgsl,
              sky_render_funcs_wgsl, sky_cloud_funcs_wgsl, sky_bg_wgsl, NULL});
  WGPUShaderModule down_module = create_module(
    device, (const char* const* const[]){fs_tri_wgsl, bloom_down_wgsl, NULL});
  WGPUShaderModule up_module = create_module(
    device, (const char* const* const[]){fs_tri_wgsl, bloom_up_wgsl, NULL});
  WGPUShaderModule composite_module = create_module(
    device, (const char* const* const[]){fs_tri_wgsl, composite_wgsl, NULL});

  const WGPUColorTargetState hdr_target = color_target(HDR_FORMAT, NULL);

  /* Reverse-Z: the clear value is 0 (infinitely far) and nearer is greater. */
  WGPUDepthStencilState ocean_depth
    = wgpu_create_depth_stencil_state(&(create_depth_stencil_state_desc_t){
      .format              = DEPTH_FORMAT,
      .depth_write_enabled = true,
    });
  ocean_depth.depthCompare = WGPUCompareFunction_Greater;

  /* The sky only fills what the surface left at the cleared depth. */
  WGPUDepthStencilState sky_depth
    = wgpu_create_depth_stencil_state(&(create_depth_stencil_state_desc_t){
      .format              = DEPTH_FORMAT,
      .depth_write_enabled = false,
    });
  sky_depth.depthCompare = WGPUCompareFunction_Equal;

  /* One quadtree node per instance: x, z, size, level. */
  const WGPUVertexAttribute node_attribute = {
    .format         = WGPUVertexFormat_Float32x4,
    .offset         = 0,
    .shaderLocation = 0,
  };
  const WGPUVertexBufferLayout node_layout = {
    .arrayStride    = 4u * sizeof(float),
    .stepMode       = WGPUVertexStepMode_Instance,
    .attributeCount = 1,
    .attributes     = &node_attribute,
  };

  state.render.ocean = create_render_pipeline(
    device, STRVIEW("Ocean - Render pipeline"), ocean_module, &node_layout,
    &hdr_target, &ocean_depth, MSAA_SAMPLE_COUNT);
  state.render.sky = create_render_pipeline(
    device, STRVIEW("Sky - Render pipeline"), sky_module, NULL, &hdr_target,
    &sky_depth, MSAA_SAMPLE_COUNT);
  state.render.bloom_down
    = create_render_pipeline(device, STRVIEW("Bloom down - Render pipeline"),
                             down_module, NULL, &hdr_target, NULL, 1);

  /* The up-chain accumulates every blur level into the one below. */
  const WGPUBlendComponent additive = {
    .operation = WGPUBlendOperation_Add,
    .srcFactor = WGPUBlendFactor_One,
    .dstFactor = WGPUBlendFactor_One,
  };
  const WGPUBlendState additive_blend = {.color = additive, .alpha = additive};
  const WGPUColorTargetState up_target
    = color_target(HDR_FORMAT, &additive_blend);
  state.render.bloom_up
    = create_render_pipeline(device, STRVIEW("Bloom up - Render pipeline"),
                             up_module, NULL, &up_target, NULL, 1);

  const WGPUColorTargetState composite_target
    = color_target(wgpu_context->render_format, NULL);
  state.render.composite = create_render_pipeline(
    device, STRVIEW("Composite - Render pipeline"), composite_module, NULL,
    &composite_target, NULL, 1);

  wgpuShaderModuleRelease(ocean_module);
  wgpuShaderModuleRelease(sky_module);
  wgpuShaderModuleRelease(down_module);
  wgpuShaderModuleRelease(up_module);
  wgpuShaderModuleRelease(composite_module);
}

/* -------------------------------------------------------------------------- *
 * Bind groups
 * -------------------------------------------------------------------------- */

static void init_simulation_bind_groups(wgpu_context_t* wgpu_context)
{
  WGPUDevice device           = wgpu_context->device;
  const WGPUTextureFormat f16 = WGPUTextureFormat_RGBA16Float;

  state.bind_groups.sim_init = COMPUTE_BIND_GROUP(
    device, state.compute.sim_init, "Spectrum init - Bind group",
    bg_buffer(0, state.buffers.sim_uniform, sizeof(state.sim_data)),
    bg_buffer(1, state.buffers.initial_spectrum, SPECTRUM_BYTES));
  state.bind_groups.sim_evolve = COMPUTE_BIND_GROUP(
    device, state.compute.sim_evolve, "Spectrum evolve - Bind group",
    bg_buffer(0, state.buffers.sim_uniform, sizeof(state.sim_data)),
    bg_buffer(1, state.buffers.initial_spectrum, SPECTRUM_BYTES),
    bg_buffer(2, state.buffers.spectrum_a, SPECTRUM_BYTES),
    bg_buffer(3, state.buffers.spectrum_b, SPECTRUM_BYTES));
  state.bind_groups.fft_rows = COMPUTE_BIND_GROUP(
    device, state.compute.fft_rows, "FFT rows - Bind group",
    bg_buffer(0, state.buffers.spectrum_a, SPECTRUM_BYTES),
    bg_buffer(1, state.buffers.spectrum_b, SPECTRUM_BYTES));

  /* The column pass writes mip level 0 of the three simulation textures. */
  WGPUTextureView level0[3];
  WGPUTexture sim_textures[3]
    = {state.textures.displacement, state.textures.derivatives,
       state.textures.moments};
  for (uint32_t t = 0; t < 3u; ++t) {
    level0[t] = track_view(create_view(sim_textures[t], f16,
                                       WGPUTextureViewDimension_2DArray, 0, 1,
                                       0, CASCADE_COUNT));
  }
  state.bind_groups.fft_cols = COMPUTE_BIND_GROUP(
    device, state.compute.fft_cols, "FFT columns - Bind group",
    bg_buffer(0, state.buffers.spectrum_a, SPECTRUM_BYTES),
    bg_buffer(1, state.buffers.spectrum_b, SPECTRUM_BYTES),
    bg_view(2, level0[0]), bg_view(3, level0[1]), bg_view(4, level0[2]));

  for (uint32_t m = 1; m < SIM_MIP_COUNT; ++m) {
    WGPUTextureView src[3];
    WGPUTextureView dst[3];
    for (uint32_t t = 0; t < 3u; ++t) {
      src[t] = track_view(create_view(sim_textures[t], f16,
                                      WGPUTextureViewDimension_2DArray, m - 1u,
                                      1, 0, CASCADE_COUNT));
      dst[t] = track_view(create_view(sim_textures[t], f16,
                                      WGPUTextureViewDimension_2DArray, m, 1, 0,
                                      CASCADE_COUNT));
    }
    state.bind_groups.sim_mips[m - 1u] = COMPUTE_BIND_GROUP(
      device, state.compute.sim_mips, "Simulation mips - Bind group",
      bg_view(0, src[0]), bg_view(1, src[1]), bg_view(2, src[2]),
      bg_view(3, dst[0]), bg_view(4, dst[1]), bg_view(5, dst[2]));
  }
}

static void init_foam_bind_groups(wgpu_context_t* wgpu_context)
{
  WGPUDevice device           = wgpu_context->device;
  const WGPUTextureFormat f16 = WGPUTextureFormat_RGBA16Float;

  for (uint32_t i = 0; i < 2u; ++i) {
    WGPUTextureView previous0 = track_view(
      create_view(state.textures.foam_world[1u - i], f16,
                  WGPUTextureViewDimension_2DArray, 0, 1, 0, FOAM_LEVEL_COUNT));
    WGPUTextureView current0 = track_view(
      create_view(state.textures.foam_world[i], f16,
                  WGPUTextureViewDimension_2DArray, 0, 1, 0, FOAM_LEVEL_COUNT));
    state.bind_groups.foam_update[i] = COMPUTE_BIND_GROUP(
      device, state.compute.foam_update, "Foam update - Bind group",
      bg_buffer(0, state.buffers.foam_uniform, sizeof(state.foam_data)),
      bg_view(1, previous0), bg_view(2, current0),
      bg_view(3, state.views.displacement_full),
      bg_view(4, state.views.derivatives_full),
      bg_sampler(5, state.samplers.repeat),
      bg_sampler(6, state.samplers.repeat));

    for (uint32_t m = 1; m < FOAM_WORLD_MIPS; ++m) {
      WGPUTextureView src                          = track_view(create_view(
        state.textures.foam_world[i], f16, WGPUTextureViewDimension_2DArray,
        m - 1u, 1, 0, FOAM_LEVEL_COUNT));
      WGPUTextureView dst                          = track_view(create_view(
        state.textures.foam_world[i], f16, WGPUTextureViewDimension_2DArray, m,
        1, 0, FOAM_LEVEL_COUNT));
      state.bind_groups.foam_world_mips[i][m - 1u] = COMPUTE_BIND_GROUP(
        device, state.compute.array16_mips, "Foam mips - Bind group",
        bg_view(0, src), bg_view(1, dst));
    }
  }
}

static void init_atmosphere_bind_groups(wgpu_context_t* wgpu_context)
{
  WGPUDevice device         = wgpu_context->device;
  WGPUBuffer frame_uniform  = state.buffers.frame_uniform;
  const uint64_t frame_size = sizeof(state.frame_data);

  state.bind_groups.transmittance = COMPUTE_BIND_GROUP(
    device, state.compute.transmittance, "Transmittance - Bind group",
    bg_buffer(0, state.buffers.atmosphere_uniform, 4u * sizeof(float)),
    bg_view(1, state.views.transmittance));
  WGPUTextureView multiscatter_view = track_view(
    create_view(state.textures.multiscatter, WGPUTextureFormat_RGBA16Float,
                WGPUTextureViewDimension_2D, 0, 1, 0, 1));
  state.bind_groups.multiscatter = COMPUTE_BIND_GROUP(
    device, state.compute.multiscatter, "Multiple scattering - Bind group",
    bg_buffer(0, state.buffers.atmosphere_uniform, 4u * sizeof(float)),
    bg_view(1, state.views.transmittance), bg_sampler(2, state.samplers.clamp),
    bg_view(3, multiscatter_view));

  state.bind_groups.sky_view = COMPUTE_BIND_GROUP(
    device, state.compute.sky_view, "Sky view - Bind group",
    bg_buffer(0, frame_uniform, frame_size),
    bg_view(1, state.views.transmittance), bg_view(2, multiscatter_view),
    bg_sampler(3, state.samplers.clamp), bg_view(4, state.views.sky_view));
  state.bind_groups.env_cube = COMPUTE_BIND_GROUP(
    device, state.compute.env_cube, "Environment cube - Bind group",
    bg_buffer(0, frame_uniform, frame_size),
    bg_view(1, state.views.transmittance), bg_view(2, state.views.sky_view),
    bg_sampler(3, state.samplers.clamp),
    bg_view(4, state.views.env_mips_all[0]));
  state.bind_groups.sun_visibility = COMPUTE_BIND_GROUP(
    device, state.compute.sun_visibility, "Sun visibility - Bind group",
    bg_buffer(0, frame_uniform, frame_size),
    bg_view(1, state.views.transmittance), bg_view(2, state.views.sky_view),
    bg_sampler(3, state.samplers.clamp),
    bg_buffer(4, state.buffers.sun_visibility, SUN_VISIBILITY_BYTES));

  for (uint32_t m = 1; m < ENV_MIPS; ++m) {
    state.bind_groups.cube_mips[m - 1u] = COMPUTE_BIND_GROUP(
      device, state.compute.cube_mips, "Cube mips - Bind group",
      bg_view(0, state.views.env_mips_all[m - 1u]),
      bg_view(1, state.views.env_mips_all[m]));
  }

  state.bind_groups.height_probe = COMPUTE_BIND_GROUP(
    device, state.compute.height_probe, "Height probe - Bind group",
    bg_buffer(0, frame_uniform, frame_size),
    bg_view(1, state.views.displacement_full),
    bg_sampler(2, state.samplers.repeat),
    bg_buffer(3, state.buffers.probe_out, 4u * sizeof(float)));
}

static void init_render_bind_groups(wgpu_context_t* wgpu_context)
{
  WGPUDevice device         = wgpu_context->device;
  WGPUBuffer frame_uniform  = state.buffers.frame_uniform;
  const uint64_t frame_size = sizeof(state.frame_data);

  for (uint32_t i = 0; i < 2u; ++i) {
    state.bind_groups.ocean[i] = track_bind_group(RENDER_BIND_GROUP(
      device, state.render.ocean, "Ocean - Bind group",
      bg_buffer(0, frame_uniform, frame_size),
      bg_view(1, state.views.transmittance), bg_view(2, state.views.sky_view),
      bg_sampler(3, state.samplers.clamp),
      bg_view(4, state.views.displacement_full),
      bg_view(5, state.views.derivatives_full),
      bg_view(6, state.views.moments_full),
      bg_view(7, state.views.foam_detail_full),
      bg_view(8, state.views.env_cube), bg_sampler(9, state.samplers.aniso),
      bg_view(10, state.views.foam_world_full[i]),
      bg_buffer(11, state.buffers.sun_visibility, SUN_VISIBILITY_BYTES)));
  }
  state.bind_groups.sky = track_bind_group(RENDER_BIND_GROUP(
    device, state.render.sky, "Sky - Bind group",
    bg_buffer(0, frame_uniform, frame_size),
    bg_view(1, state.views.transmittance), bg_view(2, state.views.sky_view),
    bg_sampler(3, state.samplers.clamp)));
}

/* -------------------------------------------------------------------------- *
 * Foam detail texture (generated once)
 * -------------------------------------------------------------------------- */

static void init_foam_detail(wgpu_context_t* wgpu_context)
{
  WGPUDevice device             = wgpu_context->device;
  const WGPUTextureFormat rgba8 = WGPUTextureFormat_RGBA8Unorm;

  WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(
    device, &(WGPUCommandEncoderDescriptor){
              .label = STRVIEW("Foam detail - Command encoder"),
            });
  WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(
    encoder, &(WGPUComputePassDescriptor){
               .label = STRVIEW("Foam detail - Compute pass"),
             });

  WGPUBindGroup bind_groups[FOAM_DETAIL_MIPS];
  WGPUTextureView views[FOAM_DETAIL_MIPS];
  for (uint32_t m = 0; m < FOAM_DETAIL_MIPS; ++m) {
    views[m] = create_view(state.textures.foam_detail, rgba8,
                           WGPUTextureViewDimension_2D, m, 1, 0, 1);
  }

  bind_groups[0] = create_bind_group(
    device, wgpuComputePipelineGetBindGroupLayout(state.compute.foam_detail, 0),
    STRVIEW("Foam detail - Bind group"),
    (WGPUBindGroupEntry[]){bg_view(0, views[0])}, 1);
  wgpuComputePassEncoderSetPipeline(pass, state.compute.foam_detail);
  wgpuComputePassEncoderSetBindGroup(pass, 0, bind_groups[0], 0, NULL);
  wgpuComputePassEncoderDispatchWorkgroups(pass, FOAM_DETAIL_SIZE / 8u,
                                           FOAM_DETAIL_SIZE / 8u, 1);

  wgpuComputePassEncoderSetPipeline(pass, state.compute.rgba8_mips);
  for (uint32_t m = 1; m < FOAM_DETAIL_MIPS; ++m) {
    const uint32_t size = MAX(1u, FOAM_DETAIL_SIZE >> m);
    bind_groups[m]      = create_bind_group(
      device,
      wgpuComputePipelineGetBindGroupLayout(state.compute.rgba8_mips, 0),
      STRVIEW("Foam detail mips - Bind group"),
      (WGPUBindGroupEntry[]){bg_view(0, views[m - 1u]), bg_view(1, views[m])},
      2);
    wgpuComputePassEncoderSetBindGroup(pass, 0, bind_groups[m], 0, NULL);
    wgpuComputePassEncoderDispatchWorkgroups(pass, (size + 7u) / 8u,
                                             (size + 7u) / 8u, 1);
  }
  wgpuComputePassEncoderEnd(pass);
  wgpuComputePassEncoderRelease(pass);

  WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, NULL);
  wgpuQueueSubmit(wgpu_context->queue, 1, &commands);
  wgpuCommandBufferRelease(commands);
  wgpuCommandEncoderRelease(encoder);

  /* The command buffer keeps what it uses alive. */
  for (uint32_t m = 0; m < FOAM_DETAIL_MIPS; ++m) {
    wgpuBindGroupRelease(bind_groups[m]);
    wgpuTextureViewRelease(views[m]);
  }
}

/* -------------------------------------------------------------------------- *
 * Screen size dependent targets
 * -------------------------------------------------------------------------- */

static void destroy_screen_targets(void)
{
  screen_targets_t* screen = &state.screen;
  for (uint32_t m = 0; m < BLOOM_MAX_LEVELS; ++m) {
    WGPU_RELEASE_RESOURCE(BindGroup, screen->down_bind_groups[m])
    WGPU_RELEASE_RESOURCE(BindGroup, screen->up_bind_groups[m])
    WGPU_RELEASE_RESOURCE(TextureView, screen->bloom_views[m])
  }
  WGPU_RELEASE_RESOURCE(BindGroup, screen->composite_bind_group)
  WGPU_RELEASE_RESOURCE(TextureView, screen->color_ms_view)
  WGPU_RELEASE_RESOURCE(TextureView, screen->depth_ms_view)
  WGPU_RELEASE_RESOURCE(TextureView, screen->hdr_view)
  WGPU_RELEASE_RESOURCE(Texture, screen->color_ms)
  WGPU_RELEASE_RESOURCE(Texture, screen->depth_ms)
  WGPU_RELEASE_RESOURCE(Texture, screen->hdr)
  WGPU_RELEASE_RESOURCE(Texture, screen->bloom)
}

/* Mip levels a texture of this size can have. */
static uint32_t mip_level_count(uint32_t width, uint32_t height)
{
  uint32_t size   = MAX(width, height);
  uint32_t levels = 1u;
  while (size > 1u) {
    size >>= 1u;
    ++levels;
  }
  return levels;
}

/* Only what depends on the window size is recreated: no pipeline, static
 * buffer or simulation resource is touched. */
static void init_screen_targets(wgpu_context_t* wgpu_context)
{
  WGPUDevice device        = wgpu_context->device;
  WGPUQueue queue          = wgpu_context->queue;
  screen_targets_t* screen = &state.screen;

  destroy_screen_targets();

  const uint32_t width  = (uint32_t)MAX(1, wgpu_context->width);
  const uint32_t height = (uint32_t)MAX(1, wgpu_context->height);
  screen->width         = width;
  screen->height        = height;

  screen->color_ms = create_texture(
    device, STRVIEW("Scene color MSAA - Texture"), width, height, 1, 1,
    HDR_FORMAT, WGPUTextureUsage_RenderAttachment, MSAA_SAMPLE_COUNT);
  screen->depth_ms = create_texture(
    device, STRVIEW("Scene depth MSAA - Texture"), width, height, 1, 1,
    DEPTH_FORMAT, WGPUTextureUsage_RenderAttachment, MSAA_SAMPLE_COUNT);
  screen->hdr = create_texture(
    device, STRVIEW("Scene HDR - Texture"), width, height, 1, 1, HDR_FORMAT,
    WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_TextureBinding, 1);

  /* Half resolution bloom pyramid. A small window has fewer mip levels than
   * BLOOM_MAX_LEVELS, so the chain gets shorter. */
  const uint32_t bloom_width  = MAX(1u, width >> 1u);
  const uint32_t bloom_height = MAX(1u, height >> 1u);
  const uint32_t levels
    = MIN(BLOOM_MAX_LEVELS, mip_level_count(bloom_width, bloom_height));
  screen->bloom_levels = levels;
  screen->bloom        = create_texture(
    device, STRVIEW("Bloom - Texture"), bloom_width, bloom_height, 1, levels,
    HDR_FORMAT,
    WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_TextureBinding, 1);

  screen->color_ms_view = create_view(screen->color_ms, HDR_FORMAT,
                                      WGPUTextureViewDimension_2D, 0, 1, 0, 1);
  screen->depth_ms_view = create_view(screen->depth_ms, DEPTH_FORMAT,
                                      WGPUTextureViewDimension_2D, 0, 1, 0, 1);
  screen->hdr_view      = create_view(screen->hdr, HDR_FORMAT,
                                      WGPUTextureViewDimension_2D, 0, 1, 0, 1);
  for (uint32_t m = 0; m < levels; ++m) {
    screen->bloom_views[m] = create_view(
      screen->bloom, HDR_FORMAT, WGPUTextureViewDimension_2D, m, 1, 0, 1);
  }

  for (uint32_t m = 0; m < levels; ++m) {
    /* Level 0 reads the full resolution scene, the others the level above. */
    const uint32_t src_width
      = (m == 0u) ? width : MAX(1u, bloom_width >> (m - 1u));
    const uint32_t src_height
      = (m == 0u) ? height : MAX(1u, bloom_height >> (m - 1u));
    const float down[4] = {1.0f / (float)src_width, 1.0f / (float)src_height,
                           (m == 0u) ? 1.0f : 0.0f, 0.0f};
    write_buffer(queue, state.buffers.bloom_uniforms[m], down, sizeof(down));
    screen->down_bind_groups[m] = RENDER_BIND_GROUP(
      device, state.render.bloom_down, "Bloom down - Bind group",
      bg_view(0, (m == 0u) ? screen->hdr_view : screen->bloom_views[m - 1u]),
      bg_sampler(1, state.samplers.linear),
      bg_buffer(2, state.buffers.bloom_uniforms[m], 4u * sizeof(float)));
  }
  for (uint32_t m = 1; m < levels; ++m) {
    const float up[4] = {1.0f / (float)MAX(1u, bloom_width >> m),
                         1.0f / (float)MAX(1u, bloom_height >> m), 1.0f, 1.0f};
    WGPUBuffer ubo    = state.buffers.bloom_uniforms[BLOOM_MAX_LEVELS + m];
    write_buffer(queue, ubo, up, sizeof(up));
    screen->up_bind_groups[m] = RENDER_BIND_GROUP(
      device, state.render.bloom_up, "Bloom up - Bind group",
      bg_view(0, screen->bloom_views[m]), bg_sampler(1, state.samplers.linear),
      bg_buffer(2, ubo, 4u * sizeof(float)));
  }
  screen->composite_bind_group = RENDER_BIND_GROUP(
    device, state.render.composite, "Composite - Bind group",
    bg_view(0, screen->hdr_view), bg_view(1, screen->bloom_views[0]),
    bg_sampler(2, state.samplers.linear),
    bg_buffer(3, state.buffers.composite_uniform,
              sizeof(state.composite_data)));
}

static bool targets_out_of_date(const wgpu_context_t* wgpu_context)
{
  return (uint32_t)MAX(1, wgpu_context->width) != state.screen.width
         || (uint32_t)MAX(1, wgpu_context->height) != state.screen.height;
}

/* -------------------------------------------------------------------------- *
 * Camera
 *
 * camera_t holds the pose: position in metres, rotation[0] = pitch and
 * rotation[1] = yaw in degrees, movement_speed in m/s. The view is built
 * relative to the camera (the position is a uniform), which keeps the vertex
 * math accurate far from the origin.
 * -------------------------------------------------------------------------- */

typedef struct {
  vec3 forward;
  vec3 right;
  vec3 up;
} camera_basis_t;

static camera_basis_t camera_basis(void)
{
  const float yaw   = glm_rad(state.camera.rotation[1]);
  const float pitch = glm_rad(state.camera.rotation[0]);
  const float cy = cosf(yaw), sy = sinf(yaw);
  const float cp = cosf(pitch), sp = sinf(pitch);
  camera_basis_t basis;
  glm_vec3_copy((vec3){cp * sy, sp, -cp * cy}, basis.forward);
  glm_vec3_copy((vec3){cy, 0.0f, sy}, basis.right);
  glm_vec3_cross(basis.right, basis.forward, basis.up);
  return basis;
}

static bool key_held(keycode_t key)
{
  return state.keys_down[key];
}

static void update_camera(float dt)
{
  camera_t* camera = &state.camera;

  const bool use_keys = !imgui_overlay_want_capture_keyboard();
  const float forward
    = use_keys ? (float)(key_held(KEY_W) - key_held(KEY_S)) : 0.0f;
  const float strafe
    = use_keys ? (float)(key_held(KEY_D) - key_held(KEY_A)) : 0.0f;
  const float climb = use_keys ?
                        (float)((key_held(KEY_E) || key_held(KEY_SPACE))
                                - (key_held(KEY_Q) || key_held(KEY_C))) :
                        0.0f;

  const float cp = cosf(glm_rad(camera->rotation[0]));
  const float sp = sinf(glm_rad(camera->rotation[0]));
  const float cy = cosf(glm_rad(camera->rotation[1]));
  const float sy = sinf(glm_rad(camera->rotation[1]));

  const float boost = (key_held(KEY_LEFT_SHIFT) || key_held(KEY_RIGHT_SHIFT)) ?
                        CAMERA_SPEED_BOOST :
                        1.0f;
  const float step  = camera->movement_speed * boost * dt;
  camera->position[0] += (forward * cp * sy + strafe * cy) * step;
  camera->position[1] += (forward * sp + climb) * step;
  camera->position[2] += (-forward * cp * cy + strafe * sy) * step;
  camera->position[1] = CLAMP(camera->position[1], CAMERA_MIN_Y, CAMERA_MAX_Y);

  /* Stay clear of the displaced surface under the camera. */
  const float min_y = state.water_height + CAMERA_WATER_CLEARANCE;
  if (camera->position[1] < min_y) {
    camera->position[1] += (min_y - camera->position[1])
                           * MIN(1.0f, dt * CAMERA_WATER_FOLLOW_RATE);
  }
}

/* -------------------------------------------------------------------------- *
 * Surface mesh: CDLOD quadtree node selection (CPU, no allocation)
 * -------------------------------------------------------------------------- */

static bool node_in_range(double x0, double z0, double size, double radius)
{
  const double dx
    = MAX(MAX(x0 - state.lod.cam_x, 0.0), state.lod.cam_x - (x0 + size));
  const double dz
    = MAX(MAX(z0 - state.lod.cam_z, 0.0), state.lod.cam_z - (z0 + size));
  const double dy = MAX(MAX(-HEIGHT_BOUND - state.lod.cam_y, 0.0),
                        state.lod.cam_y - HEIGHT_BOUND);
  return dx * dx + dy * dy + dz * dz <= radius * radius;
}

static bool node_in_frustum(double x0, double z0, double size)
{
  const double min_x = x0 - HORIZONTAL_MARGIN - state.lod.cam_x;
  const double max_x = x0 + size + HORIZONTAL_MARGIN - state.lod.cam_x;
  const double min_z = z0 - HORIZONTAL_MARGIN - state.lod.cam_z;
  const double max_z = z0 + size + HORIZONTAL_MARGIN - state.lod.cam_z;
  const double min_y = -HEIGHT_BOUND - state.lod.cam_y;
  const double max_y = HEIGHT_BOUND - state.lod.cam_y;
  for (uint32_t p = 0; p < 16u; p += 4u) {
    const double a = state.lod.planes[p], b = state.lod.planes[p + 1u];
    const double c = state.lod.planes[p + 2u], d = state.lod.planes[p + 3u];
    const double px = (a > 0.0) ? max_x : min_x;
    const double py = (b > 0.0) ? max_y : min_y;
    const double pz = (c > 0.0) ? max_z : min_z;
    if (a * px + b * py + c * pz + d < 0.0) {
      return false;
    }
  }
  return true;
}

static void add_node(double x0, double z0, double size, uint32_t level)
{
  if (state.lod.node_count >= MAX_NODES) {
    return;
  }
  float* node = &state.lod.instances[state.lod.node_count * 4u];
  node[0]     = (float)x0;
  node[1]     = (float)z0;
  node[2]     = (float)size;
  node[3]     = (float)level;
  state.lod.node_count++;
}

/* Returns false when the node is outside the range of its level, so that the
 * parent draws it at the coarser level. */
static bool select_node(double x0, double z0, double size, uint32_t level)
{
  if (!node_in_range(x0, z0, size, state.lod.ranges[level])) {
    return false;
  }
  if (!node_in_range(x0, z0, size, MAX_VIEW_DISTANCE)
      || !node_in_frustum(x0, z0, size)) {
    return true;
  }
  if (level == 0u
      || !node_in_range(x0, z0, size, state.lod.ranges[level - 1u])) {
    add_node(x0, z0, size, level);
    return true;
  }
  const double half = size * 0.5;
  for (uint32_t i = 0; i < 4u; ++i) {
    const double nx = x0 + (double)(i & 1u) * half;
    const double nz = z0 + (double)(i >> 1u) * half;
    if (!select_node(nx, nz, half, level - 1u)) {
      if (node_in_range(nx, nz, half, MAX_VIEW_DISTANCE)
          && node_in_frustum(nx, nz, half)) {
        add_node(nx, nz, half, level - 1u);
      }
    }
  }
  return true;
}

static void select_nodes(void)
{
  state.lod.node_count = 0;
  state.lod.cam_x      = state.camera.position[0];
  state.lod.cam_y      = state.camera.position[1];
  state.lod.cam_z      = state.camera.position[2];

  /* Side planes from the camera-relative view-projection (rows 3 +- 0, 3 +- 1).
   */
  const float* m = &state.view_proj[0][0];
  for (uint32_t i = 0; i < 4u; ++i) {
    const uint32_t r = i >> 1u;
    const float s    = (i & 1u) ? -1.0f : 1.0f;
    double* plane    = &state.lod.planes[i * 4u];
    plane[0]         = (double)(m[3] + s * m[r]);
    plane[1]         = (double)(m[7] + s * m[4u + r]);
    plane[2]         = (double)(m[11] + s * m[8u + r]);
    plane[3]         = (double)(m[15] + s * m[12u + r]);
  }

  const uint32_t top    = LOD_COUNT - 1u;
  const double top_size = LEAF_SIZE * (double)(1u << top);
  const int32_t x_first
    = (int32_t)floor((state.lod.cam_x - MAX_VIEW_DISTANCE) / top_size);
  const int32_t x_last
    = (int32_t)floor((state.lod.cam_x + MAX_VIEW_DISTANCE) / top_size);
  const int32_t z_first
    = (int32_t)floor((state.lod.cam_z - MAX_VIEW_DISTANCE) / top_size);
  const int32_t z_last
    = (int32_t)floor((state.lod.cam_z + MAX_VIEW_DISTANCE) / top_size);
  for (int32_t zi = z_first; zi <= z_last; ++zi) {
    for (int32_t xi = x_first; xi <= x_last; ++xi) {
      select_node((double)xi * top_size, (double)zi * top_size, top_size, top);
    }
  }
}

/* -------------------------------------------------------------------------- *
 * Uniforms
 * -------------------------------------------------------------------------- */

static void set_vec4(float* dst, float x, float y, float z, float w)
{
  dst[0] = x;
  dst[1] = y;
  dst[2] = z;
  dst[3] = w;
}

static void update_simulation_uniforms(float dt)
{
  const ocean_settings_t* s = &state.settings;
  float* f                  = state.sim_data;

  for (uint32_t c = 0; c < CASCADE_COUNT; ++c) {
    const float length = cascade_length[c];
    f[c]               = length;
    /* Each cascade handles the wave numbers up to where the next, smaller
     * patch takes over; the last one stops just below its Nyquist limit. */
    f[16u + c] = (c < CASCADE_COUNT - 1u) ?
                   (2.0f * GLM_PIf * 6.0f) / cascade_length[c + 1u] :
                   (GLM_PIf * (float)SIM_SIZE / length) * 0.98f;
  }
  f[8] = GLM_PIf / cascade_length[0];
  for (uint32_t c = 1; c < CASCADE_COUNT; ++c) {
    f[8u + c] = f[16u + c - 1u];
  }
  const float wind_dir = glm_rad(s->wind_dir);
  const float swell_k  = 2.0f * GLM_PIf / s->swell_length;
  set_vec4(&f[40], s->wind_speed, wind_dir, s->fetch_km * 1000.0f, 3.3f);
  set_vec4(&f[44], s->swell_hs, glm_rad(s->swell_dir), sqrtf(9.81f * swell_k),
           s->swell_spread);
  set_vec4(&f[48], s->choppy, 0.0012f, SPECTRUM_LOOP_SECONDS, 1.0f);
  set_vec4(&f[52], state.simulation_time, dt, 2.2f, 1.0f);
}

static void update_foam_uniforms(float dt)
{
  const ocean_settings_t* s = &state.settings;
  int32_t* words_i          = state.foam_data.i;
  float* words_f            = state.foam_data.f;

  for (uint32_t l = 0; l < FOAM_LEVEL_COUNT; ++l) {
    const float texel    = foam_level_size[l] / (float)FOAM_WORLD_SIZE;
    const int32_t cx     = (int32_t)floorf(state.camera.position[0] / texel);
    const int32_t cz     = (int32_t)floorf(state.camera.position[2] / texel);
    words_i[l * 4u]      = cx;
    words_i[l * 4u + 1u] = cz;
    /* First frame: pretend the previous window was far away so everything
     * is reset. */
    words_i[l * 4u + 2u]
      = state.has_foam_history ? state.foam_previous_texel[l][0] : cx + 100000;
    words_i[l * 4u + 3u]
      = state.has_foam_history ? state.foam_previous_texel[l][1] : cz + 100000;
    state.foam_previous_texel[l][0] = cx;
    state.foam_previous_texel[l][1] = cz;
    words_f[8u + l]                 = texel;
  }
  state.has_foam_history = true;

  words_f[10] = dt;
  words_f[11] = 0.22f; /* decay per second */
  set_vec4(&words_f[12], 0.52f + 0.16f * s->foam, 2.0f, 1.0f, 0.0f);
  for (uint32_t c = 0; c < CASCADE_COUNT; ++c) {
    words_f[16u + c] = cascade_length[c];
    words_f[24u + c] = 1.0f / cascade_length[c];
  }
  /* Foam drifts slowly downwind. */
  const float drift = 0.03f * s->wind_speed;
  words_f[32]       = cosf(glm_rad(s->wind_dir)) * drift;
  words_f[33]       = sinf(glm_rad(s->wind_dir)) * drift;
}

static void update_frame_uniforms(void)
{
  const ocean_settings_t* s = &state.settings;
  float* f                  = state.frame_data;
  const float width         = (float)state.screen.width;
  const float height        = (float)state.screen.height;
  const float aspect        = width / height;
  const float tan_y         = tanf(glm_rad(s->fov) * 0.5f);
  const float tan_x         = tan_y * aspect;

  mat4 proj;
  perspective_matrix_reversed_z_infinite_far(glm_rad(s->fov), aspect,
                                             CAMERA_NEAR, proj);
  const camera_basis_t b = camera_basis();
  mat4 view              = GLM_MAT4_ZERO_INIT;
  view[0][0]             = b.right[0];
  view[1][0]             = b.right[1];
  view[2][0]             = b.right[2];
  view[0][1]             = b.up[0];
  view[1][1]             = b.up[1];
  view[2][1]             = b.up[2];
  view[0][2]             = -b.forward[0];
  view[1][2]             = -b.forward[1];
  view[2][2]             = -b.forward[2];
  view[3][3]             = 1.0f;
  glm_mat4_mul(proj, view, state.view_proj);

  memcpy(f, state.view_proj, sizeof(mat4));
  const float time = (float)state.animation_time;
  set_vec4(&f[16], state.camera.position[0], state.camera.position[1],
           state.camera.position[2], time);
  set_vec4(&f[20], b.right[0] * tan_x, b.right[1] * tan_x, b.right[2] * tan_x,
           0.0f);
  set_vec4(&f[24], b.up[0] * tan_y, b.up[1] * tan_y, b.up[2] * tan_y, 0.0f);
  set_vec4(&f[28], b.forward[0], b.forward[1], b.forward[2], 0.0f);

  const float sun_e = glm_rad(s->sun_elev);
  const float sun_a = glm_rad(s->sun_azim);
  set_vec4(&f[32], sinf(sun_a) * cosf(sun_e), sinf(sun_e),
           -cosf(sun_a) * cosf(sun_e), 14.0f);
  set_vec4(&f[36], width, height, 1.0f / width, 1.0f / height);
  for (uint32_t c = 0; c < CASCADE_COUNT; ++c) {
    f[40u + c] = cascade_length[c];
    f[48u + c] = 1.0f / cascade_length[c];
  }
  set_vec4(&f[56], cosf(glm_rad(s->wind_dir)), sinf(glm_rad(s->wind_dir)),
           s->wind_speed, 0.0f);
  set_vec4(&f[64], (float)LOD_BASE_RANGE, (float)GRID_QUADS, foam_level_size[0],
           foam_level_size[1]);
  set_vec4(&f[68], s->exposure, s->bloom,
           (float)(state.frame_index % FRAME_INDEX_PERIOD),
           (float)s->debug_view);
  const float altitude_km = fmaxf(state.camera.position[1], 10.0f) * 0.001f;
  set_vec4(&f[72], s->haze, altitude_km, s->veil, 0.9f);
  /* Deep water body scatter colour (greenish coastal water) and the
   * unresolved slope variance. */
  set_vec4(&f[76], 0.016f * s->turbidity, 0.080f * s->turbidity,
           0.096f * s->turbidity, 0.0024f);
  set_vec4(&f[80], 0.035f, 0.120f, 0.085f, 2.6f);
  set_vec4(&f[84], 0.36f + 0.12f * s->foam, 2.5f, 1.0f, 1.0f);
  set_vec4(&f[88], (5.802e-3f + 4.40e-3f * s->haze) * 1e-3f,
           (13.558e-3f + 4.40e-3f * s->haze) * 1e-3f,
           (33.1e-3f + 4.40e-3f * s->haze) * 1e-3f, 1.1e-4f);
  set_vec4(&f[92], 1.5f, s->clouds, 2.2f, time);
}

static void update_composite_uniforms(wgpu_context_t* wgpu_context)
{
  const ocean_settings_t* s = &state.settings;
  float* c                  = state.composite_data;
  set_vec4(&c[0], s->exposure, s->bloom, (float)(state.frame_index % 64u),
           0.10f);
  set_vec4(&c[4], 1.05f, 1.06f, -0.19f,
           1.0f / (float)state.screen.bloom_levels);
  set_vec4(&c[8], is_srgb_format(wgpu_context->render_format) ? 1.0f : 0.0f,
           0.0f, 0.0f, 0.0f);
}

/* -------------------------------------------------------------------------- *
 * GUI
 * -------------------------------------------------------------------------- */

static const slider_t sliders[] = {
  {"Wind speed (m/s)", &state.settings.wind_speed, 2.0f, 20.0f, "%.1f",
   CHANGE_SPECTRUM},
  {"Wind direction (deg)", &state.settings.wind_dir, 0.0f, 360.0f, "%.0f",
   CHANGE_SPECTRUM},
  {"Fetch (km)", &state.settings.fetch_km, 5.0f, 800.0f, "%.0f",
   CHANGE_SPECTRUM},
  {"Swell height (m)", &state.settings.swell_hs, 0.0f, 4.0f, "%.2f",
   CHANGE_SPECTRUM},
  {"Swell wavelength (m)", &state.settings.swell_length, 30.0f, 300.0f, "%.0f",
   CHANGE_SPECTRUM},
  {"Swell direction (deg)", &state.settings.swell_dir, 0.0f, 360.0f, "%.0f",
   CHANGE_SPECTRUM},
  {"Choppiness", &state.settings.choppy, 0.0f, 1.6f, "%.2f", CHANGE_SPECTRUM},
  {"Water turbidity", &state.settings.turbidity, 0.2f, 3.0f, "%.2f",
   CHANGE_SKY},
  {"Foam", &state.settings.foam, 0.0f, 3.0f, "%.2f", CHANGE_NONE},
  {"Sun elevation (deg)", &state.settings.sun_elev, -2.0f, 60.0f, "%.1f",
   CHANGE_SKY},
  {"Sun azimuth (deg)", &state.settings.sun_azim, -180.0f, 180.0f, "%.1f",
   CHANGE_SKY},
  {"Haze", &state.settings.haze, 0.5f, 15.0f, "%.1f",
   CHANGE_ATMOSPHERE | CHANGE_SKY},
  {"Low clouds", &state.settings.clouds, 0.0f, 1.0f, "%.2f", CHANGE_SKY},
  {"Cloud deck", &state.settings.veil, 0.0f, 1.0f, "%.2f", CHANGE_SKY},
  {"Exposure", &state.settings.exposure, 0.1f, 4.0f, "%.2f", CHANGE_NONE},
  {"Bloom", &state.settings.bloom, 0.0f, 0.3f, "%.3f", CHANGE_NONE},
  {"Field of view (deg)", &state.settings.fov, 30.0f, 100.0f, "%.0f",
   CHANGE_NONE},
};

static void apply_changes(uint32_t changes)
{
  if (changes & CHANGE_SPECTRUM) {
    state.is_spectrum_dirty = true;
  }
  if (changes & CHANGE_ATMOSPHERE) {
    state.is_atmosphere_dirty = true;
  }
  if (changes & CHANGE_SKY) {
    state.env_full_refreshes = ENV_FULL_REFRESHES;
  }
}

static void render_gui(void)
{
  if (!state.is_gui_visible) {
    return;
  }

  igSetNextWindowPos((ImVec2){10.0f, 10.0f}, ImGuiCond_FirstUseEver,
                     (ImVec2){0.0f, 0.0f});
  igSetNextWindowSize((ImVec2){340.0f, 0.0f}, ImGuiCond_FirstUseEver);
  if (igBegin("Ocean Scene", NULL, ImGuiWindowFlags_AlwaysAutoResize)) {
    imgui_overlay_text(
      "%.0f fps  %.2f ms", (double)state.fps,
      (double)((state.fps > 0.0f) ? 1000.0f / state.fps : 0.0f));
    if (state.timing.has_timestamp_query) {
      imgui_overlay_text("GPU %.2f ms", (double)state.timing.gpu_ms);
    }
    imgui_overlay_text("%u nodes  %ux%u", (unsigned)state.lod.node_count,
                       (unsigned)state.screen.width,
                       (unsigned)state.screen.height);
    imgui_overlay_text("Drag: look | WASD: move | Space/E: up | Q/C: down");
    imgui_overlay_text("Shift: 5x speed | Wheel: speed | H: hide GUI");
    imgui_overlay_text("Camera speed: %.1f m/s",
                       (double)state.camera.movement_speed);

    if (imgui_overlay_button("Reset camera")) {
      reset_camera();
    }
    igSameLine(0.0f, 8.0f);
    if (imgui_overlay_button("Reset settings")) {
      reset_settings();
    }

    for (uint32_t i = 0; i < ARRAY_SIZE(sliders); ++i) {
      if (imgui_overlay_slider_float(sliders[i].label, sliders[i].value,
                                     sliders[i].min, sliders[i].max,
                                     sliders[i].format)) {
        apply_changes(sliders[i].changes);
      }
    }
    imgui_overlay_slider_int("Debug view", &state.settings.debug_view, 0, 7);
  }
  igEnd();
}

/* -------------------------------------------------------------------------- *
 * Input
 * -------------------------------------------------------------------------- */

static void input_event_cb(wgpu_context_t* wgpu_context,
                           const input_event_t* input_event)
{
  imgui_overlay_handle_input(wgpu_context, input_event);

  for (uint32_t k = 0; k < KEY_NUM; ++k) {
    state.keys_down[k] = input_event->keys_down[k] != 0u;
  }

  switch (input_event->type) {
    case INPUT_EVENT_TYPE_MOUSE_MOVE:
      /* The deltas are previous minus current cursor position. */
      if (!imgui_overlay_want_capture_mouse() && input_event->mouse_btn_pressed
          && (input_event->mouse_button == BUTTON_LEFT
              || input_event->mouse_button == BUTTON_RIGHT)) {
        camera_t* camera   = &state.camera;
        const float to_deg = glm_deg(CAMERA_LOOK_SENSITIVITY);
        camera->rotation[1] -= input_event->mouse_dx * to_deg;
        camera->rotation[0]
          = CLAMP(camera->rotation[0] + input_event->mouse_dy * to_deg,
                  -glm_deg(CAMERA_MAX_PITCH), glm_deg(CAMERA_MAX_PITCH));
      }
      break;
    case INPUT_EVENT_TYPE_MOUSE_SCROLL:
      if (!imgui_overlay_want_capture_mouse()) {
        const float factor = (input_event->scroll_y > 0.0f) ?
                               CAMERA_WHEEL_FACTOR :
                               1.0f / CAMERA_WHEEL_FACTOR;
        state.camera.movement_speed
          = CLAMP(state.camera.movement_speed * factor, CAMERA_MIN_SPEED,
                  CAMERA_MAX_SPEED);
      }
      break;
    case INPUT_EVENT_TYPE_KEY_DOWN:
      if (!imgui_overlay_want_capture_keyboard()
          && input_event->key_code == KEY_H) {
        state.is_gui_visible = !state.is_gui_visible;
      }
      break;
    default:
      break;
  }
}

/* -------------------------------------------------------------------------- *
 * Water height read-back
 * -------------------------------------------------------------------------- */

static void probe_map_cb(WGPUMapAsyncStatus status, WGPUStringView message,
                         void* userdata1, void* userdata2)
{
  UNUSED_VAR(message);
  UNUSED_VAR(userdata1);
  UNUSED_VAR(userdata2);

  state.is_probe_pending = false;
  if (status != WGPUMapAsyncStatus_Success) {
    return;
  }
  const float* mapped = (const float*)wgpuBufferGetConstMappedRange(
    state.buffers.probe_read, 0, 4u * sizeof(float));
  /* Reject NaN and nonsense (the build uses fast-math, so no isfinite). */
  if (mapped && fabsf(mapped[0]) < WATER_HEIGHT_LIMIT) {
    state.water_height = mapped[0];
  }
  wgpuBufferUnmap(state.buffers.probe_read);
}

static void request_probe_map(void)
{
  state.is_probe_pending = true;
  wgpuBufferMapAsync(state.buffers.probe_read, WGPUMapMode_Read, 0,
                     4u * sizeof(float),
                     (WGPUBufferMapCallbackInfo){
                       .mode     = WGPUCallbackMode_AllowProcessEvents,
                       .callback = probe_map_cb,
                     });
}

/* -------------------------------------------------------------------------- *
 * GPU timing (when the device supports timestamp queries)
 * -------------------------------------------------------------------------- */

static void init_timing(wgpu_context_t* wgpu_context)
{
  WGPUDevice device = wgpu_context->device;
  state.timing.has_timestamp_query
    = wgpuAdapterHasFeature(wgpu_context->adapter,
                            WGPUFeatureName_TimestampQuery)
      && wgpuDeviceHasFeature(device, WGPUFeatureName_TimestampQuery);
  if (!state.timing.has_timestamp_query) {
    return;
  }
  state.timing.query_set = wgpuDeviceCreateQuerySet(
    device, &(WGPUQuerySetDescriptor){
              .label = STRVIEW("Frame time - Query set"),
              .type  = WGPUQueryType_Timestamp,
              .count = TIMESTAMP_COUNT,
            });
  state.timing.resolve_buffer
    = create_buffer(device, STRVIEW("Frame time - Resolve buffer"),
                    TIMESTAMP_COUNT * sizeof(uint64_t),
                    WGPUBufferUsage_QueryResolve | WGPUBufferUsage_CopySrc);
  state.timing.read_buffer
    = create_buffer(device, STRVIEW("Frame time - Read-back buffer"),
                    TIMESTAMP_COUNT * sizeof(uint64_t),
                    WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
}

static void timing_map_cb(WGPUMapAsyncStatus status, WGPUStringView message,
                          void* userdata1, void* userdata2)
{
  UNUSED_VAR(message);
  UNUSED_VAR(userdata1);
  UNUSED_VAR(userdata2);

  state.timing.is_pending = false;
  if (status != WGPUMapAsyncStatus_Success) {
    return;
  }
  const uint64_t* mapped = (const uint64_t*)wgpuBufferGetConstMappedRange(
    state.timing.read_buffer, 0, TIMESTAMP_COUNT * sizeof(uint64_t));
  if (mapped && mapped[TIMESTAMP_COUNT - 1u] > mapped[0]) {
    const float ms
      = (float)((double)(mapped[TIMESTAMP_COUNT - 1u] - mapped[0]) * 1e-6);
    if (ms < GPU_TIME_LIMIT_MS) {
      state.timing.gpu_ms
        = (state.timing.gpu_ms > 0.0f) ?
            state.timing.gpu_ms * 0.8f + ms * 0.2f /* smoothed */
            :
            ms;
    }
  }
  wgpuBufferUnmap(state.timing.read_buffer);
}

static void request_timing_map(void)
{
  state.timing.is_pending = true;
  wgpuBufferMapAsync(state.timing.read_buffer, WGPUMapMode_Read, 0,
                     TIMESTAMP_COUNT * sizeof(uint64_t),
                     (WGPUBufferMapCallbackInfo){
                       .mode     = WGPUCallbackMode_AllowProcessEvents,
                       .callback = timing_map_cb,
                     });
}

/* -------------------------------------------------------------------------- *
 * Rendering
 * -------------------------------------------------------------------------- */

static void dispatch(WGPUComputePassEncoder pass, WGPUComputePipeline pipeline,
                     WGPUBindGroup bind_group, uint32_t x, uint32_t y,
                     uint32_t z)
{
  wgpuComputePassEncoderSetPipeline(pass, pipeline);
  wgpuComputePassEncoderSetBindGroup(pass, 0, bind_group, 0, NULL);
  wgpuComputePassEncoderDispatchWorkgroups(pass, x, y, z);
}

static uint32_t groups_for(uint32_t size)
{
  return (size + 7u) / 8u;
}

/* FFT ocean, foam maps, probe, atmosphere and environment cube. */
static void encode_compute(WGPUCommandEncoder encoder,
                           const WGPUPassTimestampWrites* timestamps)
{
  WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(
    encoder, &(WGPUComputePassDescriptor){
               .label           = STRVIEW("Simulation and sky - Compute pass"),
               .timestampWrites = timestamps,
             });

  if (state.is_spectrum_dirty) {
    dispatch(pass, state.compute.sim_init, state.bind_groups.sim_init,
             SIM_SIZE / 16u, SIM_SIZE / 16u, CASCADE_COUNT);
    state.is_spectrum_dirty = false;
  }
  if (state.is_atmosphere_dirty) {
    dispatch(pass, state.compute.transmittance, state.bind_groups.transmittance,
             TRANSMITTANCE_WIDTH / 8u, TRANSMITTANCE_HEIGHT / 8u, 1);
    dispatch(pass, state.compute.multiscatter, state.bind_groups.multiscatter,
             MULTISCATTER_SIZE / 8u, MULTISCATTER_SIZE / 8u, 1);
    state.is_atmosphere_dirty = false;
    state.has_sky_view        = false;
  }

  /* Waves: evolve the spectrum, transform it, and build the mip chains. */
  dispatch(pass, state.compute.sim_evolve, state.bind_groups.sim_evolve,
           SIM_SIZE / 16u, SIM_SIZE / 16u, CASCADE_COUNT);
  dispatch(pass, state.compute.fft_rows, state.bind_groups.fft_rows, SIM_SIZE,
           1, CASCADE_COUNT);
  dispatch(pass, state.compute.fft_cols, state.bind_groups.fft_cols, SIM_SIZE,
           1, CASCADE_COUNT);
  wgpuComputePassEncoderSetPipeline(pass, state.compute.sim_mips);
  for (uint32_t m = 1; m < SIM_MIP_COUNT; ++m) {
    const uint32_t groups = groups_for(SIM_SIZE >> m);
    wgpuComputePassEncoderSetBindGroup(
      pass, 0, state.bind_groups.sim_mips[m - 1u], 0, NULL);
    wgpuComputePassEncoderDispatchWorkgroups(pass, groups, groups,
                                             CASCADE_COUNT);
  }

  /* Persistent foam, written to the other half of the ping-pong pair. */
  state.foam_current = 1u - state.foam_current;
  dispatch(pass, state.compute.foam_update,
           state.bind_groups.foam_update[state.foam_current],
           FOAM_WORLD_SIZE / 8u, FOAM_WORLD_SIZE / 8u, FOAM_LEVEL_COUNT);
  wgpuComputePassEncoderSetPipeline(pass, state.compute.array16_mips);
  for (uint32_t m = 1; m < FOAM_WORLD_MIPS; ++m) {
    const uint32_t groups = groups_for(MAX(1u, FOAM_WORLD_SIZE >> m));
    wgpuComputePassEncoderSetBindGroup(
      pass, 0, state.bind_groups.foam_world_mips[state.foam_current][m - 1u], 0,
      NULL);
    wgpuComputePassEncoderDispatchWorkgroups(pass, groups, groups,
                                             FOAM_LEVEL_COUNT);
  }

  dispatch(pass, state.compute.height_probe, state.bind_groups.height_probe, 1,
           1, 1);

  /* The sky view LUT depends on the sun elevation, the haze and the camera
   * altitude only, and the altitude is constant below 10 m. */
  const float* f         = state.frame_data;
  const float sky_key[3] = {f[72], f[33], f[73]};
  if (!state.has_sky_view
      || memcmp(sky_key, state.sky_view_key, sizeof(sky_key)) != 0) {
    memcpy(state.sky_view_key, sky_key, sizeof(sky_key));
    state.has_sky_view = true;
    dispatch(pass, state.compute.sky_view, state.bind_groups.sky_view,
             groups_for(SKY_VIEW_WIDTH), groups_for(SKY_VIEW_HEIGHT), 1);
  }
  dispatch(pass, state.compute.sun_visibility, state.bind_groups.sun_visibility,
           1, 1, 1);

  /* One cube face per frame, all six at start-up and after a change. */
  const bool is_full = state.env_full_refreshes > 0u;
  dispatch(pass, state.compute.env_cube, state.bind_groups.env_cube,
           ENV_SIZE / 8u, ENV_SIZE / 8u, is_full ? ENV_FACE_COUNT : 1u);
  if (state.env_full_refreshes > 0u) {
    state.env_full_refreshes--;
  }
  wgpuComputePassEncoderSetPipeline(pass, state.compute.cube_mips);
  for (uint32_t m = 1; m < ENV_MIPS; ++m) {
    const uint32_t groups = groups_for(MAX(1u, ENV_SIZE >> m));
    wgpuComputePassEncoderSetBindGroup(
      pass, 0, state.bind_groups.cube_mips[m - 1u], 0, NULL);
    wgpuComputePassEncoderDispatchWorkgroups(pass, groups, groups,
                                             ENV_FACE_COUNT);
  }

  wgpuComputePassEncoderEnd(pass);
  wgpuComputePassEncoderRelease(pass);
}

/* Surface and sky into the multisampled HDR target, resolved to hdr. */
static void encode_scene(WGPUCommandEncoder encoder)
{
  const screen_targets_t* screen = &state.screen;

  WGPURenderPassColorAttachment color_attachment = {
    .view          = screen->color_ms_view,
    .depthSlice    = WGPU_DEPTH_SLICE_UNDEFINED,
    .resolveTarget = screen->hdr_view,
    .loadOp        = WGPULoadOp_Clear,
    .storeOp       = WGPUStoreOp_Discard,
    .clearValue    = {0.0, 0.0, 0.0, 1.0},
  };
  WGPURenderPassDepthStencilAttachment depth_attachment = {
    .view            = screen->depth_ms_view,
    .depthLoadOp     = WGPULoadOp_Clear,
    .depthStoreOp    = WGPUStoreOp_Discard,
    .depthClearValue = 0.0f,
  };
  WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(
    encoder, &(WGPURenderPassDescriptor){
               .label                  = STRVIEW("Scene - Render pass"),
               .colorAttachmentCount   = 1,
               .colorAttachments       = &color_attachment,
               .depthStencilAttachment = &depth_attachment,
             });

  if (state.lod.node_count > 0u) {
    wgpuRenderPassEncoderSetPipeline(pass, state.render.ocean);
    wgpuRenderPassEncoderSetBindGroup(
      pass, 0, state.bind_groups.ocean[state.foam_current], 0, NULL);
    wgpuRenderPassEncoderSetVertexBuffer(pass, 0, state.buffers.instances, 0,
                                         (uint64_t)state.lod.node_count * 4u
                                           * sizeof(float));
    wgpuRenderPassEncoderSetIndexBuffer(pass, state.buffers.grid_indices,
                                        WGPUIndexFormat_Uint16, 0,
                                        GRID_INDEX_COUNT * sizeof(uint16_t));
    wgpuRenderPassEncoderDrawIndexed(pass, GRID_INDEX_COUNT,
                                     state.lod.node_count, 0, 0, 0);
  }
  wgpuRenderPassEncoderSetPipeline(pass, state.render.sky);
  wgpuRenderPassEncoderSetBindGroup(pass, 0, state.bind_groups.sky, 0, NULL);
  wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);

  wgpuRenderPassEncoderEnd(pass);
  wgpuRenderPassEncoderRelease(pass);
}

static void draw_fullscreen(WGPUCommandEncoder encoder, WGPUStringView label,
                            WGPUTextureView target, WGPULoadOp load_op,
                            WGPURenderPipeline pipeline,
                            WGPUBindGroup bind_group,
                            const WGPUPassTimestampWrites* timestamp_writes)
{
  WGPURenderPassColorAttachment attachment = {
    .view       = target,
    .depthSlice = WGPU_DEPTH_SLICE_UNDEFINED,
    .loadOp     = load_op,
    .storeOp    = WGPUStoreOp_Store,
    .clearValue = {0.0, 0.0, 0.0, 1.0},
  };
  WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(
    encoder, &(WGPURenderPassDescriptor){
               .label                = label,
               .colorAttachmentCount = 1,
               .colorAttachments     = &attachment,
               .timestampWrites      = timestamp_writes,
             });
  wgpuRenderPassEncoderSetPipeline(pass, pipeline);
  wgpuRenderPassEncoderSetBindGroup(pass, 0, bind_group, 0, NULL);
  wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
  wgpuRenderPassEncoderEnd(pass);
  wgpuRenderPassEncoderRelease(pass);
}

static void encode_post_processing(wgpu_context_t* wgpu_context,
                                   WGPUCommandEncoder encoder,
                                   const WGPUPassTimestampWrites* timestamps)
{
  const screen_targets_t* screen = &state.screen;

  for (uint32_t m = 0; m < screen->bloom_levels; ++m) {
    draw_fullscreen(encoder, STRVIEW("Bloom down - Render pass"),
                    screen->bloom_views[m], WGPULoadOp_Clear,
                    state.render.bloom_down, screen->down_bind_groups[m], NULL);
  }
  for (uint32_t m = screen->bloom_levels - 1u; m > 0u; --m) {
    draw_fullscreen(encoder, STRVIEW("Bloom up - Render pass"),
                    screen->bloom_views[m - 1u], WGPULoadOp_Load,
                    state.render.bloom_up, screen->up_bind_groups[m], NULL);
  }
  draw_fullscreen(encoder, STRVIEW("Composite - Render pass"),
                  wgpu_context->swapchain_view, WGPULoadOp_Clear,
                  state.render.composite, screen->composite_bind_group,
                  timestamps);
}

static void record_frame(wgpu_context_t* wgpu_context)
{
  WGPUQueue queue = wgpu_context->queue;

  write_buffer(queue, state.buffers.frame_uniform, state.frame_data,
               sizeof(state.frame_data));
  write_buffer(queue, state.buffers.sim_uniform, state.sim_data,
               sizeof(state.sim_data));
  write_buffer(queue, state.buffers.foam_uniform, state.foam_data.f,
               sizeof(state.foam_data));
  write_buffer(queue, state.buffers.composite_uniform, state.composite_data,
               sizeof(state.composite_data));
  if (state.is_atmosphere_dirty) {
    const float atmosphere[4] = {state.settings.haze, 0.0f, 0.0f, 0.0f};
    write_buffer(queue, state.buffers.atmosphere_uniform, atmosphere,
                 sizeof(atmosphere));
  }
  if (state.lod.node_count > 0u) {
    wgpuQueueWriteBuffer(queue, state.buffers.instances, 0, state.lod.instances,
                         (uint64_t)state.lod.node_count * 4u * sizeof(float));
  }

  const bool is_read_back_frame = (state.frame_index % PROBE_PERIOD) == 0u;
  const bool is_probe_due       = !state.is_probe_pending && is_read_back_frame;
  const bool is_timing_due = state.timing.has_timestamp_query
                             && !state.timing.is_pending && is_read_back_frame;

  /* The frame time runs from the start of the first pass to the end of the
   * last one. Both indices are always given (WAjic has no "undefined"). */
  const WGPUPassTimestampWrites first_pass_timestamps = {
    .querySet                  = state.timing.query_set,
    .beginningOfPassWriteIndex = 0,
    .endOfPassWriteIndex       = 1,
  };
  const WGPUPassTimestampWrites last_pass_timestamps = {
    .querySet                  = state.timing.query_set,
    .beginningOfPassWriteIndex = 2,
    .endOfPassWriteIndex       = 3,
  };

  WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(
    wgpu_context->device, &(WGPUCommandEncoderDescriptor){
                            .label = STRVIEW("Frame - Command encoder"),
                          });
  encode_compute(encoder, is_timing_due ? &first_pass_timestamps : NULL);
  encode_scene(encoder);
  encode_post_processing(wgpu_context, encoder,
                         is_timing_due ? &last_pass_timestamps : NULL);

  if (is_probe_due) {
    wgpuCommandEncoderCopyBufferToBuffer(encoder, state.buffers.probe_out, 0,
                                         state.buffers.probe_read, 0,
                                         4u * sizeof(float));
  }
  if (is_timing_due) {
    wgpuCommandEncoderResolveQuerySet(encoder, state.timing.query_set, 0,
                                      TIMESTAMP_COUNT,
                                      state.timing.resolve_buffer, 0);
    wgpuCommandEncoderCopyBufferToBuffer(encoder, state.timing.resolve_buffer,
                                         0, state.timing.read_buffer, 0,
                                         TIMESTAMP_COUNT * sizeof(uint64_t));
  }

  WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, NULL);
  wgpuQueueSubmit(queue, 1, &commands);
  wgpuCommandBufferRelease(commands);
  wgpuCommandEncoderRelease(encoder);

  if (is_probe_due) {
    request_probe_map();
  }
  if (is_timing_due) {
    request_timing_map();
  }
}

/* -------------------------------------------------------------------------- *
 * Frame
 * -------------------------------------------------------------------------- */

static void update_stats(float dt)
{
  state.stats_time += dt;
  state.stats_frames++;
  if (state.stats_time >= STATS_INTERVAL) {
    state.fps          = (float)state.stats_frames / state.stats_time;
    state.stats_time   = 0.0f;
    state.stats_frames = 0;
  }
}

static int init(wgpu_context_t* wgpu_context)
{
  if (!wgpu_context) {
    return EXIT_FAILURE;
  }

  camera_init(&state.camera);
  state.camera.type = CameraType_FirstPerson;
  reset_camera();
  reset_settings();
  state.is_gui_visible = true;

  init_samplers(wgpu_context);
  init_buffers(wgpu_context);
  init_textures(wgpu_context);
  init_compute_pipelines(wgpu_context);
  init_render_pipelines(wgpu_context);
  init_simulation_bind_groups(wgpu_context);
  init_foam_bind_groups(wgpu_context);
  init_atmosphere_bind_groups(wgpu_context);
  init_render_bind_groups(wgpu_context);
  init_foam_detail(wgpu_context);
  init_timing(wgpu_context);
  init_screen_targets(wgpu_context);

  imgui_overlay_init(wgpu_context);

  for (uint32_t l = 0; l < LOD_COUNT; ++l) {
    state.lod.ranges[l] = LOD_BASE_RANGE * (double)(1u << l);
  }
  state.last_time      = wgpu_now_ns();
  state.is_initialized = true;
  return EXIT_SUCCESS;
}

static int frame(wgpu_context_t* wgpu_context)
{
  if (!state.is_initialized) {
    return EXIT_FAILURE;
  }
  /* Nothing to draw while the window is minimised. */
  if (wgpu_context->width <= 0 || wgpu_context->height <= 0) {
    return EXIT_SUCCESS;
  }

  const float dt = fminf(
    (float)((double)wgpu_laptime_ns(&state.last_time) * 1e-9), MAX_FRAME_DELTA);
  update_stats(dt);

  /* GUI first, so that a slider moved this frame takes effect this frame. */
  imgui_overlay_new_frame(wgpu_context, dt);
  render_gui();

  if (targets_out_of_date(wgpu_context)) {
    init_screen_targets(wgpu_context);
  }

  update_camera(dt);
  state.animation_time += (double)dt;
  state.simulation_time += dt;
  if (state.simulation_time > SPECTRUM_LOOP_SECONDS) {
    state.simulation_time -= SPECTRUM_LOOP_SECONDS;
  }
  state.frame_index++;

  update_frame_uniforms();
  update_simulation_uniforms(dt);
  update_foam_uniforms(dt);
  update_composite_uniforms(wgpu_context);
  select_nodes();

  record_frame(wgpu_context);

  /* Render the GUI on top of the composited scene. */
  imgui_overlay_render(wgpu_context);
  return EXIT_SUCCESS;
}

static void shutdown(wgpu_context_t* wgpu_context)
{
  UNUSED_VAR(wgpu_context);

  imgui_overlay_shutdown();

  destroy_screen_targets();
  for (uint32_t i = 0; i < state.tracked_bind_group_count; ++i) {
    wgpuBindGroupRelease(state.tracked_bind_groups[i]);
  }
  for (uint32_t i = 0; i < state.tracked_view_count; ++i) {
    wgpuTextureViewRelease(state.tracked_views[i]);
  }

  WGPU_RELEASE_RESOURCE(Sampler, state.samplers.repeat)
  WGPU_RELEASE_RESOURCE(Sampler, state.samplers.clamp)
  WGPU_RELEASE_RESOURCE(Sampler, state.samplers.aniso)
  WGPU_RELEASE_RESOURCE(Sampler, state.samplers.linear)

  WGPU_RELEASE_RESOURCE(Buffer, state.buffers.sim_uniform)
  WGPU_RELEASE_RESOURCE(Buffer, state.buffers.foam_uniform)
  WGPU_RELEASE_RESOURCE(Buffer, state.buffers.atmosphere_uniform)
  WGPU_RELEASE_RESOURCE(Buffer, state.buffers.frame_uniform)
  WGPU_RELEASE_RESOURCE(Buffer, state.buffers.composite_uniform)
  for (uint32_t i = 0; i < ARRAY_SIZE(state.buffers.bloom_uniforms); ++i) {
    WGPU_RELEASE_RESOURCE(Buffer, state.buffers.bloom_uniforms[i])
  }
  WGPU_RELEASE_RESOURCE(Buffer, state.buffers.initial_spectrum)
  WGPU_RELEASE_RESOURCE(Buffer, state.buffers.spectrum_a)
  WGPU_RELEASE_RESOURCE(Buffer, state.buffers.spectrum_b)
  WGPU_RELEASE_RESOURCE(Buffer, state.buffers.sun_visibility)
  WGPU_RELEASE_RESOURCE(Buffer, state.buffers.probe_out)
  WGPU_RELEASE_RESOURCE(Buffer, state.buffers.probe_read)
  WGPU_RELEASE_RESOURCE(Buffer, state.buffers.grid_indices)
  WGPU_RELEASE_RESOURCE(Buffer, state.buffers.instances)

  WGPU_RELEASE_RESOURCE(Texture, state.textures.displacement)
  WGPU_RELEASE_RESOURCE(Texture, state.textures.derivatives)
  WGPU_RELEASE_RESOURCE(Texture, state.textures.moments)
  WGPU_RELEASE_RESOURCE(Texture, state.textures.foam_detail)
  WGPU_RELEASE_RESOURCE(Texture, state.textures.foam_world[0])
  WGPU_RELEASE_RESOURCE(Texture, state.textures.foam_world[1])
  WGPU_RELEASE_RESOURCE(Texture, state.textures.transmittance)
  WGPU_RELEASE_RESOURCE(Texture, state.textures.multiscatter)
  WGPU_RELEASE_RESOURCE(Texture, state.textures.sky_view)
  WGPU_RELEASE_RESOURCE(Texture, state.textures.env)

  WGPU_RELEASE_RESOURCE(ComputePipeline, state.compute.sim_init)
  WGPU_RELEASE_RESOURCE(ComputePipeline, state.compute.sim_evolve)
  WGPU_RELEASE_RESOURCE(ComputePipeline, state.compute.fft_rows)
  WGPU_RELEASE_RESOURCE(ComputePipeline, state.compute.fft_cols)
  WGPU_RELEASE_RESOURCE(ComputePipeline, state.compute.sim_mips)
  WGPU_RELEASE_RESOURCE(ComputePipeline, state.compute.foam_detail)
  WGPU_RELEASE_RESOURCE(ComputePipeline, state.compute.rgba8_mips)
  WGPU_RELEASE_RESOURCE(ComputePipeline, state.compute.foam_update)
  WGPU_RELEASE_RESOURCE(ComputePipeline, state.compute.array16_mips)
  WGPU_RELEASE_RESOURCE(ComputePipeline, state.compute.transmittance)
  WGPU_RELEASE_RESOURCE(ComputePipeline, state.compute.multiscatter)
  WGPU_RELEASE_RESOURCE(ComputePipeline, state.compute.sky_view)
  WGPU_RELEASE_RESOURCE(ComputePipeline, state.compute.env_cube)
  WGPU_RELEASE_RESOURCE(ComputePipeline, state.compute.cube_mips)
  WGPU_RELEASE_RESOURCE(ComputePipeline, state.compute.sun_visibility)
  WGPU_RELEASE_RESOURCE(ComputePipeline, state.compute.height_probe)

  WGPU_RELEASE_RESOURCE(RenderPipeline, state.render.ocean)
  WGPU_RELEASE_RESOURCE(RenderPipeline, state.render.sky)
  WGPU_RELEASE_RESOURCE(RenderPipeline, state.render.bloom_down)
  WGPU_RELEASE_RESOURCE(RenderPipeline, state.render.bloom_up)
  WGPU_RELEASE_RESOURCE(RenderPipeline, state.render.composite)
}

int main(void)
{
  /* GPU frame time in the GUI, when the device offers it. */
  static const WGPUFeatureName required_features[1]
    = {WGPUFeatureName_TimestampQuery};

  wgpu_start(&(wgpu_desc_t){
    .title                  = "Ocean Scene",
    .no_depth_buffer        = true,
    .init_cb                = init,
    .frame_cb               = frame,
    .shutdown_cb            = shutdown,
    .input_event_cb         = input_event_cb,
    .required_features      = required_features,
    .required_feature_count = 1,
  });

  return EXIT_SUCCESS;
}

/* -------------------------------------------------------------------------- *
 * WGSL Shaders
 *
 * Comments are left in the shader text: the C preprocessor strips them before
 * CODE() turns the tokens into a string.
 * -------------------------------------------------------------------------- */

// clang-format off
static const char* frame_wgsl[2] = {
  CODE(
  struct Frame {
    viewProj: mat4x4f,   // camera-relative view-projection (reverse-Z, infinite)
    camPos:   vec4f,     // xyz metres, w = time (s)
    camRight: vec4f,     // xyz * tan(fovX/2)
    camUp:    vec4f,     // xyz * tan(fovY/2)
    camFwd:   vec4f,     // xyz
    sunDir:   vec4f,     // xyz towards sun, w = solar illuminance scale
    screen:   vec4f,     // w, h, 1/w, 1/h
    cascL:    array<vec4f, 2>,  // cascade patch sizes (m), index [c>>2][c&3]
    cascInvL: array<vec4f, 2>,
    windP:    array<vec4f, 2>,  // [0].xy = wind direction (unit), [0].z = wind speed
    lodP:     vec4f,     // CDLOD base range, grid quads per node, -, -
    post:     vec4f,     // exposure, bloom strength, frame index, -
    atmo:     vec4f,     // haze (mie multiplier), camera altitude km, -, -
    waterCol: vec4f,     // body scatter colour rgb, unresolved slope variance
    sssCol:   vec4f,     // sss colour rgb, sss strength
    foamP:    vec4f,     // J threshold, J gain, foam intensity, lace sharpness
    fogExt:   vec4f,     // rgb extinction per metre near sea level
    cloudP:   vec4f,     // altitude km, coverage, optical density, wind time
  };
  ),
  NULL,
};

static const char* atmo_core_wgsl[2] = {
  CODE(
  const PI: f32 = 3.14159265358979;
  const RG: f32 = 6360.0;
  const RT: f32 = 6460.0;
  const RAY_S: vec3f = vec3f(5.802e-3, 13.558e-3, 33.1e-3);
  const MIE_S: f32 = 3.996e-3;
  const MIE_E: f32 = 4.40e-3;
  const OZO_A: vec3f = vec3f(0.650e-3, 1.881e-3, 0.085e-3);
  const SUN_ANG_R: f32 = 0.004675;
  const TRANS_W: f32 = 256.0;
  const TRANS_H: f32 = 64.0;
  const MS_SIZE: f32 = 32.0;

  struct Medium { ext: vec3f, rayS: vec3f, mieS: f32 };

  fn medium(h: f32, haze: f32) -> Medium {
    let hh = max(h, 0.0);
    let dR = exp(-hh / 8.0);
    // aerosols: regular 1.2 km layer plus a dense marine boundary layer
    let dM = exp(-hh / 1.2);
    let dO = max(0.0, 1.0 - abs(hh - 25.0) / 15.0);
    var m: Medium;
    m.rayS = RAY_S * dR;
    m.mieS = MIE_S * dM * haze;
    m.ext = m.rayS + vec3f(MIE_E * dM * haze) + OZO_A * dO;
    return m;
  }

  fn raySphere(ro: vec3f, rd: vec3f, R: f32) -> vec2f {
    let l = length(ro);
    let b = dot(ro, rd);
    let c = (l - R) * (l + R);
    let d = b * b - c;
    if (d < 0.0) { return vec2f(-1.0, -1.0); }
    let s = sqrt(d);
    return vec2f(-b - s, -b + s);
  }

  fn rhoOf(r: f32) -> f32 { return sqrt(max(0.0, (r - RG) * (r + RG))); }

  fn transRMuToUV(r: f32, mu: f32) -> vec2f {
    let H = sqrt(RT * RT - RG * RG);
    let rho = rhoOf(r);
    let disc = r * r * (mu * mu - 1.0) + RT * RT;
    let d = max(0.0, -r * mu + sqrt(max(disc, 0.0)));
    let dMin = RT - r;
    let dMax = rho + H;
    let x = (d - dMin) / (dMax - dMin);
    let y = rho / H;
    return vec2f(x, y);
  }

  fn transUVToRMu(uv: vec2f) -> vec2f {
    let H = sqrt(RT * RT - RG * RG);
    let rho = H * uv.y;
    let r = sqrt(rho * rho + RG * RG);
    let dMin = RT - r;
    let dMax = rho + H;
    let d = dMin + uv.x * (dMax - dMin);
    var mu = 1.0;
    if (d > 0.0) { mu = (H * H - rho * rho - d * d) / (2.0 * r * d); }
    return vec2f(r, clamp(mu, -1.0, 1.0));
  }

  fn fromUnitToSubUvs(u: f32, res: f32) -> f32 { return (u + 0.5 / res) * (res / (res + 1.0)); }
  fn fromSubUvsToUnit(u: f32, res: f32) -> f32 { return (u - 0.5 / res) * (res / (res - 1.0)); }

  fn phaseRayleigh(c: f32) -> f32 { return 3.0 / (16.0 * PI) * (1.0 + c * c); }
  fn phaseMie(c: f32, g: f32) -> f32 {
    let g2 = g * g;
    return 3.0 / (8.0 * PI) * ((1.0 - g2) * (1.0 + c * c)) / ((2.0 + g2) * pow(max(1.0 + g2 - 2.0 * g * c, 1e-4), 1.5));
  }
  fn phaseHG(c: f32, g: f32) -> f32 {
    let g2 = g * g;
    return (1.0 - g2) / (4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * c, 1e-4), 1.5));
  }

  // true when the sun is below the geometric horizon of a point at radius r
  fn sunBelowHorizon(r: f32, mu: f32) -> bool {
    return mu < -rhoOf(r) / r;
  }
  ),
  NULL,
};

static const char* noise_wgsl[2] = {
  CODE(
  fn pcgHash(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
  }
  fn hashGrad(i: vec2i) -> vec2f {
    let h = pcgHash(u32(i.x) * 1664525u + pcgHash(u32(i.y) + 1013904223u));
    let a = f32(h) * (6.28318530718 / 4294967296.0);
    return vec2f(cos(a), sin(a));
  }
  fn gnoise(p: vec2f) -> f32 {
    let i = vec2i(floor(p));
    let f = p - floor(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let a = dot(hashGrad(i), f);
    let b = dot(hashGrad(i + vec2i(1, 0)), f - vec2f(1.0, 0.0));
    let c = dot(hashGrad(i + vec2i(0, 1)), f - vec2f(0.0, 1.0));
    let d = dot(hashGrad(i + vec2i(1, 1)), f - vec2f(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
  }
  ),
  NULL,
};

static const char* periodic_wgsl[2] = {
  CODE(
  fn pnoise(p: vec2f, period: i32) -> f32 {
    let i = vec2i(floor(p));
    let f = p - floor(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let i00 = (i % period + period) % period;
    let i10 = ((i + vec2i(1, 0)) % period + period) % period;
    let i01 = ((i + vec2i(0, 1)) % period + period) % period;
    let i11 = ((i + vec2i(1, 1)) % period + period) % period;
    let a = dot(hashGrad(i00), f);
    let b = dot(hashGrad(i10), f - vec2f(1.0, 0.0));
    let c = dot(hashGrad(i01), f - vec2f(0.0, 1.0));
    let d = dot(hashGrad(i11), f - vec2f(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
  }
  fn pfbm(p: vec2f, period: i32, oct: i32) -> f32 {
    var s = 0.0; var a = 0.5; var q = p; var per = period;
    for (var o = 0; o < oct; o++) {
      s += a * pnoise(q, per);
      q *= 2.0; per *= 2; a *= 0.5;
    }
    return s;
  }
  ),
  NULL,
};

static const char* sim_struct_wgsl[2] = {
  CODE(
  const N: u32 = 256u;
  const LOGN: u32 = 8u;
  const PI: f32 = 3.14159265358979;
  const GRAV: f32 = 9.81;
  const SURF: f32 = 7.4e-5;   // surface tension / density

  struct Sim {
    L:          array<vec4f, 2>,  // patch size per cascade ([c>>2][c&3])
    kMin:       array<vec4f, 2>,
    kMax:       array<vec4f, 2>,
    foamDecay:  array<vec4f, 2>,  // 1/s per cascade
    foamThresh: array<vec4f, 2>,  // Jacobian threshold per cascade
    wind:       vec4f,  // U10 m/s, direction rad, fetch m, gamma
    swell:      vec4f,  // Hs m, direction rad, peak omega, spreading exponent
    misc:       vec4f,  // choppiness, short wave cut (m), loop period s, seed
    timeP:      vec4f,  // time (looped), dt, foam gain, spectrum gain
  };
  @group(0) @binding(0) var<uniform> S: Sim;

  fn waveVec(x: u32, y: u32, L: f32) -> vec2f {
    let nx = select(i32(x), i32(x) - i32(N), x >= N / 2u);
    let ny = select(i32(y), i32(y) - i32(N), y >= N / 2u);
    return vec2f(f32(nx), f32(ny)) * (2.0 * PI / L);
  }
  fn omegaOf(k: f32) -> f32 { return sqrt(GRAV * k + SURF * k * k * k); }
  fn dOmegaOf(k: f32) -> f32 { return (GRAV + 3.0 * SURF * k * k) / (2.0 * omegaOf(k)); }
  fn cmul(a: vec2f, b: vec2f) -> vec2f { return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
  fn mulI(a: vec2f) -> vec2f { return vec2f(-a.y, a.x); }
  ),
  NULL,
};

static const char* sim_init_wgsl[2] = {
  CODE(
  @group(0) @binding(1) var<storage, read_write> h0: array<vec4f>;

  fn rand01(s: u32) -> f32 { return (f32(pcgHash(s) >> 8u) + 0.5) / 16777216.0; }
  fn gauss2(seed: u32) -> vec2f {
    let u1 = rand01(seed * 2u + 17u);
    let u2 = rand01(seed * 2u + 18u + pcgHash(seed));
    let r = sqrt(-2.0 * log(u1));
    let a = 2.0 * PI * u2;
    return r * vec2f(cos(a), sin(a));
  }
  fn wrapAngle(a: f32) -> f32 {
    var x = a;
    x = x - 2.0 * PI * floor((x + PI) / (2.0 * PI));
    return x;
  }
  fn jonswap(w: f32, wp: f32, alpha: f32, gamma: f32) -> f32 {
    let sigma = select(0.09, 0.07, w <= wp);
    let d = (w - wp) / (sigma * wp);
    let r = exp(-0.5 * d * d);
    let q = wp / w;
    let q2 = q * q;
    return alpha * GRAV * GRAV / (w * w * w * w * w) * exp(-1.25 * q2 * q2) * pow(gamma, r);
  }
  // Donelan-Banner directional spreading (normalised over [-pi, pi])
  fn donelanBanner(theta: f32, w: f32, wp: f32) -> f32 {
    let ratio = w / wp;
    var beta: f32;
    if (ratio < 0.95) {
      beta = 2.61 * pow(ratio, 1.3);
    } else if (ratio < 1.6) {
      beta = 2.28 * pow(ratio, -1.3);
    } else {
      let eps = -0.4 + 0.8393 * exp(-0.567 * log(ratio * ratio));
      beta = pow(10.0, eps);
    }
    let sh = 1.0 / cosh(clamp(beta * theta, -20.0, 20.0));
    return beta / (2.0 * tanh(beta * PI)) * sh * sh;
  }
  // cos^2s(theta/2) spreading, normalised
  fn cosSpread(theta: f32, s: f32) -> f32 {
    let q = sqrt(s + 0.25) / (2.0 * sqrt(PI));
    return q * pow(abs(cos(theta * 0.5)), 2.0 * s);
  }

  fn spectrum(k: vec2f) -> f32 {
    let kl = length(k);
    let w = omegaOf(kl);
    let theta = atan2(k.y, k.x);
    // fetch-limited wind sea (JONSWAP)
    let U = S.wind.x;
    let F = S.wind.z;
    var Sw = 0.0;
    if (U > 0.1) {
      let alpha = 0.076 * pow(U * U / (F * GRAV), 0.22);
      let wp = 22.0 * pow(GRAV * GRAV / (U * F), 1.0 / 3.0);
      Sw = jonswap(w, wp, alpha, S.wind.w) * donelanBanner(wrapAngle(theta - S.wind.y), w, wp);
    }
    // swell: narrow, long-crested JONSWAP
    if (S.swell.x > 0.001) {
      let ws = S.swell.z;
      let gs = 6.0;
      let hs4 = S.swell.x * 0.25;
      let alphaS = hs4 * hs4 * 5.0 * ws * ws * ws * ws / (GRAV * GRAV) * (1.0 - 0.287 * log(gs));
      Sw += jonswap(w, ws, alphaS, gs) * cosSpread(wrapAngle(theta - S.swell.y), S.swell.w);
    }
    // damp the very shortest waves
    let sc = S.misc.y;
    Sw *= exp(-kl * kl * sc * sc);
    return Sw * dOmegaOf(kl) / kl * S.timeP.w;
  }

  fn amplitude(k: vec2f, c: u32) -> f32 {
    let kl = length(k);
    if (kl < 1e-5 || kl < S.kMin[c >> 2u][c & 3u] || kl >= S.kMax[c >> 2u][c & 3u]) { return 0.0; }
    let dk = 2.0 * PI / S.L[c >> 2u][c & 3u];
    // the finest cascades are toned down (they otherwise read as crumpled foil)
    let g = select(1.0, select(0.85, 0.6, c == 5u), c >= 4u);
    return sqrt(max(spectrum(k), 0.0)) * dk * 0.5 * g;
  }

  @compute @workgroup_size(16, 16, 1)
  fn main(@builtin(global_invocation_id) id: vec3u) {
    let c = id.z;
    let L = S.L[c >> 2u][c & 3u];
    let k = waveVec(id.x, id.y, L);
    let mx = (N - id.x) % N;
    let my = (N - id.y) % N;
    let seed = u32(S.misc.w) * 7919u + c * 1000003u;
    let a = gauss2(seed + (id.y * N + id.x)) * amplitude(k, c);
    let b = gauss2(seed + (my * N + mx)) * amplitude(-k, c);
    h0[(c * N + id.y) * N + id.x] = vec4f(a, b.x, -b.y);
  }
  ),
  NULL,
};

static const char* sim_evolve_wgsl[2] = {
  CODE(
  @group(0) @binding(1) var<storage, read> h0: array<vec4f>;
  @group(0) @binding(2) var<storage, read_write> specA: array<vec4f>;
  @group(0) @binding(3) var<storage, read_write> specB: array<vec4f>;

  @compute @workgroup_size(16, 16, 1)
  fn main(@builtin(global_invocation_id) id: vec3u) {
    let c = id.z;
    let idx = (c * N + id.y) * N + id.x;
    let k = waveVec(id.x, id.y, S.L[c >> 2u][c & 3u]);
    let kl = length(k);
    if (kl < 1e-5) {
      specA[idx] = vec4f(0.0);
      specB[idx] = vec4f(0.0);
      return;
    }
    let w0 = 2.0 * PI / S.misc.z;
    let w = floor(omegaOf(kl) / w0) * w0;
    let ph = w * S.timeP.x;
    let e = vec2f(cos(ph), sin(ph));
    let H0 = h0[idx];
    // h0(k) travels along +k: h(k,t) = h0(k) e^{-iwt} + conj(h0(-k)) e^{iwt}
    let h = cmul(H0.xy, vec2f(e.x, -e.y)) + cmul(H0.zw, e);
    let ih = mulI(h);
    let lam = S.misc.x;
    let ik = 1.0 / kl;
    let Dx = ih * (lam * k.x * ik);
    let Dz = ih * (lam * k.y * ik);
    let jxz = h * (-lam * k.x * k.y * ik);
    let sx = ih * k.x;
    let sz = ih * k.y;
    let jxx = h * (-lam * k.x * k.x * ik);
    let jzz = h * (-lam * k.y * k.y * ik);
    specA[idx] = vec4f(Dx + mulI(Dz), h + mulI(jxz));
    specB[idx] = vec4f(sx + mulI(sz), jxx + mulI(jzz));
  }
  ),
  NULL,
};

static const char* fft_core_wgsl[2] = {
  CODE(
  const N: u32 = 256u;
  const LOGN: u32 = 8u;
  const PI: f32 = 3.14159265358979;
  var<workgroup> wa: array<vec4f, 256>;
  var<workgroup> wb: array<vec4f, 256>;
  fn cmul(a: vec2f, b: vec2f) -> vec2f { return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
  fn bitrev(i: u32) -> u32 { return reverseBits(i) >> (32u - LOGN); }
  // In-place radix-2 inverse FFT over shared memory (input already bit-reversed).
  fn butterflies(t: u32) {
    for (var s = 0u; s < LOGN; s++) {
      let half = 1u << s;
      let pos = t & (half - 1u);
      let i0 = ((t >> s) << (s + 1u)) + pos;
      let i1 = i0 + half;
      let ang = PI * f32(pos) / f32(half);
      let w = vec2f(cos(ang), sin(ang));
      let a0 = wa[i0]; let a1 = wa[i1];
      let b0 = wb[i0]; let b1 = wb[i1];
      let ta = vec4f(cmul(a1.xy, w), cmul(a1.zw, w));
      let tb = vec4f(cmul(b1.xy, w), cmul(b1.zw, w));
      wa[i0] = a0 + ta; wa[i1] = a0 - ta;
      wb[i0] = b0 + tb; wb[i1] = b0 - tb;
      workgroupBarrier();
    }
  }
  ),
  NULL,
};

static const char* fft_rows_wgsl[2] = {
  CODE(
  @group(0) @binding(0) var<storage, read_write> specA: array<vec4f>;
  @group(0) @binding(1) var<storage, read_write> specB: array<vec4f>;

  @compute @workgroup_size(128)
  fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
    let base = (wg.z * N + wg.x) * N;
    let e0 = t;
    let e1 = t + N / 2u;
    wa[bitrev(e0)] = specA[base + e0];
    wa[bitrev(e1)] = specA[base + e1];
    wb[bitrev(e0)] = specB[base + e0];
    wb[bitrev(e1)] = specB[base + e1];
    workgroupBarrier();
    butterflies(t);
    specA[base + e0] = wa[e0];
    specA[base + e1] = wa[e1];
    specB[base + e0] = wb[e0];
    specB[base + e1] = wb[e1];
  }
  ),
  NULL,
};

static const char* fft_cols_wgsl[2] = {
  CODE(
  @group(0) @binding(0) var<storage, read> inA: array<vec4f>;
  @group(0) @binding(1) var<storage, read> inB: array<vec4f>;
  @group(0) @binding(2) var dispOut: texture_storage_2d_array<rgba16float, write>;
  @group(0) @binding(3) var derivOut: texture_storage_2d_array<rgba16float, write>;
  @group(0) @binding(4) var momOut: texture_storage_2d_array<rgba16float, write>;

  fn emit(x: u32, y: u32, c: u32, a: vec4f, b: vec4f) {
    // a = (Dx, Dz, Dy, jxz), b = (sx, sz, jxx, jzz)
    let p = vec2u(x, y);
    textureStore(dispOut, p, c, vec4f(a.x, a.z, a.y, a.w));
    textureStore(derivOut, p, c, b);
    textureStore(momOut, p, c, vec4f(b.x * b.x, b.y * b.y, b.x * b.y, 0.0));
  }

  @compute @workgroup_size(128)
  fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
    let x = wg.x;
    let c = wg.z;
    let e0 = t;
    let e1 = t + N / 2u;
    let i0 = (c * N + e0) * N + x;
    let i1 = (c * N + e1) * N + x;
    wa[bitrev(e0)] = inA[i0];
    wa[bitrev(e1)] = inA[i1];
    wb[bitrev(e0)] = inB[i0];
    wb[bitrev(e1)] = inB[i1];
    workgroupBarrier();
    butterflies(t);
    emit(x, e0, c, wa[e0], wb[e0]);
    emit(x, e1, c, wa[e1], wb[e1]);
  }
  ),
  NULL,
};

static const char* sim_mips_wgsl[2] = {
  CODE(
  @group(0) @binding(0) var srcA: texture_2d_array<f32>;
  @group(0) @binding(1) var srcB: texture_2d_array<f32>;
  @group(0) @binding(2) var srcC: texture_2d_array<f32>;
  @group(0) @binding(3) var dstA: texture_storage_2d_array<rgba16float, write>;
  @group(0) @binding(4) var dstB: texture_storage_2d_array<rgba16float, write>;
  @group(0) @binding(5) var dstC: texture_storage_2d_array<rgba16float, write>;

  fn box(t: texture_2d_array<f32>, p: vec2i, l: u32) -> vec4f {
    return 0.25 * (textureLoad(t, p, l, 0) + textureLoad(t, p + vec2i(1, 0), l, 0) +
                   textureLoad(t, p + vec2i(0, 1), l, 0) + textureLoad(t, p + vec2i(1, 1), l, 0));
  }

  @compute @workgroup_size(8, 8, 1)
  fn main(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(dstA);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let p = vec2i(id.xy) * 2;
    textureStore(dstA, id.xy, id.z, box(srcA, p, id.z));
    textureStore(dstB, id.xy, id.z, box(srcB, p, id.z));
    textureStore(dstC, id.xy, id.z, box(srcC, p, id.z));
  }
  ),
  NULL,
};

static const char* foam_tex_wgsl[2] = {
  CODE(
  @group(0) @binding(0) var dst: texture_storage_2d<rgba8unorm, write>;
  const SIZE: f32 = 512.0;

  fn h2(i: vec2i, salt: u32) -> vec2f {
    let h = pcgHash((u32(i.x) * 73856093u) ^ pcgHash(u32(i.y) * 19349663u + salt));
    let h2v = pcgHash(h + 0x9e3779b9u);
    return vec2f(f32(h >> 8u), f32(h2v >> 8u)) / 16777216.0;
  }
  // "swiss cheese" foam: 1 in foam material, 0 inside bubbles; per-bubble radius
  fn bubbles(uv: vec2f, period: i32, salt: u32, rmin: f32, rmax: f32) -> f32 {
    let w = vec2f(pfbm(uv * f32(period) * 0.5, period / 2, 3), pfbm(uv * f32(period) * 0.5 + 17.0, period / 2, 3));
    let p = uv * f32(period) + w * 0.9;
    let ip = vec2i(floor(p));
    let fp = p - floor(p);
    var v = 9.0;
    for (var j = -1; j <= 1; j++) {
      for (var i = -1; i <= 1; i++) {
        let o = vec2i(i, j);
        let cell = ((ip + o) % period + period) % period;
        let hh = h2(cell, salt);
        let r = vec2f(o) + hh * 0.9 + 0.05 - fp;
        let rad = mix(rmin, rmax, h2(cell, salt + 7u).x);
        v = min(v, length(r) / rad);
      }
    }
    return smoothstep(0.8, 1.25, v);
  }

  @compute @workgroup_size(8, 8, 1)
  fn main(@builtin(global_invocation_id) id: vec3u) {
    let uv = (vec2f(id.xy) + 0.5) / SIZE;
    // irregular holes from warped fbm (big sheets with ragged openings) ...
    let w1 = vec2f(pfbm(uv * 5.0, 5, 3), pfbm(uv * 5.0 + vec2f(3.7, 9.1), 5, 3));
    let m1 = smoothstep(-0.14, 0.06, pfbm(uv * 10.0 + w1 * 1.4, 10, 5));
    let w2 = vec2f(pfbm(uv * 12.0 + 1.3, 12, 2), pfbm(uv * 12.0 + 7.9, 12, 2));
    let m2 = smoothstep(-0.16, 0.04, pfbm(uv * 27.0 + w2 * 0.9, 27, 4));
    // ... plus small round bubbles
    let b3 = bubbles(uv, 29, 37u, 0.06, 0.45);
    let b4 = bubbles(uv, 61, 53u, 0.05, 0.42);
    let dens = pfbm(uv * 4.0, 4, 5) * 0.5 + 0.5;
    let fineD = pfbm(uv * 16.0, 16, 3) * 0.5 + 0.5;
    let big = m1 * (0.55 + 0.45 * m2) * (0.75 + 0.25 * b3);
    let fine = 0.45 + 0.55 * b3 * (0.7 + 0.3 * b4);
    let streak = pfbm(uv * vec2f(4.0, 16.0), 4, 5) * 0.5 + 0.5;
    textureStore(dst, id.xy, vec4f(clamp(big * 0.6 + dens * 0.4, 0.0, 1.0), clamp(fine * 0.8 + fineD * 0.2, 0.0, 1.0), dens, streak));
  }
  ),
  NULL,
};

static const char* rgba8_mips_wgsl[2] = {
  CODE(
  @group(0) @binding(0) var src: texture_2d<f32>;
  @group(0) @binding(1) var dst: texture_storage_2d<rgba8unorm, write>;
  @compute @workgroup_size(8, 8, 1)
  fn main(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(dst);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let p = vec2i(id.xy) * 2;
    let v = 0.25 * (textureLoad(src, p, 0) + textureLoad(src, p + vec2i(1, 0), 0) +
                    textureLoad(src, p + vec2i(0, 1), 0) + textureLoad(src, p + vec2i(1, 1), 0));
    textureStore(dst, id.xy, v);
  }
  ),
  NULL,
};

static const char* foam_update_wgsl[2] = {
  CODE(
  const RES: i32 = 1024;
  struct FoamU {
    snap: array<vec4i, 2>,     // per level: current camera texel (x, z), previous (x, z)
    p0: vec4f,                 // texel size level 0, level 1, dt, decay rate
    p1: vec4f,                 // J threshold, gain, growth, -
    cascL: array<vec4f, 2>,
    cascInvL: array<vec4f, 2>,
    drift: vec4f,              // foam drift velocity (m/s) xz
  };
  @group(0) @binding(0) var<uniform> U: FoamU;
  @group(0) @binding(1) var prevTex: texture_2d_array<f32>;
  @group(0) @binding(2) var dst: texture_storage_2d_array<rgba16float, write>;
  @group(0) @binding(3) var dispTex: texture_2d_array<f32>;
  @group(0) @binding(4) var derivTex: texture_2d_array<f32>;
  @group(0) @binding(5) var samp: sampler;
  @group(0) @binding(6) var sampPrev: sampler;

  fn wrapIdx(i: i32, lo: i32) -> i32 { return lo + (((i - lo) % RES) + RES) % RES; }

  @compute @workgroup_size(8, 8, 1)
  fn main(@builtin(global_invocation_id) id: vec3u) {
    let lvl = id.z;
    let sn = U.snap[lvl];
    let ts = select(U.p0.x, U.p0.y, lvl == 1u);
    let lo = sn.xy - vec2i(RES / 2);
    let g = vec2i(wrapIdx(i32(id.x), lo.x), wrapIdx(i32(id.y), lo.y));
    let plo = sn.zw - vec2i(RES / 2);
    let inPrev = all(g >= plo) && all(g < plo + vec2i(RES));
    let p = (vec2f(g) + 0.5) * ts;
    var jxx = 0.0; var jzz = 0.0; var jxz = 0.0;
    for (var c = 0u; c < 6u; c++) {
      let texel = U.cascL[c >> 2u][c & 3u] / 256.0;
      let lod = log2(max(ts / texel, 1.0));
      if (lod < 7.5) {
        let uv = p * U.cascInvL[c >> 2u][c & 3u];
        let d = textureSampleLevel(derivTex, samp, uv, c, lod);
        let a = textureSampleLevel(dispTex, samp, uv, c, lod);
        jxx += d.z; jzz += d.w; jxz += a.w;
      }
    }
    let J = (1.0 + jxx) * (1.0 + jzz) - jxz * jxz;
    var prev = vec4f(0.0);
    if (inPrev) {
      // semi-Lagrangian advection: foam slowly drifts downwind (and spreads a little)
      let back = (vec2f(id.xy) + 0.5 - U.drift.xy * U.p0.z / ts) / f32(RES);
      prev = textureSampleLevel(prevTex, sampPrev, back, lvl, 0.0);
    }
    let dt = U.p0.z;
    let inject = clamp((U.p1.x - J) * U.p1.y, 0.0, 1.0);
    var f = prev.r * exp(-dt * U.p0.w);
    f = max(f, inject);
    f = min(f + inject * dt * U.p1.z, 1.6);
    // g: freshness (recently injected) used for brighter, denser crest foam
    let fresh = max(prev.g * exp(-dt * 1.6), inject);
    textureStore(dst, id.xy, lvl, vec4f(f, fresh, J, 1.0));
  }
  ),
  NULL,
};

static const char* array16_mips_wgsl[2] = {
  CODE(
  @group(0) @binding(0) var src: texture_2d_array<f32>;
  @group(0) @binding(1) var dst: texture_storage_2d_array<rgba16float, write>;
  @compute @workgroup_size(8, 8, 1)
  fn main(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(dst);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let p = vec2i(id.xy) * 2;
    let v = 0.25 * (textureLoad(src, p, id.z, 0) + textureLoad(src, p + vec2i(1, 0), id.z, 0) +
                    textureLoad(src, p + vec2i(0, 1), id.z, 0) + textureLoad(src, p + vec2i(1, 1), id.z, 0));
    textureStore(dst, id.xy, id.z, v);
  }
  ),
  NULL,
};

static const char* atmo_uniform_wgsl[2] = {
  CODE(
  struct AtmoP { haze: vec4f };   // x = mie multiplier
  @group(0) @binding(0) var<uniform> A: AtmoP;
  ),
  NULL,
};

static const char* trans_lut_wgsl[2] = {
  CODE(
  @group(0) @binding(1) var dst: texture_storage_2d<rgba16float, write>;
  @compute @workgroup_size(8, 8, 1)
  fn main(@builtin(global_invocation_id) id: vec3u) {
    if (f32(id.x) >= TRANS_W || f32(id.y) >= TRANS_H) { return; }
    let uv = (vec2f(id.xy) + 0.5) / vec2f(TRANS_W, TRANS_H);
    let rm = transUVToRMu(uv);
    let ro = vec3f(0.0, rm.x, 0.0);
    let rd = vec3f(sqrt(max(0.0, 1.0 - rm.y * rm.y)), rm.y, 0.0);
    let tMax = raySphere(ro, rd, RT).y;
    var od = vec3f(0.0);
    let STEPS = 64u;
    let dt = tMax / f32(STEPS);
    for (var i = 0u; i < STEPS; i++) {
      let p = ro + rd * ((f32(i) + 0.5) * dt);
      od += medium(length(p) - RG, A.haze.x).ext * dt;
    }
    textureStore(dst, id.xy, vec4f(exp(-od), 1.0));
  }
  ),
  NULL,
};

static const char* ms_lut_wgsl[2] = {
  CODE(
  @group(0) @binding(1) var transLUT: texture_2d<f32>;
  @group(0) @binding(2) var sampC: sampler;
  @group(0) @binding(3) var dst: texture_storage_2d<rgba16float, write>;

  fn sampleTrans(r: f32, mu: f32) -> vec3f {
    return textureSampleLevel(transLUT, sampC, transRMuToUV(r, mu), 0.0).rgb;
  }

  @compute @workgroup_size(8, 8, 1)
  fn main(@builtin(global_invocation_id) id: vec3u) {
    if (f32(id.x) >= MS_SIZE || f32(id.y) >= MS_SIZE) { return; }
    var uv = (vec2f(id.xy) + 0.5) / MS_SIZE;
    uv = vec2f(fromSubUvsToUnit(uv.x, MS_SIZE), fromSubUvsToUnit(uv.y, MS_SIZE));
    let cosSun = uv.x * 2.0 - 1.0;
    let h = max(uv.y * (RT - RG), 0.01);
    let r = RG + h;
    let ro = vec3f(0.0, r, 0.0);
    let sun = vec3f(sqrt(max(0.0, 1.0 - cosSun * cosSun)), cosSun, 0.0);
    var Lsum = vec3f(0.0);
    var Fsum = vec3f(0.0);
    let SQ = 8u;
    let STEPS = 20u;
    for (var a = 0u; a < SQ; a++) {
      for (var b = 0u; b < SQ; b++) {
        let th = acos(1.0 - 2.0 * (f32(b) + 0.5) / f32(SQ));
        let ph = 2.0 * PI * (f32(a) + 0.5) / f32(SQ);
        let rd = vec3f(sin(th) * cos(ph), cos(th), sin(th) * sin(ph));
        let tTop = raySphere(ro, rd, RT);
        let tGr = raySphere(ro, rd, RG);
        var tMax = tTop.y;
        let hitG = tGr.x > 0.0;
        if (hitG) { tMax = tGr.x; }
        let dt = tMax / f32(STEPS);
        var T = vec3f(1.0);
        var L = vec3f(0.0);
        var Fms = vec3f(0.0);
        for (var s = 0u; s < STEPS; s++) {
          let p = ro + rd * ((f32(s) + 0.5) * dt);
          let pr = length(p);
          let m = medium(pr - RG, A.haze.x);
          let scat = m.rayS + vec3f(m.mieS);
          let Ts = exp(-m.ext * dt);
          let smu = dot(p, sun) / pr;
          var sunT = sampleTrans(pr, smu);
          if (sunBelowHorizon(pr, smu)) { sunT = vec3f(0.0); }
          let ext = max(m.ext, vec3f(1e-9));
          let S = scat * sunT / (4.0 * PI);
          L += T * (S - S * Ts) / ext;
          Fms += T * (scat - scat * Ts) / ext;
          T *= Ts;
        }
        if (hitG) {
          let pg = ro + rd * tMax;
          let ng = normalize(pg);
          let smu = dot(ng, sun);
          L += T * sampleTrans(RG, smu) * max(smu, 0.0) * 0.06 / PI;
        }
        Lsum += L;
        Fsum += Fms;
      }
    }
    let invN = 1.0 / f32(SQ * SQ);
    let L2 = Lsum * invN;
    let fms = Fsum * invN;
    textureStore(dst, id.xy, vec4f(L2 / (1.0 - fms), 1.0));
  }
  ),
  NULL,
};

static const char* skyview_lut_wgsl[2] = {
  CODE(
  @group(0) @binding(0) var<uniform> F: Frame;
  @group(0) @binding(1) var transLUT: texture_2d<f32>;
  @group(0) @binding(2) var msLUT: texture_2d<f32>;
  @group(0) @binding(3) var sampC: sampler;
  @group(0) @binding(4) var dst: texture_storage_2d<rgba16float, write>;
  const SKY_W: f32 = 256.0;
  const SKY_H: f32 = 144.0;

  fn sampleTrans(r: f32, mu: f32) -> vec3f {
    return textureSampleLevel(transLUT, sampC, transRMuToUV(r, mu), 0.0).rgb;
  }

  @compute @workgroup_size(8, 8, 1)
  fn main(@builtin(global_invocation_id) id: vec3u) {
    if (f32(id.x) >= SKY_W || f32(id.y) >= SKY_H) { return; }
    var uv = (vec2f(id.xy) + 0.5) / vec2f(SKY_W, SKY_H);
    uv = vec2f(fromSubUvsToUnit(uv.x, SKY_W), fromSubUvsToUnit(uv.y, SKY_H));
    let haze = F.atmo.x;
    let r = RG + F.atmo.y;
    let vHorizon = rhoOf(r);
    let cosBeta = vHorizon / r;
    let beta = acos(clamp(cosBeta, -1.0, 1.0));
    let zha = PI - beta;
    var vza: f32;
    if (uv.y < 0.5) {
      var coord = 2.0 * uv.y;
      coord = 1.0 - coord;
      coord *= coord;
      coord = 1.0 - coord;
      vza = zha * coord;
    } else {
      var coord = uv.y * 2.0 - 1.0;
      coord *= coord;
      vza = zha + beta * coord;
    }
    let vzc = cos(vza);
    let vzs = sin(vza);
    let cx = uv.x * uv.x;
    let lvc = -(cx * 2.0 - 1.0);
    let lvs = sqrt(max(0.0, 1.0 - lvc * lvc));
    let rd = vec3f(vzs * lvc, vzc, vzs * lvs);
    let smu = F.sunDir.y;
    let sun = vec3f(sqrt(max(0.0, 1.0 - smu * smu)), smu, 0.0);
    let ro = vec3f(0.0, r, 0.0);

    let tTop = raySphere(ro, rd, RT);
    let tGr = raySphere(ro, rd, RG);
    var tMax = tTop.y;
    if (tGr.x > 0.0) { tMax = tGr.x; }
    let cosT = dot(rd, sun);
    let pR = phaseRayleigh(cosT);
    let pM = phaseMie(cosT, 0.84);
    var L = vec3f(0.0);
    var T = vec3f(1.0);
    let STEPS = 48u;
    var tPrev = 0.0;
    for (var i = 0u; i < STEPS; i++) {
      let fa = (f32(i) + 1.0) / f32(STEPS);
      let tn = tMax * fa * fa;
      let dt = tn - tPrev;
      let t = tPrev + dt * 0.3;
      tPrev = tn;
      let p = ro + rd * t;
      let pr = length(p);
      let h = pr - RG;
      let m = medium(h, haze);
      let pmu = dot(p, sun) / pr;
      var sunT = sampleTrans(pr, pmu);
      if (sunBelowHorizon(pr, pmu)) { sunT = vec3f(0.0); }
      let msuv = vec2f(fromUnitToSubUvs(pmu * 0.5 + 0.5, MS_SIZE), fromUnitToSubUvs(clamp(h / (RT - RG), 0.0, 1.0), MS_SIZE));
      let ms = textureSampleLevel(msLUT, sampC, msuv, 0.0).rgb;
      let S = sunT * (m.rayS * pR + vec3f(m.mieS * pM)) + ms * (m.rayS + vec3f(m.mieS));
      let Ts = exp(-m.ext * dt);
      let ext = max(m.ext, vec3f(1e-9));
      L += T * (S - S * Ts) / ext;
      T *= Ts;
    }
    textureStore(dst, id.xy, vec4f(L, 1.0));
  }
  ),
  NULL,
};

static const char* sky_render_funcs_wgsl[2] = {
  CODE(
  const SKY_W: f32 = 256.0;
  const SKY_H: f32 = 144.0;

  fn camR() -> f32 { return RG + F.atmo.y; }

  fn sampleTrans(r: f32, mu: f32) -> vec3f {
    return textureSampleLevel(transLUT, sampC, transRMuToUV(r, mu), 0.0).rgb;
  }

  fn sunIlluminance() -> vec3f {
    return sampleTrans(camR(), F.sunDir.y) * F.sunDir.w;
  }

  fn skyViewUV(dir: vec3f) -> vec2f {
    let r = camR();
    let vHorizon = rhoOf(r);
    let cosBeta = vHorizon / r;
    let beta = acos(clamp(cosBeta, -1.0, 1.0));
    let zha = PI - beta;
    let vzc = clamp(dir.y, -1.0, 1.0);
    var uv: vec2f;
    if (vzc >= -cosBeta) {
      var coord = acos(vzc) / zha;
      coord = 1.0 - coord;
      coord = sqrt(max(coord, 0.0));
      coord = 1.0 - coord;
      uv.y = coord * 0.5;
    } else {
      var coord = (acos(vzc) - zha) / beta;
      coord = sqrt(max(coord, 0.0));
      uv.y = coord * 0.5 + 0.5;
    }
    let dl = length(dir.xz);
    let sl = length(F.sunDir.xz);
    var lvc = 1.0;
    if (dl > 1e-6 && sl > 1e-6) { lvc = clamp(dot(dir.xz, F.sunDir.xz) / (dl * sl), -1.0, 1.0); }
    uv.x = sqrt(max(-lvc * 0.5 + 0.5, 0.0));
    return vec2f(fromUnitToSubUvs(uv.x, SKY_W), fromUnitToSubUvs(uv.y, SKY_H));
  }

  fn skyAtmo(dir: vec3f) -> vec3f {
    return textureSampleLevel(skyLUT, sampC, skyViewUV(dir), 0.0).rgb * F.sunDir.w;
  }
  ),
  NULL,
};

static const char* sky_cloud_funcs_wgsl[3] = {
  CODE(
  // ---- clouds -------------------------------------------------------------
  // Two thin, light-aware layers: broken low cumulus with cauliflower edges (2 km) and
  // high cirrus wisps (7 km). Each is shaded with self-shadowing towards the sun, bright
  // sun-facing rims, silver linings on thin back-lit parts and warm multiple scattering.
  const CLOUD_ROT: mat2x2f = mat2x2f(0.8, 0.6, -0.6, 0.8);
  // fbm whose octaves fade once smaller than the pixel footprint fp (noise units);
  // 'billow' turns the small octaves into bulgy |noise| for cauliflower-like edges
  fn cloudFbm(p: vec2f, fp: f32, oct: i32, billow: f32) -> f32 {
    var s = 0.0;
    var a = 0.5;
    var q = p;
    var f = 1.0;
    for (var i = 0; i < oct; i++) {
      // fade octaves well before they reach pixel size (half-res buffer) -> no shimmer in motion
      let w = 1.0 - smoothstep(0.08, 0.28, fp * f);
      var n = gnoise(q);
      if (i >= 2) { n = mix(n, abs(n) * 2.0 - 0.38, billow); }
      s += a * n * w;
      q = CLOUD_ROT * q * 2.03 + vec2f(13.1, 7.7);
      f *= 2.03;
      a *= 0.5;
    }
    return s;
  }
  // Signed "edge" functions (cloud where > 0) and their density ramps. The edge value is
  // what the sky pass differentiates (fwidth) to anti-alias the cloud silhouettes analytically.
  fn lowEdge(q: vec2f, fp: f32, oct: i32) -> f32 {
    let t = F.cloudP.w;
    var p = q * 0.38 + vec2f(t * 0.004, t * 0.0012);
    let w = vec2f(gnoise(p * 0.3 + vec2f(1.7, 9.2)), gnoise(p * 0.3 + vec2f(8.3, 2.8)));
    p += w * 1.4;
    // slightly elongated cells (cloud streets), mildly billowy small scales for ragged edges
    let base = cloudFbm(p * vec2f(1.0, 1.7), fp * 0.65, oct, 0.35) * 1.3 + 0.5;
    let large = gnoise(q * 0.05 + vec2f(3.1, 1.3)) * 0.7;
    return base + large - (1.0 - F.cloudP.y);
  }
  fn lowSoft(fp: f32) -> f32 { return 0.38 + min(fp * 0.65, 1.0) * 0.3; }
  fn lowDensity(q: vec2f, fp: f32, oct: i32) -> f32 {
    return clamp(lowEdge(q, fp, oct) / lowSoft(fp), 0.0, 1.0);
  }
  fn highEdge(q: vec2f, fp: f32, oct: i32) -> f32 {
    let t = F.cloudP.w;
    // altostratus deck: smooth, slightly fibrous
    let p = CLOUD_ROT * (q * vec2f(0.09, 0.20)) + vec2f(t * 0.0015, 0.0);
    let n = cloudFbm(p, fp * 0.2, oct, 0.0) * 1.25 + 0.5;
    let big = gnoise(q * 0.012 + vec2f(7.0, 3.0)) * 0.6;
    return n + big - (1.0 - F.atmo.z);
  }
  fn highSoft(fp: f32) -> f32 { return 0.85 + min(fp * 0.2, 1.0) * 0.3; }
  fn highDensity(q: vec2f, fp: f32, oct: i32) -> f32 {
    return clamp(highEdge(q, fp, oct) / highSoft(fp), 0.0, 1.0);
  }

  struct CloudHit { t: f32, q: vec2f, mu: f32, up: vec3f };
  fn hitLayer(dir: vec3f, hc: f32) -> CloudHit {
    var h: CloudHit;
    let ro = vec3f(0.0, camR(), 0.0);
    h.t = raySphere(ro, dir, RG + hc).y;
    let p = ro + dir * h.t;
    h.up = p / length(p);
    h.q = p.xz + F.camPos.xz * 0.001;
    h.mu = max(dot(h.up, dir), 0.03);
    return h;
  }

  // d: density at the hit; s1..s3: densities 80 m / 250 m / 600 m towards the sun
  fn shadeLayer(dir: vec3f, h: CloudHit, hc: f32, d: f32, s1: f32, s2: f32, s3: f32, sigma: f32, g: f32) -> vec4f {
    let tau = d * sigma / h.mu;
    let alpha = 1.0 - exp(-tau);
    let tauS = (d * 0.5 + s1 * 0.6 + s2 + s3 * 0.7) * sigma * 0.55;
    let Ts = exp(-tauS);
    let sunC = sampleTrans(RG + hc, dot(h.up, F.sunDir.xyz)) * F.sunDir.w;
    let cosT = dot(dir, F.sunDir.xyz);
    let ph = mix(phaseHG(cosT, g), phaseHG(cosT, -0.2), 0.25);
    let fwd = smoothstep(-0.2, 0.7, cosT);
    // single scattering: reflected when front-lit, transmitted through thin parts when back-lit
    let single = sunC * Ts * ph * mix(alpha * 0.55, tau * exp(-tau) * 2.2, fwd) * 3.0;
    // edges where density falls off towards the sun catch direct light
    let rim = clamp((d - s1) * 2.5, 0.0, 1.0);
    // multiple scattering: a low sun lights cloud tops and sun-facing flanks, not the bases we
    // see from below, so diffused sunlight shows mostly when looking towards the sun
    let toward = smoothstep(-0.3, 0.9, cosT);
    let ms = sunC * (0.025 + 0.22 * rim) * mix(1.0, Ts, 0.5) * alpha * (0.25 + 0.75 * toward);
    // bases are lit by the sky from the sides/below (horizon band + sea), cooler than the tops
    let amb = (skyAtmo(normalize(vec3f(dir.x, 0.03, dir.z))) * 0.26 + skyAtmo(vec3f(0.0, 1.0, 0.0)) * 0.42)
              * alpha * (1.0 - 0.35 * d);
    return vec4f(single + ms + amb, alpha);
  }

  // returns (premultiplied radiance, fraction of the background sky hidden)
  // aa: per-layer edge change per pixel (fwidth of the edge function); negative = estimate it
  // from the pixel footprint (compute passes, which have no derivatives)
  ),
  CODE(
  fn cloudLayers(dir: vec3f, pixAng: f32, aa: vec2f, sunT: ptr<function, f32>) -> vec4f {
    *sunT = 1.0;
    if (dir.y <= 0.0) { return vec4f(0.0); }
    let sxz = F.sunDir.xz / max(length(F.sunDir.xz), 1e-4);
    var lo = vec4f(0.0);
    var loVis = 1.0;
    if (F.cloudP.y > 0.001) {
      let hc = F.cloudP.x;
      let h = hitLayer(dir, hc);
      // clear band near the horizon, where the low sun shines under the clouds
      let far = 1.0 - smoothstep(18.0, 36.0, h.t);
      if (far > 0.0) {
        let fp = h.t * pixAng / h.mu;
        let e = lowEdge(h.q, fp, 7);
        let d = clamp(e / lowSoft(fp), 0.0, 1.0) * far;
        if (d > 0.002) {
          let s1 = lowDensity(h.q + sxz * 0.08, fp, 5) * far;
          let s2 = lowDensity(h.q + sxz * 0.25, fp, 4) * far;
          let s3 = lowDensity(h.q + sxz * 0.6, fp, 3) * far;
          lo = shadeLayer(dir, h, hc, d, s1, s2, s3, F.cloudP.z, 0.75);
          // opacity saturates within a sliver of the density ramp, making a hard silhouette:
          // spread it over ~1.5 pixels
          let aw = select(fp * 0.38 * 2.5, aa.x, aa.x >= 0.0);
          lo *= smoothstep(0.0, aw * 1.5 + 1e-6, e);
          loVis = exp(-h.t * 0.02 * (0.6 + 0.4 * F.atmo.x));
        }
      }
    }
    var hi = vec4f(0.0);
    var hiVis = 1.0;
    if (F.atmo.z > 0.001) {
      let hc = 4.5;
      let h = hitLayer(dir, hc);
      let far = 1.0 - smoothstep(30.0, 70.0, h.t);
      if (far > 0.0) {
        let fp = h.t * pixAng / h.mu;
        let e = highEdge(h.q, fp, 6);
        let d = clamp(e / highSoft(fp), 0.0, 1.0) * far;
        if (d > 0.002) {
          let s1 = highDensity(h.q + sxz * 0.15, fp, 4) * far;
          let s2 = highDensity(h.q + sxz * 0.5, fp, 3) * far;
          hi = shadeLayer(dir, h, hc, d, s1, s2, s2, F.atmo.w, 0.80);
          let aw = select(fp * 0.2 * 2.5, aa.y, aa.y >= 0.0);
          hi *= smoothstep(0.0, aw * 1.5 + 1e-6, e);
          hiVis = exp(-h.t * 0.010 * (0.6 + 0.4 * F.atmo.x));
        }
      }
    }
    *sunT = (1.0 - lo.a) * (1.0 - hi.a);
    // low layer in front; aerial perspective fades each layer into the haze without making
    // it transparent to the layer behind
    let col = lo.rgb * loVis + hi.rgb * hiVis * (1.0 - lo.a);
    let hidden = lo.a * loVis + hi.a * hiVis * (1.0 - lo.a);
    return vec4f(col, hidden);
  }

  fn sunDisk(dir: vec3f) -> vec3f {
    let c = dot(dir, F.sunDir.xyz);
    let ang = sqrt(max(2.0 * (1.0 - c), 0.0));
    let pix = F.screen.w * 2.0 * length(F.camUp.xyz) * 0.75;
    let edge = 1.0 - smoothstep(SUN_ANG_R - pix, SUN_ANG_R + pix, ang);
    if (edge <= 0.0) { return vec3f(0.0); }
    let x = min(ang / SUN_ANG_R, 1.0);
    let mu = sqrt(max(1.0 - x * x, 0.0));
    let limb = vec3f(1.0) - vec3f(0.397, 0.503, 0.652) * (1.0 - mu);
    let rad = F.sunDir.w / (PI * SUN_ANG_R * SUN_ANG_R);
    return rad * limb * edge * sampleTrans(camR(), max(dir.y, -0.01));
  }

  fn skyRadiance(dirIn: vec3f, withSun: bool, pixAng: f32) -> vec3f {
    var dir = dirIn;
    dir.y = max(dir.y, 0.0005);
    dir = normalize(dir);
    var L = skyAtmo(dir);
    var sunT = 1.0;
    let cl = cloudLayers(dir, pixAng, vec2f(-1.0), &sunT);
    L = L * (1.0 - cl.a) + cl.rgb;
    if (withSun) { L += sunDisk(dir) * sunT; }
    return L;
  }
  ),
  NULL,
};

static const char* env_cube_head_wgsl[2] = {
  CODE(
  @group(0) @binding(0) var<uniform> F: Frame;
  @group(0) @binding(1) var transLUT: texture_2d<f32>;
  @group(0) @binding(2) var skyLUT: texture_2d<f32>;
  @group(0) @binding(3) var sampC: sampler;
  @group(0) @binding(4) var dst: texture_storage_2d_array<rgba16float, write>;
  ),
  NULL,
};

static const char* env_cube_wgsl[2] = {
  CODE(
  const ENV: f32 = 256.0;
  fn faceDir(face: u32, uv: vec2f) -> vec3f {
    let u = uv.x * 2.0 - 1.0;
    let v = uv.y * 2.0 - 1.0;
    switch (face) {
      case 0u: { return vec3f(1.0, -v, -u); }
      case 1u: { return vec3f(-1.0, -v, u); }
      case 2u: { return vec3f(u, 1.0, v); }
      case 3u: { return vec3f(u, -1.0, -v); }
      case 4u: { return vec3f(u, -v, 1.0); }
      default: { return vec3f(-u, -v, -1.0); }
    }
  }
  @compute @workgroup_size(8, 8, 1)
  fn main(@builtin(global_invocation_id) id: vec3u) {
    if (f32(id.x) >= ENV || f32(id.y) >= ENV) { return; }
    // faces are refreshed round-robin: face = (frame + z) % 6
    let face = (u32(F.post.z) + id.z) % 6u;
    let dir = normalize(faceDir(face, (vec2f(id.xy) + 0.5) / ENV));
    var L: vec3f;
    if (dir.y >= 0.0) {
      L = skyRadiance(dir, false, 1.5708 / ENV * 1.5);
    } else {
      // below the horizon: what a reflected ray would see -> far, hazy ocean
      let hz = skyRadiance(normalize(vec3f(dir.x, 0.004, dir.z)), false, 1.5708 / ENV * 1.5);
      let body = F.waterCol.rgb * (sunIlluminance() * max(F.sunDir.y, 0.0) + skyAtmo(vec3f(0.0, 1.0, 0.0)) * 2.0);
      L = mix(hz * 0.75, body, clamp(-dir.y * 6.0, 0.0, 1.0));
    }
    textureStore(dst, id.xy, face, vec4f(L, 1.0));
  }
  ),
  NULL,
};

static const char* cube_mips_wgsl[2] = {
  CODE(
  @group(0) @binding(0) var src: texture_2d_array<f32>;
  @group(0) @binding(1) var dst: texture_storage_2d_array<rgba16float, write>;
  @compute @workgroup_size(8, 8, 1)
  fn main(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(dst);
    if (id.x >= size.x || id.y >= size.y) { return; }
    let srcSize = vec2i(textureDimensions(src));
    let p = vec2i(id.xy) * 2;
    // 4x4 tent-ish filter for smoother roughness blur
    var acc = vec4f(0.0);
    var wsum = 0.0;
    for (var j = -1; j <= 2; j++) {
      for (var i = -1; i <= 2; i++) {
        let q = clamp(p + vec2i(i, j), vec2i(0), srcSize - 1);
        let w = select(1.0, 3.0, i == 0 || i == 1) * select(1.0, 3.0, j == 0 || j == 1);
        acc += textureLoad(src, q, id.z, 0) * w;
        wsum += w;
      }
    }
    textureStore(dst, id.xy, id.z, acc / wsum);
  }
  ),
  NULL,
};

static const char* sun_vis_head_wgsl[2] = {
  CODE(
  @group(0) @binding(0) var<uniform> F: Frame;
  @group(0) @binding(1) var transLUT: texture_2d<f32>;
  @group(0) @binding(2) var skyLUT: texture_2d<f32>;
  @group(0) @binding(3) var sampC: sampler;
  @group(0) @binding(4) var<storage, read_write> sunVis: array<f32, 4>;
  ),
  NULL,
};

static const char* sun_vis_wgsl[2] = {
  CODE(
  var<workgroup> part: array<f32, 8>;
  // one ray per thread (7 rays across the disc), then a tiny reduction
  @compute @workgroup_size(8)
  fn main(@builtin(local_invocation_index) k: u32) {
    let sd = F.sunDir.xyz;
    let tx = normalize(cross(sd, vec3f(0.0, 1.0, 0.0)));
    let ty = cross(tx, sd);
    var t = 1.0;
    if (k < 7u) {
      let a = f32(k) * 0.8975979;
      let o = select(vec2f(cos(a), sin(a)) * 0.65, vec2f(0.0), k == 0u);
      let dir = normalize(sd + (tx * o.x + ty * o.y) * SUN_ANG_R);
      let cl = cloudLayers(dir, 0.0, vec2f(-1.0), &t);
    }
    part[k] = t;
    workgroupBarrier();
    if (k == 0u) {
      var acc = 0.0;
      for (var i = 0u; i < 7u; i++) { acc += part[i]; }
      sunVis[0] = acc / 7.0;
    }
  }
  ),
  NULL,
};

static const char* render_bindings_wgsl[2] = {
  CODE(
  @group(0) @binding(0) var<uniform> F: Frame;
  @group(0) @binding(1) var transLUT: texture_2d<f32>;
  @group(0) @binding(2) var skyLUT: texture_2d<f32>;
  @group(0) @binding(3) var sampC: sampler;
  ),
  NULL,
};

static const char* sky_bg_wgsl[2] = {
  CODE(
  struct VO { @builtin(position) pos: vec4f, @location(0) ndc: vec2f };
  @vertex fn vs(@builtin(vertex_index) i: u32) -> VO {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
    var o: VO;
    o.pos = vec4f(p, 0.0, 1.0);
    o.ndc = p;
    return o;
  }
  @fragment fn fs(in: VO) -> @location(0) vec4f {
    let dir = normalize(F.camFwd.xyz + in.ndc.x * F.camRight.xyz + in.ndc.y * F.camUp.xyz);
    let pixAng = 2.0 * length(F.camUp.xyz) * F.screen.w;
    var d2 = dir;
    d2.y = max(d2.y, 0.0005);
    d2 = normalize(d2);
    // edge functions at this pixel (uniform control flow, so fwidth is valid)
    let hl = hitLayer(d2, F.cloudP.x);
    let el = lowEdge(hl.q, hl.t * pixAng / hl.mu, 7);
    let hh = hitLayer(d2, 4.5);
    let eh = highEdge(hh.q, hh.t * pixAng / hh.mu, 6);
    let aa = vec2f(fwidth(el), fwidth(eh));
    var sunT = 1.0;
    let cl = cloudLayers(d2, pixAng, aa, &sunT);
    let L = skyAtmo(d2) * (1.0 - cl.a) + cl.rgb + sunDisk(dir) * sunT;
    return vec4f(L, 1.0);
  }
  ),
  NULL,
};

static const char* ocean_head_wgsl[2] = {
  CODE(
  @group(0) @binding(4) var dispTex: texture_2d_array<f32>;
  @group(0) @binding(5) var derivTex: texture_2d_array<f32>;
  @group(0) @binding(6) var momTex: texture_2d_array<f32>;
  @group(0) @binding(7) var foamTex: texture_2d<f32>;
  @group(0) @binding(8) var envCube: texture_cube<f32>;
  @group(0) @binding(9) var sampR: sampler;
  @group(0) @binding(10) var foamWorld: texture_2d_array<f32>;
  @group(0) @binding(11) var<storage, read> sunVis: array<f32, 4>;
  ),
  NULL,
};

static const char* ocean_wgsl[4] = {
  CODE(
  const ENV_MAXMIP: f32 = 8.0;
  const ENV_TEXELS_PER_RAD: f32 = 256.0 / 1.5708;
  const TEX_N: f32 = 256.0;

  struct VSOut {
    @builtin(position) pos: vec4f,
    @location(0) rel: vec3f,     // displaced position relative to the camera
    @location(1) xz: vec2f,      // undisplaced (lagrangian) coordinates
    @location(2) height: f32,
  };

  @vertex fn vs(@builtin(vertex_index) vi: u32, @location(0) inst: vec4f) -> VSOut {
    let n = u32(F.lodP.y);
    let g = vec2f(f32(vi % (n + 1u)), f32(vi / (n + 1u)));
    let spacing = inst.z / f32(n);
    var xz = inst.xy + g * spacing;
    // CDLOD morph towards the next coarser level
    let R = F.lodP.x * exp2(inst.w);
    let d = distance(vec3f(xz.x, 0.0, xz.y), F.camPos.xyz);
    let mk = clamp((d - 0.8 * R) / (0.2 * R), 0.0, 1.0);
    xz -= fract(g * 0.5) * 2.0 * spacing * mk;
    let eff = spacing * (1.0 + mk);
    var disp = vec3f(0.0);
    for (var c = 0u; c < 6u; c++) {
      let texel = F.cascL[c >> 2u][c & 3u] / TEX_N;
      let lod = log2(max(eff / texel, 1.0)) + 0.5;
      if (lod < 8.0) {
        disp += textureSampleLevel(dispTex, sampR, xz * F.cascInvL[c >> 2u][c & 3u], c, lod).xyz;
      }
    }
    var o: VSOut;
    let world = vec3f(xz.x + disp.x, disp.y, xz.y + disp.z);
    o.rel = world - F.camPos.xyz;
    o.pos = F.viewProj * vec4f(o.rel, 1.0);
    o.xz = xz;
    o.height = disp.y;
    return o;
  }

  fn fresnelWater(c: f32) -> f32 {
    // Schlick with F0 for n = 1.333
    let x = 1.0 - clamp(c, 0.0, 1.0);
    let x2 = x * x;
    return 0.02 + 0.98 * x2 * x2 * x;
  }

  fn lambdaSmith(w: vec3f, cov: vec3f) -> f32 {
    let xz2 = max(dot(w.xz, w.xz), 1e-8);
    let il = inverseSqrt(xz2);
    let az = w.xz * il;
    let sig2 = az.x * az.x * cov.x + az.y * az.y * cov.y + 2.0 * az.x * az.y * cov.z;
    let cotT = w.y * il;
    let a = max(cotT, 1e-3) / sqrt(2.0 * max(sig2, 1e-7));
    if (a >= 1.6) { return 0.0; }
    return (1.0 - 1.259 * a + 0.396 * a * a) / (3.535 * a + 2.181 * a * a);
  }

  fn foamPattern(xz: vec2f, t: f32) -> f32 {
    let a = textureSample(foamTex, sampR, xz * 0.23 + vec2f(0.013, 0.0) * t).r;
    let b = textureSample(foamTex, sampR, xz * 0.71 + vec2f(0.37, 0.71)).g;
    return a * 0.78 + b * 0.22;
  }
  ),
  CODE(
  @fragment fn fs(in: VSOut) -> @location(0) vec4f {
    let xz = in.xz;
    var s = vec2f(0.0);
    var jxx = 0.0;
    var jzz = 0.0;
    var jxz = 0.0;
    var cov = vec3f(0.0);
    // wind gusts ("cat's paws"): patches where the short ripples are stronger or calmer
    let gustN = textureSample(foamTex, sampR, xz * 0.011 + F.windP[0].xy * (F.camPos.w * 0.0004)).b;
    let gust = mix(0.35, 1.2, smoothstep(0.3, 0.72, gustN));
    for (var c = 0u; c < 6u; c++) {
      let uv = xz * F.cascInvL[c >> 2u][c & 3u];
      let gk = mix(1.0, gust, select(0.0, select(0.5, 1.0, c >= 4u), c >= 3u));
      let dv = textureSample(derivTex, sampR, uv, c) * gk;
      let mv = textureSample(momTex, sampR, uv, c) * (gk * gk);
      let av = textureSample(dispTex, sampR, uv, c) * gk;
      s += dv.xy;
      jxx += dv.z;
      jzz += dv.w;
      jxz += av.w;
      cov += vec3f(max(mv.x - dv.x * dv.x, 0.0), max(mv.y - dv.y * dv.y, 0.0), mv.z - dv.x * dv.y);
    }
    let dist = length(in.rel);
    let V = -in.rel / dist;
    let Ld = F.sunDir.xyz;

    // slope statistics (LEAN): add unresolved capillary roughness + sun disk size
    // unresolved roughness; grows with distance to reach Cox-Munk-like totals in the far sheen
    let unres = F.waterCol.w + 0.0035 * smoothstep(30.0, 500.0, dist);
    cov.x += unres;
    cov.y += unres;
    let jx = max(1.0 + jxx, 0.15);
    let jz = max(1.0 + jzz, 0.15);
    let sl = vec2f(s.x / jx, s.y / jz);
    let nrm = normalize(vec3f(-sl.x, 1.0, -sl.y));
    // specular anti-aliasing: slope variation across the pixel widens the lobe
    let dsx = dpdx(sl);
    let dsy = dpdy(sl);
    let aa = vec3f(dsx.x * dsx.x + dsy.x * dsy.x, dsx.y * dsx.y + dsy.y * dsy.y, dsx.x * dsx.y + dsy.x * dsy.y) * 0.5;
    cov += aa * min(1.0, 0.03 / max(max(aa.x, aa.y), 1e-8));
    let J = (1.0 + jxx) * (1.0 + jzz) - jxz * jxz;

    let sunE = sunIlluminance() * sunVis[0];
    let skyUp = textureSampleLevel(envCube, sampC, vec3f(0.0, 1.0, 0.0), ENV_MAXMIP).rgb;
    // average radiance of the whole upper hemisphere (incl. the bright horizon band)
    let skyHemi = skyUp * 0.4 + 0.15 * (
        textureSampleLevel(envCube, sampC, vec3f(0.94, 0.34, 0.0), ENV_MAXMIP - 1.0).rgb +
        textureSampleLevel(envCube, sampC, vec3f(-0.94, 0.34, 0.0), ENV_MAXMIP - 1.0).rgb +
        textureSampleLevel(envCube, sampC, vec3f(0.0, 0.34, 0.94), ENV_MAXMIP - 1.0).rgb +
        textureSampleLevel(envCube, sampC, vec3f(0.0, 0.34, -0.94), ENV_MAXMIP - 1.0).rgb);
    let skyN = textureSampleLevel(envCube, sampC, nrm, ENV_MAXMIP - 1.0).rgb;

    // ---- sun glitter: anisotropic Gaussian slope distribution ----
    let Hv = normalize(V + Ld);
    let hs = -Hv.xz / max(Hv.y, 1e-3);
    let dsl = hs - sl;
    let det = max(cov.x * cov.y - cov.z * cov.z, 1e-10);
    let e = (dsl.x * dsl.x * cov.y + dsl.y * dsl.y * cov.x - 2.0 * dsl.x * dsl.y * cov.z) / det;
    let pdf = exp(-0.5 * e) / (2.0 * PI * sqrt(det));
    let hy2 = Hv.y * Hv.y;
    let Dm = pdf / max(hy2 * hy2, 1e-6);
    let G = 1.0 / (1.0 + lambdaSmith(V, cov) + lambdaSmith(Ld, cov));
    let Fh = fresnelWater(dot(V, Hv));
    let spec = sunE * (Fh * Dm * G / (4.0 * max(V.y, 0.02))) * step(0.0, Ld.y);

    // ---- sky reflection ----
    // At grazing angles the *visible* facets are biased towards the viewer (projected-area
    // weighting + masking), so the effective reflector tilts up and sees higher, greyer sky.
    let sig = sqrt(max(cov.x + cov.y, 1e-6) * 0.5);
    let vh = normalize(vec3f(V.x, 0.0, V.z) + vec3f(1e-5, 0.0, 0.0));
    let sigV = sqrt(max(vh.x * vh.x * cov.x + vh.z * vh.z * cov.y + 2.0 * vh.x * vh.z * cov.z, 1e-6));
    let aV = max(V.y, 1e-3) / max(sqrt(1.0 - V.y * V.y), 1e-3) / (1.4142 * sigV);
    let tilt = 0.32 * sigV * (1.0 - smoothstep(0.0, 2.5, aV));
    let nV = normalize(nrm + vh * tilt);
    var R = reflect(-V, nV);
    R.y = abs(R.y) * 0.4 + max(R.y, 0.0) * 0.6;
    R = normalize(R);
    let envLod = clamp(log2(max(2.0 * sig * ENV_TEXELS_PER_RAD, 1.0)), 0.0, ENV_MAXMIP);
    let refl = textureSampleLevel(envCube, sampC, R, envLod).rgb;
    let NdV = max(dot(nV, V), 0.0);
    // Fresnel from a partially smoothed normal: the long-wave facet plus the grazing-angle
    // statistics of everything finer (visible facets at grazing incidence stay highly reflective)
    let nF = normalize(mix(nrm, vec3f(0.0, 1.0, 0.0), 0.45));
    let Fr = fresnelWater(max(dot(nF, V), 0.0));

    // ---- water body: upwelling scatter + backlit subsurface glow ----
    let ambient = skyUp * 1.3 + skyN * 0.5;
    let NdL = max(dot(nrm, Ld), 0.0);
    // upwelling light is diffuse: light it with smooth terms only (no per-pixel normal noise)
    var body = F.waterCol.rgb * (skyHemi * 1.6 + sunE * max(Ld.y, 0.0) * 0.8);
    // light transmitted through the thin upper part of backlit crests
    let crest = clamp((in.height - 0.05) / 0.9, 0.0, 1.0);
    let toSun = max(dot(Ld, -V), 0.0);
    let thin = pow(clamp(0.5 - 0.5 * dot(Ld, nrm), 0.0, 1.0), 3.0);
    let k1 = F.sssCol.w * crest * crest * pow(toSun, 4.0) * thin * exp(-dist / 600.0);
    body += F.sssCol.rgb * sunE * k1;

    // ---- foam ----
    // persistent foam from the world-space clipmaps (near: fine, far: coarse), plus
    // instantaneous crest foam from the per-pixel Jacobian for anything beyond them
    let dc = abs(xz - F.camPos.xz);
    let cheb = max(dc.x, dc.y);
  ),
  CODE(
    let w0 = 1.0 - smoothstep(0.30 * F.lodP.z, 0.45 * F.lodP.z, cheb);
    let w1 = 1.0 - smoothstep(0.30 * F.lodP.w, 0.45 * F.lodP.w, cheb);
    let fw0 = textureSample(foamWorld, sampR, xz / F.lodP.z, 0u);
    let fw1 = textureSample(foamWorld, sampR, xz / F.lodP.w, 1u);
    let fwl = mix(fw1, fw0, w0) * w1;
    let fresh = clamp((F.foamP.x - J) * F.foamP.y, 0.0, 1.0);
    var cover = clamp((max(fwl.r, fresh * (1.0 - w1 * 0.7)) + fwl.g * 0.6) * F.foamP.z, 0.0, 1.5);
    // aged foam breaks into wind-aligned streaks; fresh crest foam stays dense
    let wd = F.windP[0].xy;
    let ws = vec2f(dot(xz, wd), dot(xz, vec2f(-wd.y, wd.x)));
    let streak = textureSample(foamTex, sampR, ws * vec2f(0.035, 0.11)).a;
    let freshK = clamp(fwl.g * 2.0 + fresh, 0.0, 1.0);
    cover *= mix(smoothstep(0.25, 0.75, streak) * 1.5, 1.0, freshK);
    let pat = foamPattern(xz, F.camPos.w);
    let fw = fwidth(pat) + 0.03;
    // soft threshold: thin foam is a translucent film, dense foam is opaque white
    // dense foam has crisp edges, thin decaying foam a soft translucent margin
    let soft = 0.04 + 0.14 * (1.0 - clamp(cover, 0.0, 1.0));
    let fm = smoothstep(1.0 - cover - fw - soft, 1.0 - cover + fw + soft, pat);
    var foamMask = clamp(fm * smoothstep(0.0, 0.5, cover), 0.0, 1.0) * (0.68 + 0.32 * smoothstep(0.3, 0.9, cover));
    // freshly broken crests: dense, almost opaque core
    foamMask = max(foamMask, smoothstep(0.35, 0.9, fwl.g) * smoothstep(0.25, 0.6, pat + 0.25) * 0.95);
    // submerged bubbles brighten and tint the water just beneath foam
    body += F.sssCol.rgb * (sunE * 0.05 + ambient * 0.35) * clamp(cover, 0.0, 1.0);
    body += vec3f(0.10, 0.32, 0.30) * skyUp * fwl.g * 0.35;
    // bubbly brightness variation inside the foam
    let bub = textureSample(foamTex, sampR, xz * 1.9 + vec2f(0.21, 0.53)).g;
    let foamAlb = vec3f(0.82, 0.87, 0.92) * (0.78 + 0.3 * bub);
    // diffuse: albedo * (sky irradiance / pi + sun * cos / pi); sky dominates at sunset
    // foam scatters light from the whole hemisphere (incl. the cool zenith): use a less saturated ambient
    let foamAmb = skyHemi * 1.0 + skyN * 0.3;
    let foamAmbN = mix(foamAmb, vec3f(dot(foamAmb, vec3f(0.2126, 0.7152, 0.0722))), 0.85);
    // grazing sun is largely self-shadowed by the foam's lumpy micro-structure
    let foamLit = foamAlb * (sunE * max(dot(nrm, Ld), 0.0) * 0.318 * 0.5 + foamAmbN * 1.55);

    if (F.post.w > 0.5) {
      // debug: r = foam cover, g = clamp(J), b = world foam level-0 weight
      if (F.post.w < 1.5) { return vec4f(cover, clamp(J * 0.5, 0.0, 1.0), w0 * 0.3, 1.0) * 0.2; }
      if (F.post.w > 2.5 && F.post.w < 3.5) { return vec4f(refl, 1.0); }
      if (F.post.w > 3.5 && F.post.w < 4.5) { return vec4f(vec3f(Fr), 1.0) * 0.5; }
      if (F.post.w > 4.5 && F.post.w < 5.5) { return vec4f(body * (1.0 - Fr), 1.0); }
      if (F.post.w > 5.5 && F.post.w < 6.5) { return vec4f(foamLit, 1.0); }
      if (F.post.w > 6.5 && F.post.w < 7.5) { return vec4f(skyUp, 1.0); }
      return vec4f(fwl.r, fwl.g, fresh, 1.0) * 0.2;
    }
    var col = body * (1.0 - Fr) + refl * Fr + spec;
    col = mix(col, foamLit, foamMask * 0.95);

    // ---- aerial perspective ----
    // aerial perspective: atmosphere extinction plus a marine haze floor
    let T = exp(-max(F.fogExt.rgb, vec3f(F.fogExt.w)) * dist);
    let hz = normalize(vec3f(-V.x, 0.002, -V.z));
    let fogCol = skyAtmo(hz);
    col = col * T + fogCol * (1.0 - T);
    return vec4f(col, 1.0);
  }
  ),
  NULL,
};

static const char* height_probe_wgsl[2] = {
  CODE(
  @group(0) @binding(0) var<uniform> F: Frame;
  @group(0) @binding(1) var dispTex: texture_2d_array<f32>;
  @group(0) @binding(2) var samp: sampler;
  @group(0) @binding(3) var<storage, read_write> outH: array<f32, 4>;
  fn dispAt(xz: vec2f) -> vec3f {
    var d = vec3f(0.0);
    for (var c = 0u; c < 6u; c++) {
      d += textureSampleLevel(dispTex, samp, xz * F.cascInvL[c >> 2u][c & 3u], c, 0.0).xyz;
    }
    return d;
  }
  @compute @workgroup_size(1)
  fn main() {
    let goal = F.camPos.xz;
    var x0 = goal;
    for (var i = 0; i < 4; i++) {
      let d = dispAt(x0);
      x0 = goal - d.xz;
    }
    outH[0] = dispAt(x0).y;
  }
  ),
  NULL,
};

static const char* fs_tri_wgsl[2] = {
  CODE(
  struct VO { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
  @vertex fn vs(@builtin(vertex_index) i: u32) -> VO {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    var o: VO;
    o.pos = vec4f(p * 2.0 - 1.0, 0.0, 1.0);
    o.uv = vec2f(p.x, 1.0 - p.y);
    return o;
  }
  ),
  NULL,
};

static const char* bloom_down_wgsl[2] = {
  CODE(
  struct P { texel: vec4f };   // xy = 1/src size, z = first pass (karis + threshold)
  @group(0) @binding(0) var src: texture_2d<f32>;
  @group(0) @binding(1) var samp: sampler;
  @group(0) @binding(2) var<uniform> U: P;
  fn luma(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }
  fn tap(uv: vec2f) -> vec3f { return textureSampleLevel(src, samp, uv, 0.0).rgb; }
  fn karis(c: vec3f) -> f32 { return 1.0 / (1.0 + luma(c) * 0.25); }
  @fragment fn fs(in: VO) -> @location(0) vec4f {
    let t = U.texel.xy;
    let uv = in.uv;
    let a = tap(uv + t * vec2f(-2.0, -2.0));
    let b = tap(uv + t * vec2f(0.0, -2.0));
    let c = tap(uv + t * vec2f(2.0, -2.0));
    let d = tap(uv + t * vec2f(-2.0, 0.0));
    let e = tap(uv);
    let f = tap(uv + t * vec2f(2.0, 0.0));
    let g = tap(uv + t * vec2f(-2.0, 2.0));
    let h = tap(uv + t * vec2f(0.0, 2.0));
    let i = tap(uv + t * vec2f(2.0, 2.0));
    let j = tap(uv + t * vec2f(-1.0, -1.0));
    let k = tap(uv + t * vec2f(1.0, -1.0));
    let l = tap(uv + t * vec2f(-1.0, 1.0));
    let m = tap(uv + t * vec2f(1.0, 1.0));
    var o: vec3f;
    if (U.texel.z > 0.5) {
      // Karis average on the first downsample to tame fireflies from sun glints
      let g0 = (a + b + d + e) * 0.25;
      let g1 = (b + c + e + f) * 0.25;
      let g2 = (d + e + g + h) * 0.25;
      let g3 = (e + f + h + i) * 0.25;
      let g4 = (j + k + l + m) * 0.25;
      let w0 = karis(g0) * 0.125; let w1 = karis(g1) * 0.125; let w2 = karis(g2) * 0.125;
      let w3 = karis(g3) * 0.125; let w4 = karis(g4) * 0.5;
      o = (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / (w0 + w1 + w2 + w3 + w4);
    } else {
      o = e * 0.125 + (a + c + g + i) * 0.03125 + (b + d + f + h) * 0.0625 + (j + k + l + m) * 0.125;
    }
    return vec4f(min(o, vec3f(6.0e4)), 1.0);
  }
  ),
  NULL,
};

static const char* bloom_up_wgsl[2] = {
  CODE(
  struct P { texel: vec4f };   // xy = 1/src size, z = radius, w = weight
  @group(0) @binding(0) var src: texture_2d<f32>;
  @group(0) @binding(1) var samp: sampler;
  @group(0) @binding(2) var<uniform> U: P;
  fn tap(uv: vec2f) -> vec3f { return textureSampleLevel(src, samp, uv, 0.0).rgb; }
  @fragment fn fs(in: VO) -> @location(0) vec4f {
    let t = U.texel.xy * U.texel.z;
    let uv = in.uv;
    var o = tap(uv) * 4.0;
    o += (tap(uv + vec2f(-t.x, 0.0)) + tap(uv + vec2f(t.x, 0.0)) + tap(uv + vec2f(0.0, -t.y)) + tap(uv + vec2f(0.0, t.y))) * 2.0;
    o += tap(uv + vec2f(-t.x, -t.y)) + tap(uv + vec2f(t.x, -t.y)) + tap(uv + vec2f(-t.x, t.y)) + tap(uv + vec2f(t.x, t.y));
    return vec4f(o * (U.texel.w / 16.0), 1.0);
  }
  ),
  NULL,
};

static const char* composite_wgsl[2] = {
  CODE(
  struct P { p: vec4f, q: vec4f, r: vec4f };  // p: exposure, bloom, frame, vignette; q: saturation, contrast, warmth, 1 / bloom levels; r.x: sRGB target
  @group(0) @binding(0) var hdr: texture_2d<f32>;
  @group(0) @binding(1) var bloom: texture_2d<f32>;
  @group(0) @binding(2) var samp: sampler;
  @group(0) @binding(3) var<uniform> U: P;

  fn agxContrast(x: vec3f) -> vec3f {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
  }
  fn agx(v: vec3f) -> vec3f {
    let m = mat3x3f(0.842479062253094, 0.0423282422610123, 0.0423756549057051,
                    0.0784335999999992, 0.878468636469772, 0.0784336,
                    0.0792237451477643, 0.0791661274605434, 0.879142973793104);
    let minEv = -12.47393;
    let maxEv = 4.026069;
    var x = m * max(v, vec3f(1e-10));
    x = clamp(log2(x), vec3f(minEv), vec3f(maxEv));
    x = (x - minEv) / (maxEv - minEv);
    return agxContrast(x);
  }
  fn agxEotf(v: vec3f) -> vec3f {
    let mi = mat3x3f(1.19687900512017, -0.0528968517574562, -0.0529716355144438,
                     -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
                     -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
    return mi * v;
  }
  fn agxLook(v: vec3f, sat: f32, power: f32) -> vec3f {
    let l = dot(v, vec3f(0.2126, 0.7152, 0.0722));
    let p = pow(max(v, vec3f(0.0)), vec3f(power));
    return l + sat * (p - l);
  }
  fn srgbToLinear(c: vec3f) -> vec3f {
    return select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045));
  }
  fn ign(p: vec2f) -> f32 { return fract(52.9829189 * fract(dot(p, vec2f(0.06711056, 0.00583715)))); }

  @fragment fn fs(in: VO) -> @location(0) vec4f {
    let dims = vec2f(textureDimensions(hdr));
    let pc = vec2i(in.pos.xy);
    var c = textureLoad(hdr, pc, 0).rgb;
    // the up-chain accumulates 8 blur levels
    let b = textureSampleLevel(bloom, samp, in.uv, 0.0).rgb * U.q.w;
    c = mix(c, b, U.p.y);
    c *= U.p.x;
    // subtle vignette
    let d = (in.uv - 0.5) * vec2f(dims.x / dims.y, 1.0);
    c *= 1.0 - U.p.w * dot(d, d);
    c *= vec3f(1.0 + U.q.z, 1.0, 1.0 - U.q.z);
    // film/sensor-like highlight desaturation: very bright glints and the sun go towards white
    let lum = dot(c, vec3f(0.2126, 0.7152, 0.0722));
    c = mix(c, vec3f(lum), smoothstep(0.7, 6.0, lum) * 0.55);
    var o = agx(c);
    o = agxLook(o, U.q.x, U.q.y);
    o = agxEotf(o);
    // triangular dither against banding in the sky gradients
    let n = ign(in.pos.xy + U.p.z * 5.588238) + ign(in.pos.xy * 1.37 + 17.0 + U.p.z * 3.1) - 1.0;
    o += n / 255.0;
    o = clamp(o, vec3f(0.0), vec3f(1.0));
    // an sRGB swap chain encodes on write; the look above is already display-referred
    if (U.r.x > 0.5) { o = srgbToLinear(o); }
    return vec4f(o, 1.0);
  }
  ),
  NULL,
};
// clang-format on
