#include "core/camera.h"
#include "core/image_loader.h"
#include "webgpu/imgui_overlay.h"
#include "webgpu/wgpu_common.h"

#include <cglm/cglm.h>
#include <cglm/clipspace/ortho_rh_zo.h>
#include <cglm/clipspace/persp_rh_zo.h>

#include <math.h>
#include <stdio.h>
#include <string.h>

#ifdef __WAJIC__
#define WAJIC_SFETCH_IMPL
#include <wajic_sfetch.h>
#else
#define SOKOL_FETCH_IMPL
#include <sokol_fetch.h>
#define SOKOL_LOG_IMPL
#include <sokol_log.h>
#include <sys/stat.h>
#endif

/* In WAjic, WGPU handles are uint32_t; redefine NULL to 0 so that handle
 * comparisons compile without warnings. */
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

#ifdef __WAJIC__
/* The realloc() of WAjic's system library corrupts its heap (stb_image uses it
 * to decode PNGs). wasm/CMakeLists.txt links this target with --wrap=realloc to
 * use malloc + copy + free instead. */
extern size_t malloc_usable_size(void* ptr);
void* __wrap_realloc(void* ptr, size_t size);
void* __wrap_realloc(void* ptr, size_t size)
{
  if (!ptr) {
    return malloc(size);
  }
  if (!size) {
    free(ptr);
    return 0;
  }
  const size_t old_size = malloc_usable_size(ptr);
  if (old_size >= size) {
    return ptr;
  }
  void* new_ptr = malloc(size);
  if (new_ptr) {
    memcpy(new_ptr, ptr, old_size);
    free(ptr);
  }
  return new_ptr;
}

/* Chrome exposes transient attachments as a texture usage */
// clang-format off
WAJIC(int, JSTransientUsage, (), {
  return (globalThis.GPUTextureUsage && GPUTextureUsage.TRANSIENT_ATTACHMENT) || 0;
})
// clang-format on
#endif

/* -------------------------------------------------------------------------- *
 * WebGPU Example - After the Flood
 *
 * A quiet, partly submerged concrete city at overcast dusk, as a tribute to the
 * 2017 "After the Flood" WebGL 2.0 demo by PlayCanvas and Mr F for Mozilla.
 * Port of a self-contained WebGPU page. The world, its textures, clouds, leaves
 * and lighting are all generated in code; only the two leaf silhouettes and the
 * painted signs are images (rasterised by the original page's canvas code).
 *
 * How it renders: the static world is cut into clusters of up to 64 triangles
 * that are culled on the GPU against the frustum, their normal cone and a Hi-Z
 * pyramid of last frame's occluders, then drawn with indirect draws from render
 * bundles (depth first, then one colour pass that resolves 4x MSAA). Every
 * generated texture is block compressed on the GPU (BC7, BC5, BC4, BC6H). The
 * sky is ray marched one tile per frame and cross-faded. A light map with
 * ambient occlusion is baked at start-up. Water has planar reflections, leaves
 * fall in a compute pass, and fog banks, light shafts, lamp glow, bloom and
 * filmic tone mapping are applied in post.
 *
 * Controls: WASD/arrows walk, mouse look (the pointer is captured while
 * playing; Esc releases it, a click captures it again), Shift faster, 0-9
 * toggle features, F free flight (Q down, E up), M back to the menu.
 *
 * Ref:
 * https://blog.playcanvas.com/mozilla-launches-webgl-2-with-playcanvas/
 * -------------------------------------------------------------------------- */

#define PI_D 3.14159265358979323846
#define TAU_D (PI_D * 2.0)
#define DEG_D (PI_D / 180.0)

#define MAX_LAMPS 16u /* lamps with live highlights and glow */
#define LAMP_CAPACITY 64u
#define LIGHTMAP_SIZE 4096u
#define LIGHTMAP_ALIGN 8u
#define BAKE_DEPTH_SIZE 2048u
#define BAKE_SKY_SAMPLES 112u
#define BAKE_LAMP_SAMPLES 8u
#define BAKE_SKY_PER_FRAME 14u
#define BAKE_LAMPS_PER_FRAME 64u
#define MATERIAL_SIZE 1024u
#define MATERIAL_LEVELS 11u
#define MATERIAL_LAYERS 8u
#define MATERIAL_COUNT 17u
#define RIPPLE_SIZE 512u
#define RIPPLE_LEVELS 10u
#define NOISE_SIZE 128u
#define GROUND_SIZE 512u
#define CLUSTER_TRIS 64u
#define LEAVES_PER_CLUSTER 64u
#define MAX_FALLING 420u
#define MAX_EMITTERS 8u
#define NEAR_PLANE 0.12f
#define HIZ_W 256u
#define HIZ_H 128u
#define HIZ_LEVELS 9u
#define BLOOM_LEVELS 6u
#define ARGS_SIZE 48u
#define VIEW_MAIN 0u
#define VIEW_REFL 256u
#define VIEW_SHADOW 512u
#define SKY_TILES_X 16u
#define SKY_TILES_Y 8u
#define SKY_TILES (SKY_TILES_X * SKY_TILES_Y)
#define SKY_CYCLE ((double)SKY_TILES / 60.0)
#define SKY_MAX_LEVELS 12u
#define SKY_SMALL_W 128u
#define SKY_SMALL_H 32u
#define LAMP_SOFTNESS 0.16

#define EYE_HEIGHT 1.48
#define WALK_SPEED 2.18
#define RUN_SPEED 3.27
#define VERTICAL_FOV (75.0 * PI_D / 180.0)
#define LOOK_SPEED 0.0022
#define SHOT_TIME 8.0
#define SHOT_COUNT 4
#define ENDING_RISE 9.0
#define HINT_SECONDS 7.0
#define TOAST_SECONDS 1.8
#define SECONDS_TO_NS 1e9

#define WALK_RADIUS 0.26
#define WALK_STEP 0.36
#define GRID_X (-66.0)
#define GRID_Z (-42.0)
#define GRID_W 82.0
#define GRID_D 94.0
#define GRID_CELL 0.1
#define GRID_COLS 820
#define GRID_ROWS 940
#define DISC_CAPACITY 49

#define HDR_FORMAT WGPUTextureFormat_RGBA16Float
#define SCENE_FORMAT WGPUTextureFormat_RGB10A2Unorm
#define DEPTH_FORMAT WGPUTextureFormat_Depth32Float
#define BLOOM_FORMAT WGPUTextureFormat_RG11B10Ufloat

#define LEAF_TEXTURE_PATH "assets/textures/leaves.png"
#define DECAL_TEXTURE_PATH "assets/textures/decals.png"
/* Fetch buffer size when stat() is unavailable (WebAssembly) */
#define ASSET_BUFFER_SIZE (256u * 1024u)

/* -------------------------------------------------------------------------- *
 * WGSL Shaders (the code is at the bottom of the file). Long shaders are split
 * into chunks because ISO C99 limits string literals to 4095 characters.
 * -------------------------------------------------------------------------- */

static const char* subgroups_enable_wgsl;
static const char* common_wgsl_part1;
static const char* common_wgsl_part2;
static const char* all_lamps_wgsl;
static const char* all_lamps_subgroups_wgsl;
static const char* common_wgsl_part3;
static const char* packlight_wgsl;
static const char* cluster_wgsl;
static const char* cluster_fetch_wgsl;
static const char* geometry_wgsl;
static const char* static_vs_wgsl;
static const char* static_fs_wgsl_part1;
static const char* static_fs_wgsl_part2;
static const char* glass_wgsl_part1;
static const char* glass_wgsl_part2;
static const char* decal_wgsl;
static const char* leaf_cluster_wgsl;
static const char* leaf_lib_wgsl;
static const char* leaf_wgsl_part1;
static const char* leaf_wgsl_part2;
static const char* wire_wgsl;
static const char* water_wgsl;
static const char* fullscreen_wgsl;
static const char* skydome_wgsl;
static const char* maskfill_wgsl;
static const char* depth_ms_wgsl;
static const char* depth_1s_wgsl;
static const char* scene_dist_wgsl;
static const char* resolved_wgsl;
static const char* fog_wgsl;
static const char* beam_wgsl;
static const char* glow_wgsl;
static const char* down_wgsl;
static const char* up_wgsl;
static const char* composite_wgsl;
static const char* cull_view_wgsl;
static const char* cull_wgsl;
static const char* hiz_wgsl;
static const char* hizdown_wgsl;
static const char* watermask_wgsl;
static const char* sim_wgsl;
static const char* bc_wgsl_part1;
static const char* bc_wgsl_part2;
static const char* encode_color_wgsl;
static const char* encode_light_wgsl;
static const char* noiselib_wgsl;
static const char* texgen_wgsl_part1;
static const char* texgen_wgsl_part2;
static const char* normalgen_wgsl;
static const char* ripplegen_wgsl;
static const char* mip_rgba8_wgsl;
static const char* mip_rgba16_wgsl;
static const char* mip_wgsl;
static const char* noise3d_wgsl;
static const char* skygen_wgsl_part1;
static const char* skygen_wgsl_part2;
static const char* depthonly_wgsl;
static const char* bakepos_wgsl;
static const char* bake_wgsl_part1;
static const char* bake_wgsl_part2;
static const char* apply_wgsl;

/* -------------------------------------------------------------------------- *
 * Types
 * -------------------------------------------------------------------------- */

typedef struct {
  double x, y, z;
} v3_t;

typedef struct {
  double x, z;
} v2_t;

/* Materials: texture layer, metres per tile, roughness, metalness | tint,
 * emission */
typedef enum {
  M_CONC,
  M_DARK,
  M_PAVING,
  M_ROCK,
  M_PAINT,
  M_BRASS,
  M_METAL,
  M_BARK,
  M_RED,
  M_SOIL,
  M_LAMP,
  M_CITY,
  M_ROOF,
  M_ISLAND,
  M_WHITE,
  M_WARM,
  M_ASPHALT,
} material_t;

static const float materials[MATERIAL_COUNT][2][4] = {
  {{0, 8.0f, 0.8f, 0}, {1, 1, 1, 0}},
  {{1, 3.0f, 0.76f, 0}, {0.9f, 0.92f, 0.95f, 0}},
  {{2, 6.0f, 0.7f, 0}, {1, 1, 1, 0}},
  {{3, 3.4f, 0.62f, 0}, {1, 1, 1, 0}},
  {{4, 2.0f, 0.55f, 0}, {1, 1, 1, 0}},
  {{5, 0.7f, 0.5f, 0.45f}, {0.42f, 0.37f, 0.29f, 0}},
  {{5, 1.0f, 0.5f, 0.4f}, {0.16f, 0.17f, 0.19f, 0}},
  {{6, 1.1f, 0.9f, 0}, {1, 1, 1, 0}},
  {{4, 9.0f, 0.22f, 0}, {0.42f, 0.018f, 0.012f, 0.006f}},
  {{7, 1.6f, 0.9f, 0}, {1, 1, 1, 0}},
  {{4, 1.0f, 0.5f, 0}, {1.0f, 0.84f, 0.56f, 1.7f}},
  {{1, 8.0f, 0.7f, 0}, {0.3f, 0.38f, 0.48f, 0}},
  {{1, 5.0f, 0.5f, 0}, {0.4f, 0.45f, 0.52f, 0}},
  {{3, 9.0f, 0.85f, 0}, {0.7f, 0.76f, 0.78f, 0}},
  {{0, 7.0f, 0.7f, 0}, {1.05f, 1.06f, 1.05f, 0}},
  {{4, 1.0f, 0.4f, 0}, {1.0f, 0.6f, 0.3f, 2.0f}},
  {{1, 1.3f, 0.6f, 0}, {0.42f, 0.44f, 0.48f, 0}},
};

/* Vertex flags: per-vertex light, sky-lit only, triplanar */
enum { VF_PV = 1, VF_FAR = 2, VF_TRI = 4 };

typedef enum {
  MESH_OPAQUE,
  MESH_GLASS,
  MESH_DECAL,
  MESH_WALKER,
  MESH_COUNT,
} mesh_id_t;

typedef struct {
  double p[3], n[3], u, v, lu, lv, tint;
  uint8_t mat, flags;
} vertex_t;

typedef struct {
  vertex_t* verts;
  uint32_t vert_count, vert_cap;
  uint32_t* idx;
  uint32_t idx_count, idx_cap;
} mesh_t;

/* One lit planar face with its own lightmap rectangle */
typedef struct {
  uint32_t first, st_first;
  uint8_t mesh, n;
  double w, h;
  uint32_t x, y, rw, rh;
} face_t;

typedef struct {
  uint32_t mesh, vert;
} pv_t;

#define MAX_POLY 24u

/* Collision: a footprint (polygon in x, z) that is solid from y0 to y1 */
typedef struct {
  v2_t poly[MAX_POLY];
  uint32_t n;
  double y0, y1;
} solid_t;

typedef struct {
  double p[3], size, seed, sway, q[4];
} leaf_t;

typedef struct {
  mesh_t meshes[MESH_COUNT];
  face_t* faces;
  uint32_t face_count, face_cap;
  double (*st)[2];
  uint32_t st_count, st_cap;
  pv_t* pv;
  uint32_t pv_count, pv_cap;
  solid_t* solids;
  uint32_t solid_count, solid_cap;
  leaf_t* leaves;
  uint32_t leaf_count, leaf_cap;
  float (*wires)[8]; /* two ends of a segment and its radius */
  uint32_t wire_count, wire_cap;
  uint32_t light_rows;
  bool is_dry_run; /* trees are first grown without output, to size them */
} builder_t;

/* Options of the builder primitives (zero is the default) */
typedef struct {
  int mesh;
  const v3_t* n; /* normal, derived from the points when NULL */
  const v3_t* t; /* texture u axis */
  const double (*uv)[2];
  bool far, no_lm;
  double tint;     /* 0: 0.5 */
  double lm_scale; /* 0: 1 */
  /* prism */
  double lean[2];
  int top; /* material + 1 */
  bool under, no_solid;
  double top_scale;
  /* boxes */
  const double* rot; /* yaw, pitch, roll */
  const v3_t* axes;  /* [2]: x axis, up axis */
  uint32_t skip;     /* faces not to build */
  bool solid;
  /* tubes */
  bool no_tri, no_cap;
} opt_t;

#define TOP(m) ((m) + 1)
enum { SKIP_PY = 1 << 2, SKIP_NY = 1 << 3 };

typedef struct {
  double p[3], radius, col[3], cos, inner, dir[3], vol, soft;
} lamp_t;

typedef struct {
  uint32_t seed;
  double top, radius;
  uint32_t leaves;
  double crown, fork;
  uint32_t limbs;
  double lean[2];
} tree_opt_t;

/* GPU layouts, matching the WGSL structs */
typedef struct {
  float center[3], radius;
  float base[3], uv_step;
  float size[3];
  uint32_t lamps;
  float cone[3], cutoff;
  float uv_base[2];
  uint32_t first_vertex, tris;
} gpu_cluster_t;

typedef struct {
  float center[3], radius;
  float base[3], max_size;
  float size[3];
  uint32_t info;
} gpu_leaf_cluster_t;

typedef struct {
  float view_proj[16];
  float shadow_mat[16];
  float cam[4], sun_dir[4], sun_col[4], fog[4], toggle[4], viewport[4], misc[4];
  float ray_x[4], ray_y[4], ray_z[4];
  float lamp_pos[MAX_LAMPS][4];
  float lamp_col[MAX_LAMPS][4];
  float lamp_dir[MAX_LAMPS][4];
} frame_uniform_t;

typedef struct {
  float view_proj[16];
  float planes[6][4];
  float eye[4];
  float info[4];
} view_uniform_t;

typedef struct {
  float time[4];
  float rect[4];
  float emit[MAX_EMITTERS][4];
} sim_uniform_t;

typedef struct {
  uint32_t first, count;
} range_t;

typedef enum {
  QUALITY_DEFAULT,
  QUALITY_HIGH,
  QUALITY_ULTRA,
  QUALITY_COUNT,
} quality_level_t;

static const struct {
  uint32_t samples;
  float refl;
  uint32_t shadow, sky_w, sky_steps, falling;
} qualities[QUALITY_COUNT] = {
  {4, 0.5f, 2048, 2048, 24, 160},
  {4, 0.5f, 4096, 4096, 32, 260},
  {4, 0.75f, 4096, 4096, 44, 420},
};

/* Feature toggles, keys 1-9 and 0 */
enum {
  FEATURE_SHADOWS = 1,
  FEATURE_BAKED,
  FEATURE_REFLECTIONS,
  FEATURE_RIPPLES,
  FEATURE_MSAA,
  FEATURE_A2C,
  FEATURE_CLOUDS,
  FEATURE_LEAVES,
  FEATURE_VOLUMES,
  FEATURE_CULLING,
  FEATURE_COUNT,
};

static const char* feature_names[FEATURE_COUNT - 1] = {
  "Sun shadows (hardware PCF)",
  "Baked lightmap and AO (BC6H, BC4)",
  "Planar reflections",
  "Water ripples",
  "HDR multisampling (MSAA)",
  "Alpha to coverage",
  "Volumetric clouds (compute, BC6H)",
  "GPU leaves (compute)",
  "Fog and light volumes",
  "GPU cluster and occlusion culling",
};

typedef enum {
  MODE_TITLE,
  MODE_WALK,
  MODE_FLY,
  MODE_ENDING,
} game_mode_t;

typedef enum {
  LOAD_GENERATORS,
  LOAD_ASSETS,
  LOAD_MATERIALS,
  LOAD_TEXTURES,
  LOAD_WORLD,
  LOAD_UPLOAD,
  LOAD_PIPELINES,
  LOAD_BAKE_SETUP,
  LOAD_BAKE_SKY,
  LOAD_BAKE_LAMPS,
  LOAD_BAKE_ENCODE,
  LOAD_SKY,
  LOAD_DONE,
} load_stage_t;

/* Bind group layout entry kinds */
typedef enum {
  BK_NONE,
  BK_UNIFORM,
  BK_DYNAMIC,
  BK_READ,
  BK_WRITE,
  BK_TEX,
  BK_ARRAY,
  BK_VOLUME,
  BK_UINT,
  BK_RAW,
  BK_DEPTH,
  BK_DEPTH_MS,
  BK_SAMPLER,
  BK_COMPARE,
  BK_STORE_RGBA8,
  BK_STORE_RGBA16F,
  BK_STORE_R32F,
  BK_STORE_RGBA8_3D,
} binding_kind_t;

/* Bind group entry: a buffer (size 0: whole), a view of a texture created for
 * the group (level_count 0: all levels from level) or a sampler */
typedef struct {
  WGPUBuffer buffer;
  uint64_t size;
  WGPUTexture texture;
  WGPUTextureViewDimension dimension; /* 0: 2D */
  uint32_t level, level_count;
  WGPUSampler sampler;
} res_t;

#define R_BUF(b) ((res_t){.buffer = (b)})
#define R_PART(b, s) ((res_t){.buffer = (b), .size = (s)})
#define R_TEX(t) ((res_t){.texture = (t)})
#define R_LEVEL(t, l) ((res_t){.texture = (t), .level = (l), .level_count = 1})
#define R_VIEW(t, d) ((res_t){.texture = (t), .dimension = (d)})
#define R_SAMPLER(s) ((res_t){.sampler = (s)})
#define R_NONE ((res_t){0})

typedef struct {
  WGPURenderPipeline statics, glass, leaf_near, leaf_far, falling, sky, fill,
    walker, pre, occluder, water, decal, wire;
} scene_pipes_t;

typedef struct {
  WGPURenderPipeline fog, beam, glow;
} air_pipes_t;

/* Shader modules: those of the scene passes come first and are kept for the
 * pipeline variants built on demand, the others are released after loading */
enum {
  SM_STATIC,
  SM_GLASS,
  SM_DECAL,
  SM_LEAF,
  SM_WIRE,
  SM_WATER,
  SM_SKY,
  SM_FILL,
  SM_SCENE_COUNT,
  SM_MIP8 = SM_SCENE_COUNT,
  SM_MIP16,
  SM_ENCODE,
  SM_ENCODE_LIGHT,
  SM_TEXGEN,
  SM_NORMALGEN,
  SM_RIPPLE,
  SM_NOISE,
  SM_SKYGEN,
  SM_RESOLVED,
  SM_DOWN,
  SM_UP,
  SM_COMPOSITE,
  SM_HIZ,
  SM_HIZ_DOWN,
  SM_MASK,
  SM_SIM,
  SM_DEPTH,
  SM_CULL,
  SM_COUNT,
};

/* Shader compilation is sliced over frames so that the progress bar keeps
 * moving: a frame starts no further compile after this time */
#define COMPILE_SLICE_NS UINT64_C(30000000)

/* Draw lists of one view: visible clusters, leaf clusters and draw arguments */
typedef struct {
  WGPUBuffer visible, leaf_visible, args;
  WGPUBindGroup geo, leaf;
} lists_t;

/* -------------------------------------------------------------------------- *
 * State
 * -------------------------------------------------------------------------- */

static struct {
  wgpu_context_t* wgpu_context;
  WGPUDevice device;
  WGPUQueue queue;
  bool has_subgroups;
  WGPUTextureUsage transient_usage;

  struct {
    load_stage_t stage;
    uint32_t step;
    float progress;
    const char* label;
    char text[48];
    bool has_failed;
  } loading;

  struct {
    uint8_t* buffer;
    size_t buffer_size;
    bool is_ready[2];
  } assets;

  builder_t builder; /* released after the upload */
  lamp_t lamps[LAMP_CAPACITY];
  uint32_t lamp_count;
  double emitters[MAX_EMITTERS][5];
  uint32_t emitter_count;
  float* fog; /* 8 floats per bank */
  uint32_t fog_count, fog_cap;
  float* heights; /* walkable area: highest solid surface per cell */
  int disc[DISC_CAPACITY][2];
  uint32_t disc_count;

  struct {
    range_t ranges[MESH_COUNT];
    uint32_t cluster_count, leaf_cluster_count, vertex_words, pv_count,
      leaf_count, face_count, wire_count, light_rows;
    uint64_t vertex_bytes, leaf_bytes;
    float* charts;
    float* points;
  } scene;

  struct {
    WGPUBuffer clusters, vertices, triangles, leaf_clusters, leaves, args_copy,
      falling, sim, frame, frame_refl, view, model, wires, fog, sky, sky_slots;
  } buffers;
  lists_t main_lists, side_lists;

  struct {
    WGPUTexture albedo, normal, ripple, noise, leaf, decal, light, ao, shadow,
      sky_a, sky_b, sky_tile, sky_small, hiz, occluders, mask, ground;
    WGPUTexture msaa, depth, scene, hdr, refl, refl_depth, bloom;
  } textures;

  struct {
    WGPUTextureView shadow, occluders, msaa, depth, scene, hdr, refl,
      refl_depth, bloom[BLOOM_LEVELS];
  } views;

  struct {
    WGPUSampler repeat, clamp, sky, shadow;
  } samplers;

  struct {
    WGPUBindGroupLayout frame, geo, leaf, read, model, view, depth_leaf, tex,
      tex2, post, depth_ms, depth_1s, cull, hiz, mask, raw, hiz_down, sim;
    WGPUBindGroupLayout gen, from, mip16, block, to, to3, sky, light;
    WGPUBindGroupLayout pos, bake, apply;
  } layouts;

  WGPUShaderModule modules[SM_COUNT];
  /* progress of the sliced compilation */
  struct {
    uint32_t ready, total;
    uint64_t deadline;
  } compile;
  struct {
    scene_pipes_t main[3]; /* MSAA with alpha to coverage, without, single */
    scene_pipes_t refl;
    air_pipes_t air[2]; /* multisampled, single sampled */
    WGPURenderPipeline resolved, down_first, down, up, composite;
    WGPURenderPipeline depth32[3], depth16[3]; /* culled, direct, leaves */
    WGPUComputePipeline cull_clusters, cull_leaves, hiz, hiz_down, mask, sim;
    WGPUComputePipeline texgen, normalgen, ripple, noise, mip, mip_srgb, mip16,
      bc7, bc5, bc6, light_rgb, light_ao, skygen;
  } pipelines;

  struct {
    WGPUBindGroup frame, refl_frame, depth_leaf, model, view, mask, cull_main,
      cull_side, hiz, mask_fill, sim, wire, fog, water, scene, composite, depth,
      down[BLOOM_LEVELS], up[BLOOM_LEVELS], hiz_down[HIZ_LEVELS - 1];
    WGPUBindGroup sky_march, sky_mips[SKY_MAX_LEVELS], sky_enc[SKY_MAX_LEVELS],
      sky_small[3];
  } groups;

  struct {
    WGPURenderBundle occluders, first, second, refl;
    int key; /* -1: record again */
  } bundles;

  /* Screen sized resources */
  struct {
    uint32_t width, height, refl_width, refl_height, samples;
  } screen;

  struct {
    uint32_t width, levels, own_levels, tile, flip;
    double next_time;
    struct {
      uint32_t w, h, row, words;
    } level[SKY_MAX_LEVELS];
    uint32_t data[(SKY_MAX_LEVELS + 1) * 64];
  } sky;

  /* Temporary resources of the light bake */
  struct {
    WGPUTexture atlas, acc, depth[2];
    WGPUTextureView atlas_view, acc_view, depth_view[2];
    WGPUBuffer points, charts, params, views, bakes, blocks, slots;
    WGPUBindGroup cull, bake, view, pos, apply_vertex, apply_leaf, light;
    WGPURenderPipeline sky, lamp, face, point;
    WGPUComputePipeline vertex_light, leaf_light;
  } bake;

  /* Temporary resources of the material generator */
  struct {
    WGPUTexture color, normal;
    WGPUBuffer slots, out[2], layer;
    WGPUBindGroup gen, to_normal, mip_color[MATERIAL_LEVELS],
      mip_normal[MATERIAL_LEVELS], enc_color[MATERIAL_LEVELS],
      enc_normal[MATERIAL_LEVELS];
    struct {
      uint32_t blocks, row, offset;
    } level[MATERIAL_LEVELS];
  } materials;

  camera_t camera;
  frame_uniform_t frame_data, refl_data;
  view_uniform_t view_data[2];
  sim_uniform_t sim_data;
  float walker_model[16];

  struct {
    double x, y, z, fx, fy, fz, fade, beam;
  } cam;

  struct {
    double x, y, z, eye_y, yaw, pitch;
  } player;

  struct {
    game_mode_t mode;
    double demo_time, end_time, sim_time;
    double end_from[6];
    double hint_until, toast_until;
    double end_alpha, hint_alpha, toast_alpha;
    bool is_end_shown;
    uint64_t last_ns;
    char toast[96];
  } game;

  quality_level_t quality;
  bool quality_changed;
  bool on[FEATURE_COUNT];

  struct {
    uint8_t keys[KEY_NUM];
    bool is_captured, is_looking, was_down;
    float last_x, last_y;
  } input;

  bool is_gui_visible;
} state = {
  .bundles.key      = -1,
  .quality          = QUALITY_ULTRA,
  .compile.deadline = UINT64_MAX, /* on demand: not sliced */
};

/* -------------------------------------------------------------------------- *
 * Math and seeded noise
 *
 * The world is generated in double precision with the exact arithmetic of the
 * JavaScript original (including V8's Math.hypot and the call order of the
 * random generators), so that the geometry matches it. Fast-math would reorder
 * sums and change cluster normal cones and lightmap packing.
 * -------------------------------------------------------------------------- */

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("no-fast-math")
#elif (defined(__clang__) && !defined(__wasm__)) || defined(_MSC_VER)
#pragma float_control(precise, on) /* the wasm build has no fast-math */
#endif

static double clampd(double v, double lo, double hi)
{
  return v < lo ? lo : (v > hi ? hi : v);
}

static double lerpd(double a, double b, double t)
{
  return a + (b - a) * t;
}

static double smoothd(double t)
{
  return t * t * (3 - 2 * t);
}

/* Math.round rounds half up */
static double js_round(double v)
{
  return floor(v + 0.5);
}

/* V8's Math.hypot (scaled Kahan sum). volatile keeps -ffast-math from removing
 * the compensation. */
static double hypot_js(const double* values, int n)
{
  double max = 0;
  for (int i = 0; i < n; ++i) {
    max = fmax(max, fabs(values[i]));
  }
  if (max == 0) {
    return 0;
  }
  double sum = 0, compensation = 0;
  for (int i = 0; i < n; ++i) {
    const double v              = fabs(values[i]) / max;
    const double summand        = v * v - compensation;
    volatile double preliminary = sum + summand;
    volatile double recovered   = preliminary - sum;
    compensation                = recovered - summand;
    sum                         = preliminary;
  }
  return sqrt(sum) * max;
}

static double hypot2d(double x, double z)
{
  return hypot_js((const double[2]){x, z}, 2);
}

static double hypot3d(double x, double y, double z)
{
  return hypot_js((const double[3]){x, y, z}, 3);
}

static v3_t v3(double x, double y, double z)
{
  return (v3_t){x, y, z};
}

static v3_t add3(v3_t a, v3_t b)
{
  return v3(a.x + b.x, a.y + b.y, a.z + b.z);
}

static v3_t sub3(v3_t a, v3_t b)
{
  return v3(a.x - b.x, a.y - b.y, a.z - b.z);
}

static v3_t mul3(v3_t a, double s)
{
  return v3(a.x * s, a.y * s, a.z * s);
}

static double dot3(v3_t a, v3_t b)
{
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

static v3_t cross3(v3_t a, v3_t b)
{
  return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z,
            a.x * b.y - a.y * b.x);
}

static double len3(v3_t a)
{
  return hypot3d(a.x, a.y, a.z);
}

static v3_t norm3(v3_t a)
{
  double l = len3(a);
  if (l == 0.0) {
    l = 1.0;
  }
  return v3(a.x / l, a.y / l, a.z / l);
}

static v3_t lerp3(v3_t a, v3_t b, double t)
{
  return v3(lerpd(a.x, b.x, t), lerpd(a.y, b.y, t), lerpd(a.z, b.z, t));
}

/* mulberry32 */
typedef struct {
  uint32_t s;
} rng_t;

static double rng(rng_t* r)
{
  r->s += 0x6D2B79F5u;
  uint32_t t = (r->s ^ (r->s >> 15)) * (1u | r->s);
  t          = (t + (t ^ (t >> 7)) * (61u | t)) ^ t;
  return (double)(t ^ (t >> 14)) / 4294967296.0;
}

static double hash3(double x, double y, double z)
{
  uint32_t h = ((uint32_t)(int32_t)x * 374761393u)
               ^ ((uint32_t)(int32_t)y * 668265263u)
               ^ ((uint32_t)(int32_t)z * 1274126177u);
  h          = (h ^ (h >> 13)) * 1103515245u;
  return (double)(h ^ (h >> 16)) / 4294967296.0;
}

static double noise3(double x, double y, double z)
{
  const double ix = floor(x), iy = floor(y), iz = floor(z);
  const double fx = smoothd(x - ix), fy = smoothd(y - iy), fz = smoothd(z - iz);
  return lerpd(
    lerpd(lerpd(hash3(ix, iy, iz), hash3(ix + 1, iy, iz), fx),
          lerpd(hash3(ix, iy + 1, iz), hash3(ix + 1, iy + 1, iz), fx), fy),
    lerpd(lerpd(hash3(ix, iy, iz + 1), hash3(ix + 1, iy, iz + 1), fx),
          lerpd(hash3(ix, iy + 1, iz + 1), hash3(ix + 1, iy + 1, iz + 1), fx),
          fy),
    fz);
}

static double fbm3(double x, double y, double z, int octaves)
{
  double a = 0.5, s = 0;
  for (int i = 0; i < octaves; ++i) {
    s += a * noise3(x, y, z);
    x *= 2.03;
    y *= 2.03;
    z *= 2.03;
    a *= 0.5;
  }
  return s;
}

/* -------------------------------------------------------------------------- *
 * Memory
 * -------------------------------------------------------------------------- */

static void* checked_malloc(size_t size)
{
  void* p = malloc(size ? size : 1);
  if (!p) {
    fprintf(stderr, "Out of memory (%zu bytes)\n", size);
    exit(EXIT_FAILURE);
  }
  return p;
}

/* Grows a dynamic array to hold at least needed elements */
static void* array_reserve(void* data, uint32_t* capacity, uint32_t needed,
                           size_t element_size)
{
  if (needed <= *capacity) {
    return data;
  }
  uint32_t cap = *capacity ? *capacity : 64;
  while (cap < needed) {
    cap += cap / 2 + 1;
  }
  void* p = realloc(data, (size_t)cap * element_size);
  if (!p) {
    fprintf(stderr, "Out of memory\n");
    exit(EXIT_FAILURE);
  }
  *capacity = cap;
  return p;
}

#define RESERVE(array, capacity, needed)                                       \
  array_reserve(array, &(capacity), needed, sizeof(*(array)))

/* Stable merge sort of 32-bit items (JavaScript's sort is stable) */
typedef int (*compare_fn)(const void* ctx, uint32_t a, uint32_t b);

static void merge_sort(uint32_t* items, uint32_t n, compare_fn compare,
                       const void* ctx)
{
  uint32_t* tmp = (uint32_t*)checked_malloc((size_t)n * sizeof(uint32_t));
  for (uint32_t width = 1; width < n; width *= 2) {
    for (uint32_t lo = 0; lo < n; lo += 2 * width) {
      const uint32_t mid = MIN(lo + width, n), hi = MIN(lo + 2 * width, n);
      uint32_t a = lo, b = mid, out = lo;
      while (a < mid && b < hi) {
        tmp[out++]
          = compare(ctx, items[b], items[a]) < 0 ? items[b++] : items[a++];
      }
      while (a < mid) {
        tmp[out++] = items[a++];
      }
      while (b < hi) {
        tmp[out++] = items[b++];
      }
    }
    memcpy(items, tmp, (size_t)n * sizeof(uint32_t));
  }
  free(tmp);
}

/* -------------------------------------------------------------------------- *
 * Geometry builder
 * -------------------------------------------------------------------------- */

typedef struct {
  double cy, sy, cp, sp, cr, sr;
} rot_t;

static rot_t rotator(double yaw, double pitch, double roll)
{
  return (rot_t){cos(yaw),   sin(yaw),  cos(pitch),
                 sin(pitch), cos(roll), sin(roll)};
}

static v3_t rot_apply(const rot_t* r, v3_t v)
{
  double x = v.x, y = v.y, z = v.z;
  const double x1 = r->cr * x - r->sr * y, y1 = r->sr * x + r->cr * y;
  x               = x1;
  y               = y1;
  const double y2 = r->cp * y - r->sp * z, z2 = r->sp * y + r->cp * z;
  y               = y2;
  z               = z2;
  const double x3 = r->cy * x + r->sy * z, z3 = -r->sy * x + r->cy * z;
  return v3(x3, y, z3);
}

static uint32_t mesh_vert(builder_t* b, int mesh, v3_t p, v3_t n, double u,
                          double v, int mat, uint8_t flags, double tint)
{
  mesh_t* m               = &b->meshes[mesh];
  m->verts                = RESERVE(m->verts, m->vert_cap, m->vert_count + 1);
  m->verts[m->vert_count] = (vertex_t){
    .p     = {p.x, p.y, p.z},
    .n     = {n.x, n.y, n.z},
    .u     = u,
    .v     = v,
    .tint  = tint,
    .mat   = (uint8_t)mat,
    .flags = flags,
  };
  return m->vert_count++;
}

static void mesh_tri(builder_t* b, int mesh, uint32_t i0, uint32_t i1,
                     uint32_t i2)
{
  mesh_t* m              = &b->meshes[mesh];
  m->idx                 = RESERVE(m->idx, m->idx_cap, m->idx_count + 3);
  m->idx[m->idx_count++] = i0;
  m->idx[m->idx_count++] = i1;
  m->idx[m->idx_count++] = i2;
}

static void push_pv(builder_t* b, int mesh, uint32_t id)
{
  b->pv                = RESERVE(b->pv, b->pv_cap, b->pv_count + 1);
  b->pv[b->pv_count++] = (pv_t){(uint32_t)mesh, id};
}

static void add_solid(builder_t* b, const v2_t* poly, uint32_t n, double y0,
                      double y1)
{
  if (b->is_dry_run) {
    return;
  }
  b->solids  = RESERVE(b->solids, b->solid_cap, b->solid_count + 1);
  solid_t* s = &b->solids[b->solid_count++];
  s->n       = MIN(n, MAX_POLY);
  s->y0      = y0;
  s->y1      = y1;
  memcpy(s->poly, poly, s->n * sizeof(v2_t));
}

static void collide(builder_t* b, double x0, double x1, double z0, double z1,
                    double y0, double y1)
{
  const v2_t p[4] = {{x0, z0}, {x1, z0}, {x1, z1}, {x0, z1}};
  add_solid(b, p, 4, y0, y1);
}

/* Ear clipping: triangles of a simple counter-clockwise polygon */
static uint32_t triangulate(const double (*p)[2], uint32_t n,
                            uint32_t (*out)[3])
{
#define TRI_AREA(a, b, c)                                                      \
  ((p[b][0] - p[a][0]) * (p[c][1] - p[a][1])                                   \
   - (p[b][1] - p[a][1]) * (p[c][0] - p[a][0]))
  uint32_t idx[MAX_POLY];
  uint32_t count = n, tris = 0, guard = 0;
  for (uint32_t i = 0; i < n; ++i) {
    idx[i] = i;
  }
  while (count > 3 && guard++ < 2000) {
    int cut = -1;
    for (uint32_t i = 0; i < count && cut < 0; ++i) {
      const uint32_t a = idx[(i + count - 1) % count], b = idx[i],
                     c = idx[(i + 1) % count];
      if (TRI_AREA(a, b, c) <= 1e-9) {
        continue;
      }
      bool inside = false;
      for (uint32_t k = 0; k < count && !inside; ++k) {
        const uint32_t q = idx[k];
        inside           = q != a && q != b && q != c && TRI_AREA(a, b, q) >= 0
                           && TRI_AREA(b, c, q) >= 0 && TRI_AREA(c, a, q) >= 0;
      }
      if (!inside) {
        cut = (int)i;
      }
    }
    if (cut < 0) {
      cut = 0;
    }
    out[tris][0] = idx[((uint32_t)cut + count - 1) % count];
    out[tris][1] = idx[cut];
    out[tris][2] = idx[((uint32_t)cut + 1) % count];
    ++tris;
    memmove(&idx[cut], &idx[cut + 1],
            (count - (uint32_t)cut - 1) * sizeof(uint32_t));
    --count;
  }
  memcpy(out[tris], idx, 3 * sizeof(uint32_t));
  return tris + 1;
#undef TRI_AREA
}

static double area2(const v2_t* p, uint32_t n)
{
  double s = 0;
  for (uint32_t i = 0; i < n; ++i) {
    const v2_t q = p[(i + 1) % n];
    s += p[i].x * q.z - q.x * p[i].z;
  }
  return s / 2;
}

/* Planar polygon (counter-clockwise from the front; a normal and u axis are
 * needed when it is concave). Gets its own lightmap rectangle unless far. */
static void poly(builder_t* b, const v3_t* pts, uint32_t count, int mat,
                 const opt_t* o)
{
  if (b->is_dry_run) {
    return;
  }
  const v3_t n
    = o->n ? *o->n :
             norm3(cross3(sub3(pts[1], pts[0]), sub3(pts[count - 1], pts[0])));
  const v3_t t        = o->t ? *o->t : norm3(sub3(pts[1], pts[0]));
  const v3_t bt       = cross3(n, t);
  const uint8_t flags = o->far ? VF_FAR : 0;
  const double tint   = o->tint != 0 ? o->tint : 0.5;
  double st[MAX_POLY][2];
  double u0 = 1e9, u1 = -1e9, v0 = 1e9, v1 = -1e9;
  for (uint32_t i = 0; i < count; ++i) {
    const double u = dot3(pts[i], t), v = dot3(pts[i], bt);
    u0       = fmin(u0, u);
    u1       = fmax(u1, u);
    v0       = fmin(v0, v);
    v1       = fmax(v1, v);
    st[i][0] = u;
    st[i][1] = v;
  }
  const uint32_t first = b->meshes[o->mesh].vert_count;
  for (uint32_t i = 0; i < count; ++i) {
    mesh_vert(b, o->mesh, pts[i], n, o->uv ? o->uv[i][0] : st[i][0],
              o->uv ? o->uv[i][1] : st[i][1], mat, flags, tint);
  }
  uint32_t tris[MAX_POLY][3];
  const bool ears = !(count < 5 && !o->n);
  if (ears) {
    triangulate((const double (*)[2])st, count, tris);
  }
  for (uint32_t i = 1; i + 1 < count; ++i) {
    const uint32_t a  = ears ? tris[i - 1][0] : 0,
                   bb = ears ? tris[i - 1][1] : i,
                   c  = ears ? tris[i - 1][2] : i + 1;
    mesh_tri(b, o->mesh, first + a, first + bb, first + c);
  }
  if (!o->far && !o->no_lm) {
    b->st = RESERVE(b->st, b->st_cap, b->st_count + count);
    for (uint32_t i = 0; i < count; ++i) {
      const double du = u1 - u0, dv = v1 - v0;
      b->st[b->st_count + i][0] = (st[i][0] - u0) / (du != 0 ? du : 1);
      b->st[b->st_count + i][1] = (st[i][1] - v0) / (dv != 0 ? dv : 1);
    }
    const double scale = o->lm_scale != 0 ? o->lm_scale : 1;
    b->faces           = RESERVE(b->faces, b->face_cap, b->face_count + 1);
    b->faces[b->face_count++] = (face_t){
      .first    = first,
      .st_first = b->st_count,
      .mesh     = (uint8_t)o->mesh,
      .n        = (uint8_t)count,
      .w        = (u1 - u0) * scale,
      .h        = (v1 - v0) * scale,
    };
    b->st_count += count;
  }
}

/* Polygon footprint raised from y0 to y1; lean shifts it sideways per metre of
 * height */
static void prism(builder_t* b, const v2_t* footprint, uint32_t n, double y0,
                  double y1, int mat, const opt_t* o)
{
  v2_t p[MAX_POLY];
  /* clockwise in x, z = outward walls */
  const bool flip = area2(footprint, n) > 0;
  for (uint32_t i = 0; i < n; ++i) {
    p[i] = footprint[flip ? n - 1 - i : i];
  }
  const double lx = o->lean[0], lz = o->lean[1];
#define PRISM_AT(q, y) v3((q).x + lx * (y), (y), (q).z + lz * (y))
  for (uint32_t i = 0; i < n; ++i) {
    const v2_t a = p[i], c = p[(i + 1) % n];
    const v3_t wall[4]
      = {PRISM_AT(a, y0), PRISM_AT(c, y0), PRISM_AT(c, y1), PRISM_AT(a, y1)};
    poly(b, wall, 4, mat, o);
  }
  v3_t cap[MAX_POLY];
  for (uint32_t i = 0; i < n; ++i) {
    cap[i] = PRISM_AT(p[i], y1);
  }
  const v3_t up = {0, 1, 0}, down = {0, -1, 0}, x_axis = {1, 0, 0};
  opt_t top    = *o;
  top.n        = &up;
  top.t        = o->t ? o->t : &x_axis;
  top.lm_scale = o->top_scale != 0 ? o->top_scale : o->lm_scale;
  poly(b, cap, n, o->top ? o->top - 1 : mat, &top);
  if (o->under) {
    for (uint32_t i = 0; i < n; ++i) {
      cap[i] = PRISM_AT(p[n - 1 - i], y0);
    }
    opt_t bottom = *o;
    bottom.n     = &down;
    bottom.t     = &x_axis;
    poly(b, cap, n, mat, &bottom);
  }
  if (!o->no_solid) {
    add_solid(b, p, n, y0, y1);
  }
#undef PRISM_AT
}

/* Convex solid between a bottom and a top outline with the same number of
 * corners */
static void loft(builder_t* b, const v3_t* bottom, const v3_t* top, uint32_t n,
                 int mat, const opt_t* o)
{
  v2_t outline[MAX_POLY];
  for (uint32_t i = 0; i < n; ++i) {
    outline[i] = (v2_t){top[i].x, top[i].z};
  }
  const bool flip = area2(outline, n) > 0;
  v3_t q[MAX_POLY], r[MAX_POLY];
  for (uint32_t i = 0; i < n; ++i) {
    q[i] = top[flip ? n - 1 - i : i];
    r[i] = bottom[flip ? n - 1 - i : i];
  }
  for (uint32_t i = 0; i < n; ++i) {
    const uint32_t j = (i + 1) % n;
    poly(b, (const v3_t[3]){r[i], r[j], q[j]}, 3, mat, o);
    poly(b, (const v3_t[3]){r[i], q[j], q[i]}, 3, mat, o);
  }
  for (uint32_t i = 1; i + 1 < n; ++i) {
    poly(b, (const v3_t[3]){q[0], q[i], q[i + 1]}, 3, o->top ? o->top - 1 : mat,
         o);
  }
}

/* Outline [a, b] in the plane (X, Y) at o, extruded by l along Z */
static void extrude(builder_t* b, const v2_t* outline, uint32_t n, v3_t origin,
                    v3_t x, v3_t y, v3_t z, double l, int mat, const opt_t* o)
{
  v2_t p[MAX_POLY];
  const bool flip = area2(outline, n) < 0;
  for (uint32_t i = 0; i < n; ++i) {
    p[i] = outline[flip ? n - 1 - i : i];
  }
#define EXTRUDE_AT(q, d)                                                       \
  add3(add3(origin, add3(mul3(x, (q).x), mul3(y, (q).z))), mul3(z, (d)))
  const bool right = dot3(cross3(x, y), z) > 0;
  v3_t face[MAX_POLY], tmp[MAX_POLY];
  for (uint32_t i = 0; i < n; ++i) {
    const v2_t a = p[i], c = p[(i + 1) % n];
    const v3_t side[4] = {EXTRUDE_AT(a, 0), EXTRUDE_AT(c, 0), EXTRUDE_AT(c, l),
                          EXTRUDE_AT(a, l)};
    for (uint32_t k = 0; k < 4; ++k) {
      face[k] = side[right ? k : 3 - k];
    }
    poly(b, face, 4, mat, o);
  }
  const v3_t back = mul3(z, -1);
  for (int cap = 0; cap < 2; ++cap) {
    for (uint32_t i = 0; i < n; ++i) {
      tmp[i] = cap == 0 ? EXTRUDE_AT(p[i], l) : EXTRUDE_AT(p[n - 1 - i], 0);
    }
    for (uint32_t i = 0; i < n; ++i) {
      face[i] = tmp[right ? i : n - 1 - i];
    }
    opt_t q = *o;
    q.n     = cap == 0 ? &z : &back;
    q.t     = &x;
    poly(b, face, n, mat, &q);
  }
#undef EXTRUDE_AT
}

/* Flight of steps from the bottom edge line to the top edge line, solid down to
 * y0 */
static void steps(builder_t* b, const v2_t bottom[2], const v2_t top[2],
                  double y_from, double y_to, int n, const v2_t back[2],
                  double y0, int mat, const opt_t* o)
{
  for (int i = 0; i < n; ++i) {
    const double t  = (double)i / n;
    const v2_t p[4] = {
      {lerpd(bottom[0].x, top[0].x, t), lerpd(bottom[0].z, top[0].z, t)},
      {lerpd(bottom[1].x, top[1].x, t), lerpd(bottom[1].z, top[1].z, t)},
      back[1],
      back[0],
    };
    prism(b, p, 4, i ? y_from + (y_to - y_from) * i / n - 0.02 : y0,
          y_from + (y_to - y_from) * (i + 1) / n, mat, o);
  }
}

/* Box from centre and size; rot = yaw, pitch, roll, or axes = x and up axis */
static void obox(builder_t* b, v3_t c, v3_t size, int mat, const opt_t* o)
{
  static const int8_t faces[6][4][3] = {
    {{1, -1, 1}, {1, -1, -1}, {1, 1, -1}, {1, 1, 1}},     /* +x */
    {{-1, -1, -1}, {-1, -1, 1}, {-1, 1, 1}, {-1, 1, -1}}, /* -x */
    {{-1, 1, 1}, {1, 1, 1}, {1, 1, -1}, {-1, 1, -1}},     /* +y */
    {{-1, -1, -1}, {1, -1, -1}, {1, -1, 1}, {-1, -1, 1}}, /* -y */
    {{-1, -1, 1}, {1, -1, 1}, {1, 1, 1}, {-1, 1, 1}},     /* +z */
    {{1, -1, -1}, {-1, -1, -1}, {-1, 1, -1}, {1, 1, -1}}, /* -z */
  };
  const v3_t z = o->axes ? cross3(o->axes[0], o->axes[1]) : (v3_t){0, 0, 0};
  const rot_t r
    = o->rot ? rotator(o->rot[0], o->rot[1], o->rot[2]) : (rot_t){0};
  v3_t corners[8];
  for (int k = 0; k < 8; ++k) {
    const v3_t v
      = v3(((k & 1) ? 1 : -1) * size.x / 2, ((k & 2) ? 1 : -1) * size.y / 2,
           ((k & 4) ? 1 : -1) * size.z / 2);
    v3_t q = v;
    if (o->axes) {
      q = add3(add3(mul3(o->axes[0], v.x), mul3(o->axes[1], v.y)),
               mul3(z, v.z));
    }
    else if (o->rot) {
      q = rot_apply(&r, v);
    }
    corners[k] = add3(c, q);
  }
  const uint32_t skip
    = o->skip ? o->skip :
                (c.y - size.y / 2 <= 0.05 && !o->rot && !o->axes ? SKIP_NY : 0);
  for (int f = 0; f < 6; ++f) {
    if (skip & (1u << f)) {
      continue;
    }
    v3_t p[4];
    for (int k = 0; k < 4; ++k) {
      p[k] = corners[(faces[f][k][0] > 0 ? 1 : 0) | (faces[f][k][1] > 0 ? 2 : 0)
                     | (faces[f][k][2] > 0 ? 4 : 0)];
    }
    opt_t face = *o;
    if (f == 2 && o->top_scale != 0) {
      face.lm_scale = o->top_scale;
    }
    poly(b, p, 4, f == 2 && o->top ? o->top - 1 : mat, &face);
  }
  if (o->solid) {
    const v2_t p[4] = {
      {corners[0].x, corners[0].z},
      {corners[1].x, corners[1].z},
      {corners[5].x, corners[5].z},
      {corners[4].x, corners[4].z},
    };
    add_solid(b, p, 4, c.y - size.y / 2, c.y + size.y / 2);
  }
}

/* Axis-aligned box from bounds; solid by default */
static void box(builder_t* b, double x0, double x1, double y0, double y1,
                double z0, double z1, int mat, const opt_t* o)
{
  opt_t q = *o;
  q.solid = true;
  obox(b, v3((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2),
       v3(x1 - x0, y1 - y0, z1 - z0), mat, &q);
}

/* Swept circle along a polyline; lit per vertex */
static void tube(builder_t* b, const v3_t* pts, const double* radii, uint32_t n,
                 uint32_t sides, int mat, const opt_t* o)
{
  if (b->is_dry_run) {
    return;
  }
  const uint8_t flags
    = (uint8_t)((o->far ? VF_FAR : VF_PV) | (o->no_tri ? 0 : VF_TRI));
  const double tint   = o->tint != 0 ? o->tint : 0.5;
  const uint32_t base = b->meshes[o->mesh].vert_count;
  v3_t prev_n         = {0, 0, 0};
  double len          = 0;
  for (uint32_t i = 0; i < n; ++i) {
    const v3_t d  = norm3(sub3(pts[MIN(i + 1, n - 1)], pts[i ? i - 1 : 0]));
    v3_t nn       = i ? sub3(prev_n, mul3(d, dot3(prev_n, d))) :
                        cross3(d, fabs(d.y) < 0.9 ? v3(0, 1, 0) : v3(1, 0, 0));
    nn            = norm3(nn);
    prev_n        = nn;
    const v3_t bb = cross3(d, nn);
    if (i) {
      len += len3(sub3(pts[i], pts[i - 1]));
    }
    for (uint32_t s = 0; s <= sides; ++s) {
      const double a    = (double)s / sides * TAU_D;
      const v3_t r      = add3(mul3(nn, cos(a)), mul3(bb, sin(a)));
      const uint32_t id = mesh_vert(b, o->mesh, add3(pts[i], mul3(r, radii[i])),
                                    r, (double)s / sides * TAU_D * radii[0],
                                    len, mat, flags, tint);
      if (!o->far) {
        push_pv(b, o->mesh, id);
      }
    }
  }
  for (uint32_t i = 0; i + 1 < n; ++i) {
    for (uint32_t s = 0; s < sides; ++s) {
      const uint32_t a = base + i * (sides + 1) + s, c = a + sides + 2,
                     d = a + sides + 1;
      mesh_tri(b, o->mesh, a, a + 1, c);
      mesh_tri(b, o->mesh, a, c, d);
    }
  }
  if (!o->no_cap) {
    const uint32_t last = n - 1;
    const v3_t cn       = norm3(sub3(pts[last], pts[last - 1]));
    const uint32_t centre
      = mesh_vert(b, o->mesh, pts[last], cn, 0, len, mat, flags, tint);
    if (!o->far) {
      push_pv(b, o->mesh, centre);
    }
    for (uint32_t s = 0; s < sides; ++s) {
      const uint32_t ring = base + last * (sides + 1) + s;
      mesh_tri(b, o->mesh, ring, ring + 1, centre);
    }
  }
}

static void cyl(builder_t* b, double x, double z, double y0, double y1,
                double r0, double r1, int mat, uint32_t sides, const opt_t* o)
{
  opt_t q               = *o;
  q.no_tri              = true;
  const v3_t pts[2]     = {{x, y0, z}, {x, y1, z}};
  const double radii[2] = {r0, r1};
  tube(b, pts, radii, 2, sides, mat, &q);
}

/* -------- displaced icosphere */

typedef struct {
  uint32_t key, value;
} mid_slot_t;

#define ROCK_MAX_VERTS 10242u
#define ROCK_MAX_FACES 20480u
#define MID_SLOTS 65536u

static uint32_t rock_midpoint(mid_slot_t* cache, v3_t* p, uint32_t* count,
                              uint32_t a, uint32_t c)
{
  const uint32_t key = (a < c ? a * 65536u + c : c * 65536u + a) + 1u;
  uint32_t slot      = (key * 2654435761u) >> 16;
  while (cache[slot].key && cache[slot].key != key) {
    slot = (slot + 1) % MID_SLOTS;
  }
  if (!cache[slot].key) {
    cache[slot].key   = key;
    cache[slot].value = *count;
    p[(*count)++]     = norm3(add3(p[a], p[c]));
  }
  return cache[slot].value;
}

static void rock(builder_t* b, v3_t c, v3_t radii, double seed, int mat,
                 int detail, const opt_t* o)
{
  const double t          = (1 + sqrt(5)) / 2;
  const double ico[12][3] = {{-1, t, 0}, {1, t, 0}, {-1, -t, 0}, {1, -t, 0},
                             {0, -1, t}, {0, 1, t}, {0, -1, -t}, {0, 1, -t},
                             {t, 0, -1}, {t, 0, 1}, {-t, 0, -1}, {-t, 0, 1}};
  static const uint32_t ico_faces[20][3]
    = {{0, 11, 5}, {0, 5, 1},  {0, 1, 7},   {0, 7, 10}, {0, 10, 11},
       {1, 5, 9},  {5, 11, 4}, {11, 10, 2}, {10, 7, 6}, {7, 1, 8},
       {3, 9, 4},  {3, 4, 2},  {3, 2, 6},   {3, 6, 8},  {3, 8, 9},
       {4, 9, 5},  {2, 4, 11}, {6, 2, 10},  {8, 6, 7},  {9, 8, 1}};
  v3_t* p = (v3_t*)checked_malloc(ROCK_MAX_VERTS * sizeof(v3_t));
  uint32_t (*f)[3]
    = (uint32_t (*)[3])checked_malloc(ROCK_MAX_FACES * sizeof(*f));
  uint32_t (*next)[3]
    = (uint32_t (*)[3])checked_malloc(ROCK_MAX_FACES * sizeof(*next));
  mid_slot_t* cache
    = (mid_slot_t*)checked_malloc(MID_SLOTS * sizeof(mid_slot_t));
  uint32_t vert_count = 12, face_count = 20;
  for (int i = 0; i < 12; ++i) {
    p[i] = norm3(v3(ico[i][0], ico[i][1], ico[i][2]));
  }
  memcpy(f, ico_faces, sizeof(ico_faces));
  for (int d = 0; d < detail; ++d) {
    memset(cache, 0, MID_SLOTS * sizeof(mid_slot_t));
    uint32_t n = 0;
    for (uint32_t i = 0; i < face_count; ++i) {
      const uint32_t a = f[i][0], bb = f[i][1], cc = f[i][2];
      const uint32_t ab = rock_midpoint(cache, p, &vert_count, a, bb),
                     bc = rock_midpoint(cache, p, &vert_count, bb, cc),
                     ca = rock_midpoint(cache, p, &vert_count, cc, a);
      const uint32_t quad[4][3]
        = {{a, ab, ca}, {bb, bc, ab}, {cc, ca, bc}, {ab, bc, ca}};
      memcpy(next[n], quad, sizeof(quad));
      n += 4;
    }
    face_count = n;
    memcpy(f, next, (size_t)n * sizeof(*f));
  }
  free(cache);
  free(next);

  const double s = seed * 17.31;
  /* fracture planes cut flat faces into the lumpy base shape */
  rng_t rr = {(uint32_t)floor(fabs(seed) * 1000) + 3u};
  v3_t plane_n[13];
  double plane_d[13];
  for (int i = 0; i < 13; ++i) {
    const double nx = rng(&rr) - 0.5;
    const double ny = rng(&rr) - 0.5;
    const double nz = rng(&rr) - 0.5;
    plane_n[i]      = norm3(v3(nx, ny, nz));
    plane_d[i]      = 0.5 + rng(&rr) * 0.34;
  }
  v3_t* pos = (v3_t*)checked_malloc((size_t)vert_count * sizeof(v3_t));
  v3_t* nrm = (v3_t*)checked_malloc((size_t)vert_count * sizeof(v3_t));
  for (uint32_t v = 0; v < vert_count; ++v) {
    const v3_t u = p[v];
    double k     = 0.62 + 0.75 * fbm3(u.x * 1.6 + s, u.y * 1.6, u.z * 1.6, 3);
    const double ridge
      = fabs(noise3(u.x * 2.7 + s, u.y * 2.7, u.z * 2.7) - 0.5);
    k += 0.3 * ridge
         + 0.16 * fabs(noise3(u.x * 5.1 + s, u.y * 6.3, u.z * 5.1 + s) - 0.5);
    v3_t q = mul3(u, k);
    for (int i = 0; i < 13; ++i) {
      const double e = dot3(q, plane_n[i]) - plane_d[i];
      if (e > 0) {
        q = sub3(q, mul3(plane_n[i], e * 0.94));
      }
    }
    const double rough
      = 1 + 0.17 * (fbm3(u.x * 6 + s, u.y * 8, u.z * 6, 4) - 0.47);
    pos[v] = v3(c.x + q.x * radii.x * rough * 1.12,
                c.y + q.y * radii.y * rough * 1.12,
                c.z + q.z * radii.z * rough * 1.12);
    nrm[v] = v3(0, 0, 0);
  }
  for (uint32_t i = 0; i < face_count; ++i) {
    const v3_t n = cross3(sub3(pos[f[i][1]], pos[f[i][0]]),
                          sub3(pos[f[i][2]], pos[f[i][0]]));
    for (int k = 0; k < 3; ++k) {
      nrm[f[i][k]] = add3(nrm[f[i][k]], n);
    }
  }
  const uint8_t flags = (uint8_t)((o->far ? VF_FAR : VF_PV) | VF_TRI);
  const double tint   = o->tint != 0 ? o->tint : 0.5;
  const uint32_t base = b->meshes[o->mesh].vert_count;
  for (uint32_t v = 0; v < vert_count; ++v) {
    const uint32_t id
      = mesh_vert(b, o->mesh, pos[v], norm3(nrm[v]), 0, 0, mat, flags, tint);
    if (!o->far) {
      push_pv(b, o->mesh, id);
    }
  }
  for (uint32_t i = 0; i < face_count; ++i) {
    mesh_tri(b, o->mesh, base + f[i][0], base + f[i][1], base + f[i][2]);
  }
  free(pos);
  free(nrm);
  free(p);
  free(f);
}

static void add_leaf(builder_t* b, v3_t p, double size, double yaw,
                     double tilt_x, double tilt_z, double seed, double sway)
{
  if (b->is_dry_run) {
    return;
  }
  /* quaternion = yaw * tilt */
  const double cy = cos(yaw / 2), sy = sin(yaw / 2);
  const double cx = cos(tilt_x / 2), sx = sin(tilt_x / 2), cz = cos(tilt_z / 2),
               sz = sin(tilt_z / 2);
  const double tx = sx * cz, ty = -sx * sz, tz = cx * sz, tw = cx * cz;
  b->leaves = RESERVE(b->leaves, b->leaf_cap, b->leaf_count + 1);
  b->leaves[b->leaf_count++] = (leaf_t){
    .p    = {p.x, p.y, p.z},
    .size = size,
    .seed = seed,
    .sway = sway,
    .q    = {cy * tx + sy * tz, cy * ty + sy * tw, cy * tz - sy * tx,
             cy * tw - sy * ty},
  };
}

/* -------- tree with a leading stem: limbs leave the trunk in a spiral, curve
 * upwards and carry branches and twigs the same way */

typedef struct {
  v3_t p;
  double w;
} tip_t;

typedef struct {
  builder_t* b;
  rng_t r;
  tip_t* tips;
  uint32_t tip_count, tip_cap;
  uint32_t max_depth, limbs, leaves;
  double crown, fork;
} tree_ctx_t;

static v3_t tree_jitter(tree_ctx_t* t, double k)
{
  const double x = (rng(&t->r) - 0.5) * k;
  const double y = (rng(&t->r) - 0.5) * k;
  const double z = (rng(&t->r) - 0.5) * k;
  return v3(x, y, z);
}

static void tree_stem(tree_ctx_t* t, v3_t p, v3_t dir, double len, double rad,
                      uint32_t depth)
{
  static const uint32_t segs[5]  = {10, 7, 5, 4, 3};
  static const uint32_t sides[5] = {14, 8, 5, 3, 3};
  const uint32_t n               = segs[depth];
  v3_t pts[11], dirs[11];
  double radii[11];
  pts[0]   = p;
  radii[0] = depth ? rad : rad * 1.55;
  dirs[0]  = dir;
  const v3_t bend
    = mul3(norm3(tree_jitter(t, 1)), depth > 1 ? 0.26 : (depth ? 0.17 : 0.09));
  const double rise = depth == 0 ? 0.05 : (depth == 1 ? 0.12 : 0.07);
  v3_t d = dir, q = p;
  for (uint32_t i = 1; i <= n; ++i) {
    d = norm3(
      add3(add3(add3(d, bend),
                tree_jitter(t, depth > 1 ? 0.34 : (depth ? 0.24 : 0.13))),
           v3(0, rise, 0)));
    q        = add3(q, mul3(d, len / n));
    pts[i]   = q;
    dirs[i]  = d;
    radii[i] = fmax(rad * (1 - 0.86 * pow((double)i / n, 0.9)), 0.009);
  }
  if (depth == 0) {
    radii[1] = fmax(radii[1], rad * 0.98);
  }
  tube(t->b, pts, radii, n + 1, sides[depth], M_BARK, &(opt_t){.no_cap = true});
  if (depth >= 2) {
    for (uint32_t i = 1; i <= n; ++i) {
      t->tips = RESERVE(t->tips, t->tip_cap, t->tip_count + 1);
      t->tips[t->tip_count++]
        = (tip_t){pts[i], depth == t->max_depth ? 1 : 0.35};
    }
  }
  if (depth >= t->max_depth) {
    return;
  }
  const uint32_t kids_per_depth[4]
    = {t->limbs, t->leaves ? 8u : 7u, t->leaves ? 6u : 5u, 3u};
  const uint32_t kids = kids_per_depth[depth];
  const double from   = depth == 0 ? t->fork : 0.18;
  const double spin   = rng(&t->r) * TAU_D;
  for (uint32_t k = 0; k < kids; ++k) {
    const double tt  = from + (0.98 - from) * (k + rng(&t->r) * 0.6) / kids,
                 f   = tt * n;
    const uint32_t i = MIN(n - 1, (uint32_t)f);
    const v3_t at    = lerp3(pts[i], pts[i + 1], f - i);
    const v3_t axis  = dirs[i + 1],
               side  = norm3(
                 cross3(axis, fabs(axis.y) < 0.9 ? v3(0, 1, 0) : v3(1, 0, 0))),
               other = cross3(axis, side);
    const double az  = spin + k * 2.4 + (rng(&t->r) - 0.5) * 0.7;
    const double open
      = (depth == 0 ? lerpd(1.2, 0.35, tt) : 0.8) + (rng(&t->r) - 0.5) * 0.3;
    const v3_t out
      = add3(mul3(axis, cos(open)),
             mul3(add3(mul3(side, cos(az)), mul3(other, sin(az))), sin(open)));
    const double l = depth == 0 ? len * t->crown * 1.25 * (1.1 - 0.42 * tt) :
                                  len * (0.62 - 0.3 * tt);
    const double kid_len = l * (0.8 + rng(&t->r) * 0.4);
    tree_stem(t, at, norm3(out), kid_len,
              fmin(lerpd(radii[i], radii[i + 1], f - i) * 0.62,
                   rad * (depth ? 0.5 : 0.4)),
              depth + 1);
  }
}

/* o->top is the height above the ground. Returns the canopy centre, its radius
 * and its top for the falling-leaf emitters. */
static void grow_tree(builder_t* b, double x, double y, double z,
                      const tree_opt_t* o, double top, uint32_t leaves,
                      double out[5])
{
  tree_ctx_t t = {
    .b         = b,
    .r         = {o->seed},
    .max_depth = leaves ? 3u : 4u,
    .limbs     = o->limbs ? o->limbs : 12u,
    .leaves    = leaves,
    .crown     = o->crown != 0 ? o->crown : 0.46,
    .fork      = o->fork != 0 ? o->fork : 0.24,
  };
  tree_stem(&t, v3(x, y - 0.2, z), norm3(v3(o->lean[0], 1, o->lean[1])),
            top * 0.74, o->radius, 0);
  v3_t c       = {0, 0, 0};
  double max_r = 0, max_y = 0;
  for (uint32_t i = 0; i < t.tip_count; ++i) {
    const v3_t p = t.tips[i].p;
    c.x += p.x / t.tip_count;
    c.y += p.y / t.tip_count;
    c.z += p.z / t.tip_count;
    max_y = fmax(max_y, p.y);
  }
  for (uint32_t i = 0; i < t.tip_count; ++i) {
    max_r = fmax(max_r, hypot2d(t.tips[i].p.x - c.x, t.tips[i].p.z - c.z));
  }
  const uint32_t n = leaves;
  uint32_t placed = 0, guard = 0;
  while (placed < n && guard++ < n * 4) {
    const tip_t tip = t.tips[(uint32_t)(rng(&t.r) * t.tip_count)];
    if (rng(&t.r) > tip.w) {
      continue;
    }
    /* leaves hang in loose layers around twig points */
    const uint32_t clump = 2 + (uint32_t)(rng(&t.r) * 4);
    for (uint32_t i = 0; i < clump && placed < n; ++i, ++placed) {
      const double ex   = (rng(&t.r) - 0.5) * 0.5;
      const double ey   = (rng(&t.r) - 0.55) * 0.3;
      const double ez   = (rng(&t.r) - 0.5) * 0.5;
      const double size = 0.085 + rng(&t.r) * 0.06;
      const double yaw  = rng(&t.r) * TAU_D;
      const double tx   = 0.25 + (rng(&t.r) - 0.4) * 1.5;
      const double tz   = (rng(&t.r) - 0.5) * 1.5;
      const double seed = rng(&t.r);
      add_leaf(b, add3(tip.p, v3(ex, ey, ez)), size, yaw, tx, tz, seed, 1);
    }
  }
  collide(b, x - o->radius * 1.3, x + o->radius * 1.3, z - o->radius * 1.3,
          z + o->radius * 1.3, y, y + 3);
  free(t.tips);
  out[0] = c.x;
  out[1] = c.y;
  out[2] = c.z;
  out[3] = max_r * 0.7;
  out[4] = max_y;
}

static void tree(builder_t* b, double x, double y, double z,
                 const tree_opt_t* o, double out[5])
{
  /* a dry run finds the stem length that gives the requested height */
  double top    = o->top;
  b->is_dry_run = true;
  for (int i = 0; i < 2; ++i) {
    double probe[5];
    grow_tree(b, x, y, z, o, top, o->leaves ? 1 : 0, probe);
    top *= o->top / (probe[4] - y);
  }
  b->is_dry_run = false;
  grow_tree(b, x, y, z, o, top, o->leaves, out);
}

/* Dry shrub: arching shoots with small leaves strung along them */
static void bush(builder_t* b, double x, double y, double z, double size,
                 uint32_t seed, uint32_t leaves)
{
  rng_t r                = {seed};
  const uint32_t shoots  = 46;
  const double per_shoot = (double)leaves / shoots;
  for (uint32_t i = 0; i < shoots; ++i) {
    const double az    = rng(&r) * TAU_D;
    const double el    = 0.25 + rng(&r) * 1.15;
    const double l     = size * (0.55 + rng(&r) * 0.75);
    const double ox    = (rng(&r) - 0.5) * size * 0.9;
    const double oz    = (rng(&r) - 0.5) * size * 0.9;
    const double droop = 0.25 + rng(&r) * 0.3;
#define BUSH_AT(t)                                                             \
  v3(x + ox + cos(az) * cos(el) * l * (t),                                     \
     y + sin(el) * l * (t) - droop * l * (t) * (t) * 0.5,                      \
     z + oz + sin(az) * cos(el) * l * (t))
    const v3_t pts[3]     = {BUSH_AT(0.0), BUSH_AT(0.45), BUSH_AT(1.0)};
    const double radii[3] = {0.012, 0.007, 0.003};
    tube(b, pts, radii, 3, 3, M_BARK, &(opt_t){.no_cap = true});
    for (uint32_t k = 0; k < per_shoot; ++k) {
      const double at  = 0.2 + 0.85 * sqrt(rng(&r));
      const v3_t p     = BUSH_AT(at);
      const double j   = 0.13;
      const double jx  = (rng(&r) - 0.5) * j;
      const double jy  = (rng(&r) - 0.4) * j;
      const double jz  = (rng(&r) - 0.5) * j;
      const double ls  = 0.034 + rng(&r) * 0.026;
      const double yaw = rng(&r) * TAU_D;
      const double tx  = (rng(&r) - 0.5) * 2;
      const double tz  = (rng(&r) - 0.5) * 2;
      const double lsd = rng(&r) * 0.999;
      add_leaf(b, v3(p.x + jx, p.y + jy, p.z + jz), ls, yaw, tx, tz, lsd, 0.4);
    }
#undef BUSH_AT
  }
}

/* Sagging cable: ribbons at least two pixels wide (tone 2: steel) */
static void wire(builder_t* b, v3_t a, v3_t c, double sag, double radius,
                 int segs, int tone)
{
  v3_t prev = {0, 0, 0};
  for (int i = 0; i <= segs; ++i) {
    const double t = (double)i / segs;
    const v3_t p
      = v3(lerpd(a.x, c.x, t), lerpd(a.y, c.y, t) - sag * 4 * t * (1 - t),
           lerpd(a.z, c.z, t));
    if (i) {
      b->wires = RESERVE(b->wires, b->wire_cap, b->wire_count + 1);
      float* w = b->wires[b->wire_count++];
      w[0]     = (float)prev.x;
      w[1]     = (float)prev.y;
      w[2]     = (float)prev.z;
      w[3]     = tone == 1 ? (float)(radius * 0.65) : -(float)radius;
      w[4]     = (float)p.x;
      w[5]     = (float)p.y;
      w[6]     = (float)p.z;
      w[7]     = 0;
    }
    prev = p;
  }
}

/* -------- lightmap packing */

static int compare_face_height(const void* ctx, uint32_t a, uint32_t b)
{
  const face_t* faces = (const face_t*)ctx;
  const double d      = faces[b].h - faces[a].h;
  return d > 0 ? 1 : (d < 0 ? -1 : 0);
}

/* Shelf-pack every lit face into an S x S atlas; vertex and leaf texels go in
 * rows at the bottom. Charts start on multiples of align texels, so block
 * compression never mixes two charts in one block. */
static void pack_lightmap(builder_t* b, uint32_t s, uint32_t align)
{
#define ALIGN_UP(v) (((v) + align - 1) / align * align)
  const uint32_t first = ALIGN_UP(1u);
  const uint32_t extra = b->pv_count + b->leaf_count;
  const uint32_t rows = (extra + s - 1) / s + 1, avail = s - rows;
  double area = 0;
  for (uint32_t i = 0; i < b->face_count; ++i) {
    area += fmax(b->faces[i].w, 0.05) * fmax(b->faces[i].h, 0.05);
  }
  uint32_t* order = (uint32_t*)checked_malloc(b->face_count * sizeof(uint32_t));
  for (uint32_t i = 0; i < b->face_count; ++i) {
    order[i] = i;
  }
  merge_sort(order, b->face_count, compare_face_height, b->faces);
  double density = sqrt((double)s * avail * 0.85 / area);
  bool ok        = false;
  while (!ok) {
    uint32_t x = first, y = first, shelf = 0;
    ok = true;
    for (uint32_t i = 0; i < b->face_count; ++i) {
      face_t* f        = &b->faces[order[i]];
      const uint32_t w = (uint32_t)fmin(s - 4, fmax(2, ceil(f->w * density)));
      const uint32_t h = (uint32_t)fmin(512, fmax(2, ceil(f->h * density)));
      if (x + w + 1 > s) {
        x     = first;
        y     = ALIGN_UP(y + shelf + 2);
        shelf = 0;
      }
      if (y + h + 1 > avail) {
        ok = false;
        density *= 0.93;
        break;
      }
      f->x  = x;
      f->y  = y;
      f->rw = w;
      f->rh = h;
      x     = ALIGN_UP(x + w + 2);
      shelf = MAX(shelf, h);
    }
  }
  free(order);
  for (uint32_t i = 0; i < b->face_count; ++i) {
    const face_t* f = &b->faces[i];
    for (uint32_t k = 0; k < f->n; ++k) {
      vertex_t* v      = &b->meshes[f->mesh].verts[f->first + k];
      const double* st = b->st[f->st_first + k];
      v->lu            = (f->x + 0.25 + st[0] * (f->rw - 0.5)) / s;
      v->lv            = (f->y + 0.25 + st[1] * (f->rh - 0.5)) / s;
    }
  }
  for (uint32_t k = 0; k < b->pv_count; ++k) {
    vertex_t* v = &b->meshes[b->pv[k].mesh].verts[b->pv[k].vert];
    v->lu       = (k % s + 0.5) / s;
    v->lv       = (avail + k / s + 0.5) / s;
  }
  b->light_rows = avail;
#undef ALIGN_UP
}

/* -------------------------------------------------------------------------- *
 * World layout
 *
 * Metres, y up, water at y = 0, in the coordinate frame of the original demo.
 * The walk runs from the start island (north-east) over the crossing, the round
 * plaza and the terrace to the booth island in the south.
 * -------------------------------------------------------------------------- */

static const double BOOTH[3]       = {-35.0, 0.18, 45.7};
static const double BOOTH_YAW      = 1.958; /* open side: the last slabs */
static const double LIGHTHOUSE[3]  = {-296.1, 19.3, 101.3};
static const double BEAM_ORIGIN[3] = {-296.1, 45.6, 101.3};
static const double SPAWN[3]       = {-1.0, 0.93, -12.45};
static const double SPAWN_YAW      = PI_D; /* facing +z, over the crossing */

#define V(x, y, z) ((v3_t){(x), (y), (z)})
#define OPT(...) (&(opt_t){__VA_ARGS__})
#define AXES(x, y) ((const v3_t[2]){x, y})
#define ROT(yaw, pitch, roll) ((const double[3]){yaw, pitch, roll})

static const opt_t NO_OPT = {0};

#define BOX(x0, x1, y0, y1, z0, z1)                                            \
  box(b, x0, x1, y0, y1, z0, z1, M_CONC, &NO_OPT)

/* Light sources. All are baked into the lightmap; the first MAX_LAMPS also get
 * live highlights and a visible glow (vol). inner: -2 for cos + 0.25 */
static void lamp(v3_t p, double radius, v3_t col, double cos_outer, v3_t dir,
                 double vol, double inner)
{
  if (state.lamp_count >= LAMP_CAPACITY) {
    return;
  }
  const v3_t d                    = norm3(dir);
  state.lamps[state.lamp_count++] = (lamp_t){
    .p      = {p.x, p.y, p.z},
    .radius = radius,
    .col    = {col.x, col.y, col.z},
    .cos    = cos_outer,
    .inner  = inner > -2 ? inner : fmin(1, cos_outer + 0.25),
    .dir    = {d.x, d.y, d.z},
    .vol    = vol,
    .soft   = LAMP_SOFTNESS,
  };
}

#define DOWN V(0, -1, 0)
#define UP V(0, 1, 0)

static v3_t warm(double k)
{
  return V(1.0 * k, 0.77 * k, 0.46 * k);
}

static v3_t orange(double k)
{
  return V(1.0 * k, 0.36 * k, 0.07 * k);
}

static v3_t pale(double k)
{
  return V(0.92 * k, 0.96 * k, 1.0 * k);
}

static double cone(double degrees)
{
  return cos(degrees * DEG_D);
}

/* Street lamp: slim leaning post, curved arm and a small flat head */
static void street_lamp(builder_t* b, v3_t base, v3_t head, v3_t col,
                        double vol, double radius)
{
  const double x = base.x, y = base.y, z = base.z;
  const double ax = head.x - x, az = head.z - z, h = head.y - y;
#define AT(t, k) V(x + ax * (t), y + h * (k), z + az * (t))
  const v3_t pts[6] = {AT(0, 0),       AT(0.02, 0.45), AT(0.05, 0.86),
                       AT(0.16, 0.97), AT(0.4, 1.035), AT(0.9, 1.012)};
#undef AT
  const double radii[6] = {0.1, 0.085, 0.06, 0.05, 0.045, 0.035};
  tube(b, pts, radii, 6, 8, M_METAL, OPT(.no_tri = true));
  cyl(b, x, z, y - 0.4, y + 0.5, 0.13, 0.12, M_METAL, 10, &NO_OPT);
  const double yaw = atan2(-az, ax);
  obox(b, V(head.x, head.y + 0.05, head.z), V(0.56, 0.09, 0.26), M_METAL,
       OPT(.rot = ROT(yaw, 0, 0), .no_lm = true, .far = true));
  obox(b, V(head.x, head.y - 0.015, head.z), V(0.4, 0.05, 0.18), M_LAMP,
       OPT(.rot = ROT(yaw, 0, 0), .skip = SKIP_PY, .far = true));
  collide(b, x - 0.14, x + 0.14, z - 0.14, z + 0.14, y, y + 3);
  lamp(V(head.x, head.y - 0.12, head.z), radius, col, cone(38), DOWN, vol,
       cone(18));
}

/* Small box fitting at the foot of a wall, throwing light along dir */
static void uplight(builder_t* b, double x, double y, double z, v3_t dir,
                    v3_t col, double radius, double vol, double half)
{
  const v3_t d     = norm3(dir);
  const double yaw = atan2(-d.z, d.x);
  obox(b, V(x, y + 0.09, z), V(0.24, 0.16, 0.34), M_DARK,
       OPT(.rot = ROT(yaw, 0, 0), .no_lm = true, .far = true));
  obox(b, V(x + d.x * 0.05, y + 0.18, z + d.z * 0.05), V(0.13, 0.03, 0.22),
       M_LAMP, OPT(.rot = ROT(yaw, 0, 0), .skip = SKIP_NY, .far = true));
  lamp(V(x + d.x * 0.08, y + 0.26, z + d.z * 0.08), radius, col,
       cone(half + 12), d, vol, cone(half * 0.3));
}

/* Round fitting flush with the floor */
static void floor_spot(builder_t* b, double x, double y, double z, v3_t col,
                       double radius, double vol)
{
  cyl(b, x, z, y - 0.05, y + 0.02, 0.12, 0.115, M_METAL, 14, OPT(.far = true));
  cyl(b, x, z, y + 0.015, y + 0.026, 0.085, 0.08, M_LAMP, 14, OPT(.far = true));
  lamp(V(x, y + 0.12, z), radius, col, cone(70), UP, vol, cone(20));
}

static void wall_spot(builder_t* b, double x, double y, double z, double nx,
                      double nz, v3_t col, double radius)
{
  obox(b, V(x + nx * 0.09, y, z + nz * 0.09), V(0.16, 0.12, 0.16), M_METAL,
       OPT(.rot = ROT(atan2(-nz, nx), 0, 0), .no_lm = true, .far = true));
  obox(b, V(x + nx * 0.1, y - 0.07, z + nz * 0.1), V(0.1, 0.03, 0.1), M_LAMP,
       OPT(.far = true));
  lamp(V(x + nx * 0.22, y - 0.14, z + nz * 0.22), radius, col, cone(75),
       V(-nx * 0.12, -1, -nz * 0.12), 0, cone(25));
}

static void bollard(builder_t* b, double x, double y, double z)
{
  cyl(b, x, z, y, y + 0.02, 0.16, 0.16, M_CONC, 16, &NO_OPT);
  cyl(b, x, z, y, y + 0.8, 0.062, 0.062, M_BRASS, 14, &NO_OPT);
  cyl(b, x, z, y + 0.8, y + 0.87, 0.066, 0.06, M_BRASS, 14, &NO_OPT);
  collide(b, x - 0.09, x + 0.09, z - 0.09, z + 0.09, y, y + 1);
}

/* Two concrete feet and a slatted seat */
static void bench(builder_t* b, double x, double y, double z, double yaw,
                  double h)
{
  const double c = cos(yaw), s = sin(yaw);
  for (int i = 0; i < 2; ++i) {
    const double e = i ? 0.8 : -0.8;
    obox(b, V(x + c * e, y + h / 2, z - s * e), V(0.22, h, 0.52), M_CONC,
         OPT(.rot = ROT(yaw, 0, 0), .skip = SKIP_NY, .lm_scale = 0.6));
  }
  for (int i = 0; i < 6; ++i) {
    const double o = -0.215 + i * 0.086;
    obox(b, V(x + s * o, y + h - 0.04, z + c * o), V(1.36, 0.05, 0.06), M_BARK,
         OPT(.rot = ROT(yaw, 0, 0), .skip = SKIP_NY, .lm_scale = 0.6,
             .tint = 0.95));
  }
  static const double outline[4][2]
    = {{-0.95, -0.26}, {0.95, -0.26}, {0.95, 0.26}, {-0.95, 0.26}};
  v2_t p[4];
  for (int i = 0; i < 4; ++i) {
    p[i] = (v2_t){x + c * outline[i][0] + s * outline[i][1],
                  z - s * outline[i][0] + c * outline[i][1]};
  }
  add_solid(b, p, 4, y, y + h + 0.1);
}

/* Round tree pit: soil disc and a ring of curved stones. A pit that reaches
 * past the edge of its deck (over_water) stands on a concrete pier. */
static void tree_pit(builder_t* b, double x, double y, double z, double r,
                     bool over_water)
{
  const int n = 26;
  if (over_water) {
    v2_t pier[MAX_POLY];
    for (uint32_t i = 0; i < MAX_POLY; ++i) {
      const double a = (double)i / MAX_POLY * TAU_D;
      pier[i]        = (v2_t){x + cos(a) * r, z - sin(a) * r};
    }
    /* just under the deck top, which would otherwise z-fight with it */
    prism(b, pier, MAX_POLY, -2, y - 0.002, M_CONC, OPT(.lm_scale = 0.4));
  }
  for (int i = 0; i < n; ++i) {
    const double a = (double)i / n * TAU_D, c = (double)(i + 1) / n * TAU_D,
                 g = 0.012, h = y + 0.02 + 0.05 * hash3(i, 3, 1);
#define PIT(ang, rad, q) V(x + cos(ang) * (rad), (q), z - sin(ang) * (rad))
    poly(b,
         (const v3_t[4]){PIT(a, 0.05, y + 0.02), PIT(a, r * 0.6, y + 0.012),
                         PIT(c, r * 0.6, y + 0.012), PIT(c, 0.05, y + 0.02)},
         4, M_SOIL, &NO_OPT);
    poly(b,
         (const v3_t[4]){PIT(a + g, r * 0.6, h), PIT(a + g, r, h - 0.012),
                         PIT(c - g, r, h - 0.012), PIT(c - g, r * 0.6, h)},
         4, M_DARK, OPT(.tint = 0.6 + 0.16 * hash3(i, 5, 1), .lm_scale = 0.6));
    poly(b,
         (const v3_t[4]){PIT(a + g, r, y), PIT(c - g, r, y),
                         PIT(c - g, r, h - 0.012), PIT(a + g, r, h - 0.012)},
         4, M_DARK, OPT(.tint = 0.4, .no_lm = true, .far = true));
#undef PIT
  }
}

/* Modular glass block: a flat box with floors every 1.87 m, an inner glass wall
 * and an outer grid of steel posts and rails. l and u are its long and vertical
 * axes; power is the share of ceiling strips that still work. */
static void glass_block(builder_t* b, v3_t c, v3_t size, v3_t l, v3_t u,
                        double power, bool bare)
{
  const double w = size.x, h = size.y, d = size.z, inset = 0.55;
  const v3_t z = cross3(l, u);
#define GB_AT(x, y, zz)                                                        \
  add3(add3(add3(c, mul3(l, (x))), mul3(u, (y))), mul3(z, (zz)))
  const double id = 24 * floor(hash3(c.x * 7, c.y * 7, c.z * 7) * 40);
  const double hw = w / 2 - inset, hd = d / 2 - inset, hh = h / 2;
  /* four glass walls; uv = metres along the wall and above the floor */
  const double walls[4][5] = {{-hw, hd, hw, hd, 2 * hw},
                              {hw, -hd, -hw, -hd, 2 * hw},
                              {hw, hd, hw, -hd, 2 * hd},
                              {-hw, -hd, -hw, hd, 2 * hd}};
  for (int i = 0; i < 4; ++i) {
    const double* q = walls[i];
    const double u0 = id * 1.66, len = q[4];
    const v3_t wall[4]
      = {GB_AT(q[0], -hh, q[1]), GB_AT(q[2], -hh, q[3]),
         GB_AT(q[2], hh - 0.4, q[3]), GB_AT(q[0], hh - 0.4, q[1])};
    const double uv[4][2]
      = {{u0, 0}, {u0 + len, 0}, {u0 + len, h - 0.4}, {u0, h - 0.4}};
    poly(b, wall, 4, M_CONC,
         OPT(.lm_scale = 0.22, .mesh = MESH_GLASS, .tint = power, .uv = uv));
  }
  /* roof slab, set back and louvred */
  obox(b, GB_AT(0, hh - 0.32, 0), V(w - 0.9, 0.16, d - 0.9), M_ROOF,
       OPT(.axes = AXES(l, u), .lm_scale = 0.22));
  if (bare) {
    return;
  }
  const int n = (int)js_round(w / 1.84), m = (int)js_round(d / 1.84),
            floors = (int)js_round(h / 1.87);
#define LINE(p, q, r) wire(b, p, q, 0, r, 1, 2)
  for (int si = 0; si < 2; ++si) {
    const double s = si ? 1 : -1;
    for (int i = 0; i <= n; ++i) {
      const double x = -w / 2 + w * i / n;
      LINE(GB_AT(x, -hh, s * d / 2), GB_AT(x, hh, s * d / 2), 0.035);
      LINE(GB_AT(x, hh, s * d / 2), GB_AT(x, hh - 0.35, s * (d / 2 - 0.9)),
           0.022);
    }
    for (int i = 0; i <= m; ++i) {
      const double zz = -d / 2 + d * i / m;
      LINE(GB_AT(s * w / 2, -hh, zz), GB_AT(s * w / 2, hh, zz), 0.035);
    }
    for (int k = 0; k <= floors; ++k) {
      const double y = -hh + h * k / floors;
      LINE(GB_AT(-w / 2, y, s * d / 2), GB_AT(w / 2, y, s * d / 2), 0.028);
      LINE(GB_AT(s * w / 2, y, -d / 2), GB_AT(s * w / 2, y, d / 2), 0.028);
      /* brackets that hold the grid off the glass */
      if (k < floors) {
        for (int i = 0; i <= n; i += 2) {
          const double x = -w / 2 + w * i / n;
          LINE(GB_AT(x, y, s * d / 2), GB_AT(x, y, s * hd), 0.018);
        }
        for (int i = 0; i <= m; i += 2) {
          const double zz = -d / 2 + d * i / m;
          LINE(GB_AT(s * w / 2, y, zz), GB_AT(s * hw, y, zz), 0.018);
        }
      }
    }
  }
#undef LINE
#undef GB_AT
}

/* Start island: a round deck, the glass building with its rank of concrete
 * fins, and the low walls in front of it */
static void build_start(builder_t* b)
{
  v2_t ring[20];
  for (int i = 0; i < 20; ++i) {
    const double a = (double)i / 20 * TAU_D;
    ring[i]        = (v2_t){-0.7 + 15 * cos(a), -24.7 + 15 * sin(a)};
  }
  prism(b, ring, 20, -2, 0.93, M_CONC, OPT(.top = TOP(M_PAVING)));
  BOX(-4.3, 4.1, 0.5, 2.46, -18.1, -16.1);
  BOX(4.1, 10, 0.5, 2.94, -19.1, -13.2);
  BOX(-12.7, -7.5, -2, 2.1, -19, -15.5);
  BOX(-11.2, -6.1, -2, 4.24, -19.1, -17.2);
  /* standing fins, then hanging ones: x, bottom, top, z shift */
  BOX(0.2, 2.5, 0.5, 9.85, -19.5, -17.5);
  BOX(-6.8, -5.5, 0.5, 13.97, -19.5, -17.6);
  static const double fins[9][4] = {
    {-11.1, 6.5, 18.2, 0}, {-9.2, 5.1, 16.8, 0},  {-4.8, 11.6, 19.7, 0},
    {-2.6, 5.1, 16.1, 0},  {0.1, 13.7, 21.7, 0},  {2.5, 10, 18.1, 0},
    {4.0, 4.7, 12.7, 0.3}, {6.1, 7.8, 15.9, 0.6}, {8.3, 10.3, 18.3, 0},
  };
  for (int i = 0; i < 9; ++i) {
    const double* f = fins[i];
    BOX(f[0], f[0] + 1.33, f[1], f[2], -19.5 + f[3], -17.55 + f[3]);
  }
  /* the building behind the fins; its ground floor has full power */
  glass_block(b, V(-0.4, 8.6, -22.6), V(22.2, 19, 8.6), V(1, 0, 0), V(0, 1, 0),
              0.95, false);
  glass_block(b, V(-0.15, 8.5, -28.2), V(22.2, 18.2, 5.6), V(1, 0, 0),
              V(0, 1, 0), 0.3, true);
  add_solid(
    b,
    (const v2_t[4]){{-11.5, -31}, {10.9, -31}, {10.9, -18.4}, {-11.5, -18.4}},
    4, 0.5, 19);
  bench(b, -9.5, 0.93, -15.15, 0, 0.55);
  bench(b, 2.25, 0.93, -13.8, 0, 0.55);
  /* light from the building front towards the crossing and the trees */
  lamp(V(-0.73, 4.16, -18.4), 32, warm(27), cone(80), V(0, -0.11, 0.99), 0,
       cone(40));
  lamp(V(10.7, 4.16, -18.4), 26, warm(34), cone(86), V(0.99, -0.11, 0.1), 0,
       cone(40));
  static const double front[3][3]
    = {{-8.6, -19.7, 9}, {-3.6, -19.8, 8}, {6.8, -19.8, 9}};
  for (int i = 0; i < 3; ++i) {
    lamp(V(front[i][0], 3.6, front[i][1]), 7, warm(front[i][2]), cone(80),
         V(0, -1, 0.5), 0, cone(30));
  }
  street_lamp(b, V(1.95, 0.93, -11.0), V(0.46, 8.95, -9.2), warm(20), 0.1, 18);
}

static void deck(builder_t* b, double x0, double x1, double z0, double z1,
                 double y, double y0)
{
  box(b, x0, x1, y0, y, z0, z1, M_CONC, OPT(.top = TOP(M_PAVING)));
}

static void paint(builder_t* b, double x0, double x1, double z0, double z1)
{
  const double uv[4][2] = {{x0, z1}, {x1, z1}, {x1, z0}, {x0, z0}};
  poly(b,
       (const v3_t[4]){V(x0, 0.846, z1), V(x1, 0.846, z1), V(x1, 0.846, z0),
                       V(x0, 0.846, z0)},
       4, M_PAINT, OPT(.mesh = MESH_DECAL, .uv = uv));
}

/* The crossing: a deck on the water with zebra bars across the walking
 * direction, a parapet at the far end and stepped pillars in the pool */
static void build_crossing(builder_t* b)
{
  deck(b, -3.6, 2.4, -10.6, 3.5, 0.84, -2);
  deck(b, -9.2, -3.6, -2.95, 1.7, 0.84, -2);
  paint(b, -3.6, 2.4, -9.5, -9.36);
  paint(b, -3.6, 2.4, -2.68, -2.54);
  for (int i = 0; i < 8; ++i) {
    paint(b, -2.5, 1.35, -9.17 + i * 0.843, -8.76 + i * 0.843);
  }
  BOX(2.3, 2.62, -2, 1.58, -2.5, 3.7);
  BOX(-3.7, 2.3, -2, 1.58, 3.4, 3.7);
  /* steps down to the plaza between two cheek walls */
  static const double stairs[4][2]
    = {{-9.8, 0.71}, {-10.2, 0.58}, {-10.6, 0.45}, {-11.05, 0.32}};
  for (int i = 0; i < 4; ++i) {
    deck(b, stairs[i][0], -9.1, -2.1, 0.9, stairs[i][1], -1);
  }
  static const double cheeks[2][2] = {{-3.0, -2.1}, {0.9, 1.8}};
  for (int i = 0; i < 2; ++i) {
    const double z0 = cheeks[i][0], z1 = cheeks[i][1];
    BOX(-11.6, -9.0, -1, 0.99, z0, z1);
    BOX(-12, -9, -1, 0.4, z0 - 0.3 * (z0 < 0), z1 + 0.3 * (z0 > 0));
  }
  BOX(-9.6, -7.1, -1, 1.14, 1.8, 2.7);
  BOX(-7.7, -6.6, -2, 1.02, 1.6, 2.4);
  BOX(-9.0, -7.4, -2, 0.71, -3.1, -2.9);
  /* pillars in the water, two groups of four */
  static const double pillars[8][4] = {
    {-4.85, -4.15, 0.9, 1.23},  {-5.2, -5.15, 0.85, 0.96},
    {-7.55, -4.75, 0.92, 0.61}, {-7.15, -4.1, 0.9, 0.18},
    {-7.8, -4.4, 0.8, 0.32},    {-5.3, 2.35, 0.85, 0.61},
    {-5.75, 2.75, 0.9, 0.18},   {-5.6, 2.1, 0.8, 0.32},
  };
  for (int i = 0; i < 8; ++i) {
    const double x = pillars[i][0], z = pillars[i][1], w = pillars[i][2];
    BOX(x - w / 2, x + w / 2, -2.5, pillars[i][3], z - w / 2, z + w / 2);
  }
  static const double posts[11][3] = {
    {-13.9, 0.19, -10.3}, {-11.4, 0.19, -6.6}, {-10.5, 0.19, -5.0},
    {-10.5, 0.19, 3.2},   {-2.9, 0.93, -11.3}, {1.1, 0.93, -11.3},
    {3.1, 0.93, -11.3},   {2.0, 0.84, -8.1},   {2.0, 0.84, -6.1},
    {2.0, 0.84, -4.1},    {2.0, 0.84, -2.1},
  };
  for (int i = 0; i < 11; ++i) {
    bollard(b, posts[i][0], posts[i][1], posts[i][2]);
  }
  /* light from below the water, on the pillars and the deck sides */
  lamp(V(-6.7, -0.4, -3.7), 8, warm(6), cone(85), UP, 0, cone(10));
  lamp(V(-4.2, -0.4, -5.2), 5, warm(6), cone(85), UP, 0, cone(10));
  lamp(V(-4.0, -0.4, 2.2), 8, warm(5), cone(85), UP, 0, cone(10));
}

static void build_plaza(builder_t* b)
{
  v2_t pts[20];
  for (int i = 0; i < 20; ++i) {
    const double a = (2.8 + i * 18) * DEG_D;
    pts[i]         = (v2_t){-24 + 15 * cos(a), 15 * sin(a)};
  }
  prism(b, pts, 20, -2, 0.19, M_CONC, OPT(.top = TOP(M_PAVING)));
  /* a few of the 3 m slabs have lifted */
  const double s = 1.5, ux = 0.966, uz = -0.259;
  static const double slabs[11][3] = {
    {-29.6, 1.55, 0.21},    {-20.2, 2.15, 0.215},  {-19.6, -7.3, 0.21},
    {-21.65, -3.65, 0.225}, {-18, -1.5, 0.21},     {-25.35, -5.75, 0.22},
    {-13.55, 3.5, 0.215},   {-18.6, 7.95, 0.21},   {-27.45, -2.1, 0.215},
    {-23.8, 0.05, 0.21},    {-15.85, -5.15, 0.21},
  };
  const v3_t t = V(ux, 0, uz);
  for (int i = 0; i < 11; ++i) {
    const double x = slabs[i][0], z = slabs[i][1];
    const double corners[4][2] = {{-s, -s}, {s, -s}, {s, s}, {-s, s}};
    v2_t p[4];
    for (int k = 0; k < 4; ++k) {
      p[k] = (v2_t){x + ux * corners[k][0] - uz * corners[k][1],
                    z + uz * corners[k][0] + ux * corners[k][1]};
    }
    prism(b, p, 4, 0.1, slabs[i][2], M_PAVING, OPT(.t = &t));
  }
  tree_pit(b, -13.9, 0.19, -7.2, 2.6, true);
  tree_pit(b, -16, 0.19, 7.3, 2.6, false);
  tree_pit(b, -20.6, 0.19, -12.6, 2.3, true);
  tree_pit(b, -6.4, 0.93, -11.5, 1.75, true);
  static const double benches[8][3] = {
    {-22.65, -8.45, 0.9},  {-17.1, -8.7, -1.07}, {-24.7, -10.8, 0.35},
    {-19.95, -7.55, 0.15}, {-28.8, 4.1, -0.3},   {-27.1, 4.35, -0.12},
    {-25.1, 4.65, 0.06},   {-23.3, 4.45, 0.2},
  };
  for (int i = 0; i < 8; ++i) {
    bench(b, benches[i][0], 0.19, benches[i][1], benches[i][2], 0.42);
  }
  uplight(b, -26.1, 0.19, -9.7, V(-0.6, 0.75, 0.1), warm(5), 8, 0.03, 50);
  uplight(b, -20.55, 0.19, 4.45, V(-0.35, 0.92, 0.35), warm(5), 8, 0.03, 50);
  street_lamp(b, V(-19.2, 0.1, 11.4), V(-19.75, 7.95, 9.2), warm(30), 0.16, 16);
}

/* Terrace prisms: y0 to y1 with an optional paved top */
static void terrace_prism(builder_t* b, const v2_t* p, uint32_t n, double y0,
                          double y1, const opt_t* o)
{
  prism(b, p, n, y0, y1, M_CONC, o);
}

#define PTS(...)                                                               \
  (const v2_t[])                                                               \
  {                                                                            \
    __VA_ARGS__                                                                \
  }
#define COUNT_PTS(...)                                                         \
  ((uint32_t)(sizeof((v2_t[]){__VA_ARGS__}) / sizeof(v2_t)))
#define PRISM(y0, y1, o, ...)                                                  \
  terrace_prism(b, PTS(__VA_ARGS__), COUNT_PTS(__VA_ARGS__), y0, y1, o)

/* Terrace between the leaning blocks: main stairs, two levels, the way down to
 * the dock */
static void build_terrace(builder_t* b)
{
  const opt_t pave = {.top = TOP(M_PAVING)};
  /* main stairs from the plaza; the flight jogs in the middle: height, x of the
   * front edge at the south wall, on both sides of the jog and at the north
   * wall, and where it jogs */
  static const double flight[8][6] = {
    {0.36, -32.3, -33.25, -32.6, -33.3, -0.4},
    {0.53, -32.7, -33.65, -33.0, -33.7, -0.45},
    {0.69, -33.0, -34.05, -34.05, -34.6, -0.7},
    {0.86, -33.35, -34.4, -34.4, -35.0, -0.7},
    {0.99, -33.65, -34.4, -35.45, -36.4, 0.75},
    {1.16, -34.0, -34.7, -35.8, -36.8, 1.2},
    {1.32, -34.3, -35.0, -36.1, -37.2, 1.6},
    {1.484, -35.7, -36.35, -36.35, -37.4, 1.7},
  };
  for (int i = 0; i < 8; ++i) {
    const double y = flight[i][0], s = flight[i][1], a = flight[i][2],
                 c = flight[i][3], n = flight[i][4], z = flight[i][5];
    v2_t p[7];
    uint32_t count = 0;
    p[count++]     = (v2_t){s, 4.1};
    p[count++]     = (v2_t){a, z};
    if (a != c) {
      p[count++] = (v2_t){c, z - 0.02};
    }
    p[count++] = (v2_t){n, -3.3};
    p[count++] = (v2_t){-38.8, -3.2};
    p[count++] = (v2_t){-37.7, 5.0};
    terrace_prism(b, p, count, y < 0.4 ? -1 : y - 0.2, y, &pave);
  }
  /* handrails */
  static const double rails[2][4]
    = {{-31.9, 4.02, -35.6, 4.72}, {-33.2, -3.28, -37.0, -2.95}};
  for (int i = 0; i < 2; ++i) {
    const double x0 = rails[i][0], z0 = rails[i][1], x1 = rails[i][2],
                 z1       = rails[i][3];
    const v3_t pts[6]     = {V(x0, 0.62, z0),
                             V(x0 - 0.45, 1.0, lerpd(z0, z1, 0.12)),
                             V(lerpd(x0, x1, 0.45), 1.55, lerpd(z0, z1, 0.45)),
                             V(lerpd(x0, x1, 0.62), 1.72, lerpd(z0, z1, 0.62)),
                             V(x1, 2.45, z1),
                             V(x1 - 0.4, 2.45, z1 + 0.05)};
    const double radii[6] = {0.022, 0.022, 0.022, 0.022, 0.022, 0.022};
    tube(b, pts, radii, 6, 6, M_WHITE, OPT(.no_tri = true));
  }

  /* block south of the stairs, with its stepped front towards the plaza */
  PRISM(-2, 8.0, OPT(.top_scale = 0.2), {-36.7, 4.8}, {-29.7, 3.35},
        {-28.1, 10.9}, {-35.2, 12.4});
  PRISM(-2, 5.7, &NO_OPT, {-29.6, 5.5}, {-22.55, 4.8}, {-21.95, 10.8},
        {-29.0, 11.6});
  PRISM(-2, 5.0, &NO_OPT, {-22.6, 5.3}, {-21.9, 5.22}, {-21.35, 10.0},
        {-22.05, 10.1});
  PRISM(-2, 4.4, &NO_OPT, {-21.95, 5.6}, {-21.15, 5.5}, {-20.75, 9.1},
        {-21.45, 9.2});
  static const double spots[3][2]
    = {{-31.3, 3.65}, {-33.4, 4.1}, {-35.7, 4.55}};
  for (int i = 0; i < 3; ++i) {
    wall_spot(b, spots[i][0], 7.1, spots[i][1], -0.2, -0.98, warm(5), 8);
  }
  /* block north of the stairs: leaning, stepping up towards the towers */
  const opt_t lean = {.lean = {0.07, 0}, .top_scale = 0.3};
  PRISM(-2, 7.0, &lean, {-40.0, -2.75}, {-28.5, -3.9}, {-29.2, -11.65},
        {-40.6, -10.6});
  PRISM(-2, 5.87, &lean, {-28.6, -4.4}, {-27.2, -4.55}, {-27.8, -10.8},
        {-29.0, -10.65});
  PRISM(-2, 11.0, &lean, {-43.3, -3.45}, {-36.2, -4.1}, {-37.0, -12},
        {-44.0, -11.4});
  PRISM(-2, 11.95, &lean, {-44.1, -4.25}, {-35.7, -5.05}, {-36.4, -13},
        {-44.8, -12.2});
  PRISM(-2, 13.2, &lean, {-44.9, -5.1}, {-34.9, -6.1}, {-35.6, -14},
        {-45.6, -13});
  PRISM(-2, 14.9, &lean, {-46.0, -6.25}, {-34.0, -7.45}, {-35.1, -18.4},
        {-47.2, -17.2});
  wall_spot(b, -28.05, 6.4, -3.85, 0.1, 0.99, warm(7), 7);

  /* lower and upper level */
  PRISM(-2, 1.49, &pave, {-53.8, -1.4}, {-54.8, -4.8}, {-44.4, -5.9},
        {-36.6, -3.2}, {-37.6, -2.9}, {-36.0, 4.6}, {-36.7, 4.8}, {-35.2, 11.9},
        {-38.4, 12.6}, {-41.4, 11.6}, {-50.2, 13.6});
  steps(b, PTS({-53.75, -1.35}, {-46.35, -2.95}),
        PTS({-53.5, -0.05}, {-46.1, -1.65}), 1.49, 2.214, 4,
        PTS({-53.2, 0.4}, {-45.9, -1.0}), 1.2, M_CONC, &pave);
  steps(b, PTS({-41.2, 6.6}, {-40.25, 10.95}),
        PTS({-42.5, 6.8}, {-41.55, 11.2}), 1.49, 2.214, 4,
        PTS({-43, 6.8}, {-42.2, 11.2}), 1.2, M_CONC, &pave);
  PRISM(1.2, 2.22, &pave, {-41.6, 11.15}, {-42.5, 6.86}, {-41.2, 6.6},
        {-41.4, 5.8}, {-43.8, 6.4}, {-45.2, -0.7}, {-46.0, -1.65},
        {-53.6, -0.05}, {-50.1, 13.95}, {-45.3, 12.9});
  /* west parapet and its ledge towards the garden */
  PRISM(-2, 2.71, &NO_OPT, {-54.9, -4.8}, {-54.5, -4.85}, {-50.1, 14.0},
        {-50.5, 14.1});
  PRISM(-2, 1.49, &NO_OPT, {-55.6, -4.7}, {-54.8, -4.8}, {-50.4, 13.8},
        {-51.3, 13.95});
  floor_spot(b, -41.6, 2.22, 6.15, warm(4), 5, 0.04);
  floor_spot(b, -42.65, 2.22, 6.4, warm(4), 5, 0.04);
  floor_spot(b, -43.9, 2.22, 6.75, warm(4), 5, 0.04);
  uplight(b, -45.6, 1.49, -1.3, V(0.45, 0.72, -0.45), warm(8), 8, 0.05, 40);

  /* down to the dock: a wide flight, a sunken court under a raised slab, and
   * the narrow flight the walk uses */
  PRISM(-2, 0.25, &pave, {-50.0, 17.6}, {-38.2, 15.0}, {-32.8, 13.8},
        {-32.1, 16.9}, {-35.8, 17.6}, {-49.4, 20.4});
  PRISM(-2, 0.12, &pave, {-50.4, 13.6}, {-35.0, 11.0}, {-32.8, 13.9},
        {-49.9, 17.8});
  steps(b, PTS({-49.35, 17.4}, {-44.75, 16.4}),
        PTS({-50.05, 14.1}, {-45.4, 13.1}), 0.25, 2.214, 8,
        PTS({-50.2, 13.5}, {-45.6, 12.5}), -1, M_CONC, &pave);
  steps(b, PTS({-44.3, 15.3}, {-42.0, 14.8}), PTS({-45.0, 12.6}, {-42.7, 12.1}),
        0.12, 2.0, 8, PTS({-45.1, 12.2}, {-42.8, 11.7}), -1, M_CONC, &pave);
  steps(b, PTS({-37.75, 14.75}, {-34.75, 14.1}),
        PTS({-38.3, 12.35}, {-35.3, 11.7}), 0.25, 1.484, 6,
        PTS({-38.45, 11.7}, {-35.45, 11.0}), -1, M_CONC, &pave);
  PRISM(1.2, 3.03, &NO_OPT, {-45.7, 12.0}, {-40.0, 10.7}, {-39.8, 11.7},
        {-45.5, 12.95});
  /* the open side of the court is closed for walking */
  add_solid(b, PTS({-42.8, 11.8}, {-41.4, 11.6}, {-40.9, 14.6}, {-42.3, 14.9}),
            4, -1, 2.6);
  PRISM(1.2, 2.46, &NO_OPT, {-42.6, 11.4}, {-38.6, 10.45}, {-38.4, 11.5},
        {-42.3, 12.25});
  static const double cheeks[4][4] = {{-50.75, 13.1, 0.55, 3.8},
                                      {-45.6, 12.6, 0.6, 3.6},
                                      {-39.05, 11.5, 0.5, 2.9},
                                      {-35.45, 11.6, 0.5, 2.7}};
  static const double tiers[3][2]  = {{0, 2.46}, {0.36, 1.9}, {0.68, 1.3}};
  for (int i = 0; i < 4; ++i) {
    const double x = cheeks[i][0], z = cheeks[i][1], w = cheeks[i][2],
                 l = cheeks[i][3];
    for (int k = 0; k < 3; ++k) {
      const double t  = tiers[k][0];
      const double qx = x + 0.2 * l * t, qz = z + 0.98 * l * t, e = l * 0.36;
      PRISM(-1, tiers[k][1], &NO_OPT, {qx, qz}, {qx + w, qz - w * 0.2},
            {qx + w + 0.2 * e, qz - w * 0.2 + 0.98 * e},
            {qx + 0.2 * e, qz + 0.98 * e});
    }
  }
  /* dock parapets */
  PRISM(-2, 1.17, &NO_OPT, {-49.9, 20.35}, {-36.95, 17.68}, {-36.88, 18.0},
        {-49.85, 20.7});
  PRISM(-2, 1.17, &NO_OPT, {-50.85, 17.4}, {-50.05, 17.25}, {-49.35, 20.55},
        {-50.05, 20.8});
  uplight(b, -38.9, 1.0, 13.9, V(-0.9, 0.35, -0.05), warm(12), 8, 0, 45);
  uplight(b, -40.3, 0.12, 14.6, V(0.45, 0.84, -0.3), warm(12), 6, 0, 45);
  static const double dock[3][4] = {{-39.5, 20.45, -0.2, -0.95},
                                    {-44.5, 21.45, -0.2, -0.95},
                                    {-50.0, 22.1, -0.1, -0.95}};
  for (int i = 0; i < 3; ++i) {
    uplight(b, dock[i][0], 0.03, dock[i][1], V(dock[i][2], 0.36, dock[i][3]),
            warm(9), 4, 0, 55);
  }
}

/* Garden west of the terrace: a flooded court with rocks, stone cubes around
 * the lit tree, the row of A-frames */
static void build_garden(builder_t* b)
{
  const opt_t pave = {.top = TOP(M_PAVING)};
  PRISM(-2, 0.09, &pave, {-81, 12.5}, {-78.8, 16.8}, {-78.2, 20}, {-70.4, 18.2},
        {-50.6, 13.6}, {-55, -5.4}, {-68, -4.2}, {-79, -3});
  PRISM(-2, 1.44, &NO_OPT, {-51.4, 13.35}, {-50.5, 14.0}, {-70.3, 18.5},
        {-70.5, 17.7});
  static const double cubes[12][3] = {
    {-60.7, 5.0, 1.35}, {-59.6, 5.8, 2.4},  {-58.3, 6.6, 2.18},
    {-57.4, 3.9, 0.64}, {-58.2, 5.1, 1.13}, {-61.5, 9.1, 1.77},
    {-59.7, 8.4, 2.6},  {-57.9, 7.6, 2.62}, {-56.7, 8.0, 0.64},
    {-59.6, 9.8, 1.31}, {-58.6, 9.0, 1.73}, {-56.9, 9.9, 0.38},
  };
  for (int i = 0; i < 12; ++i) {
    const double h = cubes[i][2];
    obox(b, V(cubes[i][0], h / 2 - 0.4, cubes[i][1]), V(1.35, h + 0.8, 1.2),
         M_CONC,
         OPT(.rot = ROT(15 * DEG_D, 0, 0), .skip = SKIP_NY, .solid = true));
  }
  /* A-frames: an inverted V of two slabs; smaller and more turned towards the
   * west */
  static const double frames[6][5] = {
    {-67.2, 28.0, 8.7, 18, 2.0}, {-71.2, 24.7, 7.2, 18, 1.9},
    {-74.4, 21.8, 6.1, 27, 1.8}, {-78.2, 19.4, 4.2, 37, 1.8},
    {-81.0, 15.8, 2.4, 44, 1.7}, {-84.2, 13.1, -0.5, 45, 1.7},
  };
  for (int i = 0; i < 6; ++i) {
    const double x = frames[i][0], y = frames[i][1], z = frames[i][2],
                 a = frames[i][3], t = frames[i][4];
    const v3_t w = V(cos(a * DEG_D), 0, sin(a * DEG_D)), s = V(-w.z, 0, w.x);
    const double k = 0.385, h = y + 3.6;
    const v2_t outline[6]
      = {{-h * k, -3.6},        {-h * k + t * k, -3.6}, {0, y - t},
         {h * k - t * k, -3.6}, {h * k, -3.6},          {0, y}};
    extrude(b, outline, 6, add3(V(x, 0, z), mul3(w, -2.7)), s, V(0, 1, 0), w,
            5.4, M_CONC, OPT(.lm_scale = 0.4));
  }
  /* leaning slabs behind them */
  const v3_t x_axis = norm3(V(0.93, 0.31, -0.17));
  const v3_t tilt   = V(-0.34, 0.93, -0.14);
  const v3_t u_axis = norm3(sub3(tilt, mul3(x_axis, dot3(tilt, x_axis))));
  static const double leaning[4][4] = {{-83.3, 11.3, 13.0, 32.7},
                                       {-80.6, 7.4, 19.4, 24},
                                       {-78.8, 3.6, 25.1, 16.7},
                                       {-76.3, -0.6, 31.0, 7.7}};
  for (int i = 0; i < 4; ++i) {
    obox(b, V(leaning[i][0], leaning[i][1], leaning[i][2]),
         V(0.8, leaning[i][3], 4.3), M_CONC,
         OPT(.axes = AXES(x_axis, u_axis), .lm_scale = 0.4));
  }
  /* light on the tree and the frames */
  uplight(b, -57.6, 0.6, 3.7, V(-0.18, 0.92, 0.34), warm(95), 24, 0.05, 45);
  uplight(b, -63.0, 0.4, 3.6, V(0.38, 0.92, 0.06), warm(24), 24, 0.04, 45);
  uplight(b, -56.4, 0.5, 9.5, V(-0.4, 0.96, -0.21), warm(30), 24, 0.04, 42);
  static const double edge[3][2] = {{-53.5, 0.5}, {-52.6, 4.3}, {-51.7, 7.8}};
  for (int i = 0; i < 3; ++i) {
    uplight(b, edge[i][0] + 0.0, 2.71, edge[i][1], V(-0.53, 0.84, 0.06),
            warm(8), 7, 0, 45);
  }
  /* broad washes on the leaning slabs and the big frame */
  lamp(V(-72.3, 17, 22), 30, pale(150), -1, DOWN, 0, -2);
  lamp(V(-66, 6, 26), 22, pale(60), -1, DOWN, 0, -2);
  /* sloping glass gallery between terrace and towers, behind two ledges */
  const double g = 5.7 * DEG_D;
  glass_block(b, V(-55.3, 6.9, -9.9), V(21.7, 16.8, 6.4), V(cos(g), 0, -sin(g)),
              V(0, 1, 0), 0.22, false);
  {
    const v3_t bot[4] = {{-67.6, -2, -3.35},
                         {-44.1, -2, -5.75},
                         {-44.15, -2, -6.4},
                         {-67.7, -2, -4.0}};
    const v3_t top[4] = {{-67.6, 4.6, -3.35},
                         {-44.1, 7.3, -5.75},
                         {-44.15, 7.3, -6.4},
                         {-67.7, 4.7, -4.0}};
    loft(b, bot, top, 4, M_CONC, &NO_OPT);
  }
  {
    const v3_t bot[4] = {{-67.6, -2, -4.35},
                         {-45.3, -2, -6.5},
                         {-45.35, -2, -7.2},
                         {-67.7, -2, -5.0}};
    const v3_t top[4] = {{-67.6, 6.1, -4.35},
                         {-45.3, 8.7, -6.5},
                         {-45.35, 8.7, -7.2},
                         {-67.7, 6.1, -5.0}};
    loft(b, bot, top, 4, M_CONC, &NO_OPT);
  }
  add_solid(b, PTS({-67.6, -3.3}, {-44.1, -5.7}, {-44.4, -13}, {-67.8, -11}), 4,
            -2, 9);
}

/* Tower boxes are given in each tower's own axes: u0, u1, v0, v1, y0, y1 */
static void tower_box(builder_t* b, double a, const double q[6])
{
  const double c = cos(a * DEG_D), s = sin(a * DEG_D), u = (q[0] + q[1]) / 2,
               v = (q[2] + q[3]) / 2;
  obox(b, V(u * c + v * s, (q[4] + q[5]) / 2, -u * s + v * c),
       V(q[1] - q[0], q[5] - q[4], q[3] - q[2]), M_CONC,
       OPT(.rot = ROT(a * DEG_D, 0, 0), .skip = q[4] < 0 ? SKIP_NY : 0,
           .solid = q[4] < 0, .lm_scale = 0.2, .tint = 0.62));
}

static void tower_glass(builder_t* b, double x, double z, double y0, double a)
{
  glass_block(b, V(x, y0 + 8.4, z), V(22.3, 16.75, 6.4),
              V(cos(a * DEG_D), 0, -sin(a * DEG_D)), V(0, 1, 0), 0.5, false);
}

/* The two towers: concrete slabs with glass volumes slotted between them */
static void build_towers(builder_t* b)
{
  /* right-hand tower, 117 m */
  static const double right[15][6] = {
    {-12.3, 5.1, -50.5, -36.3, -3.6, 80.6},
    {-19.0, -1.7, -41.8, -27.5, -3.6, 39.2},
    {-27.2, -18.9, -51.4, -35.4, 69.5, 116.7},
    {-27.2, 1.8, -51.4, -35.4, 92.6, 116.7},
    {10.4, 27.8, -55.9, -41.7, 14.4, 68.4},
    {26.3, 43.7, -58.6, -44.3, -3.6, 52.9},
    {5.1, 26.3, -57.5, -52, -3.6, 60},
    {-41.9, -39.2, -50.6, -36.4, -3.6, 32.2},
    {-42.0, -19.0, -50.7, -36.4, 32.2, 35.2}, /* portal */
    {-35.5, -32.8, -65.6, -51.3, -3.6, 25},
    {-35.6, -5.2, -65.7, -51.4, 25, 28},
    {-26.4, -16.8, -42.8, -32.8, 54.4, 58.5},
    {-26.4, -19, -45, -35, 35, 39.1},
    {-3.5, 6.2, -42.7, -32.7, 51.5, 61.5},
    {-2.5, 1.8, -36.3, -34.2, 20.5, 51.5},
  };
  for (int i = 0; i < 15; ++i) {
    tower_box(b, 15, right[i]);
  }
  tower_glass(b, -24.55, -35.5, 39.2, 17.4);
  tower_glass(b, -21.65, -36.4, 58.6, 17.4);
  tower_glass(b, -21.5, -36.4, 76.3, 17.4);
  tower_glass(b, 16.8, -51.8, 10.3, 17.4);
  tower_glass(b, 16.8, -51.8, 29.5, 17.4);
  /* the painted number on its front (left half of the decal atlas) */
  const double c = cos(15 * DEG_D), s = sin(15 * DEG_D);
#define FRONT(u, v, y) V((u) * c + (v) * s, (y), -(u) * s + (v) * c)
  const double uv[4][2] = {{0, 1}, {0.5, 1}, {0.5, 0}, {0, 0}};
  poly(b,
       (const v3_t[4]){FRONT(-18.3, -27.46, 13.2), FRONT(-1.9, -27.46, 13.2),
                       FRONT(-1.9, -27.46, 27), FRONT(-18.3, -27.46, 27)},
       4, M_CONC, OPT(.mesh = MESH_DECAL, .lm_scale = 0.2, .uv = uv));
#undef FRONT
  /* left-hand tower, 100 m: the upper part is turned a little */
  static const double base[3][6] = {
    {-96.3, -60.9, -39, -24.8, -3.6, 28.8},
    {-68.3, -59.9, -46.1, -40.2, -3.6, 28.9},
    {-81, -68.3, -41.2, -27, 28.8, 42.5},
  };
  static const double upper[6][6] = {
    {-64.1, -55.2, -62.8, -48.6, -3.6, 51},
    {-85.2, -76.4, -39.8, -25.6, 17.4, 65.1},
    {-85.5, -67.4, -41.2, -27, 77.2, 99.7},
    {-101.4, -92.6, -47.5, -33.2, -3.6, 44.6},
    {-64.7, -55.9, -41.1, -26.9, 61.9, 84.3},
    {-79.9, -56.6, -48.6, -24.5, 44.2, 48},
  };
  for (int i = 0; i < 3; ++i) {
    tower_box(b, 15, base[i]);
  }
  for (int i = 0; i < 6; ++i) {
    tower_box(b, 17.4, upper[i]);
  }
  static const double levels[3] = {27.5, 47.9, 66};
  for (int i = 0; i < 3; ++i) {
    tower_glass(b, -76.3, -8.1, levels[i], 17.4);
    tower_glass(b, -72.1, -23.7, levels[i], -72.6);
  }
}

static void ruin_block(builder_t* b, v3_t c, v3_t l, v3_t u, v3_t size,
                       double power)
{
  const v3_t ln = norm3(l), un = norm3(u);
  const v3_t up = norm3(sub3(un, mul3(ln, dot3(un, ln))));
  glass_block(b, c, size, ln, up, power, false);
}

/* broken concrete: tilted tops above steep sides */
static void mass(builder_t* b, const v3_t* top, const v3_t* foot, uint32_t n)
{
  loft(b, foot, top, n, M_CONC, OPT(.lm_scale = 0.5));
}

/* slabs that slid off the big block */
static void slid_slab(builder_t* b, const v3_t q[4], double t)
{
  const v3_t n = norm3(cross3(sub3(q[1], q[0]), sub3(q[3], q[0])));
  const v3_t d = mul3(n, n.y > 0 ? -t : t);
  v3_t under[4], cap[4];
  v2_t outline[4];
  for (int i = 0; i < 4; ++i) {
    under[i]   = add3(q[i], d);
    outline[i] = (v2_t){q[i].x, q[i].z};
  }
  loft(b, under, q, 4, M_CONC, OPT(.lm_scale = 0.5));
  const bool ccw = area2(outline, 4) > 0;
  for (int i = 0; i < 4; ++i) {
    cap[i] = add3(q[ccw ? i : 3 - i], d);
  }
  poly(b, cap, 4, M_CONC, OPT(.lm_scale = 0.3));
}

/* The collapsed quarter in the south-east and the sunken blocks in the
 * south-west */
static void build_ruins(builder_t* b)
{
  /* the big one first */
  ruin_block(b, V(-8.75, 13.6, 34.5), V(0.93, 0.14, -0.34),
             V(-0.11, 0.99, 0.12), V(22.1, 16.8, 12.9), 0.2);
  ruin_block(b, V(23.2, 12.0, 57.4), V(-0.55, -0.24, 0.80),
             V(-0.13, 0.97, 0.20), V(22.1, 16.8, 12.9), 0.2);
  ruin_block(b, V(25.4, 0.8, 20.9), V(-0.97, 0.21, 0.13), V(0.19, 0.97, -0.16),
             V(22.1, 16.8, 6.6), 0.3);
  ruin_block(b, V(31.8, 9.9, 24.7), V(-0.89, -0.43, 0.17),
             V(-0.45, 0.89, -0.09), V(22.1, 16.8, 6.6), 0.3);
  /* sunk to the upper corner: their floors stand steep */
  ruin_block(b, V(35.0, -3.6, 5.3), V(-0.10, 0.78, -0.62), V(0.43, 0.59, 0.68),
             V(22.1, 16.8, 12.9), 0.16);
  ruin_block(b, V(-50.15, -7.0, 66.9), V(0.54, 0.82, 0.20),
             V(-0.84, 0.51, 0.18), V(22.1, 16.8, 12.9), 0.16);
  ruin_block(b, V(-62.7, -7.0, 38.9), V(0.50, 0.82, -0.29),
             V(-0.40, 0.51, 0.76), V(22.1, 16.8, 12.9), 0.16);
  ruin_block(b, V(-75.85, -7.0, 75.6), V(0.54, 0.82, 0.20),
             V(-0.84, 0.51, 0.18), V(22.1, 16.8, 12.9), 0.16);
  ruin_block(b, V(-92.7, -7.0, 51.0), V(0.50, 0.82, -0.29),
             V(-0.40, 0.51, 0.76), V(22.1, 16.8, 12.9), 0.16);

  /* broken concrete: the foot of the walls moves in or out below the water */
  {
    const v3_t t[4]
      = {{5, 7.9, 21.4}, {-13, 6, 30.9}, {-4.1, 11, 48.6}, {13.8, 12.9, 39.1}};
    const v3_t f[4] = {
      {7.4, -3.6, 23.5}, {-11, -3.6, 33.2}, {-4, -3.6, 47}, {14.2, -3.6, 36.4}};
    mass(b, t, f, 4);
  }
  {
    const v3_t t[4] = {{-20.4, 4.45, 31.3},
                       {-14.6, 9.1, 50.3},
                       {-4.9, 10.5, 47},
                       {-13, 5.9, 30.9}};
    const v3_t f[4] = {{-21.8, -3.6, 28.8},
                       {-12, -3.6, 52.6},
                       {-4.4, -3.6, 48},
                       {-12, -3.6, 31}};
    mass(b, t, f, 4);
  }
  {
    const v3_t t[3]
      = {{-20.4, 4.45, 31.3}, {-13, 5.9, 30.9}, {-1.4, 7.2, 24.8}};
    const v3_t f[3] = {{-19.9, -3.6, 31.8}, {-11, -3.6, 33}, {0.8, -3.6, 26.9}};
    mass(b, t, f, 3);
  }
  { /* buttress along its foot */
    const v3_t t[4] = {{-20.4, 4.4, 31.25},
                       {-20.2, 4.4, 31.6},
                       {-0.7, 0.5, 26.9},
                       {-0.9, 0.5, 26.3}};
    const v3_t f[4] = {{-21.8, -3.6, 28.7},
                       {-20.5, -3.6, 33},
                       {0.4, -3.6, 28.4},
                       {-1.6, -3.6, 24.9}};
    mass(b, t, f, 4);
  }
  {
    const v3_t t[5] = {{15.5, 4.9, 40.5},
                       {4.1, 1.1, 47.3},
                       {12.4, 6.2, 62.2},
                       {28.8, 11.5, 51.1},
                       {19.2, 5.6, 34.1}};
    const v3_t f[5] = {{14, -3.6, 42},
                       {5.9, -3.6, 47.8},
                       {16.4, -3.6, 63.4},
                       {29, -3.6, 53},
                       {20, -3.6, 36}};
    mass(b, t, f, 5);
  }
  {
    const v3_t t[5] = {{20.5, 4.4, 15.3},
                       {12.2, 2.5, 20},
                       {11.3, 2.5, 22.5},
                       {13.6, 3.8, 26.9},
                       {24.1, 6.5, 22.6}};
    const v3_t f[5] = {{22.9, -3.6, 16.4},
                       {9.2, -3.6, 23.2},
                       {10, -3.6, 25},
                       {13.6, -3.6, 28},
                       {25, -3.6, 24}};
    mass(b, t, f, 5);
  }
  {
    const v3_t t[5] = {{13.6, 3.8, 26.9},
                       {9.6, 2.9, 29.2},
                       {10.2, 3.3, 30.5},
                       {15.3, 4.4, 32.8},
                       {24.1, 6.5, 22.6}};
    const v3_t f[5] = {{14, -3.6, 27},
                       {9, -3.6, 28.6},
                       {11.6, -3.6, 31.7},
                       {16, -3.6, 34},
                       {26, -3.6, 25}};
    mass(b, t, f, 5);
  }
  {
    const v3_t t[4] = {{18.1, 5.1, 30.9},
                       {13.5, 3.7, 28.7},
                       {15.3, 4.3, 32.8},
                       {19.6, 5.6, 34.3}};
    const v3_t f[4]
      = {{25, -3.6, 30.1}, {14, -3.6, 30}, {15.4, -3.6, 35.5}, {23, -3.6, 34}};
    mass(b, t, f, 4);
  }
  static const v3_t fallen[4][4] = {
    {{5.3, 7.9, 22.1}, {8.3, 9.7, 28}, {13.6, 3.8, 26.9}, {10.5, 2.2, 21}},
    {{17.9, 7.8, 34.5},
     {22.7, 12.5, 30.2},
     {21, 11.4, 27.1},
     {16.1, 6.8, 31.5}},
    {{11.1, 10.3, 33.1}, {12.8, 11.4, 36.2}, {18, 5.3, 35.4}, {16, 4.5, 32.3}},
    {{15.5, 0.8, 11.9},
     {16.4, 0.95, 13.8},
     {23.1, 3.0, 11.2},
     {21.1, 2.7, 8.1}},
  };
  for (int i = 0; i < 4; ++i) {
    slid_slab(b, fallen[i], i == 3 ? 2.6 : 0.9);
  }
  {
    const v3_t x = norm3(V(0.43, -0.27, -0.86));
    const v3_t u = norm3(V(0.18, 0.96, -0.21));
    obox(b, V(38.2, 3.0, 17.5), V(8, 7, 7), M_CONC,
         OPT(.axes     = AXES(x, norm3(sub3(u, mul3(x, dot3(u, x))))),
             .lm_scale = 0.4));
  }
  obox(
    b, V(21.9, -1.6, 3.6), V(7, 7, 4), M_CONC,
    OPT(.axes = AXES(norm3(V(-0.97, -0.25, -0.01)), norm3(V(-0.25, 0.97, 0))),
        .lm_scale = 0.5));
  /* tip of a drowned concrete arch */
  extrude(b, PTS({-9, -5}, {0.4, 0.95}, {1.5, -5}), 3, V(-41.6, 0, 27.4),
          norm3(V(0.93, 0, -0.36)), V(0, 1, 0), norm3(V(0.36, 0, 0.93)), 0.9,
          M_CONC, OPT(.lm_scale = 0.5, .tint = 0.2));

  /* five open portal frames leaning in parallel planes: foot, two upper
   * corners, foot */
  const v3_t n                    = norm3(V(0.42, 0.09, 0.9));
  static const v3_t portals[5][4] = {
    {{5.3, -0.8, 19.3},
     {1.4, 11.5, 19.9},
     {12.5, 15.3, 14.35},
     {16.45, 2.95, 13.7}},
    {{9.6, -1.3, 22.8},
     {2.8, 9.55, 25.0},
     {12.35, 16.6, 19.8},
     {19.25, 5.8, 17.6}},
    {{9.6, -0.35, 27.2},
     {5.05, 11.85, 28.2},
     {15.85, 16.35, 22.7},
     {20.5, 4.25, 21.65}},
    {{8.3, 3.0, 33.0},
     {9.65, 15.85, 31.15},
     {21.3, 13.85, 25.85},
     {20.05, 1.05, 27.7}},
    {{8.85, 5.2, 36.7},
     {12.85, 17.2, 33.65},
     {23.9, 12.35, 28.9},
     {20, 0.35, 31.9}},
  };
  for (int i = 0; i < 5; ++i) {
    const v3_t a = portals[i][0], p = portals[i][1], q = portals[i][2];
    const v3_t x = norm3(sub3(q, p)), y = norm3(sub3(p, a));
    const double w = len3(sub3(q, p)), h = len3(sub3(p, a)), t = 0.95;
    const double parts[3][4] = {{w / 2, h - t / 2, w, t},
                                {t / 2, (h - t - 3) / 2, t, h - t + 3},
                                {w - t / 2, (h - t - 3) / 2, t, h - t + 3}};
    for (int k = 0; k < 3; ++k) {
      const v3_t at
        = add3(add3(a, add3(mul3(x, parts[k][0]), mul3(y, parts[k][1]))),
               mul3(n, 0.24));
      obox(b, at, V(parts[k][2], parts[k][3], 0.48), M_CONC,
           OPT(.axes = AXES(x, y), .lm_scale = 0.6));
    }
  }
  /* the old road pier and flat pieces in the water */
  const opt_t pier = {.top = TOP(M_PAVING), .top_scale = 0.6};
  PRISM(-2, 1.2, &pier, {8.8, 4.5}, {12.1, 4.5}, {12.2, 9.9}, {8.8, 9.9});
  PRISM(-2, 1.45, &pier, {8.9, 10.3}, {12.2, 10.2}, {12.4, 14.7}, {9.0, 14.8});
  PRISM(-2, 2.1, &pier, {9.0, 15.0}, {12.3, 14.9}, {12.2, 20.6}, {9.1, 20.7});
  PRISM(-2, 0.31, &pier, {1.2, 14.5}, {-4, 11.5}, {-7, 16.7}, {-1.8, 19.7});
  PRISM(-2, 0.14, &pier, {-6.2, 13.4}, {-4.1, 10.4}, {-1.3, 10.9}, {-3, 14.5});
  PRISM(-2, 0.19, &pier, {-0.6, 17.6}, {0.9, 15}, {1.4, 15.4}, {-0.1, 17.9});
  PRISM(-2, 0.27, &pier, {-14.4, 16.9}, {-12.8, 16.3}, {-12.1, 18.0},
        {-13.7, 18.6});
  PRISM(-2, 0.15, &pier, {-12.9, 16.6}, {-11.7, 16.1}, {-11, 17.8},
        {-12.5, 18.3});
  PRISM(-2, 0.27, &pier, {-7.2, 21.2}, {-5.6, 20.6}, {-4.9, 22.3},
        {-6.5, 22.9});
  static const double pillars[14][4] = {
    {14.0, -16.6, 3.0, 1.6},    {13.2, -15.8, 1.6, 1.0},
    {12.7, -7.1, 2.18, 0.9},    {13.0, -6.4, 0.61, 0.9},
    {-23.9, -20.6, 2.07, 0.9},  {-23.1, -20.3, 1.19, 0.9},
    {-24.4, -20.4, 0.53, 0.9},  {-37.6, -27.6, 2.64, 0.9},
    {-36.6, -28.4, 1.16, 0.9},  {-21, -22.2, 0.17, 0.9},
    {-35.3, -27.6, 0.66, 0.85}, {52.6, -23.4, 3.02, 1.4},
    {54.4, -26.6, 0.9, 1.6},    {51, -29.2, 0.33, 1.6},
  };
  for (int i = 0; i < 14; ++i) {
    const double x = pillars[i][0], z = pillars[i][1], w = pillars[i][3];
    BOX(x - w / 2, x + w / 2, -2, pillars[i][2], z - w / 2, z + w / 2);
  }
  street_lamp(b, V(15.4, 4.6, 12.4), V(13.21, 13.0, 12.05), pale(24), 0.16, 16);
}

static void tile(builder_t* b, double x, double z, double w, double d, double y,
                 double a)
{
  const double c = cos(a), s = sin(a);
  const double corners[4][2]
    = {{-w / 2, -d / 2}, {w / 2, -d / 2}, {w / 2, d / 2}, {-w / 2, d / 2}};
  v2_t p[4];
  for (int i = 0; i < 4; ++i) {
    p[i] = (v2_t){x + c * corners[i][0] + s * corners[i][1],
                  z - s * corners[i][0] + c * corners[i][1]};
  }
  const v3_t t = V(c, 0, -s);
  prism(b, p, 4, -2, y, M_CONC, OPT(.top = TOP(M_PAVING), .t = &t));
}

/* Broken paving at the dock, the stepping slabs and the booth island */
static void build_causeway(builder_t* b)
{
  const double a = 13.5 * DEG_D; /* the broken paving is turned like the dock */
  static const double broken[13][3] = {
    {-33.9, 18.6, 0.15},   {-34.6, 19.9, 0.15},   {-33.0, 18.2, 0.15},
    {-33.05, 20.4, 0.23},  {-34.4, 20.8, 0.08},   {-33.3, 21.75, 0.2},
    {-36.25, 18.55, 0.08}, {-32.15, 21.55, 0.08}, {-30.85, 20.6, 0.08},
    {-38.3, 20.15, 0.19},  {-29.15, 18.3, 0.19},  {-31.25, 17.3, 0.19},
    {-31.85, 18.55, 0.08},
  };
  for (int i = 0; i < 13; ++i) {
    tile(b, broken[i][0], broken[i][1], 1.32, 1.3, broken[i][2], a);
  }
  {
    const v3_t t = V(cos(a), 0, -sin(a));
    prism(b, PTS({-33.1, 16.9}, {-35.8, 17.45}, {-35.1, 20.4}, {-33.5, 20.0}),
          4, -2, 0.15, M_CONC, OPT(.top = TOP(M_PAVING), .t = &t));
  }
  /* twelve slabs in a gentle curve, then a landing and four to the island */
  for (int i = 0; i < 12; ++i) {
    const double t = i / 11.0, x = lerpd(-32.55, -26.85, t),
                 z = lerpd(23.3, 39.85, t);
    tile(b, x, z, 3.1, 1.31, 0.17 + 0.05 * hash3(i, 7, 2), 18.8 * DEG_D);
  }
  tile(b, -26.05, 42.2, 3.0, 3.1, 0.16, 21 * DEG_D);
  static const double last[4][3] = {{-27.95, 42.85, 0.13},
                                    {-28.85, 43.25, 0.16},
                                    {-29.75, 43.5, 0.14},
                                    {-30.7, 43.85, 0.15}};
  for (int i = 0; i < 4; ++i) {
    tile(b, last[i][0], last[i][1], 0.8, 3.1, last[i][2], 21 * DEG_D);
  }
  /* collision only: the joints are narrower than a stride */
  add_solid(b,
            PTS({-34.6, 19.5}, {-33.0, 19.2}, {-31.2, 23.0}, {-25.6, 39.4},
                {-24.9, 42.6}, {-27.6, 43.6}, {-31.6, 45.0}, {-32.4, 43.0},
                {-28.4, 41.4}, {-28.2, 40.2}, {-33.9, 23.8}),
            11, -1, 0.12);
  for (int i = 0; i < 6; ++i) { /* a drowned second path */
    tile(b, -22.55 + i * 0.45, 20.6 + i * 1.32, 3.1, 1.25,
         -0.5 + 0.06 * hash3(i, 9, 1), 18.8 * DEG_D);
  }
  {
    const v3_t t = norm3(V(0.925, 0, -0.38));
    prism(b, PTS({-35.8, 49.8}, {-38.2, 43.8}, {-32.3, 41.4}, {-29.8, 47.4}), 4,
          -2, 0.18, M_CONC, OPT(.top = TOP(M_PAVING), .top_scale = 3, .t = &t));
  }
  static const double glows[12][2]
    = {{-35.0, 23.4}, {-34.0, 26.6}, {-32.9, 29.8}, {-31.8, 33.0},
       {-30.7, 36.2}, {-29.6, 39.4}, {-30.1, 23.2}, {-29.0, 26.4},
       {-27.9, 29.6}, {-26.8, 32.8}, {-25.7, 36.0}, {-24.6, 39.2}};
  for (int i = 0; i < 12; ++i) {
    lamp(V(glows[i][0], -0.45, glows[i][1]), 4.4, orange(8), -1, UP, 0, -2);
  }
}

static v3_t booth_point(const rot_t* turn, double x, double y, double z)
{
  const v3_t p = rot_apply(turn, V(x, y, z));
  return V(BOOTH[0] + p.x, BOOTH[1] + p.y, BOOTH[2] + p.z);
}

static void booth_box(builder_t* b, const rot_t* turn, v3_t p, v3_t size,
                      int mat, uint32_t skip, double tint, bool far)
{
  obox(b, booth_point(turn, p.x, p.y, p.z), size, mat,
       OPT(.skip = skip, .rot = ROT(BOOTH_YAW, 0, 0), .lm_scale = 1.5,
           .tint = tint, .far = far));
}

static void booth_bar(builder_t* b, const rot_t* turn, const rot_t* side,
                      double yaw, v3_t p, v3_t size, int mat)
{
  const v3_t c = rot_apply(side, p);
  obox(b, booth_point(turn, c.x, c.y, c.z), size, mat,
       OPT(.rot = ROT(yaw, 0, 0), .lm_scale = 1.5));
}

static void build_booth(builder_t* b)
{
  const double bx = BOOTH[0], y0 = BOOTH[1], bz = BOOTH[2];
  const rot_t turn = rotator(BOOTH_YAW, 0, 0);
#define RED(x, y, z, w, h, d)                                                  \
  booth_box(b, &turn, V(x, y, z), V(w, h, d), M_RED, 0, 0, false)
  booth_box(b, &turn, V(0, 0.07, 0), V(0.98, 0.14, 0.98), M_RED, SKIP_NY, 0,
            false);
  for (int i = 0; i < 4; ++i) {
    RED(i < 2 ? -0.42 : 0.42, 1.18, (i & 1) ? 0.42 : -0.42, 0.11, 2.1, 0.11);
  }
  RED(0, 2.2, 0, 0.96, 0.26, 0.96);
  RED(0, 2.345, 0, 1.04, 0.045, 1.04);
  RED(0, 2.4, 0, 0.9, 0.08, 0.9);
#undef RED
  static const double dome[8][2]
    = {{0.45, 2.43},  {0.445, 2.49}, {0.42, 2.545}, {0.375, 2.595},
       {0.31, 2.635}, {0.23, 2.665}, {0.13, 2.685}, {0.03, 2.69}};
  for (int i = 0; i < 7; ++i) { /* domed roof in curved steps */
    v3_t lo[4], hi[4];
    for (int k = 0; k < 2; ++k) {
      const double r = dome[i + k][0], h = dome[i + k][1];
      v3_t* q = k ? hi : lo;
      q[0]    = booth_point(&turn, -r, h, r);
      q[1]    = booth_point(&turn, r, h, r);
      q[2]    = booth_point(&turn, r, h, -r);
      q[3]    = booth_point(&turn, -r, h, -r);
    }
    for (int k = 0; k < 4; ++k) {
      poly(b, (const v3_t[4]){lo[k], lo[(k + 1) % 4], hi[(k + 1) % 4], hi[k]},
           4, M_RED, &NO_OPT);
    }
    if (i == 6) {
      poly(b, hi, 4, M_RED, &NO_OPT);
    }
  }
  for (int s = 0; s < 4; ++s) {
    const rot_t side = rotator(s * PI_D / 2, 0, 0);
    const double yaw = BOOTH_YAW + s * PI_D / 2;
#define BAR(x, y, z, w, h, d, mat)                                             \
  booth_bar(b, &turn, &side, yaw, V(x, y, z), V(w, h, d), mat)
    if (s != 0) { /* side 0: the door stands open */
      BAR(0, 0.46, 0.43, 0.75, 0.66, 0.035, M_RED);
      BAR(0, 0.24, 0.452, 0.56, 0.03, 0.02, M_RED);
      BAR(0, 0.7, 0.452, 0.56, 0.03, 0.02, M_RED);
      for (int i = 0; i <= 6; ++i) {
        BAR(0, 0.82 + i * 0.2, 0.435, 0.75, 0.032, 0.04, M_RED);
      }
      BAR(-0.135, 1.43, 0.435, 0.03, 1.24, 0.04, M_RED);
      BAR(0.135, 1.43, 0.435, 0.03, 1.24, 0.04, M_RED);
      BAR(-0.35, 1.43, 0.435, 0.055, 1.24, 0.048, M_RED);
      BAR(0.35, 1.43, 0.435, 0.055, 1.24, 0.048, M_RED);
    }
    static const double sign[4][3] = {{-0.34, 2.12, 0.486},
                                      {0.34, 2.12, 0.486},
                                      {0.34, 2.27, 0.486},
                                      {-0.34, 2.27, 0.486}};
    v3_t q[4], plate[4], front[4];
    const v3_t offset = rot_apply(&side, V(0, 0, 0.004));
    for (int k = 0; k < 4; ++k) {
      q[k]     = rot_apply(&side, V(sign[k][0], sign[k][1], sign[k][2]));
      plate[k] = booth_point(&turn, q[k].x, q[k].y, q[k].z);
      const v3_t raised = add3(q[k], offset);
      front[k]          = booth_point(&turn, raised.x, raised.y, raised.z);
    }
    poly(b, plate, 4, M_METAL, OPT(.tint = 0.2));
    /* the booth sign, top right of the decal atlas */
    const double uv[4][2] = {{0.5, 0.25}, {1, 0.25}, {1, 0}, {0.5, 0}};
    poly(b, front, 4, M_RED, OPT(.mesh = MESH_DECAL, .uv = uv));
    BAR(0, 2.375, 0.523, 0.12, 0.014, 0.012, M_BRASS);
    BAR(-0.042, 2.395, 0.523, 0.018, 0.03, 0.012, M_BRASS);
    BAR(0, 2.405, 0.523, 0.018, 0.045, 0.012, M_BRASS);
    BAR(0.042, 2.395, 0.523, 0.018, 0.03, 0.012, M_BRASS);
#undef BAR
  }
  /* telephone, handset, cord and shelf on the back wall */
  booth_box(b, &turn, V(0.05, 1.32, -0.33), V(0.3, 0.5, 0.12), M_DARK, 0, 0.1,
            false);
  booth_box(b, &turn, V(0.05, 0.98, -0.28), V(0.5, 0.03, 0.26), M_DARK, 0, 0.4,
            false);
  booth_box(b, &turn, V(-0.17, 1.38, -0.3), V(0.05, 0.24, 0.05), M_METAL, 0,
            0.1, false);
  {
    const v3_t cord[3]    = {booth_point(&turn, -0.17, 1.27, -0.29),
                             booth_point(&turn, -0.14, 1.0, -0.22),
                             booth_point(&turn, -0.08, 1.12, -0.3)};
    const double radii[3] = {0.01, 0.01, 0.01};
    tube(b, cord, radii, 3, 4, M_DARK, OPT(.no_tri = true));
  }
  booth_box(b, &turn, V(0, 2.05, 0), V(0.12, 0.02, 0.12), M_LAMP, 0, 0, true);
  {
    static const double feet[4][2]
      = {{-0.5, -0.5}, {0.5, -0.5}, {0.5, 0.5}, {-0.5, 0.5}};
    v2_t p[4];
    for (int i = 0; i < 4; ++i) {
      const v3_t q = booth_point(&turn, feet[i][0], 0, feet[i][1]);
      p[i]         = (v2_t){q.x, q.z};
    }
    add_solid(b, p, 4, y0, y0 + 2.7);
  }
  /* negative glow: it is not cut off by the booth's own glazing bars */
  lamp(V(bx, y0 + 2.0, bz), 6, V(11, 9.6, 7), cone(56), DOWN, -0.03, cone(8));
  state.lamps[state.lamp_count - 1].soft = 0.05;

  /* leaning utility pole with crossbars */
  const v3_t base = V(-36.35, 0.1, 46.35), top = V(-37.27, 5.1, 46.05);
  {
    const v3_t pts[3]     = {base, lerp3(base, top, 0.5), top};
    const double radii[3] = {0.105, 0.095, 0.08};
    tube(b, pts, radii, 3, 10, M_DARK, OPT(.tint = 0.02));
  }
  const v3_t x = norm3(V(0.38, 0.02, 0.92));
  static const double bars[5][2]
    = {{0.97, 0.75}, {0.87, 1.1}, {0.77, 0.8}, {0.66, 1.5}, {0.46, 1.0}};
  static const double insulators[4] = {-0.42, -0.25, 0.25, 0.42};
  for (int i = 0; i < 5; ++i) {
    const double t = bars[i][0], l = bars[i][1], h = 0.09;
    const v3_t tilt = V(-0.17, 0.98, 0.05);
    const v3_t u    = norm3(sub3(tilt, mul3(x, dot3(tilt, x))));
    obox(b, lerp3(base, top, t), V(l, h * 0.8, 0.07), M_DARK,
         OPT(.tint = 0.02, .axes = AXES(x, u), .no_lm = true, .far = true));
    for (int k = 0; k < 4; ++k) {
      const v3_t c = add3(lerp3(base, top, t), mul3(x, insulators[k] * l));
      cyl(b, c.x, c.z, c.y + 0.04, c.y + 0.15, 0.028, 0.02, M_DARK, 6,
          OPT(.far = true));
    }
  }
  {
    const v3_t c = add3(lerp3(base, top, 0.54), V(0.05, 0, 0.2));
    cyl(b, c.x, c.z, c.y - 0.22, c.y + 0.2, 0.12, 0.12, M_DARK, 12,
        OPT(.far = true));
  }
  {
    const v3_t mid = lerp3(base, top, 0.5);
    const v3_t pts[3]
      = {mid, add3(mid, V(0.25, 0.12, 0.3)), add3(mid, V(0.45, 0.13, 0.55))};
    const double radii[3] = {0.025, 0.022, 0.03};
    tube(b, pts, radii, 3, 6, M_DARK, OPT(.no_tri = true));
  }
  collide(b, -36.6, -36.1, 46.1, 46.6, 0.18, 3);
  /* the lamp that hangs in the air above the island */
  obox(b, V(-34.88, 8.42, 46.78), V(0.42, 0.12, 0.26), M_METAL,
       OPT(.rot = ROT(0.8, 0, 0), .far = true, .no_lm = true));
  obox(b, V(-34.88, 8.345, 46.78), V(0.3, 0.04, 0.18), M_LAMP,
       OPT(.rot = ROT(0.8, 0, 0), .skip = SKIP_PY, .far = true));
  lamp(V(-34.88, 8.26, 46.78), 14, warm(36), cone(30), V(-0.03, -1, -0.05), 0.3,
       cone(8));
}

static void plant_tree(builder_t* b, double x, double y, double z,
                       const tree_opt_t* o)
{
  double canopy[5];
  tree(b, x, y, z, o, canopy);
  if (o->leaves && state.emitter_count < MAX_EMITTERS) {
    memcpy(state.emitters[state.emitter_count++], canopy, sizeof(canopy));
  }
}

/* Height of the floor under a fallen leaf, negative over water */
static double leaf_floor(double x, double z)
{
  static const double decks[2][5]
    = {{-3.5, 2.3, -10.3, 3.3, 0.855}, {-9.0, -3.6, -2.9, 1.6, 0.855}};
  for (int i = 0; i < 2; ++i) {
    const double* d = decks[i];
    if (x > d[0] && x < d[1] && z > d[2] && z < d[3]) {
      return d[4];
    }
  }
  if (hypot2d(x + 0.7, z + 24.7) < 14.6 && z > -15.4 && !(x > 4 && z < -13)) {
    return 0.945;
  }
  if (hypot2d(x + 24, z) < 14.6 && x < -12.1 && x > -32) {
    return 0.235;
  }
  if (x < -56 && x > -66 && z > -3 && z < 13) {
    return 0.105;
  }
  return -1;
}

static void fallen_leaf(builder_t* b, rng_t* r, double x, double y, double z)
{
  const double size = 0.105 + rng(r) * 0.07;
  const double yaw  = rng(r) * TAU_D;
  const double tx   = (rng(r) - 0.5) * 0.4;
  const double tz   = (rng(r) - 0.5) * 0.4;
  const double seed = rng(r);
  add_leaf(b, V(x, y, z), size, yaw, tx, tz, seed, 0);
}

static void build_nature(builder_t* b)
{
  /* leafy maples: the start pair, the plaza tree, two east of the building,
   * the lit one in the garden */
  plant_tree(b, -13.9, 0.0, -7.2,
             &(tree_opt_t){.seed   = 53,
                           .top    = 10.9,
                           .radius = 0.36,
                           .leaves = 5000,
                           .crown  = 0.54,
                           .lean   = {0.05, 0.03}});
  plant_tree(b, -6.4, 0.8, -11.5,
             &(tree_opt_t){.seed   = 11,
                           .top    = 7.7,
                           .radius = 0.19,
                           .leaves = 3000,
                           .crown  = 0.6,
                           .fork   = 0.24});
  plant_tree(
    b, -14.8, -0.3, -19.3,
    &(tree_opt_t){
      .seed = 23, .top = 16.8, .radius = 0.46, .leaves = 7000, .crown = 0.52});
  plant_tree(
    b, 11.0, 0.2, -18.1,
    &(tree_opt_t){
      .seed = 37, .top = 16.0, .radius = 0.42, .leaves = 7000, .crown = 0.5});
  plant_tree(
    b, 10.7, 0.3, -16.3,
    &(tree_opt_t){
      .seed = 41, .top = 12.4, .radius = 0.32, .leaves = 6000, .crown = 0.46});
  /* rooted in the court floor, clear of the stone cube beside it */
  plant_tree(b, -59.8, 0.2, 7.3,
             &(tree_opt_t){.seed   = 67,
                           .top    = 15.4,
                           .radius = 0.27,
                           .leaves = 5000,
                           .crown  = 0.42,
                           .fork   = 0.36});
  /* bare trees on the plaza */
  plant_tree(b, -16.0, -0.3, 7.3,
             &(tree_opt_t){.seed   = 79,
                           .top    = 15.4,
                           .radius = 0.42,
                           .crown  = 0.5,
                           .limbs  = 11,
                           .lean   = {0.1, -0.05}});
  plant_tree(b, -20.6, -0.3, -12.6,
             &(tree_opt_t){.seed   = 71,
                           .top    = 15.6,
                           .radius = 0.42,
                           .crown  = 0.48,
                           .limbs  = 11,
                           .lean   = {0.13, 0.06}});

  /* boulders: centre and half size */
  static const double rocks[37][4] = {
    {12.8, -0.5, -12.6, 2.9},  {7.8, -0.7, -10.3, 2.3},
    {10.3, -1.5, -11.5, 2.3},  {-10, -0.7, -8.3, 1.8},
    {-10.7, -0.6, -11.1, 2.9}, {-13.3, -1.4, -15.5, 2.8},
    {-15.5, -1.2, -21.7, 2.8}, {-14.5, -1.7, -18.4, 2.8},
    {-10.7, -1.6, -12.3, 2.9}, {-3.8, -1.9, -10.9, 2.9},
    {-6.6, -1.3, 6.2, 2.1},    {-9.4, -0.9, -7, 0.9},
    {-8.8, -0.3, -5.7, 0.9},   {-7.6, -0.7, 5.5, 2.2},
    {-20.6, 0.6, 15.8, 1.8},   {-18.8, -0.7, 15.6, 1.8},
    {-23.2, 0, 16.8, 1.7},     {-24.9, 1.6, 13.2, 1.8},
    {-27, 0.7, 11.9, 1.9},     {-26.1, -0.4, 15, 1.8},
    {-29.1, -0.3, 12.9, 1.8},  {-31.4, -0.5, 12.6, 1.6},
    {-22.7, 0.7, 15.2, 1.7},   {-22, 0.2, 16.5, 1.9},
    {-21.4, -1, 18.6, 1.8},    {-23.2, 0, 17.8, 1.9},
    {-19.2, -0.1, 14.1, 1.3},  {-23.7, 0.6, 11.5, 1.3},
    {-24.9, 0.2, 17.4, 1.3},   {-61.8, 0.9, 11.8, 2.5},
    {-59.4, -0.6, 9.9, 2.6},   {-54.3, -0.6, 10.1, 2.4},
    {-59.6, 0, 1.4, 2.6},      {-55.5, -0.5, 4.7, 2.7},
    {-64.4, 0.1, 2.2, 2.6},    {-23.1, 0.6, -14.7, 1.8},
    {-30.3, 1.3, -14.4, 2.8},
  };
  for (int i = 0; i < 37; ++i) {
    const double x = rocks[i][0], y = rocks[i][1], z = rocks[i][2],
                 s  = rocks[i][3];
    const double rx = s * (0.98 + 0.14 * hash3(i, 1, 4));
    const double rz = s * (0.98 + 0.14 * hash3(i, 2, 4));
    rock(b, V(x, y - 0.1, z), V(rx, s * 0.68, rz), x * 3.1 + z, M_ROCK,
         s > 1.5 ? 5 : 4, &NO_OPT);
    if (z < 11 && x > -50) {
      collide(b, x - s * 0.6, x + s * 0.6, z - s * 0.6, z + s * 0.6, -1, 2);
    }
  }
  add_solid(b, PTS({-33, 11.8}, {-18, 13}, {-18, 20}, {-31.5, 16}), 4, -1, 2);
  rng_t r                           = {555};
  static const double bushes[19][4] = {
    {-30, 1.0, 12.4, 1.5},    {-29.1, 0.9, 13.4, 1.1},
    {-30.8, 0.9, 13.4, 1.1},  {-27.2, 0.8, 13.6, 1.1},
    {-24.7, 1.0, 15.8, 1.1},  {-25, 0.8, 15, 1.1},
    {-24.4, -0.3, 19.2, 1.1}, {-24.9, -0.3, 18.8, 1.1},
    {-26.5, -0.3, 17.2, 1.4}, {-28.6, -0.2, 15.0, 1.2},
    {-22.7, 0.3, 13, 1.1},    {-21.9, 0.2, 13.6, 1.0},
    {-22.1, 0.4, 11.9, 1.0},  {-26.1, 1.8, 12.5, 1.1},
    {-58.8, 0.8, 3.4, 0.65},  {-60.8, 0.3, 3.3, 0.65},
    {-58.8, 0.3, 10, 0.65},   {-57.0, 0.1, 7.2, 0.65},
    {-60.3, 0.1, 13.8, 0.65},
  };
  for (int i = 0; i < 19; ++i) {
    const double x = bushes[i][0], z = bushes[i][2], s = bushes[i][3];
    bush(b, x, bushes[i][1], z, s,
         (uint32_t)(int32_t)(js_round((x + z) * 10) + 900), s > 1 ? 1300 : 600);
  }

  /* fallen leaves: around the maples, across the crossing, on the plaza, some
   * afloat */
  static const double piles[8][4] = {
    {-5.2, -10.2, 4.2, 170}, {-3.2, -6.5, 2.0, 60}, {-4.5, -2.6, 3.4, 70},
    {-13.5, -5.8, 6, 260},   {-8, -1.5, 4, 40},     {-60, 6, 7, 240},
    {6, -12.5, 4, 40},       {-20, -3, 9, 14},
  };
  for (int k = 0; k < 8; ++k) {
    const double cx = piles[k][0], cz = piles[k][1], radius = piles[k][2];
    const int n = (int)piles[k][3];
    for (int i = 0; i < n; ++i) {
      const double a = rng(&r) * TAU_D;
      const double d = pow(rng(&r), 0.75) * radius;
      const double x = cx + cos(a) * d, z = cz + sin(a) * d;
      const double y = leaf_floor(x, z);
      if (y > 0) {
        fallen_leaf(b, &r, x, y + 0.012 + rng(&r) * 0.02, z);
      }
    }
  }
  for (int i = 0; i < 45; ++i) {
    const double x = -13 + rng(&r) * 9.4;
    const double z = -11 + rng(&r) * 8;
    if (leaf_floor(x, z) < 0) {
      fallen_leaf(b, &r, x, 0.008, z);
    }
  }
  /* leaves lying on the pool rocks */
  static const int perches[4] = {3, 4, 8, 12};
  for (int i = 0; i < 70; ++i) {
    const double* q = rocks[perches[i % 4]];
    const double x = q[0], y = q[1], z = q[2], s = q[3];
    const double a    = rng(&r) * TAU_D;
    const double d    = rng(&r) * s * 0.5;
    const double size = 0.09 + rng(&r) * 0.05;
    const double yaw  = rng(&r) * TAU_D;
    const double tx   = (rng(&r) - 0.5) * 0.9;
    const double tz   = (rng(&r) - 0.5) * 0.9;
    const double seed = rng(&r);
    add_leaf(b, V(x + cos(a) * d, y + s * 0.62 - d * d * 0.25, z + sin(a) * d),
             size, yaw, tx, tz, seed, 0);
  }
}

/* -------- everything that is only ever seen from far away: lit by the sky */

static void city_box(builder_t* b, const v3_t o, const v3_t axes[3], double x,
                     double y0, double y1, double z, double w, double d)
{
  const v3_t at
    = add3(add3(add3(o, mul3(axes[0], x)), mul3(axes[1], (y0 + y1) / 2)),
           mul3(axes[2], z));
  obox(b, at, V(w, y1 - y0, d), M_CITY, OPT(.axes = axes, .far = true));
}

static void build_megacity(builder_t* b, rng_t* r)
{
  const v3_t x     = norm3(V(-0.84, -0.2, 0.48));
  const v3_t tilt  = V(-0.2, 0.96, 0.1);
  const v3_t u     = norm3(sub3(tilt, mul3(x, dot3(tilt, x))));
  const v3_t z     = cross3(x, u);
  const v3_t o     = V(-9.8, 14.2, 157.5);
  const v3_t a3[3] = {x, u, z};
#define CAT(px, py, pz)                                                        \
  add3(add3(add3(o, mul3(x, (px))), mul3(u, (py))), mul3(z, (pz)))
#define CBOX(px, y0, y1, pz, w, d) city_box(b, o, a3, px, y0, y1, pz, w, d)
  CBOX(-4, -0.8, 0.3, 0, 38, 24);
  CBOX(15, -0.6, 0.5, 1, 22, 15);
  CBOX(20, 1.6, 2.3, 0, 13, 24);
  CBOX(-14, 1.3, 2.0, 1, 17, 28);
  CBOX(12, 4.2, 4.9, 2, 16, 9);
  /* open legs into the water, blocks hanging under the deck */
  static const double legs[8][3]
    = {{-19, -9, 5}, {-18, 8, 4.4}, {-9, -9, 4},   {-6, 9, 3.6},
       {4, -7, 4.6}, {7, 8, 3.4},   {15, -5, 3.6}, {19, 6, 3}};
  for (int i = 0; i < 8; ++i) {
    const double w = legs[i][2];
    CBOX(legs[i][0], -24, -0.8, legs[i][1], w, w * 1.1);
  }
  for (int i = 0; i < 16; ++i) {
    const double px = -18 + rng(r) * 36;
    const double y0 = -2.5 - rng(r) * 4;
    const double pz = -9 + rng(r) * 18;
    const double w  = 1.6 + rng(r) * 2.4;
    const double d  = 1.6 + rng(r) * 2.4;
    CBOX(px, y0, -0.8, pz, w, d);
  }
  /* towers in clusters: tall in the east, low terraces in the west */
  static const double towers[11][3]
    = {{-20, 9, 3},       {-17, 14, 3.2}, {-13.5, 19, 3.6}, {-6.5, 22, 2.6},
       {-4.2, 23.5, 2.4}, {-1.5, 15, 3},  {1.5, 13, 2.6},   {4.5, 10, 2.8},
       {7, 12.5, 1.8},    {10, 7, 3},     {14, 5.5, 4}};
  for (int i = 0; i < 11; ++i) {
    const double px = towers[i][0], h = towers[i][1], w = towers[i][2];
    double zs[2];
    zs[0] = -5 + rng(r) * 3;
    zs[1] = 3 + rng(r) * 5;
    for (int k = 0; k < 2; ++k) {
      const double pz   = zs[k];
      const double top  = h * (0.72 + rng(r) * 0.32);
      const double deep = w * (0.8 + rng(r) * 0.4);
      CBOX(px, 0, top, pz, w, deep);
      CBOX(px, top, top + 0.9, pz, w * 0.6, w * 0.5);
      if (rng(r) > 0.4) {
        const v3_t mast[2]
          = {CAT(px, top, pz), CAT(px, top + 2.5 + rng(r) * 2.5, pz)};
        const double radii[2] = {0.07, 0.03};
        tube(b, mast, radii, 2, 4, M_DARK, OPT(.far = true, .no_tri = true));
      }
    }
  }
  for (int i = 0; i < 44; ++i) {
    const double px = -22 + rng(r) * 45;
    const double y1 = 1.4 + rng(r) * 3.6;
    const double pz = -11 + rng(r) * 22;
    const double w  = 1.3 + rng(r) * 2.2;
    const double d  = 1.3 + rng(r) * 2.2;
    CBOX(px, 0, y1, pz, w, d);
  }
  {
    const v3_t pts[2]     = {CAT(-10, 0, -2), CAT(-10, 18, -2)};
    const double radii[2] = {2.7, 2.7};
    tube(b, pts, radii, 2, 20, M_CITY, OPT(.far = true, .no_tri = true));
  }
  {
    const v3_t pts[2]     = {CAT(-10, 18, -2), CAT(-10, 21.5, -2)};
    const double radii[2] = {2.0, 0.2};
    tube(b, pts, radii, 2, 20, M_DARK, OPT(.far = true, .no_tri = true));
  }
  {
    const v3_t pts[2]     = {CAT(22, 4.6, -13), CAT(22, 4.6, 13)};
    const double radii[2] = {2.4, 2.4};
    tube(b, pts, radii, 2, 16, M_CITY, OPT(.far = true, .no_tri = true));
  }
#undef CAT
#undef CBOX
}

/* Nearest height of the lighthouse island for things that stand on it */
static v3_t island_point(double u, double a)
{
  const double lx = LIGHTHOUSE[0], ly = LIGHTHOUSE[1], lz = LIGHTHOUSE[2];
  const double rad   = 1 + 0.1 * sin(3 * a + 1)
                       + 0.12 * (noise3(cos(a) * 3, sin(a) * 3, 3) - 0.5);
  const double x     = -376 + cos(a) * u * 108 * rad,
               z     = 150 + sin(a) * u * 158 * rad;
  const double south = smoothd(clampd((z - 165) / 60, 0, 1)),
               west  = smoothd(clampd((-330 - x) / 120, 0, 1));
  const double crown = lerpd(lerpd(23.5, 11.5, south), 17, west * (1 - south));
  double y = crown * smoothd(clampd((1 - u) / 0.42, 0, 1)) - 2 + 2.2 * (1 - u)
             + (fbm3(x * 0.03, 2, z * 0.03, 4) - 0.47) * 13
                 * clampd(4 * (1 - u), 0, 1);
  /* level ground at the tower */
  y = lerpd(ly - 0.3, y,
            smoothd(clampd((hypot2d(x - lx, z - lz) - 9) / 14, 0, 1)));
  return V(x, u >= 1 ? -2 : y, z);
}

static double island_ground(double x, double z)
{
  const double a = atan2((z - 150) / 158, (x + 376) / 108);
  double u       = 0.5;
  for (int i = 0; i < 24; ++i) {
    const v3_t p = island_point(u, a);
    u += (hypot2d(x + 376, z - 150) - hypot2d(p.x + 376, p.z - 150)) / 170;
  }
  return island_point(clampd(u, 0, 1), a).y;
}

#define ISLAND_NA 96
#define ISLAND_NR 30

static void build_island(builder_t* b, rng_t* r)
{
  const uint32_t stride = ISLAND_NA + 1;
  const uint32_t count  = stride * (ISLAND_NR + 1);
  v3_t* p               = (v3_t*)checked_malloc(count * sizeof(v3_t));
  for (int j = 0; j <= ISLAND_NR; ++j) {
    for (int i = 0; i <= ISLAND_NA; ++i) {
      p[(uint32_t)j * stride + (uint32_t)i]
        = island_point((double)j / ISLAND_NR, (double)i / ISLAND_NA * TAU_D);
    }
  }
  const uint32_t base = b->meshes[MESH_OPAQUE].vert_count;
  for (uint32_t k = 0; k < count; ++k) {
    const uint32_t i = k % stride, j = k / stride;
    const v3_t du = sub3(p[j * stride + MIN(i + 1, ISLAND_NA)],
                         p[j * stride + (i ? i - 1 : 0)]);
    const v3_t dv = sub3(p[MIN(j + 1, ISLAND_NR) * stride + i],
                         p[(j ? j - 1 : 0) * stride + i]);
    v3_t n        = norm3(cross3(du, dv));
    if (n.y < 0) {
      n = mul3(n, -1);
    }
    if (j == 0) {
      n = UP;
    }
    mesh_vert(b, MESH_OPAQUE, p[k], n, 0, 0, M_ISLAND, VF_FAR | VF_TRI, 0.5);
  }
  for (uint32_t j = 0; j < ISLAND_NR; ++j) {
    for (uint32_t i = 0; i < ISLAND_NA; ++i) {
      const uint32_t a = base + j * stride + i, d = base + (j + 1) * stride + i;
      mesh_tri(b, MESH_OPAQUE, a, a + 1, d + 1);
      mesh_tri(b, MESH_OPAQUE, a, d + 1, d);
    }
  }
  free(p);

  /* cliffs of big boulders on the side that faces the city */
  static const double cliffs[15][6] = {
    {-293.8, -0.7, 132.6, 14, 13, 9},  {-291.2, -3.4, 160.7, 9, 13, 14},
    {-297.3, -4.9, 106.8, 24, 13, 24}, {-262.7, -2.6, 89.4, 9, 4.5, 9},
    {-267.2, -6.4, 78.5, 8, 9, 7},     {-288.9, 4.3, 98.7, 13, 14, 8},
    {-292.8, 5.9, 84.8, 13, 8.5, 11},  {-284.8, -1.9, 117.7, 13, 14, 8},
    {-283.2, -1.9, 95, 13, 14, 8},     {-285, 3, 88.7, 13, 8.5, 11},
    {-293.1, 5.1, 78.3, 13, 14, 8},    {-281.3, 0.4, 67.3, 13, 8.5, 11},
    {-261.7, -2, 38.8, 10, 6.5, 9.5},  {-278.4, -2.1, 13, 12, 7.5, 12.5},
    {-262, 0.4, 58.4, 11, 8, 12.5},
  };
  for (int i = 0; i < 15; ++i) {
    const double* q = cliffs[i];
    rock(b, V(q[0], q[1], q[2]), V(q[3], q[4], q[5]), q[0] * 0.37 + q[2],
         M_ROCK, 4, OPT(.far = true, .tint = 0.05));
  }

  /* the lighthouse: plinth, tower, gallery rail and lantern */
  const double lx = LIGHTHOUSE[0], ly = LIGHTHOUSE[1], lz = LIGHTHOUSE[2];
  const double y  = ly - 0.5;
  const opt_t far = {.far = true};
#define TOWER_R(t) lerpd(3.7, 2.35, (t))
  cyl(b, lx, lz, y - 2, y + 1.2, 5.2, 5, M_CONC, 24, &far);
  static const double rings[5] = {0, 0.36, 0.47, 0.84, 1};
  for (int i = 0; i < 4; ++i) {
    cyl(b, lx, lz, y + 1.2 + 21 * rings[i], y + 1.2 + 21 * rings[i + 1],
        TOWER_R(rings[i]), TOWER_R(rings[i + 1]), i == 1 ? M_CONC : M_WHITE, 24,
        &far);
  }
  static const double windows[3][2] = {{4, 0.3}, {11, -0.4}, {17, 0.5}};
  for (int i = 0; i < 3; ++i) {
    const double h = windows[i][0], a = windows[i][1];
    obox(b,
         V(lx + cos(a) * TOWER_R(h / 21), y + 1.2 + h,
           lz + sin(a) * TOWER_R(h / 21)),
         V(0.35, 1.1, 0.6), M_DARK, OPT(.rot = ROT(-a, 0, 0), .far = true));
  }
#undef TOWER_R
  cyl(b, lx, lz, y + 22.2, y + 22.8, 3.5, 3.5, M_DARK, 24, &far);
  for (int i = 0; i < 16; ++i) {
    const double a = i / 16.0 * TAU_D;
    cyl(b, lx + cos(a) * 3.35, lz + sin(a) * 3.35, y + 22.8, y + 24, 0.06, 0.06,
        M_DARK, 4, &far);
  }
  cyl(b, lx, lz, y + 23.9, y + 24.05, 3.42, 3.42, M_DARK, 24,
      OPT(.far = true, .no_cap = true));
  cyl(b, lx, lz, y + 22.8, y + 26.6, 1.8, 1.8, M_ROOF, 14, &far);
  cyl(b, lx, lz, y + 24, y + 25.4, 0.5, 0.5, M_LAMP, 10, &far);
  for (int i = 0; i < 10; ++i) {
    const double a = i / 10.0 * TAU_D;
    cyl(b, lx + cos(a) * 1.88, lz + sin(a) * 1.88, y + 22.8, y + 26.6, 0.09,
        0.09, M_DARK, 4, &far);
  }
  cyl(b, lx, lz, y + 26.6, y + 27.1, 2.4, 2.3, M_DARK, 18, &far);
  cyl(b, lx, lz, y + 27.1, y + 28.7, 2.1, 0.25, M_DARK, 18, &far);
  cyl(b, lx, lz, y + 28.7, y + 30, 0.1, 0.05, M_DARK, 4, &far);

  /* keepers' village: gabled houses, dark but for a window or two */
  static const double houses[15][2] = {
    {-351.8, 207.4}, {-334.5, 230.1}, {-313.3, 81.7},  {-321.9, 119.2},
    {-342, 223.2},   {-333.2, 204.9}, {-326.8, 217.1}, {-316.5, 93.9},
    {-306.7, 55.2},  {-321.1, 66.2},  {-359.9, 222.3}, {-317.9, 108.2},
    {-318.6, 203.8}, {-331.2, 107},   {-306.4, 116},
  };
  for (int n = 0; n < 15; ++n) {
    const double x = houses[n][0], z = houses[n][1];
    const double gy = island_ground(x, z) - 0.3, yaw = n * 2.4;
    const rot_t rot   = rotator(yaw, 0, 0);
    const v3_t corner = V(x, gy, z);
#define HAT(px, py, pz) add3(corner, rot_apply(&rot, V(px, py, pz)))
    obox(b, HAT(0, 0.9, 0), V(4.8, 3.6, 6.2), n % 3 ? M_CONC : M_WHITE,
         OPT(.rot = ROT(yaw, 0, 0), .skip = SKIP_NY, .far = true));
    const v3_t q[6] = {HAT(-3, 2.5, -3.5), HAT(3, 2.5, -3.5), HAT(3, 2.5, 3.5),
                       HAT(-3, 2.5, 3.5),  HAT(0, 5, -3.5),   HAT(0, 5, 3.5)};
    static const int roof[4][5]
      = {{3, 1, 0, 4, 0}, {3, 3, 2, 5, 0}, {4, 0, 3, 5, 4}, {4, 2, 1, 4, 5}};
    for (int f = 0; f < 4; ++f) {
      v3_t face[4];
      for (int k = 0; k < roof[f][0]; ++k) {
        face[k] = q[roof[f][k + 1]];
      }
      poly(b, face, (uint32_t)roof[f][0], M_ROOF, &far);
    }
    if (n % 3 == 0) {
      for (int si = 0; si < 2; ++si) {
        const double s = si ? 1 : -1;
        obox(b, HAT(s * 2.42, 1.2, 0.9 * s), V(0.06, 0.9, 0.7), M_WARM,
             OPT(.rot = ROT(yaw, 0, 0), .far = true));
      }
    }
#undef HAT
  }
  /* round, wind-shaped trees (leaf seed >= 1 is dark green) */
  static const double trees[11][3] = {
    {-321.7, 111.4, 13}, {-320.6, 99.7, 12},  {-316, 41.5, 13},
    {-319.2, 60.5, 13},  {-309, 67.7, 12},    {-280.7, 57, 10},
    {-331, 182, 12},     {-308.6, 134.4, 13}, {-340, 70, 11},
    {-350, 130, 12},     {-345, 190, 11},
  };
  for (int i = 0; i < 11; ++i) {
    const double x = trees[i][0], z = trees[i][1], h = trees[i][2];
    const double gy = island_ground(x, z) - 0.4, radius = h * 0.42;
    cyl(b, x, z, gy, gy + h * 0.5, 0.4, 0.2, M_BARK, 6, &far);
    for (int k = 0; k < 420; ++k) {
      const double a    = rng(r) * TAU_D;
      const double e    = acos(2 * rng(r) - 1);
      const double d    = radius * (0.55 + 0.45 * cbrt(rng(r)))
                          * (0.8 + 0.4 * noise3(cos(a) * 2 + x, e * 2, z));
      const double size = 0.5 + rng(r) * 0.45;
      const double yaw  = rng(r) * TAU_D;
      const double tx   = (rng(r) - 0.5) * 2;
      const double tz   = (rng(r) - 0.5) * 2;
      const double seed = 1 + rng(r) * 0.9;
      add_leaf(b,
               V(x + cos(a) * sin(e) * d, gy + h * 0.58 + cos(e) * d * 0.85,
                 z + sin(a) * sin(e) * d),
               size, yaw, tx, tz, seed, 0.3);
    }
  }
}

static void far_pole(builder_t* b, v3_t base, v3_t top)
{
  const v3_t pts[2]     = {base, top};
  const double radii[2] = {0.14, 0.1};
  tube(b, pts, radii, 2, 6, M_BARK, OPT(.far = true));
  static const double arms[4] = {0.95, 0.85, 0.72, 0.5};
  for (int i = 0; i < 4; ++i) {
    obox(b, lerp3(base, top, arms[i]), V(1.4, 0.1, 0.1), M_DARK,
         OPT(.rot = ROT(0.9, 0, 0.1), .far = true));
  }
}

static void build_distance(builder_t* b)
{
  rng_t r = {808};
  /* megastructure city: a tilted platform on thick legs with towers on it */
  build_megacity(b, &r);
  /* the city that hangs upside down in the clouds */
  static const double hanging[2][10]
    = {{111.4, 88, 171.8, -0.33, 0.94, -0.12, 0.82, 0.35, 0.45, 1},
       {114.4, 85, 173.5, -0.34, 0.92, -0.18, 0.31, 0.29, 0.90, -1}};
  for (int c = 0; c < 2; ++c) {
    const double* q = hanging[c];
    const v3_t o = V(q[0], q[1], q[2]), u0 = V(q[3], q[4], q[5]);
    const v3_t x      = norm3(V(q[6], q[7], q[8]));
    const v3_t u      = norm3(sub3(u0, mul3(x, dot3(u0, x))));
    const v3_t z      = cross3(x, u);
    const double sign = q[9];
    for (int i = 0; i < 170; ++i) {
      const bool arm  = rng(&r) > 0.55;
      const double px = (rng(&r) - 0.5) * (arm ? 96 : 50);
      const double pz = (rng(&r) - 0.5) * (arm ? 6 : 38);
      const double e  = hypot2d(px / 42, pz / 24);
      const double h
        = (1.2 + pow(rng(&r), 1.8) * 17 * fmax(0.12, 1 - e)) * (arm ? 0.4 : 1);
      const double w    = 1.6 + rng(&r) * 3.2;
      const double deep = w * (0.7 + rng(&r) * 0.7);
      const v3_t at
        = add3(add3(add3(o, mul3(x, px)), mul3(z, pz)), mul3(u, sign * h / 2));
      obox(b, at, V(w, h + 1.6, deep), M_CITY,
           OPT(.axes = AXES(x, u), .far = true));
    }
  }
  /* low skylines on the horizon */
  static const double skylines[7][6] = {
    {-118, 262, -58, 240, 34, 14}, {-50, 244, -8, 226, 26, 28},
    {4, 225, 44, 256, 22, 13},     {80, 333, 132, 312, 30, 14},
    {150, 300, 190, 284, 26, 28},  {204, 292, 242, 326, 22, 13},
    {-190, 250, -150, 262, 16, 9},
  };
  for (int s = 0; s < 7; ++s) {
    const double* q    = skylines[s];
    const int n        = (int)q[4];
    const double h_max = q[5];
    for (int i = 0; i < n; ++i) {
      const double t    = (double)i / (n - 1);
      const double x    = lerpd(q[0], q[2], t) + (rng(&r) - 0.5) * 3;
      const double z    = lerpd(q[1], q[3], t) + (rng(&r) - 0.5) * 14;
      const double peak = exp(-pow((t - 0.45) / 0.09, 2));
      const double h    = 2.5 + rng(&r) * h_max * 0.36 + peak * h_max * 0.62;
      const double w    = 2 + rng(&r) * 3.6;
      const double yaw  = rng(&r);
      obox(b, V(x, h / 2 - 1, z), V(w, h + 2, w), M_CITY,
           OPT(.skip = SKIP_NY, .rot = ROT(yaw, 0, 0), .far = true));
      if (peak > 0.7) {
        cyl(b, x, z, h, h * 1.22, 0.22, 0.03, M_DARK, 4, OPT(.far = true));
      }
    }
  }
  /* drowned mooring blocks on the way out */
  obox(
    b, V(-109.7, -2.5, 63.4), V(10, 10, 10), M_CONC,
    OPT(.axes = AXES(norm3(V(-0.51, 0.32, 0.80)), norm3(V(0.38, 0.92, -0.13))),
        .far  = true));
  obox(
    b, V(-123.4, -2.4, 89.4), V(10, 10, 10), M_CONC,
    OPT(.axes = AXES(norm3(V(-0.62, 0.09, 0.78)), norm3(V(0.05, 0.99, -0.075))),
        .far  = true));
  far_pole(b, V(-110.4, 2.2, 63.7), V(-108.9, 6.9, 63.0));
  far_pole(b, V(-55, 5.2, 66), V(-51.3, 8.1, 64.6));
  far_pole(b, V(-90.4, 3.4, 58.2), V(-88, 6.4, 55.5));
  rock(b, V(-110.3, 1.9, 62.8), V(1.8, 1.5, 2), 5, M_ROCK, 3, OPT(.far = true));
  obox(b, V(-123.4, 3.1, 89.4), V(2.6, 0.5, 0.8), M_CONC,
       OPT(.rot = ROT(0.95, 0, 0), .far = true));
  {
    const v3_t pts[4]     = {V(-124.7, 2.5, 90.7), V(-124.7, 9, 90.6),
                             V(-124.85, 10.7, 89.9), V(-124.9, 10.9, 88.6)};
    const double radii[4] = {0.1, 0.06, 0.05, 0.04};
    tube(b, pts, radii, 4, 6, M_METAL, OPT(.far = true, .no_tri = true));
  }
  obox(b, V(-124.9, 10.85, 88.5), V(0.3, 0.1, 0.5), M_LAMP, OPT(.far = true));
  /* lighthouse island, 225 x 320 m, with its village */
  build_island(b, &r);
}

/* Long sagging cables: a, b, the height of the lowest part between them */
static void build_wires(builder_t* b)
{
  static const double wires[20][8] = {
    /* the pair that carries the hanging lamp, from the garden to the block */
    {-64.7, 19, 9, -34.9, 8.5, 46.8, 2.6, 0.014},
    {-34.9, 8.5, 46.8, 13.3, 17, 64, 3.2, 0.014},
    {-28.3, 7.8, 10.6, -21.2, 20.2, 33.6, 5, 0.012},
    {-28.1, 7.8, 10.2, -19.5, 19.8, 32.5, 6.2, 0.012},
    {-6.5, 20.2, 28, -4.6, 80.6, -36.3, 14, 0.018},
    {1.2, 7.9, -10.9, 8.4, 17.8, -17.7, 2, 0.012},
    {-61.8, 47.7, -6.7, -34, 58.5, -25.1, 8, 0.03},
    {-33, 12.9, -18.7, -25.5, 38.8, -22.1, 3, 0.02},
    {-29.7, 7.8, 3.3, -28, 6.7, -4, 1.3, 0.01},
    {-29.7, 7.8, 3.3, -27.9, 6.7, -4, 1.8, 0.01},
    {-67.7, 50.9, -30.1, -34, 58.5, -25, 5, 0.03},
    {-65.4, 28.9, -8.2, -33.9, 58.5, -25, 0, 0.03},
    {-61.7, 84, -9.8, -36.1, 55.8, -24.2, 8, 0.03},
    {-61.8, 48, -6.6, -25.3, 39.2, -22.1, 17, 0.03},
    {-54.2, 37.3, -9.7, -35.4, 116.3, -27.3, 2, 0.03},
    {-34, 54.5, -25, -27.8, 35.7, -22.8, 1.5, 0.025},
    {-37.1, 4.6, 46.1, -52.6, 7.4, 65.1, 2.6, 0.014},
    {-52.6, 7.4, 65.1, -88.6, 5.8, 56.2, 3.2, 0.02},
    {-88.6, 5.8, 56.2, -109.2, 6.3, 63.2, 2, 0.03},
    {-109.2, 6.3, 63.2, -292.7, 22.7, 99.7, 11, 0.05},
  };
  for (int i = 0; i < 20; ++i) {
    const double* q = wires[i];
    wire(b, V(q[0], q[1], q[2]), V(q[3], q[4], q[5]), q[6], q[7], 34, 1);
  }
}

/* Simple figure that only shows up in water reflections */
static void build_walker(builder_t* b)
{
  const opt_t o
    = {.mesh = MESH_WALKER, .far = true, .no_tri = true, .tint = 0.1};
  for (int i = 0; i < 2; ++i) {
    const double s        = i ? 0.11 : -0.11;
    const v3_t leg[3]     = {V(s, 0, 0), V(s, 0.42, 0.01), V(s * 0.8, 0.8, 0)};
    const double radii[3] = {0.065, 0.075, 0.1};
    tube(b, leg, radii, 3, 8, M_DARK, &o);
  }
  {
    const v3_t body[4]
      = {V(0, 0.78, 0), V(0, 1.02, 0), V(0, 1.3, 0.01), V(0, 1.4, 0)};
    const double radii[4] = {0.17, 0.16, 0.21, 0.08};
    tube(b, body, radii, 4, 12, M_DARK, &o);
  }
  for (int i = 0; i < 2; ++i) {
    const double s = i ? 0.24 : -0.24;
    const v3_t arm[3]
      = {V(s * 0.85, 1.3, 0), V(s, 1.02, 0), V(s * 1.05, 0.75, -0.03)};
    const double radii[3] = {0.06, 0.05, 0.04};
    tube(b, arm, radii, 3, 6, M_DARK, &o);
  }
  {
    const v3_t head[4]
      = {V(0, 1.41, 0), V(0, 1.48, 0), V(0, 1.57, 0), V(0, 1.64, 0)};
    const double radii[4] = {0.06, 0.11, 0.115, 0.05};
    tube(b, head, radii, 4, 10, M_DARK, &o);
  }
}

/* -------- soft fog banks: x, y, z, radius, opacity, seed, height, warmth */

static void fog_bank(rng_t* r, double x, double y, double z, double radius,
                     double opacity, double height)
{
  state.fog = RESERVE(state.fog, state.fog_cap, (state.fog_count + 1) * 8);
  float* f  = &state.fog[state.fog_count++ * 8];
  f[0]      = (float)x;
  f[1]      = (float)y;
  f[2]      = (float)z;
  f[3]      = (float)radius;
  f[4]      = (float)opacity;
  f[5]      = (float)rng(r);
  f[6]      = (float)height;
  f[7]      = 0;
}

static void build_fog(void)
{
  rng_t r                          = {2024};
  static const double banks[28][6] = {
    /* between and above the towers */
    {-35, 68, -30, 40, 0.65, 0.6},
    {-15, 72, -22, 38, 0.65, 0.7},
    {-25, 92, -20, 46, 0.75, 0.6},
    {-67, 74, 0, 42, 0.65, 0.6},
    {-60, 72, -12, 32, 0.45, 0.7},
    {-70, 92, 0, 44, 0.6, 0.5},
    {-46, 60, -22, 28, 0.4, 0.7},
    {5, 44, -20, 22, 0.35, 0.7},
    {16, 60, -38, 30, 0.45, 0.6},
    {-46, 40, -20, 20, 0.25, 0.6},
    {-5, 106, -30, 40, 0.6, 0.5},
    /* in the collapsed quarter */
    {11, 6, 14, 14, 0.5, 0.5},
    {30, 14, 20, 18, 0.65, 0.55},
    {23, 7, 40, 13, 0.6, 0.7},
    {16, 6, 27, 13, 0.62, 0.6},
    {16, 3, 17, 9, 0.5, 0.6},
    {6, 1.5, 17, 9, 0.4, 0.5},
    {18, 2.5, 34, 13, 0.55, 0.6},
    {28, 5, 10, 14, 0.5, 0.5},
    {38, 10, 30, 20, 0.5, 0.5},
    {20, 10, 24, 10, 0.32, 0.7},
    /* around the far cities */
    {-6, 12, 184, 40, 0.5, 0.45},
    {-67, 7, 220, 40, 0.5, 0.4},
    {-108, 0, 232, 40, 0.5, 0.4},
    {107, 12, 280, 44, 0.5, 0.4},
    {126, 4, 259, 44, 0.5, 0.4},
    {163, 12, 259, 44, 0.5, 0.4},
    {97, 0, 318, 44, 0.5, 0.4},
  };
  for (int i = 0; i < 28; ++i) {
    const double* q = banks[i];
    fog_bank(&r, q[0], q[1], q[2], q[3], q[4], q[5]);
  }
  for (int i = 0; i < 14; ++i) {
    const double a      = rng(&r) * TAU_D;
    const double d      = 70 + rng(&r) * 80;
    const double y      = 1 + rng(&r) * 3;
    const double radius = 16 + rng(&r) * 18;
    fog_bank(&r, -25 + cos(a) * d, y, 15 + sin(a) * d, radius, 0.22, 0.2);
  }
}

/* -------------------------------------------------------------------------- *
 * Collision: the walkable area as a grid of the highest solid surface below
 * head height. Steps are floors, anything higher is a wall.
 * -------------------------------------------------------------------------- */

static int compare_doubles(const void* a, const void* b)
{
  const double d = *(const double*)a - *(const double*)b;
  return d > 0 ? 1 : (d < 0 ? -1 : 0);
}

static void build_walk_grid(const builder_t* b)
{
  state.heights
    = (float*)checked_malloc((size_t)GRID_COLS * GRID_ROWS * sizeof(float));
  for (size_t i = 0; i < (size_t)GRID_COLS * GRID_ROWS; ++i) {
    state.heights[i] = -10;
  }
  for (uint32_t s = 0; s < b->solid_count; ++s) {
    const solid_t* solid = &b->solids[s];
    if (solid->y0 > 2.6) {
      continue; /* hanging parts: one walks underneath */
    }
    double z0 = 1e9, z1 = -1e9;
    for (uint32_t i = 0; i < solid->n; ++i) {
      z0 = fmin(z0, solid->poly[i].z);
      z1 = fmax(z1, solid->poly[i].z);
    }
    const int j0 = (int)fmax(0, ceil((z0 - GRID_Z) / GRID_CELL - 0.5));
    const int j1
      = (int)fmin(GRID_ROWS - 1, floor((z1 - GRID_Z) / GRID_CELL - 0.5));
    for (int j = j0; j <= j1; ++j) {
      const double z = GRID_Z + (j + 0.5) * GRID_CELL;
      double xs[MAX_POLY];
      uint32_t count = 0;
      for (uint32_t k = 0; k < solid->n; ++k) {
        const v2_t a = solid->poly[k], c = solid->poly[(k + 1) % solid->n];
        if ((a.z <= z) != (c.z <= z)) {
          xs[count++] = a.x + (z - a.z) / (c.z - a.z) * (c.x - a.x);
        }
      }
      qsort(xs, count, sizeof(double), compare_doubles);
      for (uint32_t k = 0; k + 1 < count; k += 2) {
        const int i0 = (int)fmax(0, ceil((xs[k] - GRID_X) / GRID_CELL - 0.5));
        const int i1 = (int)fmin(GRID_COLS - 1,
                                 floor((xs[k + 1] - GRID_X) / GRID_CELL - 0.5));
        for (int i = i0; i <= i1; ++i) {
          float* h = &state.heights[j * GRID_COLS + i];
          if (solid->y1 > *h) {
            *h = (float)solid->y1;
          }
        }
      }
    }
  }
  state.disc_count = 0;
  for (int j = -3; j <= 3; ++j) {
    for (int i = -3; i <= 3; ++i) {
      if (hypot2d(i, j) * GRID_CELL <= WALK_RADIUS + 0.02) {
        state.disc[state.disc_count][0]   = i;
        state.disc[state.disc_count++][1] = j;
      }
    }
  }
}

static double cell_at(int i, int j)
{
  return i < 0 || j < 0 || i >= GRID_COLS || j >= GRID_ROWS ?
           -10 :
           state.heights[j * GRID_COLS + i];
}

/* Floor that carries the body (a disc): the highest surface within a step */
static double ground_at(double x, double z, double feet)
{
  const int ci = (int)floor((x - GRID_X) / GRID_CELL),
            cj = (int)floor((z - GRID_Z) / GRID_CELL);
  double best  = -10;
  for (uint32_t k = 0; k < state.disc_count; ++k) {
    const double h = cell_at(ci + state.disc[k][0], cj + state.disc[k][1]);
    if (h <= feet + WALK_STEP && h > best) {
      best = h;
    }
  }
  return best;
}

/* Walkable if nothing within the body is higher than a step and the floor under
 * the feet is dry */
static bool walkable(double x, double z, double feet)
{
  const int ci   = (int)floor((x - GRID_X) / GRID_CELL),
            cj   = (int)floor((z - GRID_Z) / GRID_CELL);
  const double g = ground_at(x, z, feet);
  if (g < 0.05 || g < feet - 0.75) {
    return false;
  }
  for (uint32_t k = 0; k < state.disc_count; ++k) {
    if (cell_at(ci + state.disc[k][0], cj + state.disc[k][1]) > g + WALK_STEP) {
      return false;
    }
  }
  /* keep back from the water and from long drops */
  const double low = fmax(0.05, feet - 0.75);
  return cell_at(ci + 1, cj) >= low && cell_at(ci - 1, cj) >= low
         && cell_at(ci, cj + 1) >= low && cell_at(ci, cj - 1) >= low;
}

/* -------------------------------------------------------------------------- *
 * The world
 * -------------------------------------------------------------------------- */

static int compare_lamp_glow(const void* ctx, uint32_t a, uint32_t b)
{
  const lamp_t* lamps = (const lamp_t*)ctx;
  const double d      = fabs(lamps[b].vol) - fabs(lamps[a].vol);
  return d > 0 ? 1 : (d < 0 ? -1 : 0);
}

static void build_world(builder_t* b)
{
  state.lamp_count    = 0;
  state.emitter_count = 0;
  /* reserved up front: the largest mesh never has to be copied */
  mesh_t* m = &b->meshes[MESH_OPAQUE];
  m->verts  = RESERVE(m->verts, m->vert_cap, 590000);
  m->idx    = RESERVE(m->idx, m->idx_cap, 2990000);
  build_start(b);
  build_crossing(b);
  build_plaza(b);
  build_terrace(b);
  build_garden(b);
  build_towers(b);
  build_ruins(b);
  build_causeway(b);
  build_booth(b);
  build_nature(b);
  build_distance(b);
  build_wires(b);
  build_walker(b);
  /* lamps that glow or give highlights come first: only MAX_LAMPS of them are
   * evaluated live, always the same ones */
  uint32_t order[LAMP_CAPACITY];
  lamp_t sorted[LAMP_CAPACITY];
  for (uint32_t i = 0; i < state.lamp_count; ++i) {
    order[i] = i;
  }
  merge_sort(order, state.lamp_count, compare_lamp_glow, state.lamps);
  for (uint32_t i = 0; i < state.lamp_count; ++i) {
    sorted[i] = state.lamps[order[i]];
  }
  memcpy(state.lamps, sorted, state.lamp_count * sizeof(lamp_t));
  build_fog();
  build_walk_grid(b);
}

static void release_builder(void)
{
  builder_t* b = &state.builder;
  for (int i = 0; i < MESH_COUNT; ++i) {
    free(b->meshes[i].verts);
    free(b->meshes[i].idx);
  }
  free(b->faces);
  free(b->st);
  free(b->pv);
  free(b->solids);
  free(b->leaves);
  free(b->wires);
  memset(b, 0, sizeof(*b));
}

/* -------------------------------------------------------------------------- *
 * Scene data in GPU form
 * -------------------------------------------------------------------------- */

typedef struct {
  gpu_cluster_t* clusters;
  uint32_t cluster_count, cluster_cap;
  uint32_t* vertices; /* five words per vertex */
  uint32_t word_count, word_cap;
  uint32_t* triangles; /* one word of local indices per triangle */
  uint32_t tri_count;
  range_t ranges[MESH_COUNT];
} cluster_data_t;

/* Lamp bit mask of one cluster: which of the live lamps can reach it */
static uint32_t cluster_lamps(const double lo[3], const double hi[3],
                              v3_t centre, double radius)
{
  uint32_t mask = 0;
  for (uint32_t i = 0; i < MIN(state.lamp_count, MAX_LAMPS); ++i) {
    const lamp_t* l = &state.lamps[i];
    double d        = 0;
    for (int a = 0; a < 3; ++a) {
      const double e = fmax(fmax(lo[a] - l->p[a], 0), l->p[a] - hi[a]);
      d += e * e;
    }
    const double reach = l->radius * 2.5;
    if (d >= reach * reach) {
      continue;
    }
    /* outside the light cone (its highlight ends at cos - 0.3) nothing
     * arrives either */
    const v3_t v       = sub3(centre, V(l->p[0], l->p[1], l->p[2]));
    const double len   = len3(v);
    const double angle = acos(clampd(l->cos - 0.3, -1, 1))
                         + (len > radius ? asin(radius / len) : PI_D);
    if (angle >= PI_D
        || dot3(v, V(l->dir[0], l->dir[1], l->dir[2])) > len * cos(angle)) {
      mask |= 1u << i;
    }
  }
  return mask;
}

/* Cuts the meshes into clusters. Generated meshes are already in a spatially
 * coherent order, so a cluster is simply the next 64 triangles, or fewer when
 * they start to spread out. */
static void build_clusters(const builder_t* b, cluster_data_t* g, uint32_t s)
{
  uint32_t tris = 0;
  for (int m = 0; m < MESH_COUNT; ++m) {
    tris += b->meshes[m].idx_count / 3;
  }
  g->triangles = (uint32_t*)checked_malloc((size_t)tris * sizeof(uint32_t));
  uint32_t local[CLUSTER_TRIS * 3];
  double normals[CLUSTER_TRIS * 3];
  for (int mi = 0; mi < MESH_COUNT; ++mi) {
    const mesh_t* m      = &b->meshes[mi];
    const vertex_t* vert = m->verts;
    const uint32_t* idx  = m->idx;
    int32_t* stamp
      = (int32_t*)checked_malloc((size_t)m->vert_count * sizeof(int32_t));
    uint8_t* slot = (uint8_t*)checked_malloc(m->vert_count);
    for (uint32_t i = 0; i < m->vert_count; ++i) {
      stamp[i] = -1;
    }
    g->ranges[mi].first = g->cluster_count;
    uint32_t start      = 0;
    while (start < m->idx_count) {
      const int32_t id        = (int32_t)g->cluster_count;
      const vertex_t* v_first = &vert[idx[start]];
      const double dx = v_first->p[0] + 25, dy = v_first->p[1],
                   dz    = v_first->p[2];
      const double limit = 8 + 0.1 * sqrt(dx * dx + dy * dy + dz * dz);
      uint32_t n = 0, t = start;
      double lo[3] = {1e9, 1e9, 1e9}, hi[3] = {-1e9, -1e9, -1e9};
      for (; t < m->idx_count && t - start < CLUSTER_TRIS * 3; t += 3) {
        const double *a = vert[idx[t]].p, *c = vert[idx[t + 1]].p,
                     *d = vert[idx[t + 2]].p;
        double nlo[3], nhi[3];
        for (int k = 0; k < 3; ++k) {
          nlo[k] = fmin(fmin(fmin(lo[k], a[k]), c[k]), d[k]);
          nhi[k] = fmax(fmax(fmax(hi[k], a[k]), c[k]), d[k]);
        }
        if (t - start >= 36
            && fmax(fmax(nhi[0] - nlo[0], nhi[1] - nlo[1]), nhi[2] - nlo[2])
                 > limit) {
          break;
        }
        memcpy(lo, nlo, sizeof(lo));
        memcpy(hi, nhi, sizeof(hi));
        for (int k = 0; k < 3; ++k) {
          const uint32_t v = idx[t + k];
          if (stamp[v] != id) {
            stamp[v]   = id;
            slot[v]    = (uint8_t)n;
            local[n++] = v;
          }
        }
      }
      /* texture coordinates relative to the cluster */
      double u0 = 1e9, v0 = 1e9, u1 = -1e9, v1 = -1e9;
      for (uint32_t i = 0; i < n; ++i) {
        const double u = vert[local[i]].u, w = vert[local[i]].v;
        u0 = fmin(u0, u);
        u1 = fmax(u1, u);
        v0 = fmin(v0, w);
        v1 = fmax(v1, w);
      }
      const double uv_step = fmax(fmax(u1 - u0, v1 - v0), 1e-6) / 1048575;
      double size[3];
      for (int k = 0; k < 3; ++k) {
        size[k] = fmax(hi[k] - lo[k], 1e-6) / 65535;
      }
      const uint32_t first_vertex = g->word_count;
      g->vertices = RESERVE(g->vertices, g->word_cap, g->word_count + n * 5);
      for (uint32_t i = 0; i < n; ++i) {
        const vertex_t* v = &vert[local[i]];
        const double nx = v->n[0], ny = v->n[1], nz = v->n[2];
        const double sum = fabs(nx) + fabs(ny) + fabs(nz);
        const double l   = 1 / (sum != 0 ? sum : 1);
        double a = nx * l, c = ny * l; /* octahedral */
        if (nz < 0) {
          const double k = (1 - fabs(c)) * (a >= 0 ? 1 : -1);
          c              = (1 - fabs(a)) * (c >= 0 ? 1 : -1);
          a              = k;
        }
        const uint32_t u
          = (uint32_t)fmin(1048575, js_round((v->u - u0) / uv_step));
        const uint32_t w
          = (uint32_t)fmin(1048575, js_round((v->v - v0) / uv_step));
        uint32_t q[3];
        for (int k = 0; k < 3; ++k) {
          q[k] = (uint32_t)fmin(65535, js_round((v->p[k] - lo[k]) / size[k]));
        }
        uint32_t* out = &g->vertices[g->word_count];
        g->word_count += 5;
        out[0] = q[0] | q[1] << 16;
        out[1] = q[2] | (uint32_t)v->mat << 16 | (uint32_t)v->flags << 21
                 | (uint32_t)js_round(v->tint * 255) << 24;
        out[2] = (uint32_t)js_round((a * 0.5 + 0.5) * 4094)
                 | (uint32_t)js_round((c * 0.5 + 0.5) * 4094) << 12
                 | (u & 255u) << 24;
        out[3] = u >> 8 | w << 12;
        /* vertex lit: index of the texel that will hold this vertex's light;
         * otherwise lightmap coordinates */
        out[4]
          = v->flags & VF_PV ?
              (uint32_t)((int32_t)floor(v->lu * s)
                         + ((int32_t)floor(v->lv * s) - (int32_t)b->light_rows)
                             * (int32_t)s) :
              (uint32_t)js_round(v->lu * 65535)
                | (uint32_t)js_round(v->lv * 65535) << 16;
      }
      v3_t cone_sum          = {0, 0, 0};
      const uint32_t first_t = g->tri_count;
      uint32_t nn            = 0;
      for (uint32_t i = start; i < t; i += 3) {
        g->triangles[g->tri_count++] = slot[idx[i]]
                                       | (uint32_t)slot[idx[i + 1]] << 8
                                       | (uint32_t)slot[idx[i + 2]] << 16;
        const double *a = vert[idx[i]].p, *c = vert[idx[i + 1]].p,
                     *d = vert[idx[i + 2]].p;
        const v3_t e1   = V(c[0] - a[0], c[1] - a[1], c[2] - a[2]);
        const v3_t e2   = V(d[0] - a[0], d[1] - a[1], d[2] - a[2]);
        const v3_t x    = cross3(e1, e2);
        const double l  = sqrt(x.x * x.x + x.y * x.y + x.z * x.z);
        if (l > 1e-12) {
          normals[nn++] = x.x / l;
          normals[nn++] = x.y / l;
          normals[nn++] = x.z / l;
          cone_sum.x += x.x / l;
          cone_sum.y += x.y / l;
          cone_sum.z += x.z / l;
        }
      }
      const v3_t axis = norm3(cone_sum);
      double tight    = 1;
      for (uint32_t i = 0; i < nn; i += 3) {
        tight = fmin(tight, normals[i] * axis.x + normals[i + 1] * axis.y
                              + normals[i + 2] * axis.z);
      }
      const v3_t centre
        = V((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2);
      const double radius
        = hypot3d(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 2;
      g->clusters = RESERVE(g->clusters, g->cluster_cap, g->cluster_count + 1);
      g->clusters[g->cluster_count++] = (gpu_cluster_t){
        .center  = {(float)centre.x, (float)centre.y, (float)centre.z},
        .radius  = (float)radius,
        .base    = {(float)lo[0], (float)lo[1], (float)lo[2]},
        .uv_step = (float)uv_step,
        .size    = {(float)size[0], (float)size[1], (float)size[2]},
        .lamps   = cluster_lamps(lo, hi, centre, radius),
        .cone    = {(float)axis.x, (float)axis.y, (float)axis.z},
        .cutoff  = (float)(tight > 0.1 ? sqrt(1 - tight * tight) + 1e-3 : 1),
        .uv_base = {(float)u0, (float)v0},
        .first_vertex = first_vertex,
        .tris         = first_t << 7 | (t - start) / 3,
      };
      start = t;
    }
    g->ranges[mi].count = g->cluster_count - g->ranges[mi].first;
    free(stamp);
    free(slot);
  }
}

typedef struct {
  double key;
  int kind;
} leaf_key_t;

static int compare_leaf_keys(const void* ctx, uint32_t a, uint32_t b)
{
  const leaf_key_t* k = (const leaf_key_t*)ctx;
  return k[a].key < k[b].key ? -1 : (k[a].key > k[b].key ? 1 : 0);
}

static double spread_bits(int v)
{
  double r = 0, p = 1;
  for (int i = 0; i < 9; ++i) {
    r += ((v >> i) & 1) * p;
    p *= 8;
  }
  return r;
}

/* Leaves sorted along a space-filling curve and packed into clusters of 64 of
 * the same kind */
static uint32_t build_leaves(const builder_t* b, gpu_leaf_cluster_t** info_out,
                             uint32_t** data_out, uint32_t first_texel)
{
  const uint32_t count = b->leaf_count;
  leaf_key_t* keys
    = (leaf_key_t*)checked_malloc((size_t)count * sizeof(leaf_key_t));
  uint32_t* order = (uint32_t*)checked_malloc((size_t)count * sizeof(uint32_t));
  for (uint32_t i = 0; i < count; ++i) {
    const leaf_t* l = &b->leaves[i];
    const int kind
      = l->seed >= 1 ? 3 : (l->sway == 1 ? 0 : (l->sway == 0 ? 1 : 2));
    /* the grid cell of 1.6 m wraps every 820 m, wider than the scene */
    double cell[3];
    for (int a = 0; a < 3; ++a) {
      cell[a] = spread_bits((int)floor((l->p[a] + 400) / 1.6) & 511);
    }
    keys[i].kind = kind;
    keys[i].key  = kind * 268435456.0 + cell[0] * 4 + cell[1] * 2 + cell[2];
    order[i]     = i;
  }
  merge_sort(order, count, compare_leaf_keys, keys);

  /* cluster starts */
  uint32_t* starts
    = (uint32_t*)checked_malloc((size_t)(count + 1) * sizeof(uint32_t));
  uint32_t clusters = 0, size = 0;
  for (uint32_t i = 0; i < count; ++i) {
    const leaf_t* l = &b->leaves[order[i]];
    bool is_new     = clusters == 0 || size == LEAVES_PER_CLUSTER;
    if (!is_new) {
      const leaf_t* f = &b->leaves[order[starts[clusters - 1]]];
      is_new = keys[order[starts[clusters - 1]]].kind != keys[order[i]].kind
               || (size > 8
                   && hypot3d(f->p[0] - l->p[0], f->p[1] - l->p[1],
                              f->p[2] - l->p[2])
                        > 14);
    }
    if (is_new) {
      starts[clusters++] = i;
      size               = 0;
    }
    ++size;
  }
  starts[clusters] = count;

  uint32_t* data
    = (uint32_t*)checked_malloc((size_t)clusters * LEAVES_PER_CLUSTER * 16);
  memset(data, 0, (size_t)clusters * LEAVES_PER_CLUSTER * 16);
  gpu_leaf_cluster_t* info = (gpu_leaf_cluster_t*)checked_malloc(
    (size_t)clusters * sizeof(gpu_leaf_cluster_t));
  for (uint32_t n = 0; n < clusters; ++n) {
    double lo[3] = {1e9, 1e9, 1e9}, hi[3] = {-1e9, -1e9, -1e9}, big = 0;
    const uint32_t len = starts[n + 1] - starts[n];
    for (uint32_t k = 0; k < len; ++k) {
      const leaf_t* l = &b->leaves[order[starts[n] + k]];
      big             = fmax(big, l->size);
      for (int a = 0; a < 3; ++a) {
        lo[a] = fmin(lo[a], l->p[a]);
        hi[a] = fmax(hi[a], l->p[a]);
      }
    }
    double step[3];
    for (int a = 0; a < 3; ++a) {
      step[a] = fmax(hi[a] - lo[a], 1e-6) / 65535;
    }
    info[n] = (gpu_leaf_cluster_t){
      .center = {(float)((lo[0] + hi[0]) / 2), (float)((lo[1] + hi[1]) / 2),
                 (float)((lo[2] + hi[2]) / 2)},
      .radius = (float)(hypot3d(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 2
                        + big * 1.5),
      .base   = {(float)lo[0], (float)lo[1], (float)lo[2]},
      .max_size = (float)big,
      .size     = {(float)step[0], (float)step[1], (float)step[2]},
      .info     = (uint32_t)keys[order[starts[n]]].kind << 8 | len,
    };
    for (uint32_t k = 0; k < len; ++k) {
      const uint32_t i = order[starts[n] + k];
      const leaf_t* l  = &b->leaves[i];
      uint32_t* out    = &data[(n * LEAVES_PER_CLUSTER + k) * 4];
      uint32_t q[3], s[4];
      for (int a = 0; a < 3; ++a) {
        q[a] = (uint32_t)fmin(65535, js_round((l->p[a] - lo[a]) / step[a]));
      }
      for (int a = 0; a < 4; ++a) {
        s[a] = (uint32_t)(int32_t)js_round(clampd(l->q[a], -1, 1) * 127) & 255u;
      }
      out[0] = q[0] | q[1] << 16;
      out[1] = q[2] | (uint32_t)js_round(l->size / big * 255) << 16
               | (uint32_t)floor(fmod(l->seed, 1) * 256) << 24;
      out[2] = s[0] | s[1] << 8 | s[2] << 16 | s[3] << 24;
      out[3] = first_texel + i;
    }
  }
  free(starts);
  free(order);
  free(keys);
  *info_out = info;
  *data_out = data;
  return clusters;
}

/* Position and normal of everything that is lit per vertex or per leaf, in
 * texel order; only needed during the bake */
static float* bake_points(const builder_t* b)
{
  float* f = (float*)checked_malloc((size_t)(b->pv_count + b->leaf_count) * 16);
  uint32_t o = 0;
  for (uint32_t k = 0; k < b->pv_count; ++k) {
    const vertex_t* v = &b->meshes[b->pv[k].mesh].verts[b->pv[k].vert];
    const double x = v->n[0], y = v->n[1], z = v->n[2];
    const double sum = fabs(x) + fabs(y) + fabs(z);
    const double s   = 1 / (sum != 0 ? sum : 1);
    double a = x * s, c = y * s;
    if (z < 0) {
      const double t = (1 - fabs(c)) * (a >= 0 ? 1 : -1);
      c              = (1 - fabs(a)) * (c >= 0 ? 1 : -1);
      a              = t;
    }
    const uint32_t word = (uint32_t)js_round((a * 0.5 + 0.5) * 254)
                          | (uint32_t)js_round((c * 0.5 + 0.5) * 254) << 8;
    f[o]                = (float)v->p[0];
    f[o + 1]            = (float)v->p[1];
    f[o + 2]            = (float)v->p[2];
    memcpy(&f[o + 3], &word, sizeof(word));
    o += 4;
  }
  for (uint32_t i = 0; i < b->leaf_count; ++i) {
    const uint32_t word = 0xffffu;
    f[o]                = (float)b->leaves[i].p[0];
    f[o + 1]            = (float)b->leaves[i].p[1];
    f[o + 2]            = (float)b->leaves[i].p[2];
    memcpy(&f[o + 3], &word, sizeof(word));
    o += 4;
  }
  return f;
}

/* Atlas rectangle and bounding sphere of every lightmap chart, plus one for the
 * vertex and leaf rows */
static float* bake_charts(const builder_t* b, uint32_t s)
{
  float* f = (float*)checked_malloc((size_t)(b->face_count + 1) * 32);
  for (uint32_t i = 0; i < b->face_count; ++i) {
    const face_t* c      = &b->faces[i];
    const vertex_t* vert = &b->meshes[c->mesh].verts[c->first];
    double m[3]          = {0, 0, 0};
    for (int a = 0; a < 3; ++a) {
      for (uint32_t k = 0; k < c->n; ++k) {
        m[a] += vert[k].p[a];
      }
      m[a] /= c->n;
    }
    double r = 0;
    for (uint32_t k = 0; k < c->n; ++k) {
      r = fmax(r, hypot3d(vert[k].p[0] - m[0], vert[k].p[1] - m[1],
                          vert[k].p[2] - m[2]));
    }
    float* q = &f[i * 8];
    q[0]     = (float)((c->x - 1.0) / s);
    q[1]     = (float)((c->y - 1.0) / s);
    q[2]     = (float)((c->rw + 2.0) / s);
    q[3]     = (float)((c->rh + 2.0) / s);
    q[4]     = (float)m[0];
    q[5]     = (float)m[1];
    q[6]     = (float)m[2];
    q[7]     = (float)r;
  }
  float* q = &f[b->face_count * 8];
  memset(q, 0, 32);
  q[1] = (float)((double)b->light_rows / s);
  q[2] = 1;
  q[3] = (float)(1 - (double)b->light_rows / s);
  q[7] = 1e6f;
  return f;
}

/* -------------------------------------------------------------------------- *
 * WebGPU helpers
 * -------------------------------------------------------------------------- */

static WGPUStringView str_view(const char* s)
{
  return (WGPUStringView){s, strlen(s)};
}

static WGPUBuffer create_buffer(const char* label, uint64_t size,
                                WGPUBufferUsage usage)
{
  return wgpuDeviceCreateBuffer(state.device, &(WGPUBufferDescriptor){
                                                .label = str_view(label),
                                                .usage = usage,
                                                .size  = (size + 3) / 4 * 4,
                                              });
}

static WGPUBuffer create_buffer_with(const char* label, const void* data,
                                     uint64_t size, WGPUBufferUsage usage)
{
  WGPUBuffer buffer
    = create_buffer(label, size, usage | WGPUBufferUsage_CopyDst);
  wgpuQueueWriteBuffer(state.queue, buffer, 0, data, (size_t)size);
  return buffer;
}

static void release_buffer(WGPUBuffer* buffer)
{
  if (*buffer) {
    wgpuBufferDestroy(*buffer);
    wgpuBufferRelease(*buffer);
    *buffer = 0;
  }
}

static WGPUTexture create_texture(const char* label, WGPUTextureFormat format,
                                  uint32_t w, uint32_t h, uint32_t layers,
                                  uint32_t levels, uint32_t samples,
                                  WGPUTextureDimension dimension,
                                  WGPUTextureUsage usage)
{
  return wgpuDeviceCreateTexture(state.device, &(WGPUTextureDescriptor){
                                                 .label     = str_view(label),
                                                 .usage     = usage,
                                                 .dimension = dimension,
                                                 .size      = {w, h, layers},
                                                 .format    = format,
                                                 .mipLevelCount = levels,
                                                 .sampleCount   = samples,
                                               });
}

static WGPUTexture create_texture_2d(const char* label,
                                     WGPUTextureFormat format, uint32_t w,
                                     uint32_t h, uint32_t levels,
                                     WGPUTextureUsage usage)
{
  return create_texture(label, format, w, h, 1, levels, 1,
                        WGPUTextureDimension_2D, usage);
}

static void release_texture(WGPUTexture* texture)
{
  if (*texture) {
    wgpuTextureDestroy(*texture);
    wgpuTextureRelease(*texture);
    *texture = 0;
  }
}

/* count 0: all levels from level */
static WGPUTextureView texture_view(WGPUTexture texture, uint32_t level,
                                    uint32_t count,
                                    WGPUTextureViewDimension dimension)
{
  if (!count) {
    count = wgpuTextureGetMipLevelCount(texture) - level;
  }
  return wgpuTextureCreateView(
    texture,
    &(WGPUTextureViewDescriptor){
      .dimension       = dimension,
      .baseMipLevel    = level,
      .mipLevelCount   = count,
      .baseArrayLayer  = 0,
      .arrayLayerCount = dimension == WGPUTextureViewDimension_2DArray ?
                           wgpuTextureGetDepthOrArrayLayers(texture) :
                           1,
    });
}

static WGPUTextureView level_view(WGPUTexture texture, uint32_t level)
{
  return texture_view(texture, level, 1, WGPUTextureViewDimension_2D);
}

static WGPUBindGroupLayout create_layout(WGPUShaderStage visibility,
                                         const binding_kind_t* kinds,
                                         uint32_t count)
{
  WGPUBindGroupLayoutEntry entries[16];
  uint32_t n = 0;
  for (uint32_t i = 0; i < count; ++i) {
    if (kinds[i] == BK_NONE) {
      continue;
    }
    WGPUBindGroupLayoutEntry* e = &entries[n++];
    *e = (WGPUBindGroupLayoutEntry){.binding = i, .visibility = visibility};
    switch (kinds[i]) {
      case BK_UNIFORM:
      case BK_DYNAMIC:
        e->buffer.type             = WGPUBufferBindingType_Uniform;
        e->buffer.hasDynamicOffset = kinds[i] == BK_DYNAMIC;
        break;
      case BK_READ:
        e->buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
        break;
      case BK_WRITE:
        e->buffer.type = WGPUBufferBindingType_Storage;
        break;
      case BK_SAMPLER:
        e->sampler.type = WGPUSamplerBindingType_Filtering;
        break;
      case BK_COMPARE:
        e->sampler.type = WGPUSamplerBindingType_Comparison;
        break;
      case BK_STORE_RGBA8:
      case BK_STORE_RGBA16F:
      case BK_STORE_R32F:
      case BK_STORE_RGBA8_3D:
        e->storageTexture.access = WGPUStorageTextureAccess_WriteOnly;
        e->storageTexture.format
          = kinds[i] == BK_STORE_RGBA16F ? HDR_FORMAT :
            kinds[i] == BK_STORE_R32F    ? WGPUTextureFormat_R32Float :
                                           WGPUTextureFormat_RGBA8Unorm;
        e->storageTexture.viewDimension = kinds[i] == BK_STORE_RGBA8_3D ?
                                            WGPUTextureViewDimension_3D :
                                            WGPUTextureViewDimension_2D;
        break;
      default:
        e->texture.viewDimension
          = kinds[i] == BK_ARRAY  ? WGPUTextureViewDimension_2DArray :
            kinds[i] == BK_VOLUME ? WGPUTextureViewDimension_3D :
                                    WGPUTextureViewDimension_2D;
        e->texture.sampleType
          = kinds[i] == BK_UINT ? WGPUTextureSampleType_Uint :
            kinds[i] == BK_RAW  ? WGPUTextureSampleType_UnfilterableFloat :
            kinds[i] == BK_DEPTH || kinds[i] == BK_DEPTH_MS ?
                                 WGPUTextureSampleType_Depth :
                                 WGPUTextureSampleType_Float;
        e->texture.multisampled = kinds[i] == BK_DEPTH_MS;
        break;
    }
  }
  return wgpuDeviceCreateBindGroupLayout(state.device,
                                         &(WGPUBindGroupLayoutDescriptor){
                                           .entryCount = n,
                                           .entries    = entries,
                                         });
}

#define LAYOUT(visibility, ...)                                                \
  create_layout(visibility, (const binding_kind_t[]){__VA_ARGS__},             \
                sizeof((binding_kind_t[]){__VA_ARGS__})                        \
                  / sizeof(binding_kind_t))

static WGPUBindGroup create_bind_group(WGPUBindGroupLayout layout,
                                       const res_t* res, uint32_t count)
{
  WGPUBindGroupEntry entries[16];
  WGPUTextureView views[16];
  uint32_t n = 0, view_count = 0;
  for (uint32_t i = 0; i < count; ++i) {
    const res_t* r = &res[i];
    if (!r->buffer && !r->texture && !r->sampler) {
      continue;
    }
    WGPUBindGroupEntry* e = &entries[n++];
    *e                    = (WGPUBindGroupEntry){.binding = i};
    if (r->buffer) {
      e->buffer = r->buffer;
      e->size   = r->size ? r->size : WGPU_WHOLE_SIZE;
    }
    else if (r->texture) {
      views[view_count] = texture_view(
        r->texture, r->level, r->level_count,
        r->dimension ? r->dimension : WGPUTextureViewDimension_2D);
      e->textureView = views[view_count++];
    }
    else {
      e->sampler = r->sampler;
    }
  }
  WGPUBindGroup group
    = wgpuDeviceCreateBindGroup(state.device, &(WGPUBindGroupDescriptor){
                                                .layout     = layout,
                                                .entryCount = n,
                                                .entries    = entries,
                                              });
  for (uint32_t i = 0; i < view_count; ++i) {
    wgpuTextureViewRelease(views[i]);
  }
  return group;
}

#define BIND(layout, ...)                                                      \
  create_bind_group(layout, (const res_t[]){__VA_ARGS__},                      \
                    sizeof((res_t[]){__VA_ARGS__}) / sizeof(res_t))

static void release_bind_group(WGPUBindGroup* group)
{
  WGPU_RELEASE_RESOURCE(BindGroup, *group)
}

static WGPUShaderModule create_shader(const char* const* parts, uint32_t count)
{
  size_t length = 1;
  for (uint32_t i = 0; i < count; ++i) {
    length += strlen(parts[i]) + 1;
  }
  char* source = (char*)checked_malloc(length);
  char* out    = source;
  for (uint32_t i = 0; i < count; ++i) {
    const size_t n = strlen(parts[i]);
    memcpy(out, parts[i], n);
    out += n;
    *out++ = '\n';
  }
  *out                    = '\0';
  WGPUShaderModule module = wgpu_create_shader_module(state.device, source);
  free(source);
  return module;
}

#define SHADER(...)                                                            \
  create_shader((const char*[]){__VA_ARGS__},                                  \
                sizeof((const char*[]){__VA_ARGS__}) / sizeof(char*))

/* The scene passes share these chunks; with subgroups, lamp data is fetched
 * once per wave */
#define COMMON_WGSL                                                            \
  (state.has_subgroups ? subgroups_enable_wgsl : ""), common_wgsl_part1,       \
    common_wgsl_part2,                                                         \
    (state.has_subgroups ? all_lamps_subgroups_wgsl : all_lamps_wgsl),         \
    common_wgsl_part3
#define GEOMETRY_WGSL                                                          \
  geometry_wgsl, cluster_wgsl, cluster_fetch_wgsl, packlight_wgsl

static WGPUPipelineLayout
create_pipeline_layout(const WGPUBindGroupLayout* groups, uint32_t count)
{
  return wgpuDeviceCreatePipelineLayout(state.device,
                                        &(WGPUPipelineLayoutDescriptor){
                                          .bindGroupLayoutCount = count,
                                          .bindGroupLayouts     = groups,
                                        });
}

static WGPUComputePipeline
create_compute(const char* label, WGPUShaderModule module, const char* entry,
               WGPUBindGroupLayout group, const WGPUConstantEntry* constants,
               uint32_t constant_count)
{
  WGPUPipelineLayout layout = create_pipeline_layout(&group, 1);
  WGPUComputePipeline pipeline = wgpuDeviceCreateComputePipeline(
    state.device, &(WGPUComputePipelineDescriptor){
                    .label   = str_view(label),
                    .layout  = layout,
                    .compute = {
                      .module        = module,
                      .entryPoint    = str_view(entry),
                      .constantCount = constant_count,
                      .constants     = constants,
                    },
                  });
  wgpuPipelineLayoutRelease(layout);
  return pipeline;
}

static void end_compute(WGPUComputePassEncoder pass)
{
  wgpuComputePassEncoderEnd(pass);
  wgpuComputePassEncoderRelease(pass);
}

static void end_render(WGPURenderPassEncoder pass)
{
  wgpuRenderPassEncoderEnd(pass);
  wgpuRenderPassEncoderRelease(pass);
}

static void submit(WGPUCommandEncoder encoder)
{
  WGPUCommandBuffer command = wgpuCommandEncoderFinish(encoder, NULL);
  wgpuQueueSubmit(state.queue, 1, &command);
  wgpuCommandBufferRelease(command);
  wgpuCommandEncoderRelease(encoder);
}

static WGPUCommandEncoder create_encoder(void)
{
  return wgpuDeviceCreateCommandEncoder(state.device, NULL);
}

static void dispatch(WGPUComputePassEncoder pass, WGPUComputePipeline pipeline,
                     WGPUBindGroup group, uint32_t x, uint32_t y, uint32_t z)
{
  wgpuComputePassEncoderSetPipeline(pass, pipeline);
  wgpuComputePassEncoderSetBindGroup(pass, 0, group, 0, NULL);
  wgpuComputePassEncoderDispatchWorkgroups(pass, x, y, z);
}

static void dispatch_at(WGPUComputePassEncoder pass,
                        WGPUComputePipeline pipeline, WGPUBindGroup group,
                        uint32_t offset, uint32_t x, uint32_t y)
{
  wgpuComputePassEncoderSetPipeline(pass, pipeline);
  wgpuComputePassEncoderSetBindGroup(pass, 0, group, 1, &offset);
  wgpuComputePassEncoderDispatchWorkgroups(pass, x, y, 1);
}

static void copy_to_texture(WGPUCommandEncoder encoder, WGPUBuffer buffer,
                            uint64_t offset, uint32_t bytes_per_row,
                            uint32_t rows, WGPUTexture texture, uint32_t level,
                            uint32_t layer, uint32_t w, uint32_t h)
{
  wgpuCommandEncoderCopyBufferToTexture(
    encoder,
    &(WGPUTexelCopyBufferInfo){
      .layout = {
        .offset       = offset,
        .bytesPerRow  = bytes_per_row,
        .rowsPerImage = rows,
      },
      .buffer = buffer,
    },
    &(WGPUTexelCopyTextureInfo){
      .texture  = texture,
      .mipLevel = level,
      .origin   = {0, 0, layer},
      .aspect   = WGPUTextureAspect_All,
    },
    &(WGPUExtent3D){w, h, 1});
}

static uint32_t groups8(uint32_t n)
{
  return (MAX(n, 1u) + 7) / 8;
}

static uint32_t blocks_of(uint32_t size, uint32_t level)
{
  return MAX(1u, (MAX(size >> level, 1u) + 3) / 4);
}

static uint32_t stride_of(uint32_t blocks, uint32_t bytes)
{
  return (blocks * bytes + 255) / 256 * 256;
}

static uint32_t log2u(uint32_t v)
{
  uint32_t n = 0;
  while (v >>= 1) {
    ++n;
  }
  return n;
}

/* -------------------------------------------------------------------------- *
 * Device resources: samplers, layouts, generator pipelines
 * -------------------------------------------------------------------------- */

static void init_samplers(void)
{
  const WGPUSamplerDescriptor linear = {
    .addressModeU  = WGPUAddressMode_ClampToEdge,
    .addressModeV  = WGPUAddressMode_ClampToEdge,
    .addressModeW  = WGPUAddressMode_ClampToEdge,
    .magFilter     = WGPUFilterMode_Linear,
    .minFilter     = WGPUFilterMode_Linear,
    .mipmapFilter  = WGPUMipmapFilterMode_Linear,
    .lodMaxClamp   = 32,
    .maxAnisotropy = 1,
  };
  WGPUSamplerDescriptor desc = linear;
  state.samplers.clamp       = wgpuDeviceCreateSampler(state.device, &desc);
  desc.addressModeU          = WGPUAddressMode_Repeat;
  desc.maxAnisotropy         = 8;
  state.samplers.sky         = wgpuDeviceCreateSampler(state.device, &desc);
  desc.addressModeV          = WGPUAddressMode_Repeat;
  desc.addressModeW          = WGPUAddressMode_Repeat;
  state.samplers.repeat      = wgpuDeviceCreateSampler(state.device, &desc);
  desc                       = linear;
  desc.mipmapFilter          = WGPUMipmapFilterMode_Nearest;
  desc.compare               = WGPUCompareFunction_LessEqual;
  state.samplers.shadow      = wgpuDeviceCreateSampler(state.device, &desc);
}

static void init_layouts(void)
{
  const WGPUShaderStage vf = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment;
  const WGPUShaderStage cs = WGPUShaderStage_Compute;
  state.layouts.frame
    = LAYOUT(vf, BK_UNIFORM, BK_SAMPLER, BK_SAMPLER, BK_SAMPLER, BK_COMPARE,
             BK_TEX, BK_TEX, BK_TEX, BK_ARRAY, BK_ARRAY, BK_TEX, BK_TEX,
             BK_DEPTH, BK_TEX, BK_TEX);
  state.layouts.geo   = LAYOUT(vf, BK_READ, BK_READ, BK_READ, BK_READ);
  state.layouts.leaf  = LAYOUT(vf, BK_READ, BK_READ, BK_READ, BK_READ);
  state.layouts.read  = LAYOUT(vf, BK_READ);
  state.layouts.model = LAYOUT(vf, BK_UNIFORM);
  state.layouts.view  = LAYOUT(vf, BK_DYNAMIC);
  state.layouts.depth_leaf
    = LAYOUT(vf, BK_READ, BK_READ, BK_READ, BK_TEX, BK_SAMPLER);
  state.layouts.tex      = LAYOUT(vf, BK_TEX);
  state.layouts.tex2     = LAYOUT(vf, BK_TEX, BK_TEX);
  state.layouts.post     = LAYOUT(vf, BK_TEX, BK_SAMPLER);
  state.layouts.depth_ms = LAYOUT(vf, BK_DEPTH_MS);
  state.layouts.depth_1s = LAYOUT(vf, BK_DEPTH);
  state.layouts.cull     = LAYOUT(cs, BK_DYNAMIC, BK_READ, BK_READ, BK_WRITE,
                                  BK_WRITE, BK_WRITE, BK_RAW);
  state.layouts.hiz      = LAYOUT(cs, BK_DEPTH, BK_STORE_R32F);
  state.layouts.mask     = LAYOUT(cs, BK_UNIFORM, BK_RAW, BK_STORE_R32F);
  state.layouts.raw      = LAYOUT(vf, BK_RAW);
  state.layouts.hiz_down = LAYOUT(cs, BK_RAW, BK_STORE_R32F);
  state.layouts.sim      = LAYOUT(cs, BK_UNIFORM, BK_WRITE, BK_RAW);
  /* texture generators */
  state.layouts.gen   = LAYOUT(cs, BK_UNIFORM, BK_STORE_RGBA8);
  state.layouts.from  = LAYOUT(cs, BK_RAW, BK_STORE_RGBA8);
  state.layouts.mip16 = LAYOUT(cs, BK_RAW, BK_STORE_RGBA16F);
  state.layouts.block = LAYOUT(cs, BK_DYNAMIC, BK_WRITE, BK_RAW);
  state.layouts.to    = LAYOUT(cs, BK_NONE, BK_STORE_RGBA8);
  state.layouts.to3   = LAYOUT(cs, BK_NONE, BK_STORE_RGBA8_3D);
  state.layouts.sky
    = LAYOUT(cs, BK_DYNAMIC, BK_STORE_RGBA16F, BK_VOLUME, BK_SAMPLER);
  state.layouts.light = LAYOUT(cs, BK_DYNAMIC, BK_WRITE, BK_RAW, BK_UINT);
}

/* One step of the sliced compilation: true when the object is to be built now.
 * The steps run in order, so a module is always ready before its pipelines. */
static bool compile_next(bool is_built)
{
  ++state.compile.total;
  if (!is_built && wgpu_now_ns() >= state.compile.deadline) {
    return false;
  }
  ++state.compile.ready;
  return !is_built;
}

#define COMPILE(target, ...)                                                   \
  do {                                                                         \
    if (compile_next((target) != 0)) {                                         \
      (target) = (__VA_ARGS__);                                                \
    }                                                                          \
  } while (0)

static void release_modules(uint32_t first)
{
  for (uint32_t i = first; i < SM_COUNT; ++i) {
    WGPU_RELEASE_RESOURCE(ShaderModule, state.modules[i])
  }
}

static void build_generator_pipelines(void)
{
  WGPUShaderModule* m            = state.modules;
  const WGPUConstantEntry srgb   = {.key = STRVIEW("SRGB"), .value = 1};
  const WGPUBindGroupLayout from = state.layouts.from,
                            blk  = state.layouts.block;
  COMPILE(m[SM_MIP8], SHADER(mip_rgba8_wgsl, mip_wgsl));
  COMPILE(state.pipelines.mip,
          create_compute("mip", m[SM_MIP8], "main", from, NULL, 0));
  COMPILE(state.pipelines.mip_srgb,
          create_compute("mip srgb", m[SM_MIP8], "main", from, &srgb, 1));
  COMPILE(m[SM_MIP16], SHADER(mip_rgba16_wgsl, mip_wgsl));
  COMPILE(state.pipelines.mip16, create_compute("mip16", m[SM_MIP16], "main",
                                                state.layouts.mip16, NULL, 0));
  COMPILE(m[SM_ENCODE],
          SHADER(bc_wgsl_part1, bc_wgsl_part2, encode_color_wgsl));
  COMPILE(state.pipelines.bc7,
          create_compute("bc7", m[SM_ENCODE], "bc7Main", blk, NULL, 0));
  COMPILE(state.pipelines.bc5,
          create_compute("bc5", m[SM_ENCODE], "bc5Main", blk, NULL, 0));
  COMPILE(state.pipelines.bc6,
          create_compute("bc6h", m[SM_ENCODE], "bc6Main", blk, NULL, 0));
  COMPILE(m[SM_ENCODE_LIGHT],
          SHADER(bc_wgsl_part1, bc_wgsl_part2, encode_light_wgsl));
  COMPILE(state.pipelines.light_rgb,
          create_compute("light rgb", m[SM_ENCODE_LIGHT], "rgb",
                         state.layouts.light, NULL, 0));
  COMPILE(state.pipelines.light_ao,
          create_compute("light ao", m[SM_ENCODE_LIGHT], "ao",
                         state.layouts.light, NULL, 0));
  COMPILE(m[SM_TEXGEN],
          SHADER(noiselib_wgsl, texgen_wgsl_part1, texgen_wgsl_part2));
  COMPILE(state.pipelines.texgen, create_compute("texgen", m[SM_TEXGEN], "main",
                                                 state.layouts.gen, NULL, 0));
  COMPILE(m[SM_NORMALGEN], SHADER(normalgen_wgsl));
  COMPILE(state.pipelines.normalgen,
          create_compute("normalgen", m[SM_NORMALGEN], "main", from, NULL, 0));
  COMPILE(m[SM_RIPPLE], SHADER(noiselib_wgsl, ripplegen_wgsl));
  COMPILE(state.pipelines.ripple, create_compute("ripple", m[SM_RIPPLE], "main",
                                                 state.layouts.to, NULL, 0));
  COMPILE(m[SM_NOISE], SHADER(noise3d_wgsl));
  COMPILE(state.pipelines.noise, create_compute("noise", m[SM_NOISE], "main",
                                                state.layouts.to3, NULL, 0));
  COMPILE(m[SM_SKYGEN], SHADER(skygen_wgsl_part1, skygen_wgsl_part2));
  COMPILE(state.pipelines.skygen, create_compute("sky", m[SM_SKYGEN], "main",
                                                 state.layouts.sky, NULL, 0));
}

/* -------------------------------------------------------------------------- *
 * Textures made and compressed on the GPU
 * -------------------------------------------------------------------------- */

/* Mip levels of an rgba8 texture from level 0 */
static void generate_mips(WGPUComputePassEncoder pass, WGPUTexture texture,
                          uint32_t levels)
{
  const uint32_t w = wgpuTextureGetWidth(texture),
                 h = wgpuTextureGetHeight(texture);
  for (uint32_t l = 1; l < levels; ++l) {
    WGPUBindGroup group
      = BIND(state.layouts.from, R_LEVEL(texture, l - 1), R_LEVEL(texture, l));
    dispatch(pass, state.pipelines.mip, group, groups8(w >> l), groups8(h >> l),
             1);
    wgpuBindGroupRelease(group);
  }
}

/* Concrete, paving, rock ...: one layer at a time in a scratch texture, then
 * BC7 (colour + height) and BC5 (normal) */
static void init_materials(void)
{
  const uint32_t size = MATERIAL_SIZE, levels = MATERIAL_LEVELS;
  const WGPUTextureUsage scratch
    = WGPUTextureUsage_StorageBinding | WGPUTextureUsage_TextureBinding;
  const WGPUTextureUsage target
    = WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst;
  state.textures.albedo = create_texture(
    "materials", WGPUTextureFormat_BC7RGBAUnormSrgb, size, size,
    MATERIAL_LAYERS, levels, 1, WGPUTextureDimension_2D, target);
  state.textures.normal = create_texture(
    "material normals", WGPUTextureFormat_BC5RGUnorm, size, size,
    MATERIAL_LAYERS, levels, 1, WGPUTextureDimension_2D, target);
  state.materials.color = create_texture_2d(
    "scratch", WGPUTextureFormat_RGBA8Unorm, size, size, levels, scratch);
  state.materials.normal = create_texture_2d(
    "scratch", WGPUTextureFormat_RGBA8Unorm, size, size, levels, scratch);

  uint32_t slots[MATERIAL_LEVELS * 64] = {0};
  uint32_t words                       = 0;
  for (uint32_t l = 0; l < levels; ++l) {
    const uint32_t b = blocks_of(size, l), row = stride_of(b, 16);
    state.materials.level[l].blocks = b;
    state.materials.level[l].row    = row;
    state.materials.level[l].offset = words * 4;
    uint32_t* slot                  = &slots[l * 64];
    slot[2]                         = b;
    slot[3]                         = b;
    slot[4]                         = row / 16;
    slot[5]                         = words;
    words += row / 4 * b;
  }
  state.materials.slots = create_buffer_with("scratch", slots, sizeof(slots),
                                             WGPUBufferUsage_Uniform);
  for (int k = 0; k < 2; ++k) {
    state.materials.out[k]
      = create_buffer("scratch", (uint64_t)words * 4,
                      WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
  }
  state.materials.layer = create_buffer(
    "scratch", 256, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
  state.materials.gen = BIND(state.layouts.gen, R_BUF(state.materials.layer),
                             R_LEVEL(state.materials.color, 0));
  state.materials.to_normal
    = BIND(state.layouts.from, R_LEVEL(state.materials.color, 0),
           R_LEVEL(state.materials.normal, 0));
  for (uint32_t l = 1; l < levels; ++l) {
    state.materials.mip_color[l]
      = BIND(state.layouts.from, R_LEVEL(state.materials.color, l - 1),
             R_LEVEL(state.materials.color, l));
    state.materials.mip_normal[l]
      = BIND(state.layouts.from, R_LEVEL(state.materials.normal, l - 1),
             R_LEVEL(state.materials.normal, l));
  }
  for (uint32_t l = 0; l < levels; ++l) {
    state.materials.enc_color[l]
      = BIND(state.layouts.block, R_PART(state.materials.slots, 32),
             R_BUF(state.materials.out[0]), R_LEVEL(state.materials.color, l));
    state.materials.enc_normal[l]
      = BIND(state.layouts.block, R_PART(state.materials.slots, 32),
             R_BUF(state.materials.out[1]), R_LEVEL(state.materials.normal, l));
  }
}

static void generate_material_layer(uint32_t layer)
{
  const uint32_t size = MATERIAL_SIZE, levels = MATERIAL_LEVELS;
  wgpuQueueWriteBuffer(state.queue, state.materials.layer, 0, &layer,
                       sizeof(layer));
  WGPUCommandEncoder encoder = create_encoder();
  WGPUComputePassEncoder pass
    = wgpuCommandEncoderBeginComputePass(encoder, NULL);
  dispatch(pass, state.pipelines.texgen, state.materials.gen, size / 8,
           size / 8, 1);
  dispatch(pass, state.pipelines.normalgen, state.materials.to_normal, size / 8,
           size / 8, 1);
  for (uint32_t l = 1; l < levels; ++l) {
    const uint32_t g = groups8(size >> l);
    dispatch(pass, state.pipelines.mip_srgb, state.materials.mip_color[l], g, g,
             1);
    dispatch(pass, state.pipelines.mip, state.materials.mip_normal[l], g, g, 1);
  }
  for (uint32_t l = 0; l < levels; ++l) {
    const uint32_t g = groups8(state.materials.level[l].blocks);
    dispatch_at(pass, state.pipelines.bc7, state.materials.enc_color[l],
                l * 256, g, g);
    dispatch_at(pass, state.pipelines.bc5, state.materials.enc_normal[l],
                l * 256, g, g);
  }
  end_compute(pass);
  for (int k = 0; k < 2; ++k) {
    const WGPUTexture texture
      = k == 0 ? state.textures.albedo : state.textures.normal;
    for (uint32_t l = 0; l < levels; ++l) {
      const uint32_t b = state.materials.level[l].blocks;
      copy_to_texture(
        encoder, state.materials.out[k], state.materials.level[l].offset,
        state.materials.level[l].row, b, texture, l, layer, b * 4, b * 4);
    }
  }
  submit(encoder);
}

static void release_materials(void)
{
  release_texture(&state.materials.color);
  release_texture(&state.materials.normal);
  release_buffer(&state.materials.slots);
  release_buffer(&state.materials.out[0]);
  release_buffer(&state.materials.out[1]);
  release_buffer(&state.materials.layer);
  release_bind_group(&state.materials.gen);
  release_bind_group(&state.materials.to_normal);
  for (uint32_t l = 0; l < MATERIAL_LEVELS; ++l) {
    release_bind_group(&state.materials.mip_color[l]);
    release_bind_group(&state.materials.mip_normal[l]);
    release_bind_group(&state.materials.enc_color[l]);
    release_bind_group(&state.materials.enc_normal[l]);
  }
}

/* Ripple slopes and soft noise, and the 3D noise of the clouds */
static void init_noise_textures(void)
{
  const WGPUTextureUsage usage
    = WGPUTextureUsage_StorageBinding | WGPUTextureUsage_TextureBinding;
  state.textures.ripple
    = create_texture_2d("ripple", WGPUTextureFormat_RGBA8Unorm, RIPPLE_SIZE,
                        RIPPLE_SIZE, RIPPLE_LEVELS, usage);
  state.textures.noise = create_texture(
    "cloud noise", WGPUTextureFormat_RGBA8Unorm, NOISE_SIZE, NOISE_SIZE,
    NOISE_SIZE, 1, 1, WGPUTextureDimension_3D, usage);
  WGPUBindGroup ripple
    = BIND(state.layouts.to, R_NONE, R_LEVEL(state.textures.ripple, 0));
  WGPUBindGroup noise
    = BIND(state.layouts.to3, R_NONE,
           R_VIEW(state.textures.noise, WGPUTextureViewDimension_3D));
  WGPUCommandEncoder encoder = create_encoder();
  WGPUComputePassEncoder pass
    = wgpuCommandEncoderBeginComputePass(encoder, NULL);
  dispatch(pass, state.pipelines.ripple, ripple, RIPPLE_SIZE / 8,
           RIPPLE_SIZE / 8, 1);
  generate_mips(pass, state.textures.ripple, RIPPLE_LEVELS);
  dispatch(pass, state.pipelines.noise, noise, NOISE_SIZE / 4, NOISE_SIZE / 4,
           NOISE_SIZE / 4);
  end_compute(pass);
  submit(encoder);
  wgpuBindGroupRelease(ripple);
  wgpuBindGroupRelease(noise);
}

/* The leaf silhouettes and painted signs, with mips */
static WGPUTexture create_drawing(const uint8_t* pixels, uint32_t w, uint32_t h)
{
  const uint32_t levels = log2u(MAX(w, h)) + 1;
  WGPUTexture texture   = create_texture_2d(
    "drawings", WGPUTextureFormat_RGBA8Unorm, w, h, levels,
    WGPUTextureUsage_CopyDst | WGPUTextureUsage_StorageBinding
      | WGPUTextureUsage_TextureBinding);
  wgpuQueueWriteTexture(state.queue,
                        &(WGPUTexelCopyTextureInfo){
                          .texture = texture,
                          .aspect  = WGPUTextureAspect_All,
                        },
                        pixels, (size_t)w * h * 4,
                        &(WGPUTexelCopyBufferLayout){
                          .bytesPerRow  = w * 4,
                          .rowsPerImage = h,
                        },
                        &(WGPUExtent3D){w, h, 1});
  WGPUCommandEncoder encoder = create_encoder();
  WGPUComputePassEncoder pass
    = wgpuCommandEncoderBeginComputePass(encoder, NULL);
  generate_mips(pass, texture, levels);
  end_compute(pass);
  submit(encoder);
  return texture;
}

/* -------------------------------------------------------------------------- *
 * Asynchronous loading of the two images
 * -------------------------------------------------------------------------- */

static void fetch_callback(const sfetch_response_t* response);

/* Both files share one buffer and are fetched one after the other */
static void fetch_asset(uint32_t index)
{
  static const char* paths[2] = {LEAF_TEXTURE_PATH, DECAL_TEXTURE_PATH};
  sfetch_send(&(sfetch_request_t){
    .path      = paths[index],
    .callback  = fetch_callback,
    .buffer    = {.ptr = state.assets.buffer, .size = state.assets.buffer_size},
    .user_data = {.ptr = &index, .size = sizeof(index)},
  });
}

static void fetch_callback(const sfetch_response_t* response)
{
  const uint32_t index = *(const uint32_t*)response->user_data;
  const char* path     = index ? DECAL_TEXTURE_PATH : LEAF_TEXTURE_PATH;
  if (response->fetched) {
    int width = 0, height = 0, channels = 0;
    uint8_t* pixels = image_pixels_from_memory(
      (const uint8_t*)response->data.ptr, (int)response->data.size, &width,
      &height, &channels, 4);
    if (pixels) {
      WGPUTexture texture
        = create_drawing(pixels, (uint32_t)width, (uint32_t)height);
      if (index) {
        state.textures.decal = texture;
      }
      else {
        state.textures.leaf = texture;
      }
      state.assets.is_ready[index] = true;
      image_free(pixels);
    }
    else {
      fprintf(stderr, "Could not decode %s\n", path);
      state.loading.has_failed = true;
    }
  }
  else if (response->failed) {
    fprintf(stderr, "Could not load %s (error %d)\n", path,
            (int)response->error_code);
    state.loading.has_failed = true;
  }
  if (response->finished && index == 0) {
    fetch_asset(1);
  }
}

static void init_assets(void)
{
  sfetch_setup(&(sfetch_desc_t){
    .max_requests = 2,
    .num_channels = 1,
    .num_lanes    = 1,
#ifndef __WAJIC__
    .logger.func = slog_func,
#endif
  });
  size_t size = ASSET_BUFFER_SIZE;
#ifndef __WAJIC__
  struct stat info;
  size = 0;
  if (stat(LEAF_TEXTURE_PATH, &info) == 0 && info.st_size > 0) {
    size = (size_t)info.st_size;
  }
  if (stat(DECAL_TEXTURE_PATH, &info) == 0 && info.st_size > 0) {
    size = MAX(size, (size_t)info.st_size);
  }
  size = size ? size : ASSET_BUFFER_SIZE;
#endif
  state.assets.buffer      = (uint8_t*)checked_malloc(size);
  state.assets.buffer_size = size;
  fetch_asset(0);
}

/* -------------------------------------------------------------------------- *
 * Upload of the generated world
 * -------------------------------------------------------------------------- */

static void init_lists(lists_t* l, uint32_t opaque_count, uint32_t leaf_count)
{
  l->visible      = create_buffer("culling", (uint64_t)opaque_count * 4,
                                  WGPUBufferUsage_Storage);
  l->leaf_visible = create_buffer("culling", (uint64_t)leaf_count * 8,
                                  WGPUBufferUsage_Storage);
  l->args = create_buffer("culling", ARGS_SIZE,
                          WGPUBufferUsage_Storage | WGPUBufferUsage_Indirect
                            | WGPUBufferUsage_CopyDst);
  l->geo  = BIND(state.layouts.geo, R_BUF(state.buffers.clusters),
                 R_BUF(state.buffers.vertices), R_BUF(state.buffers.triangles),
                 R_BUF(l->visible));
  l->leaf = BIND(state.layouts.leaf, R_BUF(state.buffers.leaf_clusters),
                 R_BUF(state.buffers.leaves), R_BUF(l->leaf_visible),
                 R_BUF(state.buffers.falling));
}

static WGPUBindGroup create_cull_group(const lists_t* l, WGPUBuffer view)
{
  return BIND(state.layouts.cull, R_PART(view, 256),
              R_BUF(state.buffers.clusters), R_BUF(state.buffers.leaf_clusters),
              R_BUF(l->visible), R_BUF(l->leaf_visible), R_BUF(l->args),
              R_TEX(state.textures.hiz));
}

/* Falling leaves live in one buffer that a compute pass updates in place */
static void init_falling_leaves(void)
{
  float* init = (float*)checked_malloc(MAX_FALLING * 8 * sizeof(float));
  rng_t r     = {12};
  const uint32_t count = MAX(state.emitter_count, 1u);
  for (uint32_t i = 0; i < MAX_FALLING; ++i) {
    const double* e = state.emitters[i % count];
    /* the first generation is spread through the whole fall */
    const double x    = e[0] + (rng(&r) - 0.5) * e[3] * 2.2;
    const double y    = 0.8 + rng(&r) * (e[1] + 0.5);
    const double z    = e[2] + (rng(&r) - 0.5) * e[3] * 2.2;
    const double life = rng(&r) * 24;
    const double seed = rng(&r);
    const float v[8]  = {(float)x, (float)y, (float)z, (float)life,
                         0.2f,     -0.4f,    0,        (float)seed};
    memcpy(&init[i * 8], v, sizeof(v));
  }
  state.buffers.falling = create_buffer_with(
    "leaves", init, MAX_FALLING * 8 * sizeof(float), WGPUBufferUsage_Storage);
  free(init);

  sim_uniform_t* sim = &state.sim_data;
  sim->time[2]       = (float)state.emitter_count;
  sim->rect[0]       = (float)GRID_X;
  sim->rect[1]       = (float)GRID_Z;
  sim->rect[2]       = (float)(1 / GRID_W);
  sim->rect[3]       = (float)(1 / GRID_D);
  for (uint32_t i = 0; i < state.emitter_count; ++i) {
    for (int k = 0; k < 4; ++k) {
      sim->emit[i][k] = (float)state.emitters[i][k];
    }
  }
  state.buffers.sim = create_buffer_with("uniforms", sim, sizeof(*sim),
                                         WGPUBufferUsage_Uniform);

  /* floor heights for the falling leaves (only surfaces low enough to land) */
  float* hm
    = (float*)checked_malloc((size_t)GROUND_SIZE * GROUND_SIZE * sizeof(float));
  for (uint32_t j = 0; j < GROUND_SIZE; ++j) {
    for (uint32_t i = 0; i < GROUND_SIZE; ++i) {
      const double h = cell_at((int)((i + 0.5) / GROUND_SIZE * GRID_COLS),
                               (int)((j + 0.5) / GROUND_SIZE * GRID_ROWS));
      hm[j * GROUND_SIZE + i] = h > 3 ? 0 : (float)fmax(0, h);
    }
  }
  state.textures.ground = create_texture_2d(
    "leaves", WGPUTextureFormat_R32Float, GROUND_SIZE, GROUND_SIZE, 1,
    WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst);
  wgpuQueueWriteTexture(state.queue,
                        &(WGPUTexelCopyTextureInfo){
                          .texture = state.textures.ground,
                          .aspect  = WGPUTextureAspect_All,
                        },
                        hm, (size_t)GROUND_SIZE * GROUND_SIZE * sizeof(float),
                        &(WGPUTexelCopyBufferLayout){
                          .bytesPerRow  = GROUND_SIZE * sizeof(float),
                          .rowsPerImage = GROUND_SIZE,
                        },
                        &(WGPUExtent3D){GROUND_SIZE, GROUND_SIZE, 1});
  free(hm);
  state.groups.sim
    = BIND(state.layouts.sim, R_BUF(state.buffers.sim),
           R_BUF(state.buffers.falling), R_TEX(state.textures.ground));
}

/* Hi-Z pyramid of the occluders and the mask of where water can be seen */
static void init_culling_textures(void)
{
  state.textures.hiz = create_texture_2d(
    "culling", WGPUTextureFormat_R32Float, HIZ_W, HIZ_H, HIZ_LEVELS,
    WGPUTextureUsage_StorageBinding | WGPUTextureUsage_TextureBinding);
  state.textures.occluders = create_texture_2d(
    "culling", DEPTH_FORMAT, HIZ_W * 2, HIZ_H * 2, 1,
    WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_TextureBinding);
  state.views.occluders = level_view(state.textures.occluders, 0);
  state.groups.hiz    = BIND(state.layouts.hiz, R_TEX(state.textures.occluders),
                             R_LEVEL(state.textures.hiz, 0));
  state.textures.mask = create_texture_2d(
    "culling", WGPUTextureFormat_R32Float, HIZ_W / 2, HIZ_H / 2, 1,
    WGPUTextureUsage_StorageBinding | WGPUTextureUsage_TextureBinding);
  state.groups.mask_fill = BIND(state.layouts.raw, R_TEX(state.textures.mask));
  for (uint32_t l = 0; l + 1 < HIZ_LEVELS; ++l) {
    state.groups.hiz_down[l]
      = BIND(state.layouts.hiz_down, R_LEVEL(state.textures.hiz, l),
             R_LEVEL(state.textures.hiz, l + 1));
  }
}

static void fill_lamps(frame_uniform_t* u)
{
  for (uint32_t i = 0; i < MIN(state.lamp_count, MAX_LAMPS); ++i) {
    const lamp_t* l = &state.lamps[i];
    for (int k = 0; k < 3; ++k) {
      u->lamp_pos[i][k] = (float)l->p[k];
      u->lamp_col[i][k] = (float)l->col[k];
      u->lamp_dir[i][k] = (float)l->dir[k];
    }
    u->lamp_pos[i][3] = (float)l->radius;
    u->lamp_col[i][3] = (float)l->cos;
    u->lamp_dir[i][3] = (float)l->vol;
  }
}

static void init_uniform_buffers(void)
{
  const WGPUBufferUsage usage
    = WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst;
  state.buffers.frame
    = create_buffer("uniforms", sizeof(frame_uniform_t), usage);
  state.buffers.frame_refl
    = create_buffer("uniforms", sizeof(frame_uniform_t), usage);
  state.buffers.view  = create_buffer("uniforms", 768, usage);
  state.buffers.model = create_buffer("uniforms", 64, usage);
}

/* Cluster the meshes and pack the leaves, then upload everything */
static void upload_world(void)
{
  builder_t* b     = &state.builder;
  cluster_data_t g = {0};
  build_clusters(b, &g, LIGHTMAP_SIZE);
  state.scene.cluster_count = g.cluster_count;
  state.scene.vertex_words  = g.word_count;
  state.scene.vertex_bytes  = (uint64_t)g.word_count * 4;
  memcpy(state.scene.ranges, g.ranges, sizeof(g.ranges));
  state.scene.pv_count   = b->pv_count;
  state.scene.leaf_count = b->leaf_count;
  state.scene.face_count = b->face_count;
  state.scene.wire_count = b->wire_count;
  state.scene.light_rows = b->light_rows;
  state.scene.charts     = bake_charts(b, LIGHTMAP_SIZE);
  state.scene.points     = bake_points(b);
  /* the meshes are not needed any more */
  for (int i = 0; i < MESH_COUNT; ++i) {
    free(b->meshes[i].verts);
    free(b->meshes[i].idx);
    b->meshes[i] = (mesh_t){0};
  }

  const WGPUBufferUsage ro = WGPUBufferUsage_Storage;
  state.buffers.clusters
    = create_buffer_with("geometry", g.clusters,
                         (uint64_t)g.cluster_count * sizeof(gpu_cluster_t), ro);
  state.buffers.vertices
    = create_buffer_with("geometry", g.vertices, state.scene.vertex_bytes, ro);
  state.buffers.triangles = create_buffer_with("geometry", g.triangles,
                                               (uint64_t)g.tri_count * 4, ro);
  free(g.clusters);
  free(g.vertices);
  free(g.triangles);

  gpu_leaf_cluster_t* info = NULL;
  uint32_t* data           = NULL;
  const uint32_t leaf_clusters
    = build_leaves(b, &info, &data, state.scene.pv_count);
  state.scene.leaf_cluster_count = leaf_clusters;
  state.scene.leaf_bytes = (uint64_t)leaf_clusters * LEAVES_PER_CLUSTER * 16;
  state.buffers.leaf_clusters = create_buffer_with(
    "leaves", info, (uint64_t)leaf_clusters * sizeof(gpu_leaf_cluster_t), ro);
  state.buffers.leaves
    = create_buffer_with("leaves", data, state.scene.leaf_bytes, ro);
  free(info);
  free(data);

  /* vertices per instance and room for the instance count of: clusters, near
   * leaves, far leaves */
  static const uint32_t args[12] = {192, 0, 0, 0, 768, 0, 0, 0, 384, 0, 0, 0};
  state.buffers.args_copy = create_buffer_with("culling", args, sizeof(args),
                                               WGPUBufferUsage_CopySrc);
  init_culling_textures();
  init_falling_leaves();

  /* two sets of draw lists: the camera, and a side view that reflection, sun
   * shadow and light bake take turns with */
  const uint32_t opaque = state.scene.ranges[MESH_OPAQUE].count;
  init_lists(&state.main_lists, opaque, leaf_clusters);
  init_lists(&state.side_lists, opaque, leaf_clusters);
  state.groups.depth_leaf
    = BIND(state.layouts.depth_leaf, R_BUF(state.buffers.leaf_clusters),
           R_BUF(state.buffers.leaves), R_BUF(state.side_lists.leaf_visible),
           R_TEX(state.textures.leaf), R_SAMPLER(state.samplers.clamp));

  state.buffers.wires = create_buffer_with(
    "geometry", b->wires, (uint64_t)b->wire_count * sizeof(*b->wires), ro);
  state.groups.wire = BIND(state.layouts.read, R_BUF(state.buffers.wires));
  state.buffers.fog = create_buffer_with("geometry", state.fog,
                                         (uint64_t)state.fog_count * 32, ro);
  state.groups.fog  = BIND(state.layouts.read, R_BUF(state.buffers.fog));
  release_builder();

  init_uniform_buffers();
  fill_lamps(&state.frame_data);
  fill_lamps(&state.refl_data);
  state.groups.model = BIND(state.layouts.model, R_BUF(state.buffers.model));
  state.groups.view = BIND(state.layouts.view, R_PART(state.buffers.view, 256));
  state.groups.mask
    = BIND(state.layouts.mask, R_BUF(state.buffers.frame),
           R_LEVEL(state.textures.hiz, 1), R_TEX(state.textures.mask));
  state.groups.cull_main
    = create_cull_group(&state.main_lists, state.buffers.view);
  state.groups.cull_side
    = create_cull_group(&state.side_lists, state.buffers.view);
}

/* -------------------------------------------------------------------------- *
 * Render pipelines
 * -------------------------------------------------------------------------- */

typedef struct {
  const char* label;
  WGPUShaderModule module;
  const char* vs;
  WGPUBindGroupLayout groups[2]; /* after the frame group */
  WGPUPrimitiveTopology topology;
  bool cull_back, depth_only, no_write, colorless, blend, a2c, far_base;
  uint32_t samples;
  int32_t bias;
} scene_pipe_desc_t;

static WGPURenderPipeline create_scene_pipeline(const scene_pipe_desc_t* d,
                                                uint32_t samples, bool a2c,
                                                bool refl)
{
  WGPUBindGroupLayout groups[3] = {state.layouts.frame};
  uint32_t group_count          = 1;
  for (int i = 0; i < 2 && d->groups[i]; ++i) {
    groups[group_count++] = d->groups[i];
  }
  WGPUPipelineLayout layout = create_pipeline_layout(groups, group_count);
  const uint32_t count      = d->samples ? d->samples : samples;
  const WGPUConstantEntry constants[2] = {
    {.key = STRVIEW("REFL"), .value = refl ? 1 : 0},
    {.key = STRVIEW("A2C"), .value = a2c ? 1 : 0},
  };
  const WGPUConstantEntry far_base = {
    .key   = STRVIEW("FAR_BASE"),
    .value = state.scene.leaf_cluster_count,
  };
  const WGPUBlendState blend = {
    .color = {.operation = WGPUBlendOperation_Add,
              .srcFactor = WGPUBlendFactor_SrcAlpha,
              .dstFactor = WGPUBlendFactor_OneMinusSrcAlpha},
    .alpha = {.operation = WGPUBlendOperation_Add,
              .srcFactor = WGPUBlendFactor_Zero,
              .dstFactor = WGPUBlendFactor_One},
  };
  const WGPUColorTargetState target = {
    .format = SCENE_FORMAT,
    .blend  = d->blend ? &blend : NULL,
    .writeMask
    = d->colorless ? WGPUColorWriteMask_None : WGPUColorWriteMask_All,
  };
  const WGPUFragmentState fragment = {
    .module        = d->module,
    .entryPoint    = STRVIEW("fs"),
    .constantCount = 2,
    .constants     = constants,
    .targetCount   = 1,
    .targets       = &target,
  };
  const WGPUDepthStencilState depth = {
    .format              = DEPTH_FORMAT,
    .depthWriteEnabled   = !d->no_write,
    .depthCompare        = WGPUCompareFunction_GreaterEqual,
    .stencilFront        = {.compare = WGPUCompareFunction_Always},
    .stencilBack         = {.compare = WGPUCompareFunction_Always},
    .depthBias           = d->bias,
    .depthBiasSlopeScale = d->bias ? 2 : 0,
  };
  WGPURenderPipeline pipeline = wgpuDeviceCreateRenderPipeline(
    state.device,
    &(WGPURenderPipelineDescriptor){
      .label  = str_view(d->label),
      .layout = layout,
      .vertex = {
        .module        = d->module,
        .entryPoint    = str_view(d->vs),
        .constantCount = d->far_base ? 1 : 0,
        .constants     = d->far_base ? &far_base : NULL,
      },
      .primitive = {
        .topology  = d->topology ? d->topology :
                                   WGPUPrimitiveTopology_TriangleList,
        .frontFace = refl ? WGPUFrontFace_CW : WGPUFrontFace_CCW,
        .cullMode  = d->cull_back ? WGPUCullMode_Back : WGPUCullMode_None,
      },
      .depthStencil = &depth,
      .multisample  = {
        .count                  = count,
        .mask                   = 0xffffffffu,
        .alphaToCoverageEnabled = d->a2c && a2c,
      },
      .fragment = d->depth_only ? NULL : &fragment,
    });
  wgpuPipelineLayoutRelease(layout);
  return pipeline;
}

/* One set of scene pipelines per variant */
static void create_scene_pipes(scene_pipes_t* p, uint32_t samples, bool a2c,
                               bool refl)
{
  const WGPUShaderModule* m     = state.modules;
  const WGPUBindGroupLayout geo = state.layouts.geo, leaf = state.layouts.leaf;
  const WGPUPrimitiveTopology strip = WGPUPrimitiveTopology_TriangleStrip;
#define PIPE(...)                                                              \
  create_scene_pipeline(&(scene_pipe_desc_t){__VA_ARGS__}, samples, a2c, refl)
  COMPILE(p->statics,
          PIPE(.label = "static", .module = m[SM_STATIC], .vs = "vsCulled",
               .groups = {geo}, .cull_back = true));
  COMPILE(p->glass, PIPE(.label = "glass", .module = m[SM_GLASS],
                         .vs = "vsDirect", .groups = {geo}, .cull_back = true));
  COMPILE(p->leaf_near, PIPE(.label = "leaves", .module = m[SM_LEAF],
                             .vs = "vsNear", .groups = {leaf}, .a2c = true));
  COMPILE(p->leaf_far,
          PIPE(.label = "far leaves", .module = m[SM_LEAF], .vs = "vsFar",
               .groups = {leaf}, .a2c = true, .far_base = true));
  COMPILE(p->falling, PIPE(.label = "falling leaves", .module = m[SM_LEAF],
                           .vs = "vsFalling", .groups = {leaf}, .a2c = true));
  COMPILE(p->sky, PIPE(.label = "sky", .module = m[SM_SKY], .vs = "vs",
                       .no_write = true));
  if (refl) {
    COMPILE(p->fill,
            PIPE(.label = "water mask", .module = m[SM_FILL], .vs = "vs",
                 .groups = {state.layouts.raw}, .colorless = true));
    COMPILE(p->walker,
            PIPE(.label = "walker", .module = m[SM_STATIC], .vs = "vsWalker",
                 .groups = {geo, state.layouts.model}, .cull_back = true));
  }
  else {
    COMPILE(p->pre, PIPE(.label = "depth first", .module = m[SM_STATIC],
                         .vs = "vsCulled", .groups = {geo}, .cull_back = true,
                         .depth_only = true));
    COMPILE(p->occluder,
            PIPE(.label = "occluders", .module = m[SM_STATIC], .vs = "vsCulled",
                 .groups = {geo}, .cull_back = true, .depth_only = true,
                 .samples = 1));
    COMPILE(p->water, PIPE(.label = "water", .module = m[SM_WATER], .vs = "vs",
                           .groups = {state.layouts.tex}, .topology = strip));
    COMPILE(p->decal, PIPE(.label = "decals", .module = m[SM_DECAL],
                           .vs = "vsDirect", .groups = {geo}, .blend = true,
                           .no_write = true, .bias = 16, .cull_back = true));
    COMPILE(p->wire, PIPE(.label = "cables", .module = m[SM_WIRE], .vs = "vs",
                          .groups = {state.layouts.read}, .topology = strip,
                          .blend = true, .no_write = true));
  }
#undef PIPE
}

/* Constant tables of the materials and the light beams */
static void material_table(char* out, size_t size)
{
  size_t n = 0;
  for (int t = 0; t < 2; ++t) {
    n += (size_t)snprintf(out + n, size - n, "const MAT_%c = array<vec4f, %u>(",
                          t ? 'B' : 'A', MATERIAL_COUNT);
    for (uint32_t i = 0; i < MATERIAL_COUNT; ++i) {
      const float* v = materials[i][t];
      n += (size_t)snprintf(out + n, size - n,
                            "%svec4f(%.4f, %.4f, %.4f, %.4f)", i ? ", " : "",
                            v[0], v[1], v[2], v[3]);
    }
    n += (size_t)snprintf(out + n, size - n, ");\n");
  }
}

/* Light cones: origin + length, axis + end radius, colour + falloff power. The
 * two lighthouse beams come first and fade in at the end. */
#define BEAM_COUNT 5u

static void beam_table(char* out, size_t size)
{
  const double* o                    = BEAM_ORIGIN;
  const double beams[BEAM_COUNT][12] = {
    {o[0], o[1], o[2], 200, 0.02, -0.12, -1, 9, 0.19, 0.16, 0.13, 1.9},
    {o[0], o[1], o[2], 200, 0.03, -0.12, 1, 9, 0.19, 0.16, 0.13, 1.9},
    {-4, 24, 152, 130, -0.4, 0.91, -0.1, 9, 0.03, 0.034, 0.04, 1.2},
    {112, 74, 170, 84, -0.12, -0.98, -0.16, 9, 0.03, 0.034, 0.04, 1.4},
    {-14, 6, 150, 40, 0.5, -0.1, -0.86, 9, 0.02, 0.022, 0.025, 1.5},
  };
  size_t n = (size_t)snprintf(out, size, "const BEAM = array<vec4f, %u>(",
                              BEAM_COUNT * 3);
  for (uint32_t i = 0; i < BEAM_COUNT; ++i) {
    const double* b    = beams[i];
    const v3_t axis    = norm3(V(b[4], b[5], b[6]));
    const double v[12] = {b[0],   b[1], b[2], b[3], axis.x, axis.y,
                          axis.z, b[7], b[8], b[9], b[10],  b[11]};
    for (int k = 0; k < 3; ++k) {
      n += (size_t)snprintf(
        out + n, size - n, "%svec4f(%.4f, %.4f, %.4f, %.4f)",
        i || k ? ", " : "", v[k * 4], v[k * 4 + 1], v[k * 4 + 2], v[k * 4 + 3]);
    }
  }
  snprintf(out + n, size - n, ");\n");
}

static WGPURenderPipeline create_post_pipeline(
  const char* label, WGPUShaderModule module, WGPUTextureFormat format,
  const WGPUBindGroupLayout* groups, uint32_t group_count,
  const WGPUBlendComponent* blend, const WGPUConstantEntry* constant,
  WGPUPrimitiveTopology topology)
{
  WGPUPipelineLayout layout = create_pipeline_layout(groups, group_count);
  const WGPUBlendState state_blend
    = {.color = blend ? *blend : (WGPUBlendComponent){0},
       .alpha = blend ? *blend : (WGPUBlendComponent){0}};
  const WGPUColorTargetState target = {
    .format    = format,
    .blend     = blend ? &state_blend : NULL,
    .writeMask = WGPUColorWriteMask_All,
  };
  WGPURenderPipeline pipeline = wgpuDeviceCreateRenderPipeline(
    state.device,
    &(WGPURenderPipelineDescriptor){
      .label  = str_view(label),
      .layout = layout,
      .vertex = {.module = module, .entryPoint = STRVIEW("vs")},
      .primitive
      = {.topology = topology, .frontFace = WGPUFrontFace_CCW,
         .cullMode = WGPUCullMode_None},
      .multisample = {.count = 1, .mask = 0xffffffffu},
      .fragment    = &(WGPUFragmentState){
        .module        = module,
        .entryPoint    = STRVIEW("fs"),
        .constantCount = constant ? 1 : 0,
        .constants     = constant,
        .targetCount   = 1,
        .targets       = &target,
      },
    });
  wgpuPipelineLayoutRelease(layout);
  return pipeline;
}

/* Fog, light shafts and glow read the depth buffer directly, so they come in a
 * multisampled and a plain version */
typedef enum { AIR_FOG, AIR_BEAM, AIR_GLOW } air_pass_t;

static WGPURenderPipeline create_air_pipeline(air_pass_t pass,
                                              bool multisampled)
{
  const char* depth = multisampled ? depth_ms_wgsl : depth_1s_wgsl;
  WGPUShaderModule module;
  if (pass == AIR_BEAM) {
    char* beams = (char*)checked_malloc(2048);
    beam_table(beams, 2048);
    module = SHADER(COMMON_WGSL, depth, scene_dist_wgsl, beams, beam_wgsl);
    free(beams);
  }
  else {
    module = SHADER(COMMON_WGSL, depth, scene_dist_wgsl,
                    pass == AIR_FOG ? fog_wgsl : glow_wgsl);
  }
  const WGPUBindGroupLayout groups[3]
    = {state.layouts.frame,
       multisampled ? state.layouts.depth_ms : state.layouts.depth_1s,
       state.layouts.read};
  /* fog is blended over the image, shafts and glow are added to it */
  const WGPUBlendComponent blend = {
    .operation = WGPUBlendOperation_Add,
    .srcFactor = WGPUBlendFactor_One,
    .dstFactor
    = pass == AIR_FOG ? WGPUBlendFactor_OneMinusSrcAlpha : WGPUBlendFactor_One,
  };
  WGPURenderPipeline pipeline = create_post_pipeline(
    pass == AIR_FOG  ? "fog" :
    pass == AIR_BEAM ? "light shafts" :
                       "glow",
    module, HDR_FORMAT, groups, pass == AIR_FOG ? 3 : 2, &blend, NULL,
    pass == AIR_BEAM ? WGPUPrimitiveTopology_TriangleList :
                       WGPUPrimitiveTopology_TriangleStrip);
  wgpuShaderModuleRelease(module);
  return pipeline;
}

static void create_air_pipes(air_pipes_t* p, bool multisampled)
{
  COMPILE(p->fog, create_air_pipeline(AIR_FOG, multisampled));
  COMPILE(p->beam, create_air_pipeline(AIR_BEAM, multisampled));
  COMPILE(p->glow, create_air_pipeline(AIR_GLOW, multisampled));
}

/* Only the variants in use are ever built; the reference compiles the same way
 */
static const scene_pipes_t* main_pipes(void)
{
  const uint32_t samples = state.screen.samples;
  const bool a2c         = samples > 1 && state.on[FEATURE_A2C];
  scene_pipes_t* p = &state.pipelines.main[samples == 1 ? 2 : (a2c ? 0 : 1)];
  if (!p->statics) {
    create_scene_pipes(p, samples, a2c, false);
  }
  return p;
}

static const air_pipes_t* air_pipes(void)
{
  const bool multisampled = state.screen.samples > 1;
  air_pipes_t* p          = &state.pipelines.air[multisampled ? 0 : 1];
  if (!p->fog) {
    create_air_pipes(p, multisampled);
  }
  return p;
}

static WGPUShaderModule create_static_module(void)
{
  char* tables = (char*)checked_malloc(2048);
  material_table(tables, 2048);
  WGPUShaderModule module
    = SHADER(COMMON_WGSL, GEOMETRY_WGSL, static_vs_wgsl, tables,
             static_fs_wgsl_part1, static_fs_wgsl_part2);
  free(tables);
  return module;
}

static void build_scene_pipelines(void)
{
  WGPUShaderModule* m = state.modules;
  COMPILE(m[SM_STATIC], create_static_module());
  COMPILE(m[SM_GLASS], SHADER(COMMON_WGSL, GEOMETRY_WGSL, static_vs_wgsl,
                              glass_wgsl_part1, glass_wgsl_part2));
  COMPILE(m[SM_DECAL],
          SHADER(COMMON_WGSL, GEOMETRY_WGSL, static_vs_wgsl, decal_wgsl));
  COMPILE(m[SM_LEAF], SHADER(COMMON_WGSL, leaf_wgsl_part1, leaf_cluster_wgsl,
                             leaf_lib_wgsl, packlight_wgsl, leaf_wgsl_part2));
  COMPILE(m[SM_WIRE], SHADER(COMMON_WGSL, wire_wgsl));
  COMPILE(m[SM_WATER], SHADER(COMMON_WGSL, water_wgsl));
  COMPILE(m[SM_SKY], SHADER(COMMON_WGSL, fullscreen_wgsl, skydome_wgsl));
  COMPILE(m[SM_FILL], SHADER(COMMON_WGSL, fullscreen_wgsl, maskfill_wgsl));
  create_scene_pipes(&state.pipelines.main[0], 4, true, false);
  create_scene_pipes(&state.pipelines.refl, 1, false, true);
  create_air_pipes(&state.pipelines.air[0], true);
}

static void build_post_pipelines(void)
{
  WGPUShaderModule* m = state.modules;
  const WGPUBindGroupLayout frame_tex[2]
    = {state.layouts.frame, state.layouts.tex};
  const WGPUBindGroupLayout frame_tex2[2]
    = {state.layouts.frame, state.layouts.tex2};
  const WGPUBlendComponent add = {.operation = WGPUBlendOperation_Add,
                                  .srcFactor = WGPUBlendFactor_One,
                                  .dstFactor = WGPUBlendFactor_One};
  const WGPUConstantEntry threshold
    = {.key = STRVIEW("THRESHOLD"), .value = 0.85};
  const WGPUPrimitiveTopology list = WGPUPrimitiveTopology_TriangleList;
  COMPILE(m[SM_RESOLVED], SHADER(COMMON_WGSL, fullscreen_wgsl, resolved_wgsl));
  COMPILE(state.pipelines.resolved,
          create_post_pipeline("resolve", m[SM_RESOLVED], HDR_FORMAT, frame_tex,
                               2, NULL, NULL, list));
  COMPILE(m[SM_DOWN], SHADER(fullscreen_wgsl, down_wgsl));
  COMPILE(state.pipelines.down_first,
          create_post_pipeline("bloom first", m[SM_DOWN], BLOOM_FORMAT,
                               &state.layouts.post, 1, NULL, &threshold, list));
  COMPILE(state.pipelines.down,
          create_post_pipeline("bloom down", m[SM_DOWN], BLOOM_FORMAT,
                               &state.layouts.post, 1, NULL, NULL, list));
  COMPILE(m[SM_UP], SHADER(fullscreen_wgsl, up_wgsl));
  COMPILE(state.pipelines.up,
          create_post_pipeline("bloom up", m[SM_UP], BLOOM_FORMAT,
                               &state.layouts.post, 1, &add, NULL, list));
  COMPILE(m[SM_COMPOSITE],
          SHADER(COMMON_WGSL, fullscreen_wgsl, composite_wgsl));
  COMPILE(state.pipelines.composite,
          create_post_pipeline("composite", m[SM_COMPOSITE],
                               state.wgpu_context->render_format, frame_tex2, 2,
                               NULL, NULL, list));

  COMPILE(m[SM_HIZ], SHADER(hiz_wgsl));
  COMPILE(state.pipelines.hiz,
          create_compute("hiz", m[SM_HIZ], "main", state.layouts.hiz, NULL, 0));
  COMPILE(m[SM_HIZ_DOWN], SHADER(hizdown_wgsl));
  COMPILE(state.pipelines.hiz_down,
          create_compute("hiz down", m[SM_HIZ_DOWN], "main",
                         state.layouts.hiz_down, NULL, 0));
  COMPILE(m[SM_MASK], SHADER(watermask_wgsl));
  COMPILE(state.pipelines.mask, create_compute("water mask", m[SM_MASK], "main",
                                               state.layouts.mask, NULL, 0));
  COMPILE(m[SM_SIM], SHADER(sim_wgsl));
  COMPILE(state.pipelines.sim,
          create_compute("falling leaves", m[SM_SIM], "main", state.layouts.sim,
                         NULL, 0));
}

static WGPURenderPipeline create_depth_pipeline(WGPUShaderModule module,
                                                const char* entry,
                                                WGPUTextureFormat format,
                                                bool leaf)
{
  const WGPUBindGroupLayout groups[3]
    = {state.layouts.view, state.layouts.geo, state.layouts.depth_leaf};
  WGPUPipelineLayout layout = create_pipeline_layout(groups, leaf ? 3 : 2);
  const WGPUConstantEntry far_base = {
    .key   = STRVIEW("FAR_BASE"),
    .value = state.scene.leaf_cluster_count,
  };
  const WGPUDepthStencilState depth = {
    .format              = format,
    .depthWriteEnabled   = true,
    .depthCompare        = WGPUCompareFunction_Less,
    .stencilFront        = {.compare = WGPUCompareFunction_Always},
    .stencilBack         = {.compare = WGPUCompareFunction_Always},
    .depthBias           = 2,
    .depthBiasSlopeScale = 1.2f,
  };
  const WGPUFragmentState fragment
    = {.module = module, .entryPoint = STRVIEW("fsLeaf")};
  WGPURenderPipeline pipeline = wgpuDeviceCreateRenderPipeline(
    state.device,
    &(WGPURenderPipelineDescriptor){
      .label  = str_view(entry),
      .layout = layout,
      .vertex = {
        .module        = module,
        .entryPoint    = str_view(entry),
        .constantCount = leaf ? 1 : 0,
        .constants     = leaf ? &far_base : NULL,
      },
      .primitive = {
        .topology  = WGPUPrimitiveTopology_TriangleList,
        .frontFace = WGPUFrontFace_CCW,
        .cullMode  = WGPUCullMode_None,
      },
      .depthStencil = &depth,
      .multisample  = {.count = 1, .mask = 0xffffffffu},
      .fragment     = leaf ? &fragment : NULL,
    });
  wgpuPipelineLayoutRelease(layout);
  return pipeline;
}

static void build_depth_pipelines(void)
{
  WGPUShaderModule* m = state.modules;
  COMPILE(m[SM_DEPTH], SHADER(cull_view_wgsl, GEOMETRY_WGSL, leaf_cluster_wgsl,
                              leaf_lib_wgsl, depthonly_wgsl));
  for (int f = 0; f < 2; ++f) {
    WGPURenderPipeline* p
      = f ? state.pipelines.depth16 : state.pipelines.depth32;
    const WGPUTextureFormat format
      = f ? WGPUTextureFormat_Depth16Unorm : DEPTH_FORMAT;
    COMPILE(p[0],
            create_depth_pipeline(m[SM_DEPTH], "vsCulled", format, false));
    COMPILE(p[1],
            create_depth_pipeline(m[SM_DEPTH], "vsDirect", format, false));
    COMPILE(p[2], create_depth_pipeline(m[SM_DEPTH], "vsLeaf", format, true));
  }
  const WGPUConstantEntry constants[2] = {
    {.key   = STRVIEW("CLUSTERS"),
     .value = state.scene.ranges[MESH_OPAQUE].count},
    {.key = STRVIEW("LEAF_CLUSTERS"), .value = state.scene.leaf_cluster_count},
  };
  COMPILE(m[SM_CULL],
          SHADER(cluster_wgsl, leaf_cluster_wgsl, cull_view_wgsl, cull_wgsl));
  COMPILE(state.pipelines.cull_clusters,
          create_compute("cull", m[SM_CULL], "main", state.layouts.cull,
                         constants, 2));
  COMPILE(state.pipelines.cull_leaves,
          create_compute("cull leaves", m[SM_CULL], "leaves",
                         state.layouts.cull, constants, 2));
}

/* -------------------------------------------------------------------------- *
 * Light views: shared by the bake, the sun shadow and the culling
 * -------------------------------------------------------------------------- */

/* Shadow depth is rendered twice per light direction: finely over the walkable
 * quarter, coarsely over the whole city */
static const double NEAR_BOUNDS[6] = {-68, -2, -42, 22, 30, 53};
static const double CITY_BOUNDS[6] = {-112, -8, -72, 52, 118, 100};

static v3_t sun_direction(void)
{
  return norm3(V(0.3, 0.6, 0.74)); /* the brighter part of the overcast sky */
}

/* Orthographic matrix covering a region looking along -dir; its depth range
 * always spans the whole city */
static void ortho_for(mat4 out, v3_t dir, const double region[6])
{
  const float cx = (float)((region[0] + region[3]) / 2),
              cy = (float)((region[1] + region[4]) / 2),
              cz = (float)((region[2] + region[5]) / 2);
  mat4 view, proj;
  glm_lookat((vec3){cx + (float)dir.x * 150, cy + (float)dir.y * 150,
                    cz + (float)dir.z * 150},
             (vec3){cx, cy, cz},
             fabs(dir.y) > 0.98 ? (vec3){0, 0, 1} : (vec3){0, 1, 0}, view);
  float l = 1e9f, r = -1e9f, bottom = 1e9f, top = -1e9f, n = 1e9f, f = -1e9f;
  for (int i = 0; i < 8; ++i) {
    vec4 p = {(float)region[i & 1 ? 3 : 0], (float)region[i & 2 ? 4 : 1],
              (float)region[i & 4 ? 5 : 2], 1};
    vec4 v;
    glm_mat4_mulv(view, p, v);
    l      = fminf(l, v[0]);
    r      = fmaxf(r, v[0]);
    bottom = fminf(bottom, v[1]);
    top    = fmaxf(top, v[1]);
  }
  for (int i = 0; i < 8; ++i) {
    vec4 p
      = {(float)CITY_BOUNDS[i & 1 ? 3 : 0], (float)CITY_BOUNDS[i & 2 ? 4 : 1],
         (float)CITY_BOUNDS[i & 4 ? 5 : 2], 1};
    vec4 v;
    glm_mat4_mulv(view, p, v);
    n = fminf(n, -v[2]);
    f = fmaxf(f, -v[2]);
  }
  glm_ortho_rh_zo(l, r, bottom, top, n - 1, f + 1, proj);
  glm_mat4_mul(proj, view, out);
}

/* Culling input of one view (struct View). cone: drop clusters facing away, hiz
 * on, distance for simple leaves, lowest y that matters, near plane */
static void view_data(view_uniform_t* out, const float* vp, const double eye[3],
                      float cone_cull, float hiz, float simple, float low,
                      float near)
{
  memcpy(out->view_proj, vp, sizeof(out->view_proj));
  for (int p = 0; p < 6; ++p) {
    const int row = p >> 1;
    const float s = (p & 1) ? -1.0f : 1.0f;
    const bool is_z
      = row == 2; /* x and y: w +- x >= 0; z: z >= 0, w - z >= 0 */
    float* plane = out->planes[p];
    for (int c = 0; c < 4; ++c) {
      plane[c] = (is_z && !(p & 1) ? 0 : vp[c * 4 + 3]) + s * vp[c * 4 + row];
    }
    const float l = (float)hypot3d(plane[0], plane[1], plane[2]);
    if (l < 1e-9f) {
      plane[0] = plane[1] = plane[2] = 0;
      plane[3]                       = 1;
    }
    else {
      for (int c = 0; c < 4; ++c) {
        plane[c] /= l;
      }
    }
  }
  out->eye[0]  = (float)eye[0];
  out->eye[1]  = (float)eye[1];
  out->eye[2]  = (float)eye[2];
  out->eye[3]  = cone_cull;
  out->info[0] = hiz;
  out->info[1] = simple;
  out->info[2] = low;
  out->info[3] = near;
}

/* A light view: nothing is culled but what is outside its frustum */
static void light_view(view_uniform_t* out, mat4 vp)
{
  static const double eye[3] = {0, 0, 0};
  view_data(out, &vp[0][0], eye, 0, 0, -1, -1e9f, 0);
}

/* Depth from one light: cull on the GPU, then draw what is left */
static void depth_pass(WGPUCommandEncoder encoder, WGPUBindGroup cull_group,
                       WGPUBindGroup view_group, uint32_t offset,
                       WGPUTextureView target,
                       const WGPURenderPipeline pipelines[3])
{
  wgpuCommandEncoderCopyBufferToBuffer(encoder, state.buffers.args_copy, 0,
                                       state.side_lists.args, 0, ARGS_SIZE);
  WGPUComputePassEncoder c = wgpuCommandEncoderBeginComputePass(encoder, NULL);
  wgpuComputePassEncoderSetBindGroup(c, 0, cull_group, 1, &offset);
  wgpuComputePassEncoderSetPipeline(c, state.pipelines.cull_clusters);
  wgpuComputePassEncoderDispatchWorkgroups(
    c, (state.scene.ranges[MESH_OPAQUE].count + 63) / 64, 1, 1);
  wgpuComputePassEncoderSetPipeline(c, state.pipelines.cull_leaves);
  wgpuComputePassEncoderDispatchWorkgroups(
    c, (state.scene.leaf_cluster_count + 63) / 64, 1, 1);
  end_compute(c);
  WGPURenderPassEncoder p = wgpuCommandEncoderBeginRenderPass(
    encoder, &(WGPURenderPassDescriptor){
               .depthStencilAttachment =
                 &(WGPURenderPassDepthStencilAttachment){
                   .view            = target,
                   .depthClearValue = 1,
                   .depthLoadOp     = WGPULoadOp_Clear,
                   .depthStoreOp    = WGPUStoreOp_Store,
                 },
             });
  wgpuRenderPassEncoderSetBindGroup(p, 0, view_group, 1, &offset);
  wgpuRenderPassEncoderSetBindGroup(p, 1, state.side_lists.geo, 0, NULL);
  wgpuRenderPassEncoderSetBindGroup(p, 2, state.groups.depth_leaf, 0, NULL);
  wgpuRenderPassEncoderSetPipeline(p, pipelines[0]);
  wgpuRenderPassEncoderDrawIndirect(p, state.side_lists.args, 0);
  wgpuRenderPassEncoderSetPipeline(p, pipelines[1]);
  const range_t glass = state.scene.ranges[MESH_GLASS];
  wgpuRenderPassEncoderDraw(p, 192, glass.count, 0, glass.first);
  wgpuRenderPassEncoderSetPipeline(p, pipelines[2]);
  wgpuRenderPassEncoderDrawIndirect(p, state.side_lists.args, 32);
  end_render(p);
}

/* -------------------------------------------------------------------------- *
 * Light bake: 112 sky directions and 8 shadowed samples per lamp into a 4096
 * atlas, spread over several frames. Depth passes are culled on the GPU, lamps
 * only touch charts they can reach, and the result ends up block compressed.
 * -------------------------------------------------------------------------- */

#define BAKE_LAMP_VIEWS (state.lamp_count * BAKE_LAMP_SAMPLES)

static WGPURenderPipeline
create_bake_pipeline(WGPUShaderModule module, const char* vs, const char* fs,
                     WGPUTextureFormat format, bool additive,
                     WGPUPrimitiveTopology topology,
                     const WGPUBindGroupLayout* groups, uint32_t group_count)
{
  WGPUPipelineLayout layout    = create_pipeline_layout(groups, group_count);
  const WGPUBlendComponent one = {.operation = WGPUBlendOperation_Add,
                                  .srcFactor = WGPUBlendFactor_One,
                                  .dstFactor = WGPUBlendFactor_One};
  const WGPUBlendState blend   = {.color = one, .alpha = one};
  const WGPUColorTargetState target = {
    .format    = format,
    .blend     = additive ? &blend : NULL,
    .writeMask = WGPUColorWriteMask_All,
  };
  WGPURenderPipeline pipeline = wgpuDeviceCreateRenderPipeline(
    state.device,
    &(WGPURenderPipelineDescriptor){
      .label  = str_view(vs),
      .layout = layout,
      .vertex = {.module = module, .entryPoint = str_view(vs)},
      .primitive
      = {.topology = topology, .frontFace = WGPUFrontFace_CCW,
         .cullMode = WGPUCullMode_None},
      .multisample = {.count = 1, .mask = 0xffffffffu},
      .fragment    = &(WGPUFragmentState){
        .module      = module,
        .entryPoint  = str_view(fs),
        .targetCount = 1,
        .targets     = &target,
      },
    });
  wgpuPipelineLayoutRelease(layout);
  return pipeline;
}

static WGPURenderPassEncoder begin_color_pass(WGPUCommandEncoder encoder,
                                              WGPUTextureView view,
                                              WGPULoadOp load)
{
  return wgpuCommandEncoderBeginRenderPass(
    encoder, &(WGPURenderPassDescriptor){
               .colorAttachmentCount = 1,
               .colorAttachments =
                 &(WGPURenderPassColorAttachment){
                   .view       = view,
                   .depthSlice = WGPU_DEPTH_SLICE_UNDEFINED,
                   .loadOp     = load,
                   .storeOp    = WGPUStoreOp_Store,
                 },
             });
}

/* Every view is known up front, so all parameters go up in one write */
static void write_bake_views(void)
{
  const uint32_t n = BAKE_SKY_SAMPLES, lamps = BAKE_LAMP_VIEWS;
  const uint32_t views = n * 2 + lamps, bakes = n + lamps;
  float* view_data_cpu = (float*)calloc((size_t)views * 64, sizeof(float));
  float* bake_data     = (float*)calloc((size_t)bakes * 64, sizeof(float));
  if (!view_data_cpu || !bake_data) {
    exit(EXIT_FAILURE);
  }
  const double golden = PI_D * (3 - sqrt(5));
  for (uint32_t i = 0; i < n; ++i) {
    const double y = (i + 0.5) / n * 0.97 + 0.03, r = sqrt(1 - y * y),
                 a = i * golden;
    const v3_t d   = V(cos(a) * r, y, sin(a) * r);
    mat4 near_vp, city_vp;
    ortho_for(near_vp, d, NEAR_BOUNDS);
    ortho_for(city_vp, d, CITY_BOUNDS);
    light_view((view_uniform_t*)&view_data_cpu[(size_t)i * 128], near_vp);
    light_view((view_uniform_t*)&view_data_cpu[(size_t)i * 128 + 64], city_vp);
    float* k = &bake_data[(size_t)i * 64];
    memcpy(&k[0], near_vp, sizeof(mat4));
    memcpy(&k[16], city_vp, sizeof(mat4));
    k[32] = (float)d.x;
    k[33] = (float)d.y;
    k[34] = (float)d.z;
    k[35] = 2.0f / n;
    for (int c = 0; c < 3; ++c) {
      k[48 + c] = (float)NEAR_BOUNDS[c];
      k[52 + c] = (float)NEAR_BOUNDS[3 + c];
    }
  }
  rng_t jitter = {4};
  uint32_t v   = 0;
  for (uint32_t i = 0; i < state.lamp_count; ++i) {
    const lamp_t* l = &state.lamps[i];
    for (uint32_t s = 0; s < BAKE_LAMP_SAMPLES; ++s, ++v) {
      const double soft = l->soft;
      const double x    = l->p[0] + (rng(&jitter) - 0.5) * soft;
      const double y    = l->p[1] + (rng(&jitter) - 0.5) * 0.06;
      const double z    = l->p[2] + (rng(&jitter) - 0.5) * soft;
      const double* d   = l->dir;
      const double fov  = l->cos < 0 ? 2.6 : fmin(2.6, 2 * acos(l->cos) + 0.05);
      mat4 proj, view, vp;
      glm_perspective_rh_zo((float)fov, 1, 0.06f, (float)l->radius, proj);
      glm_lookat(
        (vec3){(float)x, (float)y, (float)z},
        (vec3){(float)(x + d[0]), (float)(y + d[1]), (float)(z + d[2])},
        fabs(d[1]) > 0.9 ? (vec3){0, 0, 1} : (vec3){0, 1, 0}, view);
      glm_mat4_mul(proj, view, vp);
      light_view((view_uniform_t*)&view_data_cpu[(size_t)(n * 2 + v) * 64], vp);
      float* k = &bake_data[(size_t)(n + v) * 64];
      memcpy(&k[0], vp, sizeof(mat4));
      memcpy(&k[16], vp, sizeof(mat4));
      const float tail[12] = {(float)x,
                              (float)y,
                              (float)z,
                              (float)l->radius,
                              (float)(l->col[0] / BAKE_LAMP_SAMPLES),
                              (float)(l->col[1] / BAKE_LAMP_SAMPLES),
                              (float)(l->col[2] / BAKE_LAMP_SAMPLES),
                              (float)l->cos,
                              (float)d[0],
                              (float)d[1],
                              (float)d[2],
                              (float)l->inner};
      memcpy(&k[36], tail, 12 * sizeof(float));
    }
  }
  wgpuQueueWriteBuffer(state.queue, state.bake.views, 0, view_data_cpu,
                       (size_t)views * 256);
  wgpuQueueWriteBuffer(state.queue, state.bake.bakes, 0, bake_data,
                       (size_t)bakes * 256);
  free(view_data_cpu);
  free(bake_data);
}

static void init_bake(void)
{
  const uint32_t s = LIGHTMAP_SIZE;
  const uint32_t n = BAKE_SKY_SAMPLES, lamps = BAKE_LAMP_VIEWS;
  const WGPUTextureUsage target
    = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_TextureBinding;
  state.bake.atlas
    = create_texture_2d("bake", WGPUTextureFormat_RGBA16Uint, s, s, 1, target);
  state.bake.acc = create_texture_2d("bake", HDR_FORMAT, s, s, 1, target);
  state.bake.atlas_view = level_view(state.bake.atlas, 0);
  state.bake.acc_view   = level_view(state.bake.acc, 0);
  for (int i = 0; i < 2; ++i) {
    state.bake.depth[i] = create_texture_2d(
      "bake", DEPTH_FORMAT, BAKE_DEPTH_SIZE, BAKE_DEPTH_SIZE, 1, target);
    state.bake.depth_view[i] = level_view(state.bake.depth[i], 0);
  }
  state.bake.points = create_buffer_with(
    "bake", state.scene.points,
    (uint64_t)(state.scene.pv_count + state.scene.leaf_count) * 16,
    WGPUBufferUsage_Storage);
  state.bake.charts = create_buffer_with(
    "bake", state.scene.charts, (uint64_t)(state.scene.face_count + 1) * 32,
    WGPUBufferUsage_Storage);
  free(state.scene.points);
  free(state.scene.charts);
  state.scene.points    = NULL;
  state.scene.charts    = NULL;
  const float params[4] = {(float)s, (float)state.scene.light_rows, 0, 0};
  state.bake.params     = create_buffer_with("bake", params, sizeof(params),
                                             WGPUBufferUsage_Uniform);
  const WGPUBufferUsage uniform
    = WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst;
  state.bake.views
    = create_buffer("bake", (uint64_t)(n * 2 + lamps) * 256, uniform);
  state.bake.bakes
    = create_buffer("bake", (uint64_t)(n + lamps) * 256, uniform);
  write_bake_views();

  const WGPUShaderStage vf = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment;
  state.layouts.pos        = LAYOUT(vf, BK_UNIFORM, BK_READ);
  state.layouts.bake
    = LAYOUT(vf, BK_DYNAMIC, BK_UINT, BK_DEPTH, BK_DEPTH, BK_COMPARE, BK_READ);
  state.layouts.apply
    = LAYOUT(WGPUShaderStage_Compute, BK_UNIFORM, BK_RAW, BK_WRITE);

  WGPUShaderModule pos   = SHADER(bakepos_wgsl, GEOMETRY_WGSL);
  WGPUShaderModule bake  = SHADER(bake_wgsl_part1, bake_wgsl_part2);
  WGPUShaderModule apply = SHADER(packlight_wgsl, apply_wgsl);
  const WGPUBindGroupLayout pos_groups[2]
    = {state.layouts.pos, state.layouts.geo};
  const WGPUPrimitiveTopology list = WGPUPrimitiveTopology_TriangleList;
  state.bake.sky  = create_bake_pipeline(bake, "vsAll", "fsSky", HDR_FORMAT,
                                         true, list, &state.layouts.bake, 1);
  state.bake.lamp = create_bake_pipeline(
    bake, "vsChart", "fsLamp", HDR_FORMAT, true,
    WGPUPrimitiveTopology_TriangleStrip, &state.layouts.bake, 1);
  state.bake.face
    = create_bake_pipeline(pos, "vsFace", "fs", WGPUTextureFormat_RGBA16Uint,
                           false, list, pos_groups, 2);
  state.bake.point = create_bake_pipeline(
    pos, "vsPoint", "fs", WGPUTextureFormat_RGBA16Uint, false,
    WGPUPrimitiveTopology_PointList, pos_groups, 2);
  state.bake.vertex_light = create_compute("vertex light", apply, "main",
                                           state.layouts.apply, NULL, 0);
  const WGPUConstantEntry leaf_words[2]
    = {{.key = STRVIEW("STRIDE"), .value = 4},
       {.key = STRVIEW("WORD"), .value = 3}};
  state.bake.leaf_light = create_compute("leaf light", apply, "main",
                                         state.layouts.apply, leaf_words, 2);
  wgpuShaderModuleRelease(pos);
  wgpuShaderModuleRelease(bake);
  wgpuShaderModuleRelease(apply);

  state.bake.pos  = BIND(state.layouts.pos, R_BUF(state.bake.params),
                         R_BUF(state.bake.points));
  state.bake.cull = create_cull_group(&state.side_lists, state.bake.views);
  state.bake.bake = BIND(
    state.layouts.bake, R_PART(state.bake.bakes, 256), R_TEX(state.bake.atlas),
    R_TEX(state.bake.depth[0]), R_TEX(state.bake.depth[1]),
    R_SAMPLER(state.samplers.shadow), R_BUF(state.bake.charts));
  state.bake.view = BIND(state.layouts.view, R_PART(state.bake.views, 256));

  /* positions and normals of every atlas texel */
  WGPUCommandEncoder encoder = create_encoder();
  WGPURenderPassEncoder p
    = begin_color_pass(encoder, state.bake.atlas_view, WGPULoadOp_Clear);
  wgpuRenderPassEncoderSetBindGroup(p, 0, state.bake.pos, 0, NULL);
  wgpuRenderPassEncoderSetBindGroup(p, 1, state.side_lists.geo, 0, NULL);
  wgpuRenderPassEncoderSetPipeline(p, state.bake.face);
  wgpuRenderPassEncoderDraw(
    p, CLUSTER_TRIS * 3,
    state.scene.cluster_count - state.scene.ranges[MESH_WALKER].count, 0, 0);
  wgpuRenderPassEncoderSetPipeline(p, state.bake.point);
  wgpuRenderPassEncoderDraw(p, state.scene.pv_count + state.scene.leaf_count, 1,
                            0, 0);
  end_render(p);
  end_render(begin_color_pass(encoder, state.bake.acc_view, WGPULoadOp_Clear));
  submit(encoder);
}

static void collect_light(WGPUCommandEncoder encoder, uint32_t offset,
                          WGPURenderPipeline pipeline, uint32_t vertices,
                          uint32_t instances)
{
  WGPURenderPassEncoder p
    = begin_color_pass(encoder, state.bake.acc_view, WGPULoadOp_Load);
  wgpuRenderPassEncoderSetBindGroup(p, 0, state.bake.bake, 1, &offset);
  wgpuRenderPassEncoderSetPipeline(p, pipeline);
  wgpuRenderPassEncoderDraw(p, vertices, instances, 0, 0);
  end_render(p);
}

/* Sky views from first to first + count */
static void bake_sky(uint32_t first, uint32_t count)
{
  WGPUCommandEncoder encoder = create_encoder();
  for (uint32_t i = first; i < first + count; ++i) {
    depth_pass(encoder, state.bake.cull, state.bake.view, i * 512,
               state.bake.depth_view[0], state.pipelines.depth32);
    depth_pass(encoder, state.bake.cull, state.bake.view, i * 512 + 256,
               state.bake.depth_view[1], state.pipelines.depth32);
    collect_light(encoder, i * 256, state.bake.sky, 3, 1);
  }
  submit(encoder);
}

static void bake_lamps(uint32_t first, uint32_t count)
{
  WGPUCommandEncoder encoder = create_encoder();
  for (uint32_t i = first; i < first + count; ++i) {
    depth_pass(encoder, state.bake.cull, state.bake.view,
               (BAKE_SKY_SAMPLES * 2 + i) * 256, state.bake.depth_view[0],
               state.pipelines.depth32);
    collect_light(encoder, (BAKE_SKY_SAMPLES + i) * 256, state.bake.lamp, 4,
                  state.scene.face_count + 1);
  }
  submit(encoder);
}

/* Hand the light over: packed words for vertices and leaves, BC6H and BC4 for
 * the faces */
static void bake_encode(void)
{
  const uint32_t s = LIGHTMAP_SIZE, levels = 2;
  const WGPUTextureUsage usage
    = WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst;
  state.textures.light = create_texture_2d(
    "lightmap", WGPUTextureFormat_BC6HRGBUfloat, s, s, levels, usage);
  state.textures.ao = create_texture_2d("lightmap", WGPUTextureFormat_BC4RUnorm,
                                        s, s, levels, usage);
  state.bake.blocks = create_buffer(
    "bake", (uint64_t)s * s, WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
  uint32_t slots[2 * 64] = {0};
  for (uint32_t l = 0; l < levels; ++l) {
    const uint32_t b = s / 4 >> l;
    uint32_t* slot   = &slots[l * 64];
    slot[2]          = b;
    slot[3]          = b;
    slot[4]          = b;
    slot[6]          = l;
  }
  state.bake.slots
    = create_buffer_with("bake", slots, sizeof(slots), WGPUBufferUsage_Uniform);
  state.bake.light = BIND(state.layouts.light, R_PART(state.bake.slots, 32),
                          R_BUF(state.bake.blocks), R_TEX(state.bake.acc),
                          R_TEX(state.bake.atlas));
  state.bake.apply_vertex
    = BIND(state.layouts.apply, R_BUF(state.bake.params), R_TEX(state.bake.acc),
           R_BUF(state.buffers.vertices));
  state.bake.apply_leaf
    = BIND(state.layouts.apply, R_BUF(state.bake.params), R_TEX(state.bake.acc),
           R_BUF(state.buffers.leaves));

  WGPUCommandEncoder encoder = create_encoder();
  WGPUComputePassEncoder p = wgpuCommandEncoderBeginComputePass(encoder, NULL);
  const uint32_t vertex_count = (uint32_t)(state.scene.vertex_bytes / 20),
                 leaf_count   = (uint32_t)(state.scene.leaf_bytes / 16);
  dispatch(p, state.bake.vertex_light, state.bake.apply_vertex, 256,
           (vertex_count + 64 * 256 - 1) / (64 * 256), 1);
  dispatch(p, state.bake.leaf_light, state.bake.apply_leaf, 256,
           (leaf_count + 64 * 256 - 1) / (64 * 256), 1);
  end_compute(p);
  for (int k = 0; k < 2; ++k) {
    const WGPUComputePipeline pipeline
      = k ? state.pipelines.light_ao : state.pipelines.light_rgb;
    const WGPUTexture texture = k ? state.textures.ao : state.textures.light;
    const uint32_t bytes      = k ? 8 : 16;
    for (uint32_t l = 0; l < levels; ++l) {
      const uint32_t b = s / 4 >> l;
      p                = wgpuCommandEncoderBeginComputePass(encoder, NULL);
      dispatch_at(p, pipeline, state.bake.light, l * 256, groups8(b),
                  groups8(b));
      end_compute(p);
      copy_to_texture(encoder, state.bake.blocks, 0, b * bytes, b, texture, l,
                      0, b * 4, b * 4);
    }
  }
  submit(encoder);
}

static void release_bake(void)
{
  release_texture(&state.bake.atlas);
  release_texture(&state.bake.acc);
  WGPU_RELEASE_RESOURCE(TextureView, state.bake.atlas_view)
  WGPU_RELEASE_RESOURCE(TextureView, state.bake.acc_view)
  for (int i = 0; i < 2; ++i) {
    release_texture(&state.bake.depth[i]);
    WGPU_RELEASE_RESOURCE(TextureView, state.bake.depth_view[i])
  }
  WGPUBuffer* buffers[]
    = {&state.bake.points, &state.bake.charts, &state.bake.params,
       &state.bake.views,  &state.bake.bakes,  &state.bake.blocks,
       &state.bake.slots};
  for (uint32_t i = 0; i < ARRAY_SIZE(buffers); ++i) {
    release_buffer(buffers[i]);
  }
  WGPUBindGroup* groups[]
    = {&state.bake.cull, &state.bake.bake,         &state.bake.view,
       &state.bake.pos,  &state.bake.apply_vertex, &state.bake.apply_leaf,
       &state.bake.light};
  for (uint32_t i = 0; i < ARRAY_SIZE(groups); ++i) {
    release_bind_group(groups[i]);
  }
  WGPU_RELEASE_RESOURCE(RenderPipeline, state.bake.sky)
  WGPU_RELEASE_RESOURCE(RenderPipeline, state.bake.lamp)
  WGPU_RELEASE_RESOURCE(RenderPipeline, state.bake.face)
  WGPU_RELEASE_RESOURCE(RenderPipeline, state.bake.point)
  WGPU_RELEASE_RESOURCE(ComputePipeline, state.bake.vertex_light)
  WGPU_RELEASE_RESOURCE(ComputePipeline, state.bake.leaf_light)
}

/* -------------------------------------------------------------------------- *
 * Sky: two compressed panoramas are cross-faded back and forth. The next one is
 * ray marched one tile per frame into a small scratch texture, compressed into
 * a buffer, and copied over the hidden panorama when it is complete.
 * -------------------------------------------------------------------------- */

static void release_sky(void)
{
  release_texture(&state.textures.sky_a);
  release_texture(&state.textures.sky_b);
  release_texture(&state.textures.sky_tile);
  release_texture(&state.textures.sky_small);
  release_buffer(&state.buffers.sky);
  release_buffer(&state.buffers.sky_slots);
  release_bind_group(&state.groups.sky_march);
  for (uint32_t l = 0; l < SKY_MAX_LEVELS; ++l) {
    release_bind_group(&state.groups.sky_mips[l]);
    release_bind_group(&state.groups.sky_enc[l]);
  }
  for (uint32_t l = 0; l < 3; ++l) {
    release_bind_group(&state.groups.sky_small[l]);
  }
}

static void sky_tile_params(uint32_t tile, double time)
{
  const uint32_t x = tile % SKY_TILES_X, y = tile / SKY_TILES_X,
                 w = state.sky.width, h = w / 4, tw = w / SKY_TILES_X,
                 th    = h / SKY_TILES_Y;
  const float march[8] = {(float)(x * tw),
                          (float)(y * th),
                          (float)w,
                          (float)h,
                          (float)time,
                          state.on[FEATURE_CLOUDS] ? 1.0f : 0.0f,
                          (float)qualities[state.quality].sky_steps,
                          0};
  memcpy(state.sky.data, march, sizeof(march));
  for (uint32_t l = 0; l < state.sky.levels; ++l) {
    uint32_t* u       = &state.sky.data[(l + 1) * 64];
    const bool own    = l < state.sky.own_levels;
    const uint32_t bw = own ? (tw >> l) / 4 : state.sky.level[l].w,
                   bh = own ? (th >> l) / 4 : state.sky.level[l].h;
    u[0]              = own ? x * bw : 0;
    u[1]              = own ? y * bh : 0;
    u[2]              = bw;
    u[3]              = bh;
    u[4]              = state.sky.level[l].row / 16;
    u[5]              = state.sky.level[l].words;
  }
  wgpuQueueWriteBuffer(state.queue, state.buffers.sky_slots, 0, state.sky.data,
                       (size_t)(state.sky.levels + 1) * 256);
}

static void march_sky(WGPUComputePassEncoder pass)
{
  const uint32_t tw = state.sky.width / SKY_TILES_X, th = tw / 2;
  dispatch_at(pass, state.pipelines.skygen, state.groups.sky_march, 0, tw / 8,
              th / 8);
  for (uint32_t l = 1; l < state.sky.own_levels; ++l) {
    dispatch(pass, state.pipelines.mip16, state.groups.sky_mips[l - 1],
             groups8(tw >> l), groups8(th >> l), 1);
  }
  for (uint32_t l = 0; l < state.sky.own_levels; ++l) {
    dispatch_at(pass, state.pipelines.bc6, state.groups.sky_enc[l],
                (l + 1) * 256, groups8((tw >> l) / 4), groups8((th >> l) / 4));
  }
}

static void copy_sky_tile(WGPUCommandEncoder encoder, uint32_t tile)
{
  wgpuCommandEncoderCopyTextureToTexture(
    encoder,
    &(WGPUTexelCopyTextureInfo){
      .texture  = state.textures.sky_tile,
      .mipLevel = state.sky.own_levels - 1,
      .aspect   = WGPUTextureAspect_All,
    },
    &(WGPUTexelCopyTextureInfo){
      .texture = state.textures.sky_small,
      .origin  = {tile % SKY_TILES_X * 8, tile / SKY_TILES_X * 4, 0},
      .aspect  = WGPUTextureAspect_All,
    },
    &(WGPUExtent3D){8, 4, 1});
}

/* The last levels are smaller than a tile's block */
static void finish_sky(WGPUCommandEncoder encoder, const WGPUTexture* targets,
                       uint32_t target_count)
{
  const uint32_t n         = state.sky.own_levels;
  WGPUComputePassEncoder p = wgpuCommandEncoderBeginComputePass(encoder, NULL);
  for (uint32_t k = 0; k < 3; ++k) {
    dispatch(p, state.pipelines.mip16, state.groups.sky_small[k],
             groups8(64u >> k), groups8(16u >> k), 1);
  }
  for (uint32_t k = 0; k < 3; ++k) {
    dispatch_at(p, state.pipelines.bc6, state.groups.sky_enc[n + k],
                (n + k + 1) * 256, groups8(state.sky.level[n + k].w),
                groups8(state.sky.level[n + k].h));
  }
  end_compute(p);
  for (uint32_t t = 0; t < target_count; ++t) {
    for (uint32_t l = 0; l < state.sky.levels; ++l) {
      copy_to_texture(encoder, state.buffers.sky,
                      (uint64_t)state.sky.level[l].words * 4,
                      state.sky.level[l].row, state.sky.level[l].h, targets[t],
                      l, 0, state.sky.level[l].w * 4, state.sky.level[l].h * 4);
    }
  }
}

static void refresh_sky(double time)
{
  const WGPUTexture both[2] = {state.textures.sky_a, state.textures.sky_b};
  for (uint32_t i = 0; i < SKY_TILES; ++i) {
    sky_tile_params(i, time);
    WGPUCommandEncoder encoder = create_encoder();
    WGPUComputePassEncoder p
      = wgpuCommandEncoderBeginComputePass(encoder, NULL);
    march_sky(p);
    end_compute(p);
    copy_sky_tile(encoder, i);
    if (i == SKY_TILES - 1) {
      finish_sky(encoder, both, 2);
    }
    submit(encoder);
  }
  state.sky.tile      = 0;
  state.sky.next_time = time + SKY_CYCLE;
}

static void make_sky(void)
{
  release_sky();
  const uint32_t w = qualities[state.quality].sky_w, h = w / 4,
                 tw = w / SKY_TILES_X, th = h / SKY_TILES_Y;
  state.sky.width    = w;
  const uint32_t own = state.sky.own_levels = log2u(th / 4) + 1;
  const uint32_t levels = state.sky.levels = own + 3;
  const WGPUTextureUsage storage
    = WGPUTextureUsage_StorageBinding | WGPUTextureUsage_TextureBinding
      | WGPUTextureUsage_CopySrc | WGPUTextureUsage_CopyDst;
  WGPUTexture* sky[2] = {&state.textures.sky_a, &state.textures.sky_b};
  for (int k = 0; k < 2; ++k) {
    *sky[k] = create_texture_2d(
      "sky", WGPUTextureFormat_BC6HRGBUfloat, w, h, levels,
      WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst);
  }
  state.textures.sky_tile
    = create_texture_2d("sky", HDR_FORMAT, tw, th, own, storage);
  state.textures.sky_small = create_texture_2d("sky", HDR_FORMAT, SKY_SMALL_W,
                                               SKY_SMALL_H, 4, storage);
  /* word offset, block count and stride of every level in the staging buffer */
  uint32_t words = 0;
  for (uint32_t l = 0; l < levels; ++l) {
    const uint32_t bw = blocks_of(w, l), bh = blocks_of(h, l),
                   row       = stride_of(bw, 16);
    state.sky.level[l].w     = bw;
    state.sky.level[l].h     = bh;
    state.sky.level[l].row   = row;
    state.sky.level[l].words = words;
    words += row / 4 * bh;
  }
  state.buffers.sky
    = create_buffer("sky", (uint64_t)words * 4,
                    WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
  state.buffers.sky_slots
    = create_buffer("uniforms", (uint64_t)(levels + 1) * 256,
                    WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
  memset(state.sky.data, 0, sizeof(state.sky.data));
  state.groups.sky_march
    = BIND(state.layouts.sky, R_PART(state.buffers.sky_slots, 256),
           R_LEVEL(state.textures.sky_tile, 0),
           R_VIEW(state.textures.noise, WGPUTextureViewDimension_3D),
           R_SAMPLER(state.samplers.repeat));
  for (uint32_t l = 0; l < levels; ++l) {
    const WGPUTexture source
      = l < own ? state.textures.sky_tile : state.textures.sky_small;
    state.groups.sky_enc[l] = BIND(
      state.layouts.block, R_PART(state.buffers.sky_slots, 32),
      R_BUF(state.buffers.sky), R_LEVEL(source, l < own ? l : l - own + 1));
  }
  for (uint32_t l = 1; l < own; ++l) {
    state.groups.sky_mips[l - 1]
      = BIND(state.layouts.mip16, R_LEVEL(state.textures.sky_tile, l - 1),
             R_LEVEL(state.textures.sky_tile, l));
  }
  for (uint32_t l = 0; l < 3; ++l) {
    state.groups.sky_small[l]
      = BIND(state.layouts.mip16, R_LEVEL(state.textures.sky_small, l),
             R_LEVEL(state.textures.sky_small, l + 1));
  }
  refresh_sky(0);
}

/* -------------------------------------------------------------------------- *
 * Quality dependent resources
 * -------------------------------------------------------------------------- */

static void make_sun_shadow(void)
{
  const uint32_t size = qualities[state.quality].shadow;
  WGPU_RELEASE_RESOURCE(TextureView, state.views.shadow)
  release_texture(&state.textures.shadow);
  state.textures.shadow = create_texture_2d(
    "sun shadow", WGPUTextureFormat_Depth16Unorm, size, size, 1,
    WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_TextureBinding);
  state.views.shadow = level_view(state.textures.shadow, 0);
  mat4 m;
  ortho_for(m, sun_direction(), NEAR_BOUNDS);
  view_uniform_t view;
  light_view(&view, m);
  wgpuQueueWriteBuffer(state.queue, state.buffers.view, VIEW_SHADOW, &view,
                       sizeof(view));
  WGPUCommandEncoder encoder = create_encoder();
  depth_pass(encoder, state.groups.cull_side, state.groups.view, VIEW_SHADOW,
             state.views.shadow, state.pipelines.depth16);
  submit(encoder);
  memcpy(state.frame_data.shadow_mat, m, sizeof(mat4));
  memcpy(state.refl_data.shadow_mat, m, sizeof(mat4));
}

static WGPUBindGroup create_frame_group(WGPUBuffer buffer)
{
  return BIND(state.layouts.frame, R_BUF(buffer),
              R_SAMPLER(state.samplers.repeat), R_SAMPLER(state.samplers.clamp),
              R_SAMPLER(state.samplers.sky), R_SAMPLER(state.samplers.shadow),
              R_TEX(state.textures.sky_a), R_TEX(state.textures.sky_b),
              R_TEX(state.textures.ripple),
              R_VIEW(state.textures.albedo, WGPUTextureViewDimension_2DArray),
              R_VIEW(state.textures.normal, WGPUTextureViewDimension_2DArray),
              R_TEX(state.textures.light), R_TEX(state.textures.ao),
              R_TEX(state.textures.shadow), R_TEX(state.textures.leaf),
              R_TEX(state.textures.decal));
}

static void make_frame_groups(void)
{
  release_bind_group(&state.groups.frame);
  release_bind_group(&state.groups.refl_frame);
  state.groups.frame      = create_frame_group(state.buffers.frame);
  state.groups.refl_frame = create_frame_group(state.buffers.frame_refl);
  state.bundles.key       = -1;
}

/* -------------------------------------------------------------------------- *
 * Everything whose size depends on the window or the quality level
 * -------------------------------------------------------------------------- */

static void release_screen(void)
{
  WGPUTextureView* views[]
    = {&state.views.msaa, &state.views.depth, &state.views.scene,
       &state.views.hdr,  &state.views.refl,  &state.views.refl_depth};
  for (uint32_t i = 0; i < ARRAY_SIZE(views); ++i) {
    WGPU_RELEASE_RESOURCE(TextureView, *views[i])
  }
  for (uint32_t l = 0; l < BLOOM_LEVELS; ++l) {
    WGPU_RELEASE_RESOURCE(TextureView, state.views.bloom[l])
    release_bind_group(&state.groups.down[l]);
    release_bind_group(&state.groups.up[l]);
  }
  release_bind_group(&state.groups.water);
  release_bind_group(&state.groups.scene);
  release_bind_group(&state.groups.composite);
  release_bind_group(&state.groups.depth);
  release_texture(&state.textures.msaa);
  release_texture(&state.textures.depth);
  release_texture(&state.textures.scene);
  release_texture(&state.textures.hdr);
  release_texture(&state.textures.refl);
  release_texture(&state.textures.refl_depth);
  release_texture(&state.textures.bloom);
}

static uint32_t sample_count(void)
{
  return state.on[FEATURE_MSAA] ? qualities[state.quality].samples : 1;
}

static void resize_screen(void)
{
  const uint32_t w       = (uint32_t)MAX(state.wgpu_context->width, 1),
                 h       = (uint32_t)MAX(state.wgpu_context->height, 1);
  const uint32_t samples = sample_count();
  release_screen();
  state.screen.width   = w;
  state.screen.height  = h;
  state.screen.samples = samples;
  const float scale    = qualities[state.quality].refl;
  const uint32_t rw    = state.screen.refl_width
    = MAX((uint32_t)js_round(w * scale), 1u);
  const uint32_t rh = state.screen.refl_height
    = MAX((uint32_t)js_round(h * scale), 1u);
  const WGPUTextureUsage attachment = WGPUTextureUsage_RenderAttachment;
  const WGPUTextureUsage sampled = attachment | WGPUTextureUsage_TextureBinding;
  /* transient: the single samples only live inside the resolving pass */
  if (samples > 1) {
    state.textures.msaa = create_texture("screen", SCENE_FORMAT, w, h, 1, 1,
                                         samples, WGPUTextureDimension_2D,
                                         attachment | state.transient_usage);
    state.views.msaa    = level_view(state.textures.msaa, 0);
  }
  state.textures.depth
    = create_texture("screen", DEPTH_FORMAT, w, h, 1, 1, samples,
                     WGPUTextureDimension_2D, sampled);
  state.textures.scene
    = create_texture_2d("screen", SCENE_FORMAT, w, h, 1, sampled);
  state.textures.hdr
    = create_texture_2d("screen", HDR_FORMAT, w, h, 1, sampled);
  state.textures.refl
    = create_texture_2d("reflection", SCENE_FORMAT, rw, rh, 1, sampled);
  state.textures.refl_depth
    = create_texture_2d("reflection", DEPTH_FORMAT, rw, rh, 1, attachment);
  const uint32_t bw = MAX(32u, w >> 1), bh = MAX(32u, h >> 1);
  state.textures.bloom
    = create_texture_2d("screen", BLOOM_FORMAT, bw, bh, BLOOM_LEVELS, sampled);
  state.views.depth      = level_view(state.textures.depth, 0);
  state.views.scene      = level_view(state.textures.scene, 0);
  state.views.hdr        = level_view(state.textures.hdr, 0);
  state.views.refl       = level_view(state.textures.refl, 0);
  state.views.refl_depth = level_view(state.textures.refl_depth, 0);
  for (uint32_t l = 0; l < BLOOM_LEVELS; ++l) {
    state.views.bloom[l] = level_view(state.textures.bloom, l);
  }
  for (uint32_t l = 0; l < BLOOM_LEVELS; ++l) {
    state.groups.down[l] = BIND(state.layouts.post,
                                l ? R_LEVEL(state.textures.bloom, l - 1) :
                                    R_TEX(state.textures.hdr),
                                R_SAMPLER(state.samplers.clamp));
    state.groups.up[l]
      = BIND(state.layouts.post, R_LEVEL(state.textures.bloom, l),
             R_SAMPLER(state.samplers.clamp));
  }
  state.groups.water     = BIND(state.layouts.tex, R_TEX(state.textures.refl));
  state.groups.scene     = BIND(state.layouts.tex, R_TEX(state.textures.scene));
  state.groups.composite = BIND(state.layouts.tex2, R_TEX(state.textures.hdr),
                                R_TEX(state.textures.bloom));
  state.groups.depth
    = BIND(samples > 1 ? state.layouts.depth_ms : state.layouts.depth_1s,
           R_TEX(state.textures.depth));
  state.bundles.key = -1;
}

static void apply_quality(void)
{
  if (!state.textures.shadow
      || wgpuTextureGetWidth(state.textures.shadow)
           != qualities[state.quality].shadow) {
    make_sun_shadow();
  }
  if (state.sky.width != qualities[state.quality].sky_w) {
    make_sky();
  }
  else {
    refresh_sky(0);
  }
  make_frame_groups();
  resize_screen();
  state.quality_changed = false;
}

/* -------------------------------------------------------------------------- *
 * Render bundles: the scene never changes, so its draw calls are recorded once;
 * the counts come from the culling passes
 * -------------------------------------------------------------------------- */

static WGPURenderBundleEncoder begin_bundle(uint32_t samples, bool color,
                                            WGPUBindGroup frame)
{
  static const WGPUTextureFormat format = SCENE_FORMAT;
  WGPURenderBundleEncoder b             = wgpuDeviceCreateRenderBundleEncoder(
    state.device, &(WGPURenderBundleEncoderDescriptor){
                    .colorFormatCount   = color ? 1 : 0,
                    .colorFormats       = color ? &format : NULL,
                    .depthStencilFormat = DEPTH_FORMAT,
                    .sampleCount        = samples,
                  });
  wgpuRenderBundleEncoderSetBindGroup(b, 0, frame, 0, NULL);
  return b;
}

static WGPURenderBundle finish_bundle(WGPURenderBundleEncoder b)
{
  WGPURenderBundle bundle = wgpuRenderBundleEncoderFinish(b, NULL);
  wgpuRenderBundleEncoderRelease(b);
  return bundle;
}

static void draw_range(WGPURenderBundleEncoder b, WGPURenderPipeline pipeline,
                       mesh_id_t mesh)
{
  const range_t r = state.scene.ranges[mesh];
  wgpuRenderBundleEncoderSetPipeline(b, pipeline);
  wgpuRenderBundleEncoderDraw(b, 192, r.count, 0, r.first);
}

static void draw_leaves(WGPURenderBundleEncoder b, const scene_pipes_t* p,
                        const lists_t* lists)
{
  wgpuRenderBundleEncoderSetBindGroup(b, 1, lists->leaf, 0, NULL);
  wgpuRenderBundleEncoderSetPipeline(b, p->leaf_near);
  wgpuRenderBundleEncoderDrawIndirect(b, lists->args, 16);
  wgpuRenderBundleEncoderSetPipeline(b, p->leaf_far);
  wgpuRenderBundleEncoderDrawIndirect(b, lists->args, 32);
  if (state.on[FEATURE_LEAVES]) {
    wgpuRenderBundleEncoderSetPipeline(b, p->falling);
    wgpuRenderBundleEncoderDraw(b, 12, qualities[state.quality].falling, 0, 0);
  }
}

static void draw_solid(WGPURenderBundleEncoder b, WGPURenderPipeline pipeline,
                       const lists_t* lists)
{
  wgpuRenderBundleEncoderSetBindGroup(b, 1, lists->geo, 0, NULL);
  wgpuRenderBundleEncoderSetPipeline(b, pipeline);
  wgpuRenderBundleEncoderDrawIndirect(b, lists->args, 0);
}

static void release_bundles(void)
{
  WGPU_RELEASE_RESOURCE(RenderBundle, state.bundles.occluders)
  WGPU_RELEASE_RESOURCE(RenderBundle, state.bundles.first)
  WGPU_RELEASE_RESOURCE(RenderBundle, state.bundles.second)
  WGPU_RELEASE_RESOURCE(RenderBundle, state.bundles.refl)
}

static void record_bundles(void)
{
  release_bundles();
  const uint32_t samples = state.screen.samples;
  const scene_pipes_t* p = main_pipes();
  const scene_pipes_t* q = &state.pipelines.refl;

  WGPURenderBundleEncoder b = begin_bundle(1, false, state.groups.frame);
  draw_solid(b, p->occluder, &state.main_lists);
  state.bundles.occluders = finish_bundle(b);

  b = begin_bundle(samples, false, state.groups.frame);
  draw_solid(b, p->pre, &state.main_lists);
  state.bundles.first = finish_bundle(b);

  b = begin_bundle(samples, true, state.groups.frame);
  draw_solid(b, p->statics, &state.main_lists);
  draw_range(b, p->glass, MESH_GLASS);
  draw_leaves(b, p, &state.main_lists);
  wgpuRenderBundleEncoderSetBindGroup(b, 1, state.groups.water, 0, NULL);
  wgpuRenderBundleEncoderSetPipeline(b, p->water);
  wgpuRenderBundleEncoderDraw(b, 4, 1, 0, 0);
  wgpuRenderBundleEncoderSetPipeline(b, p->sky);
  wgpuRenderBundleEncoderDraw(b, 3, 1, 0, 0);
  wgpuRenderBundleEncoderSetBindGroup(b, 1, state.main_lists.geo, 0, NULL);
  draw_range(b, p->decal, MESH_DECAL);
  wgpuRenderBundleEncoderSetBindGroup(b, 1, state.groups.wire, 0, NULL);
  wgpuRenderBundleEncoderSetPipeline(b, p->wire);
  wgpuRenderBundleEncoderDraw(b, 4, state.scene.wire_count, 0, 0);
  state.bundles.second = finish_bundle(b);

  b = begin_bundle(1, true, state.groups.refl_frame);
  wgpuRenderBundleEncoderSetBindGroup(b, 1, state.groups.mask_fill, 0, NULL);
  wgpuRenderBundleEncoderSetPipeline(b, q->fill);
  wgpuRenderBundleEncoderDraw(b, 3, 1, 0, 0);
  draw_solid(b, q->statics, &state.side_lists);
  wgpuRenderBundleEncoderSetBindGroup(b, 2, state.groups.model, 0, NULL);
  draw_range(b, q->walker, MESH_WALKER);
  draw_range(b, q->glass, MESH_GLASS);
  draw_leaves(b, q, &state.side_lists);
  wgpuRenderBundleEncoderSetPipeline(b, q->sky);
  wgpuRenderBundleEncoderDraw(b, 3, 1, 0, 0);
  state.bundles.refl = finish_bundle(b);
}

/* -------------------------------------------------------------------------- *
 * Frame
 * -------------------------------------------------------------------------- */

static void write_frame(frame_uniform_t* u, double time, mat4 view, mat4 vp,
                        uint32_t w, uint32_t h, double eye_y)
{
  const double t = tan(VERTICAL_FOV / 2),
               a = t * state.screen.width / state.screen.height;
  const v3_t sun = sun_direction();
  memcpy(u->view_proj, vp, sizeof(mat4));
  const double blend       = (double)state.sky.tile / SKY_TILES;
  const float values[7][4] = {
    {(float)state.cam.x, (float)eye_y, (float)state.cam.z, (float)time},
    {(float)sun.x, (float)sun.y, (float)sun.z,
     (float)state.on[FEATURE_SHADOWS]},
    {0.09f, 0.094f, 0.1f, (float)state.on[FEATURE_BAKED]},
    {0.0050f, 0.002f, (float)state.on[FEATURE_VOLUMES], 0.92f},
    {(float)state.on[FEATURE_REFLECTIONS], (float)state.on[FEATURE_RIPPLES], 0,
     0},
    {(float)w, (float)h, 1.0f / w, 1.0f / h},
    {(float)(state.sky.flip ? 1 - blend : blend), NEAR_PLANE,
     (float)state.cam.fade, (float)state.cam.beam},
  };
  memcpy(u->cam, values, sizeof(values));
  for (int i = 0; i < 3; ++i) {
    u->ray_x[i] = (float)(view[i][0] * a);
    u->ray_y[i] = (float)(view[i][1] * t);
    u->ray_z[i] = -view[i][2];
  }
}

/* View matrix of camera.c (first person) and a reversed, infinite projection */
static void camera_matrices(mat4 view, mat4 proj)
{
  const double pitch = asin(clampd(state.cam.fy, -1, 1)),
               yaw   = atan2(-state.cam.fx, -state.cam.fz);
  camera_set_rotation(
    &state.camera, (vec3){(float)(-pitch / DEG_D), (float)(-yaw / DEG_D), 0});
  camera_set_translation(
    &state.camera,
    (vec3){(float)-state.cam.x, (float)-state.cam.y, (float)-state.cam.z});
  glm_mat4_copy(state.camera.matrices.view, view);
  perspective_matrix_reversed_z_infinite_far(
    (float)VERTICAL_FOV, (float)state.screen.width / state.screen.height,
    NEAR_PLANE, proj);
}

static void execute_bundle(WGPURenderPassEncoder pass, WGPURenderBundle bundle)
{
  wgpuRenderPassEncoderExecuteBundles(pass, 1, &bundle);
}

static void begin_main_passes(WGPUCommandEncoder encoder)
{
  const WGPURenderPassDepthStencilAttachment first_depth = {
    .view            = state.views.depth,
    .depthLoadOp     = WGPULoadOp_Clear,
    .depthStoreOp    = WGPUStoreOp_Store,
    .depthClearValue = 0,
  };
  /* depth first, so hidden surfaces are never shaded */
  WGPURenderPassEncoder p = wgpuCommandEncoderBeginRenderPass(
    encoder, &(WGPURenderPassDescriptor){
               .depthStencilAttachment = &first_depth,
             });
  execute_bundle(p, state.bundles.first);
  end_render(p);
  /* then all colours in one pass that resolves the samples */
  const bool msaa                            = state.screen.samples > 1;
  WGPURenderPassDepthStencilAttachment depth = first_depth;
  depth.depthLoadOp                          = WGPULoadOp_Load;
  p = wgpuCommandEncoderBeginRenderPass(
    encoder, &(WGPURenderPassDescriptor){
               .colorAttachmentCount = 1,
               .colorAttachments =
                 &(WGPURenderPassColorAttachment){
                   .view          = msaa ? state.views.msaa : state.views.scene,
                   .depthSlice    = WGPU_DEPTH_SLICE_UNDEFINED,
                   .resolveTarget = msaa ? state.views.scene : 0,
                   .loadOp        = WGPULoadOp_Clear,
                   .storeOp = msaa ? WGPUStoreOp_Discard : WGPUStoreOp_Store,
                 },
               .depthStencilAttachment = &depth,
             });
  execute_bundle(p, state.bundles.second);
  end_render(p);
}

/* Fog, shafts and glow over the resolved image, bloom and tone mapping */
static void post_process(WGPUCommandEncoder encoder)
{
  WGPURenderPassEncoder p
    = begin_color_pass(encoder, state.views.hdr, WGPULoadOp_Clear);
  wgpuRenderPassEncoderSetBindGroup(p, 0, state.groups.frame, 0, NULL);
  wgpuRenderPassEncoderSetPipeline(p, state.pipelines.resolved);
  wgpuRenderPassEncoderSetBindGroup(p, 1, state.groups.scene, 0, NULL);
  wgpuRenderPassEncoderDraw(p, 3, 1, 0, 0);
  if (state.on[FEATURE_VOLUMES]) {
    const air_pipes_t* air = air_pipes();
    wgpuRenderPassEncoderSetBindGroup(p, 1, state.groups.depth, 0, NULL);
    wgpuRenderPassEncoderSetBindGroup(p, 2, state.groups.fog, 0, NULL);
    wgpuRenderPassEncoderSetPipeline(p, air->fog);
    wgpuRenderPassEncoderDraw(p, 4, state.fog_count, 0, 0);
    const uint32_t first = state.cam.beam > 0 ? 0 : 2;
    wgpuRenderPassEncoderSetPipeline(p, air->beam);
    wgpuRenderPassEncoderDraw(p, 288, BEAM_COUNT - first, 0, first);
    wgpuRenderPassEncoderSetPipeline(p, air->glow);
    wgpuRenderPassEncoderDraw(p, 4, MIN(MAX_LAMPS, state.lamp_count), 0, 0);
  }
  end_render(p);
  for (uint32_t i = 0; i < BLOOM_LEVELS; ++i) {
    p = begin_color_pass(encoder, state.views.bloom[i], WGPULoadOp_Clear);
    wgpuRenderPassEncoderSetPipeline(p, i ? state.pipelines.down :
                                            state.pipelines.down_first);
    wgpuRenderPassEncoderSetBindGroup(p, 0, state.groups.down[i], 0, NULL);
    wgpuRenderPassEncoderDraw(p, 3, 1, 0, 0);
    end_render(p);
  }
  for (int i = BLOOM_LEVELS - 2; i >= 0; --i) {
    p = begin_color_pass(encoder, state.views.bloom[i], WGPULoadOp_Load);
    wgpuRenderPassEncoderSetPipeline(p, state.pipelines.up);
    wgpuRenderPassEncoderSetBindGroup(p, 0, state.groups.up[i + 1], 0, NULL);
    wgpuRenderPassEncoderDraw(p, 3, 1, 0, 0);
    end_render(p);
  }
  p = begin_color_pass(encoder, state.wgpu_context->swapchain_view,
                       WGPULoadOp_Clear);
  wgpuRenderPassEncoderSetPipeline(p, state.pipelines.composite);
  wgpuRenderPassEncoderSetBindGroup(p, 0, state.groups.frame, 0, NULL);
  wgpuRenderPassEncoderSetBindGroup(p, 1, state.groups.composite, 0, NULL);
  wgpuRenderPassEncoderDraw(p, 3, 1, 0, 0);
  end_render(p);
}

/* Culling of this frame: last frame's list -> small depth map -> Hi-Z -> this
 * frame's lists. The sky tile and the falling leaves share the compute pass. */
static void compute_passes(WGPUCommandEncoder encoder, bool cull, bool reflect)
{
  WGPURenderPassEncoder r = wgpuCommandEncoderBeginRenderPass(
    encoder, &(WGPURenderPassDescriptor){
               .depthStencilAttachment =
                 &(WGPURenderPassDepthStencilAttachment){
                   .view            = state.views.occluders,
                   .depthLoadOp     = WGPULoadOp_Clear,
                   .depthStoreOp    = WGPUStoreOp_Store,
                   .depthClearValue = 0,
                 },
             });
  if (cull) {
    execute_bundle(r, state.bundles.occluders);
  }
  end_render(r);
  wgpuCommandEncoderCopyBufferToBuffer(encoder, state.buffers.args_copy, 0,
                                       state.main_lists.args, 0, ARGS_SIZE);
  if (reflect) {
    wgpuCommandEncoderCopyBufferToBuffer(encoder, state.buffers.args_copy, 0,
                                         state.side_lists.args, 0, ARGS_SIZE);
  }
  const uint32_t wc        = (state.scene.ranges[MESH_OPAQUE].count + 63) / 64,
                 wl        = (state.scene.leaf_cluster_count + 63) / 64;
  WGPUComputePassEncoder p = wgpuCommandEncoderBeginComputePass(encoder, NULL);
  dispatch(p, state.pipelines.hiz, state.groups.hiz, HIZ_W / 8, HIZ_H / 8, 1);
  for (uint32_t l = 0; l + 1 < HIZ_LEVELS; ++l) {
    dispatch(p, state.pipelines.hiz_down, state.groups.hiz_down[l],
             groups8(HIZ_W >> (l + 1)), groups8(HIZ_H >> (l + 1)), 1);
  }
  dispatch_at(p, state.pipelines.cull_clusters, state.groups.cull_main,
              VIEW_MAIN, wc, 1);
  dispatch_at(p, state.pipelines.cull_leaves, state.groups.cull_main, VIEW_MAIN,
              wl, 1);
  if (reflect) {
    dispatch(p, state.pipelines.mask, state.groups.mask, HIZ_W / 16, HIZ_H / 16,
             1);
    dispatch_at(p, state.pipelines.cull_clusters, state.groups.cull_side,
                VIEW_REFL, wc, 1);
    dispatch_at(p, state.pipelines.cull_leaves, state.groups.cull_side,
                VIEW_REFL, wl, 1);
  }
  march_sky(p);
  if (state.on[FEATURE_LEAVES]) {
    dispatch(p, state.pipelines.sim, state.groups.sim, (MAX_FALLING + 63) / 64,
             1, 1);
  }
  end_compute(p);
}

static void render_scene(double time, double dt)
{
  const bool reflect = state.on[FEATURE_REFLECTIONS] && state.cam.y > 0.02;
  if (sample_count() != state.screen.samples) {
    resize_screen();
  }
  const int key
    = (state.on[FEATURE_A2C] ? 1 : 0) | (state.on[FEATURE_LEAVES] ? 2 : 0);
  if (key != state.bundles.key) {
    record_bundles();
    state.bundles.key = key;
  }

  /* reversed, infinite depth; the reflection looks from below the water
   * through the mirrored world */
  mat4 view, proj, vp, mirror = GLM_MAT4_IDENTITY_INIT, refl_view, vp_refl;
  camera_matrices(view, proj);
  mirror[1][1] = -1;
  glm_mat4_mul(proj, view, vp);
  glm_mat4_mul(view, mirror, refl_view);
  glm_mat4_mul(proj, refl_view, vp_refl);
  write_frame(&state.frame_data, time, view, vp, state.screen.width,
              state.screen.height, state.cam.y);
  wgpuQueueWriteBuffer(state.queue, state.buffers.frame, 0, &state.frame_data,
                       sizeof(state.frame_data));
  const bool cull          = state.on[FEATURE_CULLING];
  const double eye[3]      = {state.cam.x, state.cam.y, state.cam.z};
  const double mirrored[3] = {state.cam.x, -state.cam.y, state.cam.z};
  view_data(&state.view_data[0], &vp[0][0], eye, cull, cull, 26, -1e9f,
            NEAR_PLANE);
  view_data(&state.view_data[1], &vp_refl[0][0], mirrored, cull, 0, 10,
            cull ? 0 : -1e9f, NEAR_PLANE);
  if (!cull) {
    for (int v = 0; v < 2; ++v) {
      for (int i = 0; i < 6; ++i) {
        float* plane = state.view_data[v].planes[i];
        plane[0] = plane[1] = plane[2] = 0;
        plane[3]                       = 1e9f;
      }
    }
  }
  wgpuQueueWriteBuffer(state.queue, state.buffers.view, VIEW_MAIN,
                       &state.view_data[0], sizeof(view_uniform_t));
  if (reflect) {
    write_frame(&state.refl_data, time, refl_view, vp_refl,
                state.screen.refl_width, state.screen.refl_height,
                -state.cam.y);
    wgpuQueueWriteBuffer(state.queue, state.buffers.frame_refl, 0,
                         &state.refl_data, sizeof(state.refl_data));
    wgpuQueueWriteBuffer(state.queue, state.buffers.view, VIEW_REFL,
                         &state.view_data[1], sizeof(view_uniform_t));
    wgpuQueueWriteBuffer(state.queue, state.buffers.model, 0,
                         state.walker_model, sizeof(state.walker_model));
  }
  if (state.on[FEATURE_LEAVES]) {
    state.sim_data.time[0] = (float)dt;
    state.sim_data.time[1] = (float)time;
    wgpuQueueWriteBuffer(state.queue, state.buffers.sim, 0, &state.sim_data,
                         sizeof(state.sim_data));
  }
  sky_tile_params(state.sky.tile, state.sky.next_time);

  WGPUCommandEncoder encoder = create_encoder();
  compute_passes(encoder, cull, reflect);
  copy_sky_tile(encoder, state.sky.tile);
  if (++state.sky.tile == SKY_TILES) {
    const WGPUTexture hidden
      = state.sky.flip ? state.textures.sky_b : state.textures.sky_a;
    finish_sky(encoder, &hidden, 1);
    state.sky.flip ^= 1;
    state.sky.tile      = 0;
    state.sky.next_time = time + SKY_CYCLE;
  }
  if (reflect) {
    WGPURenderPassEncoder p = wgpuCommandEncoderBeginRenderPass(
      encoder,
      &(WGPURenderPassDescriptor){
        .colorAttachmentCount = 1,
        .colorAttachments =
          &(WGPURenderPassColorAttachment){
            .view       = state.views.refl,
            .depthSlice = WGPU_DEPTH_SLICE_UNDEFINED,
            .loadOp     = WGPULoadOp_Clear,
            .storeOp    = WGPUStoreOp_Store,
          },
        .depthStencilAttachment =
          &(WGPURenderPassDepthStencilAttachment){
            .view            = state.views.refl_depth,
            .depthLoadOp     = WGPULoadOp_Clear,
            .depthStoreOp    = WGPUStoreOp_Discard,
            .depthClearValue = 0,
          },
      });
    execute_bundle(p, state.bundles.refl);
    end_render(p);
  }
  begin_main_passes(encoder);
  post_process(encoder);
  submit(encoder);
}

/* -------------------------------------------------------------------------- *
 * Camera director and walking. Eye height, speeds, field of view and the four
 * title shots are the original's.
 * -------------------------------------------------------------------------- */

/* eye and view direction, from and to */
static const double shots[SHOT_COUNT][12] = {
  {-18.06, 2.63, -18.25, 0.54, 0.13, 0.83, -10.6, 3.34, -10.04, 0.8, -0.04,
   0.6},
  {-47.65, 5.41, 7.65, 0.6, 0.46, -0.66, -51.26, 5.12, 8.92, 0.62, 0.51, -0.6},
  {-14.5, 1.45, -1.53, 0.19, 0.37, -0.91, -22.45, 12.95, -5.23, 0.66, -0.55,
   -0.51},
  {-28.38, 1.45, 36.61, 0.58, 0.24, -0.78, -34.6, 1.29, 23.77, 0.91, 0.28,
   -0.3},
};

static double now_seconds(void)
{
  return (double)wgpu_now_ns() / SECONDS_TO_NS;
}

#ifdef __WAJIC__
/* Mouse look uses pointer lock in the browser */
// clang-format off
WAJIC(void, JSPointerLockInit, (), {
  WA.atfDx = 0;
  WA.atfDy = 0;
  document.addEventListener('mousemove', function(e) {
    if (document.pointerLockElement === WA.canvas) {
      WA.atfDx += e.movementX;
      WA.atfDy += e.movementY;
    }
  });
})

WAJIC(void, JSPointerLock, (int lock), {
  if (lock) {
    var p = WA.canvas.requestPointerLock();
    if (p && p.catch) {
      p.catch(function(){});
    }
  }
  else if (document.pointerLockElement) {
    document.exitPointerLock();
  }
})

WAJIC(void, JSPointerDelta, (float* delta), {
  MF32[delta >> 2]       = WA.atfDx;
  MF32[(delta >> 2) + 1] = WA.atfDy;
  WA.atfDx               = 0;
  WA.atfDy               = 0;
})
// clang-format on
#endif

static void lock_pointer(bool lock)
{
#ifdef __WAJIC__
  JSPointerLock(lock ? 1 : 0);
#else
  wgpu_set_cursor_captured(lock);
  state.input.is_captured = lock;
#endif
  /* start from the next reported position */
  state.input.is_looking = false;
}

static void look_by(double dx, double dy)
{
  state.player.yaw -= dx * LOOK_SPEED;
  state.player.pitch = clampd(state.player.pitch - dy * LOOK_SPEED, -1.5, 1.5);
}

static bool key_down(keycode_t key)
{
  return state.input.keys[key] != 0;
}

static void aim(double ex, double ey, double ez, double tx, double ty,
                double tz)
{
  const double dx = tx - ex, dy = ty - ey, dz = tz - ez;
  double l     = hypot3d(dx, dy, dz);
  l            = l != 0 ? l : 1;
  state.cam.x  = ex;
  state.cam.y  = ey;
  state.cam.z  = ez;
  state.cam.fx = dx / l;
  state.cam.fy = dy / l;
  state.cam.fz = dz / l;
}

static void update_demo(double dt)
{
  state.game.demo_time
    = fmod(state.game.demo_time + dt, SHOT_COUNT * SHOT_TIME);
  const int i     = (int)(state.game.demo_time / SHOT_TIME);
  const double* s = shots[i];
  const double u  = state.game.demo_time / SHOT_TIME - i;
  const double ex = lerpd(s[0], s[6], u), ey = lerpd(s[1], s[7], u),
               ez = lerpd(s[2], s[8], u);
  aim(ex, ey, ez, ex + lerpd(s[3], s[9], u), ey + lerpd(s[4], s[10], u),
      ez + lerpd(s[5], s[11], u));
  const double edge = fmin(u, 1 - u) * SHOT_TIME;
  state.cam.fade    = clampd(edge / 0.45, 0, 1);
  state.cam.beam    = 0;
}

static void update_look(void)
{
  const double cp = cos(state.player.pitch);
  state.cam.fx    = -sin(state.player.yaw) * cp;
  state.cam.fy    = sin(state.player.pitch);
  state.cam.fz    = -cos(state.player.yaw) * cp;
}

/* Fade out at the booth, then the flight towards the lighthouse */
static void start_ending(void)
{
  state.game.mode         = MODE_ENDING;
  state.game.end_time     = 0;
  state.game.is_end_shown = false;
  /* eye and look target at the moment the booth is reached */
  const double from[6] = {state.cam.x,
                          state.cam.y,
                          state.cam.z,
                          state.cam.x + state.cam.fx * 3,
                          state.cam.y + state.cam.fy * 3,
                          state.cam.z + state.cam.fz * 3};
  memcpy(state.game.end_from, from, sizeof(from));
  state.game.hint_until = 0;
  lock_pointer(false);
}

static void movement_input(double* forward, double* right)
{
  *forward = (key_down(KEY_W) || key_down(KEY_UP) ? 1 : 0)
             - (key_down(KEY_S) || key_down(KEY_DOWN) ? 1 : 0);
  *right   = (key_down(KEY_D) || key_down(KEY_RIGHT) ? 1 : 0)
             - (key_down(KEY_A) || key_down(KEY_LEFT) ? 1 : 0);
}

static bool is_running(void)
{
  return key_down(KEY_LEFT_SHIFT) || key_down(KEY_RIGHT_SHIFT);
}

static void update_walk(double dt)
{
  double f, r;
  movement_input(&f, &r);
  if (f != 0 || r != 0) {
    const double speed
      = (is_running() ? RUN_SPEED : WALK_SPEED) / hypot2d(f, r) * dt;
    const double s = sin(state.player.yaw), c = cos(state.player.yaw);
    const double mx = (-s * f + c * r) * speed, mz = (-c * f - s * r) * speed;
    /* one axis at a time, so walls are slid along */
    if (walkable(state.player.x + mx, state.player.z, state.player.y)) {
      state.player.x += mx;
      state.player.y
        = ground_at(state.player.x, state.player.z, state.player.y);
    }
    if (walkable(state.player.x, state.player.z + mz, state.player.y)) {
      state.player.z += mz;
      state.player.y
        = ground_at(state.player.x, state.player.z, state.player.y);
    }
  }
  state.player.eye_y
    += (state.player.y - state.player.eye_y) * fmin(1, dt * 12);
  state.cam.x = state.player.x;
  state.cam.y = state.player.eye_y + EYE_HEIGHT;
  state.cam.z = state.player.z;
  update_look();
  state.cam.fade = fmin(1, state.cam.fade + dt * 1.2);
  state.cam.beam = 0;
  if (hypot2d(state.player.x - BOOTH[0], state.player.z - BOOTH[2]) < 1.9) {
    start_ending();
  }
}

static void update_fly(double dt)
{
  double f, r;
  movement_input(&f, &r);
  const double u     = (key_down(KEY_E) ? 1 : 0) - (key_down(KEY_Q) ? 1 : 0);
  const double speed = (is_running() ? 24 : 8) * dt;
  update_look();
  state.cam.x += (state.cam.fx * f + cos(state.player.yaw) * r) * speed;
  state.cam.y = fmax(0.15, state.cam.y + (state.cam.fy * f + u) * speed);
  state.cam.z += (state.cam.fz * f - sin(state.player.yaw) * r) * speed;
  state.cam.fade = 1;
}

static void to_title(void)
{
  state.game.mode         = MODE_TITLE;
  state.game.demo_time    = 0;
  state.game.is_end_shown = false;
  state.game.hint_until   = 0;
  lock_pointer(false);
}

/* Fade out at the booth; rise in front of and over it on a curve; then fly on
 * towards the lighthouse while its beams come up, credits, fade, title */
static void update_ending(double dt)
{
  static const double end_a[3]   = {-30.9, 1.9, 44.1};
  static const double end_b[3]   = {-33.4, 5.6, 45.1};
  static const double end_dir[3] = {-0.925, 0, 0.38};
  state.game.end_time += dt;
  const double t  = state.game.end_time;
  const double* e = state.game.end_from;
  if (t < 1) {
    aim(e[0], e[1], e[2], e[3], e[4], e[5]);
    state.cam.fade = 1 - t;
    return;
  }
  const double p = fmin((t - 1) / ENDING_RISE, 1), a = (1 - p) * (1 - p),
               b = 2 * p * (1 - p), c = p * p;
  double x = a * e[0] + b * end_a[0] + c * end_b[0],
         y = a * e[1] + b * end_a[1] + c * end_b[1],
         z = a * e[2] + b * end_a[2] + c * end_b[2];
  if (t > 1 + ENDING_RISE) {
    const double s = t - 1 - ENDING_RISE, k = fmin(s, 5);
    /* 1 to 4 m/s in five seconds */
    const double d = k + 0.3 * k * k + fmax(0, s - 5) * 4;
    x += end_dir[0] * d;
    z += end_dir[2] * d;
    y += 5 * smoothd(clampd(s / 30, 0, 1));
  }
  aim(x, y, z, x + end_dir[0], y + end_dir[1], z + end_dir[2]);
  state.cam.fade = clampd(2 * p - 0.5, 0, 1) * clampd((46.2 - t) / 1.5, 0, 1);
  state.cam.beam = clampd((-65 - x) / 60, 0, 1);
  if (t > 24) {
    state.game.is_end_shown = true;
  }
  if (t > 46.7) {
    to_title();
  }
}

static void play(void)
{
  state.game.mode       = MODE_WALK;
  state.player.x        = SPAWN[0];
  state.player.y        = SPAWN[1];
  state.player.eye_y    = SPAWN[1];
  state.player.z        = SPAWN[2];
  state.player.yaw      = SPAWN_YAW;
  state.player.pitch    = 0;
  state.cam.fade        = 0;
  state.game.hint_until = now_seconds() + HINT_SECONDS;
  lock_pointer(true);
}

static void show_toast(const char* text)
{
  snprintf(state.game.toast, sizeof(state.game.toast), "%s", text);
  state.game.toast_until = now_seconds() + TOAST_SECONDS;
}

static void toggle_feature(int n)
{
  state.on[n] = !state.on[n];
  if (n == FEATURE_CLOUDS) {
    refresh_sky(state.sky.next_time);
  }
  char text[96];
  snprintf(text, sizeof(text), "%d  %s: %s", n % 10, feature_names[n - 1],
           state.on[n] ? "on" : "off");
  show_toast(text);
}

static void update_game(double dt)
{
  switch (state.game.mode) {
    case MODE_TITLE:
      update_demo(dt);
      break;
    case MODE_WALK:
      update_walk(dt);
      break;
    case MODE_FLY:
      update_fly(dt);
      break;
    case MODE_ENDING:
      update_ending(dt);
      break;
  }
  /* the walker only exists in reflections */
  const float c = (float)cos(state.player.yaw),
              s = (float)sin(state.player.yaw);
  float* m      = state.walker_model;
  m[0]          = c;
  m[2]          = -s;
  m[8]          = s;
  m[10]         = c;
  m[12]         = (float)state.player.x;
  m[13] = state.game.mode == MODE_WALK ? (float)state.player.eye_y : -100.0f;
  m[14] = (float)state.player.z;
}

/* -------------------------------------------------------------------------- *
 * User interface (Dear ImGui), drawn like the original's HTML overlays
 * -------------------------------------------------------------------------- */

/* A thin stroke font for the headings and buttons: capital height 1, points as
 * x, y pairs, strokes separated by -1 */
typedef struct {
  char c;
  float width;
  const float* points;
  uint32_t count;
} glyph_t;

#define GLYPH_A 0, 1, .36f, 0, .72f, 1, -1, -1, .14f, .66f, .58f, .66f
#define GLYPH_D                                                                \
  0, 0, 0, 1, .28f, 1, .49f, .94f, .62f, .8f, .68f, .5f, .62f, .2f, .49f,      \
    .06f, .28f, 0, 0, 0
#define GLYPH_E .56f, 0, 0, 0, 0, 1, .56f, 1, -1, -1, 0, .48f, .5f, .48f
#define GLYPH_F .54f, 0, 0, 0, 0, 1, -1, -1, 0, .48f, .48f, .48f
#define GLYPH_G                                                                \
  .7f, .17f, .57f, .04f, .4f, 0, .2f, .05f, .06f, .22f, 0, .5f, .06f, .78f,    \
    .2f, .95f, .4f, 1, .58f, .96f, .72f, .85f, .72f, .53f, .44f, .53f
#define GLYPH_H 0, 0, 0, 1, -1, -1, .66f, 0, .66f, 1, -1, -1, 0, .5f, .66f, .5f
#define GLYPH_I .03f, 0, .03f, 1
#define GLYPH_L 0, 0, 0, 1, .52f, 1
#define GLYPH_O_RING                                                           \
  .4f, 0, .6f, .05f, .74f, .22f, .8f, .5f, .74f, .78f, .6f, .95f, .4f, 1, .2f, \
    .95f, .06f, .78f, 0, .5f, .06f, .22f, .2f, .05f, .4f, 0
#define GLYPH_P                                                                \
  0, 1, 0, 0, .34f, 0, .52f, .07f, .6f, .26f, .52f, .45f, .34f, .52f, 0, .52f
#define GLYPH_Q GLYPH_O_RING, -1, -1, .5f, .72f, .82f, 1.04f
#define GLYPH_R GLYPH_P, -1, -1, .32f, .52f, .62f, 1
#define GLYPH_T 0, 0, .62f, 0, -1, -1, .31f, 0, .31f, 1
#define GLYPH_U                                                                \
  0, 0, 0, .68f, .07f, .9f, .2f, .98f, .33f, 1, .46f, .98f, .59f, .9f, .66f,   \
    .68f, .66f, 0
#define GLYPH_Y 0, 0, .33f, .48f, .66f, 0, -1, -1, .33f, .48f, .33f, 1

#define GLYPH_POINTS(name, ...) static const float name[] = {__VA_ARGS__};
GLYPH_POINTS(points_a, GLYPH_A)
GLYPH_POINTS(points_d, GLYPH_D)
GLYPH_POINTS(points_e, GLYPH_E)
GLYPH_POINTS(points_f, GLYPH_F)
GLYPH_POINTS(points_g, GLYPH_G)
GLYPH_POINTS(points_h, GLYPH_H)
GLYPH_POINTS(points_i, GLYPH_I)
GLYPH_POINTS(points_l, GLYPH_L)
GLYPH_POINTS(points_o, GLYPH_O_RING)
GLYPH_POINTS(points_p, GLYPH_P)
GLYPH_POINTS(points_q, GLYPH_Q)
GLYPH_POINTS(points_r, GLYPH_R)
GLYPH_POINTS(points_t, GLYPH_T)
GLYPH_POINTS(points_u, GLYPH_U)
GLYPH_POINTS(points_y, GLYPH_Y)

#define GLYPH(c, w, p) {c, w, p, (uint32_t)ARRAY_SIZE(p) / 2}
static const glyph_t glyphs[] = {
  GLYPH('A', .72f, points_a), GLYPH('D', .68f, points_d),
  GLYPH('E', .56f, points_e), GLYPH('F', .54f, points_f),
  GLYPH('G', .72f, points_g), GLYPH('H', .66f, points_h),
  GLYPH('I', .06f, points_i), GLYPH('L', .52f, points_l),
  GLYPH('O', .80f, points_o), GLYPH('P', .60f, points_p),
  GLYPH('Q', .80f, points_q), GLYPH('R', .62f, points_r),
  GLYPH('T', .62f, points_t), GLYPH('U', .66f, points_u),
  GLYPH('Y', .66f, points_y),
};

#define GLYPH_GAP 0.22f  /* side bearings, in capital heights */
#define CAP_HEIGHT 0.73f /* of the font size */

static ImU32 rgba(uint32_t r, uint32_t g, uint32_t b, double a)
{
  const uint32_t alpha = (uint32_t)(clampd(a, 0, 1) * 255.0 + 0.5);
  return (alpha << 24) | (b << 16) | (g << 8) | r;
}

static const glyph_t* find_glyph(char c)
{
  for (uint32_t i = 0; i < ARRAY_SIZE(glyphs); ++i) {
    if (glyphs[i].c == c) {
      return &glyphs[i];
    }
  }
  return NULL;
}

/* Width of spaced capitals at font size em (trailing spacing included, as CSS
 * centres it) */
static float heading_width(const char* text, float em, float spacing)
{
  const float cap = em * CAP_HEIGHT;
  float width     = 0;
  for (const char* c = text; *c; ++c) {
    const glyph_t* g = find_glyph(*c);
    width += (g ? (g->width + GLYPH_GAP) * cap : 0.3f * em) + spacing * em;
  }
  return width;
}

/* Draws spaced capitals with their top-left at (x, cap top) */
static void draw_heading(ImDrawList* list, const char* text, float x, float top,
                         float em, float spacing, float thickness, ImU32 color)
{
  const float cap = em * CAP_HEIGHT;
  for (const char* c = text; *c; ++c) {
    const glyph_t* g = find_glyph(*c);
    if (!g) {
      x += (0.3f + spacing) * em;
      continue;
    }
    const float ox = x + 0.5f * GLYPH_GAP * cap;
    ImVec2 stroke[32];
    uint32_t n = 0;
    for (uint32_t i = 0; i <= g->count; ++i) {
      if (i == g->count || g->points[i * 2] < 0) {
        ImDrawList_AddPolyline(list, stroke, (int)n, color, ImDrawFlags_None,
                               thickness);
        n = 0;
        continue;
      }
      stroke[n++] = (ImVec2){ox + g->points[i * 2] * cap,
                             top + g->points[i * 2 + 1] * cap};
    }
    x += (g->width + GLYPH_GAP) * cap + spacing * em;
  }
}

/* Heading with a soft drop shadow */
static void draw_title_text(ImDrawList* list, const char* text, float x,
                            float top, float em, float spacing, float thickness,
                            double alpha)
{
  draw_heading(list, text, x, top + 2, em, spacing, thickness + 4,
               rgba(0, 0, 0, 0.18 * alpha));
  draw_heading(list, text, x, top, em, spacing, thickness,
               rgba(0xe8, 0xed, 0xf2, alpha));
}

static float title_size(float w, float h)
{
  return fminf(0.08f * w, 0.11f * h);
}

/* "AFTER" above a small raised "THE" and "FLOOD"; baselines 1 em apart */
static void draw_title(ImDrawList* list, float cx, float top, float em,
                       double alpha)
{
  const float spacing = 0.16f, cap = em * CAP_HEIGHT;
  const float line1 = top + 0.88f * em, line2 = line1 + em;
  draw_title_text(list, "AFTER", cx - heading_width("AFTER", em, spacing) / 2,
                  line1 - cap, em, spacing, em * 0.035f, alpha);
  const float small = 0.42f * em;
  const float w_the = heading_width("THE", small, 0.2f) + 0.2f * small;
  const float w     = w_the + heading_width("FLOOD", em, spacing);
  const float x     = cx - w / 2;
  draw_title_text(list, "THE", x, line2 - 0.45f * small - small * CAP_HEIGHT,
                  small, 0.2f, small * 0.05f, alpha);
  draw_title_text(list, "FLOOD", x + w_the, line2 - cap, em, spacing,
                  em * 0.035f, alpha);
}

/* Default font at an arbitrary size */
static ImVec2 body_text_size(const char* text, const char* end, float size)
{
  const ImVec2 s = igCalcTextSize(text, end, false, -1.0f);
  const float k  = size / igGetFontSize();
  return (ImVec2){s.x * k, size};
}

/* Lines of text, centred on x (or left aligned when centred is false).
 * Returns the width of the widest line. */
static float text_lines(ImDrawList* list, const char* text, float x, float y,
                        float size, float line_height, ImU32 color,
                        bool centred, bool draw)
{
  float widest = 0;
  while (*text) {
    const char* end = strchr(text, '\n');
    if (!end) {
      end = text + strlen(text);
    }
    const ImVec2 s = body_text_size(text, end, size);
    widest         = fmaxf(widest, s.x);
    if (draw) {
      ImDrawList_AddText_FontPtr(list, igGetFont(), size,
                                 (ImVec2){centred ? x - s.x / 2 : x, y}, color,
                                 text, end, 0.0f, NULL);
    }
    y += line_height;
    text = *end ? end + 1 : end;
  }
  return widest;
}

static void begin_overlay(const char* name, bool accepts_input)
{
  const ImGuiIO* io = igGetIO_Nil();
  igSetNextWindowPos((ImVec2){0, 0}, ImGuiCond_Always, (ImVec2){0, 0});
  igSetNextWindowSize(io->DisplaySize, ImGuiCond_Always);
  igPushStyleVar_Vec2(ImGuiStyleVar_WindowPadding, (ImVec2){0, 0});
  igPushStyleVar_Float(ImGuiStyleVar_WindowBorderSize, 0);
  int flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoBackground
              | ImGuiWindowFlags_NoSavedSettings
              | ImGuiWindowFlags_NoFocusOnAppearing
              | ImGuiWindowFlags_NoBringToFrontOnFocus;
  if (!accepts_input) {
    flags |= ImGuiWindowFlags_NoInputs;
  }
  igBegin(name, NULL, flags);
}

static void end_overlay(void)
{
  igEnd();
  igPopStyleVar(2);
}

/* A flat button with a spaced capital label, returns true when clicked */
static bool menu_button(const char* id, float x, float y, float w, float h,
                        float em, float background, ImU32 text_color,
                        ImU32 border)
{
  const float spacing = 0.14f;
  igSetCursorScreenPos((ImVec2){x, y});
  const bool clicked = igInvisibleButton(id, (ImVec2){w, h}, 0);
  const bool hovered = igIsItemHovered(0);
  ImDrawList* list   = igGetWindowDrawList();
  const ImVec2 p0 = {x, y}, p1 = {x + w, y + h};
  ImDrawList_AddRectFilled(list, p0, p1, rgba(0, 0, 0, background), 0, 0);
  if (hovered) {
    border = rgba(255, 255, 255, 0x88 / 255.0);
  }
  if (border) {
    ImDrawList_AddRect(list, p0, p1, border, 0, 1.0f, 0);
  }
  draw_heading(list, id,
               x + (w - heading_width(id, em, spacing)) / 2 + spacing * em / 2,
               y + (h - em * CAP_HEIGHT) / 2, em, spacing,
               fmaxf(1.0f, em * 0.065f), text_color);
  return clicked;
}

static void set_quality(quality_level_t quality)
{
  if (quality != state.quality) {
    state.quality         = quality;
    state.quality_changed = true;
  }
}

static void gui_title_menu(void)
{
  const ImGuiIO* io = igGetIO_Nil();
  const float W = io->DisplaySize.x, H = io->DisplaySize.y;
  const float vh = H / 100.0f, vw = W / 100.0f, cx = W / 2;
  const float em = title_size(W, H);
  /* title, "QUALITY", the three levels and "PLAY", centred as one column */
  const float total = 2 * em + 28.7f * vh;
  const float top   = (H - total) / 2;
  begin_overlay("menu", true);
  ImDrawList* list = igGetWindowDrawList();
  draw_title(list, cx, top, em, 1.0);

  const float q_em = 2.6f * vh, q_y = top + 2 * em + 8.55f * vh;
  draw_heading(list, "QUALITY", cx - heading_width("QUALITY", q_em, 0.14f) / 2,
               q_y - q_em * CAP_HEIGHT / 2, q_em, 0.14f,
               fmaxf(1.0f, q_em * 0.06f), rgba(0xe8, 0xed, 0xf2, 1));

  static const char* levels[QUALITY_COUNT] = {"DEFAULT", "HIGH", "ULTRA"};
  const float b_em = 2.2f * vh, pad = 1.3f * b_em, gap = 1.2f * vw;
  const float b_y = top + 2 * em + 11.5f * vh, b_h = 5.3f * vh;
  float widths[QUALITY_COUNT], row                 = 2 * gap;
  for (int i = 0; i < QUALITY_COUNT; ++i) {
    widths[i] = heading_width(levels[i], b_em, 0.14f) + 2 * pad;
    row += widths[i];
  }
  float x = cx - row / 2;
  for (int i = 0; i < QUALITY_COUNT; ++i) {
    const bool selected = state.quality == (quality_level_t)i;
    if (menu_button(
          levels[i], x, b_y, widths[i], b_h, b_em, selected ? 0.87f : 0.6f,
          selected ? rgba(0xff, 0x8a, 0x2a, 1) : rgba(0xdf, 0xe6, 0xee, 1),
          0)) {
      set_quality((quality_level_t)i);
    }
    x += widths[i] + gap;
  }

  const float p_em = 2.8f * vh,
              p_w  = heading_width("PLAY", p_em, 0.14f) + 6.0f * p_em;
  if (menu_button("PLAY", cx - p_w / 2, b_y + b_h + 5 * vh, p_w, 6.9f * vh,
                  p_em, 0.4f, rgba(0xdf, 0xe6, 0xee, 1),
                  rgba(255, 255, 255, 0.8))) {
    play();
  }
  end_overlay();
}

/* Dark radial gradient behind the closing titles */
static void draw_vignette(ImDrawList* list, float W, float H, double alpha)
{
  enum { NX = 48, NY = 28 };
  ImU32 corners[NY + 1][NX + 1];
  for (int j = 0; j <= NY; ++j) {
    for (int i = 0; i <= NX; ++i) {
      /* CSS "ellipse at center": the radii reach the farthest corner */
      const double dx = ((double)i / NX - 0.5) * 2 / sqrt(2.0);
      const double dy = ((double)j / NY - 0.5) * 2 / sqrt(2.0);
      const double t  = sqrt(dx * dx + dy * dy);
      const double a  = t < 0.4  ? lerpd(0.72, 0.5, t / 0.4) :
                        t < 0.72 ? lerpd(0.5, 0.0, (t - 0.4) / 0.32) :
                                   0.0;
      corners[j][i]   = rgba(0x02, 0x06, 0x0c, a * alpha);
    }
  }
  for (int j = 0; j < NY; ++j) {
    for (int i = 0; i < NX; ++i) {
      ImDrawList_AddRectFilledMultiColor(
        list, (ImVec2){W * i / NX, H * j / NY},
        (ImVec2){W * (i + 1) / NX, H * (j + 1) / NY}, corners[j][i],
        corners[j][i + 1], corners[j + 1][i + 1], corners[j + 1][i]);
    }
  }
}

static void gui_end_screen(double alpha)
{
  static const char* credits
    = "A tribute to the 2017 WebGL 2 demo that PlayCanvas and Mr F made for "
      "Mozilla Firefox.\nEverything here is generated in code; none of the "
      "original art, code or music is included.";
  const ImGuiIO* io = igGetIO_Nil();
  const float W = io->DisplaySize.x, H = io->DisplaySize.y;
  const float vh = H / 100.0f, em = title_size(W, H);
  const float size = fmaxf(13.0f, 2 * vh), line = 1.7f * size;
  const float total = 2 * em + 5 * vh + 2 * line;
  const float top   = (H - total) / 2;
  begin_overlay("ending", false);
  ImDrawList* list = igGetWindowDrawList();
  draw_vignette(list, W, H, alpha);
  draw_title(list, W / 2, top, em, alpha);
  const float y = top + 2 * em + 5 * vh;
  text_lines(list, credits, W / 2 + 1, y + 1, size, line,
             rgba(0, 0, 0, 0.8 * alpha), true, true);
  text_lines(list, credits, W / 2, y, size, line,
             rgba(0xe8, 0xed, 0xf2, 0.85 * alpha), true, true);
  end_overlay();
}

/* Translucent label centred horizontally at y */
static void gui_banner(ImDrawList* list, const char* text, float y,
                       bool from_bottom, double alpha)
{
  const ImGuiIO* io = igGetIO_Nil();
  const float size  = fmaxf(13.0f, 0.018f * io->DisplaySize.y);
  const float pad_x = 1.2f * size, pad_y = 0.6f * size, line = 1.3f * size;
  int lines = 1;
  for (const char* c = text; *c; ++c) {
    lines += *c == '\n';
  }
  const float w
    = text_lines(list, text, 0, 0, size, line, 0, false, false) + 2 * pad_x;
  const float h  = lines * line + 2 * pad_y;
  const float x  = (io->DisplaySize.x - w) / 2;
  const float y0 = from_bottom ? y - h : y;
  ImDrawList_AddRectFilled(list, (ImVec2){x, y0}, (ImVec2){x + w, y0 + h},
                           rgba(0, 0, 0, 0xaa / 255.0 * alpha), 0, 0);
  text_lines(list, text, x + pad_x, y0 + pad_y, size, line,
             rgba(0xe8, 0xed, 0xf2, alpha), false, true);
}

/* Moves value towards target at a fixed rate (CSS style transitions) */
static double fade_towards(double value, double target, double dt,
                           double seconds)
{
  const double step = dt / seconds;
  return target > value ? fmin(target, value + step) :
                          fmax(target, value - step);
}

/* Advances the overlay fades; true when anything is on screen. ImGui does not
 * run at all while nothing is shown, so walking costs no GUI work. */
static bool update_gui(double dt)
{
  const double now      = now_seconds();
  const bool hint_on    = now < state.game.hint_until;
  const bool toast_on   = now < state.game.toast_until;
  state.game.end_alpha  = fade_towards(state.game.end_alpha,
                                       state.game.is_end_shown ? 1 : 0, dt, 3);
  state.game.hint_alpha = fade_towards(state.game.hint_alpha, hint_on, dt, 0.5);
  state.game.toast_alpha
    = fade_towards(state.game.toast_alpha, toast_on, dt, 0.5);
  return state.game.mode == MODE_TITLE || state.game.end_alpha > 0
         || state.game.hint_alpha > 0 || state.game.toast_alpha > 0;
}

static void draw_gui(void)
{
  if (state.game.mode == MODE_TITLE) {
    gui_title_menu();
  }
  if (state.game.end_alpha > 0) {
    gui_end_screen(state.game.end_alpha);
  }
  if (state.game.hint_alpha > 0 || state.game.toast_alpha > 0) {
    const float H = igGetIO_Nil()->DisplaySize.y;
    begin_overlay("banners", false);
    ImDrawList* list = igGetWindowDrawList();
    if (state.game.hint_alpha > 0) {
      static const char* hint
        = "WASD walk · mouse look · Shift faster · Esc release mouse · 0-9 "
          "features · F fly · M menu\nFind the red phone booth.";
      gui_banner(list, hint, H - 0.04f * H, true, state.game.hint_alpha);
    }
    if (state.game.toast_alpha > 0) {
      gui_banner(list, state.game.toast, 0.04f * H, false,
                 state.game.toast_alpha);
    }
    end_overlay();
  }
}

static void gui_loading_screen(void)
{
  const ImGuiIO* io = igGetIO_Nil();
  const float W = io->DisplaySize.x, H = io->DisplaySize.y;
  const float vh = H / 100.0f, em = title_size(W, H);
  const float size  = fmaxf(13.0f, 2 * vh);
  const float total = 2 * em + 5 * vh + 2 + 1.5f * vh + size;
  const float top   = (H - total) / 2;
  begin_overlay("loading", false);
  ImDrawList* list = igGetWindowDrawList();
  draw_title(list, W / 2, top, em, 1.0);
  const float tw = fminf(360.0f, 0.6f * W), tx = (W - tw) / 2;
  const float ty = top + 2 * em + 5 * vh;
  ImDrawList_AddRectFilled(list, (ImVec2){tx, ty}, (ImVec2){tx + tw, ty + 2},
                           rgba(255, 255, 255, 0x22 / 255.0), 0, 0);
  ImDrawList_AddRectFilled(list, (ImVec2){tx, ty},
                           (ImVec2){tx + tw * state.loading.progress, ty + 2},
                           rgba(0xff, 0x8a, 0x2a, 1), 0, 0);
  const char* label = state.loading.has_failed ?
                        "Could not start (see the console)" :
                        state.loading.label;
  text_lines(list, label, W / 2, ty + 2 + 1.5f * vh, size, 1.3f * size,
             rgba(0xe8, 0xed, 0xf2, 0.7), true, true);
  end_overlay();
}

/* -------------------------------------------------------------------------- *
 * Input
 * -------------------------------------------------------------------------- */

/* Keys that act once per press */
static void on_key_press(keycode_t key)
{
  if (key >= KEY_0 && key <= KEY_9) {
    toggle_feature(key == KEY_0 ? 10 : (int)(key - KEY_0));
  }
  else if (key == KEY_F
           && (state.game.mode == MODE_WALK || state.game.mode == MODE_FLY)) {
    state.game.mode = state.game.mode == MODE_WALK ? MODE_FLY : MODE_WALK;
    show_toast(state.game.mode == MODE_FLY ? "Free flight (Q down, E up)" :
                                             "Walking");
  }
  else if (key == KEY_M) {
    to_title();
  }
  else if (key == KEY_ESCAPE) {
    lock_pointer(false);
  }
}

static void input_event_cb(struct wgpu_context_t* wgpu_context,
                           const input_event_t* input_event)
{
  /* releases are always forwarded, so no button stays down in ImGui */
  if (state.is_gui_visible || input_event->type == INPUT_EVENT_TYPE_MOUSE_UP) {
    imgui_overlay_handle_input(wgpu_context, input_event);
  }
  if (state.loading.stage != LOAD_DONE) {
    return;
  }

  /* One event arrives per frame, so presses are detected from the persistent
   * key state rather than the event type */
  static const keycode_t pressable[]
    = {KEY_0, KEY_1, KEY_2, KEY_3, KEY_4, KEY_5,     KEY_6,
       KEY_7, KEY_8, KEY_9, KEY_F, KEY_M, KEY_ESCAPE};
  for (uint32_t i = 0; i < ARRAY_SIZE(pressable); ++i) {
    const keycode_t key = pressable[i];
    if (input_event->keys_down[key] && !state.input.keys[key]) {
      on_key_press(key);
    }
  }
  memcpy(state.input.keys, input_event->keys_down, sizeof(state.input.keys));

  /* Cursor position and button state persist, so mouse look runs for every
   * event type: the character repeat of a held movement key must not drop the
   * mouse motion of that frame. */
  const bool captured_by_gui
    = state.is_gui_visible && imgui_overlay_want_capture_mouse();
  const bool is_playing
    = state.game.mode == MODE_WALK || state.game.mode == MODE_FLY;
  const bool is_down  = input_event->mouse_btn_pressed
                        && input_event->mouse_button == BUTTON_LEFT;
  const bool is_click = is_down && !state.input.was_down && !captured_by_gui;
  /* captured: every motion looks around, otherwise only dragging does */
  const bool is_looking
    = is_playing && (state.input.is_captured || (is_down && !captured_by_gui));
  if (is_looking && state.input.is_looking) {
    look_by(input_event->mouse_x - state.input.last_x,
            input_event->mouse_y - state.input.last_y);
  }
  state.input.is_looking = is_looking;
  state.input.was_down   = is_down;
  state.input.last_x     = input_event->mouse_x;
  state.input.last_y     = input_event->mouse_y;
  if (is_click && is_playing) {
    lock_pointer(true);
  }
}

/* -------------------------------------------------------------------------- *
 * Loading: one stage (or a slice of one) per frame behind a progress bar
 * -------------------------------------------------------------------------- */

static void set_progress(double value, const char* label)
{
  state.loading.progress = (float)value;
  state.loading.label    = label;
}

static void next_stage(load_stage_t stage)
{
  state.loading.stage = stage;
  state.loading.step  = 0;
}

static void build_world_pipelines(void)
{
  build_scene_pipelines();
  build_post_pipelines();
  build_depth_pipelines();
}

/* Compiles the next slice and moves the progress bar by what was built; true
 * once everything is there */
static bool compile_slice(void (*build)(void), const char* what, double from,
                          double to)
{
  state.compile.ready    = 0;
  state.compile.total    = 0;
  state.compile.deadline = wgpu_now_ns() + COMPILE_SLICE_NS;
  build();
  state.compile.deadline = UINT64_MAX;
  snprintf(state.loading.text, sizeof(state.loading.text), "%s %u/%u", what,
           state.compile.ready, state.compile.total);
  set_progress(from + (to - from) * state.compile.ready / state.compile.total,
               state.loading.text);
  return state.compile.ready == state.compile.total;
}

static void load_step(void)
{
  uint32_t* step = &state.loading.step;
  switch (state.loading.stage) {
    case LOAD_GENERATORS:
      if (compile_slice(build_generator_pipelines, "compiling generators", 0.01,
                        0.12)) {
        next_stage(LOAD_ASSETS);
      }
      break;
    case LOAD_ASSETS:
      sfetch_dowork();
      if (state.assets.is_ready[0] && state.assets.is_ready[1]) {
        free(state.assets.buffer);
        state.assets.buffer = NULL;
        init_materials();
        set_progress(0.12, "casting concrete");
        next_stage(LOAD_MATERIALS);
      }
      break;
    case LOAD_MATERIALS:
      generate_material_layer((*step)++);
      set_progress(0.12 + 0.08 * *step / MATERIAL_LAYERS, "casting concrete");
      if (*step == MATERIAL_LAYERS) {
        release_materials();
        next_stage(LOAD_TEXTURES);
      }
      break;
    case LOAD_TEXTURES:
      init_noise_textures();
      set_progress(0.22, "pouring the city");
      next_stage(LOAD_WORLD);
      break;
    case LOAD_WORLD:
      build_world(&state.builder);
      set_progress(0.25, "laying out lightmaps");
      next_stage(LOAD_UPLOAD);
      break;
    case LOAD_UPLOAD:
      pack_lightmap(&state.builder, LIGHTMAP_SIZE, LIGHTMAP_ALIGN);
      upload_world();
      set_progress(0.28, "compiling shaders");
      next_stage(LOAD_PIPELINES);
      break;
    case LOAD_PIPELINES:
      if (compile_slice(build_world_pipelines, "compiling shaders", 0.28,
                        0.75)) {
        /* only the scene modules are needed for later variants */
        release_modules(SM_SCENE_COUNT);
        next_stage(LOAD_BAKE_SETUP);
      }
      break;
    case LOAD_BAKE_SETUP:
      init_bake();
      set_progress(0.75, "baking sky light");
      next_stage(LOAD_BAKE_SKY);
      break;
    case LOAD_BAKE_SKY: {
      const uint32_t count = MIN(BAKE_SKY_PER_FRAME, BAKE_SKY_SAMPLES - *step);
      bake_sky(*step, count);
      *step += count;
      set_progress(0.75 + 0.21 * 0.65 * *step / BAKE_SKY_SAMPLES,
                   "baking sky light");
      if (*step == BAKE_SKY_SAMPLES) {
        next_stage(LOAD_BAKE_LAMPS);
      }
    } break;
    case LOAD_BAKE_LAMPS: {
      const uint32_t total = BAKE_LAMP_VIEWS;
      const uint32_t count = MIN(BAKE_LAMPS_PER_FRAME, total - *step);
      bake_lamps(*step, count);
      *step += count;
      set_progress(0.75 + 0.21 * (0.65 + 0.35 * *step / total),
                   "baking lamp light");
      if (*step == total) {
        next_stage(LOAD_BAKE_ENCODE);
      }
    } break;
    case LOAD_BAKE_ENCODE:
      bake_encode();
      release_bake();
      set_progress(0.96, "raising the sky");
      next_stage(LOAD_SKY);
      break;
    case LOAD_SKY:
      apply_quality();
      set_progress(1, "ready");
      state.game.last_ns = 0;
      next_stage(LOAD_DONE);
      break;
    case LOAD_DONE:
      break;
  }
}

/* -------------------------------------------------------------------------- *
 * Application callbacks
 * -------------------------------------------------------------------------- */

static int init(struct wgpu_context_t* wgpu_context)
{
  if (!wgpu_context) {
    return EXIT_FAILURE;
  }
  state.wgpu_context = wgpu_context;
  state.device       = wgpu_context->device;
  state.queue        = wgpu_context->queue;
  for (int i = 0; i < FEATURE_COUNT; ++i) {
    state.on[i] = true;
  }
  if (!wgpuDeviceHasFeature(state.device, WGPUFeatureName_TextureCompressionBC)
      || !wgpuDeviceHasFeature(state.device,
                               WGPUFeatureName_RG11B10UfloatRenderable)) {
    fprintf(stderr,
            "This GPU lacks BC texture compression or renderable "
            "rg11b10ufloat textures\n");
    state.loading.has_failed = true;
  }
  state.has_subgroups
    = wgpuDeviceHasFeature(state.device, WGPUFeatureName_Subgroups);
#ifdef __WAJIC__
  state.transient_usage = (WGPUTextureUsage)JSTransientUsage();
#else
  state.transient_usage = WGPUTextureUsage_TransientAttachment;
#endif

  camera_init(&state.camera);
  state.camera.type     = CameraType_FirstPerson;
  state.cam.fade        = 1;
  state.cam.fz          = -1;
  state.player.x        = SPAWN[0];
  state.player.y        = SPAWN[1];
  state.player.eye_y    = SPAWN[1];
  state.player.z        = SPAWN[2];
  state.player.yaw      = SPAWN_YAW;
  state.walker_model[0] = state.walker_model[5] = state.walker_model[10]
    = state.walker_model[15]                    = 1;

  imgui_overlay_init(wgpu_context);
#ifdef __WAJIC__
  JSPointerLockInit();
#endif
  set_progress(0.01, "compiling generators");
  if (!state.loading.has_failed) {
    init_samplers();
    init_layouts();
    init_assets();
  }
  return EXIT_SUCCESS;
}

static void draw_loading_frame(struct wgpu_context_t* wgpu_context, float delta)
{
  state.is_gui_visible = true;
  imgui_overlay_new_frame(wgpu_context, delta);
  gui_loading_screen();
  WGPUCommandEncoder encoder = create_encoder();
  WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(
    encoder,
    &(WGPURenderPassDescriptor){
      .colorAttachmentCount = 1,
      .colorAttachments     = &(WGPURenderPassColorAttachment){
        .view       = wgpu_context->swapchain_view,
        .depthSlice = WGPU_DEPTH_SLICE_UNDEFINED,
        .loadOp     = WGPULoadOp_Clear,
        .storeOp    = WGPUStoreOp_Store,
        .clearValue = {5 / 255.0, 8 / 255.0, 13 / 255.0, 1},
      },
    });
  end_render(pass);
  submit(encoder);
  imgui_overlay_render(wgpu_context);
}

static int frame(struct wgpu_context_t* wgpu_context)
{
  const uint64_t now    = wgpu_now_ns();
  const double interval = state.game.last_ns ?
                            (double)(now - state.game.last_ns) / SECONDS_TO_NS :
                            0.0167;
  state.game.last_ns    = now;

#ifdef __WAJIC__
  float movement[2] = {0};
  JSPointerDelta(movement);
  if (state.game.mode == MODE_WALK || state.game.mode == MODE_FLY) {
    look_by(movement[0], movement[1]);
  }
#endif

  if (state.loading.stage != LOAD_DONE) {
    if (!state.loading.has_failed) {
      load_step();
    }
    if (state.loading.stage != LOAD_DONE) {
      draw_loading_frame(wgpu_context, (float)interval);
      return EXIT_SUCCESS;
    }
  }

  if (state.quality_changed) {
    apply_quality();
  }
  if ((uint32_t)MAX(wgpu_context->width, 1) != state.screen.width
      || (uint32_t)MAX(wgpu_context->height, 1) != state.screen.height) {
    resize_screen();
  }
  const double dt = fmin(interval, 0.05);
  state.game.sim_time += dt;
  update_game(dt);
  render_scene(state.game.sim_time, dt);
  state.is_gui_visible = update_gui(interval);
  if (state.is_gui_visible) {
    imgui_overlay_new_frame(wgpu_context, (float)interval);
    draw_gui();
    imgui_overlay_render(wgpu_context);
  }
  return EXIT_SUCCESS;
}

static void release_pipelines(void)
{
  scene_pipes_t* scene[4] = {&state.pipelines.main[0], &state.pipelines.main[1],
                             &state.pipelines.main[2], &state.pipelines.refl};
  for (int i = 0; i < 4; ++i) {
    scene_pipes_t* p = scene[i];
    WGPURenderPipeline* pipes[]
      = {&p->statics, &p->glass, &p->leaf_near, &p->leaf_far, &p->falling,
         &p->sky,     &p->fill,  &p->walker,    &p->pre,      &p->occluder,
         &p->water,   &p->decal, &p->wire};
    for (uint32_t k = 0; k < ARRAY_SIZE(pipes); ++k) {
      WGPU_RELEASE_RESOURCE(RenderPipeline, *pipes[k])
    }
  }
  for (int i = 0; i < 2; ++i) {
    WGPU_RELEASE_RESOURCE(RenderPipeline, state.pipelines.air[i].fog)
    WGPU_RELEASE_RESOURCE(RenderPipeline, state.pipelines.air[i].beam)
    WGPU_RELEASE_RESOURCE(RenderPipeline, state.pipelines.air[i].glow)
  }
  for (int i = 0; i < 3; ++i) {
    WGPU_RELEASE_RESOURCE(RenderPipeline, state.pipelines.depth32[i])
    WGPU_RELEASE_RESOURCE(RenderPipeline, state.pipelines.depth16[i])
  }
  WGPURenderPipeline* post[]
    = {&state.pipelines.resolved, &state.pipelines.down_first,
       &state.pipelines.down, &state.pipelines.up, &state.pipelines.composite};
  for (uint32_t i = 0; i < ARRAY_SIZE(post); ++i) {
    WGPU_RELEASE_RESOURCE(RenderPipeline, *post[i])
  }
  WGPUComputePipeline* compute[]
    = {&state.pipelines.cull_clusters, &state.pipelines.cull_leaves,
       &state.pipelines.hiz,           &state.pipelines.hiz_down,
       &state.pipelines.mask,          &state.pipelines.sim,
       &state.pipelines.texgen,        &state.pipelines.normalgen,
       &state.pipelines.ripple,        &state.pipelines.noise,
       &state.pipelines.mip,           &state.pipelines.mip_srgb,
       &state.pipelines.mip16,         &state.pipelines.bc7,
       &state.pipelines.bc5,           &state.pipelines.bc6,
       &state.pipelines.light_rgb,     &state.pipelines.light_ao,
       &state.pipelines.skygen};
  for (uint32_t i = 0; i < ARRAY_SIZE(compute); ++i) {
    WGPU_RELEASE_RESOURCE(ComputePipeline, *compute[i])
  }
}

static void release_lists(lists_t* l)
{
  release_buffer(&l->visible);
  release_buffer(&l->leaf_visible);
  release_buffer(&l->args);
  release_bind_group(&l->geo);
  release_bind_group(&l->leaf);
}

static void shutdown(struct wgpu_context_t* wgpu_context)
{
  UNUSED_VAR(wgpu_context);
  imgui_overlay_shutdown();
  sfetch_shutdown();
  free(state.assets.buffer);
  release_builder();
  free(state.scene.charts);
  free(state.scene.points);
  free(state.fog);
  free(state.heights);

  release_bake();
  release_materials();
  release_bundles();
  release_screen();
  release_sky();
  WGPU_RELEASE_RESOURCE(TextureView, state.views.shadow)
  WGPU_RELEASE_RESOURCE(TextureView, state.views.occluders)
  release_lists(&state.main_lists);
  release_lists(&state.side_lists);
  WGPUBindGroup* groups[] = {
    &state.groups.frame,     &state.groups.refl_frame, &state.groups.depth_leaf,
    &state.groups.model,     &state.groups.view,       &state.groups.mask,
    &state.groups.cull_main, &state.groups.cull_side,  &state.groups.hiz,
    &state.groups.mask_fill, &state.groups.sim,        &state.groups.wire,
    &state.groups.fog};
  for (uint32_t i = 0; i < ARRAY_SIZE(groups); ++i) {
    release_bind_group(groups[i]);
  }
  for (uint32_t l = 0; l + 1 < HIZ_LEVELS; ++l) {
    release_bind_group(&state.groups.hiz_down[l]);
  }
  release_pipelines();
  release_modules(0);
  WGPUBindGroupLayout* layouts[] = {
    &state.layouts.frame,      &state.layouts.geo,      &state.layouts.leaf,
    &state.layouts.read,       &state.layouts.model,    &state.layouts.view,
    &state.layouts.depth_leaf, &state.layouts.tex,      &state.layouts.tex2,
    &state.layouts.post,       &state.layouts.depth_ms, &state.layouts.depth_1s,
    &state.layouts.cull,       &state.layouts.hiz,      &state.layouts.mask,
    &state.layouts.raw,        &state.layouts.hiz_down, &state.layouts.sim,
    &state.layouts.gen,        &state.layouts.from,     &state.layouts.mip16,
    &state.layouts.block,      &state.layouts.to,       &state.layouts.to3,
    &state.layouts.sky,        &state.layouts.light,    &state.layouts.pos,
    &state.layouts.bake,       &state.layouts.apply,
  };
  for (uint32_t i = 0; i < ARRAY_SIZE(layouts); ++i) {
    WGPU_RELEASE_RESOURCE(BindGroupLayout, *layouts[i])
  }
  WGPUTexture* textures[] = {
    &state.textures.albedo, &state.textures.normal,    &state.textures.ripple,
    &state.textures.noise,  &state.textures.leaf,      &state.textures.decal,
    &state.textures.light,  &state.textures.ao,        &state.textures.shadow,
    &state.textures.hiz,    &state.textures.occluders, &state.textures.mask,
    &state.textures.ground,
  };
  for (uint32_t i = 0; i < ARRAY_SIZE(textures); ++i) {
    release_texture(textures[i]);
  }
  WGPUSampler* samplers[] = {&state.samplers.repeat, &state.samplers.clamp,
                             &state.samplers.sky, &state.samplers.shadow};
  for (uint32_t i = 0; i < ARRAY_SIZE(samplers); ++i) {
    WGPU_RELEASE_RESOURCE(Sampler, *samplers[i])
  }
  WGPUBuffer* buffers[] = {
    &state.buffers.clusters,  &state.buffers.vertices,
    &state.buffers.triangles, &state.buffers.leaf_clusters,
    &state.buffers.leaves,    &state.buffers.args_copy,
    &state.buffers.falling,   &state.buffers.sim,
    &state.buffers.frame,     &state.buffers.frame_refl,
    &state.buffers.view,      &state.buffers.model,
    &state.buffers.wires,     &state.buffers.fog,
  };
  for (uint32_t i = 0; i < ARRAY_SIZE(buffers); ++i) {
    release_buffer(buffers[i]);
  }
}

int main(void)
{
  static const WGPUFeatureName required[2]
    = {WGPUFeatureName_TextureCompressionBC,
       WGPUFeatureName_RG11B10UfloatRenderable};
  static const WGPUFeatureName optional[1] = {WGPUFeatureName_Subgroups};
  wgpu_start(&(wgpu_desc_t){
    .title                  = "After the Flood",
    .width                  = 1280,
    .height                 = 720,
    .no_depth_buffer        = true,
    .init_cb                = init,
    .frame_cb               = frame,
    .shutdown_cb            = shutdown,
    .input_event_cb         = input_event_cb,
    .required_features      = required,
    .required_feature_count = 2,
    .optional_features      = optional,
    .optional_feature_count = 1,
  });

  return EXIT_SUCCESS;
}

/* -------------------------------------------------------------------------- *
 * WGSL Shaders
 * -------------------------------------------------------------------------- */

// clang-format off
static const char* subgroups_enable_wgsl = CODE(
  enable subgroups;
);

/* Group 0 is the same for every scene pass. Colours leave the scene passes as
 * sqrt(c / (1 + max(c))): 10 bits per channel are enough for HDR in that space,
 * and the MSAA resolve averages perceptually. */
static const char* common_wgsl_part1 = CODE(
  diagnostic(off, derivative_uniformity); diagnostic(off, subgroup_uniformity);
  struct Frame {
    viewProj: mat4x4f,
    shadowMat: mat4x4f,
    cam: vec4f,
    sunDir: vec4f,
    sunCol: vec4f,
    fog: vec4f,
    toggle: vec4f,
    viewport: vec4f,
    misc: vec4f,
    rayX: vec4f,
    rayY: vec4f,
    rayZ: vec4f,
    lampPos: array<vec4f, 16>,
    lampCol: array<vec4f, 16>,
    lampDir: array<vec4f, 16>,
  };
  @group(0) @binding(0) var<uniform> F: Frame;
  @group(0) @binding(1) var sRepeat: sampler;
  @group(0) @binding(2) var sClamp: sampler;
  @group(0) @binding(3) var sSky: sampler;
  @group(0) @binding(4) var sShadow: sampler_comparison;
  @group(0) @binding(5) var tSkyA: texture_2d<f32>;
  @group(0) @binding(6) var tSkyB: texture_2d<f32>;
  @group(0) @binding(7) var tRipple: texture_2d<f32>;
  @group(0) @binding(8) var tAlbedo: texture_2d_array<f32>;
  @group(0) @binding(9) var tNormal: texture_2d_array<f32>;
  @group(0) @binding(10) var tLight: texture_2d<f32>;
  @group(0) @binding(11) var tAo: texture_2d<f32>;
  @group(0) @binding(12) var tShadow: texture_depth_2d;
  @group(0) @binding(13) var tLeaf: texture_2d<f32>;
  @group(0) @binding(14) var tDecal: texture_2d<f32>;

  override REFL: bool = false;
  override A2C: bool = true;
);

static const char* common_wgsl_part2 = CODE(
  fn enc(col: vec3f) -> vec3f { let c = clamp(col, vec3f(0.0), vec3f(60.0)); return sqrt(c/(1.0 + max(c.r, max(c.g, c.b)))); }
  fn dec(e: vec3f) -> vec3f { let c = e*e; return c/max(1.0 - max(c.r, max(c.g, c.b)), 0.004); }
  fn ddy(v: vec3f) -> vec3f { return -dpdy(v); }
  fn ddy2(v: vec2f) -> vec2f { return -dpdy(v); }
  fn ripple(uv: vec2f) -> vec4f { return textureSample(tRipple, sRepeat, uv); }
  fn viewRay(frag: vec2f) -> vec3f { let n = frag*F.viewport.zw*vec2f(2.0, -2.0) + vec2f(-1.0, 1.0); return F.rayZ.xyz + n.x*F.rayX.xyz + n.y*F.rayY.xyz; }

  fn skyUV(d: vec3f) -> vec2f { return vec2f(atan2(d.z, d.x)/6.2831853 + 0.5, sqrt(asin(clamp(d.y, 0.0, 1.0))/1.5707963)); }
  fn skyTex(d: vec3f, lod: f32) -> vec3f {
    let uv = skyUV(d);
    return mix(textureSampleLevel(tSkyA, sSky, uv, lod).rgb, textureSampleLevel(tSkyB, sSky, uv, lod).rgb, F.misc.x);
  }
  const PALE_DIR = vec3f(0.26, 0.18, 0.948);
  fn skyIrr(n: vec3f) -> vec3f {
    return vec3f(0.155, 0.17, 0.195) + vec3f(0.05, 0.038, 0.026)*(1.0 - abs(n.y)) + vec3f(0.15, 0.275, 0.44)*(n.y*0.5 + 0.5) + vec3f(0.40, 0.42, 0.44)*max(dot(n, PALE_DIR)*0.88 + 0.12, 0.0);
  }
  fn fogColor(dir: vec3f) -> vec3f { return mix(vec3f(0.060, 0.103, 0.163), skyTex(normalize(vec3f(dir.x, 0.05, dir.z)), 6.0), 0.07); }
  fn fogTrans(wpos: vec3f) -> f32 {
    if (F.fog.z < 0.5) { return 1.0; }
    let v = wpos - F.cam.xyz; let d = length(v);
    let dy = v.y/max(d, 1e-3); let b = F.fog.y;
    var k = d;
    if (abs(dy) > 1e-3) { k = (1.0 - exp(-b*dy*d))/(b*dy); }
    k *= 1.0 + 3.2*smoothstep(26.0, 100.0, wpos.y);
    if (wpos.x < -235.0 && wpos.y > 0.05) { k *= mix(3.4, 1.5, F.misc.w); }
    return exp(-F.fog.x*exp(-b*max(F.cam.y, 0.0))*k);
  }
  fn applyFog(col: vec3f, wpos: vec3f) -> vec3f { return mix(fogColor(normalize(wpos - F.cam.xyz)), col, fogTrans(wpos)); }

  fn sunShadow(p: vec3f, n: vec3f) -> f32 {
    if (F.sunDir.w < 0.5) { return 1.0; }
    let sp = F.shadowMat*vec4f(p + n*0.06, 1.0);
    let c = vec3f(sp.xy*vec2f(0.5, -0.5) + 0.5, sp.z - 0.0006);
    if (any(c.xy <= vec2f(0.0)) || any(c.xy >= vec2f(1.0)) || c.z >= 1.0) { return 1.0; }
    let t = 1.3/vec2f(textureDimensions(tShadow));
    return 0.25*(textureSampleCompareLevel(tShadow, sShadow, c.xy + vec2f(-t.x, -0.4*t.y), c.z) + textureSampleCompareLevel(tShadow, sShadow, c.xy + vec2f(0.4*t.x, -t.y), c.z)
      + textureSampleCompareLevel(tShadow, sShadow, c.xy + vec2f(t.x, 0.4*t.y), c.z) + textureSampleCompareLevel(tShadow, sShadow, c.xy + vec2f(-0.4*t.x, t.y), c.z));
  }
);

/* With subgroups all pixels of a wave walk the same list, so the lamp data is
 * fetched once per wave instead of per pixel */
static const char* all_lamps_wgsl = CODE(
  fn allLamps(m: u32) -> u32 { return m; }
);

static const char* all_lamps_subgroups_wgsl = CODE(
  fn allLamps(m: u32) -> u32 { return subgroupOr(m); }
);

/* lamps: bit mask of the lamps that can reach the cluster, so most pixels test
 * two or three instead of 16 */
static const char* common_wgsl_part3 = CODE(
  fn lampDiffuse(p: vec3f, n: vec3f, lamps: u32) -> vec3f {
    var s = vec3f(0.0); var m = lamps;
    while (m != 0u) {
      let i = firstTrailingBit(m); m &= m - 1u;
      let R = F.lampPos[i].w; var L = F.lampPos[i].xyz - p; let d2 = dot(L, L);
      if (d2 > R*R) { continue; }
      L *= inverseSqrt(d2);
      let cone = smoothstep(F.lampCol[i].w, F.lampCol[i].w + 0.25, dot(-L, F.lampDir[i].xyz));
      let w = clamp(1.0 - d2*d2/(R*R*R*R), 0.0, 1.0);
      s += F.lampCol[i].rgb*cone*w*w*max(dot(n, L), 0.0)/(1.0 + d2);
    }
    return s;
  }
  fn lampSpecular(p: vec3f, n: vec3f, v: vec3f, rough: f32, f0: vec3f, lamps: u32) -> vec3f {
    var s = vec3f(0.0); let a = max(rough*rough, 0.002); let a2 = a*a; var m = allLamps(lamps);
    while (m != 0u) {
      let i = firstTrailingBit(m); m &= m - 1u;
      let R = F.lampPos[i].w*2.5; var L = F.lampPos[i].xyz - p; let d2 = dot(L, L);
      if (d2 > R*R) { continue; }
      L *= inverseSqrt(d2);
      let h = normalize(L + v); let nh = max(dot(n, h), 0.0); let nl = max(dot(n, L), 0.0);
      let den = nh*nh*(a2 - 1.0) + 1.0;
      let D = a2/(3.14159*den*den);
      let Fr = f0 + (1.0 - f0)*pow(1.0 - max(dot(v, h), 0.0), 5.0);
      let cone = smoothstep(F.lampCol[i].w - 0.3, F.lampCol[i].w + 0.25, dot(-L, F.lampDir[i].xyz));
      s += F.lampCol[i].rgb*D*Fr*nl*cone/(1.0 + d2)*0.25*(1.0 - d2/(R*R));
    }
    return s;
  }
  fn hash2(p: vec2f) -> f32 { return fract(sin(dot(p, vec2f(127.1, 311.7)))*43758.5453); }
);

/* Shared-exponent light (7 + 6 + 6 bits, 5 bit exponent) with 8 bit occlusion:
 * the light of a vertex or a leaf in one word */
static const char* packlight_wgsl = CODE(
  fn packLight(c: vec4f) -> u32 {
    let m = clamp(max(c.r, max(c.g, c.b)), 1e-6, 60.0);
    let e = clamp(floor(log2(m)) + 1.0, -20.0, 10.0); let s = exp2(-e);
    let q = vec3u(clamp(round(c.rgb*s*vec3f(127.0, 63.0, 63.0)), vec3f(0.0), vec3f(127.0, 63.0, 63.0)));
    return q.r | (q.g << 7u) | (q.b << 13u) | (u32(e + 20.0) << 19u) | (u32(clamp(c.a, 0.0, 1.0)*255.0 + 0.5) << 24u);
  }
  fn unpackLight(w: u32) -> vec4f {
    let s = exp2(f32((w >> 19u) & 31u) - 20.0);
    return vec4f(vec3f(f32(w & 127u)/127.0, f32((w >> 7u) & 63u)/63.0, f32((w >> 13u) & 63u)/63.0)*s, f32(w >> 24u)/255.0);
  }
);

/* Clusters of up to 64 triangles. A vertex is five words: position relative to
 * the cluster box (3 x 16 bit), material, normal (2 x 12 bit octahedral),
 * texture coordinates (2 x 20 bit, relative) and lightmap coordinates or packed
 * light. */
static const char* cluster_wgsl = CODE(
  struct Cluster {
    center: vec3f, radius: f32,
    base: vec3f, uvStep: f32,
    size: vec3f, lamps: u32,
    cone: vec3f, cutoff: f32,
    uvBase: vec2f, firstVertex: u32, triangles: u32,
  };
);

static const char* cluster_fetch_wgsl = CODE(
  struct Vertex { pos: vec3f, nrm: vec3f, uv: vec2f, mat: u32, flags: u32, tint: f32, light: u32 };
  fn octDecode(e: vec2f) -> vec3f { var n = vec3f(e, 1.0 - abs(e.x) - abs(e.y)); let t = max(-n.z, 0.0); n.x -= select(-t, t, n.x >= 0.0); n.y -= select(-t, t, n.y >= 0.0); return normalize(n); }
  fn vertexIndex(c: Cluster, corner: u32) -> u32 { return (triangles[(c.triangles >> 7u) + corner/3u] >> (8u*(corner % 3u))) & 255u; }
  fn fetchPos(c: Cluster, i: u32) -> vec3f { let a = vertices[i]; let b = vertices[i + 1u]; return c.base + vec3f(f32(a & 0xffffu), f32(a >> 16u), f32(b & 0xffffu))*c.size; }
  fn fetchVertex(c: Cluster, i: u32) -> Vertex {
    let b = vertices[i + 1u]; let n = vertices[i + 2u]; let t = vertices[i + 3u];
    var v: Vertex; v.pos = fetchPos(c, i);
    v.mat = (b >> 16u) & 31u; v.flags = (b >> 21u) & 7u; v.tint = f32(b >> 24u)/255.0;
    v.nrm = octDecode(vec2f(f32(n & 4095u), f32((n >> 12u) & 4095u))/2047.0 - 1.0);
    v.uv = c.uvBase + vec2f(f32((n >> 24u) | ((t & 4095u) << 8u)), f32(t >> 12u))*c.uvStep;
    v.light = vertices[i + 4u];
    return v;
  }
);

static const char* geometry_wgsl = CODE(
  @group(1) @binding(0) var<storage, read> clusters: array<Cluster>;
  @group(1) @binding(1) var<storage, read> vertices: array<u32>;
  @group(1) @binding(2) var<storage, read> triangles: array<u32>;
  @group(1) @binding(3) var<storage, read> visible: array<u32>;
);

/* -------- static world. The depth pass and the colour pass must agree exactly
 * (@invariant). Normals and light are centroid: on thin twigs and rails, light
 * extrapolated past the triangle's edge would flash. */
static const char* static_vs_wgsl = CODE(
  struct V {
    @builtin(position) @invariant clip: vec4f,
    @location(0) pos: vec3f,
    @location(1) @interpolate(perspective, centroid) nrm: vec3f,
    @location(2) uv: vec2f,
    @location(3) @interpolate(perspective, centroid) light: vec4f,
    @location(4) @interpolate(flat, either) mat: vec4u,
  };
  struct Model { m: mat4x4f };
  @group(2) @binding(0) var<uniform> model: Model;
  fn shade(id: u32, corner: u32) -> V {
    let c = clusters[id]; var o: V;
    if (corner >= (c.triangles & 127u)*3u) { return o; }
    let v = fetchVertex(c, c.firstVertex + 5u*vertexIndex(c, corner));
    o.pos = v.pos; o.nrm = v.nrm;
    o.uv = v.uv; o.mat = vec4u(v.mat, v.flags, c.lamps, u32(v.tint*255.0 + 0.5));
    if ((v.flags & 1u) != 0u) { o.light = unpackLight(v.light); }
    else { o.light = vec4f(f32(v.light & 0xffffu)/65535.0, f32(v.light >> 16u)/65535.0, 0.0, 0.0); }
    o.clip = F.viewProj*vec4f(o.pos, 1.0);
    return o;
  }
  @vertex fn vsCulled(@builtin(vertex_index) corner: u32, @builtin(instance_index) slot: u32) -> V { return shade(visible[slot], corner); }
  @vertex fn vsDirect(@builtin(vertex_index) corner: u32, @builtin(instance_index) id: u32) -> V { return shade(id, corner); }
  @vertex fn vsWalker(@builtin(vertex_index) corner: u32, @builtin(instance_index) id: u32) -> V {
    var o = shade(id, corner); o.pos = (model.m*vec4f(o.pos, 1.0)).xyz; o.nrm = (model.m*vec4f(o.nrm, 0.0)).xyz; o.clip = F.viewProj*vec4f(o.pos, 1.0); return o;
  }
);

static const char* static_fs_wgsl_part1 = CODE(
  fn normalXY(uv: vec2f, layer: i32) -> vec2f { return textureSample(tNormal, sRepeat, uv, layer).xy*2.0 - 1.0; }
  @fragment fn fs(i: V) -> @location(0) vec4f {
    if (REFL && i.pos.y < -0.02) { discard; }
    let mat = i.mat.x; let flags = i.mat.y; let tint = f32(i.mat.w)/255.0;
    let A = MAT_A[mat]; let B = MAT_B[mat]; let layer = i32(A.x);
    let cityW = fwidth(i.uv*vec2f(1.25, 0.95));
    let N = normalize(i.nrm); let V = normalize(F.cam.xyz - i.pos);
    let dp1 = dpdx(i.pos); let dp2 = ddy(i.pos);
    var alb: vec3f; var rough = A.z; var n = N; let scale = 1.0/A.y;
    if ((flags & 4u) != 0u) {
      var w = pow(abs(N), vec3f(4.0)); w /= w.x + w.y + w.z;
      let p = i.pos*scale;
      let a = textureSample(tAlbedo, sRepeat, p.zy, layer)*w.x + textureSample(tAlbedo, sRepeat, p.xz, layer)*w.y + textureSample(tAlbedo, sRepeat, p.xy, layer)*w.z;
      alb = a.rgb;
      let nx = normalXY(p.zy, layer)*0.5; let ny = normalXY(p.xz, layer)*0.5; let nz = normalXY(p.xy, layer)*0.5;
      let d = vec3f(0.0, nx.y, nx.x)*w.x + vec3f(ny.x, 0.0, ny.y)*w.y + vec3f(nz.x, nz.y, 0.0)*w.z;
      n = normalize(N + d*2.2);
      rough *= mix(0.7, 1.25, clamp(0.9 - a.a*0.8, 0.0, 1.0));
    } else {
      let uv = i.uv*scale;
      let a = textureSample(tAlbedo, sRepeat, uv, layer); alb = a.rgb;
      let du1 = dpdx(uv); let du2 = ddy2(uv); let p2 = cross(dp2, N); let p1 = cross(N, dp1);
      let T = p2*du1.x + p1*du2.x; let Bt = p2*du1.y + p1*du2.y;
      let im = inverseSqrt(max(max(dot(T, T), dot(Bt, Bt)), 1e-20));
      let tn = normalXY(uv, layer);
      n = normalize(T*im*tn.x + Bt*im*tn.y + N);
      rough *= mix(0.7, 1.3, clamp(0.9 - a.a*0.8, 0.0, 1.0));
    }
    alb *= B.rgb*(0.7 + 0.6*tint);
    let metal = A.w; let side = 1.0 - abs(N.y); let xz = i.pos.xz; let y = i.pos.y;

    let big = ripple(xz*0.037 + y*0.051).b;
    if (mat <= 2u || mat == 12u) {
      let streak = ripple(vec2f((xz.x + xz.y)*0.19, y*0.017)).b;
      alb *= mix(0.86, 1.1, big)*mix(1.0, smoothstep(0.2, 0.6, streak)*0.24 + 0.83, side);
    }
    if (mat <= 1u) { alb *= 1.0 - 0.3*side*(1.0 - smoothstep(0.25, 0.9 + 0.5*big, y)); }
    var wet = (1.0 - smoothstep(0.02, 0.22 + big*0.35, y))*select(1.0, 0.0, mat == 2u);
    if (mat == 2u && N.y > 0.9) { wet = 0.22*smoothstep(0.5, 0.7, ripple(xz*0.083).b); }
    if (mat == 3u) {
      n = normalize(n + normalize(cross(dp1, dp2))*0.9);
      let strata = ripple(vec2f(y*0.55 + dot(xz, vec2f(0.21, 0.13)), dot(xz, vec2f(0.05, -0.07)))).b;
      alb *= (0.4 + 0.95*strata)*mix(vec3f(1.0), vec3f(1.12, 1.0, 0.82), smoothstep(0.45, 0.65, big));
      rough = clamp(rough*0.62, 0.2, 1.0);
    }
);

static const char* static_fs_wgsl_part2 = CODE(
    if (mat == 13u) {
      let turf = smoothstep(0.42, 0.62, ripple(xz*0.023).b*0.65 + ripple(xz*0.11).b*0.35)*smoothstep(0.55, 0.85, N.y);
      alb = mix(alb*0.75, mix(vec3f(0.022, 0.034, 0.012), vec3f(0.07, 0.058, 0.028), ripple(xz*0.31).b), turf);
      rough = mix(rough, 0.95, turf);
      wet = max(wet, 1.0 - smoothstep(0.4, 2.2, y));
    }
    alb *= mix(1.0, 0.48, wet);
    rough = mix(rough, 0.09, wet*wet);
    let ddn = dpdx(n); let ddm = dpdy(n);
    rough = clamp(sqrt(rough*rough + min(0.5*(dot(ddn, ddn) + dot(ddm, ddm)), 0.18)), 0.04, 1.0);

    var lm = vec4f(0.0, 0.0, 0.0, 0.9);
    if ((flags & 1u) != 0u) { lm = i.light; }
    else if ((flags & 2u) == 0u) { lm = vec4f(textureSample(tLight, sSky, i.light.xy).rgb, textureSample(tAo, sSky, i.light.xy).r); }
    lm = max(lm, vec4f(0.0));
    if (F.sunCol.w < 0.5) { lm = vec4f(lampDiffuse(i.pos, n, i.mat.z), 1.0); }
    let ao = lm.a; let nv = max(dot(n, V), 1e-3); let f0 = mix(vec3f(0.04), alb, metal);
    let nl = max(dot(n, F.sunDir.xyz), 0.0);
    var sun = 0.0;
    if (nl > 0.0) { sun = nl*sunShadow(i.pos, N); }
    var col = alb*(1.0 - metal)*(skyIrr(n)*mix(ao, 1.0, 0.3) + lm.rgb + F.sunCol.rgb*sun);

    let R = reflect(-V, n);
    var env: vec3f;
    if (R.y > 0.0) { env = skyTex(R, rough*7.0); }
    else { env = mix(skyTex(vec3f(R.x, 0.05, R.z), 6.0)*0.35, vec3f(0.008, 0.012, 0.018), clamp(-R.y*2.0, 0.0, 1.0)); }
    let Fr = f0 + (max(vec3f(1.0 - rough), f0) - f0)*pow(1.0 - nv, 5.0);
    col += env*Fr*mix(ao*ao, ao, 0.5)*(1.0 - rough*0.6)*select(1.0, 1.7, mat == 3u);
    col += lampSpecular(i.pos, n, V, rough, f0, i.mat.z)*clamp(dot(lm.rgb, vec3f(3.0)) + 0.12, 0.0, 1.0);
    col += B.rgb*B.w;

    var clear = fogTrans(i.pos);
    if (mat == 11u) {
      let g = i.uv*vec2f(1.25, 0.95); let id = floor(g); let f = fract(g);
      let w = max(cityW*1.5, vec2f(1e-4)); let block = floor(xz*0.2);
      let h = fract(sin(dot(id + block, vec2f(41.3, 289.1)))*45758.5453);
      let floorLit = step(0.84, fract(sin(dot(vec2f(id.y, block.x + block.y), vec2f(12.9, 78.2)))*43758.5453));
      let wall = step(abs(N.y), 0.6);
      let tiny = smoothstep(0.35, 0.8, max(w.x, w.y));
      let band = clamp((min(f.y + 0.5*w.y, 1.0) - max(f.y - 0.5*w.y, 0.22))/w.y, 0.0, 1.0);
      col *= mix(1.0, 0.55 + 0.45*mix(band, 0.78, tiny), wall);
      let cover = clamp((min(f + 0.5*w, vec2f(0.82, 0.72)) - max(f - 0.5*w, vec2f(0.12, 0.36)))/w, vec2f(0.0), vec2f(1.0));
      let glow = mix(vec3f(1.0, 0.42, 0.2), vec3f(0.7, 0.9, 1.0), step(select(0.985, 0.4, y > 55.0), fract(h*7.3)))*(0.2 + 0.9*fract(h*17.0));
      let mean = vec3f(0.95, 0.47, 0.3)*0.65*mix(0.1, 0.5, floorLit)*0.252;
      col += wall*mix(step(0.9 - 0.4*floorLit, h)*cover.x*cover.y*glow, mean, tiny);
      clear = pow(clear, select(1.5, 0.24, y > 55.0));
    }
    return vec4f(enc(mix(fogColor(-V), col, clear)), 1.0);
  }
);

/* -------- glass block: dark reflective panes in front of open floors.
 * Everything inside lives in the building's own axes (along the wall, up,
 * inwards), so floors and light strips tilt with a tilted block. */
static const char* glass_wgsl_part1 = CODE(
  fn band(x: f32, width: f32, a: f32, b: f32) -> f32 {
    let w = max(width, 1e-4); let lo = x - 0.5*w; let hi = x + 0.5*w;
    return (floor(hi)*(b - a) + clamp(fract(hi) - a, 0.0, b - a) - floor(lo)*(b - a) - clamp(fract(lo) - a, 0.0, b - a))/w;
  }
  const CELL = vec2f(1.66, 1.87);
  @fragment fn fs(i: V) -> @location(0) vec4f {
    if (REFL && i.pos.y < -0.02) { discard; }
    let power = f32(i.mat.w)/255.0;
    let N = normalize(i.nrm); var V = F.cam.xyz - i.pos; let dist = length(V); V /= dist;
    let e1 = dpdx(i.pos); let e2 = ddy(i.pos); let d1 = dpdx(i.uv); let d2 = ddy2(i.uv);
    let q2 = cross(e2, N); let q1 = cross(N, e1);
    var T = normalize(q2*d1.x + q1*d2.x); var Bt = normalize(q2*d1.y + q1*d2.y);
    if (dot(T, e1)*d1.x + dot(T, e2)*d2.x < 0.0) { T = -T; }
    if (dot(Bt, e1)*d1.y + dot(Bt, e2)*d2.y < 0.0) { Bt = -Bt; }
    let g = i.uv/CELL; let fw = fwidth(g); let id = floor(g); let louvreW = fwidth(i.uv.y)/0.2;
    let px = 1.55*F.viewport.w;

    let rd = vec3f(dot(-V, T), dot(-V, Bt), max(dot(V, N), 0.04));
    let fy = fract(g.y)*CELL.y; let tz = 9.5/rd.z;
    let ty = select(-fy/min(rd.y, -1e-4), (CELL.y - 0.32 - fy)/max(rd.y, 1e-9), rd.y > 0.0);
    let slab = rd.y > 0.0 && fy > CELL.y - 0.32;
    let t = select(min(ty, tz), 0.0, slab);
    let hit = vec3f(i.uv, 0.0) + rd*t; let run = dist + t;
    let ceiling = select(0.0, 1.0, !slab && ty < tz && rd.y > 0.0);
    let ground = step(0.9, power)*step(id.y, 2.5);
    let bay = floor(hit.x/CELL.x/2.0); let lit = step(hash2(vec2f(bay, id.y) + 3.7), power*0.42)*(1.0 - ground);
    let w1 = run*px/max(rd.y, 0.08);
    let strip = band(hit.x/CELL.x, w1/CELL.x, 0.14, 0.86)*band(hit.z/1.5, w1/1.5, 0.42, 0.53);
    let warm = mix(vec3f(1.0, 0.33, 0.09), vec3f(1.0, 0.52, 0.2), hash2(vec2f(bay, id.y) + 9.1));
    let depth = exp(-hit.z*0.28);
    var inside = vec3f(0.013, 0.023, 0.037)*(0.5 + 0.5*depth);
    let tube = step(0.45, hash2(vec2f(floor(hit.x/CELL.x), id.y*7.0 + floor(hit.z/1.5))));
    inside += warm*lit*(ceiling*(strip*tube*0.95 + 0.02) + (1.0 - ceiling)*0.045*(0.3 + 0.7*depth));
    inside += ground*vec3f(1.0, 0.44, 0.05)*(1.0 - ceiling)*step(0.42, hash2(vec2f(floor(hit.x/3.3), 5.0)))*(0.25 + 0.5*(1.0 - smoothstep(2.6, 5.6, i.uv.y)));
);

static const char* glass_wgsl_part2 = CODE(
    let level = select(0.0, select(1.0, 0.45, ceiling > 0.5), ty < tz); let back = run*px;
    let grid = max(band(hit.x/CELL.x, back/CELL.x, 0.0, 0.07), band(hit.y/CELL.y, back/CELL.y, 0.8, 1.0));
    inside += vec3f(0.016, 0.026, 0.038)*level*(0.35 + 0.65*depth);
    let far = skyTex(normalize(vec3f(-V.x, abs(V.y)*0.5 + 0.12, -V.z)), 6.0);
    if (ty >= tz && !slab) { inside += far*vec3f(0.15, 0.20, 0.24)*(1.0 - 0.75*grid); }
    inside *= 1.0 - 0.5*band(hit.x/(CELL.x*4.0), (run*px + 0.02)/(CELL.x*4.0), 0.0, 0.06)*step(1.2, hit.z);
    if (slab) { inside = vec3f(0.012, 0.018, 0.026); }
    let louvre = (1.0 - smoothstep(1.98, 2.02, g.y))*(1.0 - ground)*(0.35 + 0.65*band(i.uv.y/0.2, louvreW, 0.0, 0.5));
    inside *= 1.0 - 0.8*louvre;

    let n = normalize(N + (T*(hash2(id + 3.1) - 0.5) + Bt*(hash2(id + 7.7) - 0.5))*0.012);
    let R = reflect(-V, n);
    var env: vec3f;
    if (R.y > 0.0) { env = min(skyTex(R, 1.5), vec3f(0.3, 0.36, 0.45)); }
    else { env = mix(skyTex(vec3f(R.x, 0.05, R.z), 5.0)*0.5, vec3f(0.010, 0.016, 0.024), clamp(-R.y*3.0, 0.0, 1.0)); }
    let Fr = 0.07 + 0.93*pow(1.0 - max(dot(n, V), 0.0), 5.0);
    let ao = textureSample(tAo, sSky, i.light.xy).r; let lm = textureSample(tLight, sSky, i.light.xy).rgb;
    var col = (inside + far*0.02*(1.0 - louvre*0.6)*vec3f(0.8, 0.98, 1.1))*(1.0 - Fr) + env*Fr*(0.35 + 0.65*ao) + skyIrr(N)*0.03 + lampSpecular(i.pos, n, V, 0.2, vec3f(0.06), i.mat.z);
    let joint = max(band(g.x, fw.x, 0.0, 0.03), max(band(g.y, fw.y, 0.0, 0.025), 0.3*band(g.y, fw.y, 0.85, 1.0)));
    col = mix(col, vec3f(0.05, 0.058, 0.068)*(skyIrr(N)*(0.4 + 0.6*ao) + lm*0.5), joint*0.55);
    return vec4f(enc(applyFog(col, i.pos)), 1.0);
  }
);

/* -------- painted decals (road paint, numbers, signs) */
static const char* decal_wgsl = CODE(
  @fragment fn fs(i: V) -> @location(0) vec4f {
    let mat = i.mat.x; let xz = i.pos.xz; var a: f32;
    if (mat == 4u) {
      let chip = ripple(xz*2.9).b*0.5 + ripple(i.pos.zx*7.1).b*0.5; let area = ripple(xz*0.21).b;
      a = 0.84*smoothstep(0.2, 0.46, chip + 0.42*(area - 0.4))*(0.82 + 0.3*ripple(xz*0.67).b);
    } else {
      let wear = smoothstep(0.25, 0.6, ripple(xz*0.061 + i.pos.y*0.047).b*0.6 + ripple(xz*0.31 + i.pos.y*0.27).b*0.4);
      a = textureSample(tDecal, sSky, i.uv).r*select(0.25 + 0.6*wear, 1.0, mat == 8u);
    }
    if (a < 0.02) { discard; }
    let N = normalize(i.nrm); let lm = textureSample(tLight, sSky, i.light.xy).rgb; let ao = textureSample(tAo, sSky, i.light.xy).r;
    var alb = vec3f(0.52, 0.53, 0.53);
    if (mat == 8u) { alb = vec3f(0.75); } else if (mat == 4u) { alb = vec3f(0.62, 0.6, 0.56); }
    var col = alb*(skyIrr(N)*ao + lm + F.sunCol.rgb*max(dot(N, F.sunDir.xyz), 0.0)*sunShadow(i.pos, N));
    if (mat == 8u) { col += alb*0.9; }
    return vec4f(enc(applyFog(col, i.pos)), a);
  }
);

/* -------- leaves come in clusters of up to 64. One leaf is four words:
 * position relative to the cluster box and size, colour seed, rotation (4 x 8
 * bit quaternion) and packed light. */
static const char* leaf_cluster_wgsl = CODE(
  struct LeafCluster { center: vec3f, radius: f32, base: vec3f, maxSize: f32, size: vec3f, info: u32 };
);

/* blade: a strip with a middle column so it can curl (12 corners), or a plain
 * quad for distant clusters (6) */
static const char* leaf_lib_wgsl = CODE(
  struct Leaf { pos: vec3f, size: f32, q: vec4f, seed: f32, light: u32, kind: u32 };
  fn qrot(q: vec4f, v: vec3f) -> vec3f { return v + 2.0*cross(q.xyz, cross(q.xyz, v) + q.w*v); }
  fn fetchLeaf(c: LeafCluster, index: u32) -> Leaf {
    let w = leaves[index]; var l: Leaf;
    l.pos = c.base + vec3f(f32(w.x & 0xffffu), f32(w.x >> 16u), f32(w.y & 0xffffu))*c.size;
    l.size = f32((w.y >> 16u) & 255u)/255.0*c.maxSize; l.seed = (f32(w.y >> 24u) + 0.5)/256.0;
    l.q = normalize(unpack4x8snorm(w.z)); l.light = w.w; l.kind = c.info >> 8u;
    return l;
  }
  const NEAR_BLADE = array<vec2f, 12>(vec2f(-1, -1), vec2f(-1, 1), vec2f(0, -1), vec2f(0, -1), vec2f(-1, 1), vec2f(0, 1), vec2f(0, -1), vec2f(0, 1), vec2f(1, -1), vec2f(1, -1), vec2f(0, 1), vec2f(1, 1));
  const FAR_BLADE = array<vec2f, 6>(vec2f(-1, -1), vec2f(-1, 1), vec2f(1, -1), vec2f(1, -1), vec2f(-1, 1), vec2f(1, 1));
);

/* FAR_BASE: distant clusters are listed from here */
static const char* leaf_wgsl_part1 = CODE(
  @group(1) @binding(0) var<storage, read> leafClusters: array<LeafCluster>;
  @group(1) @binding(1) var<storage, read> leaves: array<vec4u>;
  @group(1) @binding(2) var<storage, read> leafVisible: array<u32>;
  @group(1) @binding(3) var<storage, read> falling: array<vec4f>;
  override FAR_BASE: u32 = 0u;
);

static const char* leaf_wgsl_part2 = CODE(
  struct V {
    @builtin(position) clip: vec4f, @location(0) pos: vec3f, @location(1) nrm: vec3f, @location(2) uv: vec2f, @location(3) light: vec4f,
    @location(4) @interpolate(flat, either) look: vec2f,
  };
  fn emit(base: vec3f, q: vec4f, size: f32, seed: f32, light: vec4f, kind: f32, corner: vec2f) -> V {
    let curl = (fract(seed*23.7) - 0.3)*0.9;
    let p = base + qrot(q, vec3f(corner.x, 0.0, corner.y)*size) + qrot(q, vec3f(0.0, 1.0, 0.0))*size*curl*(corner.x*corner.x*0.6 + corner.y*corner.y*0.25 - 0.3);
    var o: V; o.pos = p; o.nrm = qrot(q, normalize(vec3f(-corner.x*curl*1.2, 1.0, -corner.y*curl*0.5)));
    o.uv = corner*0.5 + 0.5; o.light = light; o.look = vec2f(seed, kind); o.clip = F.viewProj*vec4f(p, 1.0);
    return o;
  }
  fn still(slot: u32, index: u32, corner: vec2f) -> V {
    let c = leafClusters[leafVisible[slot]]; var o: V;
    if (index >= (c.info & 255u)) { return o; }
    let l = fetchLeaf(c, leafVisible[slot]*64u + index); let t = F.cam.w; var p = l.pos;
    let sway = array<f32, 4>(1.0, 0.0, 0.4, 0.3)[l.kind];
    p += sway*vec3f(sin(t*1.25 + p.x*0.7 + p.z*0.45), 0.4*sin(t*2.3 + p.y*1.7 + p.x), cos(t*1.05 + p.z*0.63))*0.035;
    p += sway*vec3f(sin(t*5.3 + l.seed*60.0), cos(t*4.1 + l.seed*35.0), 0.0)*0.006;
    return emit(p, l.q, l.size, l.seed, unpackLight(l.light), f32(l.kind), corner);
  }
  @vertex fn vsNear(@builtin(vertex_index) i: u32, @builtin(instance_index) slot: u32) -> V { return still(slot, i/12u, NEAR_BLADE[i % 12u]); }
  @vertex fn vsFar(@builtin(vertex_index) i: u32, @builtin(instance_index) slot: u32) -> V { return still(FAR_BASE + slot, i/6u, FAR_BLADE[i % 6u]); }
  @vertex fn vsFalling(@builtin(vertex_index) i: u32, @builtin(instance_index) k: u32) -> V {
    let a = falling[k*2u]; let b = falling[k*2u + 1u]; let seed = b.w; let t = F.cam.w;
    let size = (0.058 + 0.032*fract(seed*7.3))*clamp(a.w*2.0, 0.0, 1.0);
    let moving = clamp(length(b.xyz)*3.0, 0.0, 1.0);
    let yaw = seed*40.0 + t*(1.5 + 2.0*fract(seed*3.7))*moving;
    let h = sin(seed*17.0 + (1.2 + 0.9*sin(t*1.7 + seed*9.0))*moving)*0.6*moving;
    let ax = normalize(vec3f(cos(seed*31.0), 0.15, sin(seed*31.0)));
    let qy = vec4f(0.0, sin(yaw*0.5), 0.0, cos(yaw*0.5)); let qt = vec4f(ax*sin(h), cos(h));
    let q = vec4f(qt.w*qy.xyz + qy.w*qt.xyz + cross(qt.xyz, qy.xyz), qt.w*qy.w - dot(qt.xyz, qy.xyz));
    return emit(a.xyz, q, size, seed, vec4f(0.0, 0.0, 0.0, 0.75), 0.0, NEAR_BLADE[i]);
  }
  @fragment fn fs(i: V) -> @location(0) vec4f {
    if (REFL && i.pos.y < -0.02) { discard; }
    let seed = i.look.x; let kind = i.look.y;
    let tx = textureSample(tLeaf, sClamp, vec2f(i.uv.x*0.5, i.uv.y));
    let dx = dpdx(i.uv*256.0); let dy = dpdy(i.uv*256.0);
    let mip = max(0.0, 0.5*log2(max(max(dot(dx, dx), dot(dy, dy)), 1e-9)));
    var a = tx.a*(1.0 + mip*0.22);
    let soft = clamp((a - 0.5)/max(fwidth(a), 1e-4) + 0.5, 0.0, 1.0);
    if (A2C && !REFL) { a = soft; if (a < 0.02) { discard; } } else { if (a < 0.5) { discard; } a = 1.0; }
    let s = fract(seed*13.17);
    var alb = vec3f(0.44, 0.36, 0.024);
    if (s < 0.36) { alb = vec3f(0.56, 0.315, 0.014); } else if (s < 0.7) { alb = vec3f(0.7, 0.42, 0.022); } else if (s < 0.8) { alb = vec3f(0.5, 0.22, 0.01); } else if (s < 0.88) { alb = vec3f(0.3, 0.15, 0.014); }
    if (kind > 2.5) { alb = vec3f(0.012, 0.03, 0.018); }
    alb *= tx.rgb*(0.45 + 0.62*fract(seed*5.3));
    if (kind == 1.0) { alb = mix(alb, vec3f(0.42, 0.4, 0.03), 0.5*step(0.5, fract(seed*3.3)))*0.55; }
    else if (kind == 2.0) { alb *= vec3f(0.5, 0.56, 0.5); }
    let V_ = normalize(F.cam.xyz - i.pos);
    var n = normalize(i.nrm); if (dot(n, V_) < 0.0) { n = -n; }
    let ao = select(clamp(pow(i.light.a, 1.15)*1.15, 0.16, 1.0), i.light.a, kind == 1.0);
    let nl = dot(n, F.sunDir.xyz);
    var col = alb*vec3f(1.5, 1.27, 1.0)*(skyIrr(n)*ao*0.85 + skyIrr(-n)*ao*0.25 + i.light.rgb*1.1 + vec3f(0.014, 0.016, 0.019)
      + F.sunCol.rgb*(max(nl, 0.0) + max(-nl, 0.0)*0.6)*sunShadow(i.pos, vec3f(0.0, 1.0, 0.0))*(0.35 + 0.65*ao));
    col += alb*skyIrr(vec3f(0.0, 1.0, 0.0))*vec3f(1.0, 0.75, 0.35)*ao*max(-V_.y, 0.0)*0.5;
    return vec4f(enc(applyFog(col, i.pos)), a);
  }
);

/* Cables and steel grids: ribbons at least two pixels wide whose coverage is
 * computed, not sampled, so they neither break up nor flicker at any distance.
 * One segment is two ends and a radius (negative for steel). */
static const char* wire_wgsl = CODE(
  @group(1) @binding(0) var<storage, read> segments: array<vec4f>;
  struct V { @builtin(position) clip: vec4f, @location(0) pos: vec3f, @location(1) across: f32, @location(2) rad: f32, @location(3) @interpolate(flat, either) steel: f32 };
  @vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) k: u32) -> V {
    let a = segments[k*2u]; let b = segments[k*2u + 1u]; let end = select(b.xyz, a.xyz, (i & 1u) == 0u); let side = select(1.0, -1.0, i < 2u);
    let view = F.cam.xyz - end; let px = length(view)*F.viewport.w*0.767;
    var o: V; o.rad = abs(a.w)/px; let r = o.rad + 1.0; o.across = side*r; o.steel = step(a.w, 0.0);
    o.pos = end + normalize(cross(b.xyz - a.xyz, view))*side*r*px; o.clip = F.viewProj*vec4f(o.pos, 1.0);
    return o;
  }
  @fragment fn fs(i: V) -> @location(0) vec4f {
    let a = clamp(0.5*(i.rad + 1.0 - abs(i.across)), 0.0, 1.0)*min(1.0, i.rad*2.0/(i.rad + 0.5));
    return vec4f(enc(applyFog(mix(vec3f(0.006, 0.007, 0.009), skyIrr(vec3f(0.0, 0.6, 0.0))*0.1, i.steel), i.pos)), a);
  }
);

/* The water samples all 16 lamps (65535) */
static const char* water_wgsl = CODE(
  @group(1) @binding(0) var tRefl: texture_2d<f32>;
  struct V { @builtin(position) clip: vec4f, @location(0) pos: vec3f };
  @vertex fn vs(@builtin(vertex_index) i: u32) -> V { var o: V; o.pos = vec3f(select(-2500.0, 2500.0, (i & 1u) == 1u), 0.0, select(-2500.0, 2500.0, i > 1u)); o.clip = F.viewProj*vec4f(o.pos, 1.0); return o; }
  @fragment fn fs(i: V) -> @location(0) vec4f {
    var V_ = F.cam.xyz - i.pos; let dist = length(V_); V_ /= dist;
    let t = F.cam.w; let p = i.pos.xz; var s = vec2f(0.0);
    if (F.toggle.y > 0.5) {
      s += (ripple(p*0.075 + t*vec2f(0.009, 0.004)).rg - 0.5)*0.062;
      s += (ripple(p*0.21 - t*vec2f(0.008, 0.017)).rg - 0.5)*0.022;
      s += (ripple(p*0.63 + t*vec2f(-0.021, 0.026)).rg - 0.5)*0.005;
      let c = floor(p/3.4); let h = fract(sin(dot(c, vec2f(91.7, 37.3)))*4758.5453); let age = fract(t*0.23 + h*7.0);
      let q = p - (c + 0.25 + 0.5*vec2f(fract(h*13.0), fract(h*29.0)))*3.4; let r = length(q); let ring = (r - age*1.3)*14.0;
      s += q/max(r, 1e-3)*sin(ring)*exp(-ring*ring*0.12)*(1.0 - age)*0.05*step(0.55, h);
      s *= 1.0/(1.0 + dist*0.004);
      s += (ripple(p*0.011 + t*vec2f(0.0016, 0.0009)).rg - 0.5)*0.05*smoothstep(30.0, 90.0, dist);
    }
    let n = normalize(vec3f(-s.x, 1.0, -s.y));
    let Fr = 0.03 + 0.97*pow(1.0 - max(dot(n, V_), 0.001), 4.0);
    var refl: vec3f;
    if (F.toggle.x > 0.5) {
      let uv = i.clip.xy*F.viewport.zw + vec2f(s.x*0.3, abs(s.y) + s.y*0.3)/(1.0 + dist*0.02);
      var r = vec3f(0.0);
      for (var k = -3; k <= 3; k++) { let e = textureSampleLevel(tRefl, sClamp, uv + vec2f(0.0, f32(k)*0.0062), 0.0).rgb; r += e*e*(1.0 - abs(f32(k))*0.2); }
      refl = dec(sqrt(r/4.6));
    } else { var R = reflect(-V_, n); R.y = abs(R.y); refl = skyTex(R, 1.0); }
    var col = mix(vec3f(0.010, 0.0145, 0.02), refl*0.68, clamp(Fr + 0.05, 0.0, 1.0));
    col += lampSpecular(i.pos, n, V_, 0.2, vec3f(0.02), 65535u);
    return vec4f(enc(mix(fogColor(-V_), col, pow(fogTrans(i.pos), 0.3))), 1.0);
  }
);

static const char* fullscreen_wgsl = CODE(
  @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f { return vec4f(f32((i << 1u) & 2u)*2.0 - 1.0, f32(i & 2u)*2.0 - 1.0, 0.0, 1.0); }
);

static const char* skydome_wgsl = CODE(
  @fragment fn fs(@builtin(position) at: vec4f) -> @location(0) vec4f {
    var d = normalize(viewRay(at.xy));
    if (REFL) { d.y = abs(d.y); }
    var col = skyTex(d, 0.0);
    if (d.y < 0.01) { col = mix(col, fogColor(d), clamp((0.01 - d.y)*60.0, 0.0, 1.0)); }
    return vec4f(enc(col), 1.0);
  }
);

static const char* maskfill_wgsl = CODE(
  @group(1) @binding(0) var tMask: texture_2d<f32>;
  @fragment fn fs(@builtin(position) at: vec4f) -> @builtin(frag_depth) f32 { return textureLoad(tMask, vec2i(at.xy*F.viewport.zw*vec2f(textureDimensions(tMask))), 0).r; }
);

/* -------- atmosphere, drawn over the resolved image: soft fog banks, light
 * shafts and the glow around lamps */
static const char* depth_ms_wgsl = CODE(
  @group(1) @binding(0) var tDepth: texture_depth_multisampled_2d;
);

static const char* depth_1s_wgsl = CODE(
  @group(1) @binding(0) var tDepth: texture_depth_2d;
);

/* distance of the visible surface; reversed depth is near / z */
static const char* scene_dist_wgsl = CODE(
  fn sceneDist(frag: vec2f, ray: f32) -> f32 {
    let px = clamp(vec2i(frag), vec2i(0), vec2i(F.viewport.xy) - 1);
    return F.misc.y/max(textureLoad(tDepth, px, 0), 1e-7)*ray;
  }
);

static const char* resolved_wgsl = CODE(
  @group(1) @binding(0) var tScene: texture_2d<f32>;
  @fragment fn fs(@builtin(position) at: vec4f) -> @location(0) vec4f { return vec4f(dec(textureLoad(tScene, vec2i(at.xy), 0).rgb), 1.0); }
);

/* banks: centre + radius; opacity, seed, height ratio, warmth */
static const char* fog_wgsl = CODE(
  @group(2) @binding(0) var<storage, read> banks: array<vec4f>;
  struct V { @builtin(position) clip: vec4f, @location(0) pos: vec3f, @location(1) uv: vec2f, @location(2) @interpolate(flat, either) data: vec4f };
  @vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) k: u32) -> V {
    let a = banks[k*2u]; let d = banks[k*2u + 1u]; let e = vec2f(select(-1.0, 1.0, (i & 1u) == 1u), select(-1.0, 1.0, i > 1u));
    let c = a.xyz + vec3f(sin(F.cam.w*0.031 + d.y*9.0)*2.5, 0.0, cos(F.cam.w*0.023 + d.y*5.0)*1.8);
    let toCam = normalize(F.cam.xyz - c); let r = normalize(cross(vec3f(0.0, 1.0, 0.0), toCam)); let u = cross(toCam, r);
    var o: V; o.pos = c + (r*e.x + u*e.y*d.z)*a.w; o.uv = e; o.data = d; o.clip = F.viewProj*vec4f(o.pos, 1.0);
    return o;
  }
  @fragment fn fs(i: V) -> @location(0) vec4f {
    let r = dot(i.uv, i.uv); if (r > 1.0) { discard; }
    let d = length(i.pos - F.cam.xyz);
    let seen = clamp((sceneDist(i.clip.xy, length(viewRay(i.clip.xy))) - d)/2.5, 0.0, 1.0)*clamp((d - 1.0)/7.0, 0.0, 1.0);
    let n = ripple(i.uv*0.23 + i.data.y*3.0 + F.cam.w*vec2f(0.006, 0.002)).b; let m = ripple(i.uv*0.61 - i.data.y - F.cam.w*vec2f(0.009, 0.004)).b;
    let a = (1.0 - r)*(1.0 - r)*smoothstep(0.25, 0.75, n*0.65 + m*0.35)*i.data.x*seen;
    return vec4f((fogColor(normalize(i.pos - F.cam.xyz))*vec3f(1.2, 1.15, 1.1) + vec3f(0.25, 0.13, 0.05)*i.data.w)*a, a);
  }
);

/* 48 quads around each cone; the lighthouse beams fade in at the end */
static const char* beam_wgsl = CODE(
  struct V { @builtin(position) clip: vec4f, @location(0) pos: vec3f, @location(1) nrm: vec3f, @location(2) t: f32, @location(3) @interpolate(flat, either) beam: u32 };
  @vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) k: u32) -> V {
    let o0 = BEAM[k*3u]; let dir = BEAM[k*3u + 1u]; let c = i % 6u;
    let a = f32(i/6u + select(0u, 1u, c == 2u || c == 4u || c == 5u))/48.0*6.2831853; let t = select(0.0, 1.0, c == 1u || c == 2u || c == 4u);
    let up = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(dir.y) < 0.9); let Z = normalize(cross(dir.xyz, up)); let Y = cross(Z, dir.xyz);
    var o: V; o.nrm = Y*cos(a) + Z*sin(a); o.t = t; o.beam = k; o.pos = o0.xyz + dir.xyz*t*o0.w + o.nrm*mix(dir.w*0.06, dir.w, t); o.clip = F.viewProj*vec4f(o.pos, 1.0);
    return o;
  }
  @fragment fn fs(i: V) -> @location(0) vec4f {
    let col = BEAM[i.beam*3u + 2u]; let X = BEAM[i.beam*3u + 1u].xyz;
    let strength = select(1.0, F.misc.w, i.beam < 2u); if (strength <= 0.0) { discard; }
    let V_ = normalize(F.cam.xyz - i.pos); let side = V_ - X*dot(V_, X);
    var a = pow(abs(dot(normalize(i.nrm), side/max(length(side), 1e-3))), 3.0)*pow(clamp(1.0 - i.t, 0.0, 1.0), col.w)*smoothstep(0.0, 0.01, i.t)*0.5*strength;
    a *= clamp((sceneDist(i.clip.xy, length(viewRay(i.clip.xy))) - length(i.pos - F.cam.xyz))/6.0, 0.0, 1.0);
    return vec4f(col.rgb*a, 0.0);
  }
);

/* Glow: one quad per lamp that covers its sphere, so only those pixels
 * integrate the light along the ray. The scene distance comes from eight depth
 * samples, so a twig thinner than a pixel only dims the glow behind it. A
 * negative strength (booth) ignores its own glazing bars. */
static const char* glow_wgsl = CODE(
  struct V { @builtin(position) clip: vec4f, @location(0) @interpolate(flat, either) lamp: u32 };
  @vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) k: u32) -> V {
    let e = vec2f(select(-1.0, 1.0, (i & 1u) == 1u), select(-1.0, 1.0, i > 1u)); var o: V; o.lamp = k;
    let R = min(F.lampPos[k].w*0.5, 6.0)*1.02; let L = F.lampPos[k].xyz - F.cam.xyz; let d2 = dot(L, L);
    if (F.lampDir[k].w == 0.0 || d2 > 90000.0) { return o; }
    if (d2 < R*R*1.21) { o.clip = vec4f(e, 0.0, 1.0); return o; }
    let f = L*inverseSqrt(d2); let r = normalize(cross(f, vec3f(0.0, 1.0, 0.001))); let u = cross(r, f);
    o.clip = F.viewProj*vec4f(F.lampPos[k].xyz + (r*e.x + u*e.y)*R/sqrt(1.0 - R*R/d2), 1.0);
    o.clip.z = 0.0;
    return o;
  }
  @fragment fn fs(i: V) -> @location(0) vec4f {
    let P = F.lampPos[i.lamp]; let C = F.lampCol[i.lamp]; let D = F.lampDir[i.lamp]; let R = min(P.w*0.5, 6.0);
    let ray = viewRay(i.clip.xy); let len = length(ray); let rd = ray/len;
    let L = P.xyz - F.cam.xyz; let t0 = dot(L, rd); let h2 = dot(L, L) - t0*t0;
    if (h2 > R*R) { discard; }
    var T0: vec4f; var T1: vec4f;
    for (var k = 0; k < 4; k++) {
      let a = f32(k)*1.5707963 + 0.39; let b = a + 0.7853982;
      T0[k] = sceneDist(i.clip.xy + vec2f(cos(a), sin(a))*0.7, len); T1[k] = sceneDist(i.clip.xy + vec2f(cos(b), sin(b))*1.7, len);
    }
    let maxT = max(max(max(T0.x, T0.y), max(T0.z, T0.w)), max(max(T1.x, T1.y), max(T1.z, T1.w)));
    let hit = F.cam.xyz + rd*maxT - P.xyz; let q = abs(hit.xz);
    let bars = D.w < 0.0 && max(q.x, q.y) < 0.65 && min(q.x, q.y) < 0.41 && hit.y > -1.3 && hit.y < 0.12;
    let half_ = sqrt(R*R - h2); let a = max(t0 - half_, 0.0); let b = t0 + half_;
    if (b <= a || (!bars && a > maxT + 0.2)) { discard; }
    let h = max(sqrt(h2), 0.08); let ta = atan((a - t0)/h); let tb = atan((b - t0)/h); var acc = 0.0;
    for (var k = 0; k < 14; k++) {
      let t = t0 + h*tan(mix(ta, tb, (f32(k) + 0.5)/14.0)); let x = F.cam.xyz + rd*t - P.xyz; let d = length(x);
      let w = max(1.0 - d*d/(R*R), 0.0); var seen = 1.0;
      if (!bars) { seen = dot(clamp((T0 - t)*3.0 + 0.5, vec4f(0.0), vec4f(1.0)) + clamp((T1 - t)*3.0 + 0.5, vec4f(0.0), vec4f(1.0)), vec4f(0.125)); }
      acc += smoothstep(C.w, min(C.w + 0.3, 1.0), dot(x/d, D.xyz))*w*w*seen;
    }
    return vec4f(C.rgb*(acc*(tb - ta)/(14.0*h))*abs(D.w)*0.012, 0.0);
  }
);

/* -------- post. 13-tap downsample: the first level weights each sample by its
 * brightness (Karis), so a lamp smaller than a pixel cannot make the bloom
 * flash. One broken pixel must never spread through the bloom. */
static const char* down_wgsl = CODE(
  @group(0) @binding(0) var src: texture_2d<f32>;
  @group(0) @binding(1) var smp: sampler;
  override THRESHOLD: f32 = 0.0;
  var<private> uv: vec2f; var<private> texel: vec2f;
  fn s(x: f32, y: f32) -> vec3f {
    var c = min(textureSampleLevel(src, smp, uv + vec2f(x, y)*texel, 0.0).rgb, vec3f(24.0));
    if (!(c.r + c.g + c.b >= 0.0)) { return vec3f(0.0); }
    if (THRESHOLD > 0.0) { let t = clamp(max(c.r, max(c.g, c.b))/max(THRESHOLD, 0.01) - 0.5, 0.0, 1.0); c *= t*t*(3.0 - 2.0*t); }
    return c;
  }
  fn k(c: vec3f, weight: f32) -> vec4f { var w = weight; if (THRESHOLD > 0.0) { w /= 1.0 + max(c.r, max(c.g, c.b)); } return vec4f(c*w, w); }
  @fragment fn fs(@builtin(position) at: vec4f) -> @location(0) vec4f {
    texel = 1.0/vec2f(textureDimensions(src)); uv = at.xy*2.0*texel;
    let a = s(-2, 2); let b = s(0, 2); let c = s(2, 2); let d = s(-2, 0); let e = s(0, 0); let f = s(2, 0); let g = s(-2, -2); let h = s(0, -2); let i = s(2, -2);
    let r = k((s(-1, 1) + s(1, 1) + s(-1, -1) + s(1, -1))*0.25, 0.5) + k((a + b + d + e)*0.25, 0.125) + k((b + c + e + f)*0.25, 0.125) + k((d + e + g + h)*0.25, 0.125) + k((e + f + h + i)*0.25, 0.125);
    return vec4f(r.rgb/r.w, 1.0);
  }
);

static const char* up_wgsl = CODE(
  @group(0) @binding(0) var src: texture_2d<f32>;
  @group(0) @binding(1) var smp: sampler;
  @fragment fn fs(@builtin(position) at: vec4f) -> @location(0) vec4f {
    let texel = 1.0/vec2f(textureDimensions(src)); let uv = at.xy*0.5*texel; var c = vec3f(0.0);
    for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) { c += textureSampleLevel(src, smp, uv + vec2f(f32(x), f32(y))*texel, 0.0).rgb*f32((2 - abs(x))*(2 - abs(y))); } }
    return vec4f(c/16.0*0.85, 1.0);
  }
);

static const char* composite_wgsl = CODE(
  @group(1) @binding(0) var tHdr: texture_2d<f32>;
  @group(1) @binding(1) var tBloom: texture_2d<f32>;
  @fragment fn fs(@builtin(position) at: vec4f) -> @location(0) vec4f {
    let uv = at.xy*F.viewport.zw;
    var c = (textureLoad(tHdr, vec2i(at.xy), 0).rgb + textureSampleLevel(tBloom, sClamp, uv, 0.0).rgb*0.22)*F.fog.w*F.misc.z;
    c = clamp((c*(2.51*c + 0.03))/(c*(2.43*c + 0.59) + 0.14), vec3f(0.0), vec3f(1.0));
    let q = uv - 0.5; c *= 1.0 - 0.22*dot(q, q);
    c = mix(c*12.92, 1.055*pow(c, vec3f(1.0/2.4)) - 0.055, step(vec3f(0.0031308), c));
    let n = fract(52.9829189*fract(dot(at.xy, vec2f(0.06711056, 0.00583715))));
    return vec4f(c + (n - 0.5)/255.0, 1.0);
  }
);

/* -------- GPU culling. What was visible in the last frame is first drawn into
 * a small depth map from the current camera; its Hi-Z pyramid then hides
 * clusters and leaves behind it, so nothing pops.
 * eye: xyz, 1: drop clusters that face away
 * info: Hi-Z on, distance for simple leaves, lowest y that matters, near */
static const char* cull_view_wgsl = CODE(
  struct View {
    viewProj: mat4x4f,
    planes: array<vec4f, 6>,
    eye: vec4f,
    info: vec4f,
  };
);

static const char* cull_wgsl = CODE(
  struct Args { count: u32, instances: atomic<u32>, first: u32, firstInstance: u32 };
  @group(0) @binding(0) var<uniform> view: View;
  @group(0) @binding(1) var<storage, read> clusters: array<Cluster>;
  @group(0) @binding(2) var<storage, read> leafClusters: array<LeafCluster>;
  @group(0) @binding(3) var<storage, read_write> visible: array<u32>;
  @group(0) @binding(4) var<storage, read_write> leafVisible: array<u32>;
  @group(0) @binding(5) var<storage, read_write> args: array<Args, 3>;
  @group(0) @binding(6) var hiz: texture_2d<f32>;
  override CLUSTERS: u32 = 0u;
  override LEAF_CLUSTERS: u32 = 0u;
  fn inView(c: vec3f, r: f32) -> bool {
    for (var i = 0; i < 6; i++) { if (dot(view.planes[i].xyz, c) + view.planes[i].w < -r) { return false; } }
    return true;
  }
  fn hidden(c: vec3f, e: vec3f) -> bool {
    if (view.info.x < 0.5) { return false; }
    var lo = vec2f(1.0); var hi = vec2f(-1.0); var z = 0.0;
    for (var i = 0u; i < 8u; i++) {
      let p = view.viewProj*vec4f(c + e*(vec3f(f32(i & 1u), f32((i >> 1u) & 1u), f32(i >> 2u))*2.0 - 1.0), 1.0);
      if (p.w <= view.info.w) { return false; }
      let q = p.xy/p.w; lo = min(lo, q); hi = max(hi, q); z = max(z, p.z/p.w);
    }
    let size = vec2f(textureDimensions(hiz)); lo = clamp(lo, vec2f(-1.0), vec2f(1.0)); hi = clamp(hi, vec2f(-1.0), vec2f(1.0));
    let a0 = vec2f(lo.x, -hi.y)*0.5 + 0.5; let b0 = vec2f(hi.x, -lo.y)*0.5 + 0.5;
    let pad = 1.0/size;
    let a = max(a0 - pad, vec2f(0.0)); let b = min(b0 + pad, vec2f(1.0)); let span = (b - a)*size; let level = min(i32(ceil(log2(max(max(span.x, span.y), 1.0)))), i32(textureNumLevels(hiz)) - 1);
    let top = vec2i(textureDimensions(hiz, level)) - 1; let s = vec2f(top + 1);
    let p = clamp(vec2i(a*s), vec2i(0), top); let q = clamp(vec2i(b*s), vec2i(0), top);
    let far = min(min(textureLoad(hiz, p, level).r, textureLoad(hiz, vec2i(q.x, p.y), level).r), min(textureLoad(hiz, vec2i(p.x, q.y), level).r, textureLoad(hiz, q, level).r));
    return z < far;
  }
  fn candidate(id: u32) -> bool {
    let c = clusters[id];
    if (c.center.y + c.radius < view.info.z || !inView(c.center, c.radius)) { return false; }
    let d = c.center - view.eye.xyz;
    return view.eye.w < 0.5 || dot(d, c.cone) < c.cutoff*length(d) + c.radius;
  }
  @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) {
    let id = g.x; if (id >= CLUSTERS || !candidate(id)) { return; }
    let half_ = clusters[id].size*32767.5; if (hidden(clusters[id].base + half_, half_)) { return; }
    visible[atomicAdd(&args[0].instances, 1u)] = id;
  }
  @compute @workgroup_size(64) fn leaves(@builtin(global_invocation_id) g: vec3u) {
    let id = g.x; if (id >= LEAF_CLUSTERS) { return; }
    let c = leafClusters[id];
    if (c.center.y + c.radius < view.info.z || !inView(c.center, c.radius) || hidden(c.center, c.size*32767.5 + c.maxSize*1.5)) { return; }
    if (distance(c.center, view.eye.xyz) < view.info.y) { leafVisible[atomicAdd(&args[1].instances, 1u)] = id; }
    else { leafVisible[LEAF_CLUSTERS + atomicAdd(&args[2].instances, 1u)] = id; }
  }
);

/* Hi-Z: the farthest depth of every 2 x 2 block, level by level */
static const char* hiz_wgsl = CODE(
  @group(0) @binding(0) var src: texture_depth_2d;
  @group(0) @binding(1) var dst: texture_storage_2d<r32float, write>;
  @compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
    let p = g.xy*2u; let a = min(textureLoad(src, p, 0), textureLoad(src, p + vec2u(1u, 0u), 0)); let b = min(textureLoad(src, p + vec2u(0u, 1u), 0), textureLoad(src, p + 1u, 0));
    textureStore(dst, g.xy, vec4f(min(a, b)));
  }
);

static const char* hizdown_wgsl = CODE(
  @group(0) @binding(0) var src: texture_2d<f32>;
  @group(0) @binding(1) var dst: texture_storage_2d<r32float, write>;
  @compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
    if (any(g.xy >= textureDimensions(dst))) { return; }
    let top = textureDimensions(src) - 1u; let p = g.xy*2u;
    let a = textureLoad(src, min(p, top), 0).r; let b = textureLoad(src, min(p + vec2u(1u, 0u), top), 0).r; let c = textureLoad(src, min(p + vec2u(0u, 1u), top), 0).r; let d = textureLoad(src, min(p + 1u, top), 0).r;
    textureStore(dst, g.xy, vec4f(min(min(a, b), min(c, d))));
  }
);

/* Where can water be seen? Elsewhere the reflection pass starts with the
 * nearest possible depth, so the early depth test drops its shading. The mask
 * is widened by the farthest the ripples can shift a reflection. */
static const char* watermask_wgsl = CODE(
  struct Frame { viewProj: mat4x4f, shadowMat: mat4x4f, cam: vec4f, a: array<vec4f, 5>, misc: vec4f, rayX: vec4f, rayY: vec4f, rayZ: vec4f };
  @group(0) @binding(0) var<uniform> F: Frame;
  @group(0) @binding(1) var hiz: texture_2d<f32>;
  @group(0) @binding(2) var dst: texture_storage_2d<r32float, write>;
  fn water(q: vec2i, size: vec2f) -> bool {
    var y = 1e9;
    for (var i = 0; i < 4; i++) { let ndc = (vec2f(q) + vec2f(f32(i & 1), f32(i >> 1)))/size*vec2f(2.0, -2.0) + vec2f(-1.0, 1.0); y = min(y, F.rayZ.y + ndc.x*F.rayX.y + ndc.y*F.rayY.y); }
    return y < 0.0 && F.misc.y*-y/max(F.cam.y, 0.01) >= textureLoad(hiz, q, 0).r;
  }
  @compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
    let size = vec2i(textureDimensions(dst)); var seen = 1.0;
    let lo = max(vec2i(g.xy) - vec2i(5, 9), vec2i(0)); let hi = min(vec2i(g.xy) + vec2i(5, 2), size - 1);
    for (var y = hi.y; y >= lo.y && seen > 0.0; y--) { for (var x = lo.x; x <= hi.x; x++) { if (water(vec2i(x, y), vec2f(size))) { seen = 0.0; break; } } }
    textureStore(dst, g.xy, vec4f(seen));
  }
);

/* -------- falling leaves. time: dt, time, emitters; rect: min x, min z,
 * 1/width, 1/depth; ground: floor height over the walkable area */
static const char* sim_wgsl = CODE(
  struct Sim { time: vec4f, rect: vec4f, emit: array<vec4f, 8> };
  @group(0) @binding(0) var<uniform> S: Sim;
  @group(0) @binding(1) var<storage, read_write> leaf: array<vec4f>;
  @group(0) @binding(2) var ground: texture_2d<f32>;
  fn h(n: f32) -> f32 { return fract(sin(n)*43758.5453); }
  @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) {
    if (g.x*2u >= arrayLength(&leaf)) { return; }
    let a = leaf[g.x*2u]; let b = leaf[g.x*2u + 1u]; var p = a.xyz; var v = b.xyz; let seed = b.w; let dt = S.time.x; let t = S.time.y; var life = a.w - dt;
    if (life <= 0.0) {
      let k = seed*91.7 + t % 997.0; let e = S.emit[u32(h(k)*S.time.z) % u32(S.time.z)];
      p = e.xyz + (vec3f(h(k + 1.3), h(k + 2.9), h(k + 4.1))*2.0 - 1.0)*vec3f(e.w, e.w*0.5, e.w);
      v = vec3f(0.1, -0.3, 0.0); life = 14.0 + 16.0*h(k + 6.6);
    } else {
      let uv = (p.xz - S.rect.xy)*S.rect.zw; let size = vec2f(textureDimensions(ground));
      let floor_ = select(0.0, textureLoad(ground, vec2i(uv*size), 0).r, all(uv >= vec2f(0.0)) && all(uv < vec2f(1.0)));
      let water = floor_ < 0.01; let y = select(floor_ + 0.012 + 0.02*fract(seed*11.0), 0.006, water);
      if (p.y > y + 0.002) {
        let gust = 0.55 + 0.45*sin(t*0.37 + p.x*0.11);
        let wind = vec3f(0.45*gust + 0.3*sin(t*1.7 + seed*50.0 + p.y*1.9), -0.55 - 0.25*fract(seed*5.0) + 0.35*sin(t*2.6 + seed*80.0), 0.12*gust + 0.3*cos(t*1.3 + seed*70.0 + p.y*1.4));
        v = mix(v, wind, clamp(dt*1.8, 0.0, 1.0)); p += v*dt;
        if (p.y < y) { p.y = y; v = vec3f(0.0); life = min(life, select(5.0 + 6.0*h(seed), 9.0, water)); }
      } else { v = select(vec3f(0.0), vec3f(0.035, 0.0, 0.012), water); p += v*dt; p.y = y; }
    }
    leaf[g.x*2u] = vec4f(p, life); leaf[g.x*2u + 1u] = vec4f(v, seed);
  }
);

/* -------- block compression on the GPU. Each block fits a line through its
 * texels (power iteration on the covariance) and stores 16 positions on it.
 * BC7 mode 6: colour + height, BC5: normals, BC4: occlusion, BC6H: HDR sky and
 * light (12 bit endpoints when they are close, else 10 bit). Block: origin and
 * size in blocks, stride, offset in words. */
static const char* bc_wgsl_part1 = CODE(
  struct Block { x0: u32, y0: u32, w: u32, h: u32, stride: u32, offset: u32, extra: u32, extra2: u32 };
  @group(0) @binding(0) var<uniform> B: Block;
  @group(0) @binding(1) var<storage, read_write> out: array<u32>;
  var<private> px: array<vec4f, 16>;
  var<private> bits: array<u32, 4>; var<private> at: u32;
  fn put(v: u32, n: u32) {
    let w = at >> 5u; let s = at & 31u; let m = v & ((1u << n) - 1u); bits[w] |= m << s;
    if (s + n > 32u) { bits[w + 1u] |= m >> (32u - s); }
    at += n;
  }
  fn fitLine(mean: vec4f) -> vec4f {
    var c0 = vec4f(0.0); var c1 = vec4f(0.0); var c2 = vec4f(0.0); var c3 = vec4f(0.0);
    for (var i = 0; i < 16; i++) { let d = px[i] - mean; c0 += d*d.x; c1 += d*d.y; c2 += d*d.z; c3 += d*d.w; }
    let m = mat4x4f(c0, c1, c2, c3); var v = vec4f(1.0, 1.1, 0.9, 0.5);
    for (var i = 0; i < 6; i++) { v = m*v; let l = max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w))); if (l < 1e-12) { return vec4f(0.0); } v /= l; }
    return normalize(v);
  }
  fn store4(gid: vec2u) { let o = B.offset + ((gid.y + B.y0)*B.stride + gid.x + B.x0)*4u; for (var i = 0u; i < 4u; i++) { out[o + i] = bits[i]; } }
  const W4 = array<f32, 16>(0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64);
  fn weight(t: f32) -> u32 { var b = 0u; var e = 1e9; for (var i = 0u; i < 16u; i++) { let d = abs(t*64.0 - W4[i]); if (d < e) { e = d; b = i; } } return b; }
  fn indices(idx: ptr<function, array<u32, 16>>) { put((*idx)[0], 3u); for (var i = 1; i < 16; i++) { put((*idx)[i], 4u); } }

  fn bc7() {
    var mean = vec4f(0.0); for (var i = 0; i < 16; i++) { mean += px[i]/16.0; }
    let axis = fitLine(mean); var lo = 1e9; var hi = -1e9;
    for (var i = 0; i < 16; i++) { let t = dot(px[i] - mean, axis); lo = min(lo, t); hi = max(hi, t); }
    var e = array<vec4f, 2>(clamp(mean + axis*lo, vec4f(0.0), vec4f(1.0))*255.0, clamp(mean + axis*hi, vec4f(0.0), vec4f(1.0))*255.0);
    var q: array<vec4u, 2>; var p: array<u32, 2>; var f: array<vec4f, 2>;
    for (var k = 0; k < 2; k++) {
      var best = 1e9;
      for (var b = 0u; b < 2u; b++) { let c = clamp(round((e[k] - f32(b))/2.0), vec4f(0.0), vec4f(127.0)); let v = c*2.0 + f32(b); let d = dot(v - e[k], v - e[k]); if (d < best) { best = d; q[k] = vec4u(c); p[k] = b; f[k] = v; } }
    }
    let d = f[1] - f[0]; let l = max(dot(d, d), 1e-6); var idx: array<u32, 16>;
    for (var i = 0; i < 16; i++) { idx[i] = weight(clamp(dot(px[i]*255.0 - f[0], d)/l, 0.0, 1.0)); }
    if (idx[0] > 7u) { let t = q[0]; q[0] = q[1]; q[1] = t; let u = p[0]; p[0] = p[1]; p[1] = u; for (var i = 0; i < 16; i++) { idx[i] = 15u - idx[i]; } }
    bits = array<u32, 4>(); at = 0u; put(64u, 7u);
    for (var c = 0; c < 4; c++) { put(q[0][c], 7u); put(q[1][c], 7u); }
    put(p[0], 1u); put(p[1], 1u); indices(&idx);
  }
);

/* halfBits: half float bits of a positive value, close to a logarithm, and what
 * BC6H interpolates. BC6H works in the 16 bit integer space of the decoder:
 * final bits = value * 31 / 64. The first index stores three bits, so its texel
 * has to lie in the first half: swap before the mode is fixed. */
static const char* bc_wgsl_part2 = CODE(
  fn bc4(c: i32, word: u32) {
    var lo = 1.0; var hi = 0.0; for (var i = 0; i < 16; i++) { lo = min(lo, px[i][c]); hi = max(hi, px[i][c]); }
    let a = u32(round(clamp(hi, 0.0, 1.0)*255.0)); let b = u32(round(clamp(lo, 0.0, 1.0)*255.0));
    bits[word] = 0u; bits[word + 1u] = 0u; at = word*32u; put(a, 8u); put(b, 8u);
    for (var i = 0; i < 16; i++) {
      var k = 0u; if (a > b) { let t = u32(round(clamp((f32(a) - px[i][c]*255.0)/f32(a - b), 0.0, 1.0)*7.0)); k = select(select(t + 1u, 1u, t == 7u), 0u, t == 0u); }
      put(k, 3u);
    }
  }
  fn halfBits(v: f32) -> f32 { let h = pack2x16float(vec2f(clamp(v, 0.0, 60000.0), 0.0)) & 0xffffu; let r = unpack2x16float(h).x; let n = unpack2x16float(h + 1u).x; return f32(h) + clamp((v - r)/max(n - r, 1e-9), -1.0, 1.0); }
  fn unq(v: vec3f, n: u32) -> vec3f { let m = f32((1u << n) - 1u); return select(select(floor((v*65536.0 + 32768.0)/exp2(f32(n))), vec3f(65535.0), v >= vec3f(m)), vec3f(0.0), v <= vec3f(0.0)); }
  fn quant(v: vec3f, n: u32) -> vec3f { return clamp(round((v*exp2(f32(n)) - 32768.0)/65536.0), vec3f(0.0), vec3f(f32((1u << n) - 1u))); }
  fn bc6h() {
    for (var i = 0; i < 16; i++) { px[i] = vec4f(vec3f(halfBits(px[i].x), halfBits(px[i].y), halfBits(px[i].z))*64.0/31.0, 0.0); }
    var mean = vec4f(0.0); for (var i = 0; i < 16; i++) { mean += px[i]/16.0; }
    let axis = fitLine(mean); var lo = 1e9; var hi = -1e9;
    for (var i = 0; i < 16; i++) { let t = dot(px[i] - mean, axis); lo = min(lo, t); hi = max(hi, t); }
    let a = (mean + axis*lo).xyz; let b = (mean + axis*hi).xyz;
    var n = 12u; var qa = quant(a, 12u); var qb = quant(b, 12u);
    let d0 = b - a; if (dot(px[0].xyz - a, d0) > 0.5*dot(d0, d0)) { let t = qa; qa = qb; qb = t; }
    if (any(abs(qb - qa) > vec3f(127.0))) { n = 10u; let s = dot(px[0].xyz - a, d0) > 0.5*dot(d0, d0); qa = quant(select(a, b, s), 10u); qb = quant(select(b, a, s), 10u); }
    let fa = unq(qa, n); let fb = unq(qb, n); let d = fb - fa; let l = max(dot(d, d), 1e-3); var idx: array<u32, 16>;
    for (var i = 0; i < 16; i++) { idx[i] = weight(clamp(dot(px[i].xyz - fa, d)/l, 0.0, 1.0)); }
    idx[0] = min(idx[0], 7u);
    let u = vec3u(qa); let w = vec3u(qb); bits = array<u32, 4>(); at = 0u;
    if (n == 10u) { put(3u, 5u); for (var c = 0; c < 3; c++) { put(u[c], 10u); } for (var c = 0; c < 3; c++) { put(w[c], 10u); } }
    else {
      put(11u, 5u); for (var c = 0; c < 3; c++) { put(u[c], 10u); }
      for (var c = 0; c < 3; c++) { put(u32(i32(w[c]) - i32(u[c])), 8u); put(u[c] >> 11u, 1u); put(u[c] >> 10u, 1u); }
    }
    indices(&idx);
  }
);

/* Encoders: how the 16 texels of a block are read, and which format */
static const char* encode_color_wgsl = CODE(
  @group(0) @binding(2) var src: texture_2d<f32>;
  @compute @workgroup_size(8, 8) fn bc7Main(@builtin(global_invocation_id) g: vec3u) {
    if (g.x >= B.w || g.y >= B.h) { return; }
    let top = textureDimensions(src) - 1u; for (var i = 0u; i < 16u; i++) { px[i] = textureLoad(src, min(g.xy*4u + vec2u(i & 3u, i >> 2u), top), 0); }
    bc7(); store4(g.xy);
  }
  @compute @workgroup_size(8, 8) fn bc5Main(@builtin(global_invocation_id) g: vec3u) {
    if (g.x >= B.w || g.y >= B.h) { return; }
    let top = textureDimensions(src) - 1u; for (var i = 0u; i < 16u; i++) { px[i] = textureLoad(src, min(g.xy*4u + vec2u(i & 3u, i >> 2u), top), 0); }
    bc4(0, 0u); bc4(1, 2u); store4(g.xy);
  }
  @compute @workgroup_size(8, 8) fn bc6Main(@builtin(global_invocation_id) g: vec3u) {
    if (g.x >= B.w || g.y >= B.h) { return; }
    let top = textureDimensions(src) - 1u; for (var i = 0u; i < 16u; i++) { px[i] = textureLoad(src, min(g.xy*4u + vec2u(i & 3u, i >> 2u), top), 0); }
    bc6h(); store4(g.xy);
  }
);

/* Lightmap blocks: unused texels next to a chart are filled from it first, so
 * filtering never pulls in black; texels no chart uses take the block average */
static const char* encode_light_wgsl = CODE(
  @group(0) @binding(2) var light: texture_2d<f32>;
  @group(0) @binding(3) var tAtlas: texture_2d<u32>;
  fn at0(p: vec2i) -> vec4f {
    let top = vec2i(textureDimensions(light)) - 1; let c = clamp(p, vec2i(0), top);
    if (textureLoad(tAtlas, c, 0).x != 0u) { return textureLoad(light, c, 0); }
    var s = vec4f(0.0); var w = 0.0;
    for (var y = -2; y <= 2; y++) { for (var x = -2; x <= 2; x++) { let q = c + vec2i(x, y); if (any(q < vec2i(0)) || any(q > top)) { continue; }
      if (textureLoad(tAtlas, q, 0).x != 0u) { let k = 1.0/f32(x*x + y*y); s += textureLoad(light, q, 0)*k; w += k; } } }
    if (w > 0.0) { return s/w; } return vec4f(-1.0);
  }
  fn load(g: vec2u) {
    var mean = vec4f(0.0); var n = 0.0;
    for (var i = 0u; i < 16u; i++) {
      let p = vec2i(g*4u + vec2u(i & 3u, i >> 2u));
      if (B.extra == 0u) { px[i] = at0(p); }
      else { var s = vec4f(0.0); var w = 0.0; for (var k = 0; k < 4; k++) { let c = at0(p*2 + vec2i(k & 1, k >> 1)); if (c.a >= 0.0) { s += c; w += 1.0; } } px[i] = vec4f(-1.0); if (w > 0.0) { px[i] = s/w; } }
      if (px[i].a >= 0.0) { mean += px[i]; n += 1.0; }
    }
    mean = select(vec4f(0.0, 0.0, 0.0, 1.0), mean/max(n, 1.0), n > 0.0);
    for (var i = 0; i < 16; i++) { if (px[i].a < 0.0) { px[i] = mean; } }
  }
  @compute @workgroup_size(8, 8) fn rgb(@builtin(global_invocation_id) g: vec3u) { if (g.x >= B.w || g.y >= B.h) { return; } load(g.xy); bc6h(); store4(g.xy); }
  @compute @workgroup_size(8, 8) fn ao(@builtin(global_invocation_id) g: vec3u) {
    if (g.x >= B.w || g.y >= B.h) { return; } load(g.xy); for (var i = 0; i < 16; i++) { px[i].x = px[i].a; }
    bc4(0, 0u); let o = B.offset + (g.y*B.stride + g.x)*2u; out[o] = bits[0]; out[o + 1u] = bits[1];
  }
);

/* -------- procedural textures and clouds. ss: smoothstep whose edges may be
 * swapped */
static const char* noiselib_wgsl = CODE(
  fn mod2(a: f32, b: f32) -> f32 { return a - b*floor(a/b); }
  fn ss(a: f32, b: f32, x: f32) -> f32 { let t = clamp((x - a)/(b - a), 0.0, 1.0); return t*t*(3.0 - 2.0*t); }
  fn h21(p: vec2f) -> f32 { let q = vec2u(vec2i(p))*vec2u(1597334673u, 3812015801u); return f32((q.x ^ q.y)*1597334673u)/4294967295.0; }
  fn wrap(p: vec2f, f: f32) -> vec2f { return p - f*floor(p/f); }
  fn vn(p: vec2f, per: f32) -> f32 {
    let i = floor(p); var f = fract(p); f = f*f*(3.0 - 2.0*f);
    return mix(mix(h21(wrap(i, per)), h21(wrap(i + vec2f(1, 0), per)), f.x), mix(h21(wrap(i + vec2f(0, 1), per)), h21(wrap(i + vec2f(1, 1), per)), f.x), f.y);
  }
  fn fbm(uv: vec2f, freq: f32, oct: i32) -> f32 { var a = 0.5; var s = 0.0; var t = 0.0; var f = freq; for (var i = 0; i < oct; i++) { s += a*vn(uv*f, f); t += a; f *= 2.0; a *= 0.55; } return s/t; }
  fn worley(uv: vec2f, f: f32) -> vec2f {
    let p = uv*f; let i = floor(p); let x = fract(p); var m1 = 8.0; var m2 = 8.0;
    for (var a = -1; a <= 1; a++) { for (var b = -1; b <= 1; b++) {
      let g = vec2f(f32(a), f32(b)); let c = wrap(i + g, f); let d = g + vec2f(h21(c + 11.0), h21(c + 47.0)) - x; let l = dot(d, d);
      if (l < m1) { m2 = m1; m1 = l; } else if (l < m2) { m2 = l; }
    } }
    return vec2f(sqrt(m1), sqrt(m2));
  }
);

/* Layers: 0/1 concrete panels (8 m tile), 2 paving (6 m tile), 3 rock, 4 worn
 * paint, 5 brushed metal, 6 bark, 7 soil and leaf litter */
static const char* texgen_wgsl_part1 = CODE(
  struct Gen { layer: u32 };
  @group(0) @binding(0) var<uniform> G: Gen;
  @group(0) @binding(1) var dst: texture_storage_2d<rgba8unorm, write>;
  @compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id_: vec3u) {
    let uv = (vec2f(id_.xy) + 0.5)/vec2f(textureDimensions(dst)); let LAYER = i32(G.layer);
    var c = vec3f(0.3); var h = 0.5;
    let grain = fbm(uv, 256.0, 2); let mid = fbm(uv, 24.0, 4); let big = fbm(uv, 5.0, 5);
    if (LAYER == 0 || LAYER == 1) {
      let row = floor(uv.y*5.0); let split = 2.0 + step(0.35, h21(vec2f(row, 3.0))) + step(0.8, h21(vec2f(row, 13.0)));
      let gx = uv.x*split + h21(vec2f(row, 9.0)); let fx = fract(gx);
      let id = vec2f(mod2(floor(gx), split), row);
      let dx = min(fx, 1.0 - fx)/split*8.0; let dy = min(fract(uv.y*5.0), 1.0 - fract(uv.y*5.0))/5.0*8.0;
      let e = select(1.0, min(dx, dy), LAYER == 0);
      let joint = 1.0 - ss(0.004, 0.013, e); let lip = ss(0.012, 0.02, e)*(1.0 - ss(0.02, 0.04, e));
      c = vec3f(0.290, 0.284, 0.274)*(0.84 + 0.12*big + 0.18*mid + 0.3*(grain - 0.5));
      if (LAYER == 0) { c *= 0.965 + 0.07*h21(id + 5.0); }
      let ribs = select(0.0, step(0.74, h21(id + 31.0))*ss(0.05, 0.08, e)*ss(0.38, 0.5, fbm(uv + 0.17, 6.0, 3) + 0.12), LAYER == 0);
      let rib = 0.5 + 0.5*sin(uv.x*6.2831853*232.0);
      c *= 1.0 - 0.09*ribs*rib;
      let w = worley(uv, 26.0);
      let pit = ss(0.075, 0.05, w.x)*step(0.8, h21(floor(uv*26.0) + 2.0)); let fine = ss(0.13, 0.08, worley(uv, 120.0).x)*step(0.6, fbm(uv, 11.0, 3));
      c *= 1.0 - 0.3*pit - 0.14*fine;
      let chip = ss(0.72, 0.76, fbm(uv + 0.61, 22.0, 4))*step(0.66, fbm(uv + 0.2, 5.0, 2));
      c = mix(c, vec3f(0.42, 0.42, 0.41), chip*0.35);
      let stain = ss(0.5, 0.78, fbm(uv + 0.31, 6.0, 6));
      c *= 1.0 - 0.18*stain;
      c *= 1.0 - 0.34*joint; c *= 1.0 + 0.07*lip;
      h = 0.55 + 0.1*(grain - 0.5) + 0.08*(mid - 0.5) - 0.3*pit - 0.08*fine - 0.09*ribs*rib - 0.22*joint;
      if (LAYER == 1) { c *= 0.72; }
);

static const char* texgen_wgsl_part2 = CODE(
    } else if (LAYER == 2) {
      let g = vec2f(uv.x*2.0 + 0.5*mod2(floor(uv.y*4.0), 2.0) + 0.17*floor(uv.y*2.0), uv.y*4.0);
      let id = vec2f(mod2(floor(g.x), 2.0), floor(g.y)); let f = fract(g); let e2 = min(f, 1.0 - f)*vec2f(3.0, 1.5);
      let e = min(e2.x, e2.y); let joint = 1.0 - ss(0.005, 0.014, e); let lip = ss(0.012, 0.02, e)*(1.0 - ss(0.02, 0.04, e));
      c = vec3f(0.250, 0.250, 0.248)*(0.83 + 0.12*h21(id + 3.0) + 0.16*(mid - 0.5) + 0.26*(grain - 0.5) + 0.2*(big - 0.4));
      let ribs = step(0.8, h21(id + 43.0))*ss(0.04, 0.07, e)*ss(0.42, 0.55, fbm(uv + 0.4, 5.0, 3) + 0.1); let rib = 0.5 + 0.5*sin(uv.y*6.2831853*220.0);
      c *= 1.0 - 0.08*ribs*rib;
      let warp = 0.05*vec2f(fbm(uv, 14.0, 4), fbm(uv + 0.5, 14.0, 4)); let w = worley(uv + warp, 3.0);
      let crack = (1.0 - ss(0.002, 0.009, w.y - w.x))*ss(0.5, 0.6, fbm(uv + 0.7, 3.0, 3));
      let sp = worley(uv, 20.0);
      let spot = ss(0.1, 0.06, sp.x)*step(0.72, h21(floor(uv*20.0) + 8.0));
      c *= (1.0 - 0.5*joint)*(1.0 - 0.5*crack)*(1.0 - 0.4*spot)*(1.0 + 0.1*lip);
      h = 0.58 + 0.14*(grain - 0.5) + 0.08*(mid - 0.5) - 0.3*joint - 0.3*crack - 0.08*ribs*rib - 0.1*spot;
    } else if (LAYER == 3) {
      let q = uv + 0.11*vec2f(fbm(uv, 4.0, 4), fbm(uv + 0.3, 4.0, 4));
      let fold = fbm(vec2f(q.x, q.y), 5.0, 6); let ridge = 1.0 - abs(fold*2.0 - 1.0);
      let layer = 1.0 - abs(fbm(vec2f(q.x*1.0, q.y), 13.0, 5)*2.0 - 1.0);
      c = vec3f(0.098, 0.101, 0.106)*(0.5 + 0.7*big + 0.4*mid + 0.4*(grain - 0.5));
      c = mix(c, vec3f(0.25, 0.26, 0.27), ss(0.86, 1.0, layer)*0.3 + ss(0.62, 0.78, fbm(uv + 0.4, 20.0, 4))*0.4);
      c *= 0.55 + 0.6*ss(0.25, 0.85, ridge);
      h = 0.45*ridge + 0.35*layer + 0.12*mid + 0.1*grain;
    } else if (LAYER == 4) {
      let wear = ss(0.6, 0.74, fbm(uv, 14.0, 6) + 0.25*(grain - 0.5));
      c = mix(vec3f(0.72, 0.72, 0.7)*(0.85 + 0.3*grain), vec3f(0.22), wear);
      h = 0.6 - 0.25*wear + 0.08*(grain - 0.5);
    } else if (LAYER == 5) {
      let br = fbm(vec2f(uv.x, uv.y*0.06), 180.0, 3);
      c = vec3f(0.6, 0.6, 0.6)*(0.55 + 0.5*br + 0.4*(big - 0.5));
      c = mix(c, vec3f(0.2, 0.12, 0.06), ss(0.55, 0.72, fbm(uv + 0.9, 8.0, 5)));
      h = 0.5 + 0.1*(br - 0.5) + 0.1*(mid - 0.5);
    } else if (LAYER == 6) {
      let warp = fbm(uv, 8.0, 4)*0.14;
      let ridge = 1.0 - abs(fbm(vec2f((uv.x + warp)*1.0, uv.y*0.22), 26.0, 4)*2.0 - 1.0);
      let cr = ss(0.5, 0.95, ridge);
      c = mix(vec3f(0.014, 0.013, 0.012), vec3f(0.082, 0.078, 0.072), cr)*(0.6 + 0.8*mid);
      h = cr*0.8 + 0.2*grain;
    } else {
      let w = worley(uv, 48.0);
      c = vec3f(0.06, 0.045, 0.028)*(0.5 + w.x + 0.6*(big - 0.5));
      c = mix(c, vec3f(0.2, 0.12, 0.02), step(0.66, fbm(uv + 0.3, 40.0, 3))*0.7);
      h = w.x*0.7 + 0.3*grain;
    }
    c = clamp(c, vec3f(0.0), vec3f(1.0));
    textureStore(dst, id_.xy, vec4f(select(1.055*pow(c, vec3f(1.0/2.4)) - 0.055, c*12.92, c <= vec3f(0.0031308)), clamp(h, 0.0, 1.0)));
  }
);

/* Normals from the height in alpha */
static const char* normalgen_wgsl = CODE(
  @group(0) @binding(0) var src: texture_2d<f32>;
  @group(0) @binding(1) var dst: texture_storage_2d<rgba8unorm, write>;
  fn h(p: vec2i) -> f32 { let n = vec2i(textureDimensions(src)); return textureLoad(src, (p + n) % n, 0).a; }
  @compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
    let p = vec2i(id.xy); let k = 1.6*f32(textureDimensions(src).x)/512.0;
    let n = vec2f(h(p - vec2i(1, 0)) - h(p + vec2i(1, 0)), h(p - vec2i(0, 1)) - h(p + vec2i(0, 1)))*k*0.5 + 0.5;
    textureStore(dst, id.xy, vec4f(clamp(n, vec2f(0.0), vec2f(1.0)), 0.0, 1.0));
  }
);

/* The ripple texture: slope in rg, soft noise in b */
static const char* ripplegen_wgsl = CODE(
  @group(0) @binding(1) var dst: texture_storage_2d<rgba8unorm, write>;
  fn H(uv: vec2f) -> f32 { return fbm(uv, 8.0, 4) + 0.35*(1.0 - abs(fbm(uv + 0.37, 16.0, 3)*2.0 - 1.0)); }
  @compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
    let e = 1.0/512.0; let uv = (vec2f(id.xy) + 0.5)*e;
    let g = vec2f(H(uv + vec2f(e, 0.0)) - H(uv - vec2f(e, 0.0)), H(uv + vec2f(0.0, e)) - H(uv - vec2f(0.0, e)));
    textureStore(dst, id.xy, vec4f(clamp(g*14.0 + 0.5, vec2f(0.0), vec2f(1.0)), fbm(uv, 6.0, 5), 1.0));
  }
);

/* One mip level from the previous one; colours are averaged in linear light */
static const char* mip_rgba8_wgsl = CODE(
  @group(0) @binding(1) var dst: texture_storage_2d<rgba8unorm, write>;
);

static const char* mip_rgba16_wgsl = CODE(
  @group(0) @binding(1) var dst: texture_storage_2d<rgba16float, write>;
);

static const char* mip_wgsl = CODE(
  @group(0) @binding(0) var src: texture_2d<f32>;
  override SRGB: bool = false;
  fn at(p: vec2u) -> vec4f { let c = textureLoad(src, min(p, textureDimensions(src) - 1u), 0); if (!SRGB) { return c; } return vec4f(select(pow((c.rgb + 0.055)/1.055, vec3f(2.4)), c.rgb/12.92, c.rgb <= vec3f(0.04045)), c.a); }
  @compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
    if (any(id.xy >= textureDimensions(dst))) { return; }
    let p = id.xy*2u; var c = (at(p) + at(p + vec2u(1u, 0u)) + at(p + vec2u(0u, 1u)) + at(p + 1u))*0.25;
    if (SRGB) { c = vec4f(select(1.055*pow(c.rgb, vec3f(1.0/2.4)) - 0.055, c.rgb*12.92, c.rgb <= vec3f(0.0031308)), c.a); }
    textureStore(dst, id.xy, c);
  }
);

static const char* noise3d_wgsl = CODE(
  @group(0) @binding(1) var dst: texture_storage_3d<rgba8unorm, write>;
  fn wrap(p: vec3f, f: f32) -> vec3f { return p - f*floor(p/f); }
  fn h33(p: vec3f) -> vec3f { let q = vec3u(vec3i(p))*vec3u(1597334673u, 3812015801u, 2798796415u); return vec3f((q.x ^ q.y ^ q.z)*vec3u(1597334673u, 3812015801u, 2798796415u))/4294967295.0; }
  fn worley(q: vec3f, f: f32) -> f32 {
    let p = q*f; let i = floor(p); let x = fract(p); var m = 1.0;
    for (var a = -1; a <= 1; a++) { for (var b = -1; b <= 1; b++) { for (var c = -1; c <= 1; c++) { let g = vec3f(f32(a), f32(b), f32(c)); let d = g + h33(wrap(i + g, f) + 17.0) - x; m = min(m, dot(d, d)); } } }
    return 1.0 - sqrt(m);
  }
  fn corner(i: vec3f, x: vec3f, c: vec3f, f: f32) -> f32 { return dot(h33(wrap(i + c, f) + 5.0)*2.0 - 1.0, x - c); }
  fn grad(q: vec3f, f: f32) -> f32 {
    let p = q*f; let i = floor(p); let x = fract(p); let u = x*x*(3.0 - 2.0*x);
    return mix(mix(mix(corner(i, x, vec3f(0, 0, 0), f), corner(i, x, vec3f(1, 0, 0), f), u.x), mix(corner(i, x, vec3f(0, 1, 0), f), corner(i, x, vec3f(1, 1, 0), f), u.x), u.y),
      mix(mix(corner(i, x, vec3f(0, 0, 1), f), corner(i, x, vec3f(1, 0, 1), f), u.x), mix(corner(i, x, vec3f(0, 1, 1), f), corner(i, x, vec3f(1, 1, 1), f), u.x), u.y), u.z);
  }
  @compute @workgroup_size(4, 4, 4) fn main(@builtin(global_invocation_id) id: vec3u) {
    let p = (vec3f(id) + 0.5)/128.0; let per = 0.5 + 0.55*grad(p, 4.0) + 0.28*grad(p, 8.0) + 0.14*grad(p, 16.0);
    let w2 = worley(p, 8.0); let w3 = worley(p, 16.0); let wf = worley(p, 4.0)*0.625 + w2*0.25 + w3*0.125;
    textureStore(dst, id, vec4f(clamp((per - (wf - 1.0))/(2.0 - wf), 0.0, 1.0), w2, w3, clamp(per, 0.0, 1.0)));
  }
);

/* Clouds: one tile of the sky panorama, ray marched through the 3D noise. They
 * live in view-direction space (mildly flattened), so they keep their shape
 * down to the horizon. tile: origin, panorama size; time, clouds on, steps */
static const char* skygen_wgsl_part1 = CODE(
  struct Sky { tile: vec4f, time: vec4f };
  @group(0) @binding(0) var<uniform> S: Sky;
  @group(0) @binding(1) var dst: texture_storage_2d<rgba16float, write>;
  @group(0) @binding(2) var noise: texture_3d<f32>;
  @group(0) @binding(3) var smp: sampler;
  const OPEN = vec3f(0.202, 0.404, 0.892);
  fn tap(p: vec3f) -> vec4f { return textureSampleLevel(noise, smp, p, 0.0); }
  fn density(p: vec3f, h: f32) -> f32 {
    let q = p*vec3f(0.62, 1.25, 0.62) + vec3f(S.time.x*0.0016, 0.0, S.time.x*0.0007) + vec3f(0.13, 0.0, 0.41);
    var d = tap(q*0.8).r*0.72 + tap(q*0.37 + vec3f(0.37, 0.11, 0.73)).a*0.62 - 0.615 - 0.13*smoothstep(0.4, 1.0, dot(normalize(p), vec3f(0.719, 0.35, -0.6)));
    d *= smoothstep(0.0, 0.1, h)*(1.0 - smoothstep(0.5, 1.0, h));
    if (d <= -0.14) { return 0.0; }
    let e = tap(q*2.9); d -= (1.0 - (e.g*0.65 + e.b*0.35))*0.17; d += (tap(q*7.3).g - 0.6)*0.06;
    return clamp(d*8.5, 0.0, 1.0);
  }
);

static const char* skygen_wgsl_part2 = CODE(
  @compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
    let px = vec2f(id.xy) + S.tile.xy + 0.5; let uv = px/S.tile.zw;
    let az = (uv.x - 0.5)*6.2831853; let el = uv.y*uv.y*1.5707963; let d = vec3f(cos(el)*cos(az), sin(el), cos(el)*sin(az)); let y = max(d.y, 0.0);
    let open = smoothstep(0.3, 0.95, dot(d, OPEN));
    var col = mix(vec3f(0.088, 0.14, 0.212), vec3f(0.072, 0.125, 0.202), smoothstep(0.0, 0.35, y));
    col = mix(col, vec3f(0.31, 0.395, 0.56), open*(0.72 + 0.28*open));
    col = mix(col, vec3f(0.125, 0.225, 0.37), smoothstep(0.35, 1.0, dot(d, vec3f(0.719, 0.35, -0.6))));
    if (S.time.y > 0.5) {
      let steps = i32(S.time.z); let jit = fract(sin(dot(px, vec2f(12.9898, 78.233)))*43758.5453); var T = 1.0; var acc = vec3f(0.0);
      for (var i = 0; i < steps; i++) {
        let h = (f32(i) + 0.3 + 0.4*jit)/f32(steps); let p = d*(1.0 + 0.5*h); let den = density(p, h);
        if (den > 0.01) {
          let up = density(p + vec3f(0.0, 0.09, 0.0), clamp(h + 0.1, 0.0, 1.0)); let to = density(p + OPEN*0.13, clamp(h + 0.2, 0.0, 1.0)); let lit = exp(-(up*1.6 + to*1.4));
          let c = mix(vec3f(0.040, 0.078, 0.128), vec3f(0.105, 0.155, 0.228), lit) + vec3f(0.13, 0.145, 0.17)*open*lit;
          let a = 1.0 - exp(-den*15.0/f32(steps)); acc += T*a*c; T *= 1.0 - a; if (T < 0.02) { break; }
        }
      }
      col = mix(col, col*T + acc, smoothstep(0.0, 0.07, d.y));
    }
    let south = max(dot(normalize(d.xz), vec2f(0.33, 0.944)), 0.0); let ragged = 0.75 + 0.5*tap(vec3f(az*0.6, 0.3, 0.7)).r;
    let a = (y - 0.022)/(0.011*ragged); let b = (y - 0.03)/0.03;
    col = mix(col, vec3f(0.95, 0.66, 0.44), exp(-a*a)*pow(south, 7.0)*0.8*(0.5 + 0.5*tap(vec3f(az*1.7, 0.1, 0.2)).a));
    textureStore(dst, id.xy, vec4f(col + vec3f(0.03, 0.036, 0.042)*exp(-b*b), 1.0));
  }
);

/* -------- light bake: depth from every sky direction and lamp */
static const char* depthonly_wgsl = CODE(
  @group(0) @binding(0) var<uniform> view: View;
  @group(2) @binding(0) var<storage, read> leafClusters: array<LeafCluster>;
  @group(2) @binding(1) var<storage, read> leaves: array<vec4u>;
  @group(2) @binding(2) var<storage, read> leafVisible: array<u32>;
  @group(2) @binding(3) var tLeaf: texture_2d<f32>;
  @group(2) @binding(4) var smp: sampler;
  override FAR_BASE: u32 = 0u;
  fn corner_(id: u32, corner: u32) -> vec4f {
    let c = clusters[id]; if (corner >= (c.triangles & 127u)*3u) { return vec4f(0.0); }
    return view.viewProj*vec4f(fetchPos(c, c.firstVertex + 5u*vertexIndex(c, corner)), 1.0);
  }
  @vertex fn vsCulled(@builtin(vertex_index) i: u32, @builtin(instance_index) slot: u32) -> @builtin(position) vec4f { return corner_(visible[slot], i); }
  @vertex fn vsDirect(@builtin(vertex_index) i: u32, @builtin(instance_index) id: u32) -> @builtin(position) vec4f { return corner_(id, i); }
  struct V { @builtin(position) clip: vec4f, @location(0) uv: vec2f };
  @vertex fn vsLeaf(@builtin(vertex_index) i: u32, @builtin(instance_index) slot: u32) -> V {
    let id = leafVisible[FAR_BASE + slot]; let c = leafClusters[id]; var o: V; if (i/6u >= (c.info & 255u)) { return o; }
    let l = fetchLeaf(c, id*64u + i/6u); let e = FAR_BLADE[i % 6u];
    o.uv = e*0.5 + 0.5; o.clip = view.viewProj*vec4f(l.pos + qrot(l.q, vec3f(e.x, 0.0, e.y)*l.size), 1.0); return o;
  }
  @fragment fn fsLeaf(i: V) { if (textureSampleLevel(tLeaf, smp, vec2f(i.uv.x*0.5, i.uv.y), 1.0).a < 0.5) { discard; } }
);

/* Atlas geometry in 8 bytes per texel: position (3 x 16 bit in a box around the
 * city) and octahedral normal (2 x 8 bit; 0xffff: a leaf, lit from all
 * sides). x = 0 marks an unused texel. */
static const char* bakepos_wgsl = CODE(
  struct V { @builtin(position) clip: vec4f, @location(0) pos: vec3f, @location(1) @interpolate(flat, either) nrm: u32 };
  struct Atlas { size: f32, firstRow: f32, x: f32, y: f32 };
  @group(0) @binding(0) var<uniform> A: Atlas;
  @group(0) @binding(1) var<storage, read> points: array<vec4u>;
  fn octEncode(v: vec3f) -> u32 { let n = v/(abs(v.x) + abs(v.y) + abs(v.z)); var e = n.xy; if (n.z < 0.0) { e = (1.0 - abs(n.yx))*select(vec2f(-1.0), vec2f(1.0), n.xy >= vec2f(0.0)); } let q = vec2u(round((e*0.5 + 0.5)*254.0)); return q.x | (q.y << 8u); }
  @vertex fn vsFace(@builtin(vertex_index) corner: u32, @builtin(instance_index) id: u32) -> V {
    let c = clusters[id]; var o: V; if (corner >= (c.triangles & 127u)*3u) { return o; }
    let v = fetchVertex(c, c.firstVertex + 5u*vertexIndex(c, corner)); if ((v.flags & 3u) != 0u) { return o; }
    o.pos = v.pos; o.nrm = octEncode(v.nrm); o.clip = vec4f(f32(v.light & 0xffffu)/32767.5 - 1.0, 1.0 - f32(v.light >> 16u)/32767.5, 0.0, 1.0); return o;
  }
  @vertex fn vsPoint(@builtin(vertex_index) i: u32) -> V {
    let p = points[i]; let S = u32(A.size); var o: V; o.pos = bitcast<vec3f>(p.xyz); o.nrm = p.w;
    o.clip = vec4f((f32(i % S) + 0.5)/A.size*2.0 - 1.0, 1.0 - (A.firstRow + f32(i/S) + 0.5)/A.size*2.0, 0.0, 1.0); return o;
  }
  @fragment fn fs(i: V) -> @location(0) vec4u { return vec4u(vec3u(clamp((i.pos - vec3f(-130.0, -20.0, -90.0))/220.0, vec3f(0.0001), vec3f(1.0))*65535.0), i.nrm); }
);

/* charts: atlas rectangle, bounding sphere */
static const char* bake_wgsl_part1 = CODE(
  struct Bake { near: mat4x4f, city: mat4x4f, dir: vec4f, pos: vec4f, col: vec4f, axis: vec4f, nearMin: vec4f, nearMax: vec4f };
  @group(0) @binding(0) var<uniform> K: Bake;
  @group(0) @binding(1) var tAtlas: texture_2d<u32>;
  @group(0) @binding(2) var tNear: texture_depth_2d;
  @group(0) @binding(3) var tCity: texture_depth_2d;
  @group(0) @binding(4) var cmp: sampler_comparison;
  @group(0) @binding(5) var<storage, read> charts: array<vec4f>;
  fn octDecode(e: vec2f) -> vec3f { var n = vec3f(e, 1.0 - abs(e.x) - abs(e.y)); let t = max(-n.z, 0.0); n.x -= select(-t, t, n.x >= 0.0); n.y -= select(-t, t, n.y >= 0.0); return normalize(n); }
  struct Texel { pos: vec3f, nrm: vec3f, leaf: bool, used: bool };
  fn texel(at: vec4f) -> Texel {
    let q = textureLoad(tAtlas, vec2i(at.xy), 0); var t: Texel; t.used = q.x != 0u; t.leaf = q.w == 0xffffu;
    t.pos = vec3f(q.xyz)/65535.0*220.0 + vec3f(-130.0, -20.0, -90.0); t.nrm = vec3f(0.0, 1.0, 0.0);
    if (!t.leaf) { t.nrm = octDecode(vec2f(f32(q.w & 255u), f32(q.w >> 8u))/127.0 - 1.0); }
    return t;
  }
  @vertex fn vsAll(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f { return vec4f(f32((i << 1u) & 2u)*2.0 - 1.0, f32(i & 2u)*2.0 - 1.0, 0.0, 1.0); }
  @vertex fn vsChart(@builtin(vertex_index) i: u32, @builtin(instance_index) k: u32) -> @builtin(position) vec4f {
    let r = charts[k*2u]; let s = charts[k*2u + 1u]; if (distance(s.xyz, K.pos.xyz) > s.w + K.pos.w) { return vec4f(0.0); }
    let e = r.xy + r.zw*vec2f(f32(i & 1u), f32(i >> 1u)); return vec4f(e.x*2.0 - 1.0, 1.0 - e.y*2.0, 0.0, 1.0);
  }
);

static const char* bake_wgsl_part2 = CODE(
  @fragment fn fsSky(@builtin(position) at: vec4f) -> @location(0) vec4f {
    let t = texel(at); if (!t.used) { discard; }
    var nd = max(dot(t.nrm, K.dir.xyz), 0.0); if (t.leaf) { nd = 0.3 + 0.4*K.dir.y; }
    if (nd <= 0.0) { discard; }
    let p = vec4f(t.pos + t.nrm*0.035, 1.0); let near = all(t.pos > K.nearMin.xyz) && all(t.pos < K.nearMax.xyz);
    var s: vec4f; if (near) { s = K.near*p; } else { s = K.city*p; }
    let uv = s.xy*vec2f(0.5, -0.5) + 0.5; var vis = 1.0;
    if (all(uv > vec2f(0.0)) && all(uv < vec2f(1.0)) && s.z < 1.0) { if (near) { vis = textureSampleCompareLevel(tNear, cmp, uv, s.z - 0.0012); } else { vis = textureSampleCompareLevel(tCity, cmp, uv, s.z - 0.0012); } }
    return vec4f(0.0, 0.0, 0.0, nd*vis*K.dir.w);
  }
  @fragment fn fsLamp(@builtin(position) at: vec4f) -> @location(0) vec4f {
    let t = texel(at); if (!t.used) { discard; }
    let p = t.pos + t.nrm*0.035; var L = K.pos.xyz - p; let d2 = dot(L, L); let R = K.pos.w; if (d2 > R*R) { discard; }
    L *= inverseSqrt(d2); var nd = max(dot(t.nrm, L), 0.0); if (t.leaf) { nd = 0.6; }
    let cone = smoothstep(K.col.w, max(K.axis.w, K.col.w + 0.01), dot(-L, K.axis.xyz)); if (nd*cone <= 0.0) { discard; }
    let w = clamp(1.0 - d2*d2/(R*R*R*R), 0.0, 1.0); let s = K.near*vec4f(p, 1.0); let q = s.xyz/s.w; let uv = q.xy*vec2f(0.5, -0.5) + 0.5; var vis = 1.0;
    if (s.w > 0.0 && all(uv > vec2f(0.0)) && all(uv < vec2f(1.0)) && q.z < 1.0) { vis = textureSampleCompareLevel(tNear, cmp, uv, q.z - 0.0015*(1.0 - q.z) - 0.0002); }
    return vec4f(K.col.rgb*nd*cone*w*w*vis/(1.0 + d2), 0.0);
  }
);

/* The baked light of vertices and leaves leaves the atlas as one packed word */
static const char* apply_wgsl = CODE(
  struct Atlas { size: f32, firstRow: f32, x: f32, y: f32 };
  @group(0) @binding(0) var<uniform> A: Atlas;
  @group(0) @binding(1) var light: texture_2d<f32>;
  @group(0) @binding(2) var<storage, read_write> data: array<u32>;
  override STRIDE: u32 = 5u; override WORD: u32 = 4u;
  @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) n: vec3u) {
    let i = (g.x + g.y*n.x*64u)*STRIDE; if (i >= arrayLength(&data)) { return; }
    if (STRIDE == 5u && ((data[i + 1u] >> 21u) & 1u) == 0u) { return; }
    let k = data[i + WORD]; let S = u32(A.size); data[i + WORD] = packLight(textureLoad(light, vec2u(k % S, u32(A.firstRow) + k/S), 0));
  }
);
// clang-format on
