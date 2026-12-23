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
#endif

/* -------------------------------------------------------------------------- *
 * WebGPU Example - After the Flood
 *
 * A quiet, partly submerged concrete city at overcast dusk, as a tribute to the
 * 2017 "After the Flood" WebGL 2.0 demo by PlayCanvas and Mozilla. Port of a
 * self-contained WebGL2 page: geometry, textures, clouds, leaves and lighting
 * are all generated in code, only the two leaf silhouettes and the painted
 * signs are stored as images (rasterised by the original's canvas code).
 *
 * Techniques: HDR rendering with 4x MSAA and a reversible tone map, planar
 * water reflections with an oblique near plane, a lightmap with ambient
 * occlusion baked at start-up, hardware PCF sun shadows, alpha-to-coverage
 * foliage, ray-marched clouds from a 3D noise texture (refreshed over several
 * frames), compute-simulated falling leaves, soft fog banks, half-resolution
 * light volumes, bloom and filmic tone mapping.
 *
 * Controls: WASD/arrows walk, mouse look (the pointer is captured while
 * playing; Esc releases it, a click captures it again), Shift faster, 1-9
 * toggle features, F free flight (Q down, E up), M back to the menu.
 * -------------------------------------------------------------------------- */

#define PI_D 3.14159265358979323846
#define TAU_D (2.0 * PI_D)

#define DECK_HEIGHT 0.6 /* paved level, water at y = 0 */
#define MAX_LAMPS 16
#define LIGHTMAP_SIZE 4096u
#define BAKE_SHADOW_SIZE 2048u
#define BAKE_SKY_SAMPLES 112u
#define BAKE_LAMP_SAMPLES 8u
#define BAKE_SAMPLES_PER_FRAME 8u
#define SKY_TILES_X 16u
#define SKY_TILES_Y 8u
#define SKY_CYCLE ((double)(SKY_TILES_X * SKY_TILES_Y) / 60.0)
#define MAX_FALLING 1800u
#define NOISE_SIZE 128u
#define MATERIAL_SIZE 1024u
#define MATERIAL_LAYERS 8u
#define MATERIAL_COUNT 17u
#define RIPPLE_SIZE 512u
#define GROUND_SIZE 256u
#define BLOOM_LEVELS 6u
#define EMITTER_COUNT 8u
#define UNIFORM_ALIGN 256u
#define HINT_SECONDS 7.0
#define TOAST_SECONDS 1.8
#define SECONDS_TO_NS 1e9

#define HDR_FORMAT WGPUTextureFormat_RGBA16Float
#define DEPTH_FORMAT WGPUTextureFormat_Depth24Plus
#define GBUFFER_POS_FORMAT WGPUTextureFormat_RGBA32Float

#define LEAF_TEXTURE_PATH "assets/textures/leaves.png"
#define DECAL_TEXTURE_PATH "assets/textures/decals.png"
/* Fetch buffer size when stat() is unavailable (WebAssembly) */
#define ASSET_BUFFER_SIZE (256u * 1024u)

/* -------------------------------------------------------------------------- *
 * WGSL Shaders (defined at the bottom of the file)
 * -------------------------------------------------------------------------- */

static const char* frame_wgsl;
static const char* globals_wgsl;
static const char* sky_lib_wgsl;
static const char* light_lib_wgsl;
static const char* static_vs_wgsl;
static const char* static_fs_wgsl_part1;
static const char* static_fs_wgsl_part2;
static const char* static_fs_wgsl_part3;
static const char* glass_fs_wgsl;
static const char* decal_fs_wgsl;
static const char* leaf_vs_wgsl;
static const char* leaf_fs_wgsl;
static const char* wire_wgsl;
static const char* fullscreen_wgsl;
static const char* skydome_wgsl;
static const char* water_wgsl;
static const char* depth_wgsl;
static const char* depth_leaf_wgsl;
static const char* bake_gbuffer_wgsl;
static const char* bake_wgsl;
static const char* dilate_wgsl;
static const char* sim_wgsl;
static const char* fog_wgsl;
static const char* beam_wgsl;
static const char* volume_wgsl;
static const char* decode_depth_wgsl;
static const char* decode_depth_ms_wgsl;
static const char* decode_wgsl;
static const char* down_wgsl;
static const char* up_wgsl;
static const char* composite_wgsl;
static const char* mip_wgsl;
static const char* noise3d_wgsl;
static const char* skygen_wgsl_part1;
static const char* skygen_wgsl_part2;
static const char* texgen_lib_wgsl;
static const char* texgen_wgsl_part1;
static const char* texgen_wgsl_part2;
static const char* normalgen_wgsl;
static const char* ripplegen_wgsl;

/* -------------------------------------------------------------------------- *
 * Types
 * -------------------------------------------------------------------------- */

typedef enum material_t {
  MAT_CONC = 0,
  MAT_DARK,
  MAT_PAVING,
  MAT_ROCK,
  MAT_PAINT,
  MAT_BRASS,
  MAT_METAL,
  MAT_BARK,
  MAT_RED,
  MAT_SOIL,
  MAT_LAMP,
  MAT_CITY,
  MAT_ROOF,
  MAT_ISLAND,
  MAT_WHITE,
  MAT_WARM,
  MAT_ASPHALT,
} material_t;

/* Vertex flags: per-vertex light, sky-lit only, triplanar mapping */
enum { VF_PER_VERTEX = 1, VF_FAR = 2, VF_TRIPLANAR = 4 };

typedef enum mesh_id_t {
  MESH_OPAQUE = 0,
  MESH_GLASS,
  MESH_DECAL,
  MESH_WALKER,
  MESH_COUNT,
} mesh_id_t;

typedef struct {
  double x, y, z;
} v3_t;

typedef struct {
  uint32_t s;
} rng_t;

/* Growable array (grown with malloc + copy, realloc is broken in WAjic) */
typedef struct {
  void* data;
  uint32_t count;
  uint32_t capacity;
} array_t;

typedef struct {
  float position[3];
  float normal[3];
  float uv[2];
  float lm[2];
  uint8_t mat[4]; /* material, flags, tint, unused */
} vertex_t;

typedef struct {
  float position_size[4];
  float rotation[4]; /* quaternion */
  float data[4];     /* lightmap uv, colour seed, sway */
} leaf_instance_t;

typedef struct {
  array_t vertices; /* vertex_t */
  array_t indices;  /* uint32_t, drawn */
  array_t rect;     /* uint32_t, rasterised into the lightmap */
  array_t points;   /* uint32_t, per-vertex lightmap texels */
} mesh_t;

/* A lit planar polygon that gets its own lightmap rectangle */
typedef struct {
  uint32_t ids[4];
  double st[4][2];
  double w, h;
  uint32_t x, y, rw, rh;
  uint8_t mesh, n;
} face_t;

typedef struct {
  uint32_t id;
  uint8_t mesh;
} pv_vertex_t;

/* Collision box: centre x/z, half sizes, cos/sin of the yaw, bottom, top */
typedef struct {
  double x, z, hx, hz, c, s, y0, y1;
} collider_t;

typedef struct {
  double p[3];
  double radius;
  double color[3];
  double cone_cos;
  double dir[3];
  double volumetric;
  double soft; /* jitter used to soften the baked shadow */
} lamp_t;

typedef struct {
  mesh_t meshes[MESH_COUNT];
  array_t faces;      /* face_t */
  array_t pv;         /* pv_vertex_t */
  array_t colliders;  /* collider_t */
  array_t leaves;     /* leaf_instance_t */
  array_t wires;      /* float */
  array_t tilt_cells; /* int32_t[2] */
  struct {
    v3_t* p;
    uint32_t (*f)[3];
    uint32_t np, nf;
  } ico[6]; /* unit icospheres per subdivision level, built on demand */
  double tint;
} builder_t;

typedef struct {
  WGPUTexture texture;
  WGPUTextureView view;
} gpu_texture_t;

typedef struct {
  WGPUBuffer vertex;
  WGPUBuffer index;
  WGPUBuffer rect;
  WGPUBuffer points;
  uint32_t index_count;
  uint32_t rect_count;
  uint32_t point_count;
} gpu_mesh_t;

/* std140 layout shared with the WGSL Frame struct */
typedef struct {
  mat4 view_proj;
  mat4 inv_view_proj;
  mat4 shadow_mat;
  vec4 cam;      /* xyz, time */
  vec4 sun_dir;  /* xyz, shadows on */
  vec4 sun_col;  /* rgb, baked lighting on */
  vec4 fog;      /* density, height falloff, fog on, exposure */
  vec4 toggle;   /* reflections, ripples, alpha-to-coverage, clouds */
  vec4 viewport; /* w, h, 1/w, 1/h */
  vec4 misc;     /* sky blend, reflection pass, fade, beam strength */
  vec4 lamp_pos[MAX_LAMPS];
  vec4 lamp_col[MAX_LAMPS];
  vec4 lamp_dir[MAX_LAMPS];
} frame_uniforms_t;

typedef struct {
  mat4 light_vp;
  vec4 dir;    /* sky: direction, weight */
  vec4 l_pos;  /* lamp: position, radius */
  vec4 l_col;  /* lamp: colour, cone cosine */
  vec4 l_axis; /* lamp: axis */
  uint32_t mode[4];
} bake_uniforms_t;

typedef struct {
  float dt;
  float time;
  uint32_t count;
  uint32_t emit_count;
  float ground_rect[4];
  float emit[EMITTER_COUNT][4];
} sim_uniforms_t;

typedef struct {
  uint32_t samples; /* MSAA samples (2x is not available in WebGPU) */
  float refl;       /* reflection resolution scale */
  uint32_t shadow;
  uint32_t sky_width;
  uint32_t sky_steps;
  uint32_t falling;
  float volume;
} quality_t;

typedef enum { QUALITY_DEFAULT, QUALITY_HIGH, QUALITY_ULTRA } quality_level_t;

static const quality_t qualities[3] = {
  {4, 0.5f, 2048, 2048, 24, 600, 0.35f},
  {4, 0.5f, 4096, 4096, 32, 1100, 0.5f},
  {4, 0.75f, 4096, 4096, 44, 1800, 0.5f},
};

static const char* feature_names[9] = {
  "Sun shadows (hardware PCF)",
  "Baked lightmap and AO",
  "Planar reflections",
  "Water ripples",
  "HDR multisampling (MSAA)",
  "Alpha to coverage",
  "Volumetric clouds (3D texture)",
  "GPU leaves (compute)",
  "Fog and light volumes",
};

/* Feature toggles, numbered like the keys that switch them */
enum {
  FEATURE_SHADOWS = 1,
  FEATURE_LIGHTMAP,
  FEATURE_REFLECTIONS,
  FEATURE_RIPPLES,
  FEATURE_MSAA,
  FEATURE_A2C,
  FEATURE_CLOUDS,
  FEATURE_GPU_LEAVES,
  FEATURE_FOG,
  FEATURE_COUNT,
};

typedef enum { MODE_TITLE, MODE_WALK, MODE_FLY, MODE_ENDING } game_mode_t;

typedef enum {
  LOAD_ASSETS,
  LOAD_MATERIALS,
  LOAD_NORMALS,
  LOAD_NOISE,
  LOAD_WORLD,
  LOAD_UPLOAD,
  LOAD_BAKE_GBUFFER,
  LOAD_BAKE_SKY,
  LOAD_BAKE_LAMPS,
  LOAD_FINISH,
  LOAD_DONE,
} load_stage_t;

/* -------------------------------------------------------------------------- *
 * State
 * -------------------------------------------------------------------------- */

static struct {
  wgpu_context_t* wgpu_context;

  struct {
    load_stage_t stage;
    uint32_t step;
    float progress;
    const char* label;
  } loading;

  struct {
    uint8_t* buffer;
    size_t buffer_size;
    const char* paths[2];
    bool is_ready[2];
    bool has_failed;
  } assets;

  builder_t builder; /* released after the upload */
  collider_t* colliders;
  uint32_t collider_count;
  lamp_t lamps[MAX_LAMPS];
  uint32_t lamp_count;
  double emitters[EMITTER_COUNT][4];
  uint32_t emitter_count;

  gpu_mesh_t meshes[MESH_COUNT];
  struct {
    WGPUBuffer leaf_instances;
    WGPUBuffer particles[2]; /* compute ping-pong */
    WGPUBuffer wires;
    WGPUBuffer fog;
    WGPUBuffer water;
    WGPUBuffer blade;
    WGPUBuffer quad;
    WGPUBuffer beam;
    WGPUBuffer frame;
    WGPUBuffer frame_reflection;
    WGPUBuffer model_identity;
    WGPUBuffer model_walker;
    WGPUBuffer materials;
    WGPUBuffer sim;
    WGPUBuffer light_vp; /* dynamic offsets: sun, bake views */
    WGPUBuffer bake;     /* dynamic offsets: bake samples */
    WGPUBuffer gen;      /* dynamic offsets: texture generation */
    WGPUBuffer skygen;
    WGPUBuffer down_params; /* dynamic offsets: bloom levels */
    WGPUBuffer up_params;
  } buffers;
  uint32_t leaf_count;
  uint32_t wire_count;
  uint32_t fog_count;
  uint32_t beam_count;
  uint32_t sim_read;

  struct {
    gpu_texture_t albedo;
    gpu_texture_t albedo_array_srgb_view;
    gpu_texture_t normal;
    gpu_texture_t ripple;
    gpu_texture_t leaf;
    gpu_texture_t decal;
    gpu_texture_t noise3d;
    gpu_texture_t ground;
    gpu_texture_t lightmap;
    gpu_texture_t shadow;
    gpu_texture_t sky[3];
    /* Only used while baking */
    gpu_texture_t gbuffer_pos;
    gpu_texture_t gbuffer_nrm;
    gpu_texture_t bake_acc;
    gpu_texture_t bake_depth;
  } textures;

  struct {
    WGPUSampler sky;
    WGPUSampler repeat_aniso;
    WGPUSampler linear_clamp;
    WGPUSampler leaf;
    WGPUSampler decal;
    WGPUSampler shadow;
    WGPUSampler noise;
    WGPUSampler reflection;
  } samplers;

  struct {
    WGPUBindGroupLayout global;
    WGPUBindGroupLayout model;
    WGPUBindGroupLayout statics;
    WGPUBindGroupLayout decal;
    WGPUBindGroupLayout leaf;
    WGPUBindGroupLayout reflection;
    WGPUBindGroupLayout light_vp;
    WGPUBindGroupLayout bake;
    WGPUBindGroupLayout dilate;
    WGPUBindGroupLayout sim;
    WGPUBindGroupLayout post_depth;
    WGPUBindGroupLayout decode[2];
    WGPUBindGroupLayout down;
    WGPUBindGroupLayout composite;
    WGPUBindGroupLayout skygen;
    WGPUBindGroupLayout gen;
    WGPUBindGroupLayout normalgen;
    WGPUBindGroupLayout mip;
  } layouts;

  /* [0]: single sample, [1]: multisampled */
  struct {
    WGPURenderPipeline statics[2];
    WGPURenderPipeline glass[2];
    WGPURenderPipeline statics_reflection;
    WGPURenderPipeline glass_reflection;
    WGPURenderPipeline leaf[2];
    WGPURenderPipeline leaf_a2c;
    WGPURenderPipeline falling[2];
    WGPURenderPipeline falling_a2c;
    WGPURenderPipeline wire[2];
    WGPURenderPipeline wire_a2c;
    WGPURenderPipeline water[2];
    WGPURenderPipeline sky[2];
    WGPURenderPipeline decal[2];
    WGPURenderPipeline depth;
    WGPURenderPipeline depth_leaf;
    WGPURenderPipeline bake_surface;
    WGPURenderPipeline bake_point;
    WGPURenderPipeline bake_leaf;
    WGPURenderPipeline bake;
    WGPURenderPipeline dilate;
    WGPUComputePipeline sim;
    WGPURenderPipeline fog;
    WGPURenderPipeline beam;
    WGPURenderPipeline decode[2];
    WGPURenderPipeline volume;
    WGPURenderPipeline down;
    WGPURenderPipeline up;
    WGPURenderPipeline composite;
    WGPURenderPipeline skygen;
    WGPURenderPipeline noise3d;
    WGPURenderPipeline texgen;
    WGPURenderPipeline normalgen;
    WGPURenderPipeline ripplegen;
    WGPURenderPipeline mip;
  } pipelines;

  struct {
    WGPUBindGroup global[3][2]; /* [sky rotation][main, reflection] */
    WGPUBindGroup model[2];     /* identity, walker */
    WGPUBindGroup statics[2];
    WGPUBindGroup decal;
    WGPUBindGroup leaf;
    WGPUBindGroup water;
    WGPUBindGroup light_vp;
    WGPUBindGroup bake;
    WGPUBindGroup dilate;
    WGPUBindGroup sim[2];
    WGPUBindGroup post_depth;
    WGPUBindGroup decode[2];
    WGPUBindGroup down[BLOOM_LEVELS];
    WGPUBindGroup up[BLOOM_LEVELS];
    WGPUBindGroup composite;
    WGPUBindGroup skygen;
    WGPUBindGroup gen;
    WGPUBindGroup normalgen;
  } bind_groups;

  /* Everything whose size depends on the window or the quality level */
  struct {
    uint32_t width, height;
    uint32_t refl_width, refl_height;
    uint32_t vol_width, vol_height;
    gpu_texture_t ms_color;
    gpu_texture_t ms_depth;
    gpu_texture_t depth;
    gpu_texture_t resolve;
    gpu_texture_t depth_copy;
    gpu_texture_t scene;
    gpu_texture_t reflection;
    /* mip chain so the rippled lookup can be filtered */
    WGPUTextureView refl_mips[16];
    WGPUBindGroup refl_mip_groups[16];
    uint32_t refl_mip_count;
    gpu_texture_t reflection_depth;
    gpu_texture_t volume;
    gpu_texture_t bloom[BLOOM_LEVELS];
    uint32_t bloom_width[BLOOM_LEVELS];
    uint32_t bloom_height[BLOOM_LEVELS];
  } targets;

  /* The sky panorama is refreshed one tile per frame into a hidden texture */
  struct {
    uint32_t width, height;
    uint32_t tile;
    uint32_t rotation; /* sky[rotation] is the oldest panorama */
    float blend;
    double time;
    double next_time;
    WGPUTextureView level0[3];
    WGPUTextureView mip_views[3][16];
    WGPUBindGroup mip_groups[3][16];
    uint32_t mip_count;
    bool needs_refresh;
  } sky;

  quality_level_t quality;
  bool quality_changed;
  bool on[FEATURE_COUNT];
  mat4 shadow_mat;
  bool shadow_dirty;

  struct {
    game_mode_t mode;
    double demo_time;
    double end_time;
    double sim_time;
    uint64_t last_ns;
    bool is_end_shown;
    double end_alpha;
    double end_from[6];
    double hint_until;
    double toast_until;
    double toast_alpha;
    double hint_alpha;
    char toast[96];
  } game;

  struct {
    double x, y, z, eye_y, yaw, pitch;
  } player;

  struct {
    double x, y, z, fx, fy, fz, fov, fade, beam;
  } cam;

  camera_t camera;

  struct {
    uint8_t keys[KEY_NUM];
    float last_x, last_y;
    bool is_looking;  /* last_x/y belong to an ongoing look */
    bool is_captured; /* native: cursor hidden and locked to the window */
    bool was_down;    /* left button at the previous event */
  } input;
} state = {
  .quality      = QUALITY_ULTRA,
  .on           = {false, true, true, true, true, true, true, true, true, true},
  .assets.paths = {LEAF_TEXTURE_PATH, DECAL_TEXTURE_PATH},
};

/* -------------------------------------------------------------------------- *
 * Math, seeded random numbers and value noise (bit-compatible with the
 * original, so the generated city is the same)
 * -------------------------------------------------------------------------- */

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
  return t * t * (3.0 - 2.0 * t);
}

static v3_t v3(double x, double y, double z)
{
  return (v3_t){x, y, z};
}

static v3_t v3_add(v3_t a, v3_t b)
{
  return v3(a.x + b.x, a.y + b.y, a.z + b.z);
}

static v3_t v3_sub(v3_t a, v3_t b)
{
  return v3(a.x - b.x, a.y - b.y, a.z - b.z);
}

static v3_t v3_mul(v3_t a, double s)
{
  return v3(a.x * s, a.y * s, a.z * s);
}

static double v3_dot(v3_t a, v3_t b)
{
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

static v3_t v3_cross(v3_t a, v3_t b)
{
  return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z,
            a.x * b.y - a.y * b.x);
}

/* V8's Math.hypot (scaled Kahan sum), so that thresholds and sort orders match
 * the original exactly. volatile keeps -ffast-math from removing the
 * compensation. */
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

static double hypot2(double x, double z)
{
  return hypot_js((const double[2]){x, z}, 2);
}

static double v3_len(v3_t a)
{
  return hypot_js((const double[3]){a.x, a.y, a.z}, 3);
}

static v3_t v3_norm(v3_t a)
{
  double l = v3_len(a);
  if (l == 0.0) {
    l = 1.0;
  }
  return v3(a.x / l, a.y / l, a.z / l);
}

/* mulberry32 */
static double rng_next(rng_t* r)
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
  double a = 0.5, s = 0.0;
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
 * Geometry builder
 * -------------------------------------------------------------------------- */

static void* checked_malloc(size_t size)
{
  void* ptr = malloc(size);
  if (!ptr) {
    fprintf(stderr, "after_the_flood: out of memory (%zu bytes)\n", size);
    exit(EXIT_FAILURE);
  }
  return ptr;
}

/* Appends n elements and returns a pointer to the first of them */
static void* array_add(array_t* a, size_t elem_size, uint32_t n)
{
  if (a->count + n > a->capacity) {
    uint32_t capacity = a->capacity ? a->capacity * 2u : 1024u;
    while (capacity < a->count + n) {
      capacity *= 2u;
    }
    void* data = checked_malloc(capacity * elem_size);
    if (a->count) {
      memcpy(data, a->data, a->count * elem_size);
    }
    free(a->data);
    a->data     = data;
    a->capacity = capacity;
  }
  void* result = (uint8_t*)a->data + a->count * elem_size;
  a->count += n;
  return result;
}

static void array_free(array_t* a)
{
  free(a->data);
  memset(a, 0, sizeof(*a));
}

static void push_u32(array_t* a, uint32_t v)
{
  *(uint32_t*)array_add(a, sizeof(uint32_t), 1) = v;
}

static uint32_t mesh_vert(builder_t* b, mesh_id_t mesh, v3_t p, v3_t n,
                          double u, double v, material_t mat, int flags,
                          double tint)
{
  array_t* verts    = &b->meshes[mesh].vertices;
  const uint32_t id = verts->count;
  vertex_t* out     = (vertex_t*)array_add(verts, sizeof(vertex_t), 1);
  *out              = (vertex_t){
    .position = {(float)p.x, (float)p.y, (float)p.z},
    .normal   = {(float)n.x, (float)n.y, (float)n.z},
    .uv       = {(float)u, (float)v},
    .mat
    = {(uint8_t)mat, (uint8_t)flags, (uint8_t)floor(tint * 255.0 + 0.5), 0},
  };
  return id;
}

static void push_pv(builder_t* b, mesh_id_t mesh, uint32_t id)
{
  *(pv_vertex_t*)array_add(&b->pv, sizeof(pv_vertex_t), 1)
    = (pv_vertex_t){.id = id, .mesh = (uint8_t)mesh};
}

static void collide_yaw(builder_t* b, double x0, double x1, double z0,
                        double z1, double y0, double y1, double yaw)
{
  *(collider_t*)array_add(&b->colliders, sizeof(collider_t), 1) = (collider_t){
    .x  = (x0 + x1) / 2.0,
    .z  = (z0 + z1) / 2.0,
    .hx = (x1 - x0) / 2.0,
    .hz = (z1 - z0) / 2.0,
    .c  = cos(yaw),
    .s  = sin(yaw),
    .y0 = y0,
    .y1 = y1,
  };
}

static void collide(builder_t* b, double x0, double x1, double z0, double z1,
                    double y0, double y1)
{
  collide_yaw(b, x0, x1, z0, z1, y0, y1, 0.0);
}

typedef struct {
  mesh_id_t mesh;
  bool is_far; /* lit by the sky only */
  bool no_lm;  /* no lightmap rectangle */
  bool has_tint;
  double tint;
  const double (*uv)[2];
  double lm_scale;
} poly_opt_t;

/* Planar convex polygon (counter-clockwise from the front) */
static void poly(builder_t* b, const v3_t* pts, uint32_t n, material_t mat,
                 poly_opt_t o)
{
  const v3_t normal
    = v3_norm(v3_cross(v3_sub(pts[1], pts[0]), v3_sub(pts[n - 1], pts[0])));
  const v3_t tangent   = v3_norm(v3_sub(pts[1], pts[0]));
  const v3_t bitangent = v3_cross(normal, tangent);
  const int flags      = o.is_far ? VF_FAR : 0;
  const double tint    = o.has_tint ? o.tint : b->tint;

  double u0 = 1e9, u1 = -1e9, v0 = 1e9, v1 = -1e9;
  double st[4][2];
  for (uint32_t i = 0; i < n; ++i) {
    const double u = v3_dot(pts[i], tangent), v = v3_dot(pts[i], bitangent);
    u0       = fmin(u0, u);
    u1       = fmax(u1, u);
    v0       = fmin(v0, v);
    v1       = fmax(v1, v);
    st[i][0] = u;
    st[i][1] = v;
  }

  uint32_t ids[4];
  for (uint32_t i = 0; i < n; ++i) {
    ids[i] = mesh_vert(b, o.mesh, pts[i], normal, o.uv ? o.uv[i][0] : st[i][0],
                       o.uv ? o.uv[i][1] : st[i][1], mat, flags, tint);
  }
  mesh_t* mesh   = &b->meshes[o.mesh];
  const bool lit = !o.is_far && !o.no_lm;
  for (uint32_t i = 1; i + 1 < n; ++i) {
    push_u32(&mesh->indices, ids[0]);
    push_u32(&mesh->indices, ids[i]);
    push_u32(&mesh->indices, ids[i + 1]);
    if (lit) {
      push_u32(&mesh->rect, ids[0]);
      push_u32(&mesh->rect, ids[i]);
      push_u32(&mesh->rect, ids[i + 1]);
    }
  }
  if (lit) {
    const double scale = o.lm_scale != 0.0 ? o.lm_scale : 1.0;
    face_t* f          = (face_t*)array_add(&b->faces, sizeof(face_t), 1);
    *f                 = (face_t){
      .w    = (u1 - u0) * scale,
      .h    = (v1 - v0) * scale,
      .mesh = (uint8_t)o.mesh,
      .n    = (uint8_t)n,
    };
    const double du = (u1 - u0) != 0.0 ? (u1 - u0) : 1.0;
    const double dv = (v1 - v0) != 0.0 ? (v1 - v0) : 1.0;
    for (uint32_t i = 0; i < n; ++i) {
      f->ids[i]   = ids[i];
      f->st[i][0] = (st[i][0] - u0) / du;
      f->st[i][1] = (st[i][1] - v0) / dv;
    }
  }
}

/* Yaw, pitch, roll rotation applied as roll, then pitch, then yaw */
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
  double x = v.x, y = v.y, z = v.z, a, c;
  a = r->cr * x - r->sr * y;
  c = r->sr * x + r->cr * y;
  x = a;
  y = c;
  a = r->cp * y - r->sp * z;
  c = r->sp * y + r->cp * z;
  y = a;
  z = c;
  a = r->cy * x + r->sy * z;
  c = -r->sy * x + r->cy * z;
  x = a;
  z = c;
  return v3(x, y, z);
}

typedef struct {
  bool has_rot;
  double rot[3]; /* yaw, pitch, roll */
  bool has_top;
  material_t top;
  const char* skip; /* faces to leave out, "" or NULL: automatic */
  bool solid;       /* obox(): adds a collider */
  bool no_solid;    /* box(): omit the collider */
  mesh_id_t mesh;
  bool is_far;
  bool no_lm;
  bool has_tint;
  double tint;
  double top_scale; /* lightmap scale of the top face */
} box_opt_t;

typedef struct {
  v3_t c, size;
  rot_t rot;
  bool has_rot;
} box_frame_t;

static v3_t box_corner(const box_frame_t* f, double x, double y, double z)
{
  v3_t local
    = v3(x * f->size.x / 2.0, y * f->size.y / 2.0, z * f->size.z / 2.0);
  return v3_add(f->c, f->has_rot ? rot_apply(&f->rot, local) : local);
}

/* Tilted beams and slabs block walking wherever their volume is at body height
 * over the deck. */
static void collide_tilted(builder_t* b, const box_frame_t* f)
{
  const v3_t o  = box_corner(f, -1, -1, -1);
  const v3_t ex = v3_sub(box_corner(f, 1, -1, -1), o);
  const v3_t ey = v3_sub(box_corner(f, -1, 1, -1), o);
  const v3_t ez = v3_sub(box_corner(f, -1, -1, 1), o);
  const int nx  = (int)fmax(1.0, ceil(v3_len(ex) / 0.25));
  const int ny  = (int)fmax(1.0, ceil(v3_len(ey) / 0.25));
  const int nz  = (int)fmax(1.0, ceil(v3_len(ez) / 0.25));
  for (int i = 0; i <= nx; ++i) {
    for (int j = 0; j <= ny; ++j) {
      for (int k = 0; k <= nz; ++k) {
        const v3_t p = v3_add(v3_add(v3_add(o, v3_mul(ex, (double)i / nx)),
                                     v3_mul(ey, (double)j / ny)),
                              v3_mul(ez, (double)k / nz));
        if (p.y < 1.05 || p.y > 2.4) {
          continue;
        }
        const int32_t key[2]
          = {(int32_t)floor(p.x / 0.3 + 0.5), (int32_t)floor(p.z / 0.3 + 0.5)};
        const int32_t* cells = (const int32_t*)b->tilt_cells.data;
        bool is_known        = false;
        for (uint32_t c = 0; c < b->tilt_cells.count && !is_known; ++c) {
          is_known = cells[c * 2] == key[0] && cells[c * 2 + 1] == key[1];
        }
        if (is_known) {
          continue;
        }
        memcpy(array_add(&b->tilt_cells, sizeof(key), 1), key, sizeof(key));
        /* an obstacle, never a floor */
        collide(b, p.x - 0.16, p.x + 0.16, p.z - 0.16, p.z + 0.16, p.y - 0.2,
                99.0);
      }
    }
  }
}

/* Box from centre and size */
static void obox(builder_t* b, v3_t c, v3_t size, material_t mat, box_opt_t o)
{
  box_frame_t f = {.c = c, .size = size, .has_rot = o.has_rot};
  if (o.has_rot) {
    f.rot = rotator(o.rot[0], o.rot[1], o.rot[2]);
  }
  static const struct {
    const char* key;
    int8_t p[4][3];
  } faces[6] = {
    {"px", {{1, -1, 1}, {1, -1, -1}, {1, 1, -1}, {1, 1, 1}}},
    {"nx", {{-1, -1, -1}, {-1, -1, 1}, {-1, 1, 1}, {-1, 1, -1}}},
    {"py", {{-1, 1, 1}, {1, 1, 1}, {1, 1, -1}, {-1, 1, -1}}},
    {"ny", {{-1, -1, -1}, {1, -1, -1}, {1, -1, 1}, {-1, -1, 1}}},
    {"pz", {{-1, -1, 1}, {1, -1, 1}, {1, 1, 1}, {-1, 1, 1}}},
    {"nz", {{1, -1, -1}, {-1, -1, -1}, {-1, 1, -1}, {1, 1, -1}}},
  };
  const char* skip = (o.skip && *o.skip) ?
                       o.skip :
                       (c.y - size.y / 2.0 <= 0.05 && !o.has_rot ? "ny" : "");
  const material_t top = o.has_top ? o.top : mat;
  for (uint32_t i = 0; i < 6; ++i) {
    if (*skip && strstr(skip, faces[i].key)) {
      continue;
    }
    v3_t pts[4];
    for (uint32_t k = 0; k < 4; ++k) {
      pts[k]
        = box_corner(&f, faces[i].p[k][0], faces[i].p[k][1], faces[i].p[k][2]);
    }
    const bool is_top = i == 2;
    poly(b, pts, 4, is_top ? top : mat,
         (poly_opt_t){
           .mesh     = o.mesh,
           .is_far   = o.is_far,
           .no_lm    = o.no_lm,
           .has_tint = o.has_tint,
           .tint     = o.tint,
           .lm_scale = (is_top && o.top_scale != 0.0) ? o.top_scale : 0.0,
         });
  }
  if (o.has_rot && (o.rot[1] != 0.0 || o.rot[2] != 0.0) && !o.is_far) {
    collide_tilted(b, &f);
  }
  if (o.solid) {
    const double yaw = o.has_rot ? o.rot[0] : 0.0;
    collide_yaw(b, c.x - size.x / 2.0, c.x + size.x / 2.0, c.z - size.z / 2.0,
                c.z + size.z / 2.0, c.y - size.y / 2.0, c.y + size.y / 2.0,
                yaw);
  }
}

/* Axis-aligned box from bounds, solid unless no_solid is set */
static void box(builder_t* b, double x0, double x1, double y0, double y1,
                double z0, double z1, material_t mat, box_opt_t o)
{
  o.solid = !o.no_solid;
  obox(b, v3((x0 + x1) / 2.0, (y0 + y1) / 2.0, (z0 + z1) / 2.0),
       v3(x1 - x0, y1 - y0, z1 - z0), mat, o);
}

/* Frustum-like plinth from bottom and top rectangles {x0, x1, z0, z1} */
static void frustum(builder_t* b, const double bottom[4], double y0,
                    const double top[4], double y1, material_t mat,
                    poly_opt_t o)
{
  const v3_t lo[4]
    = {v3(bottom[0], y0, bottom[3]), v3(bottom[1], y0, bottom[3]),
       v3(bottom[1], y0, bottom[2]), v3(bottom[0], y0, bottom[2])};
  const v3_t hi[4] = {v3(top[0], y1, top[3]), v3(top[1], y1, top[3]),
                      v3(top[1], y1, top[2]), v3(top[0], y1, top[2])};
  for (uint32_t i = 0; i < 4; ++i) {
    const uint32_t j   = (i + 1) % 4;
    const v3_t side[4] = {lo[i], lo[j], hi[j], hi[i]};
    poly(b, side, 4, mat, o);
  }
  poly(b, hi, 4, mat, o);
}

#define TUBE_MAX_POINTS 8
#define TUBE_MAX_SIDES 20

typedef struct {
  mesh_id_t mesh;
  bool is_far;
  bool no_tri; /* no triplanar mapping */
  bool no_cap;
  bool has_tint;
  double tint;
} tube_opt_t;

/* Swept circle along a polyline, lit per vertex */
static void tube(builder_t* b, const v3_t* pts, const double* radii, uint32_t n,
                 uint32_t sides, material_t mat, tube_opt_t o)
{
  const int flags
    = (o.is_far ? VF_FAR : VF_PER_VERTEX) | (o.no_tri ? 0 : VF_TRIPLANAR);
  const double tint = o.has_tint ? o.tint : b->tint;
  ASSERT(n <= TUBE_MAX_POINTS && sides <= TUBE_MAX_SIDES);
  uint32_t rings[TUBE_MAX_POINTS][TUBE_MAX_SIDES + 1];
  v3_t prev_n   = {0};
  bool has_prev = false;
  double length = 0.0;
  for (uint32_t i = 0; i < n; ++i) {
    const v3_t d
      = v3_norm(v3_sub(pts[i + 1 < n ? i + 1 : n - 1], pts[i > 0 ? i - 1 : 0]));
    v3_t nrm       = has_prev ?
                       v3_sub(prev_n, v3_mul(d, v3_dot(prev_n, d))) :
                       v3_cross(d, fabs(d.y) < 0.9 ? v3(0, 1, 0) : v3(1, 0, 0));
    nrm            = v3_norm(nrm);
    prev_n         = nrm;
    has_prev       = true;
    const v3_t bin = v3_cross(d, nrm);
    if (i) {
      length += v3_len(v3_sub(pts[i], pts[i - 1]));
    }
    for (uint32_t s = 0; s <= sides; ++s) {
      const double a    = (double)s / sides * TAU_D;
      const v3_t r      = v3_add(v3_mul(nrm, cos(a)), v3_mul(bin, sin(a)));
      const uint32_t id = mesh_vert(
        b, o.mesh, v3_add(pts[i], v3_mul(r, radii[i])), r,
        (double)s / sides * TAU_D * radii[0], length, mat, flags, tint);
      if (!o.is_far) {
        push_pv(b, o.mesh, id);
      }
      rings[i][s] = id;
    }
  }
  array_t* indices = &b->meshes[o.mesh].indices;
  for (uint32_t i = 0; i + 1 < n; ++i) {
    for (uint32_t s = 0; s < sides; ++s) {
      const uint32_t a0 = rings[i][s], a1 = rings[i][s + 1],
                     a2 = rings[i + 1][s + 1], a3 = rings[i + 1][s];
      push_u32(indices, a0);
      push_u32(indices, a1);
      push_u32(indices, a2);
      push_u32(indices, a0);
      push_u32(indices, a2);
      push_u32(indices, a3);
    }
  }
  if (!o.no_cap) {
    const uint32_t last = n - 1;
    const v3_t nrm      = v3_norm(v3_sub(pts[last], pts[last - 1]));
    const uint32_t centre
      = mesh_vert(b, o.mesh, pts[last], nrm, 0, length, mat, flags, tint);
    if (!o.is_far) {
      push_pv(b, o.mesh, centre);
    }
    for (uint32_t s = 0; s < sides; ++s) {
      push_u32(indices, rings[last][s]);
      push_u32(indices, rings[last][s + 1]);
      push_u32(indices, centre);
    }
  }
}

static void cyl(builder_t* b, double x, double z, double y0, double y1,
                double r0, double r1, material_t mat, uint32_t sides,
                tube_opt_t o)
{
  const v3_t pts[2]     = {v3(x, y0, z), v3(x, y1, z)};
  const double radii[2] = {r0, r1};
  o.no_tri              = true;
  tube(b, pts, radii, 2, sides, mat, o);
}

/* Unit icosphere with the requested subdivision level */
static void build_icosphere(builder_t* b, int detail)
{
  if (b->ico[detail].p) {
    return;
  }
  const double t           = (1.0 + sqrt(5.0)) / 2.0;
  const double base[12][3] = {
    {-1, t, 0},  {1, t, 0},  {-1, -t, 0}, {1, -t, 0}, {0, -1, t},  {0, 1, t},
    {0, -1, -t}, {0, 1, -t}, {t, 0, -1},  {t, 0, 1},  {-t, 0, -1}, {-t, 0, 1},
  };
  static const uint32_t base_faces[20][3] = {
    {0, 11, 5}, {0, 5, 1},  {0, 1, 7},   {0, 7, 10}, {0, 10, 11},
    {1, 5, 9},  {5, 11, 4}, {11, 10, 2}, {10, 7, 6}, {7, 1, 8},
    {3, 9, 4},  {3, 4, 2},  {3, 2, 6},   {3, 6, 8},  {3, 8, 9},
    {4, 9, 5},  {2, 4, 11}, {6, 2, 10},  {8, 6, 7},  {9, 8, 1},
  };
  uint32_t nf_final = 20;
  for (int d = 0; d < detail; ++d) {
    nf_final *= 4;
  }
  const uint32_t np_final = nf_final / 2 + 2;
  v3_t* p                 = (v3_t*)checked_malloc(np_final * sizeof(v3_t));
  uint32_t (*f)[3]        = checked_malloc(nf_final * sizeof(*f));
  uint32_t (*next)[3]     = checked_malloc(nf_final * sizeof(*next));
  uint32_t np = 12, nf = 20;
  for (uint32_t i = 0; i < 12; ++i) {
    p[i] = v3_norm(v3(base[i][0], base[i][1], base[i][2]));
  }
  memcpy(f, base_faces, sizeof(base_faces));

  for (int d = 0; d < detail; ++d) {
    /* midpoint cache: open addressing on the edge's vertex pair */
    uint32_t size = 64;
    while (size < nf * 4) {
      size *= 2;
    }
    struct {
      uint64_t key;
      uint32_t id;
    }* cache = checked_malloc(size * sizeof(*cache));
    memset(cache, 0, size * sizeof(*cache));
    uint32_t nn = 0;
    for (uint32_t i = 0; i < nf; ++i) {
      const uint32_t a = f[i][0], bb = f[i][1], c = f[i][2];
      const uint32_t edges[3][2] = {{a, bb}, {bb, c}, {c, a}};
      uint32_t m[3];
      for (uint32_t e = 0; e < 3; ++e) {
        const uint32_t u = edges[e][0], v = edges[e][1];
        const uint64_t key
          = (u < v ? (uint64_t)u << 32 | v : (uint64_t)v << 32 | u) + 1u;
        uint32_t slot
          = (uint32_t)((key * 0x9E3779B97F4A7C15ull) >> 40) & (size - 1);
        while (cache[slot].key && cache[slot].key != key) {
          slot = (slot + 1) & (size - 1);
        }
        if (!cache[slot].key) {
          cache[slot].key = key;
          cache[slot].id  = np;
          p[np++]         = v3_norm(v3_add(p[u], p[v]));
        }
        m[e] = cache[slot].id;
      }
      const uint32_t tris[4][3] = {
        {a, m[0], m[2]}, {bb, m[1], m[0]}, {c, m[2], m[1]}, {m[0], m[1], m[2]}};
      memcpy(next[nn], tris, sizeof(tris));
      nn += 4;
    }
    free(cache);
    uint32_t (*tmp)[3] = f;
    f                  = next;
    next               = tmp;
    nf                 = nn;
  }
  free(next);
  b->ico[detail].p  = p;
  b->ico[detail].f  = f;
  b->ico[detail].np = np;
  b->ico[detail].nf = nf;
}

/* Displaced icosphere */
static void rock(builder_t* b, v3_t c, v3_t radii, double seed, material_t mat,
                 int detail, mesh_id_t mesh, bool is_far)
{
  build_icosphere(b, detail);
  const v3_t* unit  = b->ico[detail].p;
  const uint32_t np = b->ico[detail].np, nf = b->ico[detail].nf;
  const double s = seed * 17.31;
  /* fracture planes cut flat faces into the lumpy base shape */
  rng_t rr = {(uint32_t)floor(fabs(seed) * 1000.0) + 3u};
  v3_t plane_n[13];
  double plane_d[13];
  for (uint32_t i = 0; i < 13; ++i) {
    const double x = rng_next(&rr) - 0.5;
    const double y = rng_next(&rr) - 0.5;
    const double z = rng_next(&rr) - 0.5;
    plane_n[i]     = v3_norm(v3(x, y, z));
    plane_d[i]     = 0.6 + rng_next(&rr) * 0.32;
  }

  v3_t* pos = (v3_t*)checked_malloc(np * sizeof(v3_t) * 2);
  v3_t* nrm = pos + np;
  for (uint32_t i = 0; i < np; ++i) {
    const v3_t p = unit[i];
    double k     = 0.62 + 0.75 * fbm3(p.x * 1.6 + s, p.y * 1.6, p.z * 1.6, 3);
    const double ridge
      = fabs(noise3(p.x * 2.7 + s, p.y * 2.7, p.z * 2.7) - 0.5);
    k += 0.22 * ridge;
    v3_t q = v3_mul(p, k);
    for (uint32_t j = 0; j < 13; ++j) {
      const double e = v3_dot(q, plane_n[j]) - plane_d[j];
      if (e > 0) {
        q = v3_sub(q, v3_mul(plane_n[j], e * 0.94));
      }
    }
    const double rough
      = 1.0 + 0.11 * (fbm3(p.x * 7 + s, p.y * 7, p.z * 7, 3) - 0.5);
    pos[i] = v3(c.x + q.x * radii.x * rough * 1.12,
                c.y + q.y * radii.y * rough * 1.12,
                c.z + q.z * radii.z * rough * 1.12);
    nrm[i] = v3(0, 0, 0);
  }
  uint32_t (*f)[3] = b->ico[detail].f;
  for (uint32_t i = 0; i < nf; ++i) {
    const v3_t n = v3_cross(v3_sub(pos[f[i][1]], pos[f[i][0]]),
                            v3_sub(pos[f[i][2]], pos[f[i][0]]));
    for (uint32_t k = 0; k < 3; ++k) {
      nrm[f[i][k]] = v3_add(nrm[f[i][k]], n);
    }
  }
  const int flags = (is_far ? VF_FAR : VF_PER_VERTEX) | VF_TRIPLANAR;
  uint32_t first  = b->meshes[mesh].vertices.count;
  for (uint32_t i = 0; i < np; ++i) {
    const uint32_t id
      = mesh_vert(b, mesh, pos[i], v3_norm(nrm[i]), 0, 0, mat, flags, b->tint);
    if (!is_far) {
      push_pv(b, mesh, id);
    }
  }
  uint32_t* idx
    = (uint32_t*)array_add(&b->meshes[mesh].indices, sizeof(uint32_t), nf * 3);
  for (uint32_t i = 0; i < nf * 3; ++i) {
    idx[i] = first + f[i / 3][i % 3];
  }
  free(pos);
}

static void leaf(builder_t* b, v3_t p, double size, double yaw, double tilt_x,
                 double tilt_z, double seed, double sway)
{
  /* quaternion = yaw * tilt */
  const double cy = cos(yaw / 2), sy = sin(yaw / 2);
  const double cx = cos(tilt_x / 2), sx = sin(tilt_x / 2);
  const double cz = cos(tilt_z / 2), sz = sin(tilt_z / 2);
  const double tx = sx * cz, ty = -sx * sz, tz = cx * sz, tw = cx * cz;
  *(leaf_instance_t*)array_add(&b->leaves, sizeof(leaf_instance_t), 1)
    = (leaf_instance_t){
      .position_size = {(float)p.x, (float)p.y, (float)p.z, (float)size},
      .rotation      = {(float)(cy * tx + sy * tz), (float)(cy * ty + sy * tw),
                        (float)(cy * tz - sy * tx), (float)(cy * tw - sy * ty)},
      .data          = {0, 0, (float)seed, (float)sway},
  };
}

typedef struct {
  uint32_t seed;
  double height;
  double radius;
  uint32_t leaves;
  double spread; /* 0: default 0.34 */
  double lean[2];
  uint32_t depth; /* 0: default 4 */
} tree_opt_t;

typedef struct {
  v3_t p;
  double w;
} tip_t;

typedef struct {
  builder_t* b;
  rng_t r;
  array_t tips; /* tip_t */
  double height;
  double spread;
  uint32_t max_depth;
} tree_ctx_t;

static void push_tip(tree_ctx_t* t, v3_t p, double w)
{
  *(tip_t*)array_add(&t->tips, sizeof(tip_t), 1) = (tip_t){p, w};
}

static v3_t tree_jitter(tree_ctx_t* t)
{
  const double x = rng_next(&t->r) - 0.5;
  const double y = rng_next(&t->r) - 0.5;
  const double z = rng_next(&t->r) - 0.5;
  return v3(x, y, z);
}

/* fine curved side shoots give the crown its density */
static void tree_twig(tree_ctx_t* t, v3_t p, v3_t parent, double rad)
{
  const v3_t d = v3_norm(
    v3_add(v3_add(v3_mul(v3_norm(tree_jitter(t)), 1.0), v3_mul(parent, 0.5)),
           v3(0, 0.15, 0)));
  const double len = 0.22 + rng_next(&t->r) * 0.5;
  const v3_t m     = v3_add(p, v3_mul(d, len * 0.55));
  const v3_t e     = v3_add(
    m, v3_mul(v3_norm(v3_add(v3_add(d, tree_jitter(t)), v3(0, 0.3, 0))),
              len * 0.45));
  const v3_t pts[3]     = {p, m, e};
  const double radii[3] = {fmax(rad, 0.012), fmax(rad * 0.7, 0.01), 0.007};
  tube(t->b, pts, radii, 3, 3, MAT_BARK, (tube_opt_t){.no_cap = true});
  push_tip(t, e, 1.0);
}

static void tree_branch(tree_ctx_t* t, v3_t p, v3_t dir, double len, double rad,
                        uint32_t depth)
{
  const uint32_t segs = depth == 0 ? 6 :
                        depth == 1 ? 7 :
                        depth == 2 ? 6 :
                        depth == 3 ? 5 :
                                     4;
  const double taper  = depth == t->max_depth ? 0.8 : 0.48;
  v3_t pts[TUBE_MAX_POINTS];
  double radii[TUBE_MAX_POINTS];
  pts[0]   = p;
  radii[0] = depth == 0 ? rad * 1.45 : rad;
  /* each limb bends steadily one way (an arc), with a little random kink */
  const v3_t bend = v3_norm(tree_jitter(t));
  v3_t d = dir, q = p;
  for (uint32_t i = 1; i <= segs; ++i) {
    const v3_t jit = tree_jitter(t);
    d = v3_norm(v3_add(v3_add(v3_add(d, v3_mul(bend, depth == 0 ? 0.04 : 0.2)),
                              v3_mul(jit, depth == 0 ? 0.1 : 0.22)),
                       v3(0, depth < 2 ? 0.11 : 0.05, 0)));
    q = v3_add(q, v3_mul(d, len / segs));
    pts[i]   = q;
    radii[i] = fmax(rad * (1.0 - taper * i / segs), 0.008);
  }
  const uint32_t sides = depth == 0 ? 14 :
                         depth == 1 ? 9 :
                         depth == 2 ? 6 :
                         depth == 3 ? 4 :
                                      3;
  tube(t->b, pts, radii, segs + 1, sides, MAT_BARK,
       (tube_opt_t){.no_cap = true});
  if (depth >= 2) {
    for (uint32_t i = 1; i <= segs; ++i) {
      push_tip(t, pts[i], depth == t->max_depth ? 1.0 : 0.5);
      if (rng_next(&t->r) < 0.6) {
        tree_twig(t, pts[i], d, fmax(0.005, radii[i] * 0.55));
      }
    }
  }
  if (depth >= t->max_depth) {
    return;
  }
  const uint32_t kids = depth == 0 ? 4 : depth < 3 ? 3 : 2;
  const double base   = rng_next(&t->r) * TAU_D;
  for (uint32_t k = 0; k < kids; ++k) {
    const double az
      = base + (double)k / kids * TAU_D + (rng_next(&t->r) - 0.5) * 0.9;
    const double elev = depth == 0 ? 0.35 + rng_next(&t->r) * 0.75 :
                                     -0.15 + rng_next(&t->r) * 0.85;
    const v3_t out    = v3(cos(az) * cos(elev), sin(elev), sin(az) * cos(elev));
    const v3_t cd     = v3_norm(v3_add(v3_mul(out, 1.0), v3_mul(d, 0.45)));
    const uint32_t at = depth == 0 ? segs - (k % 3) : segs;
    const double child_len = (depth == 0 ? t->height * t->spread : len * 0.7)
                             * (0.8 + rng_next(&t->r) * 0.4);
    tree_branch(t, pts[at], cd, child_len,
                radii[at] * (depth == 0 ? 0.74 : 0.84), depth + 1);
  }
  if (depth >= 1 && depth < t->max_depth - 1) {
    const double az = rng_next(&t->r) * TAU_D;
    const double up = 0.25 + rng_next(&t->r) * 0.3;
    tree_branch(t, pts[segs >> 1], v3_norm(v3(cos(az), up, sin(az))), len * 0.6,
                radii[segs >> 1] * 0.55, depth + 2);
  }
}

/* Recursive branching tree, returns the canopy for the falling leaf emitters */
static void tree(builder_t* b, double x, double y, double z, tree_opt_t o,
                 double canopy[4])
{
  tree_ctx_t t = {
    .b         = b,
    .r         = {o.seed},
    .height    = o.height,
    .spread    = o.spread > 0 ? o.spread : 0.34,
    .max_depth = o.depth ? o.depth : 4,
  };
  tree_branch(&t, v3(x, y - 0.2, z), v3_norm(v3(o.lean[0], 1, o.lean[1])),
              o.height * 0.36, o.radius, 0);
  const tip_t* tips  = (const tip_t*)t.tips.data;
  const uint32_t tip = t.tips.count;
  double c[3]        = {0, 0, 0};
  double max_r       = 0;
  for (uint32_t i = 0; i < tip; ++i) {
    c[0] += tips[i].p.x / tip;
    c[1] += tips[i].p.y / tip;
    c[2] += tips[i].p.z / tip;
  }
  for (uint32_t i = 0; i < tip; ++i) {
    const double dx = tips[i].p.x - c[0], dz = tips[i].p.z - c[2];
    max_r = fmax(max_r, hypot2(dx, dz));
  }
  const uint32_t n = o.leaves;
  uint32_t placed = 0, guard = 0;
  while (placed < n && guard++ < n * 4) {
    const tip_t* tp = &tips[(uint32_t)(rng_next(&t.r) * tip)];
    if (rng_next(&t.r) > tp->w) {
      continue;
    }
    /* leaves hang in clumps around twig points */
    const uint32_t clump = 3 + (uint32_t)(rng_next(&t.r) * 6);
    const double ox      = (rng_next(&t.r) - 0.5) * 0.5;
    const double oy      = (rng_next(&t.r) - 0.6) * 0.4;
    const double oz      = (rng_next(&t.r) - 0.5) * 0.5;
    const v3_t centre    = v3_add(tp->p, v3(ox, oy, oz));
    for (uint32_t i = 0; i < clump && placed < n; ++i, ++placed) {
      const double lx    = (rng_next(&t.r) - 0.5) * 0.42;
      const double ly    = (rng_next(&t.r) - 0.5) * 0.22;
      const double lz    = (rng_next(&t.r) - 0.5) * 0.42;
      const double size  = 0.075 + rng_next(&t.r) * 0.055;
      const double yaw   = rng_next(&t.r) * TAU_D;
      const double tiltx = (rng_next(&t.r) - 0.5) * 1.5;
      const double tiltz = (rng_next(&t.r) - 0.5) * 1.5;
      const double seed  = rng_next(&t.r);
      leaf(b, v3_add(centre, v3(lx, ly, lz)), size, yaw, tiltx, tiltz, seed, 1);
    }
  }
  collide(b, x - o.radius * 1.3, x + o.radius * 1.3, z - o.radius * 1.3,
          z + o.radius * 1.3, y, y + 3);
  canopy[0] = c[0];
  canopy[1] = c[1];
  canopy[2] = c[2];
  canopy[3] = max_r * 0.7;
  array_free(&t.tips);
}

static void bush(builder_t* b, double x, double y, double z, double size,
                 uint32_t seed, uint32_t leaves)
{
  rng_t r = {seed};
  rock(b, v3(x, y - 0.12, z), v3(size * 0.45, size * 0.22, size * 0.45), seed,
       MAT_SOIL, 2, MESH_OPAQUE, false);
  for (uint32_t i = 0; i < 70; ++i) {
    const double az  = rng_next(&r) * TAU_D;
    const double el  = 0.15 + rng_next(&r) * 1.3;
    const double len = size * (0.45 + rng_next(&r) * 0.6);
    const v3_t mid
      = v3(x + cos(az) * cos(el) * len * 0.6, y + sin(el) * len * 0.6,
           z + sin(az) * cos(el) * len * 0.6);
    const double az2 = az + 0.5 * (rng_next(&r) - 0.5) * 2;
    const v3_t end   = v3(x + cos(az2) * cos(el) * len, y + sin(el) * len * 1.1,
                          z + sin(az + 0.3) * cos(el) * len);
    const v3_t pts[3]     = {v3(x, y - 0.05, z), mid, end};
    const double radii[3] = {0.014, 0.007, 0.002};
    tube(b, pts, radii, 3, 3, MAT_BARK, (tube_opt_t){.no_cap = true});
  }
  for (uint32_t i = 0; i < leaves; ++i) {
    const double az  = rng_next(&r) * TAU_D;
    const double el  = rng_next(&r) * 1.4;
    const double len = size * (0.25 + sqrt(rng_next(&r)) * 0.75);
    const v3_t p     = v3(x + cos(az) * cos(el) * len, y + sin(el) * len * 0.85,
                          z + sin(az) * cos(el) * len);
    const double s   = 0.035 + rng_next(&r) * 0.025;
    const double yaw = rng_next(&r) * TAU_D;
    const double tiltx = (rng_next(&r) - 0.5) * 2;
    const double tiltz = (rng_next(&r) - 0.5) * 2;
    const double lseed = rng_next(&r) * 0.999;
    leaf(b, p, s, yaw, tiltx, tiltz, lseed, 0.4);
  }
}

/* Sagging cable as screen-space widened ribbon segments */
static void wire(builder_t* b, v3_t a, v3_t c, double sag)
{
  const double radius = 0.012;
  enum { SEGS = 28 };
  v3_t pts[SEGS + 1];
  for (int i = 0; i <= SEGS; ++i) {
    const double t = (double)i / SEGS;
    pts[i] = v3(lerpd(a.x, c.x, t), lerpd(a.y, c.y, t) - sag * 4 * t * (1 - t),
                lerpd(a.z, c.z, t));
  }
  for (int i = 0; i < SEGS; ++i) {
    const v3_t d = v3_norm(v3_sub(pts[i + 1], pts[i]));
    const v3_t p = pts[i], q = pts[i + 1];
    const v3_t ends[6]    = {p, q, q, p, q, p};
    const double sides[6] = {-1, -1, 1, -1, 1, 1};
    float* out            = (float*)array_add(&b->wires, sizeof(float), 6 * 8);
    for (int k = 0; k < 6; ++k, out += 8) {
      out[0] = (float)ends[k].x;
      out[1] = (float)ends[k].y;
      out[2] = (float)ends[k].z;
      out[3] = (float)d.x;
      out[4] = (float)d.y;
      out[5] = (float)d.z;
      out[6] = (float)sides[k];
      out[7] = (float)radius;
    }
  }
}

typedef struct {
  double h;
  uint32_t i;
} face_order_t;

static int compare_face_order(const void* a, const void* b)
{
  const face_order_t* fa = (const face_order_t*)a;
  const face_order_t* fb = (const face_order_t*)b;
  if (fa->h != fb->h) {
    return fa->h > fb->h ? -1 : 1;
  }
  return fa->i < fb->i ? -1 : (fa->i > fb->i ? 1 : 0);
}

/* Shelf-pack every lit face into an S x S atlas; vertex and leaf texels go in
 * rows at the bottom. */
static void pack_lightmap(builder_t* b, uint32_t S)
{
  face_t* faces        = (face_t*)b->faces.data;
  const uint32_t n     = b->faces.count;
  const uint32_t extra = b->pv.count + b->leaves.count;
  const uint32_t rows  = (extra + S - 1) / S + 1;
  const uint32_t avail = S - rows;

  double area         = 0;
  face_order_t* order = (face_order_t*)checked_malloc(n * sizeof(*order));
  for (uint32_t i = 0; i < n; ++i) {
    area += fmax(faces[i].w, 0.05) * fmax(faces[i].h, 0.05);
    order[i] = (face_order_t){faces[i].h, i};
  }
  qsort(order, n, sizeof(*order), compare_face_order);

  double density = sqrt((double)S * avail * 0.85 / area);
  bool ok        = false;
  while (!ok) {
    uint32_t x = 1, y = 1, shelf = 0;
    ok = true;
    for (uint32_t i = 0; i < n; ++i) {
      face_t* f        = &faces[order[i].i];
      const uint32_t w = (uint32_t)fmin(S - 4, fmax(2, ceil(f->w * density)));
      const uint32_t h = (uint32_t)fmin(512, fmax(2, ceil(f->h * density)));
      if (x + w + 1 > S) {
        x = 1;
        y += shelf + 2;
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
      x += w + 2;
      shelf = MAX(shelf, h);
    }
  }
  free(order);

  for (uint32_t i = 0; i < n; ++i) {
    const face_t* f = &faces[i];
    vertex_t* v     = (vertex_t*)b->meshes[f->mesh].vertices.data;
    for (uint32_t k = 0; k < f->n; ++k) {
      v[f->ids[k]].lm[0]
        = (float)((f->x + 0.25 + f->st[k][0] * (f->rw - 0.5)) / S);
      v[f->ids[k]].lm[1]
        = (float)((f->y + 0.25 + f->st[k][1] * (f->rh - 0.5)) / S);
    }
  }

  uint32_t k            = 0;
  const pv_vertex_t* pv = (const pv_vertex_t*)b->pv.data;
  for (uint32_t i = 0; i < b->pv.count; ++i, ++k) {
    vertex_t* v       = (vertex_t*)b->meshes[pv[i].mesh].vertices.data;
    v[pv[i].id].lm[0] = (float)((k % S + 0.5) / S);
    v[pv[i].id].lm[1] = (float)((avail + k / S + 0.5) / S);
    push_u32(&b->meshes[pv[i].mesh].points, pv[i].id);
  }
  leaf_instance_t* leaves = (leaf_instance_t*)b->leaves.data;
  for (uint32_t i = 0; i < b->leaves.count; ++i, ++k) {
    leaves[i].data[0] = (float)((k % S + 0.5) / S);
    leaves[i].data[1] = (float)((avail + k / S + 0.5) / S);
  }
}

/* -------------------------------------------------------------------------- *
 * World layout (metres; -z is north, water at y = 0)
 * -------------------------------------------------------------------------- */

#define G_Y DECK_HEIGHT

static const double BOOTH[3]      = {-37.2, 0.5, -11.2};
static const double LIGHTHOUSE[3] = {-235.0, 0.0, -38.0};
static const double SPAWN[3]      = {0.2, DECK_HEIGHT, 4.2};
static const double WALK_RECT[4]  = {-44, -36, 76, 66}; /* x, z, w, d */

static v3_t warm(double k)
{
  return v3(1.0 * k, 0.6 * k, 0.28 * k);
}

static v3_t pale(double k)
{
  return v3(0.78 * k, 0.86 * k, 1.0 * k);
}

static void add_lamp(v3_t p, double radius, v3_t color, double cone_cos,
                     v3_t dir, double volumetric)
{
  if (state.lamp_count >= MAX_LAMPS) {
    return;
  }
  const v3_t d                    = v3_norm(dir);
  state.lamps[state.lamp_count++] = (lamp_t){
    .p          = {p.x, p.y, p.z},
    .radius     = radius,
    .color      = {color.x, color.y, color.z},
    .cone_cos   = cone_cos,
    .dir        = {d.x, d.y, d.z},
    .volumetric = volumetric,
    .soft       = 0.16,
  };
}

static void street_lamp(builder_t* b, double x, double z, double h, double ax,
                        double az, v3_t color, double radius)
{
  const v3_t pts[4]     = {v3(x, G_Y - 0.1, z), v3(x, h - 0.2, z),
                           v3(x + ax * 0.45, h + 0.12, z + az * 0.45),
                           v3(x + ax * 1.05, h + 0.05, z + az * 1.05)};
  const double radii[4] = {0.09, 0.06, 0.05, 0.045};
  tube(b, pts, radii, 4, 8, MAT_METAL, (tube_opt_t){.no_tri = true});
  obox(b, v3(x + ax * 1.2, h, z + az * 1.2), v3(0.42, 0.14, 0.42), MAT_METAL,
       (box_opt_t){.skip = "ny", .no_lm = true});
  const double cx = x + ax * 1.2, cz = z + az * 1.2, y = h - 0.07;
  const v3_t lens[4]
    = {v3(cx - 0.17, y, cz - 0.17), v3(cx + 0.17, y, cz - 0.17),
       v3(cx + 0.17, y, cz + 0.17), v3(cx - 0.17, y, cz + 0.17)};
  poly(b, lens, 4, MAT_LAMP, (poly_opt_t){.is_far = true});
  collide(b, x - 0.14, x + 0.14, z - 0.14, z + 0.14, G_Y, G_Y + 3);
  add_lamp(v3(cx, h - 0.25, cz), radius, color, 0.1, v3(0, -1, 0), 0.8);
}

static void wall_light(builder_t* b, double x, double y, double z, double nx,
                       double nz, v3_t color, double radius)
{
  obox(b, v3(x + nx * 0.08, y, z + nz * 0.08),
       v3(nz != 0 ? 0.5 : 0.16, 0.18, nx != 0 ? 0.5 : 0.16), MAT_METAL,
       (box_opt_t){.no_lm = true});
  obox(b, v3(x + nx * 0.1, y - 0.11, z + nz * 0.1),
       v3(nz != 0 ? 0.36 : 0.1, 0.05, nx != 0 ? 0.36 : 0.1), MAT_LAMP,
       (box_opt_t){.is_far = true});
  add_lamp(v3(x + nx * 0.3, y - 0.22, z + nz * 0.3), radius, color, -0.1,
           v3(nx * 0.25, -1, nz * 0.25), 0.55);
}

static void ground_light(builder_t* b, double x, double z, v3_t color, v3_t dir,
                         double radius)
{
  cyl(b, x, z, G_Y, G_Y + 0.14, 0.14, 0.12, MAT_METAL, 8,
      (tube_opt_t){.is_far = true});
  cyl(b, x, z, G_Y + 0.141, G_Y + 0.16, 0.085, 0.02, MAT_LAMP, 8,
      (tube_opt_t){.is_far = true});
  add_lamp(v3(x, G_Y + 0.35, z), radius, color, 0.35, dir, 0.22);
}

static void bollard(builder_t* b, double x, double z)
{
  cyl(b, x, z, G_Y, G_Y + 0.82, 0.065, 0.065, MAT_BRASS, 12, (tube_opt_t){0});
  cyl(b, x, z, G_Y + 0.82, G_Y + 0.92, 0.085, 0.06, MAT_BRASS, 12,
      (tube_opt_t){0});
  collide(b, x - 0.09, x + 0.09, z - 0.09, z + 0.09, G_Y, G_Y + 1);
}

static void bench(builder_t* b, double x, double z, double yaw)
{
  obox(b, v3(x, G_Y + 0.44, z), v3(1.8, 0.1, 0.55), MAT_DARK,
       (box_opt_t){.has_rot = true, .rot = {yaw, 0, 0}});
  for (int i = 0; i < 2; ++i) {
    const double s = i ? 0.65 : -0.65;
    obox(b, v3(x + cos(yaw) * s, G_Y + 0.2, z - sin(yaw) * s),
         v3(0.16, 0.4, 0.5), MAT_CONC,
         (box_opt_t){.has_rot = true, .rot = {yaw, 0, 0}, .skip = "ny"});
  }
  collide_yaw(b, x - 0.9, x + 0.9, z - 0.3, z + 0.3, G_Y, G_Y + 0.5, yaw);
}

/* Round tree pit: soil disc and a ring of curved pavers */
static void tree_pit(builder_t* b, double x, double z, double R)
{
  const int N    = 22;
  const double y = G_Y + 0.012, g = 0.012;
#define PIT(ang, r, h) v3(x + cos(ang) * (r), (h), z - sin(ang) * (r))
  for (int i = 0; i < N; ++i) {
    const double a = (double)i / N * TAU_D, c = (double)(i + 1) / N * TAU_D;
    const v3_t soil[4] = {PIT(a, R * 0.3, y), PIT(a, R * 0.62, y + 0.004),
                          PIT(c, R * 0.62, y + 0.004), PIT(c, R * 0.3, y)};
    poly(b, soil, 4, MAT_SOIL, (poly_opt_t){0});
    const v3_t paver[4] = {PIT(a + g, R * 0.65, y), PIT(a + g, R, y),
                           PIT(c - g, R, y), PIT(c - g, R * 0.65, y)};
    poly(b, paver, 4, MAT_DARK,
         (poly_opt_t){.has_tint = true, .tint = 0.62 + 0.12 * hash3(i, 3, 1)});
  }
#undef PIT
}

/* Vertical steel glazing bars in front of a glass wall facing +x */
static void mullions_x(builder_t* b, double x, double z0, double z1, double y0,
                       double y1, double dz, double dy)
{
  const box_opt_t o = {.no_solid = true, .skip = "nx"};
  for (double z = z0; z <= z1 + 1e-3; z += dz) {
    box(b, x, x + 0.09, y0, y1, z - 0.035, z + 0.035, MAT_METAL, o);
  }
  for (double y = y0; y <= y1 + 1e-3; y += dy) {
    box(b, x, x + 0.13, y - 0.04, y + 0.04, z0, z1, MAT_METAL, o);
  }
}

static void glass_quad_x(builder_t* b, double x, double z0, double z1,
                         double y0, double y1)
{
  const v3_t q[4]
    = {v3(x, y0, z1), v3(x, y0, z0), v3(x, y1, z0), v3(x, y1, z1)};
  poly(b, q, 4, MAT_CONC,
       (poly_opt_t){.mesh = MESH_GLASS, .has_tint = true, .tint = 0.3});
}

static void slab(builder_t* b, double x0, double x1, double z0, double z1,
                 material_t top, double y1, double top_scale)
{
  box(b, x0, x1, -0.7, y1, z0, z1, MAT_CONC,
      (box_opt_t){.has_top   = true,
                  .top       = top,
                  .has_tint  = true,
                  .tint      = 0.5,
                  .top_scale = top_scale});
}

static void paint(builder_t* b, double x0, double x1, double z0, double z1)
{
  const double y = G_Y + 0.006;
  const v3_t q[4]
    = {v3(x0, y, z0), v3(x0, y, z1), v3(x1, y, z1), v3(x1, y, z0)};
  poly(b, q, 4, MAT_PAINT, (poly_opt_t){.has_tint = true, .tint = 0.5});
}

static void build_ground(builder_t* b)
{
  const box_opt_t none = {0};
  slab(b, -19, -3.5, -5.5, 24, MAT_PAVING, G_Y, 1); /* west plaza */
  slab(b, 3.5, 24, -5.5, 24, MAT_PAVING, G_Y, 1);   /* east plaza */
  slab(b, -3.5, 3.5, -5.5, 6, MAT_ASPHALT, G_Y, 1); /* the old road */
  /* Zebra crossing from pavement to pavement: the stripes run along the road */
  for (double x = -3.15; x < 3; x += 0.95) {
    paint(b, x, x + 0.5, -2.3, 1.5);
  }
  for (int i = 0; i < 2; ++i) { /* kerbs */
    const double x = i ? 3.5 : -3.62;
    box(b, x, x + 0.12, G_Y, G_Y + 0.09, -5.5, 6, MAT_CONC,
        (box_opt_t){.has_tint = true, .tint = 0.75});
  }

  for (int i = 0; i < 2; ++i) {
    for (int k = 0; k < 2; ++k) {
      bollard(b, i ? 3.95 : -3.95, k ? 2.4 : -3.2);
    }
  }
  bollard(b, 4.0, 7.2);
  bollard(b, 4.0, 10.2);
  bollard(b, 5.6, -5.0);
  bollard(b, -5.4, 18.6);

  /* ledges, stepped blocks and pit pillars */
  box(b, 4.0, 5.3, G_Y, G_Y + 0.95, -2.3, -1.0, MAT_CONC, none);
  box(b, 5.7, 6.9, G_Y, G_Y + 0.55, -3.6, -2.4, MAT_CONC, none);
  box(b, 4.3, 9.4, G_Y, G_Y + 0.34, -5.5, -4.7, MAT_CONC, none);
  box(b, 7.6, 8.6, G_Y, G_Y + 0.72, -2.0, -0.9, MAT_CONC, none);
  box(b, -9.5, -5.0, G_Y, G_Y + 0.5, -5.5, -4.8, MAT_CONC, none);
  box(b, 1.5, 2.6, -0.7, 1.5, 7.2, 8.3, MAT_CONC, none);
  box(b, 2.4, 3.3, -0.7, 0.95, 9.0, 9.9, MAT_CONC, none);
  box(b, -3.3, -2.5, -0.7, 0.8, 6.4, 7.2, MAT_CONC, none);
  /* steps up to a doorway in the east wall, railed at the sides */
  for (int i = 0; i < 3; ++i) {
    box(b, 19.4 + i * 0.5, 22.4, G_Y, G_Y + 0.2 * (i + 1), 1.6, 4.4, MAT_CONC,
        (box_opt_t){.has_top = true, .top = MAT_PAVING});
  }
  const box_opt_t detail
    = {.no_solid = true, .no_lm = true, .is_far = true, .skip = "px"};
  for (int i = 0; i < 2; ++i) {
    const double z = i ? 4.38 : 1.62;
    for (int k = 0; k < 3; ++k) {
      const double x = k == 0 ? 20.5 : (k == 1 ? 21.4 : 22.3);
      cyl(b, x, z, G_Y + 0.6, G_Y + 1.6, 0.03, 0.03, MAT_METAL, 6,
          (tube_opt_t){0});
    }
    box(b, 20.45, 22.4, G_Y + 1.57, G_Y + 1.64, z - 0.03, z + 0.03, MAT_METAL,
        (box_opt_t){.no_solid = true, .no_lm = true, .is_far = true});
    collide(b, 20.45, 22.4, z - 0.04, z + 0.04, G_Y + 0.6, G_Y + 1.65);
  }
  box(b, 22.3, 22.4, G_Y + 0.6, G_Y + 2.95, 2.35, 3.65, MAT_DARK,
      (box_opt_t){.no_solid = true, .skip = "px"}); /* door frame */
  box(b, 22.27, 22.3, G_Y + 0.6, G_Y + 2.8, 2.5, 3.5, MAT_METAL, detail);
  box(b, 22.22, 22.27, G_Y + 1.6, G_Y + 1.66, 2.6, 2.78, MAT_BRASS, detail);

  /* parapets along the south edge and the pit */
  box(b, -19, -3.5, G_Y, G_Y + 0.95, 23.5, 24, MAT_CONC, none);
  box(b, 3.5, 24, G_Y, G_Y + 0.95, 23.5, 24, MAT_CONC, none);

  /* footbridge, north walkway, frames terrace and east terrace */
  box(b, 19, 21.6, 0.28, G_Y, -17, -5.5, MAT_DARK,
      (box_opt_t){.has_top = true, .top = MAT_PAVING});
  for (int i = 0; i < 2; ++i) {
    const double x = i ? 21.6 : 18.86;
    box(b, x, x + 0.14, G_Y, G_Y + 0.56, -16.9, -5.6, MAT_DARK, none);
  }
  slab(b, -4, 24, -20, -17, MAT_PAVING, G_Y, 1);
  slab(b, 18, 26, -30, -20, MAT_PAVING, G_Y, 1);
  slab(b, -18, -4, -30, -17, MAT_PAVING, G_Y, 1);
  for (double x = -3; x < 17.5; x += 2.6) {
    bollard(b, x, -17.25);
  }

  /* stepping-block causeway to the booth island */
  static const double path[6][2]
    = {{-17.2, -19.6}, {-21.4, -18.4}, {-25.2, -16.4},
       {-28.8, -14.2}, {-32.2, -12.2}, {-34.6, -11.4}};
  int k = 0;
  for (int i = 0; i < 5; ++i) {
    const double ax = path[i][0], az = path[i][1];
    const double bx = path[i + 1][0], bz = path[i + 1][1];
    const double len = hypot2(bx - ax, bz - az);
    const int n      = (int)fmax(1.0, floor(len / 2.1 + 0.5));
    const double yaw = atan2(-(bz - az), bx - ax);
    for (int j = 0; j < n; ++j, ++k) {
      const double t = (j + 0.5) / n;
      const double x = lerpd(ax, bx, t), z = lerpd(az, bz, t);
      const double y = G_Y - 0.06 - 0.05 * (k % 3);
      obox(b, v3(x, (y - 0.5) / 2, z), v3(len / n - 0.07, y + 0.5, 2.0),
           MAT_CONC,
           (box_opt_t){.has_top = true,
                       .top     = MAT_PAVING,
                       .has_rot = true,
                       .rot     = {yaw, 0, 0},
                       .skip    = "ny"});
      collide_yaw(b, x - len / n / 2 - 0.25, x + len / n / 2 + 0.25, z - 1.05,
                  z + 1.05, -0.5, y, yaw);
    }
  }
  /* booth island gets a finer lightmap */
  slab(b, -40.2, -33.6, -14.6, -7.8, MAT_PAVING, 0.5, 5);
}

static void red_box(builder_t* b, double x, double y, double z, double w,
                    double h, double d, box_opt_t o)
{
  obox(b, v3(BOOTH[0] + x, BOOTH[1] + y, BOOTH[2] + z), v3(w, h, d), MAT_RED,
       o);
}

/* A part of the booth's side walls, rotated into place */
static void booth_bar(builder_t* b, int side, const rot_t* R, double x,
                      double y, double z, double w, double h, double d)
{
  const v3_t c = rot_apply(R, v3(x, 0, z));
  red_box(b, c.x, y, c.z, (side % 2) ? d : w, h, (side % 2) ? w : d,
          (box_opt_t){0});
}

static void build_booth(builder_t* b)
{
  const double bx = BOOTH[0], y0 = BOOTH[1], bz = BOOTH[2];
  const box_opt_t none = {0};
  red_box(b, 0, 0.08, 0, 1.12, 0.16, 1.12, (box_opt_t){.skip = "ny"});
  for (int i = 0; i < 2; ++i) {
    for (int k = 0; k < 2; ++k) {
      red_box(b, i ? 0.47 : -0.47, 1.3, k ? 0.47 : -0.47, 0.12, 2.3, 0.12,
              none);
    }
  }
  red_box(b, 0, 2.45, 0, 1.08, 0.3, 1.08, none);
  red_box(b, 0, 2.62, 0, 1.16, 0.05, 1.16, none); /* cornice lip */
  red_box(b, 0, 2.68, 0, 0.98, 0.09, 0.98, none);
  /* domed roof in curved steps */
  static const double dome[5][2]
    = {{0.47, 2.72}, {0.43, 2.82}, {0.34, 2.9}, {0.2, 2.96}, {0.04, 2.99}};
  for (int i = 0; i < 4; ++i) {
    const double a = dome[i][0], y = dome[i][1];
    const double c = dome[i + 1][0], t = dome[i + 1][1];
    const double lo[4] = {bx - a, bx + a, bz - a, bz + a};
    const double hi[4] = {bx - c, bx + c, bz - c, bz + c};
    frustum(b, lo, y0 + y, hi, y0 + t, MAT_RED, (poly_opt_t){0});
  }
  /* handset on its cradle, cable and door handle */
  const box_opt_t dark = {.has_tint = true, .tint = 0.02};
  red_box(b, -0.2, 1.5, -0.27, 0.07, 0.3, 0.07, dark);
  red_box(b, -0.2, 1.36, -0.25, 0.1, 0.08, 0.1, dark);
  red_box(b, -0.2, 1.64, -0.25, 0.1, 0.08, 0.1, dark);
  const v3_t cable[3]
    = {v3(bx - 0.2, y0 + 1.32, bz - 0.25), v3(bx - 0.12, y0 + 1.0, bz - 0.2),
       v3(bx - 0.18, y0 + 1.2, bz - 0.34)};
  const double cable_r[3] = {0.012, 0.012, 0.012};
  tube(b, cable, cable_r, 3, 4, MAT_DARK, (tube_opt_t){.no_tri = true});
  obox(b, v3(bx + 0.54, y0 + 1.3, bz + 0.26), v3(0.04, 0.22, 0.04), MAT_BRASS,
       none);
  for (int side = 0; side < 4; ++side) {
    const rot_t R = rotator(side * PI_D / 2, 0, 0);
    /* lower panel with raised moulding */
    booth_bar(b, side, &R, 0, 0.55, 0.48, 0.84, 0.78, 0.04);
    booth_bar(b, side, &R, 0, 0.3, 0.505, 0.62, 0.035, 0.025);
    booth_bar(b, side, &R, 0, 0.8, 0.505, 0.62, 0.035, 0.025);
    booth_bar(b, side, &R, -0.29, 0.55, 0.505, 0.035, 0.535, 0.025);
    booth_bar(b, side, &R, 0.29, 0.55, 0.505, 0.035, 0.535, 0.025);
    /* crown badge */
    static const double crown[4][4] = {{0, 2.585, 0.14, 0.018},
                                       {-0.05, 2.61, 0.022, 0.035},
                                       {0, 2.622, 0.022, 0.055},
                                       {0.05, 2.61, 0.022, 0.035}};
    for (int i = 0; i < 4; ++i) {
      const double x = crown[i][0], y = crown[i][1];
      const double w = crown[i][2], h = crown[i][3];
      const v3_t c = rot_apply(&R, v3(x, 0, 0.56));
      obox(b, v3(bx + c.x, y0 + y - 0.04, bz + c.z),
           (side % 2) ? v3(0.02, h, w) : v3(w, h, 0.02), MAT_BRASS, none);
    }
    for (int i = 0; i <= 6; ++i) {
      booth_bar(b, side, &R, 0, 0.98 + i * 0.212, 0.49, 0.84, 0.035, 0.045);
    }
    /* closes the slot under the header */
    booth_bar(b, side, &R, 0, 2.29, 0.49, 0.84, 0.05, 0.045);
    booth_bar(b, side, &R, -0.15, 1.62, 0.49, 0.035, 1.3, 0.045);
    booth_bar(b, side, &R, 0.15, 1.62, 0.49, 0.035, 1.3, 0.045);
    booth_bar(b, side, &R, -0.39, 1.62, 0.49, 0.06, 1.3, 0.055);
    booth_bar(b, side, &R, 0.39, 1.62, 0.49, 0.06, 1.3, 0.055);
    /* illuminated sign */
    static const double sign[4][3] = {{-0.38, 2.32, 0.546},
                                      {0.38, 2.32, 0.546},
                                      {0.38, 2.5, 0.546},
                                      {-0.38, 2.5, 0.546}};
    v3_t q[4], qd[4];
    const v3_t offset = rot_apply(&R, v3(0, 0, 0.004));
    for (int i = 0; i < 4; ++i) {
      const v3_t c = rot_apply(&R, v3(sign[i][0], sign[i][1], sign[i][2]));
      q[i]         = v3(bx + c.x, y0 + sign[i][1], bz + c.z);
      qd[i]        = v3_add(q[i], offset);
    }
    poly(b, q, 4, MAT_METAL, (poly_opt_t){.has_tint = true, .tint = 0.2});
    /* the sign in the decal atlas, drawn with the glowing material */
    static const double sign_uv[4][2]
      = {{0.5, 0.25}, {1.0, 0.25}, {1.0, 0.0}, {0.5, 0.0}};
    poly(b, qd, 4, MAT_RED, (poly_opt_t){.mesh = MESH_DECAL, .uv = sign_uv});
  }
  red_box(b, -0.2, 1.35, -0.34, 0.32, 0.42, 0.1,
          (box_opt_t){.has_tint = true, .tint = 0.05});
  obox(b, v3(bx, y0 + 2.27, bz), v3(0.5, 0.03, 0.5), MAT_WARM,
       (box_opt_t){.is_far = true});
  collide(b, bx - 0.56, bx + 0.56, bz - 0.56, bz + 0.56, y0, y0 + 2.8);
  /* negative volumetric strength: glow is not cut off by the booth's own
   * glazing bars (see the volume shader) */
  add_lamp(v3(bx, y0 + 2.2, bz), 4.0, v3(15, 11.5, 8.5), 0.6, v3(0, -1, 0),
           -0.1);
  /* crisp shadows of the glazing bars */
  state.lamps[state.lamp_count - 1].soft = 0.04;

  /* leaning utility pole with crossbars and wires */
  const v3_t base = v3(-39.3, 0.4, -13.4), top = v3(-38.6, 7.4, -13.7);
  const v3_t pole[3]     = {base, v3(-38.98, 3.9, -13.55), top};
  const double pole_r[3] = {0.17, 0.14, 0.11};
  tube(b, pole, pole_r, 3, 8, MAT_BARK, (tube_opt_t){0});
#define POLE_AT(t)                                                             \
  v3(lerpd(base.x, top.x, (t)), lerpd(base.y, top.y, (t)),                     \
     lerpd(base.z, top.z, (t)))
  static const double arms[3][2] = {{0.6, 2.3}, {0.78, 1.9}, {0.94, 1.4}};
  for (int i = 0; i < 3; ++i) {
    const double w = arms[i][1];
    const v3_t c   = POLE_AT(arms[i][0]);
    obox(b, c, v3(0.12, 0.12, w), MAT_DARK,
         (box_opt_t){.has_rot = true,
                     .rot     = {0.25, 0, -0.09},
                     .no_lm   = true,
                     .is_far  = true});
    static const double pegs[4] = {-0.45, -0.3, 0.3, 0.45};
    for (int k = 0; k < 4; ++k) {
      const double s = pegs[k];
      cyl(b, c.x + sin(0.25) * s * w, c.z + cos(0.25) * s * w, c.y + 0.05,
          c.y + 0.2, 0.04, 0.03, MAT_DARK, 6, (tube_opt_t){0});
    }
  }
  collide(b, -39.5, -39.1, -13.6, -13.2, 0, 3);
  wire(b, POLE_AT(0.94), v3(-62, 4.5, -26), 1.8);
  wire(b, POLE_AT(0.78), v3(-58, 3.0, 6), 2.4);
  wire(b, POLE_AT(0.6), v3(-18, 7.5, -27), 1.8);
#undef POLE_AT
}

static void conc_box(builder_t* b, double x0, double x1, double y0, double y1,
                     double z0, double z1)
{
  box(b, x0, x1, y0, y1, z0, z1, MAT_CONC, (box_opt_t){0});
}

static void build_tower(builder_t* b)
{
  conc_box(b, -34, -19, -0.7, 4.2, -3.5, 20); /* podium */
  for (int i = 0; i < 4; ++i) {               /* stepped blades */
    conc_box(b, -19.02, -18.3 - i * 0.04, G_Y, 4.4 + i * 1.05, 14.2 - i * 2.05,
             15.3 - i * 2.05);
  }
  conc_box(b, -33, -20.2, 4.2, 13.6, -2.5, 16); /* main mass */
  glass_quad_x(b, -20.16, 7.0, 15.4, 4.6, 11.6);
  mullions_x(b, -20.14, 7.0, 15.4, 4.6, 11.6, 1.4, 1.4);
  conc_box(b, -20.6, -18.9, 11.8, 13.2, 6.2, 17.2); /* lintel frame */
  conc_box(b, -20.6, -18.9, 4.2, 11.8, 15.9, 17.2);
  conc_box(b, -31, -23, 13.6, 30, 1, 11); /* shaft */
  glass_quad_x(b, -22.96, 2.6, 7.4, 14.2, 29.5);
  mullions_x(b, -22.94, 2.6, 7.4, 14.2, 29.5, 1.2, 1.7);
  conc_box(b, -29, -20.6, 18, 21.4, 6.2, 12.4); /* jutting blocks */
  conc_box(b, -30, -21.6, 22.4, 25.6, -1.6, 4.6);
  conc_box(b, -27, -21.2, 26.6, 28.6, 4.4, 9.2);
  conc_box(b, -30.5, -23.6, 30, 45, 2.6, 8.4);
  conc_box(b, -28, -21.8, 33.5, 36.5, 5.2, 10.4);
  conc_box(b, -29.5, -25, 45, 52, 3.5, 7.5);
  rng_t r = {77};
  for (double x = -32.6; x < -21; x += 1.55) {
    conc_box(b, x, x + 0.5, 4.2, 11.6 + rng_next(&r) * 4, -3.15, -2.5);
  }
  for (double z = -1.8; z < 5; z += 1.3) {
    conc_box(b, -20.2, -19.75, 4.2, 5.6 + rng_next(&r) * 0.3, z, z + 0.4);
  }
  /* the painted "10" */
  const double x = -20.19, z0 = 0.2, z1 = 6.0, y0 = 5.9, y1 = 11.7;
  const v3_t q[4]
    = {v3(x, y0, z1), v3(x, y0, z0), v3(x, y1, z0), v3(x, y1, z1)};
  static const double ten_uv[4][2] = {{0, 1}, {0.5, 1}, {0.5, 0}, {0, 0}};
  poly(b, q, 4, MAT_CONC, (poly_opt_t){.mesh = MESH_DECAL, .uv = ten_uv});
  wall_light(b, -19, 3.1, 8.6, 1, 0, warm(7), 9);
  /* stepped wall block at the north-west corner of the plaza */
  conc_box(b, -19, -15.4, G_Y, 4.9, -5.4, -1.9);
  conc_box(b, -18.6, -16.2, 4.9, 5.7, -4.8, -2.4);
}

static void build_glass_block(builder_t* b)
{
  const double lo[4] = {-1, 17, -36, -20}, hi[4] = {1.2, 14.8, -33.4, -21.9};
  frustum(b, lo, -0.7, hi, 5.8, MAT_CONC, (poly_opt_t){0});
  collide(b, -1, 17, -36, -20, -0.7, 5.8);
  const v3_t c = v3(8, 12.2, -28), size = v3(13.2, 13, 9.4);
  const double yaw = 0.13;
  obox(b, c, size, MAT_CONC,
       (box_opt_t){.has_rot  = true,
                   .rot      = {yaw, 0, 0},
                   .skip     = "ny py",
                   .mesh     = MESH_GLASS,
                   .has_tint = true,
                   .tint     = 0.62});
  const rot_t R   = rotator(yaw, 0, 0);
  const double hw = size.x / 2, hd = size.z / 2;
#define AT(x, y, z) v3_add(c, rot_apply(&R, v3((x), (y), (z))))
  obox(b, AT(0, 6.65, 0), v3(size.x + 0.5, 0.35, size.z + 0.5), MAT_DARK,
       (box_opt_t){.has_rot = true, .rot = {yaw, 0, 0}});
  const box_opt_t bar
    = {.has_rot = true, .rot = {yaw, 0, 0}, .no_lm = true, .is_far = true};
  for (double x = -hw; x <= hw + 0.01; x += size.x / 5) {
    for (int k = 0; k < 2; ++k) {
      const double z = k ? hd + 0.22 : -hd - 0.22;
      obox(b, AT(x, 0.25, z), v3(0.11, 13.6, 0.11), MAT_METAL, bar);
    }
  }
  for (double z = -hd; z <= hd + 0.01; z += size.z / 4) {
    for (int k = 0; k < 2; ++k) {
      const double x = k ? hw + 0.22 : -hw - 0.22;
      obox(b, AT(x, 0.25, z), v3(0.11, 13.6, 0.11), MAT_METAL, bar);
    }
  }
  for (double y = -6.4; y <= 6.6; y += 3.25) {
    for (int k = 0; k < 2; ++k) {
      const double z = k ? hd + 0.22 : -hd - 0.22;
      obox(b, AT(0, y, z), v3(size.x + 0.45, 0.07, 0.07), MAT_METAL, bar);
    }
  }
#undef AT
  wall_light(b, 6, 2.2, -20.8, 0, 1, warm(6), 8);
}

static void frame_slab(builder_t* b, v3_t c, double w, double h, double t,
                       double yaw, double pitch, double roll)
{
  const rot_t R     = rotator(yaw, pitch, roll);
  const box_opt_t o = {.has_rot = true, .rot = {yaw, pitch, roll}};
#define PART(x, y, sx, sy)                                                     \
  obox(b, v3_add(c, rot_apply(&R, v3((x), (y), 0))), v3((sx), (sy), t),        \
       MAT_CONC, o)
  PART(-w / 2, 0, t, h + t);
  PART(w / 2, 0, t, h + t);
  PART(0, h / 2, w - t, t);
  PART(0, -h / 2, w - t, t);
#undef PART
}

/* Collapsed concrete frames and slabs on the north-west terrace */
static void build_frames(builder_t* b)
{
  frame_slab(b, v3(-9.2, 6.4, -27.5), 8.6, 10.5, 1.15, 0.42, 0.12, 0.36);
  frame_slab(b, v3(-14.6, 5.0, -31), 8.0, 9.0, 1.0, -0.3, -0.1, -0.5);
  frame_slab(b, v3(-5.6, 4.6, -31.5), 6.0, 8.0, 0.8, 0.15, 0.2, 0.12);
  frame_slab(b, v3(-21, 3.0, -30), 7.0, 7.5, 0.9, 0.7, -0.25, 0.75);
  rng_t r = {5};
  for (int i = 0; i < 46; ++i) {
    const double x     = -25 + rng_next(&r) * 23;
    const double z     = -30.8 - rng_next(&r) * 9;
    const double y1    = rng_next(&r);
    const double y2    = rng_next(&r);
    const double sx    = 2 + rng_next(&r) * 5;
    const double sy    = 0.35 + rng_next(&r) * 0.8;
    const double sz    = 1.5 + rng_next(&r) * 3;
    const double yaw   = rng_next(&r) * 3;
    const double pitch = (rng_next(&r) - 0.5) * 0.9;
    const double roll  = (rng_next(&r) - 0.5) * 1.1;
    obox(b, v3(x, 0.4 + y1 * y2 * 4.6, z), v3(sx, sy, sz), MAT_CONC,
         (box_opt_t){.has_rot = true, .rot = {yaw, pitch, roll}});
  }
  /* broken chunks and bent reinforcement bars around the frame feet */
  for (int i = 0; i < 60; ++i) {
    const double x  = -22 + rng_next(&r) * 19;
    const double z  = -30.4 - rng_next(&r) * 5;
    const double s1 = rng_next(&r);
    const double s2 = rng_next(&r);
    const double s  = 0.25 + s1 * s2 * 1.1;
    const double y  = 0.3 + rng_next(&r) * 1.4;
    const double sd = rng_next(&r) * 99;
    rock(b, v3(x, y, z), v3(s * 1.3, s * 0.8, s), sd, MAT_CONC, 2, MESH_OPAQUE,
         false);
  }
  for (int i = 0; i < 40; ++i) {
    const double px       = -21 + rng_next(&r) * 18;
    const double py       = 1 + rng_next(&r) * 3.5;
    const double pz       = -30.6 - rng_next(&r) * 4;
    const v3_t p          = v3(px, py, pz);
    const double mx       = (rng_next(&r) - 0.5) * 1.6;
    const double my       = rng_next(&r) * 1.2;
    const double mz       = (rng_next(&r) - 0.5) * 1.6;
    const v3_t m          = v3_add(p, v3(mx, my, mz));
    const double ex       = (rng_next(&r) - 0.5) * 1.8;
    const double ey       = rng_next(&r) - 0.3;
    const double ez       = (rng_next(&r) - 0.5) * 1.8;
    const v3_t pts[3]     = {p, m, v3_add(m, v3(ex, ey, ez))};
    const double radii[3] = {0.025, 0.022, 0.018};
    tube(b, pts, radii, 3, 3, MAT_METAL, (tube_opt_t){.no_tri = true});
  }
  for (int i = 0; i < 10; ++i) { /* slabs sliding into the canal */
    const double x     = -17 + rng_next(&r) * 12;
    const double z     = -17.3 - rng_next(&r) * 0.8;
    const double y     = 0.05 + rng_next(&r) * 0.3;
    const double zz    = z + 1.6 + rng_next(&r) * 3.5;
    const double sx    = 1.6 + rng_next(&r) * 3;
    const double sz    = 1.2 + rng_next(&r) * 1.6;
    const double yaw   = rng_next(&r) * 3;
    const double pitch = (rng_next(&r) - 0.5) * 0.45;
    const double roll  = (rng_next(&r) - 0.5) * 0.45;
    obox(b, v3(x, y, zz), v3(sx, 0.3, sz), MAT_CONC,
         (box_opt_t){.has_rot = true, .rot = {yaw, pitch, roll}});
  }
  /* leaning glazed wreck behind the frames: tilted curtain-wall volumes and
   * pancaked floors */
  obox(b, v3(-21, 4.6, -40), v3(11, 9, 6), MAT_CONC,
       (box_opt_t){.has_rot  = true,
                   .rot      = {0.3, 0.05, 0.3},
                   .skip     = "ny py",
                   .mesh     = MESH_GLASS,
                   .has_tint = true,
                   .tint     = 0.1});
  obox(b, v3(-8.5, 4.0, -37), v3(8, 11, 5), MAT_CONC,
       (box_opt_t){.has_rot  = true,
                   .rot      = {-0.35, 0.12, -0.42},
                   .skip     = "ny",
                   .mesh     = MESH_GLASS,
                   .has_tint = true,
                   .tint     = 0.2});
  obox(b, v3(-15, 7.5, -44), v3(13, 7, 7), MAT_CONC,
       (box_opt_t){.has_rot  = true,
                   .rot      = {0.15, -0.2, -0.22},
                   .skip     = "ny",
                   .mesh     = MESH_GLASS,
                   .has_tint = true,
                   .tint     = 0.35});
  obox(b, v3(-12, 1.5, -40), v3(20, 5, 6), MAT_CONC,
       (box_opt_t){.has_rot = true, .rot = {-0.1, 0, -0.04}});
  for (int i = 0; i < 6; ++i) {
    const double x     = -17 + i * 1.3 + rng_next(&r);
    const double z     = -36.5 - rng_next(&r) * 2;
    const double yaw   = 0.2 + rng_next(&r) * 0.2;
    const double pitch = (rng_next(&r) - 0.5) * 0.2;
    const double roll  = -0.24 - rng_next(&r) * 0.12;
    obox(b, v3(x, 2.2 + i * 1.05, z), v3(9 - i * 0.5, 0.45, 5), MAT_CONC,
         (box_opt_t){.has_rot = true, .rot = {yaw, pitch, roll}});
  }
  static const double feet[3][2]
    = {{-12.9, -28}, {-6.2, -28.6}, {-16.8, -28.8}};
  for (int i = 0; i < 3; ++i) {
    const double x = feet[i][0], z = feet[i][1];
    collide(b, x - 0.45, x + 0.45, z - 0.45, z + 0.45, G_Y, G_Y + 5);
    conc_box(b, x - 0.35, x + 0.35, G_Y, G_Y + 1.1, z - 0.35, z + 0.35);
  }
  street_lamp(b, -14.2, -20.6, 5.6, 0.8, 0.4, pale(11), 14);
}

static void build_surroundings(builder_t* b)
{
  /* east: retaining block and finned building */
  conc_box(b, 22.4, 27, -0.7, 5.1, -5.4, 7);
  conc_box(b, 23.4, 27, 5.1, 6.3, -3, 5);
  conc_box(b, 26.5, 36, -0.7, 11, -2, 23);
  rng_t r = {31};
  for (double z = -1.6; z < 22.5; z += 1.55) {
    conc_box(b, 25.9, 26.55, 1.2, 11.5 + rng_next(&r) * 2.6, z, z + 0.45);
  }
  const v3_t east[4] = {v3(26.46, 2, -1), v3(26.46, 2, 22), v3(26.46, 10.4, 22),
                        v3(26.46, 10.4, -1)};
  poly(b, east, 4, MAT_CONC,
       (poly_opt_t){.mesh = MESH_GLASS, .has_tint = true, .tint = 0.8});
  conc_box(b, 23.6, 24.4, G_Y, G_Y + 1.1, 7, 24);
  conc_box(b, 26, 34, -0.7, 8, -34, -20);
  conc_box(b, 27, 31, 8, 10.5, -31, -23);
  conc_box(b, 17, 27, -0.7, 2.4, -34, -30);
  wall_light(b, 22.4, 3.95, 3.0, -1, 0, pale(8), 10); /* over the door */
  wall_light(b, 26, 3.6, -26, -1, 0, warm(7), 9);
  /* south */
  conc_box(b, -18, -6, -0.7, 7, 28, 35);
  conc_box(b, -16, -11, 7, 9.5, 29, 33);
  conc_box(b, -4, 7, -0.7, 3.6, 32, 39);
  conc_box(b, 9, 22, -0.7, 9, 29, 36);
  const v3_t south[4] = {v3(9.5, 8.4, 28.95), v3(21.5, 8.4, 28.95),
                         v3(21.5, 2, 28.95), v3(9.5, 2, 28.95)};
  poly(b, south, 4, MAT_CONC,
       (poly_opt_t){.mesh = MESH_GLASS, .has_tint = true, .tint = 0.45});
  conc_box(b, -48, -38, -0.7, 9, 12, 26);
  conc_box(b, -44, -37, 9, 14, 15, 22);
  /* west of the tower, behind */
  conc_box(b, -46, -36, -0.7, 16, -2, 8);
}

static void plant_tree(builder_t* b, double x, double y, double z, tree_opt_t o)
{
  double canopy[4];
  tree(b, x, y, z, o, canopy);
  if (o.leaves && state.emitter_count < EMITTER_COUNT) {
    memcpy(state.emitters[state.emitter_count++], canopy, sizeof(canopy));
  }
}

static bool on_deck(double x, double z)
{
  return (x > -18.8 && x < 24 && z > -5.3 && z < 23.4
          && !(x > -3.6 && x < 3.6 && z > 6))
         || (x > -17.8 && x < 23 && z < -17.2 && z > -24);
}

static void fallen_leaf(builder_t* b, rng_t* r, double x, double y, double z)
{
  const double size  = 0.07 + rng_next(r) * 0.05;
  const double yaw   = rng_next(r) * TAU_D;
  const double tiltx = (rng_next(r) - 0.5) * 0.35;
  const double tiltz = (rng_next(r) - 0.5) * 0.35;
  const double seed  = rng_next(r);
  leaf(b, v3(x, y, z), size, yaw, tiltx, tiltz, seed, 0);
}

static void build_nature(builder_t* b)
{
  /* yellow maples */
  plant_tree(b, -6.6, G_Y, 13.2,
             (tree_opt_t){.seed   = 11,
                          .height = 8.6,
                          .radius = 0.24,
                          .leaves = 10000,
                          .spread = 0.36});
  plant_tree(
    b, -12.4, G_Y, 3.0,
    (tree_opt_t){.seed = 23, .height = 8.0, .radius = 0.22, .leaves = 7000});
  plant_tree(
    b, 12.6, G_Y, 8.6,
    (tree_opt_t){.seed = 37, .height = 8.2, .radius = 0.24, .leaves = 8000});
  plant_tree(
    b, 17.5, G_Y, 0.6,
    (tree_opt_t){.seed = 41, .height = 7.0, .radius = 0.19, .leaves = 5000});
  plant_tree(b, 5.9, G_Y, 13.0,
             (tree_opt_t){.seed   = 53,
                          .height = 11.5,
                          .radius = 0.42,
                          .leaves = 8000,
                          .spread = 0.38,
                          .lean   = {-0.06, -0.04}});
  plant_tree(
    b, -17, G_Y, 20,
    (tree_opt_t){.seed = 67, .height = 8.5, .radius = 0.24, .leaves = 5000});
  /* bare trees */
  plant_tree(
    b, 10.6, G_Y, 16.8,
    (tree_opt_t){.seed = 79, .height = 10.5, .radius = 0.26, .depth = 5});
  plant_tree(
    b, 9.4, G_Y, 0.8,
    (tree_opt_t){.seed = 71, .height = 9.4, .radius = 0.27, .depth = 5});
  plant_tree(
    b, -13.5, G_Y, 17,
    (tree_opt_t){.seed = 83, .height = 8.5, .radius = 0.22, .depth = 5});
  plant_tree(
    b, 21, G_Y, 16.5,
    (tree_opt_t){.seed = 89, .height = 8.0, .radius = 0.2, .depth = 4});
  static const double pits[7][3]
    = {{-6.6, 13.2, 1.5}, {-12.4, 3, 1.4}, {12.6, 8.6, 1.6}, {17.5, 0.6, 1.2},
       {5.9, 13, 1.9},    {9.4, 0.8, 1.5}, {-13.5, 17, 1.4}};
  for (int i = 0; i < 7; ++i) {
    tree_pit(b, pits[i][0], pits[i][1], pits[i][2]);
  }
  /* south bank of the canal, between boulders */
  plant_tree(
    b, -10.2, 0.9, -7.0,
    (tree_opt_t){.seed = 101, .height = 6.2, .radius = 0.17, .depth = 4});
  plant_tree(
    b, -15.6, 0.7, -7.4,
    (tree_opt_t){
      .seed = 103, .height = 5.4, .radius = 0.15, .depth = 4, .leaves = 1500});
  plant_tree(
    b, 16.8, 0.6, -7.1,
    (tree_opt_t){
      .seed = 107, .height = 5.8, .radius = 0.16, .depth = 4, .leaves = 1800});

  rng_t r = {555};
  /* boulders in the pit */
  static const double boulders[7][6]
    = {{0.1, 0.0, 12.4, 1.9, 1.25, 2.1}, {-1.9, 0.1, 16.3, 1.5, 1.1, 1.7},
       {1.7, -0.1, 18.8, 1.6, 0.9, 1.5}, {-0.9, 0.0, 21.8, 1.9, 1.3, 1.6},
       {2.3, 0.05, 14.6, 1.0, 0.8, 1.1}, {-2.6, 0, 10.2, 0.9, 0.75, 1.3},
       {1.9, -0.1, 22.6, 1.3, 0.9, 1.1}};
  for (int i = 0; i < 7; ++i) {
    const double* q = boulders[i];
    rock(b, v3(q[0], q[1], q[2]), v3(q[3], q[4], q[5]), q[0] * 3 + q[2],
         MAT_ROCK, 5, MESH_OPAQUE, false);
  }
  /* canal banks */
  for (double x = -18; x < 18.4; x += 1.25) {
    if (x > -4.2 && x < 4.2) {
      continue;
    }
    const double s  = 0.55 + rng_next(&r) * 0.85;
    const double px = x + rng_next(&r);
    const double py = 0.05 + rng_next(&r) * 0.15;
    const double pz = -6.4 - rng_next(&r) * 0.9;
    const double sd = rng_next(&r) * 99;
    rock(b, v3(px, py, pz), v3(s * 1.2, s * 0.85, s), sd, MAT_ROCK,
         s > 0.9 ? 4 : 3, MESH_OPAQUE, false);
    if (rng_next(&r) > 0.45) {
      const double qx  = x + rng_next(&r) * 2;
      const double qz  = -7.6 - rng_next(&r) * 1.5;
      const double qsd = rng_next(&r) * 99;
      rock(b, v3(qx, -0.05, qz), v3(s * 0.6, s * 0.45, s * 0.55), qsd, MAT_ROCK,
           3, MESH_OPAQUE, false);
    }
  }
  for (int i = 0; i < 70; ++i) { /* scattered around the water margins */
    const bool a   = rng_next(&r) < 0.5;
    const double x = a ? -44 + rng_next(&r) * 26 : 24 + rng_next(&r) * 14;
    double z;
    if (a) {
      const double z1 = rng_next(&r) * 2;
      const double z2 = rng_next(&r) > 0.6 ? 17 : 0;
      z               = -6 - z1 - z2;
    }
    else {
      z = -40 + rng_next(&r) * 66;
    }
    if (x < -18.5 && x > -42 && z > -22 && z < -6) {
      continue;
    }
    const double s1 = rng_next(&r);
    const double s2 = rng_next(&r);
    const double s  = 0.3 + s1 * s2 * 1.8;
    const double dx = x - BOOTH[0], dz = z - BOOTH[2];
    if (hypot2(dx, dz) < 7) {
      continue;
    }
    const double sd = rng_next(&r) * 99;
    rock(b, v3(x, -0.1, z), v3(s * 1.3, s * 0.75, s), sd, MAT_ROCK, 3,
         MESH_OPAQUE, false);
  }
  static const double fixed[4][3]
    = {{-41, -8, 0.9}, {-33, -16.5, 0.7}, {-20, 24.6, 1.4}, {6, 25.4, 1.1}};
  for (int i = 0; i < 4; ++i) {
    const double x = fixed[i][0], z = fixed[i][1], s = fixed[i][2];
    rock(b, v3(x, -0.1, z), v3(s, s * 0.7, s), x + z, MAT_ROCK, 4, MESH_OPAQUE,
         false);
  }
  /* dry bushes on the banks and along walls */
  static const double bushes[13][3]
    = {{-13.5, 0.8, -6.3}, {-12, 0.7, -6.8},   {-8.3, 0.8, -6.2},
       {-6.2, 0.7, -6.7},  {-16.8, 0.8, -6.4}, {-9.4, 0.85, -6.1},
       {7.6, 0.75, -6.3},  {11.8, 0.8, -6.6},  {13.2, 0.7, -6.2},
       {22.9, G_Y, 20.5},  {-18.2, G_Y, 21.6}, {15.6, G_Y, -5.0},
       {-37.0, 0.5, -14.2}};
  for (int i = 0; i < 13; ++i) {
    const double size = 0.75 + rng_next(&r) * 0.35;
    bush(b, bushes[i][0], bushes[i][1], bushes[i][2], size, 900 + i, 800);
  }

  /* fallen leaves: thick around the maples, sparse elsewhere, some floating */
  for (uint32_t e = 0; e < state.emitter_count; ++e) {
    for (int i = 0; i < 420; ++i) {
      const double a = rng_next(&r) * TAU_D;
      const double d = pow(rng_next(&r), 0.7) * 5.5;
      const double x = state.emitters[e][0] + cos(a) * d;
      const double z = state.emitters[e][2] + sin(a) * d;
      if (on_deck(x, z)) {
        const double y = G_Y + 0.018 + rng_next(&r) * 0.02;
        fallen_leaf(b, &r, x, y, z);
      }
    }
  }
  for (int i = 0; i < 1400; ++i) {
    const double x = -18.6 + rng_next(&r) * 42;
    const double z = -23 + rng_next(&r) * 46;
    if (on_deck(x, z)) {
      const double y = G_Y + 0.016 + rng_next(&r) * 0.012;
      fallen_leaf(b, &r, x, y, z);
    }
  }
  for (int i = 0; i < 450; ++i) {
    const double x = rng_next(&r) < 0.65 ? -20 + rng_next(&r) * 40 :
                                           -3.3 + rng_next(&r) * 6.6;
    double z;
    if (x > -3.4 && x < 3.4 && rng_next(&r) < 0.6) {
      z = 6.5 + rng_next(&r) * 17;
    }
    else {
      z = -6 - pow(rng_next(&r), 2) * 8;
    }
    fallen_leaf(b, &r, x, 0.008, z);
  }
}

/* A point of the lighthouse island: u from the centre to the shore */
static v3_t island_point(double u, double a)
{
  const double lx = LIGHTHOUSE[0], lz = LIGHTHOUSE[2];
  const double rad = u * (46 + 16 * cos(2 * (a - 1.35)))
                     * (0.82 + 0.4 * noise3(cos(a) * 2.5, sin(a) * 2.5, 3));
  const double x = lx + cos(a) * rad * 0.75, z = lz + sin(a) * rad * 1.2;
  /* steeper shore: a plateau that drops into the sea as low cliffs */
  double y = u >= 1 ? -1.5 :
                      (1 - pow(u, 5)) * 8 + fmax(0, 0.6 - u) * 5
                        + (fbm3(x * 0.11, 2, z * 0.11, 4) - 0.45) * 9
                            * fmin(1, u * 2.5);
  /* level ground around the tower so the houses stand on it */
  if (u < 1) {
    const double d = hypot2(x - lx, z - lz);
    y              = lerpd(8.4, y, smoothd(clampd((d - 19) / 8, 0, 1)));
  }
  return v3(x, fmax(y, -1.5), z);
}

static void city_box(builder_t* b, v3_t c, v3_t size, material_t mat,
                     double yaw, double pitch, double roll, const char* skip)
{
  obox(b, c, size, mat,
       (box_opt_t){.has_rot = true,
                   .rot     = {yaw, pitch, roll},
                   .skip    = skip,
                   .is_far  = true});
}

static void build_distance(builder_t* b)
{
  rng_t r = {808};
  /* half-sunken roofs and leaning blocks */
  static const double sunk[21][2]
    = {{-62, -30}, {-66, 3},  {-52, 24}, {-48, -46}, {-26, -62}, {12, -66},
       {40, -55},  {52, -24}, {55, 30},  {12, 58},   {-30, 52},  {-92, -62},
       {-100, 14}, {-75, 46}, {75, -10}, {30, 80},   {-14, -92}, {-130, -5},
       {-60, -90}, {70, -80}, {-55, -14}};
  for (int i = 0; i < 21; ++i) {
    const double x = sunk[i][0], z = sunk[i][1];
    const double s   = 4 + rng_next(&r) * 7;
    const double yaw = rng_next(&r) * 3;
    if (i % 2 == 0) {
      /* glazed pyramid roof */
      const double pitch = (rng_next(&r) - 0.5) * 0.25;
      const double roll  = (rng_next(&r) - 0.5) * 0.3;
      const rot_t R      = rotator(yaw, pitch, roll);
      const v3_t local[5]
        = {v3(-s, -2, -s * 0.8), v3(s, -2, -s * 0.8), v3(s, -2, s * 0.8),
           v3(-s, -2, s * 0.8), v3(0, s * 0.85, 0)};
      v3_t P[5];
      for (int k = 0; k < 5; ++k) {
        P[k] = v3_add(v3(x, 0, z), rot_apply(&R, local[k]));
      }
      static const int sides[4][2] = {{1, 0}, {2, 1}, {3, 2}, {0, 3}};
      for (int k = 0; k < 4; ++k) {
        const v3_t tri[3] = {P[sides[k][0]], P[sides[k][1]], P[4]};
        poly(b, tri, 3, MAT_ROOF,
             (poly_opt_t){.mesh     = MESH_GLASS,
                          .is_far   = true,
                          .has_tint = true,
                          .tint     = rng_next(&r)});
      }
      for (int k = 0; k < 4; ++k) {
        const v3_t rib[2]     = {P[k], P[4]};
        const double radii[2] = {0.14, 0.1};
        tube(b, rib, radii, 2, 4, MAT_DARK,
             (tube_opt_t){.is_far = true, .no_tri = true});
      }
    }
    else {
      const double pitch = (rng_next(&r) - 0.5) * 0.5;
      const double roll  = (rng_next(&r) - 0.5) * 0.6;
      city_box(b, v3(x, s * 0.25, z), v3(s * 1.6, s, s), MAT_CONC, yaw, pitch,
               roll, NULL);
      for (int k = 0; k < 3; ++k) {
        const double px = x + (rng_next(&r) - 0.5) * s * 2;
        const double pz = z + (rng_next(&r) - 0.5) * s * 2;
        const double sx = 1 + rng_next(&r) * 4;
        const double sy = 0.6 + rng_next(&r);
        const double sz = 1 + rng_next(&r) * 3;
        const double a0 = rng_next(&r) * 3;
        const double a1 = rng_next(&r) * 0.4;
        const double a2 = rng_next(&r) * 0.4;
        city_box(b, v3(px, 0.5, pz), v3(sx, sy, sz), MAT_CONC, a0, a1, a2,
                 NULL);
      }
    }
  }
  /* drowned city on the horizon: stepped towers with plant rooms and masts */
  static const double city[5][5] = {{-300, 165, 110, 80, 62},
                                    {-170, -270, 80, 90, 55},
                                    {60, -330, 90, 120, 70},
                                    {330, -60, 60, 100, 60},
                                    {160, 300, 50, 120, 45}};
  for (int c = 0; c < 5; ++c) {
    const double cx = city[c][0], cz = city[c][1];
    const int n         = (int)city[c][2];
    const double spread = city[c][3], hmax = city[c][4];
    for (int i = 0; i < n; ++i) {
      const double x   = cx + (rng_next(&r) - 0.5) * spread * 2;
      const double z   = cz + (rng_next(&r) - 0.5) * spread * 2;
      const double h   = 5 + pow(rng_next(&r), 2.2) * hmax;
      const double w   = 3 + rng_next(&r) * 9;
      const double yaw = rng_next(&r) * 0.6;
      const double d   = w * (0.6 + rng_next(&r) * 0.8);
      const int tiers  = h > 18 ? 3 : h > 10 ? 2 : 1;
      double y = -1, sw = 1;
      for (int k = 0; k < tiers; ++k) {
        const double th = k == tiers - 1 ?
                            h - 1 - y :
                            h * (tiers == 3 ? (k ? 0.28 : 0.52) : 0.68);
        city_box(b, v3(x, y + th / 2, z), v3(w * sw, th, d * sw), MAT_CITY, yaw,
                 0, 0, "ny");
        y += th;
        sw *= 0.62 + rng_next(&r) * 0.2;
      }
      const double px = x + (rng_next(&r) - 0.5) * w * 0.3;
      obox(b, v3(px, y + 1, z), v3(w * 0.22, 2, d * 0.2), MAT_CITY,
           (box_opt_t){.skip = "ny", .is_far = true});
      if (rng_next(&r) > 0.88) {
        const double top = y + 4 + rng_next(&r) * 8;
        cyl(b, x, z, y, top, 0.18, 0.06, MAT_DARK, 4,
            (tube_opt_t){.is_far = true});
      }
    }
  }

  /* lighthouse island */
  const double lx = LIGHTHOUSE[0], lz = LIGHTHOUSE[2];
  enum { NA = 48, NR = 14 };
  v3_t P[(NA + 1) * (NR + 1)];
  for (int j = 0; j <= NR; ++j) {
    for (int i = 0; i <= NA; ++i) {
      P[j * (NA + 1) + i]
        = island_point((double)j / NR, (double)i / NA * TAU_D);
    }
  }
  const uint32_t first = b->meshes[MESH_OPAQUE].vertices.count;
  for (int k = 0; k < (NA + 1) * (NR + 1); ++k) {
    const int i = k % (NA + 1), j = k / (NA + 1);
    const v3_t du = v3_sub(P[j * (NA + 1) + MIN(i + 1, NA)],
                           P[j * (NA + 1) + MAX(i - 1, 0)]);
    const v3_t dv = v3_sub(P[MIN(j + 1, NR) * (NA + 1) + i],
                           P[MAX(j - 1, 0) * (NA + 1) + i]);
    v3_t n        = v3_norm(v3_cross(du, dv));
    if (n.y < 0) {
      n = v3_mul(n, -1);
    }
    if (j == 0) {
      n = v3(0, 1, 0);
    }
    mesh_vert(b, MESH_OPAQUE, P[k], n, 0, 0, MAT_ISLAND, VF_FAR | VF_TRIPLANAR,
              0.5);
  }
  for (int j = 0; j < NR; ++j) {
    for (int i = 0; i < NA; ++i) {
      const uint32_t a = first + j * (NA + 1) + i, c = a + 1;
      const uint32_t d = first + (j + 1) * (NA + 1) + i, e = d + 1;
      const uint32_t tri[6] = {a, c, e, a, e, d};
      memcpy(array_add(&b->meshes[MESH_OPAQUE].indices, sizeof(uint32_t), 6),
             tri, sizeof(tri));
    }
  }
  for (int i = 0; i < 46; ++i) {
    /* mostly on the side facing the city, where the camera approaches */
    const double a = i < 32 ? (rng_next(&r) - 0.5) * 3.2 : rng_next(&r) * TAU_D;
    const bool cliff = i % 4 == 0;
    const double u
      = cliff ? 0.55 + rng_next(&r) * 0.3 : 0.82 + rng_next(&r) * 0.2;
    const v3_t p   = island_point(u, a);
    const double s = cliff ? 1.5 + rng_next(&r) * 2 : 0.8 + rng_next(&r) * 2.6;
    const double sy
      = s * (cliff ? 1.2 + rng_next(&r) * 0.8 : 0.5 + rng_next(&r) * 0.6);
    const double sd = rng_next(&r) * 99;
    rock(b, v3(p.x, cliff ? p.y - 2 : 0.2, p.z), v3(s * 1.3, sy, s * 1.3), sd,
         MAT_ROCK, 3, MESH_OPAQUE, true);
  }
  /* the lighthouse: plinth, banded tower, windows, gallery rail and lantern */
  const tube_opt_t far_o = {.is_far = true};
  cyl(b, lx, lz, 8, 11, 4.6, 4.2, MAT_CONC, 20, far_o);
#define RADIUS_AT(y) lerpd(2.9, 1.95, ((y) - 11) / 20.6)
  static const double bands[6] = {11, 17, 20, 26, 29, 31.6};
  for (int i = 0; i < 5; ++i) {
    cyl(b, lx, lz, bands[i], bands[i + 1], RADIUS_AT(bands[i]),
        RADIUS_AT(bands[i + 1]), i % 2 ? MAT_ROOF : MAT_WHITE, 20, far_o);
  }
  static const double windows[4][2]
    = {{14, 0.2}, {23, -0.5}, {28, 0.7}, {13, 2.6}};
  for (int i = 0; i < 4; ++i) {
    const double y = windows[i][0], a = windows[i][1];
    city_box(b, v3(lx + cos(a) * RADIUS_AT(y), y, lz + sin(a) * RADIUS_AT(y)),
             v3(0.3, 1.0, 0.6), MAT_WARM, -a, 0, 0, NULL);
  }
#undef RADIUS_AT
  cyl(b, lx, lz, 31.6, 32.1, 2.7, 2.7, MAT_DARK, 20, far_o);
  for (int i = 0; i < 14; ++i) {
    const double a = (double)i / 14 * TAU_D;
    cyl(b, lx + cos(a) * 2.55, lz + sin(a) * 2.55, 32.1, 33.0, 0.05, 0.05,
        MAT_DARK, 4, far_o);
  }
  cyl(b, lx, lz, 32.9, 33.02, 2.62, 2.62, MAT_DARK, 20,
      (tube_opt_t){.is_far = true, .no_cap = true});
  cyl(b, lx, lz, 32.1, 34.7, 1.35, 1.35, MAT_WARM, 10, far_o);
  for (int i = 0; i < 8; ++i) {
    const double a = (double)i / 8 * TAU_D;
    cyl(b, lx + cos(a) * 1.42, lz + sin(a) * 1.42, 32.1, 34.7, 0.07, 0.07,
        MAT_DARK, 4, far_o);
  }
  cyl(b, lx, lz, 34.7, 35.2, 1.85, 1.75, MAT_DARK, 14, far_o);
  cyl(b, lx, lz, 35.2, 36.5, 1.6, 0.2, MAT_DARK, 14, far_o);
  cyl(b, lx, lz, 36.5, 37.6, 0.08, 0.05, MAT_DARK, 4, far_o);
  /* keepers' houses with eaves, chimneys and lit windows */
  static const double houses[6][4]
    = {{7, 9, 6, 0.2},     {-5, 15, 5, -0.4}, {10, -10, 7, 0.5},
       {2, -18, 4.5, 1.2}, {-9, -7, 4, -0.9}, {14, 2, 4.2, 0.9}};
  for (int n = 0; n < 6; ++n) {
    const double dx = houses[n][0], dz = houses[n][1], w = houses[n][2],
                 yaw = houses[n][3];
    const double x = lx + dx, z = lz + dz, y = 10.1;
    const rot_t R = rotator(yaw, 0, 0);
#define AT(px, py, pz) v3_add(v3(x, y, z), rot_apply(&R, v3((px), (py), (pz))))
    city_box(b, v3(x, y - 0.1, z), v3(w * 0.7, 3.4, w),
             n % 2 ? MAT_CONC : MAT_WHITE, yaw, 0, 0, "ny");
    city_box(b, v3(x, 8.6, z), v3(w * 0.76, 0.5, w * 1.06), MAT_DARK, yaw, 0, 0,
             "ny");
    const double ridge = 3.5 + (n % 3) * 0.4;
    const v3_t q[6]
      = {AT(-w * 0.44, 1.55, -w * 0.58), AT(w * 0.44, 1.55, -w * 0.58),
         AT(w * 0.44, 1.55, w * 0.58),   AT(-w * 0.44, 1.55, w * 0.58),
         AT(0, ridge, -w * 0.58),        AT(0, ridge, w * 0.58)};
    const v3_t gable0[3]   = {q[1], q[0], q[4]};
    const v3_t gable1[3]   = {q[3], q[2], q[5]};
    const v3_t roof0[4]    = {q[0], q[3], q[5], q[4]};
    const v3_t roof1[4]    = {q[2], q[1], q[4], q[5]};
    const poly_opt_t far_p = {.is_far = true};
    poly(b, gable0, 3, MAT_ROOF, far_p);
    poly(b, gable1, 3, MAT_ROOF, far_p);
    poly(b, roof0, 4, MAT_ROOF, far_p);
    poly(b, roof1, 4, MAT_ROOF, far_p);
    city_box(b, AT(w * 0.14, 3.2, w * 0.22), v3(0.5, 1.6, 0.5), MAT_DARK, yaw,
             0, 0, NULL);
    for (int side = -1; side <= 1; side += 2) {
      for (int k = -1; k <= 1; ++k) {
        if ((n + k + side) % 3 != 0) {
          city_box(b, AT(side * w * 0.352, 0.35, k * w * 0.29),
                   v3(0.05, 0.75, 0.55), MAT_WARM, yaw, 0, 0, NULL);
        }
      }
    }
#undef AT
  }
  /* wind-bent conifers built from needle sprays (leaf seed >= 1: evergreen) */
  for (int i = 0; i < 30; ++i) {
    const double a = rng_next(&r) * TAU_D;
    const v3_t p   = island_point(0.18 + rng_next(&r) * 0.55, a);
    if (hypot2(p.x - lx, p.z - lz) < 7) {
      continue;
    }
    const double h = 3.5 + rng_next(&r) * 4.5;
    cyl(b, p.x, p.z, p.y - 0.5, p.y + h * 0.8, 0.22, 0.06, MAT_BARK, 5, far_o);
    for (int k = 0; k < 150; ++k) {
      const double t      = rng_next(&r);
      const double spread = (1 - t) * h * 0.3 + 0.25;
      const double ang    = rng_next(&r) * TAU_D;
      const double d      = sqrt(rng_next(&r)) * spread;
      const double size   = 0.35 + rng_next(&r) * 0.3;
      const double yaw    = rng_next(&r) * TAU_D;
      const double tiltx  = (rng_next(&r) - 0.5) * 1.1;
      const double tiltz  = (rng_next(&r) - 0.5) * 1.1;
      const double seed   = 1 + rng_next(&r) * 0.9;
      leaf(b,
           v3(p.x + cos(ang) * d, p.y + h * (0.18 + t * 0.86) - d * 0.25,
              p.z + sin(ang) * d),
           size, yaw, tiltx, tiltz, seed, 0.3);
    }
  }
}

/* Simple figure that only shows up in water reflections */
static void walker_tube(builder_t* b, const v3_t* pts, const double* radii,
                        uint32_t n, uint32_t sides)
{
  tube(b, pts, radii, n, sides, MAT_DARK,
       (tube_opt_t){.mesh     = MESH_WALKER,
                    .is_far   = true,
                    .no_tri   = true,
                    .has_tint = true,
                    .tint     = 0.1});
}

static void build_walker(builder_t* b)
{
  for (int i = 0; i < 2; ++i) {
    const double s    = i ? 0.11 : -0.11;
    const v3_t leg[3] = {v3(s, 0, 0), v3(s, 0.45, 0.01), v3(s * 0.8, 0.86, 0)};
    const double r[3] = {0.065, 0.075, 0.1};
    walker_tube(b, leg, r, 3, 8);
  }
  const v3_t torso[4]
    = {v3(0, 0.84, 0), v3(0, 1.12, 0), v3(0, 1.42, 0.01), v3(0, 1.52, 0)};
  const double torso_r[4] = {0.17, 0.16, 0.21, 0.08};
  walker_tube(b, torso, torso_r, 4, 12);
  for (int i = 0; i < 2; ++i) {
    const double s = i ? 0.24 : -0.24;
    const v3_t arm[3]
      = {v3(s * 0.85, 1.42, 0), v3(s, 1.12, 0), v3(s * 1.05, 0.82, -0.03)};
    const double r[3] = {0.06, 0.05, 0.04};
    walker_tube(b, arm, r, 3, 6);
  }
  const v3_t head[4]
    = {v3(0, 1.53, 0), v3(0, 1.6, 0), v3(0, 1.7, 0), v3(0, 1.77, 0)};
  const double head_r[4] = {0.06, 0.11, 0.115, 0.05};
  walker_tube(b, head, head_r, 4, 10);
}

static void build_world(builder_t* b)
{
  b->tint = 0.5;
  build_ground(b);
  build_booth(b);
  build_tower(b);
  build_glass_block(b);
  build_frames(b);
  build_surroundings(b);
  build_nature(b);
  build_distance(b);
  build_walker(b);

  street_lamp(b, -4.6, -4.4, 4.6, 0.7, 0.3, warm(10), 13);
  street_lamp(b, 16.2, 4.6, 4.8, -0.8, -0.2, warm(10), 13);
  street_lamp(b, 3.0, -19.5, 4.4, 0, 0.9, pale(8), 11);
  ground_light(b, -5.6, 12.4, warm(9), v3(-0.4, 1, 0.2), 9);
  ground_light(b, 11.4, 9.4, warm(9), v3(0.4, 1, -0.25), 9);
  ground_light(b, -18.3, 12.3, warm(7), v3(-0.45, 1, -0.5), 8);
  ground_light(b, -17.6, 3.6, pale(16), v3(-0.5, 1, 0), 15);

  /* benches and overhead wires */
  bench(b, 13.5, 13.5, 0.5);
  bench(b, 17.5, 6.0, -1.2);
  bench(b, -10.5, 8.5, 1.45);
  wire(b, v3(-22, 29, 8), v3(1.6, 18.5, -23), 2.6);
  wire(b, v3(-24, 33, 5), v3(14, 19, -25), 3.4);
  wire(b, v3(-21, 20, 8), v3(28, 10, -24), 2.8);
  wire(b, v3(-33, 30, 3), v3(-18, 7.5, -27), 2.0);
}

/* Soft fog banks: x, y, z, radius, opacity, seed, height ratio, warmth */
#define MAX_FOG_BANKS 64u

static void fog_bank(float* fog, uint32_t* count, rng_t* r, double x, double y,
                     double z, double radius, double a, double hr,
                     double warm_k)
{
  if (*count >= MAX_FOG_BANKS) {
    return;
  }
  float* out = &fog[(*count)++ * 8];
  out[0]     = (float)x;
  out[1]     = (float)y;
  out[2]     = (float)z;
  out[3]     = (float)radius;
  out[4]     = (float)a;
  out[5]     = (float)rng_next(r);
  out[6]     = (float)hr;
  out[7]     = (float)warm_k;
}

static uint32_t build_fog(float* fog)
{
  uint32_t n = 0;
  rng_t r    = {2024};
  for (int i = 0; i < 20; ++i) {
    const double x = -24 + rng_next(&r) * 40;
    const double y = 2 + rng_next(&r) * 3;
    const double z = -34 - rng_next(&r) * 12;
    const double s = 7 + rng_next(&r) * 6;
    fog_bank(fog, &n, &r, x, y, z, s, 0.34, 0.32, 0);
  }
  for (int i = 0; i < 9; ++i) {
    const double x = -24 + rng_next(&r) * 21;
    const double y = 1.2 + rng_next(&r) * 5;
    const double z = -32 - rng_next(&r) * 6;
    const double s = 4 + rng_next(&r) * 4;
    fog_bank(fog, &n, &r, x, y, z, s, 0.34, 0.45, 0);
  }
  fog_bank(fog, &n, &r, -13, 3.4, -28, 7, 0.34, 0.55, 0);
  fog_bank(fog, &n, &r, -7, 6.5, -30, 6, 0.26, 0.5, 0);
  fog_bank(fog, &n, &r, -18, 1.8, -24, 6, 0.3, 0.4, 0);
  for (int i = 0; i < 22; ++i) {
    const double x = -90 + rng_next(&r) * 180;
    const double z = -110 + rng_next(&r) * 200;
    if (hypot2(x, z) > 46) {
      const double y = 1 + rng_next(&r) * 3;
      const double s = 14 + rng_next(&r) * 20;
      fog_bank(fog, &n, &r, x, y, z, s, 0.34, 0.22, 0);
    }
  }
  for (int i = 0; i < 8; ++i) {
    const double x = -36 + rng_next(&r) * 56;
    const double y = 0.7 + rng_next(&r) * 0.5;
    const double z = -10 - rng_next(&r) * 6;
    const double s = 4 + rng_next(&r) * 4;
    fog_bank(fog, &n, &r, x, y, z, s, 0.12, 0.2, 0);
  }
  fog_bank(fog, &n, &r, -26, 40, 5, 12, 0.4, 0.55, 0);
  fog_bank(fog, &n, &r, -27, 48, 6, 15, 0.55, 0.55, 0);
  fog_bank(fog, &n, &r, -22, 34, 12, 8, 0.25, 0.5, 0);
  return n;
}

/* -------------------------------------------------------------------------- *
 * Collision (same boxes as the geometry)
 * -------------------------------------------------------------------------- */

#define WALKER_RADIUS 0.28
#define WALKER_STEP 0.42

static bool near_box(const collider_t* k, double x, double z)
{
  const double dx = x - k->x, dz = z - k->z;
  const double ex = fmax(fabs(k->c * dx - k->s * dz) - k->hx, 0);
  const double ez = fmax(fabs(k->s * dx + k->c * dz) - k->hz, 0);
  return ex * ex + ez * ez < WALKER_RADIUS * WALKER_RADIUS;
}

/* Floor that carries the body (a disc of WALKER_RADIUS): stepping off a ledge
 * only drops once the whole body has cleared it. */
static double ground_at(double x, double z, double feet)
{
  double best = -10;
  for (uint32_t i = 0; i < state.collider_count; ++i) {
    const collider_t* k = &state.colliders[i];
    if (k->y1 > feet + WALKER_STEP || k->y1 <= best) {
      continue;
    }
    if (near_box(k, x, z)) {
      best = k->y1;
    }
  }
  return best;
}

/* Floor directly under a point: keeps the walker back from water and drops */
static double floor_at(double x, double z, double feet)
{
  double best = -10;
  for (uint32_t i = 0; i < state.collider_count; ++i) {
    const collider_t* k = &state.colliders[i];
    if (k->y1 > feet + WALKER_STEP || k->y1 <= best) {
      continue;
    }
    const double dx = x - k->x, dz = z - k->z;
    if (fabs(k->c * dx - k->s * dz) <= k->hx
        && fabs(k->s * dx + k->c * dz) <= k->hz) {
      best = k->y1;
    }
  }
  return best;
}

static bool blocked_at(double x, double z, double feet)
{
  for (uint32_t i = 0; i < state.collider_count; ++i) {
    const collider_t* k = &state.colliders[i];
    if (k->y1 <= feet + WALKER_STEP || k->y0 >= feet + 1.75) {
      continue;
    }
    if (near_box(k, x, z)) {
      return true;
    }
  }
  return false;
}

/* Walkable if the body is clear at the height it would end up at, with dry
 * floor under the feet */
static bool walkable(double x, double z, double feet)
{
  const double g = ground_at(x, z, feet);
  if (g < 0.1 || g < feet - 0.75 || blocked_at(x, z, g)) {
    return false;
  }
  for (int i = 0; i < 5; ++i) {
    const double e = floor_at(x
                                + (i == 0 ? 0.2 :
                                   i == 1 ? -0.2 :
                                            0),
                              z
                                + (i == 2 ? 0.2 :
                                   i == 3 ? -0.2 :
                                            0),
                              feet);
    if (e < 0.1 || e < feet - 0.75) {
      return false;
    }
  }
  return true;
}

/* -------------------------------------------------------------------------- *
 * GPU helpers
 * -------------------------------------------------------------------------- */

static WGPUStringView str_view(const char* s)
{
  return (WGPUStringView){s, strlen(s)};
}

static WGPUBuffer create_buffer(const char* label, uint64_t size,
                                WGPUBufferUsage usage)
{
  WGPUBuffer buffer = wgpuDeviceCreateBuffer(
    state.wgpu_context->device, &(WGPUBufferDescriptor){
                                  .label = str_view(label),
                                  .usage = usage | WGPUBufferUsage_CopyDst,
                                  .size  = (size + 3) & ~(uint64_t)3,
                                });
  ASSERT(buffer);
  return buffer;
}

static WGPUBuffer create_buffer_init(const char* label, const void* data,
                                     size_t size, WGPUBufferUsage usage)
{
  WGPUBuffer buffer = create_buffer(label, size ? size : 4, usage);
  if (size) {
    wgpuQueueWriteBuffer(state.wgpu_context->queue, buffer, 0, data, size);
  }
  return buffer;
}

static WGPUTextureView create_view(WGPUTexture texture,
                                   WGPUTextureFormat format,
                                   WGPUTextureViewDimension dim, uint32_t mip,
                                   uint32_t mips, uint32_t layer,
                                   uint32_t layers)
{
  WGPUTextureView view
    = wgpuTextureCreateView(texture, &(WGPUTextureViewDescriptor){
                                       .format          = format,
                                       .dimension       = dim,
                                       .baseMipLevel    = mip,
                                       .mipLevelCount   = mips,
                                       .baseArrayLayer  = layer,
                                       .arrayLayerCount = layers,
                                       .aspect          = WGPUTextureAspect_All,
                                     });
  ASSERT(view);
  return view;
}

static void create_texture(gpu_texture_t* t, const char* label,
                           WGPUTextureFormat format, uint32_t w, uint32_t h,
                           uint32_t depth, uint32_t mips, uint32_t samples,
                           WGPUTextureUsage usage,
                           WGPUTextureViewDimension view_dim)
{
  t->texture = wgpuDeviceCreateTexture(
    state.wgpu_context->device,
    &(WGPUTextureDescriptor){
      .label         = str_view(label),
      .usage         = usage,
      .dimension     = view_dim == WGPUTextureViewDimension_3D ?
                         WGPUTextureDimension_3D :
                         WGPUTextureDimension_2D,
      .size          = {w, h, depth},
      .format        = format,
      .mipLevelCount = mips,
      .sampleCount   = samples,
    });
  ASSERT(t->texture);
  t->view
    = create_view(t->texture, format, view_dim, 0, mips, 0,
                  view_dim == WGPUTextureViewDimension_2DArray ? depth : 1);
}

static void release_texture(gpu_texture_t* t)
{
  if (t->view) {
    wgpuTextureViewRelease(t->view);
    t->view = 0;
  }
  if (t->texture) {
    wgpuTextureDestroy(t->texture);
    wgpuTextureRelease(t->texture);
    t->texture = 0;
  }
}

static void release_buffer(WGPUBuffer* buffer)
{
  if (*buffer) {
    wgpuBufferDestroy(*buffer);
    wgpuBufferRelease(*buffer);
    *buffer = 0;
  }
}

static void release_bind_group(WGPUBindGroup* group)
{
  if (*group) {
    wgpuBindGroupRelease(*group);
    *group = 0;
  }
}

static uint32_t mip_count(uint32_t w, uint32_t h)
{
  uint32_t levels = 1;
  for (uint32_t s = MAX(w, h); s > 1; s >>= 1) {
    ++levels;
  }
  return levels;
}

static WGPUSampler create_sampler(WGPUAddressMode u, WGPUAddressMode v,
                                  uint16_t anisotropy, bool has_mips,
                                  WGPUCompareFunction compare)
{
  WGPUSampler sampler = wgpuDeviceCreateSampler(
    state.wgpu_context->device,
    &(WGPUSamplerDescriptor){
      .addressModeU = u,
      .addressModeV = v,
      .addressModeW = u,
      .magFilter    = WGPUFilterMode_Linear,
      .minFilter    = WGPUFilterMode_Linear,
      .mipmapFilter
      = has_mips ? WGPUMipmapFilterMode_Linear : WGPUMipmapFilterMode_Nearest,
      .lodMinClamp   = 0.0f,
      .lodMaxClamp   = 32.0f,
      .compare       = compare,
      .maxAnisotropy = anisotropy,
    });
  ASSERT(sampler);
  return sampler;
}

/* Concatenates the shader parts (ISO C99 limits string literal lengths) */
static WGPUShaderModule create_module(const char* const* parts, uint32_t n)
{
  size_t length = 1;
  for (uint32_t i = 0; i < n; ++i) {
    length += strlen(parts[i]) + 1;
  }
  char* code = (char*)checked_malloc(length);
  char* out  = code;
  for (uint32_t i = 0; i < n; ++i) {
    const size_t len = strlen(parts[i]);
    memcpy(out, parts[i], len);
    out += len;
    *out++ = '\n';
  }
  *out = '\0';
  WGPUShaderModule module
    = wgpu_create_shader_module(state.wgpu_context->device, code);
  ASSERT(module);
  free(code);
  return module;
}

#define MODULE(...)                                                            \
  create_module((const char* const[]){__VA_ARGS__},                            \
                (uint32_t)(sizeof((const char* const[]){__VA_ARGS__})          \
                           / sizeof(const char*)))

/* -------------------------------------------------------------------------- *
 * Samplers and uniform buffers
 * -------------------------------------------------------------------------- */

static void init_samplers(void)
{
  const WGPUAddressMode repeat   = WGPUAddressMode_Repeat;
  const WGPUAddressMode clamp    = WGPUAddressMode_ClampToEdge;
  const WGPUCompareFunction none = WGPUCompareFunction_Undefined;
  state.samplers.sky             = create_sampler(repeat, clamp, 1, true, none);
  state.samplers.repeat_aniso = create_sampler(repeat, repeat, 8, true, none);
  state.samplers.linear_clamp = create_sampler(clamp, clamp, 1, false, none);
  state.samplers.leaf         = create_sampler(clamp, clamp, 4, true, none);
  state.samplers.decal        = create_sampler(clamp, clamp, 8, true, none);
  state.samplers.shadow
    = create_sampler(clamp, clamp, 1, false, WGPUCompareFunction_LessEqual);
  state.samplers.noise      = create_sampler(repeat, repeat, 1, false, none);
  state.samplers.reflection = create_sampler(clamp, clamp, 16, true, none);
}

/* texture layer, metres per tile, roughness, metalness | tint, emissive */
static const float materials[MATERIAL_COUNT][2][4] = {
  {{0, 4.0f, 0.8f, 0}, {1, 1, 1, 0}},                     /* CONC */
  {{1, 3.0f, 0.76f, 0}, {0.9f, 0.92f, 0.95f, 0}},         /* DARK */
  {{2, 3.9f, 0.68f, 0}, {1, 1, 1, 0}},                    /* PAVING */
  {{3, 2.2f, 0.72f, 0}, {1, 1, 1, 0}},                    /* ROCK */
  {{4, 2.0f, 0.55f, 0}, {1, 1, 1, 0}},                    /* PAINT */
  {{5, 0.7f, 0.34f, 1}, {0.95f, 0.68f, 0.3f, 0}},         /* BRASS */
  {{5, 1.0f, 0.45f, 0.7f}, {0.13f, 0.14f, 0.16f, 0}},     /* METAL */
  {{6, 1.1f, 0.9f, 0}, {1, 1, 1, 0}},                     /* BARK */
  {{4, 9.0f, 0.22f, 0}, {0.85f, 0.016f, 0.008f, 0.035f}}, /* RED */
  {{7, 1.6f, 0.9f, 0}, {1, 1, 1, 0}},                     /* SOIL */
  {{4, 1.0f, 0.5f, 0}, {1.0f, 0.72f, 0.4f, 16}},          /* LAMP */
  {{1, 8.0f, 0.7f, 0}, {0.75f, 0.8f, 0.88f, 0}},          /* CITY */
  {{1, 5.0f, 0.5f, 0}, {0.6f, 0.66f, 0.76f, 0}},          /* ROOF */
  {{3, 9.0f, 0.85f, 0}, {0.9f, 0.96f, 0.9f, 0}},          /* ISLAND */
  {{0, 7.0f, 0.7f, 0}, {1.75f, 1.75f, 1.7f, 0}},          /* WHITE (masonry) */
  {{4, 1.0f, 0.4f, 0}, {1.0f, 0.52f, 0.2f, 2.2f}},        /* WARM */
  {{1, 1.3f, 0.6f, 0}, {0.42f, 0.44f, 0.48f, 0}},         /* ASPHALT */
};

#define SUN_BAKE_SLOT 0u /* light_vp slot of the sun shadow map */
#define BAKE_VIEWS (BAKE_SKY_SAMPLES + MAX_LAMPS * BAKE_LAMP_SAMPLES)

static void init_uniform_buffers(void)
{
  const WGPUBufferUsage usage = WGPUBufferUsage_Uniform;
  state.buffers.frame
    = create_buffer("Frame uniforms", sizeof(frame_uniforms_t), usage);
  state.buffers.frame_reflection = create_buffer(
    "Reflection frame uniforms", sizeof(frame_uniforms_t), usage);
  mat4 identity                = GLM_MAT4_IDENTITY_INIT;
  state.buffers.model_identity = create_buffer_init(
    "Identity model matrix", identity, sizeof(mat4), usage);
  state.buffers.model_walker
    = create_buffer_init("Walker model matrix", identity, sizeof(mat4), usage);

  float mats[2][24][4] = {0};
  for (uint32_t i = 0; i < MATERIAL_COUNT; ++i) {
    memcpy(mats[0][i], materials[i][0], sizeof(vec4));
    memcpy(mats[1][i], materials[i][1], sizeof(vec4));
  }
  state.buffers.materials
    = create_buffer_init("Materials", mats, sizeof(mats), usage);
  state.buffers.sim
    = create_buffer("Leaf simulation uniforms", sizeof(sim_uniforms_t), usage);
  state.buffers.light_vp = create_buffer(
    "Light view-projections", (1 + BAKE_VIEWS) * UNIFORM_ALIGN, usage);
  state.buffers.bake = create_buffer("Lightmap bake uniforms",
                                     BAKE_VIEWS * UNIFORM_ALIGN, usage);
  state.buffers.gen
    = create_buffer("Texture generation uniforms",
                    (MATERIAL_LAYERS + NOISE_SIZE) * UNIFORM_ALIGN, usage);
  state.buffers.skygen      = create_buffer("Sky uniforms", 16, usage);
  state.buffers.down_params = create_buffer(
    "Bloom downsample uniforms", BLOOM_LEVELS * UNIFORM_ALIGN, usage);
  state.buffers.up_params = create_buffer("Bloom upsample uniforms",
                                          BLOOM_LEVELS * UNIFORM_ALIGN, usage);
  for (uint32_t i = 0; i < MATERIAL_LAYERS + NOISE_SIZE; ++i) {
    const float params[4]
      = {i < MATERIAL_LAYERS ?
           (float)i :
           ((float)(i - MATERIAL_LAYERS) + 0.5f) / (float)NOISE_SIZE,
         0, 0, 0};
    wgpuQueueWriteBuffer(state.wgpu_context->queue, state.buffers.gen,
                         (uint64_t)i * UNIFORM_ALIGN, params, sizeof(params));
  }
}

/* -------------------------------------------------------------------------- *
 * Bind group layouts
 * -------------------------------------------------------------------------- */

#define VS WGPUShaderStage_Vertex
#define FS WGPUShaderStage_Fragment
#define CS WGPUShaderStage_Compute

#define BGL_UNIFORM(b, vis, dynamic)                                           \
  {                                                                            \
    .binding = (b), .visibility = (vis),                                       \
    .buffer                                                                    \
      = {.type = WGPUBufferBindingType_Uniform, .hasDynamicOffset = (dynamic)} \
  }
#define BGL_STORAGE(b, kind)                                                   \
  {                                                                            \
    .binding = (b), .visibility = CS, .buffer = {.type = (kind)}               \
  }
#define BGL_TEXTURE(b, vis, kind, dim)                                         \
  {                                                                            \
    .binding = (b), .visibility = (vis),                                       \
    .texture = {.sampleType    = WGPUTextureSampleType_##kind,                 \
                .viewDimension = WGPUTextureViewDimension_##dim}               \
  }
#define BGL_SAMPLER(b, vis, kind)                                              \
  {                                                                            \
    .binding = (b), .visibility = (vis),                                       \
    .sampler = {.type = WGPUSamplerBindingType_##kind}                         \
  }

static WGPUBindGroupLayout create_bgl(const char* label,
                                      const WGPUBindGroupLayoutEntry* entries,
                                      uint32_t count)
{
  WGPUBindGroupLayout layout = wgpuDeviceCreateBindGroupLayout(
    state.wgpu_context->device, &(WGPUBindGroupLayoutDescriptor){
                                  .label      = str_view(label),
                                  .entryCount = count,
                                  .entries    = entries,
                                });
  ASSERT(layout);
  return layout;
}

#define CREATE_BGL(label, ...)                                                 \
  create_bgl(                                                                  \
    label, (const WGPUBindGroupLayoutEntry[]){__VA_ARGS__},                    \
    (uint32_t)(sizeof((const WGPUBindGroupLayoutEntry[]){__VA_ARGS__})         \
               / sizeof(WGPUBindGroupLayoutEntry)))

static void init_bind_group_layouts(void)
{
  state.layouts.global = CREATE_BGL(
    "Scene bind group layout", BGL_UNIFORM(0, VS | FS, false),
    BGL_TEXTURE(1, FS, Float, 2D), BGL_TEXTURE(2, FS, Float, 2D),
    BGL_SAMPLER(3, FS, Filtering), BGL_TEXTURE(4, FS, Depth, 2D),
    BGL_SAMPLER(5, FS, Comparison), BGL_TEXTURE(6, FS, Float, 2D),
    BGL_SAMPLER(7, FS, Filtering), BGL_TEXTURE(8, VS | FS, Float, 2D),
    BGL_SAMPLER(9, VS | FS, Filtering));
  state.layouts.model
    = CREATE_BGL("Model bind group layout", BGL_UNIFORM(0, VS, false));
  state.layouts.statics
    = CREATE_BGL("Static bind group layout", BGL_UNIFORM(0, VS, false),
                 BGL_TEXTURE(1, FS, Float, 2DArray),
                 BGL_TEXTURE(2, FS, Float, 2DArray), BGL_UNIFORM(3, FS, false));
  state.layouts.decal
    = CREATE_BGL("Decal bind group layout", BGL_UNIFORM(0, VS, false),
                 BGL_TEXTURE(1, FS, Float, 2D), BGL_SAMPLER(2, FS, Filtering));
  state.layouts.leaf
    = CREATE_BGL("Leaf bind group layout", BGL_TEXTURE(0, FS, Float, 2D),
                 BGL_SAMPLER(1, FS, Filtering));
  state.layouts.reflection
    = CREATE_BGL("Reflection bind group layout", BGL_TEXTURE(0, FS, Float, 2D),
                 BGL_SAMPLER(1, FS, Filtering));
  state.layouts.light_vp
    = CREATE_BGL("Light matrix bind group layout", BGL_UNIFORM(0, VS, true));
  state.layouts.bake = CREATE_BGL(
    "Bake bind group layout", BGL_UNIFORM(0, FS, true),
    BGL_TEXTURE(1, FS, UnfilterableFloat, 2D), BGL_TEXTURE(2, FS, Float, 2D),
    BGL_TEXTURE(3, FS, Depth, 2D), BGL_SAMPLER(4, FS, Comparison));
  state.layouts.dilate
    = CREATE_BGL("Dilate bind group layout", BGL_TEXTURE(0, FS, Float, 2D),
                 BGL_TEXTURE(1, FS, UnfilterableFloat, 2D));
  state.layouts.sim
    = CREATE_BGL("Simulation bind group layout", BGL_UNIFORM(0, CS, false),
                 BGL_STORAGE(1, WGPUBufferBindingType_ReadOnlyStorage),
                 BGL_STORAGE(2, WGPUBufferBindingType_Storage),
                 BGL_TEXTURE(3, CS, Float, 2D), BGL_SAMPLER(4, CS, Filtering));
  state.layouts.post_depth = CREATE_BGL(
    "Scene depth bind group layout", BGL_TEXTURE(0, FS, UnfilterableFloat, 2D));
  state.layouts.decode[0]
    = CREATE_BGL("Decode bind group layout", BGL_TEXTURE(0, FS, Float, 2D),
                 BGL_TEXTURE(1, FS, Depth, 2D));
  state.layouts.decode[1] = CREATE_BGL(
    "Multisampled decode bind group layout", BGL_TEXTURE(0, FS, Float, 2D),
    {.binding    = 1,
     .visibility = FS,
     .texture    = {.sampleType    = WGPUTextureSampleType_Depth,
                    .viewDimension = WGPUTextureViewDimension_2D,
                    .multisampled  = true}});
  state.layouts.down
    = CREATE_BGL("Bloom bind group layout", BGL_TEXTURE(0, FS, Float, 2D),
                 BGL_SAMPLER(1, FS, Filtering), BGL_UNIFORM(2, FS, true));
  state.layouts.composite
    = CREATE_BGL("Composite bind group layout", BGL_UNIFORM(0, FS, false),
                 BGL_TEXTURE(1, FS, Float, 2D), BGL_TEXTURE(2, FS, Float, 2D),
                 BGL_TEXTURE(3, FS, Float, 2D), BGL_SAMPLER(4, FS, Filtering));
  state.layouts.skygen
    = CREATE_BGL("Sky generation bind group layout", BGL_UNIFORM(0, FS, false),
                 BGL_TEXTURE(1, FS, Float, 3D), BGL_SAMPLER(2, FS, Filtering));
  state.layouts.gen       = CREATE_BGL("Texture generation bind group layout",
                                       BGL_UNIFORM(0, FS, true));
  state.layouts.normalgen = CREATE_BGL(
    "Normal generation bind group layout", BGL_UNIFORM(0, FS, true),
    BGL_TEXTURE(1, FS, Float, 2DArray), BGL_SAMPLER(2, FS, Filtering));
  state.layouts.mip
    = CREATE_BGL("Mipmap bind group layout", BGL_TEXTURE(0, FS, Float, 2D),
                 BGL_SAMPLER(1, FS, Filtering));
}

/* -------------------------------------------------------------------------- *
 * Pipelines
 * -------------------------------------------------------------------------- */

static WGPUPipelineLayout create_pipeline_layout(WGPUBindGroupLayout a,
                                                 WGPUBindGroupLayout b)
{
  const WGPUBindGroupLayout groups[2] = {a, b};
  WGPUPipelineLayout layout           = wgpuDeviceCreatePipelineLayout(
    state.wgpu_context->device, &(WGPUPipelineLayoutDescriptor){
                                  .bindGroupLayoutCount = a ? (b ? 2 : 1) : 0,
                                  .bindGroupLayouts     = groups,
                                });
  ASSERT(layout);
  return layout;
}

typedef struct {
  const char* label;
  WGPUShaderModule module;
  const char* vs;
  const char* fs; /* NULL: depth only */
  WGPUBindGroupLayout groups[2];
  uint32_t buffer_count;
  const WGPUVertexBufferLayout* buffers;
  WGPUPrimitiveTopology topology; /* 0: triangle list */
  WGPUCullMode cull;
  bool front_cw;
  uint32_t target_count;
  WGPUTextureFormat formats[2];
  const WGPUBlendState* blend;
  WGPUTextureFormat depth_format; /* 0: no depth */
  bool depth_write;
  WGPUCompareFunction depth_compare; /* 0: less-equal */
  int32_t depth_bias;
  float depth_bias_slope;
  uint32_t samples; /* 0: 1 */
  bool a2c;
} pipeline_desc_t;

static WGPURenderPipeline create_pipeline(const pipeline_desc_t* d)
{
  WGPUColorTargetState targets[2] = {0};
  for (uint32_t i = 0; i < d->target_count; ++i) {
    targets[i] = (WGPUColorTargetState){
      .format    = d->formats[i],
      .blend     = d->blend,
      .writeMask = WGPUColorWriteMask_All,
    };
  }
  WGPUFragmentState fragment = {
    .module      = d->module,
    .entryPoint  = d->fs ? str_view(d->fs) : (WGPUStringView){0},
    .targetCount = d->target_count,
    .targets     = targets,
  };
  WGPUDepthStencilState depth = {
    .format = d->depth_format,
    .depthWriteEnabled
    = d->depth_write ? WGPUOptionalBool_True : WGPUOptionalBool_False,
    .depthCompare
    = d->depth_compare ? d->depth_compare : WGPUCompareFunction_LessEqual,
    .depthBias           = d->depth_bias,
    .depthBiasSlopeScale = d->depth_bias_slope,
  };
  WGPUPipelineLayout layout
    = create_pipeline_layout(d->groups[0], d->groups[1]);
  WGPURenderPipeline pipeline = wgpuDeviceCreateRenderPipeline(
    state.wgpu_context->device,
    &(WGPURenderPipelineDescriptor){
      .label  = str_view(d->label),
      .layout = layout,
      .vertex = {
        .module      = d->module,
        .entryPoint  = str_view(d->vs),
        .bufferCount = d->buffer_count,
        .buffers     = d->buffers,
      },
      .primitive = {
        .topology  = d->topology ? d->topology :
                                   WGPUPrimitiveTopology_TriangleList,
        .cullMode  = d->cull ? d->cull : WGPUCullMode_None,
        .frontFace = d->front_cw ? WGPUFrontFace_CW : WGPUFrontFace_CCW,
      },
      .depthStencil = d->depth_format ? &depth : NULL,
      .multisample  = {
        .count                  = d->samples ? d->samples : 1,
        .mask                   = 0xFFFFFFFF,
        .alphaToCoverageEnabled = d->a2c,
      },
      .fragment = d->fs ? &fragment : NULL,
    });
  ASSERT(pipeline);
  wgpuPipelineLayoutRelease(layout);
  return pipeline;
}

static const WGPUBlendState blend_alpha = {
  .color = {WGPUBlendOperation_Add, WGPUBlendFactor_SrcAlpha,
            WGPUBlendFactor_OneMinusSrcAlpha},
  .alpha = {WGPUBlendOperation_Add, WGPUBlendFactor_SrcAlpha,
            WGPUBlendFactor_OneMinusSrcAlpha},
};
static const WGPUBlendState blend_premultiplied = {
  .color = {WGPUBlendOperation_Add, WGPUBlendFactor_One,
            WGPUBlendFactor_OneMinusSrcAlpha},
  .alpha = {WGPUBlendOperation_Add, WGPUBlendFactor_One,
            WGPUBlendFactor_OneMinusSrcAlpha},
};
static const WGPUBlendState blend_additive = {
  .color = {WGPUBlendOperation_Add, WGPUBlendFactor_One, WGPUBlendFactor_One},
  .alpha = {WGPUBlendOperation_Add, WGPUBlendFactor_One, WGPUBlendFactor_One},
};

#define ATTR(loc, fmt, off)                                                    \
  {.shaderLocation = (loc), .format = WGPUVertexFormat_##fmt, .offset = (off)}

#define VB_LAYOUT(stride, step, attrs)                                         \
  {.arrayStride    = (stride),                                                 \
   .stepMode       = WGPUVertexStepMode_##step,                                \
   .attributeCount = ARRAY_SIZE(attrs),                                        \
   .attributes     = (attrs)}

/* Scene pipelines: variant 0 renders single sampled, variant 1 with 4x MSAA.
 * The reflection pass is single sampled and mirrored (reversed winding). */
static void init_scene_pipelines(void)
{
  const WGPUVertexAttribute mesh_attrs[] = {
    ATTR(0, Float32x3, offsetof(vertex_t, position)),
    ATTR(1, Float32x3, offsetof(vertex_t, normal)),
    ATTR(2, Float32x2, offsetof(vertex_t, uv)),
    ATTR(3, Float32x2, offsetof(vertex_t, lm)),
    ATTR(4, Unorm8x4, offsetof(vertex_t, mat)),
  };
  const WGPUVertexAttribute corner_attrs[]   = {ATTR(0, Float32x2, 0)};
  const WGPUVertexAttribute instance_attrs[] = {
    ATTR(1, Float32x4, offsetof(leaf_instance_t, position_size)),
    ATTR(2, Float32x4, offsetof(leaf_instance_t, rotation)),
    ATTR(3, Float32x4, offsetof(leaf_instance_t, data)),
  };
  const WGPUVertexAttribute particle_attrs[]
    = {ATTR(1, Float32x4, 0), ATTR(2, Float32x4, 16)};
  const WGPUVertexAttribute wire_attrs[]
    = {ATTR(0, Float32x3, 0), ATTR(1, Float32x3, 12), ATTR(2, Float32x2, 24)};
  const WGPUVertexAttribute water_attrs[] = {ATTR(0, Float32x2, 0)};

  const WGPUVertexBufferLayout mesh_layout
    = VB_LAYOUT(sizeof(vertex_t), Vertex, mesh_attrs);
  const WGPUVertexBufferLayout leaf_layouts[2] = {
    VB_LAYOUT(8, Vertex, corner_attrs),
    VB_LAYOUT(sizeof(leaf_instance_t), Instance, instance_attrs),
  };
  const WGPUVertexBufferLayout falling_layouts[2] = {
    VB_LAYOUT(8, Vertex, corner_attrs),
    VB_LAYOUT(32, Instance, particle_attrs),
  };
  const WGPUVertexBufferLayout wire_layout  = VB_LAYOUT(32, Vertex, wire_attrs);
  const WGPUVertexBufferLayout water_layout = VB_LAYOUT(8, Vertex, water_attrs);

  WGPUShaderModule static_module = MODULE(
    frame_wgsl, globals_wgsl, sky_lib_wgsl, light_lib_wgsl, static_vs_wgsl,
    static_fs_wgsl_part1, static_fs_wgsl_part2, static_fs_wgsl_part3);
  WGPUShaderModule glass_module
    = MODULE(frame_wgsl, globals_wgsl, sky_lib_wgsl, light_lib_wgsl,
             static_vs_wgsl, glass_fs_wgsl);
  WGPUShaderModule decal_module
    = MODULE(frame_wgsl, globals_wgsl, sky_lib_wgsl, light_lib_wgsl,
             static_vs_wgsl, decal_fs_wgsl);
  WGPUShaderModule leaf_module
    = MODULE(frame_wgsl, globals_wgsl, sky_lib_wgsl, light_lib_wgsl,
             leaf_vs_wgsl, leaf_fs_wgsl);
  WGPUShaderModule wire_module
    = MODULE(frame_wgsl, globals_wgsl, sky_lib_wgsl, wire_wgsl);
  WGPUShaderModule sky_module
    = MODULE(frame_wgsl, globals_wgsl, sky_lib_wgsl, skydome_wgsl);
  WGPUShaderModule water_module = MODULE(frame_wgsl, globals_wgsl, sky_lib_wgsl,
                                         light_lib_wgsl, water_wgsl);

  pipeline_desc_t d = {
    .target_count = 1,
    .formats      = {HDR_FORMAT},
    .depth_format = DEPTH_FORMAT,
    .depth_write  = true,
  };
  for (uint32_t i = 0; i < 2; ++i) {
    d.samples  = i ? 4 : 1;
    d.cull     = WGPUCullMode_Back;
    d.front_cw = false;
    d.a2c      = false;

    d.label                    = "Static world pipeline";
    d.module                   = static_module;
    d.vs                       = "vs_main";
    d.fs                       = "fs_main";
    d.groups[0]                = state.layouts.global;
    d.groups[1]                = state.layouts.statics;
    d.buffer_count             = 1;
    d.buffers                  = &mesh_layout;
    state.pipelines.statics[i] = create_pipeline(&d);
    d.label                    = "Glass curtain wall pipeline";
    d.module                   = glass_module;
    d.groups[1]                = state.layouts.model;
    state.pipelines.glass[i]   = create_pipeline(&d);
    if (i == 0) {
      d.front_cw                         = true;
      state.pipelines.glass_reflection   = create_pipeline(&d);
      d.module                           = static_module;
      d.groups[1]                        = state.layouts.statics;
      state.pipelines.statics_reflection = create_pipeline(&d);
      d.front_cw                         = false;
    }

    d.cull                  = WGPUCullMode_None;
    d.label                 = "Leaf pipeline";
    d.module                = leaf_module;
    d.vs                    = "vs_static";
    d.groups[1]             = state.layouts.leaf;
    d.topology              = WGPUPrimitiveTopology_TriangleStrip;
    d.buffer_count          = 2;
    d.buffers               = leaf_layouts;
    state.pipelines.leaf[i] = create_pipeline(&d);
    d.a2c                   = i == 1;
    if (i == 1) {
      state.pipelines.leaf_a2c = create_pipeline(&d);
    }
    d.a2c                      = false;
    d.label                    = "Falling leaf pipeline";
    d.vs                       = "vs_falling";
    d.buffers                  = falling_layouts;
    state.pipelines.falling[i] = create_pipeline(&d);
    if (i == 1) {
      d.a2c                       = true;
      state.pipelines.falling_a2c = create_pipeline(&d);
      d.a2c                       = false;
    }

    d.label                 = "Wire pipeline";
    d.module                = wire_module;
    d.vs                    = "vs_main";
    d.groups[1]             = 0;
    d.topology              = WGPUPrimitiveTopology_TriangleList;
    d.buffer_count          = 1;
    d.buffers               = &wire_layout;
    state.pipelines.wire[i] = create_pipeline(&d);
    if (i == 1) {
      d.a2c                    = true;
      state.pipelines.wire_a2c = create_pipeline(&d);
      d.a2c                    = false;
    }

    d.label                  = "Water pipeline";
    d.module                 = water_module;
    d.groups[1]              = state.layouts.reflection;
    d.topology               = WGPUPrimitiveTopology_TriangleStrip;
    d.buffers                = &water_layout;
    state.pipelines.water[i] = create_pipeline(&d);

    d.label                = "Sky pipeline";
    d.module               = sky_module;
    d.groups[1]            = 0;
    d.topology             = WGPUPrimitiveTopology_TriangleList;
    d.buffer_count         = 0;
    d.depth_write          = false;
    state.pipelines.sky[i] = create_pipeline(&d);

    d.label                  = "Decal pipeline";
    d.module                 = decal_module;
    d.groups[1]              = state.layouts.decal;
    d.buffer_count           = 1;
    d.buffers                = &mesh_layout;
    d.blend                  = &blend_alpha;
    d.depth_bias             = -4;
    d.depth_bias_slope       = -2.0f;
    state.pipelines.decal[i] = create_pipeline(&d);
    d.blend                  = NULL;
    d.depth_bias             = 0;
    d.depth_bias_slope       = 0.0f;
    d.depth_write            = true;
  }

  wgpuShaderModuleRelease(static_module);
  wgpuShaderModuleRelease(glass_module);
  wgpuShaderModuleRelease(decal_module);
  wgpuShaderModuleRelease(leaf_module);
  wgpuShaderModuleRelease(wire_module);
  wgpuShaderModuleRelease(sky_module);
  wgpuShaderModuleRelease(water_module);
}

/* Shadow maps, lightmap bake and falling leaf simulation */
static void init_bake_pipelines(void)
{
  const WGPUVertexAttribute position_attrs[]
    = {ATTR(0, Float32x3, offsetof(vertex_t, position))};
  const WGPUVertexAttribute surface_attrs[] = {
    ATTR(0, Float32x3, offsetof(vertex_t, position)),
    ATTR(1, Float32x3, offsetof(vertex_t, normal)),
    ATTR(3, Float32x2, offsetof(vertex_t, lm)),
  };
  const WGPUVertexAttribute corner_attrs[]      = {ATTR(0, Float32x2, 0)};
  const WGPUVertexAttribute shadow_leaf_attrs[] = {
    ATTR(1, Float32x4, offsetof(leaf_instance_t, position_size)),
    ATTR(2, Float32x4, offsetof(leaf_instance_t, rotation)),
  };
  const WGPUVertexAttribute bake_leaf_attrs[] = {
    ATTR(1, Float32x4, offsetof(leaf_instance_t, position_size)),
    ATTR(3, Float32x4, offsetof(leaf_instance_t, data)),
  };
  const WGPUVertexBufferLayout position_layout
    = VB_LAYOUT(sizeof(vertex_t), Vertex, position_attrs);
  const WGPUVertexBufferLayout surface_layout
    = VB_LAYOUT(sizeof(vertex_t), Vertex, surface_attrs);
  const WGPUVertexBufferLayout shadow_leaf_layouts[2] = {
    VB_LAYOUT(8, Vertex, corner_attrs),
    VB_LAYOUT(sizeof(leaf_instance_t), Instance, shadow_leaf_attrs),
  };
  const WGPUVertexBufferLayout bake_leaf_layout
    = VB_LAYOUT(sizeof(leaf_instance_t), Instance, bake_leaf_attrs);

  WGPUShaderModule depth_module      = MODULE(depth_wgsl);
  WGPUShaderModule depth_leaf_module = MODULE(depth_leaf_wgsl);
  WGPUShaderModule gbuffer_module    = MODULE(bake_gbuffer_wgsl);
  WGPUShaderModule bake_module       = MODULE(fullscreen_wgsl, bake_wgsl);
  WGPUShaderModule dilate_module     = MODULE(fullscreen_wgsl, dilate_wgsl);

  pipeline_desc_t d = {
    .label            = "Shadow map pipeline",
    .module           = depth_module,
    .vs               = "vs_main",
    .groups           = {state.layouts.light_vp},
    .buffer_count     = 1,
    .buffers          = &position_layout,
    .depth_format     = DEPTH_FORMAT,
    .depth_write      = true,
    .depth_compare    = WGPUCompareFunction_Less,
    .depth_bias       = 2,
    .depth_bias_slope = 1.2f,
  };
  state.pipelines.depth      = create_pipeline(&d);
  d.label                    = "Leaf shadow pipeline";
  d.module                   = depth_leaf_module;
  d.fs                       = "fs_main";
  d.groups[1]                = state.layouts.leaf;
  d.topology                 = WGPUPrimitiveTopology_TriangleStrip;
  d.buffer_count             = 2;
  d.buffers                  = shadow_leaf_layouts;
  state.pipelines.depth_leaf = create_pipeline(&d);

  pipeline_desc_t g = {
    .label        = "Lightmap G-buffer pipeline",
    .module       = gbuffer_module,
    .vs           = "vs_surface",
    .fs           = "fs_main",
    .buffer_count = 1,
    .buffers      = &surface_layout,
    .target_count = 2,
    .formats      = {GBUFFER_POS_FORMAT, HDR_FORMAT},
  };
  state.pipelines.bake_surface = create_pipeline(&g);
  g.label                      = "Lightmap vertex pipeline";
  g.topology                   = WGPUPrimitiveTopology_PointList;
  state.pipelines.bake_point   = create_pipeline(&g);
  g.label                      = "Lightmap leaf pipeline";
  g.vs                         = "vs_leaf";
  g.buffers                    = &bake_leaf_layout;
  state.pipelines.bake_leaf    = create_pipeline(&g);

  state.pipelines.bake   = create_pipeline(&(pipeline_desc_t){
    .label        = "Lightmap bake pipeline",
    .module       = bake_module,
    .vs           = "vs_fullscreen",
    .fs           = "fs_main",
    .groups       = {state.layouts.bake},
    .target_count = 1,
    .formats      = {HDR_FORMAT},
    .blend        = &blend_additive,
  });
  state.pipelines.dilate = create_pipeline(&(pipeline_desc_t){
    .label        = "Lightmap dilate pipeline",
    .module       = dilate_module,
    .vs           = "vs_fullscreen",
    .fs           = "fs_main",
    .groups       = {state.layouts.dilate},
    .target_count = 1,
    .formats      = {HDR_FORMAT},
  });

  WGPUShaderModule sim_module = MODULE(sim_wgsl);
  WGPUPipelineLayout layout   = create_pipeline_layout(state.layouts.sim, 0);
  state.pipelines.sim         = wgpuDeviceCreateComputePipeline(
    state.wgpu_context->device,
    &(WGPUComputePipelineDescriptor){
      .label   = STRVIEW("Falling leaf simulation pipeline"),
      .layout  = layout,
      .compute = {.module = sim_module, .entryPoint = STRVIEW("cs_main")},
    });
  ASSERT(state.pipelines.sim);
  wgpuPipelineLayoutRelease(layout);

  wgpuShaderModuleRelease(depth_module);
  wgpuShaderModuleRelease(depth_leaf_module);
  wgpuShaderModuleRelease(gbuffer_module);
  wgpuShaderModuleRelease(bake_module);
  wgpuShaderModuleRelease(dilate_module);
  wgpuShaderModuleRelease(sim_module);
}

static WGPURenderPipeline create_screen_pipeline(const char* label,
                                                 WGPUShaderModule module,
                                                 WGPUBindGroupLayout layout,
                                                 WGPUTextureFormat format,
                                                 const WGPUBlendState* blend)
{
  return create_pipeline(&(pipeline_desc_t){
    .label        = label,
    .module       = module,
    .vs           = "vs_fullscreen",
    .fs           = "fs_main",
    .groups       = {layout},
    .target_count = 1,
    .formats      = {format},
    .blend        = blend,
  });
}

/* Fog, beams, volumes, post processing and procedural textures */
static void init_post_pipelines(void)
{
  const WGPUVertexAttribute corner_attrs[] = {ATTR(0, Float32x2, 0)};
  const WGPUVertexAttribute bank_attrs[]
    = {ATTR(1, Float32x4, 0), ATTR(2, Float32x4, 16)};
  const WGPUVertexAttribute cone_attrs[]
    = {ATTR(0, Float32x3, 0), ATTR(1, Float32x3, 12)};
  const WGPUVertexBufferLayout fog_layouts[2] = {
    VB_LAYOUT(8, Vertex, corner_attrs),
    VB_LAYOUT(32, Instance, bank_attrs),
  };
  const WGPUVertexBufferLayout beam_layout = VB_LAYOUT(24, Vertex, cone_attrs);

  WGPUShaderModule fog_module
    = MODULE(frame_wgsl, globals_wgsl, sky_lib_wgsl, fog_wgsl);
  WGPUShaderModule beam_module = MODULE(frame_wgsl, beam_wgsl);
  pipeline_desc_t d            = {
    .label        = "Fog bank pipeline",
    .module       = fog_module,
    .vs           = "vs_main",
    .fs           = "fs_main",
    .groups       = {state.layouts.global, state.layouts.post_depth},
    .buffer_count = 2,
    .buffers      = fog_layouts,
    .topology     = WGPUPrimitiveTopology_TriangleStrip,
    .target_count = 1,
    .formats      = {HDR_FORMAT},
    .blend        = &blend_premultiplied,
  };
  state.pipelines.fog  = create_pipeline(&d);
  d.label              = "Lighthouse beam pipeline";
  d.module             = beam_module;
  d.buffer_count       = 1;
  d.buffers            = &beam_layout;
  d.topology           = WGPUPrimitiveTopology_TriangleList;
  d.blend              = &blend_additive;
  state.pipelines.beam = create_pipeline(&d);

  WGPUShaderModule volume_module
    = MODULE(frame_wgsl, fullscreen_wgsl, volume_wgsl);
  d.label                = "Light volume pipeline";
  d.module               = volume_module;
  d.vs                   = "vs_fullscreen";
  d.buffer_count         = 0;
  d.blend                = NULL;
  state.pipelines.volume = create_pipeline(&d);
  wgpuShaderModuleRelease(fog_module);
  wgpuShaderModuleRelease(beam_module);
  wgpuShaderModuleRelease(volume_module);

  for (uint32_t i = 0; i < 2; ++i) {
    WGPUShaderModule decode_module
      = MODULE(fullscreen_wgsl, i ? decode_depth_ms_wgsl : decode_depth_wgsl,
               decode_wgsl);
    state.pipelines.decode[i] = create_pipeline(&(pipeline_desc_t){
      .label        = "Resolve decode pipeline",
      .module       = decode_module,
      .vs           = "vs_fullscreen",
      .fs           = "fs_main",
      .groups       = {state.layouts.decode[i]},
      .target_count = 2,
      .formats      = {HDR_FORMAT, WGPUTextureFormat_R32Float},
    });
    wgpuShaderModuleRelease(decode_module);
  }

  WGPUShaderModule down_module = MODULE(fullscreen_wgsl, down_wgsl);
  WGPUShaderModule up_module   = MODULE(fullscreen_wgsl, up_wgsl);
  state.pipelines.down
    = create_screen_pipeline("Bloom downsample pipeline", down_module,
                             state.layouts.down, HDR_FORMAT, NULL);
  state.pipelines.up
    = create_screen_pipeline("Bloom upsample pipeline", up_module,
                             state.layouts.down, HDR_FORMAT, &blend_additive);
  WGPUShaderModule composite_module
    = MODULE(frame_wgsl, fullscreen_wgsl, composite_wgsl);
  state.pipelines.composite = create_screen_pipeline(
    "Composite pipeline", composite_module, state.layouts.composite,
    state.wgpu_context->render_format, NULL);
  WGPUShaderModule mip_module = MODULE(fullscreen_wgsl, mip_wgsl);
  state.pipelines.mip         = create_screen_pipeline(
    "Mipmap pipeline", mip_module, state.layouts.mip, HDR_FORMAT, NULL);
  WGPUShaderModule skygen_module
    = MODULE(fullscreen_wgsl, skygen_wgsl_part1, skygen_wgsl_part2);
  state.pipelines.skygen
    = create_screen_pipeline("Sky generation pipeline", skygen_module,
                             state.layouts.skygen, HDR_FORMAT, NULL);
  WGPUShaderModule noise_module = MODULE(fullscreen_wgsl, noise3d_wgsl);
  state.pipelines.noise3d       = create_screen_pipeline(
    "Cloud noise pipeline", noise_module, state.layouts.gen,
    WGPUTextureFormat_RGBA8Unorm, NULL);
  WGPUShaderModule texgen_module = MODULE(fullscreen_wgsl, texgen_lib_wgsl,
                                          texgen_wgsl_part1, texgen_wgsl_part2);
  state.pipelines.texgen         = create_screen_pipeline(
    "Material generation pipeline", texgen_module, state.layouts.gen,
    WGPUTextureFormat_RGBA8UnormSrgb, NULL);
  WGPUShaderModule normalgen_module = MODULE(fullscreen_wgsl, normalgen_wgsl);
  state.pipelines.normalgen         = create_screen_pipeline(
    "Normal generation pipeline", normalgen_module, state.layouts.normalgen,
    WGPUTextureFormat_RGBA8Unorm, NULL);
  WGPUShaderModule ripple_module
    = MODULE(fullscreen_wgsl, texgen_lib_wgsl, ripplegen_wgsl);
  state.pipelines.ripplegen
    = create_screen_pipeline("Ripple generation pipeline", ripple_module, 0,
                             WGPUTextureFormat_RGBA8Unorm, NULL);

  wgpuShaderModuleRelease(down_module);
  wgpuShaderModuleRelease(up_module);
  wgpuShaderModuleRelease(composite_module);
  wgpuShaderModuleRelease(mip_module);
  wgpuShaderModuleRelease(skygen_module);
  wgpuShaderModuleRelease(noise_module);
  wgpuShaderModuleRelease(texgen_module);
  wgpuShaderModuleRelease(normalgen_module);
  wgpuShaderModuleRelease(ripple_module);
}

/* -------------------------------------------------------------------------- *
 * Command helpers
 * -------------------------------------------------------------------------- */

static void submit(WGPUCommandEncoder encoder)
{
  WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, NULL);
  wgpuQueueSubmit(state.wgpu_context->queue, 1, &commands);
  wgpuCommandBufferRelease(commands);
  wgpuCommandEncoderRelease(encoder);
}

static void end_pass(WGPURenderPassEncoder pass)
{
  wgpuRenderPassEncoderEnd(pass);
  wgpuRenderPassEncoderRelease(pass);
}

static WGPURenderPassColorAttachment color_attachment(WGPUTextureView view,
                                                      WGPULoadOp load)
{
  return (WGPURenderPassColorAttachment){
    .view       = view,
    .depthSlice = WGPU_DEPTH_SLICE_UNDEFINED,
    .loadOp     = load,
    .storeOp    = WGPUStoreOp_Store,
    .clearValue = {0, 0, 0, 0},
  };
}

static WGPURenderPassEncoder
begin_pass(WGPUCommandEncoder encoder,
           const WGPURenderPassColorAttachment* colors, uint32_t color_count,
           WGPUTextureView depth, WGPUStoreOp depth_store)
{
  const WGPURenderPassDepthStencilAttachment depth_attachment = {
    .view            = depth,
    .depthLoadOp     = WGPULoadOp_Clear,
    .depthStoreOp    = depth_store,
    .depthClearValue = 1.0f,
  };
  WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(
    encoder, &(WGPURenderPassDescriptor){
               .colorAttachmentCount   = color_count,
               .colorAttachments       = colors,
               .depthStencilAttachment = depth ? &depth_attachment : NULL,
             });
  ASSERT(pass);
  return pass;
}

/* One full-screen triangle into a single color target */
static void draw_screen(WGPUCommandEncoder encoder, WGPUTextureView target,
                        WGPULoadOp load, WGPURenderPipeline pipeline,
                        WGPUBindGroup group, uint32_t offset_count,
                        uint32_t offset)
{
  const WGPURenderPassColorAttachment color = color_attachment(target, load);
  WGPURenderPassEncoder pass
    = begin_pass(encoder, &color, 1, 0, WGPUStoreOp_Undefined);
  wgpuRenderPassEncoderSetPipeline(pass, pipeline);
  if (group) {
    wgpuRenderPassEncoderSetBindGroup(pass, 0, group, offset_count,
                                      offset_count ? &offset : NULL);
  }
  wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
  end_pass(pass);
}

static WGPUBindGroup create_bind_group(const char* label,
                                       WGPUBindGroupLayout layout,
                                       const WGPUBindGroupEntry* entries,
                                       uint32_t count)
{
  WGPUBindGroup group = wgpuDeviceCreateBindGroup(state.wgpu_context->device,
                                                  &(WGPUBindGroupDescriptor){
                                                    .label  = str_view(label),
                                                    .layout = layout,
                                                    .entryCount = count,
                                                    .entries    = entries,
                                                  });
  ASSERT(group);
  return group;
}

#define CREATE_BG(label, layout, ...)                                          \
  create_bind_group(                                                           \
    label, layout, (const WGPUBindGroupEntry[]){__VA_ARGS__},                  \
    (uint32_t)(sizeof((const WGPUBindGroupEntry[]){__VA_ARGS__})               \
               / sizeof(WGPUBindGroupEntry)))

#define BG_BUFFER(b, buf, bytes)                                               \
  {.binding = (b), .buffer = (buf), .size = (bytes)}
#define BG_VIEW(b, v) {.binding = (b), .textureView = (v)}
#define BG_SAMPLER(b, s) {.binding = (b), .sampler = (s)}

/* -------------------------------------------------------------------------- *
 * Images (leaf silhouettes and painted signs)
 * -------------------------------------------------------------------------- */

static void create_image_texture(uint32_t index, const uint8_t* pixels,
                                 uint32_t w, uint32_t h)
{
  gpu_texture_t* t = index ? &state.textures.decal : &state.textures.leaf;
  const uint32_t channels = index ? 1u : 4u;
  create_texture(t, index ? "Decal atlas" : "Leaf atlas",
                 index ? WGPUTextureFormat_R8Unorm :
                         WGPUTextureFormat_RGBA8Unorm,
                 w, h, 1, mip_count(w, h), 1,
                 WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst
                   | WGPUTextureUsage_RenderAttachment,
                 WGPUTextureViewDimension_2D);
  wgpuQueueWriteTexture(
    state.wgpu_context->queue,
    &(WGPUTexelCopyTextureInfo){.texture = t->texture,
                                .aspect  = WGPUTextureAspect_All},
    pixels, (size_t)w * h * channels,
    &(WGPUTexelCopyBufferLayout){.bytesPerRow  = w * channels,
                                 .rowsPerImage = h},
    &(WGPUExtent3D){w, h, 1});
  wgpu_generate_mipmaps(state.wgpu_context, t->texture, WGPU_MIPMAP_VIEW_2D);
}

static void fetch_callback(const sfetch_response_t* response);

/* Both files share one buffer and are fetched one after the other */
static void fetch_asset(uint32_t index)
{
  sfetch_send(&(sfetch_request_t){
    .path      = state.assets.paths[index],
    .callback  = fetch_callback,
    .buffer    = {.ptr = state.assets.buffer, .size = state.assets.buffer_size},
    .user_data = {.ptr = &index, .size = sizeof(index)},
  });
}

static void fetch_callback(const sfetch_response_t* response)
{
  const uint32_t index = *(const uint32_t*)response->user_data;
  if (response->fetched) {
    int width = 0, height = 0, channels = 0;
    uint8_t* pixels = image_pixels_from_memory(
      (const uint8_t*)response->data.ptr, (int)response->data.size, &width,
      &height, &channels, index ? 1 : 4);
    if (pixels) {
      create_image_texture(index, pixels, (uint32_t)width, (uint32_t)height);
      state.assets.is_ready[index] = true;
      image_free(pixels);
    }
    else {
      fprintf(stderr, "Could not decode %s\n", state.assets.paths[index]);
      state.assets.has_failed = true;
    }
  }
  else if (response->failed) {
    fprintf(stderr, "Could not load %s (error %d)\n", state.assets.paths[index],
            (int)response->error_code);
    state.assets.has_failed = true;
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
  size_t size = 0;
  for (uint32_t i = 0; i < 2; ++i) {
    size_t file_size = ASSET_BUFFER_SIZE;
#ifndef __WAJIC__
    struct stat info;
    if (stat(state.assets.paths[i], &info) == 0 && info.st_size > 0) {
      file_size = (size_t)info.st_size;
    }
#endif
    size = MAX(size, file_size);
  }
  state.assets.buffer      = (uint8_t*)checked_malloc(size);
  state.assets.buffer_size = size;
  fetch_asset(0);
}

/* -------------------------------------------------------------------------- *
 * Procedural textures
 * -------------------------------------------------------------------------- */

#define TEXTURE_RT_USAGE                                                       \
  (WGPUTextureUsage_TextureBinding | WGPUTextureUsage_RenderAttachment)

static void init_generation_resources(void)
{
  const uint32_t mips = mip_count(MATERIAL_SIZE, MATERIAL_SIZE);
  create_texture(&state.textures.albedo, "Material albedo",
                 WGPUTextureFormat_RGBA8UnormSrgb, MATERIAL_SIZE, MATERIAL_SIZE,
                 MATERIAL_LAYERS, mips, 1, TEXTURE_RT_USAGE,
                 WGPUTextureViewDimension_2DArray);
  create_texture(&state.textures.normal, "Material normals",
                 WGPUTextureFormat_RGBA8Unorm, MATERIAL_SIZE, MATERIAL_SIZE,
                 MATERIAL_LAYERS, mips, 1, TEXTURE_RT_USAGE,
                 WGPUTextureViewDimension_2DArray);
  create_texture(&state.textures.ripple, "Ripple map",
                 WGPUTextureFormat_RGBA8Unorm, RIPPLE_SIZE, RIPPLE_SIZE, 1,
                 mip_count(RIPPLE_SIZE, RIPPLE_SIZE), 1, TEXTURE_RT_USAGE,
                 WGPUTextureViewDimension_2D);
  create_texture(&state.textures.noise3d, "Cloud noise volume",
                 WGPUTextureFormat_RGBA8Unorm, NOISE_SIZE, NOISE_SIZE,
                 NOISE_SIZE, 1, 1, TEXTURE_RT_USAGE,
                 WGPUTextureViewDimension_3D);
  state.bind_groups.gen
    = CREATE_BG("Texture generation bind group", state.layouts.gen,
                BG_BUFFER(0, state.buffers.gen, 16));
  state.bind_groups.normalgen = CREATE_BG(
    "Normal generation bind group", state.layouts.normalgen,
    BG_BUFFER(0, state.buffers.gen, 16), BG_VIEW(1, state.textures.albedo.view),
    BG_SAMPLER(2, state.samplers.repeat_aniso));
}

/* Renders two material layers per call, returns true when done */
static bool generate_materials(gpu_texture_t* texture,
                               WGPURenderPipeline pipeline, WGPUBindGroup group,
                               WGPUTextureFormat format)
{
  WGPUCommandEncoder encoder
    = wgpuDeviceCreateCommandEncoder(state.wgpu_context->device, NULL);
  for (uint32_t k = 0; k < 2 && state.loading.step < MATERIAL_LAYERS; ++k) {
    const uint32_t layer = state.loading.step++;
    WGPUTextureView view = create_view(
      texture->texture, format, WGPUTextureViewDimension_2D, 0, 1, layer, 1);
    draw_screen(encoder, view, WGPULoadOp_Clear, pipeline, group, 1,
                layer * UNIFORM_ALIGN);
    wgpuTextureViewRelease(view);
  }
  submit(encoder);
  if (state.loading.step < MATERIAL_LAYERS) {
    return false;
  }
  wgpu_generate_mipmaps(state.wgpu_context, texture->texture,
                        WGPU_MIPMAP_VIEW_2D_ARRAY);
  state.loading.step = 0;
  return true;
}

static void generate_ripple(void)
{
  WGPUCommandEncoder encoder
    = wgpuDeviceCreateCommandEncoder(state.wgpu_context->device, NULL);
  WGPUTextureView view
    = create_view(state.textures.ripple.texture, WGPUTextureFormat_RGBA8Unorm,
                  WGPUTextureViewDimension_2D, 0, 1, 0, 1);
  draw_screen(encoder, view, WGPULoadOp_Clear, state.pipelines.ripplegen, 0, 0,
              0);
  wgpuTextureViewRelease(view);
  submit(encoder);
  wgpu_generate_mipmaps(state.wgpu_context, state.textures.ripple.texture,
                        WGPU_MIPMAP_VIEW_2D);
}

/* The cloud noise volume, 16 slices per call, returns true when done */
static bool generate_noise(void)
{
  WGPUCommandEncoder encoder
    = wgpuDeviceCreateCommandEncoder(state.wgpu_context->device, NULL);
  WGPUTextureView view
    = create_view(state.textures.noise3d.texture, WGPUTextureFormat_RGBA8Unorm,
                  WGPUTextureViewDimension_3D, 0, 1, 0, 1);
  for (uint32_t k = 0; k < 16 && state.loading.step < NOISE_SIZE; ++k) {
    const uint32_t z = state.loading.step++;
    WGPURenderPassColorAttachment color
      = color_attachment(view, WGPULoadOp_Clear);
    color.depthSlice = z;
    WGPURenderPassEncoder pass
      = begin_pass(encoder, &color, 1, 0, WGPUStoreOp_Undefined);
    const uint32_t offset = (MATERIAL_LAYERS + z) * UNIFORM_ALIGN;
    wgpuRenderPassEncoderSetPipeline(pass, state.pipelines.noise3d);
    wgpuRenderPassEncoderSetBindGroup(pass, 0, state.bind_groups.gen, 1,
                                      &offset);
    wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
    end_pass(pass);
  }
  wgpuTextureViewRelease(view);
  submit(encoder);
  return state.loading.step >= NOISE_SIZE;
}

/* -------------------------------------------------------------------------- *
 * World generation and upload
 * -------------------------------------------------------------------------- */

static void generate_world(void)
{
  build_world(&state.builder);
  /* Keep the collision boxes, everything else is freed after the upload */
  state.colliders      = (collider_t*)state.builder.colliders.data;
  state.collider_count = state.builder.colliders.count;
  memset(&state.builder.colliders, 0, sizeof(array_t));
}

static uint16_t float_to_half(float value)
{
  union {
    float f;
    uint32_t u;
  } bits              = {value};
  const uint32_t sign = (bits.u >> 16) & 0x8000u;
  const int32_t exp   = (int32_t)((bits.u >> 23) & 0xFF) - 127 + 15;
  uint32_t mant       = bits.u & 0x7FFFFFu;
  if (exp <= 0) {
    return (uint16_t)sign;
  }
  if (exp >= 31) {
    return (uint16_t)(sign | 0x7BFFu);
  }
  const uint32_t half = sign | ((uint32_t)exp << 10) | (mant >> 13);
  return (uint16_t)(half + ((mant >> 12) & 1u));
}

/* Floor heights for the falling leaves */
static void create_ground_texture(void)
{
  uint16_t* heights
    = (uint16_t*)checked_malloc((size_t)GROUND_SIZE * GROUND_SIZE * 2u);
  for (uint32_t j = 0; j < GROUND_SIZE; ++j) {
    for (uint32_t i = 0; i < GROUND_SIZE; ++i) {
      const double x = WALK_RECT[0] + (i + 0.5) / GROUND_SIZE * WALK_RECT[2];
      const double z = WALK_RECT[1] + (j + 0.5) / GROUND_SIZE * WALK_RECT[3];
      heights[j * GROUND_SIZE + i]
        = float_to_half((float)fmax(0, ground_at(x, z, 0.9)));
    }
  }
  create_texture(&state.textures.ground, "Ground heights",
                 WGPUTextureFormat_R16Float, GROUND_SIZE, GROUND_SIZE, 1, 1, 1,
                 WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst,
                 WGPUTextureViewDimension_2D);
  wgpuQueueWriteTexture(
    state.wgpu_context->queue,
    &(WGPUTexelCopyTextureInfo){.texture = state.textures.ground.texture,
                                .aspect  = WGPUTextureAspect_All},
    heights, (size_t)GROUND_SIZE * GROUND_SIZE * 2u,
    &(WGPUTexelCopyBufferLayout){.bytesPerRow  = GROUND_SIZE * 2u,
                                 .rowsPerImage = GROUND_SIZE},
    &(WGPUExtent3D){GROUND_SIZE, GROUND_SIZE, 1});
  free(heights);
}

static void upload_meshes(builder_t* b)
{
  static const char* names[MESH_COUNT] = {"World", "Glass", "Decal", "Walker"};
  for (uint32_t m = 0; m < MESH_COUNT; ++m) {
    mesh_t* src     = &b->meshes[m];
    gpu_mesh_t* dst = &state.meshes[m];
    dst->vertex     = create_buffer_init(names[m], src->vertices.data,
                                         src->vertices.count * sizeof(vertex_t),
                                         WGPUBufferUsage_Vertex);
    dst->index      = create_buffer_init(names[m], src->indices.data,
                                         src->indices.count * sizeof(uint32_t),
                                         WGPUBufferUsage_Index);
    dst->rect       = create_buffer_init(names[m], src->rect.data,
                                         src->rect.count * sizeof(uint32_t),
                                         WGPUBufferUsage_Index);
    dst->points     = create_buffer_init(names[m], src->points.data,
                                         src->points.count * sizeof(uint32_t),
                                         WGPUBufferUsage_Index);
    dst->index_count = src->indices.count;
    dst->rect_count  = src->rect.count;
    dst->point_count = src->points.count;
  }
}

static void upload_particles(void)
{
  float* init = (float*)checked_malloc(MAX_FALLING * 8u * sizeof(float));
  rng_t r     = {12};
  for (uint32_t i = 0; i < MAX_FALLING; ++i) {
    const double* e = state.emitters[i % state.emitter_count];
    /* spread the first generation through the whole fall */
    const double x    = e[0] + (rng_next(&r) - 0.5) * e[3] * 2.2;
    const double y    = G_Y + 0.2 + rng_next(&r) * (e[1] + 0.5);
    const double z    = e[2] + (rng_next(&r) - 0.5) * e[3] * 2.2;
    const double life = rng_next(&r) * 24;
    const double seed = rng_next(&r);
    float* out        = &init[i * 8];
    out[0]            = (float)x;
    out[1]            = (float)y;
    out[2]            = (float)z;
    out[3]            = (float)life;
    out[4]            = 0.2f;
    out[5]            = -0.4f;
    out[6]            = 0.0f;
    out[7]            = (float)seed;
  }
  for (uint32_t i = 0; i < 2; ++i) {
    state.buffers.particles[i] = create_buffer_init(
      "Falling leaf particles", init, MAX_FALLING * 8u * sizeof(float),
      WGPUBufferUsage_Vertex | WGPUBufferUsage_Storage);
  }
  free(init);
}

static void upload_beam_cone(void)
{
  enum { SEG = 24 };
  float cone[SEG * 3 * 6];
  float* out = cone;
  for (int i = 0; i < SEG; ++i) {
    const double a = (double)i / SEG * TAU_D, c = (double)(i + 1) / SEG * TAU_D;
    const float na[3]     = {0, (float)cos(a), (float)sin(a)};
    const float nb[3]     = {0, (float)cos(c), (float)sin(c)};
    const float tri[3][6] = {
      {0, 0, 0, na[0], na[1], na[2]},
      {1, na[1], na[2], na[0], na[1], na[2]},
      {1, nb[1], nb[2], nb[0], nb[1], nb[2]},
    };
    memcpy(out, tri, sizeof(tri));
    out += 18;
  }
  state.beam_count   = SEG * 3;
  state.buffers.beam = create_buffer_init("Lighthouse beam", cone, sizeof(cone),
                                          WGPUBufferUsage_Vertex);
}

static void release_builder(void)
{
  builder_t* b = &state.builder;
  for (uint32_t m = 0; m < MESH_COUNT; ++m) {
    array_free(&b->meshes[m].vertices);
    array_free(&b->meshes[m].indices);
    array_free(&b->meshes[m].rect);
    array_free(&b->meshes[m].points);
  }
  array_free(&b->faces);
  array_free(&b->pv);
  array_free(&b->colliders);
  array_free(&b->leaves);
  array_free(&b->wires);
  array_free(&b->tilt_cells);
  for (uint32_t i = 0; i < 6; ++i) {
    free(b->ico[i].p);
    free(b->ico[i].f);
    b->ico[i].p = NULL;
    b->ico[i].f = NULL;
  }
}

static void upload_world(void)
{
  builder_t* b = &state.builder;
  upload_meshes(b);

  state.leaf_count             = b->leaves.count;
  state.buffers.leaf_instances = create_buffer_init(
    "Leaf instances", b->leaves.data, b->leaves.count * sizeof(leaf_instance_t),
    WGPUBufferUsage_Vertex);
  upload_particles();

  state.wire_count = b->wires.count / 8;
  state.buffers.wires
    = create_buffer_init("Wires", b->wires.data, b->wires.count * sizeof(float),
                         WGPUBufferUsage_Vertex);

  float fog[MAX_FOG_BANKS * 8];
  state.fog_count = build_fog(fog);
  state.buffers.fog
    = create_buffer_init("Fog banks", fog, state.fog_count * 8 * sizeof(float),
                         WGPUBufferUsage_Vertex);

  static const float water[8]
    = {-2500, -2500, -2500, 2500, 2500, -2500, 2500, 2500};
  state.buffers.water
    = create_buffer_init("Water", water, sizeof(water), WGPUBufferUsage_Vertex);
  /* leaves use a strip with a middle column so they can curl */
  static const float blade[12] = {-1, -1, -1, 1, 0, -1, 0, 1, 1, -1, 1, 1};
  state.buffers.blade = create_buffer_init("Leaf blade", blade, sizeof(blade),
                                           WGPUBufferUsage_Vertex);
  static const float quad[8] = {-1, -1, 1, -1, -1, 1, 1, 1};
  state.buffers.quad = create_buffer_init("Billboard quad", quad, sizeof(quad),
                                          WGPUBufferUsage_Vertex);
  upload_beam_cone();
  create_ground_texture();
  /* release the CPU side geometry */
  release_builder();
}

/* -------------------------------------------------------------------------- *
 * Shadow maps and lightmap bake
 * -------------------------------------------------------------------------- */

static const float BAKE_BOUNDS[6] = {-52, -1, -46, 40, 58, 42};

static void sun_direction(vec3 out)
{
  const v3_t d = v3_norm(v3(0.46, 0.6, 0.42));
  out[0]       = (float)d.x;
  out[1]       = (float)d.y;
  out[2]       = (float)d.z;
}

/* Orthographic matrix that covers BAKE_BOUNDS looking along -dir */
static void ortho_for(vec3 dir, mat4 out)
{
  vec3 centre = {(BAKE_BOUNDS[0] + BAKE_BOUNDS[3]) / 2,
                 (BAKE_BOUNDS[1] + BAKE_BOUNDS[4]) / 2,
                 (BAKE_BOUNDS[2] + BAKE_BOUNDS[5]) / 2};
  vec3 eye;
  glm_vec3_copy(centre, eye);
  glm_vec3_muladds(dir, 150.0f, eye);
  vec3 up = {0, 1, 0};
  if (fabsf(dir[1]) > 0.98f) {
    glm_vec3_copy((vec3){0, 0, 1}, up);
  }
  mat4 view, proj;
  glm_lookat(eye, centre, up, view);
  float l = 1e9f, r = -1e9f, b = 1e9f, t = -1e9f, n = 1e9f, f = -1e9f;
  for (int i = 0; i < 8; ++i) {
    vec3 corner = {BAKE_BOUNDS[i & 1 ? 3 : 0], BAKE_BOUNDS[i & 2 ? 4 : 1],
                   BAKE_BOUNDS[i & 4 ? 5 : 2]};
    vec3 v;
    glm_mat4_mulv3(view, corner, 1.0f, v);
    l = fminf(l, v[0]);
    r = fmaxf(r, v[0]);
    b = fminf(b, v[1]);
    t = fmaxf(t, v[1]);
    n = fminf(n, -v[2]);
    f = fmaxf(f, -v[2]);
  }
  glm_ortho_rh_zo(l, r, b, t, n - 1, f + 1, proj);
  glm_mat4_mul(proj, view, out);
}

static void write_bake_view(uint32_t index, const bake_uniforms_t* u)
{
  wgpuQueueWriteBuffer(state.wgpu_context->queue, state.buffers.light_vp,
                       (uint64_t)(1 + index) * UNIFORM_ALIGN, u->light_vp,
                       sizeof(mat4));
  wgpuQueueWriteBuffer(state.wgpu_context->queue, state.buffers.bake,
                       (uint64_t)index * UNIFORM_ALIGN, u, sizeof(*u));
}

/* All light views of the bake: sky directions, then jittered lamp samples */
static void write_bake_views(void)
{
  const double golden = PI_D * (3.0 - sqrt(5.0));
  for (uint32_t i = 0; i < BAKE_SKY_SAMPLES; ++i) {
    const double y = (i + 0.5) / BAKE_SKY_SAMPLES * 0.97 + 0.03;
    const double r = sqrt(1 - y * y), a = i * golden;
    bake_uniforms_t u = {0};
    vec3 dir          = {(float)(cos(a) * r), (float)y, (float)(sin(a) * r)};
    ortho_for(dir, u.light_vp);
    glm_vec4_copy((vec4){dir[0], dir[1], dir[2], 2.0f / BAKE_SKY_SAMPLES},
                  u.dir);
    write_bake_view(i, &u);
  }

  rng_t jr = {4};
  for (uint32_t li = 0; li < state.lamp_count; ++li) {
    const lamp_t* L  = &state.lamps[li];
    const bool wide  = L->cone_cos < 0;
    const double fov = wide ? 2.6 : fmin(2.6, 2 * acos(L->cone_cos) + 0.25);
    mat4 proj;
    glm_perspective_rh_zo((float)fov, 1.0f, 0.06f, (float)L->radius, proj);
    for (uint32_t s = 0; s < BAKE_LAMP_SAMPLES; ++s) {
      const double k  = L->soft;
      const double x  = L->p[0] + (rng_next(&jr) - 0.5) * k;
      const double y  = L->p[1] + (rng_next(&jr) - 0.5) * 0.06;
      const double z  = L->p[2] + (rng_next(&jr) - 0.5) * k;
      const double* d = L->dir;
      vec3 eye        = {(float)x, (float)y, (float)z};
      vec3 target = {(float)(x + d[0]), (float)(y + d[1]), (float)(z + d[2])};
      vec3 up     = {0, 1, 0};
      if (fabs(d[1]) > 0.9) {
        glm_vec3_copy((vec3){0, 0, 1}, up);
      }
      mat4 view;
      glm_lookat(eye, target, up, view);
      bake_uniforms_t u = {0};
      glm_mat4_mul(proj, view, u.light_vp);
      glm_vec4_copy((vec4){(float)x, (float)y, (float)z, (float)L->radius},
                    u.l_pos);
      glm_vec4_copy((vec4){(float)(L->color[0] / BAKE_LAMP_SAMPLES),
                           (float)(L->color[1] / BAKE_LAMP_SAMPLES),
                           (float)(L->color[2] / BAKE_LAMP_SAMPLES),
                           (float)L->cone_cos},
                    u.l_col);
      glm_vec4_copy((vec4){(float)d[0], (float)d[1], (float)d[2], 0}, u.l_axis);
      u.mode[0] = 1;
      write_bake_view(BAKE_SKY_SAMPLES + li * BAKE_LAMP_SAMPLES + s, &u);
    }
  }
}

/* Depth of the static world from a light: walls, glass and leaf canopies */
static void render_depth(WGPUCommandEncoder encoder, WGPUTextureView target,
                         uint32_t slot)
{
  WGPURenderPassEncoder pass
    = begin_pass(encoder, NULL, 0, target, WGPUStoreOp_Store);
  const uint32_t offset = slot * UNIFORM_ALIGN;
  wgpuRenderPassEncoderSetPipeline(pass, state.pipelines.depth);
  wgpuRenderPassEncoderSetBindGroup(pass, 0, state.bind_groups.light_vp, 1,
                                    &offset);
  for (uint32_t m = MESH_OPAQUE; m <= MESH_GLASS; ++m) {
    const gpu_mesh_t* mesh = &state.meshes[m];
    wgpuRenderPassEncoderSetVertexBuffer(pass, 0, mesh->vertex, 0,
                                         WGPU_WHOLE_SIZE);
    wgpuRenderPassEncoderSetIndexBuffer(
      pass, mesh->index, WGPUIndexFormat_Uint32, 0, WGPU_WHOLE_SIZE);
    wgpuRenderPassEncoderDrawIndexed(pass, mesh->index_count, 1, 0, 0, 0);
  }
  wgpuRenderPassEncoderSetPipeline(pass, state.pipelines.depth_leaf);
  wgpuRenderPassEncoderSetBindGroup(pass, 0, state.bind_groups.light_vp, 1,
                                    &offset);
  wgpuRenderPassEncoderSetBindGroup(pass, 1, state.bind_groups.leaf, 0, NULL);
  wgpuRenderPassEncoderSetVertexBuffer(pass, 0, state.buffers.blade, 0,
                                       WGPU_WHOLE_SIZE);
  wgpuRenderPassEncoderSetVertexBuffer(pass, 1, state.buffers.leaf_instances, 0,
                                       WGPU_WHOLE_SIZE);
  wgpuRenderPassEncoderDraw(pass, 6, state.leaf_count, 0, 0);
  end_pass(pass);
}

static void release_bake_resources(void)
{
  release_texture(&state.textures.gbuffer_pos);
  release_texture(&state.textures.gbuffer_nrm);
  release_texture(&state.textures.bake_acc);
  release_texture(&state.textures.bake_depth);
  release_bind_group(&state.bind_groups.bake);
  release_bind_group(&state.bind_groups.dilate);
}

/* Positions and normals of every lightmap texel */
static void bake_gbuffer(void)
{
  const uint32_t S = LIGHTMAP_SIZE;
  create_texture(&state.textures.gbuffer_pos, "Lightmap positions",
                 GBUFFER_POS_FORMAT, S, S, 1, 1, 1, TEXTURE_RT_USAGE,
                 WGPUTextureViewDimension_2D);
  create_texture(&state.textures.gbuffer_nrm, "Lightmap normals", HDR_FORMAT, S,
                 S, 1, 1, 1, TEXTURE_RT_USAGE, WGPUTextureViewDimension_2D);
  create_texture(&state.textures.bake_acc, "Lightmap accumulation", HDR_FORMAT,
                 S, S, 1, 1, 1, TEXTURE_RT_USAGE, WGPUTextureViewDimension_2D);
  create_texture(&state.textures.bake_depth, "Bake shadow map", DEPTH_FORMAT,
                 BAKE_SHADOW_SIZE, BAKE_SHADOW_SIZE, 1, 1, 1, TEXTURE_RT_USAGE,
                 WGPUTextureViewDimension_2D);
  state.bind_groups.bake
    = CREATE_BG("Bake bind group", state.layouts.bake,
                BG_BUFFER(0, state.buffers.bake, sizeof(bake_uniforms_t)),
                BG_VIEW(1, state.textures.gbuffer_pos.view),
                BG_VIEW(2, state.textures.gbuffer_nrm.view),
                BG_VIEW(3, state.textures.bake_depth.view),
                BG_SAMPLER(4, state.samplers.shadow));
  state.bind_groups.dilate
    = CREATE_BG("Dilate bind group", state.layouts.dilate,
                BG_VIEW(0, state.textures.bake_acc.view),
                BG_VIEW(1, state.textures.gbuffer_pos.view));
  write_bake_views();

  WGPUCommandEncoder encoder
    = wgpuDeviceCreateCommandEncoder(state.wgpu_context->device, NULL);
  const WGPURenderPassColorAttachment targets[2] = {
    color_attachment(state.textures.gbuffer_pos.view, WGPULoadOp_Clear),
    color_attachment(state.textures.gbuffer_nrm.view, WGPULoadOp_Clear),
  };
  WGPURenderPassEncoder pass
    = begin_pass(encoder, targets, 2, 0, WGPUStoreOp_Undefined);
  for (uint32_t m = MESH_OPAQUE; m <= MESH_DECAL; ++m) {
    const gpu_mesh_t* mesh = &state.meshes[m];
    wgpuRenderPassEncoderSetPipeline(pass, state.pipelines.bake_surface);
    wgpuRenderPassEncoderSetVertexBuffer(pass, 0, mesh->vertex, 0,
                                         WGPU_WHOLE_SIZE);
    wgpuRenderPassEncoderSetIndexBuffer(
      pass, mesh->rect, WGPUIndexFormat_Uint32, 0, WGPU_WHOLE_SIZE);
    wgpuRenderPassEncoderDrawIndexed(pass, mesh->rect_count, 1, 0, 0, 0);
    if (mesh->point_count) {
      wgpuRenderPassEncoderSetPipeline(pass, state.pipelines.bake_point);
      wgpuRenderPassEncoderSetIndexBuffer(
        pass, mesh->points, WGPUIndexFormat_Uint32, 0, WGPU_WHOLE_SIZE);
      wgpuRenderPassEncoderDrawIndexed(pass, mesh->point_count, 1, 0, 0, 0);
    }
  }
  wgpuRenderPassEncoderSetPipeline(pass, state.pipelines.bake_leaf);
  wgpuRenderPassEncoderSetVertexBuffer(pass, 0, state.buffers.leaf_instances, 0,
                                       WGPU_WHOLE_SIZE);
  wgpuRenderPassEncoderDraw(pass, 1, state.leaf_count, 0, 0);
  end_pass(pass);

  const WGPURenderPassColorAttachment acc
    = color_attachment(state.textures.bake_acc.view, WGPULoadOp_Clear);
  end_pass(begin_pass(encoder, &acc, 1, 0, WGPUStoreOp_Undefined));
  submit(encoder);
}

/* Accumulates a few bake views per frame, returns true when [first, end) is
 * done */
static bool bake_views(uint32_t first, uint32_t end)
{
  WGPUCommandEncoder encoder
    = wgpuDeviceCreateCommandEncoder(state.wgpu_context->device, NULL);
  for (uint32_t k = 0;
       k < BAKE_SAMPLES_PER_FRAME && first + state.loading.step < end; ++k) {
    const uint32_t view = first + state.loading.step++;
    render_depth(encoder, state.textures.bake_depth.view, 1 + view);
    draw_screen(encoder, state.textures.bake_acc.view, WGPULoadOp_Load,
                state.pipelines.bake, state.bind_groups.bake, 1,
                view * UNIFORM_ALIGN);
  }
  submit(encoder);
  return first + state.loading.step >= end;
}

static void bake_dilate(void)
{
  /* One mip with anisotropic filtering stops the crisp booth shadows from
   * shimmering at grazing angles; further levels would bleed between charts */
  create_texture(&state.textures.lightmap, "Lightmap", HDR_FORMAT,
                 LIGHTMAP_SIZE, LIGHTMAP_SIZE, 1, 2, 1, TEXTURE_RT_USAGE,
                 WGPUTextureViewDimension_2D);
  WGPUTextureView target
    = create_view(state.textures.lightmap.texture, HDR_FORMAT,
                  WGPUTextureViewDimension_2D, 0, 1, 0, 1);
  WGPUCommandEncoder encoder
    = wgpuDeviceCreateCommandEncoder(state.wgpu_context->device, NULL);
  draw_screen(encoder, target, WGPULoadOp_Clear, state.pipelines.dilate,
              state.bind_groups.dilate, 0, 0);
  submit(encoder);
  wgpuTextureViewRelease(target);
  wgpu_generate_mipmaps(state.wgpu_context, state.textures.lightmap.texture,
                        WGPU_MIPMAP_VIEW_2D);
  release_bake_resources();
}

/* -------------------------------------------------------------------------- *
 * Sun shadow map, sky panoramas and window sized targets
 * -------------------------------------------------------------------------- */

static void make_sun_shadow(void)
{
  const uint32_t S = qualities[state.quality].shadow;
  release_texture(&state.textures.shadow);
  create_texture(&state.textures.shadow, "Sun shadow map", DEPTH_FORMAT, S, S,
                 1, 1, 1, TEXTURE_RT_USAGE, WGPUTextureViewDimension_2D);
  vec3 dir;
  sun_direction(dir);
  ortho_for(dir, state.shadow_mat);
  wgpuQueueWriteBuffer(state.wgpu_context->queue, state.buffers.light_vp,
                       SUN_BAKE_SLOT * UNIFORM_ALIGN, state.shadow_mat,
                       sizeof(mat4));
  WGPUCommandEncoder encoder
    = wgpuDeviceCreateCommandEncoder(state.wgpu_context->device, NULL);
  render_depth(encoder, state.textures.shadow.view, SUN_BAKE_SLOT);
  submit(encoder);
}

static void release_sky(void)
{
  for (uint32_t s = 0; s < 3; ++s) {
    for (uint32_t i = 0; i < state.sky.mip_count; ++i) {
      release_bind_group(&state.sky.mip_groups[s][i]);
      if (state.sky.mip_views[s][i]) {
        wgpuTextureViewRelease(state.sky.mip_views[s][i]);
        state.sky.mip_views[s][i] = 0;
      }
    }
    release_texture(&state.textures.sky[s]);
    state.sky.level0[s] = 0;
  }
}

static void make_sky_targets(void)
{
  release_sky();
  const uint32_t W    = qualities[state.quality].sky_width;
  const uint32_t H    = W / 4;
  state.sky.width     = W;
  state.sky.height    = H;
  state.sky.mip_count = MIN(mip_count(W, H), 16u);
  for (uint32_t s = 0; s < 3; ++s) {
    create_texture(&state.textures.sky[s], "Sky panorama", HDR_FORMAT, W, H, 1,
                   state.sky.mip_count, 1, TEXTURE_RT_USAGE,
                   WGPUTextureViewDimension_2D);
    for (uint32_t i = 0; i < state.sky.mip_count; ++i) {
      state.sky.mip_views[s][i]
        = create_view(state.textures.sky[s].texture, HDR_FORMAT,
                      WGPUTextureViewDimension_2D, i, 1, 0, 1);
      if (i > 0) {
        state.sky.mip_groups[s][i]
          = CREATE_BG("Sky mip bind group", state.layouts.mip,
                      BG_VIEW(0, state.sky.mip_views[s][i - 1]),
                      BG_SAMPLER(1, state.samplers.linear_clamp));
      }
    }
    state.sky.level0[s] = state.sky.mip_views[s][0];
  }
  state.sky.needs_refresh = true;
}

/* The sampled panoramas: sky[rotation] (previous) and the next one */
static void init_global_bind_groups(void)
{
  for (uint32_t r = 0; r < 3; ++r) {
    for (uint32_t v = 0; v < 2; ++v) {
      release_bind_group(&state.bind_groups.global[r][v]);
      state.bind_groups.global[r][v] = CREATE_BG(
        "Scene bind group", state.layouts.global,
        BG_BUFFER(0, v ? state.buffers.frame_reflection : state.buffers.frame,
                  sizeof(frame_uniforms_t)),
        BG_VIEW(1, state.textures.sky[(r + 1) % 3].view),
        BG_VIEW(2, state.textures.sky[r].view),
        BG_SAMPLER(3, state.samplers.sky),
        BG_VIEW(4, state.textures.shadow.view),
        BG_SAMPLER(5, state.samplers.shadow),
        BG_VIEW(6, state.textures.ripple.view),
        BG_SAMPLER(7, state.samplers.repeat_aniso),
        BG_VIEW(8, state.textures.lightmap.view),
        BG_SAMPLER(9, state.samplers.decal)); /* clamped, anisotropic */
    }
  }
}

/* Bind groups that never change once their resources exist */
static void init_static_bind_groups(void)
{
  state.bind_groups.model[0]
    = CREATE_BG("Identity model bind group", state.layouts.model,
                BG_BUFFER(0, state.buffers.model_identity, sizeof(mat4)));
  state.bind_groups.model[1]
    = CREATE_BG("Walker model bind group", state.layouts.model,
                BG_BUFFER(0, state.buffers.model_walker, sizeof(mat4)));
  for (uint32_t i = 0; i < 2; ++i) {
    state.bind_groups.statics[i] = CREATE_BG(
      "Static bind group", state.layouts.statics,
      BG_BUFFER(0,
                i ? state.buffers.model_walker : state.buffers.model_identity,
                sizeof(mat4)),
      BG_VIEW(1, state.textures.albedo.view),
      BG_VIEW(2, state.textures.normal.view),
      BG_BUFFER(3, state.buffers.materials, 2 * 24 * sizeof(vec4)));
  }
  state.bind_groups.decal = CREATE_BG(
    "Decal bind group", state.layouts.decal,
    BG_BUFFER(0, state.buffers.model_identity, sizeof(mat4)),
    BG_VIEW(1, state.textures.decal.view), BG_SAMPLER(2, state.samplers.decal));
  state.bind_groups.leaf = CREATE_BG("Leaf bind group", state.layouts.leaf,
                                     BG_VIEW(0, state.textures.leaf.view),
                                     BG_SAMPLER(1, state.samplers.leaf));
  state.bind_groups.light_vp
    = CREATE_BG("Light matrix bind group", state.layouts.light_vp,
                BG_BUFFER(0, state.buffers.light_vp, sizeof(mat4)));
  for (uint32_t i = 0; i < 2; ++i) {
    state.bind_groups.sim[i] = CREATE_BG(
      "Leaf simulation bind group", state.layouts.sim,
      BG_BUFFER(0, state.buffers.sim, sizeof(sim_uniforms_t)),
      BG_BUFFER(1, state.buffers.particles[i], MAX_FALLING * 32u),
      BG_BUFFER(2, state.buffers.particles[1 - i], MAX_FALLING * 32u),
      BG_VIEW(3, state.textures.ground.view),
      BG_SAMPLER(4, state.samplers.linear_clamp));
  }
  state.bind_groups.skygen
    = CREATE_BG("Sky generation bind group", state.layouts.skygen,
                BG_BUFFER(0, state.buffers.skygen, 16),
                BG_VIEW(1, state.textures.noise3d.view),
                BG_SAMPLER(2, state.samplers.noise));
}

static void release_targets(void)
{
  gpu_texture_t* textures[] = {
    &state.targets.ms_color,   &state.targets.ms_depth,
    &state.targets.depth,      &state.targets.resolve,
    &state.targets.depth_copy, &state.targets.scene,
    &state.targets.reflection, &state.targets.reflection_depth,
    &state.targets.volume,
  };
  for (uint32_t i = 0; i < ARRAY_SIZE(textures); ++i) {
    release_texture(textures[i]);
  }
  for (uint32_t i = 0; i < BLOOM_LEVELS; ++i) {
    release_texture(&state.targets.bloom[i]);
    release_bind_group(&state.bind_groups.down[i]);
    release_bind_group(&state.bind_groups.up[i]);
  }
  release_bind_group(&state.bind_groups.water);
  for (uint32_t i = 0; i < state.targets.refl_mip_count; ++i) {
    release_bind_group(&state.targets.refl_mip_groups[i]);
    if (state.targets.refl_mips[i]) {
      wgpuTextureViewRelease(state.targets.refl_mips[i]);
      state.targets.refl_mips[i] = 0;
    }
  }
  state.targets.refl_mip_count = 0;
  release_bind_group(&state.bind_groups.post_depth);
  release_bind_group(&state.bind_groups.decode[0]);
  release_bind_group(&state.bind_groups.decode[1]);
  release_bind_group(&state.bind_groups.composite);
}

static void create_target(gpu_texture_t* t, const char* label,
                          WGPUTextureFormat format, uint32_t w, uint32_t h,
                          uint32_t samples)
{
  create_texture(t, label, format, w, h, 1, 1, samples,
                 samples > 1 && format != DEPTH_FORMAT ?
                   WGPUTextureUsage_RenderAttachment :
                   TEXTURE_RT_USAGE,
                 WGPUTextureViewDimension_2D);
}

/* Everything whose size depends on the window or the quality level */
static void init_targets(uint32_t w, uint32_t h)
{
  release_targets();
  const quality_t* q        = &qualities[state.quality];
  state.targets.width       = w;
  state.targets.height      = h;
  state.targets.refl_width  = MAX(1u, (uint32_t)floorf(w * q->refl + 0.5f));
  state.targets.refl_height = MAX(1u, (uint32_t)floorf(h * q->refl + 0.5f));
  state.targets.vol_width   = MAX(1u, (uint32_t)floorf(w * q->volume + 0.5f));
  state.targets.vol_height  = MAX(1u, (uint32_t)floorf(h * q->volume + 0.5f));

  create_target(&state.targets.ms_color, "Multisampled HDR color", HDR_FORMAT,
                w, h, 4);
  create_target(&state.targets.ms_depth, "Multisampled depth", DEPTH_FORMAT, w,
                h, 4);
  create_target(&state.targets.depth, "Depth", DEPTH_FORMAT, w, h, 1);
  create_target(&state.targets.resolve, "Resolved HDR color", HDR_FORMAT, w, h,
                1);
  create_target(&state.targets.depth_copy, "Scene depth",
                WGPUTextureFormat_R32Float, w, h, 1);
  create_target(&state.targets.scene, "Linear HDR scene", HDR_FORMAT, w, h, 1);
  state.targets.refl_mip_count
    = MIN(mip_count(state.targets.refl_width, state.targets.refl_height), 16u);
  create_texture(&state.targets.reflection, "Reflection color", HDR_FORMAT,
                 state.targets.refl_width, state.targets.refl_height, 1,
                 state.targets.refl_mip_count, 1, TEXTURE_RT_USAGE,
                 WGPUTextureViewDimension_2D);
  for (uint32_t i = 0; i < state.targets.refl_mip_count; ++i) {
    state.targets.refl_mips[i]
      = create_view(state.targets.reflection.texture, HDR_FORMAT,
                    WGPUTextureViewDimension_2D, i, 1, 0, 1);
    if (i > 0) {
      state.targets.refl_mip_groups[i]
        = CREATE_BG("Reflection mip bind group", state.layouts.mip,
                    BG_VIEW(0, state.targets.refl_mips[i - 1]),
                    BG_SAMPLER(1, state.samplers.linear_clamp));
    }
  }
  create_target(&state.targets.reflection_depth, "Reflection depth",
                DEPTH_FORMAT, state.targets.refl_width,
                state.targets.refl_height, 1);
  create_target(&state.targets.volume, "Light volumes", HDR_FORMAT,
                state.targets.vol_width, state.targets.vol_height, 1);
  WGPUQueue queue = state.wgpu_context->queue;
  for (uint32_t i = 0; i < BLOOM_LEVELS; ++i) {
    const uint32_t bw = MAX(1u, w >> (i + 1)), bh = MAX(1u, h >> (i + 1));
    create_target(&state.targets.bloom[i], "Bloom level", HDR_FORMAT, bw, bh,
                  1);
    state.targets.bloom_width[i]  = bw;
    state.targets.bloom_height[i] = bh;
    /* texel size of the downsample source and of this level */
    const float down[4]
      = {1.0f / (float)MAX(1u, w >> i), 1.0f / (float)MAX(1u, h >> i),
         i ? 0.0f : 0.85f, 0.0f};
    const float up[4] = {1.0f / (float)bw, 1.0f / (float)bh, 0.0f, 0.0f};
    wgpuQueueWriteBuffer(queue, state.buffers.down_params,
                         (uint64_t)i * UNIFORM_ALIGN, down, sizeof(down));
    wgpuQueueWriteBuffer(queue, state.buffers.up_params,
                         (uint64_t)i * UNIFORM_ALIGN, up, sizeof(up));
  }

  for (uint32_t i = 0; i < BLOOM_LEVELS; ++i) {
    state.bind_groups.down[i]
      = CREATE_BG("Bloom downsample bind group", state.layouts.down,
                  BG_VIEW(0, i ? state.targets.bloom[i - 1].view :
                                 state.targets.scene.view),
                  BG_SAMPLER(1, state.samplers.linear_clamp),
                  BG_BUFFER(2, state.buffers.down_params, 16));
    if (i + 1 < BLOOM_LEVELS) {
      state.bind_groups.up[i]
        = CREATE_BG("Bloom upsample bind group", state.layouts.down,
                    BG_VIEW(0, state.targets.bloom[i + 1].view),
                    BG_SAMPLER(1, state.samplers.linear_clamp),
                    BG_BUFFER(2, state.buffers.up_params, 16));
    }
  }
  state.bind_groups.water
    = CREATE_BG("Reflection bind group", state.layouts.reflection,
                BG_VIEW(0, state.targets.reflection.view),
                BG_SAMPLER(1, state.samplers.reflection));
  state.bind_groups.post_depth
    = CREATE_BG("Scene depth bind group", state.layouts.post_depth,
                BG_VIEW(0, state.targets.depth_copy.view));
  state.bind_groups.decode[0]
    = CREATE_BG("Decode bind group", state.layouts.decode[0],
                BG_VIEW(0, state.targets.resolve.view),
                BG_VIEW(1, state.targets.depth.view));
  state.bind_groups.decode[1]
    = CREATE_BG("Multisampled decode bind group", state.layouts.decode[1],
                BG_VIEW(0, state.targets.resolve.view),
                BG_VIEW(1, state.targets.ms_depth.view));
  state.bind_groups.composite
    = CREATE_BG("Composite bind group", state.layouts.composite,
                BG_BUFFER(0, state.buffers.frame, sizeof(frame_uniforms_t)),
                BG_VIEW(1, state.targets.scene.view),
                BG_VIEW(2, state.targets.bloom[0].view),
                BG_VIEW(3, state.targets.volume.view),
                BG_SAMPLER(4, state.samplers.linear_clamp));
}

/* Targets are recreated by the next resize check */
static void apply_quality(void)
{
  make_sun_shadow();
  make_sky_targets();
  init_global_bind_groups();
  state.sky.time        = 0;
  state.targets.width   = 0;
  state.quality_changed = false;
}

/* -------------------------------------------------------------------------- *
 * Sky panorama refresh and falling leaf simulation
 * -------------------------------------------------------------------------- */

static void draw_sky_region(WGPUCommandEncoder encoder, uint32_t s, uint32_t x,
                            uint32_t y, uint32_t w, uint32_t h)
{
  const WGPURenderPassColorAttachment color
    = color_attachment(state.sky.level0[s], WGPULoadOp_Load);
  WGPURenderPassEncoder pass
    = begin_pass(encoder, &color, 1, 0, WGPUStoreOp_Undefined);
  wgpuRenderPassEncoderSetScissorRect(pass, x, y, w, h);
  wgpuRenderPassEncoderSetPipeline(pass, state.pipelines.skygen);
  wgpuRenderPassEncoderSetBindGroup(pass, 0, state.bind_groups.skygen, 0, NULL);
  wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
  end_pass(pass);
}

static void build_sky_mips(WGPUCommandEncoder encoder, uint32_t s)
{
  for (uint32_t i = 1; i < state.sky.mip_count; ++i) {
    draw_screen(encoder, state.sky.mip_views[s][i], WGPULoadOp_Clear,
                state.pipelines.mip, state.sky.mip_groups[s][i], 0, 0);
  }
}

static void write_sky_uniforms(double time)
{
  struct {
    float time;
    float clouds;
    uint32_t steps;
    uint32_t pad;
  } u = {(float)time, state.on[FEATURE_CLOUDS] ? 1.0f : 0.0f,
         qualities[state.quality].sky_steps, 0};
  wgpuQueueWriteBuffer(state.wgpu_context->queue, state.buffers.skygen, 0, &u,
                       sizeof(u));
}

/* Renders all three panoramas at once */
static void refresh_sky(double time)
{
  write_sky_uniforms(time);
  WGPUCommandEncoder encoder
    = wgpuDeviceCreateCommandEncoder(state.wgpu_context->device, NULL);
  for (uint32_t s = 0; s < 3; ++s) {
    draw_sky_region(encoder, s, 0, 0, state.sky.width, state.sky.height);
    build_sky_mips(encoder, s);
  }
  submit(encoder);
  state.sky.tile          = 0;
  state.sky.blend         = 0;
  state.sky.next_time     = time + SKY_CYCLE;
  state.sky.needs_refresh = false;
}

/* One tile per frame into the hidden panorama; the two visible ones are
 * cross-faded. */
static void update_sky(WGPUCommandEncoder encoder, double time)
{
  const uint32_t next  = (state.sky.rotation + 2) % 3;
  const uint32_t tiles = SKY_TILES_X * SKY_TILES_Y;
  const uint32_t tw    = state.sky.width / SKY_TILES_X;
  const uint32_t th    = state.sky.height / SKY_TILES_Y;
  write_sky_uniforms(state.sky.next_time);
  draw_sky_region(encoder, next, (state.sky.tile % SKY_TILES_X) * tw,
                  (state.sky.tile / SKY_TILES_X) * th, tw, th);
  state.sky.tile++;
  state.sky.blend = (float)state.sky.tile / (float)tiles;
  if (state.sky.tile == tiles) {
    build_sky_mips(encoder, next);
    state.sky.rotation  = (state.sky.rotation + 1) % 3;
    state.sky.tile      = 0;
    state.sky.blend     = 0;
    state.sky.next_time = time + SKY_CYCLE;
  }
}

static void simulate_leaves(WGPUCommandEncoder encoder, double dt, double time)
{
  sim_uniforms_t u = {
    .dt          = (float)dt,
    .time        = (float)time,
    .count       = qualities[state.quality].falling,
    .emit_count  = state.emitter_count,
    .ground_rect = {(float)WALK_RECT[0], (float)WALK_RECT[1],
                    (float)(1 / WALK_RECT[2]), (float)(1 / WALK_RECT[3])},
  };
  for (uint32_t i = 0; i < state.emitter_count; ++i) {
    for (uint32_t k = 0; k < 4; ++k) {
      u.emit[i][k] = (float)state.emitters[i][k];
    }
  }
  wgpuQueueWriteBuffer(state.wgpu_context->queue, state.buffers.sim, 0, &u,
                       sizeof(u));
  WGPUComputePassEncoder pass
    = wgpuCommandEncoderBeginComputePass(encoder, NULL);
  wgpuComputePassEncoderSetPipeline(pass, state.pipelines.sim);
  wgpuComputePassEncoderSetBindGroup(
    pass, 0, state.bind_groups.sim[state.sim_read], 0, NULL);
  wgpuComputePassEncoderDispatchWorkgroups(pass, (u.count + 63) / 64, 1, 1);
  wgpuComputePassEncoderEnd(pass);
  wgpuComputePassEncoderRelease(pass);
  state.sim_read = 1 - state.sim_read;
}

/* -------------------------------------------------------------------------- *
 * Rendering
 * -------------------------------------------------------------------------- */

/* Replaces the near plane of projection P with view space plane c (Lengyel,
 * for a [0, 1] depth range) */
static void oblique_near_plane(mat4 P, const vec4 c)
{
  const float qx = (glm_signf(c[0]) + P[2][0]) / P[0][0];
  const float qy = (glm_signf(c[1]) + P[2][1]) / P[1][1];
  const float qz = -1.0f;
  const float qw = (1.0f + P[2][2]) / P[3][2];
  const float s  = 1.0f / (c[0] * qx + c[1] * qy + c[2] * qz + c[3] * qw);
  P[0][2]        = c[0] * s;
  P[1][2]        = c[1] * s;
  P[2][2]        = c[2] * s;
  P[3][2]        = c[3] * s;
}

static void write_frame_uniforms(frame_uniforms_t* u, bool reflection)
{
  const bool* on = state.on;
  const double w = reflection ? state.targets.refl_width : state.targets.width;
  const double h
    = reflection ? state.targets.refl_height : state.targets.height;
  const float time = (float)state.game.sim_time;
  vec3 sun;
  sun_direction(sun);
  glm_mat4_copy(state.shadow_mat, u->shadow_mat);
  glm_vec4_copy((vec4){(float)state.cam.x,
                       (float)(reflection ? -state.cam.y : state.cam.y),
                       (float)state.cam.z, time},
                u->cam);
  glm_vec4_copy(
    (vec4){sun[0], sun[1], sun[2], on[FEATURE_SHADOWS] ? 1.0f : 0.0f},
    u->sun_dir);
  glm_vec4_copy((vec4){0.52f, 0.55f, 0.6f, on[FEATURE_LIGHTMAP] ? 1.0f : 0.0f},
                u->sun_col);
  glm_vec4_copy((vec4){0.006f, 0.028f, on[FEATURE_FOG] ? 1.0f : 0.0f, 0.92f},
                u->fog);
  glm_vec4_copy((vec4){on[FEATURE_REFLECTIONS] ? 1.0f : 0.0f,
                       on[FEATURE_RIPPLES] ? 1.0f : 0.0f,
                       on[FEATURE_A2C] && on[FEATURE_MSAA] ? 1.0f : 0.0f,
                       on[FEATURE_CLOUDS] ? 1.0f : 0.0f},
                u->toggle);
  glm_vec4_copy((vec4){(float)w, (float)h, (float)(1.0 / w), (float)(1.0 / h)},
                u->viewport);
  glm_vec4_copy((vec4){state.sky.blend, reflection ? 1.0f : 0.0f,
                       (float)state.cam.fade, (float)state.cam.beam},
                u->misc);
  for (uint32_t i = 0; i < state.lamp_count; ++i) {
    const lamp_t* L = &state.lamps[i];
    glm_vec4_copy(
      (vec4){(float)L->p[0], (float)L->p[1], (float)L->p[2], (float)L->radius},
      u->lamp_pos[i]);
    glm_vec4_copy((vec4){(float)L->color[0], (float)L->color[1],
                         (float)L->color[2], (float)L->cone_cos},
                  u->lamp_col[i]);
    glm_vec4_copy((vec4){(float)L->dir[0], (float)L->dir[1], (float)L->dir[2],
                         (float)L->volumetric},
                  u->lamp_dir[i]);
  }
}

/* Camera matrices; the reflection is mirrored about the water with an oblique
 * near plane at y = 0 */
static void update_frame_uniforms(void)
{
  static frame_uniforms_t main_u, refl_u;
  /* camera.c holds the view matrix: pitch and yaw in degrees, and the
   * translation is the negated eye position */
  const double yaw   = atan2(-state.cam.fx, -state.cam.fz);
  const double pitch = asin(clampd(state.cam.fy, -1.0, 1.0));
  camera_set_rotation(
    &state.camera,
    (vec3){(float)(-pitch * 180.0 / PI_D), (float)(-yaw * 180.0 / PI_D), 0.0f});
  camera_set_translation(
    &state.camera,
    (vec3){(float)-state.cam.x, (float)-state.cam.y, (float)-state.cam.z});

  mat4 proj, view, vp, mirror = GLM_MAT4_IDENTITY_INIT, refl_view, tmp;
  glm_perspective_rh_zo((float)state.cam.fov,
                        (float)state.targets.width
                          / (float)state.targets.height,
                        0.12f, 3200.0f, proj);
  glm_mat4_copy(state.camera.matrices.view, view);
  glm_mat4_mul(proj, view, vp);
  mirror[1][1] = -1.0f;
  glm_mat4_mul(view, mirror, refl_view);
  glm_mat4_mul(proj, refl_view, tmp);
  glm_mat4_inv(tmp, refl_u.inv_view_proj);

  /* world plane (0, 1, 0, 0) seen by the mirrored camera */
  mat4 inv_view, proj_refl;
  glm_mat4_inv(refl_view, inv_view);
  const vec4 plane
    = {inv_view[0][1], inv_view[1][1], inv_view[2][1], inv_view[3][1]};
  glm_mat4_copy(proj, proj_refl);
  oblique_near_plane(proj_refl, plane);
  glm_mat4_mul(proj_refl, refl_view, refl_u.view_proj);
  write_frame_uniforms(&refl_u, true);

  glm_mat4_copy(vp, main_u.view_proj);
  glm_mat4_inv(vp, main_u.inv_view_proj);
  write_frame_uniforms(&main_u, false);
  WGPUQueue queue = state.wgpu_context->queue;
  wgpuQueueWriteBuffer(queue, state.buffers.frame, 0, &main_u, sizeof(main_u));
  wgpuQueueWriteBuffer(queue, state.buffers.frame_reflection, 0, &refl_u,
                       sizeof(refl_u));
}

static void draw_mesh(WGPURenderPassEncoder pass, mesh_id_t id)
{
  const gpu_mesh_t* mesh = &state.meshes[id];
  wgpuRenderPassEncoderSetVertexBuffer(pass, 0, mesh->vertex, 0,
                                       WGPU_WHOLE_SIZE);
  wgpuRenderPassEncoderSetIndexBuffer(pass, mesh->index, WGPUIndexFormat_Uint32,
                                      0, WGPU_WHOLE_SIZE);
  wgpuRenderPassEncoderDrawIndexed(pass, mesh->index_count, 1, 0, 0, 0);
}

static void draw_world(WGPURenderPassEncoder pass, bool reflection)
{
  const uint32_t aa = !reflection && state.on[FEATURE_MSAA];
  const bool a2c    = aa && state.on[FEATURE_A2C];
  wgpuRenderPassEncoderSetBindGroup(
    pass, 0, state.bind_groups.global[state.sky.rotation][reflection], 0, NULL);

  wgpuRenderPassEncoderSetPipeline(pass, reflection ?
                                           state.pipelines.statics_reflection :
                                           state.pipelines.statics[aa]);
  wgpuRenderPassEncoderSetBindGroup(pass, 1, state.bind_groups.statics[0], 0,
                                    NULL);
  draw_mesh(pass, MESH_OPAQUE);
  if (reflection) {
    wgpuRenderPassEncoderSetBindGroup(pass, 1, state.bind_groups.statics[1], 0,
                                      NULL);
    draw_mesh(pass, MESH_WALKER);
  }
  wgpuRenderPassEncoderSetPipeline(pass, reflection ?
                                           state.pipelines.glass_reflection :
                                           state.pipelines.glass[aa]);
  wgpuRenderPassEncoderSetBindGroup(pass, 1, state.bind_groups.model[0], 0,
                                    NULL);
  draw_mesh(pass, MESH_GLASS);

  wgpuRenderPassEncoderSetPipeline(pass, a2c ? state.pipelines.leaf_a2c :
                                               state.pipelines.leaf[aa]);
  wgpuRenderPassEncoderSetBindGroup(pass, 1, state.bind_groups.leaf, 0, NULL);
  wgpuRenderPassEncoderSetVertexBuffer(pass, 0, state.buffers.blade, 0,
                                       WGPU_WHOLE_SIZE);
  wgpuRenderPassEncoderSetVertexBuffer(pass, 1, state.buffers.leaf_instances, 0,
                                       WGPU_WHOLE_SIZE);
  wgpuRenderPassEncoderDraw(pass, 6, state.leaf_count, 0, 0);
  if (state.on[FEATURE_GPU_LEAVES]) {
    wgpuRenderPassEncoderSetPipeline(pass, a2c ? state.pipelines.falling_a2c :
                                                 state.pipelines.falling[aa]);
    wgpuRenderPassEncoderSetVertexBuffer(
      pass, 1, state.buffers.particles[state.sim_read], 0, WGPU_WHOLE_SIZE);
    wgpuRenderPassEncoderDraw(pass, 6, qualities[state.quality].falling, 0, 0);
  }

  if (!reflection) {
    wgpuRenderPassEncoderSetPipeline(pass, a2c ? state.pipelines.wire_a2c :
                                                 state.pipelines.wire[aa]);
    wgpuRenderPassEncoderSetVertexBuffer(pass, 0, state.buffers.wires, 0,
                                         WGPU_WHOLE_SIZE);
    wgpuRenderPassEncoderDraw(pass, state.wire_count, 1, 0, 0);
    wgpuRenderPassEncoderSetPipeline(pass, state.pipelines.water[aa]);
    wgpuRenderPassEncoderSetBindGroup(pass, 1, state.bind_groups.water, 0,
                                      NULL);
    wgpuRenderPassEncoderSetVertexBuffer(pass, 0, state.buffers.water, 0,
                                         WGPU_WHOLE_SIZE);
    wgpuRenderPassEncoderDraw(pass, 4, 1, 0, 0);
  }

  wgpuRenderPassEncoderSetPipeline(pass, state.pipelines.sky[aa]);
  wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);

  if (!reflection) {
    wgpuRenderPassEncoderSetPipeline(pass, state.pipelines.decal[aa]);
    wgpuRenderPassEncoderSetBindGroup(pass, 1, state.bind_groups.decal, 0,
                                      NULL);
    draw_mesh(pass, MESH_DECAL);
  }
}

static void render_scene(double dt)
{
  wgpu_context_t* wgpu_context = state.wgpu_context;
  WGPUCommandEncoder encoder
    = wgpuDeviceCreateCommandEncoder(wgpu_context->device, NULL);
  const uint32_t aa = state.on[FEATURE_MSAA] ? 1 : 0;

  update_sky(encoder, state.game.sim_time);
  if (state.on[FEATURE_GPU_LEAVES]) {
    simulate_leaves(encoder, dt, state.game.sim_time);
  }
  update_frame_uniforms();

  /* planar reflection */
  if (state.on[FEATURE_REFLECTIONS] && state.cam.y > 0.02) {
    const WGPURenderPassColorAttachment color
      = color_attachment(state.targets.refl_mips[0], WGPULoadOp_Clear);
    WGPURenderPassEncoder pass
      = begin_pass(encoder, &color, 1, state.targets.reflection_depth.view,
                   WGPUStoreOp_Discard);
    draw_world(pass, true);
    end_pass(pass);
    for (uint32_t i = 1; i < state.targets.refl_mip_count; ++i) {
      draw_screen(encoder, state.targets.refl_mips[i], WGPULoadOp_Clear,
                  state.pipelines.mip, state.targets.refl_mip_groups[i], 0, 0);
    }
  }

  /* main HDR pass, resolved on the tile when multisampled */
  WGPURenderPassColorAttachment color = color_attachment(
    aa ? state.targets.ms_color.view : state.targets.resolve.view,
    WGPULoadOp_Clear);
  if (aa) {
    color.resolveTarget = state.targets.resolve.view;
    color.storeOp       = WGPUStoreOp_Discard;
  }
  WGPURenderPassEncoder pass
    = begin_pass(encoder, &color, 1,
                 aa ? state.targets.ms_depth.view : state.targets.depth.view,
                 WGPUStoreOp_Store);
  draw_world(pass, false);
  end_pass(pass);

  /* undo the reversible tone map and keep a single sample of the depth */
  const WGPURenderPassColorAttachment decoded[2] = {
    color_attachment(state.targets.scene.view, WGPULoadOp_Clear),
    color_attachment(state.targets.depth_copy.view, WGPULoadOp_Clear),
  };
  pass = begin_pass(encoder, decoded, 2, 0, WGPUStoreOp_Undefined);
  wgpuRenderPassEncoderSetPipeline(pass, state.pipelines.decode[aa]);
  wgpuRenderPassEncoderSetBindGroup(pass, 0, state.bind_groups.decode[aa], 0,
                                    NULL);
  wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
  end_pass(pass);

  /* soft fog banks and lighthouse beams (depth test in the shader) */
  WGPUBindGroup global = state.bind_groups.global[state.sky.rotation][0];
  if (state.on[FEATURE_FOG] || state.cam.beam > 0) {
    const WGPURenderPassColorAttachment scene
      = color_attachment(state.targets.scene.view, WGPULoadOp_Load);
    pass = begin_pass(encoder, &scene, 1, 0, WGPUStoreOp_Undefined);
    wgpuRenderPassEncoderSetBindGroup(pass, 0, global, 0, NULL);
    wgpuRenderPassEncoderSetBindGroup(pass, 1, state.bind_groups.post_depth, 0,
                                      NULL);
    if (state.on[FEATURE_FOG]) {
      wgpuRenderPassEncoderSetPipeline(pass, state.pipelines.fog);
      wgpuRenderPassEncoderSetVertexBuffer(pass, 0, state.buffers.quad, 0,
                                           WGPU_WHOLE_SIZE);
      wgpuRenderPassEncoderSetVertexBuffer(pass, 1, state.buffers.fog, 0,
                                           WGPU_WHOLE_SIZE);
      wgpuRenderPassEncoderDraw(pass, 4, state.fog_count, 0, 0);
    }
    if (state.cam.beam > 0) {
      wgpuRenderPassEncoderSetPipeline(pass, state.pipelines.beam);
      wgpuRenderPassEncoderSetVertexBuffer(pass, 0, state.buffers.beam, 0,
                                           WGPU_WHOLE_SIZE);
      wgpuRenderPassEncoderDraw(pass, state.beam_count, 2, 0, 0);
    }
    end_pass(pass);
  }

  /* half resolution light volumes */
  const WGPURenderPassColorAttachment volume
    = color_attachment(state.targets.volume.view, WGPULoadOp_Clear);
  pass = begin_pass(encoder, &volume, 1, 0, WGPUStoreOp_Undefined);
  wgpuRenderPassEncoderSetPipeline(pass, state.pipelines.volume);
  wgpuRenderPassEncoderSetBindGroup(pass, 0, global, 0, NULL);
  wgpuRenderPassEncoderSetBindGroup(pass, 1, state.bind_groups.post_depth, 0,
                                    NULL);
  wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
  end_pass(pass);

  /* bloom */
  for (uint32_t i = 0; i < BLOOM_LEVELS; ++i) {
    draw_screen(encoder, state.targets.bloom[i].view, WGPULoadOp_Clear,
                state.pipelines.down, state.bind_groups.down[i], 1,
                i * UNIFORM_ALIGN);
  }
  for (int i = (int)BLOOM_LEVELS - 2; i >= 0; --i) {
    draw_screen(encoder, state.targets.bloom[i].view, WGPULoadOp_Load,
                state.pipelines.up, state.bind_groups.up[i], 1,
                (uint32_t)(i + 1) * UNIFORM_ALIGN);
  }

  draw_screen(encoder, wgpu_context->swapchain_view, WGPULoadOp_Clear,
              state.pipelines.composite, state.bind_groups.composite, 0, 0);
  submit(encoder);
}

/* -------------------------------------------------------------------------- *
 * Camera director and walking
 * -------------------------------------------------------------------------- */

#define EYE_HEIGHT 1.62
#define WALK_SPEED 2.4
#define RUN_SPEED 4.4
#define LOOK_SPEED 0.0022
#define SHOT_TIME 8.0
#define SHOT_COUNT 4

/* four 8 s shots: eye from/to, target from/to */
static const double shots[SHOT_COUNT][12] = {
  {-0.9, 3.1, 25.0, 0.2, 2.7, 17.0, -0.3, 2.9, -12, 0.0, 3.1, -16},
  {-8.0, 1.7, 18.0, -10.8, 1.9, 14.2, -23, 12.0, 4.0, -23, 15.0, 2.5},
  {15.5, 2.0, 21.0, 19.5, 13.0, 19.5, 2.0, 4.2, 9.0, -5.0, 2.6, 4.0},
  /* starts west of the footbridge */
  {17.8, 1.15, -11.2, 7.5, 1.05, -11.0, -20, 4.4, -9.4, -22, 4.0, -9.6},
};

static double now_seconds(void)
{
  return (double)wgpu_now_ns() / SECONDS_TO_NS;
}

#ifdef __WAJIC__
/* Mouse look uses pointer lock in the browser */
// clang-format off
WAJIC(void, JSPointerLockInit, (), {
  var canvas = WA.canvas;
  WA.atfDx   = 0;
  WA.atfDy   = 0;
  document.addEventListener(
    'mousemove', function(e) {
      if (document.pointerLockElement === canvas) {
        WA.atfDx += e.movementX;
        WA.atfDy += e.movementY;
      }
    });
})

WAJIC(int, JSPointerLock, (int lock), {
  if (lock) {
    var p = WA.canvas.requestPointerLock();
    if (p && p.catch) {
      p.catch(function(){});
    }
  }
  else if (document.pointerLockElement) {
    document.exitPointerLock();
  }
  return document.pointerLockElement === WA.canvas ? 1 : 0;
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
  const v3_t d = v3_norm(v3(tx - ex, ty - ey, tz - ez));
  state.cam.x  = ex;
  state.cam.y  = ey;
  state.cam.z  = ez;
  state.cam.fx = d.x;
  state.cam.fy = d.y;
  state.cam.fz = d.z;
}

static void update_demo(double dt)
{
  state.game.demo_time
    = fmod(state.game.demo_time + dt, SHOT_COUNT * SHOT_TIME);
  const int i     = (int)(state.game.demo_time / SHOT_TIME);
  const double* s = shots[i];
  const double u  = state.game.demo_time / SHOT_TIME - i;
  const double t  = u * 0.6 + smoothd(u) * 0.4;
  aim(lerpd(s[0], s[3], t), lerpd(s[1], s[4], t), lerpd(s[2], s[5], t),
      lerpd(s[6], s[9], t), lerpd(s[7], s[10], t), lerpd(s[8], s[11], t));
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
#ifdef __WAJIC__
  lock_pointer(false); /* natively the cursor stays hidden until the title */
#endif
}

static void to_title(void)
{
  state.game.mode         = MODE_TITLE;
  state.game.demo_time    = 0;
  state.game.is_end_shown = false;
  state.game.hint_until   = 0;
  lock_pointer(false);
}

static void play(void)
{
  state.game.mode       = MODE_WALK;
  state.player.x        = SPAWN[0];
  state.player.y        = SPAWN[1];
  state.player.z        = SPAWN[2];
  state.player.eye_y    = SPAWN[1];
  state.player.yaw      = 0;
  state.player.pitch    = 0.05;
  state.cam.fade        = 0;
  state.game.hint_until = now_seconds() + HINT_SECONDS;
  lock_pointer(true);
}

static void update_walk(double dt)
{
  const double f = (key_down(KEY_W) || key_down(KEY_UP) ? 1 : 0)
                   - (key_down(KEY_S) || key_down(KEY_DOWN) ? 1 : 0);
  const double r = (key_down(KEY_D) || key_down(KEY_RIGHT) ? 1 : 0)
                   - (key_down(KEY_A) || key_down(KEY_LEFT) ? 1 : 0);
  if (f != 0 || r != 0) {
    const bool run = key_down(KEY_LEFT_SHIFT) || key_down(KEY_RIGHT_SHIFT);
    const double speed
      = (run ? RUN_SPEED : WALK_SPEED) / sqrt(f * f + r * r) * dt;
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
  state.cam.fade  = fmin(1, state.cam.fade + dt * 1.2);
  state.cam.beam  = 0;
  const double dx = state.player.x - BOOTH[0], dz = state.player.z - BOOTH[2];
  if (sqrt(dx * dx + dz * dz) < 2.8) {
    start_ending();
  }
}

static void update_fly(double dt)
{
  const double f     = (key_down(KEY_W) || key_down(KEY_UP) ? 1 : 0)
                       - (key_down(KEY_S) || key_down(KEY_DOWN) ? 1 : 0);
  const double r     = (key_down(KEY_D) || key_down(KEY_RIGHT) ? 1 : 0)
                       - (key_down(KEY_A) || key_down(KEY_LEFT) ? 1 : 0);
  const double u     = (key_down(KEY_E) ? 1 : 0) - (key_down(KEY_Q) ? 1 : 0);
  const bool fast    = key_down(KEY_LEFT_SHIFT) || key_down(KEY_RIGHT_SHIFT);
  const double speed = (fast ? 24 : 8) * dt;
  update_look();
  state.cam.x += (state.cam.fx * f + cos(state.player.yaw) * r) * speed;
  state.cam.y = fmax(0.15, state.cam.y + (state.cam.fy * f + u) * speed);
  state.cam.z += (state.cam.fz * f - sin(state.player.yaw) * r) * speed;
  state.cam.fade = 1;
}

/* Booth -> rise above it -> fly out to the lighthouse -> credits -> title */
static void update_ending(double dt)
{
  state.game.end_time += dt;
  const double t = state.game.end_time, bx = BOOTH[0], bz = BOOTH[2];
  if (t < 1.4) {
    /* pull back from the booth while fading out */
    const double k  = smoothd(t / 1.4);
    const double* e = state.game.end_from;
    aim(lerpd(e[0], bx + 6.5, k), lerpd(e[1], 2.6, k), lerpd(e[2], bz + 4, k),
        lerpd(e[3], bx, k), lerpd(e[4], 1.4, k), lerpd(e[5], bz, k));
    state.cam.fade = 1 - k;
    return;
  }
  const double lx = LIGHTHOUSE[0], lz = LIGHTHOUSE[2];
  const double dx = lx - bx, dz = lz - bz, dl = sqrt(dx * dx + dz * dz);
  const double ux = dx / dl, uz = dz / dl;
  if (t < 11) {
    const double k = smoothd((t - 1.4) / 9.6), a = (1 - k) * (1 - k),
                 bb = 2 * k * (1 - k), c = k * k;
    const double ex = a * (bx + 6.5) + bb * (bx + 5) + c * (bx - 1);
    const double ey = a * 2.6 + bb * 7.5 + c * 14;
    const double ez = a * (bz + 4) + bb * (bz + 3) + c * bz;
    aim(ex, ey, ez, lerpd(bx, lx, c), lerpd(1.4, 20, c), lerpd(bz, lz, c));
  }
  else {
    const double s = t - 11, d = 1.1 * s + 0.1 * s * s; /* accelerate gently */
    /* swing out so the view keeps changing */
    const double side = 14 * sin(PI_D * clampd(s / 35, 0, 1));
    aim(bx - 1 + ux * d - uz * side, 14 + 11 * smoothd(clampd(s / 30, 0, 1)),
        bz + uz * d + ux * side, lx, 22, lz);
  }
  state.cam.fade = clampd((t - 1.4) / 2, 0, 1) * clampd((46 - t) / 2, 0, 1);
  state.cam.beam = clampd((t - 12) / 9, 0, 1) * 0.8;
  if (t > 28) {
    state.game.is_end_shown = true;
  }
  if (t > 46.5) {
    to_title();
  }
}

static void toggle_feature(int n)
{
  state.on[n] = !state.on[n];
  if (n == FEATURE_CLOUDS) {
    state.sky.needs_refresh = true;
    state.sky.time          = state.sky.next_time;
  }
  snprintf(state.game.toast, sizeof(state.game.toast), "%d  %s: %s", n,
           feature_names[n - 1], state.on[n] ? "on" : "off");
  state.game.toast_until = now_seconds() + TOAST_SECONDS;
}

static void set_quality(quality_level_t quality)
{
  if (quality != state.quality) {
    state.quality         = quality;
    state.quality_changed = true;
  }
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
  mat4 model    = GLM_MAT4_IDENTITY_INIT;
  model[0][0]   = c;
  model[0][2]   = -s;
  model[2][0]   = s;
  model[2][2]   = c;
  model[3][0]   = (float)state.player.x;
  model[3][1]
    = state.game.mode == MODE_WALK ? (float)state.player.eye_y : -100.0f;
  model[3][2] = (float)state.player.z;
  wgpuQueueWriteBuffer(state.wgpu_context->queue, state.buffers.model_walker, 0,
                       model, sizeof(mat4));
  /* keep the vertical field of view, but never narrower than about 80 degrees
   * horizontally */
  state.cam.fov = fmax(
    0.93,
    2 * atan(0.8 * (double)state.targets.height / (double)state.targets.width));
}

/* -------------------------------------------------------------------------- *
 * User interface (Dear ImGui)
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

static void body_text(ImDrawList* list, float x, float y, float size,
                      ImU32 color, const char* text, const char* end)
{
  ImDrawList_AddText_FontPtr(list, igGetFont(), size, (ImVec2){x, y}, color,
                             text, end, 0.0f, NULL);
}

/* Lines of text, centred on cx (or left aligned at x when centred is false).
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
      body_text(list, centred ? x - s.x / 2 : x, y, size, color, text, end);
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
static bool menu_button(const char* id, const char* label, float x, float y,
                        float w, float h, float em, float spacing,
                        float background, ImU32 text_color, ImU32 border)
{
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
  const float cap = em * CAP_HEIGHT;
  draw_heading(
    list, label,
    x + (w - heading_width(label, em, spacing)) / 2 + spacing * em / 2,
    y + (h - cap) / 2, em, spacing, fmaxf(1.0f, em * 0.065f), text_color);
  return clicked;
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

  static const char* levels[3] = {"DEFAULT", "HIGH", "ULTRA"};
  const float b_em = 2.2f * vh, pad = 1.3f * b_em, gap = 1.2f * vw;
  const float b_y = top + 2 * em + 11.5f * vh, b_h = 5.3f * vh;
  float widths[3], row                             = 2 * gap;
  for (int i = 0; i < 3; ++i) {
    widths[i] = heading_width(levels[i], b_em, 0.14f) + 2 * pad;
    row += widths[i];
  }
  float x = cx - row / 2;
  for (int i = 0; i < 3; ++i) {
    const bool selected = state.quality == (quality_level_t)i;
    if (menu_button(levels[i], levels[i], x, b_y, widths[i], b_h, b_em, 0.14f,
                    selected ? 0.87f : 0.6f,
                    selected ? rgba(0xff, 0x8a, 0x2a, 1) :
                               rgba(0xdf, 0xe6, 0xee, 1),
                    0)) {
      set_quality((quality_level_t)i);
    }
    x += widths[i] + gap;
  }

  const float p_em = 2.8f * vh,
              p_w  = heading_width("PLAY", p_em, 0.14f) + 6.0f * p_em;
  if (menu_button("play", "PLAY", cx - p_w / 2, b_y + b_h + 5 * vh, p_w,
                  6.9f * vh, p_em, 0.14f, 0.4f, rgba(0xdf, 0xe6, 0xee, 1),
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

static void render_gui(double dt)
{
  const double now      = now_seconds();
  state.game.end_alpha  = fade_towards(state.game.end_alpha,
                                       state.game.is_end_shown ? 1 : 0, dt, 3);
  state.game.hint_alpha = fade_towards(
    state.game.hint_alpha, now < state.game.hint_until ? 1 : 0, dt, 0.5);
  state.game.toast_alpha = fade_towards(
    state.game.toast_alpha, now < state.game.toast_until ? 1 : 0, dt, 0.5);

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
        = "WASD walk · mouse look · Shift faster · Esc release mouse · 1-9 "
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
  const char* label = state.assets.has_failed ?
                        "Could not start: missing assets (see the console)" :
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
  if (key >= KEY_1 && key <= KEY_9) {
    toggle_feature((int)(key - KEY_1) + 1);
  }
  else if (key == KEY_F
           && (state.game.mode == MODE_WALK || state.game.mode == MODE_FLY)) {
    state.game.mode = state.game.mode == MODE_WALK ? MODE_FLY : MODE_WALK;
    snprintf(state.game.toast, sizeof(state.game.toast), "%s",
             state.game.mode == MODE_FLY ? "Free flight (Q down, E up)" :
                                           "Walking");
    state.game.toast_until = now_seconds() + TOAST_SECONDS;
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
  imgui_overlay_handle_input(wgpu_context, input_event);
  if (state.loading.stage != LOAD_DONE) {
    return;
  }

  /* One event arrives per frame, so presses are detected from the persistent
   * key state rather than the event type */
  static const keycode_t pressable[]
    = {KEY_1, KEY_2, KEY_3, KEY_4, KEY_5, KEY_6,
       KEY_7, KEY_8, KEY_9, KEY_F, KEY_M, KEY_ESCAPE};
  if (!imgui_overlay_want_capture_keyboard()) {
    for (uint32_t i = 0; i < ARRAY_SIZE(pressable); ++i) {
      const keycode_t key = pressable[i];
      if (input_event->keys_down[key] && !state.input.keys[key]) {
        on_key_press(key);
      }
    }
    memcpy(state.input.keys, input_event->keys_down, sizeof(state.input.keys));
  }

  /* Only one event arrives per frame, but cursor position and button state
   * persist, so mouse look runs for every event type: the character repeat of a
   * held movement key must not drop the mouse motion of that frame. */
  const bool is_playing
    = state.game.mode == MODE_WALK || state.game.mode == MODE_FLY;
  const bool is_down = input_event->mouse_btn_pressed
                       && input_event->mouse_button == BUTTON_LEFT;
  const bool is_click
    = is_down && !state.input.was_down && !imgui_overlay_want_capture_mouse();
  /* captured: every motion looks around, otherwise only dragging does */
  const bool is_looking
    = is_playing
      && (state.input.is_captured
          || (is_down && !imgui_overlay_want_capture_mouse()));
  if (is_looking && state.input.is_looking) {
    look_by(input_event->mouse_x - state.input.last_x,
            input_event->mouse_y - state.input.last_y);
  }
  state.input.is_looking = is_looking;
  state.input.was_down   = is_down;
  state.input.last_x     = input_event->mouse_x;
  state.input.last_y     = input_event->mouse_y;
  if (is_click && state.game.mode != MODE_TITLE) {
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

static void load_step(void)
{
  const double frac = (double)state.loading.step / MATERIAL_LAYERS;
  switch (state.loading.stage) {
    case LOAD_ASSETS:
      sfetch_dowork();
      if (state.assets.is_ready[0] && state.assets.is_ready[1]) {
        free(state.assets.buffer);
        state.assets.buffer = NULL;
        init_generation_resources();
        set_progress(0.08, "casting concrete");
        next_stage(LOAD_MATERIALS);
      }
      break;
    case LOAD_MATERIALS:
      set_progress(0.08 + 0.07 * frac, "casting concrete");
      if (generate_materials(&state.textures.albedo, state.pipelines.texgen,
                             state.bind_groups.gen,
                             WGPUTextureFormat_RGBA8UnormSrgb)) {
        set_progress(0.15, "chiselling detail");
        next_stage(LOAD_NORMALS);
      }
      break;
    case LOAD_NORMALS:
      set_progress(0.15 + 0.07 * frac, "chiselling detail");
      if (generate_materials(&state.textures.normal, state.pipelines.normalgen,
                             state.bind_groups.normalgen,
                             WGPUTextureFormat_RGBA8Unorm)) {
        generate_ripple();
        set_progress(0.22, "gathering clouds");
        next_stage(LOAD_NOISE);
      }
      break;
    case LOAD_NOISE:
      set_progress(0.22 + 0.08 * state.loading.step / NOISE_SIZE,
                   "gathering clouds");
      if (generate_noise()) {
        set_progress(0.31, "pouring the city");
        next_stage(LOAD_WORLD);
      }
      break;
    case LOAD_WORLD:
      generate_world();
      set_progress(0.38, "laying out lightmaps");
      next_stage(LOAD_UPLOAD);
      break;
    case LOAD_UPLOAD:
      pack_lightmap(&state.builder, LIGHTMAP_SIZE);
      upload_world();
      init_static_bind_groups();
      set_progress(0.45, "baking sky light");
      next_stage(LOAD_BAKE_GBUFFER);
      break;
    case LOAD_BAKE_GBUFFER:
      bake_gbuffer();
      next_stage(LOAD_BAKE_SKY);
      break;
    case LOAD_BAKE_SKY:
      set_progress(0.45 + 0.325 * state.loading.step / BAKE_SKY_SAMPLES,
                   "baking sky light");
      if (bake_views(0, BAKE_SKY_SAMPLES)) {
        next_stage(LOAD_BAKE_LAMPS);
      }
      break;
    case LOAD_BAKE_LAMPS: {
      const uint32_t count = state.lamp_count * BAKE_LAMP_SAMPLES;
      set_progress(0.775 + 0.175 * state.loading.step / count,
                   "baking lamp light");
      if (bake_views(BAKE_SKY_SAMPLES, BAKE_SKY_SAMPLES + count)) {
        set_progress(0.96, "raising the sky");
        next_stage(LOAD_FINISH);
      }
    } break;
    case LOAD_FINISH:
      bake_dilate();
      apply_quality();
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
  set_progress(0.01, "compiling shaders");

  camera_init(&state.camera);
  state.camera.type  = CameraType_FirstPerson;
  state.cam.fade     = 1;
  state.cam.fz       = -1;
  state.player.x     = SPAWN[0];
  state.player.y     = SPAWN[1];
  state.player.z     = SPAWN[2];
  state.player.eye_y = SPAWN[1];

  init_samplers();
  init_uniform_buffers();
  init_bind_group_layouts();
  init_scene_pipelines();
  init_bake_pipelines();
  init_post_pipelines();
  init_assets();
  imgui_overlay_init(wgpu_context);
#ifdef __WAJIC__
  JSPointerLockInit();
#endif
  set_progress(0.05, "mixing concrete");
  return EXIT_SUCCESS;
}

static void resize_targets(wgpu_context_t* wgpu_context)
{
  const uint32_t w = (uint32_t)MAX(wgpu_context->width, 1);
  const uint32_t h = (uint32_t)MAX(wgpu_context->height, 1);
  if (w != state.targets.width || h != state.targets.height) {
    init_targets(w, h);
  }
}

static int frame(struct wgpu_context_t* wgpu_context)
{
  const uint64_t now = wgpu_now_ns();
  const double delta = state.game.last_ns ?
                         (double)(now - state.game.last_ns) / SECONDS_TO_NS :
                         1.0 / 60.0;
  state.game.last_ns = now;
  const double dt    = fmin(delta, 0.05);

#ifdef __WAJIC__
  float movement[2] = {0};
  JSPointerDelta(movement);
  if (state.game.mode == MODE_WALK || state.game.mode == MODE_FLY) {
    look_by(movement[0], movement[1]);
  }
#endif

  imgui_overlay_new_frame(wgpu_context, (float)delta);
  if (state.loading.stage != LOAD_DONE) {
    load_step();
  }

  if (state.loading.stage != LOAD_DONE) {
    gui_loading_screen();
    WGPUCommandEncoder encoder
      = wgpuDeviceCreateCommandEncoder(wgpu_context->device, NULL);
    WGPURenderPassColorAttachment color
      = color_attachment(wgpu_context->swapchain_view, WGPULoadOp_Clear);
    color.clearValue = (WGPUColor){5 / 255.0, 8 / 255.0, 13 / 255.0, 1};
    end_pass(begin_pass(encoder, &color, 1, 0, WGPUStoreOp_Undefined));
    submit(encoder);
  }
  else {
    if (state.quality_changed) {
      apply_quality();
    }
    resize_targets(wgpu_context);
    if (state.sky.needs_refresh) {
      refresh_sky(state.sky.time);
    }
    state.game.sim_time += dt;
    update_game(dt);
    render_scene(dt);
    render_gui(dt);
  }

  imgui_overlay_render(wgpu_context);
  return EXIT_SUCCESS;
}

static void release_pipelines(void)
{
  WGPURenderPipeline* pipelines[] = {
    &state.pipelines.statics[0],
    &state.pipelines.statics[1],
    &state.pipelines.glass[0],
    &state.pipelines.glass[1],
    &state.pipelines.statics_reflection,
    &state.pipelines.glass_reflection,
    &state.pipelines.leaf[0],
    &state.pipelines.leaf[1],
    &state.pipelines.leaf_a2c,
    &state.pipelines.falling[0],
    &state.pipelines.falling[1],
    &state.pipelines.falling_a2c,
    &state.pipelines.wire[0],
    &state.pipelines.wire[1],
    &state.pipelines.wire_a2c,
    &state.pipelines.water[0],
    &state.pipelines.water[1],
    &state.pipelines.sky[0],
    &state.pipelines.sky[1],
    &state.pipelines.decal[0],
    &state.pipelines.decal[1],
    &state.pipelines.depth,
    &state.pipelines.depth_leaf,
    &state.pipelines.bake_surface,
    &state.pipelines.bake_point,
    &state.pipelines.bake_leaf,
    &state.pipelines.bake,
    &state.pipelines.dilate,
    &state.pipelines.fog,
    &state.pipelines.beam,
    &state.pipelines.decode[0],
    &state.pipelines.decode[1],
    &state.pipelines.volume,
    &state.pipelines.down,
    &state.pipelines.up,
    &state.pipelines.composite,
    &state.pipelines.skygen,
    &state.pipelines.noise3d,
    &state.pipelines.texgen,
    &state.pipelines.normalgen,
    &state.pipelines.ripplegen,
    &state.pipelines.mip,
  };
  for (uint32_t i = 0; i < ARRAY_SIZE(pipelines); ++i) {
    WGPU_RELEASE_RESOURCE(RenderPipeline, *pipelines[i])
  }
  WGPU_RELEASE_RESOURCE(ComputePipeline, state.pipelines.sim)
}

static void shutdown(struct wgpu_context_t* wgpu_context)
{
  UNUSED_VAR(wgpu_context);
  imgui_overlay_shutdown();
  sfetch_shutdown();
  free(state.assets.buffer);
  release_builder();
  free(state.colliders);

  release_targets();
  release_sky();
  release_bake_resources();
  for (uint32_t r = 0; r < 3; ++r) {
    release_bind_group(&state.bind_groups.global[r][0]);
    release_bind_group(&state.bind_groups.global[r][1]);
  }
  WGPUBindGroup* groups[] = {
    &state.bind_groups.model[0],   &state.bind_groups.model[1],
    &state.bind_groups.statics[0], &state.bind_groups.statics[1],
    &state.bind_groups.decal,      &state.bind_groups.leaf,
    &state.bind_groups.light_vp,   &state.bind_groups.sim[0],
    &state.bind_groups.sim[1],     &state.bind_groups.skygen,
    &state.bind_groups.gen,        &state.bind_groups.normalgen,
  };
  for (uint32_t i = 0; i < ARRAY_SIZE(groups); ++i) {
    release_bind_group(groups[i]);
  }
  release_pipelines();
  WGPUBindGroupLayout* layouts[] = {
    &state.layouts.global,     &state.layouts.model,
    &state.layouts.statics,    &state.layouts.decal,
    &state.layouts.leaf,       &state.layouts.reflection,
    &state.layouts.light_vp,   &state.layouts.bake,
    &state.layouts.dilate,     &state.layouts.sim,
    &state.layouts.post_depth, &state.layouts.decode[0],
    &state.layouts.decode[1],  &state.layouts.down,
    &state.layouts.composite,  &state.layouts.skygen,
    &state.layouts.gen,        &state.layouts.normalgen,
    &state.layouts.mip,
  };
  for (uint32_t i = 0; i < ARRAY_SIZE(layouts); ++i) {
    WGPU_RELEASE_RESOURCE(BindGroupLayout, *layouts[i])
  }
  gpu_texture_t* textures[] = {
    &state.textures.albedo, &state.textures.normal,   &state.textures.ripple,
    &state.textures.leaf,   &state.textures.decal,    &state.textures.noise3d,
    &state.textures.ground, &state.textures.lightmap, &state.textures.shadow,
  };
  for (uint32_t i = 0; i < ARRAY_SIZE(textures); ++i) {
    release_texture(textures[i]);
  }
  WGPUSampler* samplers[] = {
    &state.samplers.sky,          &state.samplers.repeat_aniso,
    &state.samplers.linear_clamp, &state.samplers.leaf,
    &state.samplers.decal,        &state.samplers.shadow,
    &state.samplers.noise,        &state.samplers.reflection,
  };
  for (uint32_t i = 0; i < ARRAY_SIZE(samplers); ++i) {
    WGPU_RELEASE_RESOURCE(Sampler, *samplers[i])
  }
  for (uint32_t m = 0; m < MESH_COUNT; ++m) {
    release_buffer(&state.meshes[m].vertex);
    release_buffer(&state.meshes[m].index);
    release_buffer(&state.meshes[m].rect);
    release_buffer(&state.meshes[m].points);
  }
  WGPUBuffer* buffers[] = {
    &state.buffers.leaf_instances,
    &state.buffers.particles[0],
    &state.buffers.particles[1],
    &state.buffers.wires,
    &state.buffers.fog,
    &state.buffers.water,
    &state.buffers.blade,
    &state.buffers.quad,
    &state.buffers.beam,
    &state.buffers.frame,
    &state.buffers.frame_reflection,
    &state.buffers.model_identity,
    &state.buffers.model_walker,
    &state.buffers.materials,
    &state.buffers.sim,
    &state.buffers.light_vp,
    &state.buffers.bake,
    &state.buffers.gen,
    &state.buffers.skygen,
    &state.buffers.down_params,
    &state.buffers.up_params,
  };
  for (uint32_t i = 0; i < ARRAY_SIZE(buffers); ++i) {
    release_buffer(buffers[i]);
  }
}

int main(void)
{
  wgpu_start(&(wgpu_desc_t){
    .title           = "After the Flood",
    .width           = 1280,
    .height          = 720,
    .no_depth_buffer = true,
    .init_cb         = init,
    .frame_cb        = frame,
    .shutdown_cb     = shutdown,
    .input_event_cb  = input_event_cb,
  });

  return EXIT_SUCCESS;
}

/* -------------------------------------------------------------------------- *
 * WGSL Shaders
 *
 * Render targets have their origin at the top left (bottom left in GL): screen
 * space y offsets and dFdy() are negated where they matter.
 * -------------------------------------------------------------------------- */

// clang-format off
static const char* frame_wgsl = CODE(
  diagnostic(off, derivative_uniformity);
  struct Frame {
    view_proj : mat4x4f,
    inv_view_proj : mat4x4f,
    shadow_mat : mat4x4f,
    cam : vec4f,
    sun_dir : vec4f,
    sun_col : vec4f,
    fog : vec4f,
    toggle : vec4f,
    viewport : vec4f,
    misc : vec4f,
    lamp_pos : array<vec4f, 16>,
    lamp_col : array<vec4f, 16>,
    lamp_dir : array<vec4f, 16>,
  }
  @group(0) @binding(0) var<uniform> F : Frame;

  // Output is reversibly tonemapped so the MSAA resolve averages in a
  // perceptual-ish space
  fn rtm(c : vec3f) -> vec3f { return c / (1.0 + max(c.r, max(c.g, c.b))); }
);

static const char* globals_wgsl = CODE(
  @group(0) @binding(1) var t_sky : texture_2d<f32>;
  @group(0) @binding(2) var t_sky_prev : texture_2d<f32>;
  @group(0) @binding(3) var s_sky : sampler;
  @group(0) @binding(4) var t_shadow : texture_depth_2d;
  @group(0) @binding(5) var s_shadow : sampler_comparison;
  @group(0) @binding(6) var t_ripple : texture_2d<f32>;
  @group(0) @binding(7) var s_repeat : sampler;
  @group(0) @binding(8) var t_lightmap : texture_2d<f32>;
  @group(0) @binding(9) var s_linear : sampler;
);

static const char* sky_lib_wgsl = CODE(
  fn sky_uv(d : vec3f) -> vec2f {
    return vec2f(atan2(d.z, d.x) / 6.2831853 + 0.5,
                 sqrt(asin(clamp(d.y, 0.0, 1.0)) / 1.5707963));
  }
  fn sky_tex(d : vec3f, lod : f32) -> vec3f {
    let uv = sky_uv(d);
    return mix(textureSampleLevel(t_sky_prev, s_sky, uv, lod).rgb,
               textureSampleLevel(t_sky, s_sky, uv, lod).rgb, F.misc.x);
  }
  fn sky_irr(n : vec3f) -> vec3f {
    let c = sky_tex(normalize(vec3f(n.x, max(n.y, 0.0) * 0.6 + 0.35, n.z)), 7.5);
    return c * mix(0.52, 1.2, n.y * 0.5 + 0.5);
  }
  fn fog_color(dir : vec3f) -> vec3f {
    return sky_tex(normalize(vec3f(dir.x, max(dir.y * 0.6, 0.025), dir.z)), 5.0)
           * vec3f(0.72, 0.8, 0.88);
  }
  fn fog_trans(wpos : vec3f) -> f32 {
    if (F.fog.z < 0.5) { return 1.0; }
    let v = wpos - F.cam.xyz;
    let d = length(v);
    let dy = v.y / max(d, 1e-3);
    let b = F.fog.y;
    var k = d;
    if (abs(dy) > 1e-3) { k = (1.0 - exp(-b * dy * d)) / (b * dy); }
    return exp(-F.fog.x * exp(-b * max(F.cam.y, 0.0)) * k);
  }
  fn apply_fog(col : vec3f, wpos : vec3f) -> vec3f {
    return mix(fog_color(normalize(wpos - F.cam.xyz)), col, fog_trans(wpos));
  }
);

static const char* light_lib_wgsl = CODE(
  fn shadow_tap(uv : vec2f, z : f32) -> f32 {
    return textureSampleCompareLevel(t_shadow, s_shadow, uv, z);
  }
  fn sun_shadow(p : vec3f, n : vec3f) -> f32 {
    if (F.sun_dir.w < 0.5) { return 1.0; }
    let sp = F.shadow_mat * vec4f(p + n * 0.06, 1.0);
    let c = vec2f(sp.x * 0.5 + 0.5, 0.5 - sp.y * 0.5);
    if (c.x <= 0.0 || c.x >= 1.0 || c.y <= 0.0 || c.y >= 1.0 || sp.z >= 1.0) {
      return 1.0;
    }
    let t = 1.3 / vec2f(textureDimensions(t_shadow));
    let z = sp.z - 0.0006;
    return 0.25 * (shadow_tap(c + vec2f(-t.x, 0.4 * t.y), z)
                   + shadow_tap(c + vec2f(0.4 * t.x, t.y), z)
                   + shadow_tap(c + vec2f(t.x, -0.4 * t.y), z)
                   + shadow_tap(c + vec2f(-0.4 * t.x, -t.y), z));
  }
  fn lamp_diffuse(p : vec3f, n : vec3f) -> vec3f {
    var s = vec3f(0.0);
    for (var i = 0u; i < 16u; i++) {
      let R = F.lamp_pos[i].w;
      if (R <= 0.0) { continue; }
      var L = F.lamp_pos[i].xyz - p;
      let d2 = dot(L, L);
      if (d2 > R * R) { continue; }
      L *= inverseSqrt(d2);
      let col = F.lamp_col[i];
      let cone = smoothstep(col.w, col.w + 0.25, dot(-L, F.lamp_dir[i].xyz));
      let w = clamp(1.0 - d2 * d2 / (R * R * R * R), 0.0, 1.0);
      s += col.rgb * cone * w * w * max(dot(n, L), 0.0) / (1.0 + d2);
    }
    return s;
  }
  fn lamp_specular(p : vec3f, n : vec3f, v : vec3f, rough : f32, f0 : vec3f)
    -> vec3f {
    var s = vec3f(0.0);
    let a = max(rough * rough, 0.002);
    let a2 = a * a;
    for (var i = 0u; i < 16u; i++) {
      let R = F.lamp_pos[i].w * 2.5;
      if (R <= 0.0) { continue; }
      var L = F.lamp_pos[i].xyz - p;
      let d2 = dot(L, L);
      if (d2 > R * R) { continue; }
      L *= inverseSqrt(d2);
      let h = normalize(L + v);
      let nh = max(dot(n, h), 0.0);
      let nl = max(dot(n, L), 0.0);
      let den = nh * nh * (a2 - 1.0) + 1.0;
      let D = a2 / (3.14159 * den * den);
      let Fr = f0 + (1.0 - f0) * pow(max(1.0 - max(dot(v, h), 0.0), 0.0), 5.0);
      let col = F.lamp_col[i];
      let cone = smoothstep(col.w - 0.3, col.w + 0.25,
                            dot(-L, F.lamp_dir[i].xyz));
      s += col.rgb * D * Fr * nl * cone / (1.0 + d2) * 0.25
           * (1.0 - d2 / (R * R));
    }
    return s;
  }
);

// -------- static world, glass and decals share one vertex shader
static const char* static_vs_wgsl = CODE(
  struct Model { m : mat4x4f }
  @group(1) @binding(0) var<uniform> model : Model;
  struct VOut {
    @builtin(position) pos : vec4f,
    @location(0) v_pos : vec3f,
    @location(1) v_nrm : vec3f,
    @location(2) v_uv : vec2f,
    @location(3) v_lm : vec2f,
    @location(4) v_light : vec4f,
    @location(5) @interpolate(flat) v_mat : u32,
    @location(6) @interpolate(flat) v_flags : u32,
    @location(7) v_tint : f32,
  }
  @vertex fn vs_main(@location(0) a_pos : vec3f, @location(1) a_nrm : vec3f,
                     @location(2) a_uv : vec2f, @location(3) a_lm : vec2f,
                     @location(4) a_mat : vec4f) -> VOut {
    var o : VOut;
    let wp = model.m * vec4f(a_pos, 1.0);
    o.v_pos = wp.xyz;
    o.v_nrm = mat3x3f(model.m[0].xyz, model.m[1].xyz, model.m[2].xyz) * a_nrm;
    o.v_uv = a_uv;
    o.v_lm = a_lm;
    o.v_mat = u32(a_mat.x * 255.0 + 0.5);
    o.v_flags = u32(a_mat.y * 255.0 + 0.5);
    o.v_tint = a_mat.z;
    let baked = textureSampleLevel(t_lightmap, s_linear, a_lm, 0.0);
    o.v_light = select(vec4f(0.0), baked, (o.v_flags & 1u) != 0u);
    o.pos = F.view_proj * wp;
    return o;
  }
);

static const char* static_fs_wgsl_part1 = CODE(
  struct Materials {
    a : array<vec4f, 24>, // texture layer, metres per tile, roughness, metal
    b : array<vec4f, 24>, // tint rgb, emissive
  }
  @group(1) @binding(1) var t_albedo : texture_2d_array<f32>;
  @group(1) @binding(2) var t_normal : texture_2d_array<f32>;
  @group(1) @binding(3) var<uniform> mats : Materials;
  fn ripple(uv : vec2f) -> f32 { return textureSample(t_ripple, s_repeat, uv).b; }

  struct Surface { alb : vec3f, n : vec3f, rough : f32 }
  // triplanar (rocks, bark, terrain)
  fn triplanar(p : vec3f, N : vec3f, layer : i32, rough : f32) -> Surface {
    var w = pow(abs(N), vec3f(4.0));
    w /= w.x + w.y + w.z;
    let alb = textureSample(t_albedo, s_repeat, p.zy, layer).rgb * w.x
              + textureSample(t_albedo, s_repeat, p.xz, layer).rgb * w.y
              + textureSample(t_albedo, s_repeat, p.xy, layer).rgb * w.z;
    let nx = textureSample(t_normal, s_repeat, p.zy, layer);
    let ny = textureSample(t_normal, s_repeat, p.xz, layer);
    let nz = textureSample(t_normal, s_repeat, p.xy, layer);
    let d = vec3f(0.0, nx.y - 0.5, nx.x - 0.5) * w.x
            + vec3f(ny.x - 0.5, 0.0, ny.y - 0.5) * w.y
            + vec3f(nz.x - 0.5, nz.y - 0.5, 0.0) * w.z;
    return Surface(alb, normalize(N + d * 2.2),
                   rough * mix(0.7, 1.25, nx.z * w.x + ny.z * w.y + nz.z * w.z));
  }
  // planar uv with a screen space tangent frame
  fn planar(uv : vec2f, pos : vec3f, N : vec3f, layer : i32, rough : f32)
    -> Surface {
    let alb = textureSample(t_albedo, s_repeat, uv, layer).rgb;
    let nm = textureSample(t_normal, s_repeat, uv, layer);
    let dp1 = dpdx(pos);
    let dp2 = -dpdy(pos);
    let du1 = dpdx(uv);
    let du2 = -dpdy(uv);
    let p2 = cross(dp2, N);
    let p1 = cross(N, dp1);
    let T = p2 * du1.x + p1 * du2.x;
    let Bt = p2 * du1.y + p1 * du2.y;
    let im = inverseSqrt(max(max(dot(T, T), dot(Bt, Bt)), 1e-20));
    let tn = vec3f(nm.xy * 2.0 - 1.0, 1.0);
    return Surface(alb, normalize(mat3x3f(T * im, Bt * im, N) * tn),
                   rough * mix(0.7, 1.3, nm.z));
  }
);

static const char* static_fs_wgsl_part2 = CODE(
  @fragment fn fs_main(in : VOut) -> @location(0) vec4f {
    if (F.misc.y > 0.5 && in.v_pos.y < -0.02) { discard; }
    let mat = in.v_mat;
    let vPos = in.v_pos;
    let A = mats.a[mat];
    let B = mats.b[mat];
    let N = normalize(in.v_nrm);
    let V = normalize(F.cam.xyz - vPos);
    let scale = 1.0 / A.y;
    var su : Surface;
    if ((in.v_flags & 4u) != 0u) {
      su = triplanar(vPos * scale, N, i32(A.x), A.z);
    } else {
      su = planar(in.v_uv * scale, vPos, N, i32(A.x), A.z);
    }
    var alb = su.alb * B.rgb * (0.7 + 0.6 * in.v_tint);
    var n = su.n;
    var rough = su.rough;
    let metal = A.w;

    // large-scale weathering breaks up tiling
    let big = ripple(vPos.xz * 0.037 + vPos.y * 0.051);
    let streak = ripple(vec2f((vPos.x + vPos.z) * 0.19, vPos.y * 0.017));
    if (mat <= 2u || mat == 12u || mat == 16u) {
      alb *= mix(0.72, 1.12, big)
             * mix(1.0, smoothstep(0.15, 0.6, streak) * 0.45 + 0.68,
                   1.0 - abs(N.y));
    }
    // damp darkening near the waterline and puddles on paving
    var wet = 1.0 - smoothstep(0.02, 0.22 + big * 0.35, vPos.y);
    if ((mat == 2u || mat == 16u) && N.y > 0.9) {
      let puddle = smoothstep(0.56, 0.66, ripple(vPos.xz * 0.083));
      wet = max(wet, puddle * 0.85);
      n = normalize(mix(n, N, puddle));
    }
    if (mat == 3u) { // rock: sharp facets and moss on top
      let flat_n = normalize(cross(dpdx(vPos), -dpdy(vPos)));
      n = normalize(n + flat_n * 1.1);
      let moss = smoothstep(0.52, 0.72, ripple(vPos.xz * 0.41 + vPos.y * 0.3))
                 * smoothstep(0.35, 0.85, N.y);
      alb = mix(alb, vec3f(0.035, 0.05, 0.012) * (0.6 + big), moss * 0.8);
    }
    if (mat == 3u || mat == 13u) {
      wet = max(wet, 0.15 + 0.35 * smoothstep(0.4, 0.7, big));
    }
    if (mat == 13u) { // island: turf and soil, rocky slopes, dark wet shore
      let turf = smoothstep(0.42, 0.62, ripple(vPos.xz * 0.023) * 0.65
                                        + ripple(vPos.xz * 0.11) * 0.35)
                 * smoothstep(0.55, 0.85, N.y);
      let green = mix(vec3f(0.022, 0.034, 0.012), vec3f(0.07, 0.058, 0.028),
                      ripple(vPos.xz * 0.31));
      alb = mix(alb * 0.75, green, turf);
      rough = mix(rough, 0.95, turf);
      wet = max(wet, 1.0 - smoothstep(0.4, 2.2, vPos.y));
    }
    alb *= mix(1.0, 0.48, wet);
    rough = mix(rough, 0.09, wet * wet);

    // geometric specular anti-aliasing
    let ddx = dpdx(n);
    let ddy = dpdy(n);
    rough = clamp(sqrt(rough * rough
                       + min(0.5 * (dot(ddx, ddx) + dot(ddy, ddy)), 0.18)),
                  0.04, 1.0);
    return shade(in, alb, n, N, V, rough, metal, B);
  }
);

static const char* static_fs_wgsl_part3 = CODE(
  fn shade(in : VOut, alb : vec3f, n : vec3f, N : vec3f, V : vec3f,
           rough : f32, metal : f32, B : vec4f) -> vec4f {
    let vPos = in.v_pos;
    // derivatives are taken here, in uniform control flow
    let lm_dx = dpdx(in.v_lm);
    let lm_dy = dpdy(in.v_lm);
    let city_w = max(fwidth(vec2f(in.v_uv.x * 0.55, vPos.y * 0.34)) * 1.5,
                     vec2f(1e-4));
    var lm : vec4f;
    if ((in.v_flags & 1u) != 0u) {
      lm = in.v_light;
    } else if ((in.v_flags & 2u) != 0u) {
      lm = vec4f(0.0, 0.0, 0.0, 0.9);
    } else {
      lm = textureSampleGrad(t_lightmap, s_linear, in.v_lm, lm_dx, lm_dy);
    }
    if (F.sun_col.w < 0.5) { lm = vec4f(lamp_diffuse(vPos, n), 1.0); }
    let ao = lm.a;
    let nv = max(dot(n, V), 1e-3);
    let f0 = mix(vec3f(0.04), alb, metal);
    let sh = sun_shadow(vPos, N);
    let sun = F.sun_col.rgb * max(dot(n, F.sun_dir.xyz), 0.0) * sh;
    let irr = sky_irr(n) * ao
              + vec3f(0.042, 0.058, 0.08) * (0.35 + 0.65 * ao) + lm.rgb + sun;
    var col = alb * (1.0 - metal) * irr;

    let R = reflect(-V, n);
    var env : vec3f;
    if (R.y > 0.0) {
      env = sky_tex(R, rough * 7.0);
    } else {
      env = mix(sky_tex(vec3f(R.x, 0.05, R.z), 6.0) * 0.35,
                vec3f(0.008, 0.012, 0.018), clamp(-R.y * 2.0, 0.0, 1.0));
    }
    let Fr = f0 + (max(vec3f(1.0 - rough), f0) - f0)
             * pow(max(1.0 - nv, 0.0), 5.0);
    col += env * Fr * mix(ao * ao, ao, 0.5) * (1.0 - rough * 0.6);
    let lamp_vis = clamp(dot(lm.rgb, vec3f(3.0)) + 0.12, 0.0, 1.0);
    col += lamp_specular(vPos, n, V, rough, f0) * lamp_vis;

    if (B.w > 0.0) { col += B.rgb * B.w; }
    if (in.v_mat == 11u) { // distant city: floor bands and clustered windows
      // box filtered over the pixel footprint, so window edges slide
      let g = vec2f(in.v_uv.x * 0.55, vPos.y * 0.34);
      let id = floor(g);
      let f = fract(g);
      let w = city_w;
      let block = floor(vPos.xz * 0.11);
      // dot() written out: it lowers differently from GLSL and changes hashes
      let c = id + block;
      let h = fract(sin(c.x * 41.3 + c.y * 289.1) * 45758.5453);
      let floor_lit = fract(sin(id.y * 12.9 + (block.x + block.y) * 78.2)
                            * 43758.5453);
      let wall = step(abs(N.y), 0.5);
      // cells near pixel size fade to the facade average
      let tiny = smoothstep(0.35, 0.8, max(w.x, w.y));
      let band = clamp((min(f.y + 0.5 * w.y, 1.0)
                        - max(f.y - 0.5 * w.y, 0.22)) / w.y, 0.0, 1.0);
      col *= mix(1.0, 0.55 + 0.45 * mix(band, 0.78, tiny), wall);
      let cover = clamp((min(f + 0.5 * w, vec2f(0.82, 0.72))
                         - max(f - 0.5 * w, vec2f(0.12, 0.36))) / w,
                        vec2f(0.0), vec2f(1.0));
      let on = step(0.93 - 0.3 * step(0.86, floor_lit), h);
      let glow = mix(vec3f(1.9, 1.05, 0.42), vec3f(0.75, 1.05, 1.6),
                     step(0.985, h)) * (0.35 + 1.2 * fract(h * 17.0));
      // mean colour * brightness * share of lit windows * window area
      let mean = vec3f(1.66, 1.05, 0.67) * 0.95
                 * mix(0.07, 0.37, step(0.86, floor_lit)) * 0.252;
      col += wall * mix(on * cover.x * cover.y * glow, mean, tiny);
    }
    col = apply_fog(col, vPos);
    return vec4f(rtm(col), 1.0);
  }
);

// -------- glass curtain wall with interior mapping
static const char* glass_fs_wgsl = CODE(
  // dot() written out: it lowers differently from GLSL and changes hashes
  fn h2(p : vec2f) -> f32 {
    return fract(sin(p.x * 127.1 + p.y * 311.7) * 43758.5453);
  }
  @fragment fn fs_main(in : VOut) -> @location(0) vec4f {
    if (F.misc.y > 0.5 && in.v_pos.y < -0.02) { discard; }
    let vPos = in.v_pos;
    let vUV = in.v_uv;
    let N = normalize(in.v_nrm);
    let V = normalize(F.cam.xyz - vPos);
    let T = normalize(cross(vec3f(0.0, 1.0, 0.0), N));
    let Bt = cross(N, T);
    let cell = vec2f(1.25, 1.05);
    let g = vUV / cell;
    let id = floor(g);
    let f = fract(g);
    let fw = fwidth(g);
    let mull = max(1.0 - smoothstep(0.02, 0.02 + fw.x * 1.2, min(f.x, 1.0 - f.x)),
                   1.0 - smoothstep(0.025, 0.025 + fw.y * 1.2, min(f.y, 1.0 - f.y)));
    let rnd = h2(id + floor(in.v_tint * 37.0));
    let n = normalize(N + (T * (h2(id + 3.1) - 0.5)
                           + Bt * (h2(id + 7.7) - 0.5)) * 0.035);
    // room behind the pane
    let rd = vec3f(dot(-V, T), dot(-V, Bt), max(dot(V, N), 0.05));
    let rg = vUV / vec2f(3.75, 3.15);
    let rid = floor(rg);
    let ro = vec3f(fract(rg) * vec2f(3.75, 3.15), 0.0);
    var tx = -ro.x / min(rd.x, -1e-4);
    if (rd.x > 0.0) { tx = (3.75 - ro.x) / rd.x; }
    var ty = -ro.y / min(rd.y, -1e-4);
    if (rd.y > 0.0) { ty = (3.15 - ro.y) / rd.y; }
    let tz = 3.0 / rd.z;
    let t = min(min(tx, ty), tz);
    let hit = ro + rd * t;
    let lit = step(0.83, h2(rid + floor(in.v_tint * 91.0)));
    let warm = vec3f(1.0, 0.56, 0.22) * (0.35 + 0.65 * h2(rid + 1.7));
    var room = 0.45;
    if (t == ty) {
      room = 0.16;
      if (rd.y > 0.0) { room = 1.0 - 0.6 * hit.z / 3.0; }
    } else if (t == tx) {
      room = 0.34;
    }
    room *= 0.55 + 0.45 * hit.y / 3.15;
    if (t == tz) { room *= 1.0 - 0.7 * step(hit.y, 1.0) * step(abs(hit.x - 1.9), 0.9); }
    var lamp = 0.0;
    if (t == ty && rd.y > 0.0) {
      lamp = (1.0 - smoothstep(0.0, 0.35, abs(hit.x - 1.87)))
             * step(abs(hit.z - 1.5), 0.9);
    }
    var inside = lit * warm * (room * 0.55 + lamp * 2.2) + vec3f(0.006, 0.01, 0.014);
    let blinds = step(0.62, rnd) * step(0.45, f.y)
                 * (0.5 + 0.5 * step(0.5, fract(vUV.y * 14.0)));
    inside = mix(inside, inside * 0.3 + lit * warm * 0.12, blinds);
    let R = reflect(-V, n);
    var env : vec3f;
    if (R.y > 0.0) {
      env = sky_tex(R, 0.6);
    } else {
      env = sky_tex(vec3f(R.x, 0.04, R.z), 6.0) * 0.22;
    }
    let Fr = 0.09 + 0.91 * pow(max(1.0 - max(dot(n, V), 0.0), 0.0), 5.0);
    let glass = inside * (1.0 - Fr) + env * Fr * 1.25
                + lamp_specular(vPos, n, V, 0.12, vec3f(0.08));
    let sh = sun_shadow(vPos, N);
    let frame = vec3f(0.035, 0.042, 0.05)
                * (sky_irr(N) * 2.0
                   + F.sun_col.rgb * sh * max(dot(N, F.sun_dir.xyz), 0.0)
                   + textureSample(t_lightmap, s_linear, in.v_lm).rgb);
    var col = mix(glass, frame, mull);
    col = apply_fog(col, vPos);
    return vec4f(rtm(col), 1.0);
  }
);

// -------- painted decals (numbers, signs)
static const char* decal_fs_wgsl = CODE(
  @group(1) @binding(1) var t_decal : texture_2d<f32>;
  @group(1) @binding(2) var s_decal : sampler;
  @fragment fn fs_main(in : VOut) -> @location(0) vec4f {
    if (F.misc.y > 0.5 && in.v_pos.y < -0.02) { discard; }
    let vPos = in.v_pos;
    let m = textureSample(t_decal, s_decal, in.v_uv).r;
    let wear = smoothstep(0.2, 0.55,
      textureSample(t_ripple, s_repeat, vPos.xz * 0.31 + vPos.y * 0.47).b);
    let a = m * (0.4 + 0.6 * wear);
    if (a < 0.02) { discard; }
    let N = normalize(in.v_nrm);
    let lm = textureSample(t_lightmap, s_linear, in.v_lm);
    let glow = in.v_mat == 8u;
    let alb = select(vec3f(0.42, 0.44, 0.45), vec3f(0.75), glow);
    var col = alb * (sky_irr(N) * lm.a + lm.rgb
                     + F.sun_col.rgb * max(dot(N, F.sun_dir.xyz), 0.0)
                       * sun_shadow(vPos, N));
    if (glow) { col += alb * 0.9; }
    col = apply_fog(col, vPos);
    return vec4f(rtm(col), a);
  }
);

// -------- leaves (static canopies, fallen leaves and simulated falling leaves)
static const char* leaf_vs_wgsl = CODE(
  struct LOut {
    @builtin(position) pos : vec4f,
    @location(0) v_pos : vec3f,
    @location(1) v_nrm : vec3f,
    @location(2) v_uv : vec2f,
    @location(3) v_light : vec4f,
    @location(4) @interpolate(flat) v_seed : f32,
    @location(5) @interpolate(flat) v_fallen : f32,
  }
  fn qrot(q : vec4f, v : vec3f) -> vec3f {
    return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
  }
  fn leaf_vertex(corner : vec2f, base : vec3f, q : vec4f, size : f32,
                 seed : f32, light : vec4f, fallen : f32) -> LOut {
    var wp = base + qrot(q, vec3f(corner.x, 0.0, corner.y) * size);
    // curl about the midrib and towards the tip, so leaves are not flat cards
    let curl = (fract(seed * 23.7) - 0.3) * 0.9;
    wp += qrot(q, vec3f(0.0, 1.0, 0.0)) * size * curl
          * (corner.x * corner.x * 0.6 + corner.y * corner.y * 0.25 - 0.3);
    let bent = vec3f(-corner.x * curl * 1.2, 1.0, -corner.y * curl * 0.5);
    var o : LOut;
    o.v_pos = wp;
    o.v_nrm = qrot(q, normalize(bent));
    o.v_uv = corner * 0.5 + 0.5;
    o.v_light = light;
    o.v_seed = seed;
    o.v_fallen = fallen;
    o.pos = F.view_proj * vec4f(wp, 1.0);
    return o;
  }
  @vertex fn vs_static(@location(0) corner : vec2f, @location(1) pos_size : vec4f,
                       @location(2) rot : vec4f, @location(3) data : vec4f)
    -> LOut {
    let t = F.cam.w;
    let light = textureSampleLevel(t_lightmap, s_linear, data.xy, 0.0);
    var base = pos_size.xyz;
    let sway = data.w;
    let seed = data.z;
    base += sway * vec3f(sin(t * 1.25 + base.x * 0.7 + base.z * 0.45),
                         0.4 * sin(t * 2.3 + base.y * 1.7 + base.x),
                         cos(t * 1.05 + base.z * 0.63)) * 0.035;
    base += sway * vec3f(sin(t * 5.3 + seed * 60.0), cos(t * 4.1 + seed * 35.0),
                         0.0) * 0.006;
    var fallen = 0.0;
    if (sway == 0.0) { fallen = 1.0; }
    else if (sway > 0.35 && sway < 0.45) { fallen = 0.5; }
    return leaf_vertex(corner, base, rot, pos_size.w, seed, light, fallen);
  }
  // particle layout: position + life, velocity + seed
  @vertex fn vs_falling(@location(0) corner : vec2f, @location(1) pos_life : vec4f,
                        @location(2) vel_seed : vec4f) -> LOut {
    let t = F.cam.w;
    let seed = vel_seed.w;
    var size = 0.058 + 0.032 * fract(seed * 7.3);
    size *= clamp(pos_life.w * 2.0, 0.0, 1.0);
    let moving = clamp(length(vel_seed.xyz) * 3.0, 0.0, 1.0);
    let a = seed * 40.0 + t * (1.5 + 2.0 * fract(seed * 3.7)) * moving;
    let b = seed * 17.0 + (1.2 + 0.9 * sin(t * 1.7 + seed * 9.0)) * moving;
    let ax = normalize(vec3f(cos(seed * 31.0), 0.15, sin(seed * 31.0)));
    let qy = vec4f(0.0, sin(a * 0.5), 0.0, cos(a * 0.5));
    let h = sin(b) * 0.6 * moving;
    let qt = vec4f(ax * sin(h), cos(h));
    let q = vec4f(qt.w * qy.xyz + qy.w * qt.xyz + cross(qt.xyz, qy.xyz),
                  qt.w * qy.w - dot(qt.xyz, qy.xyz));
    return leaf_vertex(corner, pos_life.xyz, q, size, seed,
                       vec4f(0.0, 0.0, 0.0, 0.75), 0.0);
  }
);

static const char* leaf_fs_wgsl = CODE(
  @group(1) @binding(0) var t_leaf : texture_2d<f32>;
  @group(1) @binding(1) var s_leaf : sampler;
  @fragment fn fs_main(in : LOut) -> @location(0) vec4f {
    if (F.misc.y > 0.5 && in.v_pos.y < -0.02) { discard; }
    let vSeed = in.v_seed;
    let vFallen = in.v_fallen;
    // two silhouettes side by side in the atlas
    let uv = vec2f(in.v_uv.x * 0.5 + step(0.72, fract(vSeed * 7.91)) * 0.5,
                   in.v_uv.y);
    let tx = textureSample(t_leaf, s_leaf, uv);
    let ts = in.v_uv * 256.0;
    let dx = dpdx(ts);
    let dy = dpdy(ts);
    let mip = max(0.0, 0.5 * log2(max(dot(dx, dx), dot(dy, dy))));
    var a = tx.a * (1.0 + mip * 0.22); // keep coverage in the distance
    if (F.toggle.z > 0.5 && F.misc.y < 0.5) {
      a = clamp((a - 0.5) / max(fwidth(a), 1e-4) + 0.5, 0.0, 1.0);
      if (a < 0.02) { discard; }
    } else {
      if (a < 0.5) { discard; }
      a = 1.0;
    }
    let s = fract(vSeed * 13.17);
    var alb = vec3f(0.25, 0.21, 0.02);
    if (s < 0.34) { alb = vec3f(0.66, 0.34, 0.01); }
    else if (s < 0.6) { alb = vec3f(0.8, 0.47, 0.016); }
    else if (s < 0.78) { alb = vec3f(0.5, 0.17, 0.006); }
    else if (s < 0.9) { alb = vec3f(0.23, 0.095, 0.012); }
    let evergreen = step(1.0, vSeed);
    alb = mix(alb, vec3f(0.012, 0.03, 0.018), evergreen);
    alb *= tx.rgb * (0.55 + 0.7 * fract(vSeed * 5.3));
    if (vFallen > 0.75) {
      alb = mix(alb, alb.ggb * 0.7, 0.25) * 0.7; // wet, browning on the ground
    } else if (vFallen > 0.25) {
      alb = alb * vec3f(0.42, 0.45, 0.4); // dry shrubs are duller than maples
    }
    let V = normalize(F.cam.xyz - in.v_pos);
    var n = normalize(in.v_nrm);
    if (dot(n, V) < 0.0) { n = -n; }
    var ao = clamp(pow(in.v_light.a, 1.15) * 1.15, 0.16, 1.0);
    if (vFallen > 0.75) { ao = in.v_light.a; }
    let sh = sun_shadow(in.v_pos, vec3f(0.0, 1.0, 0.0));
    let nl = dot(n, F.sun_dir.xyz);
    let irr = sky_irr(n) * ao * 1.1 + sky_irr(-n) * ao * 0.3 + in.v_light.rgb * 1.3
              + F.sun_col.rgb * (max(nl, 0.0) + max(-nl, 0.0) * 0.6) * sh
                * (0.35 + 0.65 * ao)
              + vec3f(0.014, 0.016, 0.019);
    var col = alb * irr * vec3f(1.62, 1.38, 1.02);
    // light coming through the blade when seen from below
    col += alb * sky_irr(vec3f(0.0, 1.0, 0.0)) * vec3f(1.1, 0.8, 0.35) * ao
           * max(-V.y, 0.0) * 0.9;
    col = apply_fog(col, in.v_pos);
    return vec4f(rtm(col), a);
  }
);

// -------- wires (screen space widened ribbons, coverage via alpha-to-coverage)
static const char* wire_wgsl = CODE(
  struct WOut {
    @builtin(position) pos : vec4f,
    @location(0) v_pos : vec3f,
    @location(1) v_cover : f32,
  }
  @vertex fn vs_main(@location(0) a_pos : vec3f, @location(1) a_tan : vec3f,
                     @location(2) a_side : vec2f) -> WOut {
    let V = F.cam.xyz - a_pos;
    let px = length(V) * F.viewport.w * 1.3;
    let r = max(a_side.y, px * 0.6);
    var o : WOut;
    o.v_cover = clamp(a_side.y / r, 0.25, 1.0);
    let wp = a_pos + normalize(cross(a_tan, V)) * a_side.x * r;
    o.v_pos = wp;
    o.pos = F.view_proj * vec4f(wp, 1.0);
    return o;
  }
  @fragment fn fs_main(in : WOut) -> @location(0) vec4f {
    if (F.misc.y > 0.5 && in.v_pos.y < -0.02) { discard; }
    let col = apply_fog(vec3f(0.006, 0.007, 0.009), in.v_pos);
    return vec4f(rtm(col), in.v_cover);
  }
);

// -------- full-screen helpers (uv origin at the top left)
static const char* fullscreen_wgsl = CODE(
  struct FsOut {
    @builtin(position) pos : vec4f,
    @location(0) uv : vec2f,
  }
  @vertex fn vs_fullscreen(@builtin(vertex_index) i : u32) -> FsOut {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    var o : FsOut;
    o.pos = vec4f(p * 2.0 - 1.0, 0.0, 1.0);
    o.uv = vec2f(p.x, 1.0 - p.y);
    return o;
  }
  fn ndc_from_uv(uv : vec2f) -> vec2f {
    return vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  }
);

static const char* skydome_wgsl = CODE(
  struct SOut {
    @builtin(position) pos : vec4f,
    @location(0) ndc : vec2f,
  }
  @vertex fn vs_main(@builtin(vertex_index) i : u32) -> SOut {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
    var o : SOut;
    o.pos = vec4f(p, 1.0, 1.0); // on the far plane
    o.ndc = p;
    return o;
  }
  @fragment fn fs_main(in : SOut) -> @location(0) vec4f {
    let p = F.inv_view_proj * vec4f(in.ndc, 1.0, 1.0);
    var d = normalize(p.xyz / p.w - F.cam.xyz);
    if (F.misc.y > 0.5) { d.y = abs(d.y); }
    var col = sky_tex(d, 0.0);
    if (d.y < 0.01) {
      col = mix(col, fog_color(d), clamp((0.01 - d.y) * 60.0, 0.0, 1.0));
    }
    return vec4f(rtm(col), 1.0);
  }
);

// -------- water
static const char* water_wgsl = CODE(
  @group(1) @binding(0) var t_refl : texture_2d<f32>;
  @group(1) @binding(1) var s_refl : sampler;
  struct WOut {
    @builtin(position) pos : vec4f,
    @location(0) v_pos : vec3f,
  }
  @vertex fn vs_main(@location(0) xz : vec2f) -> WOut {
    var o : WOut;
    o.v_pos = vec3f(xz.x, 0.0, xz.y);
    o.pos = F.view_proj * vec4f(o.v_pos, 1.0);
    return o;
  }
  fn wave(uv : vec2f) -> vec2f {
    return textureSample(t_ripple, s_repeat, uv).rg - 0.5;
  }
  // surface slope at p (metres)
  fn ripples(p : vec2f, dist : f32) -> vec2f {
    let t = F.cam.w;
    var s = wave(p * 0.075 + t * vec2f(0.009, 0.004)) * 0.062;
    s += wave(p * 0.21 - t * vec2f(0.008, 0.017)) * 0.042;
    s += wave(p * 0.63 + t * vec2f(-0.021, 0.026)) * 0.024;
    // drip rings
    let c = floor(p / 3.4);
    let h = fract(sin(c.x * 91.7 + c.y * 37.3) * 4758.5453);
    let age = fract(t * 0.23 + h * 7.0);
    let q = p - (c + 0.25 + 0.5 * vec2f(fract(h * 13.0), fract(h * 29.0))) * 3.4;
    let r = length(q);
    let ring = (r - age * 1.3) * 14.0;
    s += q / max(r, 1e-3) * sin(ring) * exp(-ring * ring * 0.12) * (1.0 - age)
         * 0.05 * step(0.55, h);
    s *= 1.0 / (1.0 + dist * 0.004);
    // long swell that stays visible far out
    s += wave(p * 0.011 + t * vec2f(0.0016, 0.0009)) * 0.05
         * smoothstep(30.0, 90.0, dist);
    return s;
  }
  // unfogged water colour for one surface slope
  fn water_color(pos : vec3f, V : vec3f, dist : f32, s : vec2f,
                 screen : vec2f) -> vec3f {
    let n = normalize(vec3f(-s.x, 1.0, -s.y));
    let nv = max(dot(n, V), 0.001);
    let Fr = 0.03 + 0.97 * pow(max(1.0 - nv, 0.0), 4.0);
    var R = reflect(-V, n);
    R.y = abs(R.y);
    var refl : vec3f;
    if (F.toggle.x > 0.5) {
      var uv = screen
        + vec2f(s.x * 0.35, abs(s.y) * 0.8 + s.y * 0.25) / (1.0 + dist * 0.02);
      // the ripples scatter neighbouring pixels far apart in the reflection:
      // filtering over that footprint keeps it from sparkling in motion
      let r = textureSampleGrad(t_refl, s_refl,
                                clamp(uv, vec2f(0.001), vec2f(0.999)),
                                dpdx(uv) * 0.5, dpdy(uv) * 0.5);
      refl = r.rgb / max(1.0 - max(r.r, max(r.g, r.b)), 0.02);
    } else {
      refl = sky_tex(R, 1.0);
    }
    let body = vec3f(0.0016, 0.006, 0.012);
    return mix(body, refl * 0.74, clamp(Fr + 0.1, 0.0, 1.0))
           + lamp_specular(pos, n, V, 0.14, vec3f(0.02)) * 1.4;
  }
  @fragment fn fs_main(in : WOut) -> @location(0) vec4f {
    var V = F.cam.xyz - in.v_pos;
    let dist = length(V);
    V /= dist;
    let dpx = dpdx(in.v_pos);
    let dpy = dpdy(in.v_pos);
    let screen = in.pos.xy * F.viewport.zw;
    let fog = fog_color(-V);
    let trans = fog_trans(in.v_pos);
    // Ripples seen at grazing angles are finer than a pixel and MSAA shades
    // once per pixel, so four sub pixel samples are averaged (tonemapped, as
    // the resolve does)
    var offsets = array<vec2f, 4>(vec2f(-0.125, -0.375), vec2f(0.375, -0.125),
                                  vec2f(-0.375, 0.125), vec2f(0.125, 0.375));
    var sum = vec3f(0.0);
    for (var k = 0; k < 4; k++) {
      let o = offsets[k];
      let pos = in.v_pos + dpx * o.x + dpy * o.y;
      var s = vec2f(0.0);
      if (F.toggle.y > 0.5) { s = ripples(pos.xz, dist); }
      let col = water_color(pos, V, dist, s, screen + o * F.viewport.zw);
      sum += rtm(mix(fog, col, trans));
    }
    return vec4f(sum * 0.25, 1.0);
  }
);

// -------- shadow / depth
static const char* depth_wgsl = CODE(
  struct LightVP { m : mat4x4f }
  @group(0) @binding(0) var<uniform> light : LightVP;
  @vertex fn vs_main(@location(0) pos : vec3f) -> @builtin(position) vec4f {
    return light.m * vec4f(pos, 1.0);
  }
);

static const char* depth_leaf_wgsl = CODE(
  struct LightVP { m : mat4x4f }
  @group(0) @binding(0) var<uniform> light : LightVP;
  @group(1) @binding(0) var t_leaf : texture_2d<f32>;
  @group(1) @binding(1) var s_leaf : sampler;
  struct DOut {
    @builtin(position) pos : vec4f,
    @location(0) uv : vec2f,
  }
  fn qrot(q : vec4f, v : vec3f) -> vec3f {
    return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
  }
  @vertex fn vs_main(@location(0) corner : vec2f, @location(1) pos_size : vec4f,
                     @location(2) rot : vec4f) -> DOut {
    var o : DOut;
    o.uv = corner * 0.5 + 0.5;
    let wp = pos_size.xyz + qrot(rot, vec3f(corner.x, 0.0, corner.y) * pos_size.w);
    o.pos = light.m * vec4f(wp, 1.0);
    return o;
  }
  @fragment fn fs_main(in : DOut) {
    if (textureSample(t_leaf, s_leaf, vec2f(in.uv.x * 0.5, in.uv.y)).a < 0.5) {
      discard;
    }
  }
);

// -------- lightmap bake: rasterise positions and normals into texel space
static const char* bake_gbuffer_wgsl = CODE(
  struct GOut {
    @builtin(position) pos : vec4f,
    @location(0) v_pos : vec3f,
    @location(1) v_nrm : vec4f,
  }
  fn texel(lm : vec2f) -> vec4f {
    return vec4f(lm.x * 2.0 - 1.0, 1.0 - lm.y * 2.0, 0.0, 1.0);
  }
  @vertex fn vs_surface(@location(0) a_pos : vec3f, @location(1) a_nrm : vec3f,
                        @location(3) a_lm : vec2f) -> GOut {
    return GOut(texel(a_lm), a_pos, vec4f(a_nrm, 0.0));
  }
  @vertex fn vs_leaf(@location(1) pos_size : vec4f, @location(3) data : vec4f)
    -> GOut {
    return GOut(texel(data.xy), pos_size.xyz, vec4f(0.0, 1.0, 0.0, 1.0));
  }
  struct Targets {
    @location(0) pos : vec4f,
    @location(1) nrm : vec4f,
  }
  @fragment fn fs_main(in : GOut) -> Targets {
    return Targets(vec4f(in.v_pos, 1.0),
                   vec4f(normalize(in.v_nrm.xyz), in.v_nrm.w));
  }
);

// mode 0: sky visibility from one direction, mode 1: a jittered lamp sample
static const char* bake_wgsl = CODE(
  struct Bake {
    light_vp : mat4x4f,
    dir : vec4f,    // sky: direction, weight
    l_pos : vec4f,  // lamp: position, radius
    l_col : vec4f,  // lamp: colour (divided by sample count), cone cosine
    l_axis : vec4f,
    mode : vec4u,
  }
  @group(0) @binding(0) var<uniform> B : Bake;
  @group(0) @binding(1) var t_pos : texture_2d<f32>;
  @group(0) @binding(2) var t_nrm : texture_2d<f32>;
  @group(0) @binding(3) var t_depth : texture_depth_2d;
  @group(0) @binding(4) var s_cmp : sampler_comparison;
  @fragment fn fs_main(in : FsOut) -> @location(0) vec4f {
    let c = vec2i(in.pos.xy);
    let P = textureLoad(t_pos, c, 0);
    if (P.w == 0.0) { discard; }
    let N = textureLoad(t_nrm, c, 0);
    let p = P.xyz + N.xyz * 0.035;
    let sp = B.light_vp * vec4f(p, 1.0);
    let s = sp.xyz / sp.w;
    let uv = vec2f(s.x * 0.5 + 0.5, 0.5 - s.y * 0.5);
    let inside = sp.w > 0.0 && uv.x > 0.0 && uv.x < 1.0 && uv.y > 0.0
                 && uv.y < 1.0 && s.z < 1.0;
    if (B.mode.x == 0u) {
      var nd = max(dot(N.xyz, B.dir.xyz), 0.0);
      if (N.w > 0.5) { nd = 0.3 + 0.4 * B.dir.y; }
      var vis = 1.0;
      if (inside && nd > 0.0) {
        vis = textureSampleCompareLevel(t_depth, s_cmp, uv, s.z - 0.0012);
      }
      return vec4f(0.0, 0.0, 0.0, nd * vis * B.dir.w);
    }
    var L = B.l_pos.xyz - p;
    let d2 = dot(L, L);
    let R = B.l_pos.w;
    if (d2 > R * R) { discard; }
    L *= inverseSqrt(d2);
    var nd = max(dot(N.xyz, L), 0.0);
    if (N.w > 0.5) { nd = 0.6; }
    let cone = smoothstep(B.l_col.w, B.l_col.w + 0.25, dot(-L, B.l_axis.xyz));
    let w = clamp(1.0 - d2 * d2 / (R * R * R * R), 0.0, 1.0);
    var vis = 1.0;
    if (inside) {
      vis = textureSampleCompareLevel(t_depth, s_cmp, uv,
                                      s.z - 0.0015 * (1.0 - s.z) - 0.0002);
    }
    return vec4f(B.l_col.rgb * nd * cone * w * w * vis / (1.0 + d2), 0.0);
  }
);

// fill uncovered texels from neighbours so filtering never pulls in black
static const char* dilate_wgsl = CODE(
  @group(0) @binding(0) var t_src : texture_2d<f32>;
  @group(0) @binding(1) var t_pos : texture_2d<f32>;
  @fragment fn fs_main(in : FsOut) -> @location(0) vec4f {
    let c = vec2i(in.pos.xy);
    if (textureLoad(t_pos, c, 0).w > 0.0) { return textureLoad(t_src, c, 0); }
    var s = vec4f(0.0);
    var w = 0.0;
    let size = vec2i(textureDimensions(t_src));
    for (var y = -2; y <= 2; y++) {
      for (var x = -2; x <= 2; x++) {
        let q = c + vec2i(x, y);
        if (q.x < 0 || q.y < 0 || q.x >= size.x || q.y >= size.y) { continue; }
        if (textureLoad(t_pos, q, 0).w > 0.0) {
          let k = 1.0 / f32(x * x + y * y);
          s += textureLoad(t_src, q, 0) * k;
          w += k;
        }
      }
    }
    if (w > 0.0) { return s / w; }
    return vec4f(0.0, 0.0, 0.0, 1.0);
  }
);

// -------- falling leaves
static const char* sim_wgsl = CODE(
  struct Particle { pos_life : vec4f, vel_seed : vec4f }
  struct Sim {
    dt : f32,
    time : f32,
    count : u32,
    emit_count : u32,
    ground_rect : vec4f,     // min x, min z, 1/width, 1/depth
    emit : array<vec4f, 8>,  // canopy centre, radius
  }
  @group(0) @binding(0) var<uniform> sim : Sim;
  @group(0) @binding(1) var<storage, read> src : array<Particle>;
  @group(0) @binding(2) var<storage, read_write> dst : array<Particle>;
  @group(0) @binding(3) var t_ground : texture_2d<f32>;
  @group(0) @binding(4) var s_ground : sampler;
  fn h(n : f32) -> f32 { return fract(sin(n) * 43758.5453); }
  @compute @workgroup_size(64)
  fn cs_main(@builtin(global_invocation_id) id : vec3u) {
    let i = id.x;
    if (i >= sim.count) { return; }
    var p = src[i].pos_life.xyz;
    var v = src[i].vel_seed.xyz;
    var life = src[i].pos_life.w - sim.dt;
    let seed = src[i].vel_seed.w;
    if (life <= 0.0) {
      let k = seed * 91.7 + sim.time - 997.0 * floor(sim.time / 997.0);
      let e = sim.emit[u32(h(k) * f32(sim.emit_count)) % sim.emit_count];
      let r = vec3f(h(k + 1.3), h(k + 2.9), h(k + 4.1)) * 2.0 - 1.0;
      p = e.xyz + r * vec3f(e.w, e.w * 0.5, e.w);
      v = vec3f(0.1, -0.3, 0.0);
      life = 14.0 + 16.0 * h(k + 6.6);
    } else {
      let g = textureSampleLevel(t_ground, s_ground,
        (p.xz - sim.ground_rect.xy) * sim.ground_rect.zw, 0.0).r;
      let water = g < 0.01;
      var floor_y = g + 0.012 + 0.02 * fract(seed * 11.0);
      if (water) { floor_y = 0.006; }
      if (p.y > floor_y + 0.002) {
        let gust = 0.55 + 0.45 * sin(sim.time * 0.37 + p.x * 0.11);
        let wind = vec3f(
          0.45 * gust + 0.3 * sin(sim.time * 1.7 + seed * 50.0 + p.y * 1.9),
          -0.55 - 0.25 * fract(seed * 5.0) + 0.35 * sin(sim.time * 2.6 + seed * 80.0),
          0.12 * gust + 0.3 * cos(sim.time * 1.3 + seed * 70.0 + p.y * 1.4));
        v = mix(v, wind, clamp(sim.dt * 1.8, 0.0, 1.0));
        p += v * sim.dt;
        if (p.y < floor_y) {
          p.y = floor_y;
          v = vec3f(0.0);
          var rest = 5.0 + 6.0 * h(seed);
          if (water) { rest = 9.0; }
          life = min(life, rest);
        }
      } else {
        v = vec3f(0.0);
        if (water) { v = vec3f(0.035, 0.0, 0.012); }
        p += v * sim.dt;
        p.y = floor_y;
      }
    }
    dst[i] = Particle(vec4f(p, life), vec4f(v, seed));
  }
);

// -------- soft fog billboards
static const char* fog_wgsl = CODE(
  @group(1) @binding(0) var t_depth : texture_2d<f32>;
  struct GOut {
    @builtin(position) pos : vec4f,
    @location(0) v_pos : vec3f,
    @location(1) v_uv : vec2f,
    @location(2) @interpolate(flat) v_data : vec4f, // opacity seed ratio warm
  }
  @vertex fn vs_main(@location(0) corner : vec2f, @location(1) pos_size : vec4f,
                     @location(2) data : vec4f) -> GOut {
    let c = pos_size.xyz + vec3f(sin(F.cam.w * 0.031 + data.y * 9.0) * 2.5, 0.0,
                                 cos(F.cam.w * 0.023 + data.y * 5.0) * 1.8);
    let to_cam = normalize(F.cam.xyz - c);
    let r = normalize(cross(vec3f(0.0, 1.0, 0.0), to_cam));
    let u = cross(to_cam, r);
    let wp = c + (r * corner.x + u * corner.y * data.z) * pos_size.w;
    return GOut(F.view_proj * vec4f(wp, 1.0), wp, corner, data);
  }
  @fragment fn fs_main(in : GOut) -> @location(0) vec4f {
    let r = dot(in.v_uv, in.v_uv);
    if (r > 1.0) { discard; }
    let n = textureSample(t_ripple, s_repeat,
      in.v_uv * 0.23 + in.v_data.y * 3.0 + F.cam.w * vec2f(0.006, 0.002)).b;
    let n2 = textureSample(t_ripple, s_repeat,
      in.v_uv * 0.61 - in.v_data.y - F.cam.w * vec2f(0.009, 0.004)).b;
    var a = (1.0 - r) * (1.0 - r) * smoothstep(0.25, 0.75, n * 0.65 + n2 * 0.35)
            * in.v_data.x;
    let z = textureLoad(t_depth, vec2i(in.pos.xy), 0).r;
    let uv = in.pos.xy * F.viewport.zw;
    let q = F.inv_view_proj
            * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, z, 1.0);
    let scene = length(q.xyz / q.w - F.cam.xyz);
    let d = length(in.v_pos - F.cam.xyz);
    a *= clamp((scene - d) / 2.5, 0.0, 1.0) * clamp((d - 1.0) / 7.0, 0.0, 1.0);
    let col = fog_color(normalize(in.v_pos - F.cam.xyz)) * 1.25
              + vec3f(0.015, 0.022, 0.03) + vec3f(0.25, 0.13, 0.05) * in.v_data.w;
    return vec4f(col * a, a);
  }
);

// -------- lighthouse beams (two instances of a unit cone along +x)
static const char* beam_wgsl = CODE(
  @group(1) @binding(0) var t_depth : texture_2d<f32>;
  struct BOut {
    @builtin(position) pos : vec4f,
    @location(0) v_pos : vec3f,
    @location(1) v_nrm : vec3f,
    @location(2) v_t : f32,
  }
  @vertex fn vs_main(@location(0) a_pos : vec3f, @location(1) a_nrm : vec3f,
                     @builtin(instance_index) i : u32) -> BOut {
    let angle = F.cam.w * 0.28 + f32(i) * 3.14159265 + 0.5;
    let c = cos(angle);
    let s = sin(angle);
    let p = a_pos * vec3f(150.0, 9.0, 9.0);
    let wp = vec3f(-235.0, 33.6, -38.0)
             + vec3f(c * p.x - s * p.z, p.y - p.x * 0.01, s * p.x + c * p.z);
    let n = vec3f(c * a_nrm.x - s * a_nrm.z, a_nrm.y, s * a_nrm.x + c * a_nrm.z);
    return BOut(F.view_proj * vec4f(wp, 1.0), wp, n, a_pos.x);
  }
  @fragment fn fs_main(in : BOut) -> @location(0) vec4f {
    let V = normalize(F.cam.xyz - in.v_pos);
    var a = pow(abs(dot(normalize(in.v_nrm), V)), 6.0)
            * pow(max(1.0 - in.v_t, 0.0), 3.0) * smoothstep(0.0, 0.015, in.v_t);
    let z = textureLoad(t_depth, vec2i(in.pos.xy), 0).r;
    let uv = in.pos.xy * F.viewport.zw;
    let q = F.inv_view_proj
            * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, z, 1.0);
    a *= clamp((length(q.xyz / q.w - F.cam.xyz) - length(in.v_pos - F.cam.xyz))
               / 4.0, 0.0, 1.0);
    return vec4f(vec3f(0.42, 0.39, 0.32) * a * F.misc.w, 0.0);
  }
);

// half resolution in-scattering around lamps (equiangular sampling inside each
// light's sphere and cone)
static const char* volume_wgsl = CODE(
  @group(1) @binding(0) var t_depth : texture_2d<f32>;
  @fragment fn fs_main(in : FsOut) -> @location(0) vec4f {
    let size = vec2f(textureDimensions(t_depth));
    let z = textureLoad(t_depth, vec2i(in.uv * size), 0).r;
    let q = F.inv_view_proj * vec4f(ndc_from_uv(in.uv), z, 1.0);
    let ro = F.cam.xyz;
    var rd = q.xyz / q.w - ro;
    let max_t = length(rd);
    rd /= max_t;
    let jit = fract(52.9829189 * fract(dot(in.pos.xy, vec2f(0.06711056, 0.00583715))));
    var sum = vec3f(0.0);
    for (var i = 0u; i < 16u; i++) {
      let strength = abs(F.lamp_dir[i].w);
      if (strength == 0.0) { continue; }
      let L = F.lamp_pos[i].xyz - ro;
      let R = min(F.lamp_pos[i].w * 0.62, 9.0);
      let t0 = dot(L, rd);
      let h2 = dot(L, L) - t0 * t0;
      if (h2 > R * R) { continue; }
      let half_w = sqrt(R * R - h2);
      let a = max(t0 - half_w, 0.0);
      // the booth lamp (negative strength) sits behind thin bars, which would
      // cut its glow into flickering half resolution blocks
      let hit = ro + rd * max_t - F.lamp_pos[i].xyz;
      let side = abs(hit.xz);
      let bars = F.lamp_dir[i].w < 0.0 && max(side.x, side.y) < 0.65
                 && min(side.x, side.y) < 0.41 && hit.y > -1.3 && hit.y < 0.12;
      let b = min(t0 + half_w, select(max_t, t0 + half_w, bars));
      if (b <= a) { continue; }
      let h = max(sqrt(max(h2, 0.0)), 0.08);
      let ta = atan((a - t0) / h);
      let tb = atan((b - t0) / h);
      let col = F.lamp_col[i];
      var acc = 0.0;
      for (var k = 0; k < 10; k++) {
        let t = t0 + h * tan(mix(ta, tb, (f32(k) + jit) / 10.0));
        let x = ro + rd * t - F.lamp_pos[i].xyz;
        let d = length(x);
        let cone = smoothstep(col.w, min(col.w + 0.3, 1.0),
                              dot(x / d, F.lamp_dir[i].xyz));
        let w = max(1.0 - d * d / (R * R), 0.0);
        acc += cone * w * w;
      }
      sum += col.rgb * (acc * (tb - ta) / (10.0 * h)) * strength;
    }
    return vec4f(sum * 0.012 * select(0.0, 1.0, F.fog.z > 0.5), 1.0);
  }
);

// -------- resolve: undo the reversible tonemap, copy the depth
static const char* decode_depth_wgsl = CODE(
  @group(0) @binding(1) var t_depth : texture_depth_2d;
);
static const char* decode_depth_ms_wgsl = CODE(
  @group(0) @binding(1) var t_depth : texture_depth_multisampled_2d;
);
static const char* decode_wgsl = CODE(
  @group(0) @binding(0) var t_src : texture_2d<f32>;
  struct Targets {
    @location(0) color : vec4f,
    @location(1) depth : vec4f,
  }
  @fragment fn fs_main(in : FsOut) -> Targets {
    let c = vec2i(in.pos.xy);
    let s = textureLoad(t_src, c, 0).rgb;
    let color = s / max(1.0 - max(s.r, max(s.g, s.b)), 0.004);
    return Targets(vec4f(color, 1.0), vec4f(textureLoad(t_depth, c, 0)));
  }
);

// -------- bloom and composite
static const char* down_wgsl = CODE(
  struct Params { texel : vec2f, threshold : f32 }
  @group(0) @binding(0) var t_src : texture_2d<f32>;
  @group(0) @binding(1) var s_src : sampler;
  @group(0) @binding(2) var<uniform> params : Params;
  fn tap(uv : vec2f) -> vec3f {
    return textureSampleLevel(t_src, s_src, uv, 0.0).rgb;
  }
  @fragment fn fs_main(in : FsOut) -> @location(0) vec4f {
    let t = params.texel;
    var c = tap(in.uv) * 4.0 + tap(in.uv + vec2f(-t.x, -t.y))
            + tap(in.uv + vec2f(t.x, -t.y)) + tap(in.uv + vec2f(-t.x, t.y))
            + tap(in.uv + vec2f(t.x, t.y));
    c /= 8.0;
    if (params.threshold > 0.0) {
      let m = max(c.r, max(c.g, c.b));
      c *= max(m - params.threshold, 0.0) / max(m, 1e-4);
      c = min(c, vec3f(12.0));
    }
    return vec4f(c, 1.0);
  }
);

static const char* up_wgsl = CODE(
  struct Params { texel : vec2f }
  @group(0) @binding(0) var t_src : texture_2d<f32>;
  @group(0) @binding(1) var s_src : sampler;
  @group(0) @binding(2) var<uniform> params : Params;
  @fragment fn fs_main(in : FsOut) -> @location(0) vec4f {
    var c = vec3f(0.0);
    for (var y = -1; y <= 1; y++) {
      for (var x = -1; x <= 1; x++) {
        c += textureSampleLevel(t_src, s_src,
                                in.uv + vec2f(f32(x), f32(y)) * params.texel, 0.0).rgb
             * f32((2 - abs(x)) * (2 - abs(y)));
      }
    }
    return vec4f(c / 16.0 * 0.85, 1.0);
  }
);

static const char* composite_wgsl = CODE(
  @group(0) @binding(1) var t_scene : texture_2d<f32>;
  @group(0) @binding(2) var t_bloom : texture_2d<f32>;
  @group(0) @binding(3) var t_volume : texture_2d<f32>;
  @group(0) @binding(4) var s_src : sampler;
  @fragment fn fs_main(in : FsOut) -> @location(0) vec4f {
    var c = textureSampleLevel(t_scene, s_src, in.uv, 0.0).rgb
            + textureSampleLevel(t_volume, s_src, in.uv, 0.0).rgb;
    c += textureSampleLevel(t_bloom, s_src, in.uv, 0.0).rgb * 0.22;
    c *= F.fog.w * F.misc.z;
    // filmic (ACES fit)
    c = clamp((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14),
              vec3f(0.0), vec3f(1.0));
    let l = dot(c, vec3f(0.2126, 0.7152, 0.0722));
    c = mix(vec3f(l), c, 1.04);
    c *= mix(vec3f(0.94, 0.99, 1.06), vec3f(1.04, 1.0, 0.95),
             smoothstep(0.05, 0.6, l));
    let q = in.uv - 0.5;
    c *= 1.0 - 0.38 * dot(q, q);
    c = max(c, vec3f(0.0));
    c = mix(c * 12.92, 1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055,
            step(vec3f(0.0031308), c));
    let n = fract(52.9829189 * fract(dot(in.pos.xy, vec2f(0.06711056, 0.00583715))));
    return vec4f(c + (n - 0.5) / 255.0, 1.0);
  }
);

static const char* mip_wgsl = CODE(
  @group(0) @binding(0) var t_src : texture_2d<f32>;
  @group(0) @binding(1) var s_src : sampler;
  @fragment fn fs_main(in : FsOut) -> @location(0) vec4f {
    return textureSampleLevel(t_src, s_src, in.uv, 0.0);
  }
);

// -------- cloud noise volume (one slice per draw)
static const char* noise3d_wgsl = CODE(
  @group(0) @binding(0) var<uniform> params : vec4f; // slice
  fn gmod(a : vec3f, b : f32) -> vec3f { return a - b * floor(a / b); }
  fn h33(p : vec3f) -> vec3f {
    let q = vec3u(vec3i(p)) * vec3u(1597334673u, 3812015801u, 2798796415u);
    let n = q.x ^ q.y ^ q.z;
    let r = n * vec3u(1597334673u, 3812015801u, 2798796415u);
    return vec3f(r) / 4294967295.0;
  }
  fn worley(p0 : vec3f, f : f32) -> f32 {
    let p = p0 * f;
    let i = floor(p);
    let x = fract(p);
    var m = 1.0;
    for (var a = -1; a <= 1; a++) {
      for (var b = -1; b <= 1; b++) {
        for (var c = -1; c <= 1; c++) {
          let g = vec3f(f32(a), f32(b), f32(c));
          let d = g + h33(gmod(i + g, f) + 17.0) - x;
          m = min(m, dot(d, d));
        }
      }
    }
    return 1.0 - sqrt(m);
  }
  fn grad(p0 : vec3f, f : f32) -> f32 {
    let p = p0 * f;
    let i = floor(p);
    let x = fract(p);
    let u = x * x * (3.0 - 2.0 * x);
    var v : array<f32, 8>;
    for (var k = 0; k < 8; k++) {
      let c = vec3f(f32(k & 1), f32((k >> 1u) & 1), f32((k >> 2u) & 1));
      v[k] = dot(h33(gmod(i + c, f) + 5.0) * 2.0 - 1.0, x - c);
    }
    return mix(mix(mix(v[0], v[1], u.x), mix(v[2], v[3], u.x), u.y),
               mix(mix(v[4], v[5], u.x), mix(v[6], v[7], u.x), u.y), u.z);
  }
  @fragment fn fs_main(in : FsOut) -> @location(0) vec4f {
    let p = vec3f(in.pos.xy / 128.0, params.x);
    let per = 0.5 + 0.55 * grad(p, 4.0) + 0.28 * grad(p, 8.0)
              + 0.14 * grad(p, 16.0);
    let w1 = worley(p, 4.0);
    let w2 = worley(p, 8.0);
    let w3 = worley(p, 16.0);
    let wf = w1 * 0.625 + w2 * 0.25 + w3 * 0.125;
    let pw = clamp((per - (wf - 1.0)) / (2.0 - wf), 0.0, 1.0);
    return vec4f(pw, w2, w3, clamp(per, 0.0, 1.0));
  }
);

// -------- sky panorama (upper hemisphere), ray-marched clouds
static const char* skygen_wgsl_part1 = CODE(
  struct Sky { time : f32, clouds : f32, steps : u32 }
  @group(0) @binding(0) var<uniform> sky : Sky;
  @group(0) @binding(1) var t_noise : texture_3d<f32>;
  @group(0) @binding(2) var s_noise : sampler;
  fn noise(q : vec3f) -> vec4f {
    return textureSampleLevel(t_noise, s_noise, q, 0.0);
  }
  // Clouds live in view-direction space (mildly flattened), so billows keep
  // their shape down to the horizon
  fn density(p : vec3f, h : f32) -> f32 {
    let q = p * vec3f(0.8, 1.55, 0.8)
            + vec3f(sky.time * 0.0021, 0.0, sky.time * 0.0009);
    let big = noise(q * 0.37 + vec3f(0.37, 0.11, 0.73));
    let cov = smoothstep(0.3, 0.7, big.a);
    var d = noise(q).r - (1.0 - (0.37 + 0.34 * cov));
    d *= smoothstep(0.0, 0.1, h) * (1.0 - smoothstep(0.5, 1.0, h));
    if (d <= -0.12) { return 0.0; }
    let e = noise(q * 3.7);
    d -= (1.0 - (e.g * 0.65 + e.b * 0.35)) * 0.16;
    d += (noise(q * 9.3).g - 0.6) * 0.05;
    return clamp(d * 4.6, 0.0, 1.0);
  }
);

static const char* skygen_wgsl_part2 = CODE(
  @fragment fn fs_main(in : FsOut) -> @location(0) vec4f {
    // uv.y = 0 is the horizon (row 0)
    let az = (in.uv.x - 0.5) * 6.2831853;
    let el = in.uv.y * in.uv.y * 1.5707963;
    let d = vec3f(cos(el) * cos(az), sin(el), cos(el) * sin(az));
    let sun = normalize(vec3f(-0.93, 0.2, -0.3));
    let y = max(d.y, 0.0);
    var col = mix(vec3f(0.085, 0.158, 0.272), vec3f(0.058, 0.138, 0.3),
                  smoothstep(0.0, 0.24, y));
    col = mix(col, vec3f(0.03, 0.082, 0.21), smoothstep(0.2, 0.85, y));
    let west = max(dot(normalize(d.xz), normalize(sun.xz)), 0.0);
    let bx = (y - 0.045) / 0.028;
    let band = exp(-bx * bx);
    col += vec3f(0.27, 0.25, 0.21) * band * pow(west, 3.0)
           + vec3f(0.025, 0.04, 0.055) * band * 0.5;
    col += vec3f(0.05, 0.06, 0.07) * pow(max(dot(d, sun), 0.0), 6.0);
    if (sky.clouds > 0.5) {
      let steps = sky.steps;
      let jit = fract(sin(in.pos.x * 12.9898 + in.pos.y * 78.233) * 43758.5453);
      var T = 1.0;
      var acc = vec3f(0.0);
      for (var i = 0u; i < steps; i++) {
        let h = (f32(i) + 0.3 + 0.4 * jit) / f32(steps);
        let p = d * (1.0 + 0.55 * h);
        let den = density(p, h);
        if (den > 0.01) {
          // less cloud above or towards the light: lit tops, dark bellies
          let up = density(p + vec3f(0.0, 0.07, 0.0), clamp(h + 0.1, 0.0, 1.0));
          let to = density(p + sun * 0.11, clamp(h + 0.2, 0.0, 1.0));
          let lit = exp(-(up * 1.9 + to * 1.1));
          var c = mix(vec3f(0.028, 0.052, 0.096), vec3f(0.19, 0.28, 0.42), lit);
          c += vec3f(0.3, 0.29, 0.25) * pow(max(dot(d, sun), 0.0), 5.0) * lit;
          let a = 1.0 - exp(-den * 13.0 / f32(steps));
          acc += T * a * c;
          T *= 1.0 - a;
          if (T < 0.02) { break; }
        }
      }
      let fade = smoothstep(0.004, 0.09, d.y);
      col = mix(col, col * T + acc, fade);
    }
    return vec4f(col, 1.0);
  }
);

// -------- procedural texture generation
static const char* texgen_lib_wgsl = CODE(
  fn gmod(a : vec2f, b : vec2f) -> vec2f { return a - b * floor(a / b); }
  fn h21(p : vec2f) -> f32 {
    let q = vec2u(vec2i(p)) * vec2u(1597334673u, 3812015801u);
    let n = (q.x ^ q.y) * 1597334673u;
    return f32(n) * (1.0 / 4294967295.0);
  }
  fn vn(p : vec2f, per : vec2f) -> f32 {
    let i = floor(p);
    var f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(h21(gmod(i, per)), h21(gmod(i + vec2f(1.0, 0.0), per)), f.x),
               mix(h21(gmod(i + vec2f(0.0, 1.0), per)),
                   h21(gmod(i + vec2f(1.0, 1.0), per)), f.x), f.y);
  }
  fn fbm(uv : vec2f, freq : f32, oct : i32) -> f32 {
    var f = freq;
    var a = 0.5;
    var s = 0.0;
    var t = 0.0;
    for (var i = 0; i < oct; i++) {
      s += a * vn(uv * f, vec2f(f));
      t += a;
      f *= 2.0;
      a *= 0.55;
    }
    return s / t;
  }
  fn worley(uv : vec2f, f : f32) -> vec2f {
    let p = uv * f;
    let i = floor(p);
    let x = fract(p);
    var m1 = 8.0;
    var m2 = 8.0;
    for (var a = -1; a <= 1; a++) {
      for (var b = -1; b <= 1; b++) {
        let g = vec2f(f32(a), f32(b));
        let c = gmod(i + g, vec2f(f));
        let d = g + vec2f(h21(c + 11.0), h21(c + 47.0)) - x;
        let l = dot(d, d);
        if (l < m1) { m2 = m1; m1 = l; }
        else if (l < m2) { m2 = l; }
      }
    }
    return vec2f(sqrt(m1), sqrt(m2));
  }
  // smoothstep with reversed edges (e0 > e1)
  fn rstep(e0 : f32, e1 : f32, x : f32) -> f32 {
    let t = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
  }
);

static const char* texgen_wgsl_part1 = CODE(
  @group(0) @binding(0) var<uniform> params : vec4f; // layer
  struct Texel { c : vec3f, h : f32 }
  // cast concrete
  fn concrete(uv : vec2f, grain : f32, mid : f32, big : f32, walls : bool) -> Texel {
    var c = vec3f(0.265, 0.272, 0.272)
            * (0.62 + 0.55 * big + 0.2 * mid + 0.22 * (grain - 0.5));
    let pores = rstep(0.13, 0.08, worley(uv, 90.0).x) * step(0.71, fbm(uv, 11.0, 3));
    c *= 1.0 - 0.2 * pores;
    let run = fbm(vec2f(uv.x * 1.0, uv.y * 0.08), 48.0, 4);
    c *= 0.9 + 0.18 * smoothstep(0.3, 0.65, run);
    c = mix(c, vec3f(0.14, 0.13, 0.105),
            smoothstep(0.55, 0.8, fbm(uv + 0.31, 7.0, 6)) * 0.5);
    var h = 0.5 + 0.12 * (grain - 0.5) + 0.12 * (mid - 0.5) - 0.3 * pores;
    if (walls) {
      let g = fract(uv * 2.0);
      let e = min(g, 1.0 - g);
      let joint = 1.0 - smoothstep(0.002, 0.006, min(e.x, e.y));
      let hg = fract(uv * 4.0) - 0.5;
      let hole = rstep(0.035, 0.022, length(hg));
      c *= (1.0 - 0.45 * joint) * (1.0 - 0.6 * hole);
      c *= 0.9 + 0.2 * h21(floor(uv * 2.0) + 5.0);
      h -= 0.35 * joint + 0.3 * hole;
    } else {
      c *= 0.75;
    }
    return Texel(c, h);
  }
  fn paving(uv : vec2f, grain : f32, mid : f32, big : f32) -> Texel {
    var g = uv * vec2f(3.0, 3.0);
    g.x += step(1.0, g.y - 2.0 * floor(g.y / 2.0)) * 0.5;
    let id = gmod(floor(g), vec2f(3.0));
    let f = fract(g);
    let e = min(f, 1.0 - f);
    let joint = 1.0 - smoothstep(0.006, 0.014, min(e.x, e.y));
    var c = vec3f(0.285, 0.29, 0.29)
            * (0.72 + 0.34 * h21(id + 3.0) + 0.3 * (mid - 0.5)
               + 0.35 * (grain - 0.5) + 0.22 * (big - 0.5));
    let w = worley(uv + 0.06 * vec2f(fbm(uv, 12.0, 4), fbm(uv + 0.5, 12.0, 4)), 4.0);
    let crack = (1.0 - smoothstep(0.004, 0.018, w.y - w.x))
                * smoothstep(0.52, 0.66, fbm(uv + 0.7, 4.0, 3));
    let spots = rstep(0.28, 0.12, worley(uv, 34.0).x)
                * step(0.62, fbm(uv + 0.2, 9.0, 3));
    c *= (1.0 - 0.7 * joint) * (1.0 - 0.6 * crack) * (1.0 - 0.3 * spots);
    let h = 0.55 + 0.2 * (grain - 0.5) + 0.1 * (mid - 0.5) - 0.5 * joint
            - 0.35 * crack;
    return Texel(c, h);
  }
);

static const char* texgen_wgsl_part2 = CODE(
  fn rock_or_other(layer : i32, uv : vec2f, grain : f32, mid : f32, big : f32)
    -> Texel {
    if (layer == 3) { // rock
      let r = 1.0 - abs(fbm(uv, 6.0, 6) * 2.0 - 1.0);
      let w = worley(uv + 0.08 * vec2f(mid, big), 7.0);
      var c = vec3f(0.14, 0.142, 0.145)
              * (0.45 + 0.9 * big + 0.45 * (grain - 0.5) + 0.3 * mid);
      c = mix(c, vec3f(0.24, 0.25, 0.23),
              smoothstep(0.64, 0.78, fbm(uv + 0.4, 14.0, 4)) * 0.45);
      c = mix(c, vec3f(0.1, 0.1, 0.035),
              smoothstep(0.62, 0.75, fbm(uv + 0.13, 9.0, 4)) * 0.7);
      c *= 0.82 + 0.18 * smoothstep(0.0, 0.12, w.y - w.x);
      return Texel(c, r * 0.55 + 0.25 * mid
                      + 0.2 * smoothstep(0.0, 0.2, w.y - w.x) + 0.1 * grain);
    }
    if (layer == 4) { // worn paint
      let wear = smoothstep(0.56, 0.7, fbm(uv, 14.0, 6) + 0.25 * (grain - 0.5));
      let c = mix(vec3f(0.72, 0.72, 0.7) * (0.85 + 0.3 * grain), vec3f(0.22), wear);
      return Texel(c, 0.6 - 0.25 * wear + 0.08 * (grain - 0.5));
    }
    if (layer == 5) { // brushed, pitted metal
      let br = fbm(vec2f(uv.x, uv.y * 0.06), 180.0, 3);
      var c = vec3f(0.6, 0.6, 0.6) * (0.55 + 0.5 * br + 0.4 * (big - 0.5));
      c = mix(c, vec3f(0.2, 0.12, 0.06),
              smoothstep(0.55, 0.72, fbm(uv + 0.9, 8.0, 5)));
      return Texel(c, 0.5 + 0.1 * (br - 0.5) + 0.1 * (mid - 0.5));
    }
    if (layer == 6) { // bark
      let warp = fbm(uv, 8.0, 4) * 0.14;
      let ridge = 1.0 - abs(fbm(vec2f((uv.x + warp) * 1.0, uv.y * 0.22),
                                26.0, 4) * 2.0 - 1.0);
      let cr = smoothstep(0.5, 0.95, ridge);
      var c = mix(vec3f(0.028, 0.024, 0.02), vec3f(0.13, 0.115, 0.095), cr)
              * (0.6 + 0.8 * mid);
      c = mix(c, vec3f(0.1, 0.11, 0.06), smoothstep(0.6, 0.75, big) * 0.6);
      return Texel(c, cr * 0.8 + 0.2 * grain);
    }
    let w = worley(uv, 48.0); // soil and leaf litter
    var c = vec3f(0.06, 0.045, 0.028) * (0.5 + w.x + 0.6 * (big - 0.5));
    c = mix(c, vec3f(0.2, 0.12, 0.02), step(0.66, fbm(uv + 0.3, 40.0, 3)) * 0.7);
    return Texel(c, w.x * 0.7 + 0.3 * grain);
  }
  @fragment fn fs_main(in : FsOut) -> @location(0) vec4f {
    let uv = in.pos.xy / 1024.0;
    let layer = i32(params.x);
    let grain = fbm(uv, 256.0, 2);
    let mid = fbm(uv, 24.0, 4);
    let big = fbm(uv, 5.0, 5);
    var t : Texel;
    if (layer <= 1) { t = concrete(uv, grain, mid, big, layer == 0); }
    else if (layer == 2) { t = paving(uv, grain, mid, big); }
    else { t = rock_or_other(layer, uv, grain, mid, big); }
    return vec4f(clamp(t.c, vec3f(0.0), vec3f(1.0)), clamp(t.h, 0.0, 1.0));
  }
);

static const char* normalgen_wgsl = CODE(
  @group(0) @binding(0) var<uniform> params : vec4f; // layer
  @group(0) @binding(1) var t_albedo : texture_2d_array<f32>;
  @group(0) @binding(2) var s_src : sampler;
  fn height(uv : vec2f) -> f32 {
    return textureSampleLevel(t_albedo, s_src, uv, i32(params.x), 0.0).a;
  }
  @fragment fn fs_main(in : FsOut) -> @location(0) vec4f {
    let uv = in.pos.xy / 1024.0;
    let width = f32(textureDimensions(t_albedo).x);
    let s = 1.0 / width;
    let l = height(uv - vec2f(s, 0.0));
    let r = height(uv + vec2f(s, 0.0));
    let d = height(uv - vec2f(0.0, s));
    let u = height(uv + vec2f(0.0, s));
    let h = height(uv);
    let k = 1.6 * width / 512.0;
    let n = clamp(vec2f(l - r, d - u) * k * 0.5 + 0.5, vec2f(0.0), vec2f(1.0));
    return vec4f(n, clamp(0.9 - h * 0.8, 0.0, 1.0), 1.0);
  }
);

static const char* ripplegen_wgsl = CODE(
  fn H(uv : vec2f) -> f32 {
    return fbm(uv, 8.0, 4) + 0.35 * (1.0 - abs(fbm(uv + 0.37, 16.0, 3) * 2.0 - 1.0));
  }
  @fragment fn fs_main(in : FsOut) -> @location(0) vec4f {
    let uv = in.pos.xy / 512.0;
    let e = 1.0 / 512.0;
    let g = vec2f(H(uv + vec2f(e, 0.0)) - H(uv - vec2f(e, 0.0)),
                  H(uv + vec2f(0.0, e)) - H(uv - vec2f(0.0, e)));
    return vec4f(clamp(g * 14.0 + 0.5, vec2f(0.0), vec2f(1.0)),
                 fbm(uv, 6.0, 5), 1.0);
  }
);
// clang-format on
