#include "core/camera.h"
#include "core/image_loader.h"
#include "webgpu/imgui_overlay.h"
#include "webgpu/wgpu_common.h"

#include <cglm/cglm.h>

#include <math.h>
#include <stdio.h>
#include <string.h>

#ifdef __WAJIC__
#define WAJIC_SFETCH_IMPL
#include <wajic_sfetch.h>
#include <wajic_time.h>
#else
#define SOKOL_FETCH_IMPL
#include <sokol_fetch.h>
#define SOKOL_LOG_IMPL
#include <sokol_log.h>
#include <sokol_time.h>
#include <stb_image_write.h>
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
/* The realloc() of WAjic's system library corrupts its heap (reproducible with
 * random malloc/realloc/free calls; this example and stb use realloc()).
 * wasm/CMakeLists.txt links this target with --wrap=realloc to use malloc +
 * copy + free instead. */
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
 * WebGPU Example - Spaceship Generator
 *
 * Procedurally generated spaceships in front of a procedurally generated 3D
 * space skybox.
 *
 * The spaceship generator is a C99 port of the Blender script
 * "SpaceshipGenerator" (MIT License, (c) 2016 Michael Davies). It reproduces
 * Python's seeded random number generator and the BMesh face ordering and
 * editing semantics the script relies on, so that a seed yields the same ship
 * as the original script (apart from the sub-percent fractal jitter).
 *
 * The space scene is a port of "space-3d" (Unlicense, wwwtyro): point stars,
 * bright stars, nebulae (4D Perlin noise) and a sun rendered into the six faces
 * of a skybox, using the same seeded random number generator and shaders.
 *
 * WebGPU techniques: GPU skybox generation (one face per frame), MSAA, compute
 * prefiltered image based lighting (GGX cubemap + SH9 irradiance), shadow
 * mapping, render bundles, HDR bloom and compute based texture readback.
 *
 * Usage: spaceship_generator [ship_seed] [space_seed]
 *
 * Ref:
 * https://github.com/a1studmuffin/SpaceshipGenerator
 * https://github.com/wwwtyro/space-3d
 * -------------------------------------------------------------------------- */

/* -------------------------------------------------------------------------- *
 * WGSL Shaders (defined at the bottom of this file)
 * -------------------------------------------------------------------------- */

static const char* sky_common_shader_wgsl;
static const char* point_stars_shader_wgsl;
static const char* stars_shader_wgsl;
static const char* noise_shader_wgsl;
static const char* nebula_shader_wgsl;
static const char* sun_shader_wgsl;
static const char* cube_lookup_shader_wgsl;
static const char* prefilter_shader_wgsl;
static const char* sh_shader_wgsl;
static const char* readback_shader_wgsl;
static const char* ship_shader_wgsl_part1;
static const char* ship_shader_wgsl_part2;
static const char* shadow_shader_wgsl;
static const char* fullscreen_shader_wgsl;
static const char* bloom_shader_wgsl;
static const char* composite_shader_wgsl;

/* -------------------------------------------------------------------------- *
 * Constants
 * -------------------------------------------------------------------------- */

#define SEED_MAX 64
#define MT_N 624
#define MT_M 397

/* Space scene (space-3d) */
#define SKY_POINT_STAR_COUNT 100000u
#define SKY_MAX_POINT_SETS 64u
#define SKY_MAX_STARS 4096u
#define SKY_MAX_NEBULAE 32u
#define SKY_FACE_COUNT 6u
#define SKY_UNIFORM_ALIGN 256u
#define SKY_DRAW_SLOT_POINTS SKY_FACE_COUNT
#define SKY_DRAW_SLOT_NEBULAE (SKY_DRAW_SLOT_POINTS + SKY_MAX_POINT_SETS)
#define SKY_DRAW_SLOT_SUN (SKY_DRAW_SLOT_NEBULAE + SKY_MAX_NEBULAE)
#define SKY_UNIFORM_SLOTS (SKY_DRAW_SLOT_SUN + 1u)
#define SKY_SAMPLE_COUNT 4u
#define SKY_FORMAT WGPUTextureFormat_RGBA8Unorm

/* Image based lighting */
#define ENV_SIZE 64u
#define ENV_MIP_COUNT 5u
#define ENV_FORMAT WGPUTextureFormat_RGBA16Float

/* Ship rendering */
#define SHIP_SAMPLE_COUNT 4u
#define HDR_FORMAT WGPUTextureFormat_RGBA16Float
#define DEPTH_FORMAT WGPUTextureFormat_Depth24Plus
#define SHADOW_FORMAT WGPUTextureFormat_Depth32Float
#define SHADOW_SIZE 2048u
#define BLOOM_MAX_LEVELS 6u

#define SHIP_TEXTURE_COUNT 3u
#define TEXTURE_FILE_BUFFER_SIZE (2u * 1024u * 1024u) /* WASM: no stat() */

#define SCROLL_ZOOM_STEP 0.9f
#define ROTATE_SPEED 0.3f
#define SKY_TICK_STEP 0.0025 /* space-3d camera animation per frame */

/* -------------------------------------------------------------------------- *
 * Types
 * -------------------------------------------------------------------------- */

typedef struct {
  uint32_t state[MT_N];
  uint32_t index;
} mt19937_t;

/* Materials, identical to the Blender script's `Material` enum. */
typedef enum {
  MATERIAL_HULL         = 0,
  MATERIAL_HULL_LIGHTS  = 1,
  MATERIAL_HULL_DARK    = 2,
  MATERIAL_EXHAUST_BURN = 3,
  MATERIAL_GLOW_DISC    = 4,
  MATERIAL_UNASSIGNED   = 5,
} ssg_material_t;

typedef struct {
  uint32_t loop_start;
  uint32_t loop_count;
  uint32_t generation; /* bumped when the slot is freed */
  uint8_t material;
  bool alive;
} mesh_face_t;

typedef struct {
  uint32_t index;
  uint32_t generation;
} face_ref_t;

/* Growable array of 32-bit values */
typedef struct {
  uint32_t* data;
  uint32_t count;
  uint32_t capacity;
} u32_array_t;

typedef struct {
  face_ref_t* data;
  uint32_t count;
  uint32_t capacity;
} face_list_t;

/* Open addressing hash map from a vertex pair to a value */
typedef struct {
  uint64_t* keys; /* key + 1, 0 = empty */
  uint32_t* values;
  uint32_t capacity; /* power of two */
  uint32_t allocated;
} edge_map_t;

/* BMesh-like polygon mesh. Faces live in pool slots that are reused LIFO, which
 * reproduces the face iteration order of Blender's BMesh mempool. */
typedef struct {
  vec3* verts;
  uint32_t vert_count;
  uint32_t vert_capacity;
  uint32_t* marks; /* per-vertex scratch, zero outside of operations */
  uint32_t mark_capacity;
  u32_array_t loops; /* loop arena, faces reference ranges of it */
  mesh_face_t* faces;
  uint32_t face_count;
  uint32_t face_capacity;
  u32_array_t free_slots;
  u32_array_t scratch;
  u32_array_t scratch_loop;
  edge_map_t edge_map;
  bool out_of_memory;
} mesh_t;

/* Detail categories, in the order the script processes them */
typedef enum {
  DETAIL_ENGINE = 0,
  DETAIL_GRID,
  DETAIL_ANTENNA,
  DETAIL_WEAPON,
  DETAIL_SPHERE,
  DETAIL_DISC,
  DETAIL_CYLINDER,
  DETAIL_COUNT,
} detail_category_t;

#define ICO_VERTEX_COUNT 162u
#define ICO_TRIANGLE_COUNT 320u

/* Spaceship generator context; all buffers are reused between ships */
typedef struct {
  mesh_t mesh;
  mt19937_t rng;
  face_list_t geom;     /* faces affected by the last subdivision */
  face_list_t snapshot; /* bm.faces[:] */
  face_list_t categories[DETAIL_COUNT];
  vec3 ico_verts[ICO_VERTEX_COUNT];
  uint16_t ico_tris[ICO_TRIANGLE_COUNT][3];
} ssg_context_t;

typedef struct {
  float position[3];
  uint32_t material;
} ship_vertex_t;

typedef struct {
  ship_vertex_t* vertices;
  uint32_t vertex_count;
  uint32_t vertex_capacity;
  u32_array_t indices;
  u32_array_t work; /* per-loop scratch used while building */
  float radius;
} render_mesh_t;

typedef struct {
  char seed[SEED_MAX];
  int32_t hull_segments_min;
  int32_t hull_segments_max;
  bool create_asymmetry_segments;
  int32_t asymmetry_segments_min;
  int32_t asymmetry_segments_max;
  bool create_face_detail;
  bool allow_horizontal_symmetry;
  bool allow_vertical_symmetry;
  bool apply_bevel;
  bool assign_materials;
} ship_params_t;

typedef struct {
  vec3 hull_color;
  vec3 glow_color;
  float bevel_width; /* percent */
} ship_appearance_t;

typedef struct {
  char seed[SEED_MAX];
  int32_t fov;
  bool point_stars;
  bool stars;
  bool sun;
  bool nebulae;
  int32_t resolution_index;
  float animation_speed;
} space_params_t;

/* Uniform layouts, mirrored in the WGSL code */
typedef struct {
  vec4 forward;
  vec4 right;
  vec4 up;
  vec4 size;
} sky_face_uniform_t;

typedef struct {
  mat4 model;
  vec4 p0;
  vec4 p1;
  vec4 p2;
} sky_draw_uniform_t;

typedef struct {
  mat4 view_proj;
  mat4 model;
  mat4 light_view_proj;
  vec4 camera_pos;
  vec4 camera_obj;
  vec4 sun_dir;   /* w: intensity */
  vec4 sun_color; /* w: ibl intensity */
  vec4 fill_dir;
  vec4 fill_color;
  vec4 hull_color;
  vec4 glow_color; /* w: emission strength */
} ship_uniform_t;

typedef struct {
  vec4 right;   /* w: tan(fov_x / 2) */
  vec4 up;      /* w: tan(fov_y / 2) */
  vec4 forward; /* w: exposure */
  vec4 params;  /* x: width, y: height, z: bloom strength, w: flags */
} composite_uniform_t;

/* -------------------------------------------------------------------------- *
 * State struct
 * -------------------------------------------------------------------------- */

static struct {
  wgpu_context_t* wgpu_context;
  bool initialized;

  space_params_t space;
  ship_params_t ship;
  struct {
    float exposure;
    float emission;
    float bloom;
    float light_intensity;
    float ambient_intensity;
    bool show_faces;
    bool show_gui;
  } settings;

  /* Seeds typed or randomized */
  mt19937_t ui_rng;

  /* Space scene generation */
  struct {
    bool dirty;
    uint32_t resolution;
    uint32_t next_face; /* SKY_FACE_COUNT when done */
    bool ready;
    uint32_t point_set_count;
    mat4 point_models[SKY_MAX_POINT_SETS];
    vec4 stars[SKY_MAX_STARS]; /* xyz: direction, w: falloff */
    uint32_t star_count;
    sky_draw_uniform_t nebulae[SKY_MAX_NEBULAE];
    uint32_t nebula_count;
    sky_draw_uniform_t sun;
    bool has_sun;
    vec3 sun_dir;
    vec3 sun_color;

    WGPUTexture texture;
    WGPUTextureView layer_views[SKY_FACE_COUNT];
    WGPUTextureView array_view;
    WGPUTexture msaa_texture;
    WGPUTextureView msaa_view;
    WGPUBuffer point_star_buffer;
    WGPUBuffer star_buffer;
    WGPUBuffer uniform_buffer;
    WGPUBindGroupLayout bind_group_layout;
    WGPUBindGroup bind_group;
    WGPURenderPipeline point_pipeline;
    WGPURenderPipeline star_pipeline;
    WGPURenderPipeline nebula_pipeline;
    WGPURenderPipeline sun_pipeline;
  } sky;

  /* Image based lighting */
  struct {
    WGPUTexture texture;
    WGPUTextureView cube_view;
    WGPUTextureView mip_views[ENV_MIP_COUNT];
    WGPUBuffer params_buffer;
    WGPUBuffer sh_buffer;
    WGPUComputePipeline prefilter_pipeline;
    WGPUComputePipeline sh_pipeline;
    WGPUBindGroup prefilter_bind_groups[ENV_MIP_COUNT];
    WGPUBindGroup sh_bind_group;
  } env;

  /* Spaceship geometry */
  struct {
    bool dirty;
    ssg_context_t generator;
    render_mesh_t render_mesh;
    ship_appearance_t appearance;
    uint32_t face_count;
    float generation_ms;
    WGPUBuffer vertex_buffer;
    uint64_t vertex_buffer_size;
    WGPUBuffer index_buffer;
    uint64_t index_buffer_size;
  } model;

  /* Ship hull textures, loaded asynchronously */
  struct {
    const char* paths[SHIP_TEXTURE_COUNT];
    WGPUTextureFormat formats[SHIP_TEXTURE_COUNT];
    wgpu_texture_t textures[SHIP_TEXTURE_COUNT];
    uint8_t* file_buffer;
    size_t file_buffer_size;
    bool dirty;
  } hull;

  /* Scene rendering */
  struct {
    uint32_t width;
    uint32_t height;
    WGPUTexture msaa_texture;
    WGPUTextureView msaa_view;
    WGPUTexture depth_texture;
    WGPUTextureView depth_view;
    WGPUTexture hdr_texture;
    WGPUTextureView hdr_view;
    WGPUTexture bloom_texture;
    WGPUTextureView bloom_views[BLOOM_MAX_LEVELS];
    uint32_t bloom_levels;
    WGPUBindGroup bloom_down_bind_groups[BLOOM_MAX_LEVELS];
    WGPUBindGroup bloom_up_bind_groups[BLOOM_MAX_LEVELS];
    WGPUBindGroup composite_bind_group;

    WGPUTexture shadow_texture;
    WGPUTextureView shadow_view;
    WGPUSampler shadow_sampler;
    WGPUSampler hull_sampler;
    WGPUSampler linear_sampler;
    WGPUBuffer ship_uniform_buffer;
    WGPUBuffer shadow_uniform_buffer;
    WGPUBuffer composite_uniform_buffer;
    WGPURenderPipeline ship_pipeline;
    WGPURenderPipeline shadow_pipeline;
    WGPURenderPipeline bloom_prefilter_pipeline;
    WGPURenderPipeline bloom_down_pipeline;
    WGPURenderPipeline bloom_up_pipeline;
    WGPURenderPipeline composite_pipeline;
    WGPUBindGroup ship_frame_bind_group;
    WGPUBindGroup ship_material_bind_group;
    WGPUBindGroup shadow_bind_group;
    WGPURenderBundle ship_bundle;
    bool shadow_dirty;
  } render;

  /* Skybox download ("Download skybox" button) */
  struct {
    bool active;
    bool mapped;
    bool failed;
    uint32_t face;
    uint32_t size;
    WGPUBuffer storage_buffer;
    WGPUBuffer map_buffer;
    WGPUBuffer params_buffer;
    WGPUBindGroup bind_group;
    WGPUComputePipeline pipeline;
    uint8_t* cubemap; /* native: 4x3 cross layout, resolution <= 2048 */
    bool with_cubemap;
    uint8_t* zip;
    size_t zip_size;
    size_t zip_capacity;
    uint32_t entry_count;
    uint32_t entry_offsets[SKY_FACE_COUNT + 1];
    char entry_names[SKY_FACE_COUNT + 1][16];
    uint32_t entry_sizes[SKY_FACE_COUNT + 1];
    uint32_t entry_crcs[SKY_FACE_COUNT + 1];
  } download;

  /* Camera: the space-3d fly-around animation plus user orbit offsets */
  struct {
    camera_t view;
    camera_t user;
    double tick;
    float zoom;
  } camera;

  uint64_t last_frame_time;
} state = {
  .space = {
    .fov             = 80,
    .point_stars     = true,
    .stars           = true,
    .sun             = true,
    .nebulae         = true,
    .resolution_index = 2, /* 1024 */
    .animation_speed = 1.0f,
  },
  .ship = {
    .hull_segments_min         = 3,
    .hull_segments_max         = 6,
    .create_asymmetry_segments = true,
    .asymmetry_segments_min    = 1,
    .asymmetry_segments_max    = 5,
    .create_face_detail        = true,
    .allow_horizontal_symmetry = true,
    .allow_vertical_symmetry   = false,
    .apply_bevel               = true,
    .assign_materials          = true,
  },
  .settings = {
    .exposure          = 1.0f,
    .emission          = 1.0f,
    .bloom             = 0.6f,
    .light_intensity   = 2.5f,
    .ambient_intensity = 1.0f,
    .show_faces        = true,
    .show_gui          = true,
  },
  .hull = {
    .paths = {
      "assets/textures/hull_normal.png",
      "assets/textures/hull_lights_diffuse.png",
      "assets/textures/hull_lights_emit.png",
    },
    .formats = {
      WGPUTextureFormat_RGBA8Unorm,
      WGPUTextureFormat_RGBA8UnormSrgb,
      WGPUTextureFormat_RGBA8UnormSrgb,
    },
  },
  .camera = {
    .zoom = 1.0f,
  },
};

static const uint32_t sky_resolutions[] = {256, 512, 1024, 2048, 4096};
static const char* sky_resolution_names[]
  = {"256", "512", "1024", "2048", "4096"};

/* -------------------------------------------------------------------------- *
 * SHA-512, needed to reproduce Python's random.seed(str)
 * -------------------------------------------------------------------------- */

static const uint64_t sha512_k[80] = {
  UINT64_C(0x428a2f98d728ae22), UINT64_C(0x7137449123ef65cd),
  UINT64_C(0xb5c0fbcfec4d3b2f), UINT64_C(0xe9b5dba58189dbbc),
  UINT64_C(0x3956c25bf348b538), UINT64_C(0x59f111f1b605d019),
  UINT64_C(0x923f82a4af194f9b), UINT64_C(0xab1c5ed5da6d8118),
  UINT64_C(0xd807aa98a3030242), UINT64_C(0x12835b0145706fbe),
  UINT64_C(0x243185be4ee4b28c), UINT64_C(0x550c7dc3d5ffb4e2),
  UINT64_C(0x72be5d74f27b896f), UINT64_C(0x80deb1fe3b1696b1),
  UINT64_C(0x9bdc06a725c71235), UINT64_C(0xc19bf174cf692694),
  UINT64_C(0xe49b69c19ef14ad2), UINT64_C(0xefbe4786384f25e3),
  UINT64_C(0x0fc19dc68b8cd5b5), UINT64_C(0x240ca1cc77ac9c65),
  UINT64_C(0x2de92c6f592b0275), UINT64_C(0x4a7484aa6ea6e483),
  UINT64_C(0x5cb0a9dcbd41fbd4), UINT64_C(0x76f988da831153b5),
  UINT64_C(0x983e5152ee66dfab), UINT64_C(0xa831c66d2db43210),
  UINT64_C(0xb00327c898fb213f), UINT64_C(0xbf597fc7beef0ee4),
  UINT64_C(0xc6e00bf33da88fc2), UINT64_C(0xd5a79147930aa725),
  UINT64_C(0x06ca6351e003826f), UINT64_C(0x142929670a0e6e70),
  UINT64_C(0x27b70a8546d22ffc), UINT64_C(0x2e1b21385c26c926),
  UINT64_C(0x4d2c6dfc5ac42aed), UINT64_C(0x53380d139d95b3df),
  UINT64_C(0x650a73548baf63de), UINT64_C(0x766a0abb3c77b2a8),
  UINT64_C(0x81c2c92e47edaee6), UINT64_C(0x92722c851482353b),
  UINT64_C(0xa2bfe8a14cf10364), UINT64_C(0xa81a664bbc423001),
  UINT64_C(0xc24b8b70d0f89791), UINT64_C(0xc76c51a30654be30),
  UINT64_C(0xd192e819d6ef5218), UINT64_C(0xd69906245565a910),
  UINT64_C(0xf40e35855771202a), UINT64_C(0x106aa07032bbd1b8),
  UINT64_C(0x19a4c116b8d2d0c8), UINT64_C(0x1e376c085141ab53),
  UINT64_C(0x2748774cdf8eeb99), UINT64_C(0x34b0bcb5e19b48a8),
  UINT64_C(0x391c0cb3c5c95a63), UINT64_C(0x4ed8aa4ae3418acb),
  UINT64_C(0x5b9cca4f7763e373), UINT64_C(0x682e6ff3d6b2b8a3),
  UINT64_C(0x748f82ee5defb2fc), UINT64_C(0x78a5636f43172f60),
  UINT64_C(0x84c87814a1f0ab72), UINT64_C(0x8cc702081a6439ec),
  UINT64_C(0x90befffa23631e28), UINT64_C(0xa4506cebde82bde9),
  UINT64_C(0xbef9a3f7b2c67915), UINT64_C(0xc67178f2e372532b),
  UINT64_C(0xca273eceea26619c), UINT64_C(0xd186b8c721c0c207),
  UINT64_C(0xeada7dd6cde0eb1e), UINT64_C(0xf57d4f7fee6ed178),
  UINT64_C(0x06f067aa72176fba), UINT64_C(0x0a637dc5a2c898a6),
  UINT64_C(0x113f9804bef90dae), UINT64_C(0x1b710b35131c471b),
  UINT64_C(0x28db77f523047d84), UINT64_C(0x32caab7b40c72493),
  UINT64_C(0x3c9ebe0a15c9bebc), UINT64_C(0x431d67c49c100d4c),
  UINT64_C(0x4cc5d4becb3e42b6), UINT64_C(0x597f299cfc657e2a),
  UINT64_C(0x5fcb6fab3ad6faec), UINT64_C(0x6c44198c4a475817),
};

static uint64_t rotr64(uint64_t x, uint32_t n)
{
  return (x >> n) | (x << (64u - n));
}

/* One-shot SHA-512 of a short message (at most SEED_MAX bytes). */
static void sha512_short(const uint8_t* msg, size_t len, uint8_t out[64])
{
  uint64_t h[8] = {
    UINT64_C(0x6a09e667f3bcc908), UINT64_C(0xbb67ae8584caa73b),
    UINT64_C(0x3c6ef372fe94f82b), UINT64_C(0xa54ff53a5f1d36f1),
    UINT64_C(0x510e527fade682d1), UINT64_C(0x9b05688c2b3e6c1f),
    UINT64_C(0x1f83d9abfb41bd6b), UINT64_C(0x5be0cd19137e2179),
  };
  uint8_t block[256]  = {0};
  const size_t blocks = (len + 17u > 128u) ? 2u : 1u;
  memcpy(block, msg, len);
  block[len] = 0x80;
  for (uint32_t i = 0; i < 8u; ++i) {
    block[blocks * 128u - 1u - i] = (uint8_t)(((uint64_t)len * 8u) >> (8u * i));
  }

  for (size_t b = 0; b < blocks; ++b) {
    uint64_t w[80];
    for (uint32_t i = 0; i < 16u; ++i) {
      w[i] = 0;
      for (uint32_t j = 0; j < 8u; ++j) {
        w[i] = (w[i] << 8) | block[b * 128u + i * 8u + j];
      }
    }
    for (uint32_t i = 16; i < 80u; ++i) {
      const uint64_t s0
        = rotr64(w[i - 15], 1) ^ rotr64(w[i - 15], 8) ^ (w[i - 15] >> 7);
      const uint64_t s1
        = rotr64(w[i - 2], 19) ^ rotr64(w[i - 2], 61) ^ (w[i - 2] >> 6);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint64_t v[8];
    memcpy(v, h, sizeof(v));
    for (uint32_t i = 0; i < 80u; ++i) {
      const uint64_t e  = v[4];
      const uint64_t s1 = rotr64(e, 14) ^ rotr64(e, 18) ^ rotr64(e, 41);
      const uint64_t ch = (e & v[5]) ^ (~e & v[6]);
      const uint64_t t1 = v[7] + s1 + ch + sha512_k[i] + w[i];
      const uint64_t a  = v[0];
      const uint64_t s0 = rotr64(a, 28) ^ rotr64(a, 34) ^ rotr64(a, 39);
      const uint64_t mj = (a & v[1]) ^ (a & v[2]) ^ (v[1] & v[2]);
      memmove(&v[1], &v[0], 7u * sizeof(uint64_t));
      v[4] += t1;
      v[0] = t1 + s0 + mj;
    }
    for (uint32_t i = 0; i < 8u; ++i) {
      h[i] += v[i];
    }
  }

  for (uint32_t i = 0; i < 8u; ++i) {
    for (uint32_t j = 0; j < 8u; ++j) {
      out[i * 8u + j] = (uint8_t)(h[i] >> (56u - 8u * j));
    }
  }
}

/* -------------------------------------------------------------------------- *
 * Python's random module (MT19937 based)
 * -------------------------------------------------------------------------- */

static void py_init_genrand(mt19937_t* mt, uint32_t s)
{
  mt->state[0] = s;
  for (uint32_t i = 1; i < MT_N; ++i) {
    mt->state[i]
      = 1812433253u * (mt->state[i - 1] ^ (mt->state[i - 1] >> 30)) + i;
  }
  mt->index = MT_N;
}

static void py_init_by_array(mt19937_t* mt, const uint32_t* key, uint32_t len)
{
  py_init_genrand(mt, 19650218u);
  uint32_t i = 1, j = 0;
  for (uint32_t k = (MT_N > len) ? MT_N : len; k; --k) {
    mt->state[i]
      = (mt->state[i]
         ^ ((mt->state[i - 1] ^ (mt->state[i - 1] >> 30)) * 1664525u))
        + key[j] + j;
    ++i;
    ++j;
    if (i >= MT_N) {
      mt->state[0] = mt->state[MT_N - 1];
      i            = 1;
    }
    if (j >= len) {
      j = 0;
    }
  }
  for (uint32_t k = MT_N - 1u; k; --k) {
    mt->state[i]
      = (mt->state[i]
         ^ ((mt->state[i - 1] ^ (mt->state[i - 1] >> 30)) * 1566083941u))
        - i;
    ++i;
    if (i >= MT_N) {
      mt->state[0] = mt->state[MT_N - 1];
      i            = 1;
    }
  }
  mt->state[0] = 0x80000000u;
}

/* random.seed(str): the seed integer is str || sha512(str), big endian. */
static void py_seed_string(mt19937_t* mt, const char* seed)
{
  uint8_t bytes[SEED_MAX + 64];
  size_t len = strlen(seed);
  len        = (len < SEED_MAX) ? len : SEED_MAX - 1u;
  memcpy(bytes, seed, len);
  sha512_short((const uint8_t*)seed, len, bytes + len);
  const size_t total = len + 64u;

  uint32_t key[(SEED_MAX + 64) / 4 + 1] = {0};
  uint32_t words                        = 0;
  for (size_t end = total; end > 0; end = (end >= 4u) ? end - 4u : 0) {
    const size_t start = (end >= 4u) ? end - 4u : 0;
    uint32_t w         = 0;
    for (size_t i = start; i < end; ++i) {
      w = (w << 8) | bytes[i];
    }
    key[words++] = w;
  }
  while (words > 1u && key[words - 1u] == 0) {
    --words;
  }
  py_init_by_array(mt, key, words);
}

static void mt_twist(uint32_t* state_words)
{
  for (uint32_t i = 0; i < MT_N; ++i) {
    const uint32_t y = (state_words[i] & 0x80000000u)
                       | (state_words[(i + 1u) % MT_N] & 0x7fffffffu);
    state_words[i]
      = state_words[(i + MT_M) % MT_N] ^ (y >> 1) ^ ((y & 1u) * 0x9908b0dfu);
  }
}

static uint32_t mt_temper(uint32_t y)
{
  y ^= y >> 11;
  y ^= (y << 7) & 0x9d2c5680u;
  y ^= (y << 15) & 0xefc60000u;
  y ^= y >> 18;
  return y;
}

static uint32_t py_next_u32(mt19937_t* mt)
{
  if (mt->index >= MT_N) {
    mt_twist(mt->state);
    mt->index = 0;
  }
  return mt_temper(mt->state[mt->index++]);
}

/* random.random(): 53-bit float in [0, 1) */
static double py_random(mt19937_t* mt)
{
  const uint32_t a = py_next_u32(mt) >> 5;
  const uint32_t b = py_next_u32(mt) >> 6;
  return ((double)a * 67108864.0 + (double)b) * (1.0 / 9007199254740992.0);
}

static double py_uniform(mt19937_t* mt, double a, double b)
{
  return a + (b - a) * py_random(mt);
}

/* random.randrange(start, stop) with stop > start (rejection sampling) */
static int32_t py_randrange(mt19937_t* mt, int32_t start, int32_t stop)
{
  if (stop <= start) {
    return start;
  }
  const uint32_t n = (uint32_t)(stop - start);
  uint32_t k       = 0;
  while ((n >> k) != 0) {
    ++k;
  }
  uint32_t r = py_next_u32(mt) >> (32u - k);
  while (r >= n) {
    r = py_next_u32(mt) >> (32u - k);
  }
  return start + (int32_t)r;
}

static int32_t py_randint(mt19937_t* mt, int32_t a, int32_t b)
{
  return py_randrange(mt, a, b + 1);
}

/* -------------------------------------------------------------------------- *
 * The "rng" npm package's Mersenne Twister (used by space-3d)
 *
 * Its seeding uses JavaScript double arithmetic; the exact rounding and ToInt32
 * conversions are reproduced with integers, independent of float compiler
 * flags.
 * -------------------------------------------------------------------------- */

static void jsmt_seed(mt19937_t* mt, uint32_t seed)
{
  mt->state[0] = seed;
  for (uint32_t i = 1; i < MT_N; ++i) {
    const uint32_t m = mt->state[i - 1];
    const int32_t x  = (int32_t)(m ^ (m >> 30));
    /* 0x6C078965 * x + i, rounded like IEEE doubles */
    const double product = (double)((int64_t)1812433253 * (int64_t)x);
    const double sum     = (double)((int64_t)product + (int64_t)i);
    const uint32_t v     = (uint32_t)(uint64_t)(int64_t)sum;
    mt->state[i]         = v & (v - 1u); /* MT[i] & ((MT[i] << 32) - 1) */
  }
  mt->index = 0;
}

static double jsmt_random(mt19937_t* mt)
{
  if (mt->index == 0) {
    mt_twist(mt->state);
  }
  const uint32_t y = mt_temper(mt->state[mt->index]);
  mt->index        = (mt->index + 1u) % MT_N;
  return (double)y * (1.0 / 4294967296.0);
}

/* space-3d's hashcode(): sum of (i + 1) * charCodeAt(i) over UTF-16 units */
static uint32_t space_hashcode(const char* str)
{
  uint32_t hash = 0, i = 0;
  const uint8_t* s = (const uint8_t*)str;
  while (*s) {
    uint32_t cp    = *s++;
    uint32_t extra = 0;
    if (cp >= 0xf0) {
      cp &= 0x07;
      extra = 3;
    }
    else if (cp >= 0xe0) {
      cp &= 0x0f;
      extra = 2;
    }
    else if (cp >= 0xc0) {
      cp &= 0x1f;
      extra = 1;
    }
    while (extra-- && (*s & 0xc0) == 0x80) {
      cp = (cp << 6) | (*s++ & 0x3f);
    }
    if (cp > 0xffff) {
      cp -= 0x10000;
      hash += (++i) * (0xd800 + (cp >> 10));
      cp = 0xdc00 + (cp & 0x3ff);
    }
    hash += (++i) * cp;
  }
  return hash;
}

/* (Math.random() * 1e18).toString(36), like space-3d's random seeds */
static void generate_random_seed(mt19937_t* rng, char out[SEED_MAX])
{
  static const char digits[] = "0123456789abcdefghijklmnopqrstuvwxyz";
  uint64_t v                 = (uint64_t)(py_random(rng) * 1e18);
  char tmp[16];
  uint32_t n = 0;
  do {
    tmp[n++] = digits[v % 36u];
    v /= 36u;
  } while (v && n < sizeof(tmp));
  for (uint32_t i = 0; i < n; ++i) {
    out[i] = tmp[n - 1u - i];
  }
  out[n] = '\0';
}

/* -------------------------------------------------------------------------- *
 * Growable arrays
 * -------------------------------------------------------------------------- */

/* Grows *data to hold `needed` elements. Never shrinks, so that buffers are
 * reused between ships. */
static bool grow_array(void** data, uint32_t* capacity, uint32_t needed,
                       size_t element_size)
{
  if (needed <= *capacity) {
    return true;
  }
  uint32_t new_capacity = *capacity ? *capacity : 64u;
  while (new_capacity < needed) {
    new_capacity *= 2u;
  }
  void* new_data = realloc(*data, (size_t)new_capacity * element_size);
  if (!new_data) {
    fprintf(stderr, "spaceship_generator: out of memory\n");
    return false;
  }
  *data     = new_data;
  *capacity = new_capacity;
  return true;
}

static bool u32_reserve(u32_array_t* a, uint32_t needed)
{
  return grow_array((void**)&a->data, &a->capacity, needed, sizeof(uint32_t));
}

static void u32_push(u32_array_t* a, uint32_t value)
{
  if (u32_reserve(a, a->count + 1u)) {
    a->data[a->count++] = value;
  }
}

static void face_list_push(face_list_t* list, face_ref_t ref)
{
  if (grow_array((void**)&list->data, &list->capacity, list->count + 1u,
                 sizeof(face_ref_t))) {
    list->data[list->count++] = ref;
  }
}

static bool edge_map_reset(edge_map_t* map, uint32_t max_entries)
{
  uint32_t capacity = 16u;
  while (capacity < max_entries * 2u) {
    capacity *= 2u;
  }
  if (capacity > map->allocated) {
    free(map->keys);
    free(map->values);
    map->keys      = (uint64_t*)malloc((size_t)capacity * sizeof(uint64_t));
    map->values    = (uint32_t*)malloc((size_t)capacity * sizeof(uint32_t));
    map->allocated = (map->keys && map->values) ? capacity : 0;
    if (!map->allocated) {
      fprintf(stderr, "spaceship_generator: out of memory\n");
      return false;
    }
  }
  map->capacity = capacity;
  memset(map->keys, 0, (size_t)capacity * sizeof(uint64_t));
  return true;
}

static uint64_t edge_key(uint32_t a, uint32_t b)
{
  return (((uint64_t)a << 32) | b) + 1u;
}

/* Returns the slot index of `key`, or of the empty slot where it belongs. */
static uint32_t edge_map_find(const edge_map_t* map, uint64_t key)
{
  const uint32_t mask = map->capacity - 1u;
  uint32_t i = (uint32_t)((key * UINT64_C(0x9E3779B97F4A7C15)) >> 32) & mask;
  while (map->keys[i] && map->keys[i] != key) {
    i = (i + 1u) & mask;
  }
  return i;
}

/* -------------------------------------------------------------------------- *
 * Polygon mesh
 * -------------------------------------------------------------------------- */

static void mesh_reset(mesh_t* m)
{
  m->vert_count       = 0;
  m->loops.count      = 0;
  m->face_count       = 0;
  m->free_slots.count = 0;
  m->out_of_memory    = false;
}

static void mesh_free(mesh_t* m)
{
  free(m->verts);
  free(m->marks);
  free(m->loops.data);
  free(m->faces);
  free(m->free_slots.data);
  free(m->scratch.data);
  free(m->scratch_loop.data);
  free(m->edge_map.keys);
  free(m->edge_map.values);
  memset(m, 0, sizeof(*m));
}

static uint32_t mesh_add_vert(mesh_t* m, const vec3 position)
{
  const uint32_t old_mark_capacity = m->mark_capacity;
  const vec3 p                     = {position[0], position[1], position[2]};
  if (!grow_array((void**)&m->verts, &m->vert_capacity, m->vert_count + 1u,
                  sizeof(vec3))
      || !grow_array((void**)&m->marks, &m->mark_capacity, m->vert_count + 1u,
                     sizeof(uint32_t))) {
    m->out_of_memory = true;
    return 0;
  }
  if (m->mark_capacity > old_mark_capacity) {
    memset(m->marks + old_mark_capacity, 0,
           (size_t)(m->mark_capacity - old_mark_capacity) * sizeof(uint32_t));
  }
  memcpy(m->verts[m->vert_count], p, sizeof(vec3));
  return m->vert_count++;
}

static uint32_t* mesh_face_loops(const mesh_t* m, uint32_t face)
{
  return m->loops.data + m->faces[face].loop_start;
}

/* Replaces the loop of a face; `loops` must not point into the loop arena. */
static void mesh_set_loops(mesh_t* m, uint32_t face, const uint32_t* loops,
                           uint32_t count)
{
  if (!u32_reserve(&m->loops, m->loops.count + count)) {
    m->out_of_memory = true;
    return;
  }
  memcpy(m->loops.data + m->loops.count, loops,
         (size_t)count * sizeof(uint32_t));
  m->faces[face].loop_start = m->loops.count;
  m->faces[face].loop_count = count;
  m->loops.count += count;
}

static face_ref_t mesh_add_face(mesh_t* m, const uint32_t* loops,
                                uint32_t count, uint8_t material)
{
  uint32_t slot = 0;
  if (m->free_slots.count) {
    slot = m->free_slots.data[--m->free_slots.count];
  }
  else {
    if (!grow_array((void**)&m->faces, &m->face_capacity, m->face_count + 1u,
                    sizeof(mesh_face_t))) {
      m->out_of_memory = true;
      return (face_ref_t){0};
    }
    slot                      = m->face_count++;
    m->faces[slot].generation = 0;
  }
  m->faces[slot].alive    = true;
  m->faces[slot].material = material;
  mesh_set_loops(m, slot, loops, count);
  return (face_ref_t){.index = slot, .generation = m->faces[slot].generation};
}

static void mesh_remove_face(mesh_t* m, uint32_t face)
{
  m->faces[face].alive = false;
  ++m->faces[face].generation;
  u32_push(&m->free_slots, face);
}

static face_ref_t mesh_ref(const mesh_t* m, uint32_t face)
{
  return (face_ref_t){.index = face, .generation = m->faces[face].generation};
}

/* BMFace.is_valid */
static bool mesh_ref_valid(const mesh_t* m, face_ref_t ref)
{
  return m->faces[ref.index].alive
         && m->faces[ref.index].generation == ref.generation;
}

/* Face normal as computed by BMesh (diagonals for quads, Newell otherwise) */
static void mesh_face_normal(const mesh_t* m, uint32_t face, vec3 normal)
{
  const uint32_t* l = mesh_face_loops(m, face);
  const uint32_t n  = m->faces[face].loop_count;
  if (n == 4) {
    vec3 a, b;
    glm_vec3_sub(m->verts[l[0]], m->verts[l[2]], a);
    glm_vec3_sub(m->verts[l[1]], m->verts[l[3]], b);
    glm_vec3_cross(a, b, normal);
  }
  else {
    glm_vec3_zero(normal);
    for (uint32_t i = 0; i < n; ++i) {
      const float* p = m->verts[l[(i + n - 1u) % n]];
      const float* c = m->verts[l[i]];
      normal[0] += (p[1] - c[1]) * (p[2] + c[2]);
      normal[1] += (p[2] - c[2]) * (p[0] + c[0]);
      normal[2] += (p[0] - c[0]) * (p[1] + c[1]);
    }
  }
  glm_vec3_normalize(normal);
}

/* BMFace.calc_center_bounds() */
static void mesh_face_center_bounds(const mesh_t* m, uint32_t face, vec3 center)
{
  const uint32_t* l = mesh_face_loops(m, face);
  vec3 lo, hi;
  glm_vec3_copy(m->verts[l[0]], lo);
  glm_vec3_copy(m->verts[l[0]], hi);
  for (uint32_t i = 1; i < m->faces[face].loop_count; ++i) {
    glm_vec3_minv(lo, m->verts[l[i]], lo);
    glm_vec3_maxv(hi, m->verts[l[i]], hi);
  }
  glm_vec3_add(lo, hi, center);
  glm_vec3_scale(center, 0.5f, center);
}

/* BMFace.calc_area() */
static float mesh_face_area(const mesh_t* m, uint32_t face)
{
  const uint32_t* l = mesh_face_loops(m, face);
  const uint32_t n  = m->faces[face].loop_count;
  vec3 sum          = GLM_VEC3_ZERO_INIT;
  for (uint32_t i = 1; i + 1 < n; ++i) {
    vec3 a, b, c;
    glm_vec3_sub(m->verts[l[i]], m->verts[l[0]], a);
    glm_vec3_sub(m->verts[l[i + 1]], m->verts[l[0]], b);
    glm_vec3_cross(a, b, c);
    glm_vec3_add(sum, c, sum);
  }
  return 0.5f * glm_vec3_norm(sum);
}

static float mesh_edge_length(const mesh_t* m, uint32_t face, uint32_t edge)
{
  const uint32_t* l = mesh_face_loops(m, face);
  const uint32_t n  = m->faces[face].loop_count;
  return glm_vec3_distance(m->verts[l[edge % n]], m->verts[l[(edge + 1) % n]]);
}

/* get_aspect_ratio(): always >= 1 */
static double mesh_face_aspect_ratio(const mesh_t* m, uint32_t face)
{
  const double e1 = (double)mesh_edge_length(m, face, 1);
  double ratio = (e1 > 0.0) ? (double)mesh_edge_length(m, face, 0) / e1 : 1.0;
  ratio        = (ratio > 0.01) ? ratio : 0.01;
  return (ratio < 1.0) ? 1.0 / ratio : ratio;
}

static bool mesh_face_is_rear(const mesh_t* m, uint32_t face)
{
  vec3 normal;
  mesh_face_normal(m, face, normal);
  return normal[0] < -0.95f;
}

/* get_face_matrix(): x = first edge, z = -normal, y = z x x */
static void mesh_face_matrix(const mesh_t* m, uint32_t face, const vec3 pos,
                             mat4 out)
{
  const uint32_t* l = mesh_face_loops(m, face);
  vec3 x, y, z, normal;
  glm_vec3_sub(m->verts[l[1]], m->verts[l[0]], x);
  glm_vec3_normalize(x);
  mesh_face_normal(m, face, normal);
  glm_vec3_negate_to(normal, z);
  glm_vec3_cross(z, x, y);
  glm_mat4_identity(out);
  glm_vec3_copy(x, out[0]);
  glm_vec3_copy(y, out[1]);
  glm_vec3_copy(z, out[2]);
  glm_vec3_copy((float*)pos, out[3]);
}

static void mesh_translate_face(mesh_t* m, uint32_t face, const vec3 offset)
{
  const uint32_t* l = mesh_face_loops(m, face);
  for (uint32_t i = 0; i < m->faces[face].loop_count; ++i) {
    glm_vec3_add(m->verts[l[i]], (float*)offset, m->verts[l[i]]);
  }
}

/* bmesh.ops.rotate() of the face vertices around the world origin, Y axis */
static void mesh_rotate_face_y(mesh_t* m, uint32_t face, float radians)
{
  const uint32_t* l = mesh_face_loops(m, face);
  for (uint32_t i = 0; i < m->faces[face].loop_count; ++i) {
    glm_vec3_rotate(m->verts[l[i]], radians, (vec3){0.0f, 1.0f, 0.0f});
  }
}

/* scale_face(): scale in the local space of the face */
static void mesh_scale_face(mesh_t* m, uint32_t face, float sx, float sy,
                            float sz)
{
  vec3 center;
  mat4 space, inverse;
  mesh_face_center_bounds(m, face, center);
  mesh_face_matrix(m, face, center, space);
  glm_mat4_inv(space, inverse);
  const uint32_t* l = mesh_face_loops(m, face);
  for (uint32_t i = 0; i < m->faces[face].loop_count; ++i) {
    vec3 local;
    glm_mat4_mulv3(inverse, m->verts[l[i]], 1.0f, local);
    glm_vec3_mul(local, (vec3){sx, sy, sz}, local);
    glm_mat4_mulv3(space, local, 1.0f, m->verts[l[i]]);
  }
}

/* extrude_face(): bmesh.ops.extrude_discrete_faces() + translate along the
 * normal. Returns the new cap face. */
static face_ref_t mesh_extrude_face(mesh_t* m, uint32_t face, double distance)
{
  vec3 normal;
  mesh_face_normal(m, face, normal);
  const uint32_t n       = m->faces[face].loop_count;
  const uint8_t material = m->faces[face].material;
  if (!u32_reserve(&m->scratch, 2u * n)) {
    m->out_of_memory = true;
    return mesh_ref(m, face);
  }
  uint32_t* old_loop = m->scratch.data;
  uint32_t* new_loop = m->scratch.data + n;
  memcpy(old_loop, mesh_face_loops(m, face), (size_t)n * sizeof(uint32_t));
  for (uint32_t i = 0; i < n; ++i) {
    new_loop[i] = mesh_add_vert(m, m->verts[old_loop[i]]);
  }
  const face_ref_t cap = mesh_add_face(m, new_loop, n, material);
  for (uint32_t i = 0; i < n; ++i) {
    const uint32_t j = (i + 1u) % n;
    const uint32_t side[4]
      = {old_loop[j], new_loop[j], new_loop[i], old_loop[i]};
    mesh_add_face(m, side, 4, material);
  }
  mesh_remove_face(m, face);

  vec3 offset;
  glm_vec3_scale(normal, (float)distance, offset);
  mesh_translate_face(m, cap.index, offset);
  return cap;
}

/* Small deterministic displacement standing in for the `fractal` parameter of
 * bmesh.ops.subdivide_edges (which uses Blender's internal noise). */
static void fractal_jitter(vec3 p, float amount)
{
  uint32_t bits[3];
  memcpy(bits, p, sizeof(bits));
  uint32_t h
    = (bits[0] * 73856093u) ^ (bits[1] * 19349663u) ^ (bits[2] * 83492791u);
  for (uint32_t i = 0; i < 3; ++i) {
    h ^= h << 13;
    h ^= h >> 17;
    h ^= h << 5;
    p[i] += amount * ((float)(h & 0xffffu) / 32767.5f - 1.0f);
  }
}

static int compare_face_refs(const void* a, const void* b)
{
  const uint32_t x = ((const face_ref_t*)a)->index;
  const uint32_t y = ((const face_ref_t*)b)->index;
  return (x > y) - (x < y);
}

/* Inserts the new edge vertices into the faces sharing an edge of the face
 * whose corners are marked (marks[corner i] = i + 1). */
static bool mesh_split_neighbor(mesh_t* m, uint32_t face,
                                const uint32_t* edge_verts, uint32_t n,
                                uint32_t cuts)
{
  const uint32_t count = m->faces[face].loop_count;
  if (!u32_reserve(&m->scratch_loop, count * (cuts + 1u))) {
    m->out_of_memory = true;
    return false;
  }
  const uint32_t* l = mesh_face_loops(m, face);
  uint32_t* out     = m->scratch_loop.data;
  uint32_t size     = 0;
  bool touched      = false;
  for (uint32_t k = 0; k < count; ++k) {
    const uint32_t u = l[k], w = l[(k + 1u) % count];
    out[size++]       = u;
    const uint32_t iu = m->marks[u], iw = m->marks[w];
    if (!iu || !iw) {
      continue;
    }
    if (iw - 1u == iu % n) { /* same direction as the split face */
      for (uint32_t c = 0; c < cuts; ++c) {
        out[size++] = edge_verts[(iu - 1u) * cuts + c];
      }
      touched = true;
    }
    else if (iu - 1u == iw % n) { /* opposite direction */
      for (uint32_t c = cuts; c-- > 0;) {
        out[size++] = edge_verts[(iw - 1u) * cuts + c];
      }
      touched = true;
    }
  }
  if (touched) {
    mesh_set_loops(m, face, out, size);
  }
  return touched;
}

/* bmesh.ops.subdivide_edges(edges=face.edges, cuts, use_grid_fill=True): quads
 * become a (cuts+1)^2 grid, other faces only get edge vertices. `geom` receives
 * all affected faces (including neighbours) in iteration order. */
static void mesh_subdivide_face(mesh_t* m, uint32_t face, uint32_t cuts,
                                float fractal, face_list_t* geom)
{
  const uint32_t n    = m->faces[face].loop_count;
  const uint32_t side = cuts + 2u; /* grid points per side */
  const uint8_t mat   = m->faces[face].material;
  geom->count         = 0;
  if (!u32_reserve(&m->scratch, n + n * cuts + side * side)) {
    m->out_of_memory = true;
    return;
  }
  uint32_t* corners    = m->scratch.data;
  uint32_t* edge_verts = corners + n;
  uint32_t* grid       = edge_verts + n * cuts;
  memcpy(corners, mesh_face_loops(m, face), (size_t)n * sizeof(uint32_t));
  for (uint32_t i = 0; i < n; ++i) {
    m->marks[corners[i]] = i + 1u;
  }

  for (uint32_t i = 0; i < n; ++i) {
    vec3 a, b;
    glm_vec3_copy(m->verts[corners[i]], a);
    glm_vec3_copy(m->verts[corners[(i + 1u) % n]], b);
    const float length = glm_vec3_distance(a, b);
    for (uint32_t c = 0; c < cuts; ++c) {
      vec3 p;
      glm_vec3_lerp(a, b, (float)(c + 1u) / (float)(cuts + 1u), p);
      fractal_jitter(p, fractal * length * 0.15f);
      edge_verts[i * cuts + c] = mesh_add_vert(m, p);
    }
  }

  const uint32_t face_count = m->face_count;
  for (uint32_t g = 0; g < face_count; ++g) {
    if (g != face && m->faces[g].alive
        && mesh_split_neighbor(m, g, edge_verts, n, cuts)) {
      face_list_push(geom, mesh_ref(m, g));
    }
  }
  for (uint32_t i = 0; i < n; ++i) {
    m->marks[corners[i]] = 0;
  }

  if (n != 4) {
    if (u32_reserve(&m->scratch_loop, n * (cuts + 1u))) {
      uint32_t size = 0;
      for (uint32_t i = 0; i < n; ++i) {
        m->scratch_loop.data[size++] = corners[i];
        for (uint32_t c = 0; c < cuts; ++c) {
          m->scratch_loop.data[size++] = edge_verts[i * cuts + c];
        }
      }
      mesh_set_loops(m, face, m->scratch_loop.data, size);
    }
    face_list_push(geom, mesh_ref(m, face));
  }
  else {
    const uint32_t last = side - 1u;
#define GRID(i, j) grid[(j) * side + (i)]
    GRID(0, 0)       = corners[0];
    GRID(last, 0)    = corners[1];
    GRID(last, last) = corners[2];
    GRID(0, last)    = corners[3];
    for (uint32_t k = 1; k < last; ++k) {
      GRID(k, 0)    = edge_verts[k - 1u];
      GRID(last, k) = edge_verts[cuts + k - 1u];
      GRID(k, last) = edge_verts[2u * cuts + cuts - k];
      GRID(0, k)    = edge_verts[3u * cuts + cuts - k];
    }
    for (uint32_t i = 1; i < last; ++i) {
      for (uint32_t j = 1; j < last; ++j) {
        vec3 p;
        glm_vec3_lerp(m->verts[GRID(i, 0)], m->verts[GRID(i, last)],
                      (float)j / (float)last, p);
        fractal_jitter(p, fractal * 0.15f
                            * glm_vec3_distance(m->verts[GRID(i, 0)],
                                                m->verts[GRID(i, last)])
                            / (float)last);
        GRID(i, j) = mesh_add_vert(m, p);
      }
    }
#define CELL(i, j)                                                             \
  (uint32_t[4])                                                                \
  {                                                                            \
    GRID(i, j), GRID((i) + 1u, j), GRID((i) + 1u, (j) + 1u), GRID(i, (j) + 1u) \
  }
    for (uint32_t i = 0; i < cuts; ++i) {
      face_list_push(geom, mesh_add_face(m, CELL(i, cuts), 4, mat));
    }
    for (uint32_t i = 0; i <= cuts; ++i) {
      for (uint32_t j = 0; j < cuts; ++j) {
        face_list_push(geom, mesh_add_face(m, CELL(i, j), 4, mat));
      }
    }
    mesh_set_loops(m, face, CELL(cuts, cuts), 4);
    face_list_push(geom, mesh_ref(m, face));
#undef CELL
#undef GRID
  }

  qsort(geom->data, geom->count, sizeof(face_ref_t), compare_face_refs);
}

/* bmesh.ops.symmetrize(direction="Y"/"Z"): keep the positive side, mirror it */
static void mesh_symmetrize(mesh_t* m, uint32_t axis, face_list_t* survivors)
{
  const float epsilon = 1e-4f;
  for (uint32_t v = 0; v < m->vert_count; ++v) {
    if (fabsf(m->verts[v][axis]) <= epsilon) {
      m->verts[v][axis] = 0.0f;
    }
  }
  if (!edge_map_reset(&m->edge_map, m->loops.count)) {
    m->out_of_memory = true;
    return;
  }

  survivors->count          = 0;
  const uint32_t face_count = m->face_count;
  for (uint32_t f = 0; f < face_count; ++f) {
    if (!m->faces[f].alive) {
      continue;
    }
    const uint32_t n = m->faces[f].loop_count;
    bool positive = false, negative = false;
    for (uint32_t i = 0; i < n; ++i) {
      const float c = m->verts[mesh_face_loops(m, f)[i]][axis];
      positive      = positive || c > 0.0f;
      negative      = negative || c < 0.0f;
    }
    if (!positive) {
      mesh_remove_face(m, f);
      continue;
    }
    if (negative) { /* clip against the mirror plane */
      if (!u32_reserve(&m->scratch_loop, 2u * n)) {
        m->out_of_memory = true;
        return;
      }
      uint32_t size = 0;
      for (uint32_t i = 0; i < n; ++i) {
        const uint32_t a = mesh_face_loops(m, f)[i];
        const uint32_t b = mesh_face_loops(m, f)[(i + 1u) % n];
        const float ca = m->verts[a][axis], cb = m->verts[b][axis];
        if (ca >= 0.0f) {
          m->scratch_loop.data[size++] = a;
        }
        if ((ca > 0.0f && cb < 0.0f) || (ca < 0.0f && cb > 0.0f)) {
          const uint32_t lo  = (a < b) ? a : b;
          const uint32_t hi  = (a < b) ? b : a;
          const uint64_t key = edge_key(lo, hi);
          const uint32_t at  = edge_map_find(&m->edge_map, key);
          if (!m->edge_map.keys[at]) {
            vec3 p;
            glm_vec3_lerp(m->verts[lo], m->verts[hi],
                          m->verts[lo][axis]
                            / (m->verts[lo][axis] - m->verts[hi][axis]),
                          p);
            p[axis]                = 0.0f;
            m->edge_map.keys[at]   = key;
            m->edge_map.values[at] = mesh_add_vert(m, p);
          }
          m->scratch_loop.data[size++] = m->edge_map.values[at];
        }
      }
      if (size < 3) {
        mesh_remove_face(m, f);
        continue;
      }
      mesh_set_loops(m, f, m->scratch_loop.data, size);
    }
    face_list_push(survivors, mesh_ref(m, f));
  }

  const uint32_t vert_count = m->vert_count;
  for (uint32_t s = 0; s < survivors->count; ++s) {
    const uint32_t f = survivors->data[s].index;
    const uint32_t n = m->faces[f].loop_count;
    if (!u32_reserve(&m->scratch, n)) {
      m->out_of_memory = true;
      return;
    }
    for (uint32_t i = 0; i < n; ++i) {
      const uint32_t v = mesh_face_loops(m, f)[n - 1u - i];
      if (m->verts[v][axis] == 0.0f) {
        m->scratch.data[i] = v;
        continue;
      }
      if (!m->marks[v]) {
        vec3 p;
        glm_vec3_copy(m->verts[v], p);
        p[axis]     = -p[axis];
        m->marks[v] = mesh_add_vert(m, p) + 1u;
      }
      m->scratch.data[i] = m->marks[v] - 1u;
    }
    mesh_add_face(m, m->scratch.data, n, m->faces[f].material);
  }
  memset(m->marks, 0, (size_t)vert_count * sizeof(uint32_t));
}

/* bpy.ops.object.origin_set(type='ORIGIN_CENTER_OF_MASS') */
static void mesh_center_on_surface_mass(mesh_t* m)
{
  double total = 0.0, center[3] = {0.0};
  for (uint32_t f = 0; f < m->face_count; ++f) {
    if (!m->faces[f].alive) {
      continue;
    }
    const uint32_t* l = mesh_face_loops(m, f);
    for (uint32_t i = 1; i + 1 < m->faces[f].loop_count; ++i) {
      vec3 a, b, c;
      glm_vec3_sub(m->verts[l[i]], m->verts[l[0]], a);
      glm_vec3_sub(m->verts[l[i + 1]], m->verts[l[0]], b);
      glm_vec3_cross(a, b, c);
      const double area = 0.5 * (double)glm_vec3_norm(c);
      total += area;
      for (uint32_t k = 0; k < 3; ++k) {
        center[k] += area / 3.0
                     * ((double)m->verts[l[0]][k] + (double)m->verts[l[i]][k]
                        + (double)m->verts[l[i + 1]][k]);
      }
    }
  }
  if (total <= 0.0) {
    return;
  }
  vec3 offset = {(float)(center[0] / total), (float)(center[1] / total),
                 (float)(center[2] / total)};
  for (uint32_t v = 0; v < m->vert_count; ++v) {
    glm_vec3_sub(m->verts[v], offset, m->verts[v]);
  }
}

/* -------------------------------------------------------------------------- *
 * Mesh primitives (bmesh.ops.create_cone / create_icosphere)
 * -------------------------------------------------------------------------- */

#define CONE_MAX_SEGMENTS 32u

/* Cone/cylinder along local Z, radius1 at -depth/2 and radius2 at +depth/2.
 * The script passes these radii as "diameter" (pre Blender 3.0 naming). */
static void mesh_add_cone(mesh_t* m, uint32_t segments, float radius1,
                          float radius2, float depth, mat4 matrix,
                          bool cap_ends, uint8_t material)
{
  segments                           = CLAMP(segments, 3u, CONE_MAX_SEGMENTS);
  uint32_t bottom[CONE_MAX_SEGMENTS] = {0};
  uint32_t top[CONE_MAX_SEGMENTS]    = {0};
  for (uint32_t i = 0; i < segments; ++i) {
    const float a = (float)i * 2.0f * GLM_PIf / (float)segments;
    const float s = sinf(a), c = cosf(a);
    vec3 p;
    if (radius1 > 0.0f || i == 0) {
      glm_mat4_mulv3(matrix, (vec3){s * radius1, c * radius1, -0.5f * depth},
                     1.0f, p);
      bottom[i] = mesh_add_vert(m, p);
    }
    else {
      bottom[i] = bottom[0]; /* pointed tip */
    }
    glm_mat4_mulv3(matrix, (vec3){s * radius2, c * radius2, 0.5f * depth}, 1.0f,
                   p);
    top[i] = mesh_add_vert(m, p);
  }
  for (uint32_t i = 0; i < segments; ++i) {
    const uint32_t j = (i + 1u) % segments;
    if (bottom[i] == bottom[j]) {
      const uint32_t tri[3] = {bottom[i], top[i], top[j]};
      mesh_add_face(m, tri, 3, material);
    }
    else {
      const uint32_t quad[4] = {bottom[i], top[i], top[j], bottom[j]};
      mesh_add_face(m, quad, 4, material);
    }
  }
  if (cap_ends) {
    uint32_t cap[CONE_MAX_SEGMENTS];
    for (uint32_t i = 0; i < segments; ++i) {
      cap[i] = top[segments - 1u - i];
    }
    mesh_add_face(m, cap, segments, material);
    if (radius1 > 0.0f) {
      mesh_add_face(m, bottom, segments, material);
    }
  }
}

/* Unit icosphere with 4 segments per icosahedron edge (subdivisions=3) */
static void ssg_init_icosphere(ssg_context_t* ssg)
{
  vec3 base[12];
  glm_vec3_copy((vec3){0.0f, 0.0f, -1.0f}, base[0]);
  glm_vec3_copy((vec3){0.0f, 0.0f, 1.0f}, base[11]);
  const float z = 1.0f / sqrtf(5.0f), r = 2.0f * z;
  for (uint32_t k = 0; k < 5; ++k) {
    const float lower = glm_rad(-36.0f - 72.0f * (float)k);
    const float upper = glm_rad(-72.0f - 72.0f * (float)k);
    glm_vec3_copy((vec3){r * cosf(lower), r * sinf(lower), -z}, base[1 + k]);
    glm_vec3_copy((vec3){r * cosf(upper), r * sinf(upper), z}, base[6 + k]);
  }
  uint8_t faces[20][3];
  for (uint32_t k = 0; k < 5; ++k) {
    const uint8_t l0 = (uint8_t)(1 + k), l1 = (uint8_t)(1 + (k + 1) % 5);
    const uint8_t u0 = (uint8_t)(6 + k), u1 = (uint8_t)(6 + (k + 1) % 5);
    memcpy(faces[4 * k + 0], (uint8_t[3]){0, l1, l0}, 3);
    memcpy(faces[4 * k + 1], (uint8_t[3]){l0, l1, u0}, 3);
    memcpy(faces[4 * k + 2], (uint8_t[3]){u0, l1, u1}, 3);
    memcpy(faces[4 * k + 3], (uint8_t[3]){u0, u1, 11}, 3);
  }

  uint32_t vert_count = 0, tri_count = 0;
  for (uint32_t f = 0; f < 20; ++f) {
    uint16_t grid[5][5];
    for (uint32_t i = 0; i <= 4; ++i) {
      for (uint32_t j = 0; i + j <= 4; ++j) {
        vec3 p = GLM_VEC3_ZERO_INIT;
        glm_vec3_muladds(base[faces[f][0]], (float)(4 - i - j), p);
        glm_vec3_muladds(base[faces[f][1]], (float)i, p);
        glm_vec3_muladds(base[faces[f][2]], (float)j, p);
        glm_vec3_normalize(p);
        uint32_t v = 0;
        while (v < vert_count
               && glm_vec3_distance2(ssg->ico_verts[v], p) > 1e-6f) {
          ++v;
        }
        if (v == vert_count && vert_count < ICO_VERTEX_COUNT) {
          glm_vec3_copy(p, ssg->ico_verts[vert_count++]);
        }
        grid[i][j] = (uint16_t)v;
      }
    }
    for (uint32_t i = 0; i < 4; ++i) {
      for (uint32_t j = 0; i + j < 4; ++j) {
        uint16_t* t = ssg->ico_tris[tri_count++];
        t[0]        = grid[i][j];
        t[1]        = grid[i + 1][j];
        t[2]        = grid[i][j + 1];
        if (i + j < 3) {
          t    = ssg->ico_tris[tri_count++];
          t[0] = grid[i + 1][j];
          t[1] = grid[i + 1][j + 1];
          t[2] = grid[i][j + 1];
        }
      }
    }
  }
}

static void mesh_add_icosphere(ssg_context_t* ssg, float radius, mat4 matrix,
                               uint8_t material)
{
  mesh_t* m = &ssg->mesh;
  uint32_t verts[ICO_VERTEX_COUNT];
  for (uint32_t v = 0; v < ICO_VERTEX_COUNT; ++v) {
    vec3 p;
    glm_vec3_scale(ssg->ico_verts[v], radius, p);
    glm_mat4_mulv3(matrix, p, 1.0f, p);
    verts[v] = mesh_add_vert(m, p);
  }
  for (uint32_t t = 0; t < ICO_TRIANGLE_COUNT; ++t) {
    const uint32_t tri[3]
      = {verts[ssg->ico_tris[t][0]], verts[ssg->ico_tris[t][1]],
         verts[ssg->ico_tris[t][2]]};
    mesh_add_face(m, tri, 3, material);
  }
}

/* -------------------------------------------------------------------------- *
 * Spaceship generator, port of spaceship_generator.py
 * -------------------------------------------------------------------------- */

static void ssg_snapshot_faces(ssg_context_t* ssg)
{
  ssg->snapshot.count = 0;
  for (uint32_t f = 0; f < ssg->mesh.face_count; ++f) {
    if (ssg->mesh.faces[f].alive) {
      face_list_push(&ssg->snapshot, mesh_ref(&ssg->mesh, f));
    }
  }
}

static face_ref_t ssg_ribbed_extrude(mesh_t* m, face_ref_t face,
                                     double distance, int32_t ribs,
                                     float rib_scale)
{
  const double per_rib = distance / (double)ribs;
  const float inv      = 1.0f / rib_scale;
  for (int32_t i = 0; i < ribs; ++i) {
    face = mesh_extrude_face(m, face.index, per_rib * 0.25);
    face = mesh_extrude_face(m, face.index, 0.0);
    mesh_scale_face(m, face.index, rib_scale, rib_scale, rib_scale);
    face = mesh_extrude_face(m, face.index, per_rib * 0.5);
    face = mesh_extrude_face(m, face.index, 0.0);
    mesh_scale_face(m, face.index, inv, inv, inv);
    face = mesh_extrude_face(m, face.index, per_rib * 0.25);
  }
  return face;
}

/* Extrude out the hull along the X axis with semi-random perturbations */
static void ssg_build_hull(ssg_context_t* ssg, const ship_params_t* params,
                           float scale_z)
{
  mesh_t* m      = &ssg->mesh;
  mt19937_t* rng = &ssg->rng;
  ssg_snapshot_faces(ssg);
  for (uint32_t s = 0; s < ssg->snapshot.count && !m->out_of_memory; ++s) {
    face_ref_t face = ssg->snapshot.data[s];
    vec3 normal;
    mesh_face_normal(m, face.index, normal);
    if (fabsf(normal[0]) <= 0.5f) {
      continue;
    }
    const double length = py_uniform(rng, 0.3, 1.0);
    const int32_t segments
      = py_randrange(rng, params->hull_segments_min, params->hull_segments_max);
    for (int32_t i = 0; i < segments; ++i) {
      const bool is_last = i == segments - 1;
      if (py_random(rng) > 0.1) {
        face = mesh_extrude_face(m, face.index, length);
        if (py_random(rng) > 0.75) {
          face = mesh_extrude_face(m, face.index, length * 0.25);
        }
        if (py_random(rng) > 0.5) {
          double sy = py_uniform(rng, 1.2, 1.5);
          double sz = py_uniform(rng, 1.2, 1.5);
          if (is_last || py_random(rng) > 0.5) {
            sy = 1.0 / sy;
            sz = 1.0 / sz;
          }
          mesh_scale_face(m, face.index, 1.0f, (float)sy, (float)sz);
        }
        if (py_random(rng) > 0.5) {
          const double amount = py_uniform(rng, 0.1, 0.4);
          float z             = (float)(amount * (double)scale_z * length);
          if (py_random(rng) > 0.5) {
            z = -z;
          }
          mesh_translate_face(m, face.index, (vec3){0.0f, 0.0f, z});
        }
        if (py_random(rng) > 0.5) {
          float angle = 5.0f;
          if (py_random(rng) > 0.5) {
            angle = -angle;
          }
          mesh_rotate_face_y(m, face.index, glm_rad(angle));
        }
      }
      else {
        const double rib_scale = py_uniform(rng, 0.75, 0.95);
        const int32_t ribs     = py_randint(rng, 2, 4);
        face = ssg_ribbed_extrude(m, face, length, ribs, (float)rib_scale);
      }
    }
  }
}

/* Large asymmetrical sections of the hull that stick out */
static void ssg_build_asymmetry(ssg_context_t* ssg, const ship_params_t* params)
{
  mesh_t* m      = &ssg->mesh;
  mt19937_t* rng = &ssg->rng;
  ssg_snapshot_faces(ssg);
  for (uint32_t s = 0; s < ssg->snapshot.count && !m->out_of_memory; ++s) {
    face_ref_t face = ssg->snapshot.data[s];
    if (mesh_face_aspect_ratio(m, face.index) > 4.0) {
      continue;
    }
    if (py_random(rng) > 0.85) {
      const double length = py_uniform(rng, 0.1, 0.4);
      const int32_t count = py_randrange(rng, params->asymmetry_segments_min,
                                         params->asymmetry_segments_max);
      for (int32_t i = 0; i < count; ++i) {
        face = mesh_extrude_face(m, face.index, length);
        if (py_random(rng) > 0.25) {
          const float scale = (float)(1.0 / py_uniform(rng, 1.1, 1.5));
          mesh_scale_face(m, face.index, scale, scale, scale);
        }
      }
    }
  }
}

/* get_face_width_and_height() */
static void ssg_face_size(const mesh_t* m, uint32_t face, float* width,
                          float* height)
{
  if (m->faces[face].loop_count < 4) {
    *width = *height = -1.0f;
    return;
  }
  *width  = mesh_edge_length(m, face, 0);
  *height = mesh_edge_length(m, face, 1);
}

/* Grid position (h, v) on a quad face, as used by the detail generators */
static void ssg_face_grid_point(vec3 corners[4], int32_t h, int32_t h_steps,
                                int32_t v, int32_t v_steps, vec3 out)
{
  vec3 top, bottom;
  const float th = (float)(h + 1) / (float)(h_steps + 1);
  glm_vec3_lerp(corners[0], corners[1], th, top);
  glm_vec3_lerp(corners[3], corners[2], th, bottom);
  glm_vec3_lerp(top, bottom, (float)(v + 1) / (float)(v_steps + 1), out);
}

static void ssg_face_corners(const mesh_t* m, uint32_t face, vec3 corners[4])
{
  const uint32_t* l = mesh_face_loops(m, face);
  for (uint32_t i = 0; i < 4; ++i) {
    glm_vec3_copy(m->verts[l[i]], corners[i]);
  }
}

/* Face matrix placed at center + normal * offset */
static void ssg_offset_face_matrix(const mesh_t* m, uint32_t face,
                                   const vec3 origin, float offset, mat4 out)
{
  vec3 normal, pos;
  mesh_face_normal(m, face, normal);
  glm_vec3_copy((float*)origin, pos);
  glm_vec3_muladds(normal, offset, pos);
  mesh_face_matrix(m, face, pos, out);
}

/* Exhaust: split the face into a grid, extrude each cell out and back in */
static void ssg_add_exhaust(ssg_context_t* ssg, uint32_t face)
{
  mesh_t* m          = &ssg->mesh;
  mt19937_t* rng     = &ssg->rng;
  int32_t upper      = (int32_t)(4.0 - mesh_face_aspect_ratio(m, face));
  upper              = (upper > 1) ? upper : 1;
  const int32_t cuts = py_randint(rng, 1, upper);
  mesh_subdivide_face(m, face, (uint32_t)cuts, 0.02f, &ssg->geom);

  const double length     = py_uniform(rng, 0.1, 0.2);
  const float scale_outer = (float)(1.0 / py_uniform(rng, 1.3, 1.6));
  const float scale_inner = (float)(1.0 / py_uniform(rng, 1.05, 1.1));
  for (uint32_t i = 0; i < ssg->geom.count && !m->out_of_memory; ++i) {
    face_ref_t cell = ssg->geom.data[i];
    if (!mesh_ref_valid(m, cell) || !mesh_face_is_rear(m, cell.index)) {
      continue;
    }
    m->faces[cell.index].material = MATERIAL_HULL_DARK;
    cell                          = mesh_extrude_face(m, cell.index, length);
    mesh_scale_face(m, cell.index, scale_outer, scale_outer, scale_outer);
    cell = mesh_extrude_face(m, cell.index, -length * 0.9);
    m->faces[cell.index].material = MATERIAL_EXHAUST_BURN;
    mesh_scale_face(m, cell.index, scale_inner, scale_inner, scale_inner);
  }
}

/* Split the face into a grid and extrude each cell (and the neighbours that the
 * subdivision touched, as the original script does) */
static void ssg_add_grid(ssg_context_t* ssg, uint32_t face)
{
  mesh_t* m          = &ssg->mesh;
  mt19937_t* rng     = &ssg->rng;
  const int32_t cuts = py_randint(rng, 2, 4);
  mesh_subdivide_face(m, face, (uint32_t)cuts, 0.02f, &ssg->geom);
  const double length = py_uniform(rng, 0.025, 0.15);
  for (uint32_t i = 0; i < ssg->geom.count && !m->out_of_memory; ++i) {
    const face_ref_t cell = ssg->geom.data[i];
    if (!mesh_ref_valid(m, cell)) {
      continue;
    }
    const uint8_t material
      = (py_random(rng) > 0.5) ? MATERIAL_HULL_LIGHTS : MATERIAL_HULL;
    const face_ref_t cap = mesh_extrude_face(m, cell.index, length);
    vec3 normal;
    mesh_face_normal(m, cap.index, normal);
    if (fabsf(normal[2]) < 0.707f) { /* side face */
      m->faces[cap.index].material = material;
    }
    mesh_scale_face(m, cap.index, 0.8f, 0.8f, 0.8f);
  }
}

/* Cylinders in a grid pattern, lying on the face */
static void ssg_add_cylinders(ssg_context_t* ssg, uint32_t face)
{
  mesh_t* m      = &ssg->mesh;
  mt19937_t* rng = &ssg->rng;
  if (m->faces[face].loop_count < 4) {
    return;
  }
  const int32_t h_steps  = py_randint(rng, 1, 3);
  const int32_t v_steps  = py_randint(rng, 1, 3);
  const int32_t segments = py_randint(rng, 6, 12);
  float width, height;
  ssg_face_size(m, face, &width, &height);
  const float depth
    = 1.3f * MIN(width / (float)(h_steps + 2), height / (float)(v_steps + 2));
  const float size = depth * 0.5f;
  vec3 corners[4];
  ssg_face_corners(m, face, corners);
  for (int32_t h = 0; h < h_steps; ++h) {
    for (int32_t v = 0; v < v_steps; ++v) {
      vec3 pos;
      ssg_face_grid_point(corners, h, h_steps, v, v_steps, pos);
      mat4 matrix, rotation, combined;
      mesh_face_matrix(m, face, pos, matrix);
      glm_rotate_make(rotation, GLM_PI_2f, (vec3){1.0f, 0.0f, 0.0f});
      glm_mat4_mul(matrix, rotation, combined);
      mesh_add_cone(m, (uint32_t)segments, size, size, depth, combined, true,
                    MATERIAL_HULL);
    }
  }
}

/* combined = base * translate(offset) */
static void ssg_translated(mat4 base, float x, float y, float z, mat4 combined)
{
  glm_mat4_copy(base, combined);
  glm_translate(combined, (vec3){x, y, z});
}

/* Weapon turrets with random orientation */
static void ssg_add_weapons(ssg_context_t* ssg, uint32_t face)
{
  mesh_t* m      = &ssg->mesh;
  mt19937_t* rng = &ssg->rng;
  if (m->faces[face].loop_count < 4) {
    return;
  }
  const int32_t h_steps = py_randint(rng, 1, 2);
  const int32_t v_steps = py_randint(rng, 1, 2);
  float width, height;
  ssg_face_size(m, face, &width, &height);
  const float size
    = 0.5f * MIN(width / (float)(h_steps + 2), height / (float)(v_steps + 2));
  const float depth = size * 0.2f;
  vec3 corners[4];
  ssg_face_corners(m, face, corners);
  for (int32_t h = 0; h < h_steps; ++h) {
    for (int32_t v = 0; v < v_steps; ++v) {
      vec3 pos;
      ssg_face_grid_point(corners, h, h_steps, v, v_steps, pos);
      mat4 base, matrix, part, house;
      ssg_offset_face_matrix(m, face, pos, depth * 0.5f, base);
      glm_mat4_copy(base, matrix);
      glm_rotate_z(matrix, glm_rad((float)py_uniform(rng, 0.0, 90.0)), matrix);

      /* Turret foundation */
      mesh_add_cone(m, 16, size * 0.9f, size, depth, matrix, true,
                    MATERIAL_HULL);
      /* Left and right guards */
      mat4 guard;
      glm_mat4_copy(matrix, guard);
      glm_rotate_y(guard, GLM_PI_2f, guard);
      ssg_translated(guard, 0.0f, 0.0f, size * 0.6f, part);
      mesh_add_cone(m, 16, size * 0.6f, size * 0.5f, depth * 2.0f, part, true,
                    MATERIAL_HULL);
      ssg_translated(guard, 0.0f, 0.0f, size * -0.6f, part);
      mesh_add_cone(m, 16, size * 0.5f, size * 0.6f, depth * 2.0f, part, true,
                    MATERIAL_HULL);
      /* Housing */
      glm_mat4_copy(matrix, part);
      glm_rotate_x(part, glm_rad((float)py_uniform(rng, 0.0, 45.0)), part);
      ssg_translated(part, 0.0f, size * -0.4f, 0.0f, house);
      mesh_add_cone(m, 8, size * 0.4f, size * 0.4f, depth * 5.0f, house, true,
                    MATERIAL_HULL);
      /* Barrels L + R */
      for (int32_t b = 0; b < 2; ++b) {
        ssg_translated(house, size * (b ? -0.2f : 0.2f), 0.0f, -size, part);
        mesh_add_cone(m, 8, size * 0.1f, size * 0.1f, depth * 6.0f, part, true,
                      MATERIAL_HULL);
      }
    }
  }
}

/* A sphere partially inset into the surface */
static void ssg_add_sphere(ssg_context_t* ssg, uint32_t face)
{
  mesh_t* m      = &ssg->mesh;
  mt19937_t* rng = &ssg->rng;
  float width, height;
  ssg_face_size(m, face, &width, &height);
  const float size  = (float)py_uniform(rng, 0.4, 1.0) * MIN(width, height);
  const float inset = (float)py_uniform(rng, 0.0, (double)size * 0.5);
  vec3 center;
  mesh_face_center_bounds(m, face, center);
  mat4 matrix;
  ssg_offset_face_matrix(m, face, center, -inset, matrix);
  mesh_add_icosphere(ssg, size, matrix, MATERIAL_HULL);
}

/* Pointy antennas */
static void ssg_add_antennas(ssg_context_t* ssg, uint32_t face)
{
  mesh_t* m      = &ssg->mesh;
  mt19937_t* rng = &ssg->rng;
  if (m->faces[face].loop_count < 4) {
    return;
  }
  const int32_t h_steps = py_randint(rng, 4, 10);
  const int32_t v_steps = py_randint(rng, 4, 10);
  vec3 corners[4];
  ssg_face_corners(m, face, corners);
  for (int32_t h = 0; h < h_steps; ++h) {
    for (int32_t v = 0; v < v_steps; ++v) {
      if (py_random(rng) <= 0.9) {
        continue;
      }
      vec3 pos;
      ssg_face_grid_point(corners, h, h_steps, v, v_steps, pos);
      const float face_size   = sqrtf(mesh_face_area(m, face));
      const float depth       = (float)py_uniform(rng, 0.1, 1.5) * face_size;
      const float depth_short = depth * (float)py_uniform(rng, 0.02, 0.15);
      const float diameter    = (float)py_uniform(rng, 0.005, 0.05);
      const uint8_t material
        = (py_random(rng) > 0.5) ? MATERIAL_HULL : MATERIAL_HULL_DARK;
      const uint32_t segments = (uint32_t)py_uniform(rng, 3.0, 6.0);

      mat4 matrix;
      ssg_offset_face_matrix(m, face, pos, depth * 0.5f, matrix); /* spire */
      mesh_add_cone(m, segments, 0.0f, diameter, depth, matrix, false,
                    material);
      const float r1 = diameter * (float)py_uniform(rng, 1.0, 1.5);
      const float r2 = diameter * (float)py_uniform(rng, 1.5, 2.0);
      ssg_offset_face_matrix(m, face, pos, depth_short * 0.45f, matrix);
      mesh_add_cone(m, segments, r1, r2, depth_short, matrix, true, material);
    }
  }
}

/* Glowing "landing pad" disc */
static void ssg_add_disc(ssg_context_t* ssg, uint32_t face)
{
  mesh_t* m = &ssg->mesh;
  float width, height;
  ssg_face_size(m, face, &width, &height);
  const float depth = 0.125f * MIN(width, height);
  vec3 center;
  mesh_face_center_bounds(m, face, center);
  mat4 matrix;
  ssg_offset_face_matrix(m, face, center, depth * 0.5f, matrix);
  mesh_add_cone(m, 32, depth * 3.0f, depth * 4.0f, depth, matrix, true,
                MATERIAL_HULL);
  mesh_face_center_bounds(m, face, center);
  ssg_offset_face_matrix(m, face, center, depth * 1.05f, matrix);
  mesh_add_cone(m, 32, depth * 1.25f, depth * 2.25f, 0.0f, matrix, false,
                MATERIAL_GLOW_DISC);
}

/* Categorize faces by orientation, then generate details on them */
static void ssg_build_details(ssg_context_t* ssg)
{
  mesh_t* m      = &ssg->mesh;
  mt19937_t* rng = &ssg->rng;
  for (uint32_t c = 0; c < DETAIL_COUNT; ++c) {
    ssg->categories[c].count = 0;
  }
#define CATEGORIZE(category) face_list_push(&ssg->categories[category], face)

  ssg_snapshot_faces(ssg);
  for (uint32_t s = 0; s < ssg->snapshot.count; ++s) {
    const face_ref_t face = ssg->snapshot.data[s];
    if (mesh_face_aspect_ratio(m, face.index) > 3.0) {
      continue;
    }
    const double val = py_random(rng);
    vec3 normal, center;
    mesh_face_normal(m, face.index, normal);
    mesh_face_center_bounds(m, face.index, center);
    uint8_t* material = &m->faces[face.index].material;
    if (normal[0] < -0.95f) { /* rear face */
      if (!ssg->categories[DETAIL_ENGINE].count || val > 0.75) {
        CATEGORIZE(DETAIL_ENGINE);
      }
      else if (val > 0.5) {
        CATEGORIZE(DETAIL_CYLINDER);
      }
      else if (val > 0.25) {
        CATEGORIZE(DETAIL_GRID);
      }
      else {
        *material = MATERIAL_HULL_LIGHTS;
      }
    }
    else if (normal[0] > 0.9f) { /* front face */
      if (glm_vec3_dot(normal, center) > 0.0f && val > 0.7) {
        CATEGORIZE(DETAIL_ANTENNA);
        *material = MATERIAL_HULL_LIGHTS;
      }
      else if (val > 0.4) {
        CATEGORIZE(DETAIL_GRID);
      }
      else {
        *material = MATERIAL_HULL_LIGHTS;
      }
    }
    else if (normal[2] > 0.9f) { /* top face */
      if (glm_vec3_dot(normal, center) > 0.0f && val > 0.7) {
        CATEGORIZE(DETAIL_ANTENNA);
      }
      else if (val > 0.6) {
        CATEGORIZE(DETAIL_GRID);
      }
      else if (val > 0.3) {
        CATEGORIZE(DETAIL_CYLINDER);
      }
    }
    else if (normal[2] < -0.9f) { /* bottom face */
      if (val > 0.75) {
        CATEGORIZE(DETAIL_DISC);
      }
      else if (val > 0.5) {
        CATEGORIZE(DETAIL_GRID);
      }
      else if (val > 0.25) {
        CATEGORIZE(DETAIL_WEAPON);
      }
    }
    else if (fabsf(normal[1]) > 0.9f) { /* side face */
      if (!ssg->categories[DETAIL_WEAPON].count || val > 0.75) {
        CATEGORIZE(DETAIL_WEAPON);
      }
      else if (val > 0.6) {
        CATEGORIZE(DETAIL_GRID);
      }
      else if (val > 0.4) {
        CATEGORIZE(DETAIL_SPHERE);
      }
      else {
        *material = MATERIAL_HULL_LIGHTS;
      }
    }
  }
#undef CATEGORIZE

  static void (*const generators[DETAIL_COUNT])(ssg_context_t*, uint32_t) = {
    [DETAIL_ENGINE] = ssg_add_exhaust,     [DETAIL_GRID] = ssg_add_grid,
    [DETAIL_ANTENNA] = ssg_add_antennas,   [DETAIL_WEAPON] = ssg_add_weapons,
    [DETAIL_SPHERE] = ssg_add_sphere,      [DETAIL_DISC] = ssg_add_disc,
    [DETAIL_CYLINDER] = ssg_add_cylinders,
  };
  for (uint32_t c = 0; c < DETAIL_COUNT; ++c) {
    for (uint32_t i = 0; i < ssg->categories[c].count && !m->out_of_memory;
         ++i) {
      const face_ref_t face = ssg->categories[c].data[i];
      if (mesh_ref_valid(m, face)) {
        generators[c](ssg, face.index);
      }
    }
  }
}

/* colorsys.hls_to_rgb() */
static double hls_channel(double m1, double m2, double hue)
{
  hue -= floor(hue);
  if (hue < 1.0 / 6.0) {
    return m1 + (m2 - m1) * hue * 6.0;
  }
  if (hue < 0.5) {
    return m2;
  }
  if (hue < 2.0 / 3.0) {
    return m1 + (m2 - m1) * (2.0 / 3.0 - hue) * 6.0;
  }
  return m1;
}

static void hls_to_rgb(double h, double l, double s, vec3 rgb)
{
  if (s == 0.0) {
    glm_vec3_fill(rgb, (float)l);
    return;
  }
  const double m2 = (l <= 0.5) ? l * (1.0 + s) : l + s - l * s;
  const double m1 = 2.0 * l - m2;
  rgb[0]          = (float)hls_channel(m1, m2, h + 1.0 / 3.0);
  rgb[1]          = (float)hls_channel(m1, m2, h);
  rgb[2]          = (float)hls_channel(m1, m2, h - 1.0 / 3.0);
}

/* generate_spaceship() */
static void ssg_generate(ssg_context_t* ssg, const ship_params_t* params,
                         ship_appearance_t* appearance)
{
  mesh_t* m      = &ssg->mesh;
  mt19937_t* rng = &ssg->rng;
  mesh_reset(m);
  py_seed_string(rng, params->seed);

  /* A unit cube (bmesh.ops.create_cube) scaled randomly */
  vec3 scale;
  for (uint32_t k = 0; k < 3; ++k) {
    scale[k] = (float)py_uniform(rng, 0.75, 2.0);
  }
  for (uint32_t v = 0; v < 8; ++v) {
    mesh_add_vert(m, (vec3){((v & 4u) ? 0.5f : -0.5f) * scale[0],
                            ((v & 2u) ? 0.5f : -0.5f) * scale[1],
                            ((v & 1u) ? 0.5f : -0.5f) * scale[2]});
  }
  static const uint32_t cube_faces[6][4] = {
    {0, 1, 3, 2}, {2, 3, 7, 6}, {6, 7, 5, 4},
    {4, 5, 1, 0}, {2, 6, 4, 0}, {7, 3, 1, 5},
  };
  for (uint32_t f = 0; f < 6; ++f) {
    mesh_add_face(m, cube_faces[f], 4, MATERIAL_HULL);
  }

  ssg_build_hull(ssg, params, scale[2]);
  if (params->create_asymmetry_segments) {
    ssg_build_asymmetry(ssg, params);
  }
  if (params->create_face_detail) {
    ssg_build_details(ssg);
  }

  /* Apply horizontal / vertical symmetry sometimes */
  if (params->allow_horizontal_symmetry && py_random(rng) > 0.5) {
    mesh_symmetrize(m, 1, &ssg->snapshot);
  }
  if (params->allow_vertical_symmetry && py_random(rng) > 0.5) {
    mesh_symmetrize(m, 2, &ssg->snapshot);
  }
  mesh_center_on_surface_mass(m);

  appearance->bevel_width
    = params->apply_bevel ? (float)py_uniform(rng, 5.0, 20.0) : 0.0f;

  /* create_materials() */
  const double hull_hue        = py_random(rng);
  const double hull_lightness  = py_uniform(rng, 0.05, 0.5);
  const double hull_saturation = py_uniform(rng, 0.0, 0.25);
  hls_to_rgb(hull_hue, hull_lightness, hull_saturation, appearance->hull_color);
  const double glow_hue       = py_random(rng);
  const double glow_lightness = py_uniform(rng, 0.5, 1.0);
  hls_to_rgb(glow_hue, glow_lightness, 1.0, appearance->glow_color);
}

static void ssg_free(ssg_context_t* ssg)
{
  mesh_free(&ssg->mesh);
  free(ssg->geom.data);
  free(ssg->snapshot.data);
  for (uint32_t c = 0; c < DETAIL_COUNT; ++c) {
    free(ssg->categories[c].data);
  }
}

/* -------------------------------------------------------------------------- *
 * Render mesh: flat shaded triangles with the Bevel modifier applied
 *
 * The script uses a percent bevel with 2 segments and profile 0.25, for which
 * the profile's middle point is the midpoint of the chord, i.e. a flat chamfer:
 * every face is inset, every edge becomes a quad and every vertex a polygon.
 * -------------------------------------------------------------------------- */

#define NO_LOOP UINT32_MAX

static bool render_mesh_reserve(render_mesh_t* out, uint32_t vertices,
                                uint32_t indices)
{
  return grow_array((void**)&out->vertices, &out->vertex_capacity, vertices,
                    sizeof(ship_vertex_t))
         && u32_reserve(&out->indices, indices);
}

static void render_mesh_triangle(render_mesh_t* out, uint32_t a, uint32_t b,
                                 uint32_t c)
{
  uint32_t* i = out->indices.data + out->indices.count;
  i[0]        = a;
  i[1]        = b;
  i[2]        = c;
  out->indices.count += 3;
}

/* Inset position of a face corner for a percent width bevel */
static void bevel_corner(const vec3 v, const vec3 prev, const vec3 next,
                         const vec3 normal, bool prev_edge, bool next_edge,
                         float t, vec3 out)
{
  vec3 u, w, cross;
  glm_vec3_sub((float*)prev, (float*)v, u);
  glm_vec3_sub((float*)next, (float*)v, w);
  glm_vec3_copy((float*)v, out);
  glm_vec3_cross(u, w, cross);
  const float lu = glm_vec3_norm(u), lw = glm_vec3_norm(w);
  if (glm_vec3_norm(cross) < 0.1f * lu * lw) { /* (nearly) straight corner */
    if (prev_edge || next_edge) {
      vec3 inward;
      glm_vec3_cross((float*)normal, w, inward);
      glm_vec3_normalize(inward);
      glm_vec3_muladds(inward, t * MIN(lu, lw), out);
    }
    return;
  }
  /* Sliding along one edge insets from the other edge */
  if (next_edge) {
    glm_vec3_muladds(u, t, out);
  }
  if (prev_edge) {
    glm_vec3_muladds(w, t, out);
  }
}

static bool render_mesh_build(mesh_t* m, float bevel_percent,
                              bool assign_materials, render_mesh_t* out)
{
  out->vertex_count  = 0;
  out->indices.count = 0;
  out->radius        = 0.0f;

  uint32_t loop_count = 0;
  for (uint32_t f = 0; f < m->face_count; ++f) {
    loop_count += m->faces[f].alive ? m->faces[f].loop_count : 0u;
  }
  /* Faces (< 3 per loop), edge quads (3 per loop) and vertex caps */
  if (!u32_reserve(&out->work, loop_count * 6u)
      || !render_mesh_reserve(out, loop_count, loop_count * 12u)) {
    return false;
  }
  uint32_t* vert    = out->work.data;
  uint32_t* prev    = vert + loop_count;
  uint32_t* next    = prev + loop_count;
  uint32_t* twin    = next + loop_count;
  uint32_t* visited = twin + loop_count;
  uint32_t* ring    = visited + loop_count;

  /* Loop connectivity */
  uint32_t k = 0;
  for (uint32_t f = 0; f < m->face_count; ++f) {
    if (!m->faces[f].alive) {
      continue;
    }
    const uint32_t n = m->faces[f].loop_count;
    const uint8_t material
      = assign_materials ? m->faces[f].material : (uint8_t)MATERIAL_UNASSIGNED;
    for (uint32_t i = 0; i < n; ++i) {
      vert[k + i]                   = mesh_face_loops(m, f)[i];
      prev[k + i]                   = k + (i + n - 1u) % n;
      next[k + i]                   = k + (i + 1u) % n;
      out->vertices[k + i].material = material;
    }
    k += n;
  }

  const bool bevel = bevel_percent > 0.0f;
  if (bevel) {
    if (!edge_map_reset(&m->edge_map, loop_count)) {
      return false;
    }
    for (uint32_t l = 0; l < loop_count; ++l) {
      const uint64_t key = edge_key(vert[l], vert[next[l]]);
      const uint32_t at  = edge_map_find(&m->edge_map, key);
      if (!m->edge_map.keys[at]) {
        m->edge_map.keys[at]   = key;
        m->edge_map.values[at] = l;
      }
    }
    for (uint32_t l = 0; l < loop_count; ++l) {
      const uint32_t at
        = edge_map_find(&m->edge_map, edge_key(vert[next[l]], vert[l]));
      twin[l] = m->edge_map.keys[at] ? m->edge_map.values[at] : NO_LOOP;
    }
  }

  /* Face corners */
  const float t = bevel_percent / 100.0f;
  k             = 0;
  for (uint32_t f = 0; f < m->face_count; ++f) {
    if (!m->faces[f].alive) {
      continue;
    }
    const uint32_t n = m->faces[f].loop_count;
    vec3 normal;
    mesh_face_normal(m, f, normal);
    for (uint32_t i = 0; i < n; ++i) {
      const uint32_t l = k + i;
      vec3 p;
      if (bevel) {
        bevel_corner(m->verts[vert[l]], m->verts[vert[prev[l]]],
                     m->verts[vert[next[l]]], normal, twin[prev[l]] != NO_LOOP,
                     twin[l] != NO_LOOP, t, p);
      }
      else {
        glm_vec3_copy(m->verts[vert[l]], p);
      }
      memcpy(out->vertices[l].position, p, sizeof(vec3));
      out->radius = MAX(out->radius, glm_vec3_norm(p));
    }
    for (uint32_t i = 1; i + 1 < n; ++i) {
      render_mesh_triangle(out, k, k + i, k + i + 1u);
    }
    k += n;
  }
  out->vertex_count = loop_count;

  if (!bevel) {
    return true;
  }

  /* Edge strips; the first index (flat shading) takes the face's material */
  for (uint32_t l = 0; l < loop_count; ++l) {
    const uint32_t j = twin[l];
    if (j != NO_LOOP && l < j && twin[j] == l) {
      render_mesh_triangle(out, l, next[l], j);
      render_mesh_triangle(out, l, j, next[j]);
    }
  }

  /* Vertex caps: walk the closed fan of faces around each vertex */
  memset(visited, 0, (size_t)loop_count * sizeof(uint32_t));
  for (uint32_t start = 0; start < loop_count; ++start) {
    if (visited[start]) {
      continue;
    }
    uint32_t size = 0, l = start;
    bool closed = false;
    while (!visited[l]) {
      visited[l]            = 1;
      ring[size++]          = l;
      const uint32_t t_loop = twin[prev[l]];
      if (t_loop == NO_LOOP) {
        break;
      }
      if (t_loop == start) {
        closed = true;
        break;
      }
      l = t_loop;
    }
    for (uint32_t i = 1; closed && i + 1 < size; ++i) {
      render_mesh_triangle(out, ring[0], ring[i], ring[i + 1]);
    }
  }
  return true;
}

static void render_mesh_free(render_mesh_t* out)
{
  free(out->vertices);
  free(out->indices.data);
  free(out->work.data);
  memset(out, 0, sizeof(*out));
}

/* -------------------------------------------------------------------------- *
 * Small WebGPU helpers
 * -------------------------------------------------------------------------- */

static WGPUBuffer create_buffer(const wgpu_context_t* wgpu_context,
                                const char* label, uint64_t size,
                                WGPUBufferUsage usage)
{
  return wgpuDeviceCreateBuffer(wgpu_context->device,
                                &(WGPUBufferDescriptor){
                                  .label = {label, WGPU_STRLEN},
                                  .usage = usage,
                                  .size  = (size + 3u) & ~(uint64_t)3u,
                                });
}

static WGPUTexture create_texture(const wgpu_context_t* wgpu_context,
                                  const char* label, uint32_t width,
                                  uint32_t height, uint32_t layers,
                                  uint32_t mips, uint32_t samples,
                                  WGPUTextureFormat format,
                                  WGPUTextureUsage usage)
{
  return wgpuDeviceCreateTexture(wgpu_context->device,
                                 &(WGPUTextureDescriptor){
                                   .label         = {label, WGPU_STRLEN},
                                   .usage         = usage,
                                   .dimension     = WGPUTextureDimension_2D,
                                   .size          = {width, height, layers},
                                   .format        = format,
                                   .mipLevelCount = mips,
                                   .sampleCount   = samples,
                                 });
}

static WGPUTextureView create_view(WGPUTexture texture,
                                   WGPUTextureViewDimension dimension,
                                   uint32_t base_mip, uint32_t mips,
                                   uint32_t base_layer, uint32_t layers)
{
  return wgpuTextureCreateView(texture,
                               &(WGPUTextureViewDescriptor){
                                 .format        = wgpuTextureGetFormat(texture),
                                 .dimension     = dimension,
                                 .baseMipLevel  = base_mip,
                                 .mipLevelCount = mips,
                                 .baseArrayLayer  = base_layer,
                                 .arrayLayerCount = layers,
                                 .aspect          = WGPUTextureAspect_All,
                               });
}

static WGPUSampler create_sampler(const wgpu_context_t* wgpu_context,
                                  WGPUAddressMode address_mode,
                                  uint16_t anisotropy,
                                  WGPUCompareFunction compare)
{
  return wgpuDeviceCreateSampler(wgpu_context->device,
                                 &(WGPUSamplerDescriptor){
                                   .addressModeU  = address_mode,
                                   .addressModeV  = address_mode,
                                   .addressModeW  = address_mode,
                                   .magFilter     = WGPUFilterMode_Linear,
                                   .minFilter     = WGPUFilterMode_Linear,
                                   .mipmapFilter  = WGPUMipmapFilterMode_Linear,
                                   .lodMinClamp   = 0.0f,
                                   .lodMaxClamp   = 32.0f,
                                   .compare       = compare,
                                   .maxAnisotropy = anisotropy,
                                 });
}

/* Builds a shader module from up to four WGSL source chunks. */
static WGPUShaderModule create_shader(const wgpu_context_t* wgpu_context,
                                      const char* const* parts, uint32_t count)
{
  size_t length = 1;
  for (uint32_t i = 0; i < count; ++i) {
    length += strlen(parts[i]) + 1;
  }
  char* source = (char*)malloc(length);
  if (!source) {
    return 0;
  }
  char* end = source;
  for (uint32_t i = 0; i < count; ++i) {
    const size_t n = strlen(parts[i]);
    memcpy(end, parts[i], n);
    end += n;
    *end++ = '\n';
  }
  *end = '\0';
  WGPUShaderModule shader
    = wgpu_create_shader_module(wgpu_context->device, source);
  free(source);
  return shader;
}

static WGPURenderPipeline create_fullscreen_pipeline(
  const wgpu_context_t* wgpu_context, const char* label,
  WGPUPipelineLayout layout, WGPUShaderModule vertex_module,
  const char* vertex_entry, WGPUShaderModule fragment_module,
  const char* fragment_entry, const WGPUVertexBufferLayout* vertex_layout,
  WGPUPrimitiveTopology topology, WGPUTextureFormat format,
  const WGPUBlendState* blend, uint32_t samples)
{
  WGPUColorTargetState target = {
    .format    = format,
    .blend     = blend,
    .writeMask = WGPUColorWriteMask_All,
  };
  WGPUFragmentState fragment = {
    .module      = fragment_module,
    .entryPoint  = {fragment_entry, WGPU_STRLEN},
    .targetCount = 1,
    .targets     = &target,
  };
  return wgpuDeviceCreateRenderPipeline(
    wgpu_context->device,
    &(WGPURenderPipelineDescriptor){
      .label  = {label, WGPU_STRLEN},
      .layout = layout,
      .vertex = {
        .module      = vertex_module,
        .entryPoint  = {vertex_entry, WGPU_STRLEN},
        .bufferCount = vertex_layout ? 1u : 0u,
        .buffers     = vertex_layout,
      },
      .primitive   = {.topology = topology, .cullMode = WGPUCullMode_None},
      .multisample = {.count = samples, .mask = 0xFFFFFFFF},
      .fragment    = &fragment,
    });
}

static WGPUBindGroup create_bind_group(const wgpu_context_t* wgpu_context,
                                       WGPUBindGroupLayout layout,
                                       const WGPUBindGroupEntry* entries,
                                       uint32_t count)
{
  return wgpuDeviceCreateBindGroup(wgpu_context->device,
                                   &(WGPUBindGroupDescriptor){
                                     .layout     = layout,
                                     .entryCount = count,
                                     .entries    = entries,
                                   });
}

static WGPURenderPassEncoder
begin_color_pass(WGPUCommandEncoder encoder, WGPUTextureView view,
                 WGPUTextureView resolve, WGPULoadOp load_op,
                 WGPUStoreOp store_op, double clear_alpha)
{
  WGPURenderPassColorAttachment attachment = {
    .view          = view,
    .resolveTarget = resolve,
    .depthSlice    = WGPU_DEPTH_SLICE_UNDEFINED,
    .loadOp        = load_op,
    .storeOp       = store_op,
    .clearValue    = {0.0, 0.0, 0.0, clear_alpha},
  };
  return wgpuCommandEncoderBeginRenderPass(encoder,
                                           &(WGPURenderPassDescriptor){
                                             .colorAttachmentCount = 1,
                                             .colorAttachments = &attachment,
                                           });
}

static void submit_encoder(const wgpu_context_t* wgpu_context,
                           WGPUCommandEncoder encoder)
{
  WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, NULL);
  wgpuQueueSubmit(wgpu_context->queue, 1, &commands);
  wgpuCommandBufferRelease(commands);
  wgpuCommandEncoderRelease(encoder);
}

/* -------------------------------------------------------------------------- *
 * Space scene parameters, port of space-3d.js render()
 * -------------------------------------------------------------------------- */

/* Camera basis of each cube face, in space-3d's front, back, left, right, top,
 * bottom order (also the layer order of the sky texture). */
static const sky_face_uniform_t sky_faces[SKY_FACE_COUNT] = {
  {{0, 0, -1, 0}, {1, 0, 0, 0}, {0, 1, 0, 0}, {0}},
  {{0, 0, 1, 0}, {-1, 0, 0, 0}, {0, 1, 0, 0}, {0}},
  {{-1, 0, 0, 0}, {0, 0, -1, 0}, {0, 1, 0, 0}, {0}},
  {{1, 0, 0, 0}, {0, 0, 1, 0}, {0, 1, 0, 0}, {0}},
  {{0, 1, 0, 0}, {1, 0, 0, 0}, {0, 0, 1, 0}, {0}},
  {{0, -1, 0, 0}, {1, 0, 0, 0}, {0, 0, -1, 0}, {0}},
};

/* randomRotation(): rotateX, rotateY, rotateZ by random angles */
static void space_random_rotation(mt19937_t* rng, mat4 out)
{
  const float a = (float)(jsmt_random(rng) * GLM_PI * 2.0);
  const float b = (float)(jsmt_random(rng) * GLM_PI * 2.0);
  const float c = (float)(jsmt_random(rng) * GLM_PI * 2.0);
  glm_mat4_identity(out);
  glm_rotate_x(out, a, out);
  glm_rotate_y(out, b, out);
  glm_rotate_z(out, c, out);
}

static void space_random_vec3(mt19937_t* rng, vec3 out)
{
  mat4 rotation;
  space_random_rotation(rng, rotation);
  glm_mat4_mulv3(rotation, (vec3){0.0f, 0.0f, 1.0f}, 1.0f, out);
  glm_vec3_normalize(out);
}

static void space_generate_params(void)
{
  static mt19937_t rng;
  const uint32_t hash = space_hashcode(state.space.seed);

  /* Point stars: the models accumulate (model = rotation * model) */
  jsmt_seed(&rng, hash + 1000u);
  state.sky.point_set_count = 0;
  mat4 model                = GLM_MAT4_IDENTITY_INIT;
  while (state.space.point_stars
         && state.sky.point_set_count < SKY_MAX_POINT_SETS) {
    mat4 rotation;
    space_random_rotation(&rng, rotation);
    glm_mat4_mul(rotation, model, model);
    glm_mat4_copy(model, state.sky.point_models[state.sky.point_set_count++]);
    if (jsmt_random(&rng) < 0.2) {
      break;
    }
  }

  /* Bright stars */
  jsmt_seed(&rng, hash + 3000u);
  state.sky.star_count = 0;
  while (state.space.stars && state.sky.star_count < SKY_MAX_STARS) {
    float* star = state.sky.stars[state.sky.star_count++];
    space_random_vec3(&rng, star);
    star[3] = (float)(jsmt_random(&rng) * 1048576.0 + 1048576.0);
    if (jsmt_random(&rng) < 0.01) {
      break;
    }
  }

  /* Nebulae */
  jsmt_seed(&rng, hash + 2000u);
  state.sky.nebula_count = 0;
  while (state.space.nebulae && state.sky.nebula_count < SKY_MAX_NEBULAE) {
    sky_draw_uniform_t* n = &state.sky.nebulae[state.sky.nebula_count++];
    memset(n, 0, sizeof(*n));
    n->p0[3] = (float)(jsmt_random(&rng) * 0.5 + 0.25); /* scale */
    for (uint32_t i = 0; i < 3; ++i) {
      n->p0[i] = (float)jsmt_random(&rng); /* color */
    }
    n->p1[3] = (float)(jsmt_random(&rng) * 0.2 + 0.9); /* intensity */
    n->p2[0] = (float)(jsmt_random(&rng) * 3.0 + 3.0); /* falloff */
    for (uint32_t i = 0; i < 3; ++i) {
      n->p1[i] = (float)(jsmt_random(&rng) * 2000.0 - 1000.0); /* offset */
    }
    if (jsmt_random(&rng) < 0.5) {
      break;
    }
  }

  /* Sun */
  jsmt_seed(&rng, hash + 4000u);
  state.sky.has_sun = state.space.sun;
  memset(&state.sky.sun, 0, sizeof(state.sky.sun));
  if (state.space.sun) {
    space_random_vec3(&rng, state.sky.sun.p0);
    for (uint32_t i = 0; i < 3; ++i) {
      state.sky.sun.p1[i] = (float)jsmt_random(&rng);
    }
    state.sky.sun.p0[3] = (float)(jsmt_random(&rng) * 0.0001 + 0.0001);
    state.sky.sun.p1[3] = (float)(jsmt_random(&rng) * 16.0 + 8.0);
    glm_vec3_copy(state.sky.sun.p0, state.sky.sun_dir);
    glm_vec3_copy(state.sky.sun.p1, state.sky.sun_color);
  }
}

/* Point stars: brightness from the "best seed ever" generator. space-3d places
 * them with Math.random(), so the positions are different on every page load;
 * here a fixed seed gives the same uniform distribution on every run. */
static void init_point_star_buffer(wgpu_context_t* wgpu_context)
{
  const size_t size = SKY_POINT_STAR_COUNT * sizeof(vec4);
  vec4* stars       = (vec4*)malloc(size);
  if (!stars) {
    return;
  }
  static mt19937_t brightness, positions;
  jsmt_seed(&brightness, space_hashcode("best seed ever") + 5000u);
  py_seed_string(&positions, "best seed ever");
  for (uint32_t i = 0; i < SKY_POINT_STAR_COUNT; ++i) {
    /* glm.vec3.random() */
    const double r       = py_random(&positions) * 2.0 * GLM_PI;
    const double z       = py_random(&positions) * 2.0 - 1.0;
    const double z_scale = sqrt(1.0 - z * z);
    const double c       = jsmt_random(&brightness);
    stars[i][0]          = (float)(cos(r) * z_scale);
    stars[i][1]          = (float)(sin(r) * z_scale);
    stars[i][2]          = (float)z;
    stars[i][3]          = (float)(c * c * c * c);
  }
  state.sky.point_star_buffer
    = create_buffer(wgpu_context, "Sky - Point stars", size,
                    WGPUBufferUsage_Vertex | WGPUBufferUsage_CopyDst);
  wgpuQueueWriteBuffer(wgpu_context->queue, state.sky.point_star_buffer, 0,
                       stars, size);
  free(stars);
}

/* -------------------------------------------------------------------------- *
 * Skybox rendering on the GPU
 * -------------------------------------------------------------------------- */

static void init_sky_pipelines(wgpu_context_t* wgpu_context)
{
  WGPUBindGroupLayoutEntry entries[2] = {
    {
      .binding    = 0,
      .visibility = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment,
      .buffer     = {
        .type             = WGPUBufferBindingType_Uniform,
        .hasDynamicOffset = true,
        .minBindingSize   = sizeof(sky_face_uniform_t),
      },
    },
    {
      .binding    = 1,
      .visibility = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment,
      .buffer     = {
        .type             = WGPUBufferBindingType_Uniform,
        .hasDynamicOffset = true,
        .minBindingSize   = sizeof(sky_draw_uniform_t),
      },
    },
  };
  state.sky.bind_group_layout = wgpuDeviceCreateBindGroupLayout(
    wgpu_context->device, &(WGPUBindGroupLayoutDescriptor){
                            .label      = STRVIEW("Sky - Bind group layout"),
                            .entryCount = 2,
                            .entries    = entries,
                          });

  state.sky.uniform_buffer = create_buffer(
    wgpu_context, "Sky - Uniforms", SKY_UNIFORM_SLOTS * SKY_UNIFORM_ALIGN,
    WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
  WGPUBindGroupEntry group_entries[2] = {
    {.binding = 0,
     .buffer  = state.sky.uniform_buffer,
     .size    = sizeof(sky_face_uniform_t)},
    {.binding = 1,
     .buffer  = state.sky.uniform_buffer,
     .size    = sizeof(sky_draw_uniform_t)},
  };
  state.sky.bind_group = create_bind_group(
    wgpu_context, state.sky.bind_group_layout, group_entries, 2);
  state.sky.star_buffer
    = create_buffer(wgpu_context, "Sky - Stars", sizeof(state.sky.stars),
                    WGPUBufferUsage_Vertex | WGPUBufferUsage_CopyDst);

  WGPUPipelineLayout layout = wgpuDeviceCreatePipelineLayout(
    wgpu_context->device, &(WGPUPipelineLayoutDescriptor){
                            .bindGroupLayoutCount = 1,
                            .bindGroupLayouts = &state.sky.bind_group_layout,
                          });
  /* gl.blendFuncSeparate(SRC_ALPHA, ONE_MINUS_SRC_ALPHA, ZERO, ONE) */
  const WGPUBlendState blend = {
    .color = {
      .operation = WGPUBlendOperation_Add,
      .srcFactor = WGPUBlendFactor_SrcAlpha,
      .dstFactor = WGPUBlendFactor_OneMinusSrcAlpha,
    },
    .alpha = {
      .operation = WGPUBlendOperation_Add,
      .srcFactor = WGPUBlendFactor_Zero,
      .dstFactor = WGPUBlendFactor_One,
    },
  };
  const WGPUVertexAttribute attribute = {
    .format         = WGPUVertexFormat_Float32x4,
    .offset         = 0,
    .shaderLocation = 0,
  };
  const WGPUVertexBufferLayout instance_layout = {
    .arrayStride    = sizeof(vec4),
    .stepMode       = WGPUVertexStepMode_Instance,
    .attributeCount = 1,
    .attributes     = &attribute,
  };

  const char* points_parts[]
    = {sky_common_shader_wgsl, point_stars_shader_wgsl};
  const char* stars_parts[] = {sky_common_shader_wgsl, stars_shader_wgsl};
  const char* nebula_parts[]
    = {sky_common_shader_wgsl, noise_shader_wgsl, nebula_shader_wgsl};
  const char* sun_parts[]  = {sky_common_shader_wgsl, sun_shader_wgsl};
  WGPUShaderModule points  = create_shader(wgpu_context, points_parts, 2);
  WGPUShaderModule stars   = create_shader(wgpu_context, stars_parts, 2);
  WGPUShaderModule nebula  = create_shader(wgpu_context, nebula_parts, 3);
  WGPUShaderModule sun     = create_shader(wgpu_context, sun_parts, 2);
  state.sky.point_pipeline = create_fullscreen_pipeline(
    wgpu_context, "Sky - Point stars", layout, points, "vs_main", points,
    "fs_main", &instance_layout, WGPUPrimitiveTopology_TriangleStrip,
    SKY_FORMAT, &blend, SKY_SAMPLE_COUNT);
  state.sky.star_pipeline = create_fullscreen_pipeline(
    wgpu_context, "Sky - Stars", layout, stars, "vs_main", stars, "fs_main",
    &instance_layout, WGPUPrimitiveTopology_TriangleStrip, SKY_FORMAT, &blend,
    SKY_SAMPLE_COUNT);
  state.sky.nebula_pipeline = create_fullscreen_pipeline(
    wgpu_context, "Sky - Nebulae", layout, nebula, "vs_main", nebula, "fs_main",
    NULL, WGPUPrimitiveTopology_TriangleList, SKY_FORMAT, &blend,
    SKY_SAMPLE_COUNT);
  state.sky.sun_pipeline = create_fullscreen_pipeline(
    wgpu_context, "Sky - Sun", layout, sun, "vs_main", sun, "fs_main", NULL,
    WGPUPrimitiveTopology_TriangleList, SKY_FORMAT, &blend, SKY_SAMPLE_COUNT);

  wgpuShaderModuleRelease(points);
  wgpuShaderModuleRelease(stars);
  wgpuShaderModuleRelease(nebula);
  wgpuShaderModuleRelease(sun);
  wgpuPipelineLayoutRelease(layout);
}

static void destroy_sky_textures(void)
{
  for (uint32_t i = 0; i < SKY_FACE_COUNT; ++i) {
    WGPU_RELEASE_RESOURCE(TextureView, state.sky.layer_views[i])
  }
  WGPU_RELEASE_RESOURCE(TextureView, state.sky.array_view)
  WGPU_RELEASE_RESOURCE(Texture, state.sky.texture)
  WGPU_RELEASE_RESOURCE(TextureView, state.sky.msaa_view)
  WGPU_RELEASE_RESOURCE(Texture, state.sky.msaa_texture)
}

static void init_sky_textures(wgpu_context_t* wgpu_context)
{
  destroy_sky_textures();
  const uint32_t size  = sky_resolutions[state.space.resolution_index];
  state.sky.resolution = size;
  state.sky.texture    = create_texture(
    wgpu_context, "Sky - Faces", size, size, SKY_FACE_COUNT,
    wgpu_texture_mip_level_count(size, size), 1, SKY_FORMAT,
    WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_TextureBinding);
  state.sky.array_view = create_view(
    state.sky.texture, WGPUTextureViewDimension_2DArray, 0,
    wgpuTextureGetMipLevelCount(state.sky.texture), 0, SKY_FACE_COUNT);
  for (uint32_t i = 0; i < SKY_FACE_COUNT; ++i) {
    state.sky.layer_views[i]
      = create_view(state.sky.texture, WGPUTextureViewDimension_2D, 0, 1, i, 1);
  }
  state.sky.msaa_texture = create_texture(
    wgpu_context, "Sky - MSAA", size, size, 1, 1, SKY_SAMPLE_COUNT, SKY_FORMAT,
    WGPUTextureUsage_RenderAttachment);
  state.sky.msaa_view = create_view(state.sky.msaa_texture,
                                    WGPUTextureViewDimension_2D, 0, 1, 0, 1);

  for (uint32_t i = 0; i < SKY_FACE_COUNT; ++i) {
    sky_face_uniform_t face = sky_faces[i];
    face.size[0]            = (float)size;
    wgpuQueueWriteBuffer(wgpu_context->queue, state.sky.uniform_buffer,
                         i * SKY_UNIFORM_ALIGN, &face, sizeof(face));
  }
}

/* Uploads new parameters and restarts face rendering */
static void sky_regenerate(wgpu_context_t* wgpu_context)
{
  space_generate_params();
  WGPUQueue queue = wgpu_context->queue;
  for (uint32_t i = 0; i < state.sky.point_set_count; ++i) {
    sky_draw_uniform_t draw = {0};
    glm_mat4_copy(state.sky.point_models[i], draw.model);
    wgpuQueueWriteBuffer(queue, state.sky.uniform_buffer,
                         (SKY_DRAW_SLOT_POINTS + i) * SKY_UNIFORM_ALIGN, &draw,
                         sizeof(draw));
  }
  for (uint32_t i = 0; i < state.sky.nebula_count; ++i) {
    wgpuQueueWriteBuffer(queue, state.sky.uniform_buffer,
                         (SKY_DRAW_SLOT_NEBULAE + i) * SKY_UNIFORM_ALIGN,
                         &state.sky.nebulae[i], sizeof(sky_draw_uniform_t));
  }
  wgpuQueueWriteBuffer(queue, state.sky.uniform_buffer,
                       SKY_DRAW_SLOT_SUN * SKY_UNIFORM_ALIGN, &state.sky.sun,
                       sizeof(sky_draw_uniform_t));
  if (state.sky.star_count) {
    wgpuQueueWriteBuffer(queue, state.sky.star_buffer, 0, state.sky.stars,
                         state.sky.star_count * sizeof(vec4));
  }
  state.sky.next_face       = 0;
  state.render.shadow_dirty = true; /* the sun may have moved */
}

static void sky_bind(WGPURenderPassEncoder pass, uint32_t face, uint32_t slot)
{
  const uint32_t offsets[2]
    = {face * SKY_UNIFORM_ALIGN, slot * SKY_UNIFORM_ALIGN};
  wgpuRenderPassEncoderSetBindGroup(pass, 0, state.sky.bind_group, 2, offsets);
}

/* Renders one cube face: point stars, stars, nebulae, then the sun */
static void sky_render_face(wgpu_context_t* wgpu_context, uint32_t face)
{
  WGPUCommandEncoder encoder
    = wgpuDeviceCreateCommandEncoder(wgpu_context->device, NULL);
  WGPURenderPassEncoder pass = begin_color_pass(
    encoder, state.sky.msaa_view, state.sky.layer_views[face], WGPULoadOp_Clear,
    WGPUStoreOp_Discard, 1.0);

  if (state.sky.point_set_count) {
    wgpuRenderPassEncoderSetPipeline(pass, state.sky.point_pipeline);
    wgpuRenderPassEncoderSetVertexBuffer(pass, 0, state.sky.point_star_buffer,
                                         0, WGPU_WHOLE_SIZE);
    for (uint32_t i = 0; i < state.sky.point_set_count; ++i) {
      sky_bind(pass, face, SKY_DRAW_SLOT_POINTS + i);
      wgpuRenderPassEncoderDraw(pass, 4, SKY_POINT_STAR_COUNT, 0, 0);
    }
  }
  if (state.sky.star_count) {
    wgpuRenderPassEncoderSetPipeline(pass, state.sky.star_pipeline);
    wgpuRenderPassEncoderSetVertexBuffer(pass, 0, state.sky.star_buffer, 0,
                                         WGPU_WHOLE_SIZE);
    sky_bind(pass, face, SKY_DRAW_SLOT_SUN);
    wgpuRenderPassEncoderDraw(pass, 4, state.sky.star_count, 0, 0);
  }
  if (state.sky.nebula_count) {
    wgpuRenderPassEncoderSetPipeline(pass, state.sky.nebula_pipeline);
    for (uint32_t i = 0; i < state.sky.nebula_count; ++i) {
      sky_bind(pass, face, SKY_DRAW_SLOT_NEBULAE + i);
      wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
    }
  }
  if (state.sky.has_sun) {
    wgpuRenderPassEncoderSetPipeline(pass, state.sky.sun_pipeline);
    sky_bind(pass, face, SKY_DRAW_SLOT_SUN);
    wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
  }

  wgpuRenderPassEncoderEnd(pass);
  wgpuRenderPassEncoderRelease(pass);
  submit_encoder(wgpu_context, encoder);
}

/* -------------------------------------------------------------------------- *
 * Image based lighting from the skybox (compute shaders)
 * -------------------------------------------------------------------------- */

#define ENV_SAMPLES 64u

static void init_environment(wgpu_context_t* wgpu_context)
{
  state.env.texture = create_texture(
    wgpu_context, "IBL - Specular cubemap", ENV_SIZE, ENV_SIZE, SKY_FACE_COUNT,
    ENV_MIP_COUNT, 1, ENV_FORMAT,
    WGPUTextureUsage_StorageBinding | WGPUTextureUsage_TextureBinding);
  state.env.cube_view
    = create_view(state.env.texture, WGPUTextureViewDimension_Cube, 0,
                  ENV_MIP_COUNT, 0, SKY_FACE_COUNT);
  for (uint32_t m = 0; m < ENV_MIP_COUNT; ++m) {
    state.env.mip_views[m]
      = create_view(state.env.texture, WGPUTextureViewDimension_2DArray, m, 1,
                    0, SKY_FACE_COUNT);
  }
  state.env.params_buffer = create_buffer(
    wgpu_context, "IBL - Parameters", ENV_MIP_COUNT * SKY_UNIFORM_ALIGN,
    WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
  state.env.sh_buffer
    = create_buffer(wgpu_context, "IBL - Spherical harmonics", 9 * sizeof(vec4),
                    WGPUBufferUsage_Storage);

  const char* prefilter_parts[]
    = {cube_lookup_shader_wgsl, prefilter_shader_wgsl};
  const char* sh_parts[]     = {sh_shader_wgsl};
  WGPUShaderModule prefilter = create_shader(wgpu_context, prefilter_parts, 2);
  WGPUShaderModule sh        = create_shader(wgpu_context, sh_parts, 1);
  state.env.prefilter_pipeline = wgpuDeviceCreateComputePipeline(
    wgpu_context->device,
    &(WGPUComputePipelineDescriptor){
      .label   = STRVIEW("IBL - Prefilter"),
      .compute = {.module = prefilter, .entryPoint = STRVIEW("cs_main")},
    });
  state.env.sh_pipeline = wgpuDeviceCreateComputePipeline(
    wgpu_context->device,
    &(WGPUComputePipelineDescriptor){
      .label   = STRVIEW("IBL - Irradiance SH"),
      .compute = {.module = sh, .entryPoint = STRVIEW("cs_main")},
    });
  wgpuShaderModuleRelease(prefilter);
  wgpuShaderModuleRelease(sh);
}

static void init_environment_bind_groups(wgpu_context_t* wgpu_context)
{
  WGPUBindGroupLayout layout
    = wgpuComputePipelineGetBindGroupLayout(state.env.prefilter_pipeline, 0);
  for (uint32_t m = 0; m < ENV_MIP_COUNT; ++m) {
    WGPU_RELEASE_RESOURCE(BindGroup, state.env.prefilter_bind_groups[m])
    const float params[4]
      = {(float)m / (float)(ENV_MIP_COUNT - 1u), (float)(ENV_SIZE >> m),
         (float)state.sky.resolution, (float)ENV_SAMPLES};
    wgpuQueueWriteBuffer(wgpu_context->queue, state.env.params_buffer,
                         m * SKY_UNIFORM_ALIGN, params, sizeof(params));
    WGPUBindGroupEntry entries[4] = {
      {.binding = 0, .sampler = state.render.linear_sampler},
      {.binding = 1, .textureView = state.sky.array_view},
      {.binding = 2,
       .buffer  = state.env.params_buffer,
       .offset  = m * SKY_UNIFORM_ALIGN,
       .size    = sizeof(params)},
      {.binding = 3, .textureView = state.env.mip_views[m]},
    };
    state.env.prefilter_bind_groups[m]
      = create_bind_group(wgpu_context, layout, entries, 4);
  }
  wgpuBindGroupLayoutRelease(layout);

  layout = wgpuComputePipelineGetBindGroupLayout(state.env.sh_pipeline, 0);
  WGPU_RELEASE_RESOURCE(BindGroup, state.env.sh_bind_group)
  WGPUBindGroupEntry sh_entries[2] = {
    {.binding = 0, .textureView = state.sky.array_view},
    {.binding = 1, .buffer = state.env.sh_buffer, .size = 9 * sizeof(vec4)},
  };
  state.env.sh_bind_group
    = create_bind_group(wgpu_context, layout, sh_entries, 2);
  wgpuBindGroupLayoutRelease(layout);
}

/* Mipmaps of the new sky, then the specular prefilter and the SH projection */
static void update_environment(wgpu_context_t* wgpu_context)
{
  wgpu_generate_mipmaps(wgpu_context, state.sky.texture,
                        WGPU_MIPMAP_VIEW_2D_ARRAY);

  WGPUCommandEncoder encoder
    = wgpuDeviceCreateCommandEncoder(wgpu_context->device, NULL);
  WGPUComputePassEncoder pass
    = wgpuCommandEncoderBeginComputePass(encoder, NULL);
  wgpuComputePassEncoderSetPipeline(pass, state.env.prefilter_pipeline);
  for (uint32_t m = 0; m < ENV_MIP_COUNT; ++m) {
    const uint32_t groups = ((ENV_SIZE >> m) + 7u) / 8u;
    wgpuComputePassEncoderSetBindGroup(
      pass, 0, state.env.prefilter_bind_groups[m], 0, NULL);
    wgpuComputePassEncoderDispatchWorkgroups(pass, groups, groups,
                                             SKY_FACE_COUNT);
  }
  wgpuComputePassEncoderSetPipeline(pass, state.env.sh_pipeline);
  wgpuComputePassEncoderSetBindGroup(pass, 0, state.env.sh_bind_group, 0, NULL);
  wgpuComputePassEncoderDispatchWorkgroups(pass, 9, 1, 1);
  wgpuComputePassEncoderEnd(pass);
  wgpuComputePassEncoderRelease(pass);
  submit_encoder(wgpu_context, encoder);
}

/* -------------------------------------------------------------------------- *
 * Ship rendering
 * -------------------------------------------------------------------------- */

static void init_ship_pipelines(wgpu_context_t* wgpu_context)
{
  const WGPUVertexAttribute attributes[2] = {
    {.format         = WGPUVertexFormat_Float32x3,
     .offset         = offsetof(ship_vertex_t, position),
     .shaderLocation = 0},
    {.format         = WGPUVertexFormat_Uint32,
     .offset         = offsetof(ship_vertex_t, material),
     .shaderLocation = 1},
  };
  const WGPUVertexBufferLayout vertex_layout = {
    .arrayStride    = sizeof(ship_vertex_t),
    .stepMode       = WGPUVertexStepMode_Vertex,
    .attributeCount = 2,
    .attributes     = attributes,
  };

  const char* ship_parts[]   = {ship_shader_wgsl_part1, ship_shader_wgsl_part2};
  const char* shadow_parts[] = {shadow_shader_wgsl};
  WGPUShaderModule ship      = create_shader(wgpu_context, ship_parts, 2);
  WGPUShaderModule shadow    = create_shader(wgpu_context, shadow_parts, 1);

  WGPUColorTargetState target = {
    .format    = HDR_FORMAT,
    .writeMask = WGPUColorWriteMask_All,
  };
  WGPUFragmentState fragment = {
    .module      = ship,
    .entryPoint  = STRVIEW("fs_main"),
    .targetCount = 1,
    .targets     = &target,
  };
  WGPUDepthStencilState depth = {
    .format            = DEPTH_FORMAT,
    .depthWriteEnabled = WGPUOptionalBool_True,
    .depthCompare      = WGPUCompareFunction_Less,
    .stencilFront      = {.compare = WGPUCompareFunction_Always},
    .stencilBack       = {.compare = WGPUCompareFunction_Always},
  };
  state.render.ship_pipeline = wgpuDeviceCreateRenderPipeline(
    wgpu_context->device,
    &(WGPURenderPipelineDescriptor){
      .label  = STRVIEW("Ship - Render pipeline"),
      .vertex = {
        .module      = ship,
        .entryPoint  = STRVIEW("vs_main"),
        .bufferCount = 1,
        .buffers     = &vertex_layout,
      },
      /* The script's spires and disc rings are open: draw both sides */
      .primitive    = {.topology = WGPUPrimitiveTopology_TriangleList,
                       .cullMode = WGPUCullMode_None},
      .depthStencil = &depth,
      .multisample  = {.count = SHIP_SAMPLE_COUNT, .mask = 0xFFFFFFFF},
      .fragment     = &fragment,
    });

  depth.format              = SHADOW_FORMAT;
  depth.depthBias           = 2;
  depth.depthBiasSlopeScale = 2.0f;
  state.render.shadow_pipeline = wgpuDeviceCreateRenderPipeline(
    wgpu_context->device,
    &(WGPURenderPipelineDescriptor){
      .label  = STRVIEW("Ship - Shadow pipeline"),
      .vertex = {
        .module      = shadow,
        .entryPoint  = STRVIEW("vs_main"),
        .bufferCount = 1,
        .buffers     = &vertex_layout,
      },
      .primitive    = {.topology = WGPUPrimitiveTopology_TriangleList,
                       .cullMode = WGPUCullMode_None},
      .depthStencil = &depth,
      .multisample  = {.count = 1, .mask = 0xFFFFFFFF},
    });
  wgpuShaderModuleRelease(ship);
  wgpuShaderModuleRelease(shadow);
}

static void init_ship_resources(wgpu_context_t* wgpu_context)
{
  state.render.ship_uniform_buffer
    = create_buffer(wgpu_context, "Ship - Uniforms", sizeof(ship_uniform_t),
                    WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
  state.render.shadow_uniform_buffer
    = create_buffer(wgpu_context, "Shadow - Uniforms", sizeof(mat4),
                    WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
  state.render.composite_uniform_buffer = create_buffer(
    wgpu_context, "Composite - Uniforms", sizeof(composite_uniform_t),
    WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
  state.render.shadow_texture = create_texture(
    wgpu_context, "Shadow map", SHADOW_SIZE, SHADOW_SIZE, 1, 1, 1,
    SHADOW_FORMAT,
    WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_TextureBinding);
  state.render.shadow_view = create_view(
    state.render.shadow_texture, WGPUTextureViewDimension_2D, 0, 1, 0, 1);
  state.render.shadow_sampler = create_sampler(
    wgpu_context, WGPUAddressMode_ClampToEdge, 1, WGPUCompareFunction_Less);
  state.render.hull_sampler = create_sampler(
    wgpu_context, WGPUAddressMode_Repeat, 8, WGPUCompareFunction_Undefined);
  state.render.linear_sampler
    = create_sampler(wgpu_context, WGPUAddressMode_ClampToEdge, 1,
                     WGPUCompareFunction_Undefined);

  WGPUBindGroupLayout layout
    = wgpuRenderPipelineGetBindGroupLayout(state.render.ship_pipeline, 0);
  WGPUBindGroupEntry frame_entry = {.binding = 0,
                                    .buffer  = state.render.ship_uniform_buffer,
                                    .size    = sizeof(ship_uniform_t)};
  state.render.ship_frame_bind_group
    = create_bind_group(wgpu_context, layout, &frame_entry, 1);
  wgpuBindGroupLayoutRelease(layout);

  layout
    = wgpuRenderPipelineGetBindGroupLayout(state.render.shadow_pipeline, 0);
  WGPUBindGroupEntry shadow_entry
    = {.binding = 0,
       .buffer  = state.render.shadow_uniform_buffer,
       .size    = sizeof(mat4)};
  state.render.shadow_bind_group
    = create_bind_group(wgpu_context, layout, &shadow_entry, 1);
  wgpuBindGroupLayoutRelease(layout);
}

/* 1x1 stand-ins until the hull textures are loaded */
static void init_hull_textures(wgpu_context_t* wgpu_context)
{
  static const uint8_t placeholders[SHIP_TEXTURE_COUNT][4]
    = {{128, 128, 255, 255}, {0, 0, 0, 0}, {0, 0, 0, 255}};
  for (uint32_t i = 0; i < SHIP_TEXTURE_COUNT; ++i) {
    state.hull.textures[i] = wgpu_create_texture(
      wgpu_context, &(wgpu_texture_desc_t){
                      .extent = {1, 1, 1},
                      .format = state.hull.formats[i],
                      .pixels = {.ptr = placeholders[i], .size = 4},
                    });
  }
  state.hull.dirty = true;
}

static void init_ship_material_bind_group(wgpu_context_t* wgpu_context)
{
  WGPU_RELEASE_RESOURCE(BindGroup, state.render.ship_material_bind_group)
  WGPUBindGroupLayout layout
    = wgpuRenderPipelineGetBindGroupLayout(state.render.ship_pipeline, 1);
  WGPUBindGroupEntry entries[9] = {
    {.binding = 0, .sampler = state.render.hull_sampler},
    {.binding = 1, .textureView = state.hull.textures[0].view},
    {.binding = 2, .textureView = state.hull.textures[1].view},
    {.binding = 3, .textureView = state.hull.textures[2].view},
    {.binding = 4, .textureView = state.env.cube_view},
    {.binding = 5, .sampler = state.render.linear_sampler},
    {.binding = 6, .buffer = state.env.sh_buffer, .size = 9 * sizeof(vec4)},
    {.binding = 7, .textureView = state.render.shadow_view},
    {.binding = 8, .sampler = state.render.shadow_sampler},
  };
  state.render.ship_material_bind_group
    = create_bind_group(wgpu_context, layout, entries, 9);
  wgpuBindGroupLayoutRelease(layout);
}

/* The ship is static between generations, so its draw is a render bundle */
static void record_ship_bundle(wgpu_context_t* wgpu_context)
{
  WGPU_RELEASE_RESOURCE(RenderBundle, state.render.ship_bundle)
  const render_mesh_t* mesh = &state.model.render_mesh;
  if (!mesh->indices.count) {
    return;
  }
  const WGPUTextureFormat color_format = HDR_FORMAT;
  WGPURenderBundleEncoder encoder      = wgpuDeviceCreateRenderBundleEncoder(
    wgpu_context->device, &(WGPURenderBundleEncoderDescriptor){
                            .colorFormatCount   = 1,
                            .colorFormats       = &color_format,
                            .depthStencilFormat = DEPTH_FORMAT,
                            .sampleCount        = SHIP_SAMPLE_COUNT,
                          });
  wgpuRenderBundleEncoderSetPipeline(encoder, state.render.ship_pipeline);
  wgpuRenderBundleEncoderSetBindGroup(
    encoder, 0, state.render.ship_frame_bind_group, 0, NULL);
  wgpuRenderBundleEncoderSetBindGroup(
    encoder, 1, state.render.ship_material_bind_group, 0, NULL);
  wgpuRenderBundleEncoderSetVertexBuffer(encoder, 0, state.model.vertex_buffer,
                                         0, WGPU_WHOLE_SIZE);
  wgpuRenderBundleEncoderSetIndexBuffer(encoder, state.model.index_buffer,
                                        WGPUIndexFormat_Uint32, 0,
                                        WGPU_WHOLE_SIZE);
  wgpuRenderBundleEncoderDrawIndexed(encoder, mesh->indices.count, 1, 0, 0, 0);
  state.render.ship_bundle = wgpuRenderBundleEncoderFinish(encoder, NULL);
  wgpuRenderBundleEncoderRelease(encoder);
}

/* Grows (never shrinks) a GPU buffer and uploads the data */
static void upload_buffer(wgpu_context_t* wgpu_context, WGPUBuffer* buffer,
                          uint64_t* capacity, const char* label,
                          const void* data, uint64_t size,
                          WGPUBufferUsage usage)
{
  if (!size) {
    return;
  }
  if (size > *capacity) {
    WGPU_RELEASE_RESOURCE(Buffer, *buffer)
    *capacity = size + size / 2u;
    *buffer   = create_buffer(wgpu_context, label, *capacity,
                              usage | WGPUBufferUsage_CopyDst);
  }
  wgpuQueueWriteBuffer(wgpu_context->queue, *buffer, 0, data, (size_t)size);
}

static void generate_ship(wgpu_context_t* wgpu_context)
{
  const uint64_t start = stm_now();
  ssg_context_t* ssg   = &state.model.generator;
  render_mesh_t* mesh  = &state.model.render_mesh;
  state.ship.hull_segments_max
    = MAX(state.ship.hull_segments_max, state.ship.hull_segments_min + 1);
  state.ship.asymmetry_segments_max = MAX(
    state.ship.asymmetry_segments_max, state.ship.asymmetry_segments_min + 1);
  ssg_generate(ssg, &state.ship, &state.model.appearance);
  if (ssg->mesh.out_of_memory
      || !render_mesh_build(&ssg->mesh, state.model.appearance.bevel_width,
                            state.ship.assign_materials, mesh)) {
    mesh->indices.count = 0;
    mesh->vertex_count  = 0;
  }
  state.model.face_count = 0;
  for (uint32_t f = 0; f < ssg->mesh.face_count; ++f) {
    state.model.face_count += ssg->mesh.faces[f].alive ? 1u : 0u;
  }
  state.model.generation_ms = (float)stm_ms(stm_since(start));

  upload_buffer(wgpu_context, &state.model.vertex_buffer,
                &state.model.vertex_buffer_size, "Ship - Vertices",
                mesh->vertices,
                (uint64_t)mesh->vertex_count * sizeof(ship_vertex_t),
                WGPUBufferUsage_Vertex);
  upload_buffer(
    wgpu_context, &state.model.index_buffer, &state.model.index_buffer_size,
    "Ship - Indices", mesh->indices.data,
    (uint64_t)mesh->indices.count * sizeof(uint32_t), WGPUBufferUsage_Index);
  record_ship_bundle(wgpu_context);
  state.render.shadow_dirty = true;
}

/* -------------------------------------------------------------------------- *
 * Size dependent targets and post processing
 * -------------------------------------------------------------------------- */

static void init_post_pipelines(wgpu_context_t* wgpu_context)
{
  const char* bloom_parts[] = {fullscreen_shader_wgsl, bloom_shader_wgsl};
  const char* composite_parts[]
    = {fullscreen_shader_wgsl, cube_lookup_shader_wgsl, composite_shader_wgsl};
  WGPUShaderModule bloom     = create_shader(wgpu_context, bloom_parts, 2);
  WGPUShaderModule composite = create_shader(wgpu_context, composite_parts, 3);

  state.render.bloom_prefilter_pipeline = create_fullscreen_pipeline(
    wgpu_context, "Bloom - Prefilter", 0, bloom, "vs_main", bloom,
    "fs_prefilter", NULL, WGPUPrimitiveTopology_TriangleList, HDR_FORMAT, NULL,
    1);
  state.render.bloom_down_pipeline = create_fullscreen_pipeline(
    wgpu_context, "Bloom - Downsample", 0, bloom, "vs_main", bloom, "fs_down",
    NULL, WGPUPrimitiveTopology_TriangleList, HDR_FORMAT, NULL, 1);
  const WGPUBlendState additive = {
    .color = {.operation = WGPUBlendOperation_Add,
              .srcFactor = WGPUBlendFactor_One,
              .dstFactor = WGPUBlendFactor_One},
    .alpha = {.operation = WGPUBlendOperation_Add,
              .srcFactor = WGPUBlendFactor_One,
              .dstFactor = WGPUBlendFactor_One},
  };
  state.render.bloom_up_pipeline = create_fullscreen_pipeline(
    wgpu_context, "Bloom - Upsample", 0, bloom, "vs_main", bloom, "fs_up", NULL,
    WGPUPrimitiveTopology_TriangleList, HDR_FORMAT, &additive, 1);
  state.render.composite_pipeline = create_fullscreen_pipeline(
    wgpu_context, "Composite", 0, composite, "vs_main", composite, "fs_main",
    NULL, WGPUPrimitiveTopology_TriangleList, wgpu_context->render_format, NULL,
    1);
  wgpuShaderModuleRelease(bloom);
  wgpuShaderModuleRelease(composite);
}

static void destroy_targets(void)
{
  WGPU_RELEASE_RESOURCE(BindGroup, state.render.composite_bind_group)
  for (uint32_t i = 0; i < BLOOM_MAX_LEVELS; ++i) {
    WGPU_RELEASE_RESOURCE(BindGroup, state.render.bloom_down_bind_groups[i])
    WGPU_RELEASE_RESOURCE(BindGroup, state.render.bloom_up_bind_groups[i])
    WGPU_RELEASE_RESOURCE(TextureView, state.render.bloom_views[i])
  }
  WGPU_RELEASE_RESOURCE(Texture, state.render.bloom_texture)
  WGPU_RELEASE_RESOURCE(TextureView, state.render.hdr_view)
  WGPU_RELEASE_RESOURCE(Texture, state.render.hdr_texture)
  WGPU_RELEASE_RESOURCE(TextureView, state.render.depth_view)
  WGPU_RELEASE_RESOURCE(Texture, state.render.depth_texture)
  WGPU_RELEASE_RESOURCE(TextureView, state.render.msaa_view)
  WGPU_RELEASE_RESOURCE(Texture, state.render.msaa_texture)
}

static void init_composite_bind_group(wgpu_context_t* wgpu_context)
{
  WGPU_RELEASE_RESOURCE(BindGroup, state.render.composite_bind_group)
  WGPUBindGroupLayout layout
    = wgpuRenderPipelineGetBindGroupLayout(state.render.composite_pipeline, 0);
  WGPUBindGroupEntry entries[5] = {
    {.binding = 0,
     .buffer  = state.render.composite_uniform_buffer,
     .size    = sizeof(composite_uniform_t)},
    {.binding = 1, .textureView = state.sky.array_view},
    {.binding = 2, .sampler = state.render.linear_sampler},
    {.binding = 3, .textureView = state.render.hdr_view},
    {.binding = 4, .textureView = state.render.bloom_views[0]},
  };
  state.render.composite_bind_group
    = create_bind_group(wgpu_context, layout, entries, 5);
  wgpuBindGroupLayoutRelease(layout);
}

static WGPUBindGroup bloom_bind_group(wgpu_context_t* wgpu_context,
                                      WGPURenderPipeline pipeline,
                                      WGPUTextureView source)
{
  WGPUBindGroupLayout layout
    = wgpuRenderPipelineGetBindGroupLayout(pipeline, 0);
  WGPUBindGroupEntry entries[2] = {
    {.binding = 0, .sampler = state.render.linear_sampler},
    {.binding = 1, .textureView = source},
  };
  WGPUBindGroup group = create_bind_group(wgpu_context, layout, entries, 2);
  wgpuBindGroupLayoutRelease(layout);
  return group;
}

/* (Re)creates the swapchain sized targets */
static void init_targets(wgpu_context_t* wgpu_context)
{
  destroy_targets();
  const uint32_t width  = (uint32_t)MAX(wgpu_context->width, 1);
  const uint32_t height = (uint32_t)MAX(wgpu_context->height, 1);
  state.render.width    = width;
  state.render.height   = height;

  state.render.msaa_texture = create_texture(
    wgpu_context, "Scene - MSAA", width, height, 1, 1, SHIP_SAMPLE_COUNT,
    HDR_FORMAT, WGPUTextureUsage_RenderAttachment);
  state.render.msaa_view = create_view(state.render.msaa_texture,
                                       WGPUTextureViewDimension_2D, 0, 1, 0, 1);
  state.render.depth_texture = create_texture(
    wgpu_context, "Scene - Depth", width, height, 1, 1, SHIP_SAMPLE_COUNT,
    DEPTH_FORMAT, WGPUTextureUsage_RenderAttachment);
  state.render.depth_view = create_view(
    state.render.depth_texture, WGPUTextureViewDimension_2D, 0, 1, 0, 1);
  state.render.hdr_texture = create_texture(
    wgpu_context, "Scene - HDR", width, height, 1, 1, 1, HDR_FORMAT,
    WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_TextureBinding);
  state.render.hdr_view = create_view(state.render.hdr_texture,
                                      WGPUTextureViewDimension_2D, 0, 1, 0, 1);

  const uint32_t bloom_width  = MAX(width / 2u, 1u);
  const uint32_t bloom_height = MAX(height / 2u, 1u);
  state.render.bloom_levels   = MIN(
    wgpu_texture_mip_level_count(bloom_width, bloom_height), BLOOM_MAX_LEVELS);
  state.render.bloom_texture = create_texture(
    wgpu_context, "Bloom", bloom_width, bloom_height, 1,
    state.render.bloom_levels, 1, HDR_FORMAT,
    WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_TextureBinding);
  for (uint32_t i = 0; i < state.render.bloom_levels; ++i) {
    state.render.bloom_views[i] = create_view(
      state.render.bloom_texture, WGPUTextureViewDimension_2D, i, 1, 0, 1);
  }
  state.render.bloom_down_bind_groups[0] = bloom_bind_group(
    wgpu_context, state.render.bloom_prefilter_pipeline, state.render.hdr_view);
  for (uint32_t i = 1; i < state.render.bloom_levels; ++i) {
    state.render.bloom_down_bind_groups[i]
      = bloom_bind_group(wgpu_context, state.render.bloom_down_pipeline,
                         state.render.bloom_views[i - 1]);
    state.render.bloom_up_bind_groups[i - 1]
      = bloom_bind_group(wgpu_context, state.render.bloom_up_pipeline,
                         state.render.bloom_views[i]);
  }
  init_composite_bind_group(wgpu_context);
}

static void bloom_pass(WGPUCommandEncoder encoder, WGPURenderPipeline pipeline,
                       WGPUBindGroup group, WGPUTextureView target,
                       WGPULoadOp load_op)
{
  WGPURenderPassEncoder pass
    = begin_color_pass(encoder, target, 0, load_op, WGPUStoreOp_Store, 0.0);
  wgpuRenderPassEncoderSetPipeline(pass, pipeline);
  wgpuRenderPassEncoderSetBindGroup(pass, 0, group, 0, NULL);
  wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
  wgpuRenderPassEncoderEnd(pass);
  wgpuRenderPassEncoderRelease(pass);
}

static void encode_bloom(WGPUCommandEncoder encoder)
{
  const uint32_t levels = state.render.bloom_levels;
  for (uint32_t i = 0; i < levels; ++i) {
    bloom_pass(encoder,
               i ? state.render.bloom_down_pipeline :
                   state.render.bloom_prefilter_pipeline,
               state.render.bloom_down_bind_groups[i],
               state.render.bloom_views[i], WGPULoadOp_Clear);
  }
  for (uint32_t i = levels - 1u; i-- > 0;) {
    bloom_pass(encoder, state.render.bloom_up_pipeline,
               state.render.bloom_up_bind_groups[i],
               state.render.bloom_views[i], WGPULoadOp_Load);
  }
}

/* -------------------------------------------------------------------------- *
 * Download skybox: the six faces and a 4x3 cubemap as PNGs in skybox.zip
 * -------------------------------------------------------------------------- */

static const char* skybox_face_names[SKY_FACE_COUNT + 1]
  = {"front.png", "back.png",   "left.png",   "right.png",
     "top.png",   "bottom.png", "cubemap.png"};

/* Face position in the cubemap cross, in face units */
static const uint32_t cubemap_offsets[SKY_FACE_COUNT][2]
  = {{1, 1}, {3, 1}, {0, 1}, {2, 1}, {1, 0}, {1, 2}};

#ifdef __WAJIC__
/* space-3d draws, encodes and downloads its images with browser canvases and a
 * Blob. Doing the same keeps the large cubemap and the ZIP file out of the WASM
 * heap, which is limited to 256 MB. */
WAJIC(void, JSZipBegin, (int cubemap_face_size), {
  WA.ssgZip     = [];
  WA.ssgCubemap = null;
  if (cubemap_face_size) {
    WA.ssgCubemap        = document.createElement('canvas');
    WA.ssgCubemap.width  = cubemap_face_size * 4;
    WA.ssgCubemap.height = cubemap_face_size * 3;
  }
  WA.ssgPng = function(canvas, size_ptr)
  {
    var bin = atob(canvas.toDataURL('image/png').split(',')[1]);
    var ptr = ASM.malloc(bin.length);
    for (var i = 0; i < bin.length; i++) {
      MU8[ptr + i] = bin.charCodeAt(i);
    }
    MU32[size_ptr >> 2] = bin.length;
    return ptr;
  };
});

/* Returns the face as a malloc'ed PNG and draws it into the cubemap */
WAJIC(uint8_t*, JSEncodeFace,
      (const uint8_t* rgba, int size, int column, int row, int* png_size), {
        var canvas   = document.createElement('canvas');
        canvas.width = canvas.height = size;
        var pixels                   = new Uint8ClampedArray(
          MU8.slice(rgba, rgba + size * size * 4).buffer);
        canvas.getContext('2d').putImageData(new ImageData(pixels, size, size),
                                             0, 0);
        if (WA.ssgCubemap) {
          WA.ssgCubemap.getContext('2d').drawImage(canvas, column * size,
                                                   row * size);
        }
        return WA.ssgPng(canvas, png_size);
      });

WAJIC(uint8_t*, JSEncodeCubemap, (int* png_size),
      { return WA.ssgPng(WA.ssgCubemap, png_size); });

WAJIC(void, JSZipAppend, (const uint8_t* data, int size),
      { WA.ssgZip.push(MU8.slice(data, data + size)); });

WAJIC(void, JSZipDownload, (const char* name), {
  var a  = document.createElement('a');
  a.href = URL.createObjectURL(new Blob(WA.ssgZip, {type : 'application/zip'}));
  a.download = MStrGet(name);
  a.click();
  setTimeout(function() { URL.revokeObjectURL(a.href); }, 1000);
  WA.ssgZip = WA.ssgCubemap = null;
});
#endif

static void zip_write(const void* data, size_t size)
{
#ifdef __WAJIC__
  JSZipAppend((const uint8_t*)data, (int)size);
#else
  if (state.download.zip_size + size > state.download.zip_capacity) {
    const size_t capacity = (state.download.zip_size + size) * 3u / 2u;
    uint8_t* zip          = (uint8_t*)realloc(state.download.zip, capacity);
    if (!zip) {
      state.download.failed = true;
      return;
    }
    state.download.zip          = zip;
    state.download.zip_capacity = capacity;
  }
  memcpy(state.download.zip + state.download.zip_size, data, size);
#endif
  state.download.zip_size += size;
}

static void zip_u16(uint32_t v)
{
  const uint8_t b[2] = {(uint8_t)v, (uint8_t)(v >> 8)};
  zip_write(b, 2);
}

static void zip_u32(uint32_t v)
{
  zip_u16(v);
  zip_u16(v >> 16);
}

static uint32_t crc32_of(const uint8_t* data, size_t size)
{
  static uint32_t table[256];
  if (!table[1]) {
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (uint32_t k = 0; k < 8; ++k) {
        c = (c & 1u) ? 0xedb88320u ^ (c >> 1) : c >> 1;
      }
      table[i] = c;
    }
  }
  uint32_t crc = 0xffffffffu;
  for (size_t i = 0; i < size; ++i) {
    crc = table[(crc ^ data[i]) & 0xffu] ^ (crc >> 8);
  }
  return ~crc;
}

/* Common part of the local and central directory headers (stored method) */
static void zip_header_fields(uint32_t entry)
{
  zip_u16(20); /* version */
  zip_u16(0);  /* flags */
  zip_u16(0);  /* stored */
  zip_u16(0);  /* time */
  zip_u16(33); /* date: 1980-01-01 */
  zip_u32(state.download.entry_crcs[entry]);
  zip_u32(state.download.entry_sizes[entry]);
  zip_u32(state.download.entry_sizes[entry]);
  zip_u16((uint32_t)strlen(state.download.entry_names[entry]));
  zip_u16(0); /* extra field */
}

static void zip_add_entry(const char* name, const uint8_t* data, size_t size)
{
  const uint32_t entry = state.download.entry_count++;
  snprintf(state.download.entry_names[entry],
           sizeof(state.download.entry_names[entry]), "%s", name);
  state.download.entry_offsets[entry] = (uint32_t)state.download.zip_size;
  state.download.entry_sizes[entry]   = (uint32_t)size;
  state.download.entry_crcs[entry]    = crc32_of(data, size);
  zip_u32(0x04034b50u);
  zip_header_fields(entry);
  zip_write(name, strlen(name));
  zip_write(data, size);
}

#ifndef __WAJIC__
/* stb calls this once, with the whole PNG */
static void zip_png_write(void* context, void* data, int size)
{
  zip_add_entry((const char*)context, (const uint8_t*)data, (size_t)size);
}

static void zip_add_png(const char* name, uint32_t width, uint32_t height,
                        const uint8_t* pixels)
{
  if (!stbi_write_png_to_func(zip_png_write, (void*)(uintptr_t)name, (int)width,
                              (int)height, 4, pixels, (int)width * 4)) {
    state.download.failed = true;
  }
}
#endif

/* Adds one face to the ZIP file and to the 4x3 cubemap */
static void download_add_face(uint32_t face, const uint8_t* pixels)
{
  const uint32_t size = state.download.size;
#ifdef __WAJIC__
  int png_size = 0;
  uint8_t* png = JSEncodeFace(pixels, (int)size, (int)cubemap_offsets[face][0],
                              (int)cubemap_offsets[face][1], &png_size);
  zip_add_entry(skybox_face_names[face], png, (size_t)png_size);
  free(png);
#else
  zip_add_png(skybox_face_names[face], size, size, pixels);
  if (state.download.cubemap) {
    const size_t stride = (size_t)size * 4u * 4u;
    for (uint32_t y = 0; y < size; ++y) {
      memcpy(state.download.cubemap
               + (cubemap_offsets[face][1] * size + y) * stride
               + (size_t)cubemap_offsets[face][0] * size * 4u,
             pixels + (size_t)y * size * 4u, (size_t)size * 4u);
    }
  }
#endif
}

static void download_add_cubemap(void)
{
#ifdef __WAJIC__
  int png_size = 0;
  uint8_t* png = JSEncodeCubemap(&png_size);
  zip_add_entry(skybox_face_names[SKY_FACE_COUNT], png, (size_t)png_size);
  free(png);
#else
  if (state.download.cubemap) {
    zip_add_png(skybox_face_names[SKY_FACE_COUNT], state.download.size * 4u,
                state.download.size * 3u, state.download.cubemap);
  }
#endif
}

static void zip_finish(void)
{
  const size_t directory = state.download.zip_size;
  for (uint32_t i = 0; i < state.download.entry_count; ++i) {
    zip_u32(0x02014b50u);
    zip_u16(20); /* version made by */
    zip_header_fields(i);
    zip_u16(0); /* comment */
    zip_u16(0); /* disk */
    zip_u16(0); /* internal attributes */
    zip_u32(0); /* external attributes */
    zip_u32(state.download.entry_offsets[i]);
    zip_write(state.download.entry_names[i],
              strlen(state.download.entry_names[i]));
  }
  const size_t directory_size = state.download.zip_size - directory;
  zip_u32(0x06054b50u);
  zip_u16(0);
  zip_u16(0);
  zip_u16(state.download.entry_count);
  zip_u16(state.download.entry_count);
  zip_u32((uint32_t)directory_size);
  zip_u32((uint32_t)directory);
  zip_u16(0);
}

static void download_cleanup(void)
{
  WGPU_RELEASE_RESOURCE(BindGroup, state.download.bind_group)
  WGPU_RELEASE_RESOURCE(Buffer, state.download.storage_buffer)
  WGPU_RELEASE_RESOURCE(Buffer, state.download.map_buffer)
  free(state.download.cubemap);
  free(state.download.zip);
  state.download.cubemap      = NULL;
  state.download.zip          = NULL;
  state.download.zip_size     = 0;
  state.download.zip_capacity = 0;
  state.download.entry_count  = 0;
  state.download.with_cubemap = false;
  state.download.active       = false;
}

static void download_map_callback(WGPUMapAsyncStatus status,
                                  WGPUStringView message, void* userdata1,
                                  void* userdata2)
{
  UNUSED_VAR(message);
  UNUSED_VAR(userdata1);
  UNUSED_VAR(userdata2);
  if (status == WGPUMapAsyncStatus_Success) {
    state.download.mapped = true;
  }
  else {
    state.download.failed = true;
  }
}

/* Unpack one face into a buffer with a compute shader and map a copy of it */
static void download_request_face(wgpu_context_t* wgpu_context)
{
  const uint32_t size      = state.download.size;
  const uint64_t bytes     = (uint64_t)size * size * 4u;
  const uint32_t params[4] = {state.download.face, size, 0, 0};
  wgpuQueueWriteBuffer(wgpu_context->queue, state.download.params_buffer, 0,
                       params, sizeof(params));
  WGPUCommandEncoder encoder
    = wgpuDeviceCreateCommandEncoder(wgpu_context->device, NULL);
  WGPUComputePassEncoder pass
    = wgpuCommandEncoderBeginComputePass(encoder, NULL);
  wgpuComputePassEncoderSetPipeline(pass, state.download.pipeline);
  wgpuComputePassEncoderSetBindGroup(pass, 0, state.download.bind_group, 0,
                                     NULL);
  wgpuComputePassEncoderDispatchWorkgroups(pass, (size + 7u) / 8u,
                                           (size + 7u) / 8u, 1);
  wgpuComputePassEncoderEnd(pass);
  wgpuComputePassEncoderRelease(pass);
  wgpuCommandEncoderCopyBufferToBuffer(encoder, state.download.storage_buffer,
                                       0, state.download.map_buffer, 0, bytes);
  submit_encoder(wgpu_context, encoder);
  state.download.mapped = false;
  wgpuBufferMapAsync(state.download.map_buffer, WGPUMapMode_Read, 0,
                     (size_t)bytes,
                     (WGPUBufferMapCallbackInfo){
                       .mode     = WGPUCallbackMode_AllowSpontaneous,
                       .callback = download_map_callback,
                     });
}

static void download_start(wgpu_context_t* wgpu_context)
{
  if (state.download.active || state.sky.next_face < SKY_FACE_COUNT) {
    return;
  }
  const uint32_t size   = state.sky.resolution;
  const uint64_t bytes  = (uint64_t)size * size * 4u;
  state.download.size   = size;
  state.download.face   = 0;
  state.download.active = true;
  state.download.failed = false;
  state.download.storage_buffer
    = create_buffer(wgpu_context, "Download - Storage", bytes,
                    WGPUBufferUsage_Storage | WGPUBufferUsage_CopySrc);
  state.download.map_buffer
    = create_buffer(wgpu_context, "Download - Readback", bytes,
                    WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst);
  if (size <= 2048u) { /* space-3d only adds the cubemap up to 2048 */
    state.download.with_cubemap = true;
  }
#ifdef __WAJIC__
  JSZipBegin(state.download.with_cubemap ? (int)size : 0);
#else
  if (state.download.with_cubemap) {
    state.download.cubemap = (uint8_t*)calloc((size_t)size * 4u * size * 3u, 4);
  }
#endif
  WGPUBindGroupLayout layout
    = wgpuComputePipelineGetBindGroupLayout(state.download.pipeline, 0);
  WGPUBindGroupEntry entries[3] = {
    {.binding = 0, .textureView = state.sky.array_view},
    {.binding = 1, .buffer = state.download.storage_buffer, .size = bytes},
    {.binding = 2, .buffer = state.download.params_buffer, .size = 16},
  };
  state.download.bind_group
    = create_bind_group(wgpu_context, layout, entries, 3);
  wgpuBindGroupLayoutRelease(layout);
  download_request_face(wgpu_context);
}

static void download_save(void)
{
#ifdef __WAJIC__
  JSZipDownload("skybox.zip");
#else
  FILE* file = fopen("skybox.zip", "wb");
  if (file) {
    fwrite(state.download.zip, 1, state.download.zip_size, file);
    fclose(file);
    printf("Skybox saved to skybox.zip\n");
  }
  else {
    fprintf(stderr, "Could not write skybox.zip\n");
  }
#endif
}

static void download_update(wgpu_context_t* wgpu_context)
{
  if (!state.download.active) {
    return;
  }
  if (state.download.failed) {
    fprintf(stderr, "Skybox download failed\n");
    download_cleanup();
    return;
  }
  if (!state.download.mapped) {
    return;
  }
  const uint32_t size = state.download.size;
  const uint32_t face = state.download.face;
  const uint8_t* data = (const uint8_t*)wgpuBufferGetConstMappedRange(
    state.download.map_buffer, 0, (size_t)size * size * 4u);
  if (!data) {
    state.download.failed = true;
    return;
  }
  download_add_face(face, data);
  wgpuBufferUnmap(state.download.map_buffer);
  state.download.mapped = false;

  if (++state.download.face < SKY_FACE_COUNT) {
    download_request_face(wgpu_context);
    return;
  }
  if (state.download.with_cubemap) {
    download_add_cubemap();
  }
  zip_finish();
  if (!state.download.failed) {
    download_save();
  }
  download_cleanup();
}

/* -------------------------------------------------------------------------- *
 * Settings in the page URL, like space-3d (WebAssembly only)
 * -------------------------------------------------------------------------- */

#ifdef __WAJIC__
WAJIC(void, JSGetUrlHash, (char* out, int size), {
  var hash = location.hash.slice(1);
  try {
    hash = decodeURIComponent(hash);
  }
  catch (e) {
  }
  MStrPut(hash, out, size);
});

WAJIC(void, JSSetUrlHash, (const char* hash),
      { history.replaceState(null, "", "#" + encodeURI(MStrGet(hash))); });

static void read_url_settings(void)
{
  char hash[512] = {0};
  JSGetUrlHash(hash, (int)sizeof(hash));
  for (char* item = strtok(hash, "&"); item; item = strtok(NULL, "&")) {
    char* value = strchr(item, '=');
    if (!value) {
      continue;
    }
    *value++         = '\0';
    const bool truth = strcmp(value, "true") == 0;
    if (strcmp(item, "seed") == 0) {
      snprintf(state.space.seed, SEED_MAX, "%s", value);
    }
    else if (strcmp(item, "ship") == 0) {
      snprintf(state.ship.seed, SEED_MAX, "%s", value);
    }
    else if (strcmp(item, "fov") == 0) {
      state.space.fov = CLAMP(atoi(value), 10, 150);
    }
    else if (strcmp(item, "pointStars") == 0) {
      state.space.point_stars = truth;
    }
    else if (strcmp(item, "stars") == 0) {
      state.space.stars = truth;
    }
    else if (strcmp(item, "sun") == 0) {
      state.space.sun = truth;
    }
    else if (strcmp(item, "nebulae") == 0) {
      state.space.nebulae = truth;
    }
    else if (strcmp(item, "animationSpeed") == 0) {
      state.space.animation_speed = (float)atof(value);
    }
    else if (strcmp(item, "resolution") == 0) {
      for (uint32_t i = 0; i < ARRAY_SIZE(sky_resolutions); ++i) {
        if (sky_resolutions[i] == (uint32_t)atoi(value)) {
          state.space.resolution_index = (int32_t)i;
        }
      }
    }
  }
}
#endif

static void write_url_settings(void)
{
#ifdef __WAJIC__
  char hash[512];
  snprintf(hash, sizeof(hash),
           "seed=%s&fov=%d&pointStars=%s&stars=%s&sun=%s&nebulae=%s"
           "&resolution=%u&animationSpeed=%g&ship=%s",
           state.space.seed, (int)state.space.fov,
           state.space.point_stars ? "true" : "false",
           state.space.stars ? "true" : "false",
           state.space.sun ? "true" : "false",
           state.space.nebulae ? "true" : "false",
           sky_resolutions[state.space.resolution_index],
           (double)state.space.animation_speed, state.ship.seed);
  JSSetUrlHash(hash);
#endif
}

/* -------------------------------------------------------------------------- *
 * Asynchronous hull texture loading
 * -------------------------------------------------------------------------- */

static void hull_fetch_callback(const sfetch_response_t* response);

/* The files are fetched one after the other so that they can share one buffer
 * (WAjic's sfetch starts every request immediately) */
static void hull_fetch_send(uint32_t index)
{
  if (index >= SHIP_TEXTURE_COUNT) {
    return;
  }
  sfetch_send(&(sfetch_request_t){
    .path     = state.hull.paths[index],
    .callback = hull_fetch_callback,
    .buffer
    = {.ptr = state.hull.file_buffer, .size = state.hull.file_buffer_size},
    .user_data = {.ptr = &index, .size = sizeof(index)},
  });
}

static void hull_fetch_callback(const sfetch_response_t* response)
{
  const uint32_t index = *(const uint32_t*)response->user_data;
  if (response->fetched) {
    int width = 0, height = 0, channels = 0;
    uint8_t* pixels = image_pixels_from_memory(
      (const uint8_t*)response->data.ptr, (int)response->data.size, &width,
      &height, &channels, 4);
    if (pixels) {
      wgpu_destroy_texture(&state.hull.textures[index]);
      state.hull.textures[index] = wgpu_create_texture(
        state.wgpu_context,
        &(wgpu_texture_desc_t){
          .extent = {(uint32_t)width, (uint32_t)height, 1},
          .format = state.hull.formats[index],
          .pixels = {.ptr = pixels, .size = (size_t)width * height * 4u},
          .generate_mipmaps = 1,
        });
      state.hull.dirty = true;
      image_free(pixels);
    }
    else {
      fprintf(stderr, "Could not decode %s\n", state.hull.paths[index]);
    }
  }
  else if (response->failed) {
    fprintf(stderr, "Could not load %s (error %d)\n", state.hull.paths[index],
            (int)response->error_code);
  }
  if (response->finished) {
    hull_fetch_send(index + 1u);
  }
}

static void load_hull_textures(void)
{
  size_t size = 0;
  for (uint32_t i = 0; i < SHIP_TEXTURE_COUNT; ++i) {
    size_t file_size = TEXTURE_FILE_BUFFER_SIZE;
#ifndef __WAJIC__
    struct stat info;
    if (stat(state.hull.paths[i], &info) == 0 && info.st_size > 0) {
      file_size = (size_t)info.st_size;
    }
#endif
    size = MAX(size, file_size);
  }
  /* One buffer, sized for the largest file */
  state.hull.file_buffer      = (uint8_t*)malloc(size);
  state.hull.file_buffer_size = size;
  if (state.hull.file_buffer) {
    hull_fetch_send(0);
  }
}

/* -------------------------------------------------------------------------- *
 * GUI
 * -------------------------------------------------------------------------- */

static void request_new_sky(void)
{
  state.sky.dirty = true;
  write_url_settings();
}

static void request_new_ship(void)
{
  state.model.dirty = true;
  write_url_settings();
}

static void render_space_gui(wgpu_context_t* wgpu_context)
{
  igInputText("Seed", state.space.seed, SEED_MAX, 0, NULL, NULL);
  if (igIsItemDeactivatedAfterEdit()) {
    request_new_sky();
  }
  if (imgui_overlay_button("Randomize seed")) {
    generate_random_seed(&state.ui_rng, state.space.seed);
    request_new_sky();
  }
  if (imgui_overlay_slider_int("Field of view \xC2\xB0", &state.space.fov, 10,
                               150)) {
    write_url_settings();
  }
  bool changed
    = imgui_overlay_checkbox("Point stars", &state.space.point_stars);
  changed |= imgui_overlay_checkbox("Bright stars", &state.space.stars);
  changed |= imgui_overlay_checkbox("Sun", &state.space.sun);
  changed |= imgui_overlay_checkbox("Nebulae", &state.space.nebulae);
  changed |= imgui_overlay_combo_box(
    "Resolution", &state.space.resolution_index, sky_resolution_names,
    (uint32_t)ARRAY_SIZE(sky_resolution_names));
  if (changed) {
    request_new_sky();
  }
  if (imgui_overlay_slider_float(
        "Animation speed", &state.space.animation_speed, 0.0f, 10.0f, "%.2f")) {
    write_url_settings();
  }
  if (state.download.active) {
    igText("Saving skybox... %u/%u", state.download.face, SKY_FACE_COUNT);
  }
  else if (imgui_overlay_button("Download skybox")) {
    download_start(wgpu_context);
  }
}

static void render_ship_gui(void)
{
  ship_params_t* ship = &state.ship;
  igInputText("Ship seed", ship->seed, SEED_MAX, 0, NULL, NULL);
  if (igIsItemDeactivatedAfterEdit()) {
    request_new_ship();
  }
  if (imgui_overlay_button("Randomize ship")) {
    generate_random_seed(&state.ui_rng, ship->seed);
    request_new_ship();
  }
  bool changed = imgui_overlay_slider_int("Min hull segments",
                                          &ship->hull_segments_min, 0, 16);
  changed |= imgui_overlay_slider_int("Max hull segments",
                                      &ship->hull_segments_max, 1, 17);
  changed |= imgui_overlay_checkbox("Asymmetry segments",
                                    &ship->create_asymmetry_segments);
  changed |= imgui_overlay_slider_int("Min asymmetry",
                                      &ship->asymmetry_segments_min, 1, 16);
  changed |= imgui_overlay_slider_int("Max asymmetry",
                                      &ship->asymmetry_segments_max, 2, 17);
  changed |= imgui_overlay_checkbox("Face detail", &ship->create_face_detail);
  changed |= imgui_overlay_checkbox("Horizontal symmetry",
                                    &ship->allow_horizontal_symmetry);
  changed |= imgui_overlay_checkbox("Vertical symmetry",
                                    &ship->allow_vertical_symmetry);
  changed |= imgui_overlay_checkbox("Bevel", &ship->apply_bevel);
  changed |= imgui_overlay_checkbox("Materials", &ship->assign_materials);
  if (changed) {
    request_new_ship();
  }
  igText("%u faces, %u triangles", state.model.face_count,
         state.model.render_mesh.indices.count / 3u);
  igText("Generated in %.2f ms", (double)state.model.generation_ms);
}

static void render_gui(wgpu_context_t* wgpu_context)
{
  /* Top left corner; "Once" also overrides a position saved in imgui.ini */
  igSetNextWindowPos((ImVec2){16.0f, 16.0f}, ImGuiCond_Once,
                     (ImVec2){0.0f, 0.0f});
  igSetNextWindowSize((ImVec2){320.0f, 430.0f}, ImGuiCond_FirstUseEver);
  igBegin("Spaceship Generator", NULL, ImGuiWindowFlags_None);
  igPushItemWidth(150.0f);
  if (igCollapsingHeader_BoolPtr("Spaceship", NULL,
                                 ImGuiTreeNodeFlags_DefaultOpen)) {
    render_ship_gui();
  }
  if (igCollapsingHeader_BoolPtr("Space scene", NULL,
                                 ImGuiTreeNodeFlags_DefaultOpen)) {
    render_space_gui(wgpu_context);
  }
  if (igCollapsingHeader_BoolPtr("Rendering", NULL, ImGuiTreeNodeFlags_None)) {
    imgui_overlay_slider_float("Exposure", &state.settings.exposure, 0.1f, 4.0f,
                               "%.2f");
    imgui_overlay_slider_float("Emission", &state.settings.emission, 0.0f,
                               10.0f, "%.2f");
    imgui_overlay_slider_float("Bloom", &state.settings.bloom, 0.0f, 2.0f,
                               "%.2f");
    imgui_overlay_slider_float("Sun light", &state.settings.light_intensity,
                               0.0f, 10.0f, "%.2f");
    imgui_overlay_slider_float("Sky light", &state.settings.ambient_intensity,
                               0.0f, 4.0f, "%.2f");
    imgui_overlay_checkbox("Face previews", &state.settings.show_faces);
  }
  igTextDisabled("Drag: orbit, scroll: zoom, space: hide");
  igPopItemWidth();
  igEnd();
}

/* -------------------------------------------------------------------------- *
 * Input
 * -------------------------------------------------------------------------- */

static void input_event_cb(struct wgpu_context_t* wgpu_context,
                           const input_event_t* input_event)
{
  if (!state.initialized) {
    return;
  }
  imgui_overlay_handle_input(wgpu_context, input_event);
  const bool gui_mouse
    = state.settings.show_gui && imgui_overlay_want_capture_mouse();

  switch (input_event->type) {
    case INPUT_EVENT_TYPE_KEY_DOWN:
      if (input_event->key_code == KEY_SPACE
          && !(state.settings.show_gui
               && imgui_overlay_want_capture_keyboard())) {
        state.settings.show_gui = !state.settings.show_gui;
      }
      break;
    case INPUT_EVENT_TYPE_MOUSE_SCROLL:
      if (!gui_mouse) {
        state.camera.zoom *= powf(SCROLL_ZOOM_STEP, input_event->scroll_y);
        state.camera.zoom = CLAMP(state.camera.zoom, 0.2f, 5.0f);
      }
      break;
    case INPUT_EVENT_TYPE_MOUSE_MOVE:
      if (!gui_mouse && input_event->mouse_btn_pressed
          && input_event->mouse_button == BUTTON_LEFT) {
        camera_on_input_event(&state.camera.user, input_event);
      }
      break;
    default:
      break;
  }
}

/* -------------------------------------------------------------------------- *
 * Per frame updates
 * -------------------------------------------------------------------------- */

static void get_light(vec3 direction, vec3 color)
{
  if (state.sky.has_sun) {
    glm_vec3_copy(state.sky.sun_dir, direction);
    glm_vec3_lerp(state.sky.sun_color, (vec3){1.0f, 1.0f, 1.0f}, 0.5f, color);
  }
  else {
    glm_vec3_copy((vec3){0.4f, 0.7f, 0.6f}, direction);
    glm_vec3_normalize(direction);
    glm_vec3_copy((vec3){1.0f, 0.97f, 0.92f}, color);
  }
}

/* Blender is Z up: map (x, y, z) to (x, z, -y) */
static void model_matrix(mat4 out)
{
  glm_mat4_zero(out);
  out[0][0] = 1.0f;
  out[1][2] = -1.0f;
  out[2][1] = 1.0f;
  out[3][3] = 1.0f;
}

/* Orthographic light camera around the ship's bounding sphere, depth 0..1 */
static void light_matrix(mat4 out)
{
  vec3 direction, color;
  get_light(direction, color);
  const float r = MAX(state.model.render_mesh.radius, 0.5f) * 1.05f;
  vec3 eye;
  glm_vec3_scale(direction, 2.0f * r, eye);
  mat4 view, projection = GLM_MAT4_ZERO_INIT;
  glm_lookat(eye, (vec3){0.0f, 0.0f, 0.0f},
             fabsf(direction[1]) > 0.99f ? (vec3){1.0f, 0.0f, 0.0f} :
                                           (vec3){0.0f, 1.0f, 0.0f},
             view);
  const float near_z = 0.5f * r, far_z = 3.5f * r;
  projection[0][0] = 1.0f / r;
  projection[1][1] = 1.0f / r;
  projection[2][2] = -1.0f / (far_z - near_z);
  projection[3][2] = -near_z / (far_z - near_z);
  projection[3][3] = 1.0f;
  glm_mat4_mul(projection, view, out);
}

static void update_uniforms(wgpu_context_t* wgpu_context)
{
  /* space-3d looks at (cos t, sin 0.555t, sin t), advancing every frame */
  state.camera.tick += SKY_TICK_STEP * (double)state.space.animation_speed;
  const double t = state.camera.tick;
  vec3 look      = {(float)cos(t), (float)sin(t * 0.555), (float)sin(t)};
  glm_vec3_normalize(look);
  const float pitch = glm_deg(-asinf(look[1]));
  const float yaw   = glm_deg(atan2f(look[0], -look[2]));

  const float fov    = glm_rad((float)state.space.fov);
  const float aspect = (float)state.render.width / (float)state.render.height;
  const float tan_y  = tanf(fov * 0.5f);
  const float tan_x  = tan_y * aspect;

  const float radius   = MAX(state.model.render_mesh.radius, 0.5f);
  const float distance = MAX(radius * 1.1f, radius * 1.15f / MIN(tan_y, tan_x))
                         * state.camera.zoom;
  camera_t* camera     = &state.camera.view;
  camera_set_translation(camera, (vec3){0.0f, 0.0f, -distance});
  const float tilt
    = CLAMP(pitch + state.camera.user.rotation[0], -89.0f, 89.0f);
  /* Do not let the offset wind up beyond the limit */
  state.camera.user.rotation[0] = tilt - pitch;
  camera_set_rotation(camera,
                      (vec3){tilt, yaw + state.camera.user.rotation[1], 0.0f});

  vec4* view   = camera->matrices.view;
  vec3 right   = {view[0][0], view[1][0], view[2][0]};
  vec3 up      = {view[0][1], view[1][1], view[2][1]};
  vec3 forward = {-view[0][2], -view[1][2], -view[2][2]};

  /* Ship uniforms */
  ship_uniform_t ship = {0};
  mat4 projection;
  const float far_z = distance + radius * 4.0f;
  perspective_zo(&projection, fov, aspect, 0.05f, &far_z);
  glm_mat4_mul(projection, camera->matrices.view, ship.view_proj);
  model_matrix(ship.model);
  light_matrix(ship.light_view_proj);
  glm_vec3_scale(forward, -distance, ship.camera_pos);
  ship.camera_obj[0] = ship.camera_pos[0];
  ship.camera_obj[1] = -ship.camera_pos[2];
  ship.camera_obj[2] = ship.camera_pos[1];
  get_light(ship.sun_dir, ship.sun_color);
  ship.sun_dir[3]   = state.settings.light_intensity;
  ship.sun_color[3] = state.settings.ambient_intensity;
  /* A dim fill light following the camera keeps the ship readable */
  glm_vec3_scale(forward, -1.0f, ship.fill_dir);
  glm_vec3_muladds(right, -0.6f, ship.fill_dir);
  glm_vec3_muladds(up, 0.3f, ship.fill_dir);
  glm_vec3_normalize(ship.fill_dir);
  glm_vec4_copy((vec4){0.35f, 0.4f, 0.5f, 0.6f}, ship.fill_color);
  glm_vec3_copy(state.model.appearance.hull_color, ship.hull_color);
  glm_vec3_copy(state.model.appearance.glow_color, ship.glow_color);
  ship.glow_color[3] = state.settings.emission;
  wgpuQueueWriteBuffer(wgpu_context->queue, state.render.ship_uniform_buffer, 0,
                       &ship, sizeof(ship));
  if (state.render.shadow_dirty) {
    mat4 shadow;
    glm_mat4_mul(ship.light_view_proj, ship.model, shadow);
    wgpuQueueWriteBuffer(wgpu_context->queue,
                         state.render.shadow_uniform_buffer, 0, shadow,
                         sizeof(shadow));
  }

  /* Composite uniforms */
  composite_uniform_t composite = {0};
  glm_vec3_copy(right, composite.right);
  glm_vec3_copy(up, composite.up);
  glm_vec3_copy(forward, composite.forward);
  composite.right[3]   = tan_x;
  composite.up[3]      = tan_y;
  composite.forward[3] = state.settings.exposure;
  composite.params[0]  = (float)state.render.width;
  composite.params[1]  = (float)state.render.height;
  composite.params[2]  = state.settings.bloom;
  const bool srgb
    = wgpu_context->render_format == WGPUTextureFormat_BGRA8UnormSrgb
      || wgpu_context->render_format == WGPUTextureFormat_RGBA8UnormSrgb;
  composite.params[3]
    = (float)((state.settings.show_faces ? 1 : 0) | (srgb ? 2 : 0));
  wgpuQueueWriteBuffer(wgpu_context->queue,
                       state.render.composite_uniform_buffer, 0, &composite,
                       sizeof(composite));
}

static void encode_shadow_pass(WGPUCommandEncoder encoder)
{
  WGPURenderPassDepthStencilAttachment depth = {
    .view            = state.render.shadow_view,
    .depthLoadOp     = WGPULoadOp_Clear,
    .depthStoreOp    = WGPUStoreOp_Store,
    .depthClearValue = 1.0f,
  };
  WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(
    encoder, &(WGPURenderPassDescriptor){.depthStencilAttachment = &depth});
  const uint32_t index_count = state.model.render_mesh.indices.count;
  if (index_count) {
    wgpuRenderPassEncoderSetPipeline(pass, state.render.shadow_pipeline);
    wgpuRenderPassEncoderSetBindGroup(pass, 0, state.render.shadow_bind_group,
                                      0, NULL);
    wgpuRenderPassEncoderSetVertexBuffer(pass, 0, state.model.vertex_buffer, 0,
                                         WGPU_WHOLE_SIZE);
    wgpuRenderPassEncoderSetIndexBuffer(pass, state.model.index_buffer,
                                        WGPUIndexFormat_Uint32, 0,
                                        WGPU_WHOLE_SIZE);
    wgpuRenderPassEncoderDrawIndexed(pass, index_count, 1, 0, 0, 0);
  }
  wgpuRenderPassEncoderEnd(pass);
  wgpuRenderPassEncoderRelease(pass);
}

static void encode_scene_pass(WGPUCommandEncoder encoder)
{
  WGPURenderPassColorAttachment color = {
    .view          = state.render.msaa_view,
    .resolveTarget = state.render.hdr_view,
    .depthSlice    = WGPU_DEPTH_SLICE_UNDEFINED,
    .loadOp        = WGPULoadOp_Clear,
    .storeOp       = WGPUStoreOp_Discard,
  };
  WGPURenderPassDepthStencilAttachment depth = {
    .view            = state.render.depth_view,
    .depthLoadOp     = WGPULoadOp_Clear,
    .depthStoreOp    = WGPUStoreOp_Discard,
    .depthClearValue = 1.0f,
  };
  WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(
    encoder, &(WGPURenderPassDescriptor){
               .colorAttachmentCount   = 1,
               .colorAttachments       = &color,
               .depthStencilAttachment = &depth,
             });
  if (state.render.ship_bundle) {
    wgpuRenderPassEncoderExecuteBundles(pass, 1, &state.render.ship_bundle);
  }
  wgpuRenderPassEncoderEnd(pass);
  wgpuRenderPassEncoderRelease(pass);
}

/* -------------------------------------------------------------------------- *
 * Frame, init, shutdown
 * -------------------------------------------------------------------------- */

static int frame(struct wgpu_context_t* wgpu_context)
{
  if (!state.initialized) {
    return EXIT_FAILURE;
  }
  sfetch_dowork();
  if (state.hull.dirty) {
    state.hull.dirty = false;
    init_ship_material_bind_group(wgpu_context);
    record_ship_bundle(wgpu_context);
  }
  if (state.render.width != (uint32_t)MAX(wgpu_context->width, 1)
      || state.render.height != (uint32_t)MAX(wgpu_context->height, 1)) {
    init_targets(wgpu_context);
  }

  /* GUI first, so that its changes are applied in this frame */
  const uint64_t now = wgpu_now_ns();
  const float delta_time
    = state.last_frame_time ?
        (float)stm_sec(stm_diff(now, state.last_frame_time)) :
        1.0f / 60.0f;
  state.last_frame_time = now;
  const bool show_gui   = state.settings.show_gui;
  if (show_gui) {
    imgui_overlay_new_frame(wgpu_context, delta_time);
    render_gui(wgpu_context);
  }
  download_update(wgpu_context);

  if (state.sky.dirty && !state.download.active) {
    state.sky.dirty = false;
    if (state.sky.resolution != sky_resolutions[state.space.resolution_index]) {
      init_sky_textures(wgpu_context);
      init_environment_bind_groups(wgpu_context);
      init_composite_bind_group(wgpu_context);
    }
    sky_regenerate(wgpu_context);
  }
  if (state.model.dirty) {
    state.model.dirty = false;
    generate_ship(wgpu_context);
  }
  /* One face per frame keeps the application responsive at 4096 */
  if (state.sky.next_face < SKY_FACE_COUNT) {
    sky_render_face(wgpu_context, state.sky.next_face);
    if (++state.sky.next_face == SKY_FACE_COUNT) {
      update_environment(wgpu_context);
    }
  }

  update_uniforms(wgpu_context);

  WGPUCommandEncoder encoder
    = wgpuDeviceCreateCommandEncoder(wgpu_context->device, NULL);
  if (state.render.shadow_dirty) {
    encode_shadow_pass(encoder);
    state.render.shadow_dirty = false;
  }
  encode_scene_pass(encoder);
  encode_bloom(encoder);
  WGPURenderPassEncoder pass
    = begin_color_pass(encoder, wgpu_context->swapchain_view, 0,
                       WGPULoadOp_Clear, WGPUStoreOp_Store, 1.0);
  wgpuRenderPassEncoderSetPipeline(pass, state.render.composite_pipeline);
  wgpuRenderPassEncoderSetBindGroup(pass, 0, state.render.composite_bind_group,
                                    0, NULL);
  wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
  wgpuRenderPassEncoderEnd(pass);
  wgpuRenderPassEncoderRelease(pass);
  submit_encoder(wgpu_context, encoder);

  if (show_gui) {
    imgui_overlay_render(wgpu_context);
  }
  return EXIT_SUCCESS;
}

static void init_seeds(void)
{
  char seed[32];
  snprintf(seed, sizeof(seed), "%u", wgpu_random_seed());
  py_seed_string(&state.ui_rng, seed);
  if (!state.space.seed[0]) {
    generate_random_seed(&state.ui_rng, state.space.seed);
  }
  if (!state.ship.seed[0]) {
    generate_random_seed(&state.ui_rng, state.ship.seed);
  }
}

static int init(struct wgpu_context_t* wgpu_context)
{
  if (!wgpu_context) {
    return EXIT_FAILURE;
  }
  stm_setup();
  sfetch_setup(&(sfetch_desc_t){
    .max_requests = SHIP_TEXTURE_COUNT,
    .num_channels = 1,
    .num_lanes    = 1,
#ifndef __WAJIC__
    .logger.func = slog_func,
#endif
  });
  state.wgpu_context = wgpu_context;
#ifdef __WAJIC__
  read_url_settings();
#endif
  init_seeds();

  camera_init(&state.camera.view);
  camera_init(&state.camera.user);
  camera_set_rotation_speed(&state.camera.user, ROTATE_SPEED);
  /* The view follows the mouse: drag right or down to pull the scene along */
  state.camera.user.invert_dx = true;
  state.camera.user.invert_dy = true;
  ssg_init_icosphere(&state.model.generator);

  init_sky_pipelines(wgpu_context);
  init_point_star_buffer(wgpu_context);
  init_sky_textures(wgpu_context);
  init_ship_pipelines(wgpu_context);
  init_ship_resources(wgpu_context);
  init_environment(wgpu_context);
  init_environment_bind_groups(wgpu_context);
  init_hull_textures(wgpu_context);
  init_ship_material_bind_group(wgpu_context);
  init_post_pipelines(wgpu_context);
  init_targets(wgpu_context);

  const char* readback_parts[] = {readback_shader_wgsl};
  WGPUShaderModule readback    = create_shader(wgpu_context, readback_parts, 1);
  state.download.pipeline      = wgpuDeviceCreateComputePipeline(
    wgpu_context->device,
    &(WGPUComputePipelineDescriptor){
      .label   = STRVIEW("Download - Readback"),
      .compute = {.module = readback, .entryPoint = STRVIEW("cs_main")},
    });
  wgpuShaderModuleRelease(readback);
  state.download.params_buffer
    = create_buffer(wgpu_context, "Download - Parameters", 16,
                    WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);

  imgui_overlay_init(wgpu_context);
  load_hull_textures();

  state.sky.dirty   = true;
  state.model.dirty = true;
  write_url_settings();
  state.initialized = true;
  return EXIT_SUCCESS;
}

static void shutdown(struct wgpu_context_t* wgpu_context)
{
  UNUSED_VAR(wgpu_context);
  imgui_overlay_shutdown();
  sfetch_shutdown();
  free(state.hull.file_buffer);
  download_cleanup();
  ssg_free(&state.model.generator);
  render_mesh_free(&state.model.render_mesh);

  WGPU_RELEASE_RESOURCE(ComputePipeline, state.download.pipeline)
  WGPU_RELEASE_RESOURCE(Buffer, state.download.params_buffer)

  destroy_targets();
  WGPU_RELEASE_RESOURCE(RenderBundle, state.render.ship_bundle)
  WGPU_RELEASE_RESOURCE(BindGroup, state.render.ship_frame_bind_group)
  WGPU_RELEASE_RESOURCE(BindGroup, state.render.ship_material_bind_group)
  WGPU_RELEASE_RESOURCE(BindGroup, state.render.shadow_bind_group)
  WGPU_RELEASE_RESOURCE(RenderPipeline, state.render.ship_pipeline)
  WGPU_RELEASE_RESOURCE(RenderPipeline, state.render.shadow_pipeline)
  WGPU_RELEASE_RESOURCE(RenderPipeline, state.render.bloom_prefilter_pipeline)
  WGPU_RELEASE_RESOURCE(RenderPipeline, state.render.bloom_down_pipeline)
  WGPU_RELEASE_RESOURCE(RenderPipeline, state.render.bloom_up_pipeline)
  WGPU_RELEASE_RESOURCE(RenderPipeline, state.render.composite_pipeline)
  WGPU_RELEASE_RESOURCE(TextureView, state.render.shadow_view)
  WGPU_RELEASE_RESOURCE(Texture, state.render.shadow_texture)
  WGPU_RELEASE_RESOURCE(Sampler, state.render.shadow_sampler)
  WGPU_RELEASE_RESOURCE(Sampler, state.render.hull_sampler)
  WGPU_RELEASE_RESOURCE(Sampler, state.render.linear_sampler)
  WGPU_RELEASE_RESOURCE(Buffer, state.render.ship_uniform_buffer)
  WGPU_RELEASE_RESOURCE(Buffer, state.render.shadow_uniform_buffer)
  WGPU_RELEASE_RESOURCE(Buffer, state.render.composite_uniform_buffer)
  WGPU_RELEASE_RESOURCE(Buffer, state.model.vertex_buffer)
  WGPU_RELEASE_RESOURCE(Buffer, state.model.index_buffer)
  for (uint32_t i = 0; i < SHIP_TEXTURE_COUNT; ++i) {
    wgpu_destroy_texture(&state.hull.textures[i]);
  }

  for (uint32_t m = 0; m < ENV_MIP_COUNT; ++m) {
    WGPU_RELEASE_RESOURCE(BindGroup, state.env.prefilter_bind_groups[m])
    WGPU_RELEASE_RESOURCE(TextureView, state.env.mip_views[m])
  }
  WGPU_RELEASE_RESOURCE(BindGroup, state.env.sh_bind_group)
  WGPU_RELEASE_RESOURCE(TextureView, state.env.cube_view)
  WGPU_RELEASE_RESOURCE(Texture, state.env.texture)
  WGPU_RELEASE_RESOURCE(Buffer, state.env.params_buffer)
  WGPU_RELEASE_RESOURCE(Buffer, state.env.sh_buffer)
  WGPU_RELEASE_RESOURCE(ComputePipeline, state.env.prefilter_pipeline)
  WGPU_RELEASE_RESOURCE(ComputePipeline, state.env.sh_pipeline)

  destroy_sky_textures();
  WGPU_RELEASE_RESOURCE(BindGroup, state.sky.bind_group)
  WGPU_RELEASE_RESOURCE(BindGroupLayout, state.sky.bind_group_layout)
  WGPU_RELEASE_RESOURCE(Buffer, state.sky.point_star_buffer)
  WGPU_RELEASE_RESOURCE(Buffer, state.sky.star_buffer)
  WGPU_RELEASE_RESOURCE(Buffer, state.sky.uniform_buffer)
  WGPU_RELEASE_RESOURCE(RenderPipeline, state.sky.point_pipeline)
  WGPU_RELEASE_RESOURCE(RenderPipeline, state.sky.star_pipeline)
  WGPU_RELEASE_RESOURCE(RenderPipeline, state.sky.nebula_pipeline)
  WGPU_RELEASE_RESOURCE(RenderPipeline, state.sky.sun_pipeline)
}

#ifdef __WAJIC__
int main(void)
{
#else
int main(int argc, char* argv[])
{
  if (argc > 1) {
    snprintf(state.ship.seed, SEED_MAX, "%s", argv[1]);
  }
  if (argc > 2) {
    snprintf(state.space.seed, SEED_MAX, "%s", argv[2]);
  }
#endif
  wgpu_start(&(wgpu_desc_t){
    .title           = "Spaceship Generator",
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
 * -------------------------------------------------------------------------- */

// clang-format off
static const char* sky_common_shader_wgsl = CODE(
  struct Face {
    forward : vec4f,
    right : vec4f,
    up : vec4f,
    size : vec4f,
  }
  struct Draw {
    model : mat4x4f,
    p0 : vec4f,
    p1 : vec4f,
    p2 : vec4f,
  }
  @group(0) @binding(0) var<uniform> face : Face;
  @group(0) @binding(1) var<uniform> draw : Draw;

  /* space-3d's projection: 90 degrees, near 0.1, far 256. The faces are stored
   * bottom row first, like a WebGL framebuffer, so that the MSAA sample
   * positions cover the point stars exactly as in space-3d */
  fn project(p : vec3f) -> vec4f {
    let w = dot(p, face.forward.xyz);
    return vec4f(dot(p, face.right.xyz), -dot(p, face.up.xyz),
                 (256.0 / 255.9) * (w - 0.1), w);
  }

  /* View direction through a pixel center of the current face */
  fn face_direction(position : vec4f) -> vec3f {
    let ndc = position.xy / face.size.x * 2.0 - 1.0;
    return face.forward.xyz + ndc.x * face.right.xyz + ndc.y * face.up.xyz;
  }

  fn fullscreen_triangle(index : u32) -> vec4f {
    return vec4f(f32((index << 1u) & 2u) * 2.0 - 1.0,
                 f32(index & 2u) * 2.0 - 1.0, 0.0, 1.0);
  }

  fn quad_corner(index : u32) -> vec2f {
    return vec2f(f32(index & 1u), f32(index >> 1u)) * 2.0 - 1.0;
  }
);

static const char* point_stars_shader_wgsl = CODE(
  struct VertexOutput {
    @builtin(position) position : vec4f,
    @location(0) color : f32,
  }

  @vertex
  fn vs_main(@builtin(vertex_index) index : u32,
             @location(0) star : vec4f) -> VertexOutput {
    var v = vec3f(quad_corner(index) * 0.05, 0.0);
    let p = star.xyz;
    /* quatRotFromForward(): rotate -Z onto the star direction */
    let axis = cross(vec3f(0.0, 0.0, -1.0), p);
    let len = length(axis);
    if (len > 1e-6) {
      let k = axis / len;
      let c = clamp(-p.z, -1.0, 1.0);
      let s = sqrt(1.0 - c * c);
      v = v * c + cross(k, v) * s + k * dot(k, v) * (1.0 - c);
    }
    var out : VertexOutput;
    out.position = project((draw.model * vec4f(v + p * 128.0, 1.0)).xyz);
    out.color = star.w;
    return out;
  }

  @fragment
  fn fs_main(in : VertexOutput) -> @location(0) vec4f {
    return vec4f(vec3f(in.color), 1.0);
  }
);

/* star.glsl, restricted to a small quad around each star: outside of it the
 * alpha is below half an 8 bit step, so blending leaves the pixel unchanged */
static const char* stars_shader_wgsl = CODE(
  struct VertexOutput {
    @builtin(position) position : vec4f,
    @location(0) @interpolate(flat) star : vec4f,
  }

  @vertex
  fn vs_main(@builtin(vertex_index) index : u32,
             @location(0) star : vec4f) -> VertexOutput {
    var out : VertexOutput;
    out.star = star;
    let dir = star.xyz;
    if (dot(dir, face.forward.xyz) < 0.3) {
      out.position = vec4f(2.0, 2.0, 0.0, 1.0);
      return out;
    }
    let extent = 1.2 * sqrt(14.0 / star.w) + 2.0 / face.size.x;
    let helper = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0),
                        abs(dir.y) > 0.9);
    let t = normalize(cross(dir, helper));
    let b = cross(dir, t);
    let corner = quad_corner(index);
    out.position = project(dir + (t * corner.x + b * corner.y) * extent);
    return out;
  }

  @fragment
  fn fs_main(in : VertexOutput) -> @location(0) vec4f {
    let posn = normalize(face_direction(in.position));
    let d = 1.0 - clamp(dot(posn, normalize(in.star.xyz)), 0.0, 1.0);
    let i = exp(-d * in.star.w);
    return vec4f(vec3f(1.0) + i, clamp(i, 0.0, 1.0));
  }
);

/* Stefan Gustavson's classic Perlin noise (MIT), cnoise(vec4(p, 0)). With
 * w = 0 the fade factor of the fourth axis is zero, so only the eight corners
 * at w = 0 contribute. */
static const char* noise_shader_wgsl = CODE(
  fn mod289_3(x : vec3f) -> vec3f {
    return x - floor(x * (1.0 / 289.0)) * 289.0;
  }
  fn mod289_4(x : vec4f) -> vec4f {
    return x - floor(x * (1.0 / 289.0)) * 289.0;
  }
  fn permute(x : vec4f) -> vec4f {
    return mod289_4(((x * 34.0) + 1.0) * x);
  }
  fn fade(t : vec3f) -> vec3f {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
  }

  fn corners(ixy : vec4f, px : vec4f, py : vec4f, pz : f32) -> vec4f {
    var gx = ixy * (1.0 / 7.0);
    var gy = floor(gx) * (1.0 / 7.0);
    var gz = floor(gy) * (1.0 / 6.0);
    gx = fract(gx) - 0.5;
    gy = fract(gy) - 0.5;
    gz = fract(gz) - 0.5;
    let gw = vec4f(0.75) - abs(gx) - abs(gy) - abs(gz);
    let sw = step(gw, vec4f(0.0));
    gx -= sw * (step(vec4f(0.0), gx) - 0.5);
    gy -= sw * (step(vec4f(0.0), gy) - 0.5);
    let norm = 1.79284291400159
      - 0.85373472095314 * (gx * gx + gy * gy + gz * gz + gw * gw);
    return norm * (gx * px + gy * py + gz * pz);
  }

  fn cnoise(p : vec3f) -> f32 {
    let pi0 = mod289_3(floor(p));
    let pi1 = mod289_3(floor(p) + 1.0);
    let pf0 = fract(p);
    let pf1 = pf0 - 1.0;
    let ix = vec4f(pi0.x, pi1.x, pi0.x, pi1.x);
    let iy = vec4f(pi0.y, pi0.y, pi1.y, pi1.y);
    let ixy = permute(permute(ix) + iy);
    let px = vec4f(pf0.x, pf1.x, pf0.x, pf1.x);
    let py = vec4f(pf0.y, pf0.y, pf1.y, pf1.y);
    let n0 = corners(permute(permute(ixy + pi0.z)), px, py, pf0.z);
    let n1 = corners(permute(permute(ixy + pi1.z)), px, py, pf1.z);
    let f = fade(pf0);
    let n_z = mix(n0, n1, f.z);
    let n_yz = mix(n_z.xy, n_z.zw, f.y);
    return 2.2 * mix(n_yz.x, n_yz.y, f.x);
  }
);

static const char* nebula_shader_wgsl = CODE(
  fn noise(p : vec3f) -> f32 {
    return 0.5 * cnoise(p) + 0.5;
  }

  fn nebula(p : vec3f) -> f32 {
    var scale = 64.0; /* pow(2, steps) */
    var displace = vec3f(0.0);
    for (var i = 0; i < 6; i++) {
      displace = vec3f(noise(p.xyz * scale + displace),
                       noise(p.yzx * scale + displace),
                       noise(p.zxy * scale + displace));
      scale *= 0.5;
    }
    return noise(p * scale + displace);
  }

  @vertex
  fn vs_main(@builtin(vertex_index) index : u32)
    -> @builtin(position) vec4f {
    return fullscreen_triangle(index);
  }

  @fragment
  fn fs_main(@builtin(position) position : vec4f) -> @location(0) vec4f {
    let posn = normalize(face_direction(position)) * draw.p0.w;
    let c = min(1.0, nebula(posn + draw.p1.xyz) * draw.p1.w);
    return vec4f(draw.p0.xyz, pow(max(c, 0.0), draw.p2.x));
  }
);

static const char* sun_shader_wgsl = CODE(
  @vertex
  fn vs_main(@builtin(vertex_index) index : u32)
    -> @builtin(position) vec4f {
    return fullscreen_triangle(index);
  }

  @fragment
  fn fs_main(@builtin(position) position : vec4f) -> @location(0) vec4f {
    let posn = normalize(face_direction(position));
    let d = clamp(dot(posn, normalize(draw.p0.xyz)), 0.0, 1.0);
    let size = draw.p0.w;
    var c = smoothstep(1.0 - size * 32.0, 1.0 - size, d);
    c += pow(d, draw.p1.w) * 0.5;
    return vec4f(mix(draw.p1.xyz, vec3f(1.0), c), c);
  }
);

/* Lookup of the six space-3d face textures (same bases as sky_faces[]) */
static const char* cube_lookup_shader_wgsl = CODE(
  var<private> FACE_FORWARD : array<vec3f, 6> = array<vec3f, 6>(
    vec3f(0.0, 0.0, -1.0), vec3f(0.0, 0.0, 1.0), vec3f(-1.0, 0.0, 0.0),
    vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, -1.0, 0.0));
  var<private> FACE_RIGHT : array<vec3f, 6> = array<vec3f, 6>(
    vec3f(1.0, 0.0, 0.0), vec3f(-1.0, 0.0, 0.0), vec3f(0.0, 0.0, -1.0),
    vec3f(0.0, 0.0, 1.0), vec3f(1.0, 0.0, 0.0), vec3f(1.0, 0.0, 0.0));
  var<private> FACE_UP : array<vec3f, 6> = array<vec3f, 6>(
    vec3f(0.0, 1.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 1.0, 0.0),
    vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0), vec3f(0.0, 0.0, -1.0));

  fn sky_face(d : vec3f) -> u32 {
    let a = abs(d);
    if (a.z >= a.x && a.z >= a.y) {
      return select(1u, 0u, d.z < 0.0);
    }
    if (a.x >= a.y) {
      return select(3u, 2u, d.x < 0.0);
    }
    return select(5u, 4u, d.y > 0.0);
  }

  /* Texture coordinates in the faces (bottom row first) */
  fn face_uv(face : u32, d : vec3f) -> vec2f {
    let st = vec2f(dot(d, FACE_RIGHT[face]), dot(d, FACE_UP[face]))
      / dot(d, FACE_FORWARD[face]);
    return st * 0.5 + 0.5;
  }

  /* Derivative of face_uv() along the direction derivative dd */
  fn face_uv_grad(face : u32, d : vec3f, dd : vec3f) -> vec2f {
    let c = dot(d, FACE_FORWARD[face]);
    let st = vec2f(dot(d, FACE_RIGHT[face]), dot(d, FACE_UP[face])) / c;
    let dst = (vec2f(dot(dd, FACE_RIGHT[face]), dot(dd, FACE_UP[face]))
               - st * dot(dd, FACE_FORWARD[face])) / c;
    return dst * 0.5;
  }
);

static const char* prefilter_shader_wgsl = CODE(
  @group(0) @binding(0) var sky_sampler : sampler;
  @group(0) @binding(1) var sky_faces : texture_2d_array<f32>;
  @group(0) @binding(2) var<uniform> params : vec4f; /* roughness, size, */
  @group(0) @binding(3) var env : texture_storage_2d_array<rgba16float, write>;

  const PI = 3.14159265359;

  fn sample_linear(d : vec3f, level : f32) -> vec3f {
    let face = sky_face(d);
    let c = textureSampleLevel(sky_faces, sky_sampler, face_uv(face, d),
                               face, level).rgb;
    return pow(c, vec3f(2.2));
  }

  fn cube_direction(face : u32, uv : vec2f) -> vec3f {
    switch face {
      case 0u: { return vec3f(1.0, -uv.y, -uv.x); }
      case 1u: { return vec3f(-1.0, -uv.y, uv.x); }
      case 2u: { return vec3f(uv.x, 1.0, uv.y); }
      case 3u: { return vec3f(uv.x, -1.0, -uv.y); }
      case 4u: { return vec3f(uv.x, -uv.y, 1.0); }
      default: { return vec3f(-uv.x, -uv.y, -1.0); }
    }
  }

  /* GGX importance sampling with filtered samples */
  fn prefilter(n : vec3f, roughness : f32) -> vec3f {
    let a = roughness * roughness;
    let up = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0),
                    abs(n.z) < 0.999);
    let tx = normalize(cross(up, n));
    let ty = cross(n, tx);
    let count = u32(params.w);
    let texel = 4.0 * PI / (6.0 * params.z * params.z);
    var color = vec3f(0.0);
    var weight = 0.0;
    for (var i = 0u; i < count; i++) {
      let xi = vec2f(f32(i) / f32(count),
                     f32(reverseBits(i)) * 2.3283064365386963e-10);
      let cos_t = sqrt((1.0 - xi.y) / (1.0 + (a * a - 1.0) * xi.y));
      let sin_t = sqrt(1.0 - cos_t * cos_t);
      let phi = 2.0 * PI * xi.x;
      let h = tx * sin_t * cos(phi) + ty * sin_t * sin(phi) + n * cos_t;
      let l = 2.0 * dot(n, h) * h - n;
      let n_dot_l = dot(n, l);
      if (n_dot_l > 0.0) {
        let denom = cos_t * cos_t * (a * a - 1.0) + 1.0;
        let pdf = a * a / (PI * denom * denom) / 4.0;
        let lod = max(0.5 * log2(1.0 / (f32(count) * pdf * texel)) + 1.0, 0.0);
        color += sample_linear(l, lod) * n_dot_l;
        weight += n_dot_l;
      }
    }
    return color / max(weight, 1e-4);
  }

  @compute @workgroup_size(8, 8)
  fn cs_main(@builtin(global_invocation_id) id : vec3u) {
    let size = u32(params.y);
    if (id.x >= size || id.y >= size) {
      return;
    }
    let uv = (vec2f(id.xy) + 0.5) / params.y * 2.0 - 1.0;
    let n = normalize(cube_direction(id.z, uv));
    var color = vec3f(0.0);
    if (params.x == 0.0) {
      color = sample_linear(n, max(log2(params.z / params.y), 0.0));
    } else {
      color = prefilter(n, params.x);
    }
    textureStore(env, id.xy, id.z, vec4f(color, 1.0));
  }
);

/* Projects the sky on 9 spherical harmonics, convolved with the cosine lobe
 * divided by pi: one invocation per coefficient */
static const char* sh_shader_wgsl = CODE(
  @group(0) @binding(0) var sky_faces : texture_2d_array<f32>;
  @group(0) @binding(1) var<storage, read_write> sh : array<vec4f, 9>;

  fn basis(k : u32, d : vec3f) -> f32 {
    switch k {
      case 0u: { return 0.282095; }
      case 1u: { return 0.488603 * d.y; }
      case 2u: { return 0.488603 * d.z; }
      case 3u: { return 0.488603 * d.x; }
      case 4u: { return 1.092548 * d.x * d.y; }
      case 5u: { return 1.092548 * d.y * d.z; }
      case 6u: { return 0.315392 * (3.0 * d.z * d.z - 1.0); }
      case 7u: { return 1.092548 * d.x * d.z; }
      default: { return 0.546274 * (d.x * d.x - d.y * d.y); }
    }
  }

  fn face_direction(face : u32, st : vec2f) -> vec3f {
    switch face {
      case 0u: { return vec3f(st.x, -st.y, -1.0); }
      case 1u: { return vec3f(-st.x, -st.y, 1.0); }
      case 2u: { return vec3f(-1.0, -st.y, -st.x); }
      case 3u: { return vec3f(1.0, -st.y, st.x); }
      case 4u: { return vec3f(st.x, 1.0, -st.y); }
      default: { return vec3f(st.x, -1.0, st.y); }
    }
  }

  @compute @workgroup_size(1)
  fn cs_main(@builtin(global_invocation_id) id : vec3u) {
    let k = id.x;
    let level = u32(max(i32(log2(f32(textureDimensions(sky_faces).x))) - 5, 0));
    let n = textureDimensions(sky_faces, level).x;
    var sum = vec3f(0.0);
    for (var face = 0u; face < 6u; face++) {
      for (var y = 0u; y < n; y++) {
        for (var x = 0u; x < n; x++) {
          /* t is up: the faces are stored bottom row first */
          let st = ((vec2f(f32(x), f32(y)) + 0.5) / f32(n) * 2.0 - 1.0)
            * vec2f(1.0, -1.0);
          let d = face_direction(face, st);
          let len2 = dot(d, d);
          let solid_angle = 4.0 / f32(n * n) / (len2 * sqrt(len2));
          let c = textureLoad(sky_faces, vec2u(x, y), face, level).rgb;
          sum += pow(c, vec3f(2.2)) * basis(k, normalize(d)) * solid_angle;
        }
      }
    }
    let lobe = select(select(0.25, 2.0 / 3.0, k < 4u), 1.0, k == 0u);
    sh[k] = vec4f(sum * lobe, 0.0);
  }
);

static const char* readback_shader_wgsl = CODE(
  @group(0) @binding(0) var sky_faces : texture_2d_array<f32>;
  @group(0) @binding(1) var<storage, read_write> pixels : array<u32>;
  @group(0) @binding(2) var<uniform> params : vec4u; /* layer, size */

  @compute @workgroup_size(8, 8)
  fn cs_main(@builtin(global_invocation_id) id : vec3u) {
    if (id.x < params.y && id.y < params.y) {
      /* Top row first in the output */
      pixels[(params.y - 1u - id.y) * params.y + id.x]
        = pack4x8unorm(textureLoad(sky_faces, id.xy, params.x, 0));
    }
  }
);

static const char* ship_shader_wgsl_part1 = CODE(
  struct Frame {
    view_proj : mat4x4f,
    model : mat4x4f,
    light_view_proj : mat4x4f,
    camera_pos : vec4f,
    camera_obj : vec4f,
    sun_dir : vec4f,
    sun_color : vec4f,
    fill_dir : vec4f,
    fill_color : vec4f,
    hull_color : vec4f,
    glow_color : vec4f,
  }
  @group(0) @binding(0) var<uniform> frame : Frame;
  @group(1) @binding(0) var hull_sampler : sampler;
  @group(1) @binding(1) var normal_map : texture_2d<f32>;
  @group(1) @binding(2) var lights_diffuse : texture_2d<f32>;
  @group(1) @binding(3) var lights_emit : texture_2d<f32>;
  @group(1) @binding(4) var env_map : texture_cube<f32>;
  @group(1) @binding(5) var env_sampler : sampler;
  @group(1) @binding(6) var<storage, read> sh : array<vec4f, 9>;
  @group(1) @binding(7) var shadow_map : texture_depth_2d;
  @group(1) @binding(8) var shadow_sampler : sampler_comparison;

  const PI = 3.14159265359;
  const ROUGHNESS = 0.5;
  const F0 = 0.008; /* Blender "Specular" 0.1 */

  struct VertexOutput {
    @builtin(position) position : vec4f,
    @location(0) world : vec3f,
    @location(1) object : vec3f,
    @location(2) @interpolate(flat) material : u32,
  }

  @vertex
  fn vs_main(@location(0) position : vec3f,
             @location(1) material : u32) -> VertexOutput {
    var out : VertexOutput;
    let world = (frame.model * vec4f(position, 1.0)).xyz;
    out.position = frame.view_proj * vec4f(world, 1.0);
    out.world = world;
    out.object = position;
    out.material = material;
    return out;
  }

  fn irradiance(n : vec3f) -> vec3f {
    let e = sh[0].rgb * 0.282095
      + sh[1].rgb * 0.488603 * n.y + sh[2].rgb * 0.488603 * n.z
      + sh[3].rgb * 0.488603 * n.x + sh[4].rgb * 1.092548 * n.x * n.y
      + sh[5].rgb * 1.092548 * n.y * n.z
      + sh[6].rgb * 0.315392 * (3.0 * n.z * n.z - 1.0)
      + sh[7].rgb * 1.092548 * n.x * n.z
      + sh[8].rgb * 0.546274 * (n.x * n.x - n.y * n.y);
    return max(e, vec3f(0.0));
  }

  fn shadow_factor(world : vec3f) -> f32 {
    let clip = frame.light_view_proj * vec4f(world, 1.0);
    let uv = clip.xy * vec2f(0.5, -0.5) + 0.5;
    let texel = 1.0 / f32(textureDimensions(shadow_map).x);
    var lit = 0.0;
    for (var y = -1; y <= 1; y++) {
      for (var x = -1; x <= 1; x++) {
        lit += textureSampleCompareLevel(
          shadow_map, shadow_sampler, uv + vec2f(f32(x), f32(y)) * texel,
          clip.z - 0.002);
      }
    }
    return lit / 9.0;
  }
);

static const char* ship_shader_wgsl_part2 = CODE(
  /* Lambert + GGX for one directional light (intensity includes pi) */
  fn shade(n : vec3f, v : vec3f, l : vec3f, albedo : vec3f) -> vec3f {
    let n_dot_l = max(dot(n, l), 0.0);
    if (n_dot_l <= 0.0) {
      return vec3f(0.0);
    }
    let h = normalize(v + l);
    let n_dot_v = max(dot(n, v), 1e-3);
    let n_dot_h = max(dot(n, h), 0.0);
    let a2 = pow(ROUGHNESS, 4.0);
    let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    let d = a2 / (PI * denom * denom);
    let k = (ROUGHNESS + 1.0) * (ROUGHNESS + 1.0) / 8.0;
    let g = n_dot_l / (n_dot_l * (1.0 - k) + k)
      * (n_dot_v / (n_dot_v * (1.0 - k) + k));
    let f = F0 + (1.0 - F0) * pow(1.0 - max(dot(v, h), 0.0), 5.0);
    let specular = d * g * f / (4.0 * n_dot_l * n_dot_v) * PI;
    return (albedo * (1.0 - f) + specular) * n_dot_l;
  }

  /* Karis' analytic environment BRDF */
  fn env_brdf(n_dot_v : f32) -> f32 {
    let r = ROUGHNESS * vec4f(-1.0, -0.0275, -0.572, 0.022)
      + vec4f(1.0, 0.0425, 1.04, -0.04);
    let a004 = min(r.x * r.x, exp2(-9.28 * n_dot_v)) * r.x + r.y;
    let ab = vec2f(-1.04, 1.04) * a004 + r.zw;
    return F0 * ab.x + ab.y;
  }

  @fragment
  fn fs_main(in : VertexOutput) -> @location(0) vec4f {
    /* Flat shading: the face normal from screen space derivatives */
    let dx = dpdx(in.object);
    let dy = dpdy(in.object);
    var ng = normalize(cross(dy, dx));
    if (dot(ng, frame.camera_obj.xyz - in.object) < 0.0) {
      ng = -ng;
    }

    /* Blender's "BOX" projection in object space, one axis per face */
    let a = abs(ng);
    let s = select(vec3f(-1.0), vec3f(1.0), ng >= vec3f(0.0));
    var m_u = vec3f(0.0); /* texture u axis */
    var m_v = vec3f(0.0, 0.0, 1.0); /* texture v axis */
    if (a.x >= a.y && a.x >= a.z) {
      m_u = vec3f(0.0, s.x, 0.0);
    } else if (a.y >= a.z) {
      m_u = vec3f(-s.y, 0.0, 0.0);
    } else {
      m_u = vec3f(0.0, -s.z, 0.0);
      m_v = vec3f(1.0, 0.0, 0.0);
    }
    /* Images are stored top row first */
    let uv = vec2f(dot(in.object, m_u), -dot(in.object, m_v));
    let gx = vec2f(dot(dx, m_u), -dot(dx, m_v));
    let gy = vec2f(dot(dy, m_u), -dot(dy, m_v));
    let nm = textureSampleGrad(normal_map, hull_sampler, uv, gx, gy).xyz
      * 2.0 - 1.0;
    let diffuse = textureSampleGrad(lights_diffuse, hull_sampler, uv, gx, gy);
    let emit = textureSampleGrad(lights_emit, hull_sampler, uv, gx, gy).rgb;

    let strength = frame.glow_color.w;
    var albedo = frame.hull_color.rgb;
    var emission = vec3f(0.0);
    var normal_mapped = true;
    switch in.material {
      case 1u: { /* hull with emissive windows */
        albedo = mix(albedo, diffuse.rgb, diffuse.a);
        emission = emit * strength;
      }
      case 2u: { /* dark hull */
        albedo *= 0.3;
      }
      case 3u, 4u: { /* exhaust burn and glow discs */
        albedo = vec3f(0.8);
        emission = frame.glow_color.rgb * strength;
        normal_mapped = false;
      }
      case 5u: { /* materials disabled */
        albedo = vec3f(0.8);
        normal_mapped = false;
      }
      default: {}
    }

    var n_object = ng;
    if (normal_mapped) {
      n_object = normalize(m_u * nm.x + m_v * nm.y + ng * nm.z);
    }
    let n = normalize((frame.model * vec4f(n_object, 0.0)).xyz);
    let v = normalize(frame.camera_pos.xyz - in.world);
    let n_dot_v = max(dot(n, v), 1e-3);

    var color = shade(n, v, frame.sun_dir.xyz, albedo) * frame.sun_color.rgb
      * frame.sun_dir.w * shadow_factor(in.world);
    color += shade(n, v, frame.fill_dir.xyz, albedo) * frame.fill_color.rgb
      * frame.fill_color.w;
    let reflected = textureSampleLevel(env_map, env_sampler, reflect(-v, n),
                                       ROUGHNESS * 4.0).rgb;
    color += (albedo * (irradiance(n) + vec3f(0.03))
              + reflected * env_brdf(n_dot_v)) * frame.sun_color.w;
    return vec4f(color + emission, 1.0);
  }
);

static const char* shadow_shader_wgsl = CODE(
  @group(0) @binding(0) var<uniform> light_model_view_proj : mat4x4f;

  @vertex
  fn vs_main(@location(0) position : vec3f) -> @builtin(position) vec4f {
    return light_model_view_proj * vec4f(position, 1.0);
  }
);

static const char* fullscreen_shader_wgsl = CODE(
  struct FullscreenOutput {
    @builtin(position) position : vec4f,
    @location(0) uv : vec2f,
  }

  @vertex
  fn vs_main(@builtin(vertex_index) index : u32) -> FullscreenOutput {
    var out : FullscreenOutput;
    out.uv = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    out.position = vec4f(out.uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0),
                         0.0, 1.0);
    return out;
  }
);

/* 13 tap downsample and 3x3 tent upsample */
static const char* bloom_shader_wgsl = CODE(
  @group(0) @binding(0) var bloom_sampler : sampler;
  @group(0) @binding(1) var source : texture_2d<f32>;

  fn tap(uv : vec2f, offset : vec2f) -> vec3f {
    let texel = 1.0 / vec2f(textureDimensions(source));
    return textureSampleLevel(source, bloom_sampler, uv + offset * texel,
                              0.0).rgb;
  }

  fn downsample(uv : vec2f) -> vec3f {
    let center = tap(uv, vec2f(0.0));
    let inner = tap(uv, vec2f(-1.0, -1.0)) + tap(uv, vec2f(1.0, -1.0))
      + tap(uv, vec2f(-1.0, 1.0)) + tap(uv, vec2f(1.0, 1.0));
    let cross_taps = tap(uv, vec2f(0.0, -2.0)) + tap(uv, vec2f(-2.0, 0.0))
      + tap(uv, vec2f(2.0, 0.0)) + tap(uv, vec2f(0.0, 2.0));
    let outer = tap(uv, vec2f(-2.0, -2.0)) + tap(uv, vec2f(2.0, -2.0))
      + tap(uv, vec2f(-2.0, 2.0)) + tap(uv, vec2f(2.0, 2.0));
    return center * 0.125 + inner * 0.125 + cross_taps * 0.0625
      + outer * 0.03125;
  }

  /* Keeps the parts brighter than 1, with a soft knee */
  @fragment
  fn fs_prefilter(in : FullscreenOutput) -> @location(0) vec4f {
    let c = downsample(in.uv);
    let brightness = max(c.r, max(c.g, c.b));
    let soft = clamp(brightness - 0.5, 0.0, 1.0);
    let weight = max(soft * soft * 0.5, brightness - 1.0)
      / max(brightness, 1e-4);
    return vec4f(c * weight, 1.0);
  }

  @fragment
  fn fs_down(in : FullscreenOutput) -> @location(0) vec4f {
    return vec4f(downsample(in.uv), 1.0);
  }

  @fragment
  fn fs_up(in : FullscreenOutput) -> @location(0) vec4f {
    var sum = tap(in.uv, vec2f(0.0)) * 4.0;
    sum += (tap(in.uv, vec2f(-1.0, 0.0)) + tap(in.uv, vec2f(1.0, 0.0))
            + tap(in.uv, vec2f(0.0, -1.0)) + tap(in.uv, vec2f(0.0, 1.0)))
      * 2.0;
    sum += tap(in.uv, vec2f(-1.0, -1.0)) + tap(in.uv, vec2f(1.0, -1.0))
      + tap(in.uv, vec2f(-1.0, 1.0)) + tap(in.uv, vec2f(1.0, 1.0));
    return vec4f(sum / 16.0, 1.0);
  }
);

/* The sky is shown exactly as space-3d does; the tone mapped ship and its glow
 * are composited on top, followed by the face previews of the HTML page */
static const char* composite_shader_wgsl = CODE(
  struct Composite {
    right : vec4f,
    up : vec4f,
    forward : vec4f,
    params : vec4f, /* width, height, bloom, flags */
  }
  @group(0) @binding(0) var<uniform> view : Composite;
  @group(0) @binding(1) var sky_faces : texture_2d_array<f32>;
  @group(0) @binding(2) var linear_sampler : sampler;
  @group(0) @binding(3) var scene : texture_2d<f32>;
  @group(0) @binding(4) var bloom : texture_2d<f32>;

  /* Preview cross: position in pixels, borders (left, top, right, bottom) */
  var<private> CELL : array<vec2f, 6> = array<vec2f, 6>(
    vec2f(95.0, 95.0), vec2f(253.0, 95.0), vec2f(16.0, 95.0),
    vec2f(174.0, 95.0), vec2f(95.0, 16.0), vec2f(95.0, 174.0));
  var<private> BORDER : array<vec4f, 6> = array<vec4f, 6>(
    vec4f(0.0, 0.0, 0.0, 0.0), vec4f(0.0, 1.0, 1.0, 1.0),
    vec4f(1.0, 1.0, 0.0, 1.0), vec4f(0.0, 1.0, 0.0, 1.0),
    vec4f(1.0, 1.0, 1.0, 1.0), vec4f(1.0, 0.0, 1.0, 1.0));
  /* Painting order of the HTML page (left, right, top, bottom, front, back):
   * the front face covers the edges of its neighbours */
  var<private> ORDER : array<u32, 6> = array<u32, 6>(2u, 3u, 4u, 5u, 0u, 1u);

  fn encode_srgb(c : vec3f) -> vec3f {
    return select(1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055, c * 12.92,
                  c <= vec3f(0.0031308));
  }

  fn decode_srgb(c : vec3f) -> vec3f {
    return select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92,
                  c <= vec3f(0.04045));
  }

  /* ACES filmic approximation (Narkowicz), then sRGB */
  fn tonemap(c : vec3f) -> vec3f {
    let x = c * view.forward.w;
    let mapped = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
    return encode_srgb(clamp(mapped, vec3f(0.0), vec3f(1.0)));
  }

  @fragment
  fn fs_main(in : FullscreenOutput) -> @location(0) vec4f {
    let ndc = vec2f(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    let d = view.forward.xyz + ndc.x * view.right.w * view.right.xyz
      + ndc.y * view.up.w * view.up.xyz;
    let ddx = dpdx(d);
    let ddy = dpdy(d);
    let face = sky_face(d);
    var color = textureSampleGrad(sky_faces, linear_sampler, face_uv(face, d),
                                  face, face_uv_grad(face, d, ddx),
                                  face_uv_grad(face, d, ddy)).rgb;

    let hdr = textureLoad(scene, vec2u(in.position.xy), 0);
    if (hdr.a > 0.0) {
      color = mix(color, tonemap(hdr.rgb / hdr.a), hdr.a);
    }
    let glow = textureSampleLevel(bloom, linear_sampler, in.uv, 0.0).rgb
      * view.params.z * 0.2;
    color = 1.0 - (1.0 - color) * (1.0 - tonemap(glow));

    let flags = u32(view.params.w);
    if ((flags & 1u) != 0u) {
      /* The cross is 333 pixels wide: keep a 16 pixel right margin */
      let origin = vec2f(view.params.x - 349.0, 0.0);
      for (var k = 0; k < 6; k++) {
        let i = ORDER[k];
        let p = in.position.xy - origin - CELL[i];
        if (all(p >= vec2f(0.0)) && all(p < vec2f(80.0))) {
          let lo = BORDER[i].xy;
          let hi = vec2f(80.0) - BORDER[i].zw;
          if (any(p < lo) || any(p >= hi)) {
            color = vec3f(1.0);
          } else {
            let size = hi - lo;
            let uv = (p - lo) / size;
            color = textureSampleGrad(sky_faces, linear_sampler,
                                      vec2f(uv.x, 1.0 - uv.y), i,
                                      vec2f(1.0 / size.x, 0.0),
                                      vec2f(0.0, -1.0 / size.y)).rgb;
          }
        }
      }
    }
    if ((flags & 2u) != 0u) {
      color = decode_srgb(color);
    }
    return vec4f(color, 1.0);
  }
);
// clang-format on
