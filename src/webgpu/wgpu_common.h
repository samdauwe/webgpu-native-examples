#ifndef WGPU_COMMON_H_
#define WGPU_COMMON_H_

#include "core/input.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

#ifdef __WAJIC__
#include <wajic.h>
#include <wajic_webgpu.h>
/* Types referenced in wgpu_common.h but not defined by wajic_webgpu.h */
typedef uint32_t WGPUFeatureName;
#else
#include <GLFW/glfw3.h>
#include <webgpu/webgpu.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* -------------------------------------------------------------------------- *
 * Constants
 * -------------------------------------------------------------------------- */

#define DEFAULT_WINDOW_WIDTH (1280)
#define DEFAULT_WINDOW_HEIGHT (720)

/* -------------------------------------------------------------------------- *
 * WebGPU Context
 * -------------------------------------------------------------------------- */

typedef struct wgpu_context_t wgpu_context_t;

typedef int (*wgpu_init_func)(struct wgpu_context_t* wgpu_context);
typedef int (*wgpu_frame_func)(struct wgpu_context_t* wgpu_context);
typedef void (*wgpu_shutdown_func)(struct wgpu_context_t* wgpu_context);
typedef void (*wgpu_input_event_func)(struct wgpu_context_t* wgpu_context,
                                      const input_event_t* input_event);

typedef struct {
  int width;
  int height;
  int sample_count;
  WGPUBool no_depth_buffer;
  const char* title;
  wgpu_init_func init_cb;
  wgpu_frame_func frame_cb;
  wgpu_shutdown_func shutdown_cb;
  wgpu_input_event_func input_event_cb;
  const WGPUFeatureName* required_features;
  uint32_t required_feature_count;
  /* Requested only when the adapter supports them (native only; WebAssembly
   * requests its optional features in wajic_webgpu.h) */
  const WGPUFeatureName* optional_features;
  uint32_t optional_feature_count;
} wgpu_desc_t;

/* Forward declarations */
typedef struct wgpu_mipmap_generator_t wgpu_mipmap_generator_t;
typedef struct wgpu_panorama_to_cubemap_converter_t
  wgpu_panorama_to_cubemap_converter_t;

/* Platform / adapter metadata queried once at startup */
typedef struct {
  char vendor[128];
  char architecture[128];
  char device[128];
  char description[256];
  char backend[32];
  char adapter_type[32];
  uint32_t vendor_id;
  uint32_t device_id;
} wgpu_platform_info_t;

struct wgpu_context_t {
  wgpu_desc_t desc;
  WGPUBool async_setup_failed;
  WGPUBool async_setup_done;
  int width;
  int height;
  wgpu_input_event_func input_event_cb;
  WGPUInstance instance;
  WGPUAdapter adapter;
  WGPUDevice device;
  WGPUQueue queue;
  WGPUSurface surface;
  WGPUTextureFormat render_format;
  WGPUTexture msaa_tex;
  WGPUTexture depth_stencil_tex;
  WGPUTextureFormat depth_stencil_format;
  WGPUTextureView swapchain_view;
  WGPUTexture swapchain_tex; /* kept until present so a capture can read it */
  WGPUTextureView msaa_view;
  WGPUTextureView depth_stencil_view;
  wgpu_mipmap_generator_t* mipmap_generator; /* Lazily created on demand */
  wgpu_platform_info_t platform_info;
};

void wgpu_start(const wgpu_desc_t* desc);

/* Current time in nanoseconds. Examples use this instead of calling stm_now()
 * directly so that a capture (WGPU_CAPTURE_FRAME) can run them on a fixed
 * clock. */
uint64_t wgpu_now_ns(void);

/* Nanoseconds since *last, which is then set to now (stm_laptime on the clock
 * above). */
uint64_t wgpu_laptime_ns(uint64_t* last);

/* Seed for an example's srand(): the wall clock normally, a constant during a
 * capture, so the same random scene is drawn every run. */
unsigned int wgpu_random_seed(void);

#ifndef __WAJIC__
/* -------------------------------------------------------------------------- *
 * GLFW WebGPU Extension
 * Ref: https://github.com/eliemichel/glfw3webgpu/
 * -------------------------------------------------------------------------- */

/**
 * @brief Creates a WebGPU surface for the specified window.
 */
WGPUSurface glfw_create_surface_for_window(WGPUInstance instance,
                                           GLFWwindow* window);

/**
 * @brief Hides the cursor and locks it to the window, as first person controls
 * need, or releases it again. While captured, input events report an unbounded
 * virtual cursor position.
 */
void wgpu_set_cursor_captured(bool captured);
#endif /* !__WAJIC__ */

/* -------------------------------------------------------------------------- *
 * WebGPU buffer helper functions
 * -------------------------------------------------------------------------- */

typedef struct wgpu_buffer_desc_t {
  const char* label;
  WGPUBufferUsage usage;
  uint32_t size;
  uint32_t count; /* Numer of elements in the buffer (optional) */
  struct {
    const void* data;
    uint32_t size;
  } initial;
  WGPUBool mapped_at_creation;
} wgpu_buffer_desc_t;

typedef struct wgpu_buffer_t {
  WGPUBuffer buffer;
  WGPUBufferUsage usage;
  uint32_t size;
  uint32_t count; /* Numer of elements in the buffer (optional) */
} wgpu_buffer_t;

/* WebGPU buffer create / destroy */
WGPUBuffer wgpu_create_buffer_from_data(wgpu_context_t* wgpu_context,
                                        const void* data, size_t size,
                                        WGPUBufferUsage usage);
wgpu_buffer_t wgpu_create_buffer(struct wgpu_context_t* wgpu_context,
                                 const wgpu_buffer_desc_t* desc);
void wgpu_destroy_buffer(wgpu_buffer_t* buffer);

/* -------------------------------------------------------------------------- *
 * WebGPU texture helper functions
 * -------------------------------------------------------------------------- */

/**
 * @brief Texture view dimension hint for mipmap generation.
 * When set to _Undefined, the dimension is auto-detected from the texture.
 */
typedef enum wgpu_mipmap_view_dimension_t {
  WGPU_MIPMAP_VIEW_UNDEFINED = 0, /* Auto-detect from texture */
  WGPU_MIPMAP_VIEW_2D,            /* 2D texture */
  WGPU_MIPMAP_VIEW_2D_ARRAY,      /* 2D array texture */
  WGPU_MIPMAP_VIEW_3D,            /* 3D texture */
  WGPU_MIPMAP_VIEW_CUBE,          /* Cube texture */
  WGPU_MIPMAP_VIEW_CUBE_ARRAY,    /* Cube array texture */
} wgpu_mipmap_view_dimension_t;

typedef struct wgpu_texture_desc_t {
  WGPUExtent3D extent;
  WGPUTextureFormat format;
  WGPUTextureDimension dimension; /* 0 = auto (2D) */
  uint32_t mip_level_count;
  WGPUTextureUsage usage;
  WGPUAddressMode address_mode; /* 0 = default (Repeat) */
  struct {
    const void* ptr;
    size_t size;
  } pixels;
  int8_t is_dirty;         /* Pixel data has been updated */
  int8_t generate_mipmaps; /* Generate mipmaps after texture creation */
  wgpu_mipmap_view_dimension_t mipmap_view_dimension; /* View dimension hint */
} wgpu_texture_desc_t;

typedef struct wgpu_texture_t {
  wgpu_texture_desc_t desc;
  WGPUTexture handle;
  WGPUTextureView view;
  WGPUSampler sampler;
  int8_t initialized; /* Texture is initialized */
} wgpu_texture_t;

/* WebGPU texture create / destroy */
wgpu_texture_t wgpu_create_texture(struct wgpu_context_t* wgpu_context,
                                   const wgpu_texture_desc_t* desc);
wgpu_texture_t
wgpu_create_color_bars_texture(struct wgpu_context_t* wgpu_context,
                               const wgpu_texture_desc_t* desc);
void wgpu_recreate_texture(struct wgpu_context_t* wgpu_context,
                           wgpu_texture_t* texture);
void wgpu_image_to_texure(wgpu_context_t* wgpu_context, WGPUTexture texture,
                          void* pixels, WGPUExtent3D size, uint32_t channels);
void wgpu_destroy_texture(wgpu_texture_t* texture);

/* -------------------------------------------------------------------------- *
 * WebGPU mipmap generator
 *
 * Usage example:
 *
 *  // Simple: auto mip levels + generation
 *  wgpu_texture_t tex = wgpu_create_texture(ctx, &(wgpu_texture_desc_t){
 *    .extent = {512, 512, 1},
 *    .format = WGPUTextureFormat_RGBA8Unorm,
 *    .pixels = { .ptr = data, .size = data_size },
 *    .generate_mipmaps = 1, // <-- just set this
 *  });
 *
 *  // Cube texture with explicit view hint
 *  wgpu_texture_t cube = wgpu_create_texture(ctx, &(wgpu_texture_desc_t){
 *    .extent = {256, 256, 6},
 *    .format = WGPUTextureFormat_RGBA8Unorm,
 *    .pixels = { .ptr = cube_data, .size = cube_data_size },
 *    .generate_mipmaps = 1,
 *    .mipmap_view_dimension = WGPU_MIPMAP_VIEW_CUBE,
 *  });
 *
 *  // 3D texture with clamp-to-edge addressing
 *  wgpu_texture_t vol = wgpu_create_texture(ctx, &(wgpu_texture_desc_t){
 *    .extent = {128, 128, 128},
 *    .format = WGPUTextureFormat_R8Unorm,
 *    .dimension = WGPUTextureDimension_3D,
 *    .address_mode = WGPUAddressMode_ClampToEdge,
 *    .pixels = { .ptr = volume_data, .size = volume_size },
 *  });
 *
 *  // Or call directly on an existing texture
 *  gpu_generate_mipmaps(ctx, my_texture, WGPU_MIPMAP_VIEW_2D);
 * -------------------------------------------------------------------------- */

/**
 * @brief Computes the number of mip levels for a texture of the given size.
 */
uint32_t wgpu_texture_mip_level_count(uint32_t width, uint32_t height);

/**
 * @brief Generates mipmaps for the given texture.
 *
 * Creates a render pipeline (cached per format+view dimension) that samples
 * from mip level N-1 and renders into mip level N using a fullscreen triangle
 * with bilinear filtering. Supports 2D, 2D-array, cube, and cube-array
 * textures.
 *
 * The mipmap generator is lazily created and cached in wgpu_context_t.
 *
 * @param wgpu_context  The WebGPU context (generator is cached here)
 * @param texture       The texture to generate mipmaps for
 * @param view_dim      View dimension hint (0 = auto-detect)
 */
void wgpu_generate_mipmaps(wgpu_context_t* wgpu_context, WGPUTexture texture,
                           wgpu_mipmap_view_dimension_t view_dim);

/**
 * @brief Destroys the cached mipmap generator and frees all resources.
 * Called automatically during context shutdown.
 */
void wgpu_mipmap_generator_destroy(wgpu_mipmap_generator_t* generator);

/* -------------------------------------------------------------------------- *
 * WebGPU panorama-to-cubemap converter
 *
 * Converts an equirectangular panorama texture to a cubemap using a compute
 * shader. The panorama is uploaded as RGBA32Float and converted to an
 * RGBA16Float cubemap with manual bilinear filtering.
 *
 * Usage example:
 *
 *  // Create a reusable converter
 *  wgpu_panorama_to_cubemap_converter_t* converter
 *    = wgpu_panorama_to_cubemap_converter_create(device);
 *
 *  // Convert panorama data to an existing cubemap texture
 *  wgpu_panorama_to_cubemap_converter_convert(
 *    converter, panorama_rgba, width, height, cubemap_texture);
 *
 *  // Cleanup when done
 *  wgpu_panorama_to_cubemap_converter_destroy(converter);
 * -------------------------------------------------------------------------- */

/**
 * @brief Creates a panorama-to-cubemap converter.
 *        Initializes the compute pipeline, sampler, and per-face uniform
 *        buffers. The converter can be reused for multiple conversions.
 *
 * @param device  The WebGPU device
 * @return Pointer to the converter, or NULL on failure.
 */
wgpu_panorama_to_cubemap_converter_t*
wgpu_panorama_to_cubemap_converter_create(WGPUDevice device);

/**
 * @brief Uploads equirectangular panorama data and converts it to a cubemap.
 *        The panorama is uploaded as RGBA32Float, then a compute shader
 *        performs the equirectangular-to-cubemap projection with bilinear
 *        filtering, writing RGBA16Float output per face.
 *
 * @param converter        The converter instance
 * @param panorama_data    RGBA float pixel data (4 floats per pixel)
 * @param panorama_width   Width of the panorama (should be 2× height)
 * @param panorama_height  Height of the panorama
 * @param environment_cubemap  Output cubemap texture (must be created with
 *                         RGBA16Float format, StorageBinding usage, 6 layers)
 * @return true on success, false on failure.
 */
bool wgpu_panorama_to_cubemap_converter_convert(
  wgpu_panorama_to_cubemap_converter_t* converter, const float* panorama_data,
  uint32_t panorama_width, uint32_t panorama_height,
  WGPUTexture environment_cubemap);

/**
 * @brief Destroys the converter and frees all GPU resources.
 */
void wgpu_panorama_to_cubemap_converter_destroy(
  wgpu_panorama_to_cubemap_converter_t* converter);

/* -------------------------------------------------------------------------- *
 * WebGPU shader helper functions
 * -------------------------------------------------------------------------- */

/* WebGPU shader */
typedef struct wgpu_shader_desc_t {
  const char* label;
  /* WGSL source code ( ref: https://www.w3.org/TR/WGSL ) */
  const char* wgsl_source_code;
  const char* entry;
  struct {
    uint32_t count;
    WGPUConstantEntry const* entries;
  } constants; /* Pipeline shader constant s*/
} wgpu_shader_desc_t;

WGPUShaderModule wgpu_create_shader_module(WGPUDevice device,
                                           const char* wgsl_source_code);

/* -------------------------------------------------------------------------- *
 * WebGPU pipeline helper functions
 * -------------------------------------------------------------------------- */

typedef struct create_depth_stencil_state_desc_t {
  WGPUTextureFormat format;
  WGPUBool depth_write_enabled;
} create_depth_stencil_state_desc_t;

WGPUBlendState wgpu_create_blend_state(WGPUBool enable_blend);
WGPUDepthStencilState
wgpu_create_depth_stencil_state(create_depth_stencil_state_desc_t* desc);

/* -------------------------------------------------------------------------- *
 * Math
 * -------------------------------------------------------------------------- */

/**
 * @brief Generates a random float number in range [min, max].
 * @param min minimum number
 * @param max maximum number
 * @return random float number in range [min, max]
 */
float random_float_min_max(float min, float max);

/**
 * @brief Generates a random float number in range [0.0f, 1.0f].
 * @return random float number in range [0.0f, 1.0f]
 */
float random_float(void);

/* -------------------------------------------------------------------------- *
 * Vulkan → WebGPU Porting Helpers
 *
 * Vulkan NDC has +Y pointing downward; WebGPU has +Y pointing upward.
 * When porting Vulkan examples (e.g., Sascha Willems) that use the default
 * camera.flipY = false, all Y-dependent world-space parameters must be
 * negated. These macros make the conversion explicit and self-documenting.
 *
 * See doc/vulkan_to_webgpu_porting_guide.md for the full porting checklist.
 * -------------------------------------------------------------------------- */

/**
 * @brief Negate the Y component of a vec3 for Vulkan→WebGPU Y-axis
 * adaptation.
 *
 * Use on: gravity vectors, light positions, object placements, initial
 * normals, camera rotation — any world-space vec3 whose Y meaning inverts
 * between Vulkan (Y-down) and WebGPU (Y-up).
 *
 * @param x,y,z  Components from Vulkan source
 * @return        Brace-enclosed initializer: {x, -y, z}
 *
 * Example:
 *   // Vulkan: gravity = {0, 9.8, 0} (downward in Y-down NDC)
 *   // WebGPU: gravity = {0, -9.8, 0} (downward in Y-up NDC)
 *   vec3 gravity = VKY_TO_WGPU_VEC3(0.0f, 9.8f, 0.0f);
 */
#define VKY_TO_WGPU_VEC3(x, y, z) {(x), -(y), (z)}

/**
 * @brief Negate the Y component of a vec4 for Vulkan→WebGPU Y-axis
 * adaptation.
 *
 * Use on: light positions (vec4), sphere positions, and other homogeneous
 * coordinates from Vulkan sources.
 *
 * @param x,y,z,w  Components from Vulkan source
 * @return          Brace-enclosed initializer: {x, -y, z, w}
 *
 * Example:
 *   // Vulkan: lightPos = {-2, 4, -2, 1} (below scene in Y-down)
 *   // WebGPU: lightPos = {-2, -4, -2, 1} (below scene in Y-up)
 *   float light[4] = VKY_TO_WGPU_VEC4(-2.0f, 4.0f, -2.0f, 1.0f);
 */
#define VKY_TO_WGPU_VEC4(x, y, z, w) {(x), -(y), (z), (w)}

/**
 * @brief Negate the X rotation for Vulkan→WebGPU camera adaptation.
 *
 * In Vulkan (Y-down, flipY=false), a negative X rotation looks "downward"
 * on screen. In WebGPU (Y-up), the same angle looks "upward". This macro
 * negates only the X (pitch) component of a camera rotation vec3.
 *
 * @param pitch,yaw,roll  Camera rotation from Vulkan source
 * @return                 Brace-enclosed initializer: {-pitch, yaw, roll}
 *
 * Example:
 *   // Vulkan: rotation = {-30, -45, 0} (looks down at scene)
 *   // WebGPU: rotation = {30, -45, 0} (looks down at scene)
 *   camera_set_rotation(&cam, (vec3)VKY_TO_WGPU_CAM_ROT(-30, -45, 0));
 */
#define VKY_TO_WGPU_CAM_ROT(pitch, yaw, roll) {-(pitch), (yaw), (roll)}

/* -------------------------------------------------------------------------- *
 * Macros
 * -------------------------------------------------------------------------- */

/* Define NULL if not defined */
#ifndef NULL
#define NULL ((void*)0)
#endif

#define UNUSED_VAR(x) ((void)(x))
#define UNUSED_FUNCTION(x) ((void)(x))

#define ARRAY_SIZE(array) (sizeof(array) / sizeof((array)[0]))
#define VALUE_OR(val, def) ((val == 0) ? def : val)
#define VALUE_OR_DEFAULT(p, prop, def) ((p) ? (desc)->prop : (def))

#define MIN(a, b) (((a) < (b)) ? (a) : (b))
#define MAX(a, b) (((a) > (b)) ? (a) : (b))
#define CLAMP(x, lo, hi) (MIN(hi, MAX(lo, x)))

#ifndef CODE
#define CODE(...) #__VA_ARGS__
#endif

#ifndef NDEBUG
#define ASSERT(expression)                                                     \
  {                                                                            \
    if (!(expression)) {                                                       \
      printf("Assertion(%s) failed: file \"%s\", line %d\n", #expression,      \
             __FILE__, __LINE__);                                              \
    }                                                                          \
  }
#else
#define ASSERT(expression) NULL;
#endif

#ifndef STRVIEW
#define STRVIEW(X) ((WGPUStringView){X, sizeof(X) - 1})
#endif

#define WGPU_RELEASE_RESOURCE(Type, Name)                                      \
  if (Name) {                                                                  \
    wgpu##Type##Release(Name);                                                 \
    Name = 0;                                                                  \
  }

#define WGPU_VERTATTR_DESC(l, f, o)                                            \
  (WGPUVertexAttribute)                                                        \
  {                                                                            \
    .shaderLocation = l, .format = f, .offset = o,                             \
  }

#define WGPU_VERTBUFFERLAYOUT_DESC(s, a)                                       \
  {                                                                            \
    .arrayStride    = s,                                                       \
    .stepMode       = WGPUVertexStepMode_Vertex,                               \
    .attributeCount = sizeof(a) / sizeof(a[0]),                                \
    .attributes     = a,                                                       \
  };

#define WPU_VERTEXSTATE_DESC(b)                                                \
  {                                                                            \
    .vertexBufferCount = 1,                                                    \
    .vertexBuffers     = &b,                                                   \
  }

#define WGPU_VERTSTATE(name, bindSize, ...)                                    \
  WGPUVertexAttribute vertAttrDesc##name[] = {__VA_ARGS__};                    \
  WGPUVertexBufferLayout name##VertBuffLayoutDesc                              \
    = WGPU_VERTBUFFERLAYOUT_DESC(bindSize, vertAttrDesc##name);                \
  WGPUVertexStateDescriptor vert_state_##name                                  \
    = WPU_VERTEXSTATE_DESC(name##VertBuffLayoutDesc);

#define WGPU_VERTEX_BUFFER_LAYOUT(name, bind_size, ...)                        \
  WGPUVertexAttribute vert_attr_desc_##name[] = {__VA_ARGS__};                 \
  WGPUVertexBufferLayout name##_vertex_buffer_layout                           \
    = WGPU_VERTBUFFERLAYOUT_DESC(bind_size, vert_attr_desc_##name);

#define FREE_TEXTURE_PIXELS(tex)                                               \
  do {                                                                         \
    if ((tex).desc.pixels.ptr) {                                               \
      free((void*)(tex).desc.pixels.ptr);                                      \
      (tex).desc.pixels.ptr  = NULL;                                           \
      (tex).desc.pixels.size = 0;                                              \
    }                                                                          \
  } while (0)

/* Constants */
#define PI 3.14159265358979323846f   /* pi */
#define PI2 6.28318530717958647692f  /* pi * 2 */
#define PI_2 1.57079632679489661923f /* pi/2 */

#define TO_RADIANS(degrees) ((PI / 180.0f) * (degrees))
#define TO_DEGREES(radians) ((180.0f / PI) * (radians))

#ifdef __cplusplus
}
#endif

#endif /* WGPU_COMMON_H_ */
