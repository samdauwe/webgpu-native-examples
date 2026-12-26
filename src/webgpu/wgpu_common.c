#ifdef __WAJIC__
/* Compile the once-only WAjic WebGPU callback dispatch table in this TU */
#define WAJIC_WEBGPU_IMPL
#endif
#include "wgpu_common.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* The harness owns the clock, so it is also the translation unit that compiles
 * sokol_time; examples only use the declarations. */
#ifdef __WAJIC__
#define WAJIC_TIME_IMPL
#include <wajic_time.h>
#else
#define SOKOL_TIME_IMPL
#include <sokol_time.h>
#endif

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

/* -------------------------------------------------------------------------- *
 * WebGPU Context
 * -------------------------------------------------------------------------- */

static wgpu_context_t wgpu_context;

/* -------------------------------------------------------------------------- *
 * Deterministic capture
 *
 * WGPU_CAPTURE_FRAME=<n> renders n frames, writes the backbuffer to
 * WGPU_CAPTURE_FILE (default "capture.png") and exits. While it is set the
 * example runs on a fixed 60 Hz clock and a fixed random seed, so frame n is
 * the same animation state on every run and every implementation, and two
 * captures can be diffed as a rendering comparison.
 * -------------------------------------------------------------------------- */

#define WGPU_CAPTURE_STEP_NS UINT64_C(16666667) /* 1/60 s */

static int wgpu_fixed_time_enabled  = 0;
static uint64_t wgpu_fixed_time_ns  = 0;

uint64_t wgpu_now_ns(void)
{
  return wgpu_fixed_time_enabled ? wgpu_fixed_time_ns : stm_now();
}

uint64_t wgpu_laptime_ns(uint64_t* last)
{
  const uint64_t now      = wgpu_now_ns();
  const uint64_t duration = (0 != *last) ? (now - *last) : 0;
  *last                   = now;
  return duration;
}

unsigned int wgpu_random_seed(void)
{
  return wgpu_fixed_time_enabled ? 12345u : (unsigned int)time(NULL);
}

/* ========================================================================== *
 * Platform-specific code
 * ========================================================================== */

#ifdef __WAJIC__
/* -------------------------------------------------------------------------- *
 * WAjic (browser WebAssembly) platform
 * -------------------------------------------------------------------------- */

static struct {
  input_event_type_t event_type;
  button_t button_type;
  float cursor_pos[2];
  float cursor_pos_delta[2];
  float mouse_offset[2];
  WGPUBool mouse_btn_pressed;
  keycode_t key_code;
  uint32_t char_code;
  uint8_t keys_down[KEY_NUM];
} input_state = {0};

/* -------------------------------------------------------------------------- *
 * JS interop: canvas setup and animation loop
 * -------------------------------------------------------------------------- */

/* Fill the browser window with the canvas, start the rAF loop, and register
 * a 'resize' listener that forwards window dimension changes to WAFNResize. */
WAJIC(void, JSSetupCanvas, (), {
  var canvas    = WA.canvas;
  canvas.width  = window.innerWidth;
  canvas.height = window.innerHeight;

  var wafnFrame  = ASM.WAFNFrame;
  var wafnResize = ASM.WAFNResize;
  var drawFunc   = function()
  {
    if (STOP)
      return;
    window.requestAnimationFrame(drawFunc);
    wafnFrame();
  };
  window.requestAnimationFrame(drawFunc);

  window.addEventListener(
    'resize', function() {
      var w         = window.innerWidth;
      var h         = window.innerHeight;
      canvas.width  = w;
      canvas.height = h;
      wafnResize(w, h);
    });
})

/* -------------------------------------------------------------------------- *
 * JS interop: input event listeners
 * -------------------------------------------------------------------------- */

/* Query the actual browser canvas pixel dimensions. */
WAJIC(void, JSGetCanvasSize, (unsigned int* width, unsigned int* height), {
  MU32[width >> 2]  = WA.canvas.width;
  MU32[height >> 2] = WA.canvas.height;
})

WAJIC(void, JSSetupInput, (), {
  var canvas      = WA.canvas;
  var fnMouseDown = ASM.WAFNMouseDown;
  var fnMouseUp   = ASM.WAFNMouseUp;
  var fnMouseMove = ASM.WAFNMouseMove;
  var fnWheel     = ASM.WAFNWheel;
  var fnKeyDown   = ASM.WAFNKeyDown;
  var fnKeyUp     = ASM.WAFNKeyUp;

  canvas.addEventListener(
    'mousedown', function(e) {
      fnMouseDown(e.button, e.offsetX, e.offsetY);
      e.preventDefault();
    });
  canvas.addEventListener(
    'mouseup', function(e) {
      fnMouseUp(e.button, e.offsetX, e.offsetY);
      e.preventDefault();
    });
  canvas.addEventListener(
    'mousemove', function(e) {
      fnMouseMove(e.offsetX, e.offsetY, e.movementX, e.movementY, e.buttons);
    });
  canvas.addEventListener('wheel',
                          function(e) {
                            fnWheel(e.deltaX, e.deltaY);
                            e.preventDefault();
                          },
                          {passive : false});
  // clang-format off
  /* Map KeyboardEvent.code (physical position, layout-independent) to the
   * internal keycode_t enum values.  Using event.code means WASD controls
   * work correctly on AZERTY, QWERTY, QWERTZ, DVORAK, etc. because the
   * mapping is based on the physical key position, not the printed label.
   * Reference: https://hacks.mozilla.org/2017/03/internationalize-your-keyboard-controls/ */
  var KC = {
    'Space':32,'Quote':39,'Comma':44,'Minus':45,'Period':46,'Slash':47,
    'Digit0':48,'Digit1':49,'Digit2':50,'Digit3':51,'Digit4':52,
    'Digit5':53,'Digit6':54,'Digit7':55,'Digit8':56,'Digit9':57,
    'Semicolon':59,'Equal':61,
    'KeyA':65,'KeyB':66,'KeyC':67,'KeyD':68,'KeyE':69,'KeyF':70,
    'KeyG':71,'KeyH':72,'KeyI':73,'KeyJ':74,'KeyK':75,'KeyL':76,
    'KeyM':77,'KeyN':78,'KeyO':79,'KeyP':80,'KeyQ':81,'KeyR':82,
    'KeyS':83,'KeyT':84,'KeyU':85,'KeyV':86,'KeyW':87,'KeyX':88,
    'KeyY':89,'KeyZ':90,
    'BracketLeft':91,'Backslash':92,'BracketRight':93,'Backquote':96,
    'Escape':256,'Enter':257,'Tab':258,'Backspace':259,
    'Insert':260,'Delete':261,
    'ArrowRight':262,'ArrowLeft':263,'ArrowDown':264,'ArrowUp':265,
    'PageUp':266,'PageDown':267,'Home':268,'End':269,
    'CapsLock':280,'ScrollLock':281,'NumLock':282,
    'PrintScreen':283,'Pause':284,
    'F1':290,'F2':291,'F3':292,'F4':293,'F5':294,'F6':295,
    'F7':296,'F8':297,'F9':298,'F10':299,'F11':300,'F12':301,
    'F13':302,'F14':303,'F15':304,'F16':305,'F17':306,'F18':307,
    'F19':308,'F20':309,'F21':310,'F22':311,'F23':312,'F24':313,
    'F25':314,
    'Numpad0':320,'Numpad1':321,'Numpad2':322,'Numpad3':323,
    'Numpad4':324,'Numpad5':325,'Numpad6':326,'Numpad7':327,
    'Numpad8':328,'Numpad9':329,'NumpadDecimal':330,'NumpadDivide':331,
    'NumpadMultiply':332,'NumpadSubtract':333,'NumpadAdd':334,
    'NumpadEnter':335,'NumpadEqual':336,
    'ShiftLeft':340,'ControlLeft':341,'AltLeft':342,'MetaLeft':343,
    'ShiftRight':344,'ControlRight':345,'AltRight':346,'MetaRight':347,
    'ContextMenu':348
  };
  /* Legacy keyCode fallback for browsers without event.code (old IE/Edge/Safari). */
  function legacyKeyCode(kc) {
    if (kc >= 32 && kc <= 90) return kc;
    switch (kc) {
      case 27:return 256;case 13:return 257;case 9:return 258;
      case 8:return 259;case 46:return 261;case 37:return 263;
      case 39:return 262;case 40:return 264;case 38:return 265;
      case 33:return 266;case 34:return 267;case 36:return 268;
      case 35:return 269;case 16:return 340;case 17:return 341;
      case 18:return 342;case 91:return 343;case 92:return 347;
      case 112:return 290;case 113:return 291;case 114:return 292;
      case 115:return 293;case 116:return 294;case 117:return 295;
      case 118:return 296;case 119:return 297;case 120:return 298;
      case 121:return 299;case 122:return 300;case 123:return 301;
      default:return 0;
    }
  }
  function mapKey(e) {
    /* 1. Prefer event.code: physical position, fully layout-independent. */
    if (e.code) { var k=KC[e.code]; if (k!==undefined) return k; }
    /* 2. Try event.key for single-character keys (layout-aware fallback). */
    if (e.key && e.key.length===1) {
      var ku=e.key.toUpperCase();
      var k=KC['Key'+ku]; if (k!==undefined) return k;
      var k2=KC['Digit'+ku]; if (k2!==undefined) return k2;
    }
    /* 3. Last resort: legacy keyCode (QWERTY-only). */
    return legacyKeyCode(e.keyCode||0);
  }
  window.addEventListener('keydown', function(e) { fnKeyDown(mapKey(e)); });
  window.addEventListener('keyup',   function(e) { fnKeyUp(mapKey(e)); });
  // clang-format on
})

/* -------------------------------------------------------------------------- *
 * Exported input callbacks (called from JS)
 * -------------------------------------------------------------------------- */

static void dispatch_input(void)
{
  if (!wgpu_context.input_event_cb)
    return;
  if (input_state.event_type == INPUT_EVENT_TYPE_INVALID)
    return;

  input_event_t ev;
  memset(&ev, 0, sizeof(ev));
  ev.type              = input_state.event_type;
  ev.key_code          = input_state.key_code;
  ev.char_code         = input_state.char_code;
  ev.mouse_button      = input_state.button_type;
  ev.mouse_btn_pressed = input_state.mouse_btn_pressed;
  ev.mouse_x           = input_state.cursor_pos[0];
  ev.mouse_y           = input_state.cursor_pos[1];
  ev.mouse_dx          = input_state.cursor_pos_delta[0];
  ev.mouse_dy          = input_state.cursor_pos_delta[1];
  ev.scroll_x          = input_state.mouse_offset[0];
  ev.scroll_y          = input_state.mouse_offset[1];
  ev.window_width      = wgpu_context.width;
  ev.window_height     = wgpu_context.height;
  memcpy(ev.keys_down, input_state.keys_down, sizeof(input_state.keys_down));

  wgpu_context.input_event_cb(&wgpu_context, &ev);
  input_state.event_type = INPUT_EVENT_TYPE_INVALID;
}

static button_t remap_mouse_button(int btn)
{
  switch (btn) {
    case 0:
      return BUTTON_LEFT;
    case 1:
      return BUTTON_MIDDLE;
    case 2:
      return BUTTON_RIGHT;
    default:
      return BUTTON_UNDEFINED;
  }
}

/* The JS mapKey() function in JSSetupInput already resolves event.code /
 * event.key / event.keyCode into a keycode_t value before calling
 * WAFNKeyDown / WAFNKeyUp, so no C-side remapping is needed. */

WA_EXPORT(WAFNMouseDown) void WAFNMouseDown(int button, float x, float y)
{
  input_state.event_type        = INPUT_EVENT_TYPE_MOUSE_DOWN;
  input_state.button_type       = remap_mouse_button(button);
  input_state.mouse_btn_pressed = 1;
  input_state.cursor_pos[0]     = x;
  input_state.cursor_pos[1]     = y;
  dispatch_input();
}

WA_EXPORT(WAFNMouseUp) void WAFNMouseUp(int button, float x, float y)
{
  input_state.event_type        = INPUT_EVENT_TYPE_MOUSE_UP;
  input_state.button_type       = remap_mouse_button(button);
  input_state.mouse_btn_pressed = 0;
  input_state.cursor_pos[0]     = x;
  input_state.cursor_pos[1]     = y;
  dispatch_input();
}

WA_EXPORT(WAFNMouseMove)
void WAFNMouseMove(float x, float y, float dx, float dy, int buttons)
{
  input_state.event_type          = INPUT_EVENT_TYPE_MOUSE_MOVE;
  input_state.cursor_pos_delta[0] = input_state.cursor_pos[0] - x;
  input_state.cursor_pos_delta[1] = input_state.cursor_pos[1] - y;
  input_state.cursor_pos[0]       = x;
  input_state.cursor_pos[1]       = y;
  input_state.mouse_btn_pressed   = (buttons != 0) ? 1 : 0;
  dispatch_input();
}

WA_EXPORT(WAFNWheel) void WAFNWheel(float dx, float dy)
{
  input_state.event_type      = INPUT_EVENT_TYPE_MOUSE_SCROLL;
  input_state.mouse_offset[0] = dx;
  input_state.mouse_offset[1] = -dy; /* browser delta is inverted */
  dispatch_input();
}

WA_EXPORT(WAFNKeyDown) void WAFNKeyDown(int key_code)
{
  input_state.event_type = INPUT_EVENT_TYPE_KEY_DOWN;
  input_state.key_code   = (keycode_t)key_code;
  if (input_state.key_code < KEY_NUM)
    input_state.keys_down[input_state.key_code] = 1;
  dispatch_input();
}

WA_EXPORT(WAFNKeyUp) void WAFNKeyUp(int key_code)
{
  input_state.event_type = INPUT_EVENT_TYPE_KEY_UP;
  input_state.key_code   = (keycode_t)key_code;
  if (input_state.key_code < KEY_NUM)
    input_state.keys_down[input_state.key_code] = 0;
  dispatch_input();
}

/* -------------------------------------------------------------------------- *
 * Swapchain (depth/stencil texture)
 * -------------------------------------------------------------------------- */

static void wgpu_swapchain_init(wgpu_context_t* ctx)
{
  if (!ctx->desc.no_depth_buffer) {
    ctx->depth_stencil_format = WGPUTextureFormat_Depth24PlusStencil8;

    unsigned int actual_w = (unsigned int)ctx->width;
    unsigned int actual_h = (unsigned int)ctx->height;
    JSGetCanvasSize(&actual_w, &actual_h);

    WGPUTextureDescriptor ds_desc;
    memset(&ds_desc, 0, sizeof(ds_desc));
    ds_desc.usage                   = WGPUTextureUsage_RenderAttachment;
    ds_desc.dimension               = WGPUTextureDimension_2D;
    ds_desc.size.width              = actual_w;
    ds_desc.size.height             = actual_h;
    ds_desc.size.depthOrArrayLayers = 1;
    ds_desc.format                  = ctx->depth_stencil_format;
    ds_desc.mipLevelCount           = 1;
    ds_desc.sampleCount = (uint32_t)VALUE_OR(ctx->desc.sample_count, 1);

    ctx->depth_stencil_tex  = wgpuDeviceCreateTexture(ctx->device, &ds_desc);
    ctx->depth_stencil_view = wgpuTextureCreateView(ctx->depth_stencil_tex, 0);
  }

  if (ctx->desc.sample_count > 1) {
    unsigned int actual_w = (unsigned int)ctx->width;
    unsigned int actual_h = (unsigned int)ctx->height;
    JSGetCanvasSize(&actual_w, &actual_h);

    WGPUTextureDescriptor msaa_desc;
    memset(&msaa_desc, 0, sizeof(msaa_desc));
    msaa_desc.usage                   = WGPUTextureUsage_RenderAttachment;
    msaa_desc.dimension               = WGPUTextureDimension_2D;
    msaa_desc.size.width              = actual_w;
    msaa_desc.size.height             = actual_h;
    msaa_desc.size.depthOrArrayLayers = 1;
    msaa_desc.format                  = ctx->render_format;
    msaa_desc.mipLevelCount           = 1;
    msaa_desc.sampleCount             = (uint32_t)ctx->desc.sample_count;

    ctx->msaa_tex  = wgpuDeviceCreateTexture(ctx->device, &msaa_desc);
    ctx->msaa_view = wgpuTextureCreateView(ctx->msaa_tex, 0);
  }
}

static void wgpu_swapchain_discard(wgpu_context_t* ctx)
{
  if (ctx->msaa_view) {
    wgpuTextureViewRelease(ctx->msaa_view);
    ctx->msaa_view = 0;
  }
  if (ctx->msaa_tex) {
    wgpuTextureRelease(ctx->msaa_tex);
    ctx->msaa_tex = 0;
  }
  if (ctx->depth_stencil_view) {
    wgpuTextureViewRelease(ctx->depth_stencil_view);
    ctx->depth_stencil_view = 0;
  }
  if (ctx->depth_stencil_tex) {
    wgpuTextureRelease(ctx->depth_stencil_tex);
    ctx->depth_stencil_tex = 0;
  }
}

/* -------------------------------------------------------------------------- *
 * Resize callback (called from the JS 'resize' event listener)
 * -------------------------------------------------------------------------- */

WA_EXPORT(WAFNResize) void WAFNResize(int new_w, int new_h)
{
  if (!wgpu_context.surface)
    return;

  wgpu_context.width  = new_w;
  wgpu_context.height = new_h;

  {
    WGPUSurfaceConfiguration config;
    memset(&config, 0, sizeof(config));
    config.device      = wgpu_context.device;
    config.format      = wgpu_context.render_format;
    config.usage       = WGPUTextureUsage_RenderAttachment;
    config.alphaMode   = WGPUCompositeAlphaMode_Opaque;
    config.width       = (uint32_t)new_w;
    config.height      = (uint32_t)new_h;
    config.presentMode = WGPUPresentMode_Fifo;
    wgpuSurfaceConfigure(wgpu_context.surface, &config);
  }

  wgpu_swapchain_discard(&wgpu_context);
  wgpu_swapchain_init(&wgpu_context);

  if (wgpu_context.input_event_cb) {
    input_event_t ev;
    memset(&ev, 0, sizeof(ev));
    ev.type          = INPUT_EVENT_TYPE_RESIZED;
    ev.window_width  = new_w;
    ev.window_height = new_h;
    wgpu_context.input_event_cb(&wgpu_context, &ev);
  }
}

/* -------------------------------------------------------------------------- *
 * Frame callback (called by requestAnimationFrame via JS)
 * -------------------------------------------------------------------------- */

WA_EXPORT(WAFNFrame) void WAFNFrame(void)
{
  WGPUSurfaceTexture surf_tex;
  wgpuSurfaceGetCurrentTexture(wgpu_context.surface, &surf_tex);

  if (surf_tex.status != WGPUSurfaceGetCurrentTextureStatus_SuccessOptimal
      && surf_tex.status
           != WGPUSurfaceGetCurrentTextureStatus_SuccessSuboptimal) {
    return;
  }

  wgpu_context.swapchain_view = wgpuTextureCreateView(surf_tex.texture, 0);

  if (wgpu_context.swapchain_view) {
    wgpu_context.desc.frame_cb(&wgpu_context);
    wgpuTextureViewRelease(wgpu_context.swapchain_view);
    wgpu_context.swapchain_view = 0;
  }

  wgpuTextureRelease(surf_tex.texture);
}

/* -------------------------------------------------------------------------- *
 * wgpu_start — main entry point (WAjic version)
 * -------------------------------------------------------------------------- */

void wgpu_start(const wgpu_desc_t* desc)
{
  assert(desc);
  assert(desc->init_cb && desc->frame_cb && desc->shutdown_cb);

  stm_setup();

  memset(&wgpu_context, 0, sizeof(wgpu_context));
  wgpu_context.desc              = *desc;
  wgpu_context.desc.sample_count = VALUE_OR(wgpu_context.desc.sample_count, 1);
  wgpu_context.input_event_cb    = desc->input_event_cb;

  /* Device is already acquired by wajic_webgpu.h's WA.preMain hook */
  wgpu_context.instance = wgpuCreateInstance(0);
  wgpu_context.device   = wgpuWajicGetDevice();
  wgpu_context.queue    = wgpuDeviceGetQueue(wgpu_context.device);

  /* Query preferred surface format */
  wgpu_context.render_format = wgpuSurfaceGetPreferredFormat(0, 0);

  JSSetupCanvas();
  {
    unsigned int cw = 0, ch = 0;
    JSGetCanvasSize(&cw, &ch);
    wgpu_context.width  = (int)cw;
    wgpu_context.height = (int)ch;
  }

  /* Create surface from canvas */
  {
    WGPUEmscriptenSurfaceSourceCanvasHTMLSelector canvas_src;
    memset(&canvas_src, 0, sizeof(canvas_src));
    canvas_src.chain.sType
      = WGPUSType_EmscriptenSurfaceSourceCanvasHTMLSelector;
    canvas_src.selector.data   = "canvas";
    canvas_src.selector.length = 6;

    WGPUSurfaceDescriptor surf_desc;
    memset(&surf_desc, 0, sizeof(surf_desc));
    surf_desc.nextInChain = (WGPUChainedStruct*)&canvas_src;

    wgpu_context.surface
      = wgpuInstanceCreateSurface(wgpu_context.instance, &surf_desc);
  }

  /* Configure surface */
  {
    WGPUSurfaceConfiguration config;
    memset(&config, 0, sizeof(config));
    config.device      = wgpu_context.device;
    config.format      = wgpu_context.render_format;
    config.usage       = WGPUTextureUsage_RenderAttachment;
    config.alphaMode   = WGPUCompositeAlphaMode_Opaque;
    config.width       = (uint32_t)wgpu_context.width;
    config.height      = (uint32_t)wgpu_context.height;
    config.presentMode = WGPUPresentMode_Fifo;
    wgpuSurfaceConfigure(wgpu_context.surface, &config);
  }

  wgpu_swapchain_init(&wgpu_context);
  JSSetupInput();
  wgpu_context.desc.init_cb(&wgpu_context);
}

#else /* !__WAJIC__ */
/* -------------------------------------------------------------------------- *
 * Native (GLFW/Dawn) platform
 * -------------------------------------------------------------------------- */

static struct {
  input_event_type_t event_type;
  button_t button_type;
  double cursor_pos[2];
  double cursor_pos_delta[2];
  double mouse_offset[2];
  WGPUBool mouse_btn_pressed;
  WGPUBool alt_key;
  WGPUBool ctrl_key;
  WGPUBool shift_key;
  keycode_t key_code;
  uint32_t char_code;
  int window_width;
  int window_height;
  uint8_t
    keys_down[KEY_NUM]; /* persistent key state, survives event overwrites */
  /* File drop state */
  char drop_paths[MAX_DROP_PATHS][MAX_DROP_PATH_LEN];
  int drop_count;
} input_state = {0};

static GLFWwindow* platform_window = NULL;

/* Forward declarations */
static void wgpu_platform_start(wgpu_context_t* wgpu_context);
static void wgpu_swapchain_init(wgpu_context_t* wgpu_context);
static void wgpu_swapchain_discard(wgpu_context_t* wgpu_context);
static void wgpu_swapchain_resized(wgpu_context_t* wgpu_context);
static WGPUTextureView wgpu_swapchain_next(wgpu_context_t* wgpu_context);
static void wgpu_capture_and_exit(wgpu_context_t* wgpu_context,
                                  const char* out_path);

static keycode_t remap_glfw_key_code(int key)
{
  keycode_t key_code = KEY_UNKNOWN;
  switch (key) {
      // clang-format off
    case GLFW_KEY_ESCAPE:        key_code = KEY_ESCAPE;        break;
    case GLFW_KEY_TAB:           key_code = KEY_TAB;           break;
    case GLFW_KEY_LEFT_SHIFT:    key_code = KEY_LEFT_SHIFT;    break;
    case GLFW_KEY_RIGHT_SHIFT:   key_code = KEY_RIGHT_SHIFT;   break;
    case GLFW_KEY_LEFT_CONTROL:  key_code = KEY_LEFT_CONTROL;  break;
    case GLFW_KEY_RIGHT_CONTROL: key_code = KEY_RIGHT_CONTROL; break;
    case GLFW_KEY_LEFT_ALT:      key_code = KEY_LEFT_ALT;      break;
    case GLFW_KEY_RIGHT_ALT:     key_code = KEY_RIGHT_ALT;     break;
    case GLFW_KEY_LEFT_SUPER:    key_code = KEY_LEFT_SUPER;    break;
    case GLFW_KEY_RIGHT_SUPER:   key_code = KEY_RIGHT_SUPER;   break;
    case GLFW_KEY_MENU:          key_code = KEY_MENU;          break;
    case GLFW_KEY_NUM_LOCK:      key_code = KEY_NUM_LOCK;      break;
    case GLFW_KEY_CAPS_LOCK:     key_code = KEY_CAPS_LOCK;     break;
    case GLFW_KEY_PRINT_SCREEN:  key_code = KEY_PRINT_SCREEN;  break;
    case GLFW_KEY_SCROLL_LOCK:   key_code = KEY_SCROLL_LOCK;   break;
    case GLFW_KEY_PAUSE:         key_code = KEY_PAUSE;         break;
    case GLFW_KEY_DELETE:        key_code = KEY_DELETE;        break;
    case GLFW_KEY_BACKSPACE:     key_code = KEY_BACKSPACE;     break;
    case GLFW_KEY_ENTER:         key_code = KEY_ENTER;         break;
    case GLFW_KEY_HOME:          key_code = KEY_HOME;          break;
    case GLFW_KEY_END:           key_code = KEY_END;           break;
    case GLFW_KEY_PAGE_UP:       key_code = KEY_PAGE_UP;       break;
    case GLFW_KEY_PAGE_DOWN:     key_code = KEY_PAGE_DOWN;     break;
    case GLFW_KEY_INSERT:        key_code = KEY_INSERT;        break;
    case GLFW_KEY_LEFT:          key_code = KEY_LEFT;          break;
    case GLFW_KEY_RIGHT:         key_code = KEY_RIGHT;         break;
    case GLFW_KEY_DOWN:          key_code = KEY_DOWN;          break;
    case GLFW_KEY_UP:            key_code = KEY_UP;            break;
    case GLFW_KEY_F1:            key_code = KEY_F1;            break;
    case GLFW_KEY_F2:            key_code = KEY_F2;            break;
    case GLFW_KEY_F3:            key_code = KEY_F3;            break;
    case GLFW_KEY_F4:            key_code = KEY_F4;            break;
    case GLFW_KEY_F5:            key_code = KEY_F5;            break;
    case GLFW_KEY_F6:            key_code = KEY_F6;            break;
    case GLFW_KEY_F7:            key_code = KEY_F7;            break;
    case GLFW_KEY_F8:            key_code = KEY_F8;            break;
    case GLFW_KEY_F9:            key_code = KEY_F9;            break;
    case GLFW_KEY_F10:           key_code = KEY_F10;           break;
    case GLFW_KEY_F11:           key_code = KEY_F11;           break;
    case GLFW_KEY_F12:           key_code = KEY_F12;           break;
    case GLFW_KEY_F13:           key_code = KEY_F13;           break;
    case GLFW_KEY_F14:           key_code = KEY_F14;           break;
    case GLFW_KEY_F15:           key_code = KEY_F15;           break;
    case GLFW_KEY_F16:           key_code = KEY_F16;           break;
    case GLFW_KEY_F17:           key_code = KEY_F17;           break;
    case GLFW_KEY_F18:           key_code = KEY_F18;           break;
    case GLFW_KEY_F19:           key_code = KEY_F19;           break;
    case GLFW_KEY_F20:           key_code = KEY_F20;           break;
    case GLFW_KEY_F21:           key_code = KEY_F21;           break;
    case GLFW_KEY_F22:           key_code = KEY_F22;           break;
    case GLFW_KEY_F23:           key_code = KEY_F23;           break;
    case GLFW_KEY_F24:           key_code = KEY_F24;           break;
    case GLFW_KEY_F25:           key_code = KEY_F25;           break;

    /* Numeric keypad */
    case GLFW_KEY_KP_DIVIDE:     key_code = KEY_KP_DIVIDE;     break;
    case GLFW_KEY_KP_MULTIPLY:   key_code = KEY_KP_MULTIPLY;   break;
    case GLFW_KEY_KP_SUBTRACT:   key_code = KEY_KP_SUBTRACT;   break;
    case GLFW_KEY_KP_ADD:        key_code = KEY_KP_ADD;        break;

    /* These should have been detected in secondary keysym test above! */
    case GLFW_KEY_KP_0:          key_code = KEY_KP_0;          break;
    case GLFW_KEY_KP_1:          key_code = KEY_KP_1;          break;
    case GLFW_KEY_KP_2:          key_code = KEY_KP_2;          break;
    case GLFW_KEY_KP_3:          key_code = KEY_KP_3;          break;
    case GLFW_KEY_KP_4:          key_code = KEY_KP_4;          break;
    case GLFW_KEY_KP_5:          key_code = KEY_KP_5;          break;
    case GLFW_KEY_KP_6:          key_code = KEY_KP_6;          break;
    case GLFW_KEY_KP_7:          key_code = KEY_KP_7;          break;
    case GLFW_KEY_KP_8:          key_code = KEY_KP_8;          break;
    case GLFW_KEY_KP_9:          key_code = KEY_KP_9;          break;
    case GLFW_KEY_KP_DECIMAL:    key_code = KEY_KP_DECIMAL;    break;
    case GLFW_KEY_KP_EQUAL:      key_code = KEY_KP_EQUAL;      break;
    case GLFW_KEY_KP_ENTER:      key_code = KEY_KP_ENTER;      break;

    /*
     * Last resort: Check for printable keys (should not happen if the XKB
     * extension is available). This will give a layout dependent mapping
     * (which is wrong, and we may miss some keys, especially on non-US
     * keyboards), but it's better than nothing...
     */
    case GLFW_KEY_A:             key_code = KEY_A;             break;
    case GLFW_KEY_B:             key_code = KEY_B;             break;
    case GLFW_KEY_C:             key_code = KEY_C;             break;
    case GLFW_KEY_D:             key_code = KEY_D;             break;
    case GLFW_KEY_E:             key_code = KEY_E;             break;
    case GLFW_KEY_F:             key_code = KEY_F;             break;
    case GLFW_KEY_G:             key_code = KEY_G;             break;
    case GLFW_KEY_H:             key_code = KEY_H;             break;
    case GLFW_KEY_I:             key_code = KEY_I;             break;
    case GLFW_KEY_J:             key_code = KEY_J;             break;
    case GLFW_KEY_K:             key_code = KEY_K;             break;
    case GLFW_KEY_L:             key_code = KEY_L;             break;
    case GLFW_KEY_M:             key_code = KEY_M;             break;
    case GLFW_KEY_N:             key_code = KEY_N;             break;
    case GLFW_KEY_O:             key_code = KEY_O;             break;
    case GLFW_KEY_P:             key_code = KEY_P;             break;
    case GLFW_KEY_Q:             key_code = KEY_Q;             break;
    case GLFW_KEY_R:             key_code = KEY_R;             break;
    case GLFW_KEY_S:             key_code = KEY_S;             break;
    case GLFW_KEY_T:             key_code = KEY_T;             break;
    case GLFW_KEY_U:             key_code = KEY_U;             break;
    case GLFW_KEY_V:             key_code = KEY_V;             break;
    case GLFW_KEY_W:             key_code = KEY_W;             break;
    case GLFW_KEY_X:             key_code = KEY_X;             break;
    case GLFW_KEY_Y:             key_code = KEY_Y;             break;
    case GLFW_KEY_Z:             key_code = KEY_Z;             break;
    case GLFW_KEY_1:             key_code = KEY_1;             break;
    case GLFW_KEY_2:             key_code = KEY_2;             break;
    case GLFW_KEY_3:             key_code = KEY_3;             break;
    case GLFW_KEY_4:             key_code = KEY_4;             break;
    case GLFW_KEY_5:             key_code = KEY_5;             break;
    case GLFW_KEY_6:             key_code = KEY_6;             break;
    case GLFW_KEY_7:             key_code = KEY_7;             break;
    case GLFW_KEY_8:             key_code = KEY_8;             break;
    case GLFW_KEY_9:             key_code = KEY_9;             break;
    case GLFW_KEY_0:             key_code = KEY_0;             break;
    case GLFW_KEY_SPACE:         key_code = KEY_SPACE;         break;
    case GLFW_KEY_MINUS:         key_code = KEY_MINUS;         break;
    case GLFW_KEY_EQUAL:         key_code = KEY_EQUAL;         break;
    case GLFW_KEY_LEFT_BRACKET:  key_code = KEY_LEFT_BRACKET;  break;
    case GLFW_KEY_RIGHT_BRACKET: key_code = KEY_RIGHT_BRACKET; break;
    case GLFW_KEY_BACKSLASH:     key_code = KEY_BACKSLASH;     break;
    case GLFW_KEY_SEMICOLON:     key_code = KEY_SEMICOLON;     break;
    case GLFW_KEY_APOSTROPHE:    key_code = KEY_APOSTROPHE;    break;
    case GLFW_KEY_GRAVE_ACCENT:  key_code = KEY_GRAVE_ACCENT;  break;
    case GLFW_KEY_COMMA:         key_code = KEY_COMMA;         break;
    case GLFW_KEY_PERIOD:        key_code = KEY_PERIOD;        break;
    case GLFW_KEY_SLASH:         key_code = KEY_SLASH;         break;
    case GLFW_KEY_WORLD_1:       key_code = KEY_WORLD_1;       break;
    default:                     key_code = KEY_UNKNOWN;       break;
      // clang-format on
  }

  return key_code;
}

void wgpu_start(const wgpu_desc_t* desc)
{
  assert(desc);
  assert(desc->title);
  assert((desc->width >= 0) && (desc->height >= 0));
  assert(desc->init_cb && desc->frame_cb && desc->shutdown_cb);

  stm_setup();

  memset(&wgpu_context, 0, sizeof(wgpu_context));

  wgpu_context.desc  = *desc;
  wgpu_context.width = VALUE_OR(wgpu_context.desc.width, DEFAULT_WINDOW_WIDTH);
  wgpu_context.height
    = VALUE_OR(wgpu_context.desc.height, DEFAULT_WINDOW_HEIGHT);
  wgpu_context.desc.sample_count = VALUE_OR(wgpu_context.desc.sample_count, 1);
  wgpu_context.input_event_cb    = desc->input_event_cb;

  wgpu_platform_start(&wgpu_context);
}

static void glfw_key_cb(GLFWwindow* window, int key, int scancode, int action,
                        int mods)
{
  UNUSED_VAR(window);
  UNUSED_VAR(scancode);

  /* Auto-repeat changes no key state, and must not cancel a pending event such
   * as a mouse move (only one event is delivered per frame). */
  if (action == GLFW_REPEAT) {
    return;
  }

  /* Determine event type */
  input_state.event_type = INPUT_EVENT_TYPE_INVALID;
  if (action == GLFW_PRESS) {
    input_state.event_type = INPUT_EVENT_TYPE_KEY_DOWN;
  }
  else if (action == GLFW_RELEASE) {
    input_state.event_type = INPUT_EVENT_TYPE_KEY_UP;
  }
  /* Determine modifier */
  input_state.alt_key   = (mods & GLFW_MOD_ALT);
  input_state.ctrl_key  = (mods & GLFW_MOD_CONTROL);
  input_state.shift_key = (mods & GLFW_MOD_SHIFT);
  /* Remap GLFW keycode to internal code */
  input_state.key_code = remap_glfw_key_code(key);

  /* Maintain persistent key state (not lost when other events overwrite
   * event_type, e.g. continuous MOUSE_MOVE on some platforms). */
  if (input_state.key_code < KEY_NUM) {
    input_state.keys_down[input_state.key_code] = (action == GLFW_PRESS) ? 1 : 0;
  }
}

static void glfw_char_cb(GLFWwindow* window, unsigned int chr)
{
  UNUSED_VAR(window);

  input_state.event_type = INPUT_EVENT_TYPE_CHAR;
  input_state.char_code  = chr;
}

static void glfw_mousebutton_cb(GLFWwindow* window, int button, int action,
                                int mods)
{
  /* Determine event type */
  input_state.event_type = INPUT_EVENT_TYPE_INVALID;
  if (action == GLFW_PRESS) {
    input_state.event_type        = INPUT_EVENT_TYPE_MOUSE_DOWN;
    input_state.mouse_btn_pressed = 1;
  }
  else if (action == GLFW_RELEASE) {
    input_state.event_type        = INPUT_EVENT_TYPE_MOUSE_UP;
    input_state.mouse_btn_pressed = 0;
  }
  /* Determine mouse button type */
  input_state.button_type = BUTTON_UNDEFINED;
  if (button == GLFW_MOUSE_BUTTON_LEFT) {
    input_state.button_type = BUTTON_LEFT;
  }
  else if (button == GLFW_MOUSE_BUTTON_MIDDLE) {
    input_state.button_type = BUTTON_MIDDLE;
  }
  else if (button == GLFW_MOUSE_BUTTON_RIGHT) {
    input_state.button_type = BUTTON_RIGHT;
  }
  /* Determine modifier */
  input_state.alt_key   = (mods & GLFW_MOD_ALT);
  input_state.ctrl_key  = (mods & GLFW_MOD_CONTROL);
  input_state.shift_key = (mods & GLFW_MOD_SHIFT);
  /* Get cursor position */
  glfwGetCursorPos(window, &input_state.cursor_pos[0],
                   &input_state.cursor_pos[1]);
}

static void glfw_cursorpos_cb(GLFWwindow* window, double xpos, double ypos)
{
  /* Determine event type */
  input_state.event_type = INPUT_EVENT_TYPE_MOUSE_MOVE;
  /* Determine modifier */
  input_state.alt_key = (glfwGetKey(window, GLFW_KEY_LEFT_ALT) == 1)
                        || (glfwGetKey(window, GLFW_KEY_RIGHT_ALT) == 1);
  input_state.ctrl_key = (glfwGetKey(window, GLFW_KEY_LEFT_CONTROL) == 1)
                         || (glfwGetKey(window, GLFW_KEY_RIGHT_CONTROL) == 1);
  input_state.shift_key = (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == 1)
                          || (glfwGetKey(window, GLFW_KEY_RIGHT_SHIFT) == 1);
  /* Determine delta */
  input_state.cursor_pos_delta[0] = input_state.cursor_pos[0] - xpos;
  input_state.cursor_pos_delta[1] = input_state.cursor_pos[1] - ypos;
  /* Set new cursor position */
  input_state.cursor_pos[0] = xpos;
  input_state.cursor_pos[1] = ypos;
}

static void glfw_scroll_cb(GLFWwindow* window, double xoffset, double yoffset)
{
  /* Determine event type */
  input_state.event_type = INPUT_EVENT_TYPE_MOUSE_SCROLL;
  /* Determine modifier */
  input_state.alt_key = (glfwGetKey(window, GLFW_KEY_LEFT_ALT) == 1)
                        || (glfwGetKey(window, GLFW_KEY_RIGHT_ALT) == 1);
  input_state.ctrl_key = (glfwGetKey(window, GLFW_KEY_LEFT_CONTROL) == 1)
                         || (glfwGetKey(window, GLFW_KEY_RIGHT_CONTROL) == 1);
  input_state.shift_key = (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == 1)
                          || (glfwGetKey(window, GLFW_KEY_RIGHT_SHIFT) == 1);
  /* Set mouse wheel offset */
  input_state.mouse_offset[0] = xoffset;
  input_state.mouse_offset[1] = yoffset;
  /* Get cursor position */
  glfwGetCursorPos(window, &input_state.cursor_pos[0],
                   &input_state.cursor_pos[1]);
}

static void glfw_resize_cb(GLFWwindow* window, int width, int height)
{
  wgpu_context_t* wgpu_context
    = (wgpu_context_t*)glfwGetWindowUserPointer(window);
  wgpu_context->width  = width;
  wgpu_context->height = height;
  wgpu_swapchain_resized(wgpu_context);

  /* Determine event type */
  input_state.event_type = INPUT_EVENT_TYPE_RESIZED;
  /* Window width */
  input_state.window_width  = wgpu_context->width;
  input_state.window_height = wgpu_context->height;
}

static void glfw_drop_cb(GLFWwindow* window, int count, const char** paths)
{
  UNUSED_VAR(window);

  input_state.event_type = INPUT_EVENT_TYPE_FILE_DROP;
  input_state.drop_count = (count > MAX_DROP_PATHS) ? MAX_DROP_PATHS : count;
  for (int i = 0; i < input_state.drop_count; i++) {
    strncpy(input_state.drop_paths[i], paths[i], MAX_DROP_PATH_LEN - 1);
    input_state.drop_paths[i][MAX_DROP_PATH_LEN - 1] = '\0';
  }
}

void wgpu_set_cursor_captured(bool captured)
{
  if (!platform_window) {
    return;
  }
  glfwSetInputMode(platform_window, GLFW_CURSOR,
                   captured ? GLFW_CURSOR_DISABLED : GLFW_CURSOR_NORMAL);
  /* The position reported from here on differs from the last event's: take it
   * over now, so that the first motion does not register as a jump */
  glfwGetCursorPos(platform_window, &input_state.cursor_pos[0],
                   &input_state.cursor_pos[1]);
}

static void uncaptured_error_cb(const WGPUDevice* dev, WGPUErrorType type,
                                WGPUStringView message, void* userdata1,
                                void* userdata2)
{
  UNUSED_VAR(dev);
  UNUSED_VAR(userdata1);
  UNUSED_VAR(userdata2);
  if (type != WGPUErrorType_NoError) {
    printf("UNCAPTURED ERROR: %s\n", message.data);
  }
}

static void device_lost_cb(const WGPUDevice* dev, WGPUDeviceLostReason reason,
                           WGPUStringView message, void* userdata1,
                           void* userdata2)
{
  UNUSED_VAR(dev);
  UNUSED_VAR(reason);
  UNUSED_VAR(userdata1);
  UNUSED_VAR(userdata2);
  printf("DEVICE LOST: %s\n", message.data);
}

static void error_scope_cb(WGPUPopErrorScopeStatus status, WGPUErrorType type,
                           WGPUStringView message, void* userdata1,
                           void* userdata2)
{
  UNUSED_VAR(status);
  UNUSED_VAR(userdata1);
  UNUSED_VAR(userdata2);
  if (type != WGPUErrorType_NoError) {
    printf("ERROR: %s\n", message.data);
  }
}

static void logging_cb(WGPULoggingType type, WGPUStringView message,
                       void* userdata1, void* userdata2)
{
  UNUSED_VAR(type);
  UNUSED_VAR(userdata1);
  UNUSED_VAR(userdata2);
  printf("LOG: %s\n", message.data);
}

static void request_device_cb(WGPURequestDeviceStatus status, WGPUDevice device,
                              WGPUStringView message, void* userdata1,
                              void* userdata2)
{
  UNUSED_VAR(status);
  UNUSED_VAR(message);
  UNUSED_VAR(userdata2);
  wgpu_context_t* wgpu_context   = (wgpu_context_t*)userdata1;
  wgpu_context->device           = device;
  wgpu_context->async_setup_done = 1;
}

static void request_adapter_cb(WGPURequestAdapterStatus status,
                               WGPUAdapter adapter, WGPUStringView message,
                               void* userdata1, void* userdata2)
{
  UNUSED_VAR(message);
  UNUSED_VAR(userdata2);
  wgpu_context_t* wgpu_context = (wgpu_context_t*)userdata1;
  if (status != WGPURequestAdapterStatus_Success) {
    printf("wgpuInstanceRequestAdapter failed!\n");
    exit(10);
  }
  wgpu_context->adapter = adapter;
}

static void request_adapter(wgpu_context_t* wgpu_context)
{
  WGPUFuture future
    = wgpuInstanceRequestAdapter(wgpu_context->instance, 0,
                                 (WGPURequestAdapterCallbackInfo){
                                   .mode      = WGPUCallbackMode_WaitAnyOnly,
                                   .callback  = request_adapter_cb,
                                   .userdata1 = wgpu_context,
                                 });
  WGPUFutureWaitInfo future_info = {.future = future};
  WGPUWaitStatus res
    = wgpuInstanceWaitAny(wgpu_context->instance, 1, &future_info, UINT64_MAX);
  assert(res == WGPUWaitStatus_Success);
}

static void request_device(wgpu_context_t* wgpu_context)
{
  /* Always include Depth32FloatStencil8 feature */
  WGPUFeatureName default_features[] = {WGPUFeatureName_Depth32FloatStencil8};
  uint32_t default_feature_count     = 1;

  /* Combine default features with user-requested features */
  uint32_t total_feature_count = default_feature_count
                                 + wgpu_context->desc.required_feature_count
                                 + wgpu_context->desc.optional_feature_count;
  WGPUFeatureName* all_features
    = (WGPUFeatureName*)malloc(total_feature_count * sizeof(WGPUFeatureName));

  /* Copy default features */
  for (uint32_t i = 0; i < default_feature_count; ++i) {
    all_features[i] = default_features[i];
  }

  /* Copy user-requested features (avoid duplicates) */
  uint32_t actual_count = default_feature_count;
  for (uint32_t i = 0; i < wgpu_context->desc.required_feature_count; ++i) {
    WGPUFeatureName feature = wgpu_context->desc.required_features[i];
    /* Check if feature is not already in the list */
    WGPUBool is_duplicate = 0;
    for (uint32_t j = 0; j < actual_count; ++j) {
      if (all_features[j] == feature) {
        is_duplicate = 1;
        break;
      }
    }
    if (!is_duplicate) {
      all_features[actual_count++] = feature;
    }
  }
  for (uint32_t i = 0; i < wgpu_context->desc.optional_feature_count; ++i) {
    WGPUFeatureName feature = wgpu_context->desc.optional_features[i];
    if (wgpuAdapterHasFeature(wgpu_context->adapter, feature)) {
      all_features[actual_count++] = feature;
    }
  }

  /* Query adapter limits so we can request the maximum buffer sizes */
  WGPULimits adapter_limits = WGPU_LIMITS_INIT;
  WGPUStatus limits_status
    = wgpuAdapterGetLimits(wgpu_context->adapter, &adapter_limits);

  WGPULimits required_limits            = WGPU_LIMITS_INIT;
  WGPULimits const* required_limits_ptr = NULL;
  if (limits_status == WGPUStatus_Success) {
    required_limits.maxBufferSize = adapter_limits.maxBufferSize;
    required_limits.maxStorageBufferBindingSize
      = adapter_limits.maxStorageBufferBindingSize;
    required_limits_ptr = &required_limits;
  }

  WGPUDeviceDescriptor dev_desc = {
    .requiredFeatureCount = actual_count,
    .requiredFeatures     = all_features,
    .requiredLimits       = required_limits_ptr,
    .deviceLostCallbackInfo
    = {
      .mode     = WGPUCallbackMode_AllowProcessEvents,
      .callback = device_lost_cb,
    },
    .uncapturedErrorCallbackInfo
    = {
      .callback = uncaptured_error_cb,
    },
  };
  WGPUFuture future
    = wgpuAdapterRequestDevice(wgpu_context->adapter, &dev_desc,
                               (WGPURequestDeviceCallbackInfo){
                                 .mode      = WGPUCallbackMode_WaitAnyOnly,
                                 .callback  = request_device_cb,
                                 .userdata1 = wgpu_context,
                               });
  WGPUFutureWaitInfo future_info = {.future = future};
  WGPUWaitStatus res
    = wgpuInstanceWaitAny(wgpu_context->instance, 1, &future_info, UINT64_MAX);
  assert(res == WGPUWaitStatus_Success);
  assert(wgpu_context->device);

  /* Free the combined features array */
  free(all_features);
}

static void update_input_event(input_event_t* input_event, uint64_t frame_count)
{
  (*input_event) = (input_event_t){
    .frame_count       = frame_count,
    .type              = input_state.event_type,
    .key_code          = input_state.key_code,
    .char_code         = input_state.char_code,
    .mouse_button      = input_state.button_type,
    .mouse_btn_pressed = input_state.mouse_btn_pressed,
    .mouse_x           = input_state.cursor_pos[0],
    .mouse_y           = input_state.cursor_pos[1],
    .mouse_dx          = input_state.cursor_pos_delta[0],
    .mouse_dy          = input_state.cursor_pos_delta[1],
    .scroll_x          = input_state.mouse_offset[0],
    .scroll_y          = input_state.mouse_offset[1],
    .window_width      = input_state.window_width,
    .window_height     = input_state.window_height,
  };
  memcpy(input_event->keys_down, input_state.keys_down,
         sizeof(input_state.keys_down));
  /* Copy file drop data */
  input_event->drop_count = input_state.drop_count;
  if (input_state.event_type == INPUT_EVENT_TYPE_FILE_DROP) {
    memcpy(input_event->drop_paths, input_state.drop_paths,
           sizeof(input_state.drop_paths));
  }
}

static const char* backend_type_str(WGPUBackendType type)
{
  switch (type) {
    case WGPUBackendType_Null:
      return "Null";
    case WGPUBackendType_WebGPU:
      return "WebGPU";
    case WGPUBackendType_D3D11:
      return "D3D11";
    case WGPUBackendType_D3D12:
      return "D3D12";
    case WGPUBackendType_Metal:
      return "Metal";
    case WGPUBackendType_Vulkan:
      return "Vulkan";
    case WGPUBackendType_OpenGL:
      return "OpenGL";
    case WGPUBackendType_OpenGLES:
      return "OpenGL ES";
    default:
      return "Unknown";
  }
}

static const char* adapter_type_str(WGPUAdapterType type)
{
  switch (type) {
    case WGPUAdapterType_DiscreteGPU:
      return "Discrete GPU";
    case WGPUAdapterType_IntegratedGPU:
      return "Integrated GPU";
    case WGPUAdapterType_CPU:
      return "CPU";
    default:
      return "Unknown";
  }
}

static void copy_string_view(char* dst, size_t dst_size, WGPUStringView sv)
{
  if (sv.data && sv.length > 0) {
    size_t n = sv.length < dst_size - 1 ? sv.length : dst_size - 1;
    memcpy(dst, sv.data, n);
    dst[n] = '\0';
  }
  else {
    dst[0] = '\0';
  }
}

static void query_platform_info(wgpu_context_t* wgpu_context)
{
  wgpu_platform_info_t* info = &wgpu_context->platform_info;
  memset(info, 0, sizeof(*info));

  WGPUAdapterInfo ai = {0};
  if (wgpuAdapterGetInfo(wgpu_context->adapter, &ai) == WGPUStatus_Success) {
    copy_string_view(info->vendor, sizeof(info->vendor), ai.vendor);
    copy_string_view(info->architecture, sizeof(info->architecture),
                     ai.architecture);
    copy_string_view(info->device, sizeof(info->device), ai.device);
    copy_string_view(info->description, sizeof(info->description),
                     ai.description);
    snprintf(info->backend, sizeof(info->backend), "%s",
             backend_type_str(ai.backendType));
    snprintf(info->adapter_type, sizeof(info->adapter_type), "%s",
             adapter_type_str(ai.adapterType));
    info->vendor_id = ai.vendorID;
    info->device_id = ai.deviceID;
    wgpuAdapterInfoFreeMembers(ai);
  }

  printf("WebGPU Platform Info:\n");
  printf("  Backend:      %s\n", info->backend);
  printf("  Adapter:      %s\n", info->adapter_type);
  printf("  Device:       %s\n", info->device);
  printf("  Vendor:       %s (0x%04X)\n", info->vendor, info->vendor_id);
  printf("  Architecture: %s\n", info->architecture);
  printf("  Description:  %s\n", info->description);
}

static void wgpu_platform_start(wgpu_context_t* wgpu_context)
{
#define wgpu_context_struct ((struct wgpu_context_t*)wgpu_context)

  assert(wgpu_context->instance == 0);

  WGPUInstanceFeatureName requiredFeatures[1]
    = {WGPUInstanceFeatureName_TimedWaitAny};
  wgpu_context->instance = wgpuCreateInstance(&(WGPUInstanceDescriptor){
    .requiredFeatureCount = 1,
    .requiredFeatures     = requiredFeatures,
  });
  assert(wgpu_context->instance);
  request_adapter(wgpu_context);
  request_device(wgpu_context);
  query_platform_info(wgpu_context);

  wgpuDeviceSetLoggingCallback(
    wgpu_context->device, (WGPULoggingCallbackInfo){.callback = logging_cb});
  wgpuDevicePushErrorScope(wgpu_context->device, WGPUErrorFilter_Validation);
  wgpu_context->queue = wgpuDeviceGetQueue(wgpu_context->device);

  glfwInit();
  glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
  GLFWwindow* window = glfwCreateWindow(
    wgpu_context->width, wgpu_context->height, wgpu_context->desc.title, 0, 0);
  platform_window = window;
  /* On HiDPI displays the framebuffer (physical pixels) may be larger than the
   * logical window size.  Always use the framebuffer dimensions so that the
   * WebGPU surface, depth textures, and viewports are consistent. */
  glfwGetFramebufferSize(window, &wgpu_context->width, &wgpu_context->height);
  glfwSetWindowUserPointer(window, wgpu_context);
  glfwSetKeyCallback(window, glfw_key_cb);
  glfwSetCharCallback(window, glfw_char_cb);
  glfwSetMouseButtonCallback(window, glfw_mousebutton_cb);
  glfwSetCursorPosCallback(window, glfw_cursorpos_cb);
  glfwSetScrollCallback(window, glfw_scroll_cb);
  /* Use framebuffer-size callback so width/height are always in physical
   * (device) pixels, matching what Dawn uses for the swapchain texture. */
  glfwSetFramebufferSizeCallback(window, glfw_resize_cb);
  glfwSetDropCallback(window, glfw_drop_cb);

  wgpu_context->surface
    = glfw_create_surface_for_window(wgpu_context->instance, window);
  assert(wgpu_context->surface);
  WGPUSurfaceCapabilities surf_caps;
  wgpuSurfaceGetCapabilities(wgpu_context->surface, wgpu_context->adapter,
                             &surf_caps);
  wgpu_context->render_format = surf_caps.formats[0];
  for (uint32_t f = 0; f < surf_caps.formatCount; ++f) {
    if (surf_caps.formats[f] == WGPUTextureFormat_BGRA8Unorm) {
      wgpu_context->render_format = surf_caps.formats[f];
    }
  }

  const char* capture_frame_env = getenv("WGPU_CAPTURE_FRAME");
  const uint64_t capture_frame
    = (capture_frame_env && *capture_frame_env)
        ? strtoull(capture_frame_env, NULL, 10)
        : 0;
  const char* capture_file_env = getenv("WGPU_CAPTURE_FILE");
  const char* capture_file
    = (capture_file_env && *capture_file_env) ? capture_file_env : "capture.png";

  /* Arm the fixed clock before init_cb, not at the first frame: examples seed
   * rand() and take their first timestamp during init, and an init-time wall
   * clock followed by a fixed per-frame clock gives a garbage first delta. */
  if (0 != capture_frame) {
    wgpu_fixed_time_enabled = 1;
    wgpu_fixed_time_ns      = 0;
    glfwSetTime(0.0);
  }

  wgpu_swapchain_init(wgpu_context);
  wgpu_context->desc.init_cb(wgpu_context_struct);
  wgpuDevicePopErrorScope(
    wgpu_context->device,
    (WGPUPopErrorScopeCallbackInfo){.mode = WGPUCallbackMode_AllowProcessEvents,
                                    .callback = error_scope_cb});
  wgpuInstanceProcessEvents(wgpu_context->instance);

  uint64_t frame_count      = 1;
  input_event_t input_event = {0};

  while (!glfwWindowShouldClose(window)) {
    if (0 != capture_frame) {
      wgpu_fixed_time_ns = (frame_count - 1) * WGPU_CAPTURE_STEP_NS;
      glfwSetTime((double)(frame_count - 1) / 60.0);
    }
    glfwPollEvents();
    /* A capture ignores input: the real cursor crossing the window would
     * otherwise steer cameras and shader inputs. */
    if (0 != capture_frame) {
      input_state.event_type = INPUT_EVENT_TYPE_INVALID;
    }
    if (wgpu_context->input_event_cb
        && input_state.event_type != INPUT_EVENT_TYPE_INVALID) {
      update_input_event(&input_event, frame_count);
      wgpu_context->input_event_cb(wgpu_context, &input_event);
      input_state.event_type = INPUT_EVENT_TYPE_INVALID;
    }
    wgpuDevicePushErrorScope(wgpu_context->device, WGPUErrorFilter_Validation);
    wgpu_context->swapchain_view = wgpu_swapchain_next(wgpu_context);
    if (wgpu_context->swapchain_view) {
      wgpu_context->desc.frame_cb(wgpu_context_struct);
      if (0 != capture_frame && frame_count == capture_frame
          && wgpu_context->swapchain_tex) {
        wgpu_capture_and_exit(wgpu_context, capture_file); /* does not return */
      }
      wgpuTextureViewRelease(wgpu_context->swapchain_view);
      wgpu_context->swapchain_view = 0;
      wgpuSurfacePresent(wgpu_context->surface);
      if (wgpu_context->swapchain_tex) {
        wgpuTextureRelease(wgpu_context->swapchain_tex);
        wgpu_context->swapchain_tex = 0;
      }
    }
    wgpuDevicePopErrorScope(wgpu_context->device,
                            (WGPUPopErrorScopeCallbackInfo){
                              .mode     = WGPUCallbackMode_AllowProcessEvents,
                              .callback = error_scope_cb});
    wgpuInstanceProcessEvents(wgpu_context->instance);
    frame_count++;
  }
  wgpu_context->desc.shutdown_cb(wgpu_context_struct);
  /* Clean up mipmap generator if it was created */
  if (wgpu_context->mipmap_generator) {
    wgpu_mipmap_generator_destroy(wgpu_context->mipmap_generator);
    wgpu_context->mipmap_generator = NULL;
  }
  wgpu_swapchain_discard(wgpu_context);
  wgpuDeviceRelease(wgpu_context->device);
  wgpuAdapterRelease(wgpu_context->adapter);
}

/* -------------------------------------------------------------------------- *
 * WebGPU SwapChain
 * Ref:
 * https://github.com/floooh/sokol-samples/blob/master/wgpu/wgpu_entry_swapchain.c
 * -------------------------------------------------------------------------- */

static void wgpu_swapchain_init(wgpu_context_t* wgpu_context)
{
  assert(wgpu_context->adapter);
  assert(wgpu_context->device);
  assert(wgpu_context->surface);
  assert(wgpu_context->render_format != WGPUTextureFormat_Undefined);
  assert(0 == wgpu_context->depth_stencil_tex);
  assert(0 == wgpu_context->depth_stencil_view);
  assert(0 == wgpu_context->msaa_tex);
  assert(0 == wgpu_context->msaa_view);

  wgpuSurfaceConfigure(wgpu_context->surface,
                       &(WGPUSurfaceConfiguration){
                         .device      = wgpu_context->device,
                         .format      = wgpu_context->render_format,
                         /* CopySrc so a capture can read the backbuffer back */
                         .usage       = WGPUTextureUsage_RenderAttachment
                                        | WGPUTextureUsage_CopySrc,
                         .alphaMode   = WGPUCompositeAlphaMode_Auto,
                         .width       = (uint32_t)wgpu_context->width,
                         .height      = (uint32_t)wgpu_context->height,
                         .presentMode = WGPUPresentMode_Fifo,
                       });

  if (!wgpu_context->desc.no_depth_buffer) {
    wgpu_context->depth_stencil_format = WGPUTextureFormat_Depth32FloatStencil8;
    wgpu_context->depth_stencil_tex = wgpuDeviceCreateTexture(wgpu_context->device, &(WGPUTextureDescriptor){
                                                                        .usage = WGPUTextureUsage_RenderAttachment,
                                                                        .dimension = WGPUTextureDimension_2D,
                                                                        .size = {
                                                                               .width = (uint32_t) wgpu_context->width,
                                                                               .height = (uint32_t) wgpu_context->height,
                                                                               .depthOrArrayLayers = 1,
                                                                        },
                                                                        .format = wgpu_context->depth_stencil_format,
                                                                        .mipLevelCount = 1,
                                                                        .sampleCount = (uint32_t)wgpu_context->desc.sample_count
                                                                      });
    assert(wgpu_context->depth_stencil_tex);
    wgpu_context->depth_stencil_view
      = wgpuTextureCreateView(wgpu_context->depth_stencil_tex, 0);
    assert(wgpu_context->depth_stencil_view);
  }

  if (wgpu_context->desc.sample_count > 1) {
    wgpu_context->msaa_tex = wgpuDeviceCreateTexture(wgpu_context->device, &(WGPUTextureDescriptor){
                                                               .usage = WGPUTextureUsage_RenderAttachment,
                                                               .dimension = WGPUTextureDimension_2D,
                                                               .size = {
                                                                      .width = (uint32_t) wgpu_context->width,
                                                                      .height = (uint32_t) wgpu_context->height,
                                                                      .depthOrArrayLayers = 1,
                                                               },
                                                               .format = wgpu_context->render_format,
                                                               .mipLevelCount = 1,
                                                               .sampleCount = (uint32_t)wgpu_context->desc.sample_count,
                                                             });
    assert(wgpu_context->msaa_tex);
    wgpu_context->msaa_view = wgpuTextureCreateView(wgpu_context->msaa_tex, 0);
    assert(wgpu_context->msaa_view);
  }
}

static void wgpu_swapchain_discard(wgpu_context_t* wgpu_context)
{
  if (wgpu_context->msaa_view) {
    wgpuTextureViewRelease(wgpu_context->msaa_view);
    wgpu_context->msaa_view = 0;
  }
  if (wgpu_context->msaa_tex) {
    wgpuTextureRelease(wgpu_context->msaa_tex);
    wgpu_context->msaa_tex = 0;
  }
  if (wgpu_context->depth_stencil_view) {
    wgpuTextureViewRelease(wgpu_context->depth_stencil_view);
    wgpu_context->depth_stencil_view = 0;
  }
  if (wgpu_context->depth_stencil_tex) {
    wgpuTextureRelease(wgpu_context->depth_stencil_tex);
    wgpu_context->depth_stencil_tex = 0;
  }
}

static void wgpu_swapchain_resized(wgpu_context_t* wgpu_context)
{
  if (wgpu_context->async_setup_done) {
    wgpu_swapchain_discard(wgpu_context);
    wgpu_swapchain_init(wgpu_context);
  }
}

// may return 0, in that case: skip this frame
static WGPUTextureView wgpu_swapchain_next(wgpu_context_t* wgpu_context)
{
  WGPUSurfaceTexture surface_texture = {0};
  wgpuSurfaceGetCurrentTexture(wgpu_context->surface, &surface_texture);
  switch (surface_texture.status) {
    case WGPUSurfaceGetCurrentTextureStatus_SuccessOptimal:
    case WGPUSurfaceGetCurrentTextureStatus_SuccessSuboptimal:
      // all ok
      break;
    case WGPUSurfaceGetCurrentTextureStatus_Timeout:
    case WGPUSurfaceGetCurrentTextureStatus_Outdated:
    case WGPUSurfaceGetCurrentTextureStatus_Lost:
      // skip this frame and reconfigure surface
      if (surface_texture.texture) {
        wgpuTextureRelease(surface_texture.texture);
      }
      wgpu_swapchain_discard(wgpu_context);
      wgpu_swapchain_init(wgpu_context);
      return 0;
    case WGPUSurfaceGetCurrentTextureStatus_Error:
    default:
      printf("wgpuSurfaceGetCurrentTexture() failed with: %#.8x\n",
             surface_texture.status);
      abort();
  }
  WGPUTextureView view = wgpuTextureCreateView(surface_texture.texture, 0);
  /* Released by the frame loop after present, so a capture can copy it. */
  wgpu_context->swapchain_tex = surface_texture.texture;
  return view;
}

/* -------------------------------------------------------------------------- *
 * Capture: copy the backbuffer to a PNG and exit. Pure WebGPU, so any
 * implementation captures the same way.
 * -------------------------------------------------------------------------- */

typedef struct {
  volatile int done;
  WGPUMapAsyncStatus status;
} wgpu_map_result_t;

static void wgpu_capture_map_cb(WGPUMapAsyncStatus status, WGPUStringView message,
                                void* userdata1, void* userdata2)
{
  (void)message;
  (void)userdata2;
  wgpu_map_result_t* result = (wgpu_map_result_t*)userdata1;
  result->status            = status;
  result->done              = 1;
}

static void wgpu_capture_and_exit(wgpu_context_t* ctx, const char* out_path)
{
  const uint32_t width    = (uint32_t)ctx->width;
  const uint32_t height   = (uint32_t)ctx->height;
  const uint32_t unpadded = width * 4u;
  const uint32_t padded   = (unpadded + 255u) & ~255u; /* 256-byte row align */
  const uint64_t size     = (uint64_t)padded * height;

  WGPUBuffer readback = wgpuDeviceCreateBuffer(
    ctx->device, &(WGPUBufferDescriptor){
                   .usage = WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead,
                   .size  = size});

  WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(ctx->device, NULL);
  WGPUTexelCopyTextureInfo src = {.texture  = ctx->swapchain_tex,
                                  .mipLevel = 0,
                                  .aspect   = WGPUTextureAspect_All};
  WGPUTexelCopyBufferInfo dst
    = {.buffer = readback,
       .layout = {.offset = 0, .bytesPerRow = padded, .rowsPerImage = height}};
  WGPUExtent3D extent = {.width = width, .height = height, .depthOrArrayLayers = 1};
  wgpuCommandEncoderCopyTextureToBuffer(encoder, &src, &dst, &extent);
  WGPUCommandBuffer cmd_buffer = wgpuCommandEncoderFinish(encoder, NULL);
  wgpuQueueSubmit(ctx->queue, 1, &cmd_buffer);
  wgpuCommandBufferRelease(cmd_buffer);
  wgpuCommandEncoderRelease(encoder);

  wgpu_map_result_t result = {0};
  wgpuBufferMapAsync(readback, WGPUMapMode_Read, 0, (size_t)size,
                     (WGPUBufferMapCallbackInfo){
                       .mode      = WGPUCallbackMode_AllowProcessEvents,
                       .callback  = wgpu_capture_map_cb,
                       .userdata1 = &result});
  for (int spin = 0; !result.done && spin < 100000; ++spin) {
    wgpuInstanceProcessEvents(ctx->instance);
  }

  int ok = 0;
  if (result.done && result.status == WGPUMapAsyncStatus_Success) {
    const unsigned char* mapped = (const unsigned char*)wgpuBufferGetConstMappedRange(
      readback, 0, (size_t)size);
    unsigned char* rgb = (unsigned char*)malloc((size_t)width * height * 3u);
    if (mapped && rgb) {
      const int bgra = (ctx->render_format == WGPUTextureFormat_BGRA8Unorm
                        || ctx->render_format == WGPUTextureFormat_BGRA8UnormSrgb);
      for (uint32_t y = 0; y < height; ++y) {
        const unsigned char* row = mapped + (size_t)y * padded;
        unsigned char* out       = rgb + (size_t)y * width * 3u;
        for (uint32_t x = 0; x < width; ++x) {
          const unsigned char* p = row + (size_t)x * 4u;
          out[x * 3u + 0]        = bgra ? p[2] : p[0];
          out[x * 3u + 1]        = p[1];
          out[x * 3u + 2]        = bgra ? p[0] : p[2];
        }
      }
      ok = stbi_write_png(out_path, (int)width, (int)height, 3, rgb,
                          (int)width * 3);
    }
    free(rgb);
    wgpuBufferUnmap(readback);
  }
  wgpuBufferRelease(readback);
  fprintf(stderr, "capture: %s %s (%ux%u)\n", ok ? "wrote" : "FAILED to write",
          out_path, width, height);
  fflush(stderr);
  exit(ok ? 0 : 2);
}

/* -------------------------------------------------------------------------- *
 * GLFW WebGPU Extension
 * Ref: https://github.com/eliemichel/glfw3webgpu/
 * -------------------------------------------------------------------------- */

#ifdef __EMSCRIPTEN__
#define GLFW_EXPOSE_NATIVE_EMSCRIPTEN
#ifndef GLFW_PLATFORM_EMSCRIPTEN // not defined in older versions of emscripten
#define GLFW_PLATFORM_EMSCRIPTEN 0
#endif
#else // __EMSCRIPTEN__
#ifdef _GLFW_X11
#define GLFW_EXPOSE_NATIVE_X11
#endif
#ifdef _GLFW_WAYLAND
#define GLFW_EXPOSE_NATIVE_WAYLAND
#endif
#ifdef _GLFW_COCOA
#define GLFW_EXPOSE_NATIVE_COCOA
#endif
#ifdef _GLFW_WIN32
#define GLFW_EXPOSE_NATIVE_WIN32
#endif
#endif // __EMSCRIPTEN__

#ifdef GLFW_EXPOSE_NATIVE_COCOA
#include <Foundation/Foundation.h>
#include <QuartzCore/CAMetalLayer.h>
#endif

#ifndef __EMSCRIPTEN__
#include <GLFW/glfw3native.h>
#endif

WGPUSurface glfw_create_surface_for_window(WGPUInstance instance,
                                           GLFWwindow* window)
{
#ifndef __EMSCRIPTEN__
  switch (glfwGetPlatform()) {
#else
  // glfwGetPlatform is not available in older versions of emscripten
  switch (GLFW_PLATFORM_EMSCRIPTEN) {
#endif

#ifdef GLFW_EXPOSE_NATIVE_X11
    case GLFW_PLATFORM_X11: {
      Display* x11_display = glfwGetX11Display();
      Window x11_window    = glfwGetX11Window(window);

      WGPUSurfaceSourceXlibWindow fromXlibWindow;
      fromXlibWindow.chain.sType = WGPUSType_SurfaceSourceXlibWindow;
      fromXlibWindow.chain.next  = NULL;
      fromXlibWindow.display     = x11_display;
      fromXlibWindow.window      = x11_window;

      WGPUSurfaceDescriptor surfaceDescriptor;
      surfaceDescriptor.nextInChain = &fromXlibWindow.chain;
      surfaceDescriptor.label       = (WGPUStringView){NULL, WGPU_STRLEN};

      return wgpuInstanceCreateSurface(instance, &surfaceDescriptor);
    }
#endif // GLFW_EXPOSE_NATIVE_X11

#ifdef GLFW_EXPOSE_NATIVE_WAYLAND
    case GLFW_PLATFORM_WAYLAND: {
      struct wl_display* wayland_display = glfwGetWaylandDisplay();
      struct wl_surface* wayland_surface = glfwGetWaylandWindow(window);

      WGPUSurfaceSourceWaylandSurface fromWaylandSurface;
      fromWaylandSurface.chain.sType = WGPUSType_SurfaceSourceWaylandSurface;
      fromWaylandSurface.chain.next  = NULL;
      fromWaylandSurface.display     = wayland_display;
      fromWaylandSurface.surface     = wayland_surface;

      WGPUSurfaceDescriptor surfaceDescriptor;
      surfaceDescriptor.nextInChain = &fromWaylandSurface.chain;
      surfaceDescriptor.label       = (WGPUStringView){NULL, WGPU_STRLEN};

      return wgpuInstanceCreateSurface(instance, &surfaceDescriptor);
    }
#endif // GLFW_EXPOSE_NATIVE_WAYLAND

#ifdef GLFW_EXPOSE_NATIVE_COCOA
    case GLFW_PLATFORM_COCOA: {
      id metal_layer      = [CAMetalLayer layer];
      NSWindow* ns_window = glfwGetCocoaWindow(window);
      [ns_window.contentView setWantsLayer:YES];
      [ns_window.contentView setLayer:metal_layer];

      WGPUSurfaceSourceMetalLayer fromMetalLayer;
      fromMetalLayer.chain.sType = WGPUSType_SurfaceSourceMetalLayer;
      fromMetalLayer.chain.next  = NULL;
      fromMetalLayer.layer       = metal_layer;

      WGPUSurfaceDescriptor surfaceDescriptor;
      surfaceDescriptor.nextInChain = &fromMetalLayer.chain;
      surfaceDescriptor.label       = (WGPUStringView){NULL, WGPU_STRLEN};

      return wgpuInstanceCreateSurface(instance, &surfaceDescriptor);
    }
#endif // GLFW_EXPOSE_NATIVE_COCOA

#ifdef GLFW_EXPOSE_NATIVE_WIN32
    case GLFW_PLATFORM_WIN32: {
      HWND hwnd           = glfwGetWin32Window(window);
      HINSTANCE hinstance = GetModuleHandle(NULL);

      WGPUSurfaceSourceWindowsHWND fromWindowsHWND;
      fromWindowsHWND.chain.sType = WGPUSType_SurfaceSourceWindowsHWND;
      fromWindowsHWND.chain.next  = NULL;
      fromWindowsHWND.hinstance   = hinstance;
      fromWindowsHWND.hwnd        = hwnd;

      WGPUSurfaceDescriptor surfaceDescriptor;
      surfaceDescriptor.nextInChain = &fromWindowsHWND.chain;
      surfaceDescriptor.label       = (WGPUStringView){NULL, WGPU_STRLEN};

      return wgpuInstanceCreateSurface(instance, &surfaceDescriptor);
    }
#endif // GLFW_EXPOSE_NATIVE_WIN32

#ifdef GLFW_EXPOSE_NATIVE_EMSCRIPTEN
    case GLFW_PLATFORM_EMSCRIPTEN: {
#ifdef WEBGPU_BACKEND_EMDAWNWEBGPU
      WGPUEmscriptenSurfaceSourceCanvasHTMLSelector fromCanvasHTMLSelector;
      fromCanvasHTMLSelector.chain.sType
        = WGPUSType_EmscriptenSurfaceSourceCanvasHTMLSelector;
      fromCanvasHTMLSelector.selector = (WGPUStringView){"canvas", WGPU_STRLEN};
#else
      WGPUSurfaceDescriptorFromCanvasHTMLSelector fromCanvasHTMLSelector;
      fromCanvasHTMLSelector.chain.sType
        = WGPUSType_SurfaceDescriptorFromCanvasHTMLSelector;
      fromCanvasHTMLSelector.selector = "canvas";
#endif
      fromCanvasHTMLSelector.chain.next = NULL;

      WGPUSurfaceDescriptor surfaceDescriptor;
      surfaceDescriptor.nextInChain = &fromCanvasHTMLSelector.chain;
#ifdef WEBGPU_BACKEND_EMDAWNWEBGPU
      surfaceDescriptor.label = (WGPUStringView){NULL, WGPU_STRLEN};
#else
      surfaceDescriptor.label = NULL;
#endif
      return wgpuInstanceCreateSurface(instance, &surfaceDescriptor);
    }
#endif // GLFW_EXPOSE_NATIVE_EMSCRIPTEN

    default:
      // Unsupported platform
      return NULL;
  }
}

#endif /* __WAJIC__ */

/* ========================================================================== *
 * Shared helpers (both platforms)
 * ========================================================================== */

/* -------------------------------------------------------------------------- *
 * WebGPU buffer helper functions
 * -------------------------------------------------------------------------- */

WGPUBuffer wgpu_create_buffer_from_data(wgpu_context_t* wgpu_context,
                                        const void* data, size_t size,
                                        WGPUBufferUsage usage)
{
  WGPUBufferDescriptor buffer_desc = {
    .usage = WGPUBufferUsage_CopyDst | usage,
    .size  = size,
  };
  WGPUBuffer buffer
    = wgpuDeviceCreateBuffer(wgpu_context->device, &buffer_desc);
  wgpuQueueWriteBuffer(wgpu_context->queue, buffer, 0, data, size);
  return buffer;
}

wgpu_buffer_t wgpu_create_buffer(struct wgpu_context_t* wgpu_context,
                                 const wgpu_buffer_desc_t* desc)
{
  /* Ensure that buffer size is a multiple of 4 */
  const uint32_t size = (desc->size + 3) & ~3;

  wgpu_buffer_t wgpu_buffer = {
    .usage = desc->usage,
    .size  = size,
    .count = desc->count,
  };

  WGPUBufferDescriptor buffer_desc = {
    .label            = STRVIEW(VALUE_OR(desc->label, "WebGPU buffer")),
    .usage            = desc->usage,
    .size             = size,
    .mappedAtCreation = desc->mapped_at_creation,
  };

  const uint32_t initial_size
    = (desc->initial.size == 0) ? desc->size : desc->initial.size;

  if (desc->initial.data && initial_size > 0 && initial_size <= desc->size) {
#ifdef __WAJIC__
    /* WAjic lacks wgpuBufferGetMappedRange — use QueueWriteBuffer instead */
    buffer_desc.usage |= WGPUBufferUsage_CopyDst;
    wgpu_buffer.buffer
      = wgpuDeviceCreateBuffer(wgpu_context->device, &buffer_desc);
    wgpuQueueWriteBuffer(wgpu_context->queue, wgpu_buffer.buffer, 0,
                         desc->initial.data, initial_size);
#else
    buffer_desc.mappedAtCreation = 1;
    WGPUBuffer buffer
      = wgpuDeviceCreateBuffer(wgpu_context->device, &buffer_desc);
    ASSERT(buffer != NULL);
    void* mapping = wgpuBufferGetMappedRange(buffer, 0, size);
    ASSERT(mapping != NULL);
    memcpy(mapping, desc->initial.data, initial_size);
    wgpuBufferUnmap(buffer);
    wgpu_buffer.buffer = buffer;
#endif
  }
  else {
    wgpu_buffer.buffer
      = wgpuDeviceCreateBuffer(wgpu_context->device, &buffer_desc);
    ASSERT(wgpu_buffer.buffer != NULL);
  }
  return wgpu_buffer;
}

void wgpu_destroy_buffer(wgpu_buffer_t* buffer)
{
  WGPU_RELEASE_RESOURCE(Buffer, buffer->buffer);
}

/* -------------------------------------------------------------------------- *
 * WebGPU texture helper functions
 * -------------------------------------------------------------------------- */

/* Forward declaration for mipmap_view_to_wgpu (defined in mipmap generator) */
static WGPUTextureViewDimension
mipmap_view_to_wgpu(wgpu_mipmap_view_dimension_t dim);

wgpu_texture_t wgpu_create_texture(struct wgpu_context_t* wgpu_context,
                                   const wgpu_texture_desc_t* desc)
{
  wgpu_texture_t texture = {0};
  if (desc) {
    memcpy(&texture.desc, desc, sizeof(wgpu_texture_desc_t));
  }

  const uint32_t width  = VALUE_OR_DEFAULT(desc, extent.width, 16);
  const uint32_t height = VALUE_OR_DEFAULT(desc, extent.height, 16);
  const uint32_t depth_or_array_layers
    = MAX(1, VALUE_OR_DEFAULT(desc, extent.depthOrArrayLayers, 1));
  const WGPUTextureFormat format
    = VALUE_OR_DEFAULT(desc, format, WGPUTextureFormat_RGBA8Unorm);
  const int8_t gen_mipmaps = desc ? desc->generate_mipmaps : 0;

  /* Calculate mip level count: auto-compute if generate_mipmaps is set and
   * mip_level_count is 0 or 1 */
  uint32_t mip_level_count;
  if (gen_mipmaps && (!desc || desc->mip_level_count <= 1)) {
    mip_level_count = wgpu_texture_mip_level_count(width, height);
  }
  else {
    mip_level_count = MAX(1, VALUE_OR_DEFAULT(desc, mip_level_count, 1));
  }

  /* Store computed mip level count back */
  texture.desc.mip_level_count = mip_level_count;

  /* Texture */
  {
    WGPUTextureUsage usage
      = (desc && desc->usage) ?
          desc->usage :
          WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst;

    /* Mipmap generation requires RenderAttachment usage for the destination
     * views and TextureBinding for the source views */
    if (gen_mipmaps && mip_level_count > 1) {
      usage
        |= WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_TextureBinding;
    }

    /* Determine texture dimension: 0 (default / zero-initialized) = 2D */
    WGPUTextureDimension tex_dim = WGPUTextureDimension_2D;
    if (desc && desc->dimension == WGPUTextureDimension_3D) {
      tex_dim = WGPUTextureDimension_3D;
    }
    else if (desc && desc->dimension == WGPUTextureDimension_1D) {
      tex_dim = WGPUTextureDimension_1D;
    }

    WGPUTextureDescriptor tdesc = {
      .usage         = usage,
      .dimension     = tex_dim,
      .size          = {width, height, depth_or_array_layers},
      .format        = format,
      .mipLevelCount = mip_level_count,
      .sampleCount   = 1,
    };
    texture.handle = wgpuDeviceCreateTexture(wgpu_context->device, &tdesc);
  }

  /* Texture data */
  if (desc && desc->pixels.ptr) {
    /* Calculate bytes per pixel based on format */
    uint32_t bytes_per_pixel;
    switch (format) {
      case WGPUTextureFormat_R8Unorm:
      case WGPUTextureFormat_R8Snorm:
      case WGPUTextureFormat_R8Uint:
      case WGPUTextureFormat_R8Sint:
        bytes_per_pixel = 1;
        break;
      case WGPUTextureFormat_RG8Unorm:
      case WGPUTextureFormat_RG8Snorm:
      case WGPUTextureFormat_RG8Uint:
      case WGPUTextureFormat_RG8Sint:
      case WGPUTextureFormat_R16Float:
      case WGPUTextureFormat_R16Uint:
      case WGPUTextureFormat_R16Sint:
        bytes_per_pixel = 2;
        break;
      case WGPUTextureFormat_RGBA16Float:
      case WGPUTextureFormat_RGBA16Uint:
      case WGPUTextureFormat_RGBA16Sint:
      case WGPUTextureFormat_RG32Float:
      case WGPUTextureFormat_RG32Uint:
      case WGPUTextureFormat_RG32Sint:
        bytes_per_pixel = 8;
        break;
      case WGPUTextureFormat_RGBA32Float:
      case WGPUTextureFormat_RGBA32Uint:
      case WGPUTextureFormat_RGBA32Sint:
        bytes_per_pixel = 16;
        break;
      default:
        bytes_per_pixel = 4; /* RGBA8, BGRA8, RGB10A2, R32Float, etc. */
        break;
    }

    wgpuQueueWriteTexture(
      wgpu_context->queue,
      &(WGPUTexelCopyTextureInfo){
        .texture = texture.handle,
        .aspect  = WGPUTextureAspect_All,
      },
      desc->pixels.ptr, desc->pixels.size,
      &(WGPUTexelCopyBufferLayout){
        .bytesPerRow  = width * bytes_per_pixel,
        .rowsPerImage = height,
      },
      &(WGPUExtent3D){width, height, depth_or_array_layers});
  }

  /* Generate mipmaps if requested */
  if (gen_mipmaps && mip_level_count > 1 && desc && desc->pixels.ptr) {
    wgpu_mipmap_view_dimension_t mip_view
      = desc ? desc->mipmap_view_dimension : WGPU_MIPMAP_VIEW_UNDEFINED;
    wgpu_generate_mipmaps(wgpu_context, texture.handle, mip_view);
  }

  /* Texture view */
  {
    WGPUTextureUsage usage
      = (desc && desc->usage) ?
          desc->usage :
          WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst;

    /* Determine the view dimension for the final texture view */
    WGPUTextureViewDimension view_dim = WGPUTextureViewDimension_2D;
    if (desc && desc->dimension == WGPUTextureDimension_3D) {
      view_dim = WGPUTextureViewDimension_3D;
    }
    else if (desc
             && desc->mipmap_view_dimension != WGPU_MIPMAP_VIEW_UNDEFINED) {
      view_dim = mipmap_view_to_wgpu(desc->mipmap_view_dimension);
    }
    else if (depth_or_array_layers == 6) {
      view_dim = WGPUTextureViewDimension_Cube;
    }
    else if (depth_or_array_layers > 1) {
      view_dim = WGPUTextureViewDimension_2DArray;
    }

    /* For 3D textures, arrayLayerCount must be 1 */
    uint32_t array_layer_count
      = (view_dim == WGPUTextureViewDimension_3D) ? 1 : depth_or_array_layers;

    WGPUTextureViewDescriptor view_desc = {
      .format          = format,
      .dimension       = view_dim,
      .baseMipLevel    = 0,
      .mipLevelCount   = mip_level_count,
      .baseArrayLayer  = 0,
      .arrayLayerCount = array_layer_count,
      .aspect          = WGPUTextureAspect_All,
#ifndef __WAJIC__
      .usage = usage,
#endif
    };
    texture.view = wgpuTextureCreateView(texture.handle, &view_desc);
  }

  /* Texture sampler */
  {
    /* Use specified address mode, default to Repeat (0 maps to Repeat) */
    WGPUAddressMode addr_mode = (desc && desc->address_mode) ?
                                  desc->address_mode :
                                  WGPUAddressMode_Repeat;

    WGPUSamplerDescriptor sampler_desc = {
      .addressModeU = addr_mode,
      .addressModeV = addr_mode,
      .addressModeW = addr_mode,
      .magFilter    = WGPUFilterMode_Linear,
      .minFilter
      = (mip_level_count > 1) ? WGPUFilterMode_Linear : WGPUFilterMode_Nearest,
      .mipmapFilter  = WGPUMipmapFilterMode_Linear,
      .lodMinClamp   = 0.0f,
      .lodMaxClamp   = (float)mip_level_count,
      .compare       = WGPUCompareFunction_Undefined,
      .maxAnisotropy = 1,
    };
    texture.sampler
      = wgpuDeviceCreateSampler(wgpu_context->device, &sampler_desc);
  }

  texture.initialized   = 1;
  texture.desc.is_dirty = 0;

  return texture;
}

/**
 * @brief Generates a texture containing the 100% EBU Color Bars (named after
 * the standards body, the European Broadcasting Union).
 *
 * The EBU Color Bars consist of 8 vertical bars of equal width. They are
 * defined in the same way for both SD and HD formats. In the RGB color space,
 * they alternate each of the red, green and blue channels at different rates
 * (much like counting in binary) from 0 to 100% intensity.
 *
 * The blue channel alternates every column, the red channel after two columns,
 * and the green after four columns. This arrangement has the useful property
 * that the luminance (Y in YCb'Cr' colour space) results in a downward stepping
 * plot.
 *
 * @ref https://en.wikipedia.org/wiki/Color_bars
 */
wgpu_texture_t
wgpu_create_color_bars_texture(struct wgpu_context_t* wgpu_context,
                               const wgpu_texture_desc_t* desc)
{
  typedef struct rgba_t {
    uint8_t r;
    uint8_t g;
    uint8_t b;
    uint8_t a;
  } rgba_t;

  static const rgba_t BAR_COLOUR[8] = {
    // clang-format off
    {255, 255, 255, 255}, /* 100% White */
    {255, 255,   0, 255}, /* Yellow     */
    {  0, 255, 255, 255}, /* Cyan       */
    {  0, 255,   0, 255}, /* Green      */
    {255,   0, 255, 255}, /* Magenta    */
    {255,   0,   0, 255}, /* Red        */
    {  0,   0, 255, 255}, /* Blue       */
    {  0,   0,   0, 255}, /* Black      */
    // clang-format on
  };

  /* Check with and height parameters */
  uint32_t width  = MAX(ARRAY_SIZE(BAR_COLOUR), desc ? desc->extent.width : 16);
  uint32_t height = MAX(1, desc ? desc->extent.height : 16);

  /* Allocate frame buffer */
  size_t frame_bytes    = width * height * sizeof(rgba_t);
  rgba_t* frame         = malloc(frame_bytes);
  uint32_t column_width = width / ARRAY_SIZE(BAR_COLOUR);

  /* Generate complete frame */
  for (uint32_t y = 0; y < height; y++) {
    for (uint32_t x = 0; x < width; x++) {
      uint32_t col_idx     = x / column_width;
      frame[y * width + x] = BAR_COLOUR[col_idx];
    }
  }

  /* Usage */
  WGPUTextureUsage usage
    = (desc && desc->usage) ?
        desc->usage :
        WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst;

  /* Texture */
  wgpu_texture_t texture = wgpu_create_texture(wgpu_context, &(wgpu_texture_desc_t){
                                                 .extent = (WGPUExtent3D) {
                                                   .width              = width,
                                                   .height             = height,
                                                   .depthOrArrayLayers = 1,
                                                 },
                                                 .format = WGPUTextureFormat_RGBA8Unorm,
                                                 .mip_level_count = 1,
                                                 .usage = usage,
                                                 .pixels = {
                                                   .ptr  = frame,
                                                   .size = frame_bytes,
                                                 },
                                               });
  if (texture.desc.pixels.ptr) {
    free((void*)texture.desc.pixels.ptr);
    texture.desc.pixels.ptr  = NULL;
    texture.desc.pixels.size = 0;
  }

  return texture;
}

void wgpu_recreate_texture(struct wgpu_context_t* wgpu_context,
                           wgpu_texture_t* texture)
{
  wgpu_destroy_texture(texture);
  *texture = wgpu_create_texture(wgpu_context, &texture->desc);
}

void wgpu_image_to_texure(wgpu_context_t* wgpu_context, WGPUTexture texture,
                          void* pixels, WGPUExtent3D size, uint32_t channels)
{
  const uint64_t data_size = size.width * size.height * size.depthOrArrayLayers
                             * channels * sizeof(uint8_t);
  wgpuQueueWriteTexture(wgpu_context->queue,
                        &(WGPUTexelCopyTextureInfo) {
                          .texture = texture,
                          .mipLevel = 0,
                          .origin = (WGPUOrigin3D) {
                              .x = 0,
                              .y = 0,
                              .z = 0,
                          },
                          .aspect = WGPUTextureAspect_All,
                        },
                        pixels, data_size,
                        &(WGPUTexelCopyBufferLayout){
                          .offset       = 0,
                          .bytesPerRow  = size.width * channels * sizeof(uint8_t),
                          .rowsPerImage = size.height,
                        },
                        &(WGPUExtent3D){
                          .width              = size.width,
                          .height             = size.height,
                          .depthOrArrayLayers = size.depthOrArrayLayers,
                        });
}

void wgpu_destroy_texture(wgpu_texture_t* texture)
{
  WGPU_RELEASE_RESOURCE(Sampler, texture->sampler);
  WGPU_RELEASE_RESOURCE(TextureView, texture->view);
  WGPU_RELEASE_RESOURCE(Texture, texture->handle);
}

/* -------------------------------------------------------------------------- *
 * WebGPU mipmap generator
 *
 * Generates mipmaps using render-based downsampling with a fullscreen triangle
 * and hardware bilinear filtering. Supports 2D, 2D-array, cube, and cube-array
 * textures. Pipelines are cached per format+view dimension combination.
 *
 * Based on:
 * - webgpu-samples generateMipmap (render approach with textureSample)
 * - webgpu-gltf-viewer mipmap_generator (compute approach, used for reference)
 * -------------------------------------------------------------------------- */

/* -- Mipmap generation WGSL shader code ----------------------------------- */

// clang-format off

/**
 * Fullscreen triangle vertex shader + fragment shaders for 2D, 2D-array,
 * cube, and cube-array textures.
 *
 * The vertex shader generates a fullscreen triangle using vertex_index.
 * The fragment shaders sample from the previous mip level using bilinear
 * filtering. For cube textures, UV coordinates are converted to 3D cube
 * directions using face matrices.
 */
static const char* mipmap_generator_shader_wgsl_part1 = CODE(
  const faceMat = array(
    mat3x3f( 0,  0, -2,  0, -2,  0,  1,  1,  1),
    mat3x3f( 0,  0,  2,  0, -2,  0, -1,  1, -1),
    mat3x3f( 2,  0,  0,  0,  0,  2, -1,  1, -1),
    mat3x3f( 2,  0,  0,  0,  0, -2, -1, -1,  1),
    mat3x3f( 2,  0,  0,  0, -2,  0, -1,  1,  1),
    mat3x3f(-2,  0,  0,  0, -2,  0,  1,  1, -1)
  );

  struct VSOutput {
    @builtin(position) position: vec4f,
    @location(0) texcoord: vec2f,
    @location(1) @interpolate(flat, either) baseArrayLayer: u32,
  };

  @vertex fn vs(
    @builtin(vertex_index) vertexIndex : u32,
    @builtin(instance_index) baseArrayLayer: u32,
  ) -> VSOutput {
    var pos = array<vec2f, 3>(
      vec2f(-1.0, -1.0),
      vec2f(-1.0,  3.0),
      vec2f( 3.0, -1.0),
    );
    var vsOutput: VSOutput;
    let xy = pos[vertexIndex];
    vsOutput.position = vec4f(xy, 0.0, 1.0);
    vsOutput.texcoord = xy * vec2f(0.5, -0.5) + vec2f(0.5);
    vsOutput.baseArrayLayer = baseArrayLayer;
    return vsOutput;
  }

  @group(0) @binding(0) var ourSampler: sampler;

  @group(0) @binding(1) var ourTexture2d: texture_2d<f32>;
  @fragment fn fs2d(fsInput: VSOutput) -> @location(0) vec4f {
    return textureSample(ourTexture2d, ourSampler, fsInput.texcoord);
  }
);

static const char* mipmap_generator_shader_wgsl_part2 = CODE(
  const faceMat = array(
    mat3x3f( 0,  0, -2,  0, -2,  0,  1,  1,  1),
    mat3x3f( 0,  0,  2,  0, -2,  0, -1,  1, -1),
    mat3x3f( 2,  0,  0,  0,  0,  2, -1,  1, -1),
    mat3x3f( 2,  0,  0,  0,  0, -2, -1, -1,  1),
    mat3x3f( 2,  0,  0,  0, -2,  0, -1,  1,  1),
    mat3x3f(-2,  0,  0,  0, -2,  0,  1,  1, -1)
  );

  struct VSOutput {
    @builtin(position) position: vec4f,
    @location(0) texcoord: vec2f,
    @location(1) @interpolate(flat, either) baseArrayLayer: u32,
  };

  @vertex fn vs(
    @builtin(vertex_index) vertexIndex : u32,
    @builtin(instance_index) baseArrayLayer: u32,
  ) -> VSOutput {
    var pos = array<vec2f, 3>(
      vec2f(-1.0, -1.0),
      vec2f(-1.0,  3.0),
      vec2f( 3.0, -1.0),
    );
    var vsOutput: VSOutput;
    let xy = pos[vertexIndex];
    vsOutput.position = vec4f(xy, 0.0, 1.0);
    vsOutput.texcoord = xy * vec2f(0.5, -0.5) + vec2f(0.5);
    vsOutput.baseArrayLayer = baseArrayLayer;
    return vsOutput;
  }

  @group(0) @binding(0) var ourSampler: sampler;

  @group(0) @binding(1) var ourTexture2dArray: texture_2d_array<f32>;
  @fragment fn fs2darray(fsInput: VSOutput) -> @location(0) vec4f {
    return textureSample(
      ourTexture2dArray,
      ourSampler,
      fsInput.texcoord,
      fsInput.baseArrayLayer);
  }
);

static const char* mipmap_generator_shader_wgsl_part3 = CODE(
  const faceMat = array(
    mat3x3f( 0,  0, -2,  0, -2,  0,  1,  1,  1),
    mat3x3f( 0,  0,  2,  0, -2,  0, -1,  1, -1),
    mat3x3f( 2,  0,  0,  0,  0,  2, -1,  1, -1),
    mat3x3f( 2,  0,  0,  0,  0, -2, -1, -1,  1),
    mat3x3f( 2,  0,  0,  0, -2,  0, -1,  1,  1),
    mat3x3f(-2,  0,  0,  0, -2,  0,  1,  1, -1)
  );

  struct VSOutput {
    @builtin(position) position: vec4f,
    @location(0) texcoord: vec2f,
    @location(1) @interpolate(flat, either) baseArrayLayer: u32,
  };

  @vertex fn vs(
    @builtin(vertex_index) vertexIndex : u32,
    @builtin(instance_index) baseArrayLayer: u32,
  ) -> VSOutput {
    var pos = array<vec2f, 3>(
      vec2f(-1.0, -1.0),
      vec2f(-1.0,  3.0),
      vec2f( 3.0, -1.0),
    );
    var vsOutput: VSOutput;
    let xy = pos[vertexIndex];
    vsOutput.position = vec4f(xy, 0.0, 1.0);
    vsOutput.texcoord = xy * vec2f(0.5, -0.5) + vec2f(0.5);
    vsOutput.baseArrayLayer = baseArrayLayer;
    return vsOutput;
  }

  @group(0) @binding(0) var ourSampler: sampler;

  @group(0) @binding(1) var ourTextureCube: texture_cube<f32>;
  @fragment fn fscube(fsInput: VSOutput) -> @location(0) vec4f {
    return textureSample(
      ourTextureCube,
      ourSampler,
      faceMat[fsInput.baseArrayLayer] * vec3f(fract(fsInput.texcoord), 1));
  }
);

static const char* mipmap_generator_shader_wgsl_part4 = CODE(
  const faceMat = array(
    mat3x3f( 0,  0, -2,  0, -2,  0,  1,  1,  1),
    mat3x3f( 0,  0,  2,  0, -2,  0, -1,  1, -1),
    mat3x3f( 2,  0,  0,  0,  0,  2, -1,  1, -1),
    mat3x3f( 2,  0,  0,  0,  0, -2, -1, -1,  1),
    mat3x3f( 2,  0,  0,  0, -2,  0, -1,  1,  1),
    mat3x3f(-2,  0,  0,  0, -2,  0,  1,  1, -1)
  );

  struct VSOutput {
    @builtin(position) position: vec4f,
    @location(0) texcoord: vec2f,
    @location(1) @interpolate(flat, either) baseArrayLayer: u32,
  };

  @vertex fn vs(
    @builtin(vertex_index) vertexIndex : u32,
    @builtin(instance_index) baseArrayLayer: u32,
  ) -> VSOutput {
    var pos = array<vec2f, 3>(
      vec2f(-1.0, -1.0),
      vec2f(-1.0,  3.0),
      vec2f( 3.0, -1.0),
    );
    var vsOutput: VSOutput;
    let xy = pos[vertexIndex];
    vsOutput.position = vec4f(xy, 0.0, 1.0);
    vsOutput.texcoord = xy * vec2f(0.5, -0.5) + vec2f(0.5);
    vsOutput.baseArrayLayer = baseArrayLayer;
    return vsOutput;
  }

  @group(0) @binding(0) var ourSampler: sampler;

  @group(0) @binding(1) var ourTextureCubeArray: texture_cube_array<f32>;
  @fragment fn fscubearray(fsInput: VSOutput) -> @location(0) vec4f {
    // baseArrayLayer is the flat array layer (0..N*6-1).
    // faceMat expects a face index 0..5; the cube array index is layer/6.
    let face = fsInput.baseArrayLayer % 6u;
    let cube = fsInput.baseArrayLayer / 6u;
    return textureSample(
      ourTextureCubeArray,
      ourSampler,
      faceMat[face] * vec3f(fract(fsInput.texcoord), 1),
      cube);
  }
);

// clang-format on

/* -- Mipmap generator pipeline cache -------------------------------------- */

/**
 * Maximum number of cached pipelines per generator.
 * Each unique (format, view_dimension) pair requires a separate pipeline.
 */
#define MIPMAP_MAX_CACHED_PIPELINES 16

typedef struct mipmap_pipeline_cache_entry_t {
  WGPUTextureFormat format;
  WGPUTextureViewDimension view_dimension;
  WGPURenderPipeline pipeline;
} mipmap_pipeline_cache_entry_t;

struct wgpu_mipmap_generator_t {
  WGPUDevice device;
  WGPUSampler sampler;
  WGPUShaderModule module_2d;
  WGPUShaderModule module_2d_array;
  WGPUShaderModule module_cube;
  WGPUShaderModule module_cube_array;
  mipmap_pipeline_cache_entry_t cache[MIPMAP_MAX_CACHED_PIPELINES];
  uint32_t cache_count;
};

/* -- Internal helpers ----------------------------------------------------- */

uint32_t wgpu_texture_mip_level_count(uint32_t width, uint32_t height)
{
  const uint32_t max_dim = (width > height) ? width : height;
  if (max_dim == 0) {
    return 1;
  }
  uint32_t levels = 1;
  uint32_t dim    = max_dim;
  while (dim > 1) {
    dim >>= 1;
    levels++;
  }
  return levels;
}

/**
 * @brief Map mipmap_view_dimension enum to WGPUTextureViewDimension.
 */
static WGPUTextureViewDimension
mipmap_view_to_wgpu(wgpu_mipmap_view_dimension_t dim)
{
  switch (dim) {
    case WGPU_MIPMAP_VIEW_2D:
      return WGPUTextureViewDimension_2D;
    case WGPU_MIPMAP_VIEW_2D_ARRAY:
      return WGPUTextureViewDimension_2DArray;
    case WGPU_MIPMAP_VIEW_3D:
      return WGPUTextureViewDimension_3D;
    case WGPU_MIPMAP_VIEW_CUBE:
      return WGPUTextureViewDimension_Cube;
    case WGPU_MIPMAP_VIEW_CUBE_ARRAY:
      return WGPUTextureViewDimension_CubeArray;
    default:
      return WGPUTextureViewDimension_2D;
  }
}

/**
 * @brief Auto-detect the default view dimension from texture properties.
 */
static WGPUTextureViewDimension
mipmap_detect_view_dimension(uint32_t depth_or_array_layers)
{
  if (depth_or_array_layers == 6) {
    return WGPUTextureViewDimension_Cube;
  }
  else if (depth_or_array_layers > 1) {
    return WGPUTextureViewDimension_2DArray;
  }
  return WGPUTextureViewDimension_2D;
}

/**
 * @brief Get the shader module for the given view dimension.
 */
static WGPUShaderModule
mipmap_get_shader_module(wgpu_mipmap_generator_t* gen,
                         WGPUTextureViewDimension view_dim)
{
  switch (view_dim) {
    case WGPUTextureViewDimension_2D:
      return gen->module_2d;
    case WGPUTextureViewDimension_2DArray:
      return gen->module_2d_array;
    case WGPUTextureViewDimension_Cube:
      return gen->module_cube;
    case WGPUTextureViewDimension_CubeArray:
      return gen->module_cube_array;
    default:
      return gen->module_2d;
  }
}

/**
 * @brief Get the fragment shader entry point for the given view dimension.
 */
static const char* mipmap_get_fragment_entry(WGPUTextureViewDimension view_dim)
{
  switch (view_dim) {
    case WGPUTextureViewDimension_2D:
      return "fs2d";
    case WGPUTextureViewDimension_2DArray:
      return "fs2darray";
    case WGPUTextureViewDimension_Cube:
      return "fscube";
    case WGPUTextureViewDimension_CubeArray:
      return "fscubearray";
    default:
      return "fs2d";
  }
}

/**
 * @brief Create the mipmap generator, allocating shader modules and sampler.
 */
static wgpu_mipmap_generator_t* mipmap_generator_create(WGPUDevice device)
{
  wgpu_mipmap_generator_t* gen = calloc(1, sizeof(wgpu_mipmap_generator_t));
  if (!gen) {
    return NULL;
  }

  gen->device = device;

  /* Create shader modules for each view dimension */
  gen->module_2d
    = wgpu_create_shader_module(device, mipmap_generator_shader_wgsl_part1);
  gen->module_2d_array
    = wgpu_create_shader_module(device, mipmap_generator_shader_wgsl_part2);
  gen->module_cube
    = wgpu_create_shader_module(device, mipmap_generator_shader_wgsl_part3);
  gen->module_cube_array
    = wgpu_create_shader_module(device, mipmap_generator_shader_wgsl_part4);

  /* Create linear sampler for bilinear downsampling */
  WGPUSamplerDescriptor sampler_desc = {
    .label         = STRVIEW("Mipmap generator - Sampler"),
    .minFilter     = WGPUFilterMode_Linear,
    .magFilter     = WGPUFilterMode_Linear,
    .maxAnisotropy = 1,
  };
  gen->sampler = wgpuDeviceCreateSampler(device, &sampler_desc);

  gen->cache_count = 0;

  return gen;
}

/**
 * @brief Find or create a render pipeline for the given format + view dim.
 */
static WGPURenderPipeline mipmap_get_pipeline(wgpu_mipmap_generator_t* gen,
                                              WGPUTextureFormat format,
                                              WGPUTextureViewDimension view_dim)
{
  /* Search cache */
  for (uint32_t i = 0; i < gen->cache_count; i++) {
    if (gen->cache[i].format == format
        && gen->cache[i].view_dimension == view_dim) {
      return gen->cache[i].pipeline;
    }
  }

  /* Cache miss - create new pipeline */
  ASSERT(gen->cache_count < MIPMAP_MAX_CACHED_PIPELINES);
  if (gen->cache_count >= MIPMAP_MAX_CACHED_PIPELINES) {
    fprintf(stderr, "wgpu_mipmap: pipeline cache full (max %d)\n",
            MIPMAP_MAX_CACHED_PIPELINES);
    return 0;
  }

  WGPUShaderModule module    = mipmap_get_shader_module(gen, view_dim);
  const char* fragment_entry = mipmap_get_fragment_entry(view_dim);

  WGPUColorTargetState color_target = {
    .format    = format,
    .writeMask = WGPUColorWriteMask_All,
  };

  WGPUFragmentState fragment_state = {
    .module      = module,
    .entryPoint  = {.data = fragment_entry, .length = WGPU_STRLEN},
    .targetCount = 1,
    .targets     = &color_target,
  };

  WGPURenderPipelineDescriptor pipeline_desc = {
    .label = STRVIEW("mipmap generator pipeline"),
    .layout = 0, /* auto layout */
    .vertex = {
      .module     = module,
      .entryPoint = STRVIEW("vs"),
    },
    .fragment   = &fragment_state,
    .primitive  = {
      .topology = WGPUPrimitiveTopology_TriangleList,
    },
    .multisample = {
      .count = 1,
      .mask  = 0xFFFFFFFF,
    },
  };

  WGPURenderPipeline pipeline
    = wgpuDeviceCreateRenderPipeline(gen->device, &pipeline_desc);
  ASSERT(pipeline != NULL);

  /* Store in cache */
  gen->cache[gen->cache_count] = (mipmap_pipeline_cache_entry_t){
    .format         = format,
    .view_dimension = view_dim,
    .pipeline       = pipeline,
  };
  gen->cache_count++;

  return pipeline;
}

/* -- Public API ----------------------------------------------------------- */

void wgpu_generate_mipmaps(wgpu_context_t* wgpu_context, WGPUTexture texture,
                           wgpu_mipmap_view_dimension_t view_dim)
{
  if (!texture) {
    return;
  }

  const uint32_t mip_count = wgpuTextureGetMipLevelCount(texture);
  if (mip_count <= 1) {
    return; /* Nothing to generate */
  }

  const uint32_t depth_or_array_layers
    = wgpuTextureGetDepthOrArrayLayers(texture);
  const WGPUTextureFormat format = wgpuTextureGetFormat(texture);

  /* Determine view dimension */
  WGPUTextureViewDimension wgpu_view_dim;
  if (view_dim != WGPU_MIPMAP_VIEW_UNDEFINED) {
    wgpu_view_dim = mipmap_view_to_wgpu(view_dim);
  }
  else {
    wgpu_view_dim = mipmap_detect_view_dimension(depth_or_array_layers);
  }

  /* Lazily create mipmap generator */
  if (!wgpu_context->mipmap_generator) {
    wgpu_context->mipmap_generator
      = mipmap_generator_create(wgpu_context->device);
    if (!wgpu_context->mipmap_generator) {
      fprintf(stderr, "wgpu_mipmap: failed to create generator\n");
      return;
    }
  }

  wgpu_mipmap_generator_t* gen = wgpu_context->mipmap_generator;

  /* Get or create cached pipeline */
  WGPURenderPipeline pipeline = mipmap_get_pipeline(gen, format, wgpu_view_dim);
  if (!pipeline) {
    return;
  }

  /* Create command encoder */
  WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(
    wgpu_context->device, &(WGPUCommandEncoderDescriptor){
                            .label = STRVIEW("mipmap generation encoder"),
                          });

  /* For each mip level > 0, sample from previous level */
  for (uint32_t mip = 1; mip < mip_count; ++mip) {
    for (uint32_t layer = 0; layer < depth_or_array_layers; ++layer) {
      /* Source: previous mip level, all layers visible via view_dim */
      WGPUTextureView src_view = wgpuTextureCreateView(
        texture, &(WGPUTextureViewDescriptor){
                   .label           = STRVIEW("mipmap src view"),
                   .format          = format,
                   .dimension       = wgpu_view_dim,
                   .baseMipLevel    = mip - 1,
                   .mipLevelCount   = 1,
                   .baseArrayLayer  = 0,
                   .arrayLayerCount = depth_or_array_layers,
                   .aspect          = WGPUTextureAspect_All,
                 });

      /* Create bind group for this mip level */
      WGPUBindGroupLayout bgl
        = wgpuRenderPipelineGetBindGroupLayout(pipeline, 0);

      WGPUBindGroupEntry entries[2] = {
        {
          .binding = 0,
          .sampler = gen->sampler,
        },
        {
          .binding     = 1,
          .textureView = src_view,
        },
      };

      WGPUBindGroup bind_group = wgpuDeviceCreateBindGroup(
        wgpu_context->device, &(WGPUBindGroupDescriptor){
                                .label      = STRVIEW("mipmap bind group"),
                                .layout     = bgl,
                                .entryCount = 2,
                                .entries    = entries,
                              });

      /* Destination: this mip level, single layer */
      WGPUTextureView dst_view = wgpuTextureCreateView(
        texture, &(WGPUTextureViewDescriptor){
                   .label           = STRVIEW("mipmap dst view"),
                   .format          = format,
                   .dimension       = WGPUTextureViewDimension_2D,
                   .baseMipLevel    = mip,
                   .mipLevelCount   = 1,
                   .baseArrayLayer  = layer,
                   .arrayLayerCount = 1,
                   .aspect          = WGPUTextureAspect_All,
                 });

      WGPURenderPassColorAttachment color_attachment = {
        .view       = dst_view,
        .loadOp     = WGPULoadOp_Clear,
        .storeOp    = WGPUStoreOp_Store,
        .clearValue = {0},
        .depthSlice = WGPU_DEPTH_SLICE_UNDEFINED,
      };

      WGPURenderPassDescriptor rp_desc = {
        .label                = STRVIEW("mipmap render pass"),
        .colorAttachmentCount = 1,
        .colorAttachments     = &color_attachment,
      };

      WGPURenderPassEncoder pass
        = wgpuCommandEncoderBeginRenderPass(encoder, &rp_desc);
      wgpuRenderPassEncoderSetPipeline(pass, pipeline);
      wgpuRenderPassEncoderSetBindGroup(pass, 0, bind_group, 0, NULL);
      /* Draw 3 vertices, 1 instance; first instance = layer index */
      wgpuRenderPassEncoderDraw(pass, 3, 1, 0, layer);
      wgpuRenderPassEncoderEnd(pass);

      /* Release per-iteration resources */
      WGPU_RELEASE_RESOURCE(RenderPassEncoder, pass);
      WGPU_RELEASE_RESOURCE(BindGroup, bind_group);
      WGPU_RELEASE_RESOURCE(BindGroupLayout, bgl);
      WGPU_RELEASE_RESOURCE(TextureView, src_view);
      WGPU_RELEASE_RESOURCE(TextureView, dst_view);
    }
  }

  /* Submit command buffer */
  WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(
    encoder, &(WGPUCommandBufferDescriptor){
               .label = STRVIEW("mipmap generation commands"),
             });
  wgpuQueueSubmit(wgpu_context->queue, 1, &cmd);

  WGPU_RELEASE_RESOURCE(CommandBuffer, cmd);
  WGPU_RELEASE_RESOURCE(CommandEncoder, encoder);
}

void wgpu_mipmap_generator_destroy(wgpu_mipmap_generator_t* generator)
{
  if (!generator) {
    return;
  }

  /* Release cached pipelines */
  for (uint32_t i = 0; i < generator->cache_count; i++) {
    WGPU_RELEASE_RESOURCE(RenderPipeline, generator->cache[i].pipeline);
  }
  generator->cache_count = 0;

  /* Release shader modules */
  WGPU_RELEASE_RESOURCE(ShaderModule, generator->module_2d);
  WGPU_RELEASE_RESOURCE(ShaderModule, generator->module_2d_array);
  WGPU_RELEASE_RESOURCE(ShaderModule, generator->module_cube);
  WGPU_RELEASE_RESOURCE(ShaderModule, generator->module_cube_array);

  /* Release sampler */
  WGPU_RELEASE_RESOURCE(Sampler, generator->sampler);

  free(generator);
}

/* -------------------------------------------------------------------------- *
 * WebGPU environment map (IBL) helper functions
 *
 * Complete Image-Based Lighting pipeline:
 *   HDR panorama (.hdr) → equirectangular cubemap → mipmapped cubemap
 *   → irradiance cubemap + prefiltered specular cubemap + BRDF LUT
 * -------------------------------------------------------------------------- */

/* -- Panorama to cubemap WGSL shader -------------------------------------- */

// clang-format off

static const char* panorama_to_cubemap_shader_wgsl = CODE(
  const PI: f32 = 3.14159265359;

  @group(0) @binding(0) var inputSampler: sampler;
  @group(0) @binding(1) var inputTexture: texture_2d<f32>;
  @group(0) @binding(2) var outputTexture: texture_storage_2d_array<rgba16float, write>;

  @group(1) @binding(0) var<uniform> faceIndex: u32;

  fn dirToUV(dir: vec3<f32>) -> vec2<f32> {
    return vec2<f32>(
      0.5 + 0.5 * atan2(dir.z, dir.x) / PI,
      acos(clamp(dir.y, -1.0, 1.0)) / PI
    );
  }

  fn uvToDirection(uv: vec2<f32>, face: u32) -> vec3<f32> {
    const faceDirs = array<vec3<f32>, 6>(
      vec3<f32>( 1.0,  0.0,  0.0),
      vec3<f32>(-1.0,  0.0,  0.0),
      vec3<f32>( 0.0,  1.0,  0.0),
      vec3<f32>( 0.0, -1.0,  0.0),
      vec3<f32>( 0.0,  0.0,  1.0),
      vec3<f32>( 0.0,  0.0, -1.0)
    );
    const upVectors = array<vec3<f32>, 6>(
      vec3<f32>( 0.0, -1.0,  0.0),
      vec3<f32>( 0.0, -1.0,  0.0),
      vec3<f32>( 0.0,  0.0,  1.0),
      vec3<f32>( 0.0,  0.0, -1.0),
      vec3<f32>( 0.0, -1.0,  0.0),
      vec3<f32>( 0.0, -1.0,  0.0)
    );
    const rightVectors = array<vec3<f32>, 6>(
      vec3<f32>( 0.0,  0.0, -1.0),
      vec3<f32>( 0.0,  0.0,  1.0),
      vec3<f32>( 1.0,  0.0,  0.0),
      vec3<f32>( 1.0,  0.0,  0.0),
      vec3<f32>( 1.0,  0.0,  0.0),
      vec3<f32>(-1.0,  0.0,  0.0)
    );
    let u = (uv.x * 2.0) - 1.0;
    let v = (uv.y * 2.0) - 1.0;
    return normalize(faceDirs[face] + (u * rightVectors[face]) + (v * upVectors[face]));
  }

  @compute @workgroup_size(8, 8)
  fn panoramaToCubemap(@builtin(global_invocation_id) id: vec3<u32>) {
    let outputSize = textureDimensions(outputTexture).xy;
    if (id.x >= outputSize.x || id.y >= outputSize.y) { return; }

    let uvDst = vec2<f32>(f32(id.x) / f32(outputSize.x), f32(id.y) / f32(outputSize.y));
    let dir = uvToDirection(uvDst, faceIndex);
    let uvSrc = clamp(dirToUV(dir), vec2<f32>(0.0), vec2<f32>(1.0));

    let dims = vec2<i32>(textureDimensions(inputTexture));
    let width = f32(dims.x);
    let height = f32(dims.y);

    let srcXF = uvSrc.x * (width - 1.0);
    let srcYF = uvSrc.y * (height - 1.0);
    let x0 = i32(floor(srcXF));
    let y0 = i32(floor(srcYF));
    let x1 = (x0 + 1) % dims.x;
    let y1 = min(y0 + 1, dims.y - 1);
    let fx = srcXF - floor(srcXF);
    let fy = srcYF - floor(srcYF);

    let c00 = textureLoad(inputTexture, vec2<i32>(x0, y0), 0);
    let c10 = textureLoad(inputTexture, vec2<i32>(x1, y0), 0);
    let c01 = textureLoad(inputTexture, vec2<i32>(x0, y1), 0);
    let c11 = textureLoad(inputTexture, vec2<i32>(x1, y1), 0);

    let top = mix(c00, c10, fx);
    let bottom = mix(c01, c11, fx);
    let color = mix(top, bottom, fy);

    textureStore(outputTexture, id.xy, faceIndex, color);
  }
);

// clang-format on

/* -------------------------------------------------------------------------- *
 * WebGPU panorama-to-cubemap converter
 * -------------------------------------------------------------------------- */

struct wgpu_panorama_to_cubemap_converter_t {
  WGPUDevice device;
  WGPUSampler sampler;
  WGPUBindGroupLayout bind_group_layouts[2]; /* 0: common, 1: per-face */
  WGPUComputePipeline pipeline;
  WGPUBuffer per_face_uniform_buffers[6];
  WGPUBindGroup per_face_bind_groups[6];
};

wgpu_panorama_to_cubemap_converter_t*
wgpu_panorama_to_cubemap_converter_create(WGPUDevice device)
{
  if (!device) {
    return NULL;
  }

  wgpu_panorama_to_cubemap_converter_t* c
    = (wgpu_panorama_to_cubemap_converter_t*)calloc(
      1, sizeof(wgpu_panorama_to_cubemap_converter_t));
  if (!c) {
    return NULL;
  }
  c->device = device;

  /* Sampler (nearest, repeat-U, clamp-V — matches C++ original) */
  c->sampler = wgpuDeviceCreateSampler(
    device, &(WGPUSamplerDescriptor){
              .addressModeU  = WGPUAddressMode_Repeat,
              .addressModeV  = WGPUAddressMode_ClampToEdge,
              .addressModeW  = WGPUAddressMode_Repeat,
              .minFilter     = WGPUFilterMode_Nearest,
              .magFilter     = WGPUFilterMode_Nearest,
              .mipmapFilter  = WGPUMipmapFilterMode_Nearest,
              .maxAnisotropy = 1,
            });

  /* Bind group layout 0: sampler + input 2D + output 2D-array */
  WGPUBindGroupLayoutEntry bg0_entries[3] = {
    {
      .binding    = 0,
      .visibility = WGPUShaderStage_Compute,
      .sampler    = {.type = WGPUSamplerBindingType_NonFiltering},
    },
    {
      .binding    = 1,
      .visibility = WGPUShaderStage_Compute,
      .texture    = {
        .sampleType    = WGPUTextureSampleType_UnfilterableFloat,
        .viewDimension = WGPUTextureViewDimension_2D,
      },
    },
    {
      .binding        = 2,
      .visibility     = WGPUShaderStage_Compute,
      .storageTexture = {
        .access        = WGPUStorageTextureAccess_WriteOnly,
        .format        = WGPUTextureFormat_RGBA16Float,
        .viewDimension = WGPUTextureViewDimension_2DArray,
      },
    },
  };
  c->bind_group_layouts[0]
    = wgpuDeviceCreateBindGroupLayout(device, &(WGPUBindGroupLayoutDescriptor){
                                                .entryCount = 3,
                                                .entries    = bg0_entries,
                                              });

  /* Bind group layout 1: face index uniform */
  WGPUBindGroupLayoutEntry bg1_entries[1] = {
    {
      .binding    = 0,
      .visibility = WGPUShaderStage_Compute,
      .buffer     = {
        .type           = WGPUBufferBindingType_Uniform,
        .minBindingSize = sizeof(uint32_t),
      },
    },
  };
  c->bind_group_layouts[1]
    = wgpuDeviceCreateBindGroupLayout(device, &(WGPUBindGroupLayoutDescriptor){
                                                .entryCount = 1,
                                                .entries    = bg1_entries,
                                              });

  /* Per-face uniform buffers + bind groups */
  WGPUQueue queue = wgpuDeviceGetQueue(device);
  for (uint32_t face = 0; face < 6; ++face) {
    c->per_face_uniform_buffers[face] = wgpuDeviceCreateBuffer(
      device, &(WGPUBufferDescriptor){
                .usage = WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst,
                .size  = sizeof(uint32_t),
              });
    uint32_t face_val = face;
    wgpuQueueWriteBuffer(queue, c->per_face_uniform_buffers[face], 0, &face_val,
                         sizeof(uint32_t));

    WGPUBindGroupEntry bg1_e[1] = {
      {.binding = 0,
       .buffer  = c->per_face_uniform_buffers[face],
       .size    = sizeof(uint32_t)},
    };
    c->per_face_bind_groups[face]
      = wgpuDeviceCreateBindGroup(device, &(WGPUBindGroupDescriptor){
                                            .layout = c->bind_group_layouts[1],
                                            .entryCount = 1,
                                            .entries    = bg1_e,
                                          });
  }
  WGPU_RELEASE_RESOURCE(Queue, queue);

  /* Compute pipeline */
  WGPUShaderModule shader
    = wgpu_create_shader_module(device, panorama_to_cubemap_shader_wgsl);

  WGPUBindGroupLayout bgls[]
    = {c->bind_group_layouts[0], c->bind_group_layouts[1]};
  WGPUPipelineLayout pipe_layout
    = wgpuDeviceCreatePipelineLayout(device, &(WGPUPipelineLayoutDescriptor){
                                               .bindGroupLayoutCount = 2,
                                               .bindGroupLayouts     = bgls,
                                             });

  c->pipeline = wgpuDeviceCreateComputePipeline(
    device, &(WGPUComputePipelineDescriptor){
              .layout  = pipe_layout,
              .compute = {
                .module     = shader,
                .entryPoint = STRVIEW("panoramaToCubemap"),
              },
            });

  WGPU_RELEASE_RESOURCE(PipelineLayout, pipe_layout);
  WGPU_RELEASE_RESOURCE(ShaderModule, shader);

  return c;
}

bool wgpu_panorama_to_cubemap_converter_convert(
  wgpu_panorama_to_cubemap_converter_t* converter, const float* panorama_data,
  uint32_t panorama_width, uint32_t panorama_height,
  WGPUTexture environment_cubemap)
{
  if (!converter || !panorama_data || !environment_cubemap) {
    return false;
  }
  if (panorama_width == 0 || panorama_height == 0) {
    return false;
  }

  WGPUDevice device = converter->device;
  WGPUQueue queue   = wgpuDeviceGetQueue(device);

  /* Upload panorama as RGBA32Float 2D texture */
  WGPUTexture panorama_tex = wgpuDeviceCreateTexture(
    device,
    &(WGPUTextureDescriptor){
      .usage     = WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst,
      .dimension = WGPUTextureDimension_2D,
      .size      = {panorama_width, panorama_height, 1},
      .format    = WGPUTextureFormat_RGBA32Float,
      .mipLevelCount = 1,
      .sampleCount   = 1,
    });
  if (!panorama_tex) {
    fprintf(stderr, "panorama_to_cubemap: failed to create panorama texture\n");
    WGPU_RELEASE_RESOURCE(Queue, queue);
    return false;
  }

  const size_t data_size
    = (size_t)4 * panorama_width * panorama_height * sizeof(float);
  wgpuQueueWriteTexture(
    queue,
    &(WGPUTexelCopyTextureInfo){
      .texture = panorama_tex,
      .aspect  = WGPUTextureAspect_All,
    },
    panorama_data, data_size,
    &(WGPUTexelCopyBufferLayout){
      .bytesPerRow  = 4 * panorama_width * (uint32_t)sizeof(float),
      .rowsPerImage = panorama_height,
    },
    &(WGPUExtent3D){panorama_width, panorama_height, 1});

  /* Create views for input panorama and output cubemap */
  WGPUTextureView input_view = wgpuTextureCreateView(
    panorama_tex, &(WGPUTextureViewDescriptor){
                    .format          = WGPUTextureFormat_RGBA32Float,
                    .dimension       = WGPUTextureViewDimension_2D,
                    .mipLevelCount   = 1,
                    .arrayLayerCount = 1,
                  });

  WGPUTextureView output_view = wgpuTextureCreateView(
    environment_cubemap, &(WGPUTextureViewDescriptor){
                           .format          = WGPUTextureFormat_RGBA16Float,
                           .dimension       = WGPUTextureViewDimension_2DArray,
                           .baseMipLevel    = 0,
                           .mipLevelCount   = 1,
                           .baseArrayLayer  = 0,
                           .arrayLayerCount = 6,
                           .aspect          = WGPUTextureAspect_All,
                         });

  /* Bind group 0: common for all faces */
  WGPUBindGroupEntry bg0_e[3] = {
    {.binding = 0, .sampler = converter->sampler},
    {.binding = 1, .textureView = input_view},
    {.binding = 2, .textureView = output_view},
  };
  WGPUBindGroup bg0 = wgpuDeviceCreateBindGroup(
    device, &(WGPUBindGroupDescriptor){
              .layout     = converter->bind_group_layouts[0],
              .entryCount = 3,
              .entries    = bg0_e,
            });

  /* Encode compute pass: dispatch per face */
  WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(
    device, &(WGPUCommandEncoderDescriptor){
              .label = STRVIEW("panorama to cubemap encoder"),
            });
  WGPUComputePassEncoder pass
    = wgpuCommandEncoderBeginComputePass(encoder, NULL);
  wgpuComputePassEncoderSetPipeline(pass, converter->pipeline);
  wgpuComputePassEncoderSetBindGroup(pass, 0, bg0, 0, NULL);

  const uint32_t cubemap_size = wgpuTextureGetWidth(environment_cubemap);
  const uint32_t wg           = 8;
  const uint32_t wg_x         = (cubemap_size + wg - 1) / wg;
  const uint32_t wg_y         = (cubemap_size + wg - 1) / wg;
  for (uint32_t face = 0; face < 6; ++face) {
    wgpuComputePassEncoderSetBindGroup(
      pass, 1, converter->per_face_bind_groups[face], 0, NULL);
    wgpuComputePassEncoderDispatchWorkgroups(pass, wg_x, wg_y, 1);
  }

  wgpuComputePassEncoderEnd(pass);
  WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(encoder, NULL);
  wgpuQueueSubmit(queue, 1, &cmd);

  /* Cleanup per-conversion resources */
  WGPU_RELEASE_RESOURCE(CommandBuffer, cmd);
  WGPU_RELEASE_RESOURCE(ComputePassEncoder, pass);
  WGPU_RELEASE_RESOURCE(CommandEncoder, encoder);
  WGPU_RELEASE_RESOURCE(BindGroup, bg0);
  WGPU_RELEASE_RESOURCE(TextureView, input_view);
  WGPU_RELEASE_RESOURCE(TextureView, output_view);
  WGPU_RELEASE_RESOURCE(Texture, panorama_tex);
  WGPU_RELEASE_RESOURCE(Queue, queue);

  return true;
}

void wgpu_panorama_to_cubemap_converter_destroy(
  wgpu_panorama_to_cubemap_converter_t* converter)
{
  if (!converter) {
    return;
  }
  for (uint32_t i = 0; i < 6; ++i) {
    WGPU_RELEASE_RESOURCE(BindGroup, converter->per_face_bind_groups[i]);
    WGPU_RELEASE_RESOURCE(Buffer, converter->per_face_uniform_buffers[i]);
  }
  WGPU_RELEASE_RESOURCE(ComputePipeline, converter->pipeline);
  WGPU_RELEASE_RESOURCE(BindGroupLayout, converter->bind_group_layouts[0]);
  WGPU_RELEASE_RESOURCE(BindGroupLayout, converter->bind_group_layouts[1]);
  WGPU_RELEASE_RESOURCE(Sampler, converter->sampler);
  free(converter);
}

/* -------------------------------------------------------------------------- *
 * WebGPU shader helper functions
 * -------------------------------------------------------------------------- */

WGPUShaderModule wgpu_create_shader_module(WGPUDevice device,
                                           const char* wgsl_source_code)
{
  WGPUShaderSourceWGSL shader_code_desc
    = {.chain = {.sType = WGPUSType_ShaderSourceWGSL},
       .code  = {
          .data = wgsl_source_code,
#ifdef __WAJIC__
         /* WAjic's Wsv() treats WGPU_STRLEN (0xFFFFFFFF) as zero-length;
          * pass the real length so the JS layer receives the full WGSL. */
         .length = wgsl_source_code ? strlen(wgsl_source_code) : 0,
#else
         .length = WGPU_STRLEN,
#endif
       }};
  WGPUShaderModuleDescriptor shader_desc
    = {.nextInChain = &shader_code_desc.chain};
  return wgpuDeviceCreateShaderModule(device, &shader_desc);
}

/* -------------------------------------------------------------------------- *
 * WebGPU pipeline helper functions
 * -------------------------------------------------------------------------- */

WGPUBlendState wgpu_create_blend_state(WGPUBool enable_blend)
{
  WGPUBlendComponent blend_component_descriptor = {
    .operation = WGPUBlendOperation_Add,
  };

  if (enable_blend) {
    blend_component_descriptor.srcFactor = WGPUBlendFactor_SrcAlpha;
    blend_component_descriptor.dstFactor = WGPUBlendFactor_OneMinusSrcAlpha;
  }
  else {
    blend_component_descriptor.srcFactor = WGPUBlendFactor_One;
    blend_component_descriptor.dstFactor = WGPUBlendFactor_Zero;
  }

  return (WGPUBlendState){
    .color = blend_component_descriptor,
    .alpha = blend_component_descriptor,
  };
}

WGPUDepthStencilState
wgpu_create_depth_stencil_state(create_depth_stencil_state_desc_t* desc)
{
  WGPUStencilFaceState stencil_state_face_descriptor = {
    .compare     = WGPUCompareFunction_Always,
    .failOp      = WGPUStencilOperation_Keep,
    .depthFailOp = WGPUStencilOperation_Keep,
    .passOp      = WGPUStencilOperation_Keep,
  };

  return (WGPUDepthStencilState){
    .depthWriteEnabled   = desc->depth_write_enabled,
    .format              = desc->format,
    .depthCompare        = WGPUCompareFunction_LessEqual,
    .stencilFront        = stencil_state_face_descriptor,
    .stencilBack         = stencil_state_face_descriptor,
    .stencilReadMask     = 0xFFFFFFFF,
    .stencilWriteMask    = 0xFFFFFFFF,
    .depthBias           = 0,
    .depthBiasSlopeScale = 0.0f,
    .depthBiasClamp      = 0.0f,
  };
}

/* -------------------------------------------------------------------------- *
 * Math
 * -------------------------------------------------------------------------- */

float random_float_min_max(float min, float max)
{
  /* [min, max] */
  return ((max - min) * ((float)rand() / (float)RAND_MAX)) + min;
}

float random_float(void)
{
  return random_float_min_max(0.0f, 1.0f); /* [0, 1.0] */
}
