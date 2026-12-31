/**
 * @file imgui_overlay.c
 * @brief Modular ImGui overlay implementation for WebGPU examples
 *
 * A clean, efficient, and modular ImGui overlay that can be easily integrated
 * into any WebGPU example.
 */

#include "imgui_overlay.h"

#include <stdarg.h>
#include <stdlib.h>
#include <string.h>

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
 * WGSL Shader Code
 * -------------------------------------------------------------------------- */

static const char* imgui_vertex_shader_wgsl;
static const char* imgui_fragment_shader_wgsl;

/* -------------------------------------------------------------------------- *
 * Internal State
 * -------------------------------------------------------------------------- */

static struct {
  /* ImGui context */
  struct ImGuiContext* imgui_context;
  bool initialized;

  /* Sampler of the atlas textures */
  WGPUSampler font_sampler;

  /* Render pipeline */
  WGPURenderPipeline pipeline;
  WGPUPipelineLayout pipeline_layout;
  WGPUBindGroupLayout bind_group_layout;

  /* Buffers */
  WGPUBuffer vertex_buffer;
  uint64_t vertex_buffer_size;
  WGPUBuffer index_buffer;
  uint64_t index_buffer_size;
  WGPUBuffer uniform_buffer;

  /* Render pass descriptor (pre-allocated for performance) */
  WGPURenderPassColorAttachment color_attachment;
  WGPURenderPassDescriptor render_pass_descriptor;
} overlay_state = {0};

/* -------------------------------------------------------------------------- *
 * Internal Helper Functions
 * -------------------------------------------------------------------------- */

/* Map GLFW-compatible keycode_t values to Dear ImGui 1.87+ ImGuiKey enum */
static ImGuiKey keycode_to_imgui_key(int key_code)
{
  switch (key_code) {
    case KEY_TAB:
      return ImGuiKey_Tab;
    case KEY_LEFT:
      return ImGuiKey_LeftArrow;
    case KEY_RIGHT:
      return ImGuiKey_RightArrow;
    case KEY_UP:
      return ImGuiKey_UpArrow;
    case KEY_DOWN:
      return ImGuiKey_DownArrow;
    case KEY_PAGE_UP:
      return ImGuiKey_PageUp;
    case KEY_PAGE_DOWN:
      return ImGuiKey_PageDown;
    case KEY_HOME:
      return ImGuiKey_Home;
    case KEY_END:
      return ImGuiKey_End;
    case KEY_INSERT:
      return ImGuiKey_Insert;
    case KEY_DELETE:
      return ImGuiKey_Delete;
    case KEY_BACKSPACE:
      return ImGuiKey_Backspace;
    case KEY_SPACE:
      return ImGuiKey_Space;
    case KEY_ENTER:
      return ImGuiKey_Enter;
    case KEY_ESCAPE:
      return ImGuiKey_Escape;
    case KEY_LEFT_CONTROL:
      return ImGuiKey_LeftCtrl;
    case KEY_LEFT_SHIFT:
      return ImGuiKey_LeftShift;
    case KEY_LEFT_ALT:
      return ImGuiKey_LeftAlt;
    case KEY_LEFT_SUPER:
      return ImGuiKey_LeftSuper;
    case KEY_RIGHT_CONTROL:
      return ImGuiKey_RightCtrl;
    case KEY_RIGHT_SHIFT:
      return ImGuiKey_RightShift;
    case KEY_RIGHT_ALT:
      return ImGuiKey_RightAlt;
    case KEY_RIGHT_SUPER:
      return ImGuiKey_RightSuper;
    case KEY_MENU:
      return ImGuiKey_Menu;
    default:
      break;
  }
  /* Printable ASCII: A-Z (65-90) */
  if (key_code >= KEY_A && key_code <= KEY_Z) {
    return (ImGuiKey)(ImGuiKey_A + (key_code - KEY_A));
  }
  /* Digits: 0-9 (48-57) */
  if (key_code >= KEY_0 && key_code <= KEY_9) {
    return (ImGuiKey)(ImGuiKey_0 + (key_code - KEY_0));
  }
  return ImGuiKey_None;
}

/**
 * @brief Create the sampler shared by the font atlas textures
 */
static void create_font_sampler(wgpu_context_t* wgpu_context)
{
  overlay_state.font_sampler = wgpuDeviceCreateSampler(
    wgpu_context->device, &(WGPUSamplerDescriptor){
                            .label         = STRVIEW("ImGui font sampler"),
                            .addressModeU  = WGPUAddressMode_Repeat,
                            .addressModeV  = WGPUAddressMode_Repeat,
                            .addressModeW  = WGPUAddressMode_Repeat,
                            .minFilter     = WGPUFilterMode_Linear,
                            .magFilter     = WGPUFilterMode_Linear,
                            .mipmapFilter  = WGPUMipmapFilterMode_Linear,
                            .lodMinClamp   = 0.0f,
                            .lodMaxClamp   = 1.0f,
                            .maxAnisotropy = 1,
                          });
  ASSERT(overlay_state.font_sampler);
}

/* -------------------------------------------------------------------------- *
 * Atlas textures
 *
 * Dear ImGui 1.92 rasterizes glyphs on demand, at the size they are drawn, and
 * asks the backend to create, update and destroy the atlas textures.
 * -------------------------------------------------------------------------- */

typedef struct overlay_texture_t {
  WGPUTexture texture;
  WGPUTextureView view;
  WGPUBindGroup bind_group;
} overlay_texture_t;

static void destroy_texture(ImTextureData* tex)
{
  overlay_texture_t* backend = tex->BackendUserData;
  if (backend) {
    WGPU_RELEASE_RESOURCE(BindGroup, backend->bind_group)
    WGPU_RELEASE_RESOURCE(TextureView, backend->view)
    WGPU_RELEASE_RESOURCE(Texture, backend->texture)
    free(backend);
    tex->BackendUserData = NULL;
  }
  ImTextureData_SetTexID(tex, 0);
  ImTextureData_SetStatus(tex, ImTextureStatus_Destroyed);
}

static void create_texture(wgpu_context_t* wgpu_context, ImTextureData* tex)
{
  overlay_texture_t* backend = calloc(1, sizeof(*backend));
  ASSERT(backend);
  backend->texture = wgpuDeviceCreateTexture(
    wgpu_context->device,
    &(WGPUTextureDescriptor){
      .label     = STRVIEW("ImGui atlas texture"),
      .usage     = WGPUTextureUsage_CopyDst | WGPUTextureUsage_TextureBinding,
      .dimension = WGPUTextureDimension_2D,
      .size   = (WGPUExtent3D){(uint32_t)tex->Width, (uint32_t)tex->Height, 1},
      .format = WGPUTextureFormat_RGBA8Unorm,
      .mipLevelCount = 1,
      .sampleCount   = 1,
    });
  ASSERT(backend->texture);
  backend->view = wgpuTextureCreateView(backend->texture, NULL);
  ASSERT(backend->view);

  const WGPUBindGroupEntry bg_entries[3] = {
    [0] = {.binding = 0, .buffer = overlay_state.uniform_buffer, .size = 64},
    [1] = {.binding = 1, .sampler = overlay_state.font_sampler},
    [2] = {.binding = 2, .textureView = backend->view},
  };
  backend->bind_group = wgpuDeviceCreateBindGroup(
    wgpu_context->device, &(WGPUBindGroupDescriptor){
                            .label      = STRVIEW("ImGui bind group"),
                            .layout     = overlay_state.bind_group_layout,
                            .entryCount = 3,
                            .entries    = bg_entries,
                          });
  ASSERT(backend->bind_group);

  tex->BackendUserData = backend;
  ImTextureData_SetTexID(tex, (ImTextureID)(uintptr_t)backend->bind_group);
}

/* Applies the texture requests of a frame */
static void update_texture(wgpu_context_t* wgpu_context, ImTextureData* tex)
{
  ImTextureRect rect
    = {0, 0, (unsigned short)tex->Width, (unsigned short)tex->Height};
  if (tex->Status == ImTextureStatus_WantCreate) {
    create_texture(wgpu_context, tex);
  }
  else if (tex->Status == ImTextureStatus_WantUpdates) {
    rect = tex->UpdateRect;
  }
  else {
    if (tex->Status == ImTextureStatus_WantDestroy && tex->UnusedFrames > 0) {
      destroy_texture(tex);
    }
    return;
  }

  const overlay_texture_t* backend = tex->BackendUserData;
  const uint32_t pitch = (uint32_t)(tex->Width * tex->BytesPerPixel);
  wgpuQueueWriteTexture(
    wgpu_context->queue,
    &(WGPUTexelCopyTextureInfo){
      .texture = backend->texture,
      .origin  = (WGPUOrigin3D){rect.x, rect.y, 0},
      .aspect  = WGPUTextureAspect_All,
    },
    ImTextureData_GetPixelsAt(tex, rect.x, rect.y),
    (size_t)pitch * (rect.h - 1) + (size_t)rect.w * tex->BytesPerPixel,
    &(WGPUTexelCopyBufferLayout){.bytesPerRow = pitch, .rowsPerImage = rect.h},
    &(WGPUExtent3D){rect.w, rect.h, 1});
  ImTextureData_SetStatus(tex, ImTextureStatus_OK);
}

/**
 * @brief Create ImGui render pipeline
 */
static void create_render_pipeline(wgpu_context_t* wgpu_context)
{
  /* Create bind group layout */
  WGPUBindGroupLayoutEntry bgl_entries[3] = {
    [0] = (WGPUBindGroupLayoutEntry){
      .binding    = 0,
      .visibility = WGPUShaderStage_Vertex,
      .buffer = (WGPUBufferBindingLayout){
        .type             = WGPUBufferBindingType_Uniform,
        .hasDynamicOffset = false,
        .minBindingSize   = 64,
      },
    },
    [1] = (WGPUBindGroupLayoutEntry){
      .binding    = 1,
      .visibility = WGPUShaderStage_Fragment,
      .sampler = (WGPUSamplerBindingLayout){
        .type = WGPUSamplerBindingType_Filtering,
      },
    },
    [2] = (WGPUBindGroupLayoutEntry){
      .binding    = 2,
      .visibility = WGPUShaderStage_Fragment,
      .texture = (WGPUTextureBindingLayout){
        .sampleType    = WGPUTextureSampleType_Float,
        .viewDimension = WGPUTextureViewDimension_2D,
        .multisampled  = false,
      },
    },
  };

  overlay_state.bind_group_layout = wgpuDeviceCreateBindGroupLayout(
    wgpu_context->device, &(WGPUBindGroupLayoutDescriptor){
                            .label      = STRVIEW("ImGui bind group layout"),
                            .entryCount = 3,
                            .entries    = bgl_entries,
                          });
  ASSERT(overlay_state.bind_group_layout);

  /* Create pipeline layout */
  overlay_state.pipeline_layout = wgpuDeviceCreatePipelineLayout(
    wgpu_context->device,
    &(WGPUPipelineLayoutDescriptor){
      .label                = STRVIEW("ImGui pipeline layout"),
      .bindGroupLayoutCount = 1,
      .bindGroupLayouts     = &overlay_state.bind_group_layout,
    });
  ASSERT(overlay_state.pipeline_layout);

  /* Vertex state */
  WGPUVertexAttribute vertex_attributes[3] = {
    [0] = (WGPUVertexAttribute){
      .format         = WGPUVertexFormat_Float32x2,
      .offset         = offsetof(ImDrawVert, pos),
      .shaderLocation = 0,
    },
    [1] = (WGPUVertexAttribute){
      .format         = WGPUVertexFormat_Float32x2,
      .offset         = offsetof(ImDrawVert, uv),
      .shaderLocation = 1,
    },
    [2] = (WGPUVertexAttribute){
      .format         = WGPUVertexFormat_Unorm8x4,
      .offset         = offsetof(ImDrawVert, col),
      .shaderLocation = 2,
    },
  };

  WGPUVertexBufferLayout vertex_buffer_layout = {
    .arrayStride    = sizeof(ImDrawVert),
    .stepMode       = WGPUVertexStepMode_Vertex,
    .attributeCount = 3,
    .attributes     = vertex_attributes,
  };

  /* Create shader modules */
  WGPUShaderModule vs_module
    = wgpu_create_shader_module(wgpu_context->device, imgui_vertex_shader_wgsl);
  ASSERT(vs_module);

  WGPUShaderModule fs_module = wgpu_create_shader_module(
    wgpu_context->device, imgui_fragment_shader_wgsl);
  ASSERT(fs_module);

  /* Color target state with blending */
  WGPUBlendState blend_state = {
    .color = (WGPUBlendComponent){
      .operation = WGPUBlendOperation_Add,
      .srcFactor = WGPUBlendFactor_SrcAlpha,
      .dstFactor = WGPUBlendFactor_OneMinusSrcAlpha,
    },
    .alpha = (WGPUBlendComponent){
      .operation = WGPUBlendOperation_Add,
      .srcFactor = WGPUBlendFactor_One,
      .dstFactor = WGPUBlendFactor_OneMinusSrcAlpha,
    },
  };

  WGPUColorTargetState color_target_state = {
    .format    = wgpu_context->render_format,
    .blend     = &blend_state,
    .writeMask = WGPUColorWriteMask_All,
  };

  /* Create render pipeline */
  overlay_state.pipeline = wgpuDeviceCreateRenderPipeline(
    wgpu_context->device,
    &(WGPURenderPipelineDescriptor){
      .label  = STRVIEW("ImGui render pipeline"),
      .layout = overlay_state.pipeline_layout,
      .vertex = (WGPUVertexState){
        .module      = vs_module,
        .entryPoint  = STRVIEW("main"),
        .bufferCount = 1,
        .buffers     = &vertex_buffer_layout,
      },
      .primitive = (WGPUPrimitiveState){
        .topology         = WGPUPrimitiveTopology_TriangleList,
        .stripIndexFormat = WGPUIndexFormat_Undefined,
        .frontFace        = WGPUFrontFace_CW,
        .cullMode         = WGPUCullMode_None,
      },
      .multisample = (WGPUMultisampleState){
        .count                  = 1,
        .mask                   = 0xFFFFFFFF,
        .alphaToCoverageEnabled = false,
      },
      .fragment = &(WGPUFragmentState){
        .module      = fs_module,
        .entryPoint  = STRVIEW("main"),
        .targetCount = 1,
        .targets     = &color_target_state,
      },
    });
  ASSERT(overlay_state.pipeline);

  /* Release shader modules */
  WGPU_RELEASE_RESOURCE(ShaderModule, vs_module)
  WGPU_RELEASE_RESOURCE(ShaderModule, fs_module)
}

/**
 * @brief Create uniform buffer for projection matrix
 */
static void create_uniform_buffer(wgpu_context_t* wgpu_context)
{
  overlay_state.uniform_buffer = wgpuDeviceCreateBuffer(
    wgpu_context->device,
    &(WGPUBufferDescriptor){
      .label = STRVIEW("ImGui uniform buffer"),
      .usage = WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst,
      .size  = 64,
    });
  ASSERT(overlay_state.uniform_buffer);
}

/**
 * @brief Update vertex and index buffers
 */
static void update_buffers(wgpu_context_t* wgpu_context, ImDrawData* draw_data)
{
  uint64_t vertex_size
    = (uint64_t)draw_data->TotalVtxCount * sizeof(ImDrawVert);
  uint64_t index_size = (uint64_t)draw_data->TotalIdxCount * sizeof(ImDrawIdx);

  /* Create or resize vertex buffer */
  if (!overlay_state.vertex_buffer
      || overlay_state.vertex_buffer_size < vertex_size) {
    if (overlay_state.vertex_buffer) {
      WGPU_RELEASE_RESOURCE(Buffer, overlay_state.vertex_buffer)
    }
    overlay_state.vertex_buffer_size = vertex_size + 5000 * sizeof(ImDrawVert);
    overlay_state.vertex_buffer      = wgpuDeviceCreateBuffer(
      wgpu_context->device,
      &(WGPUBufferDescriptor){
             .label = STRVIEW("ImGui vertex buffer"),
             .usage = WGPUBufferUsage_Vertex | WGPUBufferUsage_CopyDst,
             .size  = overlay_state.vertex_buffer_size,
      });
    ASSERT(overlay_state.vertex_buffer);
  }

  /* Create or resize index buffer */
  if (!overlay_state.index_buffer
      || overlay_state.index_buffer_size < index_size) {
    if (overlay_state.index_buffer) {
      WGPU_RELEASE_RESOURCE(Buffer, overlay_state.index_buffer)
    }
    overlay_state.index_buffer_size = index_size + 10000 * sizeof(ImDrawIdx);
    overlay_state.index_buffer      = wgpuDeviceCreateBuffer(
      wgpu_context->device,
      &(WGPUBufferDescriptor){
             .label = STRVIEW("ImGui index buffer"),
             .usage = WGPUBufferUsage_Index | WGPUBufferUsage_CopyDst,
             .size  = overlay_state.index_buffer_size,
      });
    ASSERT(overlay_state.index_buffer);
  }

  /* Upload data using staging buffers. WebGPU buffer writes must be a multiple
   * of 4 bytes, so the staging allocations are padded to match. */
  ImDrawVert* vtx_staging
    = (ImDrawVert*)malloc((size_t)((vertex_size + 3) & ~(uint64_t)3));
  ImDrawIdx* idx_staging
    = (ImDrawIdx*)malloc((size_t)((index_size + 3) & ~(uint64_t)3));

  ImDrawVert* vtx_dst = vtx_staging;
  ImDrawIdx* idx_dst  = idx_staging;

  for (int n = 0; n < draw_data->CmdListsCount; n++) {
    const ImDrawList* cmd_list = draw_data->CmdLists.Data[n];
    memcpy(vtx_dst, cmd_list->VtxBuffer.Data,
           (size_t)cmd_list->VtxBuffer.Size * sizeof(ImDrawVert));
    memcpy(idx_dst, cmd_list->IdxBuffer.Data,
           (size_t)cmd_list->IdxBuffer.Size * sizeof(ImDrawIdx));
    vtx_dst += cmd_list->VtxBuffer.Size;
    idx_dst += cmd_list->IdxBuffer.Size;
  }

  /* Calculate actual data size and align to 4 bytes */
  uint64_t vtx_data_size
    = (uint64_t)(vtx_dst - vtx_staging) * sizeof(ImDrawVert);
  uint64_t idx_data_size
    = (uint64_t)(idx_dst - idx_staging) * sizeof(ImDrawIdx);
  uint64_t vtx_size_aligned = (vtx_data_size + 3) & ~(uint64_t)3;
  uint64_t idx_size_aligned = (idx_data_size + 3) & ~(uint64_t)3;

  /* Upload to GPU */
  if (vtx_data_size > 0 && idx_data_size > 0) {
    wgpuQueueWriteBuffer(wgpu_context->queue, overlay_state.vertex_buffer, 0,
                         vtx_staging, vtx_size_aligned);
    wgpuQueueWriteBuffer(wgpu_context->queue, overlay_state.index_buffer, 0,
                         idx_staging, idx_size_aligned);
  }

  free(vtx_staging);
  free(idx_staging);
}

/* -------------------------------------------------------------------------- *
 * Public API Implementation
 * -------------------------------------------------------------------------- */

int imgui_overlay_init(wgpu_context_t* wgpu_context)
{
  if (overlay_state.initialized) {
    return EXIT_SUCCESS;
  }

  /* Create ImGui context */
  overlay_state.imgui_context = igCreateContext(NULL);
  igSetCurrentContext(overlay_state.imgui_context);

  /* Setup ImGui IO */
  ImGuiIO* io                   = igGetIO_Nil();
  io->BackendRendererName       = "imgui_impl_webgpu";
  io->DisplaySize.x             = (float)wgpu_context->width;
  io->DisplaySize.y             = (float)wgpu_context->height;
  io->DisplayFramebufferScale.x = 1.0f;
  io->DisplayFramebufferScale.y = 1.0f;

  /* Glyphs are rasterized at the size they are drawn (see update_texture) */
  io->BackendFlags |= ImGuiBackendFlags_RendererHasTextures;
  ImGuiPlatformIO* platform_io           = igGetPlatformIO_Nil();
  platform_io->Renderer_TextureMaxWidth  = 8192;
  platform_io->Renderer_TextureMaxHeight = 8192;

  /* Default font: the classic 13px bitmap font */
  ImFontAtlas_AddFontDefaultBitmap(io->Fonts, NULL);

  /* Create resources */
  create_font_sampler(wgpu_context);
  create_render_pipeline(wgpu_context);
  create_uniform_buffer(wgpu_context);

  /* Initialize render pass descriptor */
  overlay_state.color_attachment = (WGPURenderPassColorAttachment){
    .view       = 0,
    .loadOp     = WGPULoadOp_Load,
    .storeOp    = WGPUStoreOp_Store,
    .clearValue = (WGPUColor){0.0f, 0.0f, 0.0f, 0.0f},
    .depthSlice = WGPU_DEPTH_SLICE_UNDEFINED,
  };

  overlay_state.render_pass_descriptor = (WGPURenderPassDescriptor){
    .label                = STRVIEW("ImGui render pass"),
    .colorAttachmentCount = 1,
    .colorAttachments     = &overlay_state.color_attachment,
  };

  overlay_state.initialized = true;
  return EXIT_SUCCESS;
}

void imgui_overlay_new_frame(wgpu_context_t* wgpu_context, float delta_time)
{
  if (!overlay_state.initialized) {
    return;
  }

  ImGuiIO* io       = igGetIO_Nil();
  io->DisplaySize.x = (float)wgpu_context->width;
  io->DisplaySize.y = (float)wgpu_context->height;
  io->DeltaTime     = delta_time > 0.0f ? delta_time : (1.0f / 60.0f);

  igNewFrame();
}

void imgui_overlay_render(wgpu_context_t* wgpu_context)
{
  if (!overlay_state.initialized) {
    return;
  }

  /* Render ImGui */
  igRender();
  ImDrawData* draw_data = igGetDrawData();

  /* Upload new glyphs, even when nothing is drawn */
  if (draw_data->Textures) {
    for (int i = 0; i < draw_data->Textures->Size; ++i) {
      ImTextureData* tex = draw_data->Textures->Data[i];
      if (tex->Status != ImTextureStatus_OK) {
        update_texture(wgpu_context, tex);
      }
    }
  }

  if (draw_data->TotalVtxCount == 0) {
    return;
  }

  /* Update buffers */
  update_buffers(wgpu_context, draw_data);

  /* Update uniform buffer (projection matrix) */
  {
    float L         = draw_data->DisplayPos.x;
    float R         = draw_data->DisplayPos.x + draw_data->DisplaySize.x;
    float T         = draw_data->DisplayPos.y;
    float B         = draw_data->DisplayPos.y + draw_data->DisplaySize.y;
    float mvp[4][4] = {
      {2.0f / (R - L), 0.0f, 0.0f, 0.0f},
      {0.0f, 2.0f / (T - B), 0.0f, 0.0f},
      {0.0f, 0.0f, 0.5f, 0.0f},
      {(R + L) / (L - R), (T + B) / (B - T), 0.5f, 1.0f},
    };
    wgpuQueueWriteBuffer(wgpu_context->queue, overlay_state.uniform_buffer, 0,
                         mvp, sizeof(mvp));
  }

  /* Create command encoder */
  WGPUCommandEncoder encoder
    = wgpuDeviceCreateCommandEncoder(wgpu_context->device, NULL);

  /* Render pass */
  overlay_state.color_attachment.view = wgpu_context->swapchain_view;
  WGPURenderPassEncoder pass          = wgpuCommandEncoderBeginRenderPass(
    encoder, &overlay_state.render_pass_descriptor);

  /* Render ImGui draw data */
  wgpuRenderPassEncoderSetPipeline(pass, overlay_state.pipeline);
  wgpuRenderPassEncoderSetVertexBuffer(pass, 0, overlay_state.vertex_buffer, 0,
                                       WGPU_WHOLE_SIZE);
  wgpuRenderPassEncoderSetIndexBuffer(
    pass, overlay_state.index_buffer,
    sizeof(ImDrawIdx) == 2 ? WGPUIndexFormat_Uint16 : WGPUIndexFormat_Uint32, 0,
    WGPU_WHOLE_SIZE);

  /* Render command lists */
  int global_vtx_offset = 0;
  int global_idx_offset = 0;
  ImVec2 clip_off       = draw_data->DisplayPos;
  WGPUBindGroup bound   = 0;
  for (int n = 0; n < draw_data->CmdListsCount; n++) {
    const ImDrawList* cmd_list = draw_data->CmdLists.Data[n];
    for (int cmd_i = 0; cmd_i < cmd_list->CmdBuffer.Size; cmd_i++) {
      const ImDrawCmd* pcmd = &cmd_list->CmdBuffer.Data[cmd_i];
      if (pcmd->UserCallback) {
        pcmd->UserCallback(cmd_list, pcmd);
      }
      else {
        /* Set scissor rectangle */
        ImVec2 clip_min
          = {pcmd->ClipRect.x - clip_off.x, pcmd->ClipRect.y - clip_off.y};
        ImVec2 clip_max
          = {pcmd->ClipRect.z - clip_off.x, pcmd->ClipRect.w - clip_off.y};
        /* Nothing to draw: ImGui can leave empty commands (WebGPU warns about
         * them), and a clipped one still occupies its indices */
        if (pcmd->ElemCount == 0 || clip_max.x <= clip_min.x
            || clip_max.y <= clip_min.y) {
          global_idx_offset += (int)pcmd->ElemCount;
          continue;
        }

        wgpuRenderPassEncoderSetScissorRect(
          pass, (uint32_t)clip_min.x, (uint32_t)clip_min.y,
          (uint32_t)(clip_max.x - clip_min.x),
          (uint32_t)(clip_max.y - clip_min.y));

        /* Bind the atlas texture of this command */
        const WGPUBindGroup group
          = (WGPUBindGroup)(uintptr_t)ImDrawCmd_GetTexID((ImDrawCmd*)pcmd);
        if (group != bound) {
          wgpuRenderPassEncoderSetBindGroup(pass, 0, group, 0, NULL);
          bound = group;
        }

        /* Draw */
        wgpuRenderPassEncoderDrawIndexed(pass, pcmd->ElemCount, 1,
                                         (uint32_t)global_idx_offset,
                                         global_vtx_offset, 0);
      }
      global_idx_offset += (int)pcmd->ElemCount;
    }
    global_vtx_offset += cmd_list->VtxBuffer.Size;
  }

  wgpuRenderPassEncoderEnd(pass);

  /* Submit */
  WGPUCommandBuffer command = wgpuCommandEncoderFinish(encoder, NULL);
  wgpuQueueSubmit(wgpu_context->queue, 1, &command);

  /* Cleanup */
  WGPU_RELEASE_RESOURCE(CommandBuffer, command)
  WGPU_RELEASE_RESOURCE(RenderPassEncoder, pass)
  WGPU_RELEASE_RESOURCE(CommandEncoder, encoder)
}

void imgui_overlay_handle_input(wgpu_context_t* wgpu_context,
                                const input_event_t* event)
{
  UNUSED_VAR(wgpu_context);

  if (!overlay_state.initialized) {
    return;
  }

  ImGuiIO* io = igGetIO_Nil();

  switch (event->type) {
    case INPUT_EVENT_TYPE_KEY_DOWN: {
      ImGuiKey imgui_key = keycode_to_imgui_key(event->key_code);
      if (imgui_key != ImGuiKey_None) {
        ImGuiIO_AddKeyEvent(io, imgui_key, true);
      }
      break;
    }
    case INPUT_EVENT_TYPE_KEY_UP: {
      ImGuiKey imgui_key = keycode_to_imgui_key(event->key_code);
      if (imgui_key != ImGuiKey_None) {
        ImGuiIO_AddKeyEvent(io, imgui_key, false);
      }
      break;
    }

    case INPUT_EVENT_TYPE_CHAR:
      if (event->char_code > 0 && event->char_code < 0x10000) {
        ImGuiIO_AddInputCharacter(io, (unsigned short)event->char_code);
      }
      break;

    case INPUT_EVENT_TYPE_MOUSE_DOWN: {
      int btn = (event->mouse_button == BUTTON_LEFT)   ? 0 :
                (event->mouse_button == BUTTON_RIGHT)  ? 1 :
                (event->mouse_button == BUTTON_MIDDLE) ? 2 :
                                                         -1;
      if (btn >= 0) {
        ImGuiIO_AddMousePosEvent(io, event->mouse_x, event->mouse_y);
        ImGuiIO_AddMouseButtonEvent(io, btn, true);
      }
      break;
    }

    case INPUT_EVENT_TYPE_MOUSE_UP: {
      int btn = (event->mouse_button == BUTTON_LEFT)   ? 0 :
                (event->mouse_button == BUTTON_RIGHT)  ? 1 :
                (event->mouse_button == BUTTON_MIDDLE) ? 2 :
                                                         -1;
      if (btn >= 0) {
        ImGuiIO_AddMousePosEvent(io, event->mouse_x, event->mouse_y);
        ImGuiIO_AddMouseButtonEvent(io, btn, false);
      }
      break;
    }

    case INPUT_EVENT_TYPE_MOUSE_MOVE:
      ImGuiIO_AddMousePosEvent(io, event->mouse_x, event->mouse_y);
      break;

    case INPUT_EVENT_TYPE_MOUSE_SCROLL:
      ImGuiIO_AddMouseWheelEvent(io, event->scroll_x, event->scroll_y);
      break;

    case INPUT_EVENT_TYPE_RESIZED:
      io->DisplaySize.x = (float)event->window_width;
      io->DisplaySize.y = (float)event->window_height;
      break;

    default:
      break;
  }
}

void imgui_overlay_shutdown(void)
{
  if (!overlay_state.initialized) {
    return;
  }

  /* Release buffers */
  WGPU_RELEASE_RESOURCE(Buffer, overlay_state.vertex_buffer)
  WGPU_RELEASE_RESOURCE(Buffer, overlay_state.index_buffer)
  WGPU_RELEASE_RESOURCE(Buffer, overlay_state.uniform_buffer)

  /* Release pipeline resources */
  WGPU_RELEASE_RESOURCE(RenderPipeline, overlay_state.pipeline)
  WGPU_RELEASE_RESOURCE(PipelineLayout, overlay_state.pipeline_layout)
  WGPU_RELEASE_RESOURCE(BindGroupLayout, overlay_state.bind_group_layout)

  /* Release font resources */
  ImGuiPlatformIO* platform_io = igGetPlatformIO_Nil();
  for (int i = 0; i < platform_io->Textures.Size; ++i) {
    ImTextureData* tex = platform_io->Textures.Data[i];
    if (tex->RefCount == 1) {
      destroy_texture(tex);
    }
  }
  WGPU_RELEASE_RESOURCE(Sampler, overlay_state.font_sampler)

  /* Destroy ImGui context */
  if (overlay_state.imgui_context) {
    igDestroyContext(overlay_state.imgui_context);
    overlay_state.imgui_context = NULL;
  }

  overlay_state.initialized = false;
}

bool imgui_overlay_want_capture_mouse(void)
{
  if (!overlay_state.initialized) {
    return false;
  }
  return igGetIO_Nil()->WantCaptureMouse;
}

bool imgui_overlay_want_capture_keyboard(void)
{
  if (!overlay_state.initialized) {
    return false;
  }
  return igGetIO_Nil()->WantCaptureKeyboard;
}

/* -------------------------------------------------------------------------- *
 * Convenience Widget Functions
 * -------------------------------------------------------------------------- */

bool imgui_overlay_header(const char* caption)
{
  return igCollapsingHeader_TreeNodeFlags(caption,
                                          ImGuiTreeNodeFlags_DefaultOpen);
}

bool imgui_overlay_checkbox(const char* caption, bool* value)
{
  return igCheckbox(caption, value);
}

bool imgui_overlay_slider_float(const char* caption, float* value, float min,
                                float max, const char* format)
{
  return igSliderFloat(caption, value, min, max, format ? format : "%.3f", 0);
}

bool imgui_overlay_slider_int(const char* caption, int32_t* value, int32_t min,
                              int32_t max)
{
  return igSliderInt(caption, value, min, max, "%d", 0);
}

bool imgui_overlay_input_float(const char* caption, float* value, float step,
                               const char* format)
{
  return igInputFloat(caption, value, step, step * 10.0f,
                      format ? format : "%.3f", 0);
}

bool imgui_overlay_combo_box(const char* caption, int32_t* item_index,
                             const char** items, uint32_t item_count)
{
  if (item_count == 0) {
    return false;
  }
  return igCombo_Str_arr(caption, item_index, items, (int)item_count,
                         (int)item_count);
}

bool imgui_overlay_button(const char* caption)
{
  return igSmallButton(caption);
}

void imgui_overlay_text(const char* format_str, ...)
{
  va_list args;
  va_start(args, format_str);
  igTextV(format_str, args);
  va_end(args);
}

bool imgui_overlay_color_edit4(const char* caption, float color[4])
{
  return igColorEdit4(caption, color, ImGuiColorEditFlags_Float);
}

/* -------------------------------------------------------------------------- *
 * WGSL Shaders
 * -------------------------------------------------------------------------- */

// clang-format off
static const char* imgui_vertex_shader_wgsl = CODE(
  struct VertexInput {
    @location(0) position : vec2f,
    @location(1) uv : vec2f,
    @location(2) color : vec4f,
  };

  struct VertexOutput {
    @builtin(position) position : vec4f,
    @location(0) uv : vec2f,
    @location(1) color : vec4f,
  };

  struct Uniforms { projection_matrix : mat4x4f, };

  @group(0) @binding(0) var<uniform> uniforms : Uniforms;

  @vertex fn main(in : VertexInput) -> VertexOutput {
    var out : VertexOutput;
    out.position = uniforms.projection_matrix * vec4f(in.position, 0.0, 1.0);
    out.uv       = in.uv;
    out.color    = in.color;
    return out;
  }
);

static const char* imgui_fragment_shader_wgsl = CODE(
  struct FragmentInput {
    @location(0) uv : vec2f,
    @location(1) color : vec4f,
  };

  @group(0) @binding(1) var texture_sampler : sampler;
  @group(0) @binding(2) var texture_view : texture_2d<f32>;

  @fragment fn main(in : FragmentInput) -> @location(0) vec4f {
    return in.color * textureSample(texture_view, texture_sampler, in.uv);
  }
);
// clang-format on
