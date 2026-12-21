/*
 * Copyright (C) 2020-2026 Collabora Ltd. / Ame Midgard bring-up / m86 panvk-v5
 * SPDX-License-Identifier: MIT
 */

#include <string.h>

#include "genxml/gen_macros.h"

#include "compiler/nir/nir_builder.h"
#include "compiler/pan_compiler.h"
#include "pan_blend.h"
#include "pan_encoder.h"
#include "pan_fb.h"
#include "pan_format.h"
#include "pan_jc.h"
#include "pan_shader.h"
#include "pan_texture.h"

#include "panvk_blend.h"
#include "panvk_cmd_alloc.h"
#include "panvk_cmd_buffer.h"
#include "panvk_cmd_frame_shaders.h"
#include "panvk_device.h"
#include "panvk_meta.h"
#include "panvk_physical_device.h"
#include "panvk_shader.h"

struct preload_key {
   enum panvk_meta_object_key_type type;
   uint32_t color_mask;
   uint32_t aspects;
   uint32_t samples;
   nir_alu_type color_types[8];
};

static VkResult
get_preload_shader(struct panvk_device *dev, const struct preload_key *key,
                   struct panvk_internal_shader **out)
{
   VkShaderEXT handle = (VkShaderEXT)vk_meta_lookup_object(
      &dev->meta, VK_OBJECT_TYPE_SHADER_EXT, key, sizeof(*key));
   if (handle != VK_NULL_HANDLE) {
      *out = panvk_internal_shader_from_handle(handle);
      return VK_SUCCESS;
   }

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, pan_get_nir_shader_compiler_options(5),
      "panvk-midgard-preload-%x-%x-%u", key->color_mask, key->aspects, key->samples);
   nir_def *bary = nir_load_barycentric(
      &b, nir_intrinsic_load_barycentric_pixel, INTERP_MODE_SMOOTH);
   nir_def *coord = nir_load_interpolated_input(
      &b, 2, 32, bary, nir_imm_int(&b, 0), .base = 0,
      .dest_type = nir_type_float32, .io_semantics.location = VARYING_SLOT_VAR0,
      .io_semantics.num_slots = 1);

   unsigned tex_idx = 0;
   uint32_t surfaces = key->color_mask;
   if (key->aspects & VK_IMAGE_ASPECT_DEPTH_BIT)
      surfaces |= BITFIELD_BIT(8);
   if (key->aspects & VK_IMAGE_ASPECT_STENCIL_BIT)
      surfaces |= BITFIELD_BIT(9);

   u_foreach_bit(surface, surfaces) {
      bool stencil = surface == 9;
      bool ms = key->samples > 1;
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, ms ? 3 : 1);
      tex->op = ms ? nir_texop_txf_ms : nir_texop_txl;
      tex->dest_type = surface < 8 ? key->color_types[surface] :
                       stencil ? nir_type_uint32 : nir_type_float32;
      tex->texture_index = tex_idx++;
      tex->sampler_index = 0;
      tex->sampler_dim = ms ? GLSL_SAMPLER_DIM_MS : GLSL_SAMPLER_DIM_2D;
      tex->coord_components = 2;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                        ms ? nir_f2i32(&b, coord) : coord);
      if (ms) {
         tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_ms_index,
                                           nir_load_sample_id(&b));
         tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(&b, 0));
      }
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);

      nir_def *value =
         surface < 8 ? &tex->def : nir_channel(&b, &tex->def, stencil ? 1 : 0);
      nir_store_output(&b, value, nir_imm_int(&b, 0), .base = tex_idx - 1,
                       .src_type = tex->dest_type,
                       .io_semantics.location =
                          surface < 8 ? FRAG_RESULT_DATA0 + surface :
                          stencil ? FRAG_RESULT_STENCIL : FRAG_RESULT_DEPTH,
                       .io_semantics.num_slots = 1,
                       .write_mask = nir_component_mask(value->num_components));
   }

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   for (unsigned i = 0; i < tex_idx; i++)
      BITSET_SET(b.shader->info.textures_used, i);

   struct panvk_physical_device *pdev = to_panvk_physical_device(dev->vk.physical);
   struct pan_compile_inputs inputs = {
      .gpu_id = pdev->kmod.dev->props.gpu_id,
      .gpu_variant = pdev->kmod.dev->props.gpu_variant,
      .is_blit = true,
      .no_idvs = true,
   };
   pan_preprocess_nir(b.shader, inputs.gpu_id);
   pan_postprocess_nir(b.shader, inputs.gpu_id);

   struct panvk_internal_shader *shader;
   VkResult result = panvk_v5_create_internal_shader(dev, b.shader, &inputs, &shader);
   ralloc_free(b.shader);
   if (result != VK_SUCCESS)
      return result;

   handle = (VkShaderEXT)vk_meta_cache_object(
      &dev->vk, &dev->meta, key, sizeof(*key), VK_OBJECT_TYPE_SHADER_EXT,
      (uint64_t)panvk_internal_shader_to_handle(shader));
   *out = panvk_internal_shader_from_handle(handle);
   return VK_SUCCESS;
}

static inline struct pan_fb_bbox
clamped_tiling_area(const struct pan_fb_layout *fb)
{
   const struct pan_fb_bbox fb_area =
      pan_fb_bbox_from_xywh(0, 0, fb->width_px, fb->height_px);
   return pan_fb_bbox_clamp(fb->tiling_area_px, fb_area);
}

static inline bool
v5_has_border(const struct pan_fb_layout *fb)
{
   const struct pan_fb_bbox t = clamped_tiling_area(fb);
   const struct pan_fb_bbox r = pan_fb_bbox_clamp(fb->render_area_px, t);
   return !pan_fb_bbox_equal(t, r);
}

static VkResult
emit_preload_rect(struct panvk_cmd_buffer *cmdbuf, const struct pan_fb_layout *fb,
                  const struct pan_fb_load *load, uint32_t mask, bool zs,
                  const struct pan_fb_bbox *scissor)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   const bool has_border = v5_has_border(fb);
   bool preload_z = zs && (load->z.in_bounds_load == PAN_FB_LOAD_IMAGE ||
                           (has_border && load->z.border_load == PAN_FB_LOAD_IMAGE));
   bool preload_s = zs && (load->s.in_bounds_load == PAN_FB_LOAD_IMAGE ||
                           (has_border && load->s.border_load == PAN_FB_LOAD_IMAGE));

   struct preload_key key = {
      .type = PANVK_META_OBJECT_KEY_V5_FB_PRELOAD_SHADER,
      .color_mask = mask,
      .samples = MAX2(fb->sample_count, 1),
      .aspects = (preload_z ? VK_IMAGE_ASPECT_DEPTH_BIT : 0) |
                 (preload_s ? VK_IMAGE_ASPECT_STENCIL_BIT : 0),
   };

   const struct pan_image_view *views[8];
   struct pan_image_view layer_views[8];
   unsigned tex_count = 0;

   if (zs) {
      if (preload_z && load->z.iview) {
         layer_views[tex_count] = *load->z.iview;
         layer_views[tex_count].dim = MALI_TEXTURE_DIMENSION_2D;
         layer_views[tex_count].last_layer = layer_views[tex_count].first_layer;
         views[tex_count] = &layer_views[tex_count];
         tex_count++;
      }
      if (preload_s && (load->s.iview || load->z.iview)) {
         layer_views[tex_count] = *(load->s.iview ?: load->z.iview);
         layer_views[tex_count].dim = MALI_TEXTURE_DIMENSION_2D;
         layer_views[tex_count].last_layer = layer_views[tex_count].first_layer;
         switch (layer_views[tex_count].format) {
         case PIPE_FORMAT_Z24_UNORM_S8_UINT:
            layer_views[tex_count].format = PIPE_FORMAT_X24S8_UINT;
            break;
         case PIPE_FORMAT_Z32_FLOAT_S8X24_UINT:
            layer_views[tex_count].format = PIPE_FORMAT_X32_S8X24_UINT;
            break;
         default:
            break;
         }
         views[tex_count] = &layer_views[tex_count];
         tex_count++;
      }
   } else {
      u_foreach_bit(rt, mask) {
         const struct pan_image_view *v = load->rts[rt].iview;
         if (!v)
            return VK_ERROR_FEATURE_NOT_PRESENT;
         enum pipe_format fmt = v->format;
         key.color_types[rt] = util_format_is_pure_uint(fmt) ? nir_type_uint32 :
                               util_format_is_pure_sint(fmt) ? nir_type_int32 :
                               nir_type_float32;
         layer_views[tex_count] = *v;
         layer_views[tex_count].dim = MALI_TEXTURE_DIMENSION_2D;
         layer_views[tex_count].last_layer = layer_views[tex_count].first_layer;
         views[tex_count] = &layer_views[tex_count];
         tex_count++;
      }
   }

   if (!tex_count)
      return VK_SUCCESS;

   struct panvk_internal_shader *shader;
   VkResult result = get_preload_shader(dev, &key, &shader);
   if (result != VK_SUCCESS)
      return result;
   if (shader->info.tls_size)
      return VK_ERROR_FEATURE_NOT_PRESENT;

   uint64_t blend_shaders[8] = {0};
   uint64_t legacy_blend_shader = 0;
   unsigned blend_regs = 0;
   u_foreach_bit(rt, mask) {
      enum pipe_format fmt = load->rts[rt].iview->format;
      if (pan_blendable_formats_v5[fmt].internal)
         continue;
      struct pan_blend_state blend = {.rt_count = fb->rt_count};
      blend.rts[rt].format = fmt;
      blend.rts[rt].nr_samples = MAX2(fb->sample_count, 1);
      blend.rts[rt].equation.color_mask = 0xf;
      unsigned regs;
      result = panvk_v5_get_blend_shader(dev, &blend, key.color_types[rt],
                                         nir_type_float32, rt,
                                         &blend_shaders[rt], &regs);
      if (result != VK_SUCCESS)
         return result;
      legacy_blend_shader = blend_shaders[rt];
      blend_regs = MAX2(blend_regs, regs);
   }

   unsigned rt_cnt = MAX2(fb->rt_count, 1);
   struct pan_ptr rsd = panvk_cmd_alloc_desc_aggregate(
      cmdbuf, PAN_DESC(RENDERER_STATE), PAN_DESC_ARRAY(rt_cnt, BLEND));
   struct pan_ptr sampler = panvk_cmd_alloc_desc(cmdbuf, SAMPLER);
   struct pan_ptr varying = panvk_cmd_alloc_desc(cmdbuf, ATTRIBUTE);
   struct pan_ptr buffers = panvk_cmd_alloc_desc(cmdbuf, ATTRIBUTE_BUFFER);
   struct pan_ptr viewport = panvk_cmd_alloc_desc(cmdbuf, VIEWPORT);
   struct pan_ptr coords = panvk_cmd_alloc_dev_mem(cmdbuf, desc, 64, 64);
   struct pan_ptr textures = panvk_cmd_alloc_dev_mem(
      cmdbuf, desc, tex_count * sizeof(uint64_t), sizeof(uint64_t));
   struct pan_ptr job = panvk_cmd_alloc_desc(cmdbuf, TILER_JOB);
   if (!rsd.cpu || !sampler.cpu || !varying.cpu || !buffers.cpu ||
       !viewport.cpu || !coords.cpu || !textures.cpu || !job.cpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   const float rect[] = {
      0, 0, 0, 1,
      (float)fb->width_px, 0, 0, 1,
      0, (float)fb->height_px, 0, 1,
      (float)fb->width_px, (float)fb->height_px, 0, 1
   };
   memcpy(coords.cpu, rect, sizeof(rect));

   pan_cast_and_pack(varying.cpu, ATTRIBUTE, cfg) {
      cfg.buffer_index = 0;
      cfg.offset_enable = true;
      cfg.format = GENX(pan_format_from_pipe_format)(PIPE_FORMAT_R32G32B32_FLOAT)->hw;
   }
   pan_cast_and_pack(buffers.cpu, ATTRIBUTE_BUFFER, cfg) {
      cfg.pointer = coords.gpu;
      cfg.stride = 4 * sizeof(float);
      cfg.size = sizeof(rect);
   }
   pan_cast_and_pack(sampler.cpu, SAMPLER, cfg) {
      cfg.seamless_cube_map = false;
      cfg.normalized_coordinates = false;
      cfg.minify_nearest = true;
      cfg.magnify_nearest = true;
   }
   pan_cast_and_pack(viewport.cpu, VIEWPORT, cfg) {
      cfg.scissor_minimum_x = scissor->min_x;
      cfg.scissor_minimum_y = scissor->min_y;
      cfg.scissor_maximum_x = scissor->max_x;
      cfg.scissor_maximum_y = scissor->max_y;
   }
   pan_cast_and_pack(rsd.cpu, RENDERER_STATE, cfg) {
      pan_shader_prepare_rsd(&shader->info,
                             panvk_priv_mem_dev_addr(shader->code_mem), &cfg);
      cfg.properties.work_register_count =
         MAX2(MAX2(shader->info.work_reg_count, 4), blend_regs);
      cfg.legacy_blend_shader = legacy_blend_shader;
      cfg.properties.force_early_z = !zs;
      cfg.multisample_misc.sample_mask = 0xffff;
      cfg.multisample_misc.depth_function = MALI_FUNC_ALWAYS;
      cfg.multisample_misc.multisample_enable = fb->sample_count > 1;
      cfg.multisample_misc.evaluate_per_sample = fb->sample_count > 1;
      cfg.multisample_misc.depth_write_mask = preload_z;
      cfg.stencil_mask_misc.alpha_test_compare_function = MALI_FUNC_ALWAYS;
      cfg.stencil_mask_misc.stencil_enable = preload_s;
      cfg.stencil_mask_misc.stencil_mask_front = 0xff;
      cfg.stencil_mask_misc.stencil_mask_back = 0xff;
      cfg.stencil_front.compare_function = MALI_FUNC_ALWAYS;
      cfg.stencil_front.stencil_fail = MALI_STENCIL_OP_REPLACE;
      cfg.stencil_front.depth_fail = MALI_STENCIL_OP_REPLACE;
      cfg.stencil_front.depth_pass = MALI_STENCIL_OP_REPLACE;
      cfg.stencil_front.mask = 0xff;
      cfg.stencil_back = cfg.stencil_front;
   }

   struct mali_blend_packed *blends =
      (struct mali_blend_packed *)((uint8_t *)rsd.cpu + pan_size(RENDERER_STATE));
   for (unsigned i = 0; i < rt_cnt; i++) {
      pan_pack(&blends[i], BLEND, cfg) {
         cfg.enable = (mask & BITFIELD_BIT(i)) != 0;
         cfg.round_to_fb_precision = true;
         cfg.srgb = cfg.enable && util_format_is_srgb(load->rts[i].iview->format);
         cfg.blend_shader = blend_shaders[i] != 0;
         if (blend_shaders[i]) {
            cfg.shader_pc = blend_shaders[i];
         } else {
            cfg.equation.rgb.a = MALI_BLEND_OPERAND_A_SRC;
            cfg.equation.rgb.b = MALI_BLEND_OPERAND_B_SRC;
            cfg.equation.rgb.c = MALI_BLEND_OPERAND_C_ZERO;
            cfg.equation.alpha = cfg.equation.rgb;
            cfg.equation.color_mask = 0xf;
         }
      }
   }

   for (unsigned idx = 0; idx < tex_count; idx++) {
      const struct pan_image_view *view = views[idx];
      size_t size = pan_size(TEXTURE) +
                    GENX(pan_texture_estimate_payload_size)(view);
      struct pan_ptr tex = panvk_cmd_alloc_dev_mem(
         cmdbuf, desc, size, pan_alignment(TEXTURE));
      if (!tex.cpu)
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
      struct pan_ptr surfaces = {
         .cpu = (uint8_t *)tex.cpu + pan_size(TEXTURE),
         .gpu = tex.gpu + pan_size(TEXTURE),
      };
      GENX(pan_sampled_texture_emit)(view, tex.cpu, &surfaces);
      ((uint64_t *)textures.cpu)[idx] = tex.gpu;
   }

   pan_section_pack(job.cpu, TILER_JOB, DRAW, cfg) {
      cfg.thread_storage = batch->tls.gpu;
      cfg.state = rsd.gpu;
      cfg.position = coords.gpu;
      cfg.viewport = viewport.gpu;
      cfg.varyings = varying.gpu;
      cfg.varying_buffers = buffers.gpu;
      cfg.textures = textures.gpu;
      cfg.samplers = sampler.gpu;
   }
   pan_section_pack(job.cpu, TILER_JOB, PRIMITIVE, cfg) {
      cfg.draw_mode = MALI_DRAW_MODE_TRIANGLE_STRIP;
      cfg.index_count = 4;
      cfg.job_task_split = 6;
   }
   pan_section_pack(job.cpu, TILER_JOB, PRIMITIVE_SIZE, cfg) {
      cfg.fixed_sized = 1.0f;
   }
   pan_pack_work_groups_compute(
      pan_section_ptr(job.cpu, TILER_JOB, INVOCATION),
      1, 4, 1, 1, 1, 1, true, false);
   util_dynarray_append(&batch->jobs, job.cpu);
   pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_TILER, false, false,
                  0, 0, &job, true);
   uint64_t sum = (uint64_t)batch->tiler.ctx.midgard.vertex_count + 4;
   batch->tiler.ctx.midgard.vertex_count =
      sum > UINT32_MAX ? UINT32_MAX : (uint32_t)sum;
   return VK_SUCCESS;
}

static VkResult
emit_preload_border_strips(struct panvk_cmd_buffer *cmdbuf,
                           const struct pan_fb_layout *fb,
                           const struct pan_fb_load *load,
                           uint32_t mask, bool is_zs)
{
   const struct pan_fb_bbox t = clamped_tiling_area(fb);
   const struct pan_fb_bbox r = pan_fb_bbox_clamp(fb->render_area_px, t);
   struct pan_fb_bbox strips[4];
   unsigned n = 0;

   if (r.min_y > t.min_y)
      strips[n++] = (struct pan_fb_bbox){ t.min_x, t.min_y, t.max_x, r.min_y - 1 };
   if (r.max_y < t.max_y)
      strips[n++] = (struct pan_fb_bbox){ t.min_x, r.max_y + 1, t.max_x, t.max_y };
   if (r.min_x > t.min_x)
      strips[n++] = (struct pan_fb_bbox){ t.min_x, r.min_y, r.min_x - 1, r.max_y };
   if (r.max_x < t.max_x)
      strips[n++] = (struct pan_fb_bbox){ r.max_x + 1, r.min_y, t.max_x, r.max_y };

   for (unsigned i = 0; i < n; i++) {
      VkResult res = emit_preload_rect(cmdbuf, fb, load, mask, is_zs, &strips[i]);
      if (res != VK_SUCCESS)
         return res;
   }
   return VK_SUCCESS;
}

VkResult
panvk_v5_cmd_get_frame_shaders(struct panvk_cmd_buffer *cmdbuf,
                               const struct pan_fb_layout *fb,
                               const struct pan_fb_load *load,
                               const struct pan_fb_resolve *resolve,
                               struct pan_fb_frame_shaders *fs_out)
{
   *fs_out = (struct pan_fb_frame_shaders){ .dcd_pointer = 0 };
   if (!load)
      return VK_SUCCESS;

   const bool has_border = v5_has_border(fb);
   uint32_t full_mask = 0;
   uint32_t border_mask = 0;
   for (unsigned rt = 0; rt < fb->rt_count; rt++) {
      if (!load->rts[rt].iview)
         continue;
      if (load->rts[rt].in_bounds_load == PAN_FB_LOAD_IMAGE)
         full_mask |= BITFIELD_BIT(rt);
      else if (has_border && load->rts[rt].border_load == PAN_FB_LOAD_IMAGE)
         border_mask |= BITFIELD_BIT(rt);
   }
   bool zs_full = (load->z.in_bounds_load == PAN_FB_LOAD_IMAGE && load->z.iview) ||
                  (load->s.in_bounds_load == PAN_FB_LOAD_IMAGE &&
                   (load->s.iview || load->z.iview));
   bool zs_border = has_border && !zs_full &&
                    ((load->z.border_load == PAN_FB_LOAD_IMAGE && load->z.iview) ||
                     (load->s.border_load == PAN_FB_LOAD_IMAGE &&
                      (load->s.iview || load->z.iview)));

   if (!full_mask && !border_mask && !zs_full && !zs_border)
      return VK_SUCCESS;

   VkResult result = panvk_v5_cmd_alloc_tls_desc(cmdbuf, true);
   if (result != VK_SUCCESS)
      return result;

   const struct pan_fb_bbox tiling_clamped = clamped_tiling_area(fb);
   /* Injection prepends jobs: insert color first so depth/stencil executes
    * before color and both execute before application tiler jobs. */
   if (full_mask) {
      result = emit_preload_rect(cmdbuf, fb, load, full_mask, false, &tiling_clamped);
      if (result != VK_SUCCESS)
         return result;
   }
   if (border_mask) {
      result = emit_preload_border_strips(cmdbuf, fb, load, border_mask, false);
      if (result != VK_SUCCESS)
         return result;
   }
   if (zs_full) {
      result = emit_preload_rect(cmdbuf, fb, load, 0, true, &tiling_clamped);
      if (result != VK_SUCCESS)
         return result;
   }
   if (zs_border) {
      result = emit_preload_border_strips(cmdbuf, fb, load, 0, true);
      if (result != VK_SUCCESS)
         return result;
   }
   return VK_SUCCESS;
}
