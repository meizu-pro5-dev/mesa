/*
 * Copyright (C) 2020-2026 Collabora Ltd. / Ame Midgard bring-up / m86 panvk-v5
 * SPDX-License-Identifier: MIT
 */

#include <string.h>

#include "genxml/gen_macros.h"

#include "compiler/nir/nir_builder.h"
#include "compiler/pan_compiler.h"
#include "compiler/pan_nir.h"
#include "pan_blend.h"
#include "pan_format.h"
#include "pan_shader.h"

#include "panvk_blend.h"
#include "panvk_cmd_buffer.h"
#include "panvk_device.h"
#include "panvk_meta.h"
#include "panvk_physical_device.h"
#include "panvk_shader.h"

#include "util/blend.h"
#include "vk_blend.h"
#include "vk_format.h"
#include "vk_graphics_state.h"

struct blend_key {
   enum panvk_meta_object_key_type type;
   enum pipe_format format;
   unsigned rt, nr_samples;
   nir_alu_type src0_type, src1_type;
   bool logicop_enable, alpha_to_one;
   enum pipe_logicop logicop_func;
   struct pan_blend_equation equation;
   float constants[4];
};

static bool
inline_constants(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_blend_const_color_rgba)
      return false;
   const float *constants = data;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def,
                   nir_imm_vec4(b, constants[0], constants[1],
                                constants[2], constants[3]));
   return true;
}

VkResult
panvk_v5_get_blend_shader(struct panvk_device *dev,
                          const struct pan_blend_state *state,
                          nir_alu_type src0_type, nir_alu_type src1_type,
                          unsigned rt, uint64_t *address, unsigned *work_regs)
{
   struct blend_key key = {
      .type = PANVK_META_OBJECT_KEY_BLEND_SHADER,
      .format = state->rts[rt].format,
      .rt = rt,
      .src0_type = src0_type,
      .src1_type = src1_type,
      .nr_samples = state->rts[rt].nr_samples,
      .logicop_enable = state->logicop_enable,
      .alpha_to_one = state->alpha_to_one,
      .logicop_func = state->logicop_func,
      .equation = state->rts[rt].equation,
   };
   memcpy(key.constants, state->constants, sizeof(key.constants));

   VkShaderEXT handle = (VkShaderEXT)vk_meta_lookup_object(
      &dev->meta, VK_OBJECT_TYPE_SHADER_EXT, &key, sizeof(key));
   struct panvk_internal_shader *shader;
   if (handle != VK_NULL_HANDLE)
      goto out;

   nir_shader *nir = GENX(pan_blend_create_shader)(state, src0_type, src1_type, rt);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, inline_constants,
            nir_metadata_control_flow, (void *)state->constants);

   struct panvk_physical_device *pdev = to_panvk_physical_device(dev->vk.physical);
   struct pan_compile_inputs inputs = {
      .gpu_id = pdev->kmod.dev->props.gpu_id,
      .gpu_variant = pdev->kmod.dev->props.gpu_variant,
      .is_blend = true,
   };
   pan_preprocess_nir(nir, inputs.gpu_id);
   pan_postprocess_nir(nir, inputs.gpu_id);

   enum pipe_format formats[8] = {0};
   formats[rt] = GENX(pan_blend_shader_fmt)(key.format);
   NIR_PASS(_, nir, pan_nir_lower_framebuffer, formats,
            pan_raw_format_mask_midgard(formats), MAX2(key.nr_samples, 1),
            (inputs.gpu_id >> 16) < 0x700);

   VkResult result = panvk_v5_create_internal_shader(dev, nir, &inputs, &shader);
   ralloc_free(nir);
   if (result != VK_SUCCESS)
      return result;

   handle = (VkShaderEXT)vk_meta_cache_object(
      &dev->vk, &dev->meta, &key, sizeof(key), VK_OBJECT_TYPE_SHADER_EXT,
      (uint64_t)panvk_internal_shader_to_handle(shader));
out:
   shader = panvk_internal_shader_from_handle(handle);
   *address = panvk_priv_mem_dev_addr(shader->code_mem) |
              shader->info.midgard.first_tag;
   *work_regs = MAX2(shader->info.work_reg_count, 8);
   return VK_SUCCESS;
}

VkResult
panvk_v5_blend_emit_descs(struct panvk_cmd_buffer *cmdbuf,
                          struct mali_blend_packed *bds)
{
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   const struct vk_dynamic_graphics_state *dyns =
      &cmdbuf->vk.dynamic_graphics_state;
   const struct vk_color_blend_state *cb = &dyns->cb;
   const struct panvk_shader_variant *fs =
      panvk_shader_only_variant(cmdbuf->state.gfx.fs.shader);
   const struct pan_shader_info *info = fs ? &fs->info : NULL;
   const struct panvk_rendering_state *render = &cmdbuf->state.gfx.render;
   const VkFormat *formats = render->color_attachments.fmts;
   const uint8_t *samples = render->color_attachments.samples;
   struct panvk_blend_info *out = &cmdbuf->state.gfx.cb.info;

   struct pan_blend_state state = {
      .rt_count = cb->attachment_count,
      .alpha_to_one = dyns->ms.alpha_to_one_enable,
      .logicop_enable = cb->logic_op_enable,
      .logicop_func = vk_logic_op_to_pipe(cb->logic_op),
   };
   memcpy(state.constants, cb->blend_constants, sizeof(state.constants));
   memset(out, 0, sizeof(*out));

   unsigned bd_count = MAX2(render->fb.layout.rt_count, 1);
   for (unsigned i = 0; i < bd_count; i++) {
      const struct vk_color_blend_attachment_state *att = &cb->attachments[i];
      struct pan_blend_rt_state *rt = &state.rts[i];
      bool enabled = i < cb->attachment_count &&
                     formats[i] != VK_FORMAT_UNDEFINED &&
                     (cb->color_write_enables & BITFIELD_BIT(i)) &&
                     att->write_mask &&
                     !(state.logicop_enable &&
                       state.logicop_func == PIPE_LOGICOP_NOOP);
      uint64_t shader = 0;
      float constant = 0;
      bool reads_dest = false;

      if (enabled) {
         rt->format = vk_format_to_pipe_format(formats[i]);
         rt->nr_samples = MAX2(samples[i], 1);
         rt->equation = (struct pan_blend_equation){
            .blend_enable = att->blend_enable,
            .is_float = util_format_is_float(rt->format),
            .color_mask = att->write_mask,
            .rgb_func = vk_blend_op_to_pipe(att->color_blend_op),
            .rgb_src_factor = vk_blend_factor_to_pipe(att->src_color_blend_factor),
            .rgb_dst_factor = vk_blend_factor_to_pipe(att->dst_color_blend_factor),
            .alpha_func = vk_blend_op_to_pipe(att->alpha_blend_op),
            .alpha_src_factor = vk_blend_factor_to_pipe(att->src_alpha_blend_factor),
            .alpha_dst_factor = vk_blend_factor_to_pipe(att->dst_alpha_blend_factor),
         };
         if (rt->equation.rgb_func == PIPE_BLEND_MIN ||
             rt->equation.rgb_func == PIPE_BLEND_MAX) {
            rt->equation.rgb_src_factor = PIPE_BLENDFACTOR_ONE;
            rt->equation.rgb_dst_factor = PIPE_BLENDFACTOR_ONE;
         }
         if (rt->equation.alpha_func == PIPE_BLEND_MIN ||
             rt->equation.alpha_func == PIPE_BLEND_MAX) {
            rt->equation.alpha_src_factor = PIPE_BLENDFACTOR_ONE;
            rt->equation.alpha_dst_factor = PIPE_BLENDFACTOR_ONE;
         }
         if (!util_format_has_alpha(rt->format)) {
            rt->equation.rgb_src_factor =
               util_blend_dst_alpha_to_one(rt->equation.rgb_src_factor);
            rt->equation.rgb_dst_factor =
               util_blend_dst_alpha_to_one(rt->equation.rgb_dst_factor);
            rt->equation.alpha_src_factor =
               util_blend_dst_alpha_to_one(rt->equation.alpha_src_factor);
            rt->equation.alpha_dst_factor =
               util_blend_dst_alpha_to_one(rt->equation.alpha_dst_factor);
         }
         unsigned constants = pan_blend_constant_mask(rt->equation);
         bool use_shader =
            state.logicop_enable || state.alpha_to_one ||
            !pan_blendable_formats_v5[rt->format].internal ||
            !pan_blend_can_fixed_function(5, rt->equation, false) ||
            !pan_blend_is_homogenous_constant(constants, state.constants);
         reads_dest = state.logicop_enable || pan_blend_reads_dest(rt->equation);
         if (use_shader) {
            unsigned regs;
            nir_alu_type src0_type =
               (info && info->midgard.color_types[i]) ? info->midgard.color_types[i]
                                                      : nir_type_float32;
            nir_alu_type src1_type =
               (info && info->midgard.color_src1_type) ? info->midgard.color_src1_type
                                                       : nir_type_float32;
            VkResult result = panvk_v5_get_blend_shader(
               dev, &state, src0_type, src1_type, i, &shader, &regs);
            if (result != VK_SUCCESS)
               return result;
            out->needs_shader = true;
            out->legacy_shader = shader;
            out->work_reg_count = MAX2(out->work_reg_count, regs);
         } else if (constants) {
            constant = CLAMP(state.constants[ffs(constants) - 1], 0.0f, 1.0f);
         }
         out->any_dest_read |= reads_dest;
      }

      pan_pack(&bds[i], BLEND, cfg) {
         cfg.enable = enabled;
         cfg.srgb = enabled && util_format_is_srgb(rt->format);
         cfg.round_to_fb_precision = true;
         cfg.alpha_to_one = state.alpha_to_one;
         cfg.load_destination = reads_dest;
         cfg.blend_shader = shader != 0;
         if (shader) {
            cfg.shader_pc = shader;
         } else {
            cfg.blend_constant = constant;
            if (enabled)
               pan_blend_to_fixed_function_equation(rt->equation, &cfg.equation);
         }
      }
   }

   return VK_SUCCESS;
}
