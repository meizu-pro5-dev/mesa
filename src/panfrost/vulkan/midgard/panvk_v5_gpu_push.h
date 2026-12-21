/* SPDX-License-Identifier: MIT */
/* GPU execution-time gather fallback for Midgard uniform registers (u0..u15)
 * when a promoted user UBO is GPU-written, unmapped, or in a reusable cmdbuf.
 */
#ifndef PANVK_V5_GPU_PUSH_H
#define PANVK_V5_GPU_PUSH_H

#include "compiler/nir/nir_builder.h"
#include "compiler/pan_compiler.h"
#include "pan_desc.h"
#include "pan_encoder.h"
#include "pan_jc.h"
#include "pan_shader.h"
#include "panvk_cmd_alloc.h"
#include "panvk_cmd_buffer.h"
#include "panvk_device.h"
#include "panvk_meta.h"
#include "panvk_physical_device.h"
#include "panvk_shader.h"

struct panvk_v5_push_gather_inputs {
   uint64_t src_ptrs;
   uint64_t dst_regs;
   uint32_t count;
   uint32_t pad[3];
};

static inline VkResult
panvk_v5_get_push_gather_shader(struct panvk_device *dev,
                                struct panvk_internal_shader **out)
{
   struct {
      enum panvk_meta_object_key_type type;
   } key = {
      PANVK_META_OBJECT_KEY_V5_PUSH_UBO_GATHER_SHADER,
   };
   VkShaderEXT handle = (VkShaderEXT)vk_meta_lookup_object(
      &dev->meta, VK_OBJECT_TYPE_SHADER_EXT, &key, sizeof(key));
   if (handle) {
      *out = panvk_internal_shader_from_handle(handle);
      return VK_SUCCESS;
   }

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, pan_get_nir_shader_compiler_options(5),
      "panvk-v5-push-ubo-gather");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.num_ubos = 1;

   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *count = nir_load_ubo(
      &b, 1, 32, nir_imm_int(&b, 0),
      nir_imm_int(&b, offsetof(struct panvk_v5_push_gather_inputs, count)),
      .align_mul = 4, .range = sizeof(struct panvk_v5_push_gather_inputs));

   nir_push_if(&b, nir_ult(&b, tid, count));
   nir_def *src_ptrs = nir_load_ubo(
      &b, 1, 64, nir_imm_int(&b, 0),
      nir_imm_int(&b, offsetof(struct panvk_v5_push_gather_inputs, src_ptrs)),
      .align_mul = 8, .range = sizeof(struct panvk_v5_push_gather_inputs));
   nir_def *ptr_addr = nir_iadd(&b, src_ptrs, nir_u2u64(&b, nir_imul_imm(&b, tid, 8)));
   nir_def *src_ptr = nir_load_global(&b, 1, 64, ptr_addr, .align_mul = 8);

   nir_push_if(&b, nir_ine_imm(&b, src_ptr, 0));
   nir_def *val = nir_load_global(&b, 1, 32, src_ptr, .align_mul = 4);
   nir_def *dst_regs = nir_load_ubo(
      &b, 1, 64, nir_imm_int(&b, 0),
      nir_imm_int(&b, offsetof(struct panvk_v5_push_gather_inputs, dst_regs)),
      .align_mul = 8, .range = sizeof(struct panvk_v5_push_gather_inputs));
   nir_def *dst_addr = nir_iadd(&b, dst_regs, nir_u2u64(&b, nir_imul_imm(&b, tid, 4)));
   nir_store_global(&b, val, dst_addr, .align_mul = 4, .write_mask = 1);
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, NULL);

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   struct panvk_physical_device *pdev = to_panvk_physical_device(dev->vk.physical);
   struct pan_compile_inputs inputs = {
      .gpu_id = pdev->kmod.dev->props.gpu_id,
      .gpu_variant = pdev->kmod.dev->props.gpu_variant,
   };
   pan_preprocess_nir(b.shader, inputs.gpu_id);
   pan_postprocess_nir(b.shader, inputs.gpu_id);

   struct panvk_internal_shader *shader;
   VkResult result = panvk_v5_create_internal_shader(dev, b.shader, &inputs, &shader);
   ralloc_free(b.shader);
   if (result != VK_SUCCESS)
      return result;

   handle = (VkShaderEXT)vk_meta_cache_object(
      &dev->vk, &dev->meta, &key, sizeof(key), VK_OBJECT_TYPE_SHADER_EXT,
      (uint64_t)panvk_internal_shader_to_handle(shader));
   *out = panvk_internal_shader_from_handle(handle);
   return VK_SUCCESS;
}

static inline VkResult
panvk_v5_emit_gpu_push_regs(struct panvk_cmd_buffer *cmd,
                            const uint64_t *word_gpu_ptrs,
                            uint64_t dst_regs_gpu,
                            uint32_t word_count,
                            unsigned *job_id_out)
{
   struct panvk_device *dev = to_panvk_device(cmd->vk.base.device);
   struct panvk_batch *batch = cmd->cur_batch;
   if (!batch || !word_count)
      return VK_SUCCESS;

   struct panvk_internal_shader *shader;
   VkResult result = panvk_v5_get_push_gather_shader(dev, &shader);
   if (result != VK_SUCCESS)
      return result;

   struct pan_ptr ptrs_mem =
      panvk_cmd_alloc_dev_mem(cmd, desc, word_count * sizeof(uint64_t), 16);
   struct pan_ptr data =
      panvk_cmd_alloc_dev_mem(cmd, desc, sizeof(struct panvk_v5_push_gather_inputs), 16);
   struct pan_ptr ubo = panvk_cmd_alloc_desc(cmd, UNIFORM_BUFFER);
   struct pan_ptr rsd = panvk_cmd_alloc_desc(cmd, RENDERER_STATE);
   struct pan_ptr job = panvk_cmd_alloc_desc(cmd, COMPUTE_JOB);
   if (!ptrs_mem.cpu || !data.cpu || !ubo.cpu || !rsd.cpu || !job.cpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   memcpy(ptrs_mem.cpu, word_gpu_ptrs, word_count * sizeof(uint64_t));
   struct panvk_v5_push_gather_inputs inputs = {
      .src_ptrs = ptrs_mem.gpu,
      .dst_regs = dst_regs_gpu,
      .count = word_count,
   };
   memcpy(data.cpu, &inputs, sizeof(inputs));

   pan_cast_and_pack(ubo.cpu, UNIFORM_BUFFER, cfg) {
      cfg.pointer = data.gpu;
      cfg.entries = DIV_ROUND_UP(sizeof(inputs), 16);
   }
   pan_cast_and_pack(rsd.cpu, RENDERER_STATE, cfg) {
      pan_shader_prepare_rsd(&shader->info,
                             panvk_priv_mem_dev_addr(shader->code_mem), &cfg);
   }
   pan_pack_work_groups_compute(pan_section_ptr(job.cpu, COMPUTE_JOB, INVOCATION),
                                DIV_ROUND_UP(word_count, 64), 1, 1,
                                64, 1, 1, false, false);
   pan_section_pack(job.cpu, COMPUTE_JOB, PARAMETERS, cfg) {
      cfg.job_task_split = 7;
   }
   pan_section_pack(job.cpu, COMPUTE_JOB, DRAW, cfg) {
      cfg.state = rsd.gpu;
      cfg.uniform_buffers = ubo.gpu;
      cfg.thread_storage = batch->tls.gpu;
   }

   util_dynarray_append(&batch->jobs, job.cpu);
   batch->v5_sync_prev_frag = true;
   unsigned jid = pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_COMPUTE,
                                 false, false, 0, 0, &job, false);
   batch->tlsinfo.tls.size = MAX2(batch->tlsinfo.tls.size, shader->info.tls_size);
   if (job_id_out)
      *job_id_out = jid;
   return VK_SUCCESS;
}

#endif
