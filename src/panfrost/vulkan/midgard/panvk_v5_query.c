/*
 * Copyright (C) 2024-2026 Collabora Ltd. / Ame Midgard bring-up / m86 panvk-v5
 * SPDX-License-Identifier: MIT
 */

#include <string.h>

#include "genxml/gen_macros.h"

#include "compiler/nir/nir_builder.h"
#include "compiler/pan_compiler.h"
#include "pan_encoder.h"
#include "pan_jc.h"
#include "pan_props.h"
#include "pan_shader.h"
#include "util/os_time.h"

#include "panvk_buffer.h"
#include "panvk_cmd_alloc.h"
#include "panvk_cmd_buffer.h"
#include "panvk_device.h"
#include "panvk_entrypoints.h"
#include "panvk_meta.h"
#include "panvk_physical_device.h"
#include "panvk_query_pool.h"
#include "panvk_shader.h"

enum v5_query_op { V5_QUERY_RESET, V5_QUERY_AVAILABLE, V5_QUERY_COPY };

struct v5_query_inputs {
   uint64_t source, destination, destination_stride;
   uint32_t count, source_stride, core_count, pad;
};

static nir_def *
v5_query_input(nir_builder *b, unsigned offset, unsigned bits)
{
   return nir_load_ubo(b, 1, bits, nir_imm_int(b, 0), nir_imm_int(b, offset),
                       .align_mul = 4, .range = sizeof(struct v5_query_inputs));
}

static VkResult
v5_query_shader(struct panvk_device *dev, enum v5_query_op op,
                VkQueryResultFlags flags, struct panvk_internal_shader **out)
{
   const uint32_t key[3] = {PANVK_META_OBJECT_KEY_V5_QUERY_SHADER, op, flags};
   VkShaderEXT handle = (VkShaderEXT)vk_meta_lookup_object(
      &dev->meta, VK_OBJECT_TYPE_SHADER_EXT, key, sizeof(key));
   if (handle) {
      *out = panvk_internal_shader_from_handle(handle);
      return VK_SUCCESS;
   }

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, pan_get_nir_shader_compiler_options(5),
      "panvk-v5-query-%u-%x", op, flags);
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.num_ubos = 1;

#define INPUT(field, bits) \
   v5_query_input(&b, offsetof(struct v5_query_inputs, field), bits)
   nir_def *id = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_push_if(&b, nir_ult(&b, id, INPUT(count, 32)));
   nir_def *stride = INPUT(source_stride, 32);
   nir_def *source = nir_iadd(&b, INPUT(source, 64),
                              nir_u2u64(&b, nir_imul(&b, id, stride)));

   if (op == V5_QUERY_AVAILABLE) {
      nir_store_global(&b, nir_imm_ivec2(&b, 1, 0), source,
                       .align_mul = 8, .write_mask = 3);
   } else if (op == V5_QUERY_RESET) {
      nir_variable *offset_var =
         nir_local_variable_create(b.impl, glsl_uint_type(), "offset");
      nir_store_var(&b, offset_var, nir_imm_int(&b, 0), 1);
      nir_push_loop(&b);
      nir_def *offset = nir_load_var(&b, offset_var);
      nir_break_if(&b, nir_uge(&b, offset, stride));
      nir_store_global(&b, nir_imm_ivec4(&b, 0, 0, 0, 0),
                       nir_iadd(&b, source, nir_u2u64(&b, offset)),
                       .align_mul = 16, .write_mask = 15);
      nir_store_var(&b, offset_var, nir_iadd_imm(&b, offset, 16), 1);
      nir_pop_loop(&b, NULL);
   } else {
      nir_def *availability_address =
         nir_iadd(&b, source, nir_u2u64(&b, nir_iadd_imm(&b, stride, -8)));
      nir_def *available;
      if (flags & VK_QUERY_RESULT_WAIT_BIT) {
         nir_variable *av =
            nir_local_variable_create(b.impl, glsl_uint_type(), "available");
         nir_push_loop(&b);
         nir_def *read = nir_load_global(&b, 1, 32, availability_address,
                                         .align_mul = 8, .access = ACCESS_VOLATILE);
         nir_store_var(&b, av, read, 1);
         nir_break_if(&b, nir_ine_imm(&b, read, 0));
         nir_pop_loop(&b, NULL);
         available = nir_load_var(&b, av);
      } else {
         available = nir_load_global(&b, 1, 32, availability_address, .align_mul = 8);
      }

      nir_def *destination = nir_iadd(&b, INPUT(destination, 64),
         nir_imul(&b, nir_u2u64(&b, id), INPUT(destination_stride, 64)));
      unsigned width = (flags & VK_QUERY_RESULT_64_BIT) ? 8 : 4;

      nir_push_if(&b, (flags & VK_QUERY_RESULT_PARTIAL_BIT)
                         ? nir_imm_true(&b)
                         : nir_ine_imm(&b, available, 0));
      nir_variable *core = nir_local_variable_create(b.impl, glsl_uint_type(), "core");
      nir_variable *acc = nir_local_variable_create(b.impl, glsl_uint_type(), "result");
      nir_store_var(&b, core, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, acc, nir_imm_int(&b, 0), 1);
      nir_push_loop(&b);
      nir_def *c = nir_load_var(&b, core);
      nir_break_if(&b, nir_uge(&b, c, INPUT(core_count, 32)));
      nir_def *counter = nir_load_global(&b, 2, 32,
         nir_iadd(&b, source, nir_u2u64(&b, nir_imul_imm(&b, c, 8))),
         .align_mul = 8);
      nir_store_var(&b, acc,
         nir_ior(&b, nir_load_var(&b, acc),
                 nir_ior(&b, nir_channel(&b, counter, 0), nir_channel(&b, counter, 1))), 1);
      nir_store_var(&b, core, nir_iadd_imm(&b, c, 1), 1);
      nir_pop_loop(&b, NULL);
      nir_def *result = nir_b2i32(&b, nir_ine_imm(&b, nir_load_var(&b, acc), 0));
      nir_store_global(&b,
         width == 8 ? nir_vec2(&b, result, nir_imm_int(&b, 0)) : result,
         destination, .align_mul = 4, .write_mask = width == 8 ? 3 : 1);
      nir_pop_if(&b, NULL);

      if (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) {
         nir_store_global(&b,
            width == 8 ? nir_vec2(&b, available, nir_imm_int(&b, 0)) : available,
            nir_iadd_imm(&b, destination, width),
            .align_mul = 4, .write_mask = width == 8 ? 3 : 1);
      }
   }
   nir_pop_if(&b, NULL);
#undef INPUT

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
      &dev->vk, &dev->meta, key, sizeof(key), VK_OBJECT_TYPE_SHADER_EXT,
      (uint64_t)panvk_internal_shader_to_handle(shader));
   *out = panvk_internal_shader_from_handle(handle);
   return VK_SUCCESS;
}

static void
v5_query_job(struct panvk_cmd_buffer *cmd, enum v5_query_op op,
             VkQueryResultFlags flags, const struct v5_query_inputs *inputs)
{
   if (!inputs->count)
      return;
   struct panvk_device *dev = to_panvk_device(cmd->vk.base.device);
   struct panvk_internal_shader *shader;
   VkResult result = v5_query_shader(dev, op, flags, &shader);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   bool had_batch = cmd->cur_batch != NULL;
   if (had_batch)
      panvk_v5_cmd_close_batch(cmd);
   struct panvk_batch *batch = panvk_v5_cmd_open_batch(cmd);
   if (!batch)
      return;
   result = panvk_v5_cmd_alloc_tls_desc(cmd, false);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   struct pan_ptr data = panvk_cmd_alloc_dev_mem(cmd, desc, sizeof(*inputs), 16);
   struct pan_ptr ubo = panvk_cmd_alloc_desc(cmd, UNIFORM_BUFFER);
   struct pan_ptr rsd = panvk_cmd_alloc_desc(cmd, RENDERER_STATE);
   struct pan_ptr job = panvk_cmd_alloc_desc(cmd, COMPUTE_JOB);
   if (!data.cpu || !ubo.cpu || !rsd.cpu || !job.cpu)
      return;

   memcpy(data.cpu, inputs, sizeof(*inputs));
   pan_cast_and_pack(ubo.cpu, UNIFORM_BUFFER, cfg) {
      cfg.pointer = data.gpu;
      cfg.entries = DIV_ROUND_UP(sizeof(*inputs), 16);
   }
   pan_cast_and_pack(rsd.cpu, RENDERER_STATE, cfg) {
      pan_shader_prepare_rsd(&shader->info,
                             panvk_priv_mem_dev_addr(shader->code_mem), &cfg);
   }
   pan_pack_work_groups_compute(pan_section_ptr(job.cpu, COMPUTE_JOB, INVOCATION),
      DIV_ROUND_UP(inputs->count, 64), 1, 1, 64, 1, 1, false, false);
   pan_section_pack(job.cpu, COMPUTE_JOB, PARAMETERS, cfg) {
      cfg.job_task_split = 9;
   }
   pan_section_pack(job.cpu, COMPUTE_JOB, DRAW, cfg) {
      cfg.state = rsd.gpu;
      cfg.uniform_buffers = ubo.gpu;
      cfg.thread_storage = batch->tls.gpu;
   }
   util_dynarray_append(&batch->jobs, job.cpu);
   pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_COMPUTE, true, false, 0, 0, &job, false);
   batch->tlsinfo.tls.size = shader->info.tls_size;
   panvk_v5_cmd_close_batch(cmd);
   if (had_batch)
      panvk_v5_cmd_open_batch(cmd);
}

VKAPI_ATTR VkResult VKAPI_CALL
panvk_v5_CreateQueryPool(VkDevice device, const VkQueryPoolCreateInfo *info,
                         const VkAllocationCallbacks *alloc, VkQueryPool *out)
{
   VK_FROM_HANDLE(panvk_device, dev, device);
   if (info->queryType != VK_QUERY_TYPE_OCCLUSION &&
       info->queryType != VK_QUERY_TYPE_TIMESTAMP)
      return VK_ERROR_FEATURE_NOT_PRESENT;

   struct panvk_query_pool *pool =
      vk_query_pool_create(&dev->vk, info, alloc, sizeof(*pool));
   if (!pool)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   struct panvk_physical_device *pdev = to_panvk_physical_device(dev->vk.physical);
   unsigned core_count = 0;
   pan_query_core_count(&pdev->kmod.dev->props, &core_count);
   pool->reports_per_query = core_count;
   pool->query_stride = ALIGN_POT(core_count * 8 + 8, 64);

   struct panvk_pool_alloc_info alloc_info = {
      .size = (uint64_t)info->queryCount * pool->query_stride,
      .alignment = 64,
   };
   pool->mem = panvk_pool_alloc_mem(&dev->mempools.rw, alloc_info);
   if (!panvk_priv_mem_check_alloc(pool->mem)) {
      vk_query_pool_destroy(&dev->vk, alloc, &pool->vk);
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }
   memset(panvk_priv_mem_host_addr(pool->mem), 0, alloc_info.size);
   *out = panvk_query_pool_to_handle(pool);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
panvk_v5_DestroyQueryPool(VkDevice device, VkQueryPool handle,
                          const VkAllocationCallbacks *alloc)
{
   VK_FROM_HANDLE(panvk_device, dev, device);
   VK_FROM_HANDLE(panvk_query_pool, pool, handle);
   if (!pool)
      return;
   panvk_pool_free_mem(&pool->mem);
   vk_query_pool_destroy(&dev->vk, alloc, &pool->vk);
}

VKAPI_ATTR void VKAPI_CALL
panvk_v5_ResetQueryPool(VkDevice device, VkQueryPool handle,
                        uint32_t first, uint32_t count)
{
   VK_FROM_HANDLE(panvk_query_pool, pool, handle);
   uint8_t *base = panvk_priv_mem_host_addr(pool->mem);
   memset(base + (uint64_t)first * pool->query_stride, 0,
          (size_t)count * pool->query_stride);
}

VKAPI_ATTR VkResult VKAPI_CALL
panvk_v5_GetQueryPoolResults(VkDevice device, VkQueryPool handle,
                             uint32_t first, uint32_t count,
                             size_t data_size, void *data,
                             VkDeviceSize stride, VkQueryResultFlags flags)
{
   VK_FROM_HANDLE(panvk_device, dev, device);
   VK_FROM_HANDLE(panvk_query_pool, pool, handle);
   VkResult status = VK_SUCCESS;
   unsigned width = (flags & VK_QUERY_RESULT_64_BIT) ? 8 : 4;
   unsigned bytes = width * ((flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) ? 2 : 1);
   const uint8_t *base = panvk_priv_mem_host_addr(pool->mem);

   for (uint32_t q = 0; q < count; q++) {
      if (bytes > data_size || (uint64_t)q * stride > data_size - bytes)
         return VK_NOT_READY;
      const volatile uint64_t *slot =
         (const volatile uint64_t *)(base + (uint64_t)(first + q) * pool->query_stride);
      uint64_t available;
      while (!(available = slot[pool->query_stride / 8 - 1]) &&
             (flags & VK_QUERY_RESULT_WAIT_BIT)) {
         VkResult result = vk_device_check_status(&dev->vk);
         if (result != VK_SUCCESS)
            return result;
         os_time_sleep(1000);
      }
      uint64_t result = 0;
      for (uint32_t core = 0; core < pool->reports_per_query; core++)
         result |= slot[core];
      result = !!result;
      uint8_t *destination = (uint8_t *)data + (uint64_t)q * stride;
      if (available || (flags & VK_QUERY_RESULT_PARTIAL_BIT))
         memcpy(destination, &result, width);
      if (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT)
         memcpy(destination + width, &available, width);
      if (!available)
         status = VK_NOT_READY;
   }
   return status;
}

VKAPI_ATTR void VKAPI_CALL
panvk_v5_CmdResetQueryPool(VkCommandBuffer command, VkQueryPool handle,
                           uint32_t first, uint32_t count)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmd, command);
   VK_FROM_HANDLE(panvk_query_pool, pool, handle);
   const struct v5_query_inputs inputs = {
      .source = panvk_priv_mem_dev_addr(pool->mem) + (uint64_t)first * pool->query_stride,
      .count = count,
      .source_stride = pool->query_stride,
   };
   v5_query_job(cmd, V5_QUERY_RESET, 0, &inputs);
}

VKAPI_ATTR void VKAPI_CALL
panvk_v5_CmdBeginQueryIndexedEXT(VkCommandBuffer command, VkQueryPool handle,
                                 uint32_t query, VkQueryControlFlags flags,
                                 uint32_t index)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmd, command);
   VK_FROM_HANDLE(panvk_query_pool, pool, handle);
   cmd->state.gfx.occlusion_query.mode = MALI_OCCLUSION_MODE_PREDICATE;
   cmd->state.gfx.occlusion_query.ptr =
      panvk_priv_mem_dev_addr(pool->mem) + (uint64_t)query * pool->query_stride;
   gfx_state_set_dirty(cmd, OQ);
}

VKAPI_ATTR void VKAPI_CALL
panvk_v5_CmdEndQueryIndexedEXT(VkCommandBuffer command, VkQueryPool handle,
                               uint32_t query, uint32_t index)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmd, command);
   VK_FROM_HANDLE(panvk_query_pool, pool, handle);
   cmd->state.gfx.occlusion_query.mode = MALI_OCCLUSION_MODE_DISABLED;
   cmd->state.gfx.occlusion_query.ptr = 0;
   gfx_state_set_dirty(cmd, OQ);
   const struct v5_query_inputs inputs = {
      .source = panvk_priv_mem_dev_addr(pool->mem) +
                (uint64_t)(query + 1) * pool->query_stride - 8,
      .count = 1,
      .source_stride = pool->query_stride,
   };
   v5_query_job(cmd, V5_QUERY_AVAILABLE, 0, &inputs);
}

VKAPI_ATTR void VKAPI_CALL
panvk_v5_CmdCopyQueryPoolResults(VkCommandBuffer command, VkQueryPool handle,
                                 uint32_t first, uint32_t count,
                                 VkBuffer buffer, VkDeviceSize offset,
                                 VkDeviceSize stride, VkQueryResultFlags flags)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmd, command);
   VK_FROM_HANDLE(panvk_query_pool, pool, handle);
   VK_FROM_HANDLE(panvk_buffer, destination, buffer);
   const struct v5_query_inputs inputs = {
      .source = panvk_priv_mem_dev_addr(pool->mem) + (uint64_t)first * pool->query_stride,
      .destination = panvk_buffer_gpu_ptr(destination, offset),
      .destination_stride = stride,
      .count = count,
      .source_stride = pool->query_stride,
      .core_count = pool->reports_per_query,
   };
   v5_query_job(cmd, V5_QUERY_COPY, flags, &inputs);
}

VKAPI_ATTR void VKAPI_CALL
panvk_v5_CmdWriteTimestamp2(VkCommandBuffer command,
                            VkPipelineStageFlags2 stage,
                            VkQueryPool handle, uint32_t query)
{
   /* Timestamps not supported on Midgard JM; mark available with 0. */
   VK_FROM_HANDLE(panvk_cmd_buffer, cmd, command);
   VK_FROM_HANDLE(panvk_query_pool, pool, handle);
   const struct v5_query_inputs inputs = {
      .source = panvk_priv_mem_dev_addr(pool->mem) +
                (uint64_t)(query + 1) * pool->query_stride - 8,
      .count = 1,
      .source_stride = pool->query_stride,
   };
   v5_query_job(cmd, V5_QUERY_AVAILABLE, 0, &inputs);
}
