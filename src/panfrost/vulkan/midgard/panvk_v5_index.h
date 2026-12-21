/* SPDX-License-Identifier: MIT */
/* Optimized GPU expansion of indexed vertex streams for Midgard v5 (Mesa 26.1). */
#include "compiler/nir/nir_builder.h"
#include "compiler/pan_compiler.h"
#include "panvk_meta.h"

struct panvk_index_record {
   uint64_t source, destination;
   uint32_t source_stride, destination_stride, size, source_size;
};

struct panvk_index_inputs {
   uint64_t indices, expanded_indices, vertex_ids;
   uint32_t count, vertex_offset, record_count, pad;
   struct panvk_index_record records[16];
};

static nir_def *
v5_index_input(nir_builder *b, unsigned offset, unsigned bits)
{
   return nir_load_ubo(b, 1, bits, nir_imm_int(b, 0), nir_imm_int(b, offset),
                       .align_mul = 4, .range = sizeof(struct panvk_index_inputs));
}

static VkResult
panvk_v5_index_shader(struct panvk_device *dev, unsigned index_size,
                      bool restart, bool need_vertex_ids, bool word32,
                      struct panvk_internal_shader **out)
{
   struct {
      enum panvk_meta_object_key_type type;
      unsigned index_size;
      unsigned flags;
   } key = {
      PANVK_META_OBJECT_KEY_V5_INDEX_GATHER_SHADER,
      index_size,
      (restart ? 1u : 0u) | (need_vertex_ids ? 2u : 0u) | (word32 ? 4u : 0u),
   };
   VkShaderEXT handle = (VkShaderEXT)vk_meta_lookup_object(
      &dev->meta, VK_OBJECT_TYPE_SHADER_EXT, &key, sizeof(key));
   if (handle) {
      *out = panvk_internal_shader_from_handle(handle);
      return VK_SUCCESS;
   }

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, pan_get_nir_shader_compiler_options(5),
      "panvk-index-expand-%u-%u", index_size, key.flags);
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.num_ubos = 1;

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *position = nir_channel(&b, gid, 0);
   nir_def *record = nir_channel(&b, gid, 1);

#define INDEX_INPUT(field, bits) \
   v5_index_input(&b, offsetof(struct panvk_index_inputs, field), bits)
   nir_push_if(&b, nir_ult(&b, position, INDEX_INPUT(count, 32)));
   nir_def *address = nir_iadd(&b, INDEX_INPUT(indices, 64),
      nir_u2u64(&b, nir_imul_imm(&b, position, index_size)));
   nir_def *index = nir_u2u32(&b,
      nir_load_global(&b, 1, index_size * 8, address, .align_mul = index_size));
   nir_def *is_restart = restart
      ? nir_ieq_imm(&b, index, index_size == 4 ? UINT32_MAX : (1u << (index_size * 8)) - 1)
      : nir_imm_false(&b);
   nir_def *vertex = nir_iadd(&b, index, INDEX_INPUT(vertex_offset, 32));
   vertex = nir_bcsel(&b, is_restart, nir_imm_int(&b, 0), vertex);

   if (need_vertex_ids || restart) {
      nir_def *word_offset = nir_u2u64(&b, nir_imul_imm(&b, position, 4));
      nir_push_if(&b, nir_ieq_imm(&b, record, 0));
      if (need_vertex_ids) {
         nir_store_global(&b, vertex,
                          nir_iadd(&b, INDEX_INPUT(vertex_ids, 64), word_offset),
                          .align_mul = 4, .write_mask = 1);
      }
      if (restart) {
         nir_store_global(&b,
                          nir_bcsel(&b, is_restart, nir_imm_int(&b, UINT32_MAX), position),
                          nir_iadd(&b, INDEX_INPUT(expanded_indices, 64), word_offset),
                          .align_mul = 4, .write_mask = 1);
      }
      nir_pop_if(&b, NULL);
   }

   nir_push_if(&b, nir_ult(&b, record, INDEX_INPUT(record_count, 32)));
   nir_def *record_offset = nir_iadd_imm(&b,
      nir_imul_imm(&b, record, sizeof(struct panvk_index_record)),
      offsetof(struct panvk_index_inputs, records));
#define RECORD_INPUT(field, bits) nir_load_ubo(&b, 1, bits, nir_imm_int(&b, 0), \
      nir_iadd_imm(&b, record_offset, offsetof(struct panvk_index_record, field)), \
      .align_mul = 4, .range = sizeof(struct panvk_index_inputs))
   nir_def *source_offset = nir_imul(&b, nir_u2u64(&b, vertex),
      nir_u2u64(&b, RECORD_INPUT(source_stride, 32)));
   nir_def *source = nir_iadd(&b, RECORD_INPUT(source, 64), source_offset);
   nir_def *destination = nir_iadd(&b, RECORD_INPUT(destination, 64),
      nir_u2u64(&b, nir_imul(&b, position, RECORD_INPUT(destination_stride, 32))));
   nir_def *size = RECORD_INPUT(size, 32);
   nir_def *source_size = nir_u2u64(&b, RECORD_INPUT(source_size, 32));

   const unsigned step = word32 ? 4 : 1;
   const unsigned bits = word32 ? 32 : 8;

   nir_variable *off_var = nir_local_variable_create(b.impl, glsl_uint_type(), "off");
   nir_store_var(&b, off_var, nir_imm_int(&b, 0), 1);
   nir_push_loop(&b);
   nir_def *offset = nir_load_var(&b, off_var);
   nir_break_if(&b, nir_uge(&b, offset, size));
   nir_def *source_byte = nir_iadd(&b, source_offset, nir_u2u64(&b, offset));
   nir_def *out_of_bounds = nir_uge(&b, source_byte, source_size);
   nir_push_if(&b, nir_ior(&b, is_restart, out_of_bounds));
   nir_def *zero = nir_imm_intN_t(&b, 0, bits);
   nir_push_else(&b, NULL);
   nir_def *loaded = nir_load_global(&b, 1, bits,
                                     nir_iadd(&b, source, nir_u2u64(&b, offset)),
                                     .align_mul = step);
   nir_pop_if(&b, NULL);
   nir_def *value = nir_if_phi(&b, zero, loaded);
   nir_store_global(&b, value,
                    nir_iadd(&b, destination, nir_u2u64(&b, offset)),
                    .align_mul = step, .write_mask = 1);
   nir_store_var(&b, off_var, nir_iadd_imm(&b, offset, step), 1);
   nir_pop_loop(&b, NULL);
   nir_pop_if(&b, NULL);
   nir_pop_if(&b, NULL);
#undef RECORD_INPUT
#undef INDEX_INPUT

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

static VkResult
panvk_v5_prepare_index_expansion(struct panvk_cmd_buffer *cmd,
                                 struct panvk_draw_data *draw)
{
   struct panvk_device *dev = to_panvk_device(cmd->vk.base.device);
   struct panvk_batch *batch = cmd->cur_batch;
   const struct vk_dynamic_graphics_state *dyns = &cmd->vk.dynamic_graphics_state;
   const struct vk_vertex_input_state *vi = dyns->vi;
   const struct panvk_shader_variant *vs =
      panvk_shader_hw_variant(cmd->state.gfx.vs.shader);
   uint32_t index_count = draw->info.vertex.count;
   bool restart = dyns->ia.primitive_restart_enable;
   bool need_vertex_ids = vs && vs->info.attribute_count > PAN_VERTEX_ID;

   struct panvk_index_inputs inputs = {
      .indices = draw->indices,
      .count = index_count,
      .vertex_offset = draw->info.vertex.base,
   };
   if (index_count > UINT32_MAX / 4)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   if (need_vertex_ids) {
      struct pan_ptr ids = panvk_cmd_alloc_dev_mem(cmd, varying, index_count * 4ull, 64);
      if (!ids.gpu)
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
      inputs.vertex_ids = draw->v5_vertex_ids = ids.gpu;
   }
   struct pan_ptr indices = {0};
   if (restart) {
      indices = panvk_cmd_alloc_dev_mem(cmd, varying, index_count * 4ull, 64);
      if (!indices.gpu)
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
      inputs.expanded_indices = indices.gpu;
   }

   unsigned min_off[MAX_VBS];
   for (unsigned i = 0; i < MAX_VBS; i++)
      min_off[i] = UINT32_MAX;

   u_foreach_bit(attribute, vi->attributes_valid) {
      const struct vk_vertex_attribute_state *att = &vi->attributes[attribute];
      if (vi->bindings[att->binding].input_rate == VK_VERTEX_INPUT_RATE_INSTANCE)
         continue;
      unsigned size = vk_format_get_blocksize(att->format);
      min_off[att->binding] = MIN2(min_off[att->binding], att->offset);
      draw->v5_gathered_strides[att->binding] =
         MAX2(draw->v5_gathered_strides[att->binding], att->offset + size);
      draw->v5_gather_mask |= BITFIELD_BIT(att->binding);
   }

   bool all_word32 = true;
   u_foreach_bit(binding, draw->v5_gather_mask) {
      unsigned stride = ALIGN_POT(draw->v5_gathered_strides[binding], 4);
      uint64_t size = (uint64_t)stride * index_count;
      if (size > UINT32_MAX)
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
      struct pan_ptr buffer = panvk_cmd_alloc_dev_mem(cmd, varying, size, 64);
      if (!buffer.gpu)
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
      draw->v5_gathered_strides[binding] = stride;
      draw->v5_gathered_vbs[binding] = (struct panvk_attrib_buf){buffer.gpu, size};

      /* Coalesce all attributes of this vertex binding into ONE contiguous
       * gather record (1 thread per vertex instead of 1 per attribute!). */
      if (inputs.record_count >= ARRAY_SIZE(inputs.records))
         return VK_ERROR_FEATURE_NOT_PRESENT;
      struct panvk_index_record *rec = &inputs.records[inputs.record_count++];
      const struct panvk_attrib_buf *source = &cmd->state.gfx.vb.bufs[binding];
      unsigned off0 = min_off[binding];
      unsigned copy_len = draw->v5_gathered_strides[binding] - off0;
      rec->source = source->address + off0;
      rec->source_size = source->size > off0 ? source->size - off0 : 0;
      rec->destination = buffer.gpu + off0;
      rec->source_stride = dyns->vi_binding_strides[binding];
      rec->destination_stride = stride;
      rec->size = copy_len;

      if ((rec->source & 3) || (rec->destination & 3) ||
          (rec->source_stride & 3) || (rec->destination_stride & 3) ||
          (rec->size & 3) || (rec->source_size & 3)) {
         all_word32 = false;
      }
   }

   /* If no per-vertex bindings, no vertex_ids, and no restart, no compute job needed! */
   if (!inputs.record_count && !need_vertex_ids && !restart) {
      draw->v5_index_job_id = 0;
      draw->indices = 0;
      draw->info.index.size = 0;
      return VK_SUCCESS;
   }

   struct panvk_internal_shader *shader;
   VkResult result = panvk_v5_index_shader(dev, draw->info.index.size, restart,
                                           need_vertex_ids, all_word32, &shader);
   if (result != VK_SUCCESS)
      return result;

   struct pan_ptr data = panvk_cmd_alloc_dev_mem(cmd, desc, sizeof(inputs), 16);
   struct pan_ptr ubo = panvk_cmd_alloc_desc(cmd, UNIFORM_BUFFER);
   struct pan_ptr rsd = panvk_cmd_alloc_desc(cmd, RENDERER_STATE);
   struct pan_ptr job = panvk_cmd_alloc_desc(cmd, COMPUTE_JOB);
   if (!data.cpu || !ubo.cpu || !rsd.cpu || !job.cpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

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
      DIV_ROUND_UP(index_count, 64), MAX2(inputs.record_count, 1), 1,
      64, 1, 1, false, false);
   pan_section_pack(job.cpu, COMPUTE_JOB, PARAMETERS, cfg) {
      cfg.job_task_split = 9;
   }
   pan_section_pack(job.cpu, COMPUTE_JOB, DRAW, cfg) {
      cfg.state = rsd.gpu;
      cfg.uniform_buffers = ubo.gpu;
      cfg.thread_storage = batch->tls.gpu;
   }

   util_dynarray_append(&batch->jobs, job.cpu);
   batch->v5_sync_prev_frag = true;
   draw->v5_index_job_id = pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_COMPUTE,
                                          false, false, 0, 0, &job, false);
   batch->tlsinfo.tls.size = MAX2(batch->tlsinfo.tls.size, shader->info.tls_size);
   if (restart) {
      draw->indices = indices.gpu;
      draw->info.index.size = 4;
   } else {
      /* Without primitive restart, vertices are already packed sequentially
       * 0..index_count-1, so let TILER_JOB draw directly with INDEX_TYPE_NONE! */
      draw->indices = 0;
      draw->info.index.size = 0;
   }
   return VK_SUCCESS;
}
