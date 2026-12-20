/* SPDX-License-Identifier: MIT */
/* GPU expansion of indexed vertex streams for Midgard v5 (adapted to Mesa 26.1). */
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
                      bool restart, struct panvk_internal_shader **out)
{
   struct {
      enum panvk_meta_object_key_type type;
      unsigned index_size, restart;
   } key = {PANVK_META_OBJECT_KEY_V5_INDEX_GATHER_SHADER, index_size, restart};
   VkShaderEXT handle = (VkShaderEXT)vk_meta_lookup_object(
      &dev->meta, VK_OBJECT_TYPE_SHADER_EXT, &key, sizeof(key));
   if (handle) {
      *out = panvk_internal_shader_from_handle(handle);
      return VK_SUCCESS;
   }

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, pan_get_nir_shader_compiler_options(5),
      "panvk-index-expand-%u-%u", index_size, restart);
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
   nir_def *word_offset = nir_u2u64(&b, nir_imul_imm(&b, position, 4));

   nir_push_if(&b, nir_ieq_imm(&b, record, 0));
   nir_store_global(&b, vertex, nir_iadd(&b, INDEX_INPUT(vertex_ids, 64), word_offset),
                    .align_mul = 4, .write_mask = 1);
   nir_store_global(&b, nir_bcsel(&b, is_restart, nir_imm_int(&b, UINT32_MAX), position),
                    nir_iadd(&b, INDEX_INPUT(expanded_indices, 64), word_offset),
                    .align_mul = 4, .write_mask = 1);
   nir_pop_if(&b, NULL);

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

   nir_variable *byte = nir_local_variable_create(b.impl, glsl_uint_type(), "byte");
   nir_store_var(&b, byte, nir_imm_int(&b, 0), 1);
   nir_push_loop(&b);
   nir_def *offset = nir_load_var(&b, byte);
   nir_break_if(&b, nir_uge(&b, offset, size));
   nir_def *source_byte = nir_iadd(&b, source_offset, nir_u2u64(&b, offset));
   nir_def *out_of_bounds = nir_uge(&b, source_byte,
      nir_u2u64(&b, RECORD_INPUT(source_size, 32)));
   nir_push_if(&b, nir_ior(&b, is_restart, out_of_bounds));
   nir_def *zero = nir_imm_intN_t(&b, 0, 8);
   nir_push_else(&b, NULL);
   nir_def *loaded = nir_load_global(&b, 1, 8, nir_iadd(&b, source, nir_u2u64(&b, offset)),
                                     .align_mul = 1);
   nir_pop_if(&b, NULL);
   nir_def *value = nir_if_phi(&b, zero, loaded);
   nir_store_global(&b, value, nir_iadd(&b, destination, nir_u2u64(&b, offset)),
                    .align_mul = 1, .write_mask = 1);
   nir_store_var(&b, byte, nir_iadd_imm(&b, offset, 1), 1);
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
   uint32_t index_count = draw->info.vertex.count;

   struct panvk_index_inputs inputs = {
      .indices = draw->indices,
      .count = index_count,
      .vertex_offset = draw->info.vertex.base,
   };
   if (index_count > UINT32_MAX / 4)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   struct pan_ptr ids = panvk_cmd_alloc_dev_mem(cmd, varying, index_count * 4ull, 64);
   struct pan_ptr indices = panvk_cmd_alloc_dev_mem(cmd, varying, index_count * 4ull, 64);
   if (!ids.gpu || !indices.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   inputs.vertex_ids = draw->v5_vertex_ids = ids.gpu;
   inputs.expanded_indices = indices.gpu;

   u_foreach_bit(attribute, vi->attributes_valid) {
      const struct vk_vertex_attribute_state *att = &vi->attributes[attribute];
      if (vi->bindings[att->binding].input_rate == VK_VERTEX_INPUT_RATE_INSTANCE)
         continue;
      unsigned size = vk_format_get_blocksize(att->format);
      draw->v5_gathered_strides[att->binding] =
         MAX2(draw->v5_gathered_strides[att->binding], att->offset + size);
      draw->v5_gather_mask |= BITFIELD_BIT(att->binding);
   }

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
   }

   u_foreach_bit(attribute, vi->attributes_valid) {
      const struct vk_vertex_attribute_state *att = &vi->attributes[attribute];
      unsigned binding = att->binding;
      if (!(draw->v5_gather_mask & BITFIELD_BIT(binding)))
         continue;
      if (inputs.record_count >= ARRAY_SIZE(inputs.records))
         return VK_ERROR_FEATURE_NOT_PRESENT;
      struct panvk_index_record *rec = &inputs.records[inputs.record_count++];
      const struct panvk_attrib_buf *source = &cmd->state.gfx.vb.bufs[binding];
      rec->source = source->address + att->offset;
      rec->source_size = source->size > att->offset ? source->size - att->offset : 0;
      rec->destination = draw->v5_gathered_vbs[binding].address + att->offset;
      rec->source_stride = dyns->vi_binding_strides[binding];
      rec->destination_stride = draw->v5_gathered_strides[binding];
      rec->size = vk_format_get_blocksize(att->format);
   }

   bool restart = dyns->ia.primitive_restart_enable;
   struct panvk_internal_shader *shader;
   VkResult result = panvk_v5_index_shader(dev, draw->info.index.size, restart, &shader);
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
   draw->v5_index_job_id = pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_COMPUTE,
                                          false, false, 0, 0, &job, false);
   batch->tlsinfo.tls.size = MAX2(batch->tlsinfo.tls.size, shader->info.tls_size);
   draw->indices = indices.gpu;
   draw->info.index.size = 4;
   return VK_SUCCESS;
}
