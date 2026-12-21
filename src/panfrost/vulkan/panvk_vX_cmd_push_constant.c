/*
 * Copyright © 2024 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "panvk_buffer.h"
#include "panvk_cmd_alloc.h"
#include "panvk_cmd_buffer.h"
#include "panvk_device_memory.h"
#include "panvk_entrypoints.h"
#if PAN_ARCH == 5
#include "midgard/panvk_v5_gpu_push.h"
#endif

VkResult
panvk_per_arch(cmd_prepare_push_uniforms)(
   struct panvk_cmd_buffer *cmdbuf, const struct panvk_shader_variant *shader,
   uint32_t repeat_count)
{
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   uint64_t *push_ptr;
#if PAN_ARCH == 5
   uint64_t *push_regs_ptr = NULL;
   unsigned *push_job_id_ptr = NULL;
   const void **push_batch_ptr = NULL;
   const struct panvk_descriptor_state *desc_state = NULL;
#endif

   switch (shader->info.stage) {
   case MESA_SHADER_COMPUTE:
      if (!compute_state_dirty(cmdbuf, PUSH_UNIFORMS))
         return VK_SUCCESS;
      push_ptr = &cmdbuf->state.compute.push_uniforms;
      break;
   case MESA_SHADER_VERTEX:
#if PAN_ARCH == 5
      if (!gfx_state_dirty(cmdbuf, VS_PUSH_UNIFORMS) &&
          !gfx_state_dirty(cmdbuf, VS) &&
          !(shader->v5_pushes_user_ubo && gfx_state_dirty(cmdbuf, DESC_STATE)))
         return VK_SUCCESS;
      push_regs_ptr = &cmdbuf->state.gfx.vs.v5_push_regs;
      push_job_id_ptr = &cmdbuf->state.gfx.vs.v5_push_job_id;
      push_batch_ptr = &cmdbuf->state.gfx.vs.v5_push_batch;
      desc_state = &cmdbuf->state.gfx.desc_state;
#else
      if (!gfx_state_dirty(cmdbuf, VS_PUSH_UNIFORMS))
         return VK_SUCCESS;
#endif
      push_ptr = &cmdbuf->state.gfx.vs.push_uniforms;
      break;
   case MESA_SHADER_FRAGMENT:
#if PAN_ARCH == 5
      if (!gfx_state_dirty(cmdbuf, FS_PUSH_UNIFORMS) &&
          !gfx_state_dirty(cmdbuf, FS) &&
          !(shader->v5_pushes_user_ubo && gfx_state_dirty(cmdbuf, DESC_STATE)))
         return VK_SUCCESS;
      push_regs_ptr = &cmdbuf->state.gfx.fs.v5_push_regs;
      desc_state = &cmdbuf->state.gfx.desc_state;
#else
      if (!gfx_state_dirty(cmdbuf, FS_PUSH_UNIFORMS))
         return VK_SUCCESS;
#endif
      push_ptr = &cmdbuf->state.gfx.fs.push_uniforms;
      break;
   default:
      assert(!"Invalid stage");
      return VK_SUCCESS;
   }

#if PAN_ARCH == 5
   if (push_job_id_ptr) {
      *push_job_id_ptr = 0;
      *push_batch_ptr = NULL;
   }
#endif

   if (!shader->fau.total_count) {
      *push_ptr = 0;
#if PAN_ARCH == 5
      if (!push_regs_ptr || !shader->info.push.count) {
         if (push_regs_ptr)
            *push_regs_ptr = 0;
         return VK_SUCCESS;
      }
#else
      return VK_SUCCESS;
#endif
   }

#if PAN_ARCH == 5
   uint64_t stack_faus[64];
   uint32_t fau = 0;
   const uint32_t push_ubo = shader->v5_push_ubo_idx;
   const bool push_ubo_in_table =
      push_ubo >= 32 || (shader->info.ubo_mask & BITFIELD_BIT(push_ubo));
   const bool uses_push_ptr_sysval =
      BITSET_TEST(shader->fau.used_sysvals, SYSVALS_COMMON_START);
   const bool need_push_bo =
      shader->fau.total_count > 0 &&
      (!push_regs_ptr || repeat_count > 1 || shader->fau.total_count > 64 ||
       push_ubo_in_table || uses_push_ptr_sysval);

   struct pan_ptr push_uniforms = {0};
   uint64_t *faus = stack_faus;
   if (shader->fau.total_count > 0) {
      if (need_push_bo) {
         uint32_t push_bytes =
            shader->fau.total_count * sizeof(uint64_t) * repeat_count;
         push_bytes = ALIGN_POT(MAX2(push_bytes, 16u), 16u);
         push_uniforms = panvk_cmd_alloc_dev_mem(cmdbuf, desc, push_bytes, 16);
         if (!push_uniforms.gpu)
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
         if (!push_regs_ptr || repeat_count > 1 || shader->fau.total_count > 64)
            faus = (uint64_t *)push_uniforms.cpu;
      }

      const uint64_t *sysvals =
         shader->info.stage == MESA_SHADER_COMPUTE
            ? (const uint64_t *)&cmdbuf->state.compute.sysvals
            : (const uint64_t *)&cmdbuf->state.gfx.sysvals;
      struct panvk_common_sysvals_inner common_inner = {
         .printf_buffer_address = dev->printf.bo->addr.dev,
      };
      const uint64_t *common = (const uint64_t *)&common_inner;
      const uint64_t *push_consts = cmdbuf->state.push_constants.data;
      uint32_t w;

      for (uint32_t r = 0; r < repeat_count; r++) {
         common_inner.push_uniforms =
            push_uniforms.gpu + r * shader->fau.total_count * sizeof(uint64_t);

         BITSET_FOREACH_SET(w, shader->fau.used_sysvals, MAX_SYSVAL_FAUS) {
            if (w >= SYSVALS_COMMON_START && w < SYSVALS_COMMON_END)
               faus[fau++] = common[w - SYSVALS_COMMON_START];
            else
               faus[fau++] = sysvals[w];
         }

         BITSET_FOREACH_SET(w, shader->fau.used_push_consts, MAX_PUSH_CONST_FAUS)
            faus[fau++] = push_consts[w];

         for (uint32_t i = 0; i < shader->info.fau_consts_count; i += 2) {
            faus[fau++] = (uint64_t)shader->info.fau_consts[i + 1] << 32 |
                          shader->info.fau_consts[i];
         }
         assert(fau % shader->fau.total_count == 0);
      }

      if (need_push_bo && faus == stack_faus)
         memcpy(push_uniforms.cpu, stack_faus, fau * sizeof(uint64_t));
   }
   *push_ptr = push_uniforms.gpu;

   if (push_regs_ptr) {
      const uint32_t count = shader->info.push.count;
      if (count > 0) {
         uint32_t reg_bytes = ALIGN_POT(count * 4u, 16u);
         struct pan_ptr regs = panvk_cmd_alloc_dev_mem(cmdbuf, desc, reg_bytes, 16);
         if (!regs.gpu)
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;

         uint32_t *dst_w = (uint32_t *)regs.cpu;
         if (!shader->v5_pushes_user_ubo) {
            /* Fast path: only push_ubo words (100% in L1 stack_faus). */
            const uint32_t *src_w = (const uint32_t *)faus;
            const uint32_t valid_bytes = fau * sizeof(uint64_t);
            for (uint32_t k = 0; k < count; k++) {
               uint32_t off = shader->info.push.words[k].offset;
               dst_w[k] = (off + 4 <= valid_bytes) ? src_w[off >> 2] : 0;
            }
         } else {
            /* General path: resolve pushed user UBOs + push_ubo once. */
            const uint8_t *cpu_ptrs[32] = {0};
            uint64_t gpu_addrs[32] = {0};
            uint64_t ubo_sizes[32] = {0};
            uint32_t resolved_mask = 0;
            const uint32_t others_ubo_cnt =
               shader->desc_info.others.count[PANVK_BIFROST_DESC_TABLE_UBO];
            const uint32_t dyn_ubo_cnt = shader->desc_info.dyn_ubos.count;
            const uint32_t *others_map =
               others_ubo_cnt
                  ? panvk_priv_mem_host_addr(shader->desc_info.others.map)
                  : NULL;

            if (push_ubo < 32) {
               cpu_ptrs[push_ubo] = (const uint8_t *)faus;
               ubo_sizes[push_ubo] = (uint64_t)fau * sizeof(uint64_t);
               resolved_mask |= BITFIELD_BIT(push_ubo);
            }

            for (uint32_t k = 0; k < count; k++) {
               uint32_t u = shader->info.push.words[k].ubo;
               if (u >= 32 || (resolved_mask & BITFIELD_BIT(u)))
                  continue;
               resolved_mask |= BITFIELD_BIT(u);

               if (u < others_ubo_cnt && others_map && desc_state) {
                  uint32_t h = others_map[u];
                  uint32_t s_idx = COPY_DESC_HANDLE_EXTRACT_TABLE(h);
                  uint32_t d_idx = COPY_DESC_HANDLE_EXTRACT_INDEX(h);
                  const struct panvk_descriptor_set *set =
                     s_idx < MAX_SETS ? desc_state->sets[s_idx] : NULL;
                  if (set && set->v5_ubos && d_idx < set->desc_count) {
                     const struct panvk_v5_ubo_info *ui = &set->v5_ubos[d_idx];
                     ubo_sizes[u] = ui->size;
                     if (ui->is_iub) {
                        const void *base =
                           set->v5_descs_shadow ? set->v5_descs_shadow
                                                : set->descs.host;
                        if (cmdbuf->v5_one_time_submit ||
                            set == desc_state->push_sets[s_idx]) {
                           cpu_ptrs[u] = (const uint8_t *)base + ui->iub_offset;
                        } else if (set->descs.dev) {
                           gpu_addrs[u] = set->descs.dev + ui->iub_offset;
                        }
                     } else if (ui->buf) {
                        struct panvk_buffer *buf = ui->buf;
                        gpu_addrs[u] = panvk_buffer_gpu_ptr(buf, ui->offset);
                        if (cmdbuf->v5_one_time_submit && !buf->v5_gpu_written) {
                           if (buf->v5_ib_shadow &&
                               ui->offset + ui->size <= buf->v5_ib_shadow_size) {
                              cpu_ptrs[u] =
                                 (const uint8_t *)buf->v5_ib_shadow + ui->offset;
                           } else if (buf->mem && buf->mem->addr.host &&
                                      buf->mem_offset + ui->offset + ui->size <=
                                         pan_kmod_bo_size(buf->mem->bo)) {
                              cpu_ptrs[u] =
                                 (const uint8_t *)buf->mem->addr.host +
                                 buf->mem_offset + ui->offset;
                           }
                        }
                     }
                  }
               } else if (u >= others_ubo_cnt &&
                          u < others_ubo_cnt + dyn_ubo_cnt && desc_state) {
                  uint32_t dyn_i = u - others_ubo_cnt;
                  uint32_t h = shader->desc_info.dyn_ubos.map[dyn_i];
                  uint32_t s_idx = COPY_DESC_HANDLE_EXTRACT_TABLE(h);
                  uint32_t db_idx = COPY_DESC_HANDLE_EXTRACT_INDEX(h);
                  const struct panvk_descriptor_set *set =
                     s_idx < MAX_SETS ? desc_state->sets[s_idx] : NULL;
                  if (set && db_idx < MAX_DYNAMIC_BUFFERS) {
                     uint32_t dyn_off =
                        desc_state->dyn_buf_offsets[s_idx][db_idx];
                     struct panvk_buffer *buf = set->dyn_bufs[db_idx].buf;
                     uint64_t total_off =
                        set->dyn_bufs[db_idx].buf_offset + dyn_off;
                     uint64_t max_rem =
                        (buf && buf->vk.size > total_off)
                           ? (buf->vk.size - total_off)
                           : 0;
                     uint64_t sz = MIN2(set->dyn_bufs[db_idx].size, max_rem);
                     ubo_sizes[u] = sz;
                     gpu_addrs[u] = set->dyn_bufs[db_idx].dev_addr + dyn_off;
                     if (buf && cmdbuf->v5_one_time_submit &&
                         !buf->v5_gpu_written && sz > 0) {
                        if (buf->v5_ib_shadow &&
                            total_off + sz <= buf->v5_ib_shadow_size) {
                           cpu_ptrs[u] =
                              (const uint8_t *)buf->v5_ib_shadow + total_off;
                        } else if (buf->mem && buf->mem->addr.host &&
                                   buf->mem_offset + total_off + sz <=
                                      pan_kmod_bo_size(buf->mem->bo)) {
                           cpu_ptrs[u] =
                              (const uint8_t *)buf->mem->addr.host +
                              buf->mem_offset + total_off;
                        }
                     }
                  }
               }
            }

            uint64_t word_gpu_ptrs[64] = {0};
            bool need_gpu_gather = false;
            for (uint32_t k = 0; k < count; k++) {
               uint32_t u = shader->info.push.words[k].ubo;
               uint32_t off = shader->info.push.words[k].offset;
               const uint8_t *cptr = (u < 32) ? cpu_ptrs[u] : NULL;
               uint64_t usz = (u < 32) ? ubo_sizes[u] : 0;

               if (cptr) {
                  /* Burst-copy 16-byte aligned vec4 uniform chunks in 1 load
                   * to avoid 4x uncached Write-Combine bus transactions. */
                  if (k + 3 < count && (off & 15u) == 0 && off + 16 <= usz &&
                      shader->info.push.words[k + 1].ubo == u &&
                      shader->info.push.words[k + 1].offset == off + 4 &&
                      shader->info.push.words[k + 2].ubo == u &&
                      shader->info.push.words[k + 2].offset == off + 8 &&
                      shader->info.push.words[k + 3].ubo == u &&
                      shader->info.push.words[k + 3].offset == off + 12) {
#if defined(__aarch64__)
                     vst1q_u32(&dst_w[k],
                               vld1q_u32((const uint32_t *)(cptr + off)));
#else
                     memcpy(&dst_w[k], cptr + off, 16);
#endif
                     k += 3;
                     continue;
                  }
                  if (off + 4 <= usz) {
                     uint32_t val;
                     memcpy(&val, cptr + off, 4);
                     dst_w[k] = val;
                  } else {
                     dst_w[k] = 0;
                  }
               } else {
                  dst_w[k] = 0;
                  if (u < 32 && gpu_addrs[u] != 0 && off + 4 <= usz &&
                      k < ARRAY_SIZE(word_gpu_ptrs)) {
                     word_gpu_ptrs[k] = gpu_addrs[u] + off;
                     need_gpu_gather = true;
                  }
               }
            }

            if (unlikely(need_gpu_gather)) {
               unsigned jid = 0;
               VkResult res = panvk_v5_emit_gpu_push_regs(
                  cmdbuf, word_gpu_ptrs, regs.gpu,
                  MIN2(count, ARRAY_SIZE(word_gpu_ptrs)), &jid);
               if (res != VK_SUCCESS)
                  return res;
               if (push_job_id_ptr && jid) {
                  *push_job_id_ptr = jid;
                  *push_batch_ptr = cmdbuf->cur_batch;
               }
            }
         }
         *push_regs_ptr = regs.gpu;
      } else {
         *push_regs_ptr = 0;
      }
   }
   return VK_SUCCESS;
#else
   uint32_t push_bytes = shader->fau.total_count * sizeof(uint64_t) * repeat_count;
   struct pan_ptr push_uniforms =
      panvk_cmd_alloc_dev_mem(cmdbuf, desc, push_bytes, sizeof(uint64_t));

   if (!push_uniforms.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   const uint64_t *sysvals = shader->info.stage == MESA_SHADER_COMPUTE
                          ? (uint64_t *)&cmdbuf->state.compute.sysvals
                          : (uint64_t *)&cmdbuf->state.gfx.sysvals;

   struct panvk_common_sysvals_inner common_inner = {
      .printf_buffer_address = dev->printf.bo->addr.dev,
   };
   uint64_t *common = (uint64_t *)&common_inner;

   uint64_t *push_consts = cmdbuf->state.push_constants.data;
   uint64_t *faus = push_uniforms.cpu;
   uint32_t w, fau = 0;

   for (uint32_t r = 0; r < repeat_count; r++) {
      common_inner.push_uniforms =
         push_uniforms.gpu + r * shader->fau.total_count * sizeof(uint64_t);

      BITSET_FOREACH_SET(w, shader->fau.used_sysvals, MAX_SYSVAL_FAUS) {
         if (w >= SYSVALS_COMMON_START && w < SYSVALS_COMMON_END)
            faus[fau++] = common[w - SYSVALS_COMMON_START];
         else
            faus[fau++] = sysvals[w];
      }

      BITSET_FOREACH_SET(w, shader->fau.used_push_consts, MAX_PUSH_CONST_FAUS)
         faus[fau++] = push_consts[w];

      for (uint32_t i = 0; i < shader->info.fau_consts_count; i += 2) {
         faus[fau++] = (uint64_t)shader->info.fau_consts[i + 1] << 32 |
                       shader->info.fau_consts[i];
      }
      assert(fau % shader->fau.total_count == 0);
   }

   *push_ptr = push_uniforms.gpu;
   return VK_SUCCESS;
#endif
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdPushConstants2KHR)(
   VkCommandBuffer commandBuffer,
   const VkPushConstantsInfoKHR *pPushConstantsInfo)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);

   if (pPushConstantsInfo->stageFlags & VK_SHADER_STAGE_VERTEX_BIT)
      gfx_state_set_dirty(cmdbuf, VS_PUSH_UNIFORMS);

   if (pPushConstantsInfo->stageFlags & VK_SHADER_STAGE_FRAGMENT_BIT)
      gfx_state_set_dirty(cmdbuf, FS_PUSH_UNIFORMS);

   if (pPushConstantsInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT)
      compute_state_set_dirty(cmdbuf, PUSH_UNIFORMS);

   uint8_t *data =
      (uint8_t *)cmdbuf->state.push_constants.data + pPushConstantsInfo->offset;

   memcpy(data, pPushConstantsInfo->pValues, pPushConstantsInfo->size);
}
