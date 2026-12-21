/*
 * Copyright (C) 2024-2026 Collabora Ltd. / Ame Midgard bring-up / m86 panvk-v5
 * SPDX-License-Identifier: MIT
 */

#include <string.h>

#include "genxml/gen_macros.h"

#include "panvk_cmd_alloc.h"
#include "panvk_cmd_buffer.h"
#include "panvk_cmd_desc_state.h"
#include "panvk_descriptor_set.h"
#include "panvk_meta.h"
#include "panvk_shader.h"

VkResult
panvk_v5_meta_get_copy_desc_job(struct panvk_cmd_buffer *cmd,
                                const struct panvk_shader_variant *shader,
                                const struct panvk_descriptor_state *state,
                                const struct panvk_shader_desc_state *dst,
                                uint32_t attrib_offset,
                                struct pan_ptr *job)
{
   *job = (struct pan_ptr){0};
   if (!shader)
      return VK_SUCCESS;

   const uint32_t *map = panvk_priv_mem_host_addr(shader->desc_info.others.map);
   unsigned map_offset = 0;

   for (unsigned table = 0; table < PANVK_BIFROST_DESC_TABLE_COUNT; table++) {
      unsigned count = shader->desc_info.others.count[table];
      if (!count)
         continue;
      if (!dst->table_hosts[table]) {
         map_offset += count;
         continue;
      }

      unsigned size = (table == PANVK_BIFROST_DESC_TABLE_UBO ||
                       table == PANVK_BIFROST_DESC_TABLE_TEXTURE)
                         ? 8
                         : PANVK_DESCRIPTOR_SIZE;
      unsigned stride = (table == PANVK_BIFROST_DESC_TABLE_IMG)
                           ? (pan_size(ATTRIBUTE_BUFFER) * 2)
                           : size;

      for (unsigned i = 0; i < count; i++) {
         uint32_t handle = map[map_offset + i];
         unsigned set_idx = COPY_DESC_HANDLE_EXTRACT_TABLE(handle);
         unsigned index = COPY_DESC_HANDLE_EXTRACT_INDEX(handle);
         const struct panvk_descriptor_set *set =
            set_idx < MAX_SETS ? state->sets[set_idx] : NULL;
         void *output = (uint8_t *)dst->table_hosts[table] + i * stride;

         if (table == PANVK_BIFROST_DESC_TABLE_IMG) {
            void *attribute =
               (uint8_t *)dst->img_attrib_host + i * pan_size(ATTRIBUTE);
            if (!set || index >= set->desc_count) {
               memset(output, 0, stride);
               memset(attribute, 0, pan_size(ATTRIBUTE));
               continue;
            }
            /* Storage descriptors pack format in the high stride bits. */
            const void *src_base =
               set->v5_descs_shadow ? set->v5_descs_shadow : set->descs.host;
            memcpy(output,
                   (const uint8_t *)src_base + index * PANVK_DESCRIPTOR_SIZE,
                   stride);
            uint32_t *words = output;
            unsigned format = words[2] >> 10;
            words[2] &= BITFIELD_MASK(10);
            pan_cast_and_pack(attribute, ATTRIBUTE, cfg) {
               cfg.buffer_index =
                  i * 2 + attrib_offset / pan_size(ATTRIBUTE_BUFFER);
               cfg.format = format;
               cfg.offset_enable = true;
            }
            continue;
         }

         if (!set || index >= set->desc_count) {
            memset(output, 0, size);
         } else {
            const void *src_base =
               set->v5_descs_shadow ? set->v5_descs_shadow : set->descs.host;
            memcpy(output,
                   (const uint8_t *)src_base + index * PANVK_DESCRIPTOR_SIZE,
                   size);
         }
      }
      map_offset += count;
   }

   return VK_SUCCESS;
}
