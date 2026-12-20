/*
 * Copyright © 2024 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

#ifndef PANVK_BLEND_H
#define PANVK_BLEND_H

#include <stdbool.h>

#include "util/bitscan.h"
#include "util/hash_table.h"
#include "util/macros.h"
#include "util/simple_mtx.h"

#include "pan_blend.h"

#include "panvk_macros.h"
#include "panvk_mempool.h"

#include "vk_graphics_state.h"

struct panvk_cmd_buffer;

#ifdef PAN_ARCH

struct panvk_blend_info {
   bool any_dest_read;
   bool needs_shader;
   bool shader_loads_blend_const;
#if PAN_ARCH == 5
   uint64_t legacy_shader;
   unsigned work_reg_count;
#endif
};

#if PAN_ARCH == 5
struct panvk_device;
VkResult panvk_v5_get_blend_shader(struct panvk_device *dev,
                                   const struct pan_blend_state *state,
                                   nir_alu_type src0_type,
                                   nir_alu_type src1_type,
                                   unsigned rt, uint64_t *address,
                                   unsigned *work_regs);
#endif

VkResult panvk_per_arch(blend_emit_descs)(struct panvk_cmd_buffer *cmdbuf,
                                          struct mali_blend_packed *bds);

#endif

#endif
