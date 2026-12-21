/* SPDX-License-Identifier: MIT */
#ifndef PANVK_RESIDENCY_H
#define PANVK_RESIDENCY_H

#include <stdint.h>
#include <vulkan/vulkan_core.h>
#include "util/list.h"

struct panvk_device;
struct panvk_cmd_buffer;
struct panvk_descriptor_set;
struct pan_kmod_bo;

struct panvk_resident_bo {
   struct list_head node;
   struct pan_kmod_bo *bo;
};

struct panvk_bo_snapshot {
   struct pan_kmod_bo **bos;
   uint32_t count;
};

void panvk_device_add_resident_bo(struct panvk_device *dev,
                                  struct panvk_resident_bo *entry,
                                  struct pan_kmod_bo *bo);
void panvk_device_remove_resident_bo(struct panvk_device *dev,
                                     struct panvk_resident_bo *entry);
VkResult panvk_device_snapshot_bos(struct panvk_device *dev,
                                   struct panvk_bo_snapshot *snapshot);
void panvk_device_finish_bo_snapshot(struct panvk_device *dev,
                                     struct panvk_bo_snapshot *snapshot);
struct panvk_batch;
void panvk_v5_cmd_add_bo(struct panvk_cmd_buffer *cmdbuf,
                         struct pan_kmod_bo *bo);
void panvk_v5_batch_add_bo(struct panvk_cmd_buffer *cmdbuf,
                           struct panvk_batch *batch,
                           struct pan_kmod_bo *bo);
void panvk_v5_batch_add_desc_set(struct panvk_cmd_buffer *cmdbuf,
                                 struct panvk_batch *batch,
                                 const struct panvk_descriptor_set *set);

#endif
