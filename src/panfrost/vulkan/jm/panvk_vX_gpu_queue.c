/*
 * Copyright © 2021 Collabora Ltd.
 *
 * Derived from tu_device.c which is:
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 * Copyright © 2015 Intel Corporation
 *
 * SPDX-License-Identifier: MIT
 */

#include "genxml/gen_macros.h"

#include "decode.h"

#include "panvk_cmd_buffer.h"
#include "panvk_device.h"
#include "panvk_entrypoints.h"
#include "panvk_event.h"
#include "panvk_image.h"
#include "panvk_image_view.h"
#include "panvk_instance.h"
#include "panvk_physical_device.h"
#include "panvk_priv_bo.h"
#include "panvk_queue.h"

#include "util/libsync.h"

#include "vk_drm_syncobj.h"
#include "vk_framebuffer.h"

#include "drm-uapi/panfrost_drm.h"

static void
panvk_queue_submit_batch(struct panvk_gpu_queue *queue,
                         struct panvk_cmd_buffer *cmdbuf,
                         struct panvk_batch *batch, uint32_t *bos,
                         unsigned nr_bos, uint32_t *in_fences,
                         unsigned nr_in_fences)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   struct panvk_physical_device *phys_dev =
      to_panvk_physical_device(dev->vk.physical);
   ASSERTED int ret;

   /* Reset the batch if it's already been issued */
   if (batch->issued) {
      util_dynarray_foreach(&batch->jobs, void *, job)
         memset((*job), 0, 4 * 4);

#if PAN_ARCH == 5
      if (batch->fb.desc.cpu) {
         memcpy(pan_section_ptr(batch->fb.desc.cpu, FRAMEBUFFER, TILER),
                &batch->tiler.ctx_templ, sizeof(batch->tiler.ctx_templ));
         pan_section_pack(batch->fb.desc.cpu, FRAMEBUFFER, TILER_WEIGHTS, cfg) {}
      }
#else
      /* Reset the tiler before re-issuing the batch */
      if (batch->tiler.ctx_descs.cpu) {
         memcpy(batch->tiler.heap_desc.cpu, &batch->tiler.heap_templ,
                sizeof(batch->tiler.heap_templ));

         struct mali_tiler_context_packed *ctxs = batch->tiler.ctx_descs.cpu;

         for (uint32_t i = 0; i < batch->fb.layer_count; i++)
            memcpy(&ctxs[i], &batch->tiler.ctx_templ, sizeof(*ctxs));
      }
#endif

      /* We don't keep track of BO <-> job relationship, so let's just flush the
       * whole desc pool for now. */
      panvk_pool_flush_maps(&cmdbuf->desc_pool);
      pan_kmod_flush_bo_map_syncs(dev->kmod.dev);
   }

   if (batch->vtc_jc.first_job) {
      struct drm_panfrost_submit submit = {
         .bo_handles = (uintptr_t)bos,
         .bo_handle_count = nr_bos,
         .in_syncs = (uintptr_t)in_fences,
         .in_sync_count = nr_in_fences,
         .out_sync = queue->sync,
         .jc = batch->vtc_jc.first_job,
      };

      ret = pan_kmod_ioctl(dev->drm_fd, DRM_IOCTL_PANFROST_SUBMIT, &submit);
      assert(!ret);

      if (PANVK_DEBUG(TRACE) || PANVK_DEBUG(SYNC)) {
         ret = drmSyncobjWait(dev->drm_fd, &submit.out_sync, 1, INT64_MAX, 0,
                              NULL);
         assert(!ret);

         /* If we want to read the descriptors back, we need to invalidate the
          * whole desc pool, otherwise we might end up with stale data. */
         panvk_pool_invalidate_maps(&cmdbuf->desc_pool);
         pan_kmod_flush_bo_map_syncs(dev->kmod.dev);
      }

      if (PANVK_DEBUG(TRACE)) {
         pandecode_jc(dev->debug.decode_ctx, batch->vtc_jc.first_job,
                      phys_dev->kmod.dev->props.gpu_id);
      }

      if (PANVK_DEBUG(DUMP))
         pandecode_dump_mappings(dev->debug.decode_ctx);

      if (PANVK_DEBUG(SYNC))
         pandecode_abort_on_fault(dev->debug.decode_ctx, submit.jc,
                                  phys_dev->kmod.dev->props.gpu_id);
   }

   if (batch->frag_jc.first_job) {
      struct drm_panfrost_submit submit = {
         .bo_handles = (uintptr_t)bos,
         .bo_handle_count = nr_bos,
         .out_sync = queue->sync,
         .jc = batch->frag_jc.first_job,
         .requirements = PANFROST_JD_REQ_FS,
      };

      if (batch->vtc_jc.first_job) {
         submit.in_syncs = (uintptr_t)(&queue->sync);
         submit.in_sync_count = 1;
      } else {
         submit.in_syncs = (uintptr_t)in_fences;
         submit.in_sync_count = nr_in_fences;
      }

      ret = pan_kmod_ioctl(dev->drm_fd, DRM_IOCTL_PANFROST_SUBMIT, &submit);
      assert(!ret);
      if (PANVK_DEBUG(TRACE) || PANVK_DEBUG(SYNC)) {
         ret = drmSyncobjWait(dev->drm_fd, &submit.out_sync, 1, INT64_MAX, 0,
                              NULL);
         assert(!ret);

         /* If we want to read the descriptors back, we need to invalidate the
          * whole desc pool, otherwise we might end up with stale data. */
         panvk_pool_invalidate_maps(&cmdbuf->desc_pool);
         pan_kmod_flush_bo_map_syncs(dev->kmod.dev);
      }

      if (PANVK_DEBUG(TRACE))
         pandecode_jc(dev->debug.decode_ctx, batch->frag_jc.first_job,
                      phys_dev->kmod.dev->props.gpu_id);

      if (PANVK_DEBUG(DUMP))
         pandecode_dump_mappings(dev->debug.decode_ctx);

      if (PANVK_DEBUG(SYNC))
         pandecode_abort_on_fault(dev->debug.decode_ctx, submit.jc,
                                  phys_dev->kmod.dev->props.gpu_id);
   }

   if (PANVK_DEBUG(TRACE))
      pandecode_next_frame(dev->debug.decode_ctx);

   batch->issued = true;
}

static void
panvk_queue_transfer_sync(struct panvk_gpu_queue *queue, uint32_t syncobj)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   ASSERTED int ret;

   struct drm_syncobj_handle handle = {
      .handle = queue->sync,
      .flags = DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE,
      .fd = -1,
   };

   ret = pan_kmod_ioctl(dev->drm_fd, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &handle);
   assert(!ret);
   assert(handle.fd >= 0);

   handle.handle = syncobj;
   ret = pan_kmod_ioctl(dev->drm_fd, DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE, &handle);
   assert(!ret);

   close(handle.fd);
}

static VkResult
panvk_queue_merge_syncs(struct panvk_gpu_queue *queue,
                        const uint32_t *syncobjs, unsigned count)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   int merged = -1;

   for (unsigned i = 0; i < count; i++) {
      struct drm_syncobj_handle exp = {
         .handle = syncobjs[i],
         .flags = DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE,
         .fd = -1,
      };
      int ret =
         pan_kmod_ioctl(dev->drm_fd, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &exp);
      if (ret) {
         if (errno == EINVAL)
            continue;
         if (merged >= 0)
            close(merged);
         return panvk_errorf(dev, VK_ERROR_UNKNOWN,
                             "DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD failed: %m");
      }
      if (exp.fd < 0)
         continue;

      if (merged < 0) {
         merged = exp.fd;
      } else {
         int next = sync_merge("panvk_queue", merged, exp.fd);
         close(exp.fd);
         if (next < 0) {
            close(merged);
            return panvk_errorf(dev, VK_ERROR_UNKNOWN,
                                "SYNC_IOC_MERGE failed: %m");
         }
         close(merged);
         merged = next;
      }
   }

   if (merged >= 0) {
      struct drm_syncobj_handle imp = {
         .handle = queue->sync,
         .flags = DRM_SYNCOBJ_FD_TO_HANDLE_FLAGS_IMPORT_SYNC_FILE,
         .fd = merged,
      };
      int ret =
         pan_kmod_ioctl(dev->drm_fd, DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE, &imp);
      close(merged);
      if (ret) {
         return panvk_errorf(dev, VK_ERROR_UNKNOWN,
                             "DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE failed: %m");
      }
   }

   return VK_SUCCESS;
}

static void
panvk_add_wait_event_syncobjs(struct panvk_batch *batch, uint32_t *in_fences,
                              unsigned *nr_in_fences)
{
   util_dynarray_foreach(&batch->event_ops, struct panvk_cmd_event_op, op) {
      switch (op->type) {
      case PANVK_EVENT_OP_SET:
         /* Nothing to do yet */
         break;
      case PANVK_EVENT_OP_RESET:
         /* Nothing to do yet */
         break;
      case PANVK_EVENT_OP_WAIT:
         in_fences[(*nr_in_fences)++] = op->event->syncobj;
         break;
      default:
         UNREACHABLE("bad panvk_cmd_event_op type\n");
      }
   }
}

static void
panvk_signal_event_syncobjs(struct panvk_gpu_queue *queue,
                            struct panvk_batch *batch)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);

   util_dynarray_foreach(&batch->event_ops, struct panvk_cmd_event_op, op) {
      switch (op->type) {
      case PANVK_EVENT_OP_SET: {
         panvk_queue_transfer_sync(queue, op->event->syncobj);
         break;
      }
      case PANVK_EVENT_OP_RESET: {
         struct panvk_event *event = op->event;

         struct drm_syncobj_array objs = {
            .handles = (uint64_t)(uintptr_t)&event->syncobj,
            .count_handles = 1};

         ASSERTED int ret = pan_kmod_ioctl(dev->drm_fd,
                                  DRM_IOCTL_SYNCOBJ_RESET, &objs);
         assert(!ret);
         break;
      }
      case PANVK_EVENT_OP_WAIT:
         /* Nothing left to do */
         break;
      default:
         UNREACHABLE("bad panvk_cmd_event_op type\n");
      }
   }
}

static VkResult
panvk_gpu_queue_submit_inner(struct vk_queue *vk_queue,
                             struct vk_queue_submit *submit,
                             const struct panvk_bo_snapshot *resident)
{
   struct panvk_gpu_queue *queue = container_of(vk_queue, struct panvk_gpu_queue, vk);
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);

   unsigned nr_semaphores = submit->wait_count + 1;
   uint32_t semaphores[nr_semaphores];

   semaphores[0] = queue->sync;
   for (unsigned i = 0; i < submit->wait_count; i++) {
      assert(vk_sync_type_is_drm_syncobj(submit->waits[i].sync->type));
      struct vk_drm_syncobj *syncobj =
         vk_sync_as_drm_syncobj(submit->waits[i].sync);

      semaphores[i + 1] = syncobj->syncobj;
   }

   /* Flush pending BO map syncs once before submitting all batches. */
   pan_kmod_flush_bo_map_syncs(dev->kmod.dev);
   bool first_hw_batch = true;
#if PAN_ARCH == 5
   bool vtc_ahead = false;
#endif

   for (uint32_t j = 0; j < submit->command_buffer_count; ++j) {
      struct panvk_cmd_buffer *cmdbuf =
         container_of(submit->command_buffers[j], struct panvk_cmd_buffer, vk);
#if PAN_ARCH == 5
      cmdbuf->v5_submitted = true;
#endif

      unsigned base_cap = panvk_pool_num_bos(&cmdbuf->desc_pool) +
                          panvk_pool_num_bos(&cmdbuf->varying_pool) +
                          panvk_pool_num_bos(&cmdbuf->tls_pool) +
                          1 + resident->count;
      uint32_t base_raw[base_cap];
      unsigned base_raw_n = 0;
      panvk_pool_get_bo_handles(&cmdbuf->desc_pool, &base_raw[base_raw_n]);
      base_raw_n += panvk_pool_num_bos(&cmdbuf->desc_pool);
      panvk_pool_get_bo_handles(&cmdbuf->varying_pool, &base_raw[base_raw_n]);
      base_raw_n += panvk_pool_num_bos(&cmdbuf->varying_pool);
      panvk_pool_get_bo_handles(&cmdbuf->tls_pool, &base_raw[base_raw_n]);
      base_raw_n += panvk_pool_num_bos(&cmdbuf->tls_pool);
      base_raw[base_raw_n++] = pan_kmod_bo_handle(dev->sample_positions->bo);
      for (uint32_t i = 0; i < resident->count; i++) {
         bool is_th = (resident->bos[i] == dev->tiler_heap->bo);
#if PAN_ARCH == 5
         for (unsigned s = 0; !is_th && s < ARRAY_SIZE(dev->v5_tiler_heaps); s++) {
            if (dev->v5_tiler_heaps[s] &&
                resident->bos[i] == dev->v5_tiler_heaps[s]->bo)
               is_th = true;
         }
#endif
         if (!is_th &&
             (!dev->indirect_varying_buffer ||
              resident->bos[i] != dev->indirect_varying_buffer->bo))
            base_raw[base_raw_n++] = pan_kmod_bo_handle(resident->bos[i]);
      }
      assert(base_raw_n <= base_cap);

      /* Deduplicate cmdbuf-level BOs ONCE before iterating batches. */
      uint64_t base_seen[64] = {0};
      unsigned base_bos_n = 0;
      unsigned base_high_start = 0;
      for (unsigned x = 0; x < base_raw_n; x++) {
         uint32_t h = base_raw[x];
         if (likely(h < 4096)) {
            uint64_t bit = 1ull << (h & 63);
            if (base_seen[h >> 6] & bit)
               continue;
            base_seen[h >> 6] |= bit;
            base_raw[base_bos_n++] = h;
         } else {
            bool dup = false;
            for (unsigned y = base_high_start; y < base_bos_n; y++) {
               if (base_raw[y] == h) {
                  dup = true;
                  break;
               }
            }
            if (!dup) {
               if (!base_high_start)
                  base_high_start = base_bos_n;
               base_raw[base_bos_n++] = h;
            }
         }
      }

      list_for_each_entry(struct panvk_batch, batch, &cmdbuf->batches, node) {
         unsigned batch_v5_cap = 0;
         unsigned high_v5_cap = 0;
#if PAN_ARCH == 5
         for (unsigned w = 0; w < 64; w++) {
            uint64_t new_bits = batch->v5_bo_bits[w] & ~base_seen[w];
            if (new_bits)
               batch_v5_cap += util_bitcount64(new_bits);
         }
         high_v5_cap = util_dynarray_num_elements(&batch->v5_high_bos, uint32_t);
         batch_v5_cap += high_v5_cap;
#endif
         unsigned extra_cap = batch->fb.bo_count + (batch->blit.src ? 1 : 0) +
                              (batch->blit.dst ? 1 : 0) +
                              (batch->vtc_jc.first_tiler ? 1 : 0);
         uint32_t bos[base_bos_n + batch_v5_cap + extra_cap];
         memcpy(bos, base_raw, base_bos_n * sizeof(uint32_t));
         uint64_t seen[64];
         memcpy(seen, base_seen, sizeof(seen));
         unsigned nr_bos = base_bos_n;
#if PAN_ARCH == 5
         for (unsigned w = 0; w < 64; w++) {
            uint64_t new_bits = batch->v5_bo_bits[w] & ~seen[w];
            if (!new_bits)
               continue;
            seen[w] |= new_bits;
            uint32_t base_h = w << 6;
            u_foreach_bit64(b, new_bits)
               bos[nr_bos++] = base_h + b;
         }
#endif

         uint32_t extra[extra_cap + high_v5_cap + 1];
         unsigned n_extra = 0;
#if PAN_ARCH == 5
         util_dynarray_foreach(&batch->v5_high_bos, uint32_t, hh)
            extra[n_extra++] = *hh;
#endif
         for (unsigned i = 0; i < batch->fb.bo_count; i++)
            extra[n_extra++] = pan_kmod_bo_handle(batch->fb.bos[i]);
         if (batch->blit.src)
            extra[n_extra++] = pan_kmod_bo_handle(batch->blit.src);
         if (batch->blit.dst)
            extra[n_extra++] = pan_kmod_bo_handle(batch->blit.dst);
         if (batch->vtc_jc.first_tiler) {
#if PAN_ARCH == 5
            struct panvk_priv_bo *th =
               batch->v5_tiler_heap ? batch->v5_tiler_heap : dev->tiler_heap;
            extra[n_extra++] = pan_kmod_bo_handle(th->bo);
#else
            extra[n_extra++] = pan_kmod_bo_handle(dev->tiler_heap->bo);
#endif
         }

         for (unsigned x = 0; x < n_extra; x++) {
            uint32_t h = extra[x];
            if (likely(h < 4096)) {
               uint64_t bit = 1ull << (h & 63);
               if (seen[h >> 6] & bit)
                  continue;
               seen[h >> 6] |= bit;
               bos[nr_bos++] = h;
            } else {
               bool dup = false;
               for (unsigned y = 0; y < nr_bos; y++) {
                  if (bos[y] == h) {
                     dup = true;
                     break;
                  }
               }
               if (!dup)
                  bos[nr_bos++] = h;
            }
         }

         unsigned nr_in_fences = 0;
         unsigned max_wait_event_syncobjs = util_dynarray_num_elements(
            &batch->event_ops, struct panvk_cmd_event_op);
         unsigned base_sem_cnt = first_hw_batch ? nr_semaphores : 1;
         uint32_t in_fences[nr_semaphores + max_wait_event_syncobjs];
         memcpy(in_fences, semaphores, base_sem_cnt * sizeof(*in_fences));
         nr_in_fences += base_sem_cnt;

         panvk_add_wait_event_syncobjs(batch, in_fences, &nr_in_fences);

#if PAN_ARCH == 5
         bool pure_bifurcated =
            !PANVK_DEBUG(TRACE) && !PANVK_DEBUG(SYNC) &&
            !batch->issued && !batch->v5_sync_prev_frag &&
            max_wait_event_syncobjs == 0 && !batch->blit.src &&
            batch->vtc_jc.first_job && batch->frag_jc.first_job;
         if (pure_bifurcated) {
            uint32_t *vtc_in = vtc_ahead ? &queue->v5_vtc_sync : in_fences;
            unsigned vtc_in_n = vtc_ahead ? 1 : nr_in_fences;
            struct drm_panfrost_submit vtc_sub = {
               .bo_handles = (uintptr_t)bos,
               .bo_handle_count = nr_bos,
               .in_syncs = (uintptr_t)vtc_in,
               .in_sync_count = vtc_in_n,
               .out_sync = queue->v5_vtc_sync,
               .jc = batch->vtc_jc.first_job,
            };
            ASSERTED int vret =
               pan_kmod_ioctl(dev->drm_fd, DRM_IOCTL_PANFROST_SUBMIT, &vtc_sub);
            assert(!vret);
            vtc_ahead = true;

            uint32_t frag_in[nr_in_fences + 1];
            memcpy(frag_in, in_fences, nr_in_fences * sizeof(uint32_t));
            frag_in[nr_in_fences] = queue->v5_vtc_sync;
            struct drm_panfrost_submit frag_sub = {
               .bo_handles = (uintptr_t)bos,
               .bo_handle_count = nr_bos,
               .in_syncs = (uintptr_t)frag_in,
               .in_sync_count = nr_in_fences + 1,
               .out_sync = queue->sync,
               .jc = batch->frag_jc.first_job,
               .requirements = PANFROST_JD_REQ_FS,
            };
            ASSERTED int fret =
               pan_kmod_ioctl(dev->drm_fd, DRM_IOCTL_PANFROST_SUBMIT, &frag_sub);
            assert(!fret);
            batch->issued = true;
         } else {
            uint32_t sync_fences[nr_in_fences + 1];
            uint32_t *use_fences = in_fences;
            unsigned use_nr = nr_in_fences;
            if (vtc_ahead) {
               memcpy(sync_fences, in_fences, nr_in_fences * sizeof(uint32_t));
               sync_fences[nr_in_fences] = queue->v5_vtc_sync;
               use_fences = sync_fences;
               use_nr = nr_in_fences + 1;
               vtc_ahead = false;
            }
            panvk_queue_submit_batch(queue, cmdbuf, batch, bos, nr_bos,
                                     use_fences, use_nr);
         }
#else
         panvk_queue_submit_batch(queue, cmdbuf, batch, bos, nr_bos, in_fences,
                                  nr_in_fences);
#endif
         if (batch->vtc_jc.first_job || batch->frag_jc.first_job)
            first_hw_batch = false;

         panvk_signal_event_syncobjs(queue, batch);
      }
   }

   /* If no hardware job was submitted (e.g. command_buffer_count == 0 or
    * empty/barrier-only command buffers such as Android HWUI's dequeue_fence
    * wait flush), fold all wait semaphores into queue->sync so neither the
    * subsequent draws on this queue nor this submit's signal semaphores/fence
    * bypass the pending waits.
    */
   if (first_hw_batch && submit->wait_count > 0) {
      VkResult res = panvk_queue_merge_syncs(queue, semaphores, nr_semaphores);
      if (res != VK_SUCCESS)
         return res;
   }

   /* Transfer the out fence to signal semaphores */
   for (unsigned i = 0; i < submit->signal_count; i++) {
      assert(vk_sync_type_is_drm_syncobj(submit->signals[i].sync->type));
      struct vk_drm_syncobj *syncobj =
         vk_sync_as_drm_syncobj(submit->signals[i].sync);

      panvk_queue_transfer_sync(queue, syncobj->syncobj);
   }

   return VK_SUCCESS;
}

VkResult
panvk_per_arch(gpu_queue_submit)(struct vk_queue *vk_queue,
                                 struct vk_queue_submit *submit)
{
   struct panvk_device *dev = to_panvk_device(vk_queue->base.device);
   struct panvk_bo_snapshot resident = {0};
#if PAN_ARCH == 5
   VkResult res = panvk_device_snapshot_bos(dev, &resident);
   if (res != VK_SUCCESS)
      return res;
#endif
   VkResult submitted = panvk_gpu_queue_submit_inner(vk_queue, submit, &resident);
   panvk_device_finish_bo_snapshot(dev, &resident);
   return submitted;
}

VkResult
panvk_per_arch(create_gpu_queue)(struct panvk_device *device,
                                 const VkDeviceQueueCreateInfo *create_info,
                                 uint32_t queue_idx,
                                 struct vk_queue **out_queue)
{
   ASSERTED const VkDeviceQueueGlobalPriorityCreateInfoKHR *priority_info =
      vk_find_struct_const(create_info->pNext,
                           DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR);
   ASSERTED const VkQueueGlobalPriorityKHR priority =
      priority_info ? priority_info->globalPriority
                    : VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR;

   /* XXX: Panfrost kernel module doesn't support priorities so far */
   assert(priority == VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR);

   struct panvk_gpu_queue *queue = vk_zalloc(&device->vk.alloc, sizeof(*queue), 8,
                                         VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!queue)
      return panvk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result =
      vk_queue_init(&queue->vk, &device->vk, create_info, queue_idx);
   if (result != VK_SUCCESS)
      goto err_free_queue;

   int ret = drmSyncobjCreate(device->drm_fd, DRM_SYNCOBJ_CREATE_SIGNALED,
                              &queue->sync);
   if (ret) {
      result = panvk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_finish_queue;
   }
#if PAN_ARCH == 5
   ret = drmSyncobjCreate(device->drm_fd, DRM_SYNCOBJ_CREATE_SIGNALED,
                          &queue->v5_vtc_sync);
   if (ret) {
      drmSyncobjDestroy(device->drm_fd, queue->sync);
      result = panvk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_finish_queue;
   }
#endif

   queue->vk.driver_submit = panvk_per_arch(gpu_queue_submit);
   *out_queue = &queue->vk;
   return VK_SUCCESS;

err_finish_queue:
   vk_queue_finish(&queue->vk);

err_free_queue:
   vk_free(&device->vk.alloc, queue);
   return result;
}

void panvk_per_arch(destroy_gpu_queue)(struct vk_queue *vk_queue)
{
   struct panvk_gpu_queue *queue = container_of(vk_queue, struct panvk_gpu_queue, vk);
   struct panvk_device *dev = to_panvk_device(vk_queue->base.device);

   vk_queue_finish(&queue->vk);
#if PAN_ARCH == 5
   drmSyncobjDestroy(dev->drm_fd, queue->v5_vtc_sync);
#endif
   drmSyncobjDestroy(dev->drm_fd, queue->sync);
   vk_free(&dev->vk.alloc, queue);
}

VkResult
panvk_per_arch(gpu_queue_check_status)(struct vk_queue *vk_queue)
{
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
panvk_per_arch(QueueWaitIdle)(VkQueue _queue)
{
   VK_FROM_HANDLE(panvk_gpu_queue, queue, _queue);
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);

   /* we need to use vk_common_QueueWaitIdle if we ever go threaded */
   assert(queue->vk.submit.mode != VK_QUEUE_SUBMIT_MODE_THREADED);

   if (vk_device_is_lost(&dev->vk))
      return VK_ERROR_DEVICE_LOST;

   ASSERTED int ret = drmSyncobjWait(dev->drm_fd, &queue->sync, 1,
                                     INT64_MAX, DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL,
                                     NULL);
   assert(!ret);

   return VK_SUCCESS;
}
