/*
 * Copyright © 2021 Collabora Ltd.
 *
 * Derived from tu_image.c which is:
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 * Copyright © 2015 Intel Corporation
 *
 * SPDX-License-Identifier: MIT
 */

#include "genxml/gen_macros.h"

#include "panvk_buffer.h"
#include "panvk_buffer_view.h"
#include "panvk_descriptor_set.h"
#include "panvk_device.h"
#include "panvk_entrypoints.h"
#include "panvk_priv_bo.h"

#include "pan_afbc.h"
#include "pan_buffer.h"
#include "pan_desc.h"
#include "pan_props.h"

#include "vk_format.h"
#include "vk_log.h"

VKAPI_ATTR VkResult VKAPI_CALL
panvk_per_arch(CreateBufferView)(VkDevice _device,
                                 const VkBufferViewCreateInfo *pCreateInfo,
                                 const VkAllocationCallbacks *pAllocator,
                                 VkBufferView *pView)
{
   VK_FROM_HANDLE(panvk_device, device, _device);
   VK_FROM_HANDLE(panvk_buffer, buffer, pCreateInfo->buffer);

   struct panvk_buffer_view *view = vk_object_zalloc(
      &device->vk, pAllocator, sizeof(*view), VK_OBJECT_TYPE_BUFFER_VIEW);

   if (!view)
      return panvk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   vk_buffer_view_init(&device->vk, &view->vk, pCreateInfo);

   enum pipe_format pfmt = vk_format_to_pipe_format(view->vk.format);

   VkBufferUsageFlags tex_usage_mask =
      VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT |
      VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT;

   if (buffer->vk.usage & tex_usage_mask) {
#if PAN_ARCH >= 9
      struct pan_buffer_view bview = {
         .format = pfmt,
         .width_el = view->vk.elements,
         .base = panvk_buffer_gpu_ptr(buffer, pCreateInfo->offset),
      };

      GENX(pan_buffer_texture_emit)(&bview, &view->descs.buf);
#elif PAN_ARCH >= 6
      /* Bifrost requires the base address to be 64 byte aligned and passes the
       * remaing offset through the Attribute Descriptor. */
      uint64_t aligned_offset = pCreateInfo->offset & ~0x3f;
      uint32_t remainder_offset = pCreateInfo->offset & 0x3f;
      struct pan_buffer_view bview = {
         .format = pfmt,
         .width_el = view->vk.elements,
         .base = panvk_buffer_gpu_ptr(buffer, aligned_offset),
         .offset = remainder_offset,
      };

      GENX(pan_buffer_texture_emit)(&bview, &view->descs.attrib_buf,
                                    &view->descs.attrib);
#else
      struct pan_buffer_view bview = {
         .format = pfmt,
         .width_el = view->vk.elements,
         .base = panvk_buffer_gpu_ptr(buffer, pCreateInfo->offset),
      };
      struct panvk_pool_alloc_info alloc_info = {
         .alignment = pan_alignment(TEXTURE),
         .size = pan_size(TEXTURE) + pan_size(SURFACE_WITH_STRIDE),
      };
      view->mem = panvk_pool_alloc_mem(&device->mempools.rw, alloc_info);
      if (!panvk_priv_mem_check_alloc(view->mem)) {
         vk_buffer_view_destroy(&device->vk, pAllocator, &view->vk);
         return panvk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }
      struct pan_ptr ptr = {
         .gpu = panvk_priv_mem_dev_addr(view->mem),
         .cpu = panvk_priv_mem_host_addr(view->mem),
      };
      uint64_t tex_gpu = ptr.gpu;
      struct mali_texture_packed *hdr = ptr.cpu;
      struct pan_ptr payload = pan_ptr_offset(ptr, pan_size(TEXTURE));
      GENX(pan_buffer_texture_emit)(&bview, hdr, &payload);
      const struct panvk_midgard_texture_desc mdg_desc = {
         .pointer = tex_gpu,
         .width = view->vk.elements,
         .height = 1,
         .depth = 1,
         .layers = 1,
         .levels = 1,
         .samples = 1,
      };
      memcpy(&view->descs.tex, &mdg_desc, sizeof(mdg_desc));
      unsigned stride = util_format_get_blocksize(pfmt);
      uint32_t hw_fmt = GENX(pan_format_from_pipe_format)(pfmt)->hw;
      pan_pack(&view->descs.attrib_buf, ATTRIBUTE_BUFFER, cfg) {
         cfg.pointer = bview.base;
         cfg.stride = stride;
         cfg.size = bview.width_el * stride;
      }
      pan_pack(&view->descs.attrib, ATTRIBUTE, cfg) {
         cfg.format = hw_fmt;
         cfg.offset_enable = true;
      }
#endif
   }

   *pView = panvk_buffer_view_to_handle(view);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(DestroyBufferView)(VkDevice _device, VkBufferView bufferView,
                                  const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(panvk_device, device, _device);
   VK_FROM_HANDLE(panvk_buffer_view, view, bufferView);

   if (!view)
      return;

#if PAN_ARCH == 5
   panvk_pool_free_mem(&view->mem);
#endif
   vk_buffer_view_destroy(&device->vk, pAllocator, &view->vk);
}
