/*
 * Copyright (C) 2025 Arm Ltd.
 * Copyright (c) 2022 Amazon.com, Inc. or its affiliates.
 * Copyright (C) 2019-2022 Collabora, Ltd.
 * Copyright (C) 2019 Red Hat Inc.
 * Copyright (C) 2018 Alyssa Rosenzweig
 * SPDX-License-Identifier: MIT
 */

#include "pan_shader.h"
#include "nir/tgsi_to_nir.h"
#include "util/u_memory.h"
#include "util/u_prim.h"
#include "nir_builder.h"
#include "nir_serialize.h"
#include "pan_bo.h"
#include "pan_context.h"
#include "pan_bo.h"
#include "pan_resource.h"
#include "util/u_math.h"
#include "pan_compiler.h"
#include "pan_nir.h"
#include "pan_trace.h"
#include "shader_enums.h"

static struct panfrost_uncompiled_shader *
panfrost_alloc_shader(const nir_shader *nir)
{
   struct panfrost_uncompiled_shader *so =
      rzalloc(NULL, struct panfrost_uncompiled_shader);

   simple_mtx_init(&so->lock, mtx_plain);
   util_dynarray_init(&so->variants, so);

   so->nir = nir;

   /* Serialize the NIR to a binary blob that we can hash for the disk
    * cache. Drop unnecessary information (like variable names) so the
    * serialized NIR is smaller, and also to let us detect more isomorphic
    * shaders when hashing, increasing cache hits.
    */
   struct blob blob;
   blob_init(&blob);
   nir_serialize(&blob, nir, true);
   _mesa_sha1_compute(blob.data, blob.size, so->nir_sha1);
   blob_finish(&blob);

   return so;
}

static struct panfrost_compiled_shader *
panfrost_alloc_variant(struct panfrost_uncompiled_shader *so)
{
   return util_dynarray_grow(&so->variants, struct panfrost_compiled_shader, 1);
}

static bool
lower_load_poly_line_smooth_enabled(nir_builder *b, nir_intrinsic_instr *intrin,
                                    void *data)
{
   if (intrin->intrinsic != nir_intrinsic_load_poly_line_smooth_enabled)
      return false;

   b->cursor = nir_before_instr(&intrin->instr);
   nir_def_replace(&intrin->def, nir_imm_true(b));
   return true;
}

/* From the OpenGL 4.6 spec 14.3.1:
 *
 *    If MULTISAMPLE is disabled, multisample rasterization of all primitives
 *    is equivalent to single-sample (fragment-center) rasterization, except
 *    that the fragment coverage value is set to full coverage.
 *
 * So always use the original sample mask when multisample is disabled */
static bool
lower_sample_mask_writes(nir_builder *b, nir_intrinsic_instr *intrin,
                         void *data)
{
   if (intrin->intrinsic != nir_intrinsic_store_output)
      return false;

   if (nir_intrinsic_io_semantics(intrin).location != FRAG_RESULT_SAMPLE_MASK)
      return false;

   b->cursor = nir_before_instr(&intrin->instr);

   nir_def *orig = nir_load_sample_mask(b);
   nir_def *new = nir_b32csel(b, nir_load_multisampled_pan(b),
                               intrin->src[0].ssa, orig);
   nir_src_rewrite(&intrin->src[0], new);

   return true;
}


/* --- Midgard Uniform-Keyed Hot-Path Fragment Specialization --- */

static bool
pan_spec_debug_enabled(void)
{
   static int cached = -1;
   if (cached < 0)
      cached = getenv("PAN_SPEC_DEBUG") != NULL;
   return cached != 0;
}

static bool
pan_spec_is_cmp_op(nir_op op, bool *is_int)
{
   switch (op) {
   case nir_op_flt:
   case nir_op_fge:
   case nir_op_feq:
   case nir_op_fneu:
      *is_int = false;
      return true;
   case nir_op_ilt:
   case nir_op_ige:
   case nir_op_ieq:
   case nir_op_ine:
      *is_int = true;
      return true;
   default:
      return false;
   }
}

static void
pan_spec_unwrap_mov_vec(nir_def **def, unsigned *swiz)
{
   for (unsigned depth = 0; depth < 8; depth++) {
      nir_instr *instr = nir_def_instr(*def);
      if (instr->type != nir_instr_type_alu)
         break;
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op == nir_op_mov && *swiz < alu->def.num_components) {
         *swiz = alu->src[0].swizzle[*swiz];
         *def = alu->src[0].src.ssa;
      } else if ((alu->op == nir_op_vec2 || alu->op == nir_op_vec3 ||
                  alu->op == nir_op_vec4) &&
                 *swiz < nir_op_infos[alu->op].num_inputs) {
         unsigned s = *swiz;
         *swiz = alu->src[s].swizzle[0];
         *def = alu->src[s].src.ssa;
      } else {
         break;
      }
   }
}

static bool
pan_spec_match_ubo(nir_def *def, unsigned swiz, uint8_t *ubo_idx,
                   uint32_t *byte_off, bool *i2f_wrap)
{
   *i2f_wrap = false;
   pan_spec_unwrap_mov_vec(&def, &swiz);
   nir_instr *instr = nir_def_instr(def);

   /* Handle float(int_ubo) as in pass_blur_enabled > 0.5 */
   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op == nir_op_i2f32 && alu->def.bit_size == 32 &&
          swiz < alu->def.num_components) {
         swiz = alu->src[0].swizzle[swiz];
         def = alu->src[0].src.ssa;
         pan_spec_unwrap_mov_vec(&def, &swiz);
         instr = nir_def_instr(def);
         *i2f_wrap = true;
      } else {
         return false;
      }
   }

   if (instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic != nir_intrinsic_load_ubo || intr->def.bit_size != 32)
      return false;
   if (swiz >= intr->def.num_components)
      return false;

   if (intr->src[0].ssa->num_components != 1 ||
       intr->src[1].ssa->num_components != 1 ||
       !nir_src_is_const(intr->src[0]) || !nir_src_is_const(intr->src[1]))
      return false;

   uint64_t idx = nir_src_as_uint(intr->src[0]);
   uint64_t off = nir_src_as_uint(intr->src[1]) + (uint64_t)swiz * 4u;
   if (idx >= PIPE_MAX_CONSTANT_BUFFERS || off > 65532u || (off & 3u))
      return false;

   *ubo_idx = (uint8_t)idx;
   *byte_off = (uint32_t)off;
   return true;
}

static bool
pan_spec_match_cmp_lane(nir_instr *instr, unsigned lane,
                        struct pan_spec_pred *out)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->def.bit_size != 1 || lane >= alu->def.num_components)
      return false;

   bool is_int = false;
   if (!pan_spec_is_cmp_op(alu->op, &is_int))
      return false;

   nir_def *s0 = alu->src[0].src.ssa;
   nir_def *s1 = alu->src[1].src.ssa;
   unsigned w0 = alu->src[0].swizzle[lane];
   unsigned w1 = alu->src[1].swizzle[lane];

   uint8_t ua = 0, ub = 0;
   uint32_t oa = 0, ob = 0;
   bool i2f_a = false, i2f_b = false;
   bool a_is_ubo = pan_spec_match_ubo(s0, w0, &ua, &oa, &i2f_a);
   bool b_is_ubo = pan_spec_match_ubo(s1, w1, &ub, &ob, &i2f_b);

   memset(out, 0, sizeof(*out));
   out->op = (uint16_t)alu->op;
   out->is_int = is_int ? 1 : 0;

   if (a_is_ubo && b_is_ubo) {
      if (i2f_a || i2f_b)
         return false;
      out->ubo_a = ua;
      out->ubo_b = ub;
      out->off_a = oa;
      out->off_b_or_imm = ob;
      out->is_b_ubo = 1;
      return true;
   }

   if (a_is_ubo) {
      nir_def *cd = s1;
      unsigned cw = w1;
      pan_spec_unwrap_mov_vec(&cd, &cw);
      nir_instr *ci = nir_def_instr(cd);
      if (ci->type != nir_instr_type_load_const || cd->bit_size != 32 ||
          cw >= cd->num_components)
         return false;
      out->ubo_a = ua;
      out->off_a = oa;
      out->off_b_or_imm = nir_instr_as_load_const(ci)->value[cw].u32;
      if (i2f_a)
         out->flags |= PAN_SPEC_FLAG_A_I2F;
      return true;
   }

   if (b_is_ubo) {
      nir_def *cd = s0;
      unsigned cw = w0;
      pan_spec_unwrap_mov_vec(&cd, &cw);
      nir_instr *ci = nir_def_instr(cd);
      if (ci->type != nir_instr_type_load_const || cd->bit_size != 32 ||
          cw >= cd->num_components)
         return false;
      out->ubo_a = ub;
      out->off_a = ob;
      out->off_b_or_imm = nir_instr_as_load_const(ci)->value[cw].u32;
      out->flags |= PAN_SPEC_FLAG_SWAP;
      if (i2f_b)
         out->flags |= PAN_SPEC_FLAG_A_I2F;
      return true;
   }

   return false;
}

static bool
pan_spec_pred_equal(const struct pan_spec_pred *a,
                    const struct pan_spec_pred *b)
{
   return a->ubo_a == b->ubo_a && a->ubo_b == b->ubo_b &&
          a->op == b->op && a->flags == b->flags &&
          a->is_b_ubo == b->is_b_ubo && a->is_int == b->is_int &&
          a->off_a == b->off_a && a->off_b_or_imm == b->off_b_or_imm;
}

static void
pan_spec_add_pred(struct panfrost_uncompiled_shader *so,
                  const struct pan_spec_pred *p)
{
   if (so->num_spec_preds >= PAN_MAX_SPEC_PREDS)
      return;
   for (unsigned i = 0; i < so->num_spec_preds; i++) {
      if (pan_spec_pred_equal(&so->spec_preds[i], p))
         return;
   }
   so->spec_preds[so->num_spec_preds++] = *p;
}

static void
pan_spec_collect_expr(struct panfrost_uncompiled_shader *so,
                      nir_def *def, unsigned lane,
                      struct set *visited, unsigned depth)
{
   if (depth > 16 || so->num_spec_preds >= PAN_MAX_SPEC_PREDS)
      return;
   if (lane >= def->num_components)
      lane = 0;

   uintptr_t key = ((uintptr_t)def) ^ ((uintptr_t)(lane + 1) * 0x100000003ull);
   if (_mesa_set_search(visited, (void *)key))
      return;
   _mesa_set_add(visited, (void *)key);

   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_phi) {
      nir_phi_instr *phi = nir_instr_as_phi(instr);
      nir_foreach_phi_src(psrc, phi)
         pan_spec_collect_expr(so, psrc->src.ssa, lane, visited, depth + 1);
      return;
   }
   if (instr->type != nir_instr_type_alu)
      return;

   struct pan_spec_pred p;
   if (pan_spec_match_cmp_lane(instr, lane, &p)) {
      pan_spec_add_pred(so, &p);
      return;
   }

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   case nir_op_mov:
   case nir_op_inot:
   case nir_op_ior:
   case nir_op_iand:
   case nir_op_ixor:
   case nir_op_bcsel:
      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
         unsigned sl = alu->src[i].swizzle[lane];
         pan_spec_collect_expr(so, alu->src[i].src.ssa, sl, visited, depth + 1);
      }
      break;
   case nir_op_vec2:
   case nir_op_vec3:
   case nir_op_vec4:
      if (lane < nir_op_infos[alu->op].num_inputs) {
         unsigned sl = alu->src[lane].swizzle[0];
         pan_spec_collect_expr(so, alu->src[lane].src.ssa, sl, visited, depth + 1);
      }
      break;
   default:
      break;
   }
}

static void
pan_spec_count_cf(const struct exec_list *list, unsigned *instrs, bool *has_tex)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_block) {
         nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
            (*instrs)++;
            if (instr->type == nir_instr_type_tex)
               *has_tex = true;
         }
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         pan_spec_count_cf(&nif->then_list, instrs, has_tex);
         pan_spec_count_cf(&nif->else_list, instrs, has_tex);
      } else if (node->type == nir_cf_node_loop) {
         pan_spec_count_cf(&nir_cf_node_as_loop(node)->body, instrs, has_tex);
      }
   }
}

static void
pan_spec_walk_cf(struct panfrost_uncompiled_shader *so,
                 const struct exec_list *list, bool in_loop,
                 struct set *visited)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (so->num_spec_preds >= PAN_MAX_SPEC_PREDS)
         return;
      if (node->type == nir_cf_node_loop) {
         pan_spec_walk_cf(so, &nir_cf_node_as_loop(node)->body, true, visited);
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         unsigned instrs = 0;
         bool has_tex = false;
         pan_spec_count_cf(&nif->then_list, &instrs, &has_tex);
         pan_spec_count_cf(&nif->else_list, &instrs, &has_tex);
         if (in_loop || has_tex || instrs >= 15)
            pan_spec_collect_expr(so, nif->condition.ssa, 0, visited, 0);
         pan_spec_walk_cf(so, &nif->then_list, in_loop, visited);
         pan_spec_walk_cf(so, &nif->else_list, in_loop, visited);
      }
   }
}

static void
pan_spec_walk_bcsel(struct panfrost_uncompiled_shader *so,
                    const struct exec_list *list, bool want_in_loop,
                    bool in_loop, struct set *visited)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (so->num_spec_preds >= PAN_MAX_SPEC_PREDS)
         return;
      if (node->type == nir_cf_node_loop) {
         pan_spec_walk_bcsel(so, &nir_cf_node_as_loop(node)->body,
                             want_in_loop, true, visited);
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         pan_spec_walk_bcsel(so, &nif->then_list, want_in_loop, in_loop, visited);
         pan_spec_walk_bcsel(so, &nif->else_list, want_in_loop, in_loop, visited);
      } else if (node->type == nir_cf_node_block && in_loop == want_in_loop) {
         nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
            if (so->num_spec_preds >= PAN_MAX_SPEC_PREDS)
               return;
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op != nir_op_bcsel)
               continue;
            unsigned nc = alu->def.num_components;
            for (unsigned c = 0; c < nc; c++) {
               unsigned sl = alu->src[0].swizzle[c];
               pan_spec_collect_expr(so, alu->src[0].src.ssa, sl, visited, 0);
            }
         }
      }
   }
}

static void
panfrost_collect_spec_preds(struct panfrost_uncompiled_shader *so)
{
   so->num_spec_preds = 0;
   if (so->nir->info.stage != MESA_SHADER_FRAGMENT ||
       so->nir->info.num_ubos == 0)
      return;

   struct set *visited = _mesa_pointer_set_create(NULL);
   nir_function_impl *impl = nir_shader_get_entrypoint(so->nir);
   /* Pass 1: nir_if conditions (loops first, then heavy branches). */
   pan_spec_walk_cf(so, &impl->body, false, visited);
   /* Pass 2: ONLY on already-heavy shaders (num_spec_preds > 0), also pick
    * up uniform predicates folded into bcsel by peephole_select (e.g.
    * uYCoordScale < 0.0 and pass_blur_enabled > 0.5). */
   if (so->num_spec_preds > 0) {
      pan_spec_walk_bcsel(so, &impl->body, true, false, visited);
      pan_spec_walk_bcsel(so, &impl->body, false, false, visited);
   }
   _mesa_set_destroy(visited, NULL);

   if (pan_spec_debug_enabled() && so->num_spec_preds > 0) {
      fprintf(stderr, "[PAN_SPEC] collect num=%u num_ubos=%u\n",
              so->num_spec_preds, so->nir->info.num_ubos);
      for (unsigned i = 0; i < so->num_spec_preds; i++) {
         const struct pan_spec_pred *pp = &so->spec_preds[i];
         fprintf(stderr, "  [%2u] ubo%u+0x%x op=%s %s(u%u:0x%x) flags=%u int=%u\n",
                 i, pp->ubo_a, pp->off_a, nir_op_infos[pp->op].name,
                 pp->is_b_ubo ? "ubo" : "imm", pp->ubo_b, pp->off_b_or_imm,
                 pp->flags, pp->is_int);
      }
   }
}

static bool
pan_spec_read_ubo_u32(struct panfrost_context *ctx, uint8_t ubo_idx,
                      uint32_t off, uint32_t *out)
{
   struct panfrost_constant_buffer *pbuf =
      &ctx->constant_buffer[MESA_SHADER_FRAGMENT];
   if (!(pbuf->enabled_mask & (1u << ubo_idx)))
      return false;

   const struct pipe_constant_buffer *cb = &pbuf->cb[ubo_idx];
   if (off + 4u > cb->buffer_size)
      return false;

   if (cb->user_buffer) {
      memcpy(out, (const uint8_t *)cb->user_buffer + off, 4);
      return true;
   }

   if (cb->buffer) {
      if (cb->buffer->bind & (PIPE_BIND_SHADER_BUFFER |
                              PIPE_BIND_STREAM_OUTPUT |
                              PIPE_BIND_RENDER_TARGET))
         return false;

      struct panfrost_resource *rsrc = pan_resource(cb->buffer);
      if (!rsrc->bo || !rsrc->bo->ptr.cpu)
         return false;

      /* Never read a BO that has a pending GPU writer in this context. */
      if (ctx->writers && _mesa_hash_table_search(ctx->writers, rsrc))
         return false;

      uint64_t bo_off = (uint64_t)cb->buffer_offset + off;
      if (bo_off + 4u > panfrost_bo_size(rsrc->bo))
         return false;

      memcpy(out, (const uint8_t *)rsrc->bo->ptr.cpu + bo_off, 4);
      return true;
   }

   return false;
}

static bool
pan_spec_eval_pred(const struct pan_spec_pred *p, uint32_t raw_a, uint32_t raw_b)
{
   if (p->is_int) {
      int32_t a = (int32_t)raw_a;
      int32_t b = (int32_t)raw_b;
      if (p->flags & PAN_SPEC_FLAG_SWAP) {
         int32_t t = a; a = b; b = t;
      }
      switch ((nir_op)p->op) {
      case nir_op_ilt: return a < b;
      case nir_op_ige: return a >= b;
      case nir_op_ieq: return a == b;
      case nir_op_ine: return a != b;
      default: return false;
      }
   } else {
      float a = (p->flags & PAN_SPEC_FLAG_A_I2F) ? (float)(int32_t)raw_a : uif(raw_a);
      float b = uif(raw_b);
      if (p->flags & PAN_SPEC_FLAG_SWAP) {
         float t = a; a = b; b = t;
      }
      switch ((nir_op)p->op) {
      case nir_op_flt:  return a < b;
      case nir_op_fge:  return a >= b;
      case nir_op_feq:  return a == b;
      case nir_op_fneu: return a != b;
      default: return false;
      }
   }
}

static void
panfrost_apply_spec_preds(nir_shader *s,
                          const struct panfrost_uncompiled_shader *uncompiled,
                          const struct panfrost_fs_key *key)
{
   if (!uncompiled || uncompiled->num_spec_preds == 0 || !key->spec_valid_mask)
      return;

   nir_foreach_function_impl(impl, s) {
      bool changed = false;
      unsigned replaced_lanes = 0;
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->def.bit_size != 1 || alu->def.num_components > 4)
               continue;
            bool is_int = false;
            if (!pan_spec_is_cmp_op(alu->op, &is_int))
               continue;

            unsigned nc = alu->def.num_components;
            bool matched[4] = {false, false, false, false};
            bool vals[4] = {false, false, false, false};
            unsigned nmatch = 0;

            for (unsigned c = 0; c < nc; c++) {
               struct pan_spec_pred tmp;
               if (!pan_spec_match_cmp_lane(instr, c, &tmp))
                  continue;
               for (unsigned i = 0; i < uncompiled->num_spec_preds; i++) {
                  if (!(key->spec_valid_mask & (1u << i)))
                     continue;
                  if (pan_spec_pred_equal(&tmp, &uncompiled->spec_preds[i])) {
                     matched[c] = true;
                     vals[c] = (key->spec_mask >> i) & 1u;
                     nmatch++;
                     break;
                  }
               }
            }

            if (nmatch == 0)
               continue;

            if (nmatch == nc) {
               b.cursor = nir_before_instr(instr);
               nir_const_value cv[4];
               memset(cv, 0, sizeof(cv));
               for (unsigned c = 0; c < nc; c++)
                  cv[c].b = vals[c];
               nir_def *imm = nir_build_imm(&b, nc, 1, cv);
               nir_def_replace(&alu->def, imm);
               replaced_lanes += nmatch;
               changed = true;
            } else {
               b.cursor = nir_after_instr(instr);
               nir_def *comps[4];
               for (unsigned c = 0; c < nc; c++) {
                  comps[c] = matched[c] ? nir_imm_bool(&b, vals[c])
                                        : nir_channel(&b, &alu->def, c);
               }
               nir_def *vec = nir_vec(&b, comps, nc);
               nir_def_rewrite_uses_after(&alu->def, vec);
               replaced_lanes += nmatch;
               changed = true;
            }
         }
      }
      if (changed) {
         if (pan_spec_debug_enabled())
            fprintf(stderr, "[PAN_SPEC] applied valid=0x%x mask=0x%x lanes=%u\n",
                    key->spec_valid_mask, key->spec_mask, replaced_lanes);
         nir_progress(true, impl, nir_metadata_control_flow);
      } else {
         nir_no_progress(impl);
      }
   }
}

static void
panfrost_shader_compile(struct panfrost_screen *screen,
                        const struct panfrost_uncompiled_shader *uncompiled,
                        const nir_shader *ir,
                        struct util_debug_callback *dbg,
                        struct panfrost_shader_key *key, unsigned req_local_mem,
                        struct panfrost_shader_binary *out)
{
   PAN_TRACE_FUNC(PAN_TRACE_GL_SHADER);

   struct panfrost_device *dev = pan_device(&screen->base);

   nir_shader *s = nir_shader_clone(NULL, ir);

   /* While graphics shaders are preprocessed at CSO create time, compute
    * kernels are not preprocessed until they're cloned since the driver does
    * not get ownership of the NIR from compute CSOs. Do this preprocessing now.
    * Compute CSOs call this function during create time, so preprocessing
    * happens at CSO create time regardless.
    */
   if (mesa_shader_stage_is_compute(s->info.stage)) {
      pan_preprocess_nir(s, panfrost_device_gpu_id(dev));
      pan_nir_lower_texture_early(s, panfrost_device_gpu_id(dev));
      pan_postprocess_nir(s, panfrost_device_gpu_id(dev));
   }

   struct pan_compile_inputs inputs = {
      .gpu_id = panfrost_device_gpu_id(dev),
      .gpu_variant = dev->kmod.dev->props.gpu_variant,
   };

   /* Lower this early so the backends don't have to worry about it */
   if (s->info.stage == MESA_SHADER_VERTEX) {
      /* No IDVS for internal XFB shaders */
      inputs.no_idvs = s->info.has_transform_feedback_varyings;

      if (s->info.has_transform_feedback_varyings) {
         NIR_PASS(_, s, nir_opt_constant_folding);
         NIR_PASS(_, s, nir_io_add_intrinsic_xfb_info);
         NIR_PASS(_, s, pan_nir_lower_xfb);
      }
   }

   out->binary = UTIL_DYNARRAY_INIT;

   if (s->info.stage == MESA_SHADER_FRAGMENT) {
      if (key->fs.nr_cbufs_for_fragcolor) {
         NIR_PASS(_, s, panfrost_nir_remove_fragcolor_stores,
                  key->fs.nr_cbufs_for_fragcolor);
      }

      if (key->fs.sprite_coord_enable) {
         NIR_PASS(_, s, nir_lower_texcoord_replace_late,
                  key->fs.sprite_coord_enable,
                  true /* point coord is sysval */);
      }

      if (key->fs.clip_plane_enable) {
         NIR_PASS(_, s, nir_lower_clip_fs, key->fs.clip_plane_enable,
                  false, true);
      }

      if (key->fs.line_smooth) {
         NIR_PASS(_, s, nir_lower_poly_line_smooth, 16);
         NIR_PASS(_, s, nir_shader_intrinsics_pass,
                  lower_load_poly_line_smooth_enabled,
                  nir_metadata_control_flow, key);
         NIR_PASS(_, s, nir_lower_alu);
      }

      NIR_PASS(_, s, nir_shader_intrinsics_pass,
               lower_sample_mask_writes, nir_metadata_control_flow, NULL);

      if (s->info.fs.accesses_pixel_local_storage)
         NIR_PASS(_, s, panfrost_nir_lower_pls, screen);
   }

   if (dev->arch <= 5 && s->info.stage == MESA_SHADER_FRAGMENT) {
      inputs.no_fp16_accum = key->fs.no_fp16_accum ||
                             (dev->debug & PAN_DBG_NOFP16) ||
                             (uncompiled && uncompiled->fragcolor_lowered);
      if (key->fs.spec_valid_mask)
         panfrost_apply_spec_preds(s, uncompiled, &key->fs);

      NIR_PASS(_, s, pan_nir_lower_framebuffer, key->fs.rt_formats,
               pan_raw_format_mask_midgard(key->fs.rt_formats), 0,
               panfrost_device_gpu_prod_id(dev) < 0x700);
   }

   if (s->info.stage == MESA_SHADER_VERTEX) {
      NIR_PASS(_, s, nir_inline_sysval,
               nir_intrinsic_load_noperspective_varyings_pan,
               key->vs.noperspective_varyings);
   }

   NIR_PASS(_, s, panfrost_nir_lower_sysvals, dev->arch, &out->sysvals);

   /* For now, we only allow pushing the default UBO 0, and the sysval UBO (if
    * present). Both of these are mapped on the CPU, but other UBOs are not.
    * When we switch to pushing UBOs with a compute kernel (or CSF instructions)
    * we can relax this. */
   assert(s->info.first_ubo_is_default_ubo);
   inputs.pushable_ubos = BITFIELD_BIT(0);

   if (out->sysvals.sysval_count != 0) {
      inputs.pushable_ubos |= BITFIELD_BIT(PAN_UBO_SYSVALS);
   }

   /* Lower resource indices */
   NIR_PASS(_, s, panfrost_nir_lower_res_indices, &inputs);
   pan_nir_lower_texture_late(s, inputs.gpu_id);

   /* nir_opt_varyings is replacing all flat highp types with float32, we need
    * to figure out the varying types ourselves */
   inputs.trust_varying_flat_highp_types = false;
   struct pan_varying_layout varyings_layout;
   /* TODO: wire up VS layout in FS when linked together */
   if (s->info.stage == MESA_SHADER_VERTEX) {
      pan_varying_collect_formats(&varyings_layout, s,
                                  inputs.gpu_id,
                                  inputs.trust_varying_flat_highp_types, false);
      pan_build_varying_layout_compact(&varyings_layout, s, inputs.gpu_id);
      inputs.varying_layout = &varyings_layout;
   }

   if (dev->arch >= 9) {
      inputs.valhall.use_ld_var_buf = inputs.varying_layout &&
         inputs.varying_layout->generic_size_B <= pan_ld_var_buf_off_size(dev->arch);
      /* Always enable this for GL, it avoids crashes when using unbound
       * resources. */
      inputs.robust_descriptors = true;
   }

   screen->vtbl.compile_shader(s, &inputs, &out->binary, &out->info);

   /* Report stats only if we really got the shader compiled */
   if (out->binary.size > 0) {
      if (s->info.stage == MESA_SHADER_VERTEX && out->info.vs.idvs) {
         pan_stats_util_debug(dbg, "MESA_SHADER_POSITION",
                              &out->info.stats);
         pan_stats_util_debug(dbg, "MESA_SHADER_VERTEX",
                              &out->info.stats_idvs_varying);
      } else {
         pan_stats_util_debug(dbg, mesa_shader_stage_name(s->info.stage),
                              &out->info.stats);
      }
   }

   assert(req_local_mem >= out->info.wls_size);
   out->info.wls_size = req_local_mem;

   /* In both clone and tgsi_to_nir paths, the shader is ralloc'd against
    * a NULL context
    */
   ralloc_free(s);
}

static void
panfrost_shader_get(struct pipe_screen *pscreen,
                    struct panfrost_pool *shader_pool,
                    struct panfrost_pool *desc_pool,
                    struct panfrost_uncompiled_shader *uncompiled,
                    struct util_debug_callback *dbg,
                    struct panfrost_compiled_shader *state,
                    unsigned req_local_mem)
{
   struct panfrost_screen *screen = pan_screen(pscreen);
   struct panfrost_device *dev = pan_device(pscreen);

   struct panfrost_shader_binary res = {0};

   /* Try to retrieve the variant from the disk cache. If that fails,
    * compile a new variant and store in the disk cache for later reuse.
    */
   if (!panfrost_disk_cache_retrieve(screen->disk_cache, uncompiled,
                                     &state->key, &res)) {
      panfrost_shader_compile(screen, uncompiled, uncompiled->nir, dbg, &state->key,
                              req_local_mem, &res);

      panfrost_disk_cache_store(screen->disk_cache, uncompiled, &state->key,
                                &res);
   }

   state->info = res.info;
   state->sysvals = res.sysvals;

   if (res.binary.size) {
      state->bin = panfrost_pool_take_ref(
         shader_pool,
         pan_pool_upload_aligned(&shader_pool->base, res.binary.data,
                                 res.binary.size, 128));
   }

   util_dynarray_fini(&res.binary);

   /* Don't upload RSD for fragment shaders since they need draw-time
    * merging for e.g. depth/stencil/alpha. RSDs are replaced by simpler
    * shader program descriptors on Valhall, which can be preuploaded even
    * for fragment shaders. */
   bool upload =
      !(uncompiled->nir->info.stage == MESA_SHADER_FRAGMENT && dev->arch <= 7);
   screen->vtbl.prepare_shader(state, desc_pool, upload);

   panfrost_analyze_sysvals(state);
}

static void
panfrost_build_vs_key(struct panfrost_context *ctx,
                      struct panfrost_vs_key *key,
                      struct panfrost_uncompiled_shader *uncompiled)
{
   struct panfrost_uncompiled_shader *fs = ctx->uncompiled[MESA_SHADER_FRAGMENT];

   assert(fs != NULL && "too early");
   key->noperspective_varyings = fs->noperspective_varyings;
}

static void
panfrost_build_fs_key(struct panfrost_context *ctx,
                      struct panfrost_fs_key *key,
                      struct panfrost_uncompiled_shader *uncompiled)
{
   const nir_shader *nir = uncompiled->nir;

   struct panfrost_device *dev = pan_device(ctx->base.screen);
   struct pipe_framebuffer_state *fb = &ctx->pipe_framebuffer;
   struct pipe_rasterizer_state *rast = (void *)ctx->rasterizer;

   /* gl_FragColor lowering needs the number of colour buffers */
   if (uncompiled->fragcolor_lowered) {
      key->nr_cbufs_for_fragcolor = fb->nr_cbufs;
   }

   /* Point sprite lowering needed on Bifrost and newer */
   if (dev->arch >= 6 && rast && ctx->active_prim == MESA_PRIM_POINTS) {
      key->sprite_coord_enable = rast->sprite_coord_enable;
   }

   /* User clip plane lowering needed everywhere */
   if (rast) {
      key->clip_plane_enable = rast->clip_plane_enable;

      if (u_reduced_prim(ctx->active_prim) == MESA_PRIM_LINES)
         key->line_smooth = rast->line_smooth;
   }

   if (dev->arch <= 5) {
      u_foreach_bit(i, (nir->info.outputs_read >> FRAG_RESULT_DATA0)) {
         enum pipe_format fmt = PIPE_FORMAT_R8G8B8A8_UNORM;

         if ((fb->nr_cbufs > i) && fb->cbufs[i].texture)
            fmt = fb->cbufs[i].format;

         if (pan_blendable_formats_v6[fmt].internal)
            fmt = PIPE_FORMAT_NONE;

         key->rt_formats[i] = fmt;
      }

      for (unsigned i = 0; i < fb->nr_cbufs; i++) {
         if (!fb->cbufs[i].texture)
            continue;
         const struct util_format_description *desc =
            util_format_description(fb->cbufs[i].format);
         int first = util_format_get_first_non_void_channel(fb->cbufs[i].format);
         if (first < 0 ||
             desc->channel[first].type != UTIL_FORMAT_TYPE_UNSIGNED ||
             !desc->channel[first].normalized ||
             desc->channel[first].size > 8) {
            key->no_fp16_accum = true;
            break;
         }
      }

      for (unsigned i = 0; i < uncompiled->num_spec_preds; i++) {
         const struct pan_spec_pred *p = &uncompiled->spec_preds[i];
         uint32_t raw_a = 0, raw_b = 0;
         if (!pan_spec_read_ubo_u32(ctx, p->ubo_a, p->off_a, &raw_a))
            continue;
         if (p->is_b_ubo) {
            if (!pan_spec_read_ubo_u32(ctx, p->ubo_b, p->off_b_or_imm, &raw_b))
               continue;
         } else {
            raw_b = p->off_b_or_imm;
         }
         key->spec_valid_mask |= (uint16_t)(1u << i);
         if (pan_spec_eval_pred(p, raw_a, raw_b))
            key->spec_mask |= (uint16_t)(1u << i);
      }
      if (pan_spec_debug_enabled() && uncompiled->num_spec_preds > 0 && getenv("PAN_SPEC_DEBUG_VERBOSE"))
         fprintf(stderr, "[PAN_SPEC] build_key num=%u valid=0x%x mask=0x%x enabled=0x%x\n",
                 uncompiled->num_spec_preds, key->spec_valid_mask, key->spec_mask,
                 ctx->constant_buffer[MESA_SHADER_FRAGMENT].enabled_mask);
   }
}

static void
panfrost_build_key(struct panfrost_context *ctx,
                   struct panfrost_shader_key *key,
                   struct panfrost_uncompiled_shader *uncompiled)
{
   const nir_shader *nir = uncompiled->nir;

   switch (nir->info.stage) {
   case MESA_SHADER_VERTEX:
      panfrost_build_vs_key(ctx, &key->vs, uncompiled);
      break;
   case MESA_SHADER_FRAGMENT:
      panfrost_build_fs_key(ctx, &key->fs, uncompiled);
      break;
   default:
      break;
   }
}

static struct panfrost_compiled_shader *
panfrost_new_variant_locked(struct panfrost_context *ctx,
                            struct panfrost_uncompiled_shader *uncompiled,
                            struct panfrost_shader_key *key)
{
   struct panfrost_device *dev = pan_device(ctx->base.screen);
   struct panfrost_compiled_shader *prog = panfrost_alloc_variant(uncompiled);

   *prog = (struct panfrost_compiled_shader){
      .key = *key,
      .stream_output = uncompiled->stream_output,
   };

   panfrost_shader_get(ctx->base.screen, &ctx->shaders, &ctx->descs, uncompiled,
                       &ctx->base.debug, prog, 0);

   prog->earlyzs = pan_earlyzs_analyze(&prog->info, dev->arch);

   return prog;
}

static void
panfrost_bind_shader_state(struct pipe_context *pctx, void *hwcso,
                           mesa_shader_stage type)
{
   struct panfrost_context *ctx = pan_context(pctx);
   ctx->uncompiled[type] = hwcso;
   ctx->prog[type] = NULL;

   ctx->dirty |= PAN_DIRTY_TLS_SIZE;
   ctx->dirty_shader[type] |= PAN_DIRTY_STAGE_SHADER;

   if (hwcso)
      panfrost_update_shader_variant(ctx, type);
}

void
panfrost_update_shader_variant(struct panfrost_context *ctx,
                               mesa_shader_stage type)
{
   /* No shader variants for compute */
   if (type == MESA_SHADER_COMPUTE)
      return;

   /* We need linking information, defer this */
   if ((type == MESA_SHADER_FRAGMENT && !ctx->uncompiled[MESA_SHADER_VERTEX]) ||
       (type == MESA_SHADER_VERTEX && !ctx->uncompiled[MESA_SHADER_FRAGMENT]))
      return;

   /* Also defer, happens with GALLIUM_HUD */
   if (!ctx->uncompiled[type])
      return;

   /* Match the appropriate variant */
   struct panfrost_uncompiled_shader *uncompiled = ctx->uncompiled[type];
   struct panfrost_compiled_shader *compiled = NULL;

   simple_mtx_lock(&uncompiled->lock);

   struct panfrost_shader_key key = {0};
   panfrost_build_key(ctx, &key, uncompiled);

   util_dynarray_foreach(&uncompiled->variants, struct panfrost_compiled_shader,
                         so) {
      if (memcmp(&key, &so->key, sizeof(key)) == 0) {
         compiled = so;
         break;
      }
   }

   if (compiled == NULL)
      compiled = panfrost_new_variant_locked(ctx, uncompiled, &key);

   ctx->prog[type] = compiled;

   simple_mtx_unlock(&uncompiled->lock);
}

static void
panfrost_bind_vs_state(struct pipe_context *pctx, void *hwcso)
{
   panfrost_bind_shader_state(pctx, hwcso, MESA_SHADER_VERTEX);

   /* Fragment shaders are linked with vertex shaders */
   struct panfrost_context *ctx = pan_context(pctx);
   panfrost_update_shader_variant(ctx, MESA_SHADER_FRAGMENT);
}

static void
panfrost_bind_fs_state(struct pipe_context *pctx, void *hwcso)
{
   panfrost_bind_shader_state(pctx, hwcso, MESA_SHADER_FRAGMENT);

   /* Vertex shaders are linked with fragment shaders */
   struct panfrost_context *ctx = pan_context(pctx);
   panfrost_update_shader_variant(ctx, MESA_SHADER_VERTEX);
}

static int
glsl_type_size(const struct glsl_type *type, bool bindless)
{
   return glsl_count_attribute_slots(type, false);
}

static void *
panfrost_create_shader_state(struct pipe_context *pctx,
                             const struct pipe_shader_state *cso)
{
   PAN_TRACE_FUNC(PAN_TRACE_GL_SHADER);

   nir_shader *nir = (cso->type == PIPE_SHADER_IR_TGSI)
                        ? tgsi_to_nir(cso->tokens, pctx->screen, false)
                        : cso->ir.nir;

   struct panfrost_uncompiled_shader *so = panfrost_alloc_shader(nir);

   /* The driver gets ownership of the nir_shader for graphics. The NIR is
    * ralloc'd. Free the NIR when we free the uncompiled shader.
    */
   ralloc_steal(so, nir);

   so->stream_output = cso->stream_output;
   so->nir = nir;

   /* PLS lowering is not taken care of by glsl_to_nir(), so do it here. */
   if (nir->info.stage == MESA_SHADER_FRAGMENT &&
       nir->info.fs.accesses_pixel_local_storage) {
      /* Try to optimize the case where inout PLS vars are never
       * read/written to. Needs to be called before
       * nir_lower_io_vars_to_temporaries() because the copy_derefs
       * inserted there prevent us from detecting PLS usage.
       */
      NIR_PASS(_, nir, nir_downgrade_pls_vars);

      /* Lower PLS vars to temporaries before we lower IOs. */
      NIR_PASS(_, nir, nir_lower_io_vars_to_temporaries,
               nir_shader_get_entrypoint(nir), nir_var_any_pixel_local);

      /* We need to lower all the copy_deref's introduced by lower_io_to-
       * _temporaries before calling nir_lower_io.
       */
      NIR_PASS(_, nir, nir_split_var_copies);
      NIR_PASS(_, nir, nir_lower_var_copies);
      NIR_PASS(_, nir, nir_lower_global_vars_to_local);

      /* Lower all PLS IOs. */
      NIR_PASS(_, nir, nir_lower_io, nir_var_any_pixel_local, glsl_type_size,
               0);

      /* Lower and remove dead derefs and variables to clean up the IR. */
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp, NULL);

      /* Re-run gather_info() to get the latest accesses_pixel_local_storage
       * state.
       */
      nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   }

   /* gl_FragColor needs to be lowered before lowering I/O, do that now */
   if (nir->info.stage == MESA_SHADER_FRAGMENT &&
       nir->info.outputs_written & BITFIELD_BIT(FRAG_RESULT_COLOR)) {

      NIR_PASS(_, nir, nir_lower_fragcolor,
               nir->info.fs.color_is_dual_source ? 1 : 8);
      so->fragcolor_lowered = true;
   }

   /* Then run the suite of lowering and optimization, including I/O lowering */
   struct panfrost_device *dev = pan_device(pctx->screen);
   pan_preprocess_nir(nir, panfrost_device_gpu_id(dev));
   pan_nir_lower_texture_early(nir, panfrost_device_gpu_id(dev));

   NIR_PASS(_, nir, nir_lower_io, nir_var_shader_in | nir_var_shader_out,
            glsl_type_size, nir_lower_io_use_interpolated_input_intrinsics);

   pan_postprocess_nir(nir, panfrost_device_gpu_id(dev));

   if (dev->arch <= 5 && nir->info.stage == MESA_SHADER_FRAGMENT)
      panfrost_collect_spec_preds(so);

   if (nir->info.stage == MESA_SHADER_FRAGMENT)
      so->noperspective_varyings =
         pan_nir_collect_noperspective_varyings_fs(nir);

   unsigned attrib_offset = 0;
   if (nir->info.stage == MESA_SHADER_VERTEX && dev->arch <= 7) {
      /* Vertex shaders get passed images through the vertex attribute
       * descriptor array. We need to add an offset to all image intrinsics so
       * they point to the right attribute.
       */
      attrib_offset += util_bitcount64(nir->info.inputs_read);
      NIR_PASS(_, nir, pan_nir_lower_image_index, attrib_offset);
   }
   if (dev->arch >= 6 && dev->arch <= 7) {
      /* Bifrost needs to use attributes to access texel buffers. We place these
       * after images, which are also accessed using attributes. */
      attrib_offset += BITSET_LAST_BIT(nir->info.images_used);
      NIR_PASS(_, nir, pan_nir_lower_texel_buffer_fetch_index, attrib_offset);
   }

   /* If this shader uses transform feedback, compile the transform
    * feedback program. This is a special shader variant.
    */
   struct panfrost_context *ctx = pan_context(pctx);

   if (so->nir->xfb_info) {
      so->xfb = calloc(1, sizeof(struct panfrost_compiled_shader));
      so->xfb->key.vs.is_xfb = true;

      panfrost_shader_get(ctx->base.screen, &ctx->shaders, &ctx->descs, so,
                          &ctx->base.debug, so->xfb, 0);

      /* Since transform feedback is handled via the transform
       * feedback program, the original program no longer uses XFB
       */
      nir->info.has_transform_feedback_varyings = false;
   }

   /* Compile the program. We don't use vertex shader keys, so there will
    * be no further vertex shader variants. We do have fragment shader
    * keys, but we can still compile with a default key that will work most
    * of the time.
    */
   struct panfrost_shader_key key = {0};

   /* gl_FragColor lowering needs the number of colour buffers on desktop
    * GL, where it acts as an implicit broadcast to all colour buffers.
    *
    * However, gl_FragColor is a legacy feature, so assume that if
    * gl_FragColor is used, there is only a single render target. The
    * implicit broadcast is neither especially useful nor required by GLES.
    */
   if (so->fragcolor_lowered)
      key.fs.nr_cbufs_for_fragcolor = 1;

   /* Creating a CSO is single-threaded, so it's ok to use the
    * locked function without explicitly taking the lock. Creating a
    * default variant acts as a precompile.
    */
   panfrost_new_variant_locked(ctx, so, &key);

   return so;
}

static void
panfrost_delete_shader_state(struct pipe_context *pctx, void *so)
{
   struct panfrost_uncompiled_shader *cso =
      (struct panfrost_uncompiled_shader *)so;

   util_dynarray_foreach(&cso->variants, struct panfrost_compiled_shader, so) {
      panfrost_bo_unreference(so->bin.bo);
      panfrost_bo_unreference(so->state.bo);
      panfrost_bo_unreference(so->linkage.bo);
   }

   if (cso->xfb) {
      panfrost_bo_unreference(cso->xfb->bin.bo);
      panfrost_bo_unreference(cso->xfb->state.bo);
      panfrost_bo_unreference(cso->xfb->linkage.bo);
      free(cso->xfb);
   }

   simple_mtx_destroy(&cso->lock);

   ralloc_free(so);
}

/*
 * Create a compute CSO. As compute kernels do not require variants, they are
 * precompiled, creating both the uncompiled and compiled shaders now.
 */
static void *
panfrost_create_compute_state(struct pipe_context *pctx,
                              const struct pipe_compute_state *cso)
{
   struct panfrost_context *ctx = pan_context(pctx);
   struct panfrost_uncompiled_shader *so = panfrost_alloc_shader(cso->prog);
   struct panfrost_compiled_shader *v = panfrost_alloc_variant(so);
   memset(v, 0, sizeof *v);

   assert(cso->ir_type == PIPE_SHADER_IR_NIR && "TGSI kernels unsupported");

   panfrost_shader_get(pctx->screen, &ctx->shaders, &ctx->descs, so,
                       &ctx->base.debug, v, cso->static_shared_mem);

   /* The NIR becomes invalid after this. For compute kernels, we never
    * need to access it again. Don't keep a dangling pointer around.
    */
   ralloc_free((void *)so->nir);
   so->nir = NULL;

   return so;
}

static void
panfrost_bind_compute_state(struct pipe_context *pipe, void *cso)
{
   struct panfrost_context *ctx = pan_context(pipe);
   struct panfrost_uncompiled_shader *uncompiled = cso;

   ctx->uncompiled[MESA_SHADER_COMPUTE] = uncompiled;

   ctx->prog[MESA_SHADER_COMPUTE] =
      uncompiled ? util_dynarray_begin(&uncompiled->variants) : NULL;
}

static void
panfrost_get_compute_state_info(struct pipe_context *pipe, void *cso,
                                struct pipe_compute_state_object_info *info)
{
   struct panfrost_device *dev = pan_device(pipe->screen);
   struct panfrost_uncompiled_shader *uncompiled = cso;
   struct panfrost_compiled_shader *cs =
      util_dynarray_begin(&uncompiled->variants);

   info->max_threads = pan_compute_max_thread_count(&dev->kmod.dev->props,
                                                    cs->info.work_reg_count);
   info->private_memory = cs->info.tls_size;
   info->simd_sizes = pan_subgroup_size(dev->arch);
   info->preferred_simd_size = info->simd_sizes;
}

void
panfrost_shader_context_init(struct pipe_context *pctx)
{
   pctx->create_vs_state = panfrost_create_shader_state;
   pctx->delete_vs_state = panfrost_delete_shader_state;
   pctx->bind_vs_state = panfrost_bind_vs_state;

   pctx->create_fs_state = panfrost_create_shader_state;
   pctx->delete_fs_state = panfrost_delete_shader_state;
   pctx->bind_fs_state = panfrost_bind_fs_state;

   pctx->create_compute_state = panfrost_create_compute_state;
   pctx->bind_compute_state = panfrost_bind_compute_state;
   pctx->get_compute_state_info = panfrost_get_compute_state_info;
   pctx->delete_compute_state = panfrost_delete_shader_state;
}
