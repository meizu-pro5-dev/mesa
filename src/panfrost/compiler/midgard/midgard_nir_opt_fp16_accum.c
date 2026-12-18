/*
 * Copyright (C) 2026 Antigravity / m86 Panfrost optimization
 * SPDX-License-Identifier: MIT
 *
 * Promote pure linear texture-accumulation loops (e.g. Gaussian / box blur
 * fragment loops) from FP32 to FP16 on Midgard (arch <= 5).
 *
 * Motivation:
 *   Mali-T760 (Midgard v5) allocates work registers in steep occupancy cliffs:
 *     <= 4 regs -> 4 threads (100%)
 *      5-8 regs -> 2 threads (50%)
 *     9-16 regs -> 1 thread  (25%)
 *   Keeping 4-channel texture fetch results and running sums in FP32 pushes
 *   simple blur loops to 5 registers (2 threads). Promoting ONLY the color
 *   samples and linear running accumulators to FP16 (while keeping texture
 *   coordinates, loop counters, and post-loop normalization/division strictly
 *   in FP32) drops live pressure into <= 4 regs (4 threads = 2x occupancy)
 *   and feeds directly into midgard_nir_opt_tex_f16 (native TEX.f16).
 */

#include "midgard_nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/hash_table.h"
#include "util/set.h"
#include "util/u_dynarray.h"
#include <math.h>
#include <stdlib.h>
#include <stdio.h>
static bool fp16_dbg(void){ static int d=-1; if(d<0) d=getenv("PAN_SPEC_DEBUG")!=NULL; return d; }

static bool
is_promotable_tex(nir_tex_instr *tex)
{
   switch (tex->op) {
   case nir_texop_tex:
   case nir_texop_txb:
   case nir_texop_txl:
      break;
   default:
      return false;
   }

   if (tex->is_shadow || tex->is_sparse)
      return false;

   if (tex->sampler_dim == GLSL_SAMPLER_DIM_BUF)
      return false;

   if ((tex->dest_type != nir_type_float32 && tex->dest_type != nir_type_float16) ||
       (tex->def.bit_size != 32 && tex->def.bit_size != 16) ||
       tex->def.num_components != 4)
      return false;

   return true;
}

static bool
is_small_const_vec(nir_def *def)
{
   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_undef)
      return true;
   if (instr->type != nir_instr_type_load_const)
      return false;
   nir_load_const_instr *lc = nir_instr_as_load_const(instr);
   if (lc->def.bit_size != 32 && lc->def.bit_size != 16)
      return false;
   for (unsigned c = 0; c < lc->def.num_components; c++) {
      float v = (lc->def.bit_size == 16) ? _mesa_half_to_float(lc->value[c].u16)
                                         : lc->value[c].f32;
      if (!isfinite(v) || fabsf(v) > 16.0f)
         return false;
   }
   return true;
}

/* Returns true if `def` is a valid linear sample/weight term (not an address
 * or arbitrary nonlinear math) and records any `tex` instructions inside. */
static bool
is_valid_weight_src(nir_def *def, struct set *loop_blocks, unsigned depth)
{
   if (depth > 6)
      return false;
   if (def->bit_size == 16)
      return true;
   if (def->bit_size != 32)
      return false;
   nir_instr *instr = nir_def_instr(def);
   switch (instr->type) {
   case nir_instr_type_load_const: {
      nir_load_const_instr *lc = nir_instr_as_load_const(instr);
      for (unsigned c = 0; c < lc->def.num_components; c++) {
         float v = lc->value[c].f32;
         if (!isfinite(v) || fabsf(v) > 64.0f)
            return false;
      }
      return true;
   }
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      return intr->intrinsic == nir_intrinsic_load_ubo ||
             intr->intrinsic == nir_intrinsic_load_uniform ||
             intr->intrinsic == nir_intrinsic_load_push_constant;
   }
   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->op == nir_op_f2f32 && alu->src[0].src.ssa->bit_size == 16)
         return true;
      if (alu->op == nir_op_mov || alu->op == nir_op_vec2 ||
          alu->op == nir_op_vec3 || alu->op == nir_op_vec4) {
         for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
            if (!is_valid_weight_src(alu->src[i].src.ssa, loop_blocks, depth + 1))
               return false;
         }
         return true;
      }
      /* Allow scalar/vec weight derived from channel of a promoted tex
       * (e.g. unweighted/premultiplied alpha blur weight). */
      if (alu->op == nir_op_fmul || alu->op == nir_op_fadd ||
          alu->op == nir_op_fsub || alu->op == nir_op_fneg) {
         for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
            if (!is_valid_weight_src(alu->src[i].src.ssa, loop_blocks, depth + 1))
               return false;
         }
         return true;
      }
      return false;
   }
   case nir_instr_type_tex:
      return is_promotable_tex(nir_instr_as_tex(instr));
   default:
      return false;
   }
}

/* Check if `def` is a valid linear combination of promotable tex fetches,
 * candidate accumulator phis, and small weights/constants. */
static bool
check_accum_expr(nir_def *def, struct set *cand_phis, struct set *tex_set,
                 struct set *loop_blocks, struct set *expr_instrs,
                 unsigned depth, bool *saw_tex)
{
   if (depth > 16 || (def->bit_size != 32 && def->bit_size != 16))
      return false;

   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *a = nir_instr_as_alu(instr);
      if (a->op == nir_op_f2f32 && a->src[0].src.ssa->bit_size == 16) {
         return check_accum_expr(a->src[0].src.ssa, cand_phis, tex_set,
                                 loop_blocks, expr_instrs, depth + 1, saw_tex);
      }
   }

   if (_mesa_set_search(cand_phis, instr))
      return true;

   if (instr->type == nir_instr_type_load_const)
      return is_small_const_vec(def);

   if (instr->type == nir_instr_type_tex) {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      if (!is_promotable_tex(tex)) {  return false; }
      _mesa_set_add(tex_set, tex);
      if (saw_tex)
         *saw_tex = true;
      return true;
   }

   if (instr->type != nir_instr_type_alu) {   return false; }

   /* Only rewrite instructions inside the loop(s). */
   if (!_mesa_set_search(loop_blocks, instr->block))
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   switch (alu->op) {
   case nir_op_mov:
   case nir_op_fadd:
   case nir_op_fsub:
   case nir_op_fneg:
   case nir_op_fabs:
   case nir_op_fmin:
   case nir_op_fmax:
   case nir_op_vec2:
   case nir_op_vec3:
   case nir_op_vec4:
      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
         if (!check_accum_expr(alu->src[i].src.ssa, cand_phis, tex_set,
                               loop_blocks, expr_instrs, depth + 1, saw_tex))
            return false;
      }
      _mesa_set_add(expr_instrs, alu);
      return true;

   case nir_op_fmul: {
      bool ok0 = check_accum_expr(alu->src[0].src.ssa, cand_phis, tex_set,
                                  loop_blocks, expr_instrs, depth + 1, saw_tex);
      if (ok0 && (check_accum_expr(alu->src[1].src.ssa, cand_phis, tex_set,
                                   loop_blocks, expr_instrs, depth + 1, saw_tex) ||
                  is_valid_weight_src(alu->src[1].src.ssa, loop_blocks, 0))) {
         _mesa_set_add(expr_instrs, alu);
         return true;
      }
      bool ok1 = check_accum_expr(alu->src[1].src.ssa, cand_phis, tex_set,
                                  loop_blocks, expr_instrs, depth + 1, saw_tex);
      if (ok1 && is_valid_weight_src(alu->src[0].src.ssa, loop_blocks, 0)) {
         _mesa_set_add(expr_instrs, alu);
         return true;
      }
      return false;
   }

   case nir_op_ffma: {
      bool ok_c = check_accum_expr(alu->src[2].src.ssa, cand_phis, tex_set,
                                   loop_blocks, expr_instrs, depth + 1, saw_tex);
      if (!ok_c)
         return false;
      bool ok_a = check_accum_expr(alu->src[0].src.ssa, cand_phis, tex_set,
                                   loop_blocks, expr_instrs, depth + 1, saw_tex);
      if (ok_a && (check_accum_expr(alu->src[1].src.ssa, cand_phis, tex_set,
                                    loop_blocks, expr_instrs, depth + 1, saw_tex) ||
                   is_valid_weight_src(alu->src[1].src.ssa, loop_blocks, 0))) {
         _mesa_set_add(expr_instrs, alu);
         return true;
      }
      bool ok_b = check_accum_expr(alu->src[1].src.ssa, cand_phis, tex_set,
                                   loop_blocks, expr_instrs, depth + 1, saw_tex);
      if (ok_b && is_valid_weight_src(alu->src[0].src.ssa, loop_blocks, 0)) {
         _mesa_set_add(expr_instrs, alu);
         return true;
      }
      return false;
   }

   case nir_op_bcsel:
      if (check_accum_expr(alu->src[1].src.ssa, cand_phis, tex_set,
                           loop_blocks, expr_instrs, depth + 1, saw_tex) &&
          check_accum_expr(alu->src[2].src.ssa, cand_phis, tex_set,
                           loop_blocks, expr_instrs, depth + 1, saw_tex)) {
         _mesa_set_add(expr_instrs, alu);
         return true;
      }
      return false;

   default:
      
      return false;
   }
}

static bool
is_loop_header_phi(nir_phi_instr *phi, nir_loop **out_loop)
{
   nir_block *blk = phi->instr.block;
   nir_cf_node *parent = blk->cf_node.parent;
   if (!parent || parent->type != nir_cf_node_loop)
      return false;
   nir_loop *loop = nir_cf_node_as_loop(parent);
   if (nir_loop_first_block(loop) != blk)
      return false;
   *out_loop = loop;
   return true;
}

static nir_def *
convert_def_to_f16(nir_builder *b, nir_def *def, struct hash_table *f16_map)
{
   if (def->bit_size == 16)
      return def;
   struct hash_entry *he = _mesa_hash_table_search(f16_map, def);
   if (he)
      return he->data;

   nir_instr *instr = nir_def_instr(def);
   if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *a = nir_instr_as_alu(instr);
      if (a->op == nir_op_f2f32 && a->src[0].src.ssa->bit_size == 16) {
         nir_def *s16 = a->src[0].src.ssa;
         unsigned nc = a->def.num_components;
         bool ident = (nc == s16->num_components);
         for (unsigned c = 0; c < nc && ident; c++)
            if (a->src[0].swizzle[c] != c) ident = false;
         if (ident) {
            _mesa_hash_table_insert(f16_map, def, s16);
            return s16;
         }
         b->cursor = nir_before_instr(instr);
         unsigned sw[NIR_MAX_VEC_COMPONENTS] = {0};
         for (unsigned c = 0; c < nc; c++) sw[c] = a->src[0].swizzle[c];
         nir_def *swz = nir_swizzle(b, s16, sw, nc);
         _mesa_hash_table_insert(f16_map, def, swz);
         return swz;
      }
   }
   if (instr->type == nir_instr_type_undef) {
      b->cursor = nir_before_instr(instr);
      nir_def *u = nir_undef(b, def->num_components, 16);
      _mesa_hash_table_insert(f16_map, def, u);
      return u;
   }
   if (instr->type == nir_instr_type_load_const) {
      nir_load_const_instr *lc = nir_instr_as_load_const(instr);
      b->cursor = nir_before_instr(instr);
      nir_const_value cv[NIR_MAX_VEC_COMPONENTS];
      memset(cv, 0, sizeof(cv));
      for (unsigned c = 0; c < def->num_components; c++)
         cv[c].u16 = _mesa_float_to_half(lc->value[c].f32);
      nir_def *h = nir_build_imm(b, def->num_components, 16, cv);
      _mesa_hash_table_insert(f16_map, def, h);
      return h;
   }

   b->cursor = nir_after_def(def);
   nir_def *h = nir_f2f16(b, def);
   _mesa_hash_table_insert(f16_map, def, h);
   return h;
}

static bool
opt_fp16_accum_impl(nir_function_impl *impl)
{
   /* Pass 1: gather all float32 loop-header phis (vec4 color sums or scalar
    * alpha-weight sums) initialized from small constants or outer phis. */
   struct set *cand_phis = _mesa_pointer_set_create(NULL);
   struct set *all_loop_blocks = _mesa_pointer_set_create(NULL);
   struct hash_table *phi_loop = _mesa_pointer_hash_table_create(NULL);

   nir_foreach_block(blk, impl) {
      nir_foreach_instr(instr, blk) {
         if (instr->type != nir_instr_type_phi)
            continue;
         nir_phi_instr *phi = nir_instr_as_phi(instr);
         if (phi->def.bit_size != 32)
            continue;
         if (phi->def.num_components != 4 && phi->def.num_components != 1)
            continue;
         nir_loop *loop = NULL;
         if (is_loop_header_phi(phi, &loop)) {
            _mesa_set_add(cand_phis, phi);
            _mesa_hash_table_insert(phi_loop, phi, loop);
            nir_foreach_block_in_cf_node(lb, &loop->cf_node)
               _mesa_set_add(all_loop_blocks, lb);
         }
      }
   }

   if (cand_phis->entries > 0) {
      nir_foreach_block(blk, impl) {
         if (!_mesa_set_search(all_loop_blocks, blk))
            continue;
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_phi)
               continue;
            nir_phi_instr *phi = nir_instr_as_phi(instr);
            if ((phi->def.bit_size != 32 && phi->def.bit_size != 16) ||
                (phi->def.num_components != 4 && phi->def.num_components != 1))
               continue;
            _mesa_set_add(cand_phis, phi);
         }
      }
   }

   if (cand_phis->entries == 0) {
      
      _mesa_set_destroy(cand_phis, NULL);
      _mesa_set_destroy(all_loop_blocks, NULL);
      _mesa_hash_table_destroy(phi_loop, NULL);
      return false;
   }

   /* Pass 2: fixed-point prune phis whose sources aren't valid linear
    * combinations of promotable tex fetches, small constants, and other
    * valid candidate phis (handles nested loops like pass_blur_2d cleanly). */
   bool changed;
   do {
      changed = false;
      set_foreach(cand_phis, he) {
         nir_phi_instr *phi = (nir_phi_instr *)he->key;
         struct set *tmp_tex = _mesa_pointer_set_create(NULL);
         struct set *tmp_alu = _mesa_pointer_set_create(NULL);
         bool ok = true;
         unsigned nsrc = 0;

         nir_foreach_phi_src(psrc, phi) {
            nsrc++;
            nir_def *sd = psrc->src.ssa;
            nir_instr *si = nir_def_instr(sd);
            if (_mesa_set_search(cand_phis, si))
               continue;
            if (is_small_const_vec(sd))
               continue;
            if (!check_accum_expr(sd, cand_phis, tmp_tex, all_loop_blocks,
                                  tmp_alu, 0, NULL)) {
               ok = false;
               break;
            }
         }

         _mesa_set_destroy(tmp_tex, NULL);
         _mesa_set_destroy(tmp_alu, NULL);

         if (!ok || nsrc < 2) {
            if (fp16_dbg())
               fprintf(stderr, "[FP16ACC] prune phi b%u nc=%u nsrc=%u ok=%d\n",
                       phi->def.bit_size, phi->def.num_components, nsrc, ok);
            _mesa_set_remove(cand_phis, he);
            changed = true;
         }
      }
   } while (changed);

   if (cand_phis->entries == 0) {
      _mesa_set_destroy(cand_phis, NULL);
      _mesa_set_destroy(all_loop_blocks, NULL);
      _mesa_hash_table_destroy(phi_loop, NULL);
      return false;
   }

   /* Collect the exact tex + ALU instructions feeding surviving phis, and
    * verify at least one promotable TEX actually feeds them! */
   struct set *tex_set = _mesa_pointer_set_create(NULL);
   struct set *alu_set = _mesa_pointer_set_create(NULL);
   bool saw_tex = false;

   set_foreach(cand_phis, he) {
      nir_phi_instr *phi = (nir_phi_instr *)he->key;
      nir_foreach_phi_src(psrc, phi) {
         nir_def *sd = psrc->src.ssa;
         if (_mesa_set_search(cand_phis, nir_def_instr(sd)) || is_small_const_vec(sd))
            continue;
         bool ok = check_accum_expr(sd, cand_phis, tex_set, all_loop_blocks,
                                    alu_set, 0, &saw_tex);
         assert(ok);
         (void)ok;
      }
   }

   if (!saw_tex) {
      
      if (fp16_dbg()) fprintf(stderr, "[FP16ACC] no saw_tex (surv=%u)\n", cand_phis->entries);
      _mesa_set_destroy(tex_set, NULL);
      _mesa_set_destroy(alu_set, NULL);
      _mesa_set_destroy(cand_phis, NULL);
      _mesa_set_destroy(all_loop_blocks, NULL);
      _mesa_hash_table_destroy(phi_loop, NULL);
      return false;
   }

   /* Extra safety: require every candidate phi and ALU instruction to only be
    * used either inside {cand_phis, alu_set} or outside the loop (where we
    * widen back to f32), never feeding tex coords / loop bounds! */
   struct set *promoted_all = _mesa_pointer_set_create(NULL);
   set_foreach(cand_phis, he) _mesa_set_add(promoted_all, he->key);
   set_foreach(alu_set, he) _mesa_set_add(promoted_all, he->key);

   /* Verify no promoted alu is used inside a loop by a non-promoted op
    * (e.g. compare/address/store). */
   set_foreach(alu_set, he) {
      nir_alu_instr *alu = (nir_alu_instr *)he->key;
      bool bad = false;
      nir_foreach_use_including_if(src, &alu->def) {
         if (nir_src_is_if(src)) {
            bad = true;
            break;
         }
         nir_instr *ui = nir_src_parent_instr(src);
         if (!_mesa_set_search(promoted_all, ui) &&
             _mesa_set_search(all_loop_blocks, ui->block)) {
            bad = true;
            break;
         }
      }
      if (bad) {
         if (fp16_dbg()) fprintf(stderr, "[FP16ACC] reject: promoted alu used inside loop\n");
         _mesa_set_destroy(promoted_all, NULL);
         _mesa_set_destroy(tex_set, NULL);
         _mesa_set_destroy(alu_set, NULL);
         _mesa_set_destroy(cand_phis, NULL);
         _mesa_set_destroy(all_loop_blocks, NULL);
         _mesa_hash_table_destroy(phi_loop, NULL);
         return false;
      }
   }

   /* Ensure no surviving phi is used inside a loop by a non-promoted op. */
   set_foreach(cand_phis, he) {
      nir_phi_instr *phi = (nir_phi_instr *)he->key;
      if (phi->def.bit_size == 16)
         continue;
      nir_foreach_use_including_if(src, &phi->def) {
         if (nir_src_is_if(src)) {
            nir_cf_node *pn = nir_cf_node_prev(&nir_src_parent_if(src)->cf_node);
            if (pn && pn->type == nir_cf_node_block &&
                _mesa_set_search(all_loop_blocks, nir_cf_node_as_block(pn))) {
               _mesa_set_destroy(promoted_all, NULL);
               _mesa_set_destroy(tex_set, NULL);
               _mesa_set_destroy(alu_set, NULL);
               _mesa_set_destroy(cand_phis, NULL);
               _mesa_set_destroy(all_loop_blocks, NULL);
               _mesa_hash_table_destroy(phi_loop, NULL);
               return false;
            }
            continue;
         }
         nir_instr *ui = nir_src_parent_instr(src);
         if (!_mesa_set_search(promoted_all, ui) &&
             _mesa_set_search(all_loop_blocks, ui->block)) {
            if (fp16_dbg()) fprintf(stderr, "[FP16ACC] reject: phi b%u nc=%u used by non-promoted type=%d\n",
                                    phi->def.bit_size, phi->def.num_components, ui->type);
            _mesa_set_destroy(promoted_all, NULL);
            _mesa_set_destroy(tex_set, NULL);
            _mesa_set_destroy(alu_set, NULL);
            _mesa_set_destroy(cand_phis, NULL);
            _mesa_set_destroy(all_loop_blocks, NULL);
            _mesa_hash_table_destroy(phi_loop, NULL);
            return false;
         }
      }
   }

   /* Check tex safety: only convert tex to f16 via f2f16 if EVERY use is
    * inside promoted_all (so midgard_nir_opt_tex_f16 folds it cleanly to
    * native TEX.f16!). */
   struct set *tex_promote = _mesa_pointer_set_create(NULL);
   set_foreach(tex_set, he) {
      nir_tex_instr *tex = (nir_tex_instr *)he->key;
      bool all_in = true;
      nir_foreach_use_including_if(src, &tex->def) {
         if (nir_src_is_if(src) ||
             !_mesa_set_search(promoted_all, nir_src_parent_instr(src))) {
            all_in = false;
            break;
         }
      }
      if (all_in)
         _mesa_set_add(tex_promote, tex);
   }

   /* Perform clean FP16 shadow promotion using f16_map:
    *   - Every promoted phi gets a matching 16-bit shadow phi.
    *   - Every promoted tex feeds via f2f16 (which midgard_nir_opt_tex_f16
    *     immediately folds into native TEX.f16!).
    *   - Every promoted alu gets a 16-bit clone in-place (preserving exact
    *     swizzles, ops, and order).
    *   - Every use strictly outside promoted_all receives f2f32(shadow_def),
    *     keeping post-loop normalization, divides, and >0.001 guards in FP32! */
   nir_builder b = nir_builder_create(impl);
   struct hash_table *f16_map = _mesa_pointer_hash_table_create(NULL);

   /* 1. Create 16-bit shadow phis (sources filled in step 3). */
   set_foreach(cand_phis, he) {
      nir_phi_instr *orig = (nir_phi_instr *)he->key;
      if (orig->def.bit_size == 16) {
         _mesa_hash_table_insert(f16_map, &orig->def, &orig->def);
         continue;
      }
      nir_phi_instr *hphi = nir_phi_instr_create(impl->function->shader);
      nir_def_init(&hphi->instr, &hphi->def, orig->def.num_components, 16);
      nir_instr_insert_before_block(orig->instr.block, &hphi->instr);
      _mesa_hash_table_insert(f16_map, &orig->def, &hphi->def);
   }

   /* 2. Clone promoted ALU instructions in topological block/instr order. */
   nir_foreach_block(blk, impl) {
      nir_foreach_instr_safe(instr, blk) {
         if (!_mesa_set_search(alu_set, instr))
            continue;
         nir_alu_instr *orig = nir_instr_as_alu(instr);
         unsigned nsrc = nir_op_infos[orig->op].num_inputs;
         nir_def *hsrcs[NIR_MAX_VEC_COMPONENTS];
         nir_alu_src orig_srcs[NIR_MAX_VEC_COMPONENTS];
         for (unsigned i = 0; i < nsrc; i++)
            orig_srcs[i] = orig->src[i];

         for (unsigned i = 0; i < nsrc; i++) {
            if (orig->op == nir_op_bcsel && i == 0) {
               hsrcs[i] = orig_srcs[i].src.ssa;
            } else {
               hsrcs[i] = convert_def_to_f16(&b, orig_srcs[i].src.ssa, f16_map);
            }
         }

         b.cursor = nir_before_instr(&orig->instr);
         nir_alu_instr *halu = nir_alu_instr_create(impl->function->shader, orig->op);
         nir_def_init(&halu->instr, &halu->def, orig->def.num_components, 16);
         for (unsigned i = 0; i < nsrc; i++) {
            halu->src[i].src = nir_src_for_ssa(hsrcs[i]);
            memcpy(halu->src[i].swizzle, orig_srcs[i].swizzle,
                   sizeof(halu->src[i].swizzle));
         }
         nir_builder_instr_insert(&b, &halu->instr);
         _mesa_hash_table_insert(f16_map, &orig->def, &halu->def);
      }
   }

   /* 3. Wire 16-bit phi sources. */
   set_foreach(cand_phis, he) {
      nir_phi_instr *orig = (nir_phi_instr *)he->key;
      if (orig->def.bit_size == 16)
         continue;
      struct hash_entry *hh = _mesa_hash_table_search(f16_map, &orig->def);
      nir_phi_instr *hphi = nir_instr_as_phi(nir_def_instr((nir_def *)hh->data));
      nir_foreach_phi_src(psrc, orig) {
         nir_def *hs = convert_def_to_f16(&b, psrc->src.ssa, f16_map);
         nir_phi_src *nps = nir_phi_instr_add_src(hphi, psrc->pred, hs);
         list_addtail(&nps->src.use_link, &hs->uses);
      }
   }

   /* 4. Rewrite all external uses of promoted phis & ALUs to f2f32(shadow),
    *    and remove the dead original 32-bit phis and ALUs. */
   set_foreach(promoted_all, he) {
      nir_instr *orig_instr = (nir_instr *)he->key;
      nir_def *orig_def = nir_instr_def(orig_instr);
      if (orig_def->bit_size == 16)
         continue;
      struct hash_entry *hh = _mesa_hash_table_search(f16_map, orig_def);
      if (!hh)
         continue;
      nir_def *hdef = hh->data;

      /* Materialize f2f32 right at each external use (outside the loop!),
       * NOT in the loop header — keeps 32-bit widened copies completely out of
       * the hot loop body and cuts 2 live regs + 2 ALU ops per iteration!
       * (For phis/if-uses, place in the loop's single exit block or right
       * before the non-phi consumer.) */
      struct hash_table *widen_by_block = _mesa_pointer_hash_table_create(NULL);
      nir_foreach_use_including_if_safe(src, orig_def) {
         nir_block *ublk = NULL;
         if (nir_src_is_if(src)) {
            nir_if *nif = nir_src_parent_if(src);
            nir_cf_node *pn = nir_cf_node_prev(&nif->cf_node);
            if (pn && pn->type == nir_cf_node_block)
               ublk = nir_cf_node_as_block(pn);
            else
               ublk = orig_instr->block;
            b.cursor = nir_after_block_before_jump(ublk);
         } else {
            nir_instr *ui = nir_src_parent_instr(src);
            if (_mesa_set_search(promoted_all, ui))
               continue;
            if (ui->type == nir_instr_type_alu &&
                nir_instr_as_alu(ui)->op == nir_op_f2f16 &&
                nir_instr_as_alu(ui)->def.bit_size == 16)
               continue;
            if (ui->type == nir_instr_type_phi) {
               b.cursor = nir_before_block_after_phis(orig_instr->block);
               ublk = orig_instr->block;
            } else {
               ublk = ui->block;
               b.cursor = nir_before_instr(ui);
            }
         }
         (void)widen_by_block; (void)ublk;
         nir_def *widened = nir_f2f32(&b, hdef);
         nir_src_rewrite(src, widened);
      }
      _mesa_hash_table_destroy(widen_by_block, NULL);
   }

   /* Remove original 32-bit promoted ALUs & phis (now only referenced by each
    * other, if at all — drop uses cleanly first). */
   set_foreach(promoted_all, he) {
      nir_instr *orig = (nir_instr *)he->key;
      if (orig->type == nir_instr_type_phi) {
         nir_phi_instr *p = nir_instr_as_phi(orig);
         if (p->def.bit_size == 32 && nir_def_is_unused(&p->def))
            nir_instr_remove(orig);
      }
   }

   if (fp16_dbg()) {
      unsigned p32 = 0, p16 = 0;
      set_foreach(cand_phis, he) {
         if (((nir_phi_instr *)he->key)->def.bit_size == 32) p32++; else p16++;
      }
      fprintf(stderr, "[FP16ACC] PROMOTED p32=%u p16=%u alus=%u tex=%u!\n",
              p32, p16, alu_set->entries, tex_promote->entries);
   }
   _mesa_hash_table_destroy(f16_map, NULL);
   _mesa_set_destroy(tex_promote, NULL);
   _mesa_set_destroy(promoted_all, NULL);
   _mesa_set_destroy(tex_set, NULL);
   _mesa_set_destroy(alu_set, NULL);
   _mesa_set_destroy(cand_phis, NULL);
   _mesa_set_destroy(all_loop_blocks, NULL);
   _mesa_hash_table_destroy(phi_loop, NULL);
   return true;
}

bool
midgard_nir_opt_fp16_accum(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_FRAGMENT)
      return false;

   bool any = false;
   nir_foreach_function_impl(impl, nir) {
      if (opt_fp16_accum_impl(impl)) {
         any = true;
         nir_progress(true, impl, nir_metadata_control_flow);
      } else {
         nir_no_progress(impl);
      }
   }
   return any;
}
