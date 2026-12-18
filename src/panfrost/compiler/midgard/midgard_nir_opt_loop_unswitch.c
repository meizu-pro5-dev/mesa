/*
 * Copyright (C) 2026 Antigravity / m86 Panfrost optimization
 * SPDX-License-Identifier: MIT
 *
 * Uniform-invariant loop unswitching + targeted FRCP/FRSQ hoisting for Midgard.
 *
 * Key design choice for Midgard's tight 4-reg (4-thread) / 8-reg (2-thread)
 * register file:
 *   - Do NOT blindly hoist every loop-invariant load_ubo/comparison out of a
 *     loop before unswitching, because shared defs hoisted above an unswitched
 *     if stay live across BOTH cloned loops and defeat nir_opt_sink (causing
 *     severe register bloat: 6 -> 11 regs).
 *   - Only hoist loop-invariant FRCP/FRSQ (and their direct operand UBO loads
 *     from unconditional loop blocks) as in mi_blur_1d.
 *   - Clone ONLY the chosen unswitch condition DAG into the preheader when
 *     unswitching, leaving all other UBO loads inside their respective branches
 *     so nir_opt_sink keeps live ranges tight.
 */

#include "midgard_nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "util/hash_table.h"
#include "util/set.h"
#include "util/u_dynarray.h"

#define MAX_UNSWITCH_LOOP_INSTRS 320
#define MAX_UNSWITCHES_PER_FUNC  3
#define MAX_UNIFORM_EXPR_DEPTH   12

static bool
is_def_before_loop(const nir_def *def, unsigned loop_header_idx)
{
   nir_block *b = nir_def_block((nir_def *)def);
   return b && b->index < loop_header_idx;
}

static bool
is_pure_uniform_src(const nir_def *def, struct set *inside, unsigned depth)
{
   if (depth > MAX_UNIFORM_EXPR_DEPTH)
      return false;

   nir_instr *instr = nir_def_instr((nir_def *)def);

   /* Already defined outside the loop: safe to reference directly. */
   if (!_mesa_set_search(inside, instr->block)) {
      switch (instr->type) {
      case nir_instr_type_load_const:
      case nir_instr_type_undef:
         return true;
      case nir_instr_type_intrinsic: {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_load_ubo:
         case nir_intrinsic_load_push_constant:
         case nir_intrinsic_load_uniform:
         case nir_intrinsic_load_ubo_vec4:
            return true;
         default:
            return false;
         }
      }
      case nir_instr_type_alu: {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
            if (!is_pure_uniform_src(alu->src[i].src.ssa, inside, depth + 1))
               return false;
         }
         return true;
      }
      default:
         return false;
      }
   }

   /* Inside the loop: allow cloning pure uniform loads + pure ALU ops. */
   switch (instr->type) {
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return true;

   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      switch (intr->intrinsic) {
      case nir_intrinsic_load_ubo:
      case nir_intrinsic_load_push_constant:
      case nir_intrinsic_load_uniform:
      case nir_intrinsic_load_ubo_vec4:
         for (unsigned i = 0; i < nir_intrinsic_infos[intr->intrinsic].num_srcs; i++) {
            if (!is_pure_uniform_src(intr->src[i].ssa, inside, depth + 1))
               return false;
         }
         return true;
      default:
         return false;
      }
   }

   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
         if (!is_pure_uniform_src(alu->src[i].src.ssa, inside, depth + 1))
            return false;
      }
      return true;
   }

   default:
      return false;
   }
}

static nir_def *
clone_uniform_expr_to_preheader(nir_shader *shader, nir_block *preheader,
                                nir_def *def, struct set *inside,
                                struct hash_table *cache)
{
   nir_instr *instr = nir_def_instr(def);
   if (!_mesa_set_search(inside, instr->block))
      return def;

   struct hash_entry *he = _mesa_hash_table_search(cache, def);
   if (he)
      return he->data;

   /* Clone operands first so dominance holds in preheader. */
   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      for (unsigned i = 0; i < nir_intrinsic_infos[intr->intrinsic].num_srcs; i++)
         clone_uniform_expr_to_preheader(shader, preheader, intr->src[i].ssa, inside, cache);
   } else if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++)
         clone_uniform_expr_to_preheader(shader, preheader, alu->src[i].src.ssa, inside, cache);
   }

   nir_instr *clone = nir_instr_clone_deep(shader, instr, cache);
   nir_instr_insert_after_block(preheader, clone);
   nir_def *cdef = nir_instr_def(clone);
   _mesa_hash_table_insert(cache, def, cdef);
   return cdef;
}

static bool
cf_list_contains_jump(const struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block:
         if (nir_block_ends_in_jump(nir_cf_node_as_block(node)))
            return true;
         break;
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         if (cf_list_contains_jump(&nif->then_list) ||
             cf_list_contains_jump(&nif->else_list))
            return true;
         break;
      }
      case nir_cf_node_loop:
         if (cf_list_contains_jump(&nir_cf_node_as_loop(node)->body))
            return true;
         break;
      default:
         return true;
      }
   }
   return false;
}

static void
count_cf_stats(const struct exec_list *list, unsigned *instrs, bool *has_tex,
               bool *unsafe)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block: {
         nir_block *b = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, b) {
            (*instrs)++;
            if (instr->type == nir_instr_type_tex) {
               *has_tex = true;
            } else if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               switch (intr->intrinsic) {
               case nir_intrinsic_terminate:
               case nir_intrinsic_terminate_if:
               case nir_intrinsic_demote:
               case nir_intrinsic_demote_if:
               case nir_intrinsic_store_output:
                  *unsafe = true;
                  break;
               default:
                  break;
               }
            } else if (instr->type == nir_instr_type_jump) {
               nir_jump_instr *j = nir_instr_as_jump(instr);
               if (j->type == nir_jump_return || j->type == nir_jump_halt)
                  *unsafe = true;
            }
         }
         break;
      }
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         count_cf_stats(&nif->then_list, instrs, has_tex, unsafe);
         count_cf_stats(&nif->else_list, instrs, has_tex, unsafe);
         break;
      }
      case nir_cf_node_loop:
         count_cf_stats(&nir_cf_node_as_loop(node)->body, instrs, has_tex, unsafe);
         break;
      default:
         *unsafe = true;
         break;
      }
   }
}

/* Targeted hoisting: ONLY pull expensive uniform-invariant FRCP/FRSQ (and the
 * minimal UBO load / load_const chain feeding them) out of top-level blocks
 * of a loop. Never blindly hoist unrelated UBO loads/compares. */
static bool
hoist_frcp_in_loop(nir_shader *shader, nir_loop *loop, nir_block *preheader)
{
   bool progress = false;
   unsigned header_idx = nir_loop_first_block(loop)->index;

   struct set *inside = _mesa_pointer_set_create(NULL);
   nir_foreach_block_in_cf_node(blk, &loop->cf_node)
      _mesa_set_add(inside, blk);

   struct util_dynarray to_hoist = UTIL_DYNARRAY_INIT;

   /* Only inspect direct child blocks of loop->body (unconditionally run). */
   foreach_list_typed(nir_cf_node, node, node, &loop->body) {
      if (node->type != nir_cf_node_block)
         continue;
      nir_block *b = nir_cf_node_as_block(node);
      nir_foreach_instr(instr, b) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op != nir_op_frcp && alu->op != nir_op_frsq)
            continue;
         if (is_pure_uniform_src(alu->src[0].src.ssa, inside, 0) &&
             !is_def_before_loop(alu->src[0].src.ssa, header_idx)) {
            util_dynarray_append(&to_hoist, alu);
         } else if (is_def_before_loop(alu->src[0].src.ssa, header_idx)) {
            util_dynarray_append(&to_hoist, alu);
         }
      }
   }

   if (to_hoist.size > 0) {
      struct hash_table *cache = _mesa_pointer_hash_table_create(NULL);
      util_dynarray_foreach(&to_hoist, nir_alu_instr *, ap) {
         nir_alu_instr *alu = *ap;
         nir_def *ns = clone_uniform_expr_to_preheader(
            shader, preheader, alu->src[0].src.ssa, inside, cache);
         nir_src_rewrite(&alu->src[0].src, ns);
         nir_instr_remove(&alu->instr);
         nir_instr_insert_after_block(preheader, &alu->instr);
         progress = true;
      }
      _mesa_hash_table_destroy(cache, NULL);
   }

   util_dynarray_fini(&to_hoist);
   _mesa_set_destroy(inside, NULL);
   return progress;
}

static nir_if *
find_unswitch_candidate(nir_loop *loop, struct set *inside)
{
   unsigned loop_instrs = 0;
   bool loop_has_tex = false;
   bool loop_unsafe = false;

   if (nir_loop_has_continue_construct(loop))
      return NULL;

   count_cf_stats(&loop->body, &loop_instrs, &loop_has_tex, &loop_unsafe);
   if (loop_unsafe || loop_instrs > MAX_UNSWITCH_LOOP_INSTRS)
      return NULL;

   foreach_list_typed(nir_cf_node, node, node, &loop->body) {
      if (node->type != nir_cf_node_if)
         continue;

      nir_if *nif = nir_cf_node_as_if(node);
      if (cf_list_contains_jump(&nif->then_list) ||
          cf_list_contains_jump(&nif->else_list))
         continue;

      if (!is_pure_uniform_src(nif->condition.ssa, inside, 0))
         continue;

      unsigned if_instrs = 0;
      bool if_has_tex = false;
      bool if_unsafe = false;
      count_cf_stats(&nif->then_list, &if_instrs, &if_has_tex, &if_unsafe);
      count_cf_stats(&nif->else_list, &if_instrs, &if_has_tex, &if_unsafe);

      if (!if_unsafe && (if_has_tex || if_instrs >= 10))
         return nif;
   }

   return NULL;
}

struct repl_state {
   nir_def *cond;
   nir_def *repl;
};

static bool
rewrite_src_cb(nir_src *src, void *state)
{
   struct repl_state *st = state;
   if (src->ssa == st->cond)
      nir_src_rewrite(src, st->repl);
   return true;
}

static void
replace_cond_deep(struct exec_list *list, nir_def *cond, nir_def *repl)
{
   struct repl_state st = { .cond = cond, .repl = repl };
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block:
         nir_foreach_instr(instr, nir_cf_node_as_block(node))
            nir_foreach_src(instr, rewrite_src_cb, &st);
         break;
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         if (nif->condition.ssa == cond)
            nir_src_rewrite(&nif->condition, repl);
         replace_cond_deep(&nif->then_list, cond, repl);
         replace_cond_deep(&nif->else_list, cond, repl);
         break;
      }
      case nir_cf_node_loop:
         replace_cond_deep(&nir_cf_node_as_loop(node)->body, cond, repl);
         break;
      default:
         break;
      }
   }
}

static bool
unswitch_loop(nir_function_impl *impl, nir_loop *loop, nir_if *cand,
              struct set *inside)
{
   nir_shader *shader = impl->function->shader;
   nir_block *preheader = nir_cf_node_as_block(nir_cf_node_prev(&loop->cf_node));
   nir_def *orig_cond = cand->condition.ssa;

   /* Collect SSA defs produced inside the loop that are used strictly outside. */
   struct util_dynarray live_outs = UTIL_DYNARRAY_INIT;
   nir_foreach_block_in_cf_node(blk, &loop->cf_node) {
      nir_foreach_instr(instr, blk) {
         nir_def *def = nir_instr_def(instr);
         if (!def)
            continue;
         bool used_outside = false;
         nir_foreach_use_including_if(src, def) {
            if (nir_src_is_if(src)) {
               nir_if *nif = nir_src_parent_if(src);
               nir_cf_node *pn = nir_cf_node_prev(&nif->cf_node);
               nir_block *prev = pn && pn->type == nir_cf_node_block
                                    ? nir_cf_node_as_block(pn)
                                    : NULL;
               if (!prev || !_mesa_set_search(inside, prev)) {
                  used_outside = true;
                  break;
               }
            } else {
               nir_instr *ui = nir_src_parent_instr(src);
               if (!_mesa_set_search(inside, ui->block)) {
                  used_outside = true;
                  break;
               }
            }
         }
         if (used_outside)
            util_dynarray_append(&live_outs, def);
      }
   }

   /* Hoist ONLY the condition DAG into preheader. */
   struct hash_table *cond_cache = _mesa_pointer_hash_table_create(NULL);
   nir_def *pre_cond = clone_uniform_expr_to_preheader(
      shader, preheader, orig_cond, inside, cond_cache);
   _mesa_hash_table_destroy(cond_cache, NULL);

   /* Build outer `if (pre_cond) { orig_loop } else { cloned_loop }`. */
   nir_if *unswitched = nir_if_create(shader);
   unswitched->condition = nir_src_for_ssa(pre_cond);

   nir_cf_list orig_cf;
   nir_cf_extract(&orig_cf, nir_before_cf_node(&loop->cf_node),
                  nir_after_cf_node(&loop->cf_node));

   nir_cf_node_insert(nir_after_block(preheader), &unswitched->cf_node);

   /* Clone loop into else_list first while orig_cf is intact. */
   struct hash_table *remap = _mesa_pointer_hash_table_create(NULL);
   nir_cf_list_clone_and_reinsert(&orig_cf, &unswitched->cf_node,
                                  nir_after_cf_list(&unswitched->else_list),
                                  remap);

   /* Move original loop into then_list. */
   nir_cf_reinsert(&orig_cf, nir_after_cf_list(&unswitched->then_list));

   /* Constant-propagate cond = true in then_list, cond = false in else_list. */
   nir_builder b = nir_builder_at(nir_before_cf_node(&unswitched->cf_node));
   nir_def *imm_true = nir_imm_bool(&b, true);
   nir_def *imm_false = nir_imm_bool(&b, false);

   replace_cond_deep(&unswitched->then_list, orig_cond, imm_true);
   struct hash_entry *ce = _mesa_hash_table_search(remap, orig_cond);
   if (ce)
      replace_cond_deep(&unswitched->else_list, ce->data, imm_false);
   else
      replace_cond_deep(&unswitched->else_list, orig_cond, imm_false);

   /* Create merge phis in after_if block for all live-out loop defs. */
   nir_block *then_end = nir_if_last_then_block(unswitched);
   nir_block *else_end = nir_if_last_else_block(unswitched);
   nir_block *after_if = nir_cf_node_as_block(nir_cf_node_next(&unswitched->cf_node));

   struct set *both_inside = _mesa_pointer_set_create(NULL);
   nir_foreach_block_in_cf_node(blk, &unswitched->cf_node)
      _mesa_set_add(both_inside, blk);

   util_dynarray_foreach(&live_outs, nir_def *, def_ptr) {
      nir_def *orig_def = *def_ptr;
      struct hash_entry *he = _mesa_hash_table_search(remap, orig_def);
      if (!he)
         continue;
      nir_def *else_def = he->data;

      nir_phi_instr *phi = nir_phi_instr_create(shader);
      nir_def_init(&phi->instr, &phi->def,
                   orig_def->num_components, orig_def->bit_size);
      nir_phi_instr_add_src(phi, then_end, orig_def);
      nir_phi_instr_add_src(phi, else_end, else_def);
      nir_instr_insert_before_block(after_if, &phi->instr);

      nir_foreach_use_including_if_safe(src, orig_def) {
         bool is_outside = false;
         if (nir_src_is_if(src)) {
            nir_if *nif = nir_src_parent_if(src);
            nir_cf_node *pn = nir_cf_node_prev(&nif->cf_node);
            nir_block *prev = pn && pn->type == nir_cf_node_block
                                 ? nir_cf_node_as_block(pn)
                                 : NULL;
            is_outside = !prev || !_mesa_set_search(both_inside, prev);
         } else {
            nir_instr *ui = nir_src_parent_instr(src);
            if (ui != &phi->instr)
               is_outside = !_mesa_set_search(both_inside, ui->block);
         }
         if (is_outside)
            nir_src_rewrite(src, &phi->def);
      }
   }

   _mesa_set_destroy(both_inside, NULL);
   _mesa_hash_table_destroy(remap, NULL);
   util_dynarray_fini(&live_outs);
   return true;
}

static bool
unswitch_cf_list(nir_function_impl *impl, struct exec_list *list,
                 unsigned *budget)
{
   bool progress = false;

   foreach_list_typed_safe(nir_cf_node, node, node, list) {
      if (*budget == 0)
         break;

      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= unswitch_cf_list(impl, &nif->then_list, budget);
         progress |= unswitch_cf_list(impl, &nif->else_list, budget);
      } else if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);

         if (unswitch_cf_list(impl, &loop->body, budget))
            return true;

         nir_cf_node *prev_node = nir_cf_node_prev(&loop->cf_node);
         if (!prev_node || prev_node->type != nir_cf_node_block)
            continue;
         nir_block *preheader = nir_cf_node_as_block(prev_node);

         if (hoist_frcp_in_loop(impl->function->shader, loop, preheader)) {
            progress = true;
            nir_metadata_require(impl, nir_metadata_block_index);
         }

         /* Note: loop duplication via unswitch_loop() bloated pass_blur_2d
          * regs (11->13) and miscompiled GLSL-to-NIR impeller_gauss (9 inst)
          * on Mali-T760. Uniform-keyed FS specialization in pan_shader.c
          * handles uniform-if elimination cleanly without loop duplication;
          * keep only safe top-level FRCP/FRSQ hoisting here. */
         (void)find_unswitch_candidate;
         (void)unswitch_loop;
         (void)budget;
      }
   }

   return progress;
}

bool
midgard_nir_opt_loop_unswitch(nir_shader *nir)
{
   bool any = false;

   nir_foreach_function_impl(impl, nir) {
      unsigned budget = MAX_UNSWITCHES_PER_FUNC;
      bool progress = false;

      while (budget > 0) {
         nir_metadata_require(impl, nir_metadata_block_index);
         if (unswitch_cf_list(impl, &impl->body, &budget)) {
            progress = true;
            any = true;
            nir_progress(true, impl, nir_metadata_none);
         } else {
            break;
         }
      }

      if (!progress)
         nir_no_progress(impl);
   }

   return any;
}
