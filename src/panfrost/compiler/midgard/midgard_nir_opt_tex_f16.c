/*
 * Copyright (C) 2026 Antigravity / m86 Panfrost optimization
 * SPDX-License-Identifier: MIT
 *
 * Fold f2f16(TEX.f32) / f2fmp(TEX.f32) directly into native Midgard TEX.f16
 * (out_full = 0), eliminating redundant FMOV.f32.shrink bundles and halving
 * texture result register pressure.
 */

#include "midgard_nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/u_dynarray.h"

static bool
is_f2f16_op(nir_op op)
{
   switch (op) {
   case nir_op_f2f16:
   case nir_op_f2f16_rtne:
   case nir_op_f2f16_rtz:
   case nir_op_f2fmp:
      return true;
   default:
      return false;
   }
}

static bool
tex_can_fold_f16(nir_tex_instr *tex)
{
   switch (tex->op) {
   case nir_texop_tex:
   case nir_texop_txb:
   case nir_texop_txl:
   case nir_texop_txf:
      break;
   default:
      return false;
   }

   if (tex->is_shadow || tex->is_sparse)
      return false;

   if (tex->dest_type != nir_type_float32 || tex->def.bit_size != 32)
      return false;

   bool has_use = false;
   nir_foreach_use_including_if(src, &tex->def) {
      has_use = true;
      if (nir_src_is_if(src))
         return false;

      nir_instr *use = nir_src_parent_instr(src);
      if (use->type != nir_instr_type_alu)
         return false;

      nir_alu_instr *alu = nir_instr_as_alu(use);
      if (!is_f2f16_op(alu->op))
         return false;

      if (alu->src[0].src.ssa != &tex->def)
         return false;
   }

   return has_use;
}

bool
midgard_nir_opt_tex_f16(nir_shader *nir)
{
   bool any = false;

   nir_foreach_function_impl(impl, nir) {
      struct util_dynarray candidates = UTIL_DYNARRAY_INIT;

      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (tex_can_fold_f16(tex))
               util_dynarray_append(&candidates, tex);
         }
      }

      if (candidates.size == 0) {
         util_dynarray_fini(&candidates);
         nir_no_progress(impl);
         continue;
      }

      nir_builder b = nir_builder_create(impl);

      util_dynarray_foreach(&candidates, nir_tex_instr *, tex_ptr) {
         nir_tex_instr *tex = *tex_ptr;

         /* Collect f2f16/f2fmp consumers before mutating def lists. */
         struct util_dynarray uses = UTIL_DYNARRAY_INIT;
         nir_foreach_use(src, &tex->def) {
            nir_alu_instr *alu = nir_instr_as_alu(nir_src_parent_instr(src));
            util_dynarray_append(&uses, alu);
         }

         tex->dest_type = nir_type_float16;
         tex->def.bit_size = 16;

         util_dynarray_foreach(&uses, nir_alu_instr *, alu_ptr) {
            nir_alu_instr *alu = *alu_ptr;
            unsigned comps = alu->def.num_components;
            bool identity = (comps == tex->def.num_components);
            for (unsigned c = 0; c < comps && identity; c++) {
               if (alu->src[0].swizzle[c] != c)
                  identity = false;
            }

            if (identity) {
               nir_def_replace(&alu->def, &tex->def);
            } else {
               b.cursor = nir_before_instr(&alu->instr);
               unsigned swiz[NIR_MAX_VEC_COMPONENTS] = {0};
               for (unsigned c = 0; c < comps; c++)
                  swiz[c] = alu->src[0].swizzle[c];
               nir_def *swz = nir_swizzle(&b, &tex->def, swiz, comps);
               nir_def_replace(&alu->def, swz);
            }
         }

         util_dynarray_fini(&uses);
         any = true;
      }

      util_dynarray_fini(&candidates);
      nir_progress(true, impl, nir_metadata_control_flow);
   }

   return any;
}
