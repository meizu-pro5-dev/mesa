/*
 * Copyright (C) 2019 Collabora, Ltd.
 * SPDX-License-Identifier: MIT
 */

#include "util/u_math.h"
#include "util/u_memory.h"
#include "compiler.h"

/* This pass promotes reads from UBOs to register-mapped uniforms.  This saves
 * both instructions and work register pressure, but it reduces the work
 * registers available, requiring a balance.
 *
 * We use a heuristic to determine the ideal count, implemented by
 * mir_work_heuristic, which returns the ideal number of work registers.
 */

static bool
mir_is_ubo(midgard_instruction *ins)
{
   return (ins->type == TAG_LOAD_STORE_4) && (OP_IS_UBO_READ(ins->op));
}

static bool
mir_is_pushable_ubo(compiler_context *ctx, midgard_instruction *ins)
{
   if (!mir_is_ubo(ins))
      return false;

   unsigned ubo = midgard_unpack_ubo_index_imm(ins->load_store);

   return !(ins->constants.u32[0] & 0xF) &&
          (ins->src[1] == ~0) && (ins->src[2] == ~0) &&
          (ctx->inputs->pushable_ubos & BITFIELD_BIT(ubo));
}

/* Represents use data for a single UBO */

#define MAX_UBO_QWORDS (65536 / 16)

struct mir_ubo_block {
   BITSET_DECLARE(uses, MAX_UBO_QWORDS);
   BITSET_DECLARE(pushed, MAX_UBO_QWORDS);
   uint32_t weight[MAX_UBO_QWORDS];
   uint16_t use_cnt[MAX_UBO_QWORDS];
};

struct mir_ubo_analysis {
   /* Per block analysis */
   unsigned nr_blocks;
   struct mir_ubo_block *blocks;
};

static struct mir_ubo_analysis
mir_analyze_ranges(compiler_context *ctx)
{
   struct mir_ubo_analysis res = {
      .nr_blocks = ctx->nir->info.num_ubos + 1,
   };

   res.blocks = calloc(res.nr_blocks, sizeof(struct mir_ubo_block));

   unsigned max_blk = 0;
   mir_foreach_block(ctx, _blk) {
      midgard_block *blk = (midgard_block *)_blk;
      if ((unsigned)blk->name + 1 > max_blk)
         max_blk = (unsigned)blk->name + 1;
   }
   unsigned *depth = calloc(max_blk + 1, sizeof(unsigned));
   mir_foreach_block(ctx, _blk) {
      midgard_block *blk = (midgard_block *)_blk;
      for (unsigned s = 0; s < ARRAY_SIZE(blk->successors); ++s) {
         midgard_block *succ = blk->successors[s];
         if (!succ)
            continue;
         if (succ->name <= blk->name) {
            for (unsigned b = succ->name; b <= (unsigned)blk->name && b < max_blk; ++b)
               depth[b]++;
         }
      }
   }
   static const uint32_t pow10[5] = { 1, 10, 100, 1000, 10000 };

   mir_foreach_block(ctx, _blk) {
      midgard_block *blk = (midgard_block *)_blk;
      unsigned d = ((unsigned)blk->name < max_blk) ? MIN2(depth[blk->name], 4u) : 0u;
      uint32_t w = pow10[d];

      mir_foreach_instr_in_block(blk, ins) {
         if (!mir_is_pushable_ubo(ctx, ins))
            continue;

         unsigned ubo = midgard_unpack_ubo_index_imm(ins->load_store);
         unsigned offset = ins->constants.u32[0] / 16;

         assert(ubo < res.nr_blocks);

         /* Blend constants are always loaded from the sysval UBO in blend shaders,
          * do not push them. */
         if (ctx->stage == MESA_SHADER_FRAGMENT) {
            /* PAN_UBO_SYSVALS from the gallium driver */
            unsigned sysval_ubo = 1;
            if (ubo == sysval_ubo && offset == 0)
               continue;
         }

         if (offset < MAX_UBO_QWORDS) {
            BITSET_SET(res.blocks[ubo].uses, offset);
            uint64_t nw = (uint64_t)res.blocks[ubo].weight[offset] + w;
            res.blocks[ubo].weight[offset] = (uint32_t)MIN2(nw, 0x3fffffffULL);
            if (res.blocks[ubo].use_cnt[offset] < UINT16_MAX)
               res.blocks[ubo].use_cnt[offset]++;
         }
      }
   }

   free(depth);
   return res;
}

struct mir_ubo_cand {
   uint16_t ubo;
   uint16_t vec4;
   uint32_t weight;
   uint16_t use_cnt;
   uint64_t score;
};

static int
mir_ubo_cand_cmp(const void *a, const void *b)
{
   const struct mir_ubo_cand *ca = a;
   const struct mir_ubo_cand *cb = b;
   if (ca->score != cb->score)
      return (cb->score > ca->score) ? 1 : -1;
   if (ca->ubo != cb->ubo)
      return (int)cb->ubo - (int)ca->ubo;
   return (int)ca->vec4 - (int)cb->vec4;
}

/* Select UBO qwords to push in descending loop/reuse benefit order:
 * - Slots 0..7 (dedicated u0..u7) are 100% free of work-register cost.
 * - Slots 8..15 (shared r15..r8) permanently consume 128-bit work registers,
 *   so under non-trivial register pressure (>= 6 regs) only promote uniforms
 *   read inside a loop or reused >= 2 times (weight >= 2).
 */
static void
mir_pick_ubo(struct pan_ubo_push *push, struct mir_ubo_analysis *analysis,
             unsigned max_qwords, unsigned pressure)
{
   unsigned max_words = MIN2(PAN_MAX_PUSH, max_qwords * 4);
   unsigned total = 0;

   for (unsigned ubo = 0; ubo < analysis->nr_blocks; ++ubo) {
      unsigned vec4;
      BITSET_FOREACH_SET(vec4, analysis->blocks[ubo].uses, MAX_UBO_QWORDS)
         total++;
   }
   if (!total)
      return;

   struct mir_ubo_cand *cands = malloc(total * sizeof(*cands));
   if (!cands)
      return;

   unsigned n = 0;
   for (unsigned ubo = 0; ubo < analysis->nr_blocks; ++ubo) {
      struct mir_ubo_block *block = &analysis->blocks[ubo];
      unsigned vec4;
      BITSET_FOREACH_SET(vec4, block->uses, MAX_UBO_QWORDS) {
         uint32_t w = block->weight[vec4];
         uint16_t cnt = block->use_cnt[vec4];
         uint64_t sysval_bonus = (ubo + 1 == analysis->nr_blocks) ? 2ULL : 0ULL;
         cands[n++] = (struct mir_ubo_cand){
            .ubo = (uint16_t)ubo,
            .vec4 = (uint16_t)vec4,
            .weight = w,
            .use_cnt = cnt,
            .score = (uint64_t)w * 8ULL + (uint64_t)cnt * 2ULL + sysval_bonus,
         };
      }
   }

   qsort(cands, n, sizeof(*cands), mir_ubo_cand_cmp);

   for (unsigned i = 0; i < n; ++i) {
      if (push->count > max_words - 4)
         break;

      /* Slots >= 8 borrow r15..r8; don't trade a full 128-bit work register
       * across the whole shader for a single top-level LD_UBO when pressure >= 6. */
      if (push->count >= 32 && pressure >= 6 && cands[i].weight < 2)
         continue;

      unsigned ubo = cands[i].ubo;
      unsigned vec4 = cands[i].vec4;
      for (unsigned offs = 0; offs < 4; ++offs) {
         struct pan_ubo_word word = {
            .ubo = ubo,
            .offset = (vec4 * 16) + (offs * 4),
         };
         push->words[push->count++] = word;
      }
      BITSET_SET(analysis->blocks[ubo].pushed, vec4);
   }

   free(cands);
}

#if 0
static void
mir_dump_ubo_analysis(struct mir_ubo_analysis *res)
{
        printf("%u blocks\n", res->nr_blocks);

        for (unsigned i = 0; i < res->nr_blocks; ++i) {
                BITSET_WORD *uses = res->blocks[i].uses;
                BITSET_WORD *push = res->blocks[i].pushed;

                unsigned last = BITSET_LAST_BIT_SIZED(uses, BITSET_WORDS(MAX_UBO_QWORDS));

                printf("\t");

                for (unsigned j = 0; j < last; ++j) {
                        bool used = BITSET_TEST(uses, j);
                        bool pushed = BITSET_TEST(push, j);
                        assert(used || !pushed);

                        putchar(pushed ? '*' : used ? '-' : '_');
                }

                printf("\n");
        }
}
#endif

static unsigned
mir_promoteable_uniform_count(struct mir_ubo_analysis *analysis)
{
   unsigned count = 0;

   for (unsigned i = 0; i < analysis->nr_blocks; ++i) {
      BITSET_WORD *uses = analysis->blocks[i].uses;

      for (unsigned w = 0; w < BITSET_WORDS(MAX_UBO_QWORDS); ++w)
         count += util_bitcount(uses[w]);
   }

   return count;
}

static unsigned
mir_count_live(uint16_t *live, unsigned temp_count)
{
   unsigned count = 0;

   for (unsigned i = 0; i < temp_count; ++i)
      count += util_bitcount(live[i]);

   return count;
}

static unsigned
mir_estimate_pressure(compiler_context *ctx)
{
   mir_invalidate_liveness(ctx);
   mir_compute_liveness(ctx);

   unsigned max_live = 0;

   mir_foreach_block(ctx, _block) {
      midgard_block *block = (midgard_block *)_block;
      uint16_t *live =
         mem_dup(block->live_out, ctx->temp_count * sizeof(uint16_t));

      mir_foreach_instr_in_block_rev(block, ins) {
         unsigned count = mir_count_live(live, ctx->temp_count);
         max_live = MAX2(max_live, count);
         mir_liveness_ins_update(live, ins, ctx->temp_count);
      }

      free(live);
   }

   return DIV_ROUND_UP(max_live, 16);
}

static unsigned
mir_work_heuristic(compiler_context *ctx, struct mir_ubo_analysis *analysis)
{
   unsigned uniform_count = mir_promoteable_uniform_count(analysis);

   /* If there are 8 or fewer uniforms, it doesn't matter what we do, so
    * allow as many work registers as needed */

   if (uniform_count <= 8)
      return 16;

   /* Otherwise, estimate the register pressure */

   unsigned pressure = mir_estimate_pressure(ctx);

   /* Prioritize not spilling above all else. The relation between the
    * pressure estimate and the actual register pressure is a little
    * murkier than we might like (due to scheduling, pipeline registers,
    * failure to pack vector registers, load/store registers, texture
    * registers...), hence why this is a heuristic parameter */

   if (pressure > 15)
      return 16;

   /* Prioritize 16 promoted uniforms (8 work regs = 2 threads); mir_ra()
    * safely demotes uniforms in steps of 2 if 8 work regs don't suffice. */

   return 8;
}

/* Bitset of indices that will be used as a special register -- inputs to a
 * non-ALU op. We precompute this set so that testing is efficient, otherwise
 * we end up O(mn) behaviour for n instructions and m uniform reads */

static BITSET_WORD *
mir_special_indices(compiler_context *ctx)
{
   mir_compute_temp_count(ctx);
   BITSET_WORD *bset = BITSET_CALLOC(ctx->temp_count);

   mir_foreach_instr_global(ctx, ins) {
      /* Look for special instructions */
      bool is_ldst = ins->type == TAG_LOAD_STORE_4;
      bool is_tex = ins->type == TAG_TEXTURE_4;
      bool is_writeout = ins->compact_branch && ins->writeout;

      if (!(is_ldst || is_tex || is_writeout))
         continue;

      /* Anything read by a special instruction is itself special */
      mir_foreach_src(ins, i) {
         unsigned idx = ins->src[i];

         if (idx < ctx->temp_count)
            BITSET_SET(bset, idx);
      }
   }

   return bset;
}

void
midgard_promote_uniforms(compiler_context *ctx)
{
   if (!ctx->inputs->pushable_ubos) {
      /* If nothing is pushed, all UBOs need to be uploaded
       * conventionally */
      ctx->ubo_mask = ~0;
      return;
   }

   struct mir_ubo_analysis analysis = mir_analyze_ranges(ctx);

   unsigned pressure = mir_estimate_pressure(ctx);
   unsigned uniform_count = mir_promoteable_uniform_count(&analysis);
   unsigned work_count = (uniform_count <= 8 || pressure > 15) ? 16 : 8;
   unsigned promoted_count = 24 - work_count;

   /* Ensure we are 16 byte aligned to avoid underallocations */
   mir_pick_ubo(&ctx->info->push, &analysis, promoted_count, pressure);
   ctx->info->push.count = ALIGN_POT(ctx->info->push.count, 4);

   /* First, figure out special indices a priori so we don't recompute a lot */
   BITSET_WORD *special = mir_special_indices(ctx);

   ctx->ubo_mask = 0;

   mir_foreach_instr_global_safe(ctx, ins) {
      if (!mir_is_ubo(ins))
         continue;

      unsigned ubo = midgard_unpack_ubo_index_imm(ins->load_store);
      unsigned qword = ins->constants.u32[0] / 16;

      if (!mir_is_pushable_ubo(ctx, ins)) {
         if (ins->src[1] == ~0)
            ctx->ubo_mask |= BITSET_BIT(ubo);
         else
            ctx->ubo_mask = ~0;

         continue;
      }

      /* Check if we decided to push this */
      assert(ubo < analysis.nr_blocks);
      if (!BITSET_TEST(analysis.blocks[ubo].pushed, qword)) {
         ctx->ubo_mask |= BITSET_BIT(ubo);
         continue;
      }

      /* Find where we pushed to, TODO: unaligned pushes to pack */
      unsigned base = pan_lookup_pushed_ubo(&ctx->info->push, ubo, qword * 16);
      assert((base & 0x3) == 0);

      unsigned address = base / 4;
      unsigned uniform_reg = 23 - address;

      /* Should've taken into account when pushing */
      assert(address < promoted_count);
      unsigned promoted = SSA_FIXED_REGISTER(uniform_reg);

      /* We do need the move for safety for a non-SSA dest, or if
       * we're being fed into a special class */

      bool needs_move = ins->dest & PAN_IS_REG || ins->dest == ctx->blend_src1;

      if (ins->dest < ctx->temp_count)
         needs_move |= BITSET_TEST(special, ins->dest);

      if (needs_move) {
         unsigned type_size = nir_alu_type_get_type_size(ins->dest_type);
         midgard_instruction mov = v_mov(promoted, ins->dest);
         mov.dest_type = nir_type_uint | type_size;
         mov.src_types[1] = mov.dest_type;

         uint16_t rounded = mir_round_bytemask_up(mir_bytemask(ins), type_size);
         mir_set_bytemask(&mov, rounded);
         mir_insert_instruction_before(ctx, ins, &mov);
      } else {
         mir_rewrite_index_src(ctx, ins->dest, promoted);
      }

      mir_remove_instruction(ins);
   }

   free(special);
   free(analysis.blocks);
}
