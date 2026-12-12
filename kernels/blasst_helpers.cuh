// Experiment helpers derived from FlashInfer (Apache-2.0).
// Inserted after the native paged-load helpers, inside namespace flashinfer.
DEFINE_HAS_MEMBER(blasst_stats)

template <typename KTraits>
__host__ __device__ constexpr bool blasst_uses_delayed_v() {
  if constexpr (has_blasst_stats_v<typename KTraits::AttentionVariant>) {
    return KTraits::AttentionVariant::blasst_decode && KTraits::NUM_WARPS_Q == 1;
  } else {
    return false;
  }
}

template <typename KTraits>
__host__ __device__ constexpr bool blasst_uses_early_k() {
  if constexpr (has_blasst_stats_v<typename KTraits::AttentionVariant>) {
    return KTraits::AttentionVariant::blasst_early_k &&
           !KTraits::USE_KV_SHARED_SMEM && !KTraits::USE_KV_REPACK;
  } else {
    return false;
  }
}

// A volatile PTX collective keeps the block decision at one converged point.
// Unlike a C++ boolean expression used only by thread 0, it cannot be duplicated
// into a divergent branch by CUDA 13.1's optimizer. It needs no local stack.
__device__ __forceinline__ bool blasst_block_any(bool value) {
  uint32_t result;
  asm volatile(
      "{ .reg .pred p; setp.ne.u32 p, %1, 0; "
      "bar.red.or.pred p, 0, p; selp.u32 %0, 1, 0, p; }"
      : "=r"(result) : "r"(uint32_t(value)) : "memory");
  return __any_sync(0xffffffff, result != 0);
}

template <typename KTraits>
__device__ __forceinline__ uint32_t blasst_prepare(
    typename KTraits::AttentionVariant variant,
    typename KTraits::DTypeQKAccum (*scores)[KTraits::NUM_MMA_KV][8],
    typename KTraits::DTypeQKAccum (*running_max)[2],
    float (*prepared_max)[2], float (*pruning_max)[2],
    uint32_t packed_q_base, uint32_t packed_q_end, dim3 tid) {
  if constexpr (!has_blasst_stats_v<typename KTraits::AttentionVariant>) {
    return 0;
  } else {
    static_assert(std::is_same_v<typename KTraits::DTypeQKAccum, float>);
    constexpr uint32_t MQ = KTraits::NUM_MMA_Q;
    constexpr uint32_t NK = KTraits::NUM_WARPS_KV;
    constexpr uint32_t TQ = KTraits::CTA_TILE_Q;
    bool keep = false, has_valid_row = false;
    uint32_t row_votes = 0, valid_rows = 0;
    // Dedicated storage: never overwrite live K/V tiles with coordination data.
    __shared__ float block_row_max[NK > 1 ? NK * TQ : 1];
#pragma unroll
    for (uint32_t mq = 0; mq < MQ; ++mq) {
#pragma unroll
      for (uint32_t j = 0; j < 2; ++j) {
        float local = -math::inf;
#pragma unroll
        for (uint32_t mk = 0; mk < KTraits::NUM_MMA_KV; ++mk) {
          local = max(local, max(max(scores[mq][mk][j*2], scores[mq][mk][j*2+1]),
                                 max(scores[mq][mk][j*2+4], scores[mq][mk][j*2+5])));
        }
        local = max(local, math::shfl_xor_sync(local, 2));
        local = max(local, math::shfl_xor_sync(local, 1));
        // Preserve FA2's native per-KV-warp normalization/reduction order.
        prepared_max[mq][j] = max(local, running_max[mq][j]);
        if constexpr (NK > 1) {
          const uint32_t row = get_warp_idx_q<KTraits>(tid.y) * MQ * 16 +
                               mq * 16 + tid.x / 4 + j * 8;
          if (tid.x % 4 == 0)
            block_row_max[get_warp_idx_kv<KTraits>(tid.z) * TQ + row] = local;
        } else {
          const uint32_t row = packed_q_base + mq * 16 + tid.x / 4 + j * 8;
          const bool valid = row < packed_q_end && local > -math::inf;
          const bool vote = valid &&
              ((local-prepared_max[mq][j])*variant.sm_scale_log2 < variant.blasst_log2_lambda);
          keep |= valid && !vote;
          has_valid_row |= valid;
          if constexpr (KTraits::AttentionVariant::blasst_collect_stats) {
            if (tid.x % 4 == 0) {
              valid_rows += valid;
              row_votes += vote;
            }
          }
        }
      }
    }
    if constexpr (NK > 1) __syncthreads();

    if constexpr (NK > 1) {
#pragma unroll
    for (uint32_t mq = 0; mq < MQ; ++mq) {
#pragma unroll
      for (uint32_t j = 0; j < 2; ++j) {
        float block_max;
        float next_max;
        if constexpr (NK > 1) {
          const uint32_t local_row = get_warp_idx_q<KTraits>(tid.y) * MQ * 16 +
                                     mq * 16 + tid.x / 4 + j * 8;
          block_max = -math::inf;
#pragma unroll
          for (uint32_t w = 0; w < NK; ++w)
            block_max = max(block_max, block_row_max[w * TQ + local_row]);
          next_max = max(block_max, pruning_max[mq][j]);
          pruning_max[mq][j] = next_max;
        }
        const uint32_t row = packed_q_base + mq * 16 + tid.x / 4 + j * 8;
        const bool valid = row < packed_q_end && block_max > -math::inf;
        const bool vote = valid &&
            ((block_max-next_max)*variant.sm_scale_log2 < variant.blasst_log2_lambda);
        keep |= valid && !vote;
        has_valid_row |= valid;
        if constexpr (KTraits::AttentionVariant::blasst_collect_stats) {
          if (tid.x % 4 == 0 && get_warp_idx_kv<KTraits>(tid.z) == 0) {
            valid_rows += valid;
            row_votes += vote;
          }
        }
      }
    }
    } // cross-KV-warp reduction and voting
    // This return value controls every participating warp's softmax/PV and the
    // entire decode V load. There are no independently pruned KV subtiles.
    const bool skip_block = !blasst_block_any(keep);
    if constexpr (KTraits::AttentionVariant::blasst_collect_stats) {
      const bool valid_block = blasst_block_any(has_valid_row);
      const bool valid_warp = __any_sync(0xffffffff, has_valid_row);
      if (tid.x % 4 == 0 && valid_rows) {
        atomicAdd(reinterpret_cast<unsigned long long*>(variant.blasst_stats+6),
                  (unsigned long long)row_votes);
        atomicAdd(reinterpret_cast<unsigned long long*>(variant.blasst_stats+7),
                  (unsigned long long)valid_rows);
      }
      if (tid.x == 0 && valid_warp) {
        atomicAdd(reinterpret_cast<unsigned long long*>(variant.blasst_stats+8),
                  (unsigned long long)skip_block);
        atomicAdd(reinterpret_cast<unsigned long long*>(variant.blasst_stats+9), 1ULL);
      }
      if (tid.x == 0 && tid.y == 0 && tid.z == 0) {
        if (valid_block) {
          atomicAdd(reinterpret_cast<unsigned long long*>(variant.blasst_stats),
                    (unsigned long long)skip_block);
          atomicAdd(reinterpret_cast<unsigned long long*>(variant.blasst_stats+1), 1ULL);
          if constexpr (blasst_uses_delayed_v<KTraits>()) {
            atomicAdd(reinterpret_cast<unsigned long long*>(variant.blasst_stats+10),
                      (unsigned long long)skip_block);
            atomicAdd(reinterpret_cast<unsigned long long*>(variant.blasst_stats+11), 1ULL);
          }
        }
        variant.blasst_stats[2] = KTraits::CTA_TILE_Q;
        variant.blasst_stats[3] = KTraits::CTA_TILE_KV;
        variant.blasst_stats[4] = NK;
        variant.blasst_stats[5] = KTraits::NUM_MMA_KV;
      }
    }
    return uint32_t(skip_block) << 1;
  }
}
