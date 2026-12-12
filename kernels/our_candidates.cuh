// Extract one argmax per valid query head and retained 128-KV tile.
// Scores are the existing FP32 MMA accumulators, before softmax overwrites them.
DEFINE_HAS_MEMBER(our_candidates)

template <typename KTraits>
__device__ __forceinline__ void our_collect_candidates(
    typename KTraits::AttentionVariant variant,
    typename KTraits::DTypeQKAccum (*scores)[KTraits::NUM_MMA_KV][8],
    bool skip, uint32_t packed_q_base, uint32_t group_size,
    uint32_t kv_base, uint32_t kv_head, dim3 tid) {
  if constexpr (has_our_candidates_v<typename KTraits::AttentionVariant>) {
    constexpr uint32_t NK = KTraits::NUM_WARPS_KV;
    constexpr uint32_t TQ = KTraits::CTA_TILE_Q;
    // Other instantiations exist in FA2's dispatch, but are never launched by
    // OurPagedFA2. Keeping this a runtime guard permits those to compile.
    if constexpr (KTraits::CTA_TILE_KV != 128) return;
    __shared__ float values[NK * TQ];
    __shared__ uint32_t positions[NK * TQ];
    const uint32_t w = get_warp_idx_kv<KTraits>(tid.z);
    const uint32_t tile = kv_base / 128;
    const uint32_t nt = (variant.kv_len + 127) / 128;
    if (skip) {
      if (w == 0 && tid.x % 4 == 0) {
#pragma unroll
        for (uint32_t mq = 0; mq < KTraits::NUM_MMA_Q; ++mq) {
#pragma unroll
          for (uint32_t j = 0; j < 2; ++j) {
            const uint32_t row = packed_q_base + mq * 16 + tid.x / 4 + 8 * j;
            if (row < group_size)
              variant.our_candidates[(kv_head * group_size + row) * nt + tile] = -1;
          }
        }
      }
      return;
    }
#pragma unroll
    for (uint32_t mq = 0; mq < KTraits::NUM_MMA_Q; ++mq) {
#pragma unroll
      for (uint32_t j = 0; j < 2; ++j) {
        const uint32_t row = packed_q_base + mq * 16 + tid.x / 4 + 8 * j;
        float best = -math::inf;
        uint32_t idx = 0xffffffff;
        if (!skip) {
#pragma unroll
          for (uint32_t mk = 0; mk < KTraits::NUM_MMA_KV; ++mk) {
#pragma unroll
            for (uint32_t r = 0; r < 4; ++r) {
              const uint32_t reg = 2 * j + (r / 2) * 4 + r % 2;
              const float value = scores[mq][mk][reg];
              const uint32_t pos = kv_base + mk * 16 + 2 * (tid.x % 4) +
                                   8 * (r / 2) + r % 2;
              if (pos < variant.kv_len && (value > best || (value == best && pos < idx))) {
                best = value; idx = pos;
              }
            }
          }
#pragma unroll
          for (uint32_t delta = 2; delta > 0; delta >>= 1) {
            const float other = math::shfl_xor_sync(best, delta);
            const uint32_t oi = __shfl_xor_sync(0xffffffff, idx, delta);
            if (other > best || (other == best && oi < idx)) { best = other; idx = oi; }
          }
        }
        const uint32_t local_row = get_warp_idx_q<KTraits>(tid.y) *
            KTraits::NUM_MMA_Q * 16 + mq * 16 + tid.x / 4 + 8 * j;
        if (tid.x % 4 == 0) {
          values[w * TQ + local_row] = best;
          positions[w * TQ + local_row] = idx;
        }
      }
    }
    __syncthreads();
    if (w == 0 && tid.x % 4 == 0) {
#pragma unroll
      for (uint32_t mq = 0; mq < KTraits::NUM_MMA_Q; ++mq) {
#pragma unroll
        for (uint32_t j = 0; j < 2; ++j) {
          const uint32_t row = packed_q_base + mq * 16 + tid.x / 4 + 8 * j;
          const uint32_t lr = get_warp_idx_q<KTraits>(tid.y) *
              KTraits::NUM_MMA_Q * 16 + mq * 16 + tid.x / 4 + 8 * j;
          float best = -math::inf;
          uint32_t idx = 0xffffffff;
#pragma unroll
          for (uint32_t warp = 0; warp < NK; ++warp) {
            const float v = values[warp * TQ + lr];
            const uint32_t p = positions[warp * TQ + lr];
            if (v > best || (v == best && p < idx)) { best = v; idx = p; }
          }
          if (row < group_size) {
            variant.our_candidates[(kv_head * group_size + row) * nt + tile] =
                skip ? -1 : int32_t(idx);
          }
        }
      }
    }
    // Prevent a fast warp from overwriting scratch for the next tile.
    __syncthreads();
  }
}
