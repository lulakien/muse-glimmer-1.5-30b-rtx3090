#pragma once

#include <humming/utils/all.cuh>


template <class Ctx, class ArithClass>
struct WMMA {
public:
  using MmaOpClass = typename Ctx::MmaOpClass;
  using MmaShape = typename Ctx::MmaShape;
  using WarpShape = typename Ctx::WarpShape;
  using ElementA = typename Ctx::ElementA;
  using ElementQB = typename Ctx::ElementQB;
  using ElementB = typename Ctx::ElementB;
  using CRegistersType = typename MmaOpClass::CRegisters;
  using CRegistersArrayType = CRegistersType[WarpShape::M / MmaShape::M][WarpShape::N / MmaShape::N];

  static constexpr bool kHasZeroPoint = Ctx::kHasZeroPoint;
  static constexpr bool kIsFpZeroPoint = Ctx::kIsFpZeroPoint;
  static constexpr bool kUseFusedE8m0Scale = Ctx::kUseFusedE8m0Scale;
  static constexpr bool kNativeMixed = MmaOpClass::kNativeMixed;
  static constexpr bool kUseNativeDequant = Ctx::kUseNativeDequant && kUseNativeWeightDequant<ElementQB, ElementB>;

  static constexpr uint32_t kPartMmaShapeK = 256 / ElementA::kBits;
  static constexpr uint32_t kNumWarpShapeNSplits = WarpShape::N == ElementA::kBits * 2 ? 2 : 1;

  Ctx &ctx;
  ArithClass &arith;
  typename MmaOpClass::ARegisters regs_a[2][WarpShape::M / MmaShape::M][kPartMmaShapeK / MmaShape::K];
  uint32_t regs_qb[2][ElementQB::kBits * (16 / ElementA::kBits)];
  typename MmaOpClass::BRegisters regs_b[2][WarpShape::N / MmaShape::N][kPartMmaShapeK / MmaShape::K];
  alignas(16) CRegistersArrayType regs_c[2];

  CUDA_INLINE
  WMMA(Ctx &ctx, ArithClass &arith)
      : ctx(ctx), arith(arith) {
  }

  CUDA_INLINE
  void zero_accum() {
    uint32_t *regs_c_ptr = regs_c_as_ptr(0);
    PRAGMA_UNROLL
    for (uint32_t i = 0; i < sizeof(regs_c) / 4; i++) {
      regs_c_ptr[i] = 0;
    };
  };

  CUDA_INLINE
  void transform_b(uint32_t buffer_id, uint32_t iter_id) {
    if constexpr (Ctx::kUseLdmatrixDequant || (!kNativeMixed && std::is_same<ElementB, ElementQB>::value)) {
      return;
    } else if constexpr (kNativeMixed) {
      PRAGMA_UNROLL
      for (uint32_t i = 0; i < WarpShape::N / 16; i++) {
        uint32_t *regs_b_ptr = reinterpret_cast<uint32_t *>(regs_b[buffer_id][i * 16 / MmaShape::N]);
        repack_native_mxf8f6f4<ElementQB>(regs_qb[buffer_id], regs_b_ptr, i);
      }
    } else if constexpr (kUseFusedE8m0Scale) {
      uint32_t *regs_b_ptr = reinterpret_cast<uint32_t *>(regs_b[buffer_id]);
      fused_dequant_for_mxfp4<ElementB, WarpShape::N / 16, false>(regs_qb[buffer_id], regs_b_ptr, arith.bs[buffer_id]);
    } else if constexpr (Ctx::kUseF16WeightLayout) {
      // [w4a8] words loaded by S2RMemoryLoaderB::load_f16_layout. For 16-column group i, nibbles of the k16 word
      // (0, 4, 1, 5) are column 16i + lane/4 at k = 2t, 2t+1, 2t+8, 2t+9 and nibbles (2, 6, 3, 7) are column +8.
      // They fill the int8 m16n8k32 B registers whose bytes the MMA takes as k = 4t..4t+3 (row 2j) and
      // 16 + 4t..4t+3 (row 2j + 1); the caller permutes the activation columns to match:
      //   x_kernel[32c + 4t + j] = x[32c + 2t + (0, 1, 8, 9)[j]],  x_kernel[32c + 16 + p] = x[32c + 16 + perm(p)].
      static_assert(ElementA::kBits == 8 && ElementQB::kBits == 4 && MmaShape::N == 8 && MmaShape::K == 32);
      constexpr uint32_t kWords = WarpShape::N / 16;
      PRAGMA_UNROLL
      for (uint32_t i = 0; i < kWords; i++) {
        uint32_t *regs_b_ptr = reinterpret_cast<uint32_t *>(regs_b[buffer_id][i * 16 / MmaShape::N]);
        uint4 zp_vals = arith.prepare_zp_for_dequant(buffer_id, i);
        const uint32_t *zp = reinterpret_cast<const uint32_t *>(&zp_vals);
        uint32_t w0 = regs_qb[buffer_id][i];
        uint32_t w1 = regs_qb[buffer_id][kWords + i];
        uint32_t e0 = w0 & 0x0F0F0F0Fu, o0 = (w0 >> 4) & 0x0F0F0F0Fu;
        uint32_t e1 = w1 & 0x0F0F0F0Fu, o1 = (w1 >> 4) & 0x0F0F0F0Fu;
        regs_b_ptr[0] = uint_to_int<ElementQB, ElementB, kHasZeroPoint>(__byte_perm(e0, o0, 0x6420), zp[0]);
        regs_b_ptr[1] = uint_to_int<ElementQB, ElementB, kHasZeroPoint>(__byte_perm(e1, o1, 0x6420), zp[1]);
        regs_b_ptr[2] = uint_to_int<ElementQB, ElementB, kHasZeroPoint>(__byte_perm(e0, o0, 0x7531), zp[2]);
        regs_b_ptr[3] = uint_to_int<ElementQB, ElementB, kHasZeroPoint>(__byte_perm(e1, o1, 0x7531), zp[3]);
        arith.may_apply_bs_and_zp_on_b(regs_b_ptr, i, buffer_id);
      }
    } else {
      if constexpr (ElementQB::kBits == 1 && kNumWarpShapeNSplits == 2) {
        regs_qb[buffer_id][0] = regs_qb[buffer_id][0] >> (ctx.warp_id() % 2 * (ElementA::kBits / 2));
      }

      PRAGMA_UNROLL
      for (uint32_t i = 0; i < WarpShape::N / 16; i++) {
        uint32_t *regs_b_ptr = reinterpret_cast<uint32_t *>(regs_b[buffer_id][i * 16 / MmaShape::N]);
        uint4 zp_vals = arith.prepare_zp_for_dequant(buffer_id, i);
        uint32_t *zp_vals_ptr = reinterpret_cast<uint32_t *>(&zp_vals);
        if constexpr (kUseNativeDequant) {
          dequant_native<ElementQB, ElementB>(regs_qb[buffer_id], regs_b_ptr, i);
        } else {
          dequant<ElementQB, ElementB, kHasZeroPoint, kIsFpZeroPoint, kNumWarpShapeNSplits>(regs_qb[buffer_id], regs_b_ptr, i, zp_vals_ptr);
        }
        arith.may_apply_bs_and_zp_on_b(regs_b_ptr, i, buffer_id);
      };
    }
  };

  CUDA_INLINE
  void run(uint32_t stage_id, uint32_t iter_id) {
    uint32_t buffer_id = iter_id % 2;
    PRAGMA_UNROLL
    for (uint32_t k = 0; k < kPartMmaShapeK / MmaShape::K; k++) {
      PRAGMA_UNROLL
      for (uint32_t j = 0; j < WarpShape::N / MmaShape::N; j++) {
        PRAGMA_UNROLL
        for (uint32_t m = 0; m < WarpShape::M / MmaShape::M; m++) {
          if constexpr (ElementA::kBits == 16 && MmaShape::M == 8 && MmaShape::N == 16 && MmaShape::K == 8 && !USE_PPU) {
            uint32_t *weight_values = reinterpret_cast<uint32_t *>(regs_b[buffer_id][j]);
            uint32_t transposed_b[2] = {weight_values[k], weight_values[k + 2]};
            MmaOpClass::fma(regs_a[buffer_id][m][k], transposed_b, regs_c[0][m][j], regs_c[0][m][j]);
          } else {
            MmaOpClass::fma(regs_a[buffer_id][m][k], regs_b[buffer_id][j][k], regs_c[0][m][j], regs_c[0][m][j]);
          }
          arith.may_apply_as_and_bs_on_mma_c(regs_c_as_ptr(), m, j, k, iter_id);
        }
      }
    }
  };

  template <class T = uint32_t>
  CUDA_INLINE T *regs_a_as_ptr(uint32_t buffer_id) {
    return reinterpret_cast<T *>(regs_a[buffer_id]);
  };

  template <class T = uint32_t>
  CUDA_INLINE T *regs_qb_as_ptr(uint32_t buffer_id) {
    if constexpr (Ctx::kUseLdmatrixDequant || (!kNativeMixed && std::is_same<ElementB, ElementQB>::value)) {
      return reinterpret_cast<T *>(regs_b[buffer_id]);
    } else {
      return reinterpret_cast<T *>(regs_qb[buffer_id]);
    };
  };

  template <class T = uint32_t>
  CUDA_INLINE T *regs_b_as_ptr() {
    return reinterpret_cast<T *>(regs_b);
  };

  template <class T = uint32_t>
  CUDA_INLINE T *regs_c_as_ptr(uint32_t buffer_id = 0) {
    return reinterpret_cast<T *>(regs_c[buffer_id]);
  };

  template <class T = uint32_t>
  CUDA_INLINE T *final_regs_c_as_ptr() {
    if constexpr (ElementA::kBits == 16 && MmaShape::M == 8 && MmaShape::N == 16 && !USE_PPU) {
      // Restore the logical 8x16 accumulator layout before the epilogue.
      uint32_t lane = ctx.lane_id();
      uint32_t source_lane = (lane % 4) * 8 + lane / 8;
      bool is_odd_row = (lane / 4) % 2;
      PRAGMA_UNROLL
      for (uint32_t m = 0; m < WarpShape::M / MmaShape::M; m++) {
        PRAGMA_UNROLL
        for (uint32_t n = 0; n < WarpShape::N / MmaShape::N; n++) {
          auto &values = regs_c[0][m][n];
          PRAGMA_UNROLL
          for (uint32_t column = 0; column < 2; column++) {
            if constexpr (sizeof(typename MmaOpClass::ValTypeC) == 4) {
              float even_first = __shfl_sync(0xffffffff, values[column * 2], source_lane);
              float odd_first = __shfl_sync(0xffffffff, values[column * 2 + 1], source_lane);
              float even_second = __shfl_sync(0xffffffff, values[column * 2], source_lane + 4);
              float odd_second = __shfl_sync(0xffffffff, values[column * 2 + 1], source_lane + 4);
              values[column * 2] = is_odd_row ? odd_first : even_first;
              values[column * 2 + 1] = is_odd_row ? odd_second : even_second;
            } else {
              uint32_t first = __shfl_sync(0xffffffff, values[column], source_lane);
              uint32_t second = __shfl_sync(0xffffffff, values[column], source_lane + 4);
              values[column] = __byte_perm(first, second, is_odd_row ? 0x7632 : 0x5410);
            }
          }
        }
      }
    }
    return regs_c_as_ptr<T>(final_regs_c_index());
  };

  static constexpr uint32_t final_regs_c_index() {
    uint32_t index = 0;
    constexpr bool kIsGroupInputScale = Ctx::kInputScaleGroupSize > 0;
    constexpr bool kIsGroupWeightScale = Ctx::kIsGroupWeightScale;
    constexpr bool kIsBlockWeightScale = Ctx::kIsBlockWeightScale;

    if constexpr (ElementA::kBits < 16 && kIsGroupInputScale) {
      index = 1;
    }

    if constexpr (ElementA::kBits < 16 && !kUseFusedE8m0Scale && (kIsGroupWeightScale || kIsBlockWeightScale)) {
      index = 1;
    }

    return index;
  }
};
