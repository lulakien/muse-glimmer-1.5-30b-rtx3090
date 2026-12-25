// [had8] INT8 GEMM for prefill parts on sm_86: CUTLASS kernel with 128x256x64 tiles and 3 stages instead of the 128x128x64
// and 5 stages of vLLM's cutlass_scaled_mm. Same math as its ScaledEpilogue: out = half(a_scale[m] * (b_scale[n] * acc)),
// and acc is an exact int32 sum, so every output bit is the same whatever the tile (checked at boot and in
// tests/had8_gemm_bench.py). Headers: the CUTLASS copy inside the image's FlashInfer wheel.
#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/epilogue/threadblock/fusion/visitors.hpp"
#include "cutlass/gemm/kernel/default_gemm_universal_with_visitor.h"

using namespace cute;
namespace et = cutlass::epilogue::threadblock;

template <int TM, int TN, int TK, int WM, int WN, int WK, int Stages>
struct V {
  using Tile = cutlass::gemm::GemmShape<TM, TN, TK>;
  using Warp = cutlass::gemm::GemmShape<WM, WN, WK>;
  using Map = et::OutputTileThreadLayout<Tile, Warp, float, 4, 1>;
  using Acc = et::VisitorAccFetch;
  using SA = et::VisitorColBroadcast<Map, float, Stride<_1, _0, _0>>;  // token scale  [M]
  using SB = et::VisitorRowBroadcast<Map, float, Stride<_0, _1, _0>>;  // weight scale [N]
  using C0 = et::VisitorCompute<cutlass::multiplies, float, float, cutlass::FloatRoundStyle::round_to_nearest>;
  using E0 = et::Sm80EVT<C0, SB, Acc>;
  using C1 = et::VisitorCompute<cutlass::multiplies, cutlass::half_t, float, cutlass::FloatRoundStyle::round_to_nearest>;
  using E1 = et::Sm80EVT<C1, SA, E0>;
  using D = et::VisitorAuxStore<Map, cutlass::half_t, cutlass::FloatRoundStyle::round_to_nearest,
                                Stride<int64_t, _1, _0>>;
  using EVTD = et::Sm80EVT<D, E1>;
  using Kernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
      int8_t, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone, 16,
      int8_t, cutlass::layout::ColumnMajor, cutlass::ComplexTransform::kNone, 16,
      float, cutlass::layout::RowMajor, 4, int32_t, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      Tile, Warp, cutlass::gemm::GemmShape<16, 8, 32>, EVTD, cutlass::gemm::threadblock::ThreadblockSwizzleStreamK,
      Stages, cutlass::arch::OpMultiplyAddSaturate, 1>::GemmKernel;
  using Op = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;

  static typename Op::Arguments args(const int8_t *a, const int8_t *b, float *sa, float *sb, cutlass::half_t *d,
                                     int m, int n, int k) {
    typename E0::Arguments e0{{sb}, {}, {}};
    typename E1::Arguments e1{{sa}, e0, {}};
    typename D::Arguments dd{d, Stride<int64_t, _1, _0>{int64_t(n), _1{}, _0{}}};
    typename EVTD::Arguments ea{e1, dd};
    return typename Op::Arguments{cutlass::gemm::GemmUniversalMode::kGemm, {m, n, k}, 1, ea,
                                  a, b, nullptr, nullptr, 0, 0, 0, 0, k, k, n, n};
  }
  static int run(const int8_t *a, const int8_t *b, float *sa, float *sb, cutlass::half_t *d, int m, int n, int k,
                 void *ws, size_t *need, cudaStream_t s) {
    Op op;
    auto x = args(a, b, sa, sb, d, m, n, k);
    if (need) { *need = Op::get_workspace_size(x); return 0; }
    if (Op::can_implement(x) != cutlass::Status::kSuccess) return -1;
    return op(x, ws, s) == cutlass::Status::kSuccess ? 0 : -2;
  }
};

extern "C" int had8_gemm(const void *a, const void *b, void *sa, void *sb, void *d, int m, int n, int k, void *ws,
                         size_t *need, void *stream) {
  return V<128, 256, 64, 64, 64, 64, 3>::run((const int8_t *)a, (const int8_t *)b, (float *)sa, (float *)sb,
                                             (cutlass::half_t *)d, m, n, k, ws, need, (cudaStream_t)stream);
}
