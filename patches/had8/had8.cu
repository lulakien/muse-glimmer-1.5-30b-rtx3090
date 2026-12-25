// [had8] Hadamard-128 + INT8 helpers for Muse Glimmer's uint4 (gs256, fp scale / fp zero point) humming weights.
//   y = x W^T = (x H)(W H)^T / 128        H = 128-point Walsh-Hadamard (symmetric, H H = 128 I)
// had8_weight: packed uint4 weights (humming's 16-bit-activation layout, the serving copy) -> per-row INT8 of W H.
// had8_act:    fp16 activations -> per-token INT8 of x H and the token scale.
#include <cmath>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define UNROLL _Pragma("unroll")
// One word holds rows n / n + 8 at columns 2t + {0, 8, 1, 9}: nibbles n:(0, 8), n + 8:(0, 8), n:(1, 9), n + 8:(1, 9).
// Returns row n in bits 0..3 and row n + 8 in bits 16..19 for column 2t + (j & 1) + 8 * (j >> 1).
#define NIBBLES(q, j) ((((q) >> (16 * ((j) & 1) + 4 * ((j) >> 1))) & 0xFu) | \
                       ((((q) >> (16 * ((j) & 1) + 4 * ((j) >> 1))) & 0xF00u) << 8))

template <typename T>
__device__ __forceinline__ void fwht128(T *v) {
  UNROLL for (int s = 1; s < 128; s <<= 1) {
    UNROLL for (int i = 0; i < 128; i++) {
      if (!(i & s)) {
        T a = v[i], b = v[i | s];
        v[i] = a + b;
        v[i | s] = a - b;
      }
    }
  }
}

// One thread = one 128-column block of the row pair (n, n + 8). Threads 0..31 of a warp cover the 32 pairs of one
// 64-row block, so a warp reads whole 512-byte runs. Both rows are carried in one int32 (lo + 65536 * hi): every
// FWHT step is linear, |values| <= 15 * 128, so the integer transform is exact.
// MODE 0: out = int8 [N, K]; scale[n] = output unit (max / 127) set by a MODE 1 pass.  MODE 1: out = fp32 [N, K/128]
// absolute block maxima.
template <int MODE>
__global__ void weight_kernel(const uint32_t *__restrict__ w, const __half *__restrict__ s, const __half *__restrict__ zp,
                              const float *__restrict__ inv, void *__restrict__ out, int N, int K) {
  const int kblocks = K / 128, nblocks = N / 64;
  const int warp = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  if (warp >= kblocks * nblocks) return;
  const int nb = warp / kblocks, kb = warp - nb * kblocks;
  const int c = lane >> 2, i = lane & 3;  // rows 64 nb + 16 i + c and + 8
  int v[128];
  const uint32_t *p = w + (size_t)kb * 8 * N * 2 + (size_t)nb * 128 + c * 16 + i;
  UNROLL for (int r = 0; r < 8; r++) {
    UNROLL for (int t = 0; t < 4; t++) {
      const uint32_t q = p[(size_t)r * N * 2 + t * 4];
      UNROLL for (int j = 0; j < 4; j++) {
        const int k = r * 16 + 2 * t + (j & 1) + 8 * (j >> 1);
        v[k] = NIBBLES(q, j);
      }
    }
  }
  fwht128(v);
  const int g = kb / 2;
  const int n0 = nb * 64 + 16 * i + c;
  UNROLL for (int h = 0; h < 2; h++) {
    const int n = n0 + 8 * h;
    const int col = nb * 64 + 8 * (n & 7) + ((n & 63) >> 3);  // humming's transformed scale / zero-point column
    const float sc = __half2float(s[(size_t)g * N + col]);
    const float z = 128.f * __half2float(zp[(size_t)g * N + col]);
    if (MODE == 1) {
      float m = 0.f;
      UNROLL for (int k = 0; k < 128; k++) {
        const int lo = (int)(int16_t)v[k];
        float f = (float)(h ? (v[k] - lo) >> 16 : lo);
        if (k == 0) f -= z;
        m = fmaxf(m, fabsf(f));
      }
      ((float *)out)[(size_t)n * kblocks + kb] = m * sc;
    } else {
      const float f = sc * inv[n];
      uint32_t o[32];
      UNROLL for (int b = 0; b < 32; b++) {
        uint32_t r = 0;
        UNROLL for (int j = 0; j < 4; j++) {
          const int k = 4 * b + j;
          const uint32_t biased = (uint32_t)(v[k] + 0x20002000);  // both halves now positive
          float x = __uint_as_float(0x4B000000u | (h ? biased >> 16 : biased & 0xFFFFu)) - 8396800.f;  // 2^23 + 2^13
          if (k == 0) x -= z;
          const uint32_t y = __float_as_uint(fmaf(x, f, 12582912.f));  // rint in the low mantissa bits
          r |= (y & 0xFFu) << (8 * j);
        }
        o[b] = r;
      }
      uint4 *d = (uint4 *)((int8_t *)out + (size_t)n * K + (size_t)kb * 128);
      UNROLL for (int b = 0; b < 8; b++) d[b] = make_uint4(o[4 * b], o[4 * b + 1], o[4 * b + 2], o[4 * b + 3]);
    }
  }
}

// One block = one row, one thread = one 128-column block. scale[m] = amax / 127 / 128 (the 1/128 of H H^T), or NaN if
// the row has a NaN or Inf: fmaxf skips NaN and the INT8 codes cannot carry it, so the scale does (whole output row NaN).
__global__ void act_kernel(const __half *__restrict__ x, int8_t *__restrict__ q, float *__restrict__ scale, int K,
                           int stride) {
  extern __shared__ float sh[];
  const int m = blockIdx.x, kb = threadIdx.x, kblocks = K / 128;
  float v[128];
  float mx = 0.f;
  if (kb < kblocks) {
    const uint4 *p = (const uint4 *)(x + (size_t)m * stride + kb * 128);
    UNROLL for (int b = 0; b < 16; b++) {
      const uint4 u = p[b];
      const uint32_t a[4] = {u.x, u.y, u.z, u.w};
      UNROLL for (int j = 0; j < 4; j++) {
        const float2 f = __half22float2(*(const __half2 *)&a[j]);
        v[8 * b + 2 * j] = f.x;
        v[8 * b + 2 * j + 1] = f.y;
      }
    }
    fwht128(v);
    UNROLL for (int k = 0; k < 128; k++) mx = fmaxf(mx, fabsf(v[k]));
    if (!(fabsf(v[0]) < INFINITY)) mx = INFINITY;  // v[0] = the block's sum: not finite iff an input is not
  }
  // warp max, then over the warps' first lanes
  UNROLL for (int d = 16; d; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, d));
  if ((kb & 31) == 0) sh[kb >> 5] = mx;
  __syncthreads();
  mx = 1e-20f;
  for (int i = 0; i < (int)blockDim.x / 32; i++) mx = fmaxf(mx, sh[i]);
  if (kb == 0) scale[m] = mx < INFINITY ? mx * (1.f / (127.f * 128.f)) : NAN;
  if (kb >= kblocks) return;
  const float f = 127.f / mx;
  uint4 *d = (uint4 *)(q + (size_t)m * K + kb * 128);
  UNROLL for (int b = 0; b < 8; b++) {
    uint32_t o[4];
    UNROLL for (int w = 0; w < 4; w++) {
      uint32_t r = 0;
      UNROLL for (int j = 0; j < 4; j++)
        r |= (__float_as_uint(fmaf(v[16 * b + 4 * w + j], f, 12582912.f)) & 0xFFu) << (8 * j);
      o[w] = r;
    }
    d[b] = make_uint4(o[0], o[1], o[2], o[3]);
  }
}

#define CHECK(e) do { cudaError_t err = (e); if (err != cudaSuccess) return (int)err; } while (0)
extern "C" {
const char *had8_error(int e) { return cudaGetErrorString((cudaError_t)e); }
// N % 64 == 0, K % 256 == 0. Returns 0 or the CUDA error.
int had8_weight(const void *w, const void *s, const void *zp, const void *inv, void *out, int N, int K, int mode,
                void *stream) {
  const int warps = (N / 64) * (K / 128), per = 3;
  dim3 grid((warps + per - 1) / per), block(per * 32);
  if (mode) weight_kernel<1><<<grid, block, 0, (cudaStream_t)stream>>>((const uint32_t *)w, (const __half *)s,
      (const __half *)zp, (const float *)inv, out, N, K);
  else weight_kernel<0><<<grid, block, 0, (cudaStream_t)stream>>>((const uint32_t *)w, (const __half *)s,
      (const __half *)zp, (const float *)inv, out, N, K);
  CHECK(cudaGetLastError());
  return 0;
}
int had8_act(const void *x, void *q, void *scale, int M, int K, int stride, void *stream) {
  const int threads = (K / 128 + 31) / 32 * 32;
  act_kernel<<<dim3(M), dim3(threads), threads * sizeof(float), (cudaStream_t)stream>>>((const __half *)x, (int8_t *)q,
      (float *)scale, K, stride);
  CHECK(cudaGetLastError());
  return 0;
}
}
