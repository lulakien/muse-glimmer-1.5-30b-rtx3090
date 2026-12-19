"""TP2 all-reduce / all-gather through mapped pinned host memory, for GPUs without P2P (RTX 3090 GeForce).

Each rank's kernel: every CTA copies its chunk of the input into this rank's host slot, fences
(__threadfence_system), publishes a per-CTA sequence number in host memory, spins until the peer's CTA
has published the same sequence number, then reads the peer chunk and writes in + peer (fp32 add,
rounded once; a+b == b+a, so both ranks get bit-identical results). The sequence counters live in
device memory and are bumped by the kernel itself, so the op is CUDA-graph safe.
The host buffer is a /dev/shm file mmapped by both processes and cudaHostRegister'ed (mapped).

Ported unchanged from the Inkling 2 Mini recipe for the vLLM 0.1.dev26393 image; only difference:
the elementwise add also accepts float32 (two ranks apply a single fp32 add either way, so it is
still bit-identical to NCCL's two-rank all-reduce).
"""
import ctypes
import mmap
import os

import torch
from torch.utils.cpp_extension import load_inline

CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>

// host layout: [flags: 2 ranks x MAXB CTAs x 32 uint32 (128 B each)] [slot(rank, parity): 4 x cap bytes]
// Slots are double-buffered by sequence parity: when a rank starts call k+1 the peer may still be
// reading this rank's slot for call k (it has published call k, so it has finished call k-1).
constexpr int MAXB = 256;

__device__ __forceinline__ unsigned ld_volatile(const unsigned* p) {
  unsigned v; asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v;
}
__device__ __forceinline__ float to_f(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float to_f(__half x) { return __half2float(x); }
__device__ __forceinline__ float to_f(float x) { return x; }
template <typename T> __device__ __forceinline__ T from_f(float x);
template <> __device__ __forceinline__ __nv_bfloat16 from_f(float x) { return __float2bfloat16_rn(x); }
template <> __device__ __forceinline__ __half from_f(float x) { return __float2half_rn(x); }
template <> __device__ __forceinline__ float from_f(float x) { return x; }

// [hostpf] L2 prefetch role: CTAs past the all-reduce's own blocks issue one prefetch.global.L2 per 128-byte line
// of up to two weight ranges (the next HyperConnection mix's int8 weights), so they load while the all-reduce waits
// on PCIe. Fire-and-forget: no data is read into registers and nothing waits on them; a wrong hint only costs time.
// [hostar2] the delay is a device global (set_pf_delay, HOSTAR_PF_DELAY_NS) instead of a compile-time constant, so it
// can be swept without rebuilding; read at run time, so CUDA-graph replays see the current value.
__device__ unsigned int g_pf_delay_ns = 0;

__device__ __forceinline__ void l2_prefetch_role(int pb, int npb, const char* p0, int64_t n0, const char* p1,
                                                 int64_t n1) {
  const unsigned delay = g_pf_delay_ns;  // let the all-reduce's own stores and loads go first
  if (delay) {
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); } while (t - t0 < delay);
  }
  const int64_t stride = (int64_t)npb * blockDim.x * 128;
  for (int64_t off = ((int64_t)pb * blockDim.x + threadIdx.x) * 128; off < n0; off += stride)
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p0 + off));
  for (int64_t off = ((int64_t)pb * blockDim.x + threadIdx.x) * 128; off < n1; off += stride)
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p1 + off));
}

template <typename T>
__global__ void hostar_kernel(const T* inp, T* outp, int64_t n, char* host,
                              int64_t cap, int rank, unsigned* seq, int nb, const char* pf0, int64_t pfn0,
                              const char* pf1, int64_t pfn1) {
  const int b = blockIdx.x;
  if (b >= nb) { l2_prefetch_role(b - nb, gridDim.x - nb, pf0, pfn0, pf1, pfn1); return; }
  unsigned* flags = reinterpret_cast<unsigned*>(host);
  const int64_t nvec = n * sizeof(T) / 16;          // n * sizeof(T) is a multiple of 16 (checked on host)
  const int64_t per = (nvec + nb - 1) / nb;
  const int64_t lo = b * per, hi = min(nvec, lo + per);
  const uint4* d = reinterpret_cast<const uint4*>(inp);
  uint4* o = reinterpret_cast<uint4*>(outp);
  __shared__ unsigned s;
  if (threadIdx.x == 0) { s = seq[b] + 1; seq[b] = s; }
  __syncthreads();
  const unsigned my = s;
  uint4* mine = reinterpret_cast<uint4*>(host + 2 * MAXB * 128 + (rank * 2 + (my & 1)) * cap);
  const uint4* peer = reinterpret_cast<const uint4*>(host + 2 * MAXB * 128 + ((1 - rank) * 2 + (my & 1)) * cap);
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) mine[i] = d[i];
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    volatile unsigned* f = flags + (rank * MAXB + b) * 32;
    *f = my;
    __threadfence_system();
    const unsigned* pf = flags + ((1 - rank) * MAXB + b) * 32;
    while (ld_volatile(pf) - my > 0x7fffffffu) {}  // wait until peer seq >= my (wrap-safe)
  }
  __syncthreads();
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    uint4 a = d[i];
    uint4 p;
    asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(p.x), "=r"(p.y), "=r"(p.z), "=r"(p.w) : "l"(peer + i));
    T* av = reinterpret_cast<T*>(&a);
    const T* pv = reinterpret_cast<const T*>(&p);
#pragma unroll
    for (int j = 0; j < 16 / (int)sizeof(T); ++j) av[j] = from_f<T>(to_f(av[j]) + to_f(pv[j]));
    o[i] = a;
  }
}

// [hostll] LL ("low-latency") variant for small messages, as in NCCL's LL protocol: every 8-byte word in host
// memory carries 4 data bytes plus the call's sequence number as a flag, written by one 16-byte volatile store
// ({d0, seq, d1, seq}). The reader polls the peer's words until both flags equal its own sequence number, so there
// is no __threadfence_system and no separate flag round trip. Same fp32 add as hostar_kernel, so the result is
// bit-identical. LL words live in their own region (never shared with the raw slots), double-buffered by parity.
template <typename T>
__global__ void hostll_kernel(const T* inp, T* outp, int64_t n, char* llbase,
                              int64_t llcap, int rank, unsigned* seq, int nb, const char* pf0, int64_t pfn0,
                              const char* pf1, int64_t pfn1) {
  const int b = blockIdx.x;
  if (b >= nb) { l2_prefetch_role(b - nb, gridDim.x - nb, pf0, pfn0, pf1, pfn1); return; }
  const int64_t nv = n * sizeof(T) / 8;            // 8 data bytes per 16-byte LL store
  const int64_t per = (nv + nb - 1) / nb;
  const int64_t lo = b * per, hi = min(nv, lo + per);
  const uint2* d = reinterpret_cast<const uint2*>(inp);
  uint2* o = reinterpret_cast<uint2*>(outp);
  __shared__ unsigned s;
  if (threadIdx.x == 0) { s = seq[b] + 1; seq[b] = s; }
  __syncthreads();
  const unsigned my = s;
  uint4* mine = reinterpret_cast<uint4*>(llbase + (rank * 2 + (my & 1)) * llcap);
  const uint4* peer = reinterpret_cast<const uint4*>(llbase + ((1 - rank) * 2 + (my & 1)) * llcap);
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    uint2 v = d[i];
    asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(mine + i), "r"(v.x), "r"(my), "r"(v.y), "r"(my) : "memory");
  }
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    uint4 p;
    do {
      asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(p.x), "=r"(p.y), "=r"(p.z), "=r"(p.w) : "l"(peer + i));
    } while (p.y != my || p.w != my);
    uint2 a = d[i];
    uint2 q = make_uint2(p.x, p.z);
    T* av = reinterpret_cast<T*>(&a);
    const T* pv = reinterpret_cast<const T*>(&q);
#pragma unroll
    for (int j = 0; j < 8 / (int)sizeof(T); ++j) av[j] = from_f<T>(to_f(av[j]) + to_f(pv[j]));
    o[i] = a;
  }
}

void hostll(torch::Tensor inp, torch::Tensor out, int64_t ll_ptr, int64_t llcap, int64_t rank,
            torch::Tensor seq, int64_t blocks, int64_t threads,
            int64_t pf0, int64_t pfn0, int64_t pf1, int64_t pfn1, int64_t pf_blocks) {
  TORCH_CHECK(inp.is_contiguous() && out.is_contiguous() && inp.numel() == out.numel());
  TORCH_CHECK(inp.scalar_type() == out.scalar_type() && (inp.numel() * inp.element_size()) % 16 == 0);
  TORCH_CHECK(2 * inp.numel() * inp.element_size() <= llcap && blocks <= MAXB && seq.numel() >= blocks);
  const c10::cuda::CUDAGuard guard(inp.device());
  auto stream = c10::cuda::getCurrentCUDAStream(inp.device().index());
  char* ll = reinterpret_cast<char*>(ll_ptr);
  unsigned* sq = reinterpret_cast<unsigned*>(seq.data_ptr());
  if (inp.scalar_type() == at::kBFloat16)
    hostll_kernel<__nv_bfloat16><<<blocks + pf_blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(inp.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), inp.numel(), ll, llcap, rank, sq, (int)blocks, reinterpret_cast<const char*>(pf0), pfn0, reinterpret_cast<const char*>(pf1), pfn1);
  else if (inp.scalar_type() == at::kHalf)
    hostll_kernel<__half><<<blocks + pf_blocks, threads, 0, stream>>>(
        reinterpret_cast<const __half*>(inp.data_ptr()),
        reinterpret_cast<__half*>(out.data_ptr()), inp.numel(), ll, llcap, rank, sq, (int)blocks, reinterpret_cast<const char*>(pf0), pfn0, reinterpret_cast<const char*>(pf1), pfn1);
  else if (inp.scalar_type() == at::kFloat)
    hostll_kernel<float><<<blocks + pf_blocks, threads, 0, stream>>>(
        reinterpret_cast<const float*>(inp.data_ptr()),
        reinterpret_cast<float*>(out.data_ptr()), inp.numel(), ll, llcap, rank, sq, (int)blocks, reinterpret_cast<const char*>(pf0), pfn0, reinterpret_cast<const char*>(pf1), pfn1);
  else TORCH_CHECK(false, "bf16/fp16/fp32 only");
}

// out = inp (this rank) + inp (peer); out may alias inp.
void hostar(torch::Tensor inp, torch::Tensor out, int64_t host_ptr, int64_t cap, int64_t rank,
            torch::Tensor seq, int64_t blocks, int64_t threads,
            int64_t pf0, int64_t pfn0, int64_t pf1, int64_t pfn1, int64_t pf_blocks) {
  TORCH_CHECK(inp.is_contiguous() && out.is_contiguous() && inp.numel() == out.numel());
  TORCH_CHECK(inp.scalar_type() == out.scalar_type() && (inp.numel() * inp.element_size()) % 16 == 0);
  TORCH_CHECK(inp.numel() * inp.element_size() <= cap && blocks <= MAXB && seq.numel() >= blocks);
  const c10::cuda::CUDAGuard guard(inp.device());
  auto stream = c10::cuda::getCurrentCUDAStream(inp.device().index());
  char* host = reinterpret_cast<char*>(host_ptr);
  unsigned* sq = reinterpret_cast<unsigned*>(seq.data_ptr());
  if (inp.scalar_type() == at::kBFloat16)
    hostar_kernel<__nv_bfloat16><<<blocks + pf_blocks, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(inp.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), inp.numel(), host, cap, rank, sq, (int)blocks, reinterpret_cast<const char*>(pf0), pfn0, reinterpret_cast<const char*>(pf1), pfn1);
  else if (inp.scalar_type() == at::kHalf)
    hostar_kernel<__half><<<blocks + pf_blocks, threads, 0, stream>>>(
        reinterpret_cast<const __half*>(inp.data_ptr()),
        reinterpret_cast<__half*>(out.data_ptr()), inp.numel(), host, cap, rank, sq, (int)blocks, reinterpret_cast<const char*>(pf0), pfn0, reinterpret_cast<const char*>(pf1), pfn1);
  else if (inp.scalar_type() == at::kFloat)
    hostar_kernel<float><<<blocks + pf_blocks, threads, 0, stream>>>(
        reinterpret_cast<const float*>(inp.data_ptr()),
        reinterpret_cast<float*>(out.data_ptr()), inp.numel(), host, cap, rank, sq, (int)blocks, reinterpret_cast<const char*>(pf0), pfn0, reinterpret_cast<const char*>(pf1), pfn1);
  else TORCH_CHECK(false, "bf16/fp16/fp32 only");
}

// [hostar2] pipelined raw all-reduce for the spec-verify sizes (64-256 KB). hostar_kernel runs write-all, fence, flag,
// wait, read-all, so this rank's PCIe writes (its host slot, upstream) and its reads (the peer's slot, downstream) never
// overlap. Here every CTA cuts its range into `nsub` sub-chunks: writer warps send sub-chunk j, fence, and publish a
// per-CTA counter (call * 64 + j + 1: monotonic, wrap-safe compare) while reader warps wait for the peer's counter to
// reach j + 1 (and for this CTA's own writers to be past j, so `out` may alias `inp`), then add sub-chunk j with U
// loads in flight per thread. Its own host slots, flag words and sequence counters (never shared with the raw or LL
// paths, so their double-buffer parities cannot interfere). Same fp32 add (in + peer, rounded once) as hostar_kernel:
// bit-identical results.
// fm = 0: membar.sys (fence.sc.sys, what hostar_kernel uses); fm = 1: fence.acq_rel.sys (release/acquire is all the
// flag protocol needs; lighter than the SC fence).
__device__ __forceinline__ void sys_fence(int fm) {
  if (fm == 1) asm volatile("fence.acq_rel.sys;" ::: "memory");
  else __threadfence_system();
}

__device__ __forceinline__ void named_bar(int id, int n) {
  asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory");
}

template <typename T, int U>
__global__ void hostar_pipe_kernel(const T* inp, T* outp, int64_t n, char* slots, int64_t cap, int rank,
                                   unsigned* seq, unsigned* pflags, int nb, int nsub, int wthreads,
                                   const char* pf0, int64_t pfn0, const char* pf1, int64_t pfn1, int fm) {
  const int b = blockIdx.x;
  if (b >= nb) { l2_prefetch_role(b - nb, gridDim.x - nb, pf0, pfn0, pf1, pfn1); return; }
  const int64_t nvec = n * sizeof(T) / 16;
  const int64_t per = (nvec + nb - 1) / nb;
  const int64_t lo = min(nvec, (int64_t)b * per), hi = min(nvec, lo + per);
  const int64_t sub = (hi - lo + nsub - 1) / nsub;
  const uint4* d = reinterpret_cast<const uint4*>(inp);
  uint4* o = reinterpret_cast<uint4*>(outp);
  __shared__ unsigned s;
  __shared__ volatile int wdone;
  if (threadIdx.x == 0) { s = seq[b] + 1; seq[b] = s; wdone = 0; }
  __syncthreads();
  const unsigned my = s;
  const unsigned base = my * 64u;
  uint4* mine = reinterpret_cast<uint4*>(slots + (rank * 2 + (my & 1)) * cap);
  const uint4* peer = reinterpret_cast<const uint4*>(slots + ((1 - rank) * 2 + (my & 1)) * cap);
  volatile unsigned* fmine = pflags + (rank * MAXB + b) * 32;
  const unsigned* fpeer = pflags + ((1 - rank) * MAXB + b) * 32;
  const int t = threadIdx.x;
  if (t < wthreads) {
    for (int j = 0; j < nsub; ++j) {
      const int64_t cl = lo + j * sub, ch = min(hi, cl + sub);
      for (int64_t i0 = cl + t; i0 < ch; i0 += (int64_t)wthreads * U) {
        uint4 v[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
          const int64_t i = i0 + (int64_t)u * wthreads;
          if (i < ch) v[u] = d[i];
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
          const int64_t i = i0 + (int64_t)u * wthreads;
          if (i < ch) mine[i] = v[u];
        }
      }
      sys_fence(fm);
      named_bar(1, wthreads);
      if (t == 0) { *fmine = base + j + 1; wdone = j + 1; }
    }
    if (t == 0) sys_fence(fm);
  } else {
    const int rt = t - wthreads, rthreads = blockDim.x - wthreads;
    for (int j = 0; j < nsub; ++j) {
      const int64_t cl = lo + j * sub, ch = min(hi, cl + sub);
      if (rt == 0) {
        const unsigned target = base + j + 1;
        while (ld_volatile(fpeer) - target > 0x7fffffffu) {}
        while (wdone <= j) {}
      }
      named_bar(2, rthreads);
      for (int64_t i0 = cl + rt; i0 < ch; i0 += (int64_t)rthreads * U) {
        uint4 p[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
          const int64_t i = i0 + (int64_t)u * rthreads;
          if (i < ch)
            asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(p[u].x), "=r"(p[u].y), "=r"(p[u].z), "=r"(p[u].w) : "l"(peer + i));
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
          const int64_t i = i0 + (int64_t)u * rthreads;
          if (i < ch) {
            uint4 a = d[i];
            T* av = reinterpret_cast<T*>(&a);
            const T* pv = reinterpret_cast<const T*>(&p[u]);
#pragma unroll
            for (int k = 0; k < 16 / (int)sizeof(T); ++k) av[k] = from_f<T>(to_f(av[k]) + to_f(pv[k]));
            o[i] = a;
          }
        }
      }
    }
  }
}

// [hostar2] v2: same protocol, but the writer warps never fence. After each sub-chunk they bar.arrive on that
// sub-chunk's named barrier (ids 1..nsub, each used once per call) and go on with the next sub-chunk; a separate
// flagger warp bar.syncs on it, issues the system-scope fence (cumulative: it covers the writers' stores, which
// happen-before it through the barrier, as in cooperative groups' grid sync) and publishes the counter. Readers as
// in v1 (named barrier 15). nsub <= 13.
template <typename T, int U>
__global__ void hostar_pipe2_kernel(const T* inp, T* outp, int64_t n, char* slots, int64_t cap, int rank,
                                    unsigned* seq, unsigned* pflags, int nb, int nsub, int wthreads,
                                    const char* pf0, int64_t pfn0, const char* pf1, int64_t pfn1, int fm) {
  const int b = blockIdx.x;
  if (b >= nb) { l2_prefetch_role(b - nb, gridDim.x - nb, pf0, pfn0, pf1, pfn1); return; }
  const int64_t nvec = n * sizeof(T) / 16;
  const int64_t per = (nvec + nb - 1) / nb;
  const int64_t lo = min(nvec, (int64_t)b * per), hi = min(nvec, lo + per);
  const int64_t sub = (hi - lo + nsub - 1) / nsub;
  const uint4* d = reinterpret_cast<const uint4*>(inp);
  uint4* o = reinterpret_cast<uint4*>(outp);
  __shared__ unsigned s;
  __shared__ volatile int wdone;
  if (threadIdx.x == 0) { s = seq[b] + 1; seq[b] = s; wdone = 0; }
  __syncthreads();
  const unsigned my = s;
  const unsigned base = my * 64u;
  uint4* mine = reinterpret_cast<uint4*>(slots + (rank * 2 + (my & 1)) * cap);
  const uint4* peer = reinterpret_cast<const uint4*>(slots + ((1 - rank) * 2 + (my & 1)) * cap);
  volatile unsigned* fmine = pflags + (rank * MAXB + b) * 32;
  const unsigned* fpeer = pflags + ((1 - rank) * MAXB + b) * 32;
  const int t = threadIdx.x;
  if (t < wthreads) {
    for (int j = 0; j < nsub; ++j) {
      const int64_t cl = lo + j * sub, ch = min(hi, cl + sub);
      for (int64_t i0 = cl + t; i0 < ch; i0 += (int64_t)wthreads * U) {
        uint4 v[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
          const int64_t i = i0 + (int64_t)u * wthreads;
          if (i < ch) v[u] = d[i];
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
          const int64_t i = i0 + (int64_t)u * wthreads;
          if (i < ch) mine[i] = v[u];
        }
      }
      asm volatile("bar.arrive %0, %1;" :: "r"(1 + j), "r"(wthreads + 32) : "memory");
    }
  } else if (t < wthreads + 32) {
    for (int j = 0; j < nsub; ++j) {
      asm volatile("bar.sync %0, %1;" :: "r"(1 + j), "r"(wthreads + 32) : "memory");
      if (t == wthreads) {
        sys_fence(fm);
        *fmine = base + j + 1;
        wdone = j + 1;
      }
    }
    if (t == wthreads) sys_fence(fm);
  } else {
    const int rt = t - wthreads - 32, rthreads = blockDim.x - wthreads - 32;
    for (int j = 0; j < nsub; ++j) {
      const int64_t cl = lo + j * sub, ch = min(hi, cl + sub);
      if (rt == 0) {
        const unsigned target = base + j + 1;
        while (ld_volatile(fpeer) - target > 0x7fffffffu) {}
        while (wdone <= j) {}
      }
      named_bar(15, rthreads);
      for (int64_t i0 = cl + rt; i0 < ch; i0 += (int64_t)rthreads * U) {
        uint4 p[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
          const int64_t i = i0 + (int64_t)u * rthreads;
          if (i < ch)
            asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(p[u].x), "=r"(p[u].y), "=r"(p[u].z), "=r"(p[u].w) : "l"(peer + i));
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
          const int64_t i = i0 + (int64_t)u * rthreads;
          if (i < ch) {
            uint4 a = d[i];
            T* av = reinterpret_cast<T*>(&a);
            const T* pv = reinterpret_cast<const T*>(&p[u]);
#pragma unroll
            for (int k = 0; k < 16 / (int)sizeof(T); ++k) av[k] = from_f<T>(to_f(av[k]) + to_f(pv[k]));
            o[i] = a;
          }
        }
      }
    }
  }
}

// [hostar2] v3 ("staggered"): one chunk per CTA, every CTA runs hostar_kernel's write/fence/flag/wait/read sequence on
// its own range, but CTA b starts writing only once CTA b-1 has issued its writes in this call (a per-CTA counter in
// device memory). The writes then go out chunk by chunk instead of all CTAs sharing the link until the end, so the
// first chunks reach the peer early and their reads overlap the later chunks' writes; each fence only waits for its
// own CTA's stores. Fixed CTA count per HostAllReduce (all CTAs see every call, so their counters agree).
template <typename T, int U>
__global__ void hostar_stag_kernel(const T* inp, T* outp, int64_t n, char* slots, int64_t cap, int rank,
                                   unsigned* seq, unsigned* pflags, int nb, int fm,
                                   const char* pf0, int64_t pfn0, const char* pf1, int64_t pfn1) {
  const int b = blockIdx.x;
  if (b >= nb) { l2_prefetch_role(b - nb, gridDim.x - nb, pf0, pfn0, pf1, pfn1); return; }
  const int64_t nvec = n * sizeof(T) / 16;
  const int64_t per = (nvec + nb - 1) / nb;
  const int64_t lo = min(nvec, (int64_t)b * per), hi = min(nvec, lo + per);
  const uint4* d = reinterpret_cast<const uint4*>(inp);
  uint4* o = reinterpret_cast<uint4*>(outp);
  unsigned* issued = seq + MAXB;  // [MAXB, 2 * MAXB): "CTA b issued its writes of call #" (device memory)
  __shared__ unsigned s;
  const int t = threadIdx.x;
  if (t == 0) {
    s = seq[b] + 1; seq[b] = s;
    if (b > 0) while (ld_volatile(issued + b - 1) - s > 0x7fffffffu) {}
  }
  __syncthreads();
  const unsigned my = s;
  uint4* mine = reinterpret_cast<uint4*>(slots + (rank * 2 + (my & 1)) * cap);
  const uint4* peer = reinterpret_cast<const uint4*>(slots + ((1 - rank) * 2 + (my & 1)) * cap);
  for (int64_t i0 = lo + t; i0 < hi; i0 += (int64_t)blockDim.x * U) {
    uint4 v[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int64_t i = i0 + (int64_t)u * blockDim.x;
      if (i < hi) v[u] = d[i];
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int64_t i = i0 + (int64_t)u * blockDim.x;
      if (i < hi) mine[i] = v[u];
    }
  }
  __syncthreads();
  if (t == 0) asm volatile("st.volatile.global.u32 [%0], %1;" :: "l"(issued + b), "r"(my) : "memory");
  sys_fence(fm);
  __syncthreads();
  if (t == 0) {
    volatile unsigned* f = pflags + (rank * MAXB + b) * 32;
    *f = my;
    sys_fence(fm);
    const unsigned* pf = pflags + ((1 - rank) * MAXB + b) * 32;
    while (ld_volatile(pf) - my > 0x7fffffffu) {}
  }
  __syncthreads();
  for (int64_t i0 = lo + t; i0 < hi; i0 += (int64_t)blockDim.x * U) {
    uint4 p[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int64_t i = i0 + (int64_t)u * blockDim.x;
      if (i < hi)
        asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(p[u].x), "=r"(p[u].y), "=r"(p[u].z), "=r"(p[u].w) : "l"(peer + i));
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int64_t i = i0 + (int64_t)u * blockDim.x;
      if (i < hi) {
        uint4 a = d[i];
        T* av = reinterpret_cast<T*>(&a);
        const T* pv = reinterpret_cast<const T*>(&p[u]);
#pragma unroll
        for (int k = 0; k < 16 / (int)sizeof(T); ++k) av[k] = from_f<T>(to_f(av[k]) + to_f(pv[k]));
        o[i] = a;
      }
    }
  }
}

template <typename T>
static void launch_pipe(const T* in, T* out, int64_t n, char* slots, int64_t cap, int rank, unsigned* sq,
                        unsigned* pflags, int nb, int nsub, int wthreads, int threads, int unroll,
                        const char* pf0, int64_t pfn0, const char* pf1, int64_t pfn1, int pf_blocks,
                        cudaStream_t stream, int version) {
  const int grid = nb + pf_blocks;
  const int fm = version / 10;
  version %= 10;
  if (version == 3) {
    if (unroll >= 4)
      hostar_stag_kernel<T, 4><<<grid, threads, 0, stream>>>(in, out, n, slots, cap, rank, sq, pflags, nb, fm,
                                                             pf0, pfn0, pf1, pfn1);
    else if (unroll == 2)
      hostar_stag_kernel<T, 2><<<grid, threads, 0, stream>>>(in, out, n, slots, cap, rank, sq, pflags, nb, fm,
                                                             pf0, pfn0, pf1, pfn1);
    else
      hostar_stag_kernel<T, 1><<<grid, threads, 0, stream>>>(in, out, n, slots, cap, rank, sq, pflags, nb, fm,
                                                             pf0, pfn0, pf1, pfn1);
    return;
  }
  if (version == 2) {
    if (unroll >= 4)
      hostar_pipe2_kernel<T, 4><<<grid, threads, 0, stream>>>(in, out, n, slots, cap, rank, sq, pflags, nb, nsub,
                                                              wthreads, pf0, pfn0, pf1, pfn1, fm);
    else if (unroll == 2)
      hostar_pipe2_kernel<T, 2><<<grid, threads, 0, stream>>>(in, out, n, slots, cap, rank, sq, pflags, nb, nsub,
                                                              wthreads, pf0, pfn0, pf1, pfn1, fm);
    else
      hostar_pipe2_kernel<T, 1><<<grid, threads, 0, stream>>>(in, out, n, slots, cap, rank, sq, pflags, nb, nsub,
                                                              wthreads, pf0, pfn0, pf1, pfn1, fm);
    return;
  }
  if (unroll >= 4)
    hostar_pipe_kernel<T, 4><<<grid, threads, 0, stream>>>(in, out, n, slots, cap, rank, sq, pflags, nb, nsub,
                                                           wthreads, pf0, pfn0, pf1, pfn1, fm);
  else if (unroll == 2)
    hostar_pipe_kernel<T, 2><<<grid, threads, 0, stream>>>(in, out, n, slots, cap, rank, sq, pflags, nb, nsub,
                                                           wthreads, pf0, pfn0, pf1, pfn1, fm);
  else
    hostar_pipe_kernel<T, 1><<<grid, threads, 0, stream>>>(in, out, n, slots, cap, rank, sq, pflags, nb, nsub,
                                                           wthreads, pf0, pfn0, pf1, pfn1, fm);
}

// out = inp (this rank) + inp (peer); out may alias inp. slots_ptr: 4 x cap bytes (rank, parity); pflags_ptr: flag words.
void hostar_pipe(torch::Tensor inp, torch::Tensor out, int64_t slots_ptr, int64_t pflags_ptr, int64_t cap,
                 int64_t rank, torch::Tensor seq, int64_t blocks, int64_t nsub, int64_t wthreads, int64_t threads,
                 int64_t unroll, int64_t pf0, int64_t pfn0, int64_t pf1, int64_t pfn1, int64_t pf_blocks,
                 int64_t version) {
  TORCH_CHECK(inp.is_contiguous() && out.is_contiguous() && inp.numel() == out.numel());
  TORCH_CHECK(inp.scalar_type() == out.scalar_type() && (inp.numel() * inp.element_size()) % 16 == 0);
  TORCH_CHECK(inp.numel() * inp.element_size() <= cap && blocks <= MAXB && seq.numel() >= blocks);
  TORCH_CHECK(threads % 32 == 0 && threads <= 1024 && seq.numel() >= 2 * MAXB);
  TORCH_CHECK(version % 10 == 3 || (nsub >= 1 && nsub <= 63 && wthreads % 32 == 0 && wthreads >= 32 &&
                                    threads - wthreads >= 32));
  TORCH_CHECK(version % 10 != 2 || (nsub <= 13 && threads - wthreads >= 64));
  const c10::cuda::CUDAGuard guard(inp.device());
  auto stream = c10::cuda::getCurrentCUDAStream(inp.device().index());
  char* slots = reinterpret_cast<char*>(slots_ptr);
  unsigned* pflags = reinterpret_cast<unsigned*>(pflags_ptr);
  unsigned* sq = reinterpret_cast<unsigned*>(seq.data_ptr());
  const char* p0 = reinterpret_cast<const char*>(pf0);
  const char* p1 = reinterpret_cast<const char*>(pf1);
  if (inp.scalar_type() == at::kBFloat16)
    launch_pipe<__nv_bfloat16>(reinterpret_cast<const __nv_bfloat16*>(inp.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), inp.numel(), slots, cap, rank, sq, pflags, blocks, nsub,
        wthreads, threads, unroll, p0, pfn0, p1, pfn1, pf_blocks, stream, (int)version);
  else if (inp.scalar_type() == at::kHalf)
    launch_pipe<__half>(reinterpret_cast<const __half*>(inp.data_ptr()),
        reinterpret_cast<__half*>(out.data_ptr()), inp.numel(), slots, cap, rank, sq, pflags, blocks, nsub,
        wthreads, threads, unroll, p0, pfn0, p1, pfn1, pf_blocks, stream, (int)version);
  else if (inp.scalar_type() == at::kFloat)
    launch_pipe<float>(reinterpret_cast<const float*>(inp.data_ptr()),
        reinterpret_cast<float*>(out.data_ptr()), inp.numel(), slots, cap, rank, sq, pflags, blocks, nsub,
        wthreads, threads, unroll, p0, pfn0, p1, pfn1, pf_blocks, stream, (int)version);
  else TORCH_CHECK(false, "bf16/fp16/fp32 only");
}

void set_pf_delay(int64_t ns) {
  const unsigned v = (unsigned)ns;
  C10_CUDA_CHECK(cudaMemcpyToSymbol(g_pf_delay_ns, &v, sizeof(v)));
}

// All-gather: out = [rank0 input ; rank1 input] (byte copy, any dtype). Same slot/flag/seq protocol.
__global__ void hostag_kernel(const uint4* d, uint4* o, int64_t nvec, char* host, int64_t cap, int rank,
                              unsigned* seq) {
  const int b = blockIdx.x, nb = gridDim.x;
  unsigned* flags = reinterpret_cast<unsigned*>(host);
  const int64_t per = (nvec + nb - 1) / nb;
  const int64_t lo = b * per, hi = min(nvec, lo + per);
  __shared__ unsigned s;
  if (threadIdx.x == 0) { s = seq[b] + 1; seq[b] = s; }
  __syncthreads();
  const unsigned my = s;
  uint4* mine = reinterpret_cast<uint4*>(host + 2 * MAXB * 128 + (rank * 2 + (my & 1)) * cap);
  const uint4* peer = reinterpret_cast<const uint4*>(host + 2 * MAXB * 128 + ((1 - rank) * 2 + (my & 1)) * cap);
  uint4* own_out = o + rank * nvec;
  uint4* peer_out = o + (1 - rank) * nvec;
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) { uint4 v = d[i]; mine[i] = v; own_out[i] = v; }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    volatile unsigned* f = flags + (rank * MAXB + b) * 32;
    *f = my;
    __threadfence_system();
    const unsigned* pf = flags + ((1 - rank) * MAXB + b) * 32;
    while (ld_volatile(pf) - my > 0x7fffffffu) {}
  }
  __syncthreads();
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    uint4 p;
    asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(p.x), "=r"(p.y), "=r"(p.z), "=r"(p.w) : "l"(peer + i));
    peer_out[i] = p;
  }
}

void hostag(torch::Tensor inp, torch::Tensor out, int64_t host_ptr, int64_t cap, int64_t rank,
            torch::Tensor seq, int64_t blocks, int64_t threads) {
  const int64_t nbytes = inp.numel() * inp.element_size();
  TORCH_CHECK(inp.is_contiguous() && out.is_contiguous() && out.numel() == 2 * inp.numel());
  TORCH_CHECK(inp.scalar_type() == out.scalar_type() && nbytes % 16 == 0 && nbytes <= cap);
  TORCH_CHECK(blocks <= MAXB && seq.numel() >= blocks);
  const c10::cuda::CUDAGuard guard(inp.device());
  auto stream = c10::cuda::getCurrentCUDAStream(inp.device().index());
  hostag_kernel<<<blocks, threads, 0, stream>>>(reinterpret_cast<const uint4*>(inp.data_ptr()),
      reinterpret_cast<uint4*>(out.data_ptr()), nbytes / 16, reinterpret_cast<char*>(host_ptr), cap, rank,
      reinterpret_cast<unsigned*>(seq.data_ptr()));
}
"""
CPP_SRC = ("void hostar(torch::Tensor inp, torch::Tensor out, int64_t host_ptr, int64_t cap, int64_t rank, "
           "torch::Tensor seq, int64_t blocks, int64_t threads, int64_t pf0, int64_t pfn0, int64_t pf1, "
           "int64_t pfn1, int64_t pf_blocks);\n"
           "void hostll(torch::Tensor inp, torch::Tensor out, int64_t ll_ptr, int64_t llcap, int64_t rank, "
           "torch::Tensor seq, int64_t blocks, int64_t threads, int64_t pf0, int64_t pfn0, int64_t pf1, "
           "int64_t pfn1, int64_t pf_blocks);\n"
           "void hostag(torch::Tensor inp, torch::Tensor out, int64_t host_ptr, int64_t cap, int64_t rank, "
           "torch::Tensor seq, int64_t blocks, int64_t threads);\n"
           "void hostar_pipe(torch::Tensor inp, torch::Tensor out, int64_t slots_ptr, int64_t pflags_ptr, int64_t cap, "
           "int64_t rank, torch::Tensor seq, int64_t blocks, int64_t nsub, int64_t wthreads, int64_t threads, "
           "int64_t unroll, int64_t pf0, int64_t pfn0, int64_t pf1, int64_t pfn1, int64_t pf_blocks, "
           "int64_t version);\n"
           "void set_pf_delay(int64_t ns);")

MAXB = 256
FLAG_BYTES = 2 * MAXB * 128
_ext = None


def ext():
    """Build (first time, ~1 min) or load the extension from <HOSTAR_BUILD_DIR or this dir>/."""
    global _ext
    if _ext is None:
        build_dir = os.environ.get("HOSTAR_BUILD_DIR") or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "build"
        )
        os.makedirs(build_dir, exist_ok=True)
        _ext = load_inline("hostar2_ext", CPP_SRC, cuda_sources=CUDA_SRC,
                           functions=["hostar", "hostag", "hostll", "hostar_pipe", "set_pf_delay"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_86,code=sm_86"],
                           build_directory=build_dir)
    return _ext


# [hostll] all-reduces of <= LL_MAX bytes take the LL path (0 = off). Its region: 4 slots of 2 * LL_MAX bytes.
LL_MAX = int(os.environ.get("HOSTAR_LL_MAX_BYTES", "0"))
LL_THREADS = int(os.environ.get("HOSTAR_LL_THREADS", "256"))
LL_BLOCKS = int(os.environ.get("HOSTAR_LL_BLOCKS", "0"))  # 0 = same as the raw path's blocks


# [hostar2] raw-path all-reduces of >= PIPE_MIN bytes take the pipelined kernel (HOSTAR_PIPE=1; 0 = off, the hostll
# behaviour). Region after the LL words: its own flag words, then 4 slots of cap bytes.
PIPE = int(os.environ.get("HOSTAR_PIPE", "0"))  # 0 off; 1 v1 fenced writers, 2 v2 flagger warp, 3 v3 staggered CTAs; +10 acq_rel
PIPE_MIN = int(os.environ.get("HOSTAR_PIPE_MIN_BYTES", "32768"))
PIPE_BLOCKS = int(os.environ.get("HOSTAR_PIPE_BLOCKS", "8"))
PIPE_WTHREADS = int(os.environ.get("HOSTAR_PIPE_WTHREADS", "128"))
PIPE_THREADS = int(os.environ.get("HOSTAR_PIPE_THREADS", "384"))  # writers + readers
PIPE_SUB_BYTES = int(os.environ.get("HOSTAR_PIPE_SUB_BYTES", "4096"))  # sub-chunk size per CTA
PIPE_UNROLL = int(os.environ.get("HOSTAR_PIPE_UNROLL", "2"))


def shm_size(cap: int) -> int:
    size = FLAG_BYTES + 4 * cap + 4 * 2 * LL_MAX + FLAG_BYTES + 4 * cap
    return (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE


def create_shm(name: str, cap: int) -> None:
    """Create (zeroed) the shared host buffer; call once, before either rank constructs HostAllReduce."""
    with open(f"/dev/shm/{name}", "wb") as f:
        f.truncate(shm_size(cap))


# [hostpf] L2 prefetch hint for the next all-reduce: (ptr0, bytes0, ptr1, bytes1), set by the hcfuse mix (the weights
# of the mix that runs after the next all-reduce) and consumed (cleared) by that all-reduce. 0 blocks = off.
PF_BLOCKS = int(os.environ.get("HOSTAR_PF_BLOCKS", "0"))
PF_DELAY_NS = int(os.environ.get("HOSTAR_PF_DELAY_NS", "0"))
PENDING = None


def set_prefetch(*tensors) -> None:
    global PENDING
    if PF_BLOCKS <= 0:
        return
    r = [(t.data_ptr(), t.numel() * t.element_size()) for t in tensors[:2]]
    r += [(0, 0)] * (2 - len(r))
    PENDING = (r[0][0], r[0][1], r[1][0], r[1][1])


# [hostar2] optional provider for call sites that cannot call set_prefetch themselves (e.g. a per-call-index table
# for the decode graphs, see muse_hostpf.py): fn(x) -> (ptr0, bytes0, ptr1, bytes1) or None, asked when nothing is
# pending. Inside CUDA graph capture the returned addresses are baked into the captured kernel, so they must stay valid.
PF_PROVIDER = None


def set_prefetch_provider(fn) -> None:
    global PF_PROVIDER
    PF_PROVIDER = fn


def set_prefetch_raw(p0: int, n0: int, p1: int = 0, n1: int = 0) -> None:
    """set_prefetch with raw (address, bytes) ranges."""
    global PENDING
    if PF_BLOCKS > 0:
        PENDING = (int(p0), int(n0), int(p1), int(n1))


def _take_prefetch(x=None):
    global PENDING
    p, PENDING = PENDING, None
    if p is None and PF_PROVIDER is not None and PF_BLOCKS > 0:
        p = PF_PROVIDER(x)
    return (p, PF_BLOCKS) if p is not None else ((0, 0, 0, 0), 0)


class HostAllReduce:
    """Both ranks construct this with the same shm name, after create_shm()."""

    def __init__(self, name: str, rank: int, cap: int, device: torch.device, blocks: int = 4,
                 threads: int = 256):
        self.rank, self.cap, self.blocks, self.threads = rank, cap, blocks, threads
        size = shm_size(cap)
        fd = os.open(f"/dev/shm/{name}", os.O_RDWR)
        self.mm = mmap.mmap(fd, size)
        os.close(fd)
        self.ptr = ctypes.addressof(ctypes.c_char.from_buffer(self.mm))
        rt = torch.cuda.cudart()
        err = rt.cudaHostRegister(self.ptr, size, 2 | 1)  # cudaHostRegisterMapped | Portable
        assert int(err) == 0, f"cudaHostRegister failed: {err}"
        # with UVA (64-bit Linux) a registered host address is also its device address
        self.dptr = self.ptr
        self.seq = torch.zeros(MAXB, dtype=torch.int32, device=device)
        # The LL path keeps its own per-CTA counters. Sharing `seq` with the raw path (which launches a different
        # number of CTAs) let LL CTAs drift to different double-buffer parities; two back-to-back LL calls of
        # different sizes could then reuse a word's slot while the peer was still polling it (a hang). With its
        # own counters and a fixed CTA count every LL CTA has the same parity in every call.
        self.ll_seq = torch.zeros(MAXB, dtype=torch.int32, device=device)
        self.ll_max = min(LL_MAX, cap)
        self.ll_ptr = self.dptr + FLAG_BYTES + 4 * cap
        self.ll_blocks = LL_BLOCKS or blocks
        # [hostar2] pipelined path: own flags, slots and counters
        self.pipe_min = PIPE_MIN if PIPE else (1 << 62)
        self.pipe_version = PIPE if PIPE else 2
        self.pipe_flags = self.ll_ptr + 4 * 2 * LL_MAX
        self.pipe_slots = self.pipe_flags + FLAG_BYTES
        self.pipe_seq = torch.zeros(2 * MAXB, dtype=torch.int32, device=device)  # v3 uses [MAXB, 2*MAXB) too
        self.pipe_blocks, self.pipe_wthreads, self.pipe_threads = PIPE_BLOCKS, PIPE_WTHREADS, PIPE_THREADS
        self.pipe_sub, self.pipe_unroll = PIPE_SUB_BYTES, PIPE_UNROLL
        ext().set_pf_delay(PF_DELAY_NS)  # device global of the current device (the caller set it to `device`)

    def pipe_nsub(self, nbytes: int) -> int:
        if self.pipe_version % 10 == 3 or self.pipe_sub <= 0:
            return 1
        per_cta = -(-nbytes // self.pipe_blocks)
        return max(1, min(13 if self.pipe_version % 10 == 2 else 63, -(-per_cta // self.pipe_sub)))

    def eligible(self, x: torch.Tensor) -> bool:
        nbytes = x.numel() * x.element_size()
        return (x.is_cuda and x.is_contiguous()
                and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
                and nbytes % 16 == 0 and 0 < nbytes <= self.cap)

    def all_reduce(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        if out is None:
            out = torch.empty_like(x)
        pf, pfb = _take_prefetch(x)
        nbytes = x.numel() * x.element_size()
        if nbytes <= self.ll_max:
            ext().hostll(x, out, self.ll_ptr, 2 * LL_MAX, self.rank, self.ll_seq, self.ll_blocks, LL_THREADS, *pf, pfb)
        elif nbytes >= self.pipe_min:
            ext().hostar_pipe(x, out, self.pipe_slots, self.pipe_flags, self.cap, self.rank, self.pipe_seq,
                              self.pipe_blocks, self.pipe_nsub(nbytes), self.pipe_wthreads, self.pipe_threads,
                              self.pipe_unroll, *pf, pfb, self.pipe_version)
        else:
            ext().hostar(x, out, self.dptr, self.cap, self.rank, self.seq, self.blocks, self.threads, *pf, pfb)
        return out

    def eligible_gather(self, x: torch.Tensor) -> bool:
        nbytes = x.numel() * x.element_size()
        return x.is_cuda and x.is_contiguous() and nbytes % 16 == 0 and 0 < nbytes <= self.cap

    def all_gather(self, x: torch.Tensor) -> torch.Tensor:
        """Returns [rank0 x; rank1 x] stacked along dim 0 (NCCL all_gather layout)."""
        out = torch.empty((2 * x.shape[0],) + tuple(x.shape[1:]), dtype=x.dtype, device=x.device)
        ext().hostag(x, out, self.dptr, self.cap, self.rank, self.seq, self.blocks, self.threads)
        return out
