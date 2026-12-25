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
#include <cuda_fp16.h>
#include <cstdint>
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
__device__ __forceinline__ void l2_prefetch_role(int pb, int npb, const char* p0, int64_t n0, const char* p1,
                                                 int64_t n1) {
#ifdef HOSTPF_DELAY_NS
  __nanosleep(HOSTPF_DELAY_NS);  // let the all-reduce's own stores and loads go first
#endif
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

// [hostp7] Packed, interleaved variant for fp16 messages. LL sends 50% payload, raw needs two __threadfence_system and a
// flag round trip, and both write everything before they read anything. Here a host word (one 16-byte store) carries
//   F == 1: 7 fp16 + one 16-bit flag (87.5% payload); a word is one aligned 16-byte access inside one cache line
//   F == 2: 2 x (3 fp16 + 16-bit flag) (75%); only 8-byte accesses need to stay whole, as in NCCL's LL
// and every thread issues the load of round k-W before the store of round k and waits for it afterwards, so both PCIe
// directions stay busy. Same fp32 add rounded once: bit-identical to hostar_kernel. 16 flag bits are enough because
// every element count has its own zero-initialised slot region and its own counters (HostAllReduce._p7_region): each
// word is rewritten by every call that uses the region, so the stale flag is always the one of two calls before.
// Slots are double-buffered by parity as in hostar_kernel. out may alias inp: a thread reads its elements for sending
// and for the add before it overwrites them, and no other thread touches them.
__device__ __forceinline__ void st16(void* p, uint64_t lo, uint64_t hi) {
  asm volatile("{ .reg .b128 r; mov.b128 r, {%1, %2}; st.relaxed.sys.global.b128 [%0], r; }"
               :: "l"(p), "l"(lo), "l"(hi) : "memory");
}
__device__ __forceinline__ void ld16(const void* p, uint64_t& lo, uint64_t& hi) {
  asm volatile("{ .reg .b128 r; ld.relaxed.sys.global.b128 r, [%2]; mov.b128 {%0, %1}, r; }"
               : "=l"(lo), "=l"(hi) : "l"(p) : "memory");
}
template <int F, int W>
__global__ void hostp7_kernel(const __half* d, __half* o, int64_t n, char* slots, int64_t slot_bytes, int rank,
                              unsigned* seq) {
  constexpr int E = F == 1 ? 7 : 6;
  const int b = blockIdx.x, t = threadIdx.x;
  __shared__ unsigned s;
  if (t == 0) { s = seq[b] + 1; seq[b] = s; }
  __syncthreads();
  const unsigned my = s;
  const uint64_t fl = (uint64_t)(my & 0xffffu) << 48;
  char* mine = slots + (rank * 2 + (my & 1)) * slot_bytes;
  const char* peer = slots + ((1 - rank) * 2 + (my & 1)) * slot_bytes;
  const int64_t nw = (n + E - 1) / E, stride = (int64_t)gridDim.x * blockDim.x, i0 = (int64_t)b * blockDim.x + t;
  const int64_t K = i0 < nw ? (nw - i0 + stride - 1) / stride : 0;
  if (K == 0) return;
  constexpr int LO = F == 1 ? 4 : 3;  // fp16 values in the low 8 bytes (F == 2 keeps its top 16 bits for the flag)
  for (int64_t k = 0; k < K + W; ++k) {
    const int64_t ir = i0 + (k - W) * stride;
    uint64_t lo = 0, hi = 0;
    if (k >= W) ld16(peer + ir * 16, lo, hi);
    if (k < K) {
      const int64_t e = E * (i0 + k * stride);
      uint64_t a = F == 1 ? 0 : fl, c = fl;
#pragma unroll
      for (int j = 0; j < E; ++j) {
        const uint64_t v = e + j < n ? reinterpret_cast<const unsigned short*>(d)[e + j] : 0;
        if (j < LO) a |= v << (16 * j); else c |= v << (16 * (j - LO));
      }
      st16(mine + (i0 + k * stride) * 16, a, c);
    }
    if (k >= W) {
      while ((hi ^ fl) >> 48 || (F == 2 && (lo ^ fl) >> 48)) ld16(peer + ir * 16, lo, hi);
      const int64_t e = E * ir;
#pragma unroll
      for (int j = 0; j < E; ++j)
        if (e + j < n) {
          __half p;
          reinterpret_cast<unsigned short&>(p) =
              (unsigned short)((j < LO ? lo >> (16 * j) : hi >> (16 * (j - LO))) & 0xffff);
          o[e + j] = __float2half_rn(__half2float(d[e + j]) + __half2float(p));
        }
    }
  }
}

void hostp7(torch::Tensor inp, torch::Tensor out, int64_t slots, int64_t slot_bytes, int64_t rank, torch::Tensor seq,
            int64_t blocks, int64_t threads, int64_t flags, int64_t window) {
  TORCH_CHECK(inp.is_contiguous() && out.is_contiguous() && inp.numel() == out.numel());
  TORCH_CHECK(inp.scalar_type() == at::kHalf && out.scalar_type() == at::kHalf);
  TORCH_CHECK((flags == 1 ? (inp.numel() + 6) / 7 : (inp.numel() + 5) / 6) * 16 <= slot_bytes && blocks <= MAXB && seq.numel() >= blocks);
  const c10::cuda::CUDAGuard guard(inp.device());
  auto stream = c10::cuda::getCurrentCUDAStream(inp.device().index());
  auto d = reinterpret_cast<const __half*>(inp.data_ptr());
  auto o = reinterpret_cast<__half*>(out.data_ptr());
  auto p = reinterpret_cast<char*>(slots);
  auto sq = reinterpret_cast<unsigned*>(seq.data_ptr());
  if (flags == 1 && window == 1) hostp7_kernel<1, 1><<<blocks, threads, 0, stream>>>(d, o, inp.numel(), p, slot_bytes, rank, sq);
  else if (flags == 1) hostp7_kernel<1, 2><<<blocks, threads, 0, stream>>>(d, o, inp.numel(), p, slot_bytes, rank, sq);
  else if (window == 1) hostp7_kernel<2, 1><<<blocks, threads, 0, stream>>>(d, o, inp.numel(), p, slot_bytes, rank, sq);
  else hostp7_kernel<2, 2><<<blocks, threads, 0, stream>>>(d, o, inp.numel(), p, slot_bytes, rank, sq);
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
           "void hostp7(torch::Tensor inp, torch::Tensor out, int64_t slots, int64_t slot_bytes, int64_t rank, "
           "torch::Tensor seq, int64_t blocks, int64_t threads, int64_t flags, int64_t window);\n"
           "void hostag(torch::Tensor inp, torch::Tensor out, int64_t host_ptr, int64_t cap, int64_t rank, "
           "torch::Tensor seq, int64_t blocks, int64_t threads);")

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
        delay = int(os.environ.get("HOSTAR_PF_DELAY_NS", "0"))
        _ext = load_inline("hostar_p7_ext" + (f"_d{delay}" if delay else ""), CPP_SRC, cuda_sources=CUDA_SRC,
                           functions=["hostar", "hostag", "hostll", "hostp7"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_86,code=sm_86"]
                           + ([f"-DHOSTPF_DELAY_NS={delay}"] if delay else []),
                           build_directory=build_dir)
    return _ext


# [hostll] all-reduces of <= LL_MAX bytes take the LL path (0 = off). Its region: 4 slots of 2 * LL_MAX bytes.
LL_MAX = int(os.environ.get("HOSTAR_LL_MAX_BYTES", "0"))
LL_THREADS = int(os.environ.get("HOSTAR_LL_THREADS", "256"))
LL_BLOCKS = int(os.environ.get("HOSTAR_LL_BLOCKS", "0"))  # 0 = same as the raw path's blocks


# [hostp7] fp16 all-reduces of LL_MAX < bytes <= P7_MAX take the packed path (0 = off). P7_ARENA: host RAM for the
# per-size slot regions (4 slots each, handed out in call order, which is the same on both ranks); a size that no
# longer fits stays on the raw path. P7_FLAGS=2 = 8-byte words. P7_GRID: "bytes:blocks:threads:window/..." ascending.
P7_MAX = int(os.environ.get("HOSTAR_P7_MAX_BYTES", "0"))
P7_ARENA = int(os.environ.get("HOSTAR_P7_ARENA_BYTES", str(80 << 20))) if P7_MAX else 0
P7_FLAGS = int(os.environ.get("HOSTAR_P7_FLAGS", "1"))
P7_GRID = [tuple(int(v) for v in g.split(":")) for g in
           os.environ.get("HOSTAR_P7_GRID", "1073741824:8:256:2").split("/")]
P7_SIZES = 128
# Largest eager all-reduce that stays on this path (0 = the buffer's cap). Inside a CUDA graph the only alternative above
# the cap is NCCL, outside it the copy engines, which win earlier: so graphs may use a larger cap than eager steps.
EAGER_MAX = int(os.environ.get("HOSTAR_EAGER_MAX_BYTES", "0"))


def p7_arena(cap: int) -> int:
    return P7_ARENA if cap >= P7_MAX else 0  # none for the smaller all-gather buffer


def shm_size(cap: int) -> int:
    size = FLAG_BYTES + 4 * cap + 4 * 2 * LL_MAX + p7_arena(cap)
    return (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE


def create_shm(name: str, cap: int) -> None:
    """Create (zeroed) the shared host buffer; call once, before either rank constructs HostAllReduce."""
    with open(f"/dev/shm/{name}", "wb") as f:
        f.truncate(shm_size(cap))


# [hostpf] L2 prefetch hint for the next all-reduce: (ptr0, bytes0, ptr1, bytes1), set by the hcfuse mix (the weights
# of the mix that runs after the next all-reduce) and consumed (cleared) by that all-reduce. 0 blocks = off.
PF_BLOCKS = int(os.environ.get("HOSTAR_PF_BLOCKS", "0"))
PENDING = None


def set_prefetch(*tensors) -> None:
    global PENDING
    if PF_BLOCKS <= 0:
        return
    r = [(t.data_ptr(), t.numel() * t.element_size()) for t in tensors[:2]]
    r += [(0, 0)] * (2 - len(r))
    PENDING = (r[0][0], r[0][1], r[1][0], r[1][1])


def _take_prefetch():
    global PENDING
    p, PENDING = PENDING, None
    return (p, PF_BLOCKS) if p is not None else ((0, 0, 0, 0), 0)


class HostAllReduce:
    """Both ranks construct this with the same shm name, after create_shm()."""

    def __init__(self, name: str, rank: int, cap: int, device: torch.device, blocks: int = 4,
                 threads: int = 256):
        self.rank, self.cap, self.blocks, self.threads = rank, cap, blocks, threads
        self.eager_cap = min(cap, EAGER_MAX) if EAGER_MAX else cap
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
        self.p7_max = P7_MAX if p7_arena(cap) else 0
        self.p7_next = (self.ll_ptr + 4 * 2 * LL_MAX + 4095) // 4096 * 4096
        self.p7_end = self.dptr + size
        self.p7_seq = torch.zeros((P7_SIZES, MAXB), dtype=torch.int32, device=device) if self.p7_max else None
        self.p7: dict = {}  # element count -> (slots, slot bytes, counters, blocks, threads, window) or None (raw path)
        ext()

    def eligible(self, x: torch.Tensor) -> bool:
        nbytes = x.numel() * x.element_size()
        return (x.is_cuda and x.is_contiguous()
                and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
                and nbytes % 16 == 0 and 0 < nbytes <= self.cap
                and (nbytes <= self.eager_cap or torch.cuda.is_current_stream_capturing()))

    def _p7_region(self, n: int):
        r = self.p7.get(n, 0)
        if r == 0:
            e = 7 if P7_FLAGS == 1 else 6
            slot = ((n + e - 1) // e * 16 + 255) // 256 * 256
            if len(self.p7) < P7_SIZES and self.p7_next + 4 * slot <= self.p7_end:
                grid = next((g for g in P7_GRID if 2 * n <= g[0]), P7_GRID[-1])
                r = (self.p7_next, slot, self.p7_seq[len(self.p7)], *grid[1:])
                self.p7_next += 4 * slot
            else:
                r = None
            self.p7[n] = r
        return r

    def all_reduce(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        if out is None:
            out = torch.empty_like(x)
        pf, pfb = _take_prefetch()
        if x.numel() * x.element_size() <= self.ll_max:
            ext().hostll(x, out, self.ll_ptr, 2 * LL_MAX, self.rank, self.ll_seq, self.ll_blocks, LL_THREADS, *pf, pfb)
        elif (x.dtype == torch.float16 and x.numel() * 2 <= self.p7_max
              and (r := self._p7_region(x.numel())) is not None):
            ext().hostp7(x, out, r[0], r[1], self.rank, r[2], r[3], r[4], P7_FLAGS, r[5])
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
