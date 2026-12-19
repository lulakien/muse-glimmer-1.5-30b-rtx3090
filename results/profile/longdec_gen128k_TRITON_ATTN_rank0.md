GPU events 23688  streams 4  span 702.02 ms  busy(union) 695.25 ms (99.0%)  sum(kernel) 698.34 ms

| category | ms | % of kernel sum | launches |
|---|---|---|---|
| other | 333.01 | 47.7 | 4729 |
| humming | 234.55 | 33.6 | 6342 |
| hostar | 75.41 | 10.8 | 2597 |
| norm/act | 29.35 | 4.2 | 8076 |
| gemm | 7.49 | 1.1 | 484 |
| gpu_memcpy | 7.28 | 1.0 | 383 |
| qsa_attn | 7.20 | 1.0 | 110 |
| copy/elementwise | 2.17 | 0.3 | 729 |
| indexer_topk | 0.91 | 0.1 | 88 |
| ple_ngram | 0.55 | 0.1 | 108 |
| sampling | 0.42 | 0.1 | 42 |

| top kernels | ms | % | n | avg us |
|---|---|---|---|---|
| `kernel_unified_attention` | 325.59 | 46.6 | 1144 | 284.6 |
| `void humming<>::Type, unsigned int const*, unsigned int const*, unsigned int const*, unsigned int const*, C...` | 234.55 | 33.6 | 6342 | 37.0 |
| `void hostar_kernel<>(__half const*, __half*, long, char*, long, int, unsigned int*, int, char const*, long,...` | 74.96 | 10.7 | 2552 | 29.4 |
| `triton_red_fused__to_copy_add_rms_norm_1` | 8.69 | 1.2 | 1144 | 7.6 |
| `triton_red_fused__to_copy_add_rms_norm_3` | 8.28 | 1.2 | 1034 | 8.0 |
| `void flash::flash_fwd_splitkv_kernel<>(flash::Flash_fwd_params)` | 7.20 | 1.0 | 110 | 65.5 |
| `ampere_s16816gemm_fp16_128x64_ldg8_stages_64x3_tn` | 6.91 | 1.0 | 220 | 31.4 |
| `Memcpy HtoD (Pinned -> Device)` | 3.73 | 0.5 | 170 | 21.9 |
| `Memcpy DtoH (Device -> Pinned)` | 3.41 | 0.5 | 191 | 17.9 |
| `reduce_segments` | 3.06 | 0.4 | 1092 | 2.8 |
| `triton_poi_fused__unsafe_view_clone_mul_rms_norm_rotary_embedding_split_with_sizes_view_6` | 2.56 | 0.4 | 836 | 3.1 |
| `triton_poi_fused_mul_silu_slice_2` | 1.88 | 0.3 | 1144 | 1.6 |
| `triton_poi_fused_mul_sigmoid_view_0` | 1.73 | 0.2 | 1144 | 1.5 |
| `reshape_and_cache_kernel_flash` | 1.71 | 0.2 | 1144 | 1.5 |
| `triton_per_fused_rms_norm_rotary_embedding_split_with_sizes_5` | 1.64 | 0.2 | 836 | 2.0 |
| `triton_red_fused__unsafe_view_clone_rms_norm_split_with_sizes_4` | 1.22 | 0.2 | 836 | 1.5 |
| `triton_red_fused__to_copy_add_clone_rms_norm_3` | 0.90 | 0.1 | 110 | 8.1 |
| `void flashinfer::sampling::RadixTopKKernel_Unified<>(__half*, int*, __half*, int const*, int*, int const*, ...` | 0.77 | 0.1 | 44 | 17.6 |
| `triton_poi_fused__unsafe_view_clone_mul_rms_norm_split_with_sizes_view_5` | 0.77 | 0.1 | 286 | 2.7 |
| `_dflash2_grouped_conv_kernel` | 0.67 | 0.1 | 440 | 1.5 |
| `void at::native::vectorized_elementwise_kernel<>)` | 0.64 | 0.1 | 242 | 2.6 |
| `void vllm::reshape_and_cache_flash_kernel<>(unsigned short const*, unsigned short const*, unsigned short*, ...` | 0.47 | 0.1 | 225 | 2.1 |
| `void at::native::unrolled_elementwise_kernel<>)` | 0.46 | 0.1 | 130 | 3.5 |
| `hostag_kernel(uint4 const*, uint4*, long, char*, long, int, unsigned int*)` | 0.45 | 0.1 | 45 | 10.0 |
| `triton_red_fused_4` | 0.42 | 0.1 | 286 | 1.5 |
| `void cublasLt::splitKreduce_kernel<>, float const*, __half const*, __half*, __half*, float const*, float co...` | 0.38 | 0.1 | 220 | 1.7 |
| `void at::native::elementwise_kernel<>(at::TensorIteratorBase&, at::native::direct_copy_kernel_cuda(at::Tens...` | 0.36 | 0.1 | 111 | 3.2 |
| `triton_red_fused_fused_add_rms_norm_2` | 0.33 | 0.0 | 110 | 3.0 |
| `triton_red_fused_fused_add_rms_norm_0` | 0.28 | 0.0 | 110 | 2.5 |
| `_compute_local_logits_stats_kernel` | 0.27 | 0.0 | 21 | 13.1 |
| `_resample_kernel` | 0.25 | 0.0 | 21 | 11.8 |
| `void at::native::index_elementwise_kernel<>)::{lambda(char*, char const*, long)#1} const&, bool)::{lambda(i...` | 0.23 | 0.0 | 68 | 3.4 |
| `triton_per_fused_rms_norm_rotary_embedding_split_with_sizes_view_4` | 0.21 | 0.0 | 88 | 2.4 |
| `triton_per_fused_rms_norm_rotary_embedding_split_with_sizes_view_3` | 0.20 | 0.0 | 88 | 2.3 |
| `memcpy32_post` | 0.20 | 0.0 | 148 | 1.3 |
| `triton_poi_fused_mul_silu_slice_1` | 0.18 | 0.0 | 110 | 1.6 |
| `ampere_fp16_s16816gemm_fp16_64x64_ldg8_f2f_stages_64x5_tn` | 0.16 | 0.0 | 22 | 7.3 |
| `_rejection_kernel` | 0.14 | 0.0 | 21 | 6.9 |
| `_bias_kernel` | 0.14 | 0.0 | 22 | 6.5 |
| `Memcpy DtoD (Device -> Device)` | 0.14 | 0.0 | 22 | 6.1 |
