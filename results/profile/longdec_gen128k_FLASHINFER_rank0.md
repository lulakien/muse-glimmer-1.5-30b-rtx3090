GPU events 24364  streams 4  span 479.94 ms  busy(union) 410.55 ms (85.5%)  sum(kernel) 413.41 ms

| category | ms | % of kernel sum | launches |
|---|---|---|---|
| humming | 235.26 | 56.9 | 6342 |
| hostar | 74.29 | 18.0 | 2597 |
| copy/elementwise | 39.38 | 9.5 | 2049 |
| norm/act | 30.41 | 7.4 | 8076 |
| other | 10.45 | 2.5 | 3637 |
| gemm | 7.49 | 1.8 | 484 |
| qsa_attn | 7.32 | 1.8 | 110 |
| gpu_memcpy | 6.94 | 1.7 | 831 |
| indexer_topk | 0.92 | 0.2 | 88 |
| ple_ngram | 0.54 | 0.1 | 108 |
| sampling | 0.40 | 0.1 | 42 |

| top kernels | ms | % | n | avg us |
|---|---|---|---|---|
| `void humming<>::Type, unsigned int const*, unsigned int const*, unsigned int const*, unsigned int const*, C...` | 235.26 | 56.9 | 6342 | 37.1 |
| `void hostar_kernel<>(__half const*, __half*, long, char*, long, int, unsigned int*, int, char const*, long,...` | 73.79 | 17.8 | 2552 | 28.9 |
| `void flashinfer::BatchPrefillWithPagedKVCacheKernel<>(PagedParams)` | 36.83 | 8.9 | 1144 | 32.2 |
| `triton_red_fused__to_copy_add_rms_norm_1` | 8.81 | 2.1 | 1144 | 7.7 |
| `triton_red_fused__to_copy_add_rms_norm_3` | 8.41 | 2.0 | 1034 | 8.1 |
| `void flash::flash_fwd_splitkv_kernel<>(flash::Flash_fwd_params)` | 7.32 | 1.8 | 110 | 66.5 |
| `ampere_s16816gemm_fp16_128x64_ldg8_stages_64x3_tn` | 6.90 | 1.7 | 220 | 31.3 |
| `void flashinfer::PersistentVariableLengthMergeStatesKernel<>(__half*, float*, int*, __half*, float*, unsign...` | 5.34 | 1.3 | 1144 | 4.7 |
| `Memcpy HtoD (Pinned -> Device)` | 3.48 | 0.8 | 446 | 7.8 |
| `Memcpy DtoH (Device -> Pinned)` | 3.18 | 0.8 | 191 | 16.6 |
| `void vllm::reshape_and_cache_flash_kernel<>(unsigned short const*, unsigned short const*, unsigned short*, ...` | 2.91 | 0.7 | 1369 | 2.1 |
| `triton_poi_fused__unsafe_view_clone_mul_rms_norm_rotary_embedding_split_with_sizes_view_6` | 2.63 | 0.6 | 836 | 3.2 |
| `triton_per_fused_rms_norm_rotary_embedding_split_with_sizes_5` | 2.23 | 0.5 | 836 | 2.7 |
| `triton_poi_fused_mul_silu_slice_2` | 1.92 | 0.5 | 1144 | 1.7 |
| `triton_poi_fused_mul_sigmoid_view_0` | 1.77 | 0.4 | 1144 | 1.6 |
| `triton_red_fused__unsafe_view_clone_rms_norm_split_with_sizes_4` | 1.24 | 0.3 | 836 | 1.5 |
| `triton_red_fused__to_copy_add_clone_rms_norm_3` | 0.91 | 0.2 | 110 | 8.3 |
| `void flashinfer::sampling::RadixTopKKernel_Unified<>(__half*, int*, __half*, int const*, int*, int const*, ...` | 0.79 | 0.2 | 44 | 17.9 |
| `triton_poi_fused__unsafe_view_clone_mul_rms_norm_split_with_sizes_view_5` | 0.79 | 0.2 | 286 | 2.7 |
| `_dflash2_grouped_conv_kernel` | 0.68 | 0.2 | 440 | 1.6 |
| `void at::native::vectorized_elementwise_kernel<>)` | 0.63 | 0.2 | 241 | 2.6 |
| `hostag_kernel(uint4 const*, uint4*, long, char*, long, int, unsigned int*)` | 0.50 | 0.1 | 45 | 11.0 |
| `void at::native::unrolled_elementwise_kernel<>)` | 0.46 | 0.1 | 130 | 3.6 |
| `triton_red_fused_4` | 0.43 | 0.1 | 286 | 1.5 |
| `void cublasLt::splitKreduce_kernel<>, float const*, __half const*, __half*, __half*, float const*, float co...` | 0.39 | 0.1 | 220 | 1.8 |
| `void at::native::elementwise_kernel<>(at::TensorIteratorBase&, at::native::direct_copy_kernel_cuda(at::Tens...` | 0.36 | 0.1 | 111 | 3.2 |
| `triton_red_fused_fused_add_rms_norm_2` | 0.34 | 0.1 | 110 | 3.0 |
| `triton_red_fused_fused_add_rms_norm_0` | 0.28 | 0.1 | 110 | 2.6 |
| `_compute_local_logits_stats_kernel` | 0.26 | 0.1 | 21 | 12.2 |
| `_resample_kernel` | 0.24 | 0.1 | 21 | 11.4 |
| `void at::native::index_elementwise_kernel<>)::{lambda(char*, char const*, long)#1} const&, bool)::{lambda(i...` | 0.23 | 0.1 | 68 | 3.4 |
| `triton_per_fused_rms_norm_rotary_embedding_split_with_sizes_view_4` | 0.22 | 0.1 | 88 | 2.4 |
| `triton_per_fused_rms_norm_rotary_embedding_split_with_sizes_view_3` | 0.20 | 0.0 | 88 | 2.3 |
| `memcpy32_post` | 0.20 | 0.0 | 148 | 1.3 |
| `void at::native::elementwise_kernel<> const&)::{lambda(int)#1})` | 0.19 | 0.0 | 88 | 2.1 |
| `_copy_page_indices_kernel` | 0.18 | 0.0 | 88 | 2.1 |
| `triton_poi_fused_mul_silu_slice_1` | 0.18 | 0.0 | 110 | 1.7 |
| `ampere_fp16_s16816gemm_fp16_64x64_ldg8_f2f_stages_64x5_tn` | 0.16 | 0.0 | 22 | 7.3 |
| `Memcpy DtoD (Device -> Device)` | 0.15 | 0.0 | 22 | 6.8 |
| `_rejection_kernel` | 0.14 | 0.0 | 21 | 6.9 |
