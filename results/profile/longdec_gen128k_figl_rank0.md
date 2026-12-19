GPU events 23038  streams 4  span 497.19 ms  busy(union) 454.07 ms (91.3%)  sum(kernel) 456.84 ms

| category | ms | % of kernel sum | launches |
|---|---|---|---|
| humming | 234.89 | 51.4 | 6342 |
| hostar | 74.91 | 16.4 | 2597 |
| qsa_attn | 64.46 | 14.1 | 968 |
| norm/act | 30.51 | 6.7 | 8076 |
| copy/elementwise | 28.36 | 6.2 | 1059 |
| other | 7.59 | 1.7 | 2779 |
| gemm | 7.50 | 1.6 | 484 |
| gpu_memcpy | 6.74 | 1.5 | 495 |
| indexer_topk | 0.93 | 0.2 | 88 |
| ple_ngram | 0.53 | 0.1 | 108 |
| sampling | 0.41 | 0.1 | 42 |

| top kernels | ms | % | n | avg us |
|---|---|---|---|---|
| `void humming<>::Type, unsigned int const*, unsigned int const*, unsigned int const*, unsigned int const*, C...` | 234.89 | 51.4 | 6342 | 37.0 |
| `void hostar_kernel<>(__half const*, __half*, long, char*, long, int, unsigned int*, int, char const*, long,...` | 74.41 | 16.3 | 2552 | 29.2 |
| `void flash::flash_fwd_splitkv_kernel<>(flash::Flash_fwd_params)` | 64.46 | 14.1 | 968 | 66.6 |
| `void flashinfer::BatchPrefillWithPagedKVCacheKernel<>(PagedParams)` | 26.05 | 5.7 | 286 | 91.1 |
| `triton_red_fused__to_copy_add_rms_norm_1` | 8.88 | 1.9 | 1144 | 7.8 |
| `triton_red_fused__to_copy_add_rms_norm_3` | 8.47 | 1.9 | 1034 | 8.2 |
| `ampere_s16816gemm_fp16_128x64_ldg8_stages_64x3_tn` | 6.91 | 1.5 | 220 | 31.4 |
| `Memcpy HtoD (Pinned -> Device)` | 3.40 | 0.7 | 239 | 14.2 |
| `Memcpy DtoH (Device -> Pinned)` | 3.17 | 0.7 | 191 | 16.6 |
| `void vllm::reshape_and_cache_flash_kernel<>(unsigned short const*, unsigned short const*, unsigned short*, ...` | 2.95 | 0.6 | 1369 | 2.2 |
| `triton_poi_fused__unsafe_view_clone_mul_rms_norm_rotary_embedding_split_with_sizes_view_6` | 2.65 | 0.6 | 836 | 3.2 |
| `void flashinfer::PersistentVariableLengthMergeStatesKernel<>(__half*, float*, int*, __half*, float*, unsign...` | 2.44 | 0.5 | 286 | 8.5 |
| `triton_per_fused_rms_norm_rotary_embedding_split_with_sizes_5` | 2.24 | 0.5 | 836 | 2.7 |
| `triton_poi_fused_mul_silu_slice_2` | 1.91 | 0.4 | 1144 | 1.7 |
| `triton_poi_fused_mul_sigmoid_view_0` | 1.74 | 0.4 | 1144 | 1.5 |
| `triton_red_fused__unsafe_view_clone_rms_norm_split_with_sizes_4` | 1.26 | 0.3 | 836 | 1.5 |
| `triton_red_fused__to_copy_add_clone_rms_norm_3` | 0.91 | 0.2 | 110 | 8.3 |
| `triton_poi_fused__unsafe_view_clone_mul_rms_norm_split_with_sizes_view_5` | 0.80 | 0.2 | 286 | 2.8 |
| `void flashinfer::sampling::RadixTopKKernel_Unified<>(__half*, int*, __half*, int const*, int*, int const*, ...` | 0.79 | 0.2 | 44 | 18.0 |
| `_dflash2_grouped_conv_kernel` | 0.68 | 0.1 | 440 | 1.6 |
| `void at::native::vectorized_elementwise_kernel<>)` | 0.64 | 0.1 | 241 | 2.7 |
| `hostag_kernel(uint4 const*, uint4*, long, char*, long, int, unsigned int*)` | 0.50 | 0.1 | 45 | 11.2 |
| `void at::native::unrolled_elementwise_kernel<>)` | 0.47 | 0.1 | 130 | 3.6 |
| `triton_red_fused_4` | 0.43 | 0.1 | 286 | 1.5 |
| `void cublasLt::splitKreduce_kernel<>, float const*, __half const*, __half*, __half*, float const*, float co...` | 0.39 | 0.1 | 220 | 1.8 |
| `void at::native::elementwise_kernel<>(at::TensorIteratorBase&, at::native::direct_copy_kernel_cuda(at::Tens...` | 0.36 | 0.1 | 111 | 3.2 |
| `triton_red_fused_fused_add_rms_norm_2` | 0.34 | 0.1 | 110 | 3.1 |
| `triton_red_fused_fused_add_rms_norm_0` | 0.28 | 0.1 | 110 | 2.6 |
| `_compute_local_logits_stats_kernel` | 0.26 | 0.1 | 21 | 12.5 |
| `void at::native::index_elementwise_kernel<>)::{lambda(char*, char const*, long)#1} const&, bool)::{lambda(i...` | 0.24 | 0.1 | 68 | 3.5 |
| `_resample_kernel` | 0.23 | 0.1 | 21 | 11.0 |
| `triton_per_fused_rms_norm_rotary_embedding_split_with_sizes_view_3` | 0.20 | 0.0 | 88 | 2.3 |
| `memcpy32_post` | 0.20 | 0.0 | 148 | 1.3 |
| `triton_poi_fused_mul_silu_slice_1` | 0.18 | 0.0 | 110 | 1.7 |
| `triton_per_fused_rms_norm_rotary_embedding_split_with_sizes_view_4` | 0.16 | 0.0 | 88 | 1.9 |
| `ampere_fp16_s16816gemm_fp16_64x64_ldg8_f2f_stages_64x5_tn` | 0.16 | 0.0 | 22 | 7.3 |
| `_rejection_kernel` | 0.15 | 0.0 | 21 | 7.0 |
| `void flashinfer::sampling::StableSortTopKByValueKernel<>(int*, __half*, unsigned int, unsigned int)` | 0.14 | 0.0 | 44 | 3.1 |
| `_bias_kernel` | 0.13 | 0.0 | 22 | 6.1 |
| `Memcpy DtoD (Device -> Device)` | 0.13 | 0.0 | 22 | 5.9 |
