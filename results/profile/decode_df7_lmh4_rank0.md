GPU events 46659  streams 4  span 822.70 ms  busy(union) 808.82 ms (98.3%)  sum(kernel) 826.38 ms

| category | ms | % of kernel sum | launches |
|---|---|---|---|
| humming | 506.28 | 61.3 | 12678 |
| hostar | 130.99 | 15.9 | 5088 |
| norm/act | 61.62 | 7.5 | 16150 |
| gpu_memcpy | 56.45 | 6.8 | 2249 |
| qsa_attn | 37.19 | 4.5 | 2508 |
| gemm | 15.08 | 1.8 | 968 |
| other | 10.07 | 1.2 | 4979 |
| copy/elementwise | 5.19 | 0.6 | 1559 |
| indexer_topk | 1.88 | 0.2 | 176 |
| ple_ngram | 0.90 | 0.1 | 218 |
| sampling | 0.73 | 0.1 | 86 |

| top kernels | ms | % | n | avg us |
|---|---|---|---|---|
| `void humming<>::Type, unsigned int const*, unsigned int const*, unsigned int const*, unsigned int const*, C...` | 506.28 | 61.3 | 12678 | 39.9 |
| `void hostar_kernel<>(__half const*, __half*, long, char*, long, int, unsigned int*, int, char const*, long,...` | 130.07 | 15.7 | 4999 | 26.0 |
| `void flash::flash_fwd_splitkv_kernel<>(flash::Flash_fwd_params)` | 37.19 | 4.5 | 2508 | 14.8 |
| `Memcpy DtoH (Device -> Pinned)` | 28.71 | 3.5 | 1124 | 25.5 |
| `Memcpy HtoD (Pinned -> Device)` | 27.44 | 3.3 | 1081 | 25.4 |
| `triton_red_fused__to_copy_add_rms_norm_1` | 18.06 | 2.2 | 2288 | 7.9 |
| `triton_red_fused__to_copy_add_rms_norm_3` | 17.34 | 2.1 | 2068 | 8.4 |
| `ampere_s16816gemm_fp16_128x64_ldg8_stages_64x3_tn` | 13.88 | 1.7 | 440 | 31.6 |
| `void vllm::reshape_and_cache_flash_kernel<>(unsigned short const*, unsigned short const*, unsigned short*, ...` | 5.86 | 0.7 | 2733 | 2.1 |
| `triton_poi_fused__unsafe_view_clone_mul_rms_norm_rotary_embedding_split_with_sizes_view_6` | 5.31 | 0.6 | 1672 | 3.2 |
| `triton_poi_fused_mul_silu_slice_2` | 4.40 | 0.5 | 2288 | 1.9 |
| `triton_poi_fused_mul_sigmoid_view_0` | 3.57 | 0.4 | 2288 | 1.6 |
| `triton_per_fused_rms_norm_rotary_embedding_split_with_sizes_5` | 3.42 | 0.4 | 1672 | 2.0 |
| `triton_red_fused__unsafe_view_clone_rms_norm_split_with_sizes_4` | 2.58 | 0.3 | 1672 | 1.5 |
| `void at::native::vectorized_elementwise_kernel<>)` | 1.97 | 0.2 | 589 | 3.3 |
| `triton_red_fused__to_copy_add_clone_rms_norm_3` | 1.89 | 0.2 | 220 | 8.6 |
| `void flashinfer::sampling::RadixTopKKernel_Unified<>(__half*, int*, __half*, int const*, int*, int const*, ...` | 1.60 | 0.2 | 88 | 18.2 |
| `triton_poi_fused__unsafe_view_clone_mul_rms_norm_split_with_sizes_view_5` | 1.59 | 0.2 | 572 | 2.8 |
| `_dflash2_grouped_conv_kernel` | 1.37 | 0.2 | 880 | 1.6 |
| `void at::native::unrolled_elementwise_kernel<>)` | 0.95 | 0.1 | 262 | 3.6 |
| `hostag_kernel(uint4 const*, uint4*, long, char*, long, int, unsigned int*)` | 0.92 | 0.1 | 89 | 10.4 |
| `triton_red_fused_4` | 0.89 | 0.1 | 572 | 1.6 |
| `void cublasLt::splitKreduce_kernel<>, float const*, __half const*, __half*, __half*, float const*, float co...` | 0.79 | 0.1 | 440 | 1.8 |
| `void at::native::elementwise_kernel<>(at::TensorIteratorBase&, at::native::direct_copy_kernel_cuda(at::Tens...` | 0.74 | 0.1 | 221 | 3.4 |
| `triton_red_fused_fused_add_rms_norm_2` | 0.68 | 0.1 | 220 | 3.1 |
| `triton_red_fused_fused_add_rms_norm_0` | 0.57 | 0.1 | 220 | 2.6 |
| `_compute_local_logits_stats_kernel` | 0.49 | 0.1 | 43 | 11.3 |
| `void at::native::index_elementwise_kernel<>)::{lambda(char*, char const*, long)#1} const&, bool)::{lambda(i...` | 0.46 | 0.1 | 134 | 3.5 |
| `triton_per_fused_rms_norm_rotary_embedding_split_with_sizes_view_4` | 0.44 | 0.1 | 176 | 2.5 |
| `triton_per_fused_rms_norm_rotary_embedding_split_with_sizes_view_3` | 0.42 | 0.1 | 176 | 2.4 |
| `memcpy32_post` | 0.41 | 0.0 | 302 | 1.4 |
| `triton_poi_fused_mul_silu_slice_1` | 0.37 | 0.0 | 220 | 1.7 |
| `_resample_kernel` | 0.33 | 0.0 | 43 | 7.6 |
| `ampere_fp16_s16816gemm_fp16_64x64_ldg8_f2f_stages_64x5_tn` | 0.32 | 0.0 | 44 | 7.4 |
| `Memcpy DtoD (Device -> Device)` | 0.30 | 0.0 | 44 | 6.8 |
| `void flashinfer::sampling::StableSortTopKByValueKernel<>(int*, __half*, unsigned int, unsigned int)` | 0.28 | 0.0 | 88 | 3.1 |
| `_bias_kernel` | 0.26 | 0.0 | 44 | 5.8 |
| `void at::native::vectorized_gather_kernel<>(char*, char*, long*, int, long, long, long, long, bool)` | 0.25 | 0.0 | 87 | 2.8 |
| `_rejection_kernel` | 0.24 | 0.0 | 43 | 5.6 |
| `void vllm::rms_norm_kernel<>(c10::Half*, c10::Half const*, long, long, long, long, long, c10::Half const*, ...` | 0.24 | 0.0 | 90 | 2.6 |
