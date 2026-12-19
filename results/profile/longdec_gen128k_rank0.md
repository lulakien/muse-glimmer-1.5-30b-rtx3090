GPU events 22596  streams 4  span 1311.11 ms  busy(union) 1305.05 ms (99.5%)  sum(kernel) 1307.75 ms

| category | ms | % of kernel sum | launches |
|---|---|---|---|
| qsa_attn | 951.39 | 72.7 | 1254 |
| humming | 231.97 | 17.7 | 6342 |
| hostar | 73.10 | 5.6 | 2597 |
| norm/act | 29.00 | 2.2 | 8076 |
| gemm | 7.44 | 0.6 | 484 |
| gpu_memcpy | 6.17 | 0.5 | 383 |
| other | 4.85 | 0.4 | 2493 |
| copy/elementwise | 2.09 | 0.2 | 729 |
| indexer_topk | 0.88 | 0.1 | 88 |
| ple_ngram | 0.49 | 0.0 | 108 |
| sampling | 0.39 | 0.0 | 42 |

| top kernels | ms | % | n | avg us |
|---|---|---|---|---|
| `void flash::flash_fwd_splitkv_kernel<>(flash::Flash_fwd_params)` | 951.39 | 72.7 | 1254 | 758.7 |
| `void humming<>::Type, unsigned int const*, unsigned int const*, unsigned int const*, unsigned int const*, C...` | 231.97 | 17.7 | 6342 | 36.6 |
| `void hostar_kernel<>(__half const*, __half*, long, char*, long, int, unsigned int*, int, char const*, long,...` | 72.72 | 5.6 | 2552 | 28.5 |
| `triton_red_fused__to_copy_add_rms_norm_1` | 8.47 | 0.6 | 1144 | 7.4 |
| `triton_red_fused__to_copy_add_rms_norm_3` | 8.08 | 0.6 | 1034 | 7.8 |
| `ampere_s16816gemm_fp16_128x64_ldg8_stages_64x3_tn` | 6.87 | 0.5 | 220 | 31.2 |
| `Memcpy DtoH (Device -> Pinned)` | 3.04 | 0.2 | 191 | 15.9 |
| `Memcpy HtoD (Pinned -> Device)` | 3.00 | 0.2 | 170 | 17.6 |
| `void vllm::reshape_and_cache_flash_kernel<>(unsigned short const*, unsigned short const*, unsigned short*, ...` | 2.77 | 0.2 | 1369 | 2.0 |
| `triton_poi_fused__unsafe_view_clone_mul_rms_norm_rotary_embedding_split_with_sizes_view_6` | 2.47 | 0.2 | 836 | 3.0 |
| `triton_per_fused_rms_norm_rotary_embedding_split_with_sizes_5` | 2.12 | 0.2 | 836 | 2.5 |
| `triton_poi_fused_mul_silu_slice_2` | 1.79 | 0.1 | 1144 | 1.6 |
| `triton_poi_fused_mul_sigmoid_view_0` | 1.64 | 0.1 | 1144 | 1.4 |
| `triton_red_fused__unsafe_view_clone_rms_norm_split_with_sizes_4` | 1.19 | 0.1 | 836 | 1.4 |
| `triton_red_fused__to_copy_add_clone_rms_norm_3` | 0.87 | 0.1 | 110 | 7.9 |
| `void flashinfer::sampling::RadixTopKKernel_Unified<>(__half*, int*, __half*, int const*, int*, int const*, ...` | 0.75 | 0.1 | 44 | 17.0 |
| `triton_poi_fused__unsafe_view_clone_mul_rms_norm_split_with_sizes_view_5` | 0.74 | 0.1 | 286 | 2.6 |
| `_dflash2_grouped_conv_kernel` | 0.65 | 0.0 | 440 | 1.5 |
| `void at::native::vectorized_elementwise_kernel<>)` | 0.60 | 0.0 | 242 | 2.5 |
| `void at::native::unrolled_elementwise_kernel<>)` | 0.45 | 0.0 | 130 | 3.4 |
| `triton_red_fused_4` | 0.41 | 0.0 | 286 | 1.4 |
| `hostag_kernel(uint4 const*, uint4*, long, char*, long, int, unsigned int*)` | 0.37 | 0.0 | 45 | 8.3 |
| `void cublasLt::splitKreduce_kernel<>, float const*, __half const*, __half*, __half*, float const*, float co...` | 0.36 | 0.0 | 220 | 1.7 |
| `void at::native::elementwise_kernel<>(at::TensorIteratorBase&, at::native::direct_copy_kernel_cuda(at::Tens...` | 0.34 | 0.0 | 111 | 3.1 |
| `triton_red_fused_fused_add_rms_norm_2` | 0.32 | 0.0 | 110 | 2.9 |
| `triton_red_fused_fused_add_rms_norm_0` | 0.27 | 0.0 | 110 | 2.4 |
| `_compute_local_logits_stats_kernel` | 0.25 | 0.0 | 21 | 11.7 |
| `void at::native::index_elementwise_kernel<>)::{lambda(char*, char const*, long)#1} const&, bool)::{lambda(i...` | 0.22 | 0.0 | 68 | 3.3 |
| `_resample_kernel` | 0.21 | 0.0 | 21 | 9.9 |
| `triton_per_fused_rms_norm_rotary_embedding_split_with_sizes_view_4` | 0.20 | 0.0 | 88 | 2.3 |
| `triton_per_fused_rms_norm_rotary_embedding_split_with_sizes_view_3` | 0.19 | 0.0 | 88 | 2.2 |
| `memcpy32_post` | 0.19 | 0.0 | 148 | 1.3 |
| `triton_poi_fused_mul_silu_slice_1` | 0.17 | 0.0 | 110 | 1.6 |
| `ampere_fp16_s16816gemm_fp16_64x64_ldg8_f2f_stages_64x5_tn` | 0.16 | 0.0 | 22 | 7.1 |
| `_rejection_kernel` | 0.14 | 0.0 | 21 | 6.6 |
| `Memcpy DtoD (Device -> Device)` | 0.13 | 0.0 | 22 | 5.9 |
| `void flashinfer::sampling::StableSortTopKByValueKernel<>(int*, __half*, unsigned int, unsigned int)` | 0.13 | 0.0 | 44 | 2.9 |
| `_bias_kernel` | 0.13 | 0.0 | 22 | 5.8 |
| `_post_update_kernel` | 0.11 | 0.0 | 22 | 5.2 |
| `void vllm::rms_norm_kernel<>(c10::Half*, c10::Half const*, long, long, long, long, long, c10::Half const*, ...` | 0.11 | 0.0 | 46 | 2.4 |
