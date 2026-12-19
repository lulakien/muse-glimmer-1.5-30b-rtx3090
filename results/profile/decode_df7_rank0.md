GPU events 44759  streams 4  span 1003.31 ms  busy(union) 984.01 ms (98.1%)  sum(kernel) 984.84 ms

| category | ms | % of kernel sum | launches |
|---|---|---|---|
| humming | 470.16 | 47.7 | 12590 |
| nccl/allreduce | 248.22 | 25.2 | 5236 |
| gemm | 150.77 | 15.3 | 1056 |
| norm/act | 60.86 | 6.2 | 16150 |
| qsa_attn | 36.65 | 3.7 | 2508 |
| other | 9.96 | 1.0 | 4979 |
| copy/elementwise | 4.34 | 0.4 | 1454 |
| indexer_topk | 1.86 | 0.2 | 176 |
| ple_ngram | 0.95 | 0.1 | 218 |
| sampling | 0.77 | 0.1 | 86 |
| gpu_memcpy | 0.31 | 0.0 | 306 |

| top kernels | ms | % | n | avg us |
|---|---|---|---|---|
| `void humming<>::Type, unsigned int const*, unsigned int const*, unsigned int const*, unsigned int const*, C...` | 470.16 | 47.7 | 12590 | 37.3 |
| `ncclDevKernel_AllReduce_f16_RING(ncclDevKernelArgsStorage<>)` | 235.07 | 23.9 | 5104 | 46.1 |
| `ampere_fp16_s16816gemm_fp16_64x64_ldg8_f2f_stages_64x5_tn` | 134.42 | 13.6 | 131 | 1026.1 |
| `void flash::flash_fwd_splitkv_kernel<>(flash::Flash_fwd_params)` | 36.65 | 3.7 | 2508 | 14.6 |
| `triton_red_fused__to_copy_add_rms_norm_1` | 17.86 | 1.8 | 2288 | 7.8 |
| `triton_red_fused__to_copy_add_rms_norm_3` | 17.18 | 1.7 | 2068 | 8.3 |
| `ampere_s16816gemm_fp16_128x64_ldg8_stages_64x3_tn` | 13.94 | 1.4 | 440 | 31.7 |
| `ncclDevKernel_AllGather_RING(ncclDevKernelArgsStorage<>)` | 13.15 | 1.3 | 132 | 99.6 |
| `void vllm::reshape_and_cache_flash_kernel<>(unsigned short const*, unsigned short const*, unsigned short*, ...` | 5.78 | 0.6 | 2733 | 2.1 |
| `triton_poi_fused__unsafe_view_clone_mul_rms_norm_rotary_embedding_split_with_sizes_view_6` | 5.25 | 0.5 | 1672 | 3.1 |
| `triton_poi_fused_mul_silu_slice_2` | 4.34 | 0.4 | 2288 | 1.9 |
| `triton_poi_fused_mul_sigmoid_view_0` | 3.52 | 0.4 | 2288 | 1.5 |
| `triton_per_fused_rms_norm_rotary_embedding_split_with_sizes_5` | 3.45 | 0.4 | 1672 | 2.1 |
| `triton_red_fused__unsafe_view_clone_rms_norm_split_with_sizes_4` | 2.54 | 0.3 | 1672 | 1.5 |
| `triton_red_fused__to_copy_add_clone_rms_norm_3` | 1.87 | 0.2 | 220 | 8.5 |
| `triton_poi_fused__unsafe_view_clone_mul_rms_norm_split_with_sizes_view_5` | 1.58 | 0.2 | 572 | 2.8 |
| `void flashinfer::sampling::RadixTopKKernel_Unified<>(__half*, int*, __half*, int const*, int*, int const*, ...` | 1.58 | 0.2 | 88 | 18.0 |
| `std::enable_if<>)` | 1.53 | 0.2 | 1 | 1530.2 |
| `_dflash2_grouped_conv_kernel` | 1.36 | 0.1 | 880 | 1.5 |
| `void at::native::vectorized_elementwise_kernel<>)` | 1.27 | 0.1 | 484 | 2.6 |
| `void at::native::unrolled_elementwise_kernel<>)` | 0.94 | 0.1 | 262 | 3.6 |
| `triton_red_fused_4` | 0.87 | 0.1 | 572 | 1.5 |
| `void cublasLt::splitKreduce_kernel<>, float const*, __half const*, __half*, __half*, float const*, float co...` | 0.78 | 0.1 | 440 | 1.8 |
| `void at::native::elementwise_kernel<>(at::TensorIteratorBase&, at::native::direct_copy_kernel_cuda(at::Tens...` | 0.72 | 0.1 | 221 | 3.3 |
| `triton_red_fused_fused_add_rms_norm_2` | 0.68 | 0.1 | 220 | 3.1 |
| `triton_red_fused_fused_add_rms_norm_0` | 0.56 | 0.1 | 220 | 2.5 |
| `_compute_local_logits_stats_kernel` | 0.52 | 0.1 | 43 | 12.2 |
| `void at::native::index_elementwise_kernel<>)::{lambda(char*, char const*, long)#1} const&, bool)::{lambda(i...` | 0.43 | 0.0 | 134 | 3.2 |
| `memcpy32_post` | 0.41 | 0.0 | 302 | 1.4 |
| `triton_per_fused_rms_norm_rotary_embedding_split_with_sizes_view_3` | 0.41 | 0.0 | 176 | 2.3 |
| `_resample_kernel` | 0.36 | 0.0 | 43 | 8.4 |
| `triton_poi_fused_mul_silu_slice_1` | 0.36 | 0.0 | 220 | 1.6 |
| `triton_per_fused_rms_norm_rotary_embedding_split_with_sizes_view_4` | 0.33 | 0.0 | 176 | 1.9 |
| `_bias_kernel` | 0.28 | 0.0 | 44 | 6.4 |
| `void flashinfer::sampling::StableSortTopKByValueKernel<>(int*, __half*, unsigned int, unsigned int)` | 0.27 | 0.0 | 88 | 3.1 |
| `_rejection_kernel` | 0.24 | 0.0 | 43 | 5.6 |
| `void vllm::rms_norm_kernel<>(c10::Half*, c10::Half const*, long, long, long, long, long, c10::Half const*, ...` | 0.24 | 0.0 | 90 | 2.6 |
| `_gather_block_tables_kernel` | 0.20 | 0.0 | 44 | 4.5 |
| `Memcpy DtoH (Device -> Pinned)` | 0.20 | 0.0 | 174 | 1.1 |
| `_prepare_dflash_inputs_kernel` | 0.20 | 0.0 | 44 | 4.5 |
