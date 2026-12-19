GPU events 23869  streams 4  span 6474.19 ms  busy(union) 6391.31 ms (98.7%)  sum(kernel) 7658.56 ms

| category | ms | % of kernel sum | launches |
|---|---|---|---|
| gpu_memcpy | 3557.86 | 46.5 | 16896 |
| humming | 3480.46 | 45.4 | 2136 |
| norm/act | 238.45 | 3.1 | 2728 |
| copy/elementwise | 237.03 | 3.1 | 1129 |
| qsa_attn | 138.49 | 1.8 | 312 |
| other | 5.82 | 0.1 | 636 |
| hostar | 0.33 | 0.0 | 8 |
| ple_ngram | 0.12 | 0.0 | 24 |

| top kernels | ms | % | n | avg us |
|---|---|---|---|---|
| `void humming<>::Type, unsigned int const*, unsigned int const*, unsigned int const*, unsigned int const*, C...` | 3480.46 | 45.4 | 2136 | 1629.4 |
| `Memcpy DtoH (Device -> Pinned)` | 1856.94 | 24.2 | 8416 | 220.6 |
| `Memcpy HtoD (Pinned -> Device)` | 1700.38 | 22.2 | 8464 | 200.9 |
| `void flashinfer::BatchPrefillWithPagedKVCacheKernel<>(PagedParams)` | 152.11 | 2.0 | 104 | 1462.6 |
| `void flash::flash_fwd_splitkv_kernel<>(flash::Flash_fwd_params)` | 138.49 | 1.8 | 312 | 443.9 |
| `void at::native::vectorized_elementwise_kernel<>)` | 80.91 | 1.1 | 904 | 89.5 |
| `triton_red_fused__to_copy_add_rms_norm_3` | 71.40 | 0.9 | 376 | 189.9 |
| `triton_red_fused__to_copy_add_rms_norm_1` | 66.00 | 0.9 | 416 | 158.7 |
| `triton_poi_fused_mul_silu_slice_2` | 58.52 | 0.8 | 416 | 140.7 |
| `triton_poi_fused_mul_sigmoid_view_0` | 12.60 | 0.2 | 416 | 30.3 |
| `triton_poi_fused__unsafe_view_clone_mul_rms_norm_rotary_embedding_split_with_sizes_view_6` | 10.62 | 0.1 | 304 | 34.9 |
| `triton_red_fused__to_copy_add_clone_rms_norm_3` | 9.33 | 0.1 | 40 | 233.3 |
| `void vllm::reshape_and_cache_flash_kernel<>(unsigned short const*, unsigned short const*, unsigned short*, ...` | 3.72 | 0.0 | 456 | 8.2 |
| `triton_red_fused__unsafe_view_clone_rms_norm_split_with_sizes_4` | 3.36 | 0.0 | 304 | 11.1 |
| `triton_poi_fused__unsafe_view_clone_mul_rms_norm_split_with_sizes_view_5` | 3.00 | 0.0 | 104 | 28.9 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy_vectorized<>, int, unsigned int)` | 2.55 | 0.0 | 8 | 318.5 |
| `triton_per_fused_rms_norm_rotary_embedding_split_with_sizes_5` | 1.31 | 0.0 | 304 | 4.3 |
| `triton_red_fused_4` | 1.22 | 0.0 | 104 | 11.7 |
| `void vllm::rms_norm_kernel<>(c10::Half*, c10::Half const*, long, long, long, long, long, c10::Half const*, ...` | 1.13 | 0.0 | 16 | 70.3 |
| `triton_red_fused__to_copy_add_rms_norm_0` | 0.77 | 0.0 | 8 | 96.2 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy<>, int, unsigned int)` | 0.67 | 0.0 | 8 | 83.5 |
| `Memcpy DtoD (Device -> Device)` | 0.52 | 0.0 | 8 | 65.2 |
| `void at::native::elementwise_kernel<>(at::TensorIteratorBase&, at::native::direct_copy_kernel_cuda(at::Tens...` | 0.50 | 0.0 | 16 | 31.4 |
| `void vllm::vocab_embedding::vocab_parallel_embedding_kernel<>(uint4*, int const*, uint4 const*, long, long,...` | 0.38 | 0.0 | 8 | 47.3 |
| `hostag_kernel(uint4 const*, uint4*, long, char*, long, int, unsigned int*)` | 0.33 | 0.0 | 8 | 41.8 |
| `triton_poi_fused__unsafe_view_clone_mul_rms_norm_rotary_embedding_split_with_sizes_view_3` | 0.29 | 0.0 | 8 | 35.7 |
| `void vllm::rotary_embedding_kernel<>(long const*, c10::Half*, c10::Half*, c10::Half const*, int, long, long...` | 0.25 | 0.0 | 8 | 31.2 |
| `void at::native::index_elementwise_kernel<>)::{lambda(char*, char const*, long)#1} const&, bool)::{lambda(i...` | 0.15 | 0.0 | 40 | 3.7 |
| `triton_red_fused__unsafe_view_clone_rms_norm_split_with_sizes_1` | 0.09 | 0.0 | 8 | 11.1 |
| `_apply_write_kernel` | 0.09 | 0.0 | 12 | 7.1 |
| `_gumbel_sample_kernel` | 0.07 | 0.0 | 8 | 8.3 |
| `_bias_kernel` | 0.05 | 0.0 | 8 | 6.5 |
| `_prepare_prefill_inputs_kernel` | 0.05 | 0.0 | 8 | 5.7 |
| `triton_per_fused_rms_norm_rotary_embedding_split_with_sizes_2` | 0.04 | 0.0 | 8 | 5.1 |
| `_compute_slot_mappings_kernel` | 0.04 | 0.0 | 8 | 4.9 |
| `_prepare_dflash_inputs_kernel` | 0.04 | 0.0 | 8 | 4.5 |
| `_gather_block_tables_kernel` | 0.03 | 0.0 | 8 | 3.9 |
| `void at::native::unrolled_elementwise_kernel<>)` | 0.03 | 0.0 | 8 | 3.4 |
| `_get_num_sampled_and_rejected_kernel` | 0.03 | 0.0 | 8 | 3.4 |
| `_combine_sampled_and_draft_tokens_kernel` | 0.02 | 0.0 | 8 | 2.8 |
