GPU events 65621  streams 4  span 4879.42 ms  busy(union) 4778.03 ms (97.9%)  sum(kernel) 8032.78 ms

| category | ms | % of kernel sum | launches |
|---|---|---|---|
| humming | 3895.80 | 48.5 | 6264 |
| gpu_memcpy | 3547.28 | 44.2 | 50344 |
| copy/elementwise | 195.69 | 2.4 | 817 |
| other | 169.44 | 2.1 | 5940 |
| qsa_attn | 158.97 | 2.0 | 936 |
| norm/act | 65.14 | 0.8 | 1288 |
| hostar | 0.34 | 0.0 | 8 |
| ple_ngram | 0.12 | 0.0 | 24 |

| top kernels | ms | % | n | avg us |
|---|---|---|---|---|
| `void humming<>::Type, unsigned int const*, unsigned int const*, unsigned int const*, unsigned int const*, C...` | 3895.80 | 48.5 | 6264 | 621.9 |
| `Memcpy DtoH (Device -> Pinned)` | 1812.28 | 22.6 | 25136 | 72.1 |
| `Memcpy HtoD (Pinned -> Device)` | 1734.19 | 21.6 | 25184 | 68.9 |
| `void flashinfer::BatchPrefillWithPagedKVCacheKernel<>(PagedParams)` | 170.08 | 2.1 | 104 | 1635.4 |
| `void flash::flash_fwd_splitkv_kernel<>(flash::Flash_fwd_params)` | 158.97 | 2.0 | 936 | 169.8 |
| `_pov_sandwich_kernel` | 137.87 | 1.7 | 2496 | 55.2 |
| `void vllm::act_and_mul_kernel<>(c10::Half*, c10::Half const*, int, float, float, float)` | 63.40 | 0.8 | 1248 | 50.8 |
| `_pov_qk_kernel` | 14.14 | 0.2 | 1040 | 13.6 |
| `_pov_gate_kernel` | 11.63 | 0.1 | 1248 | 9.3 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy_vectorized<>, int, unsigned int)` | 8.27 | 0.1 | 160 | 51.7 |
| `void at::native::vectorized_elementwise_kernel<>)` | 5.83 | 0.1 | 304 | 19.2 |
| `void vllm::reshape_and_cache_flash_kernel<>(unsigned short const*, unsigned short const*, unsigned short*, ...` | 5.27 | 0.1 | 1080 | 4.9 |
| `void at::native::elementwise_kernel<> const&)::{lambda(int)#1})` | 5.08 | 0.1 | 48 | 105.8 |
| `void at::native::unrolled_elementwise_kernel<>)` | 2.48 | 0.0 | 48 | 51.7 |
| `void vllm::rms_norm_kernel<>(c10::Half*, c10::Half const*, long, long, long, long, long, c10::Half const*, ...` | 1.17 | 0.0 | 16 | 73.1 |
| `void at::native::elementwise_kernel<>(at::TensorIteratorBase&, at::native::direct_copy_kernel_cuda(at::Tens...` | 1.15 | 0.0 | 24 | 47.7 |
| `void at::native::reduce_kernel<>)` | 1.11 | 0.0 | 16 | 69.6 |
| `Memcpy DtoD (Device -> Device)` | 0.79 | 0.0 | 16 | 49.4 |
| `void at::native::elementwise_kernel<>(at::TensorIteratorBase&, at::native::(anonymous namespace)::masked_fi...` | 0.63 | 0.0 | 8 | 79.3 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy_contig<>, int, unsigned int)` | 0.58 | 0.0 | 8 | 72.2 |
| `_pov_norm_kernel` | 0.57 | 0.0 | 24 | 23.8 |
| `hostag_kernel(uint4 const*, uint4*, long, char*, long, int, unsigned int*)` | 0.34 | 0.0 | 8 | 42.8 |
| `void at::native::index_elementwise_kernel<>)::{lambda(char*, char const*, long)#1} const&, bool)::{lambda(i...` | 0.27 | 0.0 | 56 | 4.9 |
| `void vllm::rotary_embedding_kernel<>(long const*, c10::Half*, c10::Half*, c10::Half const*, int, long, long...` | 0.26 | 0.0 | 8 | 32.9 |
| `void at::native::vectorized_gather_kernel<>(char*, char*, long*, int, long, long, long, long, bool)` | 0.09 | 0.0 | 8 | 11.6 |
| `_apply_write_kernel` | 0.08 | 0.0 | 12 | 6.8 |
| `_gumbel_sample_kernel` | 0.07 | 0.0 | 8 | 8.7 |
| `_prepare_prefill_inputs_kernel` | 0.05 | 0.0 | 8 | 6.1 |
| `_bias_kernel` | 0.05 | 0.0 | 8 | 5.8 |
| `_compute_slot_mappings_kernel` | 0.04 | 0.0 | 8 | 5.3 |
| `_prepare_dflash_inputs_kernel` | 0.04 | 0.0 | 8 | 4.9 |
| `_gather_block_tables_kernel` | 0.03 | 0.0 | 8 | 4.2 |
| `_get_num_sampled_and_rejected_kernel` | 0.03 | 0.0 | 8 | 3.2 |
| `_combine_sampled_and_draft_tokens_kernel` | 0.02 | 0.0 | 8 | 3.0 |
| `_post_update_kernel` | 0.02 | 0.0 | 8 | 2.7 |
| `_gumbel_combine_kernel` | 0.02 | 0.0 | 8 | 2.3 |
| `_prepare_pos_seq_lens_kernel` | 0.02 | 0.0 | 8 | 1.9 |
| `_copy_page_indices_kernel` | 0.01 | 0.0 | 8 | 1.9 |
| `Memcpy DtoH (Device -> Pageable)` | 0.01 | 0.0 | 8 | 1.6 |
| `triton_poi_fused_add_bitwise_and_bitwise_not_bitwise_or_ge_lt_mul_sub_0` | 0.01 | 0.0 | 8 | 1.5 |
