GPU events 65485  streams 4  span 4968.23 ms  busy(union) 4868.99 ms (98.0%)  sum(kernel) 8146.54 ms

| category | ms | % of kernel sum | launches |
|---|---|---|---|
| humming | 3968.48 | 48.7 | 6296 |
| gpu_memcpy | 3586.55 | 44.0 | 50176 |
| copy/elementwise | 196.71 | 2.4 | 817 |
| other | 169.54 | 2.1 | 5940 |
| qsa_attn | 159.53 | 2.0 | 936 |
| norm/act | 65.23 | 0.8 | 1288 |
| hostar | 0.34 | 0.0 | 8 |
| ple_ngram | 0.15 | 0.0 | 24 |

| top kernels | ms | % | n | avg us |
|---|---|---|---|---|
| `void humming<>::Type, unsigned int const*, unsigned int const*, unsigned int const*, unsigned int const*, C...` | 3968.48 | 48.7 | 6296 | 630.3 |
| `Memcpy DtoH (Device -> Pinned)` | 1860.80 | 22.8 | 25056 | 74.3 |
| `Memcpy HtoD (Pinned -> Device)` | 1725.22 | 21.2 | 25104 | 68.7 |
| `void flashinfer::BatchPrefillWithPagedKVCacheKernel<>(PagedParams)` | 171.00 | 2.1 | 104 | 1644.2 |
| `void flash::flash_fwd_splitkv_kernel<>(flash::Flash_fwd_params)` | 159.53 | 2.0 | 936 | 170.4 |
| `_pov_sandwich_kernel` | 137.84 | 1.7 | 2496 | 55.2 |
| `void vllm::act_and_mul_kernel<>(c10::Half*, c10::Half const*, int, float, float, float)` | 63.48 | 0.8 | 1248 | 50.9 |
| `_pov_qk_kernel` | 14.24 | 0.2 | 1040 | 13.7 |
| `_pov_gate_kernel` | 11.60 | 0.1 | 1248 | 9.3 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy_vectorized<>, int, unsigned int)` | 8.27 | 0.1 | 160 | 51.7 |
| `void at::native::vectorized_elementwise_kernel<>)` | 5.83 | 0.1 | 304 | 19.2 |
| `void vllm::reshape_and_cache_flash_kernel<>(unsigned short const*, unsigned short const*, unsigned short*, ...` | 5.29 | 0.1 | 1080 | 4.9 |
| `void at::native::elementwise_kernel<> const&)::{lambda(int)#1})` | 5.08 | 0.1 | 48 | 105.7 |
| `void at::native::unrolled_elementwise_kernel<>)` | 2.49 | 0.0 | 48 | 51.8 |
| `void vllm::rms_norm_kernel<>(c10::Half*, c10::Half const*, long, long, long, long, long, c10::Half const*, ...` | 1.17 | 0.0 | 16 | 72.8 |
| `void at::native::reduce_kernel<>)` | 1.11 | 0.0 | 16 | 69.2 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy<>, int, unsigned int)` | 0.73 | 0.0 | 8 | 90.9 |
| `void at::native::elementwise_kernel<>(at::TensorIteratorBase&, at::native::(anonymous namespace)::masked_fi...` | 0.64 | 0.0 | 8 | 79.4 |
| `_pov_norm_kernel` | 0.58 | 0.0 | 24 | 24.0 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy_contig<>, int, unsigned int)` | 0.58 | 0.0 | 8 | 72.0 |
| `void at::native::elementwise_kernel<>(at::TensorIteratorBase&, at::native::direct_copy_kernel_cuda(at::Tens...` | 0.53 | 0.0 | 16 | 33.3 |
| `Memcpy DtoD (Device -> Device)` | 0.52 | 0.0 | 8 | 65.1 |
| `hostag_kernel(uint4 const*, uint4*, long, char*, long, int, unsigned int*)` | 0.34 | 0.0 | 8 | 43.1 |
| `void at::native::index_elementwise_kernel<>)::{lambda(char*, char const*, long)#1} const&, bool)::{lambda(i...` | 0.27 | 0.0 | 56 | 4.9 |
| `void vllm::rotary_embedding_kernel<>(long const*, c10::Half*, c10::Half*, c10::Half const*, int, long, long...` | 0.26 | 0.0 | 8 | 32.9 |
| `_gumbel_sample_kernel` | 0.10 | 0.0 | 8 | 12.0 |
| `void at::native::vectorized_gather_kernel<>(char*, char*, long*, int, long, long, long, long, bool)` | 0.09 | 0.0 | 8 | 11.7 |
| `_apply_write_kernel` | 0.09 | 0.0 | 12 | 7.6 |
| `_bias_kernel` | 0.05 | 0.0 | 8 | 6.6 |
| `_prepare_prefill_inputs_kernel` | 0.05 | 0.0 | 8 | 6.0 |
| `_compute_slot_mappings_kernel` | 0.04 | 0.0 | 8 | 5.4 |
| `_prepare_dflash_inputs_kernel` | 0.04 | 0.0 | 8 | 4.8 |
| `_gather_block_tables_kernel` | 0.03 | 0.0 | 8 | 4.2 |
| `_get_num_sampled_and_rejected_kernel` | 0.03 | 0.0 | 8 | 4.1 |
| `_combine_sampled_and_draft_tokens_kernel` | 0.02 | 0.0 | 8 | 3.0 |
| `_post_update_kernel` | 0.02 | 0.0 | 8 | 2.7 |
| `_gumbel_combine_kernel` | 0.02 | 0.0 | 8 | 2.3 |
| `_prepare_pos_seq_lens_kernel` | 0.02 | 0.0 | 8 | 1.9 |
| `_copy_page_indices_kernel` | 0.01 | 0.0 | 8 | 1.9 |
| `Memcpy DtoH (Device -> Pageable)` | 0.01 | 0.0 | 8 | 1.6 |
