GPU events 45781  streams 4  span 5476.69 ms  busy(union) 5384.88 ms (98.3%)  sum(kernel) 8102.02 ms

| category | ms | % of kernel sum | launches |
|---|---|---|---|
| humming | 3788.89 | 46.8 | 4216 |
| gpu_memcpy | 3682.87 | 45.5 | 33536 |
| copy/elementwise | 282.08 | 3.5 | 3377 |
| qsa_attn | 148.22 | 1.8 | 312 |
| other | 127.60 | 1.6 | 2612 |
| norm/act | 71.90 | 0.9 | 1696 |
| hostar | 0.34 | 0.0 | 8 |
| ple_ngram | 0.12 | 0.0 | 24 |

| top kernels | ms | % | n | avg us |
|---|---|---|---|---|
| `void humming<>::Type, unsigned int const*, unsigned int const*, unsigned int const*, unsigned int const*, C...` | 3788.89 | 46.8 | 4216 | 898.7 |
| `Memcpy DtoH (Device -> Pinned)` | 1931.05 | 23.8 | 16736 | 115.4 |
| `Memcpy HtoD (Pinned -> Device)` | 1751.29 | 21.6 | 16784 | 104.3 |
| `void flashinfer::BatchPrefillWithPagedKVCacheKernel<>(PagedParams)` | 162.81 | 2.0 | 104 | 1565.5 |
| `void flash::flash_fwd_splitkv_kernel<>(flash::Flash_fwd_params)` | 148.22 | 1.8 | 312 | 475.1 |
| `_pov_sandwich_kernel` | 110.78 | 1.4 | 1664 | 66.6 |
| `void at::native::vectorized_elementwise_kernel<>)` | 105.08 | 1.3 | 3464 | 30.3 |
| `void vllm::act_and_mul_kernel<>(c10::Half*, c10::Half const*, int, float, float, float)` | 61.07 | 0.8 | 832 | 73.4 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy_vectorized<>, int, unsigned int)` | 15.99 | 0.2 | 472 | 33.9 |
| `_pov_qk_kernel` | 12.16 | 0.2 | 416 | 29.2 |
| `void vllm::reshape_and_cache_flash_kernel<>(unsigned short const*, unsigned short const*, unsigned short*, ...` | 3.73 | 0.0 | 456 | 8.2 |
| `void at::native::elementwise_kernel<> const&)::{lambda(int)#1})` | 3.05 | 0.0 | 32 | 95.2 |
| `void at::native::unrolled_elementwise_kernel<>)` | 1.67 | 0.0 | 24 | 69.6 |
| `void vllm::rms_norm_kernel<>(c10::Half*, c10::Half const*, long, long, long, long, long, c10::Half const*, ...` | 1.16 | 0.0 | 16 | 72.3 |
| `void at::native::reduce_kernel<>)` | 1.12 | 0.0 | 16 | 69.8 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy<>, int, unsigned int)` | 0.71 | 0.0 | 8 | 89.1 |
| `_pov_norm_kernel` | 0.54 | 0.0 | 16 | 34.0 |
| `void at::native::elementwise_kernel<>(at::TensorIteratorBase&, at::native::direct_copy_kernel_cuda(at::Tens...` | 0.52 | 0.0 | 16 | 32.7 |
| `Memcpy DtoD (Device -> Device)` | 0.52 | 0.0 | 8 | 64.7 |
| `void vllm::vocab_embedding::vocab_parallel_embedding_kernel<>(uint4*, int const*, uint4 const*, long, long,...` | 0.38 | 0.0 | 8 | 47.4 |
| `hostag_kernel(uint4 const*, uint4*, long, char*, long, int, unsigned int*)` | 0.34 | 0.0 | 8 | 42.7 |
| `void vllm::rotary_embedding_kernel<>(long const*, c10::Half*, c10::Half*, c10::Half const*, int, long, long...` | 0.26 | 0.0 | 8 | 32.4 |
| `void at::native::index_elementwise_kernel<>)::{lambda(char*, char const*, long)#1} const&, bool)::{lambda(i...` | 0.16 | 0.0 | 40 | 4.1 |
| `_apply_write_kernel` | 0.10 | 0.0 | 12 | 8.2 |
| `_gumbel_sample_kernel` | 0.07 | 0.0 | 8 | 8.6 |
| `_bias_kernel` | 0.05 | 0.0 | 8 | 6.2 |
| `_prepare_prefill_inputs_kernel` | 0.05 | 0.0 | 8 | 6.0 |
| `_compute_slot_mappings_kernel` | 0.04 | 0.0 | 8 | 5.3 |
| `_prepare_dflash_inputs_kernel` | 0.04 | 0.0 | 8 | 4.8 |
| `_gather_block_tables_kernel` | 0.03 | 0.0 | 8 | 4.2 |
| `_get_num_sampled_and_rejected_kernel` | 0.03 | 0.0 | 8 | 3.4 |
| `_combine_sampled_and_draft_tokens_kernel` | 0.02 | 0.0 | 8 | 3.1 |
| `_post_update_kernel` | 0.02 | 0.0 | 8 | 2.7 |
| `_gumbel_combine_kernel` | 0.02 | 0.0 | 8 | 2.3 |
| `_copy_page_indices_kernel` | 0.02 | 0.0 | 8 | 1.9 |
| `_prepare_pos_seq_lens_kernel` | 0.02 | 0.0 | 8 | 1.9 |
| `Memcpy DtoH (Device -> Pageable)` | 0.01 | 0.0 | 8 | 1.6 |
| `void (anonymous namespace)::elementwise_kernel_with_index<>::result_type*)` | 0.01 | 0.0 | 8 | 1.3 |
| `void at::native::unrolled_elementwise_kernel<>, at::native::memory::LoadWithoutCast, at::native::memory::St...` | 0.00 | 0.0 | 1 | 1.2 |
