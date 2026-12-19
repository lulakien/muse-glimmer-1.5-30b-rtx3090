GPU events 69125  streams 4  span 5068.66 ms  busy(union) 4960.33 ms (97.9%)  sum(kernel) 8233.26 ms

| category | ms | % of kernel sum | launches |
|---|---|---|---|
| humming | 3990.91 | 48.5 | 6296 |
| gpu_memcpy | 3588.27 | 43.6 | 50176 |
| copy/elementwise | 284.22 | 3.5 | 4457 |
| qsa_attn | 160.55 | 2.0 | 936 |
| other | 133.10 | 1.6 | 4692 |
| norm/act | 75.73 | 0.9 | 2536 |
| hostar | 0.35 | 0.0 | 8 |
| ple_ngram | 0.13 | 0.0 | 24 |

| top kernels | ms | % | n | avg us |
|---|---|---|---|---|
| `void humming<>::Type, unsigned int const*, unsigned int const*, unsigned int const*, unsigned int const*, C...` | 3990.91 | 48.5 | 6296 | 633.9 |
| `Memcpy DtoH (Device -> Pinned)` | 1862.62 | 22.6 | 25056 | 74.3 |
| `Memcpy HtoD (Pinned -> Device)` | 1725.12 | 21.0 | 25104 | 68.7 |
| `void flashinfer::BatchPrefillWithPagedKVCacheKernel<>(PagedParams)` | 172.42 | 2.1 | 104 | 1657.9 |
| `void flash::flash_fwd_splitkv_kernel<>(flash::Flash_fwd_params)` | 160.55 | 2.0 | 936 | 171.5 |
| `_pov_sandwich_kernel` | 112.59 | 1.4 | 2496 | 45.1 |
| `void at::native::vectorized_elementwise_kernel<>)` | 106.45 | 1.3 | 5272 | 20.2 |
| `void vllm::act_and_mul_kernel<>(c10::Half*, c10::Half const*, int, float, float, float)` | 63.69 | 0.8 | 1248 | 51.0 |
| `_pov_qk_kernel` | 14.26 | 0.2 | 1040 | 13.7 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy_vectorized<>, int, unsigned int)` | 8.28 | 0.1 | 160 | 51.7 |
| `void vllm::reshape_and_cache_flash_kernel<>(unsigned short const*, unsigned short const*, unsigned short*, ...` | 5.33 | 0.1 | 1080 | 4.9 |
| `void at::native::elementwise_kernel<> const&)::{lambda(int)#1})` | 3.05 | 0.0 | 32 | 95.3 |
| `void at::native::unrolled_elementwise_kernel<>)` | 1.68 | 0.0 | 24 | 70.0 |
| `void vllm::rms_norm_kernel<>(c10::Half*, c10::Half const*, long, long, long, long, long, c10::Half const*, ...` | 1.16 | 0.0 | 16 | 72.8 |
| `void at::native::reduce_kernel<>)` | 1.11 | 0.0 | 16 | 69.6 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy<>, int, unsigned int)` | 0.73 | 0.0 | 8 | 90.8 |
| `_pov_norm_kernel` | 0.57 | 0.0 | 24 | 24.0 |
| `void at::native::elementwise_kernel<>(at::TensorIteratorBase&, at::native::direct_copy_kernel_cuda(at::Tens...` | 0.53 | 0.0 | 16 | 33.1 |
| `Memcpy DtoD (Device -> Device)` | 0.52 | 0.0 | 8 | 65.0 |
| `void vllm::vocab_embedding::vocab_parallel_embedding_kernel<>(uint4*, int const*, uint4 const*, long, long,...` | 0.38 | 0.0 | 8 | 47.5 |
| `hostag_kernel(uint4 const*, uint4*, long, char*, long, int, unsigned int*)` | 0.35 | 0.0 | 8 | 43.6 |
| `void vllm::rotary_embedding_kernel<>(long const*, c10::Half*, c10::Half*, c10::Half const*, int, long, long...` | 0.26 | 0.0 | 8 | 32.8 |
| `void at::native::index_elementwise_kernel<>)::{lambda(char*, char const*, long)#1} const&, bool)::{lambda(i...` | 0.16 | 0.0 | 40 | 4.1 |
| `_apply_write_kernel` | 0.09 | 0.0 | 12 | 7.4 |
| `_gumbel_sample_kernel` | 0.07 | 0.0 | 8 | 8.8 |
| `_bias_kernel` | 0.05 | 0.0 | 8 | 6.7 |
| `_prepare_prefill_inputs_kernel` | 0.05 | 0.0 | 8 | 6.1 |
| `_compute_slot_mappings_kernel` | 0.04 | 0.0 | 8 | 5.4 |
| `_prepare_dflash_inputs_kernel` | 0.04 | 0.0 | 8 | 4.7 |
| `_gather_block_tables_kernel` | 0.03 | 0.0 | 8 | 4.2 |
| `_get_num_sampled_and_rejected_kernel` | 0.03 | 0.0 | 8 | 3.8 |
| `_combine_sampled_and_draft_tokens_kernel` | 0.02 | 0.0 | 8 | 3.0 |
| `_post_update_kernel` | 0.02 | 0.0 | 8 | 2.7 |
| `_gumbel_combine_kernel` | 0.02 | 0.0 | 8 | 2.3 |
| `_prepare_pos_seq_lens_kernel` | 0.02 | 0.0 | 8 | 1.9 |
| `_copy_page_indices_kernel` | 0.02 | 0.0 | 8 | 1.9 |
| `Memcpy DtoH (Device -> Pageable)` | 0.01 | 0.0 | 8 | 1.6 |
| `void (anonymous namespace)::elementwise_kernel_with_index<>::result_type*)` | 0.01 | 0.0 | 8 | 1.3 |
| `void at::native::unrolled_elementwise_kernel<>, at::native::memory::LoadWithoutCast, at::native::memory::St...` | 0.00 | 0.0 | 1 | 1.2 |
