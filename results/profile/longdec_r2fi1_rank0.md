GPU events 66322  streams 4  span 4931.54 ms  busy(union) 4886.13 ms (99.1%)  sum(kernel) 8122.95 ms

| category | ms | % of kernel sum | launches |
|---|---|---|---|
| humming | 3961.40 | 48.8 | 6296 |
| gpu_memcpy | 3554.78 | 43.8 | 50272 |
| copy/elementwise | 199.96 | 2.5 | 921 |
| other | 181.35 | 2.2 | 6577 |
| qsa_attn | 159.72 | 2.0 | 936 |
| norm/act | 65.26 | 0.8 | 1288 |
| hostar | 0.34 | 0.0 | 8 |
| ple_ngram | 0.13 | 0.0 | 24 |

| top kernels | ms | % | n | avg us |
|---|---|---|---|---|
| `void humming<>::Type, unsigned int const*, unsigned int const*, unsigned int const*, unsigned int const*, C...` | 3961.40 | 48.8 | 6296 | 629.2 |
| `Memcpy DtoH (Device -> Pinned)` | 1831.94 | 22.6 | 25056 | 73.1 |
| `Memcpy HtoD (Pinned -> Device)` | 1722.30 | 21.2 | 25200 | 68.3 |
| `void flashinfer::BatchPrefillWithPagedKVCacheKernel<>(PagedParams)` | 176.71 | 2.2 | 312 | 566.4 |
| `void flash::flash_fwd_splitkv_kernel<>(flash::Flash_fwd_params)` | 159.72 | 2.0 | 936 | 170.6 |
| `_pov_sandwich_kernel` | 137.94 | 1.7 | 2496 | 55.3 |
| `void vllm::act_and_mul_kernel<>(c10::Half*, c10::Half const*, int, float, float, float)` | 63.52 | 0.8 | 1248 | 50.9 |
| `_pov_qk_kernel` | 14.81 | 0.2 | 1248 | 11.9 |
| `void flashinfer::PersistentVariableLengthMergeStatesKernel<>(__half*, float*, int*, __half*, float*, unsign...` | 11.50 | 0.1 | 221 | 52.0 |
| `_pov_gate_kernel` | 10.75 | 0.1 | 1248 | 8.6 |
| `void at::native::vectorized_elementwise_kernel<>)` | 5.84 | 0.1 | 304 | 19.2 |
| `void vllm::reshape_and_cache_flash_kernel<>(unsigned short const*, unsigned short const*, unsigned short*, ...` | 5.79 | 0.1 | 1288 | 4.5 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy_vectorized<>, int, unsigned int)` | 5.77 | 0.1 | 56 | 103.1 |
| `void at::native::elementwise_kernel<> const&)::{lambda(int)#1})` | 5.08 | 0.1 | 48 | 105.8 |
| `void at::native::unrolled_elementwise_kernel<>)` | 2.49 | 0.0 | 48 | 51.9 |
| `void vllm::rms_norm_kernel<>(c10::Half*, c10::Half const*, long, long, long, long, long, c10::Half const*, ...` | 1.17 | 0.0 | 16 | 73.3 |
| `void at::native::reduce_kernel<>)` | 1.11 | 0.0 | 16 | 69.1 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy<>, int, unsigned int)` | 0.74 | 0.0 | 8 | 92.0 |
| `void at::native::elementwise_kernel<>(at::TensorIteratorBase&, at::native::(anonymous namespace)::masked_fi...` | 0.64 | 0.0 | 8 | 79.4 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy_contig<>, int, unsigned int)` | 0.58 | 0.0 | 8 | 72.7 |
| `_pov_norm_kernel` | 0.58 | 0.0 | 24 | 24.0 |
| `void at::native::elementwise_kernel<>(at::TensorIteratorBase&, at::native::direct_copy_kernel_cuda(at::Tens...` | 0.53 | 0.0 | 16 | 33.3 |
| `Memcpy DtoD (Device -> Device)` | 0.52 | 0.0 | 8 | 65.3 |
| `hostag_kernel(uint4 const*, uint4*, long, char*, long, int, unsigned int*)` | 0.34 | 0.0 | 8 | 42.5 |
| `void at::native::index_elementwise_kernel<>)::{lambda(char*, char const*, long)#1} const&, bool)::{lambda(i...` | 0.28 | 0.0 | 56 | 4.9 |
| `void vllm::rotary_embedding_kernel<>(long const*, c10::Half*, c10::Half*, c10::Half const*, int, long, long...` | 0.26 | 0.0 | 8 | 33.1 |
| `_apply_write_kernel` | 0.10 | 0.0 | 12 | 8.0 |
| `void at::native::vectorized_gather_kernel<>(char*, char*, long*, int, long, long, long, long, bool)` | 0.09 | 0.0 | 8 | 11.7 |
| `_gumbel_sample_kernel` | 0.07 | 0.0 | 8 | 8.2 |
| `_bias_kernel` | 0.05 | 0.0 | 8 | 6.7 |
| `_prepare_prefill_inputs_kernel` | 0.05 | 0.0 | 8 | 6.0 |
| `_compute_slot_mappings_kernel` | 0.04 | 0.0 | 8 | 5.4 |
| `_get_num_sampled_and_rejected_kernel` | 0.04 | 0.0 | 8 | 4.9 |
| `_prepare_dflash_inputs_kernel` | 0.04 | 0.0 | 8 | 4.8 |
| `_gather_block_tables_kernel` | 0.03 | 0.0 | 8 | 4.3 |
| `_combine_sampled_and_draft_tokens_kernel` | 0.02 | 0.0 | 8 | 3.0 |
| `_post_update_kernel` | 0.02 | 0.0 | 8 | 2.7 |
| `_gumbel_combine_kernel` | 0.02 | 0.0 | 8 | 2.3 |
| `_prepare_pos_seq_lens_kernel` | 0.02 | 0.0 | 8 | 1.9 |
| `_copy_page_indices_kernel` | 0.01 | 0.0 | 8 | 1.9 |
