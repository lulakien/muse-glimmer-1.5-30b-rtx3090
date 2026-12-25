GPU events 72693  streams 4  span 3655.64 ms  busy(union) 3590.50 ms (98.2%)  sum(kernel) 6877.36 ms

| category | ms | % of kernel sum | launches |
|---|---|---|---|
| gpu_memcpy | 3604.43 | 52.4 | 50344 |
| ple_ngram | 2258.26 | 32.8 | 6264 |
| other | 546.85 | 8.0 | 13012 |
| copy/elementwise | 195.74 | 2.8 | 817 |
| qsa_attn | 160.97 | 2.3 | 936 |
| norm/act | 63.94 | 0.9 | 1288 |
| humming | 46.82 | 0.7 | 24 |
| hostar | 0.34 | 0.0 | 8 |

| top kernels | ms | % | n | avg us |
|---|---|---|---|---|
| `void cutlass::Kernel2<>::Params)` | 2258.13 | 32.8 | 6240 | 361.9 |
| `Memcpy DtoH (Device -> Pinned)` | 1852.64 | 26.9 | 25136 | 73.7 |
| `Memcpy HtoD (Pinned -> Device)` | 1750.98 | 25.5 | 25184 | 69.5 |
| `void weight_kernel<>(unsigned int const*, __half const*, __half const*, float const*, void*, int, int)` | 263.75 | 3.8 | 2080 | 126.8 |
| `void flashinfer::BatchPrefillWithPagedKVCacheKernel<>(PagedParams)` | 170.06 | 2.5 | 104 | 1635.2 |
| `void flash::flash_fwd_splitkv_kernel<>(flash::Flash_fwd_params)` | 160.97 | 2.3 | 936 | 172.0 |
| `_pov_sandwich_kernel` | 135.94 | 2.0 | 2496 | 54.5 |
| `act_kernel(__half const*, signed char*, float*, int, int)` | 115.52 | 1.7 | 4992 | 23.1 |
| `void vllm::act_and_mul_kernel<>(c10::Half*, c10::Half const*, int, float, float, float)` | 62.18 | 0.9 | 1248 | 49.8 |
| `void humming<>::Type, unsigned int const*, unsigned int const*, unsigned int const*, unsigned int const*, C...` | 46.82 | 0.7 | 24 | 1951.0 |
| `_pov_qk_kernel` | 14.13 | 0.2 | 1040 | 13.6 |
| `_pov_gate_kernel` | 11.66 | 0.2 | 1248 | 9.3 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy_vectorized<>, int, unsigned int)` | 8.30 | 0.1 | 160 | 51.9 |
| `void at::native::vectorized_elementwise_kernel<>)` | 5.83 | 0.1 | 304 | 19.2 |
| `void vllm::reshape_and_cache_flash_kernel<>(unsigned short const*, unsigned short const*, unsigned short*, ...` | 5.30 | 0.1 | 1080 | 4.9 |
| `void at::native::elementwise_kernel<> const&)::{lambda(int)#1})` | 5.08 | 0.1 | 48 | 105.8 |
| `void at::native::unrolled_elementwise_kernel<>)` | 2.50 | 0.0 | 48 | 52.1 |
| `void vllm::rms_norm_kernel<>(c10::Half*, c10::Half const*, long, long, long, long, long, c10::Half const*, ...` | 1.18 | 0.0 | 16 | 73.7 |
| `void at::native::elementwise_kernel<>(at::TensorIteratorBase&, at::native::direct_copy_kernel_cuda(at::Tens...` | 1.16 | 0.0 | 24 | 48.3 |
| `void at::native::reduce_kernel<>)` | 1.12 | 0.0 | 16 | 69.8 |
| `Memcpy DtoD (Device -> Device)` | 0.79 | 0.0 | 16 | 49.3 |
| `void at::native::elementwise_kernel<>(at::TensorIteratorBase&, at::native::(anonymous namespace)::masked_fi...` | 0.64 | 0.0 | 8 | 79.6 |
| `_pov_norm_kernel` | 0.58 | 0.0 | 24 | 24.3 |
| `void at::native::(anonymous namespace)::CatArrayBatchedCopy_contig<>, int, unsigned int)` | 0.58 | 0.0 | 8 | 72.7 |
| `hostag_kernel(uint4 const*, uint4*, long, char*, long, int, unsigned int*)` | 0.34 | 0.0 | 8 | 42.7 |
| `void at::native::index_elementwise_kernel<>)::{lambda(char*, char const*, long)#1} const&, bool)::{lambda(i...` | 0.28 | 0.0 | 56 | 4.9 |
| `void vllm::rotary_embedding_kernel<>(long const*, c10::Half*, c10::Half*, c10::Half const*, int, long, long...` | 0.26 | 0.0 | 8 | 33.1 |
| `void at::native::vectorized_gather_kernel<>(char*, char*, long*, int, long, long, long, long, bool)` | 0.09 | 0.0 | 8 | 11.6 |
| `_gumbel_sample_kernel` | 0.07 | 0.0 | 8 | 9.2 |
| `_apply_write_kernel` | 0.07 | 0.0 | 12 | 6.1 |
| `_bias_kernel` | 0.05 | 0.0 | 8 | 6.8 |
| `_prepare_prefill_inputs_kernel` | 0.05 | 0.0 | 8 | 5.9 |
| `_compute_slot_mappings_kernel` | 0.04 | 0.0 | 8 | 5.4 |
| `_prepare_dflash_inputs_kernel` | 0.04 | 0.0 | 8 | 4.9 |
| `_gather_block_tables_kernel` | 0.03 | 0.0 | 8 | 4.3 |
| `_get_num_sampled_and_rejected_kernel` | 0.03 | 0.0 | 8 | 4.2 |
| `_combine_sampled_and_draft_tokens_kernel` | 0.02 | 0.0 | 8 | 3.0 |
| `_post_update_kernel` | 0.02 | 0.0 | 8 | 2.8 |
| `_gumbel_combine_kernel` | 0.02 | 0.0 | 8 | 2.3 |
| `_prepare_pos_seq_lens_kernel` | 0.02 | 0.0 | 8 | 1.9 |
