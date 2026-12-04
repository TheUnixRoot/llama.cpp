# Pascal (`sm_61`) `PQ2_0 + Q8_1` Optimizations (`Bonsai-2-4B` / Qwen3.5)

This branch extends `PrismML-Eng/llama.cpp` (`prism` @ `9470eb9`) with two Pascal (`sm_61`, NVIDIA GeForce GTX 1050 2 GB) optimization stages validated against `Ternary-Bonsai-2-4B-PQ2_0-MTP-Q8_0.gguf`:

## What Changed

1. **Base Pascal `sm_61` port + prefill/fusion guard (`ggml/src/ggml-cuda/ggml-cuda.cu`):**
   - Adapted Pascal improvements (`concat_dim0_transpose_u32_pascal`, 2-launch `topk_f32_stage{1,2}`, `w1_cpy_f32_fast`, `w1_mul_mat_vec_f32_pair`, FWHT+Q8 `GGML_CUDA_Q8_1_PQ2` fusion, and CUDA graph batch-size compatibility guard) based on `ArtyomITA/bonsai2-ternary-pascal` (MIT).
   - Fixed `ggml_cuda_should_fuse_mul_mat_vec_q` so `PQ2_0` on `< sm_70` stays on the ordered `norm_fwht + mul_mat_vec_pq2_0_ordered` path without `pre_q8` layout conflicts, preserving `pp512` at `~301 tok/s` and bit-exact `ub=1` KLD.

2. **Phase 1 — `ncols == 1` `R = 2` Decode Kernel (`mul_mat_vec_pq2_0_ordered_c1`):**
   - Reduced rows per warp from `R = 4` to **`R = 2`** (`4` warps/CTA = `8` rows/CTA) to relieve register pressure across GP107's 5 SMs (`434.0 → 514.7 GFLOP/s`, `+18.6 %`, `max_abs_err = 0.0`).
   - Boosts `tg128` (`ncols = 1`) from **`32.10 → 49.25–49.29 tok/s` (`+53.4 %`)** with `KLD = 0.0` (`SameTop = 100 %`).

3. **Phase 2 — `ncols = 2..4` MTP Speculative Kernel (`ggml/src/ggml-cuda/pq2_0_mtp_pascal.cuh`):**
   - Replaced the 4-pass outer `w = 0..3` loop (`v[R][ncols]` + `s[R][ncols]`) with a single `for (int c = lane; c < nchunk; c += 32)` `#pragma unroll 1` accumulator pass in `mul_mat_vec_pq2_0_mtp<ncols>` (`R = 4`).
   - Cuts `ptxas` registers on `<2 / 3 / 4>` from **`96 / 128 / 128` → `64 / 95 / 96`** (`0` spills), lifting kernel microbenchmark throughput by **`+18.8 %` / `+25.5 %` / `+37.7 %`** (`762 / 1358 / 1407 GFLOP/s`) and `llama-server --spec-type draft-mtp` decode from **`58.50 → 67.82 tok/s`** (`dev`) and **`53.94 → 62.87 tok/s`** (`heldout`, `+16.6 %`), with `KLD <= 2.18e-4` across `ub = 1, 2, 3, 4, 512`.

## Build (`sm_61`)

```bash
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DLLAMA_BUILD_SERVER=ON
cmake --build build --target llama-server llama-bench llama-perplexity -j
```

Full sealed evaluators, hardware telemetry, and Chatroom optimization logs: [`TheUnixRoot/AI-infra-study` (`b3_4_pq2_mtp_ncols24/`)](https://github.com/TheUnixRoot/AI-infra-study/tree/main/b3_4_pq2_mtp_ncols24).
