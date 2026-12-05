# Strata `w24` Wide-Window Patch (`-DSTRATA_WINDOW_MAX_T=24` + `NTILES=3`)

Minimal 27-line / 5-file patch against [`alesha-pro/Strata`](https://github.com/alesha-pro/Strata) (`qwen4-opt`, commit `a8f4598`) that extends the CUDA batch/verify window from `16` (`2×16 = 32` pipelined slots) to **`24` (`2×24 = 48` pipelined slots)** on Ada SM89 (`2× RTX 4060 Ti 16GB`).

## What It Changes
1. **`engine/CMakeLists.txt` & `engine/include/strata/kernels/window_limits.hpp`:** Allows `-DSTRATA_WINDOW_MAX_T=24`. Fits inside the existing 256-thread `resident_plan_kernel` without rewriting the router (`24 × 10 = 240 <= 256` active expert-token lanes).
2. **`engine/src/kernels/cuda/dense_i8_tc.cu`:** Instantiates single-pass INT8 Tensor Core `dense_i8_tc_decode_ksplit_kernel<GT, 3>` (`NTILES=3`) for `T=17..24`.
3. **`engine/src/kernels/cuda/native_bf16.cu` & `engine/src/kernels/cuda/native_mmvq.cu`:** Safely chunks fallback GEMV / MMVQ kernels in slices of 16 when `ncols > 16` and guards packed `q8`/`q6` paths to `<= 16`.

## Build & Verify
```bash
cd /path/to/strata-qwen4
git apply /path/to/inference-recipes/models/qwen4/patches/strata-w24/strata-w24-ntiles3.patch

cmake -B build-w24 -S engine -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_WINDOW_MAX_T=24 \
  -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DCUDAToolkit_ROOT=/usr/local/cuda \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build-w24 --target strata -j
```

## Verified Results (`2× RTX 4060 Ti 16GB`, `profile-strata-w24-batch48.env`)
- `10,240 / 10,240` (100%) MoE experts resident in VRAM (`393,216` total `Q4_0` KV tokens across `48 × 8,192` slots, `1,031 / 662 MiB` free VRAM).
- **`c=32`:** `397.20 tok/s` E2E / **`585.56 tok/s` PEAK** (**`+63.1%`** over vanilla Strata `w8`'s `359.1 tok/s`, **`+4.5%`** over stock `build-w16`'s `560.1 tok/s`).
- **`c=48`:** **`407.48 tok/s` E2E / `584.56 tok/s` PEAK** (`48/48` OK, `0` OOM, coherent code).

## Fork Branches Ready for Upstream PRs (`namastex888/Strata`)
All three atomic improvements are available cleanly on [`namastex888/Strata`](https://github.com/namastex888/Strata) against **both** official `Niko1221/Strata` (`v0.2.28` `main`) and `alesha-pro/Strata` (`qwen4-opt`):
- **Against official `Niko1221/Strata` `main` (`v0.2.28` @ `f60fcb3`):**
  1. [`official-fix/evict-deferred-batch-graphs`](https://github.com/namastex888/Strata/compare/official-main...official-fix/evict-deferred-batch-graphs): Fixes the `save_bm_` / `dcommit_bm_` CUDA graph leak in `Verifier::evict_batch_graph()` (`verify.cpp:5806`).
  2. [`official-feat/v0228-w24-wide-piped-mtp`](https://github.com/namastex888/Strata/compare/official-main...official-feat/v0228-w24-wide-piped-mtp): Combined leak fix + `w24` (`NTILES=3`, hitting **`435.75 tok/s` E2E @ `c=32`** (`+9.7%` over `a8f4598`) and **`427.53 tok/s` E2E @ `c=48`**!) + wide `STRATA_PIPED_MTP`.
- **Against `alesha-pro/Strata` (`qwen4-opt` @ `a8f4598`):**
  1. [`fix/evict-deferred-batch-graphs`](https://github.com/namastex888/Strata/compare/qwen4-opt...fix/evict-deferred-batch-graphs)
  2. [`feat/window-max-t-24`](https://github.com/namastex888/Strata/compare/qwen4-opt...feat/window-max-t-24) (`585.56 tok/s` peak)
  3. [`feat/w24-wide-piped-mtp`](https://github.com/namastex888/Strata/compare/qwen4-opt...feat/w24-wide-piped-mtp) (`66.3 tok/s/stream` @ `c=4`, `353.0 tok/s` @ `c=8` `t=1.0`, `429.1 tok/s` @ `c=16` `t=0.0`).
