# Recipe 04 — Speculative Decoding Deep Dive: DFlash-2 vs. DSpark vs. MTP vs. Suffix Draft

Speculative decoding is what turns a 45–115 tok/s local rig into a **140–238 tok/s** machine — **when matched to the right model architecture and hardware link**. Pick the wrong drafter, wrong `K`, or wrong MoE sparsity, and speculative decoding can actually make generation **slower**.

This guide breaks down every speculative mechanism supported by `xe-serve v0.18.0` (plus a real-world **DSpark** comparison on `llama.cpp` so you understand exactly when DFlash-2 vs. DSpark shines).

---

## 1. Quick Comparison Matrix

| Method | CLI Flag | Models That Use It | How It Works | Best Speedup | Main Gotcha |
|---|---|---|---|---|---|
| **DFlash-2** | `xe-serve`: `--dflash <dir> --dflash-k K` (or `--dflash2`) | **Qwen4-35B-A3B** (`K=7`), **Muse Glimmer 1.5 30B** (`K=5..15`), Qwen3.5/3.8, Gemma-4 | 5-layer parallel block-diffusion drafter conditioned on target intermediate hidden states; proposes `K` tokens in **1 single pass** | **1.3×–3.1×** (`238 tok/s` Qwen4 code; `120–165` Glimmer x8) | On PCIe x1 dense `TP=2`, high `K` saturates AllReduce -> drop `K` to `5` |
| **DSpark** | `xe-serve`: `--dspark N`<br>`llama.cpp`: `--spec-type draft-dspark` | `xe-serve`: **Inkling-2** (`1..7`), **DeepSeek-V4.1** (`0..15`)<br>`llama.cpp`: **MiniCPM5-15B-A2.5B** | DeepSeek-style lightweight drafter with a built-in confidence projection (`conf_proj`) for adaptive early exit (`p_min`) | **+40% to +75%** on math/reasoning/code (`192.7 tok/s` on MiniCPM5 math) | On high-expert-count MoEs (160 experts), low-confidence prose can slow down because verifying `K` tokens reads 3–5× more unique experts |
| **MTP** *(Multi-Token Prediction)* | `xe-serve`: `--mtp-k 1..7` / `--no-mtp` | Models shipped with native MTP heads (Qwen4, Qwen3.5/3.8) | Extra lightweight output heads baked into the base checkpoint | **~1.3×–1.6×** with zero external drafter download | Uses extra VRAM and conflicts with DFlash-2 -> always pass **`--no-mtp`** when using `--dflash` |
| **Suffix Draft** | `xe-serve`: `--suffix-draft 1..15` | General models (single-slot / non-dense-batch) | Zero-VRAM n-gram / suffix matching directly against prompt + generation history | Huge on refactoring, JSON, diffs, and repetitive edits | Zero benefit on brand-new creative prose |
| **PLE N-gram Table** | `xe-serve`: `--ngram-table <file.bin>` | **Qwen4-35B-A3B** (`ngram_lm4_row128.bin`, 9.54 GiB) | Per-Layer Embedding n-gram lookup table hosted in RAM/NVMe | Required architectural table for Qwen4-35B-A3B quality + speed | Must live on **NVMe** (or pinned in 32 GB RAM) — never HDD |

---

## 2. DFlash-2 vs. DSpark — Don't Mix Them Up!

Both names start with "D" and both are block-level speculative drafters, so it's very common to confuse them:

### How **DFlash-2** Works (Qwen4-35B-A3B & Muse Glimmer 1.5)
- Instead of running an autoregressive draft model `K` separate times (like traditional speculative decoding), DFlash-2 takes **target hidden states tapped from 5 internal layers** (e.g., layers `[19, 23, 27, 31, 35]` on Qwen4) and runs a **single 5-layer parallel block forward pass** to predict `K = block_size - 1` tokens at once.
- Target model then verifies all `K + 1` tokens in one parallel pass.
- In `xe-serve v0.18.0`, pass **`--dflash <drafter_dir> --dflash-k <K>`** (alias `--dflash-model`) and disable MTP via **`--no-mtp`**.
- **Rule of thumb for `--dflash-k`:**
  - Never exceed `block_size - 1` (`7` for Qwen4-35B-A3B; `15` for Muse Glimmer 1.5).
  - On **Qwen4-35B-A3B** (sparse 3B active MoE), `K=7` hits **`237.9 tok/s`** on Python code and **`147.2 tok/s`** on prose even over narrow PCIe links.
  - On **Muse Glimmer 1.5** (dense 30B, 52 layers = 104 AllReduces/step), match `K` to your PCIe link width:
    - PCIe x8 / x16 -> `K=11` to `15`
    - PCIe x4 -> `K=7`
    - PCIe x1 -> `K=5` (or `K=3` for prose-heavy chat)

### How **DSpark** Works (`xe-serve --dspark` & `llama.cpp --spec-type draft-dspark`)
- **DSpark** (based on DeepSeek's DSpark architecture) is a lightweight ~0.43B draft model that includes a **learned confidence head (`conf_proj`)** predicting whether each drafted token will be accepted by the target model.
- **In `xe-serve v0.18.0`:** used natively via `--dspark N` for **Inkling-2** (`N = 1..7`) and **DeepSeek-V4.1** (`N = 0..15`). *(Qwen4 and Glimmer 1.5 use `--dflash`, NOT `--dspark`!)*
- **In `llama.cpp` (`b13681+`):** used via `--spec-type draft-dspark` for **MiniCPM5-15B-A2.5B** (paired with `Qtensor`'s quantized **`DSpark-Q8_0.gguf`**, `439 MiB`, which keeps `conf_proj.weight` in lossless BF16 while halving VRAM & drafter bandwidth vs. OpenBMB's `823 MiB` BF16 drafter).

---

## 3. Why MoE Sparsity Changes Speculative Speedup (Important Physics!)

A critical insight that catches almost everyone off guard when tuning MoE models:

- **Dense models (like Muse Glimmer 1.5 30B):** Verifying `K + 1` tokens reads the **exact same weights once** as generating 1 token (until compute-bound). That's why dense models get massive **2.5×–3.1×** real speedups from DFlash-2 on fast PCIe links!
- **Moderate-expert MoEs (like Qwen4-35B-A3B):** Only a modest number of extra routed experts are activated across `K=7` tokens, so DFlash-2 delivers **1.31×** (prose) to **2.13×** (code) real speedup — a clear win across all domains.
- **Extreme-sparsity MoEs (like MiniCPM5-15B-A2.5B — 160 routed experts, 16 active/token):**
  - Verifying 8 tokens (`1 + 7`) activates `160 × (1 - (144/160)^8) ≈ 91` unique experts per layer — **5.7× more expert weight reads** than 1-token decode!
  - On our companion RTX 3060 (360 GB/s) running `MiniCPM5-15B-A2.5B-Q4_K_M` + `DSpark-Q8_0` (`--spec-draft-p-min 0.80`):
    - **Math / Chain-of-Thought** (high acceptance, mean len `~5.5`): rocketed from `136 tok/s` -> **`192.7 tok/s`** (`+41%`)!
    - **Code**: `138.3 tok/s` (`+1.5%`)
    - **Open-ended Prose** (lower acceptance): dropped to **`95.7 tok/s`** (`-30%`) because reading 5× more experts for only ~2 accepted tokens is a net bandwidth loss!
  - **Lesson:** For high-acceptance math/code workloads on ultra-sparse MoEs, use DSpark with a high confidence cutoff (`--spec-draft-p-min 0.80`) and quantized `DSpark-Q8_0`; for general prose or long context, solo decode (especially with unquantized `f16` KV cache on CUDA) is faster and more predictable.

---

## 4. Practical Tuning Checklist

1. **Always benchmark at realistic sampling (`temp=0.6–1.0`, `top_p=0.95`), not just greedy `temp=0.0`:** Greedy decoding inflates acceptance rates artificially; real chat/coding acceptance is what matters.
2. **Disable MTP (`--no-mtp`) whenever DFlash-2 is active:** Saves VRAM and avoids wasted overhead.
3. **Never run `PP=2` with `--dflash` on dual B580:** Always use `--tp 2 --tp-collective-dtype int8` + `XE_TP_NO_P2P=1`.
4. **Sweep `--dflash-k` on your actual PCIe bus:** Test `K=5, 7` (and `11, 15` for Glimmer 1.5) using `scripts/bench.py` on both code and prose prompts — pick the highest geometric mean.
