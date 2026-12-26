# Recipe 03 — Meta Muse Glimmer 1.5 30B (`W4A8 QAT` + `DFlash-2`)

**Meta Muse Glimmer 1.5 30B** is a **dense ~27.8B text + 1.8B vision** model engineered specifically for coding, concise tool use, and **1M-token context**. Because it is dense rather than MoE, every single parameter is read on every forward step — which makes **Tensor Parallelism (`TP=2`)**, **official QAT W4A8**, and **PCIe-aware `dflash-k` tuning** completely decisive for speed on dual Arc B580s.

---

## 1. Architecture & Why Official QAT `W4A8` Wins on 2× B580

| Property | Detail |
|---|---|
| **Base Checkpoint** | [`meta-models/Muse-Glimmer-1.5-30B-INT4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) (`15.0 GiB` on disk) |
| **DFlash-2 Drafter** | [`meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant) (`1.63 GiB`, 5 layers, `block_size=16`, max `K=15`) |
| **Quantization** | Official Meta **Quantization-Aware Trained (QAT) W4A8** (`fractional_q4`, packed, `group_size=256`) |
| **Layer Structure** | **52 dense layers**: **39 local sliding-window (SWA-2048)** + only **13 global GQA (32Q / 2KV)** layers |
| **Max Context** | **1,048,576 tokens (1M)** |
| **KV Cache Cost (`int4`)** | **256K context = only `0.62 GiB / GPU`** · **1M context = only `~1.95 GiB / GPU`** (`~3.9 GiB` total!) |

### Why Choose Official QAT W4A8 Over 5-bit EXL3 / GGUF?
1. **Quality + Speed together:** Meta trained Glimmer 1.5 directly with QAT for INT4/W4A8, preserving ~99.9% of BF16 coding/agent accuracy while using only `~15 GiB` total weights (`8.45 GiB/GPU` including the DFlash-2 assistant).
2. **Leaves room for DFlash-2 + 256K–1M context:** A 5-bit EXL3 checkpoint (~20.2 GiB) leaves no VRAM for the `1.63 GiB` DFlash-2 assistant, cutting your throughput by ~2×–3× for practically zero quality gain.
3. **`TP=2` doubles effective bandwidth:** Unlike layer-split `llama.cpp` (which only reads one B580's 456 GB/s at a time -> ~24 tok/s serial), `xe-serve --tp 2` stripes every dense matrix across both cards (912 GB/s aggregate).

---

## 2. Download the Model & Assistant to NVMe

```bash
MODELS_DIR=/path/to/nvme/llm-models ./scripts/download-models.sh glimmer15
```

Or directly via `hf`:
```bash
hf download meta-models/Muse-Glimmer-1.5-30B-INT4 \
  --local-dir /path/to/nvme/llm-models/xeserve/Muse-Glimmer-1.5-30B-INT4

hf download meta-models/Muse-Glimmer-1.5-30B-INT4-assistant \
  --local-dir /path/to/nvme/llm-models/drafters/Muse-Glimmer-1.5-30B-INT4-assistant
```

---

## 3. CRITICAL FINDING: PCIe Link Width Dictates `--dflash-k`!

Unlike Qwen4 (3B active MoE), Glimmer 1.5 runs **52 dense layers = 104 `TP=2` AllReduces per verification pass**. Every extra speculative draft token increases the AllReduce payload linearly (`batch = K + 1`).

### On Full-Width PCIe Slots (PCIe 4.0 x8/x8 or x16/x8)
- `TP=2` baseline (no drafter): **~42–52 tok/s**
- `TP=2 + DFlash-2` (**`--dflash-k 11` to `15`**): **~115–145 tok/s** (peaks **~155–165 tok/s** on code/JSON; ~95–115 tok/s on prose).
  *(Reference scaling: `xe-serve v0.18` on 2× Arc Pro B70 [1,216 GB/s] hits `186.5 tok/s`; 2× B580 has 75% of that memory bandwidth [912 GB/s] and 62.5% of the Xe2 compute cores [20 vs. 32/card].)*

### On Narrow PCIe Links (PCIe x1 Risers / Chipset x1 Slots)
If your B580s run on **PCIe x1 links** (`8.0 GT/s x1` under load), the default **`--dflash-k 15` collapses to 31.3 tok/s** because 104 AllReduces of 16 tokens saturate the x1 link!

Here is our **complete empirical `TP=2` vs. `PP=2` and `K` sweep** measured on 2× B580 over PCIe x1 (`256K int4 KV`, `T=1.0, P=0.95, K=64`):

| Configuration (2× B580 on PCIe x1, 256K `int4` KV) | Code tok/s | Prose tok/s | Avg Decode | TTFT | DFlash Acceptance |
|---|---:|---:|---:|---:|---:|
| **`TP=2 + DFlash-2 K=5`** *(PCIe x1 sweet spot)* | **62.5 – 69.4** *(up to 86.8)* | **49.7** | **57.5** | **883 ms** | **44.9%** |
| `TP=2 + DFlash-2 K=3` | 61.5 | **54.8** | **57.6** | **871 ms** | **57.3%** |
| `TP=2 + DFlash-2 K=4` | 66.9 | 49.6 | 56.7 | 876 ms | 47.6% |
| `PP=2` Serial (no DFlash) | 57.1 | 56.1 | 49.5 | 1,636 ms | — |
| `TP=2 + DFlash-2 K=7` | 49.3 | 40.1 | 44.2 | 892 ms | 27.1% |
| `TP=2` Serial (no DFlash) | 38.1 | 38.1 | 37.8 | 884 ms | — |
| `TP=2 + DFlash-2 K=15` *(default — avoid on x1!)* | 40.5 | 27.7 | 31.3 | 940 ms | 14.9% |
| `PP=2 + DFlash-2` (`K=7/11/15`) | 35–37 | 38 | 27.5 | ~5,000 ms | 1.4–2.7% |

**Two crucial takeaways from that table:**
1. **Lowering `--dflash-k` from `15` → `5` nearly doubled real throughput on PCIe x1** (`31.3` → `57.5` avg / `69.4` code, peaking up to `86.8 tok/s` on structured benchmarks).
2. **Never combine `--pp 2` with `--dflash` on Glimmer 1.5:** Pipeline Parallelism only places the DFlash-2 assistant on GPU 1 (`layers 29..52`), causing acceptance to collapse to `1.4–2.7%` and TTFT to spike to ~5 seconds.

> Run `./scripts/check-b580-topology.sh` — it inspects your real PCIe link width and prints the exact `--dflash-k` to use (`5` for x1, `7` for x4, `11`–`15` for x8/x16).

### Long-Context & Long-Output Stress Matrix (`TP=2 + DFlash-2 K=5`, `256K int4 KV`, PCIe x1, `temp=0.6`)

| Benchmark Variation | Prompt Tokens | Output Tokens | TTFT | Prefill tok/s | **Sustained Decode** | Total Time | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Short Code (512 out) | 174 | 512 | `0.94 s` | 185.3 | **51.6 tok/s** *(62.5–69.4 focused)* | `10.8 s` | PCIe x1 (`K=5`) |
| Short Prose (512 out) | 165 | 512 | `0.90 s` | 183.5 | **38.6 – 49.7 tok/s** | `14.1 s` | PCIe x1 (`K=5`) |
| **`4K in / 1K out`** | 4,112 | 1,024 | `18.89 s` | **217.7** | **67.3 tok/s** | `34.1 s` | Cold prefill |
| **`16K` Prefix — Cold** | 15,937 | 256 | `72.51 s` | **219.8** | **69.1 tok/s** | `76.2 s` | Dense 30B on PCIe x1 |
| **`16K` Prefix — Warm** | 15,931 | 256 | `72.48 s` | **219.8** | **58.8 tok/s** | `76.8 s` | `xe-serve v0.18.0`: prefix cache not yet active for `muse_glimmer` |
| **`16K in / 16K out`** | 16,235 | **16,384** | `73.85 s` | **219.8** | **50.5 tok/s** | `398.1 s` | 32.6K total context, steady ~50 tok/s throughout |
| **`32K in / 32K out`** *(EOS @ 24.2K)* | 32,355 | **24,241** | `148.15 s` | **218.4** | **50.8 tok/s** | `625.0 s` | 56.6K total context — **zero decode slowdown vs. 16K!** |
| **`64K in / 1K out`** | 64,889 | 1,024 | `302.27 s` | **214.7** | **40.6 tok/s** | `327.5 s` | 65.9K total context on `int4` KV |

**Two important real-world takeaways for Glimmer 1.5:**
1. **Zero decode cliff from 16K to 56K context (`50.5` → `50.8 tok/s`):** Because 39 of its 52 layers use local 2K sliding-window attention and only 13 layers are global, sustained decode stays practically flat as context grows.
2. **Prefix caching (`v0.18.0`):** Unlike Qwen4 (`12.54s → 0.33s` warm hit), `muse_glimmer`'s hybrid SWA+global KV cache does not yet engage `xe-serve`'s host/NVMe prefix cache in `v0.18.0`, so multi-turn 16K+ agent loops pay cold prefill every turn (`~219 tok/s` on PCIe x1; much faster on PCIe x8/x16). For heavy multi-turn tool-calling agents over PCIe x1, Qwen4-35B-A3B is dramatically snappier.

---

## 4. VRAM Budget & The Vision Encoder Gotcha

- **With `--no-vision` (Recommended for coding/agents):**
  - `arc0`: **`9.07 / 11.33 GiB`** (`8.45 GiB` weights + DFlash-2 + `0.62 GiB` 256K `int4` KV)
  - `arc1`: **`9.07 / 11.33 GiB`**
  - **`2.26 GiB` free headroom per card** — rock-solid even during multi-step tool-calling sessions.
- **With Vision enabled (`1.57 GiB` 50-layer Vision tower on GPU 0):**
  - Unlike Qwen4, Glimmer 1.5 does not use `--vision-residency ram`. Keeping the `1.57 GiB` Vision tower on GPU 0 at 256K context pushed GPU 0 ~30 MiB over `11.33 GiB` during long tool-calling prompts.
  - **If you need Vision on Glimmer 1.5:** remove `--no-vision`, lower `--max-seq` to `65536` or `131072`, and set `--vram-reserve-mb 256`.

---

## 5. Ready-to-Run Profiles

### Profile A — `Glimmer 1.5 · 256K + DFlash-2` (Recommended)
Set `DFLASH_K=5` on PCIe x1 risers, `7` on x4, or `11`–`15` on PCIe x8/x16:

```bash
DFLASH_K=5   # Change to 11 or 15 if your B580s are in PCIe x8/x16 slots

docker run -d --name xeserve-glimmer15 \
  --restart unless-stopped \
  -p 8000:8000 \
  --device /dev/dri:/dev/dri \
  --ulimit memlock=-1:-1 \
  -v /path/to/nvme/llm-models:/models/fast:rw \
  -v /path/to/nvme/cache:/cache/nvme:rw \
  -e XE_UNCOMPRESSED=all \
  -e XE_TP_NO_P2P=1 \
  ghcr.io/sergiiob/xe-serve:latest \
  serve \
  --model /models/fast/xeserve/Muse-Glimmer-1.5-30B-INT4 \
  --host 0.0.0.0 --port 8000 \
  --tp 2 --tp-collective-dtype int8 \
  --max-seq 262144 --kv-quant int4 --max-concurrent 1 \
  --no-vision \
  --dflash /models/fast/drafters/Muse-Glimmer-1.5-30B-INT4-assistant \
  --dflash-k "${DFLASH_K}" \
  --vram-reserve-mb 512 \
  --prefix-cache-mb 1024
```

### Profile B — `Glimmer 1.5 · 1M Context + DFlash-2`
Thanks to the 3:1 sliding-window architecture (only 13 global layers), **full 1,048,576-token context** fits cleanly on 2× Arc B580 (~3.9 GiB total `int4` KV = ~1.95 GiB/GPU -> `~10.4 GiB / 11.33 GiB` per card):

Just change `--max-seq 262144` to **`--max-seq 1048576`** in Profile A (keep `--no-vision` and `--kv-quant int4`).

*(See [`compose/glimmer15-w4a8-dflash2.yml`](../compose/glimmer15-w4a8-dflash2.yml) for the Docker Compose version.)*
