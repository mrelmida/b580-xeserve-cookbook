# Recipe 02 — Qwen4-35B-A3B (`XeBit4.3` + `PLE` + `DFlash-2`) · Reaching 128–238 tok/s

**Qwen4-35B-A3B** is the speed-and-intelligence flagship on dual Intel Arc B580s. Because it is a **35B-total / 3B-active Mixture-of-Experts (MoE)** model with native multimodal vision, sharding it across two B580s (`TP=2`, 912 GB/s aggregate bandwidth) with `XeBit4.3`, the `9.54 GiB` PLE n-gram table, and `DFlash-2` delivers **147–238 tok/s** with **128K `int8` context** and **Vision still usable** — all inside 24 GB of VRAM.

---

## 1. How the Stack Works Under the Hood

### `XeBit4.3` Mixed-Precision Quantization (`SergiioB/Qwen4-35B-A3B-XeBit4.3`)
Unlike uniform 4-bit GGUFs that crush sensitive dense tensors and routers, `XeBit4.3` (`4.29 bpw` effective across 35.04B decoder parameters) allocates precision by role specifically for Intel Xe2 XMX/VNNI hardware:
- **Dense attention + shared expert:** `W8A16` INT8
- **Routed MoE `gate_up`:** `XeBit3`
- **Routed MoE `down_proj`:** `XeBit4`
- **Hyper-Connections & `lm_head`:** Lossless `W8A16` VNNI / per-row `W8A16`
- **GPU weight footprint:** `16.24 GiB` total (`~8.16 GiB` per B580 at `TP=2`)
- **Bundled Vision tower (`qwen4_vision.safetensors`):** `851.8 MiB` BF16

### PLE N-gram Table (`SergiioB/Qwen4-35B-A3B-PLE`)
- Single file: `ngram_lm4_row128.bin` (**`9.54 GiB`**).
- Stored on NVMe and cached in host RAM (`--ngram-residency auto` pins it in RAM if you have 32 GB+, or use `--ngram-residency nvme --ngram-cache-mb 2048` on 16 GB RAM hosts).
- **Important:** Do **not** put `ngram_lm4_row128.bin` on a spinning HDD or slow SATA drive if using `nvme`/`mmap` residency.

### DFlash-2 Parallel Block Drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`)
- **Size:** `754 MiB` BF16 (`395M` parameters across 5 causal GQA layers, 16Q / 2KV heads, sliding window `2,048`, max context `1M`).
- **Taps auxiliary target hidden states** from layers `[19, 23, 27, 31, 35]`.
- **Block width:** `block_size = 8` (1 anchor + up to **`--dflash-k 7`** parallel proposals per step).
- **VRAM footprint:** `~0.93 GiB` on GPU 0 (including draft KV + scratch).
- Always pair `--dflash` with **`--no-mtp`** so the built-in MTP heads don't waste VRAM or conflict with DFlash-2.

### Zero-Idle-VRAM Vision (`--vision-residency ram`)
On 2× 12 GB cards, keeping the `851.8 MiB` BF16 Vision encoder permanently in GPU 0's VRAM steals nearly 1 GiB from your KV cache + DFlash-2 headroom. Setting `--vision-residency ram`:
- Keeps the Vision weights in host RAM (**`0 MiB` idle VRAM**).
- Stages one layer group at a time through a `58.5 MiB` VRAM arena only when a request actually contains an image, then immediately releases it.
- Gives you **both** full 128K `int8` context + DFlash-2 **and** working image inputs on 2× B580.

---

## 2. Download the Assets to NVMe

```bash
MODELS_DIR=/path/to/nvme/llm-models ./scripts/download-models.sh qwen4
```

Or manually via the `hf` CLI:
```bash
hf download SergiioB/Qwen4-35B-A3B-XeBit4.3 \
  --local-dir /path/to/nvme/llm-models/xeserve/Qwen4-35B-A3B-XeBit4.3

hf download SergiioB/Qwen4-35B-A3B-PLE ngram_lm4_row128.bin \
  --local-dir /path/to/nvme/llm-models/xeserve/Qwen4-35B-A3B-PLE

hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --local-dir /path/to/nvme/llm-models/drafters/dflash2
```

---

## 3. Verified Dual-B580 Benchmarks

Measured on **2× Intel Arc B580 12 GB** (`xe-serve v0.18.0`, `--tp 2`, `--tp-collective-dtype int8`, `XE_TP_NO_P2P=1`, `XE_UNCOMPRESSED=all`, 128K `int8` KV, NVMe PLE + prefix cache):

| Workload | Baseline (`XeBit4.3` + PLE, no drafter) | **+ DFlash-2 (`K=7`)** | Speedup & Acceptance |
|---|---:|---:|---|
| **Python Code** (256 tok) | 111.9 tok/s | **237.9 tok/s** | **2.13×** · 68.8% accept (avg len **4.47×**) |
| **Go Middleware + Tests** (512 tok) | ~112.0 tok/s | **200.8 tok/s** | **~1.79×** · 58.9% accept (avg len **3.45×**) |
| **Long Prompt Coding** (3,559 in / 1,024 out) | — | **147.0 tok/s** *(1,074 pp)* | TTFT `3.31 s` |
| **Technical Prose / Explanation** (256 tok) | 112.7 tok/s | **147.2 tok/s** | **1.31×** · 40.5% accept (avg len **2.28×**) |
| **Short Chat Baseline** (123 in / 128 out) | **128.0 – 128.7 tok/s** *(1,139 pp)* | 99.1 – 147+ tok/s | TTFT `108 ms` (solo) |

### Long-Context & Long-Output Stress Matrix (`DFlash-2 K=7`, `128K int8 KV`, `temp=0.6`)

Every long-output run below used `ignore_eos=true` (with `--no-repetition-guard --max-generation-seconds 0` during synthetic stress runs) so we measure sustained decode throughput across the full 16K–32K generation span:

| Benchmark Variation | Prompt Tokens | Output Tokens | TTFT | Prefill tok/s | **Sustained Decode** | Total Time | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **`4K in / 1K out`** *(cold)* | 4,227 | 1,024 | `3.02 s` | **1,398.5** | **164.5 tok/s** | `9.2 s` | Typical medium agent step |
| **`16K` Prefix Cache — Cold** | 17,250 | 256 | `12.54 s` | **1,375.7** | **191.1 tok/s** | `13.9 s` | Writes Tier-2 RAM + Tier-3 NVMe |
| **`16K` Prefix Cache — Warm Hit** | 17,239 | 256 | **`0.33 s`** | **51,829** *(eff.)* | **164.0 tok/s** | `1.9 s` | **`38×` faster TTFT!** |
| **`16K in / 16K out`** *(warm Tier-3 NVMe prefix)* | 17,505 | **16,384** | `1.37 s` *(~12.7s cold)* | 12,821 *(eff.)* | **205.8 tok/s** | `81.0 s` | 33.9K total sequence depth |
| **`32K in / 32K out`** *(warm Tier-3 NVMe prefix)* | 35,200 | **32,768** | `2.67 s` *(~25.7s cold)* | 13,203 *(eff.)* | **186.8 tok/s** | `178.1 s` | 68.0K total sequence depth |
| **`36.6K in / 16K out`** *(100% cold)* | 36,587 | **16,384** | `26.76 s` | **1,367.3** | **190.6 tok/s** | `112.7 s` | 53.0K total sequence depth |
| **`64K in / 1K out`** *(100% cold)* | 70,636 | 1,024 | `51.66 s` | **1,367.4** | **177.6 tok/s** | `57.4 s` | Flat decode even at 71K depth! |
| **`73.5K in / 32K out`** *(100% cold extreme)* | 73,516 | **32,768** | `53.84 s` | **1,365.3** | **205.1 tok/s** | `213.6 s` | **106,284 total tokens in one turn** |

**Key takeaway:** Qwen4-35B-A3B holds a **rock-flat `~1,365–1,398 tok/s` cold prefill** AND **`177–206 tok/s` sustained decode** all the way past **100K total context** on dual Arc B580s, and its 3-tier RAM/NVMe prefix cache cuts repeated 16K–35K prompt TTFT by **10×–38×**.

### Measured Memory Footprint (`DFlash-2 Fast · 128K` Profile)
- **`arc0` (GPU 0):** **`10.78 / 11.33 GiB`** (`8.16` weights + `0.71` 128K `int8` KV + `0.48` scratch + `0.93` DFlash-2 + `0.50` reserve)
- **`arc1` (GPU 1):** **`9.85 / 11.33 GiB`**
- **Host RAM:** **`~11.4–19.7 GiB`** (`9.54 GiB` PLE table pinned + `0.83 GiB` Vision weights + `1.00 GiB` Tier-2 prefix cache + buffers)

---

## 4. Ready-to-Run Profiles

### Profile A — `DFlash-2 Fast · 128K` (Recommended Daily Driver · 147–238 tok/s)
Full 128K lossless `int8` KV, DFlash-2 `K=7`, Vision active via RAM, 3-tier NVMe prefix cache, 16 pinned system-prompt bases:

```bash
docker run -d --name xeserve-qwen4-dflash2 \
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
  --model /models/fast/xeserve/Qwen4-35B-A3B-XeBit4.3 \
  --host 0.0.0.0 --port 8000 \
  --tp 2 --tp-collective-dtype int8 \
  --max-seq 131072 --kv-quant int8 --max-concurrent 1 \
  --no-mtp \
  --vision-residency ram \
  --dflash /models/fast/drafters/dflash2 --dflash-k 7 \
  --ngram-table /models/fast/xeserve/Qwen4-35B-A3B-PLE/ngram_lm4_row128.bin \
  --ngram-residency auto \
  --vram-reserve-mb 512 \
  --prefix-cache-mb 1024 \
  --prefix-cache-nvme-dir /cache/nvme/xeserve-prefix \
  --prefix-cache-nvme-gb 32 \
  --prefix-cache-system-map 16
```

### Profile B — `DFlash-2 Max Headroom · 64K` (Text-Only Coding Agent)
Same flags as Profile A, but swap `--max-seq 65536` and `--no-vision` (instead of `--vision-residency ram`) if you never send images and want extra VRAM safety margin + lower host RAM usage (`-0.83 GiB` RAM).

### Profile C — `128K Lossless Baseline` (No Drafter · Steady ~128 tok/s)
Remove `--dflash` and `--dflash-k`. Gives `108 ms` TTFT and rock-steady `128 tok/s` even on ultra-short 1-sentence replies or high-temperature creative writing where speculative drafting adds little benefit.

### Profile D — `160K 4-Concurrent` or `256K Single` (`manifold_4b` KV)
For multi-agent parallel tool calls or 256K repositories:
- **160K × 4 concurrent:** `--max-seq 163840 --kv-quant manifold_4b --max-concurrent 4 --no-mtp` (no DFlash)
- **256K × 1 concurrent:** `--max-seq 262144 --kv-quant manifold_4b --max-concurrent 1 --no-mtp --vram-reserve-mb 256`

*(See [`compose/qwen4-dflash2.yml`](../compose/qwen4-dflash2.yml) and [`compose/qwen4-128k-baseline.yml`](../compose/qwen4-128k-baseline.yml) for ready-to-run Compose files.)*
