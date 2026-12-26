# Dual Intel Arc B580 + `xe-serve` Cookbook

A practical, benchmark-backed field guide to running **30B–35B frontier open models** at **110–238 tokens/sec** on **2× Intel Arc B580 (24 GB total VRAM, 912 GB/s aggregate bandwidth)** using [`xe-serve`](https://github.com/SergiioB/xe-serve) (`v0.18.0`, native Intel Xe2 Level Zero).

Every command, VRAM budget, flag, and tokens/sec number in this repository was empirically measured on real dual Arc B580 hardware — including the **PCIe x1 vs. x8/x16 tuning traps**, **DFlash-2 vs. DSpark speculative decoding**, **NVMe PLE n-gram tables**, **KV cache quantization (`int8`, `manifold_4b`, `int4`)**, and **3-tier NVMe prefix caching**.

---

## Measured Dual Arc B580 Performance Summary

Tested with `ghcr.io/sergiiob/xe-serve:latest` (`v0.18.0`) on **2× Intel Arc B580 12 GB** (`TP=2`, `--tp-collective-dtype int8`, `XE_TP_NO_P2P=1`, `XE_UNCOMPRESSED=all`) with models staged on NVMe:

| Model & Recipe | Context & KV | Speculative Decoding | Short / Code tok/s | **`16K in / 16K out`** | **`32K in / 32K out`** | Peak VRAM (`arc0` / `arc1`) | Recipe |
|---|---|---|---:|---:|---:|---|---|
| **Qwen4-35B-A3B (`XeBit4.3`) + DFlash-2** | 128K `int8` | DFlash-2 (`K=7`) + PLE | **153.9 – 237.9** *(134.6–147.2 prose)* | **205.8 tok/s** *(12.5s cold / 1.4s warm TTFT)* | **186.8 tok/s** *(205.1 @ 73K/32K cold!)* | `10.78 / 9.85 GiB` *(Vision in RAM)* | [Recipe 02](recipes/02-qwen4-35b-a3b-dflash2.md) |
| **Qwen4-35B-A3B (`XeBit4.3`) Baseline** | 128K `int8` | PLE only (no drafter) | **111.9 – 128.7** | — | — | `10.87 / 10.03 GiB` | [Recipe 02](recipes/02-qwen4-35b-a3b-dflash2.md) |
| **Muse Glimmer 1.5 30B (`W4A8 QAT`) + DFlash-2** *(PCIe x1)* | 256K `int4` | DFlash-2 (`K=5`) | **51.6 – 69.4** *(up to 86.8)* | **50.5 tok/s** *(73.9s TTFT)* | **50.8 tok/s** *(148.1s TTFT, 24.2K out)* | `9.07 / 9.07 GiB` *(`--no-vision`)* | [Recipe 03](recipes/03-muse-glimmer-1.5-30b-w4a8.md) |
| **Muse Glimmer 1.5 30B (`W4A8 QAT`) + DFlash-2** *(PCIe x8/x16)* | 256K–1M `int4` | DFlash-2 (`K=11..15`) | **~120 – 165** *(scaled)* | **~100 – 130** *(scaled)* | **~100 – 130** *(scaled)* | `9.07 / 9.07 GiB` | [Recipe 03](recipes/03-muse-glimmer-1.5-30b-w4a8.md) |

> **Full raw benchmark log:** [`benchmarks/dual-b580-xe-serve-v0.18.0.jsonl`](benchmarks/dual-b580-xe-serve-v0.18.0.jsonl) (includes `4K/1K`, `16K` cold vs. warm prefix cache hit — `12.54s → 0.33s` TTFT on Qwen4 — `16K/16K`, `32K/32K`, `64K/1K`, and `73.5K/32.8K`).

> **Bonus note on DSpark vs. DFlash-2:** Qwen4-35B-A3B and Muse Glimmer 1.5 both use **DFlash-2** (`--dflash`) in `xe-serve`. **DSpark** (`--dspark` in `xe-serve` for Inkling-2 / DeepSeek-V4.1, and `--spec-type draft-dspark` in `llama.cpp` for MiniCPM5-15B-A2.5B) is a separate DeepSeek-style confidence-headed drafter architecture. [Recipe 04](recipes/04-speculative-decoding-dflash2-vs-dspark.md) explains both in detail so you never mix up flags or drafters.

---

## How Dual-B580 `xe-serve` Reaches 110–238 tok/s

```mermaid
flowchart LR
    subgraph Host["Host System (NVMe + RAM)"]
        NVMe["NVMe SSD\n• XeBit / W4A8 Weights\n• 9.54 GiB PLE N-gram Table\n• Tier-3 KV Prefix Cache (32 GB)"]
        RAM["Host RAM\n• PLE Table Cache\n• Qwen4 ViT Vision (0.83 GiB, 0 idle VRAM)\n• Tier-2 KV Prefix Cache (1 GB)\n• Pinned System-Prompt Bases"]
        NVMe <--> RAM
    end

    subgraph Engine["xe-serve v0.18.0 (Level Zero · TP=2 · int8 AllReduce)"]
        DFlash["DFlash-2 Block Drafter\nProposes K=5..15 tokens in 1 pass"]
        B0["Arc B580 #0 (12 GB · 456 GB/s)\nShard 0 + DFlash-2 + Tier-1 KV"]
        B1["Arc B580 #1 (12 GB · 456 GB/s)\nShard 1 + Tier-1 KV"]
        DFlash --> B0
        B0 <-->|"INT8 Collective\n(XE_TP_NO_P2P=1)"| B1
    end

    RAM --> B0
    RAM --> B1
```

Five ingredients stack together to push a pair of $250 cards past 110–238 tok/s:

1. **Tensor Parallelism (`--tp 2`) over Pipeline Parallelism (`--pp 2`):** `TP=2` aggregates **both** B580 memory buses (`456 × 2 = 912 GB/s`), nearly doubling decode speed over layer-split engines (`llama.cpp` Vulkan/SYCL only reads from one card's 456 GB/s at a time).
2. **`--tp-collective-dtype int8` + `XE_TP_NO_P2P=1`:** Halves PCIe AllReduce traffic across cards and routes collectives safely through host memory on consumer motherboards / narrow risers where direct PCIe P2P fails or corrupts outputs.
3. **Native Xe2 Quantization (`XeBit4.3` & QAT `W4A8`):** Mixed-precision bit-packed layouts (`XeBit3/4` routed experts + `W8A16` dense/shared/VNNI Hyper-Connections on Qwen4; Meta's QAT `fractional_q4` on Glimmer 1.5) run directly on Battlemage XMX/DPAS hardware instead of generic dequant loops.
4. **DFlash-2 Parallel Block Drafting (`--dflash`):** Proposes 5–15 tokens in a single lightweight forward pass using auxiliary target hidden states, then verifies the entire block in one parallel pass (`1.31×` to `2.13×` real speedup on Qwen4; up to `~3×` on dense Glimmer 1.5 on x8/x16 lanes).
5. **NVMe Staging + Zero-Idle-VRAM Offloads:** Putting weights, the `9.54 GiB` Qwen4 PLE n-gram table, and Tier-3 KV prefix caches on NVMe — while offloading Qwen4's `851.8 MiB` Vision encoder to RAM (`--vision-residency ram`) and disabling unused MTP heads (`--no-mtp`) — keeps **128K–256K+ context** cleanly inside 2× 12 GB VRAM.

---

## 5-Minute Quickstart (Qwen4-35B-A3B + DFlash-2 on 2× B580)

### 1. Check your Arc B580 DRM nodes & PCIe links

```bash
./scripts/check-b580-topology.sh
```

### 2. Download weights, PLE table, and DFlash-2 drafter to NVMe

```bash
MODELS_DIR=/path/to/nvme/llm-models ./scripts/download-models.sh qwen4
```

### 3. Launch `xe-serve` (128K `int8` KV · DFlash-2 `K=7` · Vision in RAM · NVMe Prefix Cache)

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

### 4. Benchmark your rig

```bash
python3 scripts/bench.py --url http://127.0.0.1:8000/v1 --model Qwen4-35B-A3B-XeBit4.3
```

---

## Cookbook Contents

### Recipes
1. **[Host, Intel Xe2 Drivers, Docker & PCIe Topology](recipes/01-host-and-docker-setup.md)** — ReBAR, `/dev/dri` passthrough, PCIe x1 vs. x8/x16 impact, `XE_TP_NO_P2P=1`, NVMe layout, and dual-B580 telemetry.
2. **[Qwen4-35B-A3B (`XeBit4.3` + `PLE` + `DFlash-2`)](recipes/02-qwen4-35b-a3b-dflash2.md)** — How `XeBit4.3`, the `9.54 GiB` PLE n-gram table, and `DFlash-2` work together to hit **128–238 tok/s** with 128K–256K context and active Vision.
3. **[Meta Muse Glimmer 1.5 30B (`W4A8 QAT` + `DFlash-2`)](recipes/03-muse-glimmer-1.5-30b-w4a8.md)** — Running a 30B dense model with 256K–1M context on 2× B580, why official QAT W4A8 wins, and our empirical `TP=2` vs. `PP=2` & `dflash-k` sweep (`K=5` on PCIe x1 vs. `K=11–15` on PCIe x8/x16).
4. **[Speculative Decoding Deep Dive: DFlash-2 vs. DSpark vs. MTP vs. Suffix Draft](recipes/04-speculative-decoding-dflash2-vs-dspark.md)** — Clear architectural breakdown of every speculative mode in `xe-serve` (and bonus MiniCPM5 + `DSpark-Q8_0` notes for mixed rigs).
5. **[KV Cache Quantization & 3-Tier NVMe Prefix Caching](recipes/05-kv-cache-and-prefix-caching.md)** — Choosing between `int8`, `manifold_4b`, `manifold_5b`, `int4`, and `k8v4`, plus pinning coding-agent system prompts across RAM + NVMe.
6. **[Troubleshooting, Pitfalls & Benchmarking](recipes/06-troubleshooting-and-benchmarks.md)** — Every real failure mode we hit (PCIe x1 AllReduce collapse, broken Docker symlinks, Glimmer Vision OOMs, `/dev/mei*` telemetry permissions) and how to fix each one.

### Ready-to-Use Docker Compose Stacks
- [`compose/.env.example`](compose/.env.example) — Shared paths & tuning variables
- [`compose/qwen4-dflash2.yml`](compose/qwen4-dflash2.yml) — Qwen4-35B-A3B `XeBit4.3` + `DFlash-2` (128K `int8` KV, Vision in RAM)
- [`compose/qwen4-128k-baseline.yml`](compose/qwen4-128k-baseline.yml) — Qwen4-35B-A3B `XeBit4.3` baseline (steady ~128 tok/s, no drafter)
- [`compose/glimmer15-w4a8-dflash2.yml`](compose/glimmer15-w4a8-dflash2.yml) — Meta Muse Glimmer 1.5 30B `W4A8` + `DFlash-2` (256K `int4` KV)

### Helper Scripts & Raw Data
- [`scripts/check-b580-topology.sh`](scripts/check-b580-topology.sh) — Detects Arc B580 PCIe link speed/width, ReBAR, DRM nodes, and recommends exact `DFLASH_K`
- [`scripts/download-models.sh`](scripts/download-models.sh) — Resumable `hf download` script for Qwen4 (`XeBit4.3` + `PLE` + `DFlash-2`) and Glimmer 1.5 (`INT4` + `assistant`)
- [`scripts/bench.py`](scripts/bench.py) — Zero-dependency OpenAI-API benchmark script (auto-calibrated `quick`, `prefix`, `long` [`4K/1K`, `16K/16K`, `32K/32K`, `64K/1K`], and `all` suites)
- [`benchmarks/dual-b580-xe-serve-v0.18.0.jsonl`](benchmarks/dual-b580-xe-serve-v0.18.0.jsonl) — Raw measured dual-B580 JSONL benchmark logs for Qwen4-35B-A3B and Muse Glimmer 1.5 30B

---

## Credits & Upstream Projects

- **Inference Engine:** [`SergiioB/xe-serve`](https://github.com/SergiioB/xe-serve) and [`SergiioB`'s Hugging Face XeBit collection](https://huggingface.co/SergiioB)
- **Models & Drafters:**
  - [`SergiioB/Qwen4-35B-A3B-XeBit4.3`](https://huggingface.co/SergiioB/Qwen4-35B-A3B-XeBit4.3) & [`SergiioB/Qwen4-35B-A3B-PLE`](https://huggingface.co/SergiioB/Qwen4-35B-A3B-PLE) (based on `Qwen/Qwen4-35B-A3B`)
  - [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
  - [`meta-models/Muse-Glimmer-1.5-30B-INT4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) & [`meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant)
  - [`openbmb/MiniCPM5-15B-A2.5B-GGUF`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF) & [`Qtensor/MiniCPM5-15B-A2.5B-qtensor-GGUF`](https://huggingface.co/Qtensor/MiniCPM5-15B-A2.5B-qtensor-GGUF) (for DSpark cross-comparison)
