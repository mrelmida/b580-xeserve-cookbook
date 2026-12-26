# Recipe 05 — KV Cache Quantization & 3-Tier NVMe Prefix Caching

On **2× Intel Arc B580 (24 GB total VRAM, ~22.66 GiB usable after driver overhead)**, model weights take `15–17.5 GiB` — leaving roughly **5–7.5 GiB** total for KV cache, scratch buffers, and an optional DFlash-2 drafter. Getting **128K to 1,048,576 (1M) tokens** cleanly inside that envelope comes down to two `xe-serve` superpowers: **KV quantization** and **3-tier RAM+NVMe prefix caching**.

---

## 1. KV Cache Quantization Modes (`--kv-quant`)

Verified compression ratios from `xe-serve v0.18.0`:

| `--kv-quant` Mode | Compression vs. BF16 | Supported Models | Best Use Case on 2× B580 |
|---|---:|---|---|
| `bf16` | `1.0×` | All | Short contexts (≤32K) when VRAM is plentiful |
| **`int8`** | **`~2.0×`** | All | **Default for Qwen4 64K–128K** — virtually lossless quality |
| `k8v4` *(alias `asym`)* | `~2.6×` | Qwen4 MoE (single-GPU `--tp 1`, `--max-concurrent 1`, `--no-vision`) | K=`int8` / V=`manifold_4b` asymmetric (single 32 GB card 1M ctx — not for `TP=2`) |
| `manifold_5b` | `~3.1×` | Qwen4 MoE | Higher-precision long context (160K) |
| **`int4`** | **`~3.6×`** | Qwen4 MoE, **Muse Glimmer 1.5** | **Best for Muse Glimmer 1.5 256K–1M** (`0.62 GiB/GPU` @ 256K; `~1.95 GiB/GPU` @ 1M) |
| **`manifold_4b`** | **`~3.9×`** | Qwen4 MoE | **Best for Qwen4 160K×4 concurrent or 256K single** on 2× B580 |
| `manifold_3b` | `~5.1×` | Qwen4 MoE | Extreme context lengths when `manifold_4b` is tight |
| `manifold_s4d2b` / `manifold_2b` | `~7.5×` | Qwen4 MoE | Ultra-long retrieval-only contexts (noticeable precision tradeoff) |

---

## 2. Context Sizing Cheat Sheet (2× Intel Arc B580 12 GB)

| Model | Target Context | `--kv-quant` | `--max-concurrent` | DFlash-2 | Vision | `--vram-reserve-mb` | Approx. Peak VRAM / GPU |
|---|---:|---|---:|---|---|---:|---|
| **Qwen4-35B-A3B (`XeBit4.3`)** | **128K** (`131072`) | `int8` | 1 | `K=7` | `ram` | `512` | **`10.78 / 9.85 GiB`** |
| **Qwen4-35B-A3B (`XeBit4.3`)** | **64K** (`65536`) | `int8` | 1 | `K=7` | off | `512` | `~10.3 / 9.4 GiB` |
| **Qwen4-35B-A3B (`XeBit4.3`)** | **160K** (`163840`) | `manifold_4b` | 4 | off | `ram` | `512` | `~10.9 / 10.1 GiB` |
| **Qwen4-35B-A3B (`XeBit4.3`)** | **256K** (`262144`) | `manifold_4b` | 1 | off | off | `256` | `~11.0 / 10.2 GiB` |
| **Muse Glimmer 1.5 (`W4A8`)** | **256K** (`262144`) | `int4` | 1 | `K=5..15` | off | `512` | **`9.07 / 9.07 GiB`** |
| **Muse Glimmer 1.5 (`W4A8`)** | **1M** (`1048576`) | `int4` | 1 | `K=5..15` | off | `512` | **`~10.4 / 10.4 GiB`** |

> **Why `--vram-reserve-mb 512` (or `256`) matters:** `xe-serve` defaults to keeping `1024 MiB` reserved per GPU (`--vram-reserve-mb 1024`). On 12 GB cards, lowering reserve to **`512`** unlocks an extra `512 MiB/GPU` — exactly enough for `DFlash-2` + `128K int8` KV on Qwen4 without crashing into the driver ceiling.

---

## 3. Three-Tier KV Prefix Caching (VRAM → Host RAM → NVMe)

Coding agents (Claude Code, Codex, OpenCode, Cline, custom MCP loops) resend the **exact same 5K–40K system prompt + tool definitions + conversation prefix** on every single turn. Without prefix caching, your B580s waste 3–25 seconds re-prefilling identical tokens on every tool call.

`xe-serve` solves this with a **3-tier hierarchy**:

```text
Tier 1: GPU VRAM (active KV slot / unified paged KV pool)     -> ~0 ms hit
Tier 2: Host RAM (--prefix-cache-mb 1024..4096)               -> ~20–80 ms restore
Tier 3: NVMe SSD (--prefix-cache-nvme-dir + --prefix-cache-nvme-gb 32) -> persists across sessions & restarts!
```

### Recommended Flags for Agentic & Multi-Turn Workflows
```bash
--prefix-cache-mb 1024 \
--prefix-cache-nvme-dir /cache/nvme/xeserve-prefix \
--prefix-cache-nvme-gb 32 \
--prefix-cache-system-map 16
```

### Measured Impact on Dual Arc B580 (`xe-serve v0.18.0`)

| Model | Prompt Size | Cold TTFT | **Warm Prefix-Cache TTFT** | Speedup |
|---|---:|---:|---:|---:|
| **Qwen4-35B-A3B (`XeBit4.3 + DFlash-2`)** | **17,250 tokens** (`16K`) | `12.54 s` (`1,376 tok/s`) | **`0.33 s`** (`51,829 tok/s` eff.) | **`38×` faster** (Tier-2 RAM hit) |
| **Qwen4-35B-A3B (`XeBit4.3 + DFlash-2`)** | **34,621 tokens** (`32K+`) | `33.43 s` (`1,036 tok/s`) | **`0.49 s`** (`70,882 tok/s` eff.) | **`68×` faster** (Tier-2 RAM hit) |
| **Qwen4-35B-A3B (`XeBit4.3 + DFlash-2`)** | **35,200 tokens** (`32K`) | `~25.7 s` | **`2.67 s`** (`13,203 tok/s` eff.) | **`~10×` faster** (Tier-3 NVMe restore) |
| **Muse Glimmer 1.5 (`W4A8`)** | 15,937 tokens (`16K`) | `72.51 s` | `72.48 s` | Not yet active for `muse_glimmer` in `v0.18.0` |

### What `--prefix-cache-system-map 16` Does
Under heavy multi-session usage, ordinary LRU eviction can push out your coding agent's system prompt + tool schema whenever you switch chats. `--prefix-cache-system-map 16` **pins up to 16 distinct system-prompt KV snapshots** across RAM + NVMe so every new conversation starting with your agent harness skips system-prompt prefill instantly.

### Multi-Slot Unified Paged KV (`--kv-unified`)
When running `--max-concurrent 4` (e.g., Qwen4 `160K 4-Concurrent` with `manifold_4b`), `xe-serve` automatically enables its **hardware-MMU 2 MiB paged unified KV pool** across slots (`--kv-unified`), sharing total KV memory dynamically instead of rigidly chopping context into 4 tiny fixed slices.

---

## 4. NVMe Space Guardrail

A 32 GB prefix cache + 17.5 GiB Qwen4 + 9.54 GiB PLE + 15 GiB Glimmer 1.5 + drafters totals **~77 GiB**. Always leave **at least 25 GB free** on your NVMe root/cache partition (especially on Btrfs/ext4) so prefix cache writes and OS updates never stall or corrupt cached blocks. Cap `--prefix-cache-nvme-gb` to `16` or `32` depending on your drive size.
