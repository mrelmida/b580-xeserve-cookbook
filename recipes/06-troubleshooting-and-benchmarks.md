# Recipe 06 — Troubleshooting, Real-World Pitfalls & Benchmarking

Every issue listed here was encountered and solved on a real Linux dual Arc B580 server running Docker + `xe-serve v0.18.0`.

---

## 1. Common Pitfalls & Exact Fixes

### Pitfall 1: Muse Glimmer 1.5 Runs at Only ~31 tok/s With DFlash-2
- **Symptom:** `TP=2 + --dflash` on Glimmer 1.5 gives `~31 tok/s` (slower than serial `PP=2` at `~50 tok/s`!) and acceptance looks weirdly low (~15%).
- **Root Cause:** Your Arc B580s are running on **PCIe x1** (or x2/chipset) links. Glimmer 1.5's 52 dense layers execute 104 `TP=2` AllReduces per verification step, and default `--dflash-k 15` (16-token verify batch) bottlenecks the narrow PCIe link.
- **Fix:** Check link width with `./scripts/check-b580-topology.sh`. On PCIe x1, set **`--dflash-k 5`** (jumps straight from `31.3` -> **`62.5–69.4 tok/s`** code / `57.5 tok/s` avg). On PCIe x4, use `K=7`. Only use `K=11..15` on PCIe x8/x16!

### Pitfall 2: Combining `--pp 2` With `--dflash` Gives Terrible Acceptance (`1–3%`)
- **Symptom:** Switching Glimmer 1.5 to `--pp 2` with `--dflash` results in ~5s TTFT and `1.4–2.7%` acceptance (~27.5 tok/s).
- **Root Cause:** Pipeline parallelism places the DFlash-2 drafter only on GPU 1 (`layers 29..52`), breaking alignment with early tap layers.
- **Fix:** Always use **`--tp 2 --tp-collective-dtype int8`** with `XE_TP_NO_P2P=1` whenever DFlash-2 is enabled.

### Pitfall 3: Silent Garbage Output, Repeated Tokens, or Hangs Under `TP=2`
- **Symptom:** `xe-serve` starts cleanly on 2× B580, but outputs repeated garbage tokens or stalls on the first prompt.
- **Root Cause:** Intel Arc cards on consumer boards / risers often advertise peer access that fails or corrupts direct P2P copies.
- **Fix:** Always set **`-e XE_TP_NO_P2P=1`** in Docker so `TP=2` collectives route cleanly through pinned host RAM (and pair with `--ulimit memlock=-1:-1`).

### Pitfall 4: Muse Glimmer 1.5 OOMs Mid-Session During Long Tool Calls
- **Symptom:** Container boots fine, passes a short "Hi" check, then crashes ~30 MiB over `11.33 GiB` on GPU 0 during a multi-step agent loop.
- **Root Cause:** Glimmer 1.5's 50-layer Vision tower consumes **`1.57 GiB` on GPU 0**, leaving almost zero headroom for activation spikes at 256K context.
- **Fix:** Add **`--no-vision`** (drops GPU 0 to `9.07 / 11.33 GiB` — `2.26 GiB` headroom!). If you need image input on Glimmer 1.5, drop `--max-seq` to `65536` or `131072` and pass `--vram-reserve-mb 256`.

### Pitfall 5: Qwen4 Runs Out of VRAM With Both Vision & DFlash-2 Enabled
- **Root Cause:** Keeping Qwen4's `851.8 MiB` BF16 Vision tower permanently in GPU 0 VRAM alongside DFlash-2 (`0.93 GiB`) and 128K `int8` KV exceeds `11.33 GiB`.
- **Fix:** Pass **`--vision-residency ram --no-mtp --vram-reserve-mb 512`**. Vision stays 100% functional using `0 MiB` idle VRAM (`10.78 / 11.33 GiB` peak on GPU 0).

### Pitfall 6: "Failed to Load Model" Inside Docker Even Though the File Exists on Host
- **Root Cause:** Symlinking files out of `~/.cache/huggingface/hub/blobs/sha256/...` creates absolute symlinks that don't exist inside the container's bind mount.
- **Fix:** Download directly into your mounted folder with `hf download <repo> --local-dir /path/to/nvme/llm-models/...` or copy dereferenced files with `cp -L`.

### Pitfall 7: `xpu-smi` Permission Denied on `/dev/mei0` / `/dev/mei1`
- **Symptom:** `xpu-smi discovery` or telemetry daemons spam permission errors on `/dev/mei*`.
- **Root Cause:** Many Linux distros default `/dev/mei0` and `/dev/mei1` to `0600 root:root`.
- **Fix:** Add a udev rule (`/etc/udev/rules.d/99-intel-mei.rules`):
  ```udev
  KERNEL=="mei[0-9]*", GROUP="render", MODE="0660"
  ```
  Then reload: `sudo udevadm control --reload-rules && sudo udevadm trigger`. Alternatively, read VRAM/power/temps directly from `/sys/class/drm/card*/device/` without `xpu-smi`.

### Pitfall 8: Slow Load Times or Stuttering on Qwen4 With PLE Table
- **Root Cause:** `ngram_lm4_row128.bin` (`9.54 GiB`) is sitting on a SATA SSD / HDD, or host RAM is ≤16 GB without `--ngram-residency nvme`.
- **Fix:** Move `Qwen4-35B-A3B-PLE/` to NVMe. On 32 GB+ RAM hosts use `--ngram-residency auto` (pins in RAM). On 16 GB RAM hosts use `--ngram-residency nvme --ngram-cache-mb 2048`.

### Pitfall 9: Docker Fails With `unable to find group render: no matching entries in group file`
- **Symptom:** `docker run --group-add render ... ghcr.io/sergiiob/xe-serve:latest` immediately fails with exit code `125`.
- **Root Cause:** `ghcr.io/sergiiob/xe-serve:latest` runs as `root` inside the container and its `/etc/group` has no `render` entry.
- **Fix:** Omit `--group-add render` (root already has access to mounted `/dev/dri/*` nodes). If you run rootless or with a non-root `--user`, pass the numeric host GID instead: `--group-add "$(getent group render | cut -d: -f3)"`.

---

## 2. Reproducible Benchmarking (`scripts/bench.py`)

We include a zero-dependency Python 3 benchmark script that hits any OpenAI-compatible `xe-serve` endpoint with realistic **Code**, **Math/Reasoning**, and **Prose** prompts (plus an optional long-context test) and reports:
- **TTFT** (Time to First Token, streaming)
- **Decode tok/s** (generation speed excluding TTFT)
- **Server-reported prefill & decode timings** (when exposed by `xe-serve`)

### Usage

```bash
# Quick 3-domain sweep (code, reasoning, prose) at realistic sampling
python3 scripts/bench.py \
  --url http://127.0.0.1:8000/v1 \
  --model Qwen4-35B-A3B-XeBit4.3

# Run 16K cold vs. warm prefix-cache hit test
python3 scripts/bench.py \
  --url http://127.0.0.1:8000/v1 \
  --model Qwen4-35B-A3B-XeBit4.3 \
  --suite prefix

# Run exact calibrated 4K/1K, 16K/16K, 32K/32K, and 64K/1K stress benchmarks
# (Tip: start xe-serve with --max-generation-seconds 0 --no-repetition-guard for synthetic 16K/32K output tests)
python3 scripts/bench.py \
  --url http://127.0.0.1:8000/v1 \
  --model Qwen4-35B-A3B-XeBit4.3 \
  --suite long \
  --json-out results.json

# Run every suite back-to-back (quick + prefix + long)
python3 scripts/bench.py \
  --url http://127.0.0.1:8000/v1 \
  --suite all
```

All reference runs captured on our dual Arc B580 rig are archived in [`benchmarks/dual-b580-xe-serve-v0.18.0.jsonl`](../benchmarks/dual-b580-xe-serve-v0.18.0.jsonl).

### Also Check `xe-serve`'s Built-In Benchmarker
`xe-serve v0.18.0` also ships an internal concurrency benchmarker:
```bash
docker run --rm --network host ghcr.io/sergiiob/xe-serve:latest \
  bench --endpoint http://127.0.0.1:8000/v1 --concurrency c1,c4 --prompt-tokens 4096 --output-tokens 256
```
