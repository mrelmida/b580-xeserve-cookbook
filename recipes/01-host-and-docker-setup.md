# Recipe 01 — Host, Intel Xe2 Drivers, Docker & PCIe Topology

Getting 110–238 tok/s out of **2× Intel Arc B580 (Battlemage G21)** starts at the host layer. Two silent misconfigurations — **Resizable BAR disabled** and **narrow PCIe links without `XE_TP_NO_P2P=1` + `int8` collectives** — can easily cost you 2×–4× throughput or cause silent garbage outputs.

---

## 1. Hardware & OS Baseline

| Component | Recommended Minimum | Reference Test Rig |
|---|---|---|
| **GPUs** | 2× Intel Arc B580 12 GB (Battlemage Xe2, `8086:e20b`, 456 GB/s each) | 2× Intel Arc B580 12 GB (912 GB/s aggregate) |
| **PCIe Slots** | PCIe 4.0 x8/x8 (ideal) — PCIe x1/x4 risers work with tuned `dflash-k` | PCIe x1 links (`2.5 GT/s` idle, `8.0 GT/s` load) |
| **Host RAM** | **32 GB** (required for Qwen4's 9.54 GiB PLE table + prefix cache + OS) | 30 GiB DDR4/DDR5 |
| **Storage** | **NVMe SSD** (60–100+ GB free) for active weights, PLE table, and Tier-3 prefix cache | NVMe SSD (`/models/fast` + `/cache/nvme`) |
| **Linux Kernel** | Linux **6.12+** with the modern **`xe`** kernel driver (not legacy `i915`) | Linux 7.x (`xe` driver active) |
| **BIOS** | **Above 4G Decoding: Enabled** · **Resizable BAR (ReBAR): Enabled** | Enabled |

### Why ReBAR Is Non-Negotiable on Arc Battlemage
Intel Arc GPUs map VRAM through the PCIe BAR. With ReBAR off, the host can only write to a tiny 256 MB window at a time, crushing model load times, host-staged vision uploads (`--vision-residency ram`), and host-routed `TP=2` AllReduce transfers (`XE_TP_NO_P2P=1`).

Verify ReBAR on Linux:
```bash
lspci -vv -d 8086:e20b | grep -E "Region 2:|Resizable BAR"
# Look for: Region 2: Memory at ... [size=16G] (or 12G/16G, NOT 256M)
```

---

## 2. Inspecting Your DRM Nodes & PCIe Link Width

Run the included check script:
```bash
./scripts/check-b580-topology.sh
```

Or check manually:
```bash
# 1. Confirm both Battlemage cards and their PCI addresses
lspci -nn | grep -iE "8086:e20b|Battlemage|Arc"

# 2. Check actual negotiated PCIe speed & lane width per card
for dev in $(lspci -D | grep -iE "8086:e20b|Battlemage" | awk '{print $1}'); do
  echo -n "$dev -> "
  paste -d ' ' \
    /sys/bus/pci/devices/$dev/current_link_speed \
    /sys/bus/pci/devices/$dev/current_link_width \
    /sys/bus/pci/devices/$dev/max_link_speed \
    /sys/bus/pci/devices/$dev/max_link_width
done

# 3. Map PCI devices to /dev/dri/card* and /dev/dri/renderD*
ls -la /dev/dri/by-path/
```

### Multi-Vendor Systems (NVIDIA + Intel Arc + AMD iGPU)
If your box also has an NVIDIA card or an integrated AMD/Intel iGPU, passing `--device /dev/dri:/dev/dri` exposes every DRM device — **which is fine if you pass `--devices`**, OR better yet, pass **only** the two Arc B580 nodes explicitly into Docker:

```bash
# Example where Arc B580 #0 = card1/renderD129 and Arc B580 #1 = card2/renderD130
docker run ... \
  --device /dev/dri/card1:/dev/dri/card1 \
  --device /dev/dri/renderD129:/dev/dri/renderD129 \
  --device /dev/dri/card2:/dev/dri/card2 \
  --device /dev/dri/renderD130:/dev/dri/renderD130
```

> **Watch out for `--group-add render`!**
> `ghcr.io/sergiiob/xe-serve:latest` runs as `root` inside the container and does **not** define a `render` group in its container `/etc/group`. Passing `--group-add render` by name fails with `unable to find group render: no matching entries in group file`. Omit `--group-add` (or pass numeric GIDs via `--group-add $(getent group render | cut -d: -f3)` if running rootless/non-root).

> **Tip:** Passing explicit `card*`/`renderD*` pairs prevents `xe-serve` from probing an integrated GPU or stepping on another card managed by a separate container.

---

## 3. Verifying `xe-serve` Inside Docker

Pull the official container image (`~712 MB`, bundles Intel Level Zero runtime + precompiled Xe2 kernel packs):

```bash
docker pull ghcr.io/sergiiob/xe-serve:latest
```

Verify Level Zero device visibility and diagnostics:

```bash
# List detected Xe2 devices
docker run --rm --device /dev/dri:/dev/dri \
  ghcr.io/sergiiob/xe-serve:latest --list-devices

# Run built-in hardware & model doctor
docker run --rm --device /dev/dri:/dev/dri \
  -v /path/to/nvme/llm-models:/models/fast:ro \
  ghcr.io/sergiiob/xe-serve:latest doctor --models-dir /models/fast/xeserve
```

Check version & active features:
```bash
docker run --rm ghcr.io/sergiiob/xe-serve:latest --version
# Example output:
# xe-serve 0.18.0 (kernel-pack v0.18.0, api v1, features: dflash,mtp,vision,loop,tp,lora,responses-beta)
```

---

## 4. Critical Environment Variables & Docker Flags

| Flag / Env Var | Value | Why It Matters on Dual B580 |
|---|---|---|
| `XE_TP_NO_P2P=1` | `1` | Routes `TP=2` AllReduce collectives safely through host RAM. On non-P2P motherboards and narrow risers, leaving P2P enabled can hang or hand corrupted tensors between cards. |
| `XE_UNCOMPRESSED=all` | `all` | Selects Level Zero uncompressed weight layouts for maximum Xe2 memory throughput. |
| `--tp-collective-dtype int8` | `int8` | Quantizes inter-GPU AllReduce activations from BF16 to INT8 — **cuts PCIe collective traffic in half** with negligible quality impact. Essential on PCIe x1/x4 links and still faster on x8. |
| `--ulimit memlock=-1:-1` | unlimited | Allows `xe-serve` to pin host RAM buffers for zero-copy PCIe transfers, PLE n-gram tables, and RAM prefix cache. |
| `--device /dev/dri/...` | card + render pairs | Grants Level Zero direct GPU access without needing `--privileged` (do not pass `--group-add render` by name, as the image lacks that group entry). |

---

## 5. NVMe Directory Layout (Fast Tier vs. Archive)

Keep **active weights**, **DFlash-2 drafters**, **PLE n-gram tables**, and **Tier-3 KV prefix caches** on NVMe. A SATA SSD or spinning HDD will choke PLE table reads and slow cold loads from ~4 seconds to 40+ seconds.

```text
/path/to/nvme/llm-models/          # Mounted into Docker as /models/fast
├── xeserve/
│   ├── Qwen4-35B-A3B-XeBit4.3/    # 17.5 GiB decoder + 851.8 MiB bundled Vision
│   ├── Qwen4-35B-A3B-PLE/
│   │   └── ngram_lm4_row128.bin   # 9.54 GiB PLE n-gram table
│   └── Muse-Glimmer-1.5-30B-INT4/ # 15.0 GiB QAT W4A8 weights
└── drafters/
    ├── dflash2/                   # 754 MiB Qwen4 DFlash-2 drafter
    └── Muse-Glimmer-1.5-30B-INT4-assistant/  # 1.63 GiB Glimmer 1.5 DFlash-2 drafter

/path/to/nvme/cache/               # Mounted into Docker as /cache/nvme
└── xeserve-prefix/                # Tier-3 persisted KV prefix cache (capped via --prefix-cache-nvme-gb)
```

> **Watch out for Hugging Face cache symlinks!**
> If you copy or symlink individual files from `~/.cache/huggingface/hub/blobs/...` into a mounted folder, absolute symlinks pointing outside `/models/fast` will dangle inside Docker and crash startup. Always use `hf download --local-dir ...` (which materializes real files inside the target folder) or dereference copies with `cp -L`.

---

## 6. Monitoring Both Arc B580 GPUs (Telemetry)

On Linux with the `xe` driver, you have two ways to monitor dual-B580 VRAM, power, frequency, and temperature:

1. **Kernel `xe` `sysfs` / `hwmon` (always works, zero extra privileges — temps, power, fan RPM, GT clocks):**
   ```bash
   for card in /sys/class/drm/card[0-9]; do
     [ -f "$card/device/vendor" ] || continue
     grep -qi "0x8086" "$card/device/vendor" || continue
     echo "=== $card ==="
     cur_freq=$(cat "$card/device/tile0/gt0/freq0/cur_freq" 2>/dev/null || echo "?")
     echo "  gt0 freq : ${cur_freq} MHz"
     for h in "$card"/device/hwmon/hwmon*; do
       for t in "$h"/temp*_input; do
         [ -f "$t" ] || continue
         lbl=$(cat "${t%_input}_label" 2>/dev/null || basename "$t")
         val=$(awk '{printf "%.1f C", $1/1000}' "$t" 2>/dev/null)
         echo "  temp ($lbl): $val"
       done | head -n 3
       if [ -f "$h/power1_input" ]; then
         echo "  power    : $(awk '{printf "%.1f W", $1/1000000}' "$h/power1_input")"
       fi
     done
   done
   ```
2. **`xpu-smi` (Intel XPU Manager — gives exact per-card VRAM used/total + utilization):**
   Requires read/write access to `/dev/mei*` (`0600 root:root` by default on Arch/CachyOS/Debian). If `xpu-smi` logs permission errors as a non-root user, either run it with root/capabilities or add a udev rule granting `render` group access to `/dev/mei*` (see [Recipe 06](06-troubleshooting-and-benchmarks.md)).
