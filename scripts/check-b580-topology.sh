#!/usr/bin/env bash
set -euo pipefail

echo "=== Intel Arc B580 Topology & xe-serve Readiness Check ==="
echo "Kernel: $(uname -r)"
echo

mapfile -t ARC_DEVS < <(lspci -Dnn | grep -iE "8086:e20b|Battlemage" | awk '{print $1}')

if [[ ${#ARC_DEVS[@]} -eq 0 ]]; then
  echo "No Intel Arc Battlemage (8086:e20b) GPUs found via lspci."
  exit 1
fi

echo "Found ${#ARC_DEVS[@]} Intel Arc Battlemage GPU(s):"
MIN_WIDTH=16

for dev in "${ARC_DEVS[@]}"; do
  cur_speed=$(cat "/sys/bus/pci/devices/$dev/current_link_speed" 2>/dev/null || echo "?")
  cur_width=$(cat "/sys/bus/pci/devices/$dev/current_link_width" 2>/dev/null || echo "?")
  max_speed=$(cat "/sys/bus/pci/devices/$dev/max_link_speed" 2>/dev/null || echo "?")
  max_width=$(cat "/sys/bus/pci/devices/$dev/max_link_width" 2>/dev/null || echo "?")
  driver=$(basename "$(readlink -f "/sys/bus/pci/devices/$dev/driver" 2>/dev/null || echo none)")

  # Map PCI device to DRM card & render node
  card_node="?"
  render_node="?"
  for p in /dev/dri/by-path/pci-"$dev"-*; do
    [[ -e "$p" ]] || continue
    target=$(basename "$(readlink -f "$p")")
    if [[ "$target" == card* ]]; then card_node="/dev/dri/$target"; fi
    if [[ "$target" == renderD* ]]; then render_node="/dev/dri/$target"; fi
  done

  # Detect ReBAR (look for multi-GB BAR2)
  bar_info=$(lspci -s "$dev" -vv 2>/dev/null | grep -E "Region 2:" | head -n 1 | sed 's/^[[:space:]]*//' || echo "run with sudo to inspect BAR size")

  echo "  • $dev  driver=$driver  card=$card_node  render=$render_node"
  echo "    PCIe: current=${cur_speed} x${cur_width}  (max=${max_speed} x${max_width})"
  echo "    BAR : ${bar_info}"

  if [[ "$cur_width" =~ ^[0-9]+$ ]] && (( cur_width < MIN_WIDTH )); then
    MIN_WIDTH=$cur_width
  fi
done

echo
echo "=== Recommended xe-serve Tuning ==="
if [[ ${#ARC_DEVS[@]} -ge 2 ]]; then
  echo "  • Parallelism : --tp 2 --tp-collective-dtype int8  (with XE_TP_NO_P2P=1)"
  echo "  • Qwen4-35B   : --dflash-k 7  --vision-residency ram --no-mtp"
  if (( MIN_WIDTH <= 1 )); then
    echo "  • Glimmer 1.5 : --dflash-k 5  (PCIe x1 detected — avoids AllReduce bottleneck!)"
  elif (( MIN_WIDTH <= 4 )); then
    echo "  • Glimmer 1.5 : --dflash-k 7  (PCIe x${MIN_WIDTH} detected)"
  else
    echo "  • Glimmer 1.5 : --dflash-k 11 or 15  (PCIe x${MIN_WIDTH} detected — full bandwidth!)"
  fi
else
  echo "  • Single Arc B580 detected (12 GB VRAM): use --tp 1 and <=10B/15B models."
fi

echo
echo "=== /dev/dri & /dev/mei Permissions ==="
ls -l /dev/dri/card* /dev/dri/renderD* /dev/mei* 2>/dev/null || true

echo
echo "=== Disk Space (Current Directory) ==="
df -h .
