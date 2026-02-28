#!/usr/bin/env bash
set -euo pipefail

CONF_DIR="$(cd "$(dirname "$0")/.." && pwd)/configs"
CFG="$CONF_DIR/experiment.yaml"

host=$(awk '/^  host:/{print $2}' "$CFG")
user=$(awk '/^  user:/{print $2}' "$CFG")
pass=$(awk '/^  password:/{print $2}' "$CFG")

sshpass -p "$pass" ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/tmp/codex_known_hosts "$user@$host" '
set -e
hostname
uname -a
echo "=== DPU ==="
lspci -Dnn -d 177d: || true
echo "=== GPU ==="
nvidia-smi || true
echo "=== HugePages ==="
grep -E "HugePages_Total|HugePages_Free|Hugepagesize|Hugetlb" /proc/meminfo || true
echo "=== DPDK ==="
(command -v dpdk-devbind.py >/dev/null 2>&1 && dpdk-devbind.py -s) || true
'
