set -euo pipefail

script_dir=$(cd "$(dirname "$0")" && pwd)
bin=$STATOR_ROOT/bin/nvscibuf_probe
out=${OUT:-$STATOR_ROOT/results/$(date +%Y%m%d)-nvscibuf-attach-v1}
runs=${RUNS:-6}
total=896
sizes=${SIZES_MIB:-"2 4 8 16 32 64 128 448 896"}
ep_exp=${EP_EXP:-ipc_test_c_0}
ep_imp=${EP_IMP:-ipc_test_c_1}

[ -x "$bin" ] || { echo "missing $bin" >&2; exit 1; }
[ -e "$out" ] && { echo "result directory exists: $out" >&2; exit 1; }
mkdir -p "$out"
raw=$out/raw.log
{
  echo "date: $(date -Is)"
  echo "kernel: $(uname -r)"
  echo "gpu: $(nvidia-smi -L 2>&1)"
  echo "nvsci_package: $(dpkg-query -W -f='${Package} ${Version}' nvidia-l4t-nvsci 2>&1)"
  echo "driver: $(head -1 /proc/driver/nvidia/version 2>/dev/null)"
  echo "boot_id: $(cat /proc/sys/kernel/random/boot_id)"
  echo "runs: $runs total_mib: $total sizes_mib: $sizes perm: ReadWrite reps_per_process: 2"
  sha256sum "$bin" "$REPO_ROOT/stator_code/probes/nvscibuf_probe.cu" "$0" "$script_dir/summarize_nvscibuf_attach.py"
} > "$out/metadata.txt"

for run in $(seq 1 "$runs"); do
  order=$sizes
  if (( run % 2 == 0 )); then order=$(tr ' ' '\n' <<<"$sizes" | tac | tr '\n' ' '); fi
  for size in $order; do
    objs=$((total / size))
    echo "CASE run=$run size_mib=$size objs=$objs start=$(date -Is)" >> "$raw"
    set +e
    timeout 600 "$bin" export --case "attach_r${run}_s${size}" --ep-exp "$ep_exp" --ep-imp "$ep_imp" \
      --objs "$objs" --size "${size}M" --reps 2 --check 0 --main-perm rw >> "$raw" 2>&1
    rc=$?
    set -e
    echo "CASE run=$run size_mib=$size end=$(date -Is) rc=$rc" >> "$raw"
    [ "$rc" -eq 3 ] && { echo "NvSciIpc failure, see $raw" >&2; exit 3; }
  done
done
python3 "$script_dir/summarize_nvscibuf_attach.py" "$raw" > "$out/nvsci_attach_summary.csv"
cat "$out/nvsci_attach_summary.csv"
