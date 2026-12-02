set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
bin=$STATOR_ROOT/bin/nvscibuf_probe
src=$REPO_ROOT/stator_code/probes/nvscibuf_probe.cu
running=$STATOR_ROOT/queue/running
out=${OUT:-$STATOR_ROOT/results/$(date +%Y%m%d)-nvscibuf-probe-v1}
reps=${REPS:-10}
wait_limit=${WAIT_LIMIT_S:-10800}
ep_exp=${EP_EXP:-ipc_test_c_0}
ep_imp=${EP_IMP:-ipc_test_c_1}
all_cases="ro_gpuonly_n1 ro_n448 ro_n1_896m rw_n1 rw_n448 rw_n1_896m ro_cpu_n1 ro_cpu_cpufill_n1 ro_cpu_n448 ro_cpu_memcpy_n1"
cases=${CASES:-$all_cases}

[ -x "$bin" ] || { echo "ERROR: $bin missing; build it with script_example/00_setup/build_drivers.py" >&2; exit 1; }
if [ -e "$out/raw.log" ]; then
  echo "ERROR: $out/raw.log exists; pick a new OUT (e.g. ...-v2)" >&2
  exit 1
fi

if [ ! -e /dev/nvsciipc ]; then
  echo "ERROR: /dev/nvsciipc does not exist (NvSciIpc kernel driver not loaded)" >&2; exit 3
fi
if [ ! -r /dev/nvsciipc ] || [ ! -w /dev/nvsciipc ]; then
  echo "ERROR: no read/write access to /dev/nvsciipc ($(ls -l /dev/nvsciipc)); user $(id -un) needs" \
       "the device's group or a mode change by an administrator" >&2; exit 3
fi
for ep in "$ep_exp" "$ep_imp"; do
  if ! grep -Eq "^INTER_PROCESS[[:space:]].*[[:space:]]$ep([[:space:]]|$)" /etc/nvsciipc.cfg; then
    echo "ERROR: endpoint $ep is not an INTER_PROCESS endpoint in /etc/nvsciipc.cfg" >&2; exit 3
  fi
done

mkdir -p "$out"
raw=$out/raw.log
klog=$out/kernel.log

wait_for_gpu() {
  local start now
  start=$(date +%s)
  while [ -n "$(ls -A "$running" 2>/dev/null)" ]; do
    now=$(date +%s)
    if [ $((now - start)) -ge "$wait_limit" ]; then
      echo "WAIT_GIVEUP $(date -Is) running=$(ls "$running" | tr '\n' ' ')" | tee -a "$raw"
      exit 4
    fi
    echo "WAIT $(date -Is) running=$(ls "$running" | tr '\n' ' ')"
    sleep 60
  done
}

{
  echo "date: $(date -Is)"
  echo "host: $(hostname)"
  echo "user: $(id)"
  echo "kernel: $(uname -r)"
  echo "gpu: $(nvidia-smi -L 2>&1)"
  echo "nvsci_package: $(dpkg-query -W -f='${Package} ${Version}' nvidia-l4t-nvsci 2>&1)"
  echo "cuda: $(/usr/local/cuda/bin/nvcc --version | tail -1)"
  echo "driver: $(cat /proc/driver/nvidia/version 2>/dev/null | head -1)"
  echo "nvsciipc_dev: $(ls -l /dev/nvsciipc)"
  echo "endpoints: $(grep -E "[[:space:]]$ep_exp[[:space:]]" /etc/nvsciipc.cfg | tr -s ' ')"
  echo "reps: $reps"
  echo "cases: $cases"
  echo "sha256:"
  sha256sum "$bin" "$src" "$0"
} > "$out/metadata.txt"

run_case() {
  local name=$1
  shift
  wait_for_gpu
  local since
  since=$(date +%s)
  echo "CASE $name start=$(date -Is) args=$*" | tee -a "$raw"
  set +e
  timeout 600 "$bin" export --case "$name" --ep-exp "$ep_exp" --ep-imp "$ep_imp" "$@" 2>&1 | tee -a "$raw"
  local rc=${PIPESTATUS[0]}
  set -e
  echo "CASE $name end=$(date -Is) rc=$rc" | tee -a "$raw"
  {
    echo "=== $name (since @$since)"
    journalctl -k --since "@$since" --no-pager 2>&1 | grep -v "drop_caches" | tail -40
  } >> "$klog"
  if [ "$rc" -eq 3 ]; then
    echo "ERROR: NvSciIpc init/open/connect failed in case $name; see the RESULT stage=ipc_* line above." \
         "Endpoints come from /etc/nvsciipc.cfg; Busy means another process holds $ep_exp or $ep_imp." | tee -a "$raw"
    exit 3
  fi
}

repeat=${REPEAT:-1}
for c in $(for i in $(seq "$repeat"); do echo $cases; done); do
  case $c in
    ro_gpuonly_n1)     run_case "$c" --objs 1   --size 2M   --reps "$reps" --check 1 --write-test ro --escalate 1 ;;
    ro_n448)           run_case "$c" --objs 448 --size 2M   --reps "$reps" --check 0 ;;
    ro_n1_896m)        run_case "$c" --objs 1   --size 896M --reps "$reps" --check 0 ;;
    rw_n1)             run_case "$c" --objs 1   --size 2M   --reps "$reps" --check 0 --main-perm rw ;;
    rw_n448)           run_case "$c" --objs 448 --size 2M   --reps "$reps" --check 0 --main-perm rw ;;
    rw_n1_896m)        run_case "$c" --objs 1   --size 896M --reps "$reps" --check 0 --main-perm rw ;;
    ro_cpu_n1)         run_case "$c" --objs 1   --size 2M   --reps 0 --check 1 --write-test ro --escalate 1 --exp-cpu 1 --imp-cpu 1 ;;
    ro_cpu_cpufill_n1) run_case "$c" --objs 1   --size 2M   --reps 0 --check 1 --write-test ro --escalate 0 --fill cpu --exp-cpu 1 --imp-cpu 1 ;;
    ro_cpu_n448)       run_case "$c" --objs 448 --size 2M   --reps "$reps" --check 1 --write-test ro --escalate 0 --exp-cpu 1 --imp-cpu 1 ;;
    dmabuf_route_n448)    run_case "$c" --objs 448 --size 2M   --reps 0 --check 1 --write-test none --escalate 0 --exp-cpu 1 --imp-cpu 1 ;;
    dmabuf_route_n1_896m) run_case "$c" --objs 1   --size 896M --reps 0 --check 1 --write-test none --escalate 0 --exp-cpu 1 --imp-cpu 1 ;;
    ro_cpu_memcpy_n1)  run_case "$c" --objs 1   --size 2M   --reps 0 --check 1 --write-test memcpy --escalate 0 --exp-cpu 1 --imp-cpu 1 ;;
    *) echo "unknown case $c" >&2; exit 1 ;;
  esac
done
echo "DONE $(date -Is) out=$out" | tee -a "$raw"
