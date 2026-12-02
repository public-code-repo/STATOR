set -e
: "${REPO_ROOT:?source setup_env.sh first}"
cd "$STATOR_ROOT"
S=$REPO_ROOT/script_example/05_agents_over_time
D=${RUN_DATE:-$(date +%Y%m%d)}
QWEN7B=$STATOR_ROOT/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf
python3 -u "$S/run_traces.py" waits_60_120_240 --execute --resume
python3 -u "$S/run_traces.py" waits_480_960 --execute --resume
python3 -u "$S/run_traces.py" existing_60_240 --execute --resume
python3 -u "$S/run_traces.py" existing_120 --execute --resume
M=$STATOR_ROOT/mounts_model
unmount() { rm -f "$M/model.gguf"; sudo -n umount "$M" 2>/dev/null || true; rmdir "$M" 2>/dev/null || true; }
trap unmount EXIT
mkdir -p "$M"
sudo -n mount -t tmpfs -o "huge=always,size=6144m,uid=$(id -u),gid=$(id -g)" tmpfs "$M"
dd if="$QWEN7B" of="$M/model.gguf" bs=64M iflag=direct status=none
MODEL=$M/model.gguf python3 -u "$S/run_traces.py" arrivals_1440 --execute --resume
unmount
trap - EXIT
REPS=6 SYSTEMS="both weights none" RESULT_TAG=$D-restart python3 -u "$S/run_restart.py"
python3 -u "$S/run_traces_evict.py" prepare
python3 -u "$S/run_traces_evict.py" smoke --execute
python3 -u "$S/run_traces_evict.py" formal --execute --resume
(
  source "$S/media_sessions_env.sh"
  for mean in 240 480; do
    for system in both weights none; do
      SYSTEMS=$system RATES=0.14 WINDOW_S=480 TOOL_MEAN_S=$mean TOOL_MAX_S=$((mean * 5)) LIMIT_S=3700 \
        RESULT_TAG=$D-vlm-sessions-$mean-$system python3 -u "$S/media_agents_over_time.py"
    done
  done
)
