export STATOR_GPU_A=${STATOR_GPU_A:-$STATOR_GPU}
export MODEL=$STATOR_ROOT/models/Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf
export PREFIX_FILE=$STATOR_ROOT/workloads/media/vlm_list.txt TASKS_FILE=$STATOR_ROOT/workloads/media/vlm_sessions.txt
export PUBLISH_CHAIN=$STATOR_ROOT/bin/timed/media_publisher_chains PUBLISH_STOCK=$STATOR_ROOT/bin/timed/media_publisher_stock
export CONTEXT=32768 RESULT_ROOT=$STATOR_ROOT/results MOUNT_ROOT=$STATOR_ROOT/mounts TMPFS_MIB=16384
export ESTIMATE_NONE=7600 ESTIMATE_WEIGHTS=2800 ESTIMATE_BOTH=950
