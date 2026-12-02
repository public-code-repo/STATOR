set -e
: "${REPO_ROOT:?source setup_env.sh first}"
cd "$STATOR_ROOT"
S=$REPO_ROOT/script_example/08_multimodal_models
D=${RUN_DATE:-$(date +%Y%m%d)}
R=$STATOR_ROOT/results
python3 -u "$S/run_media_hand_over.py" --tag $D-vlm --workload vlm --children 8 --repetitions 6
python3 -u "$S/run_media_hand_over.py" --tag $D-audio --workload audio --children 8 --repetitions 6
python3 -u "$S/run_torch_hand_over.py" --tag $D-video --workload video \
  --modes 'copy device copied_file cow_map shared_map read_only stator alone stack' --children 8 --repetitions 6
python3 -u "$S/run_torch_hand_over.py" --tag $D-video-demand --workload video --modes demand --children 8 --repetitions 6
python3 -u "$S/run_torch_hand_over.py" --tag $D-vla --workload vla \
  --modes 'copy demand device copied_file cow_map shared_map read_only stator alone' --children 8 --repetitions 6
python3 "$S/summarize.py" "$R/$D-vlm" "$R/$D-audio" "$R/$D-video" "$R/$D-vla"
for w in video vla; do
  python3 -u "$S/run_torch_hand_over.py" --tag $D-$w-one-child --workload $w --modes 'copy stator' --children 1 --repetitions 6
done
python3 -u "$S/run_torch_hand_over.py" --tag $D-video-fatal --workload video --modes stator --children 4 --repetitions 3 --fatal 0
python3 -u "$S/run_torch_hand_over.py" --tag $D-vla-fatal --workload vla --modes stator --children 8 --repetitions 6 --fatal 0
python3 -u "$S/run_torch_hand_over.py" --tag $D-vla-stray --workload vla \
  --modes 'copy stator copied_file read_only cow_map shared_map device' --children 4 --repetitions 3 --stray 0
for w in vlm audio; do
  python3 -u "$S/run_media.py" --tag $D-$w-linux --workload $w --engine _linux \
    --modes 'copy shared_map read_only writable_no_read extent' --children 8 --repetitions 6
  python3 -u "$S/run_media_baselines.py" --tag $D-$w-file-maps --workload $w \
    --modes 'copy cow_file ro_file shared_plain copy_map extent' --children 8 --repetitions 6
done
for w in video vla; do
  python3 -u "$S/run_torch_baselines.py" --tag $D-$w-file-maps --workload $w --modes 'cow_file ro_file stator' --children 8 --repetitions 6
done
python3 -u "$S/run_media.py" --tag $D-vlm-32 --workload vlm --modes 'copy device_merged writable_no_read copy_map extent' \
  --children 32 --repetitions 6
python3 -u "$S/run_media_baselines.py" --tag $D-vlm-32-file-maps --workload vlm --modes 'cow_file extent' --children 32 --repetitions 6
python3 -u "$S/run_media.py" --tag $D-vlm-stream --variant stream --workload vlm --modes 'copy copy_map copy_delta extent' \
  --children 8 --repetitions 6
python3 -u "$S/run_torch_forks.py" --tag $D-video-forks --variant forks --modes 'copy copied_file copied_delta stator' \
  --children 5 --repetitions 6
for shape in 2x3 3x3; do
  python3 -u "$S/run_torch_forks.py" --tag $D-video-tree-$shape --variant tree --shape $shape --modes 'copy stator_one stator' --repetitions 6
done
python3 -u "$S/run_torch_forks.py" --tag $D-video-tree-4x4 --variant tree --shape 4x4 --modes 'stator_one stator' --repetitions 6
python3 -u "$S/run_media.py" --tag $D-vlm-capacity-stack --workload vlm --modes stack --children '10 12 13 14' --repetitions 1
python3 -u "$S/run_media.py" --tag $D-vlm-capacity --workload vlm --modes extent --children '64 96 104 112 120 124 128' --repetitions 1
python3 -u "$S/run_media_kv.py" --tag $D-vlm-capacity-kv --workload vlm --modes kv --children '17 19' --repetitions 1
python3 -u "$S/run_media_kv.py" --tag $D-vlm-capacity-alone --workload vlm --modes alone --children '12 16 20 22 24' --repetitions 1
python3 -u "$S/run_media_kv.py" --tag $D-vlm-points-copy --workload vlm --modes 'stack alone' --children '1 2 4' --repetitions 1
python3 -u "$S/run_media_kv.py" --tag $D-vlm-points-map --workload vlm --modes 'kv extent' --children '0 1 3 7 15' --repetitions 1
python3 -u "$S/run_media_kv.py" --tag $D-audio-capacity-stack --workload audio --modes stack --children '12 16 17 18' --repetitions 1
python3 -u "$S/run_media_kv.py" --tag $D-audio-capacity --workload audio --modes extent \
  --children '31 63 95 111 127 131 135 139 143 147' --repetitions 1
python3 -u "$S/run_media_kv.py" --tag $D-audio-capacity-kv --workload audio --modes kv --children '23 27 31 33' --repetitions 1
python3 -u "$S/run_media_kv.py" --tag $D-audio-capacity-alone --workload audio --modes alone --children '12 16 20 24 26' --repetitions 1
python3 -u "$S/run_media_kv.py" --tag $D-audio-points-one --workload audio --modes 'kv extent' --children 0 --repetitions 1
python3 -u "$S/run_media_kv_scale.py" --tag $D-audio-points-copy --workload audio --modes 'stack alone' --children '1 2 4' --repetitions 3
python3 -u "$S/run_media_kv_scale.py" --tag $D-audio-points-map --workload audio --modes 'kv extent' --children '1 3 7 15' --repetitions 3
python3 -u "$S/run_torch_hand_over.py" --tag $D-video-capacity-stack --workload video --modes stack --children '9 10 11' --repetitions 1
python3 -u "$S/run_torch_hand_over.py" --tag $D-video-capacity --workload video --modes stator --children '16 18 20 22 24' --repetitions 1
python3 -u "$S/run_torch_kv.py" --tag $D-video-capacity-more --workload video --modes stator --children '11 23' --repetitions 1
python3 -u "$S/run_torch_kv.py" --tag $D-video-capacity-kv --workload video --modes kv --children '11 12 13' --repetitions 1
python3 -u "$S/run_torch_kv.py" --tag $D-video-capacity-alone --workload video --modes alone --children '11 12 13' --repetitions 1
python3 -u "$S/run_torch_kv.py" --tag $D-video-points-own --workload video --modes 'stack kv' --children '0 1 3 7' --repetitions 1
python3 -u "$S/run_torch_kv.py" --tag $D-video-points-shared --workload video --modes 'alone stator' --children '0 1 3 7' --repetitions 1
python3 -u "$S/run_torch_hand_over.py" --tag $D-vla-capacity-stack --workload vla --modes stack --children '1 2 3 4 5' --repetitions 1
python3 -u "$S/run_torch_hand_over.py" --tag $D-vla-capacity --workload vla --modes stator --children '8 16 24 32 40 44 48 52' --repetitions 1
python3 -u "$S/run_torch_kv.py" --tag $D-vla-capacity-more --workload vla --modes stator --children 50 --repetitions 1
python3 -u "$S/run_torch_kv.py" --tag $D-vla-capacity-kv --workload vla --modes kv --children 3 --repetitions 1
python3 -u "$S/run_torch_kv.py" --tag $D-vla-capacity-alone --workload vla --modes alone --children '15 19 21' --repetitions 1
python3 -u "$S/run_torch_kv.py" --tag $D-vla-points-own --workload vla --modes 'stack kv' --children '0 1 2' --repetitions 1
python3 -u "$S/run_torch_kv.py" --tag $D-vla-points-shared --workload vla --modes 'alone stator' --children '0 1 3 7' --repetitions 1
python3 -u "$S/run_llm_pause.py" $D-llm-pause
python3 -u "$S/run_llm_pause_copied_file.py"
python3 -u "$S/run_llm_read_only.py" $D-llm-read-only
python3 -u "$S/run_llm_shared_map.py" $D-llm-shared-map 6
python3 -u "$S/run_llm_baselines.py" $D-llm-file-maps publish 'copy demand device_merged cow_file ro_file copy_map extent' 2
python3 -u "$S/run_llm_baselines.py" $D-llm-shared-unprotected linux 'shared_plain extent' 2
python3 -u "$S/run_llm_recompute.py" $D-llm-recompute 2 8
