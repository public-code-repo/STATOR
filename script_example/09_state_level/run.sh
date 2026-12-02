set -e
: "${REPO_ROOT:?source setup_env.sh first}"
cd "$STATOR_ROOT"
S=$REPO_ROOT/script_example/09_state_level
D=${RUN_DATE:-$(date +%Y%m%d)}
A='copy demand device copied_file cow_map shared_map read_only stator'
python3 -u "$S/run_state.py" --tag $D-layouts --layouts 'llm vlm audio video vla' --modes "$A" --children 8 --repetitions 6
python3 -u "$S/run_state.py" --tag $D-size --layouts '0.25g 0.5g 1g 2g 4g 8g' --modes "$A" --children 2 --repetitions 6
python3 -u "$S/run_state.py" --tag $D-processes --layouts llm --modes "$A" --children '1 2 4 8 16 32 64' --repetitions 6
python3 -u "$S/run_state.py" --tag $D-forks --variant forks --layouts 'llm video' --modes 'copy copied_file copied_delta stator' \
  --children 8 --repetitions 6
for depth in 1 2 4 8; do
  python3 -u "$S/run_state_chains.py" --tag $D-chain$depth --variant chain --layouts llm --modes 'copy stator' --children 1 \
    --depth $depth --repetitions 6
done
python3 -u "$S/run_state_chains.py" --tag $D-steps --layouts llm --modes 'copy stator no_read no_populate writable grow_all stator_4k' --children 8
python3 -u "$S/run_state_chains.py" --tag $D-stray --layouts llm --modes "$A" --children 8 --stray 0
python3 -u "$S/run_state_chains.py" --tag $D-stray-models --layouts 'vlm audio video vla' --modes "$A" --children 8 --stray 0
python3 -u "$S/run_state_steps.py" --tag $D-file-maps-layouts --layouts 'llm vlm audio video vla' --modes 'cow_file ro_file stator' --children 8
python3 -u "$S/run_state_steps.py" --tag $D-file-maps-processes --layouts llm --modes 'cow_file ro_file stator' --children '1 2 4 8 16 32 64'
python3 -u "$S/run_state_steps.py" --tag $D-file-maps-size --layouts '0.25g 0.5g 1g 2g 4g 8g' --modes 'cow_file ro_file stator' --children 2
python3 -u "$S/run_state_steps.py" --tag $D-fault-attribution --layouts 'llm vlm audio video vla' --modes 'stator copied_file' \
  --children 8 --append 0 --repetitions 2
