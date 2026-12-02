set -e
: "${REPO_ROOT:?source setup_env.sh first}"
cd "$STATOR_ROOT"
mkdir -p models
while read -r repository file checksum; do
  path=models/${file##*/}
  if [[ ! -s "$path" ]]; then
    curl -fL --retry 5 --retry-delay 10 -sS -o "$path.part" "https://huggingface.co/$repository/resolve/main/$file"
    mv "$path.part" "$path"
  fi
  echo "$checksum  $path" | sha256sum --check
done <<'MODELS'
bartowski/Qwen2.5-7B-Instruct-GGUF Qwen2.5-7B-Instruct-Q4_K_M.gguf 65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423
bartowski/Qwen2.5-14B-Instruct-GGUF Qwen2.5-14B-Instruct-Q4_K_M.gguf e47ad95dad6ff848b431053b375adb5d39321290ea2c638682577dafca87c008
bartowski/Meta-Llama-3.1-8B-Instruct-GGUF Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf 7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c
ggml-org/Qwen2.5-VL-7B-Instruct-GGUF Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf 9258bf05b12686d097ff3b6b18d968ab393649780aa2b3cd67fec43d50554392
ggml-org/Qwen2.5-VL-7B-Instruct-GGUF mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf c24a7f5fcfc68286f0a217023b6738e73bea4f11787a43e8238d4bb1b8604cde
ggml-org/Voxtral-Mini-3B-2507-GGUF Voxtral-Mini-3B-2507-Q4_K_M.gguf 4705be8ec22ca23d12632f4b4a3691faa95917d90a06d3cf3c3ec0e91958f1a8
ggml-org/Voxtral-Mini-3B-2507-GGUF mmproj-Voxtral-Mini-3B-2507-Q8_0.gguf 4f24c4ef3ce929d02ed9d1cfb050ae9a7365f057c0ddec0d489580982ebe0d02
gdhe17/Self-Forcing checkpoints/self_forcing_dmd.pt a0413986d9734e02c09504e1520f5697ba6df731bb2f0f35577485e9cc8f56a3
MODELS
HF_HOME="$STATOR_ROOT/ext/hf" python3 -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen2.5-7B-Instruct-AWQ', revision='b25037543e9394b818fdfca67ab2a00ecc7dd641'))"
python3 - <<'PY'
from huggingface_hub import snapshot_download
for repository, patterns in (("Wan-AI/Wan2.1-T2V-1.3B", None), ("nvidia/Alpamayo-R1-10B", None),
                             ("Qwen/Qwen3-VL-2B-Instruct", ["*.json", "*.txt"]), ("Qwen/Qwen3-VL-8B-Instruct", ["*.json", "*.txt"])):
    print(snapshot_download(repository, local_dir=f"models/{repository.split('/')[1]}", allow_patterns=patterns))
PY
mkdir -p ext
[[ -d ext/Self-Forcing ]] || git clone --quiet https://github.com/guandeh17/Self-Forcing ext/Self-Forcing
git -C ext/Self-Forcing checkout --quiet 33593df
[[ -d ext/alpamayo ]] || git clone --quiet https://github.com/NVlabs/alpamayo ext/alpamayo
git -C ext/alpamayo checkout --quiet 11a0e01
if [[ -x ext/venv-models/bin/python ]]; then
  ext/venv-models/bin/python "$REPO_ROOT/stator_code/torch/video_prep.py"
  ext/venv-models/bin/python "$REPO_ROOT/stator_code/torch/vla_prep.py"
fi
