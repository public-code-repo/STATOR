import importlib.util, sys, time, subprocess
from pathlib import Path
import paths
spec = importlib.util.spec_from_file_location('v3', str(Path(paths.REPO) / 'script_example/03_hand_over_fork_and_agent_trees/run_hand_over.py'))
v3 = importlib.util.module_from_spec(spec); sys.dont_write_bytecode = True; spec.loader.exec_module(v3)
if __name__ == '__main__':
    sys.argv = ['run', '--tag', 'e0-llm-pause4-v1', '--engine', 'publish', '--model', str(Path(paths.MODELS) / 'Qwen2.5-7B-Instruct-Q4_K_M.gguf'), '--modes', 'copy_map extent', '--cells', '8:320', '--repetitions', '6']
    v3.main()
