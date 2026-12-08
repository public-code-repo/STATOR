import importlib.util, sys
from pathlib import Path
import paths
spec = importlib.util.spec_from_file_location('v3', str(Path(paths.REPO) / 'script_example/03_hand_over_fork_and_agent_trees/run_hand_over.py'))
v3 = importlib.util.module_from_spec(spec); sys.dont_write_bytecode = True; spec.loader.exec_module(v3)
real = v3.mode_environment
def mode_environment(mode, mount):
    if mode == 'shared_map':
        env = real('extent', mount); env.update(STATOR_KV_SHARED='1', STATOR_KV_TOUCH='0', STATOR_KV_POPULATE='0'); return env
    return real(mode, mount)
v3.mode_environment = mode_environment
v3.ESTIMATE['shared_map'] = v3.ESTIMATE['extent']
if __name__ == '__main__':
    sys.argv = ['run', '--tag', sys.argv[1], '--engine', 'linux', '--model', str(Path(paths.MODELS) / 'Qwen2.5-7B-Instruct-Q4_K_M.gguf'), '--modes', 'shared_map extent', '--cells', '8:320', '--repetitions', sys.argv[2]]
    v3.main()
