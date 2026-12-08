import importlib.util, sys
from pathlib import Path
import paths
spec = importlib.util.spec_from_file_location('v3', str(Path(paths.REPO) / 'script_example/03_hand_over_fork_and_agent_trees/run_hand_over.py'))
v3 = importlib.util.module_from_spec(spec); sys.dont_write_bytecode = True; spec.loader.exec_module(v3)
real = v3.mode_environment
def mode_environment(mode, mount):
    if mode == 'cow_file': env = real('copy_map', mount); env['STATOR_KV_COW'] = '2'; return env
    if mode == 'ro_file': env = real('copy_map', mount); env.update(STATOR_KV_TOUCH='0', STATOR_KV_POPULATE='0'); return env
    if mode == 'shared_plain':
        env = real('extent', mount)
        env.update(STATOR_KV_SHARED='1', STATOR_KV_TOUCH='0', STATOR_KV_POPULATE='0', STATOR_KV_PUBLISH_PLAIN='1', LD_LIBRARY_PATH=str(Path(paths.ENGINES) / 'linux_unprotected/build/bin')); return env
    return real(mode, mount)
v3.mode_environment = mode_environment; v3.ESTIMATE.update(cow_file=v3.ESTIMATE['writable_no_read'], ro_file=v3.ESTIMATE['extent'], shared_plain=v3.ESTIMATE['extent'])
if __name__ == '__main__':
    tag, engine, modes, reps = sys.argv[1:5]
    sys.argv = ['run', '--tag', tag, '--engine', 'linux' if engine == 'linux' else 'publish', '--model', str(Path(paths.MODELS) / 'Qwen2.5-7B-Instruct-Q4_K_M.gguf'), '--modes', modes, '--cells', '8:320', '--repetitions', reps]
    v3.main()
