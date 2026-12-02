import importlib.util, json, os, subprocess, sys, time
from pathlib import Path
import paths
spec = importlib.util.spec_from_file_location('v3', str(Path(paths.REPO) / 'script_example/03_hand_over_fork_and_agent_trees/run_hand_over.py'))
v3 = importlib.util.module_from_spec(spec); sys.dont_write_bytecode = True; spec.loader.exec_module(v3)
tag, reps, count = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
MODEL = Path(str(Path(paths.MODELS) / 'Qwen2.5-7B-Instruct-Q4_K_M.gguf'))
BIN = str(Path(paths.TIMED_BIN) / 'session_agent_extents'); LIB = str(Path(paths.ENGINES) / 'publish/build/bin')
OUT = Path(str(Path(paths.RESULTS))) / tag
OUT.mkdir(); context = 32768; TOKENS = 64; cases = []
for run in range(1, reps + 1):
    case = OUT / f'r{run:02d}-alone-n{count}'; case.mkdir(); (case / 'timing').mkdir()
    prefix = case / 'prefix.txt'; prefix.write_text(v3.PARAGRAPH * 320); task = case / 'task.txt'
    env = {k: v for k, v in os.environ.items() if not k.startswith('STATOR_KV_') and k not in ('LD_LIBRARY_PATH', 'LD_PRELOAD')}
    env.update(LD_LIBRARY_PATH=LIB, CUDA_VISIBLE_DEVICES=v3.GPU, STATOR_HOST_PTR='1', STATOR_TIMING_DIR=str(case / 'timing'), STATOR_TRACE='1')
    subprocess.run(['sudo', '-n', 'sh', '-c', 'echo 1 > /proc/sys/vm/drop_caches'], check=True)
    with MODEL.open('rb') as f:
        while f.read(8 << 20): pass
    time.sleep(.5)
    before = v3.meminfo(); lowest = before['MemAvailable']; aborted = None; procs = []; t0 = time.monotonic_ns()
    for i in range(count):
        out, err = (case / f'child.{i}').open('w'), (case / f'p{i}.err').open('w')
        procs.append(subprocess.Popen([BIN, str(MODEL), str(context), str(TOKENS), f'text:{prefix}', 'say: Summarize the text above in one sentence.', 'gen'],
                                      env=env, stdout=out, stderr=err, start_new_session=True))
    while any(p.poll() is None for p in procs):
        av = v3.meminfo()['MemAvailable']; lowest = min(lowest, av)
        if av < 12 * 1024**3: aborted = 'guard'
        if (time.monotonic_ns() - t0) / 1e9 > 900: aborted = 'timeout'
        if aborted:
            for p in procs: v3.kill_group(p)
            break
        time.sleep(.05)
    rcs = [p.wait(timeout=60) for p in procs]
    rec = {'case': case.name, 'run': run, 'mode': 'alone', 'children': count, 'status': aborted or ('ok' if not any(rcs) else 'failed'), 'exit': rcs,
           'peak_drop_bytes': before['MemAvailable'] - lowest, 'wall_s': (time.monotonic_ns() - t0) / 1e9}
    if rec['status'] == 'ok':
        traces = v3.load_trace(case / 'timing')
        first = [next(e['mono_ns'] for e in ev if e['event'] == 'token') for ev in traces.values()]
        start = [min(e['mono_ns'] for e in ev) for ev in traces.values()]
        rec['processes'] = len(traces); rec['all_first_after_launch_ms'] = (max(first) - t0) / 1e6
        rec['child_ttft_ms'] = [(f - s) / 1e6 for f, s in zip(sorted(first), sorted(start))]
        rec['child_text_sha256'] = [v3.text_hash(case / f'child.{i}') for i in range(count)]
        if len(traces) != count: rec['status'] = 'failed'
    v3.write_json(case / 'result.json', rec); cases.append(rec)
    print('END', case.name, rec['status'], 'all first', round(rec.get('all_first_after_launch_ms', -1)), 'ms', 'peak GiB', round(rec['peak_drop_bytes'] / 2**30, 2), flush=True)
    v3.write_json(OUT / 'cases.json', cases)
v3.write_json(OUT / 'completion.json', {'complete': True, 'cases': len(cases), 'ok': sum(c['status'] == 'ok' for c in cases)})
