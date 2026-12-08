import argparse, csv, hashlib, importlib.util, json, os, subprocess, sys, time
from pathlib import Path
import paths

ROOT = Path(paths.ROOT)
TORCH = Path(paths.CODE) / 'torch'
V3 = Path(str(Path(paths.REPO) / 'script_example/03_hand_over_fork_and_agent_trees/run_hand_over.py'))
spec = importlib.util.spec_from_file_location('v3', V3)
v3 = importlib.util.module_from_spec(spec); sys.dont_write_bytecode = True; spec.loader.exec_module(v3)
ANCHOR = str(Path(paths.BIN) / 'linux_share_probe')
V, A = ROOT/'models/Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf', ROOT/'models/Voxtral-Mini-3B-2507-Q4_K_M.gguf'
MODELS = {'vlm': (V, ROOT/'workloads/media/vlm_list.txt', ROOT/'workloads/media/vlm_tasks.txt', 32768),
          'vlm10': (V, ROOT/'workloads/media/vlm10_list.txt', ROOT/'workloads/media/vlm_tasks.txt', 8192),
          'vlm20': (V, ROOT/'workloads/media/vlm20_list.txt', ROOT/'workloads/media/vlm_tasks.txt', 16384),
          'vlm80': (V, ROOT/'workloads/media/vlm80_list.txt', ROOT/'workloads/media/vlm_tasks.txt', 65536),
          'audio': (A, ROOT/'workloads/media/audio_list.txt', ROOT/'workloads/media/audio_tasks.txt', 16384)}
MODES = 'copy demand device_merged writable_no_read read_only copy_map extent alone stack'


def environment(mode, mount):
    if mode in ('cow_file', 'ro_file'):
        env = v3.mode_environment('copy_map', mount)
        env.update({'cow_file': {'STATOR_KV_COW': '2'}, 'ro_file': {'STATOR_KV_TOUCH': '0', 'STATOR_KV_POPULATE': '0'}}[mode])
    elif mode == 'shared_plain':
        env = v3.mode_environment('extent', mount)
        env.update(STATOR_KV_SHARED='1', STATOR_KV_TOUCH='0', STATOR_KV_POPULATE='0', STATOR_KV_PUBLISH_PLAIN='1', LD_LIBRARY_PATH=str(ROOT/'engines/linux_unprotected/build/bin'))
    elif mode == 'shared_map':
        env = v3.mode_environment('extent', mount)
        env.update(STATOR_KV_SHARED='1', STATOR_KV_TOUCH='0', STATOR_KV_POPULATE='0')
    elif mode in ('no_read', 'no_populate', 'writable', 'grow_1024', 'grow_4096', 'grow_all'):
        env = v3.mode_environment('extent', mount)
        env.update({'no_read': {'STATOR_KV_TOUCH': '0'}, 'no_populate': {'STATOR_KV_POPULATE': '0'}, 'writable': {'STATOR_KV_COW': '1'},
                    'grow_1024': {'STATOR_KV_GROW': '1024'}, 'grow_4096': {'STATOR_KV_GROW': '4096'}, 'grow_all': {}}[mode])
        if mode == 'grow_all': del env['STATOR_KV_GROW']
    elif mode == 'copy_delta':
        env = v3.mode_environment('copy_map', mount)
        env['STATOR_KV_PUBLISH_COPY'] = '2'
    elif mode == 'read_only':
        env = v3.mode_environment('extent', mount)
        env.update(STATOR_KV_TOUCH='0', STATOR_KV_POPULATE='0')
    elif mode in ('alone', 'stack'):
        env = v3.mode_environment('copy', mount)
        if mode == 'stack': del env['STATOR_HOST_PTR']
    else:
        env = v3.mode_environment(mode, mount)
    env['STATOR_FATTN_HOST_GQA'] = '2'
    return env


def run_case(args, result, mount, run, mode, count):
    model, listing, tasks, context = MODELS[args.workload]
    name = f'r{run:02d}-{mode}-n{count}'
    case = result/name; case.mkdir(); (case/'timing').mkdir(); (case/'out').mkdir()
    state, go = case/'state', case/'go'
    env = environment(mode, mount); env.update(STATOR_TIMING_DIR=str(case/'timing'), STATOR_TRACE='1')
    binary = str(ROOT/'bin/timed'/('media_stream' if args.variant == 'stream' else 'media_hand_over' + ('_linux' if mode == 'shared_plain' else args.engine)))
    alone = mode in ('alone', 'stack')
    commands = ([[binary, 'alone', str(model), str(context), str(listing), str(tasks), str(i), str(args.tokens)] for i in range(count)]
                if alone else [[binary, 'parent', str(model), str(context), str(listing), str(state), str(args.tokens),
                                str(go), str(case/'out'), str(tasks), str(count)]])
    record = {'case': name, 'run': run, 'mode': mode, 'children': count, 'workload': args.workload, 'context': context,
              'commands': commands, 'environment': {k: v for k, v in env.items() if k.startswith(('LLAMA_', 'GGML_', 'CUDA_'))}}
    subprocess.run(['sudo', '-n', 'sh', '-c', 'echo 1 > /proc/sys/vm/drop_caches'], check=True)
    with model.open('rb') as f:
        while f.read(8 << 20): pass
    time.sleep(.5)
    before = v3.meminfo(); lowest = before['MemAvailable']; lowest_children = None
    fault0 = v3.bh_snapshot(); fault1 = None; published = False; aborted = None; release_ns = None
    t0 = time.monotonic_ns(); procs = []; files = []
    try:
        for i, cmd in enumerate(commands):
            out = (case/'out'/f'child.{i}' if alone else case/'parent.out').open('w'); err = (case/f'p{i}.err').open('w'); files += [out, err]
            procs.append(subprocess.Popen(cmd, env=env, stdout=out, stderr=err, start_new_session=True))
        with (case/'samples.jsonl').open('w') as samples:
            while any(p.poll() is None for p in procs):
                now = time.monotonic_ns(); av = v3.meminfo()['MemAvailable']; lowest = min(lowest, av)
                if published: lowest_children = min(lowest_children, av)
                samples.write(json.dumps({'mono_ns': now, 'mem_available': av, 'released': published}) + '\n')
                if av < args.guard_gib * 1024**3: aborted = 'guard'
                if (now - t0) / 1e9 > args.timeout: aborted = 'timeout'
                if aborted:
                    for p in procs: v3.kill_group(p)
                    break
                if not alone and not published and v3.tagged(case/'parent.out', 'PUBLISHED'):
                    fault1 = v3.bh_snapshot(); record['before_children_available'] = av; lowest_children = av
                    release_ns = time.monotonic_ns(); go.touch(); published = True
                time.sleep(.05)
        rcs = [p.wait(timeout=60) for p in procs]
        fault2 = v3.bh_snapshot()
        record.update(exit=rcs, status=aborted or ('ok' if not any(rcs) else 'failed'), peak_drop_bytes=before['MemAvailable'] - lowest,
                      total_peak_accounted_bytes=before['MemAvailable'] - lowest + (0 if mode == 'stack' else model.stat().st_size),
                      child_peak_drop_bytes=record['before_children_available'] - lowest_children if published else before['MemAvailable'] - lowest,
                      gpu_faults_total=v3.bh_delta(fault0, fault2), gpu_faults_children=v3.bh_delta(fault1, fault2) if fault1 else v3.bh_delta(fault0, fault2),
                      wall_s=(time.monotonic_ns() - t0) / 1e9)
        if record['status'] != 'ok': return record
        outs = [case/'out'/f'child.{i}' for i in range(count)]
        record['published'] = v3.tagged(case/'parent.out', 'PUBLISHED')
        record['child_results'] = [v3.tagged(p, 'RESULT') for p in outs]
        record['child_text_sha256'] = [v3.text_hash(p) for p in outs]
        record['parent_text_sha256'] = v3.text_hash(case/'parent.out')
        if any(len(x) != 1 for x in record['child_results']):
            record['status'] = 'failed'; return record
        record['child_ttft_ms'] = [float(x[0]['first_token_ms']) for x in record['child_results']]
        record['child_attach_ms'] = [float(x[0]['context_ms']) + float(x[0]['state_ms']) for x in record['child_results']]
        record['child_tps'] = [float(x[0]['generation_tps']) for x in record['child_results']]
        traces = v3.load_trace(case/'timing')
        if not alone:
            pt = traces[procs[0].pid]
            record['publish_all_ms'] = [float(x['publish_ms']) for x in record['published']]
            record['publish_rows'] = [int(x['prefix_tokens']) for x in record['published']]
            record['publish_ms'] = record['publish_all_ms'][0]
            record['prefix_rows'] = int(record['published'][0]['prefix_tokens'])
            record['prefix_ms'] = float(record['published'][0]['prefix_ms'])
            gens = [v3.generation(e, args.tokens) for pid, e in traces.items() if pid != procs[0].pid]
            record['all_first_token_after_release_ms'] = (max(g['first_token_ns'] for g in gens) - release_ns) / 1e6
        else:
            gens = [v3.generation(e, args.tokens) for e in traces.values()]
        record['children_window_tps'] = v3.generation_window_tps(gens)
    finally:
        for p in procs: v3.kill_group(p) if p.poll() is None else None
        for f in files: f.close()
        for owned in [state, go, *mount.glob('kv*'), *case.glob('state.*')]:
            if owned.is_file(): owned.unlink()
        v3.write_json(case/'result.json', record)
    return record


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tag', required=True); p.add_argument('--variant', choices=['handover', 'stream'], default='handover'); p.add_argument('--engine', default='')
    p.add_argument('--workload', choices=list(MODELS), required=True)
    p.add_argument('--modes', default=MODES); p.add_argument('--children', default='8'); p.add_argument('--repetitions', type=int, default=6)
    p.add_argument('--tokens', type=int, default=64); p.add_argument('--guard-gib', type=float, default=12); p.add_argument('--timeout', type=float, default=1500)
    args = p.parse_args()
    if subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip():
        raise SystemExit('another CUDA process is active')
    result = ROOT/'results'/args.tag; result.mkdir(); mount = result/'tmpfs'; mount.mkdir()
    sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
    v3.write_json(result/'metadata.json', {'arguments': vars(args), 'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        'driver_sha256': {f.name: sha(f) for f in sorted((ROOT/'bin/timed').glob('mm_*')) if f.is_file()}, 'mtmd_sha256': sha(ROOT/'bin/timed/libmtmd.so'), 'runner_sha256': sha(__file__), 'v3_sha256': sha(V3),
        'libllama_sha256': sha(str(Path(paths.ENGINES) / 'publish/build/bin/libllama.so')), 'libggml_cuda_sha256': sha(str(Path(paths.ENGINES) / 'publish/build/bin/libggml-cuda.so'))})
    records = []; anchor = None; mounted = False; modes = args.modes.split()
    try:
        subprocess.run(['sudo', '-n', 'mount', '-t', 'tmpfs', '-o', f'huge=always,size=8192m,uid={os.getuid()},gid={os.getgid()}', 'tmpfs', str(mount)], check=True); mounted = True
        with (result/'anchor.log').open('w') as log:
            anchor = subprocess.Popen([ANCHOR, 'hold', '86400'], env=os.environ | {'CUDA_VISIBLE_DEVICES': v3.GPU}, stdout=log, stderr=log, start_new_session=True)
        limit = time.monotonic() + 30
        while not v3.bh_snapshot():
            if anchor.poll() is not None or time.monotonic() > limit: raise RuntimeError('no CUDA anchor')
            time.sleep(.1)
        for r in range(1, args.repetitions + 1):
            order = modes[(r-1) % len(modes):] + modes[:(r-1) % len(modes)]
            for n in map(int, args.children.split()):
                for mode in order:
                    rec = run_case(args, result, mount, r, mode, n); records.append(rec); v3.write_json(result/'cases.json', records)
                    t = rec.get('child_ttft_ms') or [0]
                    print('END', rec['case'], rec['status'], 'mem_GiB %.2f child_GiB %.2f' % (rec.get('total_peak_accounted_bytes', 0)/2**30, rec.get('child_peak_drop_bytes', 0)/2**30),
                          'publish_ms', [round(x, 1) for x in rec.get('publish_all_ms') or []], 'ttft_ms %.0f' % (sum(t)/len(t)), 'faults', rec.get('gpu_faults_children'), 'tps', rec.get('children_window_tps'), 'wall_s %.0f' % rec.get('wall_s', 0), flush=True)
        ref = {}
        for rec in records:
            if rec['mode'] == 'copy' and rec['status'] == 'ok': ref[(rec['run'], rec['children'])] = rec['child_text_sha256']
        same = [(rec['case'], rec.get('child_text_sha256') == ref.get((rec['run'], rec['children']))) for rec in records]
        v3.write_json(result/'completion.json', {'cases': len(records), 'ok': sum(r['status'] == 'ok' for r in records), 'text_equal_to_copy': same})
        print('TEXT_DIFFERS', [c for c, s in same if not s], flush=True)
    finally:
        v3.kill_group(anchor)
        if mounted: subprocess.run(['sudo', '-n', 'umount', str(mount)], check=True)
        mount.rmdir()


if __name__ == '__main__': main()
