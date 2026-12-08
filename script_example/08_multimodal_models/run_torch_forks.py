import argparse, hashlib, importlib.util, json, os, subprocess, sys, time
from pathlib import Path
import paths

ROOT = Path(paths.ROOT)
TORCH = Path(paths.CODE) / 'torch'
V3 = Path(str(Path(paths.REPO) / 'script_example/03_hand_over_fork_and_agent_trees/run_hand_over.py'))
spec = importlib.util.spec_from_file_location('v3', V3); v3 = importlib.util.module_from_spec(spec)
sys.dont_write_bytecode = True; spec.loader.exec_module(v3)
PY = str(ROOT/'ext/venv-models/bin/python'); ANCHOR = str(Path(paths.BIN) / 'linux_share_probe')
SP = str(Path(paths.ROOT) / 'ext/venv-torch/lib/python3.12/site-packages')
LIBS = f'{SP}/nvpl/lib:{SP}/nvidia/cu13/lib:/usr/local/cuda-13.0/targets/sbsa-linux/lib'
WEIGHTS = {'video': 'self_forcing_bf16.safetensors', 'vla': 'alpamayo_bf16.safetensors'}
SCRIPT = {'forks': 'video_live_fork.py', 'tree': 'video_agent_tree.py', 'batch': 'wan_batch.py', 'len': 'video_hand_over.py'}
MODES = 'copy device copied_file cow_map shared_map read_only stator alone'


def lines(path, tag):
    if not path.exists(): return []
    return [json.loads(l[len(tag) + 1:]) for l in path.read_text(errors='replace').splitlines() if l.startswith(tag + ' ')]


def environment():
    env = {k: v for k, v in os.environ.items() if k not in ('LD_PRELOAD',)}
    env.update(CUDA_VISIBLE_DEVICES=v3.GPU, LD_LIBRARY_PATH=LIBS, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1')
    return env


def publish_weights(workload, mount):
    target = mount/'weights'
    code = ("import sys;sys.path.insert(0,'%s');import torch,stator_torch as st;from safetensors import safe_open\n"
            "with safe_open('%s',framework='pt') as f: st.publish_weights({k:f.get_tensor(k) for k in f.keys()},'%s')") % (TORCH, ROOT/'models'/WEIGHTS[workload], target)
    subprocess.run([PY, '-c', code], check=True, env=environment())
    return target


def run_case(args, result, mount, weights, run, mode, count):
    script = SCRIPT[args.variant]
    leaders, leaves = (int(x) for x in args.shape.split('x')) if args.variant == 'tree' else (0, 0)
    if args.variant == 'tree': count = leaders * leaves
    case = result/f'r{run:02d}-{mode}-n{count}'; case.mkdir(); (case/'out').mkdir()
    real = 'alone' if mode == 'stack' else mode
    env = environment()
    if mode == 'stack': env['STATOR_OWN_WEIGHTS'] = '1'
    if args.stray >= 0: env['STATOR_STRAY'] = str(args.stray)
    rows, state, go = mount/'rows', case/'state', case/'go'
    env['STATOR_FORKS'] = str(count)
    tail = {'forks': [count], 'tree': [leaders, leaves], 'batch': [count, 12, 21], 'len': [count, args.branch, args.branch + 3]}[args.variant]
    cmd = [PY, str(TORCH/script), 'root' if args.variant == 'tree' else 'parent', real, str(weights), str(rows), str(state), str(go), str(case/'out'), *map(str, tail)]
    record = {'case': case.name, 'run': run, 'mode': mode, 'children': count, 'workload': args.workload, 'command': cmd, 'stray': args.stray}
    subprocess.run(['sudo', '-n', 'sh', '-c', 'echo 1 > /proc/sys/vm/drop_caches'], check=True); time.sleep(.5)
    before = v3.meminfo()['MemAvailable']; lowest = before; low_child = None; aborted = None; published = False; release = None
    f0 = v3.bh_snapshot(); f1 = None; t0 = time.monotonic_ns(); proc = None
    try:
        with (case/'parent.out').open('w') as out, (case/'parent.err').open('w') as err, (case/'samples.jsonl').open('w') as samples:
            proc = subprocess.Popen(cmd, env=env, stdout=out, stderr=err, start_new_session=True)
            while proc.poll() is None:
                now = time.monotonic_ns(); av = v3.meminfo()['MemAvailable']; lowest = min(lowest, av)
                if published: low_child = min(low_child, av)
                samples.write(json.dumps({'mono_ns': now, 'mem_available': av, 'released': published}) + '\n')
                if av < args.guard_gib * 2**30: aborted = 'guard'
                if (now - t0) / 1e9 > args.timeout: aborted = 'timeout'
                if aborted: v3.kill_group(proc); break
                if not published and lines(case/'parent.out', 'PUBLISHED'):
                    f1 = v3.bh_snapshot(); record['before_children_available'] = av; low_child = av
                    release = time.monotonic_ns(); go.touch(); published = True
                time.sleep(.05)
            rc = proc.wait(timeout=60)
        f2 = v3.bh_snapshot()
        record.update(exit=rc, status=aborted or ('ok' if rc == 0 else 'failed'), peak_drop_bytes=before - lowest,
                      total_peak_accounted_bytes=before - lowest + (0 if mode == 'stack' else weights.stat().st_size),
                      child_peak_drop_bytes=record.get('before_children_available', before) - (low_child if low_child is not None else lowest),
                      gpu_faults_total=v3.bh_delta(f0, f2), gpu_faults_children=v3.bh_delta(f1, f2) if f1 else None, wall_s=(time.monotonic_ns() - t0) / 1e9)
        record['published'] = lines(case/'parent.out', 'PUBLISHED'); record['parent'] = lines(case/'parent.out', 'RESULT')
        record['child_results'] = [lines(case/'out'/f'child.{i}', 'RESULT') for i in range(count)]
        if record['status'] == 'ok' and (any(record['parent'][0]['codes']) or any(len(x) != 1 for x in record['child_results'])):
            record['status'] = 'failed'
        if record['status'] == 'ok':
            c = [x[0] for x in record['child_results']]
            record['publish_all_ms'] = [x['pause_ms'] for x in record['published']]
            record['leaders'] = [lines(case/'out'/f'leader.{i}', 'RESULT') for i in range(leaders)]
            record['leader_published'] = [lines(case/'out'/f'leader.{i}', 'PUBLISHED') for i in range(leaders)]
            record.update(publish_ms=record['published'][0]['pause_ms'], child_outputs=[x['latents'] for x in c], parent_output=record['parent'][0]['latents'],
                          child_attach_ms=[x['attach_ms'] for x in c], child_first_ms=[x['first_ms'] for x in c],
                          all_first_after_release_ms=(max(x['first_ns'] for x in c) - release) / 1e6, all_done_after_release_ms=(max(x['done_ns'] for x in c) - release) / 1e6)
    finally:
        if proc is not None and proc.poll() is None: v3.kill_group(proc)
        for owned in [*mount.glob('rows*'), *case.glob('state*.rows'), *case.glob('state*.latents'), go]:
            if owned.is_file(): owned.unlink()
        v3.write_json(case/'result.json', record)
    return record


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tag', required=True); p.add_argument('--workload', choices=list(WEIGHTS), default='video')
    p.add_argument('--variant', choices=list(SCRIPT), required=True); p.add_argument('--shape', default='2x3'); p.add_argument('--branch', type=int, default=12)
    p.add_argument('--modes', default=MODES); p.add_argument('--children', default='8'); p.add_argument('--repetitions', type=int, default=6)
    p.add_argument('--stray', type=int, default=-1, help='this child makes its prefix writable and its GPU writes zeros over it')
    p.add_argument('--guard-gib', type=float, default=10); p.add_argument('--timeout', type=float, default=2400)
    args = p.parse_args()
    if subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip(): raise SystemExit('another CUDA process is active')
    result = ROOT/'results'/args.tag; result.mkdir(); mount = result/'tmpfs'; mount.mkdir()
    sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
    v3.write_json(result/'metadata.json', {'arguments': vars(args), 'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                  'sources': {f.name: sha(f) for f in sorted((TORCH).glob('*.py'))}, 'runner_sha256': sha(__file__), 'v3_sha256': sha(V3)})
    records = []; anchor = None; mounted = False; modes = args.modes.split()
    try:
        subprocess.run(['sudo', '-n', 'mount', '-t', 'tmpfs', '-o', f'huge=always,size=40g,uid={os.getuid()},gid={os.getgid()}', 'tmpfs', str(mount)], check=True); mounted = True
        with (result/'anchor.log').open('w') as log:
            anchor = subprocess.Popen([ANCHOR, 'hold', '86400'], env=os.environ | {'CUDA_VISIBLE_DEVICES': v3.GPU}, stdout=log, stderr=log, start_new_session=True)
        limit = time.monotonic() + 30
        while not v3.bh_snapshot():
            if anchor.poll() is not None or time.monotonic() > limit: raise RuntimeError('no CUDA anchor')
            time.sleep(.1)
        weights = publish_weights(args.workload, mount)
        for r in range(1, args.repetitions + 1):
            order = modes[(r-1) % len(modes):] + modes[:(r-1) % len(modes)]
            for n in map(int, args.children.split()):
                for mode in order:
                    rec = run_case(args, result, mount, weights, r, mode, n); records.append(rec); v3.write_json(result/'cases.json', records)
                    m = lambda k: sum(rec.get(k) or [0]) / max(1, len(rec.get(k) or [0]))
                    print('END', rec['case'], rec['status'], 'mem_GiB %.2f child_GiB %.2f' % (rec.get('total_peak_accounted_bytes', 0)/2**30, rec.get('child_peak_drop_bytes', 0)/2**30), 'publish_ms', [round(x, 1) for x in rec.get('publish_all_ms') or []] or None, 'leader_ms', [round(x[0]['pause_ms'], 1) for x in rec.get('leader_published') or [] if x],
                          'attach_ms %.0f first_ms %.0f' % (m('child_attach_ms'), m('child_first_ms')), 'faults', rec.get('gpu_faults_children'), 'wall_s %.0f' % rec.get('wall_s', 0), flush=True)
        ref = {(x['run'], x['children']): x.get('child_outputs') for x in records if x['mode'] == 'copy'}
        differ = [x['case'] for x in records if x.get('child_outputs') != ref.get((x['run'], x['children']))] if ref else None
        v3.write_json(result/'completion.json', {'cases': len(records), 'ok': sum(x['status'] == 'ok' for x in records), 'output_differs_from_copy': differ})
        print('OUTPUT_DIFFERS', differ, flush=True)
    finally:
        v3.kill_group(anchor)
        for f in mount.glob('*'): f.unlink()
        if mounted: subprocess.run(['sudo', '-n', 'umount', str(mount)], check=True)
        mount.rmdir()


if __name__ == '__main__': main()
