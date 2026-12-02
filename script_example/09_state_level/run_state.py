import argparse, hashlib, importlib.util, json, os, subprocess, sys, time
from pathlib import Path
import paths
ROOT = Path(paths.ROOT)
TORCH = Path(paths.CODE) / 'torch'
spec = importlib.util.spec_from_file_location('t', (Path(paths.REPO) / 'script_example/08_multimodal_models/run_torch_hand_over.py')); t = importlib.util.module_from_spec(spec)
sys.dont_write_bytecode = True; spec.loader.exec_module(t); v3 = t.v3
LAYOUT = {'llm': (56, 32768, 1024, 16320), 'vlm': (56, 32768, 1024, 16683), 'audio': (60, 16384, 2048, 11422), 'video': (60, 32760, 3072, 18720), 'vla': (72, 4096, 2048, 3005)}
for g in (0.25, 0.5, 1, 2, 4, 8):
    n = int(g * 2**30 / (64 * 4096)); LAYOUT[f'{g:g}g'] = (64, 2 * n, 4096, n)
MODES = 'copy device copied_file cow_map shared_map read_only stator'


def run_case(args, result, mounts, r, layout, mode, n):
    tensors, rows, rowbytes, published = LAYOUT[layout]
    if args.published: published = args.published
    case = result/f'r{r:02d}-{layout}-{mode}-n{n}'; case.mkdir(); out = case/'out'; out.mkdir()
    small = mode.endswith('_4k'); real = mode.removesuffix('_4k'); mount = mounts['small' if small else 'huge']
    env = t.environment(); env['STATE_GO'] = str(case/'go')
    if args.stray >= 0: env['STATE_STRAY'] = str(args.stray)
    tail = ['chain', real, mount/'rows', case/'state', out, tensors, rows, rowbytes, args.root, args.depth, args.segment, 0] if args.variant == 'chain' else \
           ['parent', real, mount/'rows', case/'state', out, tensors, rows, rowbytes, published, n, args.append] + ([args.forks] if args.variant == 'forks' else [])
    cmd = [t.PY, str(TORCH/'state_bench_chains.py'), *map(str, tail)]
    rec = {'case': case.name, 'run': r, 'layout': layout, 'mode': mode, 'children': n, 'command': cmd, 'published': published, 'bytes': published * rowbytes * tensors}
    f0 = v3.bh_snapshot(); f1 = None; start = time.monotonic(); proc = None; before = v3.meminfo()['MemAvailable']; low = before
    try:
        with (case/'parent.out').open('w') as o, (case/'parent.err').open('w') as e:
            proc = subprocess.Popen(cmd, env=env, stdout=o, stderr=e, start_new_session=True)
            while proc.poll() is None:
                low = min(low, v3.meminfo()['MemAvailable'])
                if f1 is None and t.lines(case/'parent.out', 'PUBLISHED'):
                    f1 = v3.bh_snapshot(); (case/'go').touch()
                if time.monotonic() - start > args.timeout or low < args.guard_gib * 2**30: v3.kill_group(proc); rec['aborted'] = True; break
                time.sleep(.02)
            rc = proc.wait(timeout=60)
        f2 = v3.bh_snapshot()
        rec.update(exit=rc, status='ok' if rc == 0 and not rec.get('aborted') else 'failed', faults=v3.bh_delta(f1 or f0, f2), peak_drop_bytes=before - low,
                   published_out=t.lines(case/'parent.out', 'PUBLISHED'), parent=t.lines(case/'parent.out', 'RESULT'),
                   child_results=[x[0] for x in (t.lines(f, 'RESULT') for f in sorted(out.glob('child.*')) if not f.name.endswith('.err')) if x],
                   levels=[x[0] for x in (t.lines(f, 'RESULT') for f in sorted(out.glob('level.*')) if not f.name.endswith('.err')) if x])
        if rec['status'] == 'ok' and rec['parent'] and any(rec['parent'][0].get('codes', [])): rec['status'] = 'failed'
    finally:
        if proc is not None and proc.poll() is None: v3.kill_group(proc)
        for f in [*mounts['huge'].glob('rows*'), *mounts['small'].glob('rows*'), *case.glob('state*'), case/'go']:
            if f.is_file(): f.unlink()
        v3.write_json(case/'result.json', rec)
    return rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tag', required=True); p.add_argument('--variant', choices=['share', 'forks', 'chain'], default='share')
    p.add_argument('--layouts', default='llm'); p.add_argument('--modes', default=MODES); p.add_argument('--children', default='8'); p.add_argument('--repetitions', type=int, default=6)
    p.add_argument('--append', type=int, default=1024); p.add_argument('--forks', type=int, default=8); p.add_argument('--depth', type=int, default=4); p.add_argument('--segment', type=int, default=1024); p.add_argument('--root', type=int, default=4096)
    p.add_argument('--published', type=int, default=0); p.add_argument('--stray', type=int, default=-1); p.add_argument('--guard-gib', type=float, default=10); p.add_argument('--timeout', type=float, default=600)
    args = p.parse_args()
    if subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip(): raise SystemExit('another CUDA process is active')
    result = ROOT/'results'/args.tag; result.mkdir(); mounts = {k: result/k for k in ('huge', 'small')}; mounted = []
    sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
    v3.write_json(result/'metadata.json', {'arguments': vars(args), 'layouts': LAYOUT, 'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                  'sources': {f.name: sha(f) for f in (TORCH/'state_bench_chains.py', TORCH/'stator_torch_layouts.py', Path(__file__))}})
    anchor = None; records = []; modes = args.modes.split()
    try:
        for k, m in mounts.items():
            m.mkdir(); subprocess.run(['sudo', '-n', 'mount', '-t', 'tmpfs', '-o', f"huge={'always' if k == 'huge' else 'never'},size=60g,uid={os.getuid()},gid={os.getgid()}", 'tmpfs', str(m)], check=True); mounted.append(m)
        with (result/'anchor.log').open('w') as log:
            anchor = subprocess.Popen([t.ANCHOR, 'hold', '86400'], env=os.environ | {'CUDA_VISIBLE_DEVICES': v3.GPU}, stdout=log, stderr=log, start_new_session=True)
        limit = time.monotonic() + 30
        while not v3.bh_snapshot():
            if anchor.poll() is not None or time.monotonic() > limit: raise RuntimeError('no CUDA anchor')
            time.sleep(.1)
        for r in range(1, args.repetitions + 1):
            order = modes[(r-1) % len(modes):] + modes[:(r-1) % len(modes)]
            for layout in args.layouts.split():
                for n in map(int, args.children.split()):
                    for mode in order:
                        rec = run_case(args, result, mounts, r, layout, mode, n); records.append(rec); v3.write_json(result/'cases.json', records)
                        c = [x for x in rec.get('child_results', []) + rec.get('levels', []) if not x.get('stray')]
                        m = lambda k: sum(x.get(k, 0) for x in c) / max(1, len(c)); p0 = (rec.get('published_out') or [{}])[0]; q = (rec.get('parent') or [{}])[0]
                        print('END', rec['case'], rec['status'], 'pause', [round(x, 1) for x in p0.get('pauses_ms', [])], 'attach %.1f first %.1f again %.1f append %.1f' % (m('attach_ms'), m('first_read_ms'), m('second_read_ms'), m('append_ms')),
                              'system_GiB %.2f children %.2f parent %.2f' % (q.get('system_bytes', 0)/2**30, q.get('state_bytes', 0)/2**30, q.get('parent_bytes', 0)/2**30), 'faults', rec.get('faults'), 'intact', sum(bool(x.get('rows_intact')) for x in c), 'of', len(c), flush=True)
        v3.write_json(result/'completion.json', {'cases': len(records), 'ok': sum(x['status'] == 'ok' for x in records)})
    finally:
        v3.kill_group(anchor)
        for m in mounted:
            for f in m.glob('*'): f.unlink()
            subprocess.run(['sudo', '-n', 'umount', str(m)], check=True); m.rmdir()


if __name__ == '__main__': main()
