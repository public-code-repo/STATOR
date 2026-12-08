import json
import math
import sys
from pathlib import Path

T = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365}
STATOR = ('extent', 'stator')


def mean(xs):
    return sum(xs) / len(xs)


def ci(xs):
    if len(xs) < 2: return float('nan')
    m = mean(xs)
    return T.get(len(xs) - 1, 2.0) * math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1) / len(xs))


def values(r):
    c = [x[0] for x in r['child_results']]
    first = r.get('child_ttft_ms') or r.get('child_first_ms')
    gen = [x.get('generation_tps') for x in c]
    out = {'pause_ms': r.get('publish_ms'), 'child_GiB': r['child_peak_drop_bytes'] / 2**30, 'total_GiB': r['total_peak_accounted_bytes'] / 2**30,
           'first_ms': mean(first), 'first_max_ms': max(first), 'attach_ms': mean(r['child_attach_ms']), 'Mfaults': (r.get('gpu_faults_children') or 0) / 1e6}
    if gen[0] is not None: out['tps'] = mean([float(x) for x in gen])
    if 'generate_ms' in c[0]: out['gen_s'] = mean([x['generate_ms'] for x in c]) / 1e3
    if 'first_after_attach_ms' in c[0]: out['after_attach_ms'] = mean([x['first_after_attach_ms'] for x in c])
    p = (r.get('published') or [{}])[0]
    if p.get('prefix_ms') is not None: out['prefix_s'] = float(p['prefix_ms']) / 1e3
    return out


def main():
    for d in sys.argv[1:]:
        cases = json.loads((Path(d)/'cases.json').read_text())
        print(f'\n== {Path(d).name}: {len(cases)} cases, not ok: {[(c["case"], c["status"]) for c in cases if c["status"] != "ok"]}')
        for n in sorted({c['children'] for c in cases}):
            by = {}
            for c in cases:
                if c['status'] == 'ok' and c['children'] == n: by.setdefault(c['mode'], {})[c['run']] = c
            ref = next((m for m in STATOR if m in by), None)
            keys = ['pause_ms', 'child_GiB', 'total_GiB', 'first_ms', 'first_max_ms', 'attach_ms', 'after_attach_ms', 'Mfaults', 'tps', 'gen_s', 'prefix_s']
            print(f'-- {n} children; mean +- CI95, (x STATOR)')
            for mode, runs in by.items():
                v = {k: values(c) for k, c in runs.items()}
                line = f'{mode:17s} n={len(runs)}'
                for key in keys:
                    xs = [x[key] for x in v.values() if x.get(key) is not None]
                    if not xs: continue
                    line += f' | {key} {mean(xs):.4g}+-{ci(xs):.2g}'
                    if ref and mode != ref and key in ('pause_ms', 'child_GiB', 'total_GiB', 'first_ms', 'attach_ms', 'after_attach_ms', 'tps', 'gen_s'):
                        pairs = [x[key] / values(by[ref][k])[key] for k, x in v.items() if k in by[ref] and x.get(key) is not None and values(by[ref][k]).get(key)]
                        if pairs: line += f' ({mean(pairs):.2f}x)'
                print(line)
            copies = by.get('copy', {})
            def out(c): return c.get('child_outputs') or c.get('child_text_sha256')
            for mode, runs in by.items():
                same = [sum(a == b for a, b in zip(out(c), out(copies[k]))) for k, c in runs.items() if k in copies]
                if same: print(f'   outputs equal to copy, {mode}: {sum(same)} of {n * len(same)}')


main()
