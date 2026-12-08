import time
import paths
T0 = time.monotonic_ns()
import hashlib, json, os, sys
from pathlib import Path
import torch
import stator_torch_forks as st
import video_model as rt
ROOT = Path(paths.ROOT)
TORCH = Path(paths.CODE) / 'torch'
role, mode, weights, base, state_path = sys.argv[1:6]
real = "stator" if mode == "stator_one" else mode
ms = lambda a, b: (b - a) / 1e6
born = int(os.environ.get("STATOR_SPAWN_NS", T0))
prompts = torch.load(ROOT/"models/wan_prompts.pt", map_location="cpu", weights_only=True)["embeds"]
sha = lambda t: hashlib.sha256(t.float().cpu().numpy().tobytes()).hexdigest()[:16]
model = rt.build(); torch.zeros(1, device="cuda"); t1 = time.monotonic_ns(); st.assign(model, st.attach_weights(weights)); t2 = time.monotonic_ns()
make = lambda name, state=None, own=None: st.Rows(real, f"{base}.{name}", 2 * rt.LAYERS, rt.FRAMES * rt.FRAME, (rt.HEADS, rt.DIM), torch.bfloat16, state=state, own=own)
noise = lambda seed: torch.Generator(device="cuda").manual_seed(seed)


def start(args, name):
    env = dict(os.environ, STATOR_SPAWN_NS=str(time.monotonic_ns()))
    actions = [(os.POSIX_SPAWN_OPEN, 1, f"{out_dir}/{name}", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644),
               (os.POSIX_SPAWN_OPEN, 2, f"{out_dir}/{name}.err", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)]
    return os.posix_spawn(sys.executable, [sys.executable, __file__, *map(str, args)], env, file_actions=actions)


def wait(pids):
    return [os.waitstatus_to_exitcode(os.waitpid(p, 0)[1]) for p in pids]


if role == "root":
    go, out_dir, leaders, leaves = sys.argv[6], sys.argv[7], int(sys.argv[8]), int(sys.argv[9])
    rows = make("root"); gen = rt.Generator(model, rows); gen.set_prompt(prompts[:1].cuda()); g = noise(1)
    past = torch.cat([gen.chunk(f, g) for f in (0, 3)], 1)
    torch.save(past.cpu(), state_path + ".latents")
    state = rows.publish(6 * rt.FRAME, state_path)
    print("PUBLISHED", json.dumps({"rows": 6 * rt.FRAME, "bytes": 6 * rt.FRAME * rows.row * rows.count, "pause_ms": state["pause_ms"]}), flush=True)
    while not os.path.exists(go):
        time.sleep(0.001)
    codes = wait([start(["leader", mode, weights, base, state_path, out_dir, i, leaves], f"leader.{i}") for i in range(leaders)])
    print("RESULT", json.dumps({"role": "parent", "codes": codes, "latents": sha(past)}), flush=True)
elif role == "leader":
    out_dir, me, leaves = sys.argv[6], int(sys.argv[7]), int(sys.argv[8])
    state = json.load(open(state_path))
    rows = make(f"leader{me}", state, own=f"{base}.segment{me}" if real == "stator" else None); t3 = time.monotonic_ns()
    gen = rt.Generator(model, rows); gen.set_filled(state["rows"]); gen.set_prompt(prompts[1 + me][None].cuda()); g = noise(50 + me)
    past = torch.cat([gen.chunk(f, g) for f in (6, 9)], 1)
    mine = f"{state_path}.{me}"
    torch.save(past.cpu(), mine + ".latents")
    new = rows.publish(12 * rt.FRAME, mine)
    print("PUBLISHED", json.dumps({"rows": 12 * rt.FRAME, "pause_ms": new["pause_ms"]}), flush=True)
    codes = wait([start(["leaf", mode, weights, base, mine, out_dir, me, i, leaves], f"child.{me * leaves + i}") for i in range(leaves)])
    print("RESULT", json.dumps({"role": "leader", "codes": codes, "attach_ms": ms(t2, t3), "pause_ms": new["pause_ms"], "latents": sha(past)}), flush=True)
    sys.exit(1 if any(codes) else 0)
else:
    out_dir, me, leaf, leaves = sys.argv[6], int(sys.argv[7]), int(sys.argv[8]), int(sys.argv[9])
    state = json.load(open(state_path)); index = me * leaves + leaf
    if mode == "stator_one":
        state = json.load(open(state_path.rsplit(".", 1)[0]))
    rows = make(f"leaf{index}", state); t3 = time.monotonic_ns()
    gen = rt.Generator(model, rows); gen.set_filled(state["rows"])
    if mode == "stator_one":
        gen.set_prompt(prompts[1 + me][None].cuda())
        past = torch.load(state_path + ".latents", weights_only=True).cuda()
        for f in (6, 9):
            gen.context(past[:, f - 6:f - 3], f)
        torch.cuda.synchronize()
    t4 = time.monotonic_ns()
    gen.set_prompt(prompts[1 + (index + 3) % 8][None].cuda())
    mark = {}
    out = gen.chunk(12, noise(100 + index), lambda: mark.setdefault("t", time.monotonic_ns()))
    torch.cuda.synchronize(); done = time.monotonic_ns()
    print("RESULT", json.dumps({"role": "child", "index": index, "weights_ms": ms(t1, t2), "attach_ms": ms(t2, t3), "rebuild_ms": ms(t3, t4), "first_ms": ms(born, mark["t"]), "first_after_attach_ms": ms(t3, mark["t"]), "generate_ms": ms(t4, done), "latents": sha(out), "first_ns": mark["t"], "done_ns": done}), flush=True)
