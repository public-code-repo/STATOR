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
role, mode, weights, rows_path, state_path = sys.argv[1:6]
ms = lambda a, b: (b - a) / 1e6
born = int(os.environ.get("STATOR_SPAWN_NS", T0))
prompts = torch.load(ROOT/"models/wan_prompts.pt", map_location="cpu", weights_only=True)["embeds"]
sha = lambda t: hashlib.sha256(t.float().cpu().numpy().tobytes()).hexdigest()[:16]
model = rt.build(); t1 = time.monotonic_ns()
torch.zeros(1, device="cuda"); st.assign(model, st.attach_weights(weights)); t2 = time.monotonic_ns()
make = lambda state=None: st.Rows(mode, rows_path, 2 * rt.LAYERS, rt.FRAMES * rt.FRAME, (rt.HEADS, rt.DIM), torch.bfloat16, state=state)
if role == "parent":
    go, out_dir, n = sys.argv[6], sys.argv[7], int(sys.argv[8])
    rows = make(); gen = rt.Generator(model, rows); gen.set_prompt(prompts[:1].cuda())
    noise = torch.Generator(device="cuda").manual_seed(1)
    out = [gen.chunk(f, noise) for f in (0, 3)]
    children, pauses, between = [], [], []
    for k in range(n):
        frame = 6 + 3 * k
        path = f"{state_path}.{k}"
        state = rows.publish(frame * rt.FRAME, path)
        pauses.append(state["pause_ms"])
        print("PUBLISHED", json.dumps({"rows": frame * rt.FRAME, "bytes": frame * rt.FRAME * rows.row * rows.count, "pause_ms": state["pause_ms"], "fork": k}), flush=True)
        while not os.path.exists(go):
            time.sleep(0.001)
        env = dict(os.environ, STATOR_SPAWN_NS=str(time.monotonic_ns()))
        actions = [(os.POSIX_SPAWN_OPEN, 1, f"{out_dir}/child.{k}", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644),
                   (os.POSIX_SPAWN_OPEN, 2, f"{out_dir}/child.{k}.err", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)]
        children.append(os.posix_spawn(sys.executable, [sys.executable, __file__, "child", mode, weights, rows_path, path, out_dir, str(k)], env, file_actions=actions))
        if frame < rt.FRAMES:
            t = time.monotonic_ns(); out.append(gen.chunk(frame, noise)); torch.cuda.synchronize(); between.append(ms(t, time.monotonic_ns()))
    codes = [os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) for pid in children]
    print("RESULT", json.dumps({"role": "parent", "codes": codes, "latents": sha(torch.cat(out, 1)), "pauses_ms": pauses, "chunk_ms": between}), flush=True)
else:
    out_dir, index = sys.argv[6], int(sys.argv[7])
    state = json.load(open(state_path))
    rows = make(state); t3 = time.monotonic_ns()
    gen = rt.Generator(model, rows); gen.set_filled(state["rows"]); gen.set_prompt(prompts[1 + index % 8][None].cuda())
    mark = {}
    out = gen.chunk(state["rows"] // rt.FRAME, torch.Generator(device="cuda").manual_seed(100 + index), lambda: mark.setdefault("t", time.monotonic_ns()))
    torch.cuda.synchronize(); done = time.monotonic_ns()
    while len(list(Path(out_dir).glob("child.*.ready"))) < int(os.environ.get("STATOR_FORKS", "0")):
        Path(f"{out_dir}/child.{index}.ready").touch(); time.sleep(0.05)
    print("RESULT", json.dumps({"role": "child", "index": index, "attach_ms": ms(t2, t3), "weights_ms": ms(t1, t2), "first_ms": ms(born, mark["t"]), "first_after_attach_ms": ms(t3, mark["t"]), "generate_ms": ms(t3, done), "latents": sha(out), "first_ns": mark["t"], "done_ns": done}), flush=True)
