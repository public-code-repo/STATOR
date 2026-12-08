import time
import paths
T0 = time.monotonic_ns()
import hashlib, json, os, sys
from pathlib import Path
import torch
import stator_torch_baselines as st
import vla_model as rt
T_IMPORT = time.monotonic_ns()
ROOT = Path(paths.ROOT)
TORCH = Path(paths.CODE) / 'torch'
role, mode, weights, rows_path, state_path = sys.argv[1:6]
ms = lambda a, b: (b - a) / 1e6
born = int(os.environ.get("STATOR_SPAWN_NS", T0))
own_weights = os.environ.get("STATOR_OWN_WEIGHTS") == "1"
sha = lambda t: hashlib.sha256(t.float().cpu().numpy().tobytes()).hexdigest()[:16]
torch.set_grad_enabled(False)


def model_of():
    model = rt.build()
    if own_weights:
        from safetensors import safe_open
        with safe_open(str(ROOT/"models/alpamayo_bf16.safetensors"), framework="pt", device="cuda") as f:
            t = {k: f.get_tensor(k) for k in f.keys()}
    else:
        t = st.attach_weights(weights)
    for name, source in json.load(open(ROOT/"models/alpamayo_alias.json")).items():
        t[name] = t[source]
    st.assign(model, t)
    return rt.after_assign(model)


def open_rows(state=None):
    return st.Rows(mode, rows_path, 2 * rt.LAYERS, rt.ROWS, (rt.HEADS, rt.DIM), torch.bfloat16, state=state)


def inputs_of():
    d = torch.load(ROOT/"models/vla_input.pt", map_location="cpu", weights_only=True)
    return {k: v.cuda() for k, v in d.items()}


torch.zeros(1, device="cuda")
if role == "parent":
    go, out_dir, n = sys.argv[6], sys.argv[7], int(sys.argv[8])
    model = model_of()
    rows = open_rows()
    vla = rt.Vla(model, rows)
    inputs = inputs_of()
    t = time.monotonic_ns()
    filled, deltas, _ = vla.prefill(inputs)
    prefix_ms = ms(t, time.monotonic_ns())
    rows.ahead(min(filled + 256, rows.rows))
    state = rows.publish(filled, state_path)
    extra = {"deltas": int(deltas.view(-1)[0]), "first": int(inputs["input_ids"][0, -1])}
    json.dump(dict(json.load(open(state_path)), **extra), open(state_path, "w"))
    print("PUBLISHED", json.dumps({"rows": filled, "bytes": filled * rows.row * rows.count, "prefix_ms": prefix_ms, "pause_ms": state["pause_ms"]}), flush=True)
    while not os.path.exists(go):
        time.sleep(0.001)
    children = []
    for i in range(n):
        env = dict(os.environ, STATOR_SPAWN_NS=str(time.monotonic_ns()))
        actions = [(os.POSIX_SPAWN_OPEN, 1, f"{out_dir}/child.{i}", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644),
                   (os.POSIX_SPAWN_OPEN, 2, f"{out_dir}/child.{i}.err", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)]
        children.append(os.posix_spawn(sys.executable, [sys.executable, __file__, "child", mode, weights, rows_path, state_path, out_dir, str(i)], env, file_actions=actions))
    resumed = time.monotonic_ns()
    mark = {}
    tokens = vla.reason(inputs["input_ids"][0, -1], deltas, 1, on_first=lambda: mark.setdefault("t", time.monotonic_ns()))
    xyz = vla.trajectory(deltas, 2, inputs["xyz"], inputs["rot"])
    codes = [os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) for pid in children]
    print("RESULT", json.dumps({"role": "parent", "codes": codes, "tokens": tokens, "text": model.tokenizer.decode(tokens), "latents": sha(xyz), "resume_to_chunk_ms": ms(resumed, mark["t"]), "last_xyz": xyz[0, -1].tolist()}), flush=True)
else:
    out_dir, index = sys.argv[6], int(sys.argv[7])
    state = json.load(open(state_path))
    t1 = time.monotonic_ns()
    model = model_of()
    t2 = time.monotonic_ns()
    rows = open_rows(state)
    t3 = time.monotonic_ns()
    d = torch.load(ROOT/"models/vla_input.pt", map_location="cpu", weights_only=True)
    deltas, first = torch.tensor(state["deltas"], device="cuda"), torch.tensor(state["first"], device="cuda")
    if mode == "alone":
        vla = rt.Vla(model, rows)
        _, deltas, _ = vla.prefill({k: v.cuda() for k, v in d.items()})
        deltas = deltas.view(-1)[0]
    else:
        vla = rt.Vla(model, rows, state["rows"])
    t4 = time.monotonic_ns()
    if os.environ.get("STATOR_STRAY") == str(index):
        if rows.base is not None:
            whole = state["rows"] * rows.row // st.PAGE * st.PAGE
            for i in range(rows.count):
                st.libc.mprotect(rows.base + i * rows.step, whole, st.PROT_RW)
        for tensor in rows.tensors:
            tensor[:, :state["rows"]].zero_()
        torch.cuda.synchronize()
    if os.environ.get("STATOR_FATAL") == str(index):
        st.tensor_at(0x7000000000, (1 << 20,), torch.uint8).zero_()
        torch.cuda.synchronize()
    mark = {}
    tokens = vla.reason(first, deltas, 100 + index, on_first=lambda: mark.setdefault("t", time.monotonic_ns()))
    t5 = time.monotonic_ns()
    xyz = vla.trajectory(deltas, 200 + index, d["xyz"].cuda(), d["rot"].cuda())
    done = time.monotonic_ns()
    print("RESULT", json.dumps({"role": "child", "index": index, "start_ms": ms(born, T0), "import_ms": ms(T0, T_IMPORT), "weights_ms": ms(t1, t2), "attach_ms": ms(t2, t3), "rebuild_ms": ms(t3, t4),
          "first_ms": ms(born, mark["t"]), "first_after_attach_ms": ms(t3, mark["t"]), "generate_ms": ms(t4, done), "trajectory_ms": ms(t5, done), "tokens": len(tokens),
          "text": model.tokenizer.decode(tokens), "latents": sha(xyz), "xyz": xyz[0].float().cpu().view(-1).tolist(), "first_ns": mark["t"], "done_ns": done}), flush=True)
