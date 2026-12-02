import time
import paths
T0 = time.monotonic_ns()
import hashlib, json, os, subprocess, sys
from pathlib import Path
import torch
import stator_torch_baselines as st
import video_model as rt
T_IMPORT = time.monotonic_ns()
ROOT = Path(paths.ROOT)
TORCH = Path(paths.CODE) / 'torch'
role, mode, weights, rows_path, state_path = sys.argv[1:6]
ms = lambda a, b: (b - a) / 1e6
born = int(os.environ.get("STATOR_SPAWN_NS", T0))
prompts = torch.load(ROOT/"models/wan_prompts.pt", map_location="cpu", weights_only=True)["embeds"]
own_weights = os.environ.get("STATOR_OWN_WEIGHTS") == "1"
sha = lambda t: hashlib.sha256(t.float().cpu().numpy().tobytes()).hexdigest()[:16]


def model_of():
    model = rt.build()
    if own_weights:
        from safetensors import safe_open
        with safe_open(str(ROOT/"models/self_forcing_bf16.safetensors"), framework="pt", device="cuda") as f:
            st.assign(model, {k: f.get_tensor(k) for k in f.keys()})
    else:
        st.assign(model, st.attach_weights(weights))
    return model


def generate(gen, first, end, seed):
    noise = torch.Generator(device="cuda").manual_seed(seed)
    mark = {}
    out = []
    for frame in range(first, end, rt.BLOCK):
        out.append(gen.chunk(frame, noise, None if mark else lambda: mark.setdefault("t", time.monotonic_ns())))
    torch.cuda.synchronize()
    return torch.cat(out, 1), mark["t"]


torch.zeros(1, device="cuda")
if role == "parent":
    go, out_dir, n, branch, end = sys.argv[6], sys.argv[7], int(sys.argv[8]), int(sys.argv[9]), int(sys.argv[10])
    model = model_of()
    rows = st.Rows(mode, rows_path, 2 * rt.LAYERS, rt.FRAMES * rt.FRAME, (rt.HEADS, rt.DIM), torch.bfloat16)
    gen = rt.Generator(model, rows)
    gen.set_prompt(prompts[:1].cuda())
    t = time.monotonic_ns()
    past, _ = generate(gen, 0, branch, 1)
    prefix_ms = ms(t, time.monotonic_ns())
    torch.save(past.cpu(), state_path + ".latents")
    state = rows.publish(branch * rt.FRAME, state_path)
    print("PUBLISHED", json.dumps({"rows": branch * rt.FRAME, "bytes": branch * rt.FRAME * rows.row * rows.count, "prefix_ms": prefix_ms, "pause_ms": state["pause_ms"]}), flush=True)
    while not os.path.exists(go):
        time.sleep(0.001)
    children = []
    fds = state.get("fds", []) + state.get("last", [])
    for i in range(n):
        env = dict(os.environ, STATOR_SPAWN_NS=str(time.monotonic_ns()))
        actions = [(os.POSIX_SPAWN_OPEN, 1, f"{out_dir}/child.{i}", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644),
                   (os.POSIX_SPAWN_OPEN, 2, f"{out_dir}/child.{i}.err", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)]
        children.append(os.posix_spawn(sys.executable, [sys.executable, __file__, "child", mode, weights, rows_path, state_path, out_dir, str(i), str(end)], env, file_actions=actions))
    resumed = time.monotonic_ns()
    if branch < end:
        mine, first = generate(gen, branch, end, 2)
    codes = [os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) for pid in children]
    print("RESULT", json.dumps({"role": "parent", "codes": codes, "past": sha(past), "latents": sha(mine), "resume_to_chunk_ms": ms(resumed, first)}), flush=True)
else:
    out_dir, index, end = sys.argv[6], int(sys.argv[7]), int(sys.argv[8])
    state = json.load(open(state_path))
    t1 = time.monotonic_ns()
    model = model_of()
    t2 = time.monotonic_ns()
    rows = st.Rows(mode, rows_path, 2 * rt.LAYERS, rt.FRAMES * rt.FRAME, (rt.HEADS, rt.DIM), torch.bfloat16, state=state)
    t3 = time.monotonic_ns()
    gen = rt.Generator(model, rows)
    branch = state["rows"] // rt.FRAME
    if mode == "alone":
        past = torch.load(state_path + ".latents", weights_only=True).cuda()
        gen.set_prompt(prompts[:1].cuda())
        for frame in range(0, branch, rt.BLOCK):
            gen.context(past[:, frame:frame + rt.BLOCK], frame)
        torch.cuda.synchronize()
    gen.set_filled(state["rows"])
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
    gen.set_prompt(prompts[1 + index % (len(prompts) - 1)][None].cuda())
    out, first = generate(gen, branch, end, 100 + index)
    done = time.monotonic_ns()
    print("RESULT", json.dumps({"role": "child", "index": index, "start_ms": ms(born, T0), "import_ms": ms(T0, T_IMPORT), "weights_ms": ms(t1, t2), "attach_ms": ms(t2, t3),
          "rebuild_ms": ms(t3, t4), "first_ms": ms(born, first), "first_after_attach_ms": ms(t3, first), "generate_ms": ms(t4, done), "latents": sha(out), "first_ns": first, "done_ns": done}), flush=True)
