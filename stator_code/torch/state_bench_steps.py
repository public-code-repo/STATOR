import ctypes, json, os, sys, time
from pathlib import Path
import torch
import stator_torch_layouts as st
import paths
torch.set_grad_enabled(False)

role, mode, path, state_path, out_dir = sys.argv[1:6]
tensors, rows_n, rowbytes = int(sys.argv[6]), int(sys.argv[7]), int(sys.argv[8])
now = time.perf_counter
ms = lambda a: (now() - a) * 1e3
GROW = 256


class Rows(st.Rows):

    def _open_no_read(self, state):
        if not self.child:
            return self._open_publisher_file()
        self.base = st.reserve(self.total); self._open_private(); self._map_published(read=False)
        self.ready = self.published; self.tensors = self._views()

    def _open_no_populate(self, state):
        if not self.child:
            return self._open_publisher_file()
        self._open_stator(state); self.ready = self.rows

    def _open_writable(self, state):
        if not self.child:
            return self._open_publisher_file()
        self._open_stator(state)
        fd = os.open(self.chain[0]["file"], os.O_RDONLY); whole = self.published * self.row // st.PAGE * st.PAGE
        for i in range(self.count):
            a = self.base + i * self.step
            st._mmap(a, whole, st.PROT_RW, st.MAP_PRIVATE | st.MAP_FIXED | st.MAP_NORESERVE, fd, i * self.step); st.touch(a, whole)
        os.close(fd)

    def _open_grow_all(self, state):
        if not self.child:
            return self._open_publisher_file()
        self._open_stator(state); self.ahead(self.rows)

    def ahead(self, end):
        step = {"grow1k": 1024, "grow4k": 4096}.get(mode)
        super().ahead(end if step is None else min(self.rows, st.up(end, step)))

    def _open_grow1k(self, state):
        if not self.child:
            return self._open_publisher_file()
        self._open_stator(state)

    _open_grow4k = _open_grow1k
    def _open_cow_file(self, state):
        return self._open_cow_map(state) if self.child else self._open_copied_file(state)

    def _open_ro_file(self, state):
        return self._open_read_only(state) if self.child else self._open_copied_file(state)

    _publish_cow_file = _publish_ro_file = st.Rows._publish_copied_file
    _publish_no_read = _publish_no_populate = _publish_writable = _publish_grow_all = _publish_grow1k = _publish_grow4k = st.Rows._publish_stator


def avail():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) * 1024


def make(state=None, own=None, file=path):
    return Rows(mode, file, tensors, rows_n, (rowbytes // 2,), torch.bfloat16, state=state, own=own)


def words(t, a, b):
    return t[:, a:b].reshape(-1).view(torch.int64) if not t[:, a:b].is_contiguous() else t[:, a:b].contiguous().view(-1).view(torch.int64)


def fill(r, a, b, seed):
    r.ahead(b)
    for i, t in enumerate(r.tensors):
        w = t.view(-1).view(torch.int64)[a * rowbytes // 8:b * rowbytes // 8]
        w.fill_(seed + i)
    torch.cuda.synchronize()


def read(r, a, b):
    s = torch.zeros((), dtype=torch.int64, device="cuda")
    for t in r.tensors:
        s += t.view(-1).view(torch.int64)[a * rowbytes // 8:b * rowbytes // 8].sum()
    return int(s)


def expected(a, b, seed):
    return sum((seed + i) * ((b - a) * rowbytes // 8) for i in range(tensors))


def wait(name):
    while not os.path.exists(f"{out_dir}/{name}"):
        time.sleep(0.0005)


def count(pattern):
    return len(list(Path(out_dir).glob(pattern)))


def spawn(args, name, fds=()):
    actions = [(os.POSIX_SPAWN_OPEN, 1, f"{out_dir}/{name}", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644),
               (os.POSIX_SPAWN_OPEN, 2, f"{out_dir}/{name}.err", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)]
    return os.posix_spawn(sys.executable, [sys.executable, __file__, *map(str, args)], dict(os.environ), file_actions=actions)


def done(pids):
    return [os.waitstatus_to_exitcode(os.waitpid(p, 0)[1]) for p in pids]


warm = torch.zeros(1 << 16, dtype=torch.int64, device="cuda"); warm.fill_(1); warm.sum().item()
if role == "parent":
    published, n, append = int(sys.argv[9]), int(sys.argv[10]), int(sys.argv[11])
    forks = int(sys.argv[12]) if len(sys.argv) > 12 else 1
    time.sleep(0.2); empty = avail()
    r = make(); first = published // forks
    pauses, paths, at = [], [], 0
    pids = []
    for k in range(forks):
        end = published * (k + 1) // forks
        fill(r, at, end, 7)
        r.ahead(min(rows_n, end + GROW))
        p = state_path if forks == 1 else f"{state_path}.{k}"
        s = r.publish(end, p); pauses.append(s["pause_ms"]); paths.append(p); at = end
    time.sleep(0.2); parent_bytes = empty - avail()
    if forks > 1:
        pids = [spawn(["child", mode, path, p, out_dir, tensors, rows_n, rowbytes, append, k], f"child.{k}") for k, p in enumerate(paths)]
    else:
        pids = [spawn(["child", mode, path, state_path, out_dir, tensors, rows_n, rowbytes, append, i], f"child.{i}") for i in range(n)]
    total = len(pids)
    while count("ready.*") < total:
        time.sleep(0.001)
        if any(os.path.exists(f"{out_dir}/failed.{i}") for i in range(total)): break
    print("PUBLISHED", json.dumps({"pauses_ms": pauses, "pause_ms": pauses[-1], "bytes": published * rowbytes * tensors}), flush=True)
    while not os.path.exists(os.environ["STATE_GO"]):
        time.sleep(0.001)
    before = avail(); open(f"{out_dir}/start", "w").close()
    t = now(); low = before
    while count("done.*") + count("failed.*") < total and now() - t < 600:
        low = min(low, avail()); time.sleep(0.005)
    after = avail(); open(f"{out_dir}/stop", "w").close()
    codes = done(pids)
    mine = read(r, 0, published) == expected(0, published, 7)
    print("RESULT", json.dumps({"role": "parent", "codes": codes, "state_bytes": before - min(low, after), "parent_bytes": parent_bytes, "system_bytes": parent_bytes + before - min(low, after), "held_bytes": before - after, "own_rows_intact": mine, "wall_ms": ms(t)}), flush=True)
elif role == "child":
    append, index = int(sys.argv[9]), int(sys.argv[10])
    try:
        state = json.load(open(state_path)); end = state["rows"]
        open(f"{out_dir}/ready.{index}", "w").close(); wait("start")
        t = now(); r = make(state); torch.cuda.synchronize(); attach = ms(t)
        stray = os.environ.get("STATE_STRAY") == str(index)
        if stray:
            whole = end * r.row // st.PAGE * st.PAGE
            if r.base is not None:
                for i in range(r.count): st.libc.mprotect(r.base + i * r.step, whole, st.PROT_RW)
            if mode == 'device':
                for x in r.tensors: st.Vmm().access(x.data_ptr(), end * r.row // st.HUGE * st.HUGE, 3)
            for x in r.tensors: x[:, :end].zero_()
            torch.cuda.synchronize(); open(f"{out_dir}/strayed", "w").close()
        elif "STATE_STRAY" in os.environ:
            wait("strayed")
        t = now(); got = read(r, 0, end); first_read = ms(t)
        t = now(); again = read(r, 0, end); second_read = ms(t)
        ok = got == expected(0, end, 7) and again == got
        writes = []
        last = min(rows_n, end + append)
        for a in range(end, last, GROW):
            t = now(); fill(r, a, min(last, a + GROW), 100 + index); writes.append(ms(t))
        own = read(r, end, last) == expected(end, last, 100 + index) if last > end else True
        print("RESULT", json.dumps({"role": "child", "index": index, "attach_ms": attach, "first_read_ms": first_read, "second_read_ms": second_read, "append_ms": sum(writes), "append_max_ms": max(writes or [0]),
              "rows_intact": ok, "own_intact": own, "stray": stray}), flush=True)
        open(f"{out_dir}/done.{index}", "w").close()
    except BaseException as e:
        open(f"{out_dir}/strayed", "w").close(); open(f"{out_dir}/failed.{index}", "w").write(repr(e)); raise
    wait("stop")
else:
    published, depth, segment, level = int(sys.argv[9]), int(sys.argv[10]), int(sys.argv[11]), int(sys.argv[12])
    mine = f"{state_path}.{level}"
    if level == 0:
        r = make(file=f"{path}.0"); fill(r, 0, published, 7); end = published; out = {}
    else:
        state = json.load(open(f"{state_path}.{level - 1}")); before = avail()
        t = now(); r = make(state, own=f"{path}.{level}" if mode == "stator" and level < depth else None, file=f"{path}.{level}"); torch.cuda.synchronize(); attach = ms(t)
        t = now(); got = read(r, 0, state["rows"]); first = ms(t)
        t = now(); read(r, 0, state["rows"]); second = ms(t)
        good = got == expected(0, published, 7) + sum(expected(published + (k - 1) * segment, published + k * segment, 7) for k in range(1, level))
        end = state["rows"]
        out = {"attach_ms": attach, "first_read_ms": first, "second_read_ms": second, "rows_intact": good}
        if level < depth:
            fill(r, end, end + segment, 7); end += segment
    if level < depth:
        s = r.publish(end, mine); out["pause_ms"] = s["pause_ms"]
        code = done([spawn(["chain", mode, path, state_path, out_dir, tensors, rows_n, rowbytes, published, depth, segment, level + 1], f"level.{level + 1}")])[0]
    else:
        out["avail_at_leaf"] = avail(); code = 0
    print("RESULT", json.dumps({"role": "chain", "level": level, **out}), flush=True)
    sys.exit(code)
