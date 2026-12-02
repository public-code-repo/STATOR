import ctypes
import json
import mmap
import os
import time

import numpy as np
import torch

PAGE, HUGE = 4096, 2 << 20
PROT_NONE, PROT_READ, PROT_RW = 0, 1, 3
MAP_SHARED, MAP_PRIVATE, MAP_FIXED, MAP_ANON, MAP_NORESERVE = 1, 2, 0x10, 0x20, 0x4000
MADV_HUGEPAGE, MADV_NOHUGEPAGE, MADV_POPULATE_WRITE = 14, 15, 23

libc = ctypes.CDLL(None, use_errno=True)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]


def up(value, unit):
    return (value + unit - 1) // unit * unit


def _check(code, what):
    if code != 0:
        raise OSError(ctypes.get_errno(), what + ": " + os.strerror(ctypes.get_errno()))


def _mmap(address, size, protection, flags, fd=-1, offset=0):
    result = libc.mmap(address, size, protection, flags, fd, offset)
    if result is None or result == ctypes.c_void_p(-1).value:
        raise OSError(ctypes.get_errno(), f"mmap of {size} bytes: " + os.strerror(ctypes.get_errno()))
    return result


def reserve(size):
    start = _mmap(None, size + HUGE, PROT_NONE, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE)
    return up(start, HUGE)


def populate(address, size):
    first = address // PAGE * PAGE
    if size > 0:
        _check(libc.madvise(first, up(address + size, PAGE) - first, MADV_POPULATE_WRITE), "populate")


def touch(address, size):
    if size > 0:
        view = np.frombuffer((ctypes.c_ubyte * size).from_address(address), dtype=np.uint8)
        return int(view[::PAGE].sum())


def tensor_at(address, shape, dtype):
    count = 1
    for s in shape:
        count *= s
    size = count * torch.empty(0, dtype=dtype).element_size()
    storage = torch._C._construct_storage_from_data_pointer(address, torch.device("cuda:0"), size)
    result = torch.empty(0, dtype=dtype, device="cuda")
    return result.set_(storage, 0, tuple(shape))


def publish_weights(tensors, path):
    entries, offset = [], 0
    for name, t in tensors.items():
        offset = up(offset, PAGE)
        size = t.numel() * t.element_size()
        entries.append({"name": name, "offset": offset, "bytes": size, "dtype": str(t.dtype).split(".")[1], "shape": list(t.shape)})
        offset += size
    total = up(offset, HUGE)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
    os.ftruncate(fd, total)
    base = _mmap(reserve(total), total, PROT_RW, MAP_SHARED | MAP_FIXED, fd)
    os.close(fd)
    for entry, t in zip(entries, tensors.values()):
        source = t.detach().cpu().contiguous()
        ctypes.memmove(base + entry["offset"], source.data_ptr(), entry["bytes"])
    libc.munmap(base, total)
    with open(path + ".json", "w") as out:
        json.dump({"bytes": total, "entries": entries}, out)


def attach_weights(path):
    with open(path + ".json") as source:
        described = json.load(source)
    total = described["bytes"]
    fd = os.open(path, os.O_RDONLY)
    base = _mmap(reserve(total), total, PROT_READ, MAP_PRIVATE | MAP_FIXED | MAP_NORESERVE, fd)
    os.close(fd)
    touch(base, total)
    return {e["name"]: tensor_at(base + e["offset"], e["shape"], getattr(torch, e["dtype"])) for e in described["entries"]}


def assign(module, tensors, own=False):
    for name, t in tensors.items():
        owner = module
        *path, leaf = name.split(".")
        for part in path:
            owner = getattr(owner, part)
        value = t.clone() if own else t
        if leaf in owner._parameters:
            owner._parameters[leaf] = torch.nn.Parameter(value, requires_grad=False)
        else:
            owner._buffers[leaf] = value


class Vmm:

    class Prop(ctypes.Structure):
        class Loc(ctypes.Structure):
            _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]
        _fields_ = [("type", ctypes.c_int), ("handleTypes", ctypes.c_int), ("location", Loc),
                    ("win32", ctypes.c_void_p), ("compressionType", ctypes.c_ubyte), ("gpuDirect", ctypes.c_ubyte),
                    ("usage", ctypes.c_ushort), ("reserved", ctypes.c_ubyte * 4)]

    class Access(ctypes.Structure):
        _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int), ("flags", ctypes.c_int)]

    def __init__(self):
        self.lib = ctypes.CDLL("libcuda.so.1")
        self.prop = Vmm.Prop(type=1, handleTypes=1)
        self.prop.location.type = 1
        self.prop.location.id = 0

    def call(self, name, *args):
        code = getattr(self.lib, name)(*args)
        if code != 0:
            raise RuntimeError(f"{name} returned {code}")

    def reserve(self, size):
        address = ctypes.c_ulonglong()
        self.call("cuMemAddressReserve", ctypes.byref(address), ctypes.c_size_t(size), ctypes.c_size_t(0),
                  ctypes.c_ulonglong(0), ctypes.c_ulonglong(0))
        return address.value

    def create(self, size):
        handle = ctypes.c_ulonglong()
        self.call("cuMemCreate", ctypes.byref(handle), ctypes.c_size_t(size), ctypes.byref(self.prop), ctypes.c_ulonglong(0))
        return handle

    def map(self, address, size, handle):
        self.call("cuMemMap", ctypes.c_ulonglong(address), ctypes.c_size_t(size), ctypes.c_size_t(0), handle, ctypes.c_ulonglong(0))

    def access(self, address, size, flags):
        entry = Vmm.Access(type=1, id=0, flags=flags)
        self.call("cuMemSetAccess", ctypes.c_ulonglong(address), ctypes.c_size_t(size), ctypes.byref(entry), ctypes.c_size_t(1))

    def export(self, handle):
        fd = ctypes.c_int()
        self.call("cuMemExportToShareableHandle", ctypes.byref(fd), handle, ctypes.c_int(1), ctypes.c_ulonglong(0))
        os.set_inheritable(fd.value, True)
        return fd.value

    def import_(self, fd):
        handle = ctypes.c_ulonglong()
        self.call("cuMemImportFromShareableHandle", ctypes.byref(handle), ctypes.c_void_p(fd), ctypes.c_int(1))
        return handle


class Rows:

    def __init__(self, mode, path, count, rows, row_shape, dtype, state=None, own=None):
        self.own = own
        self.mode, self.path, self.count, self.rows, self.dtype = mode, path, count, rows, dtype
        self.row = torch.empty(0, dtype=dtype).element_size()
        for s in row_shape:
            self.row *= s
        self.size = rows * self.row
        self.step = up(self.size, HUGE)
        self.total = self.step * count
        self.child = state is not None
        self.published = state["rows"] if self.child else 0
        self.shape = (1, rows, *row_shape)
        self.ready = 0
        self.done = self.published
        self.publishes = 0
        self.chain = list(state.get("chain", [])) if self.child else []
        self.fds = []
        self.base = None
        getattr(self, "_open_" + mode)(state)

    def _views(self):
        return [tensor_at(self.base + i * self.step, self.shape, self.dtype) for i in range(self.count)]

    def _file(self, flags):
        fd = os.open(self.path, flags, 0o600)
        if flags & os.O_CREAT:
            os.ftruncate(fd, self.total)
        return fd

    def _open_publisher_file(self):
        self.base = reserve(self.total)
        fd = self._file(os.O_RDWR | os.O_CREAT | os.O_TRUNC)
        _mmap(self.base, self.total, PROT_RW, MAP_SHARED | MAP_FIXED, fd)
        os.close(fd)
        self.tensors = self._views()

    def _open_private(self):
        if self.own:
            fd = os.open(self.own, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
            os.ftruncate(fd, self.total)
            _mmap(self.base, self.total, PROT_RW, MAP_SHARED | MAP_FIXED, fd)
            os.close(fd)
            return
        _mmap(self.base, self.total, PROT_RW, MAP_PRIVATE | MAP_ANON | MAP_FIXED | MAP_NORESERVE)
        libc.madvise(self.base, self.total, MADV_NOHUGEPAGE)

    def _map_published(self, read):
        begin = 0
        for segment in self.chain:
            fd = os.open(segment["file"], os.O_RDONLY)
            first, last = begin * self.row, segment["rows"] * self.row
            low, high = up(first, PAGE), last // PAGE * PAGE
            for i in range(self.count):
                start = self.base + i * self.step
                if high > low:
                    _mmap(start + low, high - low, PROT_READ, MAP_PRIVATE | MAP_FIXED | MAP_NORESERVE, fd, i * self.step + low)
                    if read:
                        touch(start + low, high - low)
                for a, b in ((first, min(low, last)), (max(high, low), last)):
                    if b > a:
                        ctypes.memmove(start + a, os.pread(fd, b - a, i * self.step + a), b - a)
            os.close(fd)
            begin = segment["rows"]

    def _open_stator(self, state):
        if not self.child:
            return self._open_publisher_file()
        self.base = reserve(self.total)
        self._open_private()
        self._map_published(read=True)
        self.ready = self.published
        self.tensors = self._views()

    def _open_copied_delta(self, state):
        return self._open_copied_file(state)

    def _open_copied_file(self, state):
        if self.child:
            return self._open_stator(state)
        self.base = reserve(self.total)
        self._open_private()
        self.tensors = self._views()

    def _open_read_only(self, state):
        if not self.child:
            return self._open_publisher_file()
        self.base = reserve(self.total)
        self._open_private()
        self._map_published(read=False)
        self.ready = self.rows
        self.tensors = self._views()

    def _open_whole(self, flags, how):
        self.base = reserve(self.total)
        fd = self._file(flags)
        _mmap(self.base, self.total, PROT_RW, how | MAP_FIXED | MAP_NORESERVE, fd)
        os.close(fd)
        self.ready = self.rows
        self.tensors = self._views()

    def _open_cow_map(self, state):
        return self._open_whole(os.O_RDONLY, MAP_PRIVATE) if self.child else self._open_publisher_file()

    def _open_shared_map(self, state):
        if not self.child:
            return self._open_publisher_file()
        self.base = reserve(self.total)
        self._open_private()
        fd = self._file(os.O_RDWR)
        whole = self.published * self.row // PAGE * PAGE
        for i in range(self.count):
            start = self.base + i * self.step
            _mmap(start, whole, PROT_RW, MAP_SHARED | MAP_FIXED | MAP_NORESERVE, fd, i * self.step)
            rest = os.pread(fd, self.published * self.row - whole, i * self.step + whole)
            if rest:
                ctypes.memmove(start + whole, rest, len(rest))
        os.close(fd)
        self.ready = self.rows
        self.tensors = self._views()

    def _open_device_memory(self):
        self.tensors = [torch.zeros(self.shape, dtype=self.dtype, device="cuda") for _ in range(self.count)]
        self.ready = self.rows

    def _open_alone(self, state):
        self._open_device_memory()
        self.published = 0

    def _open_copy(self, state):
        self._open_device_memory()
        if self.child:
            self._read_state(state)

    def _read_state(self, state):
        buffer = torch.empty((1, self.published, *self.shape[2:]), dtype=self.dtype)
        view = np.frombuffer((ctypes.c_ubyte * (self.published * self.row)).from_address(buffer.data_ptr()), dtype=np.uint8)
        with open(state["file"], "rb", buffering=0) as source:
            for t in self.tensors:
                done = 0
                while done < view.size:
                    done += source.readinto(memoryview(view)[done:])
                t[:, :self.published].copy_(buffer)

    def _open_device(self, state):
        if not self.child:
            return self._reserve_device()
        self._reserve_device()
        filled = self.published * self.row
        whole = filled // HUGE * HUGE
        sides = []
        for i, address in enumerate(self.addresses):
            self.vmm.map(address, whole, self.vmm.import_(state["fds"][i]))
            self.vmm.access(address, whole, 1)
            if filled > whole:
                side = self.vmm.reserve(HUGE)
                self.vmm.map(side, HUGE, self.vmm.import_(state["last"][i]))
                self.vmm.access(side, HUGE, 1)
                sides.append(side)
        self.backed = whole
        if sides:
            self._back(up(filled, HUGE))
            for address, side in zip(self.addresses, sides):
                tensor_at(address + whole, (filled - whole,), torch.uint8).copy_(tensor_at(side, (filled - whole,), torch.uint8))
        torch.cuda.synchronize()

    def _reserve_device(self):
        torch.cuda.init()
        torch.zeros(1, device="cuda")
        self.vmm = Vmm()
        self.addresses = [self.vmm.reserve(self.step) for _ in range(self.count)]
        self.tensors = [tensor_at(a, self.shape, self.dtype) for a in self.addresses]
        self.backed = 0

    def _back(self, size):
        if size <= self.backed:
            return
        for address in self.addresses:
            handle = self.vmm.create(size - self.backed)
            self.vmm.map(address + self.backed, size - self.backed, handle)
            self.vmm.access(address + self.backed, size - self.backed, 3)
        self.backed = size

    def _open_demand(self, state):
        if not self.child:
            return self._reserve_device()
        self._reserve_device()
        self._back(up(self.published * self.row, HUGE))
        self._read_state(state)

    def ahead(self, end):
        end = min(self.rows, up(end, 256))
        if getattr(self, "vmm", None) is not None:
            return self._back(min(up(end * self.row, HUGE), self.step))
        if self.ready >= end:
            return
        for i in range(self.count):
            start = self.base + i * self.step
            populate(start + self.ready * self.row, (end - self.ready) * self.row)
        self.ready = end

    def publish(self, rows, state_path):
        started = time.perf_counter()
        torch.cuda.synchronize()
        self.publishes += 1
        state = {"rows": rows, "mode": self.mode}
        getattr(self, "_publish_" + self.mode)(rows, state_path, state)
        self.done = rows
        state["pause_ms"] = (time.perf_counter() - started) * 1e3
        return state

    def _publish_stator(self, rows, state_path, state):
        filled = rows * self.row
        whole = filled // PAGE * PAGE
        before = self.done * self.row
        before = up(before, PAGE) if self.child and self.publishes == 1 else before // PAGE * PAGE
        block = max(filled // HUGE * HUGE, before)
        for i in range(self.count):
            _check(libc.mprotect(self.base + i * self.step + before, whole - before, PROT_READ), "protect")
        for i in range(self.count):
            start = self.base + i * self.step
            touch(start + before, min(up(before, HUGE), whole) - before)
            if whole > block:
                touch(start + block, whole - block)
            end = min(up(filled, HUGE), max(self.ready, rows) * self.row)
            populate(start + whole, end - whole)
        state["chain"] = self.chain + [{"file": self.own or self.path, "rows": rows}]
        if self.child:
            pass
        with open(state_path, "w") as out:
            json.dump(state, out)

    def _publish_nothing_but_names(self, rows, state_path, state):
        state.setdefault("chain", [{"file": self.path, "rows": rows}])
        with open(state_path, "w") as out:
            json.dump(state, out)

    _publish_read_only = _publish_cow_map = _publish_stator
    _publish_shared_map = _publish_alone = _publish_nothing_but_names

    def _copy_rows(self, path, first, rows, flags):
        fd = os.open(path, flags, 0o600)
        os.ftruncate(fd, self.total)
        target = _mmap(reserve(self.total), self.total, PROT_RW, MAP_SHARED | MAP_FIXED, fd)
        os.close(fd)
        for i in range(self.count):
            ctypes.memmove(target + i * self.step + first * self.row, self.base + i * self.step + first * self.row, (rows - first) * self.row)
        libc.munmap(target, self.total)

    def _publish_copied_file(self, rows, state_path, state):
        path = self.path if self.publishes == 1 else f"{self.path}.f{self.publishes}"
        self._copy_rows(path, 0, rows, os.O_RDWR | os.O_CREAT | os.O_TRUNC)
        state["chain"] = [{"file": path, "rows": rows}]
        self._publish_nothing_but_names(rows, state_path, state)

    def _publish_copied_delta(self, rows, state_path, state):
        self._copy_rows(self.path, self.done, rows, os.O_RDWR | os.O_CREAT)
        state["chain"] = [{"file": self.path, "rows": rows}]
        self._publish_nothing_but_names(rows, state_path, state)

    def _publish_demand(self, rows, state_path, state):
        self._publish_copy(rows, state_path, state)

    def _publish_copy(self, rows, state_path, state):
        state["file"] = state_path + ".rows"
        buffer = torch.empty((1, rows, *self.shape[2:]), dtype=self.dtype)
        view = np.frombuffer((ctypes.c_ubyte * (rows * self.row)).from_address(buffer.data_ptr()), dtype=np.uint8)
        with open(state["file"], "wb", buffering=0) as out:
            for t in self.tensors:
                buffer.copy_(t[:, :rows])
                done = 0
                while done < view.size:
                    done += out.write(memoryview(view)[done:])
        self._publish_nothing_but_names(rows, state_path, state)

    def _publish_device(self, rows, state_path, state):
        vmm = Vmm()
        filled = rows * self.row
        whole = filled // HUGE * HUGE
        state["fds"], state["last"] = [], []
        for t in self.tensors:
            flat = t.view(-1).view(torch.uint8)
            for first, size, name in ((0, whole, "fds"), (whole, up(filled, HUGE) - whole, "last")):
                if size == 0:
                    continue
                handle = vmm.create(size)
                address = vmm.reserve(size)
                vmm.map(address, size, handle)
                vmm.access(address, size, 3)
                bytes_ = min(size, filled - first)
                tensor_at(address, (bytes_,), torch.uint8).copy_(flat[first:first + bytes_])
                state[name].append(vmm.export(handle))
        torch.cuda.synchronize()
        self._publish_nothing_but_names(rows, state_path, state)
