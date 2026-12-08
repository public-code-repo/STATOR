import argparse
import json
import re
from pathlib import Path
import paths

ROOT = Path(paths.ROOT)
V2 = ROOT/'results/20261022-review-fault-writer-v2'
ENGINE = ROOT/'engines/nvscibuf'
SOURCES = [ENGINE/'ggml/src/ggml-cuda/nvsci-ipc.h', Path(paths.CODE)/'drivers/timed/fault_writer_nvscibuf.cu', Path(paths.CODE)/'drivers/timed/fault_publisher_nvscibuf.cpp']

RULES = [
    ('nvscibuf.h NvSciBufObjGetDmaBufFd_RES_001: "The returned file descriptor shall not be shared with another process"',
     'Only receivers call NvSciBufObjGetDmaBufFd, each on the object it imported itself; the fd is used for its own '
     'cuImportExternalMemory only, set FD_CLOEXEC, never written to a socket or pipe (no SCM_RIGHTS, no sendmsg in the '
     'sources), and the receivers start no process. The parent never calls NvSciBufObjGetDmaBufFd. Receivers are spawned '
     'with stdin /dev/null, their output files opened by the spawn and posix_spawn_file_actions_addclosefrom_np(3), so '
     'no descriptor of the parent reaches them; their environment names the rows and the endpoint only (the engine '
     'refuses an STATOR_KV_VMM_IMPORT with more than the rows in this mode).'),
    ('nvscibuf.h NvSciBufObjGetDmaBufFd_RES_002: "The returned file descriptor shall not be duplicated"',
     'No dup, dup2, dup3 or F_DUPFD on it (static check below); fcntl(F_SETFD, FD_CLOEXEC) and fcntl(F_GETFL) change or '
     'read its flags only. Whether the CUDA driver duplicates the fd inside cuImportExternalMemory is not visible to the '
     'application.'),
    ('nvscibuf.h NvSciBufObjGetDmaBufFd: "The caller owns this returned file descriptor and is responsible for closing"',
     'Each receiver closes its fds at exit, after cuMemFree of the mappings and cuDestroyExternalMemory, before '
     'NvSciBufObjFree (nvsci_share::release).'),
    ('nvscibuf.h NvSciBufObjFree: "Every owner of the NvSciBufObj shall call NvSciBufObjFree() only after all the '
     'functions invoked by the owner with NvSciBufObj as an input are completed"',
     'Parent: at exit, after every receiver acknowledged its import and exited (the parent waits for all of them), '
     'after cudaFree of its mapping and cudaDestroyExternalMemory. Receivers: at exit, after their CUDA mappings and '
     'imports are released and their fds closed.'),
    ('nvscibuf.h NvSciBufObjIpcImport (RESMAN): "NvSciError_InvalidOperation if the NvSciBufObj has already been freed '
     'in the exporting peer"',
     'The parent keeps every object until it exits, after the ACK of every receiver.'),
    ('nvscibuf.h NvSciBufModuleClose: "Every owner of the NvSciBufModule shall call NvSciBufModuleClose() only after all '
     'the functions invoked by the owner with NvSciBufModule as an input are completed"',
     'Closed last in every process, after all objects and attribute lists bound to it are freed.'),
    ('nvscibuf.h NvSciBufObjIpcImport_RES_002: "the same desc cannot be used to import NvSciBufObj multiple times"',
     'Every descriptor is imported once; the parent exports every object to every endpoint separately.'),
    ('nvscibuf.h NvSciBufObjIpcExport: accPerm such that ActualPerm of the reconciled list exported to the peer <= accPerm '
     '<= the object permission; NotPermitted unless exported in the reverse direction of the IPC path of the lists',
     'Every receiver sends its own unreconciled list (RequiredPerm Readonly, NeedCpuAccess, GpuId) over its endpoint; '
     'the parent reconciles its ReadWrite list with all of them, allocates from that list, and exports the reconciled '
     'list and every object to each endpoint with NvSciBufAccessPerm_Readonly, the direction the list came from.'),
    ('nvscibuf.h NvSciBufGeneralAttrKey_NeedCpuAccess: the importing peer sees it true only if one of its own '
     'unreconciled lists set it (NvSciBufObjGetDmaBufFd needs it)',
     'Every receiver sets NeedCpuAccess in its own list.'),
    ('nvscibuf.h NvSciBufAttrListIpcImportReconciled_REC_001: validate the imported reconciled list against the input '
     'unreconciled lists',
     'Every receiver passes its own list to NvSciBufAttrListIpcImportReconciled.'),
    ('nvscibuf.h NvSciBufObjAlloc_REC_002, NvSciBufObjIpcImport_REC_001: the caller remains responsible for freeing the '
     'attribute lists; NvSciBufAttrListIpcExport*: descriptors freed with NvSciBufAttrListFreeDesc',
     'Export descriptors are freed right after they are sent; own, imported and reconciled lists are freed at exit '
     'after the objects. Conflict lists of the reconciliation are freed at once.'),
    ('nvscibuf.h NvSciBufObjGetAttrList_RES_001: "The retrieved NvSciBufAttrList must not be freed"; '
     'NvSciBufAttrListGetAttrs_RES_001: "The application must not write to this data"',
     'The list of an object is read for ActualPerm only and not freed.'),
    ('nvscibuf.h NvSciBufModule note: all NvSciBuf inputs of a call "must agree on the NvSciBufModule instance"',
     'One module per process.'),
    ('nvsciipc.h start-up sequence: "must be exactly" NvSciIpcInit, NvSciIpcOpenEndpoint, NvSciIpcGetLinuxEventFd, '
     'NvSciIpcGetEndpointInfo, NvSciIpcResetEndpointSafe',
     'nvsci_share::Channel::open follows this order.'),
    ('nvsciipc.h NvSciIpcResetEndpointSafe: "After invoking this function, client user shall call '
     'NvSciIpcGetEventSafe()"; "Before using any Read/Write APIs, the user must check if NV_SCI_IPC_EVENT_READ or '
     'NV_SCI_IPC_EVENT_WRITE event is available through NvSciIpcGetEventSafe()"',
     'Channel::connect waits for NV_SCI_IPC_EVENT_CONN_EST_ALL; every NvSciIpcReadSafe/NvSciIpcWriteSafe follows a '
     'NvSciIpcGetEventSafe that reported READ or WRITE; select() on the event fd blocks otherwise.'),
    ('nvsciipc.h NvSciIpcWrite*: the input buffer shall be at least the requested size; the frame shall be populated '
     'with data or zeros',
     'Every frame is the full frame size, zero-filled before the data is copied in.'),
    ('nvsciipc.h NvSciIpcDeinit: "the user shall ensure all existing opened endpoints are closed by '
     'NvSciIpcCloseEndpointSafe()"',
     'Every process closes all its endpoints before NvSciIpcDeinit, at exit.'),
    ('nvsciipc.h: single thread handling Tx and Rx per endpoint (recommended)',
     'The parent serves all its endpoints from one thread; each receiver uses its endpoint from one thread.'),
    ('cuda.h cuImportExternalMemory (NVSCIBUF): if the object is also mapped by other drivers, use external semaphores '
     'as barriers',
     'Only CUDA maps the objects. The parent copies the rows and waits for the copy before it exports; a receiver maps '
     'after the import. The faulty write is deliberately not ordered with the children.'),
]


def lines(path):
    return path.read_text(errors='replace').splitlines() if path.exists() else []


def receiver_report(name, text, endpoint, writer):
    problems = []
    opened = [l for l in text if 'opened NvSciIpc endpoint' in l]
    if not opened or f'endpoint {endpoint} ' not in opened[0] + ' ':
        problems.append(f'endpoint opened {opened[:1]} is not {endpoint}')
    start = [l for l in text if 'descriptors at the load of the engine, before CUDA started' in l
             or 'descriptors at the start of the process, before CUDA' in l]
    if not start or not start[0].rstrip().endswith('(dma-buf: 0; fds 0,1,2)'):
        problems.append('descriptors at the start of the process: ' + (start[0] if start else 'no line'))
    before = [l for l in text if 'descriptors before the first NvSciBufObjGetDmaBufFd' in l]
    after = [l for l in text if 'dma-buf fds from this process\'s own NvSciBufObjGetDmaBufFd' in l]
    count = lambda line: int(re.search(r'\(dma-buf: (\d+)\)', line).group(1)) if line and re.search(r'\(dma-buf: (\d+)\)', line) else None
    imports = {}
    for l in text:
        m = re.search(r'object (\d+) NvSciBufObjIpcImport\(endpoint (\S+), requested (\w+)\) actual (\w+); own '
                      r'NvSciBufObjGetDmaBufFd -> fd (\d+) (\S+) (\S+) \((.*?)\)', l)
        if m:
            imports[int(m.group(1))] = m.groups()
    n = len(imports)
    bad_import = [i for i, g in imports.items() if g[1] != endpoint or g[2] != 'Readonly' or g[3] != 'Readonly']
    bad_fd = [i for i, g in imports.items() if 'dmabuf' not in g[5] or g[6] != 'O_RDONLY' or g[7] != 'not open before the call']
    if n == 0 or bad_import:
        problems.append(f'imports not Readonly over {endpoint}: {bad_import[:5]} of {n}')
    if bad_fd:
        problems.append(f'fds not own fresh O_RDONLY dma-bufs: {bad_fd[:5]}')
    b = count(before[0]) if before else None
    e = count(after[0]) if after else None
    if b is None or e is None or e != b + 2 * n:
        problems.append(f'dma-buf descriptors before the imports {b}, after {e}, objects {n}')
    maps = {}
    for l in text:
        if writer:
            m = re.search(r'object (\d+) mmap\(PROT_READ\|PROT_WRITE, MAP_SHARED\) of fd (\d+): (.*?); cuImportExternalMemory'
                          r'\(CU_EXTERNAL_MEMORY_HANDLE_TYPE_DMABUF_FD, fd (\d+), \d+ bytes\) ok, '
                          r'cuExternalMemoryGetMappedBuffer\(0, \d+\) ok, CU_POINTER_ATTRIBUTE_ACCESS_FLAGS (\w+)', l)
            if m:
                maps[int(m.group(1))] = (m.group(4), m.group(5), m.group(3))
        else:
            m = re.search(r'object (\d+) cuImportExternalMemory\(CU_EXTERNAL_MEMORY_HANDLE_TYPE_DMABUF_FD, fd (\d+), \d+ '
                          r'bytes\) ok, cuExternalMemoryGetMappedBuffer\(0, \d+\) at 0x[0-9a-f]+, '
                          r'CU_POINTER_ATTRIBUTE_ACCESS_FLAGS (\w+)', l)
            if m:
                maps[int(m.group(1))] = (m.group(2), m.group(3), None)
    bad_map = [i for i in imports if i not in maps or maps[i][0] != imports[i][4]]
    if bad_map:
        problems.append(f'objects not mapped from their own fd: {bad_map[:5]}')
    access = sorted({v[1] for v in maps.values()})
    cpu = sorted({v[2] for v in maps.values() if v[2] is not None})
    cleanup = [l for l in text if ('nvsci_cleanup' in l or 'freed' in l and 'NvSciBuf objects' in l)]
    if not cleanup or f'freed {n} NvSciBuf objects' not in cleanup[-1] or not re.search(r'closed 1 (NvSciIpc )?endpoint', cleanup[-1]):
        problems.append('cleanup at exit: ' + (cleanup[-1] if cleanup else 'no line'))
    summary = (f'{name}: endpoint {endpoint}; {n} objects NvSciBufObjIpcImport(requested Readonly) actual Readonly: '
               f'{n - len(bad_import)}; own NvSciBufObjGetDmaBufFd fds, O_RDONLY, not open before the call: {n - len(bad_fd)}; '
               f'descriptors at the start: {"0,1,2 and no dma-buf" if start and start[0].rstrip().endswith("(dma-buf: 0; fds 0,1,2)") else "?"}; '
               f'dma-buf descriptors before the imports {b} (CUDA), after {e} (= {b} + {n} inside NvSciBufObjIpcImport + {n} own); '
               f'mapped from its own fd: {len(maps)}; CU_POINTER_ATTRIBUTE_ACCESS_FLAGS {"/".join(access) or "-"}'
               + (f'; writable shared CPU mapping of the fd: {"/".join(cpu)}' if writer else '')
               + f'; cleanup: {"ok" if cleanup and not any("cleanup" in p for p in problems) else "missing"}')
    evidence = start[:1] + opened[:1] + before[:1] + [l for l in text if 'object 0 ' in l][:3] + after[:1] + cleanup[-1:]
    return not problems, summary, problems, evidence


def static_checks():
    out = []
    ok = True
    for path in SOURCES + [ENGINE/'ggml/src/ggml-cuda/ggml-cuda.cu', ENGINE/'src/llama-kv-cache.cpp']:
        text = path.read_text(errors='replace')
        if path.name == 'ggml-cuda.cu':
            start = text.find('#if defined(GGML_CUDA_NVSCIBUF)\n// engines/nvscibuf')
            text = text[start:text.find('#endif // defined(GGML_CUDA_NVSCIBUF)', start)]
        if path.name == 'llama-kv-cache.cpp':
            text = '\n'.join(l for l in text.splitlines() if 'nvsci' in l.lower())
        hits = [w for w in ('SCM_RIGHTS', 'sendmsg', 'recvmsg', 'dup(', 'dup2(', 'dup3(', 'F_DUPFD', 'pidfd_getfd')
                if w in text]
        ok = ok and not hits
        out.append(f'  {path}: {"none of SCM_RIGHTS/sendmsg/recvmsg/dup/dup2/dup3/F_DUPFD/pidfd_getfd" if not hits else "FOUND " + ", ".join(hits)}')
    spawn = (Path(paths.CODE)/'drivers/timed/fault_publisher_nvscibuf.cpp').read_text()
    has = 'posix_spawn_file_actions_addclosefrom_np(&actions, 3)' in spawn and '"/dev/null"' in spawn
    ok = ok and has
    out.append(f'  fault_publisher_nvscibuf.cpp: receivers spawned with stdin /dev/null and closefrom(3): {"yes" if has else "NO"}')
    return ok, out


def main():
    p = argparse.ArgumentParser(); p.add_argument('result', type=Path); a = p.parse_args()
    report = [f'NvSciBuf compliance of {a.result.name} (check_nvscibuf.py)', '']
    failures = []
    report.append('1. Route per receiving process (nvscibuf cases)')
    for case in sorted(a.result.glob('r*-nvscibuf-*')):
        r = json.loads((case/'result.json').read_text())
        spawn = {x.get('receiver'): x for x in r.get('nvsci_spawn', []) if 'receiver' in x}
        publisher = [x for x in r.get('nvsci_spawn', []) if 'publisher_endpoints' in x]
        perr = lines(case/'parent.err')
        report.append(f'{case.name} (status {r["status"]}): parent endpoints {publisher[0]["publisher_endpoints"] if publisher else "?"}')
        expected = [f'child.{i}' for i in range(r['children'])] + (['writer'] if r['fault'] else [])
        for name in expected:
            s = spawn.get(name)
            if s is None or s.get('inherited') != 'none':
                failures.append(f'{case.name} {name}: spawn record {s}')
                report.append(f'  FAIL {name}: spawn record {s}')
                continue
            text = lines(case/'out'/(f'{name}.err' if name != 'writer' else 'writer'))
            ok, summary, problems, evidence = receiver_report(name, text, s['endpoint'], name == 'writer')
            report.append(f'  {"ok  " if ok else "FAIL"} pid {s["pid"]}, inherited descriptors: none; {summary}')
            for prob in problems:
                failures.append(f'{case.name} {name}: {prob}')
                report.append(f'       problem: {prob}')
            if name in ('child.0', 'writer'):
                report += [f'       | {l.strip()[:400]}' for l in evidence]
        opened = [l for l in perr if 'nvsci publisher: opened' in l]
        exported = [l for l in perr if 'with NvSciBufAccessPerm_Readonly to endpoint' in l]
        done = [l for l in perr if 'imported by' in l]
        cleanup = [l for l in perr if 'nvsci_cleanup' in l]
        n = len(expected)
        pub_ok = (len(exported) == n and done and f'imported by {n}/{n} receivers' in done[0]
                  and cleanup and f'closed {n} NvSciIpc endpoints' in cleanup[-1])
        if not pub_ok:
            failures.append(f'{case.name} parent: exported {len(exported)}/{n}, {done[:1]}, {cleanup[-1:]}')
        report.append(f'  {"ok  " if pub_ok else "FAIL"} parent: exported Readonly to {len(exported)}/{n} endpoints')
        report += [f'       | {l.strip()[:400]}' for l in opened[:1] + done[:1] + cleanup[-1:]]
    report += ['', '2. Static checks of the sources of the mode']
    ok, out = static_checks()
    if not ok:
        failures.append('static checks')
    report += out
    report += ['', '3. Rules of nvscibuf.h, nvsciipc.h (and cuda.h) on export, import and dma-buf use']
    for i, (rule, how) in enumerate(RULES, 1):
        report += [f'  R{i}. {rule}', f'      how: {how}']
    report += ['', '4. Control texts']
    reference = json.loads((V2/'r01-device_merged-control/result.json').read_text())['child_text_sha256']
    v2_all = [json.loads(x.read_text())['child_text_sha256'] for x in sorted(V2.glob('r*-control/result.json'))]
    controls = {c.parent.name: json.loads(c.read_text())['child_text_sha256'] for c in sorted(a.result.glob('r*-control/result.json'))}
    same = all(v == reference[:len(v)] for v in controls.values()) and all(v == reference for v in v2_all)
    if not same or not controls:
        failures.append('control texts')
    for name, v in controls.items():
        report.append(f'  {name}: {sum(x == y for x, y in zip(v, reference))}/{len(v)} children equal to the v2 control texts')
    report.append(f'  all {len(controls)} control cases equal each other and the {len(v2_all)} control cases of {V2.name}: {"yes" if same else "NO"}')
    report += ['', 'Result: ' + ('all checks pass' if not failures else f'{len(failures)} checks FAIL')]
    report += [f'  {f}' for f in failures]
    (a.result/'compliance.txt').write_text('\n'.join(report)+'\n')
    print('\n'.join(report[-(len(failures)+1):]))
    raise SystemExit(1 if failures else 0)


if __name__ == '__main__':
    main()
