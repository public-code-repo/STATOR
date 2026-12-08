import json
from pathlib import Path
import signal
import subprocess
import sys
import time

VMSTAT = ("pgmigrate_success", "pgmigrate_fail", "compact_migrate_scanned", "compact_isolated",
          "thp_migration_success", "thp_migration_fail", "thp_split_page", "pgsteal_kswapd", "pgsteal_direct",
          "numa_hint_faults", "pgmajfault")


def bh_threads():
    found = {}
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            line = (p / "stat").read_text()
        except OSError:
            continue
        name = line[line.find("(") + 1:line.rfind(")")]
        if name.startswith("UVM GPU") and name.endswith(" BH"):
            found[p.name] = name
    return found


def counters(threads):
    out = {}
    for pid, name in threads.items():
        try:
            line = Path(f"/proc/{pid}/stat").read_text()
        except OSError:
            continue
        s = line[line.rfind(")") + 2:].split()
        out[f"{name}:{pid}"] = int(s[7]) + int(s[9])
    return out


def vmstat():
    out = {}
    with open("/proc/vmstat") as f:
        for line in f:
            key, value = line.split()
            if key in VMSTAT:
                out[key] = int(value)
    return out


def main():
    out = open(sys.argv[1], "a", buffering=1)
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    threads = bh_threads()
    base, vm0 = counters(threads), vmstat()
    out.write(json.dumps({"event": "begin", "mono_ns": time.monotonic_ns(), "threads": threads,
                          "counters": base, "vmstat": vm0}) + "\n")
    last, last_vm, last_ps = base, vm0, 0.0
    while not stop:
        time.sleep(0.5)
        if len(threads) == 0 or any(not Path(f"/proc/{p}").exists() for p in threads):
            threads = bh_threads()
        now, vm = counters(threads), vmstat()
        delta = sum(now.values()) - sum(v for k, v in last.items() if k in now)
        rec = {"event": "sample", "mono_ns": time.monotonic_ns(), "fault_delta": delta,
               "fault_total": sum(now.values()) - sum(v for k, v in base.items() if k in now),
               "vmstat_delta": {k: vm[k] - last_vm.get(k, 0) for k in vm if vm[k] != last_vm.get(k, 0)}}
        if delta > 0 and time.monotonic() - last_ps >= 10:
            rec["ps"] = subprocess.run(["ps", "-eo", "pid,ppid,user,etimes,rss,stat,comm"], capture_output=True,
                                       text=True).stdout
            last_ps = time.monotonic()
        out.write(json.dumps(rec) + "\n")
        last, last_vm = now, vm
    out.write(json.dumps({"event": "end", "mono_ns": time.monotonic_ns()}) + "\n")


if __name__ == "__main__":
    main()
