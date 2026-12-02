import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time
import paths

HERE = Path(paths.RESULTS) / "agents_over_time_evict"
HERE.mkdir(parents=True, exist_ok=True)
VAL = Path(__file__).resolve().parent / "config"
RUNNER = Path(__file__).resolve().parent / "agents_over_time_evict.py"
GUARD = Path(paths.REPO) / "script_example/common/guarded_command.py"
DRIVER = Path(paths.TIMED_BIN) / "session_agent_chains_evict"
SMOKE_BUDGET = {"weights": 14, "both": 9}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def limit(spec):
    crit = 0.0
    for s in spec["sessions"]:
        c = sum(s["tools"]) if s["kind"] == "tool" else (max(s["child_tools"]) if s["kind"] == "fork" else 0.0)
        crit = max(crit, s["arrival"] + c)
    return math.ceil(max(spec["window_s"], crit) + 600 + spec["total_requested_tokens"] / 20)


def prepare():
    base = json.loads((VAL / "traces/tool_wait-seed1-rate0.14-mean60.json").read_text())
    rng = random.Random(20261117)
    sessions = []
    for s in base["sessions"]:
        if s["arrival"] >= 150:
            break
        s = dict(s, kind="tool", tools=[rng.uniform(15, 45), rng.uniform(15, 45)])
        sessions.append(s)
    for system, budget in SMOKE_BUDGET.items():
        spec = dict(base, suite="tool_wait_evict_smoke", window_s=150, memory_budget_gib=budget, sessions=sessions,
                    total_requested_tokens=len(sessions) * 3 * base["n_gen"],
                    derivation="first 150 s of tool_wait-seed1-rate0.14-mean60, every session a tool session, "
                               "waits uniform 15-45 s, budget small enough to evict")
        spec["trace_derived_limit_s"] = limit(spec)
        (VAL / "traces" / f"smoke-{system}.json").write_text(json.dumps(spec, indent=2) + "\n")
    jobs = {"smoke": [], "formal": []}
    for system in ("weights", "both"):
        for evict in (0, 1):
            jobs["smoke"].append({"tag": f"e1-smoke-{system}-evict{evict}-v1", "system": system, "evict": evict,
                                  "trace": f"traces/smoke-{system}.json", "model": "pagecache"})
    for seed in (1, 2, 3):
        jobs["formal"].append({"tag": f"e1-seed{seed}-measured-weights-evict-v1", "system": "weights", "evict": 1,
                               "trace": f"traces/tool_wait-seed{seed}-rate0.14-measured.json",
                               "model": "pagecache"})
    for mean in (480, 960):
        for seed in (1, 2, 3):
            jobs["formal"].append({"tag": f"e1-seed{seed}-mean{mean}-weights-evict-v1", "system": "weights",
                                   "evict": 1, "model": "pagecache",
                                   "trace": f"traces/tool_wait-seed{seed}-rate0.14-mean{mean}.json"})
    for trace in ("longA", "longB", "longC"):
        for system in ("weights", "both"):
            jobs["formal"].append({"tag": f"e1-{trace}-mean960-w1440-{system}-evict-memfs-v1", "system": system,
                                   "evict": 1, "model": "memfs",
                                   "trace": f"traces/tool_wait-{trace}-rate0.14-mean960-window1440.json"})
    for group in jobs.values():
        for job in group:
            path = VAL / job["trace"]
            spec = json.loads(path.read_text())
            job.update(sha256=sha(path), limit_s=spec["trace_derived_limit_s"], budget_gib=spec["memory_budget_gib"])
    manifest = {"suite": "E1 eviction under memory pressure", "jobs": jobs,
                "sources": {str(p): sha(p) for p in (RUNNER, GUARD, Path(paths.CODE) / "drivers/timed/session_agent_evict.cpp",
                                                     Path(paths.REPO) / "script_example/common/live_publish.py")}}
    (HERE/"manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("prepared", {k: len(v) for k, v in jobs.items()})


def run_jobs(group, resume):
    manifest = json.loads((HERE/"manifest.json").read_text())
    for path, digest in manifest["sources"].items():
        if sha(path) != digest:
            raise SystemExit(f"source changed after prepare: {path}")
    if not DRIVER.exists():
        raise SystemExit("build session_agent_chains_evict first")
    results, logs = HERE/"results", HERE/"logs"
    results.mkdir(exist_ok=True)
    logs.mkdir(exist_ok=True)
    journal = HERE/"execution.jsonl"
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True).split()[0]
    memfs_model = os.environ.get("MEMFS_MODEL", "")
    for job in manifest["jobs"][group]:
        name = job["tag"]
        trace = VAL / job["trace"]
        if sha(trace) != job["sha256"]:
            raise SystemExit(f"trace changed: {trace}")
        report = logs / (name + "-guard.json")
        if (results / name).exists():
            if resume and report.exists() and json.loads(report.read_text()).get("exit") == 0 \
                    and (results / name / "completion.json").exists():
                print("preserving completed job:", name, flush=True)
                continue
            print("existing result needs review, skipped:", name, flush=True)
            continue
        if job["model"] == "memfs" and not memfs_model:
            print("no MEMFS_MODEL for", name, "skipped", flush=True)
            continue
        env = {**os.environ, "SYSTEMS": job["system"], "MEASURED_TRACE": str(trace), "RESULT_ROOT": str(results),
               "RESULT_TAG": name, "STATOR_GPU_A": gpu, "RESERVE_GIB": "16", "GUARD_GIB": "12",
               "ESTIMATE_NONE": "6400", "ESTIMATE_WEIGHTS": "1800", "ESTIMATE_BOTH": "850",
               "EVICT": str(job["evict"]), "BUDGET_GIB": str(job["budget_gib"])}
        if job["model"] == "memfs":
            env["MODEL"] = memfs_model
        command = [sys.executable, "-u", str(GUARD), "--report", str(report), "--limit-s", str(job["limit_s"] + 300),
                   "--", sys.executable, "-u", str(RUNNER)]
        start = time.time()
        with journal.open("a") as out:
            out.write(json.dumps({"event": "start", "tag": name, "time": start}) + "\n")
        print("starting", name, flush=True)
        with (logs / (name + ".log")).open("w") as out:
            process = subprocess.Popen(command, env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = process.wait()
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait()
        with journal.open("a") as out:
            out.write(json.dumps({"event": "end", "tag": name, "time": time.time(),
                                  "elapsed_s": time.time() - start, "exit": code}) + "\n")
        print(f"finished {name}: exit={code}", flush=True)


def events(result):
    return [json.loads(line) for line in (result / "raw.jsonl").read_text().splitlines()]


def generations(result, n_gen):
    out = {}
    for r in events(result):
        if r["event"] != "proc" or r["role"] not in ("a", "r") or not r["output_path"]:
            continue
        ids = []
        for line in Path(r["output_path"]).read_text(errors="replace").splitlines():
            if line.startswith("TOKEN_IDS"):
                ids = [int(x) for x in line.split(":")[1:] if x]
        if not ids and r["timing_paths"]:
            ids = [e["value"] for e in map(json.loads, Path(r["timing_paths"][0]).read_text().splitlines())
                   if e["event"] == "token"]
        gens = out.setdefault(r["sid"], {})
        for k in range(len(ids) // n_gen):
            gens[r["gen_offset"] + k] = ids[k * n_gen:(k + 1) * n_gen]
    return out


def smoke_check():
    manifest = json.loads((HERE/"manifest.json").read_text())
    check = {}
    for system in ("weights", "both"):
        hold, evict = (HERE/"results" / f"e1-smoke-{system}-evict{e}-v1" for e in (0, 1))
        if not (hold / "completion.json").exists() or not (evict / "completion.json").exists():
            check[system] = {"ok": False, "reason": "missing result"}
            continue
        end = next(r for r in events(evict) if r["event"] == "end")
        procs = [r for r in events(evict) if r["event"] == "proc"]
        failed = [r for r in procs if r["exit"] not in (0, "evicted")]
        n_gen = json.loads((evict / "metadata.json").read_text())["n_gen"]
        a, b = generations(hold, n_gen), generations(evict, n_gen)
        same = total = 0
        for sid, gens in a.items():
            for k, ids in gens.items():
                total += 1
                same += b.get(sid, {}).get(k) == ids
        check[system] = {"ok": end["evictions"] > 0 and end["restores"] == end["evictions"] and not failed
                         and end["evicted_unrestored"] == 0 and end["ended"] == "drained",
                         "evictions": end["evictions"], "restores": end["restores"], "failed": len(failed),
                         "ended": end["ended"], "generations_equal": f"{same}/{total}"}
    check["ok"] = all(v["ok"] for k, v in check.items() if k != "ok")
    (HERE/"smoke_check.json").write_text(json.dumps(check, indent=2) + "\n")
    print(json.dumps(check), flush=True)
    return check["ok"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["prepare", "smoke", "formal"])
    p.add_argument("--execute", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if a.what == "prepare":
        prepare()
        return
    if not a.execute:
        print("nothing run")
        return
    if a.what == "smoke":
        run_jobs("smoke", a.resume)
        raise SystemExit(0 if smoke_check() else 1)
    check = HERE/"smoke_check.json"
    if not check.exists() or not json.loads(check.read_text()).get("ok"):
        raise SystemExit("the smoke check did not pass; formal jobs not started")
    run_jobs("formal", a.resume)


if __name__ == "__main__":
    main()
