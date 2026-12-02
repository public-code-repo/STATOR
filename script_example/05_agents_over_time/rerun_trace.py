import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import run_traces_evict as R


def main():
    tag, suffix = sys.argv[1], sys.argv[2]
    check = "--check" in sys.argv[3:]
    manifest = json.loads((R.HERE/"manifest.json").read_text())
    for path, digest in manifest["sources"].items():
        if R.sha(path) != digest:
            raise SystemExit(f"source changed after prepare: {path}")
    job = next(j for group in manifest["jobs"].values() for j in group if j["tag"] == tag)
    trace = R.VAL / job["trace"]
    if R.sha(trace) != job["sha256"]:
        raise SystemExit(f"trace changed: {trace}")
    if not R.DRIVER.exists():
        raise SystemExit("build session_agent_chains_evict first")
    memfs_model = os.environ.get("MEMFS_MODEL", "")
    if job["model"] == "memfs" and not memfs_model:
        raise SystemExit("no MEMFS_MODEL")
    name = f"{tag}-{suffix}"
    results, logs = R.HERE/"results_rerun", R.HERE/"logs"
    if (results / name).exists():
        raise SystemExit(f"result exists: {results / name}")
    print("job", json.dumps(job), "->", results / name, flush=True)
    if check:
        return
    results.mkdir(exist_ok=True)
    logs.mkdir(exist_ok=True)
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True).split()[0]
    env = {**os.environ, "SYSTEMS": job["system"], "MEASURED_TRACE": str(trace), "RESULT_ROOT": str(results),
           "RESULT_TAG": name, "STATOR_GPU_A": gpu, "RESERVE_GIB": "16", "GUARD_GIB": "12",
           "ESTIMATE_NONE": "6400", "ESTIMATE_WEIGHTS": "1800", "ESTIMATE_BOTH": "850",
           "EVICT": str(job["evict"]), "BUDGET_GIB": str(job["budget_gib"])}
    if job["model"] == "memfs":
        env["MODEL"] = memfs_model
    report = logs / (name + "-guard.json")
    command = [sys.executable, "-u", str(R.GUARD), "--report", str(report), "--limit-s", str(job["limit_s"] + 300),
               "--", sys.executable, "-u", str(R.RUNNER)]
    journal = R.HERE/"execution_rerun.jsonl"
    monitor = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve().parent / "fault_monitor.py"),
                                str(logs / (name + "-faults.jsonl"))])
    start = time.time()
    with journal.open("a") as out:
        out.write(json.dumps({"event": "start", "tag": name, "time": start}) + "\n")
    try:
        with (logs / (name + ".log")).open("w") as out:
            process = subprocess.Popen(command, env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = process.wait()
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait()
    finally:
        monitor.send_signal(signal.SIGTERM)
        monitor.wait()
    with journal.open("a") as out:
        out.write(json.dumps({"event": "end", "tag": name, "time": time.time(),
                              "elapsed_s": time.time() - start, "exit": code}) + "\n")
    print(f"finished {name}: exit={code}", flush=True)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
