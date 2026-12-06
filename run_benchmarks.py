import argparse
import csv
import hashlib
import os
import platform
import random
import re
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

STAGES = [
    ("blur3", "Three channel gaussian blur"),
    ("gray", "RGB to Grayscale"),
    ("blur1", "One channel gaussian blur"),
    ("resize", "Image resize"),
    ("sobel", "Sobel edge filter"),
]
STAGE_NAMES = [name for _, name in STAGES]
PROGRAMS = ["naive_c", "naive_c_cu", "naive_cuda", "optimized_c", "optimized_c_cu", "optimized_cuda"]
GROUPS = ["naive", "cpu_threads", "cpu_tiling", "cuda"]
PARAM_COLUMNS = ["threads", "use_tiling", "tile_w", "tile_h", "block_x", "block_y", "coarsen"]
RAW_COLUMNS = ["group", "program", "config_id"] + PARAM_COLUMNS + ["rep", "metric", "seconds", "output_hash"]
SUMMARY_COLUMNS = ["group", "program", "config_id"] + PARAM_COLUMNS + ["metric", "n", "median", "mean", "stdev", "min", "max", "q1", "q3"]
FAILED_COLUMNS = ["group", "program", "config_id", "returncode", "note"]
LINE_RE = re.compile(r"^(.*?) took ([0-9]*\.?[0-9]+) seconds to execute\.\s*$")


def make_config(group, program, args, threads=None, **params):
    values = {key: "" for key in PARAM_COLUMNS}
    values["threads"] = "" if threads is None else threads
    values.update(params)
    parts = ["%s=%s" % (key, values[key]) for key in PARAM_COLUMNS if values[key] != ""]
    config_id = "|".join([program] + parts)
    return {"group": group, "program": program, "args": [str(a) for a in args], "env_threads": threads, "params": values, "config_id": config_id}


def default_thread_list(cpu_count):
    candidates = [1, 2, 4, 6, 8, 12, 16, 24, 32]
    threads = [t for t in candidates if t <= cpu_count]
    if cpu_count not in threads:
        threads.append(cpu_count)
    return sorted(set(threads))


def cuda_sweep_settings(preset):
    if preset == "full":
        return [8, 16, 32, 64, 128, 256], [1, 2, 4, 8, 16, 32], [1, 2, 4, 8]
    if preset == "medium":
        return [16, 32, 64, 128], [2, 4, 8, 16], [1, 2, 4]
    return [16, 32], [8, 16], [1, 2]


def build_plan(args, cpu_count):
    plan = []
    if "naive" in args.only:
        for program in ["naive_c", "naive_c_cu", "naive_cuda"]:
            plan.append({"group": "naive", "program": program, "reps": args.naive_reps, "configs": [make_config("naive", program, [])]})
    if "cpu_threads" in args.only:
        thread_list = args.threads if args.threads else default_thread_list(cpu_count)
        configs = []
        for program in ["optimized_c", "optimized_c_cu"]:
            for t in thread_list:
                configs.append(make_config("cpu_threads", program, [], threads=t))
        plan.append({"group": "cpu_threads", "program": None, "reps": args.reps, "configs": configs})
    if "cpu_tiling" in args.only:
        tiling_threads = args.tiling_threads if args.tiling_threads else sorted(set([1, cpu_count]))
        tiles = [(16, 16), (32, 32), (64, 64), (128, 128), (256, 256), (512, 512), (256, 16), (1024, 16), (100000, 1)]
        configs = []
        for t in tiling_threads:
            configs.append(make_config("cpu_tiling", "optimized_c", [0, 64, 64], threads=t, use_tiling=0))
            for tile_w, tile_h in tiles:
                configs.append(make_config("cpu_tiling", "optimized_c", [1, tile_w, tile_h], threads=t, use_tiling=1, tile_w=tile_w, tile_h=tile_h))
        plan.append({"group": "cpu_tiling", "program": "optimized_c", "reps": args.reps, "configs": configs})
    if "cuda" in args.only:
        bxs, bys, coarsens = cuda_sweep_settings(args.cuda_preset)
        configs = []
        for bx in bxs:
            for by in bys:
                if bx * by < 32 or bx * by > 1024:
                    continue
                for use_tiling in [0, 1]:
                    for coarsen in coarsens:
                        configs.append(make_config("cuda", "optimized_cuda", [bx, by, use_tiling, coarsen], block_x=bx, block_y=by, use_tiling=use_tiling, coarsen=coarsen))
        plan.append({"group": "cuda", "program": "optimized_cuda", "reps": args.reps, "configs": configs})
    return plan


def find_exe(directory, program):
    for name in [program + ".exe", program]:
        path = directory / name
        if path.is_file():
            return path
    return None


def clear_outputs(directory):
    for path in directory.glob("Output_*.png"):
        try:
            path.unlink()
        except OSError:
            pass


def hash_outputs(directory):
    digest = hashlib.sha256()
    files = sorted(directory.glob("Output_*.png"))
    if not files:
        return "none"
    for path in files:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def parse_metrics(text):
    metrics = {}
    for line in text.splitlines():
        match = LINE_RE.match(line.strip())
        if match:
            metrics[match.group(1)] = float(match.group(2))
    return metrics


def run_once(exe, config, directory, timeout):
    env = os.environ.copy()
    if config["env_threads"] is not None:
        env["OMP_NUM_THREADS"] = str(config["env_threads"])
    clear_outputs(directory)
    start = time.time()
    try:
        done = subprocess.run([str(exe)] + config["args"], cwd=str(directory), env=env, capture_output=True, text=True, errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"ok": False, "returncode": "timeout", "note": "timed out after %d s" % timeout, "elapsed": time.time() - start}
    elapsed = time.time() - start
    metrics = parse_metrics(done.stdout)
    missing = [name for name in STAGE_NAMES if name not in metrics]
    if done.returncode != 0:
        tail = (done.stderr.strip() or done.stdout.strip()).splitlines()
        return {"ok": False, "returncode": done.returncode, "note": tail[-1] if tail else "no output", "elapsed": elapsed}
    if missing:
        return {"ok": False, "returncode": done.returncode, "note": "missing timing lines (old build?): " + ", ".join(missing), "elapsed": elapsed}
    return {"ok": True, "returncode": 0, "metrics": metrics, "output_hash": hash_outputs(directory), "elapsed": elapsed}


def read_raw(path):
    counts = {}
    if not path.exists():
        return counts
    with open(path, newline="") as f:
        reps_seen = {}
        for row in csv.DictReader(f):
            reps_seen.setdefault(row["config_id"], set()).add(int(row["rep"]))
    for config_id, reps in reps_seen.items():
        counts[config_id] = max(reps) + 1
    return counts


def read_failed(path):
    failed = set()
    if path.exists():
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                failed.add(row["config_id"])
    return failed


def append_rows(path, columns, rows):
    new_file = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(columns)
        writer.writerows(rows)


def write_system_info(out_dir, args, cpu_count):
    lines = []
    lines.append("date: " + datetime.now().isoformat(timespec="seconds"))
    lines.append("platform: " + platform.platform())
    lines.append("processor: " + platform.processor())
    lines.append("logical cpus: %d" % cpu_count)
    lines.append("python: " + sys.version.split()[0])
    lines.append("command: " + " ".join(sys.argv))
    if shutil.which("nvidia-smi"):
        try:
            smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,clocks.max.sm", "--format=csv"], capture_output=True, text=True, timeout=20)
            lines.append("nvidia-smi:")
            lines.append(smi.stdout.strip())
        except Exception:
            pass
    with open(out_dir / "system_info.txt", "a") as f:
        f.write("\n".join(lines) + "\n\n")


def write_summary(raw_path, summary_path):
    groups = {}
    order = []
    with open(raw_path, newline="") as f:
        for row in csv.DictReader(f):
            key = (row["config_id"], row["metric"])
            if key not in groups:
                groups[key] = {"row": row, "values": {}}
                order.append(key)
            groups[key]["values"][int(row["rep"])] = float(row["seconds"])
    rows = []
    for key in order:
        row = groups[key]["row"]
        values = [groups[key]["values"][rep] for rep in sorted(groups[key]["values"])]
        if len(values) >= 2:
            quartiles = statistics.quantiles(values, n=4, method="inclusive")
            q1, q3 = quartiles[0], quartiles[2]
            stdev = statistics.stdev(values)
        else:
            q1 = q3 = values[0]
            stdev = 0.0
        rows.append([row["group"], row["program"], row["config_id"]] + [row[c] for c in PARAM_COLUMNS] + [row["metric"], len(values), statistics.median(values), statistics.mean(values), stdev, min(values), max(values), q1, q3])
    with open(summary_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(SUMMARY_COLUMNS)
        writer.writerows(rows)
    return len(rows)


def report_hashes(raw_path):
    seen = {}
    with open(raw_path, newline="") as f:
        for row in csv.DictReader(f):
            seen.setdefault(row["program"], {}).setdefault(row["output_hash"], set()).add(row["config_id"])
    print("\nOutput image check (hash of all Output_*.png per run):")
    reference = None
    if "naive_c" in seen and len(seen["naive_c"]) == 1:
        reference = list(seen["naive_c"])[0]
    for program in PROGRAMS:
        if program not in seen:
            continue
        hashes = seen[program]
        if len(hashes) == 1:
            h = list(hashes)[0]
            same = "" if reference is None else (" (matches naive_c)" if h == reference else " (differs from naive_c)")
            print("  %-16s all runs identical%s" % (program, same))
        else:
            print("  %-16s %d different outputs across configs:" % (program, len(hashes)))
            for h, configs in sorted(hashes.items(), key=lambda kv: -len(kv[1])):
                print("      %s: %d configs, e.g. %s" % (h, len(configs), sorted(configs)[0]))


def main():
    parser = argparse.ArgumentParser(description="Run every project executable, sweep its parameters, and write raw and summary CSVs.")
    parser.add_argument("--dir", default=".", help="folder holding the executables and Test2.png (default: current folder)")
    parser.add_argument("--out", default=None, help="results folder (default: <dir>/results)")
    parser.add_argument("--only", default=",".join(GROUPS), help="comma separated subset of: " + ",".join(GROUPS))
    parser.add_argument("--reps", type=int, default=5, help="measured runs per config for optimized files (default 5)")
    parser.add_argument("--naive-reps", type=int, default=5, help="measured runs for each naive file (default 5)")
    parser.add_argument("--warmup", type=int, default=1, help="discarded runs per program before measuring (default 1)")
    parser.add_argument("--threads", type=lambda s: [int(x) for x in s.split(",")], default=None, help="thread counts for the OpenMP sweep, e.g. 1,2,4,8,16")
    parser.add_argument("--tiling-threads", type=lambda s: [int(x) for x in s.split(",")], default=None, help="thread counts used for the tiling sweep (default: 1 and all cores)")
    parser.add_argument("--cuda-preset", choices=["quick", "medium", "full"], default="full", help="size of the CUDA parameter sweep")
    parser.add_argument("--timeout", type=int, default=900, help="seconds before a single run is killed")
    parser.add_argument("--pause", type=float, default=0.0, help="seconds to sleep between runs (lets a laptop cool down)")
    parser.add_argument("--resume", action="store_true", help="keep existing results and only run what is missing")
    parser.add_argument("--retry-failed", action="store_true", help="with --resume, try configs that failed before")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    parser.add_argument("--summarize-only", action="store_true", help="rebuild summary.csv from raw_runs.csv and exit")
    args = parser.parse_args()
    args.only = [g.strip() for g in args.only.split(",") if g.strip()]
    for g in args.only:
        if g not in GROUPS:
            parser.error("unknown group " + g)

    directory = Path(args.dir).resolve()
    out_dir = Path(args.out).resolve() if args.out else directory / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw_runs.csv"
    summary_path = out_dir / "summary.csv"
    failed_path = out_dir / "failed_configs.csv"

    if args.summarize_only:
        print("Wrote %d rows to %s" % (write_summary(raw_path, summary_path), summary_path))
        return 0

    cpu_count = os.cpu_count() or 1
    plan = build_plan(args, cpu_count)

    total_runs = 0
    for entry in plan:
        runs = len(entry["configs"]) * entry["reps"]
        total_runs += runs
        names = sorted(set(c["program"] for c in entry["configs"]))
        print("%-12s %-30s %4d configs x %d reps = %5d runs" % (entry["group"], ",".join(names), len(entry["configs"]), entry["reps"], runs))
    print("Total measured runs: %d (plus warm-ups)" % total_runs)
    if args.dry_run:
        return 0

    if not args.resume:
        for path in [raw_path, summary_path, failed_path]:
            if path.exists():
                path.unlink()
    write_system_info(out_dir, args, cpu_count)

    done_counts = read_raw(raw_path)
    failed_before = read_failed(failed_path) if not args.retry_failed else set()
    total_needed = 0
    for entry in plan:
        for config in entry["configs"]:
            if config["config_id"] not in failed_before:
                total_needed += max(entry["reps"] - done_counts.get(config["config_id"], 0), 0)
    exes = {}
    for program in PROGRAMS:
        exes[program] = find_exe(directory, program)
    usable = {}
    skipped_programs = []
    skipped_reasons = {}

    def prepare_program(program):
        if program in usable:
            return usable[program]
        exe = exes.get(program)
        if exe is None:
            print("  ! %s not found in %s, skipping it" % (program, directory))
            usable[program] = False
            skipped_programs.append(program)
            skipped_reasons[program] = "no %s.exe or %s file in %s" % (program, program, directory)
            return False
        first = None
        for entry in plan:
            for config in entry["configs"]:
                if config["program"] == program:
                    first = config
                    break
            if first:
                break
        for i in range(max(args.warmup, 1)):
            print("  warm-up run %d of %s" % (i + 1, program))
            result = run_once(exe, first, directory, args.timeout)
            if not result["ok"]:
                print("  ! %s warm-up failed: %s (%s). Skipping it." % (program, result["note"], result["returncode"]))
                usable[program] = False
                skipped_programs.append(program)
                skipped_reasons[program] = "warm-up run failed: %s (return code %s)" % (result["note"], result["returncode"])
                return False
        usable[program] = True
        return True

    run_times = []
    runs_done = 0
    try:
        for entry in plan:
            print("\n=== group %s ===" % entry["group"])
            active = []
            for config in entry["configs"]:
                if config["config_id"] in failed_before:
                    continue
                need = entry["reps"] - done_counts.get(config["config_id"], 0)
                if need > 0 and prepare_program(config["program"]):
                    active.append({"config": config, "need": need, "next_rep": done_counts.get(config["config_id"], 0), "dead": False})
            rounds = max([a["need"] for a in active], default=0)
            for r in range(rounds):
                order = [a for a in active if not a["dead"] and a["need"] > r]
                random.shuffle(order)
                for a in order:
                    config = a["config"]
                    result = run_once(exes[config["program"]], config, directory, args.timeout)
                    if not result["ok"]:
                        a["dead"] = True
                        print("  ! FAILED %s -> %s (%s)" % (config["config_id"], result["note"], result["returncode"]))
                        append_rows(failed_path, FAILED_COLUMNS, [[config["group"], config["program"], config["config_id"], result["returncode"], result["note"]]])
                        continue
                    rep = a["next_rep"]
                    a["next_rep"] += 1
                    rows = []
                    for metric, seconds in result["metrics"].items():
                        rows.append([config["group"], config["program"], config["config_id"]] + [config["params"][c] for c in PARAM_COLUMNS] + [rep, metric, "%.9f" % seconds, result["output_hash"]])
                    append_rows(raw_path, RAW_COLUMNS, rows)
                    runs_done += 1
                    run_times.append(result["elapsed"])
                    avg = sum(run_times) / len(run_times)
                    left = max(total_needed - runs_done, 0)
                    print("  [%d/%d] %s rep %d: blur3 %.4fs sobel %.4fs  (run %.1fs, ~%.0f min left)" % (runs_done, total_needed, config["config_id"], rep, result["metrics"][STAGE_NAMES[0]], result["metrics"][STAGE_NAMES[4]], result["elapsed"], left * avg / 60.0))
                    if args.pause > 0:
                        time.sleep(args.pause)
    except KeyboardInterrupt:
        print("\nInterrupted. Saving what was collected so far. Use --resume to continue.")

    if raw_path.exists():
        print("\nWrote %d summary rows to %s" % (write_summary(raw_path, summary_path), summary_path))
        report_hashes(raw_path)
    if failed_path.exists():
        with open(failed_path, newline="") as f:
            count = len(list(csv.DictReader(f))) 
        print("\n%d configs failed, listed in %s" % (count, failed_path))
    if skipped_programs:
        append_rows(out_dir / "skipped_programs.csv", ["program", "reason"], [[p, skipped_reasons[p]] for p in skipped_programs])
        print("\n" + "!" * 70)
        print("WARNING: %d program(s) were SKIPPED and have no data:" % len(skipped_programs))
        for p in skipped_programs:
            print("   %-16s %s" % (p, skipped_reasons[p]))
        print("Fix the problem, then run: python run_benchmarks.py --resume --only <groups>")
        print("!" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())