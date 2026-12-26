#!/usr/bin/env python3
"""Resource-aware, resumable, CPU-only Accel-Sim benchmark sweep runner.

Strictly forbids GPU profiling/tracing (nvbit/ncu). Reuses existing traces
and hardware profiles, dynamically gates CPU cores/RAM/disk, skips heavy
html-* output directories by default, and writes compact status.json +
summary.csv for zero-token unattended monitoring.
"""
import argparse
import csv
import datetime as dt
import fcntl
import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


KEY_METRICS = [
    "gpc_cycles",
    "occupancy",
    "warp-inst",
    "l1readaccess",
    "l1writeaccess",
    "l1-read-misses",
    "l1-write-misses",
    "l1hitwrites",
    "l2-read-hits",
    "l2-read-misses",
    "l2-write-transactions",
    "dram-read-transactions",
    "shmem-bank-conflict",
]


def utc_now():
    return dt.datetime.now(dt.timezone.utc).astimezone().isoformat(timespec="seconds")


def read_mem_available_gb():
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024 * 1024), 2)
    except OSError:
        pass
    return -1.0


def read_loadavg_1m():
    try:
        with open("/proc/loadavg", "r", encoding="utf-8") as fh:
            return float(fh.read().split()[0])
    except (OSError, ValueError, IndexError):
        return 0.0


def read_disk_free_gb(path):
    usage = shutil.disk_usage(path)
    return round(usage.free / (1024 ** 3), 2)


def read_gpu_status():
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            universal_newlines=True,
            timeout=10,
            stderr=subprocess.DEVNULL,
        ).strip()
        procs = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader",
            ],
            universal_newlines=True,
            timeout=10,
            stderr=subprocess.DEVNULL,
        ).strip()
        return {
            "summary": out,
            "compute_procs": [p.strip() for p in procs.splitlines() if p.strip()],
        }
    except Exception as exc:
        return {"summary": f"unavailable ({exc})", "compute_procs": []}


def compute_resources(limits, disk_path):
    total_cores = os.cpu_count() or 1
    load_1m = read_loadavg_1m()
    free_ram_gb = read_mem_available_gb()
    free_disk_gb = read_disk_free_gb(disk_path)

    # Use up to 90% of currently available cores (e.g. ~35-36/40 when idle),
    # scaling down automatically as external load rises and bounded by free RAM.
    core_fraction = float(limits.get("core_fraction", 0.90))
    default_cap = max(1, min(35 if total_cores >= 40 else total_cores, int(total_cores * core_fraction)))
    max_cores = int(limits.get("max_cores", default_cap))
    reserve_cores = int(limits.get("reserve_cores", 0))
    ram_per_sim_gb = float(limits.get("ram_per_sim_gb", 2.5))
    min_free_ram_gb = float(limits.get("min_free_ram_gb", 16.0))
    min_free_disk_gb = float(limits.get("min_free_disk_gb", 100.0))

    avail_cores = max(1, total_cores - reserve_cores - math.ceil(load_1m))
    cpu_budget = max(1, int(avail_cores * core_fraction))
    ram_usable = max(0.0, free_ram_gb - min_free_ram_gb) if free_ram_gb >= 0 else 0.0
    ram_budget = max(1, int(ram_usable // ram_per_sim_gb)) if ram_per_sim_gb > 0 else max_cores
    safe_cores = max(1, min(max_cores, cpu_budget, ram_budget))

    pause_reason = None
    if free_disk_gb < min_free_disk_gb:
        pause_reason = f"low_disk ({free_disk_gb} GB free < {min_free_disk_gb} GB floor)"
    elif free_ram_gb >= 0 and free_ram_gb < min_free_ram_gb:
        pause_reason = f"low_ram ({free_ram_gb} GB free < {min_free_ram_gb} GB floor)"

    return {
        "total_cores": total_cores,
        "load_1m": round(load_1m, 2),
        "free_ram_gb": free_ram_gb,
        "free_disk_gb": free_disk_gb,
        "disk_path": disk_path,
        "cpu_budget": cpu_budget,
        "ram_budget": ram_budget,
        "safe_cores": safe_cores,
        "pause_reason": pause_reason,
        "gpu": read_gpu_status(),
    }


def atomic_write_json(path: Path, data: dict):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_status(path: Path, manifest_path: str):
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    return {
        "manifest": manifest_path,
        "pid": os.getpid(),
        "state": "init",
        "started_at": utc_now(),
        "updated_at": utc_now(),
        "gpu_profiling_used": False,
        "stages": {},
        "eta_seconds": None,
        "eta_at": None,
        "last_error": None,
    }


def ensure_symlinks(target_dir: Path, sources: list):
    target_dir.mkdir(parents=True, exist_ok=True)
    for src_str in sources:
        src = Path(os.path.expandvars(src_str))
        if not src.exists():
            raise FileNotFoundError(f"Missing required source path (refusing GPU profiling): {src}")
        link = target_dir / src.name
        if link.is_symlink() or link.exists():
            if link.resolve() != src.resolve():
                raise RuntimeError(f"Existing path mismatch at {link} -> {link.resolve()} vs {src}")
        else:
            link.symlink_to(src)


def ensure_yaml_file(path: Path, content: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = path.read_text(encoding="utf-8")
        if existing == content:
            return
    path.write_text(content, encoding="utf-8")


def run_shell(cmd: str, log_path: Path, env: dict):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as lf:
        lf.write(f"[{utc_now()}] CMD: {cmd}\n")
        lf.flush()
        proc = subprocess.run(
            ["bash", "-lc", cmd],
            stdout=lf,
            stderr=subprocess.STDOUT,
            env=env,
        )
    return proc.returncode


def append_summary_rows(csv_path: Path, stage_name: str, summary_json: dict):
    write_header = not csv_path.exists()
    configs = summary_json.get("configs", {})
    with open(csv_path, "a", newline="", encoding="utf-8") as cf:
        writer = csv.writer(cf)
        if write_header:
            writer.writerow(
                [
                    "timestamp",
                    "stage",
                    "config",
                    "metric",
                    "apps",
                    "kernels",
                    "correl",
                    "mean_abs_err_pct",
                    "kernel_mismatch",
                    "no_hw_reference",
                ]
            )
        ts = utc_now()
        for cfg_name, cdata in configs.items():
            stats = cdata.get("stats", {})
            km = len(cdata.get("kernel_mismatch", []) or [])
            nhw = len(cdata.get("no_hw_reference", []) or [])
            for metric in KEY_METRICS:
                m = stats.get(metric)
                if not m:
                    continue
                writer.writerow(
                    [
                        ts,
                        stage_name,
                        cfg_name,
                        metric,
                        m.get("apps", ""),
                        m.get("kernels", ""),
                        round(m["correl"], 6) if isinstance(m.get("correl"), (int, float)) else "",
                        round(m["mean_abs_err_pct"], 4)
                        if isinstance(m.get("mean_abs_err_pct"), (int, float))
                        else "",
                        km,
                        nhw,
                    ]
                )


def parse_hw_nsight_cycles(hw_root: Path, app: str, args_dir: str = ""):
    candidates = []
    if args_dir:
        candidates.append(hw_root / app / args_dir)
    candidates.append(hw_root / app)
    for app_dir in candidates:
        if not app_dir.exists():
            continue
        for root, _, files in os.walk(str(app_dir), followlinks=True):
            nsight_files = sorted(f for f in files if f.endswith(".csv.nsight"))
            if not nsight_files:
                continue
            path = os.path.join(root, nsight_files[-1])
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                lines = fh.read().splitlines()
            hi = None
            for i, line in enumerate(lines):
                if "Kernel Name" in line and "gpc__cycles_elapsed" in line:
                    hi = i
                    break
            if hi is None:
                continue
            rows = list(csv.DictReader(lines[hi:]))
            out = []
            for row in rows:
                kn = (row.get("Kernel Name") or "").split("(")[0].strip()
                cy = (row.get("gpc__cycles_elapsed.avg") or "").replace(",", "").strip()
                if kn and cy:
                    try:
                        out.append((kn, float(cy)))
                    except ValueError:
                        pass
            if out:
                return out
    return []


def compare_run_nsight(run_dir: Path, hw_root: Path, stage_name: str, out_csv: Path):
    """Compare per-kernel gpu_sim_cycle against .csv.nsight directly (symlink-safe)."""
    rows = []
    agg = {}
    for out_file in sorted(glob.glob(str(run_dir / "*" / "*" / "*" / "*.o*"))):
        rel = Path(out_file).relative_to(run_dir).parts
        if len(rel) < 4:
            continue
        app, args_dir, cfg = rel[0], rel[1], rel[2]
        if app == "gpgpu-sim-builds":
            continue
        txt = Path(out_file).read_text(encoding="utf-8", errors="replace")
        sim_names = [n.split("(")[0] for n in re.findall(r"kernel_name\s*=\s*(\S+)", txt)]
        sim_cycs = [int(c) for c in re.findall(r"gpu_sim_cycle\s*=\s*(\d+)", txt)]
        hw = parse_hw_nsight_cycles(hw_root, app, args_dir)
        if not hw or not sim_cycs:
            continue
        if len(hw) != len(sim_cycs):
            # Still pair prefix and log kernel count difference in kernel name
            n = min(len(hw), len(sim_cycs))
        else:
            n = len(hw)
        for i in range(n):
            hn, hc = hw[i]
            sc = sim_cycs[i]
            err_pct = 100.0 * (sc - hc) / hc if hc else 0.0
            rows.append([stage_name, cfg, f"{app}/{args_dir}", i, hn, round(hc, 2), sc, round(err_pct, 2)])
            agg.setdefault(cfg, []).append(abs(err_pct))

    if rows:
        write_header = not out_csv.exists()
        with open(out_csv, "a", newline="", encoding="utf-8") as cf:
            w = csv.writer(cf)
            if write_header:
                w.writerow(["stage", "config", "app", "kernel_idx", "kernel", "hw_cycles", "sim_cycles", "signed_err_pct"])
            w.writerows(rows)

    brief = {}
    for cfg, errs in agg.items():
        brief[cfg] = {
            "kernels": len(errs),
            "gpc_cycles_mape_pct": round(sum(errs) / len(errs), 2) if errs else None,
        }
    return brief, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", help="Path to JSON sweep manifest")
    ap.add_argument("--dry-run", action="store_true", help="Validate paths and resources only")
    ap.add_argument("--resume", action="store_true", help="Skip stages already marked done")
    args = ap.parse_args()

    manifest_path = Path(args.manifest).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    work_dir = Path(os.path.expandvars(manifest["work_dir"]))
    work_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = work_dir / "logs"
    runs_dir = work_dir / "runs"
    results_dir = work_dir / "results"
    logs_dir.mkdir(exist_ok=True)
    runs_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)

    status_path = work_dir / "status.json"
    summary_csv = work_dir / "summary.csv"
    limits = manifest.get("limits", {})
    disk_path = manifest.get("disk_check_path", "/home")
    keep_html = bool(limits.get("keep_html", False))

    status = load_status(status_path, str(manifest_path))
    status["pid"] = os.getpid()
    status["gpu_profiling_used"] = False
    status["last_error"] = None

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    for k, v in manifest.get("env", {}).items():
        env[k] = os.path.expandvars(str(v))

    # Validate static files up front (never triggers GPU profiling).
    ada_root = Path(os.path.expandvars(manifest["ada_root"]))
    init_sh = ada_root / "release/lab/init.sh"
    runner_dir = Path(os.path.expandvars(manifest["runner_dir"]))
    stats_yml = Path(os.path.expandvars(manifest["stats_yml"]))
    maps_py = Path(os.path.expandvars(manifest["maps_py"]))

    for req in (init_sh, runner_dir, stats_yml, maps_py):
        if not req.exists():
            raise FileNotFoundError(f"Required file/dir missing: {req}")

    # Register additive YAML snippets if specified.
    for rel_path, content in manifest.get("yaml_files", {}).items():
        target = runner_dir / "util/job_launching" / rel_path
        if args.dry_run:
            print(f"[DRY-RUN] would ensure YAML: {target}")
        else:
            ensure_yaml_file(target, content)

    # Ensure symlinked trace/hw directories exist and validate every stage.
    stages = manifest["stages"]
    for st in stages:
        sim_exe = Path(os.path.expandvars(st["sim_exe"]))
        if not sim_exe.exists():
            raise FileNotFoundError(f"Simulator binary missing for stage {st['name']}: {sim_exe}")
        trace_root = Path(os.path.expandvars(st["trace_root"]))
        hw_root = Path(os.path.expandvars(st["hw_root"]))
        if "trace_links" in st:
            if args.dry_run:
                for src in st["trace_links"]:
                    p = Path(os.path.expandvars(src))
                    if not p.exists():
                        raise FileNotFoundError(f"Trace missing: {p}")
            else:
                ensure_symlinks(trace_root, st["trace_links"])
        elif not trace_root.exists():
            raise FileNotFoundError(f"Trace dir missing for stage {st['name']}: {trace_root}")

        if "hw_links" in st:
            if args.dry_run:
                for src in st["hw_links"]:
                    p = Path(os.path.expandvars(src))
                    if not p.exists():
                        raise FileNotFoundError(f"HW profile missing: {p}")
            else:
                ensure_symlinks(hw_root, st["hw_links"])
        elif not hw_root.exists():
            raise FileNotFoundError(f"HW profile dir missing for stage {st['name']}: {hw_root}")

    res = compute_resources(limits, disk_path)
    status["resources"] = res
    status["updated_at"] = utc_now()

    if args.dry_run:
        print(json.dumps({"dry_run": "ok", "stages": [s["name"] for s in stages], "resources": res}, indent=2))
        return 0

    status["state"] = "running"
    atomic_write_json(status_path, status)

    completed_durations = []
    total_stages = len(stages)
    lock_file = Path(os.path.expandvars(manifest.get("plot_lock", str(ada_root / "release/lab/logs/plot.lock"))))

    for idx, st in enumerate(stages):
        name = st["name"]
        prev = status["stages"].get(name, {})
        if args.resume and prev.get("state") == "done":
            if prev.get("duration_s"):
                completed_durations.append(prev["duration_s"])
            continue

        res = compute_resources(limits, disk_path)
        status["resources"] = res
        status["updated_at"] = utc_now()
        if res["pause_reason"]:
            status["state"] = "paused_resource"
            status["last_error"] = f"Paused before {name}: {res['pause_reason']}"
            atomic_write_json(status_path, status)
            print(status["last_error"], flush=True)
            return 2

        cores = int(min(res["safe_cores"], st.get("max_cores", res["safe_cores"])))
        t0 = time.monotonic()
        status["current_stage"] = name
        status["stages"][name] = {
            "state": "running",
            "started_at": utc_now(),
            "cores": cores,
            "suites": st["suites"],
            "configs": st["configs"],
        }
        atomic_write_json(status_path, status)

        run_dir = runs_dir / name
        res_dir = results_dir / name
        res_dir.mkdir(parents=True, exist_ok=True)
        if run_dir.exists():
            shutil.rmtree(run_dir)

        suites_csv = ",".join(st["suites"])
        configs_csv = ",".join(st["configs"])
        sim_exe = os.path.expandvars(st["sim_exe"])
        trace_root = os.path.expandvars(st["trace_root"])
        hw_root = os.path.expandvars(st["hw_root"])

        launch_log = logs_dir / f"{name}.launch.log"
        monitor_log = logs_dir / f"{name}.monitor.log"
        correl_log = logs_dir / f"{name}.correl.log"

        # Phase 1: CPU-only Accel-Sim replay
        post_overrides = st.get("post_config_overrides")
        if post_overrides:
            # Generate run dirs without launching so overrides go AFTER trace.config.
            setup_cmd = (
                f'set -e; export A="{ada_root}"; source "{init_sh}"; cd "{runner_dir}"; '
                f'"{runner_dir}/util/job_launching/run_simulations.py" '
                f'-B "{suites_csv}" -C "{configs_csv}" -r "{run_dir}" -N "{name}" '
                f'-T "{trace_root}" -s "{sim_exe}" --launcher local --cores {cores} --no_launch'
            )
            rc = run_shell(setup_cmd, launch_log, env)
            if rc != 0:
                status["state"] = "failed"
                status["last_error"] = f"Stage {name} setup failed (rc={rc}), see {launch_log}"
                status["stages"][name]["state"] = "failed"
                status["stages"][name]["ended_at"] = utc_now()
                atomic_write_json(status_path, status)
                return rc

            jobs = []
            for cfg_file in sorted(glob.glob(str(run_dir / "*" / "*" / "*" / "gpgpusim.config"))):
                cfg_path = Path(cfg_file)
                rel = cfg_path.relative_to(run_dir).parts
                app, args_dir, cfg_name = rel[0], rel[1], rel[2]
                if app == "gpgpu-sim-builds":
                    continue
                extra = post_overrides.get(cfg_name, [])
                if extra:
                    with open(cfg_path, "a", encoding="utf-8") as cfh:
                        cfh.write("\n# autobench post_config_overrides (after trace.config)\n")
                        for line in extra:
                            cfh.write(line + "\n")
                job_dir = cfg_path.parent
                exe_matches = sorted(glob.glob(str(run_dir / "gpgpu-sim-builds" / "*" / "accel-sim.out")))
                if not exe_matches:
                    raise FileNotFoundError(f"No accel-sim.out found in {run_dir / 'gpgpu-sim-builds'}")
                out_file = job_dir / f"{app}-{args_dir}.autobench.o{len(jobs)+1}"
                jobs.append((job_dir, exe_matches[0], out_file, cfg_name, app))

            if not jobs:
                status["state"] = "failed"
                status["last_error"] = f"Stage {name} generated 0 jobs"
                status["stages"][name]["state"] = "failed"
                status["stages"][name]["ended_at"] = utc_now()
                atomic_write_json(status_path, status)
                return 1

            def _run_one(item):
                jdir, exe, ofile, cname, aname = item
                cmd = f'export A="{ada_root}"; source "{init_sh}" >/dev/null 2>&1; cd "{jdir}"; exec "{exe}" -config ./gpgpusim.config -trace ./traces/kernelslist.g'
                with open(ofile, "w", encoding="utf-8") as fh:
                    p = subprocess.run(
                        ["bash", "-lc", cmd],
                        stdout=fh,
                        stderr=subprocess.STDOUT,
                        env=env,
                    )
                dp_val = ""
                try:
                    txt = Path(ofile).read_text(encoding="utf-8", errors="replace")
                    m = re.findall(r"-trace_opcode_latency_initiation_dp\s+(\S+)", txt)
                    if m:
                        dp_val = m[-1]
                except OSError:
                    pass
                return (cname, aname, p.returncode, str(ofile), dp_val)

            failures = []
            with open(monitor_log, "w", encoding="utf-8") as mf:
                mf.write(f"[{utc_now()}] Running {len(jobs)} jobs directly with {cores} workers (post_config_overrides)\n")
                mf.flush()
                with ThreadPoolExecutor(max_workers=cores) as pool:
                    futs = [pool.submit(_run_one, j) for j in jobs]
                    for fut in as_completed(futs):
                        cname, aname, jrc, ofile, dp_val = fut.result()
                        mf.write(f"[{utc_now()}] DONE {aname} | {cname} | rc={jrc} | dp={dp_val}\n")
                        mf.flush()
                        if jrc != 0:
                            failures.append((cname, aname, jrc, ofile))
            if failures:
                status["state"] = "failed"
                status["last_error"] = f"Stage {name} had {len(failures)} failed jobs: {failures[0]}"
                status["stages"][name]["state"] = "failed"
                status["stages"][name]["ended_at"] = utc_now()
                atomic_write_json(status_path, status)
                return 1
        else:
            launch_cmd = (
                f'set -e; export A="{ada_root}"; source "{init_sh}"; cd "{runner_dir}"; '
                f'"{runner_dir}/util/job_launching/run_simulations.py" '
                f'-B "{suites_csv}" -C "{configs_csv}" -r "{run_dir}" -N "{name}" '
                f'-T "{trace_root}" -s "{sim_exe}" --launcher local --cores {cores}'
            )
            rc = run_shell(launch_cmd, launch_log, env)
            if rc != 0:
                status["state"] = "failed"
                status["last_error"] = f"Stage {name} launch failed (rc={rc}), see {launch_log}"
                status["stages"][name]["state"] = "failed"
                status["stages"][name]["ended_at"] = utc_now()
                atomic_write_json(status_path, status)
                return rc

            # Phase 2: Monitor until completion
            monitor_cmd = (
                f'set -e; export A="{ada_root}"; source "{init_sh}"; cd "{runner_dir}"; '
                f'"{runner_dir}/util/job_launching/monitor_func_test.py" '
                f'-N "{name}" -r "{run_dir}" -S 8'
            )
            rc = run_shell(monitor_cmd, monitor_log, env)
            # Note: Python 3.6 compatibility (no text=True)
            monitor_text = monitor_log.read_text(encoding="utf-8", errors="replace")
            if rc != 0 or "All Tests Pass!" not in monitor_text:
                status["state"] = "failed"
                status["last_error"] = f"Stage {name} monitor failed (rc={rc}), see {monitor_log}"
                status["stages"][name]["state"] = "failed"
                status["stages"][name]["ended_at"] = utc_now()
                atomic_write_json(status_path, status)
                return rc or 1

        # Phase 3: Direct symlink-safe .csv.nsight comparison (always runs, tiny disk)
        nsight_csv = results_dir / "nsight_compare.csv"
        nsight_brief, _ = compare_run_nsight(run_dir, Path(hw_root), name, nsight_csv)

        # Optional Phase 3b: Full plot-correlation.py summary (only when manifest enables it)
        use_plot = bool(st.get("use_plot_correlation", manifest.get("use_plot_correlation", False)))
        brief = {}
        if use_plot:
            lock_file.parent.mkdir(parents=True, exist_ok=True)
            with open(lock_file, "w", encoding="utf-8") as lf:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                correl_cmd = (
                    f'set -e; export A="{ada_root}"; source "{init_sh}"; cd "{runner_dir}"; '
                    f'rm -rf util/plotting/correl-html; '
                    f'"{runner_dir}/util/job_launching/get_stats.py" '
                    f'-r "{run_dir}" -R -k -K -N "{name}" --stats_yml "{stats_yml}" > "{res_dir}/sim.csv"; '
                    f'"{runner_dir}/util/plotting/plot-correlation.py" '
                    f'-c "{res_dir}/sim.csv" -H "{hw_root}" -d "{maps_py}" -S "{res_dir}/summary.json"; '
                    f'cp util/plotting/correl-html/*.raw.csv "{res_dir}/" 2>/dev/null || true; '
                )
                if keep_html:
                    correl_cmd += f'rm -rf "{res_dir}/html"; mv util/plotting/correl-html "{res_dir}/html"'
                else:
                    correl_cmd += 'rm -rf util/plotting/correl-html'
                rc = run_shell(correl_cmd, correl_log, env)
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

            if rc != 0:
                status["state"] = "failed"
                status["last_error"] = f"Stage {name} correlation failed (rc={rc}), see {correl_log}"
                status["stages"][name]["state"] = "failed"
                status["stages"][name]["ended_at"] = utc_now()
                atomic_write_json(status_path, status)
                return rc

            summary_json = json.loads((res_dir / "summary.json").read_text(encoding="utf-8"))
            append_summary_rows(summary_csv, name, summary_json)
            for cfg_name, cdata in summary_json.get("configs", {}).items():
                gpc = cdata.get("stats", {}).get("gpc_cycles", {})
                l1w = cdata.get("stats", {}).get("l1-write-misses", {})
                occ = cdata.get("stats", {}).get("occupancy", {})
                brief[cfg_name] = {
                    "gpc_cycles_err_pct": round(gpc["mean_abs_err_pct"], 2) if isinstance(gpc.get("mean_abs_err_pct"), (int, float)) else None,
                    "gpc_cycles_correl": round(gpc["correl"], 4) if isinstance(gpc.get("correl"), (int, float)) else None,
                    "l1_write_miss_err_pct": round(l1w["mean_abs_err_pct"], 2) if isinstance(l1w.get("mean_abs_err_pct"), (int, float)) else None,
                    "occupancy_err_pct": round(occ["mean_abs_err_pct"], 2) if isinstance(occ.get("mean_abs_err_pct"), (int, float)) else None,
                }
        else:
            brief = nsight_brief

        dur = round(time.monotonic() - t0, 1)
        completed_durations.append(dur)
        remaining = total_stages - (idx + 1)
        avg_dur = sum(completed_durations) / len(completed_durations)
        eta_s = round(avg_dur * remaining, 1) if remaining > 0 else 0.0
        eta_at = (
            (dt.datetime.now(dt.timezone.utc).astimezone() + dt.timedelta(seconds=eta_s)).isoformat(timespec="seconds")
            if remaining > 0
            else utc_now()
        )

        status["stages"][name] = {
            "state": "done",
            "ended_at": utc_now(),
            "duration_s": dur,
            "cores": cores,
            "summary": brief,
        }
        status["eta_seconds"] = eta_s
        status["eta_at"] = eta_at
        status["resources"] = compute_resources(limits, disk_path)
        status["updated_at"] = utc_now()
        atomic_write_json(status_path, status)

        # Clean up large raw sim run outputs after stats are saved (keeps disk lean)
        if not limits.get("keep_raw_runs", False) and run_dir.exists():
            shutil.rmtree(run_dir)

    status["current_stage"] = None
    status["state"] = "done"
    status["finished_at"] = utc_now()
    status["eta_seconds"] = 0.0
    status["updated_at"] = utc_now()
    atomic_write_json(status_path, status)
    return 0


if __name__ == "__main__":
    sys.exit(main())
