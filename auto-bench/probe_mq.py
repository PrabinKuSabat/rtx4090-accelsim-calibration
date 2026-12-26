import os, re, shutil, subprocess, time, json
from concurrent.futures import ThreadPoolExecutor

BASE = os.path.expanduser("$ADA_ROOT/release/lab/auto-bench")
OUT = os.path.join(BASE, "probe-mq")
BIN = os.path.expanduser("$ADA_ROOT/release/lab/conversion-review/gpu-simulator/build-sc/accel-sim.out")
LIB = os.path.expanduser("$ADA_ROOT/release/lab/conversion-review/gpu-simulator/gpgpu-sim/lib/gcc-11.4.0/cuda-12040/release")
CONDA_LIB = "$CONDA_PREFIX/lib"

TARGETS = {
    "l1_lat":      ("run-memfix-val/runs/mf_ciada/l1_lat/__blocks_1___fast/RTX4090-SASS-STORETAGS-JOIN32-CLEAN4-ENTRY4K-F2FD-MF_C1T38_M3", 2054.0, 94406.1),
    "STO":         ("run-memfix-val/runs/mf_rod31_is/ispass-2009-STO/None/RTX4090-SASS-STORETAGS-JOIN32-CLEAN4-ENTRY4K-F2FD-MF_C1T38_M3", 7124.0, 13042.5),
    "gauss64":     ("run-memfix-val/runs/mf_rod31_is/gaussian-rodinia-3.1/_s_64/RTX4090-SASS-STORETAGS-JOIN32-CLEAN4-ENTRY4K-F2FD-MF_C1T38_M3", 21423.0, 528812.5),
    "gauss16":     ("run-memfix-val/runs/mf_rod31_is/gaussian-rodinia-3.1/_s_16/RTX4090-SASS-STORETAGS-JOIN32-CLEAN4-ENTRY4K-F2FD-MF_C1T38_M3", 354.0, 131203.7),
    "pathfinder":  ("run-memfix-val/runs/mf_rod20/pathfinder-rodinia-2.0-ft/1000_20_5___data_result_1000_20_5_txt/RTX4090-SASS-STORETAGS-JOIN32-CLEAN4-ENTRY4K-F2FD-MF_C1T38_M3", 529.0, 26128.5),
    "bfs31_g2":    ("run-memfix-val/runs/mf_rod31_is/bfs-rodinia-3.1/__data_graph65536_txt/RTX4090-SASS-STORETAGS-JOIN32-CLEAN4-ENTRY4K-F2FD-MF_C1T38_M3", 289402.0, 165987.1),
    "heartwall20": ("run-memfix-val/runs/mf_rod20/heartwall-rodinia-2.0-ft/__data_test_avi_1___data_result_1_txt/RTX4090-SASS-STORETAGS-JOIN32-CLEAN4-ENTRY4K-F2FD-MF_C1T38_M3", 19875.0, 9707.5),
    "evict_64":    ("run-memfix-val/runs/mf_cap/eviction/64/RTX4090-SASS-STORETAGS-JOIN32-CLEAN4-ENTRY4K-F2FD-MF_C1T38_M3", 393216.0, 64211.7),
    "sbc1":        ("run-memfix-val/runs/mf_ciada/shared_bank_conflicts/1/RTX4090-SASS-STORETAGS-JOIN32-CLEAN4-ENTRY4K-F2FD-MF_C1T38_M3", 32768.0, 7543.5),
    "sbc2":        ("run-memfix-val/runs/mf_ciada/shared_bank_conflicts/2/RTX4090-SASS-STORETAGS-JOIN32-CLEAN4-ENTRY4K-F2FD-MF_C1T38_M3", 32768.0, 5713.5),
}

MQ64 = "-gpgpu_cache:dl1 S:4:128:256,L:T:m:L:L,A:384:48,64:0,32"
MQ128 = "-gpgpu_cache:dl1 S:4:128:256,L:T:m:L:L,A:384:48,128:0,32"

VARIANTS = {
    "M3_BASE":          [],
    "MQ64_C32_L44_R205": ["-gpgpu_l1_store_combine_mode 4", "-gpgpu_l1_store_combine_cycles 32", MQ64, "-gpgpu_l1_latency 44", "-gpgpu_l2_rop_latency 205"],
    "MQ64_C32_L44_R220": ["-gpgpu_l1_store_combine_mode 4", "-gpgpu_l1_store_combine_cycles 32", MQ64, "-gpgpu_l1_latency 44", "-gpgpu_l2_rop_latency 220"],
    "MQ128_C32_L44_R205":["-gpgpu_l1_store_combine_mode 4", "-gpgpu_l1_store_combine_cycles 32", MQ128, "-gpgpu_l1_latency 44", "-gpgpu_l2_rop_latency 205"],
    "MQ128_C32_L44_R220":["-gpgpu_l1_store_combine_mode 4", "-gpgpu_l1_store_combine_cycles 32", MQ128, "-gpgpu_l1_latency 44", "-gpgpu_l2_rop_latency 220"],
    "MQ64_C48_L44_R205": ["-gpgpu_l1_store_combine_mode 4", "-gpgpu_l1_store_combine_cycles 48", MQ64, "-gpgpu_l1_latency 44", "-gpgpu_l2_rop_latency 205"],
}

def find_env(run_dir):
    env = os.environ.copy()
    ld_paths = [CONDA_LIB, LIB]
    jr = os.path.join(run_dir, "justrun.sh")
    if os.path.exists(jr):
        for m in re.findall(r"export LD_LIBRARY_PATH=([^\n]+)", open(jr).read()):
            ld_paths.append(m)
    if env.get("LD_LIBRARY_PATH"):
        ld_paths.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(ld_paths)
    return env

def run_one(tname, vname):
    rel, hw_l2w, hw_cyc = TARGETS[tname]
    src = os.path.join(BASE, rel)
    wdir = os.path.join(OUT, "work", "%s__%s" % (tname, vname))
    logp = os.path.join(wdir, "out.log")
    if os.path.exists(wdir): shutil.rmtree(wdir)
    os.makedirs(wdir, exist_ok=True)
    shutil.copy2(os.path.join(src, "gpgpusim.config"), os.path.join(wdir, "gpgpusim.config"))
    for f in os.listdir(src):
        if f in ("gpgpusim.config", "out.log") or ".autobench." in f or f.startswith("gpgpu-sim-out_") or f.startswith("perf_counter"):
            continue
        os.symlink(os.path.join(src, f), os.path.join(wdir, f))
    if VARIANTS[vname]:
        with open(os.path.join(wdir, "gpgpusim.config"), "a") as cf:
            cf.write("\n# probe-mq\n")
            for line in VARIANTS[vname]:
                cf.write(line + "\n")
    t0 = time.time()
    with open(logp, "w") as lf:
        subprocess.run([BIN, "-config", "./gpgpusim.config", "-trace", "./traces/kernelslist.g"],
                       cwd=wdir, env=find_env(src), stdout=lf, stderr=subprocess.STDOUT, timeout=600)
    txt = open(logp, errors="ignore").read()
    if "exit detected" not in txt:
        return {"target": tname, "variant": vname, "ok": False, "dt": round(time.time()-t0, 1)}
    blocks = txt.split("kernel_name = ")[1:]
    tot_cyc = 0; l2_wr = 0; prev_w = 0; dram_wr = 0; prev_d = 0
    for b in blocks:
        mc = re.search(r"gpu_sim_cycle\s*=\s*(\d+)", b)
        if mc: tot_cyc += int(mc.group(1))
        def gs(sec, acc, stat):
            m = re.search(sec + r"\[" + acc + r"\]\[" + stat + r"\]\s*=\s*(\d+)", b)
            return int(m.group(1)) if m else 0
        cw = gs("L2_cache_stats_breakdown","GLOBAL_ACC_W","TOTAL_ACCESS") + gs("L2_cache_stats_breakdown","LOCAL_ACC_W","TOTAL_ACCESS")
        l2_wr += (cw - prev_w) if cw >= prev_w else cw
        prev_w = cw
        cd = sum(int(x) for x in re.findall(r"\bn_wr_bk\s*=\s*(\d+)", b))
        dram_wr += (cd - prev_d) if cd >= prev_d else cd
        prev_d = cd
    comb = [int(x) for x in re.findall(r"l1_combined_store_sectors\s*=\s*(\d+)", txt)]
    acks = [int(x) for x in re.findall(r"l1_combined_store_acks\s*=\s*(\d+)", txt)]
    return {
        "target": tname, "variant": vname, "ok": True,
        "tot_cyc": tot_cyc, "hw_cyc": hw_cyc,
        "cyc_err_pct": round((tot_cyc - hw_cyc) / hw_cyc * 100.0, 2) if hw_cyc else None,
        "hw_l2w": hw_l2w, "sim_l2w": l2_wr,
        "l2w_err_pct": round((l2_wr - hw_l2w) / hw_l2w * 100.0, 2) if hw_l2w else None,
        "dram_wr": dram_wr,
        "combined": comb[-1] if comb else 0,
        "acks": acks[-1] if acks else 0,
        "dt": round(time.time() - t0, 1),
    }

def main():
    t0 = time.time()
    jobs = [(t, v) for t in TARGETS for v in VARIANTS]
    print("Starting probe-mq: %d jobs on 28 workers" % len(jobs), flush=True)
    with ThreadPoolExecutor(max_workers=28) as ex:
        res = list(ex.map(lambda j: run_one(*j), jobs))
    with open(os.path.join(OUT, "results.json"), "w") as fp:
        json.dump({"elapsed_s": round(time.time() - t0, 1), "results": res}, fp, indent=2)
    print("DONE in %.1fs" % (time.time() - t0), flush=True)

if __name__ == "__main__":
    main()
