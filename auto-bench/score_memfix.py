#!/usr/bin/env python3
import collections, csv, math, re, sys
from pathlib import Path

BASE_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("run-memfix-val")
OUT_DIR = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/tmp/memfix_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)

HW_MAP = {
    "mf_pipe89":   Path("$ADA_ROOT/release/lab/pipe-hw/3"),
    "mf_ciada":    Path("$ADA_ROOT/release/lab/dispatch-runner/hw_run/device-0/12.4"),
    "mf_cil2":     Path("$ADA_ROOT/release/lab/dispatch-runner/hw_run/device-0/12.4"),
    "mf_cap":      Path("$ADA_ROOT/release/lab/dispatch-runner/hw_run/device-0/12.4"),
    "mf_dirty":    Path("$ADA_ROOT/release/lab/dispatch-runner/hw_run/device-0/12.4"),
    "mf_win":      Path("$ADA_ROOT/release/lab/dispatch-runner/hw_run/device-0/12.4"),
    "mf_poly":     Path("$ADA_ROOT/release/lab/dispatch-runner/hw_run/device-0/12.4"),
    "mf_rod20":    Path("$ADA_ROOT/release/lab/ctrl/suites/hw"),
    "mf_rod31_is": Path("$ADA_ROOT/release/lab/ctrl/suites/hw"),
}

REAL_STAGES = {"mf_poly", "mf_rod20", "mf_rod31_is"}

METRICS = [
    "gpc_cycles", "warp_inst", "shmem_bk",
    "l1_gld_acc", "l1_gld_hit", "l1_gld_miss",
    "l1_gst_acc", "l1_gst_hit", "l1_gst_miss",
    "l2_rd_acc", "l2_rd_hit", "l2_rd_miss",
    "l2_wr_acc", "dram_rd", "dram_wr", "occ",
]

CUM_KEYS = [
    "warp_inst", "shmem_bk",
    "l1_gld_acc", "l1_gld_hit", "l1_gld_miss",
    "l1_gst_acc", "l1_gst_hit", "l1_gst_miss",
    "l2_rd_acc", "l2_rd_hit", "l2_rd_miss",
    "l2_wr_acc", "dram_rd", "dram_wr",
    "comb_sec", "comb_ack",
]

def gstat(blk, prefix, acc, field):
    pat = re.escape(f"{prefix}[{acc}][{field}]") + r"\s*=\s*(\d+)"
    m = re.search(pat, blk)
    return float(m.group(1)) if m else 0.0

def parse_sim_kernels(path):
    txt = open(str(path), errors="replace").read()
    if "exit detected" not in txt:
        return []
    out = []
    for blk in txt.split("kernel_name = ")[1:]:
        d = {"kernel": blk.splitlines()[0].strip()}
        for k, pat in [
            ("gpc_cycles", r"gpu_sim_cycle\s*=\s*(\d+)"),
            ("warp_inst",  r"gpgpu_n_tot_w_icount\s*=\s*(\d+)"),
            ("shmem_bk",   r"gpgpu_n_shmem_bkconflict\s*=\s*(\d+)"),
            ("comb_sec",   r"l1_combined_store_sectors\s*=\s*(\d+)"),
            ("comb_ack",   r"l1_combined_store_acks\s*=\s*(\d+)"),
        ]:
            m = re.search(pat, blk)
            d[k] = float(m.group(1)) if m else 0.0 if k.startswith("comb_") else None
        if "Total_core_cache_stats_breakdown" in blk:
            d["l1_gld_acc"]  = gstat(blk, "Total_core_cache_stats_breakdown", "GLOBAL_ACC_R", "TOTAL_ACCESS")
            d["l1_gld_hit"]  = (gstat(blk, "Total_core_cache_stats_breakdown", "GLOBAL_ACC_R", "HIT")
                                + gstat(blk, "Total_core_cache_stats_breakdown", "GLOBAL_ACC_R", "HIT_RESERVED"))
            d["l1_gld_miss"] = (gstat(blk, "Total_core_cache_stats_breakdown", "GLOBAL_ACC_R", "MISS")
                                + gstat(blk, "Total_core_cache_stats_breakdown", "GLOBAL_ACC_R", "SECTOR_MISS"))
            d["l1_gst_acc"]  = gstat(blk, "Total_core_cache_stats_breakdown", "GLOBAL_ACC_W", "TOTAL_ACCESS")
            d["l1_gst_hit"]  = (gstat(blk, "Total_core_cache_stats_breakdown", "GLOBAL_ACC_W", "HIT")
                                + gstat(blk, "Total_core_cache_stats_breakdown", "GLOBAL_ACC_W", "HIT_RESERVED"))
            d["l1_gst_miss"] = (gstat(blk, "Total_core_cache_stats_breakdown", "GLOBAL_ACC_W", "MISS")
                                + gstat(blk, "Total_core_cache_stats_breakdown", "GLOBAL_ACC_W", "SECTOR_MISS"))
        if "L2_cache_stats_breakdown" in blk:
            d["l2_rd_acc"]  = (gstat(blk, "L2_cache_stats_breakdown", "GLOBAL_ACC_R", "TOTAL_ACCESS")
                               + gstat(blk, "L2_cache_stats_breakdown", "LOCAL_ACC_R", "TOTAL_ACCESS"))
            d["l2_rd_hit"]  = (gstat(blk, "L2_cache_stats_breakdown", "GLOBAL_ACC_R", "HIT")
                               + gstat(blk, "L2_cache_stats_breakdown", "LOCAL_ACC_R", "HIT"))
            d["l2_rd_miss"] = (gstat(blk, "L2_cache_stats_breakdown", "GLOBAL_ACC_R", "MISS")
                               + gstat(blk, "L2_cache_stats_breakdown", "GLOBAL_ACC_R", "SECTOR_MISS")
                               + gstat(blk, "L2_cache_stats_breakdown", "LOCAL_ACC_R", "MISS")
                               + gstat(blk, "L2_cache_stats_breakdown", "LOCAL_ACC_R", "SECTOR_MISS"))
            d["l2_wr_acc"]  = (gstat(blk, "L2_cache_stats_breakdown", "GLOBAL_ACC_W", "TOTAL_ACCESS")
                               + gstat(blk, "L2_cache_stats_breakdown", "LOCAL_ACC_W", "TOTAL_ACCESS"))
        # Sum n_rd and n_wr_bk across all Memory Partitions
        n_rd_vals = [float(x) for x in re.findall(r"\bn_rd\s*=\s*(\d+)", blk)]
        n_wr_vals = [float(x) for x in re.findall(r"\bn_wr_bk\s*=\s*(\d+)", blk)]
        d["dram_rd"] = sum(n_rd_vals) if n_rd_vals else 0.0
        d["dram_wr"] = sum(n_wr_vals) if n_wr_vals else 0.0
        mo = re.search(r"gpu_occupancy\s*=\s*([0-9.]+)%", blk)
        d["occ"] = float(mo.group(1)) if mo else None
        out.append(d)
    for k in CUM_KEYS:
        prev = 0.0
        for d in out:
            v = d.get(k)
            if v is None:
                continue
            if v >= prev:
                d[k] = v - prev
                prev = v
            else:
                prev = v
    return out

def parse_hw(hw_root, app, args_dir):
    for c in (hw_root / app / args_dir, hw_root / app):
        if c.exists():
            csvs = sorted(c.glob("*.csv.nsight"))
            if csvs:
                break
    else:
        return []
    rows = list(csv.reader(open(str(csvs[0]), errors="replace")))
    if len(rows) < 3:
        return []
    hdr = rows[0]
    def col(n): return hdr.index(n) if n in hdr else -1
    cmap = {
        "gpc_cycles":  col("gpc__cycles_elapsed.avg"),
        "warp_inst":   col("sm__inst_executed.sum"),
        "shmem_bk_ld": col("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum"),
        "shmem_bk_st": col("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum"),
        "l1_gld_acc":  col("l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"),
        "l1_gld_hit":  col("l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum"),
        "l1_gld_miss": col("l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum"),
        "l1_gst_acc":  col("l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum"),
        "l1_gst_hit":  col("l1tex__t_sectors_pipe_lsu_mem_global_op_st_lookup_hit.sum"),
        "l1_gst_miss": col("l1tex__t_sectors_pipe_lsu_mem_global_op_st_lookup_miss.sum"),
        "l2_rd_acc":   col("lts__t_sectors_srcunit_tex_op_read.sum"),
        "l2_rd_hit":   col("lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum"),
        "l2_rd_miss":  col("lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum"),
        "l2_wr_acc":   col("lts__t_sectors_srcunit_tex_op_write.sum"),
        "dram_rd":     col("dram__sectors_read.sum"),
        "dram_wr":     col("dram__sectors_write.sum"),
        "occ":         col("sm__warps_active.avg.pct_of_peak_sustained_active"),
    }
    out = []
    for r in rows[2:]:
        if len(r) < 10:
            continue
        d = {"kernel": r[4]}
        for k, i in cmap.items():
            try:
                d[k] = float(r[i]) if (0 <= i < len(r) and r[i] != "") else None
            except ValueError:
                d[k] = None
        d["shmem_bk"] = (d.get("shmem_bk_ld") or 0.0) + (d.get("shmem_bk_st") or 0.0)
        out.append(d)
    return out

def pearson(xs, ys):
    n = len(xs)
    if n < 2:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (dx * dy) if dx > 0 and dy > 0 else 1.0

def short_cfg(c):
    return c.split("F2FD-")[-1]

pairs = collections.defaultdict(lambda: collections.defaultdict(list))  # cfg -> metric -> [(hw, sim)]
by_app = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(float)))
by_app_cyc_errs = collections.defaultdict(lambda: collections.defaultdict(list))
stage_cyc_errs = collections.defaultdict(lambda: collections.defaultdict(list))
real_krn_errs = collections.defaultdict(list)
real_krn_signed = collections.defaultdict(list)
comb_checks = []
missing = []

for st, hw_root in sorted(HW_MAP.items()):
    st_dir = BASE_DIR / "runs" / st
    if not st_dir.exists():
        continue
    for of in sorted(st_dir.glob("*/*/*/*.autobench.o*")):
        rel = of.relative_to(st_dir).parts
        app, args_dir, cfg = rel[0], rel[1], rel[2]
        if app == "gpgpu-sim-builds":
            continue
        scfg = short_cfg(cfg)
        sims = parse_sim_kernels(of)
        hws = parse_hw(hw_root, app, args_dir)
        if not sims or not hws or len(sims) != len(hws):
            missing.append((st, app, args_dir, scfg, len(sims), len(hws)))
            continue
        app_key = f"{st}:{app}/{args_dir}"
        cs = sum(d.get("comb_sec", 0.0) for d in sims)
        ca = sum(d.get("comb_ack", 0.0) for d in sims)
        comb_checks.append((app_key, scfg, cs, ca, cs == ca))
        by_app[(st, app, args_dir)][scfg]["comb_sec"] += cs
        by_app[(st, app, args_dir)][scfg]["comb_ack"] += ca
        by_app[(st, app, args_dir)][scfg]["n_krn"] += len(sims)
        for sd, hd in zip(sims, hws):
            for m in METRICS:
                sv, hv = sd.get(m), hd.get(m)
                if sv is not None and hv is not None:
                    pairs[scfg][m].append((hv, sv))
                    if m in ("gpc_cycles", "l2_wr_acc", "dram_wr", "dram_rd", "l1_gld_hit", "l1_gld_acc"):
                        by_app[(st, app, args_dir)][scfg][f"hw_{m}"] += hv
                        by_app[(st, app, args_dir)][scfg][f"sim_{m}"] += sv
            hv, sv = hd.get("gpc_cycles"), sd.get("gpc_cycles")
            if hv and hv > 0 and sv is not None:
                se = (sv - hv) / hv * 100.0
                by_app_cyc_errs[(st, app, args_dir)][scfg].append(se)
                stage_cyc_errs[st][scfg].append(abs(se))
                if st in REAL_STAGES:
                    real_krn_errs[scfg].append(abs(se))
                    real_krn_signed[scfg].append(se)

cfgs = sorted(pairs.keys())
print(f"Configs: {cfgs}")
print(f"Missing/mismatched logs: {len(missing)}")
if missing:
    for x in missing[:10]:
        print("  MISS:", x)
bad_comb = [c for c in comb_checks if not c[4]]
print(f"Combine checks: {len(comb_checks)-len(bad_comb)}/{len(comb_checks)} EXACT (comb_sec == comb_ack)")
if bad_comb:
    for x in bad_comb[:10]:
        print("  BAD_COMB:", x)

# 1. Full 16-metric scorecard
sc_rows = []
for m in METRICS:
    row = {"metric": m}
    for c in cfgs:
        ps = pairs[c][m]
        gt0 = [(h, s) for h, s in ps if h > 0]
        hs = sum(h for h, s in ps)
        ss = sum(s for h, s in ps)
        agg = (ss - hs) / hs * 100.0 if hs > 0 else 0.0
        aerrs = sorted(abs(s - h) / h * 100.0 for h, s in gt0)
        mape = sum(aerrs) / len(aerrs) if aerrs else 0.0
        med = aerrs[len(aerrs) // 2] if aerrs else 0.0
        r = pearson([h for h, s in ps], [s for h, s in ps])
        row[f"{c}_n"] = len(gt0)
        row[f"{c}_hw"] = round(hs, 1)
        row[f"{c}_sim"] = round(ss, 1)
        row[f"{c}_agg"] = round(agg, 2)
        row[f"{c}_mape"] = round(mape, 2)
        row[f"{c}_med"] = round(med, 2)
        row[f"{c}_r"] = round(r, 4) if r is not None else ""
    sc_rows.append(row)

with open(OUT_DIR / "memfix_scorecard_compare.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(sc_rows[0].keys()))
    w.writeheader()
    w.writerows(sc_rows)

print("\n=== 16-METRIC ACCEL-SIM SCORECARD (ALL 9 STAGES) ===")
hdr = f"{'Metric':<12} | {'n':>3} | " + " | ".join(f"{c:>26}" for c in cfgs)
print(hdr)
print("-" * len(hdr))
for r in sc_rows:
    cells = []
    for c in cfgs:
        cells.append(f"agg {r[f'{c}_agg']:+6.2f}% mp {r[f'{c}_mape']:6.2f}% R {r[f'{c}_r']:.4f}")
    print(f"{r['metric']:<12} | {r[f'{cfgs[0]}_n']:>3} | " + " | ".join(cells))

# 2. Per-app table
app_rows = []
print("\n=== REAL-APP HEADLINE (mf_poly + mf_rod20 + mf_rod31_is) ===")
for c in cfgs:
    real_apps = [k for k in by_app if k[0] in REAL_STAGES]
    amapes = []
    for k in real_apps:
        hwc = by_app[k][c]["hw_gpc_cycles"]
        simc = by_app[k][c]["sim_gpc_cycles"]
        if hwc > 0:
            amapes.append(abs(simc - hwc) / hwc * 100.0)
    kerrs = real_krn_errs[c]
    ksgn = real_krn_signed[c]
    km_med = sorted(kerrs)[len(kerrs) // 2]
    print(f"  {c:<12}: {len(amapes)} apps | AppMAPE={sum(amapes)/len(amapes):.2f}% | KrnMAPE={sum(kerrs)/len(kerrs):.2f}% | Med|Err|={km_med:.2f}% | KrnBias={sum(ksgn)/len(ksgn):+.2f}% | n_krn={len(kerrs)}")

for k in sorted(by_app.keys()):
    st, app, args_dir = k
    r = {"stage": st, "app": app, "args": args_dir}
    for c in cfgs:
        d = by_app[k][c]
        r[f"{c}_nkrn"] = int(d["n_krn"])
        for m in ("gpc_cycles", "l2_wr_acc", "dram_wr", "dram_rd", "l1_gld_hit"):
            hw, sm = d[f"hw_{m}"], d[f"sim_{m}"]
            r[f"{c}_hw_{m}"] = round(hw, 1)
            r[f"{c}_sim_{m}"] = round(sm, 1)
            r[f"{c}_err_{m}"] = round((sm - hw) / hw * 100.0, 2) if hw > 0 else ""
        r[f"{c}_comb_sec"] = int(d["comb_sec"])
        r[f"{c}_comb_ack"] = int(d["comb_ack"])
    app_rows.append(r)

with open(OUT_DIR / "memfix_by_app.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(app_rows[0].keys()))
    w.writeheader()
    w.writerows(app_rows)

print("\n=== PER-APP COMPARISON (cyc / l2_wr / dram_wr / l1_gld_hit errors %) ===")
for r in app_rows:
    st, app, args = r["stage"], r["app"], r["args"]
    b, m = "MF_BASE", "MF_C1T38_M3"
    def fmt(key):
        v = r[key]
        return f"{v:+6.1f}%" if v != "" else "   n/a "
    print(f"{st:<11} {app:<24} {args[:12]:<12} | cyc {fmt(f'{b}_err_gpc_cycles')}->{fmt(f'{m}_err_gpc_cycles')} | l2w {fmt(f'{b}_err_l2_wr_acc')}->{fmt(f'{m}_err_l2_wr_acc')} | dwr {fmt(f'{b}_err_dram_wr')}->{fmt(f'{m}_err_dram_wr')} | l1h {fmt(f'{b}_err_l1_gld_hit')}")

print("\nSaved CSVs to", OUT_DIR)
