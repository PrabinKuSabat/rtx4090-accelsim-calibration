#!/usr/bin/env python3
"""Accel-Sim 2.0 + Extended Mathematical Correlation Scorecard.

Computes all standard Accel-Sim / Accel-Sim 2.0 published paper metrics
(cycles, IPC, warp instructions, occupancy, shared bank conflicts,
L1D/L2 accesses, hits, misses, hit rates, DRAM read/write sectors)
plus 5 stronger statistical diagnostics:
  - NMAE  (size-weighted error: sum|S-H| / sum(H))
  - CCC   (Lin's Concordance Correlation Coefficient, checks exact y = x)
  - GMFR  (Geometric Mean Fold Ratio: exp(mean(ln(S/H))), symmetric bias)
  - P90 & Within-15% (tail reliability & acceptable-error hit rate)
  - r_cancel (signed cycle error vs signed L2-write error correlation)

Includes exact NCU <-> GPGPU-Sim parity mappings:
  - l1_rd_hit  = HIT + HIT_RESERVED (MSHR hits count as hits in NCU)
  - l2_acc     = GLOBAL_ACC + LOCAL_ACC
  - l2_wr_hit  = HIT + WRITE_ALLOCATED (lazy write-allocate counts as hit in NCU)
  - dram_rd    = sum(n_rd) across memory partitions
  - dram_wr    = sum(n_wr_bk) across memory partitions
  - warp_inst  = gpgpu_n_tot_w_icount
  - shmem_bk   = ld_conflicts + st_conflicts
"""
import collections, csv, math, os, re, sys
from pathlib import Path

ADA_ROOT = Path(os.environ.get("ADA_ROOT", "$ADA_ROOT"))
BASE = Path(sys.argv[1]) if len(sys.argv) > 1 else ADA_ROOT / "release/lab/auto-bench/run-overnight-v4/runs"
CFG = sys.argv[2] if len(sys.argv) > 2 else "OV4_MQ64_C48_39_187"
OUT_DIR = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("/tmp/ov4_v2_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)

HW_DISP = ADA_ROOT / "release/lab/dispatch-runner/hw_run/device-0/12.4"
HW_CTRL = ADA_ROOT / "release/lab/ctrl/suites/hw"

HW_MAP = {
    "ov4_unseen_poly":    HW_DISP,
    "ov4_unseen_irreg":   HW_DISP,
    "ov4_pitchlps":       HW_DISP,
    "ov4_rod20":          HW_CTRL,
    "ov4_rod31_is":       HW_CTRL,
    "ov4_heavy_pf":       HW_CTRL,
    "ov4_l2_clean_dirty": HW_DISP,
    "ov4_l2_clean_win":   HW_DISP,
    "ov4_heavy_cap":      HW_DISP,
}
REAL = {"ov4_unseen_poly", "ov4_unseen_irreg", "ov4_pitchlps", "ov4_rod20", "ov4_rod31_is", "ov4_heavy_pf"}
WB = {"ov4_l2_clean_dirty", "ov4_l2_clean_win", "ov4_heavy_cap"}

def gs(b, p, a, f):
    m = re.search(re.escape(p + "[" + a + "][" + f + "]") + r"\s*=\s*(\d+)", b)
    return float(m.group(1)) if m else 0.0

def psim(p):
    t = open(str(p), errors="replace").read()
    if "exit detected" not in t:
        return []
    out = []
    for b in t.split("kernel_name = ")[1:]:
        d = {}
        mc = re.search(r"gpu_sim_cycle\s*=\s*(\d+)", b); d["cyc"] = float(mc.group(1)) if mc else 0.0
        mi = re.search(r"gpgpu_n_tot_w_icount\s*=\s*(\d+)", b); d["winst"] = float(mi.group(1)) if mi else 0.0
        mb = re.search(r"gpgpu_n_shmem_bkconflict\s*=\s*(\d+)", b); d["sbk"] = float(mb.group(1)) if mb else 0.0
        mo = re.search(r"gpu_occupancy\s*=\s*([0-9.]+)%", b); d["occ"] = float(mo.group(1)) if mo else 0.0
        d["l1_rd_acc"]  = gs(b, "Total_core_cache_stats_breakdown", "GLOBAL_ACC_R", "TOTAL_ACCESS")
        d["l1_rd_hit"]  = (gs(b, "Total_core_cache_stats_breakdown", "GLOBAL_ACC_R", "HIT")
                           + gs(b, "Total_core_cache_stats_breakdown", "GLOBAL_ACC_R", "HIT_RESERVED"))
        d["l1_rd_miss"] = (gs(b, "Total_core_cache_stats_breakdown", "GLOBAL_ACC_R", "MISS")
                           + gs(b, "Total_core_cache_stats_breakdown", "GLOBAL_ACC_R", "SECTOR_MISS"))
        d["l1_wr_acc"]  = gs(b, "Total_core_cache_stats_breakdown", "GLOBAL_ACC_W", "TOTAL_ACCESS")
        d["l2_rd_acc"]  = (gs(b, "L2_cache_stats_breakdown", "GLOBAL_ACC_R", "TOTAL_ACCESS")
                           + gs(b, "L2_cache_stats_breakdown", "LOCAL_ACC_R", "TOTAL_ACCESS"))
        d["l2_rd_hit"]  = (gs(b, "L2_cache_stats_breakdown", "GLOBAL_ACC_R", "HIT")
                           + gs(b, "L2_cache_stats_breakdown", "LOCAL_ACC_R", "HIT"))
        d["l2_rd_miss"] = (gs(b, "L2_cache_stats_breakdown", "GLOBAL_ACC_R", "MISS")
                           + gs(b, "L2_cache_stats_breakdown", "GLOBAL_ACC_R", "SECTOR_MISS")
                           + gs(b, "L2_cache_stats_breakdown", "LOCAL_ACC_R", "MISS")
                           + gs(b, "L2_cache_stats_breakdown", "LOCAL_ACC_R", "SECTOR_MISS"))
        d["l2_wr_acc"]  = (gs(b, "L2_cache_stats_breakdown", "GLOBAL_ACC_W", "TOTAL_ACCESS")
                           + gs(b, "L2_cache_stats_breakdown", "LOCAL_ACC_W", "TOTAL_ACCESS"))
        # Exact NCU parity: lazy write-allocate counts as a write lookup hit on Ada/Ampere
        d["l2_wr_hit"]  = (gs(b, "L2_cache_stats_breakdown", "GLOBAL_ACC_W", "HIT")
                           + gs(b, "L2_cache_stats_breakdown", "LOCAL_ACC_W", "HIT")
                           + gs(b, "L2_cache_stats_breakdown", "GLOBAL_ACC_W", "WRITE_ALLOCATED")
                           + gs(b, "L2_cache_stats_breakdown", "LOCAL_ACC_W", "WRITE_ALLOCATED"))
        d["dram_rd"]    = sum(float(x) for x in re.findall(r"\bn_rd\s*=\s*(\d+)", b))
        d["dram_wr"]    = sum(float(x) for x in re.findall(r"\bn_wr_bk\s*=\s*(\d+)", b))
        out.append(d)
    for k in ("winst","sbk","l1_rd_acc","l1_rd_hit","l1_rd_miss","l1_wr_acc","l2_rd_acc","l2_rd_hit","l2_rd_miss","l2_wr_acc","l2_wr_hit","dram_rd","dram_wr"):
        prev = 0.0
        for d in out:
            v = d[k]; d[k] = v - prev if v >= prev else v; prev = v
    return out

def phw(hr, app, args):
    for c in (hr / app / args, hr / app):
        if c.exists():
            cs = sorted(c.glob("*.csv.nsight"))
            if cs:
                break
    else:
        return []
    rows = list(csv.reader(open(str(cs[0]), errors="replace")))
    if len(rows) < 3:
        return []
    h = rows[0]
    def ci(n): return h.index(n) if n in h else -1
    cm = {
        "cyc": ci("gpc__cycles_elapsed.avg"), "winst": ci("sm__inst_executed.sum"),
        "sbk1": ci("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum"),
        "sbk2": ci("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum"),
        "occ": ci("sm__warps_active.avg.pct_of_peak_sustained_active"),
        "l1_rd_acc": ci("l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"),
        "l1_rd_hit": ci("l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum"),
        "l1_rd_miss": ci("l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum"),
        "l1_wr_acc": ci("l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum"),
        "l2_rd_acc": ci("lts__t_sectors_srcunit_tex_op_read.sum"),
        "l2_rd_hit": ci("lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum"),
        "l2_rd_miss": ci("lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum"),
        "l2_wr_acc": ci("lts__t_sectors_srcunit_tex_op_write.sum"),
        "l2_wr_hit": ci("lts__t_sectors_srcunit_tex_op_write_lookup_hit.sum"),
        "dram_rd": ci("dram__sectors_read.sum"), "dram_wr": ci("dram__sectors_write.sum"),
    }
    out = []
    for r in rows[2:]:
        if len(r) < 10:
            continue
        d = {}
        for k, i in cm.items():
            try:
                d[k] = float(r[i]) if 0 <= i < len(r) and r[i] != "" else 0.0
            except ValueError:
                d[k] = 0.0
        d["sbk"] = d["sbk1"] + d["sbk2"]
        out.append(d)
    return out

def calc_stats(ps):
    n = len(ps)
    xs = [h for h, s in ps]; ys = [s for h, s in ps]
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in ps) / n
    vx = sum((x - mx) ** 2 for x in xs) / n
    vy = sum((y - my) ** 2 for y in ys) / n
    r = cov / math.sqrt(vx * vy) if vx > 0 and vy > 0 else 1.0
    ccc = (2 * cov) / (vx + vy + (mx - my) ** 2) if (vx + vy + (mx - my) ** 2) > 0 else 1.0
    hs = sum(xs); ss = sum(ys)
    nmae = sum(abs(s - h) for h, s in ps) / hs * 100.0 if hs > 0 else 0.0
    gt0 = [(h, s) for h, s in ps if h > 0]
    aerrs = sorted(abs(s - h) / h * 100.0 for h, s in gt0)
    mape = sum(aerrs) / len(aerrs) if aerrs else 0.0
    med = aerrs[len(aerrs) // 2] if aerrs else 0.0
    p90 = aerrs[int(len(aerrs) * 0.9)] if aerrs else 0.0
    w15 = sum(1 for e in aerrs if e <= 15.0) / len(aerrs) * 100.0 if aerrs else 0.0
    both = [s / h for h, s in gt0 if s > 0]
    gmfr = math.exp(sum(math.log(x) for x in both) / len(both)) if both else 0.0
    return dict(n=len(gt0), hw_sum=round(hs, 1), sim_sum=round(ss, 1),
                tot_err_pct=round((ss - hs) / hs * 100.0, 2) if hs > 0 else 0.0,
                nmae_pct=round(nmae, 2), mape_pct=round(mape, 2),
                med_pct=round(med, 2), p90_pct=round(p90, 2),
                pearson_r=round(r, 4), lins_ccc=round(ccc, 4),
                gmfr=round(gmfr, 3), within_15_pct=round(w15, 1))

def main():
    buckets = {
        "real_30_all": collections.defaultdict(list),
        "real_29_excl_pf": collections.defaultdict(list),
        "writeback_84": collections.defaultdict(list),
    }
    sc_all, sl_all = [], []
    for st, hr in sorted(HW_MAP.items()):
        for of in sorted((BASE / st).glob("*/*/*" + CFG + "/*.autobench.o*")):
            rel = of.relative_to(BASE / st).parts
            app, args = rel[0], rel[1]
            sims = psim(of); hws = phw(hr, app, args)
            if not sims or len(sims) != len(hws):
                continue
            target_names = ["writeback_84"] if st in WB else (["real_30_all"] if st == "ov4_heavy_pf" else ["real_30_all", "real_29_excl_pf"])
            for sd, hd in zip(sims, hws):
                for bn in target_names:
                    bk = buckets[bn]
                    for k in ("cyc","winst","sbk","occ","l1_rd_acc","l1_rd_hit","l1_rd_miss","l1_wr_acc","l2_rd_acc","l2_rd_hit","l2_rd_miss","l2_wr_acc","l2_wr_hit","dram_rd","dram_wr"):
                        bk[k].append((hd[k], sd[k]))
                    bk["l2_tot_acc"].append((hd["l2_rd_acc"] + hd["l2_wr_acc"], sd["l2_rd_acc"] + sd["l2_wr_acc"]))
                    bk["l2_tot_hit"].append((hd["l2_rd_hit"] + hd["l2_wr_hit"], sd["l2_rd_hit"] + sd["l2_wr_hit"]))
                    if hd["cyc"] > 0 and sd["cyc"] > 0:
                        bk["ipc"].append((hd["winst"] / hd["cyc"], sd["winst"] / sd["cyc"]))
                    if hd["l1_rd_acc"] >= 100:
                        bk["l1_rd_hr_pct"].append((hd["l1_rd_hit"] / hd["l1_rd_acc"] * 100.0, sd["l1_rd_hit"] / sd["l1_rd_acc"] * 100.0 if sd["l1_rd_acc"] > 0 else 0.0))
                    if hd["l2_rd_acc"] >= 100:
                        bk["l2_rd_hr_pct"].append((hd["l2_rd_hit"] / hd["l2_rd_acc"] * 100.0, sd["l2_rd_hit"] / sd["l2_rd_acc"] * 100.0 if sd["l2_rd_acc"] > 0 else 0.0))
                    if hd["l2_wr_acc"] >= 100:
                        bk["l2_wr_hr_pct"].append((hd["l2_wr_hit"] / hd["l2_wr_acc"] * 100.0, sd["l2_wr_hit"] / sd["l2_wr_acc"] * 100.0 if sd["l2_wr_acc"] > 0 else 0.0))
                if st in REAL and hd["cyc"] > 0 and sd["cyc"] > 0 and hd["l2_wr_acc"] > 0:
                    sc_all.append((sd["cyc"] - hd["cyc"]) / hd["cyc"] * 100.0)
                    sl_all.append((sd["l2_wr_acc"] - hd["l2_wr_acc"]) / hd["l2_wr_acc"] * 100.0)

    out_rows = []
    for bn, metrics in [
        ("real_30_all", ["cyc","ipc","winst","occ","sbk","l1_rd_acc","l1_rd_hit","l1_rd_hr_pct","l1_wr_acc","l2_tot_acc","l2_tot_hit","l2_rd_acc","l2_rd_hit","l2_rd_hr_pct","l2_rd_miss","l2_wr_acc","l2_wr_hit","l2_wr_hr_pct","dram_rd"]),
        ("real_29_excl_pf", ["cyc","ipc","winst","occ","l1_rd_hit","l1_rd_hr_pct","l2_tot_acc","l2_tot_hit","l2_rd_hr_pct","l2_wr_acc","l2_wr_hit","l2_wr_hr_pct"]),
        ("writeback_84", ["cyc","l2_wr_acc","l2_wr_hit","l2_wr_hr_pct","dram_wr"]),
    ]:
        print("\n=== " + bn.upper() + " ===")
        for m in metrics:
            ps = buckets[bn][m]
            if not ps:
                continue
            s = calc_stats(ps)
            s["bucket"] = bn; s["metric"] = m
            out_rows.append(s)
            print("  %-14s n=%3d | HW=%12s SIM=%12s (%+6.2f%%) | NMAE=%5.2f%% MAPE=%5.2f%% Med=%4.1f%% P90=%4.1f%% | R=%.4f CCC=%.4f GMFR=%.3f <=15%%=%4.1f%%" % (
                m, s["n"], format(s["hw_sum"], ",.0f"), format(s["sim_sum"], ",.0f"),
                s["tot_err_pct"], s["nmae_pct"], s["mape_pct"], s["med_pct"], s["p90_pct"],
                s["pearson_r"], s["lins_ccc"], s["gmfr"], s["within_15_pct"]))

    n = len(sc_all)
    mc, ml = sum(sc_all) / n, sum(sl_all) / n
    num = sum((a - mc) * (b - ml) for a, b in zip(sc_all, sl_all))
    dc = math.sqrt(sum((a - mc) ** 2 for a in sc_all)); dl = math.sqrt(sum((b - ml) ** 2 for b in sl_all))
    print("\nr_cancel (corr(cyc_err%%, l2_wr_err%%)) = %+.4f" % (num / (dc * dl)))

    out_csv = OUT_DIR / "ov4_scorecard_v2.csv"
    cols = ["bucket","metric","n","hw_sum","sim_sum","tot_err_pct","nmae_pct","mape_pct","med_pct","p90_pct","pearson_r","lins_ccc","gmfr","within_15_pct"]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(out_rows)
    print("Wrote", out_csv)

if __name__ == "__main__":
    main()
