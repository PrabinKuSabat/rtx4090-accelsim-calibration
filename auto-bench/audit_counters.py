#!/usr/bin/env python3
import collections, csv, re, sys
from pathlib import Path

BASE_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('run-full-val')
HW_MAP = {
    'fv_pipe89': Path('$ADA_ROOT/release/lab/pipe-hw/3'),
    'fv_ciada': Path('$ADA_ROOT/release/lab/dispatch-runner/hw_run/device-0/12.4'),
    'fv_cil2': Path('$ADA_ROOT/release/lab/dispatch-runner/hw_run/device-0/12.4'),
    'fv_capacity': Path('$ADA_ROOT/release/lab/dispatch-runner/hw_run/device-0/12.4'),
    'fv_ispa': Path('$ADA_ROOT/release/lab/dispatch-runner/hw_run/device-0/12.4'),
    'fv_rod20': Path('$ADA_ROOT/release/lab/ctrl/suites/hw'),
    'fv_rod31_ispass': Path('$ADA_ROOT/release/lab/ctrl/suites/hw'),
}

CUM_KEYS = ['warp_inst', 'shmem_bk', 'l1_rd_hit', 'l1_rd_miss', 'l1_rd_acc',
            'l1_wr_hit', 'l1_wr_miss', 'l1_wr_acc', 'l2_rd_hit', 'l2_rd_miss']

def parse_sim_kernels(path):
    txt = open(str(path), errors='replace').read()
    if 'exit detected' not in txt:
        return []
    out = []
    for blk in txt.split('kernel_name = ')[1:]:
        d = {'kernel': blk.splitlines()[0].strip()}
        for k, pat in [
            ('gpc_cycles', r'gpu_sim_cycle\s*=\s*(\d+)'),
            ('warp_inst', r'gpgpu_n_tot_w_icount\s*=\s*(\d+)'),
            ('shmem_bk', r'gpgpu_n_shmem_bkconflict\s*=\s*(\d+)'),
        ]:
            m = re.search(pat, blk)
            d[k] = float(m.group(1)) if m else None
        def gstat(prefix, acc, field):
            pat = re.escape(prefix + '[' + acc + '][' + field + ']') + r'\s*=\s*(\d+)'
            m2 = re.search(pat, blk)
            return float(m2.group(1)) if m2 else 0.0
        if 'Total_core_cache_stats_breakdown' in blk:
            d['l1_rd_hit'] = gstat('Total_core_cache_stats_breakdown', 'GLOBAL_ACC_R', 'HIT')
            d['l1_rd_miss'] = (gstat('Total_core_cache_stats_breakdown', 'GLOBAL_ACC_R', 'MISS')
                               + gstat('Total_core_cache_stats_breakdown', 'GLOBAL_ACC_R', 'SECTOR_MISS')
                               + gstat('Total_core_cache_stats_breakdown', 'GLOBAL_ACC_R', 'HIT_RESERVED'))
            d['l1_rd_acc'] = gstat('Total_core_cache_stats_breakdown', 'GLOBAL_ACC_R', 'TOTAL_ACCESS')
            d['l1_wr_hit'] = gstat('Total_core_cache_stats_breakdown', 'GLOBAL_ACC_W', 'HIT')
            d['l1_wr_miss'] = (gstat('Total_core_cache_stats_breakdown', 'GLOBAL_ACC_W', 'MISS')
                               + gstat('Total_core_cache_stats_breakdown', 'GLOBAL_ACC_W', 'SECTOR_MISS')
                               + gstat('Total_core_cache_stats_breakdown', 'GLOBAL_ACC_W', 'HIT_RESERVED'))
            d['l1_wr_acc'] = gstat('Total_core_cache_stats_breakdown', 'GLOBAL_ACC_W', 'TOTAL_ACCESS')
        if 'L2_cache_stats_breakdown' in blk:
            d['l2_rd_hit'] = gstat('L2_cache_stats_breakdown', 'GLOBAL_ACC_R', 'HIT')
            d['l2_rd_miss'] = (gstat('L2_cache_stats_breakdown', 'GLOBAL_ACC_R', 'MISS')
                               + gstat('L2_cache_stats_breakdown', 'GLOBAL_ACC_R', 'SECTOR_MISS')
                               + gstat('L2_cache_stats_breakdown', 'GLOBAL_ACC_R', 'HIT_RESERVED'))
        mo = re.search(r'gpu_occupancy\s*=\s*([0-9.]+)%', blk)
        d['occ'] = float(mo.group(1)) if mo else None
        out.append(d)
    # Cumulative -> per-kernel delta (only if monotonically non-decreasing)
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
            csvs = sorted(c.glob('*.csv.nsight'))
            if csvs:
                break
    else:
        return []
    rows = list(csv.reader(open(str(csvs[0]), errors='replace')))
    if len(rows) < 3:
        return []
    hdr = rows[0]
    def col(n): return hdr.index(n) if n in hdr else -1
    cmap = {
        'gpc_cycles': col('gpc__cycles_elapsed.avg'),
        'warp_inst': col('sm__inst_executed.sum'),
        'shmem_bk_ld': col('l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum'),
        'shmem_bk_st': col('l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum'),
        'l1_rd_acc': col('l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum'),
        'l1_rd_miss': col('l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum'),
        'l1_wr_acc': col('l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum'),
        'l1_wr_miss': col('l1tex__t_sectors_pipe_lsu_mem_global_op_st_lookup_miss.sum'),
        'l1_wr_hit': col('l1tex__t_sectors_pipe_lsu_mem_global_op_st_lookup_hit.sum'),
        'l2_rd_hit': col('lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum'),
        'l2_rd_miss': col('lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum'),
        'occ': col('sm__warps_active.avg.pct_of_peak_sustained_active'),
    }
    out = []
    for r in rows[2:]:
        if len(r) < 10:
            continue
        d = {'kernel': r[4]}
        for k, i in cmap.items():
            try:
                d[k] = float(r[i]) if (0 <= i < len(r) and r[i] != '') else None
            except ValueError:
                d[k] = None
        d['shmem_bk'] = (d.get('shmem_bk_ld') or 0.0) + (d.get('shmem_bk_st') or 0.0)
        out.append(d)
    return out

metrics = ['gpc_cycles', 'warp_inst', 'shmem_bk', 'l1_rd_acc', 'l1_rd_miss', 'l1_wr_acc', 'l1_wr_miss', 'l1_wr_hit', 'l2_rd_hit', 'l2_rd_miss', 'occ']
agg_err = collections.defaultdict(lambda: collections.defaultdict(list))
agg_sum = collections.defaultdict(lambda: collections.defaultdict(lambda: [0.0, 0.0]))
for st, hw_root in sorted(HW_MAP.items()):
    st_dir = BASE_DIR / 'runs' / st
    if not st_dir.exists():
        continue
    for of in sorted(st_dir.glob('*/*/*/*.autobench.o*')):
        rel = of.relative_to(st_dir).parts
        app, args_dir, cfg = rel[0], rel[1], rel[2]
        if app == 'gpgpu-sim-builds':
            continue
        sims = parse_sim_kernels(of)
        hws = parse_hw(hw_root, app, args_dir)
        if not sims or not hws or len(sims) != len(hws):
            continue
        for sd, hd in zip(sims, hws):
            for m in metrics:
                sv, hv = sd.get(m), hd.get(m)
                if sv is not None and hv is not None:
                    agg_sum[cfg][m][0] += hv
                    agg_sum[cfg][m][1] += sv
                    if hv > 0:
                        agg_err[cfg][m].append(abs(sv - hv) / hv * 100.0)

for cfg in sorted(agg_sum):
    short = 'BASE4K' if cfg.endswith('ENTRY4K') else cfg.split('-')[-1]
    print('\n=== %s ===' % short)
    print('  %-12s %4s %9s %9s %8s %8s' % ('METRIC', 'n>0', 'HW_sum', 'Sim_sum', 'AggErr%', 'MAPE%'))
    for m in metrics:
        hs, ss = agg_sum[cfg][m]
        vs = agg_err[cfg].get(m, [])
        if hs == 0 and ss == 0:
            continue
        ae = (ss - hs) / hs * 100.0 if hs > 0 else float('nan')
        mp = sum(vs)/len(vs) if vs else float('nan')
        print('  %-12s %4d %9.0f %9.0f %+7.2f%% %7.2f%%' % (m, len(vs), hs, ss, ae, mp))
