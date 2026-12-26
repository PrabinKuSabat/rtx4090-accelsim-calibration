"""Optional RTX 4090 cache diagnostics for plot-correlation.py --data_mappings."""
from pathlib import Path
exec((Path(this_directory) / "correl_mappings.py").read_text())

for level, stem, hw_prefix in [
    ("L1", "Total_core_cache_stats_breakdown", "l1tex__t_sectors_pipe_lsu_mem_global_op_"),
    ("L2", "L2_cache_stats_breakdown", "lts__t_sectors_srcunit_tex_op_"),
]:
    for direction, op, label in [("R", "ld", "read"), ("W", "st", "write")]:
        prefix = hw_prefix + (op if level == "L1" else label)
        fields = [("miss", ("MISS", "SECTOR_MISS"), "misses")]
        if level == "L2":
            if direction == "R":
                fields.append(("hit", ("HIT", "HIT_RESERVED"), "hits with pending fills"))
            else:
                fields.append(("hit", ("HIT", "WRITE_ALLOCATED"), "hits with allocation"))
        for lookup, counters, title in fields:
            keys = [
                rf"\s+{stem}\[GLOBAL_ACC_{direction}\]\[{counter}\]\s*=\s*(.*)"
                for counter in counters
            ]
            correl_list.append(CorrelStat(
                chart_name=f"{level} {label} {title}",
                plotfile=f"{level.lower()}-{label}-{title.replace(' ', '-')}",
                hw_eval=f'np.average(hw["{prefix}_lookup_{lookup}.sum"])',
                hw_error=None,
                sim_eval=" + ".join(f"float(sim[{key!r}])" for key in keys),
                hw_name="all", drophwnumbelow=0, plottype="log", stattype="counter",
            ))

# A write allocated by lazy fetch stays in L2. Preserve the tag miss chart
# and report the non-absorbed remainder separately, never as a DRAM write.
correl_list.append(CorrelStat(
    chart_name="L2 writes without hit or allocation",
    plotfile="l2-write-unabsorbed",
    hw_eval='np.average(hw["lts__t_sectors_srcunit_tex_op_write_lookup_miss.sum"])',
    hw_error=None,
    sim_eval=r'float(sim["\s+L2_cache_stats_breakdown\[GLOBAL_ACC_W\]\[TOTAL_ACCESS\]\s*=\s*(.*)"])'
             r'-float(sim["\s+L2_cache_stats_breakdown\[GLOBAL_ACC_W\]\[HIT\]\s*=\s*(.*)"])'
             r'-float(sim["\s+L2_cache_stats_breakdown\[GLOBAL_ACC_W\]\[WRITE_ALLOCATED\]\s*=\s*(.*)"])',
    hw_name="NVIDIA GeForce RTX 4090", drophwnumbelow=0,
    plottype="linear", stattype="counter",
))
