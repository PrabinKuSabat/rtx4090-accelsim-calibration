"""Supplemental plots. Use only with an instrumented backend and STORETAGS."""
from pathlib import Path
exec((Path(this_directory) / "rtx4090_mappings.py").read_text())

for bucket, label in [('miss', 'misses'), ('hit', 'hits')]:
    key = rf"l1_global_store_tag_{label}\s*=\s*(.*)"
    correl_list.append(CorrelStat(
        chart_name=f"L1 global store tag {label}",
        plotfile=f"l1-store-tag-{label}",
        hw_eval=f'np.average(hw["l1tex__t_sectors_pipe_lsu_mem_global_op_st_lookup_{bucket}.sum"])',
        hw_error=None, sim_eval=f'float(sim[{key!r}])',
        hw_name="NVIDIA GeForce RTX 4090", drophwnumbelow=0,
        plottype="linear", stattype="counter",
    ))
