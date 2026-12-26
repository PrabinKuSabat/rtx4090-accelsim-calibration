"""Summarize DRAM attribution using numeric NCU raw rows from run_hw.py."""
import csv
from pathlib import Path
import sys
fields = [
    'lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum',
    'lts__t_sectors_srcunit_l1_op_read_lookup_miss.sum',
    'lts__t_sectors_aperture_device_op_read_lookup_miss.sum',
    'lts__t_sectors_op_read_lookup_miss.sum',
    'lts__t_sectors_op_write_lookup_miss.sum',
    'lts__t_sectors_aperture_device_op_write_lookup_miss.sum',
    'dram__sectors_read.sum', 'dram__sectors_write.sum',
    'l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum',
    'l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum']
w=csv.writer(sys.stdout)
w.writerow(['app','kernels']+fields)
for p in sorted(Path(sys.argv[1]).glob('*/*/*.nsight')):
    with p.open() as fh:
        data=[r for r in csv.DictReader(fh) if r["ID"].isdigit()]
    def total(key):
        v=[row.get(key) for row in data]
        if not all(s and s not in ('n/a','N/A') for s in v): return "NA"
        return int(sum(float(s.replace(',','')) for s in v))
    w.writerow([p.parents[1].name.split('-')[0],len(data)]+list(map(total,fields)))
