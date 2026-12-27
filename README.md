# RTX 4090 (SM 8.9) Accel-Sim Calibration

![GPU](https://img.shields.io/badge/GPU-RTX%204090%20(SM%208.9)-76B900?style=flat-square&logo=nvidia)
![Simulator](https://img.shields.io/badge/Simulator-Accel--Sim%20%2F%20GPGPU--Sim-blue?style=flat-square)
![CUDA](https://img.shields.io/badge/CUDA-12.4%20%2F%20NCU-informational?style=flat-square)
![Built with](https://img.shields.io/badge/Built%20with-Google%20Antigravity-4285F4?style=flat-square)

Source patches, **`SM89_RTX4090`** simulator configs, automated CPU-only benchmarking harness (`auto-bench`), hardware validation tools, and raw correlation CSVs for calibrating **Accel-Sim / GPGPU-Sim** to match a real **NVIDIA GeForce RTX 4090 (Ada Lovelace, SM 8.9)** against **Nsight Compute (NCU)** counters.

> **Built with Google Antigravity:** Automated sweep orchestration, source-level C++ auditing, counter-mapping verification, and repository curation were performed collaboratively with **Google Antigravity**.

---

## Repository Structure

| Directory | Contents |
|---|---|
| [`configs/SM89_RTX4090/`](configs/SM89_RTX4090/) | `gpgpusim.config`, `trace.config`, `README.md`, memset checker, and CUDA boundary tests (`copy_boundary.cu`, `check_boundary.py`) |
| [`patches/`](patches/) | Minimal C++ diffs for `accel-sim-framework` and `gpgpu-sim`:<br>• `accelsim_trace_f2fd.patch` — SM89 FP64 convert issue rate (`-trace_sm89_fp64_convert 1`)<br>• `gpgpusim_sc_modes.patch` — Opt-in L1D write-combining modes `0..5` (`-gpgpu_l1_store_combine_mode`, default `0` = strict original)<br>• `rtx4090-complete.patch`, `store.patch`, `sector.patch`, `signed-width.patch`, `main-staged.patch`<br>• `optional/` — `sys-load.patch`, `tag-stats.yml`, `maps.py`, `define-store-tags.yml` |
| [`auto-bench/`](auto-bench/) | Resource-aware, CPU-only simulation harness (`autobench.py`, 90% dynamic core scaling, RAM/disk guards), Accel-Sim 2.0 + extended scorecard (`score_v2.py`), legacy 16-metric scorecard (`score_memfix.py`), counter auditor (`audit_counters.py`), patch helper (`patch_sc.py`), and fast micro-probes (`probe_m4.py`, `probe_wc.py`, `probe_mq.py`) |
| [`validation/`](validation/) | Standalone verification scripts (`verify.py`, `rtx4090.yml`, `rtx4090_mappings.py`, `scope.py`) |
| [`results/`](results/) | Raw comparison CSVs across 16 metrics (cycles, warp insts, shared bank conflicts, L1/L2/DRAM, occupancy, Pearson `R`) |

---

## Calibration Flow

```mermaid
flowchart LR
    A["Traces + NCU Counters"] --> B["Exact Counter Audit (validation/ + score_memfix.py)"]
    B --> C["Compute & Scheduler (F2FD + oldest)"]
    C --> D["L1D BW & Write-Coalescing (l1_banks=2, MQ64, mode=4)"]
    D --> E["L2 Cleaning vs DRAM Wr (C1_T38)"]
    E --> F["Unseen Holdout Validation (16 Metrics + R)"]
```

## Current Verified Progress (Raw CSVs in [`results/`](results/))

| Metric | Baseline (`BASE4K`) | Calibrated (`MF_C1T38_M3` / `probe-mq`) | Notes |
|---|---:|---:|---|
| **29-App Cycle MAPE** *(incl. `NN/28`, `irreg`, `poly2D`, `PitchLPS`)* | `16.67%` | **`9.91%`** *(27 apps w/ `44/205`: **`8.72%`**)* | **`OV4_MQ64_C48_39_187`** (15/15 stages, `316/316` exact `comb==acks`) |
| **Real-App Kernel MAPE (`496` krn)** | `17.26%` | **`8.01%`** *(Med **`6.27%`**, Bias **`+1.73%`**)* | Clean sweep across `CiAda` `5.38%`, `CiL2` `9.73%`, `rod20` `7.15%`, `rod31_is` `8.42%` |
| **Unseen `polybench-2DConvolution`** | `30.11%` | **`7.83%`** | **`3.85×` reduction** (zero tuning on holdout) |
| **Unseen `irregular` (`24` krn)** | `21.08%` | **`10.56%`** | **Halved** (zero tuning on holdout) |
| **`PitchLPS` (warm `ispass-2009-LPS`)** | `+29.0%` *(cold)* | **`+1.48%`** | `l2_rd_miss = -0.01%` agg (`R = 1.0000`) |
| **`l2_wr_acc` MAPE (`537` krn)** | `14.33%–16.18%` *(M3)* | **`3.05%–3.31%`** | **`4.3×–5.3×` collapse!** (`R = 0.9998`, `gauss64` `+122% → +18.1%`, `l1_lat` `-0.10%`) |
| **`dram_wr` (`n_wr_bk`)** | MAPE `143.25%`, `R = 0.8220` | **MAPE `68%–73%`, `R = 0.9822`** | `l2_clean_cycles=1`, `threshold=38` |
| **Exact Non-Cycle Counters** | exact | **`0.00%` `shmem_bk`, `0.02%` `warp_inst`, `0.01%` `l1_gst_acc`** | `R = 1.0000` |


## Accel-Sim 2.0 + Extended Metrics — Latest Champion `V5_M4_CCD4_C1T38` ([`results/v5_scorecard_v2.csv`](results/v5_scorecard_v2.csv))

Promoted after full `75`-target validation (`166/168` OK, including full `particlefilter_float-rodinia-3.1` across all 36 kernels) using **`-trace_sm89_fp64_conv_mode 4`** (routing `F2F`, `F2I.F64`, `I2F.F64`, `FRND.F64`, `MUFU.RCP64H`, and `MUFU.RSQ64H` to the SM 8.9 DP pipe) alongside `MQ64_C48` (64-entry L1 miss queue, 48-cycle store-combine mode 4) and `C1_T38` (L2 cleaner 1 cyc/sector above 38% dirty lines).

| Bucket | Metric | n | OV4 Total Err | **V5 Total Err** | OV4 NMAE | **V5 NMAE** | **V5 MAPE** | **V5 P90** | **V5 `R`** | **V5 `CCC`** | **V5 `≤ ±15%`** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`real_30_all`** | **Cycles** *(incl. `pf_float`)* | `532` | `-11.96%` | **`-5.45%`** | `15.10%` | **`8.65%`** | **`8.89%`** | **`14.56%`** | **`0.9997`** | **`0.9970`** | **`91.2%`** |
| `real_30_all` | **Warp Instructions** | `532` | `+0.10%` | `+0.10%` | `0.99%` | `0.99%` | `1.03%` | `0.00%` | `0.9999` | `0.9999` | `98.3%` |
| `real_30_all` | **Occupancy** | `532` | `-7.49%` | `-7.52%` | `8.84%` | `8.87%` | `14.18%` | `54.06%` | `0.9857` | `0.9794` | `68.6%` |
| `real_30_all` | **Shared Bank Conflicts** | `59` | `+0.37%` | **`0.00%`** | `0.37%` | **`0.00%`** | **`0.00%`** | **`0.00%`** | **`1.0000`** | **`1.0000`** | **`100.0%`** |
| `real_30_all` | **L2 Total Accesses** | `532` | `+4.18%` | `+4.18%` | `7.43%` | **`7.42%`** | `2.25%` | **`6.89%`** | `0.9864` | `0.9830` | `96.4%` |
| `real_30_all` | **DRAM Read Sectors** | `63` | `-6.44%` | `-6.45%` | `6.60%` | **`6.59%`** | `73.08%` | `100.00%` | **`0.9998`** | `0.9997` | `22.2%` |
| **`real_29_excl_pf`** | **Cycles** *(excl. `pf_float`)* | `496` | `-3.65%` | **`-3.64%`** | `9.66%` | **`9.66%`** | `8.01%` | **`13.60%`** | `0.9584` | `0.9462` | **`93.8%`** |
| `writeback_84` | **Cycles** | `84` | `+1.52%` | `+1.52%` | `28.43%` | `28.43%` | `23.89%` | `39.78%` | `0.8704` | `0.8535` | `35.7%` |
| `writeback_84` | **DRAM Write Sectors** | `74` | `+40.77%` | `+40.77%` | `50.88%` | `50.88%` | `69.47%` | `100.00%` | `0.9325` | `0.8531` | `8.1%` |

*(Previous full `OV4_MQ64_C48_39_187` 19-metric breakdown including L1D/L2 hit rates and `r_cancel = +0.0452` is preserved in [`results/ov4_scorecard_v2.csv`](results/ov4_scorecard_v2.csv).)*

## Applying Patches & Running the Harness

```bash
# 1. Apply optional SM89 FP64-convert patch to accel-sim-framework/gpu-simulator
cd <accel-sim-framework/gpu-simulator>
git apply /path/to/patches/accelsim_trace_f2fd.patch

# 2. Apply optional L1D store-combining patch (default mode 0 = strict original)
cd <gpgpu-sim-dir>
git apply /path/to/patches/gpgpusim_sc_modes.patch

# 3. Copy SM89_RTX4090 config into gpgpu-sim/configs/tested-cfgs/
cp -r configs/SM89_RTX4090 <gpgpu-sim-dir>/configs/tested-cfgs/

# 4. Run the automated benchmark runner / 16-metric scorecard
export ADA_ROOT=/path/to/your/ada4090
python3 auto-bench/autobench.py --dry-run <manifest.json>
python3 auto-bench/score_memfix.py <run-dir> ./out
```

*No proprietary NVIDIA source, benchmark binaries, CUDA traces, or internal lab host/user details are included. Paths in `auto-bench/` use portable `$ADA_ROOT` / `$CONDA_PREFIX` placeholders.*
