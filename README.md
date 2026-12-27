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
| [`auto-bench/`](auto-bench/) | Resource-aware, CPU-only simulation harness (`autobench.py`, 90% dynamic core scaling, RAM/disk guards), 16-metric scorecard (`score_memfix.py`), counter auditor (`audit_counters.py`), patch helper (`patch_sc.py`), and fast micro-probes (`probe_m4.py`, `probe_wc.py`, `probe_mq.py`) |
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
