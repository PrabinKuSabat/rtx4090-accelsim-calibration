#!/usr/bin/env python3
"""Aggregate run-broad-f2fd + run-overnight nsight_compare.csv into a ranked report."""
import csv
import datetime as dt
import statistics
from collections import defaultdict
from pathlib import Path

BASE = Path("$ADA_ROOT/release/lab/auto-bench")
CSV_PATHS = [
    BASE / "run-broad-f2fd" / "results" / "nsight_compare.csv",
    BASE / "run-overnight" / "results" / "nsight_compare.csv",
]
OUT = BASE / "run-overnight" / "summary_report.md"


def short_cfg(cfg):
    return cfg.replace("RTX4090-SASS-STORETAGS-JOIN32-CLEAN4-", "")


def main():
    # (stage, cfg) -> app -> list of signed_err_pct / hw / sim
    by_cfg = defaultdict(lambda: defaultdict(list))
    by_cfg_kernel = defaultdict(list)

    for p in CSV_PATHS:
        if not p.exists():
            continue
        with open(p, "r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                st = row["stage"]
                cfg = short_cfg(row["config"])
                app = row["app"].split("/")[0]
                hw = float(row["hw_cycles"])
                sim = float(row["sim_cycles"])
                err = float(row["signed_err_pct"])
                key = ("pipe89" if st == "ov_pipe89_all" else "apps", cfg)
                by_cfg[key][app].append((hw, sim, err))
                by_cfg_kernel[key].append(err)

    lines = [
        "# RTX 4090 Overnight Sweep Summary",
        "",
        f"Generated: {dt.datetime.now().isoformat(timespec='seconds')}",
        "",
    ]

    for group, title in [("apps", "Real Apps (Rodinia 3.1 + ISPASS 2009 + Rodinia 2.0-ft)"), ("pipe89", "Microbenchmark (`pipe89`, 6 kernels)")]:
        lines.append(f"## {title}")
        lines.append("")
        lines.append("| Config | Apps | Kernels | App MAPE (%) | Kernel MAPE (%) | Median |Err| (%) | Mean Signed Bias (%) | Worst App (err) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
        ranked = []
        for (g, cfg), apps_map in by_cfg.items():
            if g != group:
                continue
            app_errs = []
            app_signed = []
            worst = ("", 0.0)
            for app, vals in apps_map.items():
                hw_tot = sum(v[0] for v in vals)
                sim_tot = sum(v[1] for v in vals)
                if hw_tot <= 0:
                    continue
                se = 100.0 * (sim_tot - hw_tot) / hw_tot
                app_errs.append(abs(se))
                app_signed.append(se)
                if abs(se) > abs(worst[1]):
                    worst = (app, se)
            k_errs = by_cfg_kernel[(g, cfg)]
            if not app_errs:
                continue
            ranked.append((
                sum(app_errs) / len(app_errs),
                cfg,
                len(app_errs),
                len(k_errs),
                sum(abs(e) for e in k_errs) / len(k_errs),
                statistics.median(app_errs),
                sum(app_signed) / len(app_signed),
                f"{worst[0]} ({worst[1]:+.1f}%)",
            ))
        for row in sorted(ranked):
            mape, cfg, na, nk, kmape, med, bias, w = row
            lines.append(f"| `{cfg}` | {na} | {nk} | **{mape:.2f}** | {kmape:.2f} | {med:.2f} | {bias:+.2f} | {w} |")
        lines.append("")

    # Per-outlier comparison across top app configs
    outliers = [
        "ispass-2009-AES",
        "hotspot-rodinia-3.1",
        "backprop-rodinia-3.1",
        "ispass-2009-NQU",
        "nw-rodinia-2.0-ft",
        "ispass-2009-BFS",
        "hotspot-rodinia-2.0-ft",
        "heartwall-rodinia-2.0-ft",
        "gaussian-rodinia-3.1",
        "pathfinder-rodinia-2.0-ft",
    ]
    app_cfgs = sorted({cfg for (g, cfg) in by_cfg if g == "apps"})
    if app_cfgs:
        lines.append("## Per-Outlier App Total-Cycle Error (`%`, Sim vs HW)")
        lines.append("")
        hdr = "| Config | " + " | ".join(a.replace("-rodinia-", "-").replace("ispass-2009-", "") for a in outliers) + " |"
        lines.append(hdr)
        lines.append("|---|" + "---:|" * len(outliers))
        for cfg in app_cfgs:
            cells = []
            for app in outliers:
                vals = by_cfg[("apps", cfg)].get(app)
                if vals:
                    hw_tot = sum(v[0] for v in vals)
                    sim_tot = sum(v[1] for v in vals)
                    cells.append(f"{100.0*(sim_tot-hw_tot)/hw_tot:+.1f}")
                else:
                    cells.append("-")
            lines.append(f"| `{cfg}` | " + " | ".join(cells) + " |")
        lines.append("")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
