"""Step 3 - RAID experiments: reactive vs ML-predictive hot-spare provisioning.

Uses the measured operating point of the LightGBM predictor (step 2):
detection rate, lead-time distribution, false-alarm rate and the fleet AFR.
Outputs results/raid_results.csv + figures 5-7.
"""
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (RES_DIR, FIG_DIR, RAID_CONFIGS, REBUILD_MBPS, COPY_MBPS,
                    URE_PER_BIT, MISSION_YEARS, N_MC, SEED)
from raid_sim import simulate

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
C_REACT, C_PRED = "#4c72b0", "#dd5143"


def run(op, n, tol, cap, predictive, **kw):
    args = dict(n_disks=n, tolerance=tol, capacity_tb=cap, afr=op["annual_failure_rate"],
                detection_rate=op["detection_rate"], lead_days=op["lead_times_days"],
                far_per_year=op["false_alarm_rate_per_year"], rebuild_mbps=REBUILD_MBPS,
                copy_mbps=COPY_MBPS, ure_per_bit=URE_PER_BIT,
                mission_years=MISSION_YEARS, n_mc=N_MC, seed=SEED, predictive=predictive)
    args.update(kw)
    return simulate(**args)


def main():
    op = json.loads((RES_DIR / "operating_point.json").read_text())
    cap = op["capacity_TB"]
    print(f"AFR {op['annual_failure_rate']:.2%}, detection {op['detection_rate']:.1%}, "
          f"FAR/yr {op['false_alarm_rate_per_year']:.2%}, median lead "
          f"{op['median_lead_days']} d, capacity {cap} TB")

    # ---- main table: measured operating point, both RAID levels
    rows = []
    for name, (n, tol) in RAID_CONFIGS.items():
        for pred in (False, True):
            r = run(op, n, tol, cap, pred)
            rows.append({"raid": name, "strategy": "Predictive (ML)" if pred else "Reactive",
                         **r})
    tab = pd.DataFrame(rows)
    for name in RAID_CONFIGS:
        a = tab[(tab.raid == name) & (tab.strategy == "Reactive")].iloc[0]
        b = tab[(tab.raid == name) & (tab.strategy != "Reactive")].iloc[0]
        print(f"{name}: MTTDL {a.mttdl_years:,.1f} -> {b.mttdl_years:,.1f} years "
              f"(x{b.mttdl_years / a.mttdl_years:.2f}); degraded h/1000 disk-yr "
              f"{a.degraded_hours_per_1000_disk_years:,.0f} -> "
              f"{b.degraded_hours_per_1000_disk_years:,.0f}")
    tab.to_csv(RES_DIR / "raid_results.csv", index=False)

    # ---- fig 5: MTTDL vs disk capacity
    caps = np.array([4, 8, 12, 16, 20, 24])
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    cap_rows = []
    for ax, (name, (n, tol)) in zip(axes, RAID_CONFIGS.items()):
        for pred, col, lab in ((False, C_REACT, "Reactive"), (True, C_PRED, "Predictive (ML)")):
            m = [run(op, n, tol, c, pred, n_mc=50_000)["mttdl_years"] for c in caps]
            ax.semilogy(caps, m, "-o", color=col, label=lab, ms=4)
            cap_rows += [{"raid": name, "strategy": lab, "capacity_TB": c, "mttdl_years": v}
                         for c, v in zip(caps, m)]
        ax.set_title(name); ax.set_xlabel("Disk capacity (TB)")
        ax.set_ylabel("MTTDL (years, log)"); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig5_mttdl_vs_capacity.png"); plt.close(fig)
    pd.DataFrame(cap_rows).to_csv(RES_DIR / "mttdl_vs_capacity.csv", index=False)

    # ---- fig 6: effect of detection rate (what if the predictor were better/worse)
    dets = np.linspace(0, 1, 11)
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    det_rows = []
    for (name, (n, tol)), ls in zip(RAID_CONFIGS.items(), ("-", "--")):
        base = run(op, n, tol, cap, False)["mttdl_years"]
        gain = [run(op, n, tol, cap, True, detection_rate=d, n_mc=50_000)["mttdl_years"] / base
                for d in dets]
        ax.plot(dets * 100, gain, ls, marker="o", ms=3, color=C_PRED, label=name)
        det_rows += [{"raid": name, "detection_rate": d, "mttdl_gain": g}
                     for d, g in zip(dets, gain)]
    ax.axvline(op["detection_rate"] * 100, color="#999", ls=":", lw=1)
    ax.text(op["detection_rate"] * 100, ax.get_ylim()[1] * 0.9, " this work", fontsize=8,
            color="#666")
    ax.set_yscale("log")
    ax.set_xlabel("Failing drives detected in advance (%)")
    ax.set_ylabel("MTTDL gain over reactive (x, log)")
    ax.set_title("Reliability gain vs predictor quality")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig6_gain_vs_detection.png"); plt.close(fig)
    pd.DataFrame(det_rows).to_csv(RES_DIR / "gain_vs_detection.csv", index=False)

    # ---- fig 7: degraded (exposed) hours per 1000 disk-years vs disk capacity
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    n, tol = list(RAID_CONFIGS.values())[0]
    react = [run(op, n, tol, c, False, n_mc=50_000)["degraded_hours_per_1000_disk_years"]
             for c in caps]
    pred = [run(op, n, tol, c, True, n_mc=50_000)["degraded_hours_per_1000_disk_years"]
            for c in caps]
    x = np.arange(len(caps))
    ax.bar(x - 0.18, react, 0.36, color=C_REACT, label="Reactive")
    ax.bar(x + 0.18, pred, 0.36, color=C_PRED, label="Predictive (ML)")
    ax.set_xticks(x, [f"{c}" for c in caps])
    ax.set_xlabel("Disk capacity (TB)")
    ax.set_ylabel("Degraded hours per 1000 disk-years")
    ax.set_title("Time spent without full redundancy")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig7_degraded_hours.png"); plt.close(fig)

    print(tab.round(4).T.to_string())


if __name__ == "__main__":
    main()
