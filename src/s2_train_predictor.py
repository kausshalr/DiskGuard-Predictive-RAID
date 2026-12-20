"""Step 2 - feature engineering + failure prediction.

Label: a daily row is positive if that drive fails within HORIZON_DAYS.
Split (time-based, no look-ahead):
    train  = months 1-3      validation = month 4      test = months 5-6
Models: Logistic Regression, Random Forest, LightGBM (proposed).

Two kinds of evaluation:
  * row level   - PR-AUC, ROC-AUC, precision / recall / F1 on daily rows
  * drive level - what an operator sees: was the failing drive flagged before it
                  died (detection rate), how many days early (lead time), and how
                  many healthy drives were flagged (false alarm rate).
The drive-level operating point (threshold picked on validation) is saved to
results/operating_point.json and is consumed by the RAID simulator (step 3).
"""
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             precision_recall_curve, precision_score,
                             recall_score, f1_score)

from features import smart_features
from config import (DATA_EXPORT_DIR, PROC_DIR, RES_DIR, FIG_DIR, TREND_IDS, HORIZON_DAYS,
                    ALARM_WINDOW_DAYS, TRAIN_END, VAL_END, NEG_SAMPLE_FRAC, SEED,
                    pretty)

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})


# ------------------------------------------------------------------ features
def load():
    info = json.loads((RES_DIR / "dataset_info.json").read_text())
    parts = sorted(PROC_DIR.glob(info["file"]))
    df = pd.concat([pd.read_parquet(f) for f in parts], ignore_index=True)
    df = df.sort_values(["serial_number", "date"]).reset_index(drop=True)
    return df, info


def build_features(df):
    # failure date per drive (NaT for drives that survive the 6 months)
    fdate = df.loc[df.failure == 1].groupby("serial_number")["date"].min()
    df["fail_date"] = df["serial_number"].map(fdate)
    df["days_to_fail"] = (df["fail_date"] - df["date"]).dt.days
    df["label"] = ((df["days_to_fail"] >= 0) &
                   (df["days_to_fail"] < HORIZON_DAYS)).astype(np.int8)
    return df, smart_features(df)


# ------------------------------------------------------------------ models
def get_models(pos_weight):
    return {
        "Logistic Regression": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced")),
        "Random Forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                   class_weight="balanced_subsample",
                                   n_jobs=-1, random_state=SEED)),
        "LightGBM (proposed)": lgb.LGBMClassifier(
            n_estimators=600, learning_rate=0.03, num_leaves=31,
            min_child_samples=20, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, reg_lambda=1.0,
            scale_pos_weight=pos_weight, random_state=SEED, verbose=-1),
    }


# ------------------------------------------------------------------ drive level
def drive_level(meta, score, thr):
    """Return detection rate, false-alarm rate, lead times for a threshold."""
    m = meta.assign(score=score)
    alarm = m[m.score >= thr]
    period_end = m.date.max()
    failed = m.loc[m.fail_date.notna() & (m.fail_date <= period_end)]
    failed_ids = failed.serial_number.unique()
    # first alarm in the 30 days before failure
    a = alarm[alarm.serial_number.isin(failed_ids) &
              (alarm.days_to_fail >= 0) & (alarm.days_to_fail <= ALARM_WINDOW_DAYS)]
    first = a.groupby("serial_number")["days_to_fail"].max()   # earliest = largest
    detected = len(first)
    healthy = m.loc[m.fail_date.isna(), "serial_number"].unique()
    fa = alarm.loc[alarm.serial_number.isin(healthy), "serial_number"].nunique()
    n_days = (m.date.max() - m.date.min()).days + 1
    return {
        "failed_drives": int(len(failed_ids)),
        "detected": int(detected),
        "detection_rate": detected / max(len(failed_ids), 1),
        "healthy_drives": int(len(healthy)),
        "false_alarm_drives": int(fa),
        "false_alarm_rate": fa / max(len(healthy), 1),
        "false_alarm_rate_per_year": fa / max(len(healthy), 1) * 365 / n_days,
        "lead_times_days": first.astype(int).tolist(),
        "median_lead_days": float(np.median(first)) if detected else 0.0,
    }


def choose_threshold(meta, score, max_far_year=0.01):
    """Highest detection rate whose yearly false-alarm rate stays <= 1 %."""
    best = None
    for thr in np.unique(np.quantile(score, np.linspace(0.90, 0.99999, 400))):
        r = drive_level(meta, score, thr)
        if r["false_alarm_rate_per_year"] <= max_far_year:
            if best is None or r["detection_rate"] > best[1]["detection_rate"]:
                best = (thr, r)
    if best is None:
        thr = float(np.quantile(score, 0.99999))
        best = (thr, drive_level(meta, score, thr))
    return best


# ------------------------------------------------------------------ export
def export_training_data(df, X, keep, y):
    """Write the exact rows the models were trained on, in readable CSV form."""
    smart_cols = [c for c in df.columns if c.startswith("smart_")]
    raw = df.loc[keep, ["date", "serial_number", "model", "capacity_bytes"] + smart_cols].copy()
    raw["date"] = raw["date"].dt.date
    raw["days_to_failure"] = df.loc[keep, "days_to_fail"]
    raw["label_fails_within_7_days"] = y[keep]
    raw.to_csv(DATA_EXPORT_DIR / "training_data_raw_smart.csv", index=False)

    feats = X.loc[keep].round(5).copy()
    feats.insert(0, "serial_number", df.loc[keep, "serial_number"].values)
    feats.insert(1, "date", df.loc[keep, "date"].dt.date.values)
    feats["label_fails_within_7_days"] = y[keep]
    feats.to_csv(DATA_EXPORT_DIR / "training_data_model_features.csv", index=False)

    rows = [{"column": c, "meaning": pretty(c),
             "type": "SMART raw counter (log-scaled in model)" if c.endswith("_raw") else
                     "SMART normalized health value (100 = new, lower = worse)"
                     if c.endswith("_normalized") else
                     "Engineered trend feature" if c.split("_")[0] in ("d1", "d7", "max7")
                     else "Engineered feature"} for c in X.columns]
    rows += [{"column": "label_fails_within_7_days",
              "meaning": "Target: 1 if the drive failed within the next 7 days, else 0",
              "type": "Label"},
             {"column": "days_to_failure",
              "meaning": "Days until this drive failed (blank = survived the 6 months)",
              "type": "Info"}]
    pd.DataFrame(rows).to_csv(DATA_EXPORT_DIR / "data_dictionary.csv", index=False)

    summ = pd.DataFrame([
        {"split": "train (Jan-Mar 2025)", "rows_total": int((df.date <= TRAIN_END).sum()),
         "rows_used": int(keep.sum()), "positive_rows": int(y[keep].sum())},
        {"split": "validation (Apr 2025)",
         "rows_total": int(((df.date > TRAIN_END) & (df.date <= VAL_END)).sum()),
         "rows_used": int(((df.date > TRAIN_END) & (df.date <= VAL_END)).sum()),
         "positive_rows": int(y[((df.date > TRAIN_END) & (df.date <= VAL_END)).values].sum())},
        {"split": "test (May-Jun 2025)", "rows_total": int((df.date > VAL_END).sum()),
         "rows_used": int((df.date > VAL_END).sum()),
         "positive_rows": int(y[(df.date > VAL_END).values].sum())}])
    summ.to_csv(DATA_EXPORT_DIR / "split_summary.csv", index=False)
    print(f"exported training data: {keep.sum():,} rows -> {DATA_EXPORT_DIR}")


# ------------------------------------------------------------------ main
def main():
    df, info = load()
    df, X = build_features(df)
    y = df["label"].values
    meta = df[["serial_number", "date", "fail_date", "days_to_fail"]]
    print(f"{info['model']}: {len(df):,} rows, {df.serial_number.nunique():,} drives, "
          f"{int(df.failure.sum())} failures, {X.shape[1]} features")

    tr = df.date <= TRAIN_END
    va = (df.date > TRAIN_END) & (df.date <= VAL_END)
    te = df.date > VAL_END
    rng = np.random.default_rng(SEED)
    keep = tr & ((y == 1) | (rng.random(len(y)) < NEG_SAMPLE_FRAC))
    Xtr, ytr = X[keep], y[keep]
    pos_w = (ytr == 0).sum() / max((ytr == 1).sum(), 1)
    print(f"train rows {len(ytr):,} (pos {ytr.sum()}), val rows {va.sum():,}, "
          f"test rows {te.sum():,} (pos {y[te].sum()})")

    export_training_data(df, X, keep, y)

    rows, op_points, test_scores = [], {}, {}
    models = get_models(pos_w)
    for name, mdl in models.items():
        mdl.fit(Xtr, ytr)
        s_va = mdl.predict_proba(X[va])[:, 1]
        s_te = mdl.predict_proba(X[te])[:, 1]
        thr, _ = choose_threshold(meta[va].reset_index(drop=True), s_va)
        dl = drive_level(meta[te].reset_index(drop=True), s_te, thr)
        yhat = (s_te >= thr).astype(int)
        rows.append({
            "model": name,
            "PR_AUC": average_precision_score(y[te], s_te),
            "ROC_AUC": roc_auc_score(y[te], s_te),
            "row_precision": precision_score(y[te], yhat, zero_division=0),
            "row_recall": recall_score(y[te], yhat),
            "row_F1": f1_score(y[te], yhat),
            "drive_detection_rate": dl["detection_rate"],
            "drive_false_alarm_rate_per_year": dl["false_alarm_rate_per_year"],
            "median_lead_days": dl["median_lead_days"],
            "threshold": thr,
        })
        op_points[name] = {"threshold": float(thr), **dl}
        test_scores[name] = s_te
        print(f"  {name:22s} PR-AUC {rows[-1]['PR_AUC']:.3f}  ROC-AUC {rows[-1]['ROC_AUC']:.3f}"
              f"  detect {dl['detection_rate']:.1%}  FAR/yr {dl['false_alarm_rate_per_year']:.2%}"
              f"  lead {dl['median_lead_days']:.0f} d")

    res = pd.DataFrame(rows)
    res.to_csv(RES_DIR / "model_comparison.csv", index=False)

    # ---- trade-off sweep for the proposed model (detection vs false alarm)
    best = "LightGBM (proposed)"
    s_te = test_scores[best]
    mte = meta[te].reset_index(drop=True)
    sweep = []
    for thr in np.unique(np.quantile(s_te, np.linspace(0.99, 0.99999, 60))):
        r = drive_level(mte, s_te, thr)
        sweep.append({"threshold": thr, "detection_rate": r["detection_rate"],
                      "far_per_year": r["false_alarm_rate_per_year"],
                      "median_lead_days": r["median_lead_days"]})
    pd.DataFrame(sweep).to_csv(RES_DIR / "threshold_sweep.csv", index=False)

    pr_rows = []
    for name, sc in test_scores.items():
        p_, r_, _ = precision_recall_curve(y[te], sc)
        idx = np.linspace(0, len(p_) - 1, min(400, len(p_))).astype(int)
        pr_rows += [{"model": name, "precision": p_[i], "recall": r_[i]} for i in idx]
    pd.DataFrame(pr_rows).to_csv(RES_DIR / "pr_curves.csv", index=False)

    # per failing test drive: was it caught, and how early
    thr_b = op_points[best]["threshold"]
    m = mte.assign(score=s_te)
    fails = m[m.fail_date.notna() & (m.fail_date <= m.date.max())]
    recs = []
    for sn, g in fails.groupby("serial_number"):
        w = g[(g.days_to_fail >= 0) & (g.days_to_fail <= ALARM_WINDOW_DAYS)]
        hit = w[w.score >= thr_b]
        recs.append({"serial_number": sn, "fail_date": g.fail_date.iloc[0].date(),
                     "max_risk_last_30d": round(float(w.score.max()), 4) if len(w) else None,
                     "caught": bool(len(hit)),
                     "first_alarm_days_before_failure": int(hit.days_to_fail.max())
                     if len(hit) else None})
    pd.DataFrame(recs).sort_values("fail_date").to_csv(
        DATA_EXPORT_DIR / "test_failed_drives_results.csv", index=False)

    op = op_points[best]
    out = {"model": best, "drive_model": info["model"],
           "capacity_TB": info["capacity_TB"],
           "annual_failure_rate": float(df.failure.sum() /
                                        (len(df) / 365.0)),
           **op}
    (RES_DIR / "operating_point.json").write_text(json.dumps(out, indent=2))

    # ---- risk scores of the last day (used by the dashboard)
    last = df.date.max()
    lm = (df.date == last).values
    risk = pd.DataFrame({"serial_number": df.loc[lm, "serial_number"].values,
                         "risk": models[best].predict_proba(X[lm])[:, 1],
                         "age_years": X.loc[lm, "age_years"].values
                         if "age_years" in X else np.nan})
    risk.sort_values("risk", ascending=False).to_csv(RES_DIR / "latest_risk_scores.csv",
                                                     index=False)
    models[best].booster_.save_model(str(RES_DIR / "lightgbm_model.txt"))
    (RES_DIR / "model_features.json").write_text(json.dumps(
        {"features": list(X.columns),
         "smart_columns": [c for c in X.columns if c.startswith("smart_")]}, indent=2))

    make_figures(res, y[te], test_scores, sweep, op, models[best], X[te], y[te])
    print(res.round(4).to_string(index=False))


def make_figures(res, yte, scores, sweep, op, lgbm, Xte, y_te):
    colors = {"Logistic Regression": "#8c8c8c", "Random Forest": "#4c72b0",
              "LightGBM (proposed)": "#dd5143"}
    # PR curves
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    for n, s in scores.items():
        p, r, _ = precision_recall_curve(yte, s)
        ax.plot(r, p, label=f"{n} (AP={average_precision_score(yte, s):.3f})",
                color=colors[n], lw=1.6)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-recall, test period (row level)")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig1_pr_curves.png"); plt.close(fig)

    # detection vs false alarm
    sw = pd.DataFrame(sweep).sort_values("far_per_year")
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    ax.plot(sw.far_per_year * 100, sw.detection_rate * 100, "-o", ms=3, color="#dd5143")
    ax.axvline(1.0, ls="--", color="#999", lw=1)
    ax.set_xlim(0, 10)
    ax.set_xlabel("False alarms (% of healthy drives per year)")
    ax.set_ylabel("Failing drives detected (%)")
    ax.set_title("Drive-level detection trade-off (LightGBM)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig2_detection_tradeoff.png"); plt.close(fig)

    # lead time histogram
    lt = op["lead_times_days"]
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    ax.hist(lt, bins=range(0, 32, 2), color="#dd5143", edgecolor="white")
    ax.set_xlabel("Days between first alarm and failure")
    ax.set_ylabel("Detected failing drives")
    ax.set_title(f"Warning lead time (median {np.median(lt) if lt else 0:.0f} days)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig3_lead_time.png"); plt.close(fig)

    # SHAP feature importance
    try:
        import shap
        rng = np.random.default_rng(SEED)
        pos = np.where(y_te == 1)[0]
        neg = rng.choice(np.where(y_te == 0)[0], size=min(4000, (y_te == 0).sum()),
                         replace=False)
        idx = np.concatenate([pos, neg])
        sv = shap.TreeExplainer(lgbm).shap_values(Xte.iloc[idx])
        sv = sv[1] if isinstance(sv, list) else sv
        imp = (pd.Series(np.abs(sv).mean(0), index=Xte.columns)
               .sort_values(ascending=False).head(15))
        imp.to_csv(RES_DIR / "shap_importance.csv", header=["mean_abs_shap"])
        fig, ax = plt.subplots(figsize=(5.6, 4.4))
        ax.barh([pretty(f) for f in imp.index[::-1]], imp.values[::-1], color="#dd5143")
        ax.set_xlabel("Mean |SHAP value|")
        ax.set_title("Top SMART features (LightGBM)")
        fig.tight_layout(); fig.savefig(FIG_DIR / "fig4_shap_importance.png"); plt.close(fig)
    except Exception as e:                       # shap is optional
        print("SHAP skipped:", e)


if __name__ == "__main__":
    main()
