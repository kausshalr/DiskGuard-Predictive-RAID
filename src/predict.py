"""Predict disk failure risk from your own SMART data.

Command line:
    python src/predict.py samples/sample_smart_input.csv
    python src/predict.py my_disks.csv -o my_results.csv

Input CSV (one row per disk per day; one row per disk also works):
    serial_number, date (optional), capacity_bytes (optional),
    smart_5_raw, smart_187_raw, smart_197_raw, ... (any SMART columns, Backblaze naming).
    Short names like smart_5 are read as smart_5_raw. Missing attributes are allowed.
    With several days per disk the model also uses trends (e.g. 7-day increase).

Output: one row per disk (latest day) with
    risk (0-1), risk_level (Healthy / Warning / Critical), top_reasons,
    recommended_action, est_copy_hours
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RES_DIR, COPY_MBPS, pretty  # noqa: E402
from features import smart_features            # noqa: E402
from lgb_numpy import NumpyLGBM                 # noqa: E402

LEVELS = ["Healthy", "Warning", "Critical"]


class FailurePredictor:
    def __init__(self):
        # Pure-NumPy tree evaluator: same output as LightGBM, but does not need the
        # compiled LightGBM library (which crashes on some Windows Python installs)
        model_txt = (RES_DIR / "lightgbm_model.txt").read_text(encoding="utf-8")
        self.booster = NumpyLGBM(model_txt)
        self.features = self.booster.feature_names
        self.smart_cols = [f for f in self.features if f.startswith("smart_")]
        op = json.loads((RES_DIR / "operating_point.json").read_text())
        self.critical_thr = float(op["threshold"])          # <= ~1-1.5 % false alarms / yr
        self.drive_model = op.get("drive_model", "")
        # warning level: the threshold at which ~5 % healthy drives / yr would be flagged
        self.warning_thr = self.critical_thr * 0.5
        mp = RES_DIR / "healthy_feature_medians.json"
        self.medians = json.loads(mp.read_text()) if mp.exists() else {}
        sw = RES_DIR / "threshold_sweep.csv"
        if sw.exists():
            s = pd.read_csv(sw)
            ok = s[s.far_per_year <= 0.05]
            if len(ok):
                self.warning_thr = float(min(ok.threshold.min(), self.critical_thr))

    # ------------------------------------------------------------ input cleaning
    @staticmethod
    def clean(df):
        df = df.copy()
        df.columns = [c.strip() for c in df.columns]
        ren = {}
        for c in df.columns:
            lc = c.lower()
            if lc in ("serial", "drive_id", "disk_id", "serial_no", "serial number"):
                ren[c] = "serial_number"
            m = re.fullmatch(r"smart[_ ]?(\d+)", lc)
            if m:
                ren[c] = f"smart_{m[1]}_raw"
        df = df.rename(columns=ren)
        if "serial_number" not in df:
            df["serial_number"] = [f"disk_{i + 1}" for i in range(len(df))]
        df["serial_number"] = df["serial_number"].astype(str)
        if "date" in df:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
        else:
            df["date"] = pd.Timestamp.today().normalize()
        for c in df.columns:
            if c.startswith("smart_") or c == "capacity_bytes":
                df[c] = pd.to_numeric(df[c], errors="coerce")
        return df.sort_values(["serial_number", "date"]).reset_index(drop=True)

    def featurize(self, df):
        """Returns (X, imputed) - attributes missing from the input entirely are filled
        with the value of a typical healthy drive and listed in `imputed`."""
        X = smart_features(df, keep=self.smart_cols).reindex(columns=self.features)
        X = X.astype(float)
        imputed = [f for f in self.features if X[f].isna().all() and f in self.medians]
        for f in imputed:
            X[f] = self.medians[f]
        return X, set(imputed)

    # ------------------------------------------------------------ reasons
    @staticmethod
    def _describe(feat, val):
        name = pretty(feat)
        if val is None or np.isnan(val):
            return name
        if feat.endswith("_raw") or feat.startswith(("d1_", "d7_", "max7_")):
            n = float(np.expm1(val))
            if feat.startswith(("d1_", "d7_")):
                return f"{name}: +{n:,.0f}"
            return f"{name} = {n:,.0f}"
        if feat == "age_years":
            return f"Drive age = {val:.1f} years"
        if feat == "temp_c":
            return f"Temperature = {val:.0f} C"
        return f"{name} = {val:.0f}"

    # ------------------------------------------------------------ main API
    def predict(self, raw_df, top_k=3):
        df = self.clean(raw_df)
        X, imputed = self.featurize(df)
        risk = self.booster.predict(X)
        contrib = self.booster.predict(X, pred_contrib=True)[:, :-1]   # SHAP values

        last = df.groupby("serial_number").tail(1).index
        out = []
        for i in last:
            c = contrib[i]
            order = np.argsort(-c)
            reasons = []
            for j in order:
                f = self.features[j]
                if c[j] <= 0 or len(reasons) == top_k:
                    break
                if f in imputed or (f.startswith(("d1_", "d7_")) and X.iat[i, j] == 0):
                    continue
                reasons.append(self._describe(f, X.iat[i, j]))
            r = float(risk[i])
            level = ("Critical" if r >= self.critical_thr else
                     "Warning" if r >= self.warning_thr else "Healthy")
            if level == "Healthy":
                reasons = ([] if r < 0.05 else ["Minor signs: " + reasons[0]] + reasons[1:])
            cap = df.at[i, "capacity_bytes"] if "capacity_bytes" in df else np.nan
            cap = cap if pd.notna(cap) and cap > 0 else 12e12
            copy_h = cap / (COPY_MBPS * 1e6) / 3600
            action = {
                "Critical": f"Start proactive copy to hot spare now (~{copy_h:.0f} h), "
                            f"then replace this drive",
                "Warning": "Watch closely: check SMART daily, verify backups, "
                           "keep a hot spare ready",
                "Healthy": "No action needed",
            }[level]
            out.append({
                "serial_number": df.at[i, "serial_number"],
                "date": df.at[i, "date"].date() if pd.notna(df.at[i, "date"]) else "",
                "attributes_missing": len(imputed),
                "days_of_history": int((df.serial_number == df.at[i, "serial_number"]).sum()),
                "risk": round(r, 4),
                "risk_percent": round(100 * r, 1),
                "risk_level": level,
                "top_reasons": "; ".join(reasons) if reasons else "No warning signs",
                "recommended_action": action,
                "est_copy_hours": round(copy_h, 1),
            })
        res = pd.DataFrame(out)
        res["_o"] = res.risk_level.map({"Critical": 0, "Warning": 1, "Healthy": 2})
        return (res.sort_values(["_o", "risk"], ascending=[True, False])
                .drop(columns="_o").reset_index(drop=True))


ERROR_COUNTERS = [5, 187, 188, 197, 198, 199]


def manual_history(today, week_ago, capacity_tb=12.0, serial="manual_disk"):
    """Turn 'today' and '7 days ago' SMART values into an 8-day daily history
    (linear in between) so the model can see the trend. today / week_ago are
    {smart_id: value}; ids missing from week_ago are assumed unchanged."""
    rows = []
    start = pd.Timestamp.today().normalize() - pd.Timedelta(days=7)
    for k in range(8):
        f = k / 7
        r = {"serial_number": serial, "date": start + pd.Timedelta(days=k),
             "capacity_bytes": capacity_tb * 1e12}
        for sid, v in today.items():
            v0 = week_ago.get(sid, v)
            r[f"smart_{sid}_raw"] = v0 + (v - v0) * f
        if 187 in today:   # Seagate convention: normalized 187 = 100 - raw (floor 0)
            r["smart_187_normalized"] = max(0.0, 100.0 - r["smart_187_raw"])
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description="Disk failure risk from SMART data")
    ap.add_argument("input_csv")
    ap.add_argument("-o", "--output", help="output CSV (default: <input>_predictions.csv)")
    a = ap.parse_args()
    inp = Path(a.input_csv)
    out = Path(a.output) if a.output else inp.with_name(inp.stem + "_predictions.csv")
    res = FailurePredictor().predict(pd.read_csv(inp))
    res.to_csv(out, index=False)
    pd.set_option("display.width", 160, "display.max_colwidth", 70)
    print(res[["serial_number", "risk_percent", "risk_level", "top_reasons"]].to_string(index=False))
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
