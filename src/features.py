"""Feature engineering shared by training (s2) and prediction (predict.py).

Input : daily SMART rows with at least  serial_number, date, smart_<id>_raw / _normalized
Output: one feature row per input row (59 features for ST12000NM0008)
"""
import numpy as np
import pandas as pd

from config import TREND_IDS


def smart_features(df, keep=None):
    """df must be sorted by serial_number, date.
    keep = SMART columns to use; None -> every non-constant SMART column (training)."""
    raw_cols = [c for c in df.columns if c.endswith("_raw")]
    norm_cols = [c for c in df.columns if c.endswith("_normalized")]
    if keep is None:
        keep = [c for c in raw_cols + norm_cols if df[c].nunique(dropna=True) > 1]
    else:
        keep = [c for c in keep if c in df.columns]

    feats = pd.DataFrame(index=df.index)
    for c in keep:
        v = pd.to_numeric(df[c], errors="coerce")
        feats[c] = np.log1p(v.clip(lower=0)) if c.endswith("_raw") else v

    g = df.groupby("serial_number", sort=False)
    for s in TREND_IDS:
        c = f"smart_{s}_raw"
        if c not in keep:
            continue
        x = df[c]
        feats[f"d1_{s}"] = np.log1p(g[c].diff(1).clip(lower=0).fillna(0))
        feats[f"d7_{s}"] = np.log1p((x - g[c].shift(7)).clip(lower=0).fillna(0))
        feats[f"max7_{s}"] = np.log1p(
            g[c].rolling(7, min_periods=1).max().reset_index(level=0, drop=True)
            .clip(lower=0))
    if "smart_9_raw" in df:
        feats["age_years"] = df["smart_9_raw"] / (24 * 365)
    if "smart_194_raw" in df:
        feats["temp_c"] = df["smart_194_raw"]
    return feats
