"""Step 1 - download Backblaze SMART data and keep one drive model.

Backblaze publishes one CSV per day (one row per drive). A quarter is ~1 GB zipped
and ~7 GB unzipped, so the CSVs are streamed straight out of the zip and only the
chosen drive model is kept.

Output: data/processed/smart_<MODEL>.parquet
"""
import io
import json
import sys
import time
import urllib.request
import zipfile
from collections import Counter

import pandas as pd
import pyarrow.csv as pacsv
import pyarrow.compute as pc
import pyarrow as pa

from config import (BACKBLAZE_URL, QUARTERS, RAW_DIR, PROC_DIR, RES_DIR,
                    DRIVE_MODEL, MIN_FLEET, SMART_IDS)


def download(q):
    dst = RAW_DIR / f"data_{q}.zip"
    if dst.exists() and zipfile.is_zipfile(dst):
        print(f"[skip] {dst.name} already downloaded")
        return dst
    url = BACKBLAZE_URL.format(q=q)
    print(f"[get ] {url}")
    tmp = dst.with_suffix(".part")
    t0 = time.time()

    def hook(blocks, bsize, total):
        done = blocks * bsize
        if total > 0 and blocks % 2000 == 0:
            print(f"   {done/1e6:7.0f} / {total/1e6:.0f} MB  "
                  f"({done/max(time.time()-t0,1e-3)/1e6:.1f} MB/s)", flush=True)

    urllib.request.urlretrieve(url, tmp, hook)
    tmp.replace(dst)
    return dst


def daily_csvs(zpath):
    zf = zipfile.ZipFile(zpath)
    names = sorted(n for n in zf.namelist()
                   if n.endswith(".csv") and "__MACOSX" not in n)
    return zf, names


def read_csv(zf, name, columns=None):
    raw = zf.read(name)
    convert = pacsv.ConvertOptions(include_columns=columns,
                                   include_missing_columns=True) if columns else None
    return pacsv.read_csv(io.BytesIO(raw), convert_options=convert)


def pick_model(zips):
    """Pass 1: count fleet size and failures per model (cheap: 2 columns)."""
    fails, fleet_last = Counter(), Counter()
    for zp in zips:
        zf, names = daily_csvs(zp)
        for i, n in enumerate(names):
            t = read_csv(zf, n, ["model", "failure"]).to_pandas()
            fails.update(t.loc[t.failure == 1, "model"])
            if i == len(names) - 1:
                fleet_last = Counter(t["model"])
        print(f"   scanned {zp.name}")
    rows = [(m, fleet_last[m], fails[m]) for m in fleet_last]
    stats = (pd.DataFrame(rows, columns=["model", "drives", "failures"])
             .sort_values("failures", ascending=False))
    stats.to_csv(RES_DIR / "model_failure_counts.csv", index=False)
    big = stats[stats.drives >= MIN_FLEET]
    print(big.head(8).to_string(index=False))
    return big.iloc[0]["model"]


def extract(zips, model):
    """Pass 2: keep every daily row of the chosen model."""
    cols = ["date", "serial_number", "model", "capacity_bytes", "failure"]
    for s in SMART_IDS:
        cols += [f"smart_{s}_raw", f"smart_{s}_normalized"]
    parts = []
    for zp in zips:
        zf, names = daily_csvs(zp)
        for n in names:
            t = read_csv(zf, n, cols)
            t = t.filter(pc.equal(t["model"], model))
            # make dtypes consistent across days (some days have all-null cols)
            arrays = {}
            for c in cols:
                a = t[c]
                if c in ("date", "serial_number", "model"):
                    arrays[c] = a.cast(pa.string())
                else:
                    arrays[c] = a.cast(pa.float64())
            parts.append(pa.table(arrays).to_pandas())
        print(f"   extracted {zp.name}: {sum(len(p) for p in parts):,} rows so far")
    df = pd.concat(parts, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(axis=1, how="all")
    return df


def main():
    zips = [download(q) for q in QUARTERS]
    model = DRIVE_MODEL or pick_model(zips)
    print(f"\nDrive model used: {model}")
    df = extract(zips, model)
    safe = model.replace(" ", "_")
    # saved in ~20 MB parts (easier to copy / share)
    for old in PROC_DIR.glob(f"smart_{safe}_part*.parquet"):
        old.unlink()
    step = 400_000
    for i, s in enumerate(range(0, len(df), step)):
        df.iloc[s:s + step].to_parquet(PROC_DIR / f"smart_{safe}_part{i:02d}.parquet",
                                       index=False)
    out = PROC_DIR / f"smart_{safe}_part*.parquet"
    info = {"model": model, "rows": len(df), "drives": int(df.serial_number.nunique()),
            "failures": int(df.failure.sum()),
            "first_day": str(df.date.min().date()), "last_day": str(df.date.max().date()),
            "capacity_TB": round(float(df.capacity_bytes.median()) / 1e12, 1),
            "file": out.name}
    (RES_DIR / "dataset_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    sys.exit(main())
