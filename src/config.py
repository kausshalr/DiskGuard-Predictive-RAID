"""Shared settings for the whole project. Change values here, not in the scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"            # Backblaze quarterly zip files
PROC_DIR = ROOT / "data" / "processed"     # filtered parquet files
RES_DIR = ROOT / "results"                 # metrics (csv / json)
FIG_DIR = RES_DIR / "figures"              # paper figures (png, 300 dpi)
DATA_EXPORT_DIR = ROOT / "training_data"   # CSV copies of the training data (for review)

for _d in (RAW_DIR, PROC_DIR, RES_DIR, FIG_DIR, DATA_EXPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- data
BACKBLAZE_URL = "https://f001.backblazeb2.com/file/Backblaze-Hard-Drive-Data/data_{q}.zip"
QUARTERS = ["Q1_2025", "Q2_2025"]          # 6 months of daily SMART snapshots

# None = automatically pick the drive model with the most failures
# (among models with at least MIN_FLEET drives). Or set e.g. "ST16000NM001G".
DRIVE_MODEL = None
MIN_FLEET = 5000

# SMART attributes kept (raw + normalized where present)
SMART_IDS = [1, 3, 4, 5, 7, 9, 10, 12, 187, 188, 190, 192, 193, 194,
             197, 198, 199, 240, 241, 242]
SMART_NAMES = {1: "Read error rate", 3: "Spin-up time", 4: "Start/stop count",
               5: "Reallocated sectors", 7: "Seek error rate", 9: "Power-on hours",
               10: "Spin retry count", 12: "Power cycles", 187: "Reported uncorrectable",
               188: "Command timeout", 190: "Airflow temp", 192: "Power-off retracts",
               193: "Load cycles", 194: "Temperature", 197: "Pending sectors",
               198: "Offline uncorrectable", 199: "CRC errors", 240: "Head flying hours",
               241: "Total LBAs written", 242: "Total LBAs read"}


def pretty(feat):
    """'d7_187' -> 'Reported uncorrectable (7-day increase)'."""
    import re
    m = re.match(r"smart_(\d+)_(raw|normalized)", feat)
    if m:
        n = SMART_NAMES.get(int(m[1]), f"SMART {m[1]}")
        return n if m[2] == "raw" else f"{n} (normalized)"
    m = re.match(r"(d1|d7|max7)_(\d+)", feat)
    if m:
        n = SMART_NAMES.get(int(m[2]), f"SMART {m[2]}")
        return {"d1": f"{n} (1-day increase)", "d7": f"{n} (7-day increase)",
                "max7": f"{n} (7-day max)"}[m[1]]
    return {"age_years": "Drive age", "temp_c": "Temperature (C)"}.get(feat, feat)


# error-type attributes that get trend (delta / rolling-max) features
TREND_IDS = [1, 5, 7, 187, 188, 197, 198, 199]

# ---------------------------------------------------------------- prediction
HORIZON_DAYS = 7          # positive label = drive fails within the next 7 days
ALARM_WINDOW_DAYS = 30    # an alarm up to 30 days before failure counts as a hit
TRAIN_END = "2025-03-31"  # months 1-3 train
VAL_END = "2025-04-30"    # month 4 validation (threshold choice)
                          # months 5-6 test (never seen during training)
NEG_SAMPLE_FRAC = 0.05    # keep 5% of healthy rows for training (all failures kept)
SEED = 42

# ---------------------------------------------------------------- RAID simulation
RAID_CONFIGS = {          # name: (disks per group, failures tolerated)
    "RAID-5 (7+1)": (8, 1),
    "RAID-6 (8+2)": (10, 2),
}
REBUILD_MBPS = 50         # parity reconstruction speed under production load
COPY_MBPS = 120           # proactive disk-to-spare copy (sequential, no parity math)
REPLACE_DELAY_H = 24      # hours to get a spare in after a failure if no hot spare is free
URE_PER_BIT = 1e-15       # unrecoverable read error rate (enterprise HDD spec)
MISSION_YEARS = 5
N_MC = 200_000            # Monte Carlo failure events per scenario
