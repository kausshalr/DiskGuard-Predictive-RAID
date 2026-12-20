"""Run the whole pipeline:  python run_all.py

1. download Backblaze SMART data (~2 GB) and keep one drive model
2. train / evaluate failure predictors
3. RAID reliability experiments
Then open the dashboard with:  streamlit run dashboard.py
"""
import runpy
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC))

steps = ["s1_download_data.py", "s2_train_predictor.py", "s3_raid_experiments.py"]
skip_download = "--skip-download" in sys.argv

for s in steps:
    if skip_download and s.startswith("s1"):
        continue
    print(f"\n========== {s} ==========")
    t0 = time.time()
    runpy.run_path(str(SRC / s), run_name="__main__")
    print(f"---------- done in {time.time() - t0:.0f} s")

print("\nAll done. Results in results/, figures in results/figures/.")
print("Dashboard:  streamlit run dashboard.py")
