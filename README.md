<div align="center">

# 💽 DiskGuard
### Predictive Hot-Spare Provisioning for RAID Arrays using Machine Learning on SMART Data

**Predict which hard disk is about to fail, and move its data to the spare disk *before* it dies.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/Model-LightGBM-9cf)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Data](https://img.shields.io/badge/Data-Backblaze%202025-red)
![Course](https://img.shields.io/badge/RVCE-CS374TFD%20Information%20Storage%20Management-blue)

![Dashboard overview](docs/images/overview.png)

</div>

---

## Table of contents
1. [The problem, in plain words](#-the-problem-in-plain-words)
2. [Our solution](#-our-solution)
3. [Key results](#-key-results)
4. [Quick start (5 minutes)](#-quick-start-5-minutes)
5. [Dashboard tour](#-dashboard-tour)
6. [Check your own disks](#-check-your-own-disks)
7. [How it works (technical)](#-how-it-works-technical)
8. [Project structure](#-project-structure)
9. [Re-running the full pipeline](#-re-running-the-full-pipeline)
10. [Syllabus mapping](#-syllabus-mapping-cs374tfd)
11. [Limitations](#-limitations)
12. [Glossary](#-glossary)
13. [References](#-references)
14. [Authors](#-authors)

---

## 🤔 The problem, in plain words

Companies keep data on many hard disks grouped together in a **RAID** array. If one disk breaks, its
data can be rebuilt from the others onto a **spare disk** (the *hot spare*).

The catch: rebuilding a modern 12 TB disk takes **about 3 days** (~67 hours). During that time the array has
**no protection left**. If a second disk fails or a bad sector turns up while rebuilding, data is lost.
Disks keep getting bigger, so this risky window keeps getting longer.

Today, storage systems are **reactive**: they wait for a disk to die, *then* rebuild.

## 💡 Our solution

Disks give warning signs before they die. Every disk reports health counters called **SMART**
(*Self-Monitoring, Analysis and Reporting Technology*): bad sectors, read errors, timeouts, temperature and more.

DiskGuard:
1. **Reads** every disk's daily SMART report.
2. **Predicts** the chance that the disk fails within the next 7 days (machine-learning model, LightGBM).
3. **Explains** why (for example: *"uncorrectable errors went up by 165 this week"*).
4. **Acts early**: a risky disk is copied straight to the hot spare *while the RAID is still fully protected*, then swapped out.
5. **Proves the benefit** with a RAID reliability simulator.

> 🚗 **Analogy:** instead of waiting for a tyre to burst on the highway, you notice it slowly losing air and change it at home.

```mermaid
flowchart LR
    A[Daily SMART report] --> B[59 engineered features]
    B --> C[LightGBM risk score]
    C --> D{Risk high?}
    D -- Critical --> E[Copy disk to hot spare<br/>while RAID is still protected]
    E --> F[Swap disk out<br/>array never degraded]
    D -- Healthy / Warning --> G[Keep monitoring]
    C -.-> H[SHAP reasons<br/>shown to operator]
```

---

## 📊 Key results

Trained on **real data**: 6 months (Jan–Jun 2025) of daily SMART reports for **19,145 Seagate 12 TB drives**
(ST12000NM0008) from the public [Backblaze dataset](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data):
3.43 million drive-days and 242 real failures. Tested on **May–June 2025, which the model never saw**.

**Failure prediction (95 disks died in the test months):**

| Model | Dying disks caught | False alarms (per 1000 healthy disks / yr) | Warning time |
|---|---|---|---|
| Logistic Regression | 56 / 95 (59%) | 9 | ~4 days |
| Random Forest | 65 / 95 (68%) | 17 | ~7 days |
| **LightGBM (ours)** | **66 / 95 (69.5%)** | **16** | **~4.5 days** |

**Why the engineered "trend" features matter** (same LightGBM model, fewer features):

| Features used | Dying disks caught |
|---|---|
| All 59 features (with 1-day / 7-day error growth) | **66 / 95** |
| Without trend features (35) | 43 / 95 |
| Raw SMART counters only (18) | 32 / 95 |

**Effect on RAID (12 TB disks):**

| | Reactive (today) | Predictive (DiskGuard) |
|---|---|---|
| Hours without full protection per 1000 disk-years | 1,715 | **792 (−54%)** |
| Failures where the array is never degraded | 0% | **48%** |
| Mean time to data loss, RAID-5 (7+1) | 9.9 years | **21.4 years (2.2×)** |
| Mean time to data loss, RAID-6 (8+2) | 6,910 years | **15,210 years (2.2×)** |
| Cost: unnecessary disk copies per 1000 disk-years | 0 | ~16 |

<p align="center">
<img src="results/figures/fig5_mttdl_vs_capacity.png" width="70%"><br>
<em>The bigger the disk, the longer the rebuild, so early warning matters more.</em>
</p>

---

## 🚀 Quick start (5 minutes)

Results, a trained model and sample data are **already included**, so you can open the dashboard right away.

**1. Get the code**
```bash
git clone https://github.com/kausshalr/DiskGuard-Predictive-RAID.git
cd DiskGuard-Predictive-RAID
```

**2. Install (Python 3.10 or newer)**
```bash
pip install -r requirements.txt
```

**3. Open the dashboard**
```bash
streamlit run dashboard.py
```
Your browser opens at `http://localhost:8501`.

> 💡 **Windows tip:** use *Anaconda Prompt* or *Command Prompt*. If `streamlit` is "not recognized", run `python -m streamlit run dashboard.py`.

---

## 🖥️ Dashboard tour

| Tab | What it shows |
|---|---|
| 🏠 **Overview** | How the system works in 6 steps, a timeline of one failure (reactive vs predictive), headline results |
| 🖥️ **Fleet health** | Risk level of all 19,145 drives and the "action queue" of drives to copy to the hot spare now |
| 🔍 **Check your disks** | Upload your own SMART CSV (or use a sample, or type values) and get risk, reasons and recommended action |
| 📈 **Model performance** | Simple comparison of the 3 models and why LightGBM wins |
| ⚙️ **RAID simulator** | Sliders: RAID level, disk size, rebuild speed, prediction accuracy; watch the reliability change live |
| 📂 **Dataset** | Train/test split, the training data (downloadable), data dictionary |

<table>
<tr>
<td><img src="docs/images/fleet.png"><p align="center"><b>Fleet health</b></p></td>
<td><img src="docs/images/check.png"><p align="center"><b>Check your disks</b></p></td>
</tr>
<tr>
<td><img src="docs/images/performance.png"><p align="center"><b>Model performance</b></p></td>
<td><img src="docs/images/raid_simulator.png"><p align="center"><b>RAID simulator</b></p></td>
</tr>
</table>

**Try this in the RAID simulator:**
1. Leave the defaults: predictive is about **2× safer**.
2. Set *Failures predicted* to **0%**: both become equal (the gain comes from the ML model).
3. Set it to **100%**: the best case, about 4–5× safer.
4. Set *Disk capacity* to **24 TB**: everything gets riskier, but predictive stays far ahead.
5. Set *Proactive copy speed* very low: the copy can't finish before the disk dies, and the gain disappears.

---

## 🔍 Check your own disks

### In the dashboard
Tab **Check your disks** → *Upload CSV*, *Use sample file*, or *Enter values manually*.
Results can be downloaded as CSV.

### From the command line
```bash
python src/predict.py samples/sample_fleet_50_drives.csv
python src/predict.py my_disks.csv -o my_results.csv
```

### Input format
One row per disk per day, using Backblaze column names. Give **8 or more days per disk** so the model can see trends.

| Column | Required | Example |
|---|---|---|
| `serial_number` | yes | `ZHZ3R80R` |
| `date` | recommended | `2025-06-08` |
| `capacity_bytes` | optional | `12000000000000` |
| `smart_<id>_raw` | as many as you have | `smart_5_raw`, `smart_187_raw`, `smart_197_raw` |
| `smart_<id>_normalized` | optional | `smart_187_normalized` |

Short names like `smart_5` also work. Missing attributes are filled with typical healthy values.
An empty template is in [`samples/template_smart_input.csv`](samples/template_smart_input.csv).

### Output

| Column | Meaning |
|---|---|
| `risk` / `risk_percent` | Probability of failure within 7 days |
| `risk_level` | **Critical** (copy now) · **Warning** (watch) · **Healthy** |
| `top_reasons` | The SMART signals that pushed the risk up |
| `recommended_action` | e.g. *"Start proactive copy to hot spare now (~28 h), then replace this drive"* |
| `est_copy_hours` | Time to copy this disk to the spare |

### Sample files (real drives, with the real outcome)
Each file has a matching `_truth.csv` saying what really happened. In the dashboard it appears as a
*"what really happened"* column next to the prediction.

| File | Content | Result |
|---|---|---|
| `sample_fleet_50_drives.csv` | 50 drives, 5 died 2 days later | 4 Critical + 1 Warning, 45 Healthy, **0 false alarms** |
| `sample_failing_drives.csv` | 6 drives that died 3 days later | 4 Critical, 2 Warning |
| `sample_healthy_drives.csv` | 10 healthy drives | all Healthy |
| `sample_smart_input.csv` | 10 mixed drives | 4 of 5 failing drives flagged |
| `sample_single_day_snapshot.csv` | 1 day per drive, no history | failing drives only reach Warning, which shows why trends matter |

---

## ⚙️ How it works (technical)

### 1. Data
- Source: Backblaze Hard Drive Data, Q1 + Q2 2025 (one SMART snapshot per drive per day).
- Drive model picked automatically: the model with the most failures among models with ≥ 5,000 drives, which is **ST12000NM0008 (12 TB)**.
- **Label:** a drive-day is positive if that drive fails within the next **7 days**.
- Positives are only about 0.045% of rows (class imbalance ≈ 2,200 : 1).

### 2. Features (59)
| Group | Count | Example |
|---|---|---|
| Raw SMART counters (log-scaled) | 18 | reallocated sectors (5), uncorrectable errors (187), pending sectors (197) |
| Normalized SMART values | 15 | vendor health score per attribute |
| 1-day increase of error counters | 8 | how many new errors since yesterday |
| 7-day increase of error counters | 8 | how many new errors this week |
| 7-day maximum of error counters | 8 | worst value in the last week |
| Other | 2 | drive age, temperature |

Code: [`src/features.py`](src/features.py) · full list: [`training_data/data_dictionary.csv`](training_data/data_dictionary.csv)

### 3. Training and fair testing
| Months | Used for |
|---|---|
| Jan – Mar 2025 | Training (all 677 failing rows + 5% of healthy rows, class-weighted) |
| Apr 2025 | Choosing the alarm threshold (≤ 1% false alarms per year) |
| May – Jun 2025 | **Final test**: never seen during training |

Models compared: **Logistic Regression**, **Random Forest** (300 trees), **LightGBM** (600 boosted trees).
Evaluated the way an operator would: *was the dying disk flagged before it died, how early, and how many healthy disks were flagged by mistake.*
Explanations use **SHAP** values.

### 4. RAID reliability model
For each simulated disk failure (200,000 Monte Carlo events):
- **Reactive:** degraded window $W = T_r = C / R_r$ (12 TB at 50 MB/s ≈ 67 h).
- **Predictive:** with probability = detection rate, an alarm came $L$ days early (drawn from the *measured* lead times). The disk is copied at $R_c$ = 120 MB/s ($T_c$ ≈ 28 h). Only the part not yet copied must be rebuilt:

$$f = \max\left(0,\ 1 - \frac{L}{T_c}\right), \qquad W = f \cdot T_r$$

- Data loss happens if another disk fails during $W$, or an unrecoverable read error (URE, 1 per $10^{15}$ bits) occurs while rebuilding:

$$P_{loss}^{RAID5} = P_2 + (1-P_2)\,P_{URE}, \quad P_2 = 1-e^{-(n-1)\lambda W}$$

$$\text{MTTDL} = \frac{1}{n\,\lambda\,\mathbb{E}[P_{loss}]}$$

Code: [`src/raid_sim.py`](src/raid_sim.py)

---

## 📁 Project structure

```
DiskGuard-Predictive-RAID/
├── dashboard.py                 # Streamlit dashboard (6 tabs)
├── run_all.py                   # runs the whole pipeline
├── requirements.txt
├── .streamlit/config.toml       # dashboard theme
├── src/
│   ├── config.py                # all settings (data quarters, horizon, RAID sizes, speeds)
│   ├── s1_download_data.py      # step 1: download Backblaze data, keep one drive model
│   ├── features.py              # feature engineering (shared by training + prediction)
│   ├── s2_train_predictor.py    # step 2: train + compare LR / RF / LightGBM, SHAP, export data
│   ├── raid_sim.py              # RAID reliability model (reactive vs predictive)
│   ├── s3_raid_experiments.py   # step 3: RAID experiments + figures
│   ├── predict.py               # predict YOUR SMART data (CSV in -> CSV out)
│   └── lgb_numpy.py             # runs the saved model without the LightGBM library
├── data/processed/              # filtered dataset, 3.4 M rows (parquet, 9 parts)
├── results/                     # metrics (csv/json), trained model (lightgbm_model.txt)
│   └── figures/                 # 7 figures, 300 dpi
├── training_data/               # exact training rows as CSV + data dictionary
├── samples/                     # sample input CSVs + real outcomes + empty template
├── paper/                       # IEEE conference paper (LaTeX + PDF)
└── docs/images/                 # screenshots used in this README
```

---

## 🔁 Re-running the full pipeline

```bash
python run_all.py --skip-download   # retrain + RAID experiments from the included data (~10 min)
python run_all.py                   # full run, downloads ~2 GB from Backblaze first
```
All settings (quarters, prediction horizon, RAID sizes, rebuild and copy speeds) are in
[`src/config.py`](src/config.py). To study another drive model, set `DRIVE_MODEL = "TOSHIBA MG07ACA14TA"`
(for example) and run the full pipeline.

> The dashboard and `predict.py` use `src/lgb_numpy.py`, a pure-NumPy evaluator of the saved
> LightGBM trees (verified identical to LightGBM). They work even if the LightGBM library fails to load
> (a known issue on some Windows Python installs). Retraining still needs `lightgbm`.

---

## 📚 Syllabus mapping (CS374TFD)

| Unit | Topic covered |
|---|---|
| I | Disk drive components and performance, SMART, data-center infrastructure |
| II | RAID-5 / RAID-6, parity rebuild, hot spares, RAID impact on performance |
| IV | Data protection, local replication (disk-to-spare copy), data consistency |
| V | Monitoring and managing the storage infrastructure, proactive alerts |

## ⚠️ Limitations

- One drive model and six months of data (95 test failures), so results should be repeated on other models.
- The RAID model assumes independent disk failures and an always-available hot spare. It compares strategies fairly but is not an exact lifetime prediction.
- Warning time is measured in whole days; alarms on the day of failure give no benefit.
- The copy to the hot spare is **simulated**. DiskGuard detects, explains and recommends; it does not control real RAID hardware.

## 📖 Glossary

| Term | Meaning |
|---|---|
| **SMART** | Self-Monitoring, Analysis and Reporting Technology: health counters built into every disk |
| **RAID-5 / RAID-6** | Disk groups that survive 1 / 2 disk failures using parity |
| **Hot spare** | An empty disk waiting in the array to replace a failed one |
| **Degraded** | State of a RAID array after a disk failure, until the rebuild finishes |
| **MTTDL** | Mean Time To Data Loss: higher is safer |
| **URE** | Unrecoverable Read Error: a sector that cannot be read |
| **LightGBM** | Gradient-boosting model: trees built one after another, each fixing the previous one's mistakes |
| **SHAP** | Method that explains which inputs pushed a prediction up or down |
| **AFR** | Annualized Failure Rate: % of disks failing per year |

## 📑 References

1. B. Schroeder and G. A. Gibson, "Disk failures in the real world: What does an MTTF of 1,000,000 hours mean to you?," *USENIX FAST*, 2007.
2. E. Pinheiro, W.-D. Weber, and L. A. Barroso, "Failure trends in a large disk drive population," *USENIX FAST*, 2007.
3. D. A. Patterson, G. Gibson, and R. H. Katz, "A case for redundant arrays of inexpensive disks (RAID)," *ACM SIGMOD*, 1988.
4. J. G. Elerath and M. Pecht, "A highly accurate method for assessing reliability of RAID," *IEEE Trans. Computers*, 58(3), 2009.
5. G. Ke *et al.*, "LightGBM: A highly efficient gradient boosting decision tree," *NeurIPS*, 2017.
6. S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," *NeurIPS*, 2017.
7. S. Lu *et al.*, "Making disk failure predictions SMARTer!," *USENIX FAST*, 2020.
8. EMC Education Services, *Information Storage and Management*, 2nd ed., Wiley, 2012.
9. Backblaze, "Hard Drive Data and Stats," https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data

The full list (21 references) is in the paper: [`paper/`](paper/).

## 👥 Authors

- **Kausshal Ravikumaar**: Department of Computer Science and Engineering, R V College of Engineering, Bengaluru
- **Dr. Vinay Hegde**: Professor, Department of Computer Science and Engineering, R V College of Engineering, Bengaluru

Developed as the Experiential Learning project for **Information Storage Management (CS374TFD)**, RVCE.

Data: Backblaze Hard Drive Data (thanks to Backblaze for publishing it).
