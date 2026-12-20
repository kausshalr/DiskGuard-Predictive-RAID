"""DiskGuard - predictive hot-spare provisioning dashboard.

    streamlit run dashboard.py

Needs only the results/ folder (already included). Tabs:
  Overview | Fleet health | Check your disks | Model performance | RAID simulator | Dataset
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from config import RES_DIR, FIG_DIR, DATA_EXPORT_DIR, SMART_NAMES, pretty  # noqa: E402
from raid_sim import simulate                                             # noqa: E402
from predict import FailurePredictor, manual_history, ERROR_COUNTERS     # noqa: E402

st.set_page_config(page_title="DiskGuard - Predictive RAID", page_icon="💽", layout="wide")

RED, AMBER, GREEN, BLUE, GREY = "#ff5a4e", "#f5a623", "#19c39c", "#4c8dff", "#8b93a7"
LEVEL_COLOR = {"Critical": RED, "Warning": AMBER, "Healthy": GREEN}

# ------------------------------------------------------------------ style
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1400px;}
.hero {background: linear-gradient(120deg,#1b2140 0%,#2a1630 55%,#3a1420 100%);
       border:1px solid #2b3352; border-radius:18px; padding:26px 30px; margin-bottom:18px;}
.hero h1 {font-size:2.0rem; margin:0 0 6px 0; color:#fff;}
.hero p {color:#b9c0d4; margin:0; font-size:1.02rem;}
.tag {display:inline-block; background:#ff5a4e22; color:#ff8a80; border:1px solid #ff5a4e55;
      border-radius:999px; padding:2px 12px; font-size:.78rem; margin-right:6px; margin-bottom:10px;}
.kpi {background:#141a2a; border:1px solid #232b45; border-radius:14px; padding:16px 18px;
      height:100%;}
.kpi .l {color:#8b93a7; font-size:.8rem; text-transform:uppercase; letter-spacing:.06em;}
.kpi .v {color:#fff; font-size:1.75rem; font-weight:700; margin-top:4px;}
.kpi .s {color:#8b93a7; font-size:.8rem;}
.flow {display:flex; align-items:stretch; gap:8px; flex-wrap:wrap; margin:8px 0 4px 0;}
.step {flex:1; min-width:150px; background:#141a2a; border:1px solid #232b45; border-radius:14px;
       padding:14px; position:relative;}
.step .n {color:#ff5a4e; font-weight:700; font-size:.8rem;}
.step .t {color:#fff; font-weight:600; margin:2px 0 4px 0;}
.step .d {color:#9aa3b8; font-size:.82rem; line-height:1.35;}
.arrow {align-self:center; color:#ff5a4e; font-size:1.4rem;}
.big {background:#141a2a; border:1px solid #232b45; border-radius:16px; padding:20px;}
.big .h {color:#8b93a7; font-size:.85rem;}
.big .x {font-size:2.3rem; font-weight:800; color:#fff;}
.big .x span {color:#19c39c;}
.card {border-radius:14px; padding:14px 16px; margin-bottom:10px; border:1px solid #232b45;
       background:#141a2a;}
.pill {display:inline-block; border-radius:999px; padding:1px 10px; font-size:.78rem;
       font-weight:700; color:#0b0f19;}
</style>""", unsafe_allow_html=True)


def kpi(col, label, value, sub=""):
    col.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div>'
                 f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


def style_fig(fig, h=360):
    fig.update_layout(template="plotly_dark", height=h, margin=dict(l=10, r=10, t=50, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(size=12),
                      legend=dict(orientation="h", yanchor="top", y=-0.18, x=0))
    fig.update_xaxes(gridcolor="#232b45"); fig.update_yaxes(gridcolor="#232b45")
    return fig


def gauge(value, thr_warn, thr_crit, title="Failure risk"):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=value * 100, number={"suffix": "%", "font": {"size": 40}},
        title={"text": title},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#ffffff", "thickness": 0.25},
               "steps": [{"range": [0, thr_warn * 100], "color": GREEN},
                         {"range": [thr_warn * 100, thr_crit * 100], "color": AMBER},
                         {"range": [thr_crit * 100, 100], "color": RED}]}))
    return style_fig(fig, 260)


def level_pill(level):
    return f'<span class="pill" style="background:{LEVEL_COLOR[level]}">{level}</span>'


# ------------------------------------------------------------------ data
@st.cache_resource
def get_predictor():
    return FailurePredictor()


@st.cache_data
def load():
    rd = lambda n: pd.read_csv(RES_DIR / n) if (RES_DIR / n).exists() else None  # noqa: E731
    return dict(
        info=json.loads((RES_DIR / "dataset_info.json").read_text()),
        op=json.loads((RES_DIR / "operating_point.json").read_text()),
        cmp=rd("model_comparison.csv"), risk=rd("latest_risk_scores.csv"),
        shap=rd("shap_importance.csv"), sweep=rd("threshold_sweep.csv"),
        pr=rd("pr_curves.csv"), raid=rd("raid_results.csv"),
        fleet=rd("model_failure_counts.csv"))


if not (RES_DIR / "operating_point.json").exists():
    st.error("No results yet. Run  `python run_all.py`  first.")
    st.stop()

D = load()
info, op = D["info"], D["op"]
P = get_predictor()
raid = D["raid"]
r5 = raid[raid.raid.str.startswith("RAID-5")].set_index("strategy")
gain = r5.loc["Predictive (ML)", "mttdl_years"] / r5.loc["Reactive", "mttdl_years"]
cut = 1 - (r5.loc["Predictive (ML)", "degraded_hours_per_1000_disk_years"] /
           r5.loc["Reactive", "degraded_hours_per_1000_disk_years"])

# ------------------------------------------------------------------ header
st.markdown(f"""
<div class="hero">
  <span class="tag">Information Storage Management</span><span class="tag">ML on SMART telemetry</span>
  <span class="tag">RAID-5 / RAID-6</span>
  <h1>💽 DiskGuard: Predictive Hot-Spare Provisioning</h1>
  <p>Predict which hard disk is about to fail, copy its data to the hot spare <b>before</b> it dies,
  and keep the RAID array fully protected. Trained on real Backblaze data:
  {info['drives']:,} × {info['model']} ({info['capacity_TB']:.0f} TB) drives,
  {info['first_day']} → {info['last_day']}.</p>
</div>""", unsafe_allow_html=True)

c = st.columns(5)
kpi(c[0], "Drives monitored", f"{info['drives']:,}", f"{info['rows']/1e6:.1f} M daily SMART reports")
kpi(c[1], "Real failures", f"{info['failures']}", f"AFR {op['annual_failure_rate']:.2%}")
kpi(c[2], "Failures caught early", f"{op['detection_rate']:.0%}",
    f"{op['detected']} of {op['failed_drives']} in unseen test months")
kpi(c[3], "Median warning", f"{op['median_lead_days']:.0f} days", "before the disk dies")
kpi(c[4], "Data-loss risk", f"{gain:.1f}× lower", "RAID-5 MTTDL vs reactive")
st.write("")

tabs = st.tabs(["🏠 Overview", "🖥️ Fleet health", "🔍 Check your disks",
                "📈 Model performance", "⚙️ RAID simulator", "📂 Dataset"])

# ================================================================== OVERVIEW
with tabs[0]:
    st.subheader("How DiskGuard works")
    steps = [("Collect", "Daily SMART report", "Every disk reports ~20 health counters: bad sectors, "
              "read errors, timeouts, temperature, age."),
             ("Engineer", "59 features", "Today's values + trends: how fast errors grew in the "
              "last 1 and 7 days."),
             ("Predict", "LightGBM risk score", "Probability that the disk fails in the next 7 days, "
              "with SHAP reasons."),
             ("Decide", "Healthy / Warning / Critical", f"Critical = risk ≥ {P.critical_thr:.2f} "
              "(tuned for ≈1-1.5 % false alarms/yr)."),
             ("Act", "Proactive copy", "Copy the suspect disk straight to the hot spare "
              "while RAID is still fully redundant."),
             ("Result", "No degraded window", "Swap the disk out. The array never runs without "
              "protection.")]
    html = '<div class="flow">'
    for i, (n, t, d) in enumerate(steps):
        html += (f'<div class="step"><div class="n">{i+1} · {n.upper()}</div>'
                 f'<div class="t">{t}</div><div class="d">{d}</div></div>')
        if i < len(steps) - 1:
            html += '<div class="arrow">➜</div>'
    st.markdown(html + "</div>", unsafe_allow_html=True)

    st.write("")
    a, b = st.columns(2)
    with a:
        st.subheader("Reactive vs predictive: one disk failure")
        rb = r5.loc["Reactive", "rebuild_hours"]
        cp = r5.loc["Reactive", "copy_hours"]
        lead = op["median_lead_days"] * 24
        fig = go.Figure()
        fig.add_bar(y=["Reactive"], x=[rb], base=[0], orientation="h", marker_color=RED,
                    name="Degraded: rebuilding from parity (unprotected)")
        fig.add_bar(y=["Predictive"], x=[cp], base=[-lead], orientation="h",
                    marker_color=GREEN, name="Proactive copy (array still protected)")
        fig.add_vline(x=0, line_color="white", line_dash="dash")
        fig.add_vline(x=-lead, line_color=GREEN, line_dash="dot")
        fig.add_annotation(x=0, y=1.0, yref="paper", text="💥 disk dies", showarrow=False,
                           font_color="white", xanchor="left", yanchor="bottom")
        fig.add_annotation(x=-lead, y=1.0, yref="paper",
                           text=f"🔔 ML alarm ({op['median_lead_days']:.0f} days early)",
                           showarrow=False, font_color=GREEN, xanchor="left", yanchor="bottom")
        fig.update_layout(barmode="overlay", xaxis_title="Hours relative to failure")
        st.plotly_chart(style_fig(fig, 330), width="stretch")
        st.caption(f"Reactive: {rb:.0f} h unprotected after the failure. Predictive: the "
                   f"{cp:.0f} h copy finishes before the disk dies, so there is 0 h unprotected.")
    with b:
        st.subheader("Headline results (12 TB, RAID-5)")
        x, y = st.columns(2)
        x.markdown(f'<div class="big"><div class="h">Mean time to data loss</div>'
                   f'<div class="x">{r5.loc["Reactive","mttdl_years"]:.1f} → '
                   f'<span>{r5.loc["Predictive (ML)","mttdl_years"]:.1f}</span> yr</div>'
                   f'<div class="h">{gain:.1f}× longer</div></div>', unsafe_allow_html=True)
        y.markdown(f'<div class="big"><div class="h">Time spent degraded</div>'
                   f'<div class="x"><span>−{cut:.0%}</span></div>'
                   f'<div class="h">{r5.loc["Predictive (ML)","zero_exposure_fraction"]:.0%} of '
                   f'failures never degrade the array</div></div>', unsafe_allow_html=True)
        st.write("")
        x, y = st.columns(2)
        x.markdown(f'<div class="big"><div class="h">False alarms (cost)</div>'
                   f'<div class="x">{op["false_alarm_rate_per_year"]:.1%}</div>'
                   f'<div class="h">healthy drives copied per year</div></div>',
                   unsafe_allow_html=True)
        y.markdown(f'<div class="big"><div class="h">Best model</div>'
                   f'<div class="x" style="font-size:1.6rem">LightGBM</div>'
                   f'<div class="h">vs Logistic Regression, Random Forest</div></div>',
                   unsafe_allow_html=True)

# ================================================================== FLEET
with tabs[1]:
    risk = D["risk"].copy()
    risk["risk_level"] = np.select([risk.risk >= P.critical_thr, risk.risk >= P.warning_thr],
                                   ["Critical", "Warning"], "Healthy")
    counts = risk.risk_level.value_counts().reindex(LEVELS := ["Healthy", "Warning", "Critical"],
                                                    fill_value=0)
    st.caption(f"Risk of every drive on the last day of the data ({info['last_day']}).")
    a, b, cc = st.columns([1, 1.4, 1.6])
    with a:
        fig = go.Figure(go.Bar(x=counts.index, y=counts.values, text=[f"{v:,}" for v in counts.values],
                               textposition="outside",
                               marker_color=[LEVEL_COLOR[l] for l in counts.index]))
        fig.update_layout(title="Drives by risk level", yaxis_type="log",
                          yaxis_range=[0, np.log10(max(counts.max(), 10)) + 0.6])
        st.plotly_chart(style_fig(fig, 320), width="stretch")
    with b:
        fig = go.Figure(go.Histogram(x=np.log10(risk.risk.clip(1e-6)), nbinsx=50,
                                     marker_color=BLUE))
        fig.add_vline(x=np.log10(P.warning_thr), line_color=AMBER, line_dash="dash",
                      annotation_text="warning", annotation_position="top left")
        fig.add_vline(x=np.log10(P.critical_thr), line_color=RED, line_dash="dash",
                      annotation_text="critical", annotation_position="bottom right")
        fig.update_layout(title="Risk distribution", xaxis_title="log10(risk)",
                          yaxis_title="drives (log)", yaxis_type="log",
                          yaxis=dict(dtick=1))
        st.plotly_chart(style_fig(fig, 320), width="stretch")
    with cc:
        st.markdown("**Action queue: drives to copy to the hot spare**")
        q = risk[risk.risk_level != "Healthy"].head(25).copy()
        q["action"] = np.where(q.risk_level == "Critical", "Copy to hot spare now", "Watch")
        st.dataframe(q[["serial_number", "risk", "risk_level", "age_years", "action"]],
                     hide_index=True, width="stretch", height=320,
                     column_config={"risk": st.column_config.ProgressColumn(
                         "risk", min_value=0, max_value=1, format="%.3f"),
                         "age_years": st.column_config.NumberColumn("age (yr)", format="%.1f")})
    m = st.columns(3)
    kpi(m[0], "Critical", f"{counts['Critical']}", "copy to hot spare now")
    kpi(m[1], "Warning", f"{counts['Warning']}", "monitor daily")
    kpi(m[2], "Healthy", f"{counts['Healthy']:,}", "no action")

# ================================================================== CHECK YOUR DISKS
with tabs[2]:
    st.subheader("Check your own SMART data")
    st.caption(f"Model trained on {info['model']}; other drive models will work but are less "
               "reliable. Several days per disk = better (trend features).")
    mode = st.radio("Input method", ["Upload CSV", "Use sample file", "Enter values manually"],
                    horizontal=True)
    template_path = ROOT / "samples" / "template_smart_input.csv"

    SAMPLES = {
        "Mixed: 10 drives (5 failed soon after)": "sample_smart_input.csv",
        "Failing drives: 6 drives that died 3 days later": "sample_failing_drives.csv",
        "Healthy drives: 10 drives": "sample_healthy_drives.csv",
        "Fleet: 50 drives (5 fail soon)": "sample_fleet_50_drives.csv",
        "Single-day snapshot: no trend data": "sample_single_day_snapshot.csv",
    }
    df_in, truth = None, None
    if mode == "Upload CSV":
        a, b = st.columns([2, 1])
        up = a.file_uploader("CSV with serial_number, date, smart_<id>_raw columns", type="csv")
        with b:
            st.markdown("**Download files to try**")
            if template_path.exists():
                st.download_button("⬇ Empty template", template_path.read_bytes(),
                                   "template_smart_input.csv", "text/csv")
            for label, fn in SAMPLES.items():
                p = ROOT / "samples" / fn
                if p.exists():
                    st.download_button(f"⬇ {label}", p.read_bytes(), fn, "text/csv",
                                       key=f"dl_{fn}")
        if up is not None:
            df_in = pd.read_csv(up)
            tp = ROOT / "samples" / up.name.replace(".csv", "_truth.csv")
            truth = pd.read_csv(tp) if tp.exists() else None
    elif mode == "Use sample file":
        pick = st.selectbox("Sample", list(SAMPLES))
        p = ROOT / "samples" / SAMPLES[pick]
        if p.exists():
            df_in = pd.read_csv(p)
            tp = p.with_name(p.stem + "_truth.csv")
            truth = pd.read_csv(tp) if tp.exists() else None
            st.info(f"Real Backblaze drives: {df_in.serial_number.nunique()} drives, "
                    f"{len(df_in)} daily rows. The 'what really happened' column shows the "
                    "real outcome, which the model never saw.")
        else:
            st.warning(f"{p.name} not found")
    else:
        def load_failing_example():
            for sid, (t, a_) in {5: (3000, 200), 187: (60, 5), 197: (400, 16),
                                 198: (400, 16)}.items():
                st.session_state[f"t{sid}"], st.session_state[f"a{sid}"] = float(t), float(a_)

        st.markdown("Enter one disk's SMART values. For the **error counters**, also give the "
                    "value from **7 days ago**: a fast-growing error count is the strongest "
                    "warning sign.")
        today, ago = {}, {}
        st.markdown("**Error counters**")
        cols = st.columns(3)
        for k, sid in enumerate(ERROR_COUNTERS):
            with cols[k % 3]:
                st.markdown(f"`{sid}` {SMART_NAMES[sid]}")
                x, y = st.columns(2)
                today[sid] = x.number_input("today", 0.0, 1e9, 0.0, 1.0, "%.0f", key=f"t{sid}")
                ago[sid] = y.number_input("7 days ago", 0.0, 1e9, 0.0, 1.0, "%.0f", key=f"a{sid}")
        st.markdown("**Other attributes**")
        other = [(9, 40_000), (194, 30), (12, 10), (192, 50), (193, 2_000), (1, 100_000_000),
                 (7, 500_000_000), (240, 40_000)]
        cols = st.columns(4)
        for k, (sid, dflt) in enumerate(other):
            today[sid] = cols[k % 4].number_input(f"{sid} · {SMART_NAMES[sid]}", 0.0, 1e12,
                                                  float(dflt), 1.0, "%.0f", key=f"o{sid}")
        cap = st.number_input("Capacity (TB)", 1.0, 30.0, 12.0)
        x, y, z = st.columns([1, 1, 3])
        if x.button("Predict", type="primary"):
            df_in = manual_history(today, ago, cap)
        y.button("Load a failing-disk example", on_click=load_failing_example)

    if df_in is not None:
        try:
            res = P.predict(df_in)
        except Exception as e:
            st.error(f"Could not read this file: {e}")
            st.stop()
        if truth is not None:
            res = res.merge(truth, on="serial_number", how="left")
        lv = res.risk_level.value_counts()
        m = st.columns(4)
        kpi(m[0], "Disks checked", len(res))
        kpi(m[1], "Critical", int(lv.get("Critical", 0)), "copy to hot spare now")
        kpi(m[2], "Warning", int(lv.get("Warning", 0)), "monitor")
        kpi(m[3], "Healthy", int(lv.get("Healthy", 0)), "no action")
        st.write("")
        top = res.head(3) if len(res) > 1 else res
        g = st.columns(len(top))
        for col, (_, row) in zip(g, top.iterrows()):
            with col:
                st.plotly_chart(gauge(row.risk, P.warning_thr, P.critical_thr,
                                      title=str(row.serial_number)), width="stretch",
                                key=f"g_{row.serial_number}")
                st.markdown(f'<div class="card">{level_pill(row.risk_level)}<br>'
                            f'<b>Why:</b> {row.top_reasons}<br><b>Action:</b> '
                            f'{row.recommended_action}</div>', unsafe_allow_html=True)
        st.markdown("**All results**")
        st.dataframe(res, hide_index=True, width="stretch",
                     column_config={"risk": st.column_config.ProgressColumn(
                         "risk", min_value=0, max_value=1, format="%.3f")})
        st.download_button("⬇ Download results CSV", res.to_csv(index=False).encode(),
                           "diskguard_predictions.csv", "text/csv", type="primary")

# ================================================================== PERFORMANCE
with tabs[3]:
    cmp_ = D["cmp"].set_index("model")
    n_fail = op["failed_drives"]
    st.subheader("Which model is best at spotting dying disks?")
    st.caption(f"All three models learned from the same data (Jan-Mar 2025) and were tested on "
               f"May-June 2025, which they had never seen. In that time {n_fail} disks really died.")

    info_m = {
        "Logistic Regression": ("📏", "Draws one straight dividing line between healthy and dying disks.",
                                GREY),
        "Random Forest": ("🌳", "300 decision trees vote on each disk.", BLUE),
        "LightGBM (proposed)": ("🚀", "Builds trees one after another; each new tree fixes the "
                                "mistakes of the previous ones (boosting).", RED),
    }
    cols = st.columns(3)
    for col, (name, (icon, desc, color)) in zip(cols, info_m.items()):
        r = cmp_.loc[name]
        caught = int(round(r.drive_detection_rate * n_fail))
        best = name.startswith("LightGBM")
        border = f"border:2px solid {RED};" if best else ""
        col.markdown(
            f'<div class="kpi" style="{border}">'
            f'<div class="l">{icon} {name.replace(" (proposed)", "")}'
            f'{" · BEST" if best else ""}</div>'
            f'<div class="s" style="margin:4px 0 10px 0">{desc}</div>'
            f'<div class="v" style="color:{color if best else "#fff"}">{caught} / {n_fail}</div>'
            f'<div class="s">dying disks caught ({r.drive_detection_rate:.0%})</div>'
            f'<div style="margin-top:10px;color:#e6e9f2">🔔 {r.drive_false_alarm_rate_per_year*1000:.0f}'
            f' false alarms per 1000 healthy disks / year</div>'
            f'<div style="color:#e6e9f2">⏱️ about {r.median_lead_days:.0f} days of warning</div>'
            f'</div>', unsafe_allow_html=True)

    st.write("")
    names = [m.replace(" (proposed)", "") for m in cmp_.index]
    a, b = st.columns(2)
    with a:
        fig = go.Figure(go.Bar(
            x=names, y=cmp_.drive_detection_rate * 100,
            marker_color=[GREY, BLUE, RED],
            text=[f"{v*100:.0f}%" for v in cmp_.drive_detection_rate], textposition="outside"))
        fig.update_layout(title="Dying disks caught in advance (higher is better)",
                          yaxis_range=[0, 100], yaxis_title="%")
        st.plotly_chart(style_fig(fig, 340), width="stretch")
    with b:
        fig = go.Figure(go.Bar(
            x=names, y=cmp_.drive_false_alarm_rate_per_year * 1000,
            marker_color=[GREY, BLUE, RED],
            text=[f"{v*1000:.0f}" for v in cmp_.drive_false_alarm_rate_per_year],
            textposition="outside"))
        fig.update_layout(title="False alarms per 1000 healthy disks / year (lower is better)",
                          yaxis_range=[0, cmp_.drive_false_alarm_rate_per_year.max() * 1300])
        st.plotly_chart(style_fig(fig, 340), width="stretch")

    lg, rf, lr = (cmp_.loc["LightGBM (proposed)"], cmp_.loc["Random Forest"],
                  cmp_.loc["Logistic Regression"])
    st.markdown(f"""
<div class="big">
<div class="x" style="font-size:1.4rem">🏆 Why LightGBM (boosting) wins</div>
<ul style="color:#e6e9f2; line-height:1.8; margin-top:8px">
<li><b>Catches the most dying disks:</b> {round(lg.drive_detection_rate*n_fail)} of {n_fail}, against
{round(rf.drive_detection_rate*n_fail)} for Random Forest and {round(lr.drive_detection_rate*n_fail)}
for Logistic Regression.</li>
<li><b>Fewer false alarms than Random Forest</b>, its closest rival, so fewer healthy disks are copied for nothing.</li>
<li><b>Learns from its mistakes:</b> every new tree focuses on the disks the earlier trees got wrong,
so it picks up subtle signs such as errors that grow slowly over a week.</li>
<li><b>Suits SMART data:</b> it copes with missing values and with counters ranging from 0 to billions,
and it is fast enough to check thousands of disks every day.</li>
</ul>
<div class="h">Fair note: Logistic Regression gives the fewest false alarms but misses
{round((1-lr.drive_detection_rate)*n_fail)} dying disks. Random Forest warns a few days earlier but
raises more false alarms. LightGBM gives the best balance.</div>
</div>""", unsafe_allow_html=True)


# ================================================================== RAID SIM
with tabs[4]:
    st.subheader("What-if simulator: reactive rebuild vs ML-triggered proactive copy")
    st.caption("Monte Carlo over thousands of disk failures. Move a slider and watch the results.")
    l, r = st.columns([1, 2.2])
    with l:
        level = st.radio("RAID level", ["RAID-5 (single parity)", "RAID-6 (double parity)"],
                         horizontal=True)
        tol = 1 if level.startswith("RAID-5") else 2
        n = st.slider("Disks per group", 4, 16, 8 if tol == 1 else 10)
        cap = st.slider("Disk capacity (TB)", 2, 30, int(info["capacity_TB"]))
        afr = st.slider("Annual failure rate (%)", 0.5, 10.0,
                        float(round(op["annual_failure_rate"] * 100, 1)), 0.1) / 100
        det = st.slider("Failures predicted in advance (%)", 0, 100,
                        int(round(op["detection_rate"] * 100))) / 100
        rb = st.slider("Rebuild speed under load (MB/s)", 10, 250, 50)
        cp = st.slider("Proactive copy speed (MB/s)", 20, 300, 120)
        ure = float(st.select_slider("URE rate (per bit)", ["1e-14", "1e-15", "1e-16"],
                                     value="1e-15"))
    common = dict(n_disks=n, tolerance=tol, capacity_tb=cap, afr=afr, detection_rate=det,
                  lead_days=op["lead_times_days"], far_per_year=op["false_alarm_rate_per_year"],
                  rebuild_mbps=rb, copy_mbps=cp, ure_per_bit=ure, n_mc=50_000)
    re_ = simulate(predictive=False, **common)
    pr_ = simulate(predictive=True, **common)
    with r:
        k = st.columns(3)
        kpi(k[0], "MTTDL reactive", f"{re_['mttdl_years']:,.1f} yr", "fix after it breaks")
        kpi(k[1], "MTTDL predictive", f"{pr_['mttdl_years']:,.1f} yr",
            f"<span style='color:{GREEN}'>{pr_['mttdl_years']/re_['mttdl_years']:.2f}× safer</span>")
        kpi(k[2], "False-alarm copies", f"{pr_['extra_copies_per_1000_disk_years']:.0f}",
            "per 1000 disk-years")
        st.write("")
        k = st.columns(3)
        kpi(k[0], "Rebuild time", f"{re_['rebuild_hours']:.0f} h", "unprotected if reactive")
        kpi(k[1], "Avg degraded time", f"{pr_['mean_degraded_hours_per_failure']:.0f} h",
            f"vs {re_['mean_degraded_hours_per_failure']:.0f} h reactive")
        kpi(k[2], "Zero-exposure failures", f"{pr_['zero_exposure_fraction']:.0%}",
            "copy finished before death")
        if pr_["copy_hours"] > 24 * op["median_lead_days"]:
            st.warning(f"Copy takes {pr_['copy_hours']:.0f} h but the median warning is only "
                       f"{op['median_lead_days']*24:.0f} h, so most copies can't finish in time. "
                       "Increase copy speed.")
        caps = np.arange(2, 31, 2)
        rr = [simulate(predictive=False, **{**common, "capacity_tb": c, "n_mc": 20_000})
              for c in caps]
        pp = [simulate(predictive=True, **{**common, "capacity_tb": c, "n_mc": 20_000})
              for c in caps]
        a, b = st.columns(2)
        fig = go.Figure()
        fig.add_scatter(x=caps, y=[x["mttdl_years"] for x in rr], name="Reactive",
                        line=dict(color=BLUE, width=3))
        fig.add_scatter(x=caps, y=[x["mttdl_years"] for x in pp], name="Predictive (ML)",
                        line=dict(color=RED, width=3), fill="tonexty",
                        fillcolor="rgba(255,90,78,0.12)")
        fig.add_vline(x=cap, line_dash="dot", line_color="white")
        fig.update_layout(title="MTTDL vs disk capacity", xaxis_title="TB",
                          yaxis_title="years (log)", yaxis_type="log")
        a.plotly_chart(style_fig(fig, 330), width="stretch")
        fig = go.Figure()
        fig.add_bar(x=caps, y=[x["degraded_hours_per_1000_disk_years"] for x in rr],
                    name="Reactive", marker_color=BLUE)
        fig.add_bar(x=caps, y=[x["degraded_hours_per_1000_disk_years"] for x in pp],
                    name="Predictive (ML)", marker_color=RED)
        fig.update_layout(title="Unprotected hours per 1000 disk-years", xaxis_title="TB",
                          barmode="group")
        b.plotly_chart(style_fig(fig, 330), width="stretch")

# ================================================================== DATASET
with tabs[5]:
    st.subheader("Data used")
    st.markdown(
        f"Source: **Backblaze Hard Drive Data** (public), {info['first_day']} to "
        f"{info['last_day']}. One daily SMART snapshot per drive. Model chosen automatically: "
        f"the drive model with the most failures and ≥ 5000 drives → **{info['model']}**.")
    a, b = st.columns([1, 1.3])
    ss = DATA_EXPORT_DIR / "split_summary.csv"
    if ss.exists():
        with a:
            st.markdown("**Train / validation / test split (by time)**")
            st.dataframe(pd.read_csv(ss), hide_index=True, width="stretch")
            st.caption("Training keeps every failing row and 5 % of healthy rows "
                       "(class imbalance ≈ 2,200 : 1).")
    if D["fleet"] is not None:
        with b:
            f = D["fleet"].head(10)
            fig = go.Figure(go.Bar(x=f.failures, y=f.model, orientation="h",
                                   marker_color=[RED if m == info["model"] else GREY
                                                 for m in f.model]))
            fig.update_layout(title="Failures per drive model (Jan-Jun 2025)",
                              yaxis_autorange="reversed")
            st.plotly_chart(style_fig(fig, 320), width="stretch")

    files = [("training_data_raw_smart.csv", "Exact training rows: raw SMART values + label"),
             ("training_data_model_features.csv", "Same rows as the 59 features fed to the model"),
             ("data_dictionary.csv", "What every column means"),
             ("test_failed_drives_results.csv", "Each test-period failure: caught or missed")]
    st.markdown("**Files in `training_data/`** (open in Excel)")
    for fn, desc in files:
        p = DATA_EXPORT_DIR / fn
        if p.exists():
            x, y, z = st.columns([2.2, 3, 1.2])
            x.markdown(f"`{fn}`")
            y.caption(f"{desc} · {p.stat().st_size/1e6:.1f} MB")
            z.download_button("Download", p.read_bytes(), fn, "text/csv", key=f"dl_{fn}")
    raw = DATA_EXPORT_DIR / "training_data_raw_smart.csv"
    if raw.exists():
        with st.expander("Preview training data (first 200 rows)"):
            st.dataframe(pd.read_csv(raw, nrows=200), width="stretch")
    dd = DATA_EXPORT_DIR / "data_dictionary.csv"
    if dd.exists():
        with st.expander("Data dictionary"):
            st.dataframe(pd.read_csv(dd), hide_index=True, width="stretch")

st.caption("DiskGuard · ISM (CS374TFD) Experiential Learning · RV College of Engineering")
