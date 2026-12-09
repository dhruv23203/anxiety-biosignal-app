import io
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from biosignal import WIN, window_features, calibrate, demo_recording

st.set_page_config(page_title="Anxiety Biosignal Prediction", page_icon="💓", layout="wide")

BLUE, RED, GREY, PURPLE = "#4C78A8", "#E45756", "#9D9D9D", "#B279A2"


@st.cache_data
def load():
    f = pd.read_csv("data/features.csv")
    f["Condition"] = f.label.map({0: "Baseline", 1: "Stress"})
    return (f, pd.read_csv("data/results_summary.csv"), pd.read_csv("data/results_per_subject.csv"),
            pd.read_csv("data/stats_chest_vs_wrist.csv"), pd.read_csv("data/noise_check.csv"),
            pd.read_csv("data/noise_check_per_subject.csv"))


@st.cache_resource
def models():
    return joblib.load("model/chest_models.joblib")


feat, summ, per, tests, noise, noise_sub = load()

st.title("Anxiety Biosignal Prediction")
st.caption("Computing for Medicine, IIIT Delhi · Group 26 · Does sensor placement matter? "
           "Chest vs wrist biosignals for stress detection on WESAD (15 subjects).")

tab_over, tab_noise, tab_res, tab_feat, tab_try, tab_about = st.tabs(
    ["Overview", "Sensor noise", "Detection results", "Feature explorer", "Try it: live stress check", "Methods"])

# ------------------------------------------------------------------ overview
with tab_over:
    nb = noise.set_index("label")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Wrist HR error at baseline", f"{nb.loc['Baseline','MAE_bpm']:.1f} bpm")
    c2.metric("Wrist HR error during stress", f"{nb.loc['Stress','MAE_bpm']:.1f} bpm",
              delta=f"+{nb.loc['Stress','MAE_bpm']-nb.loc['Baseline','MAE_bpm']:.1f} bpm", delta_color="inverse")
    cal = summ[summ.normalisation == "calibrated"].set_index(["features", "model"])
    c3.metric("Chest AUROC (all signals, LogReg)", f"{cal.loc[('Chest (all)','LogReg'),'AUROC']:.3f}")
    c4.metric("Wrist AUROC (all signals, LogReg)", f"{cal.loc[('Wrist (E4)','LogReg'),'AUROC']:.3f}")
    st.markdown("""
**Question.** Our mid-term used wrist (Empatica E4) signals, which are noisy. WESAD also records a chest device
(RespiBAN: ECG and respiration at 700 Hz) on the same people at the same time, so we can measure how much
placement matters.

**Findings.**
1. Wrist heart rate is accurate at rest but breaks down during the stress task (public speaking, mental arithmetic):
   the error grows about five-fold and two thirds of stress windows are off by more than 10 bpm.
2. Both sensors still separate baseline from stress almost perfectly (AUROC around 0.99), with no significant difference.
3. The wrist scores well partly for the wrong reason: its HRV features are mostly artifact during stress
   (wrist RMSSD around 390 ms, physiologically implausible), and artifacts grow with the stress task.
   Chest ECG gives valid physiology (heart rate up, RMSSD down), which is what should transfer outside the lab.
""")

# ------------------------------------------------------------------ noise
with tab_noise:
    st.subheader("Same 60-second windows, two sensors")
    d = feat.dropna(subset=["chest_ecg_HR", "wrist_bvp_HR"])
    fig = px.scatter(d, x="chest_ecg_HR", y="wrist_bvp_HR", color="Condition", opacity=.45,
                     color_discrete_map={"Baseline": BLUE, "Stress": RED}, hover_data=["subject"],
                     labels={"chest_ecg_HR": "Heart rate from chest ECG (bpm)",
                             "wrist_bvp_HR": "Heart rate from wrist PPG (bpm)"})
    fig.add_trace(go.Scatter(x=[40, 150], y=[40, 150], mode="lines", line=dict(dash="dash", color="black"),
                             name="Perfect agreement"))
    fig.update_layout(xaxis_range=[40, 150], yaxis_range=[40, 150], height=480)
    st.plotly_chart(fig, width="stretch")
    st.caption("Points on the dashed line mean the wrist agrees with the chest. Stress windows (red) fall far below: "
               "the wrist misses beats when the arms move.")

    c1, c2 = st.columns([1, 1])
    with c1:
        st.subheader("Error per subject")
        ns = noise_sub.sort_values("Stress")
        fig = go.Figure()
        for _, r in ns.iterrows():
            fig.add_trace(go.Scatter(x=[r.Baseline, r.Stress], y=[r.subject] * 2, mode="lines",
                                     line=dict(color="#ccc"), showlegend=False))
        fig.add_trace(go.Scatter(x=ns.Baseline, y=ns.subject, mode="markers", name="Baseline",
                                 marker=dict(color=BLUE, size=10)))
        fig.add_trace(go.Scatter(x=ns.Stress, y=ns.subject, mode="markers", name="Stress",
                                 marker=dict(color=RED, size=10)))
        fig.update_layout(xaxis_title="Mean |wrist HR - chest HR| (bpm)", height=480)
        st.plotly_chart(fig, width="stretch")
    with c2:
        st.subheader("One subject over time")
        sid = st.selectbox("Subject", sorted(feat.subject.unique(), key=lambda s: int(s[1:])), index=9)
        q = feat[feat.subject == sid].copy()
        q["minute"] = np.where(q.label == 0, q.t_in_block, q.t_in_block + q[q.label == 0].t_in_block.max() + 60) / 60
        m = q.melt(id_vars=["minute", "Condition"], value_vars=["chest_ecg_HR", "wrist_bvp_HR"],
                   var_name="Sensor", value_name="HR")
        m["Sensor"] = m.Sensor.map({"chest_ecg_HR": "Chest ECG", "wrist_bvp_HR": "Wrist PPG"})
        fig = px.line(m, x="minute", y="HR", color="Sensor", line_dash="Condition",
                      color_discrete_map={"Chest ECG": BLUE, "Wrist PPG": RED},
                      labels={"minute": "Minutes (baseline block, then stress block)", "HR": "Heart rate (bpm)"})
        fig.update_layout(height=480)
        st.plotly_chart(fig, width="stretch")

    st.dataframe(noise.rename(columns={"label": "Condition", "MAE_bpm": "Mean error (bpm)",
                                       "median_err": "Median error (bpm)", "share_err_gt10": "Share > 10 bpm",
                                       "wrist_motion": "Wrist motion (g SD)", "chest_badbeats": "Chest rejected beats",
                                       "wrist_badbeats": "Wrist rejected beats"}).round(3),
                 hide_index=True, width="stretch")

# ------------------------------------------------------------------ results
with tab_res:
    c1, c2 = st.columns(2)
    norm = c1.radio("Normalisation", ["calibrated", "raw"], horizontal=True,
                    help="calibrated = each person z-scored with the first 5 min of their own baseline")
    model = c2.radio("Model", ["LogReg", "RandomForest"], horizontal=True)
    order = ["Wrist motion only", "Wrist HRV (PPG)", "Chest HRV (ECG)", "Wrist EDA + temp", "Chest ECG + resp",
             "Wrist (E4)", "Chest (all)", "Wrist + chest"]
    s = summ[(summ.normalisation == norm) & (summ.model == model)].set_index("features").loc[order].reset_index()
    p = per[(per.normalisation == norm) & (per.model == model)]
    colmap = {o: (RED if o.startswith("Wrist") else BLUE) for o in order}
    colmap["Wrist motion only"], colmap["Wrist + chest"] = GREY, PURPLE
    fig = go.Figure()
    for o in order:
        v = p[p.features == o]
        fig.add_trace(go.Box(y=v.AUROC, name=o, boxpoints="all", jitter=.4, pointpos=0, marker_color=colmap[o],
                             line_color=colmap[o], fillcolor="rgba(0,0,0,0)", text=v.subject, showlegend=False))
    fig.add_hline(y=.5, line_dash="dot", annotation_text="chance")
    fig.update_layout(yaxis_title="AUROC per held-out subject (LOSO)", yaxis_range=[0, 1.03], height=480)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(s[["features", "AUROC", "AUROC_CI_low", "AUROC_CI_high", "PR_AUC", "BalAcc",
                    "worst_subject_AUROC"]].round(3).rename(columns={
                        "features": "Feature set", "AUROC_CI_low": "95% CI low", "AUROC_CI_high": "95% CI high",
                        "PR_AUC": "PR-AUC", "BalAcc": "Balanced acc.", "worst_subject_AUROC": "Worst subject"}),
                 hide_index=True, width="stretch")
    st.subheader("Is chest better than wrist? (Wilcoxon signed-rank over 15 subjects)")
    st.dataframe(tests[(tests.normalisation == norm) & (tests.model == model)].drop(columns=["normalisation", "model"])
                 .round(4), hide_index=True, width="stretch")
    st.caption("Motion alone reaches only about 0.65, so the wrist is not simply detecting movement; "
               "but its HRV values are physiologically implausible during stress, so its score rests on EDA, "
               "temperature and artifact patterns rather than on heart physiology.")

# ------------------------------------------------------------------ feature explorer
with tab_feat:
    cols = [c for c in feat.columns if c.startswith(("chest_", "wrist_")) and not c.endswith("badbeat_frac")]
    fsel = st.selectbox("Feature", cols, index=cols.index("chest_ecg_RMSSD"))
    c1, c2 = st.columns(2)
    fig = px.box(feat, x="Condition", y=fsel, color="Condition", points="outliers",
                 color_discrete_map={"Baseline": BLUE, "Stress": RED})
    c1.plotly_chart(fig, width="stretch")
    g = feat.groupby(["subject", "Condition"])[fsel].mean().reset_index()
    fig = px.line(g, x="Condition", y=fsel, color="subject", markers=True)
    fig.update_layout(showlegend=False)
    c2.plotly_chart(fig, width="stretch")
    c2.caption("Each line is one subject's mean, baseline to stress.")

# ------------------------------------------------------------------ try it
with tab_try:
    st.markdown("Upload a chest ECG recording (optionally with respiration). The app extracts the same 60 s "
                "features, calibrates them on the first minutes (which must be a calm rest period), and applies "
                "a logistic-regression model trained on all 15 WESAD subjects. **Research demo, not a medical device.**")
    src = st.radio("Data", ["Simulated demo recording", "Upload CSV"], horizontal=True)
    phases = None
    ecg = resp = None
    if src == "Simulated demo recording":
        seed = st.number_input("Random seed", 0, 99, 0)
        ecg, resp, fs, phases = demo_recording(int(seed))
        fs_resp = fs
        st.caption("Simulated: 8 min rest, 2 min anticipation, 8 min stress (faster heart and breathing, "
                   "lower variability), 4 min recovery.")
    else:
        up = st.file_uploader("CSV with an ECG column (and optionally a respiration column)", type=["csv", "txt"])
        fs = st.number_input("Sampling rate (Hz)", 50, 2000, 130,
                             help="Polar H10 ECG = 130 Hz, WESAD RespiBAN = 700 Hz")
        if up is not None:
            raw = pd.read_csv(up)
            num = raw.select_dtypes("number").columns.tolist()
            ecol = st.selectbox("ECG column", num)
            rcol = st.selectbox("Respiration column (optional)", ["(none)"] + num)
            ecg = raw[ecol].values
            resp = None if rcol == "(none)" else raw[rcol].values
            fs_resp = fs
    use_resp = st.checkbox("Also use respiration (model trained on WESAD chest belt; simulated breathing lacks the "
                           "speech-related amplitude changes, so keep this off for the demo)",
                           value=(src != "Simulated demo recording"))
    calib_min = st.slider("Calibration period: first N minutes are calm rest", 2, 10, 5)
    if ecg is not None and st.button("Analyse", type="primary"):
        with st.spinner("Detecting heartbeats and breaths..."):
            df, bt = window_features(ecg, fs, resp, fs_resp if resp is not None else None)
        mname = "ecg_resp" if (resp is not None and use_resp) else "ecg"
        mdl = models()[mname]
        z = calibrate(df, mdl["features"], calib_min * 60)
        df["p_stress"] = mdl["model"].predict_proba(z.values)[:, 1]
        df["minute"] = (df.t + WIN / 2) / 60
        df.loc[df.t + WIN <= calib_min * 60, "p_stress"] = np.nan
        fig = go.Figure()
        if phases is not None:
            ph = pd.Series(phases)
            starts = ph.ne(ph.shift()).cumsum()
            for _, seg in ph.groupby(starts):
                fig.add_vrect(x0=seg.index[0] / 60, x1=(seg.index[-1] + 1) / 60, opacity=.08,
                              fillcolor=RED if seg.iloc[0] == "Stress" else GREY, line_width=0,
                              annotation_text=seg.iloc[0], annotation_position="top left")
        fig.add_vrect(x0=0, x1=calib_min, fillcolor=BLUE, opacity=.1, line_width=0,
                      annotation_text="calibration", annotation_position="bottom left")
        fig.add_trace(go.Scatter(x=df.minute, y=df.p_stress, mode="lines", line=dict(color=RED, width=3),
                                 name="P(stress)"))
        fig.add_hline(y=.5, line_dash="dot")
        fig.update_layout(yaxis_range=[0, 1], yaxis_title="Stress probability", xaxis_title="Minutes", height=380)
        st.plotly_chart(fig, width="stretch")
        c1, c2 = st.columns(2)
        f2 = px.line(df, x="minute", y="chest_ecg_HR", labels={"chest_ecg_HR": "Heart rate (bpm)"})
        f2.update_traces(line_color=BLUE)
        c1.plotly_chart(f2, width="stretch")
        f3 = px.line(df, x="minute", y="chest_ecg_RMSSD", labels={"chest_ecg_RMSSD": "RMSSD (ms)"})
        f3.update_traces(line_color=PURPLE)
        c2.plotly_chart(f3, width="stretch")
        st.download_button("Download window features (CSV)", df.to_csv(index=False), "stress_windows.csv")

# ------------------------------------------------------------------ methods
with tab_about:
    st.markdown("""
**Data.** WESAD (Schmidt et al., 2018): 15 subjects, chest RespiBAN (ECG, respiration, EDA, temperature,
accelerometer at 700 Hz) and wrist Empatica E4 (PPG 64 Hz, EDA 4 Hz, temperature 4 Hz, accelerometer 32 Hz).
Binary task: baseline (about 20 min) vs Trier Social Stress Test (about 10 min).

**Processing (NeuroKit2).** ECG cleaned and R-peaks detected with artifact correction; wrist PPG peaks detected;
RR intervals outside 300 to 2000 ms rejected. Respiration resampled to 50 Hz for rate and amplitude.
EDA low-pass filtered at 1 Hz and split into tonic and phasic parts. 60 s windows with a 10 s step.

**Features.** HRV (HR, RMSSD, SDNN, pNN50), respiration (rate, amplitude and their variability), EDA (tonic level and
slope, phasic SD, SCR count), temperature (mean, slope), accelerometer magnitude SD.

**Validation.** Leave-One-Subject-Out. "Calibrated" z-scores each person using the first 5 min of their own
baseline; those windows are excluded from testing. Metrics: AUROC, PR-AUC, balanced accuracy per held-out subject,
95% bootstrap CI over subjects, Wilcoxon signed-rank for chest vs wrist.

**Limitations.** 15 subjects; stress always follows baseline in the protocol, so slow drift can help any model;
labels are protocol blocks, not moment-by-moment anxiety; wrist PPG used default peak detection.

**References.** Schmidt P. et al., *Introducing WESAD*, ICMI 2018 ·
Makowski D. et al., *NeuroKit2*, Behavior Research Methods 2021 ·
Prajod & André, *On the Generalizability of ECG-based Stress Detection Models*, 2022.
""")
