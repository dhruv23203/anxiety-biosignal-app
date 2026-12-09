import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from watch_infer import load_upload, run

st.set_page_config(page_title="StressSense · everyday stress early warning", page_icon="⌚", layout="wide",
                   initial_sidebar_state="expanded")

BLUE, RED, GREY, PURPLE, GREEN, AMBER, INK = "#3B6FD8", "#E5484D", "#9AA4B2", "#8E4EC6", "#30A46C", "#F5A524", "#0F172A"
PLOT = dict(template="plotly_white", font=dict(family="Inter, sans-serif", size=13), margin=dict(l=10, r=10, t=36, b=10))

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 1.4rem; max-width: 1280px; }
section[data-testid="stSidebar"] { background: #0F172A; }
section[data-testid="stSidebar"] * { color: #E2E8F0 !important; }
.hero { background: linear-gradient(120deg,#0F172A 0%,#1E3A8A 60%,#E5484D 140%); border-radius: 22px;
        padding: 36px 40px; color: white; margin-bottom: 22px; }
.hero h1 { font-size: 2.35rem; font-weight: 800; margin: 0 0 8px 0; color: white; line-height: 1.15; }
.hero p { font-size: 1.08rem; opacity: .92; margin: 0; max-width: 860px; }
.pill { display:inline-block; background: rgba(255,255,255,.16); padding: 4px 12px; border-radius: 99px;
        font-size: .78rem; margin-bottom: 14px; letter-spacing: .4px; }
.card { background: white; border: 1px solid #E5E7EB; border-radius: 16px; padding: 20px 22px; height: 100%;
        box-shadow: 0 1px 3px rgba(15,23,42,.06); }
.card h3 { font-size: 1.05rem; margin: 6px 0; font-weight: 700; color: #0F172A; }
.card p { color: #475569; font-size: .94rem; margin: 0; line-height: 1.5; }
.card .icon { font-size: 1.6rem; }
.kpi { background: white; border: 1px solid #E5E7EB; border-radius: 16px; padding: 16px 18px;
       box-shadow: 0 1px 3px rgba(15,23,42,.06); height: 100%; }
.kpi .v { font-size: 1.85rem; font-weight: 800; line-height: 1.1; }
.kpi .l { color: #64748B; font-size: .84rem; margin-top: 4px; }
.kpi .s { color: #94A3B8; font-size: .76rem; margin-top: 2px; }
.status { border-radius: 16px; padding: 16px 18px; color: white; height: 100%; }
.status .v { font-size: 1.7rem; font-weight: 800; }
.status .l { opacity: .9; font-size: .85rem; }
.title { font-size: 1.45rem; font-weight: 780; color: #0F172A; margin: 6px 0 2px 0; }
.sub { color: #64748B; margin-bottom: 14px; }
.h { font-size: 1.12rem; font-weight: 720; color: #0F172A; margin: 18px 0 6px 0; }
.flow { display:flex; align-items:center; gap:10px; flex-wrap:wrap; }
.box { padding: 12px 14px; border-radius: 12px; background:#F1F5F9; font-weight:600; font-size:.9rem; color:#0F172A; }
.box.blue { background:#E0E9FF; } .box.red { background:#FFE4E4; } .box.green { background:#DCF5E7; }
.box small { display:block; font-weight:400; color:#64748B; font-size:.78rem; }
.arr { color:#94A3B8; font-size:1.3rem; }
.verdict { display:inline-block; padding: 3px 10px; border-radius: 99px; font-size: .8rem; font-weight: 700; }
.note { background:#F8FAFC; border-left: 4px solid #3B6FD8; padding: 10px 14px; border-radius: 8px;
        color:#334155; font-size:.9rem; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def models():
    return joblib.load("model/watch_models.joblib")


@st.cache_data
def tables():
    r = lambda f: pd.read_csv(f"data/watch/{f}")
    return (pd.read_csv("data/replays.csv"), r("h0_noise_fix.csv"), r("h1_detection.csv"), r("h1_per_subject.csv"),
            r("h1_tests.csv"), r("h2_onset.csv"), r("h2_lead_time.csv"), pd.read_json("data/watch/summary.json",
                                                                                     typ="series"))


@st.cache_data(show_spinner=False)
def analyse_upload(_files, key, ref_mode, ref_min):
    return run(load_upload(_files), models(), ref_mode, ref_min)


def kpi(v, label, color=INK, small=""):
    return f'<div class="kpi"><div class="v" style="color:{color}">{v}</div><div class="l">{label}</div>' \
           f'<div class="s">{small}</div></div>'


def card(icon, t, p):
    return f'<div class="card"><div class="icon">{icon}</div><h3>{t}</h3><p>{p}</p></div>'


def status_of(p):
    if p is None or np.isnan(p):
        return "No reading", GREY
    return ("Calm", GREEN) if p < .3 else (("Rising", AMBER) if p < .5 else ("Stressed", RED))


replays, noisefix, h1, h1per, h1tests, h2, lead, summ = tables()
nf = noisefix.set_index(["method", "condition"])

with st.sidebar:
    st.markdown("## ⌚ StressSense")
    st.caption("Everyday stress early-warning from a smartwatch · Group 26 · IIIT Delhi")
    page = st.radio("Go to", ["🏠  Overview", "⌚  My stress timeline", "🧹  Fixing noisy wrist data",
                              "🧪  Hypotheses H1 & H2", "📄  Methods"], label_visibility="collapsed")
    st.markdown("---")
    st.caption("Needs only a wrist device. Chest-strap ECG was used once, during training, as ground truth. "
               "Research prototype, not a medical device.")

# ======================================================================= OVERVIEW
if page.endswith("Overview"):
    st.markdown(f"""<div class="hero"><span class="pill">COMPUTING FOR MEDICINE · GROUP 26</span>
    <h1>Know stress is coming, a few minutes before it hits.</h1>
    <p>StressSense reads an everyday wrist device (pulse, skin conductance, skin temperature, motion), cleans the
    noisy signal, and gives a minute-by-minute stress level plus an early warning of stress onset.
    No chest strap needed by the user.</p></div>""", unsafe_allow_html=True)
    k = st.columns(4)
    k[0].markdown(kpi(f"{nf.loc[('Naive wrist (mid-term method)','Stress'),'MAE_bpm']:.1f} → "
                      f"{nf.loc[('Robust beats + reliability gate','Stress'),'MAE_bpm']:.1f}",
                      "wrist heart-rate error under stress (bpm)", RED, "checked against chest ECG"), unsafe_allow_html=True)
    fin = h1.set_index('config').loc['FINAL: cleaned, drift-robust, normalised RF']
    k[1].markdown(kpi(f"{fin.AUROC:.2f}", "stress detection AUROC (H1)", BLUE,
                      f"unseen people · {fin.false_alarm_other_calm*100:.0f}% false alarms when relaxed"),
                  unsafe_allow_html=True)
    k[2].markdown(kpi(f"{h2.AUROC.iloc[0]:.2f}", "onset prediction AUROC (H2)", PURPLE,
                      f"persistence {h2.AUROC.iloc[2]:.2f} · chance 0.50"), unsafe_allow_html=True)
    k[3].markdown(kpi(f"{summ['lead_time_median_min']:.1f} min", "median early-warning lead time", GREEN,
                      f"{int(summ['detected_onsets'])} of 15 onsets warned"), unsafe_allow_html=True)

    st.markdown('<div class="h">How the chest data helps without the user wearing one</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="large")
    c1.markdown("""<div class="card"><h3>Training (once, in the lab)</h3><div class="flow">
      <div class="box red">Wrist device<small>pulse · EDA · temp · motion</small></div><div class="arr">+</div>
      <div class="box blue">Chest ECG<small>true heartbeat</small></div><div class="arr">→</div>
      <div class="box">Learn when the wrist is wrong<small>reliability model</small></div></div>
      <p style="margin-top:10px">WESAD recorded both sensors on the same 15 people at the same moments. The chest ECG
      acts as a teacher: it shows which wrist minutes are trustworthy and which are motion garbage.</p></div>""",
                unsafe_allow_html=True)
    c2.markdown("""<div class="card"><h3>Everyday use (watch only)</h3><div class="flow">
      <div class="box red">Your watch data</div><div class="arr">→</div>
      <div class="box">Clean + rate reliability<small>drop bad minutes</small></div><div class="arr">→</div>
      <div class="box">Compare with your calm self</div><div class="arr">→</div>
      <div class="box green">Stress level + early warning</div></div>
      <p style="margin-top:10px">Minutes where you are walking or the signal is unreliable are not scored, so
      exercise or a loose strap does not create false alarms.</p></div>""", unsafe_allow_html=True)

    st.markdown('<div class="h">What it gives you</div>', unsafe_allow_html=True)
    c = st.columns(3)
    c[0].markdown(card("📈", "Stress timeline", "A 0 to 1 stress score for every minute of your recording, with "
                       "calm, rising and stressed zones."), unsafe_allow_html=True)
    c[1].markdown(card("⏰", "Early warning", "Flags the minutes when your body is drifting towards a stress episode, "
                       "typically about 3 minutes before it starts."), unsafe_allow_html=True)
    c[2].markdown(card("🧹", "Signal-quality check", "Shows how much of your data was reliable, so you know when to "
                       "trust the reading."), unsafe_allow_html=True)
    st.write("")
    st.markdown('<div class="note">👉 Open <b>My stress timeline</b> and pick a real held-out session, or upload '
                'your own watch export.</div>', unsafe_allow_html=True)

# ======================================================================= TIMELINE
elif page.endswith("timeline"):
    st.markdown('<div class="title">⌚ My stress timeline</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub">Load watch data to see your stress level and early warnings minute by minute.</div>',
                unsafe_allow_html=True)
    src = st.segmented_control("Data", ["Real session (held-out person)", "Upload my watch data", "Sample watch file"],
                               default="Real session (held-out person)")
    df, truth = None, None
    if src == "Real session (held-out person)":
        sid = st.selectbox("Person", sorted(replays.subject.unique(), key=lambda s: int(s[1:])), index=7,
                           help="Real WESAD wrist recording. The models that score it were trained without this person.")
        df = replays[replays.subject == sid].copy()
        df["active"] = df.motion > .1
        df.loc[df.active, ["p_stress", "p_onset"]] = np.nan
        df["p_stress_s"] = df.p_stress.rolling(3, min_periods=1, center=True).mean()
        df["p_onset_s"] = df.p_onset.rolling(3, min_periods=1).mean()
        df["minute"] = (df.t + 60) / 60
        truth = df
        st.caption("Session from the WESAD study: rest, a stress test (public speech + mental arithmetic), "
                   "funny videos, meditation, in an order that varies by person.")
    else:
        c1, c2 = st.columns([2, 1])
        if src == "Upload my watch data":
            files = c1.file_uploader("Empatica E4 export (.zip or BVP/EDA/TEMP/ACC .csv) or a smartwatch CSV with "
                                     "time + heart_rate (+ eda, temp, acc_x/acc_y/acc_z)", accept_multiple_files=True,
                                     type=["zip", "csv"])
        else:
            class F:
                name = "demo_watch_e4.zip"
                def getvalue(self):
                    return open("samples/demo_watch_e4.zip", "rb").read()
            files = [F()]
            c1.caption("Simulated 30-min Empatica-style recording: calm → short walk → calm → waiting for a test → "
                       "stress task → recovery.")
            c1.download_button("⬇️ Download this sample to see the upload format",
                               open("samples/demo_watch_e4.zip", "rb").read(), "demo_watch_e4.zip")
        ref_mode = c2.radio("Your calm reference", ["auto", "first"], horizontal=True,
                            format_func=lambda x: "Find calmest 5 min" if x == "auto" else "First 5 min")
        if files:
            with st.spinner("Cleaning the signal and scoring every minute…"):
                key = tuple((f.name, len(f.getvalue())) for f in files)
                df, group = analyse_upload(files, key, ref_mode, 5)
            st.caption({"full": "Using pulse, skin conductance, temperature and motion.",
                        "no_eda": "No skin-conductance data: using pulse, temperature and motion.",
                        "hr_motion": "Heart rate and motion only: expect lower accuracy."}[group])

    if df is not None and len(df):
        scored = df.p_stress_s.notna()
        cur = df.p_stress_s.dropna().iloc[-1] if scored.any() else np.nan
        lab, col = status_of(cur)
        stressed = (df.p_stress_s >= .5)
        warn = (df.p_onset_s >= .5)
        episodes = int((warn & ~warn.shift(1, fill_value=False)).sum())
        reliable = (df.p_reliable >= .5).mean() * 100
        k = st.columns(4)
        k[0].markdown(f'<div class="status" style="background:{col}"><div class="l">At the end of the recording</div>'
                      f'<div class="v">{lab}</div></div>', unsafe_allow_html=True)
        k[1].markdown(kpi(f"{stressed.mean() * 100 * len(df) * 10 / 60 / 100:.0f} min",
                          "time in the stressed zone", RED, f"of {len(df) * 10 / 60:.0f} min recorded"),
                      unsafe_allow_html=True)
        k[2].markdown(kpi(str(episodes), "early warnings raised", AMBER, "body drifting toward stress"),
                      unsafe_allow_html=True)
        k[3].markdown(kpi(f"{reliable:.0f}%", "reliable minutes", GREEN if reliable > 70 else AMBER,
                          f"{df.active.mean() * 100:.0f}% skipped as physical activity"), unsafe_allow_html=True)

        fig = go.Figure()
        for y0, y1, c in ((0, .3, GREEN), (.3, .5, AMBER), (.5, 1, RED)):
            fig.add_hrect(y0=y0, y1=y1, fillcolor=c, opacity=.06, line_width=0)
        if truth is not None:
            for labv, nm in ((1, "rest"), (3, "funny videos"), (4, "meditation")):
                seg = truth[truth.label == labv]
                if len(seg):
                    for _, blk in seg.groupby((seg.t.diff() > 10).cumsum()):
                        fig.add_vrect(x0=blk.minute.min() - 1, x1=blk.minute.max(), fillcolor=BLUE, opacity=.05,
                                      line_width=0, annotation_text=nm, annotation_position="top left",
                                      annotation_font_color="#64748B")
            st_ = truth[truth.label == 2]
            if len(st_):
                fig.add_vrect(x0=st_.minute.min() - 1, x1=st_.minute.max(), fillcolor=RED, opacity=.12, line_width=0,
                              annotation_text="actual stress test", annotation_position="top left")
        act = df.active.astype(int).diff().fillna(df.active.astype(int))
        for s0, s1 in zip(df.minute[act == 1], list(df.minute[act == -1]) + [df.minute.max()]):
            fig.add_vrect(x0=s0 - 1, x1=s1 - 1, fillcolor=GREY, opacity=.18, line_width=0)
        fig.add_trace(go.Scatter(x=df.minute, y=df.p_stress_s, mode="lines", name="Stress level",
                                 line=dict(color=INK, width=3), connectgaps=False,
                                 hovertemplate="min %{x:.1f} · stress %{y:.2f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=df.minute[warn], y=[1.04] * int(warn.sum()), mode="markers", name="Early warning",
                                 marker=dict(symbol="triangle-down", size=11, color=AMBER),
                                 hovertemplate="early warning at min %{x:.1f}<extra></extra>"))
        fig.update_layout(**PLOT, height=360, yaxis=dict(range=[0, 1.1], title="Stress level"), xaxis_title="Minutes",
                          legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig, width="stretch")
        st.caption("Grey bands = physical activity (not scored). Amber triangles = early warning: not stressed yet, "
                   "but heart rate, sweat and temperature are trending the way they do before stress.")

        c1, c2 = st.columns(2, gap="large")
        f = go.Figure()
        if truth is not None:
            f.add_trace(go.Scatter(x=df.minute, y=df.chest_hr, name="Chest ECG (truth, lab only)",
                                   line=dict(color=BLUE, width=2), connectgaps=False))
            f.add_trace(go.Scatter(x=df.minute, y=df.hr_naive, name="Wrist, naive", line=dict(color=GREY, width=1.5)))
        hr_clean = df.hr.where(df.p_reliable >= .5)
        f.add_trace(go.Scatter(x=df.minute, y=hr_clean, name="Wrist, cleaned", line=dict(color=RED, width=2.5),
                               connectgaps=False))
        f.update_layout(**PLOT, height=300, title="Heart rate (bpm)", legend=dict(orientation="h", y=-0.25))
        c1.plotly_chart(f, width="stretch")
        f = go.Figure()
        if "eda_tonic" in df and df.eda_tonic.notna().any():
            f.add_trace(go.Scatter(x=df.minute, y=df.eda_tonic, name="Skin conductance (µS)", line=dict(color=PURPLE, width=2.5)))
            f.update_layout(title="Skin conductance level (sweat), µS")
        else:
            f.add_trace(go.Scatter(x=df.minute, y=df.motion, name="Motion (g)", line=dict(color=GREY)))
            f.update_layout(title="Wrist motion (g)")
        f.update_layout(**PLOT, height=300, showlegend=False)
        c2.plotly_chart(f, width="stretch")
        st.download_button("⬇️ Download minute-by-minute results", df.to_csv(index=False), "stresssense_timeline.csv")

# ======================================================================= NOISE
elif page.endswith("noisy wrist data"):
    st.markdown('<div class="title">🧹 Fixing the noisy wrist data</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub">Our professor\'s concern, measured and fixed. Every number is checked against the '
                'chest ECG recorded at the same time.</div>', unsafe_allow_html=True)
    m = ["Naive wrist (mid-term method)", "Robust beats", "Robust beats + reliability gate"]
    lbl = {"Naive wrist (mid-term method)": "Mid-term method", "Robust beats": "+ robust beat cleaning",
           "Robust beats + reliability gate": "+ chest-trained reliability gate"}
    k = st.columns(3)
    for i, mm in enumerate(m):
        k[i].markdown(kpi(f"{nf.loc[(mm,'Stress'),'MAE_bpm']:.1f} bpm", f"{lbl[mm]}: error under stress",
                          [RED, AMBER, GREEN][i],
                          f"{nf.loc[(mm,'Stress'),'share_over_10bpm']*100:.0f}% of minutes off >10 bpm · "
                          f"{nf.loc[(mm,'Stress'),'minutes_kept']*100:.0f}% kept"), unsafe_allow_html=True)
    fig = go.Figure()
    for cond, c in (("Rest", BLUE), ("Stress", RED)):
        x = noisefix[noisefix.condition == cond]
        fig.add_trace(go.Bar(x=[lbl[a] for a in x.method], y=x.MAE_bpm, name=cond, marker_color=c,
                             text=x.MAE_bpm.round(1), textposition="outside"))
    fig.update_layout(**PLOT, barmode="group", height=360, yaxis_title="Mean error vs chest ECG (bpm)",
                      legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, width="stretch")
    st.markdown('<div class="h">What each step does</div>', unsafe_allow_html=True)
    c = st.columns(3)
    c[0].markdown(card("1️⃣", "Robust beat cleaning", "Movement makes the optical sensor miss beats or invent extra ones. "
                       "We keep only beat intervals within 20% of the minute's median, removing those jumps."),
                  unsafe_allow_html=True)
    c[1].markdown(card("2️⃣", "Chest-trained reliability gate", "A model learned from the chest ECG when the wrist "
                       f"reading is within 5 bpm of the truth (AUROC {summ['reliability_model_auroc_loso']:.2f} on new "
                       "people). Unreliable minutes are not allowed to move the stress score."), unsafe_allow_html=True)
    c[2].markdown(card("3️⃣", "Activity filter + personal baseline", "Minutes with strong arm movement are skipped, "
                       "and every signal is compared with the person's own calm level, so a naturally high heart "
                       "rate is not mistaken for stress."), unsafe_allow_html=True)
    st.markdown('<div class="h">See it on one person</div>', unsafe_allow_html=True)
    sid = st.selectbox("Person", sorted(replays.subject.unique(), key=lambda s: int(s[1:])), index=8)
    q = replays[(replays.subject == sid) & replays.chest_hr.notna()].copy()
    q["minute"] = (q.t + 60) / 60
    f = go.Figure()
    f.add_trace(go.Scatter(x=q.minute, y=q.chest_hr, mode="markers", name="Chest ECG (truth)", marker=dict(color=BLUE, size=5)))
    f.add_trace(go.Scatter(x=q.minute, y=q.hr_naive, mode="markers", name="Wrist, mid-term method", marker=dict(color=GREY, size=5)))
    qq = q[q.p_reliable >= .5]
    f.add_trace(go.Scatter(x=qq.minute, y=qq.hr, mode="markers", name="Wrist, cleaned + gated", marker=dict(color=RED, size=5)))
    f.update_layout(**PLOT, height=360, xaxis_title="Minutes into session", yaxis_title="Heart rate (bpm)",
                    legend=dict(orientation="h", y=1.12))
    st.plotly_chart(f, width="stretch")

# ======================================================================= HYPOTHESES
elif page.endswith("H2"):
    st.markdown('<div class="title">🧪 Hypotheses from our proposal</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub">Wrist-only inputs at test time. Leave-One-Subject-Out validation, no random '
                'window splits, no label-derived features.</div>', unsafe_allow_html=True)
    t = h1tests.set_index(["A", "B"])
    p_norm = t.loc[("Naive wrist + personal normalisation, RF", "Naive wrist, no normalisation, RF"), "wilcoxon_p"]
    p_lr = t.loc[("Cleaned wrist + normalisation, RF", "Mid-term: naive wrist, no normalisation, LogReg"), "wilcoxon_p"]
    st.markdown('<div class="h">H1 · Stress detection from wrist signals</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([1.4, 1], gap="large")
    order = list(h1.config)
    short = {o: o.replace("Mid-term: ", "").replace(" (distilled RF)", "") for o in order}
    fig = go.Figure()
    for o in order:
        v = h1per[h1per.config == o]
        fig.add_trace(go.Box(x=v.AUROC, name=short[o], boxpoints="all", jitter=.4, pointpos=0, orientation="h",
                             marker_color=GREEN if o.startswith("FINAL") else BLUE,
                             fillcolor="rgba(0,0,0,0)", showlegend=False, text=v.subject,
                             hovertemplate="%{text}: %{x:.3f}<extra></extra>"))
    fig.update_layout(**PLOT, height=420, xaxis=dict(title="AUROC per unseen person", range=[.25, 1.02]),
                      yaxis=dict(autorange="reversed"))
    c1.plotly_chart(fig, width="stretch")
    c2.dataframe(h1[["config", "AUROC", "PR_AUC", "worst_person", "false_alarm_other_calm"]].round(3).rename(
        columns={"config": "Setup", "PR_AUC": "PR-AUC", "worst_person": "Worst person",
                 "false_alarm_other_calm": "False alarms when relaxed"}), hide_index=True, width="stretch")
    hd = h1.set_index("config")
    c2.markdown(f"""
- **Wrist-only detection works:** AUROC up to {h1.AUROC.max():.2f} on unseen people. **H1 supported.**
- **Personal normalisation vs none (same RF):** +{t.loc[('Naive wrist + personal normalisation, RF','Naive wrist, no normalisation, RF'),'mean_diff']:.3f} AUROC and the worst person improves 0.67 → 0.93, but p = {p_norm:.2f} with 15 people, so **H0₁ is not rejected** for this comparison.
- **Cleaned + normalised RF vs mid-term LogReg baseline:** better for 10 of 15 people, p = {p_lr:.3f}, so **H0₁ is rejected**.
- **Everyday trade-off:** absolute sweat and temperature levels drift over hours, which raised false alarms during relaxing activities to {hd.loc['Cleaned wrist + normalisation, RF','false_alarm_other_calm']*100:.0f}%. The app's final model drops them: AUROC {hd.loc['FINAL: cleaned, drift-robust, normalised RF','AUROC']:.2f}, false alarms {hd.loc['FINAL: cleaned, drift-robust, normalised RF','false_alarm_other_calm']*100:.1f}%.
- Distilling a chest-HR teacher into the wrist model hurt (AUROC 0.91), so the chest is used for reliability instead.
""")

    st.markdown('<div class="h">H2 · Predicting stress onset 1–5 minutes ahead</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([1.2, 1], gap="large")
    fig = go.Figure()
    for col, nm, cc in (("AUROC", "AUROC", PURPLE), ("PR_AUC", "PR-AUC", BLUE)):
        fig.add_trace(go.Bar(y=h2.model, x=h2[col], name=nm, orientation="h", marker_color=cc,
                             text=h2[col].round(2), textposition="outside"))
    fig.update_layout(**PLOT, barmode="group", height=360, xaxis_range=[0, 1.1], yaxis=dict(autorange="reversed"),
                      legend=dict(orientation="h", y=1.12))
    c1.plotly_chart(fig, width="stretch")
    c2.dataframe(h2.round(3).rename(columns={"model": "Model", "PR_AUC": "PR-AUC", "Brier": "Brier score"}),
                 hide_index=True, width="stretch")
    c2.markdown(f"""
- Uses only data up to time t, on windows where the person is **not yet stressed**.
- Beats persistence ({h2.AUROC.iloc[2]:.2f}) and chance (0.50): **H0₂ rejected.** Brier {h2.Brier.iloc[0]:.3f} vs {h2.Brier.iloc[3]:.3f} for the base rate.
- Early warning in **{int(summ['detected_onsets'])} of 15** people, median lead **{summ['lead_time_median_min']:.1f} min**; false alarms far from onset ≤ 9% of minutes.
""")
    f = go.Figure(go.Bar(x=lead.subject, y=lead.lead_time_min, marker_color=[GREEN if v > 0 else GREY for v in lead.lead_time_min],
                         text=lead.lead_time_min.round(1), textposition="outside"))
    f.update_layout(**PLOT, height=280, title="Warning lead time before stress onset, per person (minutes)",
                    yaxis_title="minutes")
    st.plotly_chart(f, width="stretch")
    st.caption("Caveat: in WESAD the minutes before the stress test include instructions and preparation, so part "
               "of the early signal is anticipation. With only 15 onsets these results are promising but preliminary.")

# ======================================================================= METHODS
else:
    st.markdown('<div class="title">📄 Methods</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="large")
    c1.markdown(card("🗂️", "Data", "WESAD (Schmidt et al., 2018): 15 adults wearing a wrist Empatica E4 (pulse 64 Hz, "
                     "skin conductance 4 Hz, temperature 4 Hz, motion 32 Hz) and a chest RespiBAN (ECG 700 Hz). "
                     "Full ~90–115 min sessions incl. a Trier Social Stress Test."), unsafe_allow_html=True)
    c2.markdown(card("🧹", "Noise handling", "Pulse peaks (NeuroKit2) → robust beat intervals (±20% of the minute's "
                     "median) → reliability model trained on |wrist − chest ECG| < 5 bpm → unreliable minutes held at "
                     "the personal baseline; minutes with motion > 0.1 g not scored. Skin conductance split into "
                     "tonic/phasic."), unsafe_allow_html=True)
    st.write("")
    c1, c2 = st.columns(2, gap="large")
    c1.markdown(card("🧠", "Models", "60 s windows, 10 s step. Features: heart rate, its variability and trend, skin "
                     "conductance level/slope/responses, temperature level/slope, motion. Personal z-scores against the "
                     "person's calm reference. Detection: random forest (LogReg baseline). Onset: random forest on "
                     "current values plus 1- and 3-minute changes (past data only)."), unsafe_allow_html=True)
    c2.markdown(card("🧪", "Validation", "Leave-One-Subject-Out throughout (models never see the test person). "
                     "Calibration windows excluded from testing. Metrics: AUROC, PR-AUC, Brier score, lead time; "
                     "baselines: no normalisation, logistic regression, persistence, chance; Wilcoxon signed-rank."),
                 unsafe_allow_html=True)
    st.write("")
    st.markdown("""<div class="note"><b>Limitations.</b> 15 people in a lab; one stress onset each; stress always
    follows baseline; chest ECG only available in the baseline and stress blocks; the sample file is simulated;
    validation on free-living data (e.g. a 24-hour wrist dataset) is the next step. Not a medical device.</div>""",
                unsafe_allow_html=True)
    st.markdown("**References** · Schmidt et al., *Introducing WESAD*, ICMI 2018 · Makowski et al., *NeuroKit2*, "
                "2021 · Kirschbaum et al., *The Trier Social Stress Test*, 1993.")
