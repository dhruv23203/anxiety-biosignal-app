"""Wrist-only stress detection (H1) and onset prediction (H2) on WESAD,
with the chest ECG used only as a training-time teacher.

Usage: python research/watch_study.py <wrist_full_dir> <blocks_npz_dir> <out_dir>
"""
import os, sys, glob, json, warnings
import numpy as np, pandas as pd, neurokit2 as nk
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, balanced_accuracy_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from watch import extract, personal_z, add_trends, WIN, HR_FEATS, QUAL_FEATS, EDA_FEATS, TEMP_FEATS

warnings.filterwarnings("ignore")
WF, BL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
CALIB = 300.0
RNG = np.random.default_rng(0)


# ------------------------------------------------------------------ 1. features
def chest_hr(blk, c, t0):
    ecg = blk[f"c{c}_chest_ECG"].astype(float)
    cl = nk.ecg_clean(ecg, sampling_rate=700)
    _, info = nk.ecg_peaks(cl, sampling_rate=700, correct_artifacts=True)
    return t0 + np.asarray(info["ECG_R_Peaks"]) / 700


def build():
    path = os.path.join(OUT, "watch_features.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    allf = []
    for p in sorted(glob.glob(os.path.join(WF, "S*.npz")), key=lambda q: int(os.path.basename(q)[1:-4])):
        sid = os.path.basename(p)[:-4]
        z = np.load(p)
        df = extract(bvp=z["BVP"], eda=z["EDA"], temp=z["TEMP"], acc=z["ACC"])
        lab = z["label_4hz"]
        onset = np.flatnonzero(lab == 2)[0] / 4
        labs = []
        for s in df.t:
            w = lab[int(s * 4):int((s + WIN) * 4)]
            labs.append(int(w[0]) if (w == w[0]).all() else -1)  # -1 = mixed
        df["label"] = labs
        df["stress_any"] = [int((lab[int(s * 4):int((s + WIN) * 4)] == 2).any()) for s in df.t]
        df["onset"] = onset
        df["subject"] = sid
        # chest teacher: ECG heart rate in the baseline/stress blocks
        blk = np.load(os.path.join(BL, f"{sid}.npz"))
        beats = np.concatenate([chest_hr(blk, c, blk[f"c{c}_t"][0]) for c in (1, 2)])
        ch = []
        for s in df.t:
            b = beats[(beats >= s) & (beats < s + WIN)]
            rr = np.diff(b); rr = rr[(rr > .3) & (rr < 2)]
            ch.append(60 / rr.mean() if len(rr) > 20 and (np.diff(b).max() < 2) else np.nan)
        df["chest_hr"] = ch
        allf.append(df)
        print(sid, len(df), "windows; onset at", round(onset / 60, 1), "min", flush=True)
    d = pd.concat(allf, ignore_index=True)
    d.to_csv(path, index=False)
    return d


d = build()
summary = {}

# ------------------------------------------------------------------ 2. noise fix, validated by chest
v = d[d.chest_hr.notna() & d.label.isin([1, 2])].copy()
v["err_naive"] = (v.hr_naive - v.chest_hr).abs()
v["err_robust"] = (v.hr - v.chest_hr).abs()
v["reliable"] = (v.err_robust < 5).astype(int)
qf = ["beat_quality", "motion", "n_beats", "hr_raw_gap", "hr_sd"]
v["p_reliable"] = np.nan
rel_auc = []
for s in v.subject.unique():
    tr, te = v[v.subject != s], v[v.subject == s]
    m = RandomForestClassifier(300, min_samples_leaf=5, random_state=0, n_jobs=-1)
    m.fit(tr[qf].fillna(0), tr.reliable)
    v.loc[te.index, "p_reliable"] = m.predict_proba(te[qf].fillna(0))[:, 1]
    if te.reliable.nunique() > 1:
        rel_auc.append(roc_auc_score(te.reliable, v.loc[te.index, "p_reliable"]))
rows = []
for name, col, mask in (("Naive wrist (mid-term method)", "err_naive", v.index == v.index),
                        ("Robust beats", "err_robust", v.index == v.index),
                        ("Robust beats + reliability gate", "err_robust", v.p_reliable >= .5)):
    for lab, ln in ((1, "Rest"), (2, "Stress")):
        x = v[mask & (v.label == lab)]
        rows.append({"method": name, "condition": ln, "MAE_bpm": x[col].mean(),
                     "share_over_10bpm": (x[col] > 10).mean(), "minutes_kept": len(x) / (v.label == lab).sum()})
hrfix = pd.DataFrame(rows)
hrfix.to_csv(os.path.join(OUT, "h0_noise_fix.csv"), index=False)
summary["reliability_model_auroc_loso"] = float(np.mean(rel_auc))
print(hrfix.round(3).to_string(), "\nreliability AUROC", np.mean(rel_auc))
rel_model = RandomForestClassifier(300, min_samples_leaf=5, random_state=0, n_jobs=-1).fit(v[qf].fillna(0), v.reliable)

# reliability for every window of every session (LOSO-consistent: use the all-data model only in the app)
d["p_reliable"] = rel_model.predict_proba(d[qf].fillna(0))[:, 1]
for s in d.subject.unique():  # replace with out-of-subject predictions
    tr = v[v.subject != s]
    m = RandomForestClassifier(300, min_samples_leaf=5, random_state=0, n_jobs=-1).fit(tr[qf].fillna(0), tr.reliable)
    idx = d.subject == s
    d.loc[idx, "p_reliable"] = m.predict_proba(d.loc[idx, qf].fillna(0))[:, 1]

# ------------------------------------------------------------------ 3. per-person normalisation + gating
CLEAN = ["hr", "hr_sd", "rr_sdnn", "hr_slope"] + EDA_FEATS + TEMP_FEATS + ["motion"]
# drift-robust set for everyday use: no absolute EDA/temperature levels (they drift over hours)
FINAL = ["hr", "hr_sd", "rr_sdnn", "hr_slope", "eda_tonic_slope", "eda_phasic_sd", "scr_count", "temp_slope", "motion"]
NAIVE = ["hr_naive", "rmssd_naive"] + EDA_FEATS + TEMP_FEATS + ["motion"]
parts = []
for s, g in d.groupby("subject"):
    g = g.copy()
    base_start = g[g.label == 1].t.min()
    ref = (g.label == 1) & (g.t >= base_start) & (g.t + WIN <= base_start + CALIB)
    g["is_ref"] = ref
    zc = personal_z(g, CLEAN + ["hr_naive", "rmssd_naive"], ref)
    for f in CLEAN + ["hr_naive", "rmssd_naive"]:
        g[f"z_{f}"] = zc[f]
    # gate: unreliable minutes do not move heart-rate features away from the personal reference
    bad = g.p_reliable < .5
    for f in ["hr", "hr_sd", "rr_sdnn", "hr_slope"]:
        g[f"zg_{f}"] = np.where(bad, 0.0, g[f"z_{f}"])
    for f in EDA_FEATS + TEMP_FEATS + ["motion"]:
        g[f"zg_{f}"] = g[f"z_{f}"]
    parts.append(g)
d = pd.concat(parts, ignore_index=True)
d.to_csv(os.path.join(OUT, "watch_features_z.csv"), index=False)


def rf():
    return RandomForestClassifier(400, min_samples_leaf=3, class_weight="balanced", random_state=0, n_jobs=-1)


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=.5, class_weight="balanced"))


def loso_cls(data, feats, mk, target="y", soft=None):
    out, probs = [], pd.Series(np.nan, index=data.index)
    for s in sorted(data.subject.unique()):
        tr, te = data[data.subject != s], data[data.subject == s]
        Xtr = tr[feats].fillna(0).values
        if soft is None:
            m = mk().fit(Xtr, tr[target])
            p = m.predict_proba(te[feats].fillna(0).values)[:, 1]
        else:  # knowledge distillation: regress the chest teacher's probability
            m = RandomForestRegressor(400, min_samples_leaf=3, random_state=0, n_jobs=-1).fit(Xtr, tr[soft])
            p = m.predict(te[feats].fillna(0).values)
        probs[te.index] = p
        y = te[target].values
        if len(np.unique(y)) > 1:
            out.append({"subject": s, "AUROC": roc_auc_score(y, p), "PR_AUC": average_precision_score(y, p),
                        "Brier": brier_score_loss(y, np.clip(p, 0, 1)), "BalAcc": balanced_accuracy_score(y, p >= .5)})
    return pd.DataFrame(out), probs


# ------------------------------------------------------------------ 4. H1 detection (wrist only at test time)
h = d[d.label.isin([1, 2]) & ~d.is_ref].copy()
h["y"] = (h.label == 2).astype(int)
# chest teacher probabilities (LOSO) from chest heart rate change vs own rest
h["z_chest_hr"] = np.nan
for s, g in h.groupby("subject"):
    ref = d[(d.subject == s) & d.is_ref & d.chest_hr.notna()].chest_hr
    h.loc[g.index, "z_chest_hr"] = (g.chest_hr - ref.mean()) / ref.std()
teach = h.dropna(subset=["z_chest_hr"])
_, tp = loso_cls(teach, ["z_chest_hr"], lr)
h["teacher_p"] = tp
h["teacher_p"] = h.teacher_p.fillna(h.y)
summary["teacher_auroc"] = float(roc_auc_score(teach.y, tp[teach.index]))

configs = [
    ("Mid-term: naive wrist, no normalisation, LogReg", NAIVE, lr, None),
    ("Naive wrist, no normalisation, RF", NAIVE, rf, None),
    ("Naive wrist + personal normalisation, RF", [f"z_{f}" for f in NAIVE], rf, None),
    ("Cleaned wrist + normalisation, LogReg", [f"zg_{f}" for f in CLEAN], lr, None),
    ("Cleaned wrist + normalisation, RF", [f"zg_{f}" for f in CLEAN], rf, None),
    ("Cleaned wrist + normalisation + chest teacher (distilled RF)", [f"zg_{f}" for f in CLEAN], None, "teacher_p"),
    ("FINAL: cleaned, drift-robust, normalised RF", [f"zg_{f}" for f in FINAL], rf, None),
]


def false_alarm(feats, mk):
    """Share of amusement/meditation minutes (calm, non-stress) wrongly called 'stressed'."""
    if mk is None:
        return np.nan
    out = []
    for s in d.subject.unique():
        tr = h[h.subject != s]
        m = mk().fit(tr[feats].fillna(0).values, tr.y)
        g = d[(d.subject == s) & d.label.isin([3, 4])]
        if len(g):
            p = pd.Series(m.predict_proba(g[feats].fillna(0).values)[:, 1])
            out.append((p.rolling(3, min_periods=1).mean() >= .65).mean())
    return float(np.mean(out))

res, per = [], []
for name, feats, mk, soft in configs:
    r, p = loso_cls(h, feats, mk, soft=soft)
    r["config"] = name; per.append(r)
    lo, hi = np.percentile(RNG.choice(r.AUROC.values, (5000, len(r))).mean(1), [2.5, 97.5])
    res.append({"config": name, "AUROC": r.AUROC.mean(), "CI_low": lo, "CI_high": hi, "PR_AUC": r.PR_AUC.mean(),
                "BalAcc": r.BalAcc.mean(), "worst_person": r.AUROC.min(),
                "false_alarm_other_calm": false_alarm(feats, mk)})
    print(name, round(r.AUROC.mean(), 3), flush=True)
h1 = pd.DataFrame(res); per = pd.concat(per)
h1.to_csv(os.path.join(OUT, "h1_detection.csv"), index=False)
per.to_csv(os.path.join(OUT, "h1_per_subject.csv"), index=False)
pv = per.pivot(index="subject", columns="config", values="AUROC")
tests = []
for a, b in ((configs[2][0], configs[1][0]), (configs[4][0], configs[0][0]), (configs[2][0], configs[0][0]),
             (configs[5][0], configs[4][0]), (configs[6][0], configs[0][0]), (configs[6][0], configs[1][0])):
    try:
        pval = stats.wilcoxon(pv[a], pv[b]).pvalue
    except ValueError:
        pval = np.nan
    tests.append({"A": a, "B": b, "mean_diff": (pv[a] - pv[b]).mean(), "A_better_in": int((pv[a] > pv[b]).sum()),
                  "wilcoxon_p": pval})
pd.DataFrame(tests).to_csv(os.path.join(OUT, "h1_tests.csv"), index=False)
print(pd.DataFrame(tests).round(4).to_string())

# ------------------------------------------------------------------ 5. H2 onset prediction
FEATS_NOW = [f"zg_{f}" for f in FINAL]
parts = []
for s, g in d.groupby("subject"):
    g = add_trends(g.sort_values("t"), FEATS_NOW)
    parts.append(g)
o = pd.concat(parts, ignore_index=True)
o["t_end"] = o.t + WIN
o["lead"] = o.onset - o.t_end
o = o[(o.stress_any == 0) & ~o.is_ref].copy()  # only currently non-stressed windows
o["y"] = ((o.lead > 0) & (o.lead <= 300)).astype(int)
TREND = FEATS_NOW + [f"{f}_d{L}" for f in FEATS_NOW for L in (6, 18)]
# persistence baseline: current-state detector probability (LOSO, trained on H1 data)
o["p_persist"] = np.nan
for s in o.subject.unique():
    tr = h[h.subject != s]
    m = rf().fit(tr[FEATS_NOW].fillna(0), tr.y)
    o.loc[o.subject == s, "p_persist"] = m.predict_proba(o.loc[o.subject == s, FEATS_NOW].fillna(0))[:, 1]
h2rows, preds = [], {}
for name, feats, mk in (("Onset model, RF (current + 1/3-min trends)", TREND, rf),
                        ("Onset model, LogReg", TREND, lr)):
    r, p = loso_cls(o, feats, mk)
    preds[name] = p
    h2rows.append({"model": name, "AUROC": r.AUROC.mean(), "PR_AUC": r.PR_AUC.mean(), "Brier": r.Brier.mean()})
r = []
for s, g in o.groupby("subject"):
    if g.y.nunique() > 1:
        r.append({"AUROC": roc_auc_score(g.y, g.p_persist), "PR_AUC": average_precision_score(g.y, g.p_persist),
                  "Brier": brier_score_loss(g.y, g.p_persist)})
r = pd.DataFrame(r)
h2rows.append({"model": "Persistence (current-stress detector)", **r.mean().to_dict()})
prev = o.groupby("subject").y.mean()
h2rows.append({"model": "Chance (predict base rate)", "AUROC": .5, "PR_AUC": prev.mean(),
               "Brier": float(np.mean([p * (1 - p) for p in prev]))})
h2 = pd.DataFrame(h2rows)
h2.to_csv(os.path.join(OUT, "h2_onset.csv"), index=False)
print(h2.round(3).to_string())

# lead time per person: first sustained alarm (3 windows >= 0.5) within the 10 min before onset
best = h2rows[0]["model"]
o["p_onset"] = preds[best]
lt = []
for s, g in o.groupby("subject"):
    w = g[(g.lead > 0) & (g.lead <= 600)].sort_values("t")
    alarm = (w.p_onset >= .5).rolling(3).sum() >= 3
    lt.append({"subject": s, "lead_time_min": float(w.lead[alarm].max() / 60) if alarm.any() else 0.0,
               "false_alarm_rate_far_from_onset": float((g[(g.lead > 900) | (g.lead < 0)].p_onset >= .5).mean())})
lt = pd.DataFrame(lt)
lt.to_csv(os.path.join(OUT, "h2_lead_time.csv"), index=False)
summary["lead_time_median_min"] = float(lt.lead_time_min.median())
summary["detected_onsets"] = int((lt.lead_time_min > 0).sum())
o[["subject", "t", "lead", "y", "p_onset", "p_persist"]].to_csv(os.path.join(OUT, "h2_predictions.csv"), index=False)
print(lt.round(2).to_string())
json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=2)
print(summary)
