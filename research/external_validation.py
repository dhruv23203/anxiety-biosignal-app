"""External validation on a second, independent wrist dataset (no retraining):
PhysioNet "Wearable Device Dataset from Induced Stress and Structured Exercise Sessions"
(Empatica E4; 36 stress sessions, aerobic and anaerobic exercise sessions).
Usage: python research/external_validation.py <dataset_root> <app_dir>"""
import os, sys, glob, json, warnings, joblib, numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
sys.path.insert(0, sys.argv[2])
from watch import extract, personal_z, add_trends, WIN

warnings.filterwarnings("ignore")
ROOT = os.path.join(sys.argv[1], "Wearable_Dataset")
APP = sys.argv[2]
M = joblib.load(os.path.join(APP, "model/watch_models.joblib"))
SKIP = {"STRESS": {"f07", "f14_a", "f14_b", "S02"}, "AEROBIC": {"S11_a", "S11_b", "S12"}, "ANAEROBIC": {"S16_a", "S16_b"}}
FEATS = ["hr", "hr_sd", "rr_sdnn", "hr_slope", "eda_tonic_slope", "eda_phasic_sd", "scr_count", "temp_slope", "motion"]


def read(folder, name):
    raw = pd.read_csv(os.path.join(folder, f"{name}.csv"), header=None)
    start = pd.Timestamp(str(raw.iloc[0, 0]))
    fs = float(raw.iloc[1, 0])
    return start, fs, raw.iloc[2:].astype(float).values


def score(folder, ref_window):
    st, fsb, bvp = read(folder, "BVP"); _, fse, eda = read(folder, "EDA")
    _, fst, temp = read(folder, "TEMP"); _, fsa, acc = read(folder, "ACC")
    fs = {"BVP": int(fsb), "EDA": int(fse), "TEMP": int(fst), "ACC": int(fsa)}
    df = extract(bvp=bvp.ravel(), eda=eda.ravel(), temp=temp.ravel(), acc=acc, fs=fs)
    rel = M["reliability"]
    df["p_reliable"] = rel["model"].predict_proba(df[rel["features"]].fillna(0))[:, 1]
    r0, r1 = ref_window
    ref = (df.t >= r0) & (df.t + WIN <= r1)
    if ref.sum() < 3:
        ref = df.t + WIN <= 240
    z = personal_z(df, FEATS, ref)
    bad = df.p_reliable < .5
    for f in FEATS:
        df[f"zg_{f}"] = np.where(bad, 0.0, z[f]) if f in ("hr", "hr_sd", "rr_sdnn", "hr_slope") else z[f]
    df = add_trends(df, [f"zg_{f}" for f in FEATS])
    for k, col in (("detect_full", "p_stress"), ("onset_full", "p_onset")):
        m = M[k]
        df[col] = m["model"].predict_proba(df[m["features"]].fillna(0))[:, 1]
    df["active"] = df.motion > .1
    tags = []
    tp = os.path.join(folder, "tags.csv")
    if os.path.getsize(tp) > 0:
        tags = [(pd.Timestamp(x) - st).total_seconds() for x in pd.read_csv(tp, header=None)[0]]
    return df, tags


rows = []
sl1 = pd.read_csv(os.path.join(sys.argv[1], "Stress_Level_v1.csv"), index_col=0)
sl2 = pd.read_csv(os.path.join(sys.argv[1], "Stress_Level_v2.csv"), index_col=0)
seg_rows, per = [], []
for folder in sorted(glob.glob(os.path.join(ROOT, "STRESS", "*"))):
    sid = os.path.basename(folder)
    if sid in SKIP["STRESS"]:
        continue
    df, tags = score(folder, (0, 0))
    v1 = sid.startswith("S")
    need = 12 if v1 else 9
    if len(tags) < need:
        print("skip", sid, len(tags)); continue
    T = [0.0] + tags
    if v1:
        segs = {"Baseline": (1, 2), "Stroop": (3, 4), "First Rest": (4, 5), "TMCT": (5, 6), "Second Rest": (6, 7),
                "Real Opinion": (7, 8), "Opposite Opinion": (9, 10), "Subtract": (11, 12)}
    else:
        segs = {"Baseline": (1, 2), "TMCT": (2, 3), "First Rest": (3, 4), "Real Opinion": (4, 5),
                "Opposite Opinion": (6, 7), "Second Rest": (7, 8), "Subtract": (8, 9)}
    b0, b1 = T[segs["Baseline"][0]], T[segs["Baseline"][1]]
    df, _ = score(folder, (b0, b1))
    df["seg"], df["y"] = None, np.nan
    for name, (a, b) in segs.items():
        m = (df.t >= T[a]) & (df.t + WIN <= T[b])
        df.loc[m, "seg"] = name
        df.loc[m, "y"] = 0 if name in ("Baseline", "First Rest", "Second Rest") else 1
    onsets = [T[a] for n, (a, b) in segs.items() if n not in ("Baseline", "First Rest", "Second Rest")]
    df["lead"] = [min([o - (t + WIN) for o in onsets if o - (t + WIN) > 0], default=np.inf) for t in df.t]
    df["subject"] = sid
    sl = (sl1 if v1 else sl2)
    for name in segs:
        g = df[df.seg == name]
        if len(g) and sid in sl.index and name in sl.columns:
            seg_rows.append({"subject": sid, "segment": name, "p_stress": g[~g.active].p_stress.mean(),
                             "self_report": sl.loc[sid, name]})
    per.append(df)
S = pd.concat(per, ignore_index=True)
ev = S[S.y.notna() & (S.seg != "Baseline") & ~S.active]
det = [roc_auc_score(g.y, g.p_stress) for _, g in ev.groupby("subject") if g.y.nunique() > 1]
seg = pd.DataFrame(seg_rows).dropna()
rho = [stats.spearmanr(g.p_stress, g.self_report).correlation for _, g in seg.groupby("subject") if g.self_report.nunique() > 1]
on = S[(S.y != 1) & (S.seg != "Baseline") & ~S.active & np.isfinite(S.lead) | ((S.y != 1) & np.isinf(S.lead) & ~S.active)]
on = on.assign(yo=((on.lead > 0) & (on.lead <= 300)).astype(int))
on_auc = [roc_auc_score(g.yo, g.p_onset) for _, g in on.groupby("subject") if g.yo.nunique() > 1]

ex = []
for kind in ("AEROBIC", "ANAEROBIC"):
    for folder in sorted(glob.glob(os.path.join(ROOT, kind, "*"))):
        sid = os.path.basename(folder)
        if sid in SKIP[kind]:
            continue
        try:
            df, _ = score(folder, (0, 240))
        except Exception as e:
            print("skip", kind, sid, e); continue
        after = df[df.t + WIN > 240]
        ex.append({"kind": kind, "subject": sid, "flagged_no_gate": (after.p_stress >= .5).mean(),
                   "flagged_with_gate": ((after.p_stress >= .5) & ~after.active).mean(),
                   "minutes_skipped_as_activity": after.active.mean()})
ex = pd.DataFrame(ex)
out = {"stress_people": int(S.subject.nunique()),
       "detection_auroc_mean": float(np.mean(det)), "detection_auroc_sd": float(np.std(det)),
       "detection_auroc_pooled": float(roc_auc_score(ev.y, ev.p_stress)),
       "detection_pr_auc_pooled": float(average_precision_score(ev.y, ev.p_stress)),
       "self_report_spearman_median": float(np.nanmedian(rho)), "self_report_spearman_mean": float(np.nanmean(rho)),
       "self_report_pooled_spearman": float(stats.spearmanr(seg.p_stress, seg.self_report).correlation),
       "onset_auroc_mean": float(np.mean(on_auc)), "onset_people": len(on_auc),
       "exercise_sessions": int(len(ex)),
       "exercise_false_alarm_no_gate": float(ex.flagged_no_gate.mean()),
       "exercise_false_alarm_with_gate": float(ex.flagged_with_gate.mean())}
os.makedirs(os.path.join(APP, "data/external"), exist_ok=True)
json.dump(out, open(os.path.join(APP, "data/external/summary.json"), "w"), indent=2)
seg.to_csv(os.path.join(APP, "data/external/segments.csv"), index=False)
ex.to_csv(os.path.join(APP, "data/external/exercise.csv"), index=False)
pd.DataFrame({"subject": [s for s, g in ev.groupby("subject") if g.y.nunique() > 1], "AUROC": det}).to_csv(
    os.path.join(APP, "data/external/per_person.csv"), index=False)
print(json.dumps(out, indent=1))
