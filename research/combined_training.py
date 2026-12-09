"""Train on WESAD + PhysioNet wearable stress/exercise data together, with exercise as non-stress,
and validate leave-one-PERSON-out across both datasets (H1 detection and H2 onset).
Usage: python research/combined_training.py <wesad_watch_out_dir> <physionet_root> <app_dir>"""
import os, sys, glob, json, warnings, joblib, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
sys.path.insert(0, sys.argv[3])
from watch import extract, personal_z, add_trends, WIN

warnings.filterwarnings("ignore")
WS, PN, APP = sys.argv[1:4]
ROOT = os.path.join(PN, "Wearable_Dataset")
M = joblib.load(os.path.join(APP, "model/watch_models.joblib"))
F = ["hr", "hr_sd", "rr_sdnn", "hr_slope", "eda_tonic_slope", "eda_phasic_sd", "scr_count", "temp_slope", "motion"]
HRF = ["hr", "hr_sd", "rr_sdnn", "hr_slope"]
SKIP = {"STRESS": {"f07", "f14_a", "f14_b", "S02"}, "AEROBIC": {"S11_a", "S11_b", "S12"}, "ANAEROBIC": {"S16_a", "S16_b"}}
CACHE = os.path.join(WS, "physionet_windows.csv")


def read(folder, name):
    raw = pd.read_csv(os.path.join(folder, f"{name}.csv"), header=None)
    return pd.Timestamp(str(raw.iloc[0, 0])), float(raw.iloc[1, 0]), raw.iloc[2:].astype(float).values


def windows(folder):
    st, fsb, bvp = read(folder, "BVP"); _, fse, eda = read(folder, "EDA")
    _, fst, temp = read(folder, "TEMP"); _, fsa, acc = read(folder, "ACC")
    df = extract(bvp=bvp.ravel(), eda=eda.ravel(), temp=temp.ravel(), acc=acc,
                 fs={"BVP": int(fsb), "EDA": int(fse), "TEMP": int(fst), "ACC": int(fsa)})
    tp = os.path.join(folder, "tags.csv")
    tags = [(pd.Timestamp(x) - st).total_seconds() for x in pd.read_csv(tp, header=None)[0]] if os.path.getsize(tp) else []
    return df, tags


def finish(df, ref):
    rel = M["reliability"]
    df["p_reliable"] = rel["model"].predict_proba(df[rel["features"]].fillna(0))[:, 1]
    z = personal_z(df, F, ref)
    bad = df.p_reliable < .5
    for f in F:
        df[f"zg_{f}"] = np.where(bad, 0.0, z[f]) if f in HRF else z[f]
    df["is_ref"] = ref
    return add_trends(df, [f"zg_{f}" for f in F])


if os.path.exists(CACHE):
    P = pd.read_csv(CACHE)
else:
    parts = []
    for folder in sorted(glob.glob(os.path.join(ROOT, "STRESS", "*"))):
        sid = os.path.basename(folder)
        if sid in SKIP["STRESS"]:
            continue
        df, tags = windows(folder)
        v1 = sid.startswith("S")
        if len(tags) < (12 if v1 else 9):
            continue
        T = [0.0] + tags
        stress = [(3, 4), (5, 6), (7, 8), (9, 10), (11, 12)] if v1 else [(2, 3), (4, 5), (6, 7), (8, 9)]
        df = finish(df, (df.t >= T[1]) & (df.t + WIN <= T[2]))
        df["y"] = 0
        df["stress_any"] = 0
        for a, b in stress:
            df.loc[(df.t >= T[a]) & (df.t + WIN <= T[b]), "y"] = 1
            df.loc[(df.t + WIN > T[a]) & (df.t < T[b]), "stress_any"] = 1
        df = df[df.t >= T[1]]  # drop pre-baseline setup
        onsets = np.array([T[a] for a, _ in stress])
        df["lead"] = [np.min(np.where(onsets - (t + WIN) > 0, onsets - (t + WIN), np.inf)) for t in df.t]
        df["person"], df["session"] = "PN_" + sid, "stress"
        parts.append(df)
    for kind in ("AEROBIC", "ANAEROBIC"):
        for folder in sorted(glob.glob(os.path.join(ROOT, kind, "*"))):
            sid = os.path.basename(folder)
            if sid in SKIP[kind]:
                continue
            df, _ = windows(folder)
            df = finish(df, df.t + WIN <= 240)
            df["y"], df["stress_any"], df["lead"] = 0, 0, np.inf
            df["person"], df["session"] = "PN_" + sid, kind.lower()
            parts.append(df)
    P = pd.concat(parts, ignore_index=True)
    P.to_csv(CACHE, index=False)

W = pd.read_csv(os.path.join(WS, "watch_features_z.csv"))
W = pd.concat([add_trends(g.sort_values("t"), [f"zg_{f}" for f in F]) for _, g in W.groupby("subject")])
W["person"], W["session"] = "WESAD_" + W.subject, "wesad"
W["y"] = (W.label == 2).astype(int)
W["lead"] = W.onset - (W.t + WIN)
W.loc[W.lead <= 0, "lead"] = np.inf
W = W[W.label.isin([0, 1, 2, 3, 4])]
ALL = pd.concat([W, P], ignore_index=True)
ALL = ALL[~ALL.is_ref.astype(bool)]
ALL["raw_motion"] = ALL.motion
D = ALL[(ALL.session != "wesad") | ALL.label.isin([1, 2, 3, 4])].copy()  # detection: labelled conditions only
ZF = [f"zg_{f}" for f in F] + ["raw_motion"]
TF = ZF + [f"zg_{f}_d{L}" for f in F for L in (6, 18)]
rf = lambda: RandomForestClassifier(200, min_samples_leaf=10, class_weight="balanced", random_state=0, n_jobs=-1)
SKIP_DET = os.path.exists(os.path.join(APP, "data/combined/detection.csv"))

# ---- detection, leave-one-person-out over both datasets
D["p_comb"] = np.nan
for p in ([] if SKIP_DET else D.person.unique()):
    tr, te = D[D.person != p], D[D.person == p]
    D.loc[te.index, "p_comb"] = rf().fit(tr[ZF].fillna(0), tr.y).predict_proba(te[ZF].fillna(0))[:, 1]
D["active"] = D.raw_motion > .1


def summarize(col):
    out = {}
    for name, sub in (("WESAD", D[D.session == "wesad"]), ("PhysioNet stress", D[D.session == "stress"])):
        a = [roc_auc_score(g.y, g[col]) for _, g in sub.groupby("person") if g.y.nunique() > 1]
        out[f"{name} AUROC"] = float(np.mean(a))
    ex = D[D.session.isin(["aerobic", "anaerobic"])]
    out["Exercise false alarms"] = float(((ex[col] >= .5) & ~ex.active).mean())
    calm = D[(D.session == "wesad") & D.label.isin([3, 4])]
    out["Relaxing-activity false alarms"] = float(((calm[col] >= .5) & ~calm.active).mean())
    return out


# WESAD-only model for comparison (trained on WESAD only, tested on everything it did not see)
D["p_wesad_only"] = np.nan
Wt = D[D.session == "wesad"]
for p in ([] if SKIP_DET else D.person.unique()):
    tr = Wt[(Wt.person != p) & Wt.label.isin([1, 2])]
    te = D[D.person == p]
    D.loc[te.index, "p_wesad_only"] = rf().fit(tr[ZF].fillna(0), tr.y).predict_proba(te[ZF].fillna(0))[:, 1]
if not SKIP_DET:
    res = pd.DataFrame([{"model": "Trained on WESAD only", **summarize("p_wesad_only")},
                        {"model": "Trained on both datasets + exercise (final)", **summarize("p_comb")}])
    print(res.round(3).to_string())

# ---- onset (H2), leave-one-person-out, only currently non-stressed minutes
O = ALL[(ALL.stress_any == 0)].copy()
O["yo"] = ((O.lead > 0) & (O.lead <= 300)).astype(int)
O["p_on"], O["p_comb"] = np.nan, np.nan
for p in O.person.unique():
    tr, te = O[O.person != p], O[O.person == p]
    O.loc[te.index, "p_on"] = rf().fit(tr[TF].fillna(0), tr.yo).predict_proba(te[TF].fillna(0))[:, 1]
    dtr = D[D.person != p]
    O.loc[te.index, "p_comb"] = rf().fit(dtr[ZF].fillna(0), dtr.y).predict_proba(te[ZF].fillna(0))[:, 1]
# persistence: current-stress probability
h2 = {}
for name, sub in (("WESAD", O[O.session == "wesad"]), ("PhysioNet stress", O[O.session == "stress"])):
    rows = []
    for _, g in sub.groupby("person"):
        if g.yo.nunique() > 1:
            rows.append({"AUROC": roc_auc_score(g.yo, g.p_on), "PR_AUC": average_precision_score(g.yo, g.p_on),
                         "Brier": brier_score_loss(g.yo, g.p_on), "persist_AUROC": roc_auc_score(g.yo, g.p_comb),
                         "base": g.yo.mean()})
    r = pd.DataFrame(rows)
    h2[name] = {"people": len(r), "AUROC": r.AUROC.mean(), "PR_AUC": r.PR_AUC.mean(), "Brier": r.Brier.mean(),
                "persistence_AUROC": r.persist_AUROC.mean(), "chance_PR_AUC": r.base.mean(),
                "chance_Brier": float((r.base * (1 - r.base)).mean())}
print(json.dumps(h2, indent=1))
os.makedirs(os.path.join(APP, "data/combined"), exist_ok=True)
if not SKIP_DET:
    res.to_csv(os.path.join(APP, "data/combined/detection.csv"), index=False)
json.dump(h2, open(os.path.join(APP, "data/combined/onset.json"), "w"), indent=2)
# ---- final app models trained on everything
big = lambda: RandomForestClassifier(400, min_samples_leaf=5, class_weight="balanced", random_state=0, n_jobs=-1)
det_model = big().fit(D[ZF].fillna(0), D.y)
on_model = big().fit(O[TF].fillna(0), O.yo)
M["detect_combined"] = {"model": det_model, "features": ZF}
M["onset_combined"] = {"model": on_model, "features": TF}
joblib.dump(M, os.path.join(APP, "model/watch_models.joblib"), compress=3)
print("people:", D.person.nunique())
