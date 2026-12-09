"""Accuracy boosters that keep the app flow: (1) causal smoothing of the wrist model over the last k windows,
(2) personal calibration from a few labelled minutes (the app's "how you felt" ratings), for both the wrist
ensemble and the 4-number manual model. Person-grouped 10-fold CV; calibration minutes are never scored.
Usage: python research/boost.py <watch_out_dir> <app_dir>"""
import os, sys, json, warnings, joblib, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
sys.path.insert(0, sys.argv[2])
from watch import add_trends

warnings.filterwarnings("ignore")
WS, APP = sys.argv[1:3]
F = ["hr", "hr_sd", "rr_sdnn", "hr_slope", "eda_tonic_slope", "eda_phasic_sd", "scr_count", "temp_slope", "motion"]
ZF = [f"zg_{f}" for f in F] + ["raw_motion"]
W = pd.read_csv(os.path.join(WS, "watch_features_z.csv"))
W["person"], W["session"] = "WESAD_" + W.subject, "wesad"
W["y"] = (W.label == 2).astype(int)
P = pd.read_csv(os.path.join(WS, "physionet_windows.csv"))
S = pd.read_csv(os.path.join(WS, "stresspredict_windows.csv")); S = S[S.stress_block != 3]
ALL = pd.concat([W, P, S], ignore_index=True)
ALL = ALL[~ALL.is_ref.astype(bool)].copy(); ALL["raw_motion"] = ALL.motion
D = ALL[(ALL.session != "wesad") | ALL.label.isin([1, 2, 3, 4])].sort_values(["person", "t"]).reset_index(drop=True)
X, y, g = D[ZF].fillna(0).values, D.y.values, D.person.values
sp = (D.session == "sp").values
MK = [lambda: RandomForestClassifier(200, min_samples_leaf=10, class_weight="balanced", random_state=0, n_jobs=-1),
      lambda: ExtraTreesClassifier(400, min_samples_leaf=5, class_weight="balanced", random_state=0, n_jobs=-1),
      lambda: HistGradientBoostingClassifier(max_iter=400, learning_rate=.05, min_samples_leaf=40, l2_regularization=1.0,
                                             class_weight="balanced", random_state=0)]
cache = os.path.join(WS, "boost_preds.npy")
if os.path.exists(cache):
    p = np.load(cache)
else:
    p = np.zeros(len(D))
    for tr, te in GroupKFold(10).split(X, y, g):
        tr = tr[~sp[tr]]
        p[te] = np.mean([m().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1] for m in MK], axis=0)
        print("fold", flush=True)
    np.save(cache, p)
D["p"] = p
logit = lambda q: np.log(np.clip(q, 1e-3, 1 - 1e-3) / (1 - np.clip(q, 1e-3, 1 - 1e-3)))


def per_person(col, mask=None):
    out = {}
    for name, sub in (("WESAD", "wesad"), ("PhysioNet", "stress"), ("Stress-Predict", "sp")):
        a = []
        for q, gq in D[(D.session == sub) & (mask if mask is not None else True)].groupby("person"):
            if gq.y.nunique() > 1:
                a.append(roc_auc_score(gq.y, gq[col]))
        out[name] = float(np.mean(a))
    return out


rows = [{"method": "Ensemble, single 60 s window (current app)", **per_person("p")}]
for k, lab in ((3, "30 s"), (6, "1 min"), (12, "2 min"), (18, "3 min")):
    D[f"s{k}"] = D.groupby("person").p.transform(lambda s: s.rolling(k, min_periods=1).mean())
    rows.append({"method": f"+ causal smoothing over last {lab}", **per_person(f"s{k}")})
res1 = pd.DataFrame(rows); print(res1.round(3).to_string(), flush=True)
best_k = int(res1.iloc[1:].assign(m=res1.iloc[1:][["WESAD", "PhysioNet", "Stress-Predict"]].mean(1))
             .sort_values("m").index[-1]); best_k = [3, 6, 12, 18][best_k - 1]
sc = f"s{best_k}"

# personal calibration: first CAL labelled windows of calm and of stress per person (like rating a few checks)
for CAL in (3, 6, 12):
    D[f"cal{CAL}"] = False; D[f"pc{CAL}"] = np.nan
    for q, gq in D.groupby("person"):
        if gq.y.nunique() < 2:
            continue
        c0 = gq[gq.y == 0].index[:CAL]; c1 = gq[gq.y == 1].index[:CAL]
        cal = np.r_[c0, c1]
        D.loc[cal, f"cal{CAL}"] = True
        Xc = np.c_[logit(D.loc[cal, sc]), D.loc[cal, ["zg_hr", "zg_eda_tonic_slope"]].fillna(0)]
        lr = LogisticRegression(C=.5).fit(Xc, D.loc[cal, "y"])
        rest = gq.index.difference(cal)
        Xr = np.c_[logit(D.loc[rest, sc]), D.loc[rest, ["zg_hr", "zg_eda_tonic_slope"]].fillna(0)]
        D.loc[rest, f"pc{CAL}"] = 0.5 * lr.predict_proba(Xr)[:, 1] + 0.5 * D.loc[rest, sc]
rows = []
for CAL in (3, 6, 12):
    m = ~D[f"cal{CAL}"]
    rows.append({"method": f"smoothed, same test minutes (cal {CAL}+{CAL} excluded)", **per_person(sc, m)})
    rows.append({"method": f"+ personal calibration from {CAL} calm + {CAL} stressed labels", **per_person(f"pc{CAL}", m)})
res2 = pd.DataFrame(rows); print(res2.round(3).to_string(), flush=True)
os.makedirs(os.path.join(APP, "data/boost"), exist_ok=True)
res1.to_csv(os.path.join(APP, "data/boost/smoothing.csv"), index=False)
res2.to_csv(os.path.join(APP, "data/boost/personal_wrist.csv"), index=False)
json.dump({"best_smoothing_windows": best_k}, open(os.path.join(APP, "data/boost/best.json"), "w"))
