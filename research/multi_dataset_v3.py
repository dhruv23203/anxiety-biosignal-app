"""Adds CATSA (50 people, Baseline vs Stroop / Logic / Sudoku). Compares, with person-grouped 10-fold CV:
(a) the app's current ensemble trained on WESAD + PhysioNet, with CATSA and Stress-Predict as external tests;
(b) the same ensemble trained on WESAD + PhysioNet + CATSA (Stress-Predict still external).
Weighting CATSA at 0.35 (tested in a side run) gave WESAD 0.86, PhysioNet 0.746, Stress-Predict 0.637, CATSA 0.737.
--save trains that weighted model on everyone except Stress-Predict and stores it as the app's detector.
Usage: python research/multi_dataset_v3.py <watch_out_dir> <app_dir> [--save]"""
import os, sys, json, warnings, joblib, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
sys.path.insert(0, sys.argv[2])
from watch import Ens

warnings.filterwarnings("ignore")
WS, APP = sys.argv[1:3]
F = ["hr", "hr_sd", "rr_sdnn", "hr_slope", "eda_tonic_slope", "eda_phasic_sd", "scr_count", "temp_slope", "motion"]
ZF = [f"zg_{f}" for f in F] + ["raw_motion"]
W = pd.read_csv(os.path.join(WS, "watch_features_z.csv"))
W["person"], W["session"] = "WESAD_" + W.subject, "wesad"
W["y"] = (W.label == 2).astype(int)
P = pd.read_csv(os.path.join(WS, "physionet_windows.csv"))
S = pd.read_csv(os.path.join(WS, "stresspredict_windows.csv")); S = S[S.stress_block != 3]
C = pd.read_csv(os.path.join(WS, "catsa_windows.csv"))
ALL = pd.concat([W, P, S, C], ignore_index=True)
ALL = ALL[~ALL.is_ref.astype(bool)].copy()
ALL["raw_motion"] = ALL.motion
D = ALL[(ALL.session != "wesad") | ALL.label.isin([1, 2, 3, 4])].reset_index(drop=True)
D["active"] = D.raw_motion > .1
X, y, g = D[ZF].fillna(0).values, D.y.values, D.person.values
MK = [lambda: RandomForestClassifier(200, min_samples_leaf=10, class_weight="balanced", random_state=0, n_jobs=-1),
      lambda: ExtraTreesClassifier(400, min_samples_leaf=5, class_weight="balanced", random_state=0, n_jobs=-1),
      lambda: HistGradientBoostingClassifier(max_iter=400, learning_rate=.05, min_samples_leaf=40, l2_regularization=1.0,
                                             class_weight="balanced", random_state=0)]
ens = lambda Xt, yt, Xs: np.mean([m().fit(Xt, yt).predict_proba(Xs)[:, 1] for m in MK], axis=0)
sp, ca = (D.session == "sp").values, (D.session == "catsa").values
A, B = "Ensemble, WESAD + PhysioNet (current app)", "Ensemble, WESAD + PhysioNet + CATSA"
preds = {A: np.zeros(len(D)), B: np.zeros(len(D))}
for tr, te in GroupKFold(10).split(X, y, g):
    ta = tr[~sp[tr] & ~ca[tr]]; tb = tr[~sp[tr]]
    preds[A][te] = ens(X[ta], y[ta], X[te]); preds[B][te] = ens(X[tb], y[tb], X[te])
    print("fold", flush=True)


def summarize(p):
    out = {}
    for name, sub in (("WESAD", "wesad"), ("PhysioNet stress", "stress"), ("Stress-Predict", "sp"), ("CATSA", "catsa")):
        m = (D.session == sub).values
        a = [roc_auc_score(y[m & (g == q)], p[m & (g == q)]) for q in np.unique(g[m]) if len(set(y[m & (g == q)])) > 1]
        out[f"{name} AUROC"] = float(np.mean(a))
    ex = D.session.isin(["aerobic", "anaerobic"]).values
    out["Exercise false alarms"] = float(((p[ex] >= .5) & ~D.active.values[ex]).mean())
    calm = ((D.session == "wesad") & D.label.isin([3, 4])).values
    out["Relaxing-activity false alarms"] = float(((p[calm] >= .5) & ~D.active.values[calm]).mean())
    return out


res = pd.DataFrame([{"model": k, **summarize(v)} for k, v in preds.items()])
print(res.round(3).T.to_string())
os.makedirs(os.path.join(APP, "data/combined"), exist_ok=True)
res.to_csv(os.path.join(APP, "data/combined/catsa_detection.csv"), index=False)
if "--save" in sys.argv:
    tr = ~sp
    M = joblib.load(os.path.join(APP, "model/watch_models.joblib"))
    wt = np.where(ca[tr], .35, 1.0)  # CATSA down-weighted: full weight costs WESAD 0.07 and doubles calm false alarms
    Xd = pd.DataFrame(X, columns=ZF)[tr]
    M["detect_combined"] = {"model": Ens([m().fit(Xd, y[tr], sample_weight=wt) for m in MK]),
                            "features": ZF, "name": B + " (CATSA weighted 0.35)"}
    for m in M["detect_combined"]["model"].ms:
        if hasattr(m, "n_jobs"): m.n_jobs = 1
    joblib.dump(M, os.path.join(APP, "model/watch_models.joblib"), compress=3)
    json.dump({"best": B}, open(os.path.join(APP, "data/combined/multi_best.json"), "w"))
    print("saved")
