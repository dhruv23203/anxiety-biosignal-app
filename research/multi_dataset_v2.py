"""Follow-up to multi_dataset.py. Stress-Predict's third stress block is a hyperventilation task: a breathing
manipulation that drives heart rate like exercise rather than psychological stress. Here it is dropped, and the
ensemble is compared with and without Stress-Predict in training (person-grouped 10-fold CV).
Usage: python research/multi_dataset_v2.py <watch_out_dir> <app_dir>"""
import os, sys, json, warnings, joblib, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
sys.path.insert(0, sys.argv[2])
from watch import add_trends, Ens

warnings.filterwarnings("ignore")
WS, APP = sys.argv[1:3]
F = ["hr", "hr_sd", "rr_sdnn", "hr_slope", "eda_tonic_slope", "eda_phasic_sd", "scr_count", "temp_slope", "motion"]
ZF = [f"zg_{f}" for f in F] + ["raw_motion"]
W = pd.read_csv(os.path.join(WS, "watch_features_z.csv"))
W["person"], W["session"] = "WESAD_" + W.subject, "wesad"
W["y"] = (W.label == 2).astype(int)
P = pd.read_csv(os.path.join(WS, "physionet_windows.csv"))
S = pd.read_csv(os.path.join(WS, "stresspredict_windows.csv"))
S = S[S.stress_block != 3]
ALL = pd.concat([W, P, S], ignore_index=True)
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
sp = (D.session == "sp").values
preds = {"Ensemble, WESAD + PhysioNet (Stress-Predict = external test)": np.zeros(len(D)),
         "Ensemble, all 3 datasets (no hyperventilation)": np.zeros(len(D))}
for tr, te in GroupKFold(10).split(X, y, g):
    t1 = tr[~sp[tr]]
    preds["Ensemble, WESAD + PhysioNet (Stress-Predict = external test)"][te] = ens(X[t1], y[t1], X[te])
    preds["Ensemble, all 3 datasets (no hyperventilation)"][te] = ens(X[tr], y[tr], X[te])
    print("fold", flush=True)


def summarize(p):
    out = {}
    for name, sub in (("WESAD", "wesad"), ("PhysioNet stress", "stress"), ("Stress-Predict", "sp")):
        m = (D.session == sub).values
        a = [roc_auc_score(y[m & (g == q)], p[m & (g == q)]) for q in np.unique(g[m]) if len(set(y[m & (g == q)])) > 1]
        out[f"{name} AUROC"] = float(np.mean(a))
    a = [roc_auc_score(y[g == q], p[g == q]) for q in np.unique(g) if len(set(y[g == q])) > 1]
    out["All people AUROC"] = float(np.mean(a))
    ex = D.session.isin(["aerobic", "anaerobic"]).values
    out["Exercise false alarms"] = float(((p[ex] >= .5) & ~D.active.values[ex]).mean())
    calm = ((D.session == "wesad") & D.label.isin([3, 4])).values
    out["Relaxing-activity false alarms"] = float(((p[calm] >= .5) & ~D.active.values[calm]).mean())
    return out


res = pd.DataFrame([{"model": k, **summarize(v)} for k, v in preds.items()])
prev = pd.read_csv(os.path.join(APP, "data/combined/multi_detection.csv"))
prev = prev[prev.model != "Ensemble without Stress-Predict"]
prev["model"] = prev.model + ", all 3 datasets (with hyperventilation)"
res = pd.concat([prev, res], ignore_index=True)
print(res.round(3).to_string())
res.to_csv(os.path.join(APP, "data/combined/multi_detection.csv"), index=False)
r = res.iloc[-2:].copy()
r["score"] = r[["WESAD AUROC", "PhysioNet stress AUROC", "Stress-Predict AUROC"]].mean(1) - r["Exercise false alarms"]
best = r.sort_values("score").iloc[-1].model
print("best", best)
tr = ~sp if best.startswith("Ensemble, WESAD + PhysioNet") else np.ones(len(D), bool)


Xf = pd.DataFrame(X, columns=ZF)
M = joblib.load(os.path.join(APP, "model/watch_models.joblib"))
M["detect_combined"] = {"model": Ens([m().fit(Xf[tr], y[tr]) for m in MK]), "features": ZF, "name": best}
joblib.dump(M, os.path.join(APP, "model/watch_models.joblib"), compress=3)
json.dump({"best": best}, open(os.path.join(APP, "data/combined/multi_best.json"), "w"))
