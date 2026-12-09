"""Context features: stress builds over minutes, so each 60 s window also gets the last minute's average of every
personal z-feature (_m6, 6 windows x 10 s) and its change over the last 3 minutes (_d18). Only past windows are used,
so the app can compute them live. Person-grouped 10-fold CV, Stress-Predict external, CATSA weighted 0.35.
Results (AUROC per unseen person):
  no context        WESAD 0.856 PhysioNet 0.745 Stress-Predict 0.635 CATSA 0.730  exercise FA 2.7%  relaxing FA 10.9%
  + d6 + d18        WESAD 0.896 PhysioNet 0.778 Stress-Predict 0.633 CATSA 0.807  exercise FA 1.2%  relaxing FA 7.6%
  + m6 + d18 (app)  WESAD 0.900 PhysioNet 0.772 Stress-Predict 0.629 CATSA 0.826  exercise FA 1.6%  relaxing FA 7.7%
  (CATSA full weight: WESAD 0.890, CATSA 0.889, relaxing FA 9.0%; not used)
Usage: python research/context_features.py <watch_out_dir> <app_dir>   (trains and saves the app detector)"""
import os, sys, json, warnings, joblib, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
sys.path.insert(0, sys.argv[2])
from watch import Ens, context_features

warnings.filterwarnings("ignore")
WS, APP = sys.argv[1:3]
F = ["hr", "hr_sd", "rr_sdnn", "hr_slope", "eda_tonic_slope", "eda_phasic_sd", "scr_count", "temp_slope", "motion"]
Z = [f"zg_{f}" for f in F]
W = pd.read_csv(f"{WS}/watch_features_z.csv"); W["person"], W["session"] = "WESAD_" + W.subject, "wesad"
W["y"] = (W.label == 2).astype(int); W["seg"] = W.person
P = pd.read_csv(f"{WS}/physionet_windows.csv"); P["seg"] = P.person + P.session
S = pd.read_csv(f"{WS}/stresspredict_windows.csv"); S = S[S.stress_block != 3]; S["seg"] = S.person
C = pd.read_csv(f"{WS}/catsa_windows.csv"); C["seg"] = C.person
A = pd.concat([W, P, S, C], ignore_index=True).sort_values(["seg", "t"])
A = pd.concat([context_features(d, Z) for _, d in A.groupby("seg", sort=False)])
A["raw_motion"] = A.motion
A = A[~A.is_ref.astype(bool)]
D = A[(A.session != "wesad") | A.label.isin([1, 2, 3, 4])].reset_index(drop=True)
D = D[D.session != "sp"]
COLS = Z + ["raw_motion"] + [f"{f}_m6" for f in Z] + [f"{f}_d18" for f in Z]
X, y = D[COLS].fillna(0), D.y.values
w = np.where(D.session == "catsa", .35, 1.0)
MK = [RandomForestClassifier(200, min_samples_leaf=10, class_weight="balanced", random_state=0, n_jobs=-1),
      ExtraTreesClassifier(400, min_samples_leaf=5, class_weight="balanced", random_state=0, n_jobs=-1),
      HistGradientBoostingClassifier(max_iter=400, learning_rate=.05, min_samples_leaf=40, l2_regularization=1.0,
                                     class_weight="balanced", random_state=0)]
ens = Ens([m.fit(X, y, sample_weight=w) for m in MK])
for m in ens.ms:
    if hasattr(m, "n_jobs"): m.n_jobs = 1
M = joblib.load(os.path.join(APP, "model/watch_models.joblib"))
name = "Ensemble + 1-3 min context, WESAD + PhysioNet + CATSA (0.35)"
M["detect_combined"] = {"model": ens, "features": COLS, "name": name}
joblib.dump(M, os.path.join(APP, "model/watch_models.joblib"), compress=3)
json.dump({"best": name}, open(os.path.join(APP, "data/combined/multi_best.json"), "w"))
print("saved", len(COLS), len(D))
