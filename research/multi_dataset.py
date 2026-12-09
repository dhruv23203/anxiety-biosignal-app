"""Three wrist datasets together: WESAD (15) + PhysioNet wearable stress/exercise (~35 + exercise) + Stress-Predict (34).
Compares model families with person-grouped 10-fold CV (no person in both train and test), keeps the best,
and retrains the watch model and the manual-entry model on all data.
Usage: python research/multi_dataset.py <watch_out_dir> <app_dir>"""
import os, sys, json, warnings, joblib, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.calibration import CalibratedClassifierCV
sys.path.insert(0, sys.argv[2])
from watch import add_trends, WIN

warnings.filterwarnings("ignore")
WS, APP = sys.argv[1:3]
F = ["hr", "hr_sd", "rr_sdnn", "hr_slope", "eda_tonic_slope", "eda_phasic_sd", "scr_count", "temp_slope", "motion"]
ZF = [f"zg_{f}" for f in F] + ["raw_motion"]

W = pd.read_csv(os.path.join(WS, "watch_features_z.csv"))
W = pd.concat([add_trends(g.sort_values("t"), [f"zg_{f}" for f in F]) for _, g in W.groupby("subject")])
W["person"], W["session"] = "WESAD_" + W.subject, "wesad"
W["y"] = (W.label == 2).astype(int)
P = pd.read_csv(os.path.join(WS, "physionet_windows.csv"))
S = pd.read_csv(os.path.join(WS, "stresspredict_windows.csv"))
ALL = pd.concat([W, P, S], ignore_index=True)
ALL = ALL[~ALL.is_ref.astype(bool)].copy()
ALL["raw_motion"] = ALL.motion
D = ALL[(ALL.session != "wesad") | ALL.label.isin([1, 2, 3, 4])].reset_index(drop=True)
D["active"] = D.raw_motion > .1
X, y, g = D[ZF].fillna(0).values, D.y.values, D.person.values
print("people", D.person.nunique(), "windows", len(D), flush=True)

MODELS = {
    "Random forest (previous)": lambda: RandomForestClassifier(200, min_samples_leaf=10, class_weight="balanced", random_state=0, n_jobs=-1),
    "Extra trees": lambda: ExtraTreesClassifier(400, min_samples_leaf=5, class_weight="balanced", random_state=0, n_jobs=-1),
    "Gradient boosting": lambda: HistGradientBoostingClassifier(max_iter=400, learning_rate=.05, max_leaf_nodes=31,
                                                                min_samples_leaf=40, l2_regularization=1.0, class_weight="balanced", random_state=0),
}
gkf = GroupKFold(10)
preds = {}
for name, mk in MODELS.items():
    p = np.zeros(len(D))
    for tr, te in gkf.split(X, y, g):
        p[te] = mk().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    preds[name] = p; print("done", name, flush=True)
preds["Ensemble (RF + ET + GB)"] = np.mean([preds[k] for k in MODELS], axis=0)
# effect of adding the third dataset: train without Stress-Predict, test on WESAD + PhysioNet people
p2 = np.full(len(D), np.nan)
noSP = D.session != "sp"
for tr, te in gkf.split(X, y, g):
    tr = tr[noSP.values[tr]]
    p2[te] = np.mean([MODELS[k]().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1] for k in MODELS], axis=0)
preds["Ensemble without Stress-Predict"] = p2


def summarize(p):
    out = {}
    for name, sub in (("WESAD", "wesad"), ("PhysioNet stress", "stress"), ("Stress-Predict", "sp")):
        m = (D.session == sub).values
        a = [roc_auc_score(D.y[m & (g == q)], p[m & (g == q)]) for q in np.unique(g[m]) if D.y[m & (g == q)].nunique() > 1]
        out[f"{name} AUROC"] = float(np.mean(a))
    ok = D.session != "sp"  # hold-out style pooled over everyone
    per = [roc_auc_score(D.y[g == q], p[g == q]) for q in np.unique(g) if D.y[g == q].nunique() > 1]
    out["All people AUROC"] = float(np.mean(per))
    ex = D.session.isin(["aerobic", "anaerobic"]).values
    out["Exercise false alarms"] = float(((p[ex] >= .5) & ~D.active.values[ex]).mean())
    calm = ((D.session == "wesad") & D.label.isin([3, 4])).values
    out["Relaxing-activity false alarms"] = float(((p[calm] >= .5) & ~D.active.values[calm]).mean())
    return out


res = pd.DataFrame([{"model": k, **summarize(v)} for k, v in preds.items()])
print(res.round(3).to_string(), flush=True)
os.makedirs(os.path.join(APP, "data/combined"), exist_ok=True)
res.to_csv(os.path.join(APP, "data/combined/multi_detection.csv"), index=False)
best = res[res.model.isin(list(MODELS) + ["Ensemble (RF + ET + GB)"])].sort_values("All people AUROC").iloc[-1].model
print("best", best)


class Ens:
    def __init__(self, ms): self.ms = ms
    def predict_proba(self, X): return np.mean([m.predict_proba(X) for m in self.ms], axis=0)


final = (Ens([MODELS[k]().fit(X, y) for k in MODELS]) if best.startswith("Ensemble") else MODELS[best]().fit(X, y))
M = joblib.load(os.path.join(APP, "model/watch_models.joblib"))
M["detect_combined"] = {"model": final, "features": ZF, "name": best}
joblib.dump(M, os.path.join(APP, "model/watch_models.joblib"), compress=3)

# ---------------- manual-entry model on all three datasets
MF = ["hr_delta", "hr_trend", "hrv_ratio", "temp_trend"]
parts = []
for q, gq in ALL.groupby("person") if False else pd.concat([W, P, S]).groupby("person"):
    gq = gq.sort_values("t").copy()
    ref = gq[gq.is_ref.astype(bool) & (gq.p_reliable >= .5)]
    if len(ref) < 3:
        continue
    gq["hr_delta"] = gq.hr - ref.hr.median()
    gq["hr_trend"] = gq.hr - gq.hr.shift(18)
    gq["hrv_ratio"] = gq.rr_sdnn / ref.rr_sdnn.median()
    gq["temp_trend"] = gq.temp - gq.temp.shift(18)
    parts.append(gq)
Q = pd.concat(parts)
ok = (Q.p_reliable >= .5) & (Q.motion <= .1) & Q[MF].notna().all(1) & ~Q.is_ref.astype(bool) & np.isfinite(Q.hrv_ratio)
Q = Q[ok & ((Q.session != "wesad") | Q.label.isin([1, 2, 3, 4]))].reset_index(drop=True)
Q["y"] = np.where(Q.session == "wesad", (Q.label == 2).astype(int), Q.y).astype(int)
XM, yM, gM = Q[MF].values, Q.y.values, Q.person.values
MM = {
    "Random forest (previous)": lambda: CalibratedClassifierCV(RandomForestClassifier(300, min_samples_leaf=10, class_weight="balanced", random_state=0, n_jobs=-1), cv=3, method="isotonic"),
    "Monotonic gradient boosting": lambda: CalibratedClassifierCV(HistGradientBoostingClassifier(
        max_iter=300, learning_rate=.05, min_samples_leaf=60, monotonic_cst=[1, 1, -1, 0], random_state=0), cv=3, method="isotonic"),
}
mres = []
mp = {}
for name, mk in MM.items():
    p = np.zeros(len(Q))
    for tr, te in GroupKFold(10).split(XM, yM, gM):
        p[te] = mk().fit(XM[tr], yM[tr]).predict_proba(XM[te])[:, 1]
    mp[name] = p
    row = {"model": name}
    for dn, sub in (("WESAD", "wesad"), ("PhysioNet stress", "stress"), ("Stress-Predict", "sp")):
        m = (Q.session == sub).values
        a = [roc_auc_score(yM[m & (gM == q)], p[m & (gM == q)]) for q in np.unique(gM[m]) if len(set(yM[m & (gM == q)])) > 1]
        row[f"{dn} AUROC"] = float(np.mean(a))
    a = [roc_auc_score(yM[gM == q], p[gM == q]) for q in np.unique(gM) if len(set(yM[gM == q])) > 1]
    row["All people AUROC"] = float(np.mean(a)); row["people"] = len(a)
    row["Brier"] = float(brier_score_loss(yM, p)); row["PR_AUC"] = float(average_precision_score(yM, p))
    mres.append(row); print(row, flush=True)
mres = pd.DataFrame(mres); mres.to_csv(os.path.join(APP, "data/combined/manual_multi.csv"), index=False)
mbest = mres.sort_values("All people AUROC").iloc[-1].model
old = joblib.load(os.path.join(APP, "model/manual_models.joblib"))
old["models"]["detect"] = MM[mbest]().fit(XM, yM)
old["ranges"] = {f: [float(Q[f].quantile(.01)), float(Q[f].quantile(.99))] for f in MF}
r = mres.set_index("model").loc[mbest]
old["validation"]["detect"] = {"AUROC": float(r["All people AUROC"]), "PR_AUC": float(r.PR_AUC), "Brier": float(r.Brier),
                               "n_people": int(r.people), "windows": int(len(Q)), "model": mbest,
                               "per_dataset": {k: float(r[k]) for k in r.index if k.endswith("AUROC") and not k.startswith("All")}}
joblib.dump(old, os.path.join(APP, "model/manual_models.joblib"), compress=3)
json.dump(old["validation"], open(os.path.join(APP, "data/watch/manual_validation.json"), "w"), indent=2)
print("manual best", mbest)
