"""Model on values a person can read off a watch and type in:
resting HR, current HR, HR 3 min ago, current HRV and resting HRV (ms), skin temperature
now and 3 min ago, and whether they are moving. Validated leave-one-subject-out.
Usage: python research/manual_model.py <watch_study_out_dir> <app_dir>"""
import os, sys, json, joblib, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

SRC, APP = sys.argv[1], sys.argv[2]
d = pd.read_csv(os.path.join(SRC, "watch_features_z.csv"))
parts = []
for s, g in d.groupby("subject"):
    g = g.sort_values("t").copy()
    ref = g[g.is_ref & (g.p_reliable >= .5)]
    hr0, sd0 = ref.hr.median(), ref.rr_sdnn.median()
    g["hr_delta"] = g.hr - hr0
    g["hr_trend"] = g.hr - g.hr.shift(18)
    g["hrv_ratio"] = g.rr_sdnn / sd0
    g["temp_trend"] = g.temp - g.temp.shift(18)
    parts.append(g)
d = pd.concat(parts)
F = ["hr_delta", "hr_trend", "hrv_ratio", "temp_trend"]
ok = (d.p_reliable >= .5) & (d.motion <= .1) & d[F].notna().all(1) & ~d.is_ref
det = d[ok & d.label.isin([1, 2])].assign(y=lambda x: (x.label == 2).astype(int))
lead = d.onset - (d.t + 60)
ons = d[ok & (d.stress_any == 0)].assign(y=lambda x: ((lead[x.index] > 0) & (lead[x.index] <= 300)).astype(int))


def mk():
    return CalibratedClassifierCV(RandomForestClassifier(300, min_samples_leaf=10, class_weight="balanced",
                                                         random_state=0, n_jobs=-1), cv=3, method="isotonic")


res = {}
for name, data in (("detect", det), ("onset", ons)):
    a, pr, br = [], [], []
    for s in data.subject.unique():
        tr, te = data[data.subject != s], data[data.subject == s]
        if te.y.nunique() < 2:
            continue
        p = mk().fit(tr[F], tr.y).predict_proba(te[F])[:, 1]
        a.append(roc_auc_score(te.y, p)); pr.append(average_precision_score(te.y, p)); br.append(brier_score_loss(te.y, p))
    res[name] = {"AUROC": float(np.mean(a)), "PR_AUC": float(np.mean(pr)), "Brier": float(np.mean(br)),
                 "n_people": len(a), "windows": int(len(data))}
print(json.dumps(res, indent=1))
models = {k: mk().fit(v[F], v.y) for k, v in (("detect", det), ("onset", ons))}
ranges = {f: [float(det[f].quantile(.01)), float(det[f].quantile(.99))] for f in F}
joblib.dump({"models": models, "features": F, "ranges": ranges, "validation": res},
            os.path.join(APP, "model/manual_models.joblib"), compress=3)
json.dump(res, open(os.path.join(APP, "data/watch/manual_validation.json"), "w"), indent=2)
