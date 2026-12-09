"""Calibration, operating point, ablation and feature importance for the final wrist model (LOSO).
Usage: python research/model_card.py <watch_study_out_dir> <app_data_dir>"""
import os, sys, json, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance

SRC, OUT = sys.argv[1], sys.argv[2]
d = pd.read_csv(os.path.join(SRC, "watch_features_z.csv"))
FINAL = ["hr", "hr_sd", "rr_sdnn", "hr_slope", "eda_tonic_slope", "eda_phasic_sd", "scr_count", "temp_slope", "motion"]
groups = {"Heart rate & HRV": ["hr", "hr_sd", "rr_sdnn", "hr_slope"], "Skin conductance": ["eda_tonic_slope", "eda_phasic_sd", "scr_count"],
          "Skin temperature": ["temp_slope"], "Motion": ["motion"]}
h = d[d.label.isin([1, 2]) & ~d.is_ref].assign(y=lambda x: (x.label == 2).astype(int))
rf = lambda: RandomForestClassifier(400, min_samples_leaf=3, class_weight="balanced", random_state=0, n_jobs=-1)


def loso(feats):
    p = pd.Series(np.nan, index=h.index); imp = []
    for s in h.subject.unique():
        tr, te = h[h.subject != s], h[h.subject == s]
        m = rf().fit(tr[feats].fillna(0), tr.y)
        p[te.index] = m.predict_proba(te[feats].fillna(0))[:, 1]
        if feats is ZF:
            r = permutation_importance(m, te[feats].fillna(0), te.y, scoring="roc_auc", n_repeats=5, random_state=0)
            imp.append(r.importances_mean)
    auc = np.mean([roc_auc_score(g.y, p[g.index]) for _, g in h.groupby("subject")])
    return p, auc, imp


ZF = [f"zg_{f}" for f in FINAL]
p, auc, imp = loso(ZF)
pt, pp = calibration_curve(h.y, p, n_bins=10, strategy="quantile")
pd.DataFrame({"predicted": pp, "observed": pt}).to_csv(os.path.join(OUT, "calibration.csv"), index=False)
y = h.y.values; pr = p.values
op = {}
for th in (.3, .4, .5, .6, .7):
    yh = pr >= th
    op[str(th)] = {"sensitivity": float((yh & (y == 1)).sum() / (y == 1).sum()),
                   "specificity": float((~yh & (y == 0)).sum() / (y == 0).sum())}
op["brier"] = float(brier_score_loss(y, pr)); op["auroc"] = float(auc)
json.dump(op, open(os.path.join(OUT, "operating_points.json"), "w"), indent=2)
imp = pd.Series(np.mean(imp, axis=0), index=FINAL).sort_values(ascending=False)
imp.rename("auroc_drop").to_csv(os.path.join(OUT, "importance.csv"))
rows = [{"removed": "nothing (final model)", "AUROC": auc}]
for g, fs in groups.items():
    keep = [f"zg_{f}" for f in FINAL if f not in fs]
    rows.append({"removed": g, "AUROC": loso(keep)[1]})
pd.DataFrame(rows).to_csv(os.path.join(OUT, "ablation.csv"), index=False)
print(op, imp.round(3).to_dict(), pd.DataFrame(rows).round(3).to_string(), sep="\n")
