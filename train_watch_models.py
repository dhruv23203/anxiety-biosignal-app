"""Fit the app's wrist-only models and the held-out replays (run after research/watch_study.py).
Usage: python train_watch_models.py <watch_study_out_dir>"""
import os, sys, joblib, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from watch import WIN, EDA_FEATS, TEMP_FEATS, add_trends

SRC = sys.argv[1]
d = pd.read_csv(os.path.join(SRC, "watch_features_z.csv"))
QF = ["beat_quality", "motion", "n_beats", "hr_raw_gap", "hr_sd"]
HRF = ["hr", "hr_sd", "rr_sdnn", "hr_slope"]
# drift-robust: no absolute EDA/temperature levels (they drift over a day and caused false alarms)
GROUPS = {"full": HRF + ["eda_tonic_slope", "eda_phasic_sd", "scr_count", "temp_slope", "motion"],
          "no_eda": HRF + ["temp_slope", "motion"],
          "hr_motion": HRF + ["motion"]}


def rf():
    return RandomForestClassifier(400, min_samples_leaf=3, class_weight="balanced", random_state=0, n_jobs=-1)


ALL = sorted(set(sum(GROUPS.values(), [])))
d = pd.concat([add_trends(g.sort_values("t"), [f"zg_{f}" for f in ALL]) for _, g in d.groupby("subject")])
d["t_end"] = d.t + WIN
d["lead"] = d.onset - d.t_end
det = d[d.label.isin([1, 2]) & ~d.is_ref].assign(y=lambda x: (x.label == 2).astype(int))
ons = d[(d.stress_any == 0) & ~d.is_ref].assign(y=lambda x: ((x.lead > 0) & (x.lead <= 300)).astype(int))

models = {"reliability": {"model": RandomForestClassifier(300, min_samples_leaf=5, random_state=0, n_jobs=-1)
                          .fit(d.dropna(subset=["chest_hr"]).pipe(lambda x: x[x.label.isin([1, 2])])[QF].fillna(0),
                               d.dropna(subset=["chest_hr"]).pipe(lambda x: x[x.label.isin([1, 2])])
                               .pipe(lambda x: ((x.hr - x.chest_hr).abs() < 5).astype(int))),
                          "features": QF}}
for gname, feats in GROUPS.items():
    zf = [f"zg_{f}" for f in feats]
    tf = zf + [f"{f}_d{L}" for f in zf for L in (6, 18)]
    models[f"detect_{gname}"] = {"model": rf().fit(det[zf].fillna(0), det.y), "features": zf}
    models[f"onset_{gname}"] = {"model": rf().fit(ons[tf].fillna(0), ons.y), "features": tf}
joblib.dump(models, "model/watch_models.joblib", compress=3)

# held-out replays: every window of every person scored by models that never saw that person
zf = [f"zg_{f}" for f in GROUPS["full"]]
tf = zf + [f"{f}_d{L}" for f in zf for L in (6, 18)]
d["p_stress"], d["p_onset"] = np.nan, np.nan
for s in d.subject.unique():
    a = rf().fit(det[det.subject != s][zf].fillna(0), det[det.subject != s].y)
    b = rf().fit(ons[ons.subject != s][tf].fillna(0), ons[ons.subject != s].y)
    idx = d.subject == s
    d.loc[idx, "p_stress"] = a.predict_proba(d.loc[idx, zf].fillna(0))[:, 1]
    d.loc[idx, "p_onset"] = b.predict_proba(d.loc[idx, tf].fillna(0))[:, 1]
d.loc[d.stress_any == 1, "p_onset"] = np.nan
cols = ["subject", "t", "label", "onset", "hr", "hr_naive", "chest_hr", "eda_tonic", "temp", "motion",
        "p_reliable", "p_stress", "p_onset"]
d[cols].round(4).to_csv("data/replays.csv", index=False)
print("saved", {k: len(v["features"]) for k, v in models.items()})
