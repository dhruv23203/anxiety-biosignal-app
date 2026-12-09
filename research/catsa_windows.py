"""Fourth dataset: CATSA (Mendeley Data g7vbwsxzcy; Empatica E4, 50 people). Each person has four 3-minute
recordings: Baseline (rest) and three cognitive stress tasks (Stroop, Logic, Sudoku). Windows are extracted per
recording, labelled 0 (Baseline) / 1 (task), and z-scored against the first half of the person's Baseline (the second half is the calm class), as in the app.
Usage: python research/catsa_windows.py <CATSA_root> <app_dir> <out_csv>"""
import os, sys, warnings, joblib, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[2])
from watch import extract, personal_z, add_trends

warnings.filterwarnings("ignore")
ROOT, APP, OUT = sys.argv[1:4]
M = joblib.load(os.path.join(APP, "model/watch_models.joblib"))
F = ["hr", "hr_sd", "rr_sdnn", "hr_slope", "eda_tonic_slope", "eda_phasic_sd", "scr_count", "temp_slope", "motion"]
HRF = ["hr", "hr_sd", "rr_sdnn", "hr_slope"]
TASKS = [("Baseline", 0), ("Stroop", 1), ("Logic", 1), ("Sudoku", 1)]
rd = lambda f, n: pd.read_csv(os.path.join(f, f"{n}.csv")).astype(float).values
parts = []
for sid in sorted((d for d in os.listdir(ROOT) if d.startswith("Sub")), key=lambda s: int(s[3:])):
    segs = []
    try:
        for k, (task, lab) in enumerate(TASKS):
            f = os.path.join(ROOT, sid, task)
            d = extract(bvp=rd(f, "BVP").ravel(), eda=rd(f, "EDA").ravel(), temp=rd(f, "TEMP").ravel(),
                        acc=rd(f, "ACC"), fs={"BVP": 64, "EDA": 4, "TEMP": 4, "ACC": 32})
            d["y"], d["task"], d["t"] = lab, task, d.t + k * 1000  # keep recordings apart in time
            segs.append(d)
    except Exception as e:
        print("fail", sid, e); continue
    df = pd.concat(segs, ignore_index=True)
    rel = M["reliability"]
    df["p_reliable"] = rel["model"].predict_proba(df[rel["features"]].fillna(0))[:, 1]
    b = np.flatnonzero(df.task == "Baseline")
    df["is_ref"] = False; df.loc[df.index[b[: len(b) // 2]], "is_ref"] = True  # first half of rest = reference
    df["person"], df["session"] = "CATSA_" + sid, "catsa"
    parts.append(df); print("ok", sid, len(df), flush=True)

# Only ~1 minute of reference per person, so a person's spread is unstable: floor it at the dataset median.
A = pd.concat(parts, ignore_index=True)
floor = A[A.is_ref].groupby("person")[F].std().median()
out = []
for _, df in A.groupby("person", sort=False):
    r = df[df.is_ref]; mu, sd = r[F].mean(), np.maximum(r[F].std().fillna(0), floor)
    z = (df[F] - mu) / sd; bad = df.p_reliable < .5
    for f in F:
        df[f"zg_{f}"] = np.where(bad, 0.0, z[f]) if f in HRF else z[f]
    df = add_trends(df, [f"zg_{f}" for f in F])
    df["stress_any"] = df.y
    out.append(df)
pd.concat(out, ignore_index=True).to_csv(OUT, index=False)
