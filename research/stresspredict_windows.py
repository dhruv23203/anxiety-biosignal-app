"""Third dataset: Stress-Predict (Iqbal et al., Sensors 2022; Empatica E4, 35 people, Stroop / interview /
hyperventilation with rests). Produces windows in the same format as the PhysioNet cache.
Usage: python research/stresspredict_windows.py <stress_predict_root> <app_dir> <out_csv> [subject ...]"""
import os, sys, warnings, joblib, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[2])
from watch import extract, personal_z, add_trends, WIN

warnings.filterwarnings("ignore")
ROOT, APP, OUT = sys.argv[1:4]
M = joblib.load(os.path.join(APP, "model/watch_models.joblib"))
F = ["hr", "hr_sd", "rr_sdnn", "hr_slope", "eda_tonic_slope", "eda_phasic_sd", "scr_count", "temp_slope", "motion"]
HRF = ["hr", "hr_sd", "rr_sdnn", "hr_slope"]
lab = pd.read_csv(os.path.join(ROOT, "labels.csv"))


def read(folder, name):
    raw = pd.read_csv(os.path.join(folder, f"{name}.csv"), header=None)
    return float(raw.iloc[0, 0]), float(raw.iloc[1, 0]), raw.iloc[2:].astype(float).values


parts = []
subs = sys.argv[4:] or sorted(d for d in os.listdir(ROOT) if d.startswith("S"))
for sid in subs:
    n = int(sid[1:]); L = lab[lab.Participant == n]
    if L.empty:
        print("no labels", sid); continue
    folder = os.path.join(ROOT, sid)
    try:
        st, fsb, bvp = read(folder, "BVP"); _, fse, eda = read(folder, "EDA")
        _, fst, temp = read(folder, "TEMP"); _, fsa, acc = read(folder, "ACC")
        df = extract(bvp=bvp.ravel(), eda=eda.ravel(), temp=temp.ravel(), acc=acc,
                     fs={"BVP": int(fsb), "EDA": int(fse), "TEMP": int(fst), "ACC": int(fsa)})
    except Exception as e:
        print("fail", sid, e); continue
    sec = L.set_index((L["Time(sec)"] - st).round().astype(int))["Label"]
    y, ok = [], []
    for t in df.t:
        s = sec.reindex(range(int(t), int(t + WIN)))
        y.append(s.mean()); ok.append(s.notna().mean() > .9)
    df["frac"] = y; df = df[np.array(ok)].copy()
    df["y"] = (df.frac > .5).astype(int)
    df = df[(df.frac < .1) | (df.frac > .9)].copy()  # drop windows straddling a transition
    ref = (df.y == 0) & (df.t <= df[df.y == 1].t.min()) if (df.y == 1).any() else df.y == 0
    rel = M["reliability"]
    df["p_reliable"] = rel["model"].predict_proba(df[rel["features"]].fillna(0))[:, 1]
    z = personal_z(df, F, ref)
    bad = df.p_reliable < .5
    for f in F:
        df[f"zg_{f}"] = np.where(bad, 0.0, z[f]) if f in HRF else z[f]
    df["is_ref"] = ref.values
    df = add_trends(df, [f"zg_{f}" for f in F])
    on = []
    yy = df.y.values; tt = df.t.values
    starts = [tt[i] for i in range(1, len(tt)) if yy[i] == 1 and yy[i - 1] == 0]
    df["stress_any"] = df.y
    df["lead"] = [min([o - (t + WIN) for o in starts if o - (t + WIN) > 0], default=np.inf) for t in df.t]
    df["person"], df["session"] = "SP_" + sid, "sp"
    parts.append(df); print("ok", sid, len(df), df.y.mean().round(2), flush=True)
pd.concat(parts, ignore_index=True).to_csv(OUT, index=False)
