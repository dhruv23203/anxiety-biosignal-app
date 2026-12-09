"""Run the trained wrist-only models on a person's watch data."""
import io, zipfile, joblib, numpy as np, pandas as pd
from watch import extract, personal_z, add_trends, context_features, WIN, EDA_FEATS, TEMP_FEATS

HRF = ["hr", "hr_sd", "rr_sdnn", "hr_slope"]


def read_e4_csv(buf):
    raw = pd.read_csv(buf, header=None)
    start, fs = float(raw.iloc[0, 0]), float(raw.iloc[1, 0])
    return start, fs, raw.iloc[2:].astype(float).values


def load_e4(files):
    """files: dict name -> bytes (BVP.csv, EDA.csv, TEMP.csv, ACC.csv; any subset with BVP or HR)."""
    out, fs, start = {}, {}, None
    for key in ("BVP", "EDA", "TEMP", "ACC"):
        if f"{key}.csv" in files:
            st, f, v = read_e4_csv(io.BytesIO(files[f"{key}.csv"]))
            out[key] = v if key == "ACC" else v.ravel()
            fs[key] = int(round(f))
            start = st if start is None else min(start, st)
    return out, fs, start


def load_upload(uploaded):
    """Accepts an E4 export .zip, individual E4 csv files, or one generic smartwatch CSV."""
    files = {}
    for u in uploaded:
        b = u.getvalue()
        if u.name.lower().endswith(".zip"):
            z = zipfile.ZipFile(io.BytesIO(b))
            for n in z.namelist():
                files[n.split("/")[-1].upper().replace(".CSV", ".csv")] = z.read(n)
        else:
            files[u.name.split("/")[-1].upper().replace(".CSV", ".csv")] = b
    if any(k in files for k in ("BVP.csv", "EDA.csv")):
        s, fs, start = load_e4(files)
        return {"kind": "e4", "streams": s, "fs": fs, "start": start}
    # generic CSV: time + heart_rate (+ eda, temp, acc_x/y/z or motion)
    name = next(iter(files))
    df = pd.read_csv(io.BytesIO(files[name]))
    df.columns = [c.strip().lower() for c in df.columns]
    tcol = next((c for c in df.columns if c in ("time", "time_s", "seconds", "timestamp", "t")), None)
    t = pd.to_numeric(df[tcol], errors="coerce").values if tcol else np.arange(len(df), dtype=float)
    if tcol == "timestamp" and np.nanmedian(np.diff(t)) > 100:  # milliseconds
        t = t / 1000
    t = t - np.nanmin(t)
    hcol = next(c for c in df.columns if c in ("heart_rate", "hr", "bpm", "heartrate"))
    g = {"kind": "generic", "hr": (t, df[hcol].astype(float).values), "t": t, "df": df}
    return g


def run(data, models, ref_mode="auto", ref_minutes=5):
    if data["kind"] == "e4":
        s, fs = data["streams"], data["fs"]
        full = {"BVP": 64, "EDA": 4, "TEMP": 4, "ACC": 32}
        full.update(fs)
        df = extract(bvp=s.get("BVP"), eda=s.get("EDA"), temp=s.get("TEMP"), acc=s.get("ACC"), fs=full)
    else:
        g = data["df"]; t = data["t"]
        eda = temp = acc = None
        fs = {"BVP": 64, "EDA": 1, "TEMP": 1, "ACC": 1}
        grid = np.arange(0, t.max(), 1.0)
        interp = lambda c: np.interp(grid, t, pd.to_numeric(g[c], errors="coerce").ffill().bfill().values)
        if "eda" in g: eda = interp("eda")
        if "temp" in g or "skin_temp" in g: temp = interp("temp" if "temp" in g else "skin_temp")
        if all(c in g for c in ("acc_x", "acc_y", "acc_z")):
            acc = np.column_stack([interp("acc_x"), interp("acc_y"), interp("acc_z")])
        elif "motion" in g:
            acc = interp("motion")
        df = extract(hr_series=data["hr"], eda=eda, temp=temp, acc=acc, fs=fs, duration=float(t.max()))
    has_eda, has_temp = "eda_tonic" in df, "temp" in df
    group = "full" if (has_eda and has_temp) else ("no_eda" if has_temp else "hr_motion")
    for c in HRF + ["motion"] + EDA_FEATS + TEMP_FEATS:
        if c not in df:
            df[c] = np.nan
    # reliability (trained against chest ECG truth)
    rel = models["reliability"]
    if "beat_quality" in df:
        df["p_reliable"] = rel["model"].predict_proba(df[rel["features"]].fillna(0))[:, 1]
    else:
        df["p_reliable"] = np.where(df.motion.fillna(0) < .1, .8, .3)
    # personal reference: calmest stretch (auto) or first N minutes
    nref = int(ref_minutes * 60 / 10)
    if ref_mode == "auto":
        score = (df.motion.rank(pct=True).fillna(.5) + df.hr.rank(pct=True).fillna(.5)
                 + (1 - df.p_reliable)).rolling(nref, min_periods=nref // 2).mean()
        end = int(score.idxmin()) if score.notna().any() else nref
        ref = (df.index > end - nref) & (df.index <= end)
    else:
        ref = df.t + WIN <= ref_minutes * 60
    df["is_ref"] = ref
    feats = HRF + ["motion"] + EDA_FEATS + TEMP_FEATS
    z = personal_z(df, feats, ref & (df.p_reliable >= .5) if (ref & (df.p_reliable >= .5)).sum() > 5 else ref)
    bad = df.p_reliable < .5
    for f in feats:
        df[f"zg_{f}"] = np.where(bad & np.isin(f, HRF), 0.0, z[f]) if f in HRF else z[f]
    zf_all = [f"zg_{f}" for f in feats]
    df = add_trends(df, zf_all)
    df = context_features(df, [f"zg_{f}" for f in HRF + ["motion"] + ["eda_tonic_slope", "eda_phasic_sd", "scr_count", "temp_slope"] if f"zg_{f}" in df])
    df["raw_motion"] = df.motion
    if group == "full" and "detect_combined" in models:  # final model: trained on WESAD + PhysioNet incl. exercise
        # onset: the WESAD-trained model validated best (H2); combined-data onset did not generalise
        det, ons = models["detect_combined"], models["onset_full"]
    else:
        det, ons = models[f"detect_{group}"], models[f"onset_{group}"]
    df["p_stress"] = det["model"].predict_proba(df[det["features"]].fillna(0))[:, 1]
    df["p_onset"] = ons["model"].predict_proba(df[ons["features"]].fillna(0))[:, 1]
    df["p_stress_s"] = df.p_stress.rolling(3, min_periods=1, center=True).mean()
    df["p_onset_s"] = df.p_onset.rolling(3, min_periods=1).mean()
    # physical activity raises heart rate for non-stress reasons: those minutes are not scored
    df["active"] = df.motion.fillna(0) > 0.1
    df.loc[df.active, ["p_stress", "p_onset"]] = np.nan
    df["p_stress_s"] = df.p_stress.rolling(3, min_periods=1, center=True).mean()
    df["p_onset_s"] = df.p_onset.rolling(3, min_periods=1).mean()
    df["minute"] = (df.t + WIN) / 60
    return df, group
