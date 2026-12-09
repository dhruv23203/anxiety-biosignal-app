"""Wrist / smartwatch feature extraction with chest-validated noise handling.

Everything here needs ONLY wrist signals. The chest ECG was used offline (WESAD) to
choose and validate these steps:
  * beats from the PPG, then *robust* heart rate: keep only beat intervals within 20%
    of the window median (missed/extra beats from motion are rejected),
  * a beat-quality score (share of beats kept) and a motion score (accelerometer SD),
  * a reliability model, trained against chest-ECG truth, that says how far the
    wrist heart rate can be trusted in each minute.
"""
import numpy as np, pandas as pd, neurokit2 as nk
from scipy import signal as sps

WIN, STEP = 60.0, 10.0
FS = {"BVP": 64, "EDA": 4, "TEMP": 4, "ACC": 32}

HR_FEATS = ["hr", "hr_sd", "rr_sdnn", "hr_slope"]
QUAL_FEATS = ["beat_quality", "motion", "n_beats", "hr_raw_gap"]
EDA_FEATS = ["eda_tonic", "eda_tonic_slope", "eda_phasic_sd", "scr_count"]
TEMP_FEATS = ["temp", "temp_slope"]
MOTION_FEATS = ["motion"]


def _slope(y):
    y = np.asarray(y, float); y = y[np.isfinite(y)]
    return np.polyfit(np.linspace(0, 1, len(y)), y, 1)[0] if len(y) > 3 else np.nan


def beats_from_bvp(bvp, fs=64):
    cl = nk.ppg_clean(np.asarray(bvp, float).ravel(), sampling_rate=fs)
    pk = np.asarray(nk.ppg_findpeaks(cl, sampling_rate=fs)["PPG_Peaks"])
    return pk / fs


def eda_parts(eda, fs=4):
    x = np.asarray(eda, float).ravel()
    if fs >= 4:
        x = nk.signal_filter(x, sampling_rate=fs, highcut=1.0, order=4)
    dec = nk.eda_phasic(x, sampling_rate=fs, method="highpass")
    ph = dec["EDA_Phasic"].values
    try:
        _, info = nk.eda_peaks(ph, sampling_rate=fs, amplitude_min=0.01)
        pk = np.asarray(info["SCR_Peaks"]) / fs
    except Exception:
        pk = np.array([])
    return dec["EDA_Tonic"].values, ph, pk


def extract(bvp=None, eda=None, temp=None, acc=None, hr_series=None, fs=FS, duration=None):
    """Window features from whatever wrist streams are available.
    hr_series: optional (t_seconds, bpm) arrays from a watch that only exports heart rate."""
    if duration is None:
        lens = [len(x) / fs[k] for k, x in (("BVP", bvp), ("EDA", eda), ("TEMP", temp), ("ACC", acc)) if x is not None]
        if hr_series is not None:
            lens.append(float(np.max(hr_series[0])))
        duration = max(lens)
    bt = beats_from_bvp(bvp, fs["BVP"]) if bvp is not None else None
    if eda is not None:
        ton, pha, scr = eda_parts(eda, fs["EDA"])
    if acc is not None:
        a = np.asarray(acc, float)
        a = a / 64.0 if np.nanmax(np.abs(a)) > 8 else a
        mag = np.linalg.norm(a, axis=1) if a.ndim == 2 else a
    rows = []
    for s in np.arange(0, duration - WIN + 1e-9, STEP):
        e = s + WIN
        r = {"t": s}
        if bt is not None:
            b = bt[(bt >= s) & (bt < e)]
            rr = np.diff(b)
            ok_range = (rr > 0.3) & (rr < 1.5)
            if ok_range.sum() > 5:
                med = np.median(rr[ok_range])
                keep = np.abs(rr - med) < 0.2 * med
                good = rr[keep]
                r["hr"] = 60 / np.median(good) if keep.sum() > 3 else np.nan
                r["hr_raw_gap"] = abs(60 / np.mean(rr[ok_range]) - r["hr"]) if keep.sum() > 3 else np.nan
                r["hr_sd"] = np.std(60 / good) if keep.sum() > 3 else np.nan
                r["rr_sdnn"] = np.std(good) * 1000 if keep.sum() > 3 else np.nan
                inst = 60 / good
                r["hr_slope"] = _slope(inst) if keep.sum() > 5 else np.nan
                r["beat_quality"] = keep.mean()
                rrr = rr[ok_range]
                r["hr_naive"] = 60 / np.mean(rrr)
                r["rmssd_naive"] = np.sqrt(np.mean(np.diff(rrr) ** 2)) * 1000
                r["n_beats"] = len(b)
            else:
                r.update(hr_naive=np.nan, rmssd_naive=np.nan, hr=np.nan, hr_raw_gap=np.nan, hr_sd=np.nan, rr_sdnn=np.nan, hr_slope=np.nan,
                         beat_quality=0.0, n_beats=len(b))
        elif hr_series is not None:
            th, hv = hr_series
            m = (th >= s) & (th < e)
            v = np.asarray(hv)[m]
            r["hr"] = np.median(v) if m.sum() > 3 else np.nan
            r["hr_sd"] = np.std(v) if m.sum() > 3 else np.nan
            r["hr_slope"] = _slope(v) if m.sum() > 5 else np.nan
        if eda is not None:
            a_, b_ = int(s * fs["EDA"]), int(e * fs["EDA"])
            r["eda_tonic"] = np.mean(ton[a_:b_]); r["eda_tonic_slope"] = _slope(ton[a_:b_])
            r["eda_phasic_sd"] = np.std(pha[a_:b_]); r["scr_count"] = int(((scr >= s) & (scr < e)).sum())
        if temp is not None:
            x = np.asarray(temp, float).ravel()[int(s * fs["TEMP"]):int(e * fs["TEMP"])]
            r["temp"] = np.mean(x); r["temp_slope"] = _slope(x)
        if acc is not None:
            r["motion"] = np.std(mag[int(s * fs["ACC"]):int(e * fs["ACC"])])
        rows.append(r)
    return pd.DataFrame(rows)


def personal_z(df, feats, ref_mask):
    """Per-person normalisation against that person's own calm reference windows."""
    ref = df.loc[ref_mask, feats]
    mu, sd = ref.mean(), ref.std().replace(0, np.nan)
    return ((df[feats] - mu) / sd).replace([np.inf, -np.inf], np.nan)


def add_trends(df, feats, lags=(6, 18)):
    """Change over the last 1 and 3 minutes (only past data) for onset prediction."""
    out = df.copy()
    for f in feats:
        for L in lags:
            out[f"{f}_d{L}"] = df[f] - df[f].shift(L)
    return out


class Ens:
    """Soft-voting ensemble of fitted classifiers (random forest + extra trees + gradient boosting)."""
    def __init__(self, ms):
        self.ms = ms

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.ms], axis=0)


def context_features(df, feats):
    """Last-minute average (_m6) and 3-minute change (_d18) of each feature, using only past windows."""
    out = df.copy()
    for f in feats:
        out[f"{f}_m6"] = df[f].fillna(0).rolling(6, min_periods=1).mean()
        out[f"{f}_d18"] = df[f] - df[f].shift(18)
    return out
