"""Shared signal processing + feature extraction (same as the research pipeline)."""
import numpy as np, pandas as pd, neurokit2 as nk
from scipy import signal as sps

WIN, STEP = 60.0, 10.0
ECG_FEATS = ["chest_ecg_HR", "chest_ecg_RMSSD", "chest_ecg_SDNN", "chest_ecg_pNN50"]
RESP_FEATS = ["chest_resp_rate", "chest_resp_rate_std", "chest_resp_amp", "chest_resp_amp_std"]


def ecg_beats(x, fs):
    x = nk.ecg_clean(np.asarray(x, float), sampling_rate=fs)
    _, info = nk.ecg_peaks(x, sampling_rate=fs, correct_artifacts=True)
    return np.asarray(info["ECG_R_Peaks"]) / fs


def hrv(bt, t0, t1):
    b = bt[(bt >= t0) & (bt < t1)]
    rr = np.diff(b) * 1000.0
    rr = rr[(rr > 300) & (rr < 2000)]
    if len(rr) < 10:
        return dict.fromkeys(ECG_FEATS, np.nan)
    d = np.diff(rr)
    return {"chest_ecg_HR": 60000 / rr.mean(), "chest_ecg_RMSSD": np.sqrt(np.mean(d ** 2)),
            "chest_ecg_SDNN": rr.std(), "chest_ecg_pNN50": np.mean(np.abs(d) > 50) * 100}


def window_features(ecg, fs_ecg, resp=None, fs_resp=None):
    """60 s windows, 10 s step. Returns a DataFrame with t (window start, s) + features."""
    dur = len(ecg) / fs_ecg
    bt = ecg_beats(ecg, fs_ecg)
    rr_ = ra_ = None
    if resp is not None:
        r = np.asarray(resp, float)
        if fs_resp > 50:
            r = sps.resample_poly(r, 50, int(fs_resp))
            fsr = 50
        else:
            fsr = fs_resp
        sig, _ = nk.rsp_process(r, sampling_rate=fsr)
        rr_, ra_ = sig["RSP_Rate"].values, sig["RSP_Amplitude"].values
    rows = []
    for s in np.arange(0, dur - WIN + 1e-9, STEP):
        e = s + WIN
        row = {"t": s}
        row.update(hrv(bt, s, e))
        if rr_ is not None:
            a, b = int(s * fsr), int(e * fsr)
            row.update({"chest_resp_rate": np.nanmean(rr_[a:b]), "chest_resp_rate_std": np.nanstd(rr_[a:b]),
                        "chest_resp_amp": np.nanmean(ra_[a:b]), "chest_resp_amp_std": np.nanstd(ra_[a:b])})
        rows.append(row)
    return pd.DataFrame(rows), bt


def calibrate(df, feats, calib_seconds):
    cal = df[df.t + WIN <= calib_seconds]
    mu, sd = cal[feats].mean(), cal[feats].std().replace(0, np.nan)
    z = ((df[feats] - mu) / sd).replace([np.inf, -np.inf], np.nan).fillna(0)
    return z


def demo_recording(seed=0):
    """Simulated chest recording: 8 min rest, 2 min anticipation, 8 min stress, 4 min recovery."""
    fs = 250
    parts = [(480, 68, 14, 0.8), (120, 78, 16, 0.7), (480, 96, 20, 0.5), (240, 70, 14, 0.8)]
    ecg, resp = [], []
    rng = np.random.default_rng(seed)
    k = 0
    for d, hr, br, hrv_std in parts:
        for _ in range(d // 30):  # 30 s chunks so heart and breathing rates wander naturally
            k += 1
            ecg.append(nk.ecg_simulate(duration=30, sampling_rate=fs, heart_rate=hr + rng.normal(0, 3),
                                       heart_rate_std=hrv_std * 6, noise=0.02, random_state=seed * 1000 + k))
            resp.append(nk.rsp_simulate(duration=30, sampling_rate=fs,
                                        respiratory_rate=max(8, br + rng.normal(0, 1.5)),
                                        random_state=seed * 1000 + k))
    phases = np.concatenate([np.full(d, n) for (d, *_), n in
                             zip(parts, ["Rest", "Anticipation", "Stress", "Recovery"])])
    return np.concatenate(ecg), np.concatenate(resp), fs, phases
