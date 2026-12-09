"""Step 2: WESAD wrist vs chest stress detection (baseline vs TSST stress).

Usage: python analysis.py <npz_dir> <out_dir>

Pipeline
  1. Signal processing per block (NeuroKit2): ECG/BVP beats, respiration, EDA tonic/phasic.
  2. 60 s windows, 10 s step. Features per window for wrist and chest.
  3. Noise check: heart rate from chest ECG vs wrist BVP, per window.
  4. Personal calibration: z-score each subject with the first 5 min of their own
     baseline; those calibration windows are then dropped from evaluation.
  5. Leave-One-Subject-Out with logistic regression and random forest on
     wrist / chest / chest ECG+resp / wrist+chest features.
  6. Per-subject AUROC, PR-AUC, balanced accuracy; Wilcoxon chest vs wrist.
"""
import os, sys, glob, json, warnings
import numpy as np, pandas as pd
import neurokit2 as nk
from scipy import signal as sps, stats
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
WIN, STEP, CALIB_S = 60.0, 10.0, 300.0
FS_C = 700
FS_W = {"BVP": 64, "EDA": 4, "TEMP": 4, "ACC": 32}
RNG = np.random.default_rng(0)


# ---------------------------------------------------------------- signal helpers
def beat_times_ecg(x, fs):
    x = nk.ecg_clean(x, sampling_rate=fs)
    _, info = nk.ecg_peaks(x, sampling_rate=fs, correct_artifacts=True)
    return np.asarray(info["ECG_R_Peaks"]) / fs


def beat_times_ppg(x, fs):
    x = nk.ppg_clean(x, sampling_rate=fs)
    info = nk.ppg_findpeaks(x, sampling_rate=fs)
    return np.asarray(info["PPG_Peaks"]) / fs


def hrv_feats(bt, t0, t1, prefix):
    b = bt[(bt >= t0) & (bt < t1)]
    rr = np.diff(b) * 1000.0
    ok = (rr > 300) & (rr < 2000)
    raw_n = len(rr)
    rr = rr[ok]
    f = {f"{prefix}_HR": np.nan, f"{prefix}_RMSSD": np.nan, f"{prefix}_SDNN": np.nan,
         f"{prefix}_pNN50": np.nan}
    if len(rr) >= 10:
        d = np.diff(rr)
        f.update({f"{prefix}_HR": 60000.0 / rr.mean(), f"{prefix}_RMSSD": np.sqrt(np.mean(d ** 2)),
                  f"{prefix}_SDNN": rr.std(), f"{prefix}_pNN50": np.mean(np.abs(d) > 50) * 100})
    f[f"{prefix}_badbeat_frac"] = 1 - ok.mean() if raw_n else 1.0
    return f


def eda_decompose(x, fs):
    if fs > 8:  # chest EDA: downsample to 8 Hz first
        x = sps.resample_poly(x, 8, fs)
        fs = 8
    x = nk.signal_filter(x, sampling_rate=fs, lowcut=None, highcut=1.0, order=4) if fs >= 4 else x
    dec = nk.eda_phasic(x, sampling_rate=fs, method="highpass")
    phasic = dec["EDA_Phasic"].values
    tonic = dec["EDA_Tonic"].values
    try:
        _, info = nk.eda_peaks(phasic, sampling_rate=fs, amplitude_min=0.01)
        peaks = np.asarray(info["SCR_Peaks"]) / fs
    except Exception:
        peaks = np.array([])
    return tonic, phasic, peaks, fs


def slope(y):
    y = y[np.isfinite(y)]
    if len(y) < 3:
        return np.nan
    return np.polyfit(np.arange(len(y)) / len(y), y, 1)[0]


# ---------------------------------------------------------------- per subject
def process_subject(path):
    z = np.load(path)
    sid = os.path.basename(path)[:-4]
    rows = []
    for c in (1, 2):
        if f"c{c}_t" not in z:
            continue
        t0, t1 = z[f"c{c}_t"]
        dur = t1 - t0
        # chest
        ecg_bt = beat_times_ecg(z[f"c{c}_chest_ECG"], FS_C)
        resp = z[f"c{c}_chest_Resp"]
        resp_ds = sps.resample_poly(resp, 1, 14)  # 50 Hz
        rsp, _ = nk.rsp_process(resp_ds, sampling_rate=50)
        rsp_rate, rsp_amp = rsp["RSP_Rate"].values, rsp["RSP_Amplitude"].values
        c_ton, c_pha, c_pk, c_efs = eda_decompose(z[f"c{c}_chest_EDA"], FS_C)
        c_temp = z[f"c{c}_chest_Temp"]
        c_acc = np.linalg.norm(z[f"c{c}_chest_ACC"], axis=1)
        # wrist
        bvp_bt = beat_times_ppg(z[f"c{c}_wrist_BVP"].ravel(), FS_W["BVP"])
        w_ton, w_pha, w_pk, w_efs = eda_decompose(z[f"c{c}_wrist_EDA"].ravel(), FS_W["EDA"])
        w_temp = z[f"c{c}_wrist_TEMP"].ravel()
        w_acc = np.linalg.norm(z[f"c{c}_wrist_ACC"], axis=1) / 64.0  # E4 units: 1/64 g

        for s in np.arange(0, dur - WIN + 1e-9, STEP):
            e = s + WIN
            r = {"subject": sid, "label": int(c == 2), "t_in_block": s}
            r.update(hrv_feats(ecg_bt, s, e, "chest_ecg"))
            r.update(hrv_feats(bvp_bt, s, e, "wrist_bvp"))
            a, b = int(s * 50), int(e * 50)
            r["chest_resp_rate"] = np.nanmean(rsp_rate[a:b])
            r["chest_resp_rate_std"] = np.nanstd(rsp_rate[a:b])
            r["chest_resp_amp"] = np.nanmean(rsp_amp[a:b])
            r["chest_resp_amp_std"] = np.nanstd(rsp_amp[a:b])
            for pre, ton, pha, pk, fs in (("chest_eda", c_ton, c_pha, c_pk, c_efs),
                                          ("wrist_eda", w_ton, w_pha, w_pk, w_efs)):
                a, b = int(s * fs), int(e * fs)
                r[f"{pre}_tonic_mean"] = np.mean(ton[a:b])
                r[f"{pre}_tonic_slope"] = slope(ton[a:b])
                r[f"{pre}_phasic_std"] = np.std(pha[a:b])
                r[f"{pre}_scr_count"] = np.sum((pk >= s) & (pk < e))
            for pre, x, fs in (("chest_temp", c_temp, FS_C), ("wrist_temp", w_temp, FS_W["TEMP"])):
                a, b = int(s * fs), int(e * fs)
                r[f"{pre}_mean"] = np.mean(x[a:b])
                r[f"{pre}_slope"] = slope(x[a:b][:: max(1, fs // 4)])
            for pre, x, fs in (("chest_acc", c_acc, FS_C), ("wrist_acc", w_acc, FS_W["ACC"])):
                a, b = int(s * fs), int(e * fs)
                r[f"{pre}_std"] = np.std(x[a:b])
            rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- feature sets
def feature_sets(cols):
    chest = [c for c in cols if c.startswith("chest_") and not c.endswith("badbeat_frac")]
    wrist = [c for c in cols if c.startswith("wrist_") and not c.endswith("badbeat_frac")]
    ecg_resp = [c for c in chest if c.startswith("chest_ecg") or c.startswith("chest_resp")]
    sets = {"Wrist (E4)": wrist, "Chest ECG + resp": ecg_resp,
            "Chest (all)": chest, "Wrist + chest": wrist + chest,
            # same physiology, different sensor: the fair test of sensor noise
            "Wrist HRV (PPG)": [c for c in wrist if c.startswith("wrist_bvp")],
            "Chest HRV (ECG)": [c for c in chest if c.startswith("chest_ecg")],
            # confound checks: does movement or slow drift alone separate the classes?
            "Wrist motion only": [c for c in wrist if c.startswith("wrist_acc")],
            "Wrist EDA + temp": [c for c in wrist if c.startswith(("wrist_eda", "wrist_temp"))]}
    return sets


def calibrate(df, feats):
    """z-score each subject with the first CALIB_S seconds of their baseline,
    then drop those calibration windows."""
    out = []
    for sid, g in df.groupby("subject"):
        cal = g[(g.label == 0) & (g.t_in_block + WIN <= CALIB_S)]
        mu, sd = cal[feats].mean(), cal[feats].std().replace(0, np.nan)
        g = g.copy()
        g[feats] = ((g[feats] - mu) / sd).replace([np.inf, -np.inf], np.nan)
        out.append(g.drop(cal.index))
    return pd.concat(out)


def models():
    return {
        "LogReg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5,
                                                                      class_weight="balanced")),
        "RandomForest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                               class_weight="balanced", n_jobs=-1, random_state=0),
    }


def loso(df, feats, model_name):
    res = []
    subs = sorted(df.subject.unique())
    for s in subs:
        tr, te = df[df.subject != s], df[df.subject == s]
        Xtr, Xte = tr[feats], te[feats]
        med = Xtr.median()
        Xtr, Xte = Xtr.fillna(med).fillna(0), Xte.fillna(med).fillna(0)
        m = models()[model_name]
        m.fit(Xtr.values, tr.label.values)
        p = m.predict_proba(Xte.values)[:, 1]
        y = te.label.values
        res.append({"subject": s, "AUROC": roc_auc_score(y, p), "PR_AUC": average_precision_score(y, p),
                    "BalAcc": balanced_accuracy_score(y, p >= 0.5), "n_windows": len(y),
                    "stress_frac": y.mean()})
    return pd.DataFrame(res)


def boot_ci(x, n=5000):
    x = np.asarray(x)
    m = RNG.choice(x, (n, len(x))).mean(1)
    return np.percentile(m, [2.5, 97.5])


# ---------------------------------------------------------------- main
def main(src, out):
    os.makedirs(out, exist_ok=True)
    feat_path = os.path.join(out, "features.csv")
    if os.path.exists(feat_path):
        df = pd.read_csv(feat_path)
    else:
        parts = []
        for p in sorted(glob.glob(os.path.join(src, "S*.npz")), key=lambda q: int(os.path.basename(q)[1:-4])):
            print("processing", p, flush=True)
            parts.append(process_subject(p))
        df = pd.concat(parts, ignore_index=True)
        df.to_csv(feat_path, index=False)
    summary = {"n_subjects": int(df.subject.nunique()), "n_windows": int(len(df)),
               "windows_per_class": df.label.value_counts().to_dict()}

    # ---- noise check: wrist vs chest heart rate
    d = df.dropna(subset=["chest_ecg_HR", "wrist_bvp_HR"]).copy()
    d["abs_err"] = (d.wrist_bvp_HR - d.chest_ecg_HR).abs()
    noise = d.groupby("label").agg(MAE_bpm=("abs_err", "mean"), median_err=("abs_err", "median"),
                                   share_err_gt10=("abs_err", lambda v: (v > 10).mean()),
                                   wrist_motion=("wrist_acc_std", "mean"),
                                   chest_badbeats=("chest_ecg_badbeat_frac", "mean"),
                                   wrist_badbeats=("wrist_bvp_badbeat_frac", "mean"))
    noise.index = noise.index.map({0: "Baseline", 1: "Stress"})
    noise.to_csv(os.path.join(out, "noise_check.csv"))
    per_sub_noise = d.groupby(["subject", "label"]).abs_err.mean().unstack()
    per_sub_noise.columns = ["Baseline", "Stress"]
    per_sub_noise.to_csv(os.path.join(out, "noise_check_per_subject.csv"))
    summary["noise"] = noise.round(3).to_dict(orient="index")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for lab, col, name in ((0, "#4C78A8", "Baseline"), (1, "#E45756", "Stress")):
        q = d[d.label == lab]
        ax[0].scatter(q.chest_ecg_HR, q.wrist_bvp_HR, s=6, alpha=.35, c=col, label=name)
    lim = [40, 140]
    ax[0].plot(lim, lim, "k--", lw=1)
    ax[0].set(xlim=lim, ylim=lim, xlabel="Heart rate from chest ECG (bpm)",
              ylabel="Heart rate from wrist PPG (bpm)", title="Same windows, two sensors")
    ax[0].legend(frameon=False)
    ps = per_sub_noise.sort_values("Stress")
    y = np.arange(len(ps))
    ax[1].hlines(y, ps.Baseline, ps.Stress, color="#bbb")
    ax[1].scatter(ps.Baseline, y, c="#4C78A8", label="Baseline", zorder=3)
    ax[1].scatter(ps.Stress, y, c="#E45756", label="Stress", zorder=3)
    ax[1].set(yticks=y, yticklabels=ps.index, xlabel="Mean |wrist HR - chest HR| (bpm)",
              title="Wrist heart-rate error per subject")
    ax[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig1_noise_wrist_vs_chest.png"), dpi=160)
    plt.close(fig)

    # ---- classification
    fs = feature_sets([c for c in df.columns if c.startswith(("chest_", "wrist_"))])
    allf = sorted(set(sum(fs.values(), [])))
    variants = {"calibrated": calibrate(df, allf), "raw": df}
    rows, per = [], []
    for norm, data in variants.items():
        for fsn, feats in fs.items():
            for mn in ("LogReg", "RandomForest"):
                r = loso(data, feats, mn)
                r["features"], r["model"], r["normalisation"] = fsn, mn, norm
                per.append(r)
                lo, hi = boot_ci(r.AUROC)
                rows.append({"normalisation": norm, "features": fsn, "model": mn,
                             "AUROC": r.AUROC.mean(), "AUROC_CI_low": lo, "AUROC_CI_high": hi,
                             "PR_AUC": r.PR_AUC.mean(), "BalAcc": r.BalAcc.mean(),
                             "worst_subject_AUROC": r.AUROC.min()})
                print(norm, fsn, mn, round(r.AUROC.mean(), 3), flush=True)
    res = pd.DataFrame(rows)
    per = pd.concat(per, ignore_index=True)
    res.to_csv(os.path.join(out, "results_summary.csv"), index=False)
    per.to_csv(os.path.join(out, "results_per_subject.csv"), index=False)

    # ---- stats: chest vs wrist (same model, same normalisation)
    tests = []
    for norm in variants:
        for mn in ("LogReg", "RandomForest"):
            q = per[(per.normalisation == norm) & (per.model == mn)].pivot(index="subject", columns="features",
                                                                          values="AUROC")
            for a, b in (("Chest ECG + resp", "Wrist (E4)"), ("Chest (all)", "Wrist (E4)"),
                         ("Wrist + chest", "Wrist (E4)"), ("Chest HRV (ECG)", "Wrist HRV (PPG)")):
                diff = q[a] - q[b]
                try:
                    p = stats.wilcoxon(q[a], q[b]).pvalue
                except ValueError:
                    p = np.nan
                tests.append({"normalisation": norm, "model": mn, "comparison": f"{a} vs {b}",
                              "mean_AUROC_diff": diff.mean(), "subjects_better": int((diff > 0).sum()),
                              "subjects_worse": int((diff < 0).sum()), "wilcoxon_p": p})
    tests = pd.DataFrame(tests)
    tests.to_csv(os.path.join(out, "stats_chest_vs_wrist.csv"), index=False)
    summary["results"] = res.round(3).to_dict(orient="records")
    summary["tests"] = tests.round(4).to_dict(orient="records")

    # ---- figure 2: per-subject AUROC, calibrated, logistic regression + RF
    order = ["Wrist HRV (PPG)", "Chest HRV (ECG)", "Wrist motion only", "Wrist (E4)", "Chest (all)",
             "Wrist + chest"]
    colors = ["#E45756", "#4C78A8", "#9D9D9D", "#E45756", "#4C78A8", "#B279A2"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    for ax, mn in zip(axes, ("LogReg", "RandomForest")):
        q = per[(per.normalisation == "calibrated") & (per.model == mn)]
        for i, (fsn, col) in enumerate(zip(order, colors)):
            v = q[q.features == fsn].AUROC.values
            ax.scatter(np.full(len(v), i) + RNG.uniform(-.12, .12, len(v)), v, s=18, c=col, alpha=.7)
            ax.hlines(v.mean(), i - .3, i + .3, color="k", lw=2)
        ax.set(xticks=range(len(order)), xticklabels=[o.replace(" (", "\n(").replace(" only", "\nonly") for o in order],
               title=f"{mn}: AUROC per held-out subject", ylim=(0.0, 1.02))
        ax.axhline(.5, ls=":", c="grey")
    axes[0].set_ylabel("AUROC (LOSO, calibrated)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig2_auroc_per_subject.png"), dpi=160)
    plt.close(fig)

    # ---- figure 3: feature importance (RF, chest+wrist, calibrated, fit on all)
    data = variants["calibrated"]
    feats = fs["Wrist + chest"]
    X = data[feats].fillna(data[feats].median()).fillna(0)
    rf = models()["RandomForest"].fit(X.values, data.label.values)
    imp = pd.Series(rf.feature_importances_, index=feats).sort_values().tail(15)
    imp.to_csv(os.path.join(out, "feature_importance_top15.csv"))
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(imp.index, imp.values, color=["#E45756" if i.startswith("wrist") else "#4C78A8" for i in imp.index])
    ax.set(xlabel="Random forest importance", title="Top 15 features (red = wrist, blue = chest)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig3_feature_importance.png"), dpi=160)
    plt.close(fig)

    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(res.round(3).to_string())
    print(tests.round(4).to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
