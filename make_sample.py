"""Builds samples/demo_watch_e4.zip: a simulated 30-minute Empatica-E4-style export
(BVP 64 Hz, EDA 4 Hz, TEMP 4 Hz, ACC 32 Hz) to try the upload flow."""
import io, zipfile, numpy as np, neurokit2 as nk
rng = np.random.default_rng(7)
plan = [("calm", 600, 66, .3, .005), ("walk", 180, 88, .35, .25), ("calm", 300, 70, .35, .008),
        ("anticipation", 180, 80, .8, .02), ("stress", 420, 96, 1.6, .05), ("recovery", 120, 74, .6, .01)]
bvp, eda, temp, acc = [], [], [], []
T = 33.0
for k, (name, d, hr, scr, mot) in enumerate(plan):
    for c in range(d // 30):
        h = hr + rng.normal(0, 2)
        bvp.append(nk.ppg_simulate(duration=30, sampling_rate=64, heart_rate=h, frequency_modulation=.2,
                                   ibi_randomness=.05, drift=.1, motion_amplitude=min(.6, mot * 2),
                                   powerline_amplitude=0, burst_number=0, random_state=int(rng.integers(1e6))) * 60)
        e = nk.eda_simulate(duration=30, sampling_rate=4, scr_number=int(rng.poisson(scr * 2)), drift=0,
                            noise=.005, random_state=int(rng.integers(1e6)))
        base = 0.4 + (0.35 if name in ("anticipation", "stress") else 0) + (0.15 if name == "recovery" else 0)
        eda.append(e * .3 + base)
        T += (-0.004 if name in ("stress", "anticipation") else 0.002) * 30 / 30
        temp.append(T + rng.normal(0, .01, 120))
        n = 30 * 32
        a = np.column_stack([rng.normal(0, mot, n), rng.normal(0, mot, n), 1 + rng.normal(0, mot, n)])
        if name == "walk":
            tt = np.arange(n) / 32
            a[:, 0] += .4 * np.sin(2 * np.pi * 1.8 * tt)
        acc.append(a * 64)
start = 1700000000.0
def csv(arr, fs):
    arr = np.atleast_2d(np.concatenate(arr).T).T if np.ndim(arr[0]) == 1 else np.concatenate(arr)
    cols = arr.shape[1] if arr.ndim == 2 else 1
    head = ",".join([f"{start:.1f}"] * cols) + "\n" + ",".join([f"{fs:.1f}"] * cols) + "\n"
    body = "\n".join(",".join(f"{v:.4f}" for v in np.atleast_1d(r)) for r in arr)
    return head + body
z = zipfile.ZipFile("samples/demo_watch_e4.zip", "w", zipfile.ZIP_DEFLATED)
z.writestr("BVP.csv", csv([b[:, None] for b in bvp], 64)); z.writestr("EDA.csv", csv([e[:, None] for e in eda], 4))
z.writestr("TEMP.csv", csv([t[:, None] for t in temp], 4)); z.writestr("ACC.csv", csv(acc, 32)); z.close()
print("ok")
