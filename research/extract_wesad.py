"""Step 1 (runs anywhere with numpy): crop each WESAD subject to the baseline (1)
and stress (2) blocks and save compact float32 .npz files.

Usage: python extract_wesad.py <WESAD_dir> <out_dir>
"""
import os, sys, pickle, glob
import numpy as np

FS_CHEST, FS_LABEL = 700, 700
FS_W = {"BVP": 64, "EDA": 4, "TEMP": 4, "ACC": 32}

def blocks(label):
    out = {}
    for c in (1, 2):
        idx = np.flatnonzero(label == c)
        if idx.size == 0:
            continue
        # split into contiguous runs, keep the longest one
        cuts = np.flatnonzero(np.diff(idx) > 1)
        runs = np.split(idx, cuts + 1)
        r = max(runs, key=len)
        out[c] = (r[0] / FS_LABEL, (r[-1] + 1) / FS_LABEL)  # seconds
    return out

def main(src, dst):
    os.makedirs(dst, exist_ok=True)
    for pkl in sorted(glob.glob(os.path.join(src, "S*", "S*.pkl"))):
        sid = os.path.basename(pkl)[:-4]
        with open(pkl, "rb") as f:
            d = pickle.load(f, encoding="latin1")
        lab = np.asarray(d["label"]).ravel()
        bl = blocks(lab)
        ch, wr = d["signal"]["chest"], d["signal"]["wrist"]
        save = {}
        for c, (t0, t1) in bl.items():
            a, b = int(t0 * FS_CHEST), int(t1 * FS_CHEST)
            for k in ("ECG", "Resp", "EDA", "Temp"):
                save[f"c{c}_chest_{k}"] = np.asarray(ch[k]).ravel()[a:b].astype(np.float32)
            save[f"c{c}_chest_ACC"] = np.asarray(ch["ACC"])[a:b].astype(np.float32)
            for k, fs in FS_W.items():
                arr = np.asarray(wr[k])
                save[f"c{c}_wrist_{k}"] = arr[int(t0 * fs):int(t1 * fs)].astype(np.float32)
            save[f"c{c}_t"] = np.array([t0, t1])
        np.savez_compressed(os.path.join(dst, f"{sid}.npz"), **save)
        print(sid, {c: round(t1 - t0) for c, (t0, t1) in bl.items()}, "s", flush=True)
        del d

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
