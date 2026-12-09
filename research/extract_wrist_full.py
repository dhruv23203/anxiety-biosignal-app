"""Save each WESAD subject's full wrist session (E4: BVP, EDA, TEMP, ACC) + 4 Hz labels.
Usage: python research/extract_wrist_full.py <path to WESAD.zip> <out_dir>"""
import os, sys, pickle, zipfile, numpy as np
z = zipfile.ZipFile(sys.argv[1]); os.makedirs(sys.argv[2], exist_ok=True)
for n in sorted(x for x in z.namelist() if x.endswith(".pkl")):
    sid = n.split("/")[1]
    with z.open(n) as f:
        d = pickle.load(f, encoding="latin1")
    wr = d["signal"]["wrist"]
    s = {k: np.asarray(wr[k]).astype(np.float32) for k in ("BVP", "EDA", "TEMP", "ACC")}
    s["label_4hz"] = np.asarray(d["label"]).ravel()[::175].astype(np.int8)
    np.savez_compressed(os.path.join(sys.argv[2], f"{sid}.npz"), **s)
    print(sid)
