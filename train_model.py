"""Train the app's models on WESAD chest features (calibrated, all 15 subjects)."""
import joblib, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from biosignal import ECG_FEATS, RESP_FEATS, WIN

df = pd.read_csv("data/features.csv")
CAL = 300
out = []
for sid, g in df.groupby("subject"):
    feats = ECG_FEATS + RESP_FEATS
    cal = g[(g.label == 0) & (g.t_in_block + WIN <= CAL)]
    z = ((g[feats] - cal[feats].mean()) / cal[feats].std()).replace([np.inf, -np.inf], np.nan)
    z["label"] = g.label.values
    out.append(z.drop(cal.index))
d = pd.concat(out).fillna(0)
models = {}
for name, feats in {"ecg": ECG_FEATS, "ecg_resp": ECG_FEATS + RESP_FEATS}.items():
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced"))
    m.fit(d[feats].values, d.label.values)
    models[name] = {"model": m, "features": feats}
    print(name, dict(zip(feats, np.round(m[-1].coef_[0], 2))))
joblib.dump(models, "model/chest_models.joblib")
