# StressSense: everyday stress early-warning from a wrist device

Computing for Medicine (IIIT Delhi), Group 26. Streamlit app + research code.

**Users need only a wrist device** (Empatica-style export or a smartwatch CSV with heart rate).
The chest ECG in WESAD is used once, during training, as ground truth to fix the noisy wrist signal.

| Result (WESAD, 15 people, leave-one-subject-out) | Value |
| --- | --- |
| Wrist heart-rate error under stress, mid-term method → cleaned + reliability gate | 18.6 → 6.4 bpm |
| H1 stress detection AUROC, final drift-robust wrist model | 0.96 (4.5% false alarms when relaxed) |
| H1 cleaned + normalised RF vs mid-term LogReg | better for 10/15 people, Wilcoxon p = 0.028 |
| H2 onset 1–5 min ahead AUROC (persistence / chance) | 0.88 (0.82 / 0.50), Brier 0.053 |
| Early warnings | 11 of 15 onsets, median lead 3.4 min |

## App pages
Overview · My stress timeline (real held-out sessions, upload, or sample file) · Fixing noisy wrist data ·
Hypotheses H1 & H2 · Methods.

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Reproduce
WESAD is not redistributed; download it from the authors.
```
python research/extract_wesad.py <dir with WESAD/S*/S*.pkl> blocks/        # baseline+stress blocks incl. chest ECG
python research/extract_wrist_full.py WESAD.zip wrist_full/                  # full wrist sessions
python research/watch_study.py wrist_full/ blocks/ out/                      # noise fix, H1, H2
python train_watch_models.py out/ && cp out/h*.csv out/summary.json data/watch/
```
`data/` holds derived per-minute features and result tables only. Research prototype, not a medical device.
