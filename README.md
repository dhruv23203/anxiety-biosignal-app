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
| External test, 33 new people (PhysioNet), WESAD-only model | AUROC 0.72; 40% false alarms during exercise |
| Final model trained on both datasets (50 people, leave-person-out) | PhysioNet AUROC 0.72, WESAD 0.90, exercise false alarms 3% |
| Manual-entry model (typed HR, HRV, temp) | detection AUROC 0.97, early-warning AUROC 0.81 |
| H2 across datasets | does not transfer well (0.70 WESAD / 0.63 PhysioNet): reported as a limitation |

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
python research/manual_model.py out/ .
python research/model_card.py out/ data/watch
python research/external_validation.py <physionet_root> .
python research/combined_training.py out/ <physionet_root> .
```
`data/` holds derived per-minute features and result tables only. Research prototype, not a medical device.

## Update: three datasets
Added Stress-Predict (Iqbal et al., Sensors 2022; Empatica E4, 34 people) as a third dataset
(`research/stresspredict_windows.py`, `research/multi_dataset.py`, `research/multi_dataset_v2.py`).
Person-grouped 10-fold CV, AUROC per unseen person:

| Model | WESAD | PhysioNet | Stress-Predict | Exercise false alarms |
|---|---|---|---|---|
| Previous RF, WESAD + PhysioNet (LOPO) | 0.898 | 0.723 | – | 3.1% |
| Ensemble RF + ExtraTrees + GBM, WESAD + PhysioNet (app model) | 0.905 | 0.728 | 0.624 (external) | 2.8% |
| Same ensemble, all three datasets (no hyperventilation) | 0.830 | 0.728 | 0.706 | 7.9% |
| Same ensemble, all three datasets (with hyperventilation) | 0.776 | 0.734 | 0.689 | 8.0% |

Simply pooling the third dataset lowered accuracy on the others: its stress tasks (incl. a hyperventilation
breathing task) and labels differ. The app uses the WESAD + PhysioNet ensemble and reports Stress-Predict as an
external test.

## Update: four datasets (CATSA)
Added CATSA (Mendeley Data g7vbwsxzcy; Empatica E4, 50 people; Baseline vs Stroop / Logic / Sudoku, 3 min each)
via `research/catsa_windows.py` and `research/multi_dataset_v3.py`. Stress-Predict stays external.

| Model | WESAD | PhysioNet | Stress-Predict (external) | CATSA | Exercise FA | Relaxing FA |
|---|---|---|---|---|---|---|
| Ensemble, WESAD + PhysioNet (previous app model) | 0.905 | 0.728 | 0.624 | 0.587 | 2.8% | 6.1% |
| Ensemble, + CATSA at full weight | 0.835 | 0.736 | 0.631 | 0.767 | 2.8% | 12.0% |
| **Ensemble, + CATSA weighted 0.35 (app model)** | 0.860 | 0.746 | 0.637 | 0.737 | 2.8% | 11.0% |

The weighted model has the best average over the four studies (0.745 vs 0.711), at the cost of WESAD accuracy and
more false alarms while relaxing.

## Update: temporal context features
Each window also gets the last-minute average (`_m6`) and 3-minute change (`_d18`) of every personal z-feature, computed
from past windows only (`watch.context_features`, `research/context_features.py`). Person-grouped 10-fold CV:

| Model | WESAD | PhysioNet | Stress-Predict (external) | CATSA | Exercise FA | Relaxing FA |
|---|---|---|---|---|---|---|
| No context | 0.856 | 0.745 | 0.635 | 0.730 | 2.7% | 10.9% |
| **+ last-minute average and 3-min change (app model)** | 0.900 | 0.772 | 0.629 | 0.826 | 1.6% | 7.7% |

Stress-Predict's low transfer matches Prajod et al. 2024 ("Stressor Type Matters!", arXiv 2405.09563): stressor type,
not device, drives cross-dataset generalisation.
