# Anxiety Biosignal Prediction: chest vs wrist (WESAD)

Streamlit app for the Computing for Medicine (IIIT Delhi) Group 26 project.

- **Sensor noise:** wrist PPG heart rate vs chest ECG on the same windows.
- **Detection results:** Leave-One-Subject-Out AUROC for wrist, chest and combined feature sets.
- **Feature explorer:** every feature, baseline vs stress, per subject.
- **Try it:** upload a chest ECG (+ respiration) CSV, e.g. from a Polar H10 (130 Hz), or use the simulated demo.

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Reproduce the research results
WESAD is not redistributed here (download it from the authors).
```
python research/extract_wesad.py <dir containing WESAD/S*/S*.pkl> npz/
python research/analysis.py npz/ results/
cp results/*.csv data/ && python train_model.py
```
`data/` holds derived 60 s window features and result tables only.
Research demo, not a medical device.
