# Network Intrusion & Anomaly Detection Dashboard

An interactive Streamlit application using two independent machine-learning models:

- **NSL-KDD** — existing Random Forest binary and attack-category models.
- **UNSW-NB15** — separate Random Forest binary and attack-category models.

## Dashboard features

- Dataset selector for NSL-KDD and UNSW-NB15
- Dataset-driven traffic replay with Mostly normal, Balanced, and Attack-heavy scenarios
- Adjustable replay size and random seed
- Attack-category focus filter for UNSW-NB15
- Alert threshold slider
- Normal/attack summary cards and charts
- Per-connection details and raw feature inspection
- Actual-vs-predicted comparison and confusion matrix for labelled UNSW-NB15 records
- CSV export of replay results
- Upload support for additional test files

## Required Hugging Face Space files

The app downloads its model bundles and UNSW-NB15 test data from the root of the public Hugging Face Space repository `b24cn019/Intrusion_Detection`.

Required files:

- `nsl_kdd_bundle.pkl`
- `unsw_nb15_bundle.pkl`
- `UNSW_NB15_testing-set.csv` (required for automatic UNSW traffic replay)

Upload `UNSW_NB15_testing-set.csv` to the root of that Space. If it is not uploaded, the app lets you select the CSV manually in the dashboard.

For NSL-KDD dataset-driven replay, upload a KDDTest+/NSL-KDD test file in the NSL-KDD dataset section. Without that file, the app uses clearly labelled illustrative NSL-KDD demo traffic.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Important

Dataset replay samples recorded benchmark rows; it does not capture live packets from a physical network. Attack probability is a model score, not a guarantee. UNSW-NB15 evaluation metrics should be interpreted on the labelled test records.
