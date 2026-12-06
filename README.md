# Network Intrusion Detection Dashboard

A Streamlit application for CSV-based network intrusion detection using a trained NSL-KDD Random Forest model.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Upload an NSL-KDD-format CSV/TXT file without a header. The app reports predicted traffic class, attack probability, and a downloadable results CSV.

## Deploy

Deploy this repository with Streamlit Community Cloud and select `app.py` as the main file.

**Note:** This is a benchmark CSV analysis demo, not a live packet-capture system.
