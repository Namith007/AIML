# Network Intrusion Detection Dashboard

A Streamlit dashboard for analysing NSL-KDD network traffic records with trained Random Forest models.

## Features
- Upload an NSL-KDD CSV/TXT file
- Predict normal versus attack traffic
- Classify predicted traffic type
- View attack probability and summary metrics
- Download connection-level results as CSV

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Model file
The trained model bundle is hosted in the public Hugging Face Space repository `b24cn019/Intrusion_Detection` and downloaded at app startup using `huggingface_hub`. Keep `nsl_kdd_bundle.pkl` in the root of that Space repository.

## Deploy with Streamlit Community Cloud
1. Connect your GitHub account at https://share.streamlit.io/
2. Choose repository `Namith007/AIML`.
3. Set the branch to `main`.
4. Set the main file path to `Network-Intrusion-Detection/app.py`.
5. Deploy.

This is a benchmark CSV analysis demo, not a live packet-capture system.
