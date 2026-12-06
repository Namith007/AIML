import streamlit as st
import pandas as pd
import numpy as np
import joblib
from huggingface_hub import hf_hub_download

# The trained model stays in your public Hugging Face Space repository.
# This avoids storing a 14 MB pickle file directly in GitHub.
MODEL_REPO_ID = "b24cn019/Intrusion_Detection"
MODEL_FILENAME = "nsl_kdd_bundle.pkl"

st.set_page_config(
    page_title="Network Intrusion Detection",
    page_icon="🛡️",
    layout="wide",
)

@st.cache_resource
def load_bundle():
    model_path = hf_hub_download(
        repo_id=MODEL_REPO_ID,
        repo_type="space",
        filename=MODEL_FILENAME,
    )
    return joblib.load(model_path)

st.markdown("""
<style>
.main-title {font-size: 2.15rem; font-weight: 750; margin-bottom: .2rem;}
.sub-title {color: #9ca3af; margin-bottom: 1.2rem;}
div[data-testid="stMetric"] {
    background: rgba(128,128,128,.08);
    border: 1px solid rgba(128,128,128,.18);
    padding: 14px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="main-title">🛡️ Network Intrusion Detection Dashboard</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-title">Machine-learning based network traffic analysis using the NSL-KDD dataset</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("About this project")
    st.write("Upload NSL-KDD network connection records for analysis.")
    st.write("The trained Random Forest models classify traffic and estimate attack probability.")
    st.caption("This is a benchmark CSV analysis demo, not a live packet-capture system.")

try:
    with st.spinner("Loading the trained NSL-KDD model..."):
        bundle = load_bundle()
except Exception as exc:
    st.error(f"Could not load the model from Hugging Face: {exc}")
    st.info(
        "Confirm that the Hugging Face Space b24cn019/Intrusion_Detection is public "
        "and contains nsl_kdd_bundle.pkl in its repository root."
    )
    st.stop()

uploaded_file = st.file_uploader(
    "Upload network traffic CSV/TXT",
    type=["csv", "txt"],
    help="Upload NSL-KDD CSV/TXT records with or without a header. The saved model determines feature order.",
)

if uploaded_file is None:
    st.info("Upload an NSL-KDD-format file to start detection.")
    st.markdown("### Dashboard workflow")
    st.write(
        "1. Upload network connection records.\n"
        "2. The app applies the saved preprocessing information.\n"
        "3. Random Forest predicts normal/attack probability and traffic class.\n"
        "4. Review alerts and download the prediction results."
    )
    st.stop()

try:
    # Read headerless NSL-KDD files, but also accept CSV/TXT files that include
    # a column-name row (for example: duration, protocol_type, service, ...).
    raw = pd.read_csv(uploaded_file, header=None, skipinitialspace=True)
    if raw.empty:
        st.error("The uploaded file is empty.")
        st.stop()

    first_row = {
        str(value).strip().lower().replace(" ", "_")
        for value in raw.iloc[0].tolist()
    }
    if "duration" in first_row and (
        "protocol_type" in first_row or "service" in first_row
    ):
        raw = raw.iloc[1:].reset_index(drop=True)

    expected = len(bundle["raw_cols"])

    if raw.empty:
        st.error("The file contains column names but no traffic records.")
        st.stop()

    if raw.shape[1] < expected:
        st.error(
            f"The uploaded file has {raw.shape[1]} columns, but the model expects "
            f"{expected} feature columns. Please upload the correct NSL-KDD format."
        )
        st.stop()

    # NSL-KDD records may contain label/difficulty columns after the feature columns.
    raw = raw.iloc[:, :expected].copy()
    raw.columns = bundle["raw_cols"]

    X = (
        pd.get_dummies(raw, columns=bundle["cat_cols"])
        if bundle["cat_cols"] else raw.copy()
    )
    X = X.reindex(columns=bundle["columns"], fill_value=0).astype(float)
    X_scaled = bundle["scaler"].transform(X)

    attack_probability = bundle["rf_binary"].predict_proba(X_scaled)[:, 1]
    class_ids = bundle["rf_multiclass"].predict(X_scaled)
    predicted_classes = [bundle["classes"][int(i)] for i in class_ids]

    output = pd.DataFrame({
        "Protocol": raw["protocol_type"].astype(str) if "protocol_type" in raw else "",
        "Service": raw["service"].astype(str) if "service" in raw else "",
        "Flag": raw["flag"].astype(str) if "flag" in raw else "",
        "Attack probability": np.round(attack_probability, 3),
        "Predicted class": predicted_classes,
        "Verdict": np.where(attack_probability >= 0.5, "ALERT", "Normal"),
    })

    total = len(output)
    alerts = int((output["Verdict"] == "ALERT").sum())
    normal = total - alerts
    attack_rate = alerts / total if total else 0.0

    st.success(f"Analysis completed: {total:,} connection records processed.")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Connections analysed", f"{total:,}")
    col2.metric("Potential attacks", f"{alerts:,}")
    col3.metric("Normal connections", f"{normal:,}")
    col4.metric("Attack rate", f"{attack_rate:.1%}")

    left, right = st.columns(2)
    with left:
        st.subheader("Traffic class distribution")
        st.bar_chart(output["Predicted class"].value_counts())
    with right:
        st.subheader("Detection summary")
        st.write({
            "Total records": total,
            "Alerts": alerts,
            "Normal": normal,
            "Alert threshold": "0.50 attack probability",
        })

    st.subheader("Connection-level results")
    filter_choice = st.selectbox(
        "Filter results", ["All", "Alerts only", "Normal only"]
    )
    shown = output
    if filter_choice == "Alerts only":
        shown = output[output["Verdict"] == "ALERT"]
    elif filter_choice == "Normal only":
        shown = output[output["Verdict"] == "Normal"]

    st.dataframe(shown, use_container_width=True, hide_index=True)
    st.download_button(
        "Download detection results (CSV)",
        data=output.to_csv(index=False).encode("utf-8"),
        file_name="network_intrusion_detection_results.csv",
        mime="text/csv",
    )

except Exception as exc:
    st.error(f"Could not analyse this file: {exc}")
    st.info(
        "Check that the file is comma-separated NSL-KDD data with the expected feature columns. "
        "Both headered and headerless files are supported."
    )
