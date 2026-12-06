import streamlit as st
import pandas as pd
import numpy as np
import joblib
import random
from huggingface_hub import hf_hub_download

MODEL_REPO_ID = "b24cn019/Intrusion_Detection"
MODEL_FILENAME = "nsl_kdd_bundle.pkl"

st.set_page_config(
    page_title="Network Intrusion & Anomaly Detection",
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

@st.cache_resource
def load_unsw_bundle():
    model_path = hf_hub_download(
        repo_id=MODEL_REPO_ID,
        repo_type="space",
        filename="unsw_nb15_bundle.pkl",
    )
    return joblib.load(model_path)

st.markdown("""
<style>
    .stApp { background: #080f1e; color: #eef4ff; }
    [data-testid="stSidebar"] { background: #07101c; }
    .hero-title { font-size: 2rem; font-weight: 800; color: #f4f7ff; margin: 0; }
    .hero-sub { color: #b6c5d8; font-size: 1.05rem; margin-top: .45rem; }
    .section-label {
        display:inline-block; background:#079b79; color:white;
        padding:7px 12px; border-radius:8px; font-weight:700;
        margin-bottom:8px;
    }
    .metric-card {
        background:#0d2b26; border:1px solid #16483d;
        border-radius:15px; padding:20px; min-height:112px;
    }
    .metric-number { font-size:2rem; font-weight:800; color:#38d6a2; }
    .metric-caption { color:#e4f4ef; font-size:1rem; margin-top:5px; }
    .monitor {
        background:linear-gradient(135deg,#06251f,#07352c);
        border:1px solid #0c5948; border-radius:18px;
        padding:24px; margin:18px 0;
    }
    .monitor-title { text-align:center; color:#35d6a3; font-size:1.45rem; font-weight:800; }
    .connection-row {
        display:grid; grid-template-columns:60px 1fr 1.7fr;
        align-items:center; gap:12px; padding:10px 6px;
        border-bottom:1px solid rgba(130,220,190,.12);
    }
    .connection-id {
        width:38px; height:38px; border-radius:50%;
        display:flex; align-items:center; justify-content:center;
        color:#062019; font-weight:800;
    }
    .normal-dot { background:#35d6a3; }
    .alert-dot { background:#ef4d59; color:white; }
    .normal-text { color:#35d6a3; font-weight:800; font-size:1.05rem; }
    .alert-text { color:#ff5964; font-weight:800; font-size:1.05rem; }
    .prob-text { color:#d7e6e4; }
    .server-box {
        border:2px solid #ef4d59; border-radius:18px; padding:22px;
        text-align:center; color:#e9f1f7; min-width:150px;
    }
    div[data-testid="stMetric"] {
        background:#0d2b26; border:1px solid #16483d;
        padding:14px; border-radius:12px;
    }
    .detail-card {
        background:#0d2b26; border:1px solid #16483d;
        padding:18px; border-radius:14px; margin-top:10px;
    }
    .muted { color:#9fb1c6; font-size:.88rem; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_models():
    return load_bundle()

try:
    with st.spinner("Loading trained Random Forest models..."):
        bundle = get_models()
except Exception as exc:
    st.error(f"Could not load the trained model: {exc}")
    st.stop()

def prepare_features(raw):
    expected_cols = bundle["raw_cols"]
    raw = raw.copy()
    raw = raw.reindex(columns=expected_cols)
    X = pd.get_dummies(raw, columns=bundle["cat_cols"]) if bundle["cat_cols"] else raw.copy()
    X = X.reindex(columns=bundle["columns"], fill_value=0).astype(float)
    return bundle["scaler"].transform(X)

def predict_records(raw):
    X_scaled = prepare_features(raw)
    attack_probs = bundle["rf_binary"].predict_proba(X_scaled)[:, 1]
    class_ids = bundle["rf_multiclass"].predict(X_scaled)
    class_names = [bundle["classes"][int(i)] for i in class_ids]
    verdicts = np.where(attack_probs >= 0.5, "Attack", "Normal")
    return pd.DataFrame({
        "Protocol": raw["protocol_type"].astype(str).values if "protocol_type" in raw else ["—"] * len(raw),
        "Service": raw["service"].astype(str).values if "service" in raw else ["—"] * len(raw),
        "Flag": raw["flag"].astype(str).values if "flag" in raw else ["—"] * len(raw),
        "Attack probability": attack_probs,
        "Predicted class": class_names,
        "Verdict": verdicts,
    })

def generate_synthetic_candidates(count=240):
    """Create illustrative NSL-KDD-shaped feature rows for a demo simulation."""
    cols = bundle["raw_cols"]
    cat_cols = set(bundle["cat_cols"])
    rows = []
    protocols = ["tcp", "udp", "icmp"]
    services = ["http", "private", "domain_u", "smtp", "ftp_data", "eco_i", "other", "ecr_i"]
    flags = ["SF", "S0", "REJ", "RSTR", "RSTO", "S1"]

    for i in range(count):
        suspicious = i >= int(count * 0.72)
        row = {}
        for col in cols:
            if col in cat_cols:
                if col == "protocol_type":
                    row[col] = random.choice(protocols)
                elif col == "service":
                    row[col] = random.choice(services)
                elif col == "flag":
                    row[col] = random.choice(["S0", "REJ", "RSTO", "S1"]) if suspicious else random.choice(["SF", "SF", "SF", "S1"])
                else:
                    row[col] = "normal"
            else:
                row[col] = 0.0

        def set_if_present(name, value):
            if name in row:
                row[name] = value

        if suspicious:
            set_if_present("duration", random.randint(0, 300))
            set_if_present("src_bytes", random.choice([0, 0, 12, 40, 5000, 12000]))
            set_if_present("dst_bytes", random.choice([0, 0, 20, 100, 3000]))
            set_if_present("count", random.randint(20, 511))
            set_if_present("srv_count", random.randint(15, 511))
            set_if_present("serror_rate", random.uniform(.55, 1.0))
            set_if_present("srv_serror_rate", random.uniform(.55, 1.0))
            set_if_present("rerror_rate", random.uniform(.2, 1.0))
            set_if_present("srv_rerror_rate", random.uniform(.2, 1.0))
            set_if_present("same_srv_rate", random.uniform(0, .35))
            set_if_present("diff_srv_rate", random.uniform(.55, 1.0))
            set_if_present("dst_host_count", random.randint(150, 255))
            set_if_present("dst_host_srv_count", random.randint(100, 255))
            set_if_present("dst_host_same_srv_rate", random.uniform(0, .35))
            set_if_present("dst_host_serror_rate", random.uniform(.55, 1.0))
            set_if_present("dst_host_srv_serror_rate", random.uniform(.55, 1.0))
            set_if_present("logged_in", 0)
        else:
            set_if_present("duration", random.randint(0, 20))
            set_if_present("src_bytes", random.randint(50, 2500))
            set_if_present("dst_bytes", random.randint(100, 5000))
            set_if_present("count", random.randint(1, 15))
            set_if_present("srv_count", random.randint(1, 15))
            set_if_present("serror_rate", random.uniform(0, .08))
            set_if_present("srv_serror_rate", random.uniform(0, .08))
            set_if_present("rerror_rate", random.uniform(0, .05))
            set_if_present("srv_rerror_rate", random.uniform(0, .05))
            set_if_present("same_srv_rate", random.uniform(.75, 1.0))
            set_if_present("diff_srv_rate", random.uniform(0, .15))
            set_if_present("dst_host_count", random.randint(1, 80))
            set_if_present("dst_host_srv_count", random.randint(1, 80))
            set_if_present("dst_host_same_srv_rate", random.uniform(.7, 1.0))
            set_if_present("dst_host_serror_rate", random.uniform(0, .08))
            set_if_present("dst_host_srv_serror_rate", random.uniform(0, .08))
            set_if_present("logged_in", 1)

        # Randomize remaining numeric columns within modest ranges.
        for col in cols:
            if col not in cat_cols and row[col] == 0.0 and col not in {
                "land", "urgent", "wrong_fragment", "hot", "num_failed_logins",
                "logged_in", "num_compromised", "root_shell", "su_attempted",
                "num_root", "num_file_creations", "num_shells",
                "num_access_files", "is_host_login", "is_guest_login"
            }:
                row[col] = random.random() * (3 if suspicious else 1)

        rows.append(row)

    return pd.DataFrame(rows, columns=cols)

def make_demo_batch(scenario):
    candidates = generate_synthetic_candidates()
    predictions = predict_records(candidates)
    candidates = candidates.reset_index(drop=True)
    predictions = predictions.reset_index(drop=True)
    combined = pd.concat([candidates, predictions], axis=1)
    combined = combined.sort_values("Attack probability", ascending=False).reset_index(drop=True)

    if scenario == "Mostly normal (1–2 attacks)":
        chosen = pd.concat([combined.head(2), combined.tail(6)])
    elif scenario == "Mixed traffic":
        chosen = pd.concat([combined.head(4), combined.tail(4)])
    else:
        chosen = pd.concat([combined.head(6), combined.tail(2)])

    chosen = chosen.sample(frac=1).reset_index(drop=True)
    return chosen

st.markdown('<div class="hero-title">🛡️ Network Intrusion & Anomaly Detection</div>', unsafe_allow_html=True)
st.markdown("**Machine Learning Based Live Traffic Monitor**")
st.markdown('<div class="hero-sub">Monitor network connections and identify suspicious activity using your trained Random Forest models.</div>', unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### About this project")
    st.write("A machine-learning demonstration of network intrusion detection using NSL-KDD-trained Random Forest models.")
    st.caption("The traffic generator below creates synthetic demonstration records. It does not capture live packets from a network.")

left, right = st.columns([3, 1])
with left:
    st.markdown('<div class="section-label">Traffic Scenario</div>', unsafe_allow_html=True)
    scenario = st.selectbox(
        "Choose a traffic scenario",
        ["Mostly normal (1–2 attacks)", "Mixed traffic", "High attack activity"],
        label_visibility="collapsed",
    )
with right:
    st.write("")
    generate = st.button("🔄 Generate New Traffic", type="primary", use_container_width=True)

if generate or "traffic_batch" not in st.session_state:
    with st.spinner("Generating sample connections and running model predictions..."):
        st.session_state["traffic_batch"] = make_demo_batch(scenario)
        st.session_state["traffic_scenario"] = scenario
        st.session_state["selected_connection"] = 0

batch = st.session_state["traffic_batch"]
results = batch[["Protocol", "Service", "Flag", "Attack probability", "Predicted class", "Verdict"]].copy()
results["Attack probability"] = results["Attack probability"].astype(float)
total = len(results)
attacks = int((results["Verdict"] == "Attack").sum())
normal = total - attacks
attack_rate = attacks / total if total else 0

m1, m2, m3 = st.columns(3)
with m1:
    st.markdown(f'<div class="metric-card"><div class="metric-number">{total}</div><div class="metric-caption">Total Connections</div></div>', unsafe_allow_html=True)
with m2:
    st.markdown(f'<div class="metric-card"><div class="metric-number" style="color:#ff5964">{attacks}</div><div class="metric-caption">Detected Attacks</div></div>', unsafe_allow_html=True)
with m3:
    st.markdown(f'<div class="metric-card"><div class="metric-number">{normal}</div><div class="metric-caption">Normal Connections</div></div>', unsafe_allow_html=True)

st.markdown('<div class="monitor"><div class="monitor-title">LIVE NETWORK TRAFFIC MONITOR</div>', unsafe_allow_html=True)
for i, row in results.iterrows():
    is_attack = row["Verdict"] == "Attack"
    dot_class = "alert-dot" if is_attack else "normal-dot"
    text_class = "alert-text" if is_attack else "normal-text"
    label = "ATTACK" if is_attack else "Normal"
    probability = float(row["Attack probability"]) * 100
    st.markdown(
        f'<div class="connection-row">'
        f'<div class="connection-id {dot_class}">{i+1}</div>'
        f'<div class="{text_class}">{label}</div>'
        f'<div class="prob-text">{probability:.1f}% attack probability</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="section-label">Select Connection</div>', unsafe_allow_html=True)
connection_index = st.selectbox(
    "Choose a connection to inspect",
    options=list(range(total)),
    format_func=lambda x: f"Connection {x+1}",
    key="connection_picker",
    label_visibility="collapsed",
)
selected = batch.iloc[connection_index]
is_attack = selected["Verdict"] == "Attack"
status_color = "#ff5964" if is_attack else "#35d6a3"

st.markdown(
    f'<div class="detail-card">'
    f'<h3 style="color:{status_color};margin-top:0">Connection {connection_index+1}: {selected["Predicted class"]}</h3>'
    f'<p>Attack probability: <b>{float(selected["Attack probability"])*100:.2f}%</b></p>'
    f'<p>Traffic type: <b>{selected["Verdict"]}</b></p>'
    f'<p>Protocol: <b>{selected["Protocol"]}</b> &nbsp; Service: <b>{selected["Service"]}</b> &nbsp; Flag: <b>{selected["Flag"]}</b></p>'
    f'<p class="muted">Ground-truth category: Not available for generated synthetic traffic. This is the model prediction.</p>'
    f'</div>',
    unsafe_allow_html=True,
)

st.subheader("Connection Summary")
display = results.copy()
display.insert(0, "Connection", [f"Connection {i+1}" for i in range(total)])
display["Attack probability"] = (display["Attack probability"] * 100).round(2).astype(str) + "%"
st.dataframe(display, use_container_width=True, hide_index=True)
st.download_button(
    "⬇️ Download simulated traffic results",
    data=display.to_csv(index=False).encode("utf-8"),
    file_name="simulated_intrusion_detection_results.csv",
    mime="text/csv",
)

with st.expander("Analyse your own NSL-KDD test file"):
    st.caption("Upload a benchmark NSL-KDD CSV/TXT file. Headered and headerless files are supported.")
    uploaded = st.file_uploader("Choose NSL-KDD file", type=["csv", "txt"], key="benchmark_upload")
    if uploaded is not None:
        try:
            raw = pd.read_csv(uploaded, header=None, skipinitialspace=True)
            if raw.empty:
                st.error("The uploaded file is empty.")
            else:
                first_row = {str(v).strip().lower().replace(" ", "_") for v in raw.iloc[0].tolist()}
                if "duration" in first_row and ("protocol_type" in first_row or "service" in first_row):
                    raw = raw.iloc[1:].reset_index(drop=True)
                expected = len(bundle["raw_cols"])
                if raw.shape[1] < expected:
                    st.error(f"Expected at least {expected} columns; found {raw.shape[1]}.")
                else:
                    raw = raw.iloc[:, :expected].copy()
                    raw.columns = bundle["raw_cols"]
                    uploaded_predictions = predict_records(raw)
                    count = len(uploaded_predictions)
                    detected = int((uploaded_predictions["Verdict"] == "Attack").sum())
                    st.success(f"Analysed {count:,} records. Model flagged {detected:,} as potential attacks.")
                    st.dataframe(uploaded_predictions.head(100), use_container_width=True, hide_index=True)
                    st.download_button(
                        "Download benchmark predictions",
                        data=uploaded_predictions.to_csv(index=False).encode("utf-8"),
                        file_name="nsl_kdd_predictions.csv",
                        mime="text/csv",
                        key="download_benchmark",
                    )
        except Exception as exc:
            st.error(f"Could not analyse the file: {exc}")


with st.expander("Analyse UNSW-NB15 test file"):
    st.caption(
        "Upload the UNSW-NB15 testing-set.csv file. The app uses a separate model "
        "trained on UNSW-NB15 and can report metrics when the true label columns are present."
    )
    unsw_file = st.file_uploader(
        "Choose UNSW-NB15 CSV",
        type=["csv"],
        key="unsw_benchmark_upload",
    )
    if unsw_file is not None:
        try:
            with st.spinner("Loading the UNSW-NB15 model and analysing records..."):
                unsw_bundle = load_unsw_bundle()
                unsw_file.seek(0)
                unsw_raw = pd.read_csv(unsw_file, skipinitialspace=True)

                # Also accept headerless UNSW-NB15 CSV files.
                if "dur" not in [str(c).strip().lower() for c in unsw_raw.columns]:
                    unsw_file.seek(0)
                    unsw_raw = pd.read_csv(unsw_file, header=None, skipinitialspace=True)
                    if unsw_raw.shape[1] == len(unsw_bundle["all_columns"]):
                        unsw_raw.columns = unsw_bundle["all_columns"]
                    else:
                        st.error(
                            f"Expected {len(unsw_bundle['all_columns'])} UNSW-NB15 columns; "
                            f"found {unsw_raw.shape[1]}."
                        )
                        st.stop()

                feature_names = unsw_bundle["feature_cols"]
                missing_features = [c for c in feature_names if c not in unsw_raw.columns]
                if missing_features:
                    st.error("Missing required UNSW-NB15 columns: " + ", ".join(missing_features[:12]))
                    st.stop()

                unsw_X = unsw_raw[feature_names].copy()
                unsw_Xt = unsw_bundle["preprocessor"].transform(unsw_X)

                binary_model = unsw_bundle["binary_model"]
                positive_class_index = list(binary_model.classes_).index(1)
                unsw_attack_probability = binary_model.predict_proba(unsw_Xt)[:, positive_class_index]
                unsw_binary_prediction = binary_model.predict(unsw_Xt).astype(int)
                unsw_attack_category = unsw_bundle["multiclass_model"].predict(unsw_Xt).astype(str)

                unsw_results = pd.DataFrame({
                    "Attack probability": np.round(unsw_attack_probability, 4),
                    "Predicted label": unsw_binary_prediction,
                    "Predicted attack category": unsw_attack_category,
                    "Verdict": np.where(unsw_binary_prediction == 1, "Attack", "Normal"),
                })
                for field in ["id", "proto", "service", "state", "label", "attack_cat"]:
                    if field in unsw_raw.columns:
                        out_name = "ID" if field == "id" else (
                            "Actual " + field if field in ["label", "attack_cat"] else field
                        )
                        unsw_results.insert(0 if field == "id" else len(unsw_results.columns), out_name, unsw_raw[field].values)

            total_unsw = len(unsw_results)
            flagged_unsw = int((unsw_results["Predicted label"] == 1).sum())
            normal_unsw = total_unsw - flagged_unsw
            st.success(f"UNSW-NB15 analysis completed: {total_unsw:,} records processed.")

            u1, u2, u3 = st.columns(3)
            u1.metric("Connections analysed", f"{total_unsw:,}")
            u2.metric("Predicted attacks", f"{flagged_unsw:,}")
            u3.metric("Predicted normal", f"{normal_unsw:,}")

            if "label" in unsw_raw.columns:
                from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
                actual_binary = pd.to_numeric(unsw_raw["label"], errors="coerce")
                valid = actual_binary.notna()
                if valid.any():
                    y_true = actual_binary[valid].astype(int)
                    y_pred = unsw_binary_prediction[valid.to_numpy()]
                    st.subheader("Binary model evaluation on uploaded test labels")
                    e1, e2, e3, e4 = st.columns(4)
                    e1.metric("Accuracy", f"{accuracy_score(y_true, y_pred):.2%}")
                    e2.metric("Precision", f"{precision_score(y_true, y_pred, zero_division=0):.2%}")
                    e3.metric("Recall", f"{recall_score(y_true, y_pred, zero_division=0):.2%}")
                    e4.metric("F1-score", f"{f1_score(y_true, y_pred, zero_division=0):.2%}")
                    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
                    st.caption("Confusion matrix — rows are actual labels; columns are predicted labels.")
                    st.dataframe(
                        pd.DataFrame(cm, index=["Actual Normal", "Actual Attack"], columns=["Predicted Normal", "Predicted Attack"]),
                        use_container_width=True,
                    )

            if "attack_cat" in unsw_raw.columns:
                from sklearn.metrics import accuracy_score
                actual_categories = unsw_raw["attack_cat"].astype(str).str.strip()
                category_accuracy = accuracy_score(actual_categories, unsw_attack_category)
                st.metric("Attack-category classification accuracy", f"{category_accuracy:.2%}")

            st.subheader("UNSW-NB15 connection predictions")
            st.dataframe(unsw_results.head(500), use_container_width=True, hide_index=True)
            st.download_button(
                "Download UNSW-NB15 predictions",
                data=unsw_results.to_csv(index=False).encode("utf-8"),
                file_name="unsw_nb15_intrusion_predictions.csv",
                mime="text/csv",
                key="download_unsw_predictions",
            )
        except Exception as exc:
            st.error(f"Could not analyse the UNSW-NB15 file: {exc}")
            st.info(
                "Check that unsw_nb15_bundle.pkl has been uploaded to the root of your "
                "Hugging Face Space repository and that the CSV has the UNSW-NB15 columns."
            )
