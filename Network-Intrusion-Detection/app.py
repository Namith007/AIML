import streamlit as st
import pandas as pd
import numpy as np
import joblib
import random
from huggingface_hub import hf_hub_download
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

MODEL_REPO_ID = "b24cn019/Intrusion_Detection"

st.set_page_config(
    page_title="Network Intrusion & Anomaly Detection",
    page_icon="🛡️",
    layout="wide",
)

@st.cache_resource
def load_nsl_bundle():
    path = hf_hub_download(repo_id=MODEL_REPO_ID, repo_type="space", filename="nsl_kdd_bundle.pkl")
    return joblib.load(path)

@st.cache_resource
def load_unsw_bundle():
    path = hf_hub_download(repo_id=MODEL_REPO_ID, repo_type="space", filename="unsw_nb15_bundle.pkl")
    return joblib.load(path)

@st.cache_data
def load_unsw_test_data():
    path = hf_hub_download(
        repo_id=MODEL_REPO_ID,
        repo_type="space",
        filename="UNSW_NB15_testing-set.csv",
    )
    return pd.read_csv(path, low_memory=False)

st.markdown("""
<style>
.stApp {background:#080f1e;color:#eef4ff}
[data-testid="stSidebar"] {background:#07101c}
.hero-title {font-size:2rem;font-weight:800;color:#f4f7ff}
.hero-sub {color:#b6c5d8;font-size:1rem;margin:.35rem 0 1.1rem}
.section-label {display:inline-block;background:#079b79;color:white;padding:7px 12px;border-radius:8px;font-weight:700;margin-bottom:8px}
.metric-card {background:#0d2b26;border:1px solid #16483d;border-radius:14px;padding:17px;min-height:100px}
.metric-number {font-size:1.9rem;font-weight:800;color:#38d6a2}
.metric-caption {color:#e4f4ef;font-size:.95rem;margin-top:4px}
.monitor {background:linear-gradient(135deg,#06251f,#07352c);border:1px solid #0c5948;border-radius:16px;padding:18px;margin:12px 0}
.monitor-title{text-align:center;color:#35d6a3;font-size:1.3rem;font-weight:800;margin-bottom:12px}
.connection-row{display:grid;grid-template-columns:48px 1fr 1.6fr 1fr;align-items:center;gap:10px;padding:9px 4px;border-bottom:1px solid rgba(130,220,190,.12)}
.connection-id{width:34px;height:34px;border-radius:50%;display:flex;align-items:center;justify-content:center;color:#062019;font-weight:800}
.normal-dot{background:#35d6a3}.alert-dot{background:#ef4d59;color:white}
.normal-text{color:#35d6a3;font-weight:800}.alert-text{color:#ff5964;font-weight:800}
.prob-text{color:#d7e6e4}.actual-text{color:#a8bbd1;font-size:.88rem}
.detail-card{background:#0d2b26;border:1px solid #16483d;padding:17px;border-radius:14px;margin-top:8px}
.help-card{background:#101f32;border:1px solid #243d5c;padding:14px;border-radius:12px}
div[data-testid="stMetric"]{background:#0d2b26;border:1px solid #16483d;padding:12px;border-radius:12px}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero-title">🛡️ Network Intrusion & Anomaly Detection</div>', unsafe_allow_html=True)
st.markdown("**Machine Learning Based Network Traffic Monitor**", unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Choose a dataset, replay recorded network connections, identify suspicious traffic and understand the model results.</div>', unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### 1. Choose dataset")
    dataset_name = st.radio("Dataset", ["UNSW-NB15", "NSL-KDD"], index=0)
    st.markdown("---")
    st.markdown("### About this dashboard")
    st.write("A connection is one recorded network communication.")
    st.write("An attack alert means the model thinks that connection may be malicious.")
    st.caption("Dataset replay uses recorded benchmark rows. It is not live packet capture.")

if dataset_name == "UNSW-NB15":
    bundle = load_unsw_bundle()
    # The uploaded UNSW bundle uses raw_cols/cat_cols/columns/scaler and rf_* keys.
    feature_cols = bundle["raw_cols"]
    cat_cols = bundle["cat_cols"]
    dataset_df = None
    source_name = "UNSW-NB15 testing dataset"
    try:
        dataset_df = load_unsw_test_data()
    except Exception:
        st.warning("The UNSW test CSV is not yet available in your Hugging Face Space.")
        st.info("Upload UNSW_NB15_testing-set.csv to the root of the Hugging Face Space repository, or use the upload box below.")
    uploaded_unsw = st.file_uploader("Or upload UNSW-NB15 testing CSV", type=["csv"], key="unsw_dataset_source")
    if uploaded_unsw is not None:
        dataset_df = pd.read_csv(uploaded_unsw, low_memory=False)
        source_name = uploaded_unsw.name
else:
    bundle = load_nsl_bundle()
    feature_cols = bundle["raw_cols"]
    cat_cols = bundle["cat_cols"]
    dataset_df = None
    source_name = "NSL-KDD uploaded test file"
    uploaded_nsl = st.file_uploader("Upload NSL-KDD KDDTest+ / test CSV or TXT", type=["csv", "txt"], key="nsl_dataset_source")
    if uploaded_nsl is not None:
        uploaded_nsl.seek(0)
        raw_nsl = pd.read_csv(uploaded_nsl, header=None, skipinitialspace=True)
        if raw_nsl.empty:
            st.error("The NSL-KDD file is empty.")
            st.stop()
        first = {str(v).strip().lower().replace(" ", "_") for v in raw_nsl.iloc[0].tolist()}
        if "duration" in first and "protocol_type" in first:
            raw_nsl = raw_nsl.iloc[1:].reset_index(drop=True)
        if raw_nsl.shape[1] < len(bundle["raw_cols"]):
            st.error(f"Expected at least {len(bundle['raw_cols'])} NSL-KDD feature columns.")
            st.stop()
        raw_nsl.columns = list(bundle["raw_cols"]) + [f"extra_{i}" for i in range(raw_nsl.shape[1]-len(bundle["raw_cols"]))]
        dataset_df = raw_nsl
        source_name = uploaded_nsl.name

def predict_nsl(frame):
    X = frame[bundle["raw_cols"]].copy()
    X = pd.get_dummies(X, columns=bundle["cat_cols"]) if bundle["cat_cols"] else X
    X = X.reindex(columns=bundle["columns"], fill_value=0).astype(float)
    Xt = bundle["scaler"].transform(X)
    prob = bundle["rf_binary"].predict_proba(Xt)[:, 1]
    class_ids = bundle["rf_multiclass"].predict(Xt)
    names = [bundle["classes"][int(i)] for i in class_ids]
    return prob, names

def predict_unsw(frame):
    # Apply the same one-hot encoding and column order used during training.
    X = frame[bundle["raw_cols"]].copy()
    X = pd.get_dummies(X, columns=bundle["cat_cols"]) if bundle["cat_cols"] else X
    X = X.reindex(columns=bundle["columns"], fill_value=0).astype(float)
    Xt = bundle["scaler"].transform(X)

    binary_model = bundle["rf_binary"]
    positive_index = list(binary_model.classes_).index(1)
    prob = binary_model.predict_proba(Xt)[:, positive_index]
    binary = binary_model.predict(Xt).astype(int)

    class_ids = bundle["rf_multiclass"].predict(Xt).astype(int)
    categories = np.array([bundle["classes"][int(i)] for i in class_ids], dtype=object)
    return prob, categories, binary

def generate_nsl_demo(count, attack_share, seed):
    rng = np.random.default_rng(seed)
    cols = bundle["raw_cols"]
    cats = set(bundle["cat_cols"])
    rows = []
    protocols = ["tcp", "udp", "icmp"]
    services = ["http", "private", "domain_u", "smtp", "ftp_data", "eco_i", "other", "ecr_i"]
    flags = ["SF", "S0", "REJ", "RSTR", "RSTO", "S1"]
    attack_n = int(round(count * attack_share))
    for i in range(count):
        attack = i < attack_n
        row = {}
        for c in cols:
            if c == "protocol_type": row[c] = rng.choice(protocols)
            elif c == "service": row[c] = rng.choice(services)
            elif c == "flag": row[c] = rng.choice(["S0","REJ","RSTO","S1"]) if attack else rng.choice(["SF","SF","SF","S1"])
            elif c in cats: row[c] = "normal"
            else: row[c] = 0.0
        def put(k,v):
            if k in row: row[k] = v
        if attack:
            put("duration", int(rng.integers(0,301))); put("src_bytes", int(rng.choice([0,0,12,40,5000,12000])))
            put("dst_bytes", int(rng.choice([0,0,20,100,3000]))); put("count", int(rng.integers(20,512)))
            put("srv_count", int(rng.integers(15,512))); put("serror_rate", float(rng.uniform(.55,1)))
            put("srv_serror_rate", float(rng.uniform(.55,1))); put("rerror_rate", float(rng.uniform(.2,1)))
            put("srv_rerror_rate", float(rng.uniform(.2,1))); put("same_srv_rate", float(rng.uniform(0,.35)))
            put("diff_srv_rate", float(rng.uniform(.55,1))); put("logged_in",0)
        else:
            put("duration", int(rng.integers(0,21))); put("src_bytes", int(rng.integers(50,2501)))
            put("dst_bytes", int(rng.integers(100,5001))); put("count", int(rng.integers(1,16)))
            put("srv_count", int(rng.integers(1,16))); put("serror_rate", float(rng.uniform(0,.08)))
            put("srv_serror_rate", float(rng.uniform(0,.08))); put("rerror_rate", float(rng.uniform(0,.05)))
            put("srv_rerror_rate", float(rng.uniform(0,.05))); put("same_srv_rate", float(rng.uniform(.75,1)))
            put("diff_srv_rate", float(rng.uniform(0,.15))); put("logged_in",1)
        rows.append(row)
    frame = pd.DataFrame(rows, columns=cols)
    return frame.sample(frac=1, random_state=seed).reset_index(drop=True)

def build_batch(source, count, scenario, category_filter, seed):
    if dataset_name == "UNSW-NB15":
        data = source.copy()
        if "label" not in data.columns:
            raise ValueError("The UNSW dataset must include its label column.")
        data["label"] = pd.to_numeric(data["label"], errors="coerce").fillna(0).astype(int)
        if "attack_cat" not in data.columns:
            data["attack_cat"] = np.where(data["label"] == 0, "Normal", "Attack")
        data["attack_cat"] = data["attack_cat"].fillna("Normal").replace("", "Normal")
        if category_filter != "All categories":
            if category_filter == "Normal":
                pool = data[data["label"] == 0]
            else:
                pool = data[data["attack_cat"].astype(str).str.strip() == category_filter]
        else:
            pool = data
        if pool.empty:
            raise ValueError("No rows found for this category in the selected dataset.")
        if scenario == "Mostly normal":
            normal_part, attack_part = .8, .2
        elif scenario == "Balanced traffic":
            normal_part, attack_part = .5, .5
        else:
            normal_part, attack_part = .2, .8
        normal_pool = pool[pool["label"] == 0]
        attack_pool = pool[pool["label"] == 1]
        if category_filter == "Normal":
            attack_part = 0
            normal_part = 1
        elif category_filter != "All categories":
            normal_part = 0
            attack_part = 1
        n_attack = min(len(attack_pool), int(round(count * attack_part)))
        n_normal = min(len(normal_pool), count - n_attack)
        remaining = count - n_attack - n_normal
        if remaining:
            extra_pool = pd.concat([attack_pool, normal_pool]).drop_duplicates()
            extra = extra_pool.sample(n=min(remaining,len(extra_pool)), random_state=seed)
        else:
            extra = pd.DataFrame(columns=pool.columns)
        parts = []
        if n_normal: parts.append(normal_pool.sample(n=n_normal, random_state=seed))
        if n_attack: parts.append(attack_pool.sample(n=n_attack, random_state=seed+1))
        if not extra.empty: parts.append(extra)
        chosen = pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)
        return chosen
    if source is not None:
        data = source.copy()
        # NSL-KDD test files commonly place the true attack label after the 41 features.
        label_col = "extra_0" if "extra_0" in data.columns else ("label" if "label" in data.columns else None)
        if label_col:
            labels = data[label_col].astype(str).str.strip().str.lower().str.rstrip(".")
            data = data.copy()
            data["_actual_attack"] = labels.ne("normal")
            if scenario == "Mostly normal":
                normal_share, attack_share = .8, .2
            elif scenario == "Balanced traffic":
                normal_share, attack_share = .5, .5
            else:
                normal_share, attack_share = .2, .8
            normal_pool = data[data["_actual_attack"] == False]
            attack_pool = data[data["_actual_attack"] == True]
            n_attack = min(len(attack_pool), int(round(count * attack_share)))
            n_normal = min(len(normal_pool), count - n_attack)
            remaining = count - n_attack - n_normal
            pieces = []
            if n_normal: pieces.append(normal_pool.sample(n=n_normal, random_state=seed))
            if n_attack: pieces.append(attack_pool.sample(n=n_attack, random_state=seed+1))
            if remaining:
                spare = data.drop(index=pd.concat(pieces).index) if pieces else data
                if len(spare): pieces.append(spare.sample(n=min(remaining,len(spare)), random_state=seed+2))
            chosen = pd.concat(pieces).sample(frac=1, random_state=seed).reset_index(drop=True)
            return chosen.drop(columns=["_actual_attack"])
        if len(data) < count: count = len(data)
        return data.sample(n=count, random_state=seed).reset_index(drop=True)
    return generate_nsl_demo(count, .2 if scenario=="Mostly normal" else (.5 if scenario=="Balanced traffic" else .8), seed)

st.markdown('<div class="section-label">2. Traffic replay settings</div>', unsafe_allow_html=True)
if dataset_name == "UNSW-NB15" and dataset_df is not None:
    categories = ["All categories", "Normal"] + sorted([str(x) for x in dataset_df["attack_cat"].dropna().unique() if str(x).strip() and str(x).lower()!="normal"])
else:
    categories = ["All categories"]
scenario_col, count_col, category_col = st.columns([1.3,1,1.2])
with scenario_col:
    scenario = st.selectbox("Traffic pattern", ["Mostly normal", "Balanced traffic", "Attack-heavy"])
with count_col:
    count = st.slider("Connections to replay", min_value=10, max_value=500, value=50, step=10)
with category_col:
    category_filter = st.selectbox("Focus on attack type", categories)

seed = st.number_input("Replay seed (change this to get a different sample)", min_value=1, max_value=999999, value=42, step=1)
generate = st.button("▶ Generate / Replay traffic", type="primary", use_container_width=True)

if dataset_name == "UNSW-NB15" and dataset_df is None:
    st.warning("Upload UNSW_NB15_testing-set.csv to the root of your Hugging Face Space, then refresh this app. You can also upload it above.")
    st.stop()

if generate or "replay_batch" not in st.session_state or st.session_state.get("replay_dataset") != dataset_name:
    try:
        with st.spinner("Selecting dataset records and running the trained model..."):
            chosen = build_batch(dataset_df, count, scenario, category_filter, int(seed))
            if dataset_name == "UNSW-NB15":
                probs, categories_pred, binary_pred = predict_unsw(chosen)
                result = chosen[["id","proto","service","state","attack_cat","label"]].copy() if "id" in chosen else chosen[["proto","service","state","attack_cat","label"]].copy()
                result = result.rename(columns={"attack_cat":"Actual category","label":"Actual label"})
                result["Actual traffic"] = np.where(pd.to_numeric(chosen["label"],errors="coerce").fillna(0).astype(int).values==1,"Attack","Normal")
                result["Predicted category"] = categories_pred
                result["Predicted label"] = binary_pred
                result["Attack probability"] = probs
                result["Verdict"] = np.where(binary_pred==1,"Attack","Normal")
            else:
                probs, categories_pred = predict_nsl(chosen)
                result = chosen.copy()
                result["Predicted category"] = categories_pred
                result["Attack probability"] = probs
                result["Verdict"] = np.where(probs>=.5,"Attack","Normal")
                label_col = "extra_0" if "extra_0" in chosen.columns else ("label" if "label" in chosen.columns else None)
                if label_col:
                    actual_labels = chosen[label_col].astype(str).str.strip().str.rstrip(".")
                    result["Actual category"] = actual_labels.values
                    result["Actual traffic"] = np.where(actual_labels.str.lower().eq("normal"),"Normal","Attack")
                else:
                    result["Actual traffic"] = "Illustrative demo (no true labels)"
            st.session_state["replay_batch"] = result.reset_index(drop=True)
            st.session_state["replay_dataset"] = dataset_name
    except Exception as exc:
        st.error(f"Could not generate traffic replay: {exc}")
        st.stop()

result = st.session_state["replay_batch"].copy()
if dataset_name == "UNSW-NB15":
    threshold = st.slider("Alert threshold (attack probability)", 0.10, 0.90, 0.50, 0.05)
    result["Verdict"] = np.where(result["Attack probability"] >= threshold, "Attack", "Normal")
else:
    threshold = st.slider("Alert threshold (attack probability)", 0.10, 0.90, 0.50, 0.05)
    result["Verdict"] = np.where(result["Attack probability"] >= threshold, "Attack", "Normal")

total = len(result)
alerts = int((result["Verdict"]=="Attack").sum())
normal = total-alerts
actual_attacks = int((result["Actual traffic"]=="Attack").sum()) if "Actual traffic" in result and dataset_name=="UNSW-NB15" else None

st.markdown(f"**Data source:** {source_name if dataset_df is not None else 'Illustrative NSL-KDD feature simulator'} · **Mode:** {scenario} · **Records:** {total:,}")
m1,m2,m3,m4 = st.columns(4)
m1.metric("Connections replayed",f"{total:,}")
m2.metric("Model flagged",f"{alerts:,}")
m3.metric("Model marked normal",f"{normal:,}")
m4.metric("Actual attacks in sample",f"{actual_attacks:,}" if actual_attacks is not None else "Not available")

st.markdown('<div class="monitor"><div class="monitor-title">NETWORK TRAFFIC MONITOR</div>',unsafe_allow_html=True)
for i,row in result.head(30).iterrows():
    is_attack=row["Verdict"]=="Attack"
    dot="alert-dot" if is_attack else "normal-dot"
    text_class="alert-text" if is_attack else "normal-text"
    actual = str(row.get("Actual traffic",""))
    prob=float(row["Attack probability"])*100
    st.markdown(
        f'<div class="connection-row"><div class="connection-id {dot}">{i+1}</div>'
        f'<div class="{text_class}">{row["Verdict"]}</div>'
        f'<div class="prob-text">{prob:.1f}% attack probability</div>'
        f'<div class="actual-text">Actual: {actual}</div></div>',
        unsafe_allow_html=True,
    )
if len(result)>30:
    st.caption(f"Showing first 30 of {len(result)} connections in the monitor. Use the table and filters below for all records.")
st.markdown('</div>',unsafe_allow_html=True)

st.markdown('<div class="section-label">3. Understand the results</div>',unsafe_allow_html=True)
st.markdown('<div class="help-card">🟢 <b>Normal:</b> the model did not cross the alert threshold. &nbsp; 🔴 <b>Attack:</b> the model crossed the threshold. <br> <b>Attack probability</b> is the model confidence score for the attack class; it is not a guarantee. <br><b>Actual traffic</b> is the dataset label, available for UNSW-NB15 test records.</div>',unsafe_allow_html=True)

chart1,chart2=st.columns(2)
with chart1:
    st.subheader("Predicted traffic split")
    st.bar_chart(result["Verdict"].value_counts())
with chart2:
    st.subheader("Attack category distribution")
    category_col_name="Predicted category"
    st.bar_chart(result[category_col_name].astype(str).value_counts())

if dataset_name=="UNSW-NB15" and "Actual label" in result:
    from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix
    actual=pd.to_numeric(result["Actual label"],errors="coerce").fillna(0).astype(int)
    pred=(result["Attack probability"].values>=threshold).astype(int)
    st.subheader("How closely did the model match the known test labels?")
    a1,a2,a3,a4=st.columns(4)
    a1.metric("Replay accuracy",f"{accuracy_score(actual,pred):.1%}")
    a2.metric("Precision",f"{precision_score(actual,pred,zero_division=0):.1%}")
    a3.metric("Recall",f"{recall_score(actual,pred,zero_division=0):.1%}")
    a4.metric("F1-score",f"{f1_score(actual,pred,zero_division=0):.1%}")
    cm=confusion_matrix(actual,pred,labels=[0,1])
    st.caption("Confusion matrix: rows are actual labels; columns are model predictions.")
    st.dataframe(pd.DataFrame(cm,index=["Actual normal","Actual attack"],columns=["Predicted normal","Predicted attack"]),use_container_width=True)

st.markdown('<div class="section-label">4. Explore an individual connection</div>',unsafe_allow_html=True)
connection_index=st.selectbox("Choose a connection",options=list(range(total)),format_func=lambda x:f"Connection {x+1}")
selected=result.iloc[connection_index]
status="🔴 Potential attack" if selected["Verdict"]=="Attack" else "🟢 Likely normal"
st.markdown(f'<div class="detail-card"><h3>{status}</h3><p><b>Predicted category:</b> {selected["Predicted category"]}</p><p><b>Attack probability:</b> {float(selected["Attack probability"])*100:.2f}%</p><p><b>Dataset actual result:</b> {selected.get("Actual traffic","Not available")}</p></div>',unsafe_allow_html=True)
with st.expander("Show the selected connection's raw feature values"):
    st.json({str(k): (v.item() if hasattr(v,"item") else v) for k,v in selected.to_dict().items()})

st.markdown('<div class="section-label">5. Filter and download records</div>',unsafe_allow_html=True)
filter_choice=st.selectbox("Show",["All connections","Only predicted attacks","Only predicted normal"])
filtered=result
if filter_choice=="Only predicted attacks": filtered=result[result["Verdict"]=="Attack"]
elif filter_choice=="Only predicted normal": filtered=result[result["Verdict"]=="Normal"]
display=filtered.copy()
display["Attack probability"]=(display["Attack probability"]*100).round(2).astype(str)+"%"
st.dataframe(display,use_container_width=True,hide_index=True)
st.download_button("⬇ Download replay results (CSV)",data=filtered.to_csv(index=False).encode("utf-8"),file_name=f"{dataset_name.lower().replace('-','_')}_traffic_replay.csv",mime="text/csv")

with st.expander("Upload a different test file for analysis"):
    if dataset_name=="UNSW-NB15":
        custom=st.file_uploader("Upload UNSW-NB15 test CSV",type=["csv"],key="custom_unsw_analysis")
        if custom is not None:
            try:
                frame=pd.read_csv(custom,low_memory=False)
                missing=[c for c in bundle["feature_cols"] if c not in frame.columns]
                if missing: st.error("Missing columns: "+", ".join(missing[:10]))
                else:
                    p,cats,binary=predict_unsw(frame)
                    out=pd.DataFrame({"Predicted attack":binary,"Predicted category":cats,"Attack probability":p})
                    st.success(f"Analysed {len(out):,} records.")
                    st.dataframe(out.head(300),use_container_width=True)
                    st.download_button("Download custom-file predictions",out.to_csv(index=False).encode(),file_name="unsw_custom_predictions.csv")
            except Exception as exc: st.error(f"Analysis failed: {exc}")
    else:
        custom=st.file_uploader("Upload NSL-KDD test CSV/TXT",type=["csv","txt"],key="custom_nsl_analysis")
        if custom is not None:
            try:
                frame=pd.read_csv(custom,header=None,skipinitialspace=True)
                first={str(v).strip().lower().replace(" ","_") for v in frame.iloc[0].tolist()}
                if "duration" in first and "protocol_type" in first: frame=frame.iloc[1:].reset_index(drop=True)
                frame=frame.iloc[:,:len(bundle["raw_cols"])].copy()
                frame.columns=bundle["raw_cols"]
                p,cats=predict_nsl(frame)
                out=pd.DataFrame({"Predicted category":cats,"Attack probability":p,"Verdict":np.where(p>=.5,"Attack","Normal")})
                st.success(f"Analysed {len(out):,} records.")
                st.dataframe(out.head(300),use_container_width=True)
                st.download_button("Download custom-file predictions",out.to_csv(index=False).encode(),file_name="nsl_custom_predictions.csv")
            except Exception as exc: st.error(f"Analysis failed: {exc}")
