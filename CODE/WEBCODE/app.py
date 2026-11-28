import streamlit as st
import pickle
import numpy as np
import warnings
warnings.filterwarnings("ignore")

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Breast Cancer Prediction",
    page_icon="🎗️",
    layout="centered",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Background */
    .stApp { background: #1a0a12; }

    /* Main card */
    .main-card {
        background: linear-gradient(135deg, #2d0a1f 0%, #1a0a12 100%);
        border: 1px solid #c2185b55;
        border-radius: 18px;
        padding: 2rem 2.5rem;
        margin-bottom: 1.5rem;
    }

    /* Section headers */
    .section-label {
        color: #f48fb1;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 0.5rem;
        margin-top: 1.2rem;
    }

    /* Result boxes */
    .result-malignant {
        background: linear-gradient(135deg, #7b1228, #b71c1c);
        border-left: 5px solid #ef5350;
        border-radius: 14px;
        padding: 1.5rem 2rem;
        text-align: center;
    }
    .result-benign {
        background: linear-gradient(135deg, #0d3d26, #1b5e20);
        border-left: 5px solid #66bb6a;
        border-radius: 14px;
        padding: 1.5rem 2rem;
        text-align: center;
    }
    .result-title { font-size: 2rem; font-weight: 800; margin: 0; }
    .result-sub   { font-size: 0.9rem; opacity: 0.85; margin-top: 0.3rem; }

    /* Probability bar label */
    .prob-label {
        color: #e0e0e0;
        font-size: 0.82rem;
        margin-bottom: 2px;
    }

    /* Disclaimer */
    .disclaimer {
        background: #ffffff08;
        border: 1px solid #ffffff15;
        border-radius: 10px;
        padding: 0.9rem 1.2rem;
        color: #aaa;
        font-size: 0.78rem;
        margin-top: 1rem;
    }

    /* Streamlit widget label overrides */
    label { color: #e0cece !important; }
    .stSlider > div { color: #e0cece; }
    .stSelectbox > div { color: #e0cece; }
</style>
""", unsafe_allow_html=True)


# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    with open("breast.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()


# ── Header ───────────────────────────────────────────────────────────────────
st.markdown("## 🎗️ Breast Cancer Prediction")
st.markdown(
    "<p style='color:#f48fb1; margin-top:-0.4rem; margin-bottom:1.5rem;'>"
    "Fill in the clinical parameters below and click <b>Predict</b> to get the result.</p>",
    unsafe_allow_html=True
)


# ── Input form ────────────────────────────────────────────────────────────────
with st.form("prediction_form"):

    # ── Patient Demographics ─────────────────────────────────────
    st.markdown('<p class="section-label">👤 Patient Demographics</p>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        age = st.slider("Age", min_value=20, max_value=90, value=45, step=1)
    with c2:
        menopause = st.selectbox("Menopause Status", options=[0, 1],
                                 format_func=lambda x: "Pre-menopausal" if x == 0 else "Post-menopausal")

    # ── Tumor Characteristics ────────────────────────────────────
    st.markdown('<p class="section-label">🔬 Tumor Characteristics</p>', unsafe_allow_html=True)
    c3, c4 = st.columns(2)
    with c3:
        tumor_size = st.slider("Tumor Size (cm)", min_value=0.1, max_value=10.0, value=2.0, step=0.1)
    with c4:
        bi_rads = st.selectbox("BI-RADS Score", options=[1, 2, 3, 4, 5],
                               format_func=lambda x: f"BI-RADS {x}")
    
    c5, c6 = st.columns(2)
    with c5:
        breast_lump = st.selectbox("Breast Lump", options=[0, 1],
                                   format_func=lambda x: "Absent" if x == 0 else "Present")
    with c6:
        breast_pain = st.selectbox("Breast Pain", options=[0, 1],
                                   format_func=lambda x: "No" if x == 0 else "Yes")

    # ── Biomarkers ───────────────────────────────────────────────
    st.markdown('<p class="section-label">🧬 Biomarkers & Receptor Status</p>', unsafe_allow_html=True)
    c7, c8, c9 = st.columns(3)
    with c7:
        er_status = st.selectbox("ER Status", options=[0, 1],
                                 format_func=lambda x: "Negative" if x == 0 else "Positive")
    with c8:
        pr_status = st.selectbox("PR Status", options=[0, 1],
                                 format_func=lambda x: "Negative" if x == 0 else "Positive")
    with c9:
        her2_status = st.selectbox("HER2 Status", options=[0, 1],
                                   format_func=lambda x: "Negative" if x == 0 else "Positive")

    ki67 = st.slider("Ki67 Index (%)", min_value=0, max_value=100, value=20, step=1,
                     help="Proliferation marker — higher values suggest more aggressive tumor.")

    # ── Clinical History ─────────────────────────────────────────
    st.markdown('<p class="section-label">📋 Clinical History</p>', unsafe_allow_html=True)
    c10, c11 = st.columns(2)
    with c10:
        family_history = st.selectbox("Family History of Breast Cancer", options=[0, 1],
                                      format_func=lambda x: "No" if x == 0 else "Yes")
    with c11:
        lymph_node = st.selectbox("Lymph Node Involvement", options=[0, 1],
                                  format_func=lambda x: "No" if x == 0 else "Yes")

    submitted = st.form_submit_button("🔍 Predict", use_container_width=True)


# ── Prediction ────────────────────────────────────────────────────────────────
if submitted:
    features = np.array([[
        age, tumor_size, breast_lump, bi_rads,
        family_history, menopause, lymph_node,
        er_status, pr_status, her2_status,
        ki67, breast_pain
    ]])

    prediction   = model.predict(features)[0]
    proba        = model.predict_proba(features)[0]
    benign_prob  = proba[0] * 100
    malignant_prob = proba[1] * 100

    st.markdown("---")

    if prediction == 1:
        st.markdown(f"""
        <div class="result-malignant">
            <p class="result-title">⚠️ Malignant</p>
            <p class="result-sub">The model indicates a <b>malignant</b> tumor with
            <b>{malignant_prob:.1f}%</b> confidence.</p>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-benign">
            <p class="result-title">✅ Benign</p>
            <p class="result-sub">The model indicates a <b>benign</b> tumor with
            <b>{benign_prob:.1f}%</b> confidence.</p>
        </div>""", unsafe_allow_html=True)

    # Probability bars
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<p class="prob-label">🟢 Probability — Benign</p>', unsafe_allow_html=True)
    st.progress(benign_prob / 100)
    st.caption(f"{benign_prob:.1f}%")

    st.markdown('<p class="prob-label">🔴 Probability — Malignant</p>', unsafe_allow_html=True)
    st.progress(malignant_prob / 100)
    st.caption(f"{malignant_prob:.1f}%")

    # Input summary expander
    with st.expander("📊 Input Summary"):
        import pandas as pd
        summary = {
            "Age": age, "Tumor Size (cm)": tumor_size,
            "Breast Lump": "Present" if breast_lump else "Absent",
            "BI-RADS": bi_rads,
            "Family History": "Yes" if family_history else "No",
            "Menopause": "Post" if menopause else "Pre",
            "Lymph Node Involvement": "Yes" if lymph_node else "No",
            "ER Status": "Positive" if er_status else "Negative",
            "PR Status": "Positive" if pr_status else "Negative",
            "HER2 Status": "Positive" if her2_status else "Negative",
            "Ki67 Index (%)": ki67,
            "Breast Pain": "Yes" if breast_pain else "No",
        }
        st.table(pd.DataFrame(summary.items(), columns=["Feature", "Value"]))

    # Disclaimer
    # st.markdown("""
    # <div class="disclaimer">
    #     ⚠️ <b>Disclaimer:</b> This tool is for <b>educational purposes only</b> and is not a substitute
    #     for professional medical advice, diagnosis, or treatment. Always consult a qualified
    #     healthcare provider for clinical decisions.
    # </div>""", unsafe_allow_html=True)
