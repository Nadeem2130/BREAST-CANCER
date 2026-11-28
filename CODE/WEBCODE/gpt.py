import streamlit as st
import pickle
import numpy as np

# Load Model
with open("breast.pkl", "rb") as file:
   model = pickle.load(file)

st.set_page_config(
    page_title="Breast Cancer Prediction",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 Breast Cancer Prediction System")
st.write("Fill in the patient's details below.")

col1, col2 = st.columns(2)

with col1:

    age = st.number_input("Age", min_value=18, max_value=100, value=35)

    tumor_size = st.number_input(
        "Tumor Size (cm)",
        min_value=0.1,
        max_value=20.0,
        value=2.0,
        step=0.1
    )

    breast_lump = st.selectbox(
        "Breast Lump",
        [0,1],
        format_func=lambda x: "Yes" if x==1 else "No"
    )

    birads = st.selectbox("BI-RADS Score",[1,2,3,4,5])

    family_history = st.selectbox(
        "Family History",
        [0,1],
        format_func=lambda x:"Yes" if x==1 else "No"
    )

    menopause = st.selectbox(
        "Menopause",
        [0,1],
        format_func=lambda x:"Yes" if x==1 else "No"
    )

with col2:

    lymph = st.selectbox(
        "Lymph Node Involvement",
        [0,1],
        format_func=lambda x:"Yes" if x==1 else "No"
    )

    er = st.selectbox(
        "ER Status",
        [0,1],
        format_func=lambda x:"Positive" if x==1 else "Negative"
    )

    pr = st.selectbox(
        "PR Status",
        [0,1],
        format_func=lambda x:"Positive" if x==1 else "Negative"
    )

    her2 = st.selectbox(
        "HER2 Status",
        [0,1],
        format_func=lambda x:"Positive" if x==1 else "Negative"
    )

    ki67 = st.number_input(
        "Ki67 Index (%)",
        min_value=0,
        max_value=100,
        value=20
    )

    pain = st.selectbox(
        "Breast Pain",
        [0,1],
        format_func=lambda x:"Yes" if x==1 else "No"
    )

if st.button("Predict"):

    features = np.array([[

        age,
        tumor_size,
        breast_lump,
        birads,
        family_history,
        menopause,
        lymph,
        er,
        pr,
        her2,
        ki67,
        pain

    ]])

    prediction = model.predict(features)[0]

    probability = model.predict_proba(features)

    st.divider()

    if prediction == 1:
        st.error("🔴 High Risk of Breast Cancer")
    else:
        st.success("🟢 Low Risk / Benign")

    st.subheader("Prediction Probability")

    st.progress(float(probability[0][1]))

    st.write(f"Benign : **{probability[0][0]*100:.2f}%**")
    st.write(f"Malignant : **{probability[0][1]*100:.2f}%**")