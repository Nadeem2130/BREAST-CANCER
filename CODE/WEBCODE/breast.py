import streamlit as st
import pandas as pd
import pickle

# Load Model
with open("breast.pkl", "rb") as file:
    breast_cancer_model = pickle.load(file)


# Prediction Function
def breast_cancer_prediction(input_data):
    input_df = pd.DataFrame([input_data])

    prediction = breast_cancer_model.predict(input_df)

    # Change this according to your model labels
    if prediction[0] == 1:
        return "The breast cancer is malignant."
    else:
        return "The breast cancer is benign."


# Main Function
def main():

    st.title("🩺 Breast Cancer Prediction Web App")

    st.header("Enter Patient Details")

    Age = st.number_input("Age", min_value=18, max_value=120, value=35)

    Tumor_Size_cm = st.number_input(
        "Tumor Size (cm)",
        min_value=0.0,
        max_value=10.0,
        value=2.0,
        step=0.1,
    )

    Breast_Lump = st.selectbox(
        "Breast Lump",
        [0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No",
    )

    BI_RADS = st.selectbox("BI-RADS", [1, 2, 3, 4, 5])

    Family_History = st.selectbox(
        "Family History",
        [0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No",
    )

    Menopause = st.selectbox(
        "Menopause",
        [0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No",
    )

    Lymph_Node_Involvement = st.selectbox(
        "Lymph Node Involvement",
        [0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No",
    )

    ER_Status = st.selectbox(
        "ER Status",
        [0, 1],
        format_func=lambda x: "Positive" if x == 1 else "Negative",
    )

    PR_Status = st.selectbox(
        "PR Status",
        [0, 1],
        format_func=lambda x: "Positive" if x == 1 else "Negative",
    )

    HER2_Status = st.selectbox(
        "HER2 Status",
        [0, 1],
        format_func=lambda x: "Positive" if x == 1 else "Negative",
    )

    Ki67_Index = st.number_input(
        "Ki67 Index",
        min_value=0,
        max_value=100,
        value=45,
    )

    Breast_Pain = st.selectbox(
        "Breast Pain",
        [0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No",
    )

    if st.button("Predict"):

        input_data = {
            "Age": Age,
            "Tumor_Size_cm": Tumor_Size_cm,
            "Breast_Lump": Breast_Lump,
            "BI_RADS": BI_RADS,
            "Family_History": Family_History,
            "Menopause": Menopause,
            "Lymph_Node_Involvement": Lymph_Node_Involvement,
            "ER_Status": ER_Status,
            "PR_Status": PR_Status,
            "HER2_Status": HER2_Status,
            "Ki67_Index": Ki67_Index,
            "Breast_Pain": Breast_Pain,
        }

        diagnosis = breast_cancer_prediction(input_data)

        if "malignant" in diagnosis.lower():
            st.error(diagnosis)
        else:
            st.success(diagnosis)


if __name__ == "__main__":
    main()