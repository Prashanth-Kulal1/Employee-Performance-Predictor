import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# -------------------------
# LOAD MODEL
# -------------------------
model = joblib.load("models/model.pkl")

# -------------------------
# PAGE CONFIG
# -------------------------
st.set_page_config(
    page_title="Employee Performance Predictor",
    layout="wide"
)

# -------------------------
# SIDEBAR
# -------------------------
st.sidebar.title("📊 Employee Performance Predictor")
st.sidebar.markdown("Predict employee performance using AI")

# -------------------------
# TITLE
# -------------------------
st.title("👨‍💼 Employee Performance Prediction System")
st.markdown("Enter employee details below:")

# -------------------------
# INPUT FIELDS
# -------------------------
col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 20, 60, 30)
    experience = st.slider("Experience (years)", 0, 25, 5)
    salary = st.number_input("Salary", 20000, 200000, 50000)

with col2:
    training_hours = st.slider("Training Hours", 0, 120, 40)
    projects_completed = st.slider("Projects Completed", 0, 30, 5)
    department = st.selectbox("Department", ["HR", "IT", "Sales"])

# -------------------------
# CREATE INPUT DATAFRAME
# -------------------------
input_df = pd.DataFrame([{
    'age': age,
    'experience': experience,
    'salary': salary,
    'training_hours': training_hours,
    'projects_completed': projects_completed,
    'department_HR': 1 if department == "HR" else 0,
    'department_IT': 1 if department == "IT" else 0,
    'department_Sales': 1 if department == "Sales" else 0
}])

# -------------------------
# PREDICT BUTTON
# -------------------------
if st.button("Predict Performance"):

    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]

    classes = model.classes_
    prob_dict = dict(zip(classes, probabilities))

    confidence = prob_dict[prediction] * 100

    # -------------------------
    # RESULT
    # -------------------------
    st.subheader("Prediction Result:")

    if prediction == "Low":
        st.error(f"🔴 Low Performance ({confidence:.2f}% confidence)")
    elif prediction == "Medium":
        st.warning(f"🟡 Medium Performance ({confidence:.2f}% confidence)")
    else:
        st.success(f"🟢 High Performance ({confidence:.2f}% confidence)")

    # -------------------------
    # COMPACT CENTERED CHART
    # -------------------------
    st.subheader("Prediction Confidence")

    ordered_labels = ["Low", "Medium", "High"]
    ordered_probs = [prob_dict.get(label, 0) for label in ordered_labels]

    # 👉 Center layout trick
    col_left, col_center, col_right = st.columns([1, 2, 1])

    with col_center:
        fig, ax = plt.subplots(figsize=(4, 2.5))

        ax.bar(ordered_labels, ordered_probs)

        ax.set_title("Confidence", fontsize=10)
        ax.set_ylim(0, 1)
        ax.tick_params(labelsize=8)

        st.pyplot(fig)

# -------------------------
# MODEL INSIGHTS SECTION
# -------------------------
st.markdown("---")
st.subheader("📊 Model Insights")

with st.expander("View Model Analysis"):

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Confusion Matrix")
        st.image("images/confusion_matrix.png", use_container_width=True)

    with col2:
        st.markdown("### Feature Importance")
        st.image("images/feature_importance.png", use_container_width=True)