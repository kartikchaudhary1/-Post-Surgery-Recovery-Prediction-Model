import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
from streamlit_extras.colored_header import colored_header
from streamlit_extras.add_vertical_space import add_vertical_space

# Load the model
try:
    model = joblib.load("recovery_model.pkl")
except Exception as e:
    st.error(f"❌ Could not load model: {e}")
    st.stop()

# --- Page Setup ---
st.set_page_config(page_title="Recovery Duration Predictor", page_icon="🩺", layout="centered")

# --- Custom CSS Styling ---
st.markdown("""
    <style>
        body {
            background: linear-gradient(to bottom right, #f2f9ff, #e6f0ff);
        }
        .stApp {
            background-color: transparent;
        }
        .main-title {
            text-align: center;
            font-size: 2.5em;
            color: #0A66C2;
            font-weight: bold;
        }
        .stButton>button {
            background-color: #0A66C2;
            color: white;
            font-weight: bold;
            border-radius: 10px;
            padding: 0.6em 2em;
            font-size: 1em;
        }
        .stButton>button:hover {
            background-color: #004a99;
        }
        .block-container {
            padding: 2rem 2rem;
            background-color: #ffffffdd;
            border-radius: 15px;
            box-shadow: 0 0 10px rgba(0,0,0,0.05);
        }
        .stNumberInput, .stSelectbox, .stSlider {
            border-radius: 8px !important;
        }
        h1, h2, h3 {
            color: #003366;
        }
    </style>
""", unsafe_allow_html=True)

# --- App Title ---
st.markdown('<div class="main-title">🩺 Post-Surgery Recovery Duration Predictor</div>', unsafe_allow_html=True)

# --- Sidebar ---
with st.sidebar:
    colored_header("⚙️ Settings", description="Adjust app behavior", color_name="blue-70")
    real_time = st.checkbox("⚡ Real-time Prediction (no submit)", value=False)
    add_vertical_space(2)
    st.markdown("""<p style='font-size: 0.9em;'>Created with ❤️ for medical insights.</p>""", unsafe_allow_html=True)

# --- Input Form ---
colored_header("📝 Enter Patient Details", description=None, color_name="blue-60")


def get_user_input():
    age = st.number_input("Age", min_value=0, max_value=120, value=30)
    bmi = st.number_input("BMI", min_value=10.0, max_value=50.0, value=22.0)
    gender = st.selectbox("Gender", ["Male", "Female"])
    smoking = st.selectbox("Smoking Status", ["Never", "Former", "Current"])
    surgery_type = st.selectbox("Surgery Type", ["Orthopedic", "Cardiac", "General", "Neuro", "ENT"])
    if surgery_type == "Neuro":
        max_duration = 1440  # 24 hours
    else:
        max_duration = 300  # 5 hours default
    duration = st.slider("Surgery Duration (minutes)", 30, 1440, 90)
    conditions = st.selectbox("Pre-existing Conditions", ["None", "Diabetes", "Hypertension", "Both"])
    complications = st.selectbox("Post-Op Complications", ["None", "Minor", "Major", "Severe"])
    return age, bmi, gender, smoking, surgery_type, duration, conditions, complications


def engineer_features(age, bmi, gender, smoking, surgery_type, duration, conditions, complications):
    age_group = pd.cut([age], bins=[0, 30, 60, 120], labels=["Young", "Middle-aged", "Senior"])[0]
    bmi_category = (
        "Underweight" if bmi < 18.5 else
        "Normal" if bmi < 25 else
        "Overweight" if bmi < 30 else "Obese"
    )
    risk_score = (
        (2 if smoking == "Current" else 1 if smoking == "Former" else 0) +
        (2 if conditions == "Both" else 1 if conditions in ["Diabetes", "Hypertension"] else 0)
    )
    surgery_efficiency = duration / bmi if bmi != 0 else 0

    return pd.DataFrame([{
        "Age": age,
        "BMI": bmi,
        "Gender": gender,
        "Smoking_Status": smoking,
        "Surgery_Type": surgery_type,
        "Surgery_Duration_Minutes": duration,
        "Pre_existing_Conditions": conditions,
        "Post_Op_Complications": complications,
        "Age_Group": age_group,
        "BMI_Category": bmi_category,
        "Risk_Score": risk_score,
        "Surgery_Efficiency": surgery_efficiency
    }])


def predict_and_display(input_df):
    try:
        prediction = model.predict(input_df)[0]
        st.success(f"⏳ Estimated Recovery Duration: **{prediction:.2f} days**")

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prediction,
            title={'text': "Recovery Duration (days)"},
            gauge={'axis': {'range': [0, 40]}, 'bar': {'color': "royalblue"}}
        ))
        st.plotly_chart(fig)
    except Exception as e:
        st.error(f"❌ Prediction failed: {e}")

# --- Main Interface ---
if real_time:
    inputs = get_user_input()
    input_df = engineer_features(*inputs)
    predict_and_display(input_df)
else:
    with st.form("prediction_form"):
        inputs = get_user_input()
        submit = st.form_submit_button("🔍 Predict")
    if submit:
        input_df = engineer_features(*inputs)
        predict_and_display(input_df)

# --- Batch Prediction ---
st.markdown("---")
colored_header("📁 Upload CSV for Batch Predictions", description=None, color_name="blue-50")

sample_csv = pd.DataFrame({
    "Age": [30],
    "BMI": [22.0],
    "Gender": ["Male"],
    "Smoking_Status": ["Never"],
    "Surgery_Type": ["Orthopedic"],
    "Surgery_Duration_Minutes": [90],
    "Pre_existing_Conditions": ["None"],
    "Post_Op_Complications": ["None"]
})
st.download_button("📥 Download Sample CSV", sample_csv.to_csv(index=False), "sample_input.csv")

uploaded_file = st.file_uploader("Upload a CSV file with patient data", type="csv")

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        df["Age_Group"] = pd.cut(df["Age"], bins=[0, 30, 60, 120], labels=["Young", "Middle-aged", "Senior"])
        df["BMI_Category"] = df["BMI"].apply(lambda bmi: (
            "Underweight" if bmi < 18.5 else
            "Normal" if bmi < 25 else
            "Overweight" if bmi < 30 else "Obese"
        ))
        df["Risk_Score"] = (
            df["Smoking_Status"].map({"Current": 2, "Former": 1}).fillna(0) +
            df["Pre_existing_Conditions"].map({"Both": 2, "Diabetes": 1, "Hypertension": 1}).fillna(0)
        )
        df["Surgery_Efficiency"] = df["Surgery_Duration_Minutes"] / df["BMI"]

        predictions = model.predict(df)
        df["Predicted_Recovery_Days"] = predictions
        st.success("✅ Predictions generated!")
        st.dataframe(df)

        st.download_button("📤 Download Predictions CSV", df.to_csv(index=False), "recovery_predictions.csv")
    except Exception as e:
        st.error(f"❌ Error during batch prediction: {e}")
        
