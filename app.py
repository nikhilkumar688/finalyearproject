import streamlit as st
import pickle
import numpy as np
import pandas as pd
import sqlite3
from datetime import datetime

st.set_page_config(
    page_title="Diabetes Risk Stratification System",
    page_icon="🩺",
    layout="wide"
)

# ---------------- RELATIONAL DATABASE ARCHITECTURE ----------------
def init_db():
    conn = sqlite3.connect('patient_audits.db')
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS system_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            algorithm TEXT,
            age INTEGER,
            glucose REAL,
            bmi REAL,
            probability TEXT,
            diagnosis TEXT
        )
    ''')
    conn.commit()
    conn.close()

def commit_diagnostic_log(algorithm, age, glucose, bmi, probability, diagnosis):
    conn = sqlite3.connect('patient_audits.db')
    c = conn.cursor()
    c.execute('''
        INSERT INTO system_logs (timestamp, algorithm, age, glucose, bmi, probability, diagnosis)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    ''', (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), algorithm, age, glucose, bmi, f"{probability:.2%}", diagnosis))
    conn.commit()
    conn.close()

# Initialize localized database instances
init_db()

# ---------------- SECURE MODEL LOADER ----------------
@st.cache_resource
def load_pipeline_components():
    try:
        rf_core = pickle.load(open('model.pkl', 'rb'))
        lr_core = pickle.load(open('logistic.pkl', 'rb'))
        system_scaler = pickle.load(open('scaling.pkl', 'rb'))
        system_imputer = pickle.load(open('imputer.pkl', 'rb'))
        return rf_core, lr_core, system_scaler, system_imputer
    except FileNotFoundError as e:
        # Graceful fallback configuration if app runs before train.py saves files
        return None, None, None, None

rf_engine, lr_engine, scaler, imputer = load_pipeline_components()

# ---------------- APPLICATION INTERFACE MAIN CONTAINER ----------------
st.markdown("<h1 style='text-align: center; color: #1E3A8A;'>🩺 Intelligence-Based Diabetes Risk System</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #4B5563; font-size:1.1em;'>8th Semester Major Capstone Project System | Haldia Institute of Technology</p>", unsafe_allow_html=True)
st.write("---")

# Split graphic layout design paneling
left_panel, right_panel = st.columns([2, 1])

with left_panel:
    st.subheader("📋 Patient Clinical Matrix Entry Form")
    
    # Input parameter input distribution grid
    col1, col2 = st.columns(2)
    with col1:
        pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=0, step=1)
        glucose = st.number_input("Glucose Concentration (mg/dL)", min_value=0, max_value=300, value=120, help="Entering 0 will automatically engage the system's KNN data-imputer engine.")
        blood_pressure = st.number_input("Diastolic Blood Pressure (mmHg)", min_value=0, max_value=150, value=80)
        skin_thickness = st.number_input("Triceps Skin Fold Thickness (mm)", min_value=0, max_value=100, value=20)
        
    with col2:
        insulin = st.number_input("2-Hour Serum Insulin (μU/mL)", min_value=0, max_value=900, value=80)
        bmi = st.number_input("Body Mass Index (BMI - kg/m²)", min_value=0.0, max_value=70.0, value=25.0, format="%.1f")
        dpf = st.number_input("Diabetes Pedigree Function Profile", min_value=0.0, max_value=3.0, value=0.5, format="%.3f")
        age = st.number_input("Patient Baseline Age (Years)", min_value=1, max_value=120, value=30, step=1)

    st.markdown("### ⚙️ Pipeline Model-Switch Execution Controls")
    selected_algo = st.selectbox(
        "Choose Target Core Machine Learning Architecture Engine:",
        ["Random Forest Classifier (Ensemble Tree Group)", "Logistic Regression (Linear Classifier Baseline)"]
    )

    st.write("")
    if st.button("⚡ Run Diagnostic Analysis Pipeline", use_container_width=True):
        if rf_engine is None or lr_engine is None or scaler is None or imputer is None:
            st.error("Pipeline breakdown: missing matching component serialization architecture parameters. Please run your training execution pipeline code first.")
        else:
            # Map active processing model engine definition dynamically
            active_model = rf_engine if "Random Forest" in selected_algo else lr_engine
            model_name_lbl = "Random Forest" if "Random Forest" in selected_algo else "Logistic Regression"
            
            # Pack input metrics cleanly into schema DataFrame structured rows
            feature_schema = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
            input_dataframe = pd.DataFrame([[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]], columns=feature_schema)
            
            # Runtime Imputation Trace: Convert invalid data 0 states to NaN flags
            imputed_features_list = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
            for feature in imputed_features_list:
                if input_dataframe.loc[0, feature] == 0:
                    input_dataframe.loc[0, feature] = np.nan
            
            # Pipe input rows across serialized operational mapping matrices
            transformed_arr = imputer.transform(input_dataframe)
            final_scaled_arr = scaler.transform(transformed_arr)
            
            # Compute classification arrays and likelihood probability intervals
            class_prediction = active_model.predict(final_scaled_arr)[0]
            class_probability = active_model.predict_proba(final_scaled_arr)[0][1]
            
            st.write("---")
            st.subheader("🔬 Real-time Predictive Analytics Metrics")
            
            # Visual diagnostic telemetry block displays
            metric_col1, metric_col2, metric_col3 = st.columns(3)
            metric_col1.metric("Selected Engine", model_name_lbl)
            metric_col2.metric("Inferred Classification", "HIGH RISK" if class_prediction == 1 else "LOW RISK")
            metric_col3.metric("Statistical Score Confidence", f"{class_probability:.2%}")
            
            if class_prediction == 1:
                st.error("⚠️ **High Probability of Diabetes Mellitus Profile Detected.**")
                st.markdown("**Diagnostic Framework Instruction:** Metrics exceed safe variance bounds. Standard physiological tracking recommended alongside targeted screening protocols.")
                commit_diagnostic_log(model_name_lbl, age, glucose, bmi, class_probability, "High Risk")
            else:
                st.success("✅ **Patient Data Reflects Low Metabolic Risk Profile Variance.**")
                st.markdown("**Maintenance Instruction:** Patient parameters fall within safe operating boundaries. Maintain standardized screening tracks.")
                commit_diagnostic_log(model_name_lbl, age, glucose, bmi, class_probability, "Low Risk")

with right_panel:
    st.subheader("📋 Relational Database Auditing Ledger")
    st.write("Patient diagnostic interactions Records")
    
    if st.checkbox("Engage Real-time Database Stream Logs", value=True):
        try:
            conn = sqlite3.connect('patient_audits.db')
            historical_df = pd.read_sql_query("SELECT timestamp, algorithm, age, glucose, probability, diagnosis FROM system_logs ORDER BY id DESC LIMIT 10", conn)
            conn.close()
            
            if not historical_df.empty:
                st.dataframe(historical_df, use_container_width=True)
            else:
                st.info("No query logs compiled in SQLite database instance segments yet.")
        except Exception:
            st.warning("Database handshake stabilizing.")

st.write("---")
st.caption("© Diabetes Prediction System | Final Year Project | Haldia Institute of Technology")