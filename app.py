import streamlit as st
import joblib
import pandas as pd
import os

# ---------------------------------------------------------
# 1. Helper Functions
# ---------------------------------------------------------
def normalize_input(desc, input_desc, output_desc):
    sample_io_text = "" 
    data = {
        "title": ["User Problem"],
        "description": [desc],
        "input_description": [input_desc],
        "output_description": [output_desc],
        "sample_io_text": [sample_io_text]
    }
    return pd.DataFrame(data)

def score_to_class(score):
    """Converts regression score to class based on thresholds."""
    if score <= 2.7: return "Easy"
    elif score <= 5: return "Medium"
    else: return "Hard"

# ---------------------------------------------------------
# 2. Loading Regression Models Only
# ---------------------------------------------------------
@st.cache_resource
def load_regression_models():
    if not os.path.exists("regression_models.pkl"):
        return None
    return joblib.load("regression_models.pkl")

models = load_regression_models()

# ---------------------------------------------------------
# 3. Validation Check
# ---------------------------------------------------------
if models is None:
    st.error(" Error: 'regression_models.pkl' not found!")
    st.stop()
# ---------------------------------------------------------
# 4. UI Layout
# ---------------------------------------------------------
st.title("Problem Difficulty Predictor")
st.markdown("Paste your problem details below to predict its difficulty level.")

with st.sidebar:
    st.header("Configuration")
    
    model_choice = st.radio(
        "Select Model:",
        list(models.keys()), 

        index=2 if "Voting Ensemble" in models else 0 
    )
    st.info("Using Regression. The model calculates a specific difficulty score (1-10).")

col1, col2 = st.columns(2)
with col1:
    desc = st.text_area("Problem Description", height=200, placeholder="Enter the main problem statement here...")
with col2:
    input_desc = st.text_area("Input Description", height=90, placeholder="e.g., The first line contains an integer T...")
    output_desc = st.text_area("Output Description", height=90, placeholder="e.g., Print the answer modulo 10^9...")

# ---------------------------------------------------------
# 5. Prediction Logic
# ---------------------------------------------------------
if st.button("Predict Difficulty", type="primary"):
    if not desc:
        st.warning("Please enter at least a Problem Description.")
    else:
        input_df = normalize_input(desc, input_desc, output_desc)
        selected_model = models[model_choice]

        st.markdown("---")
        
        # --- Regression Prediction ---
        predicted_score = selected_model.predict(input_df)[0]
        predicted_class = score_to_class(predicted_score)

        c1, c2 = st.columns(2)
        with c1:
            st.metric("Predicted Score", f"{predicted_score:.2f}")
        with c2:
            color = "green" if predicted_class == "Easy" else "orange" if predicted_class == "Medium" else "red"
            st.markdown(f"### Class: :{color}[{predicted_class}]")