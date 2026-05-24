import streamlit as st
import requests

# Set page configurations
st.set_page_config(
    page_title="Smart Fitness & Nutrition Tracker",
    page_icon="💪",
    layout="centered"
)

st.title("💪 Smart Fitness & Nutrition Tracker")
st.write(
    "Input your metrics below to predict your daily maintenance calories and determine your current training tier.")

st.divider()

# 1. Create Form Layout for Inputs
with st.form(key="fitness_form"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.slider("Age (Years)", min_value=18, max_value=100, value=25, step=1)
        weight = st.number_input("Body Weight (KG)", min_value=30.0, max_value=200.0, value=75.0, step=0.5)
        height = st.number_input("Height (CM)", min_value=100.0, max_value=250.0, value=175.0, step=0.5)

    with col2:
        active_hours = st.slider("Weekly Active Hours", min_value=0.0, max_value=24.0, value=5.0, step=0.5)
        training_style = st.selectbox(
            "Primary Training Style",
            options=["Cardio", "Hypertrophy", "Strength"]
        )

    submit_button = st.form_submit_button(label="Calculate Insights")

# 2. Handle Form Submission
if submit_button:
    # Construct the JSON payload with matching keys from our FastAPI Pydantic schema
    payload = {
        "Age": age,
        "Body_Weight_KG": weight,
        "Height_CM": height,
        "Active_Hours_Per_Week": active_hours,
        "Training_Style": training_style
    }

    # URL pointing to our local FastAPI server (Task 2)
    # Note: When we switch to Docker-Compose later, we will update this URL to use the container name!
    # backend_url = "http://127.0.0.1:8000/predict"
    backend_url = "http://fitness-backend:8000/predict"

    with st.spinner("Connecting to ML Engine..."):
        try:
            response = requests.post(backend_url, json=payload, timeout=5)

            if response.status_code == 200:
                result = response.json()

                st.success("🎯 Analysis Complete!")
                st.divider()

                # Display results side-by-side using Streamlit metrics
                m_col1, m_col2 = st.columns(2)
                with m_col1:
                    st.metric(
                        label="Predicted Maintenance Calories",
                        value=f"{result['predicted_maintenance_calories']} kcal"
                    )
                with m_col2:
                    st.metric(
                        label="Assigned Fitness Profile",
                        value=result['predicted_fitness_tier']
                    )
            else:
                st.error(f"Backend API returned an error status: {response.status_code}")
                st.json(response.json())

        except requests.exceptions.ConnectionError:
            st.error("🚨 Cannot connect to the FastAPI backend server. Is it running on port 8000?")