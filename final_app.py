import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Insurance AI Portal", page_icon="🏥", layout="wide")

# 1. Cache dataset and ML model separately
@st.cache_data
def load_data():
    return pd.read_csv('insurance.csv')

@st.cache_resource
def load_model():
    model = joblib.load('insurance_model.joblib')
    cols = joblib.load('model_columns.joblib')
    return model, cols

df = load_data()
model, model_columns = load_model()

# 2. Initialize Session State to store prediction history
if 'prediction_history' not in st.session_state:
    st.session_state['prediction_history'] = []

st.title("🏥 Medical Insurance Analytics & AI Cost Estimator")

# 3. Top-level navigation tabs
tab_predict, tab_dashboard = st.tabs(["🤖 AI Cost Predictor", "📊 Historical Data Dashboard"])

with tab_predict:
    col_left, col_right = st.columns([1, 1.2])

    with col_left:
        with st.form("capstone_form"):
            st.subheader("Enter Patient Details")
            age = st.slider("Age", 18, 100, 32)
            bmi = st.number_input("BMI", 15.0, 55.0, 24.8, step=0.1)
            children = st.selectbox("Children", [0, 1, 2, 3, 4, 5])
            sex = st.radio("Sex", ["female", "male"], horizontal=True)
            smoker = st.radio("Smoker", ["no", "yes"], horizontal=True)
            region = st.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"])
            submitted = st.form_submit_button("Predict & Log Estimate", type="primary")

        if submitted:
            row = {
                'age': age, 'bmi': bmi, 'children': children,
                'sex_male': 1 if sex == 'male' else 0,
                'smoker_yes': 1 if smoker == 'yes' else 0,
                'region_northwest': 1 if region == 'northwest' else 0,
                'region_southeast': 1 if region == 'southeast' else 0,
                'region_southwest': 1 if region == 'southwest' else 0
            }
            pred = max(0.0, float(model.predict(pd.DataFrame([row])[model_columns])[0]))

            # Save readable record into Session State
            st.session_state['prediction_history'].append({
                'Age': age, 'BMI': bmi, 'Children': children,
                'Sex': sex, 'Smoker': smoker, 'Region': region,
                'Estimated Charge ($)': round(pred, 2)
            })
            st.success(f"Estimated Annual Charge: **${pred:,.2f}**")

    with col_right:
        st.subheader("Session Prediction Log")
        if st.session_state['prediction_history']:
            hist_df = pd.DataFrame(st.session_state['prediction_history'])
            st.dataframe(hist_df, use_container_width=True)

            # Export log as downloadable CSV
            csv_bytes = hist_df.to_csv(index=False).encode('utf-8')
            st.download_button("Download Prediction Log (CSV)", csv_bytes, "predictions.csv", "text/csv")

            if st.button("Clear History"):
                st.session_state['prediction_history'] = []
                st.rerun()
        else:
            st.info("No predictions run yet. Submit the form on the left to build a comparison log.")

with tab_dashboard:
    st.subheader("Population Benchmark Overview")
    m1, m2, m3 = st.columns(3)
    m1.metric("Total Dataset Records", len(df))
    m2.metric("Overall Mean Charge", f"${df['charges'].mean():,.2f}")
    m3.metric("Smoker Mean Charge", f"${df[df['smoker']=='yes']['charges'].mean():,.2f}")

    fig, ax = plt.subplots(figsize=(10, 4))
    sns.boxplot(data=df, x='region', y='charges', hue='smoker', ax=ax)
    ax.set_title("Medical Charges by Region and Smoking Status")
    st.pyplot(fig)

    with st.expander("🔍 View Underlying Linear Regression Coefficients"):
        coef_df = pd.DataFrame({'Feature': model_columns, 'Weight ($)': model.coef_})
        st.dataframe(coef_df, use_container_width=True)
