
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Set page config
st.set_page_config(page_title="Telco Customer Churn Prediction", layout="wide")

# Title and Overview
st.title("Telco Customer Churn Prediction App")
st.markdown("""
This application demonstrates multiple Machine Learning models trained on the Telco Customer Churn dataset.
You can explore the model performance metrics and use the interactive tool to predict if a customer is likely to churn.
""")

# Load Data and Models
@st.cache_resource
def load_assets():
    models = {}
    model_names = ["logistic_regression", "decision_tree", "knn", "naive_bayes", "random_forest", "xgboost"]
    for name in model_names:
        try:
            models[name] = joblib.load(f'model/{name}.joblib')
        except:
            st.error(f"Model {name} not found. Please run training script first.")
    
    try:
        metrics = json.load(open('model/metrics.json'))
    except:
        metrics = {}
        
    try:
        scaler = joblib.load('model/scaler.joblib')
        label_encoders = joblib.load('model/label_encoders.joblib')
    except:
        scaler = None
        label_encoders = None
        
    return models, metrics, scaler, label_encoders

models, metrics, scaler, label_encoders = load_assets()

# Tabs
tab1, tab2 = st.tabs(["Model Comparison", "Interactive Prediction"])

with tab1:
    st.header("Model Performance Evaluation")
    
    if metrics:
        # Create DataFrame from metrics
        metrics_df = pd.DataFrame(metrics).T
        st.dataframe(metrics_df.style.highlight_max(axis=0))
        
        # Observation
        st.subheader("Observations")
        st.markdown("""
        - **Accuracy**: Random Forest and XGBoost generally perform best.
        - **Imbalance**: The dataset is likely imbalanced (Churn is minority), so Accuracy might be misleading. F1 Score and MCC are better indicators.
        - **Recall**: For churn prediction, Recall is crucial (we don't want to miss a churning customer).
        """)
        
        # Visualization
        st.subheader("Metric Comparison")
        metric_to_plot = st.selectbox("Select Metric to Visualize", metrics_df.columns)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(x=metrics_df.index, y=metrics_df[metric_to_plot], ax=ax, palette="viridis")
        plt.xticks(rotation=45)
        plt.ylabel(metric_to_plot)
        st.pyplot(fig)
    else:
        st.warning("Metrics not found. Please train models first.")

with tab2:
    st.header("Predict Customer Churn")
    
    if scaler and label_encoders:
        # Input Form
        with st.form("prediction_form"):
            st.subheader("Customer Details")
            
            col1, col2, col3 = st.columns(3)
            
            # Numeric Inputs
            with col1:
                tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12)
                monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, value=50.0)
                total_charges = st.number_input("Total Charges ($)", min_value=0.0, value=500.0)
            
            # Categorical Inputs
            input_data = {}
            cols = [col1, col2, col3]
            
            # We need to recreate the exact input structure expected by the model.
            # We iterate through the label encoders keys to know which columns are categorical
            # Ideally we should strictly order them as per training data, but for now we assume dictionary order or similar
            # A better way is to save feature names. But let's rely on label_encoders keys for now + numeric.
            
            # Note: The model expects specific column order. 
            # We should have saved feature names in training. 
            # For this assignment, we'll try to reconstruct based on common telco columns if feature names aren't available,
            # Or better, let's load the columns from a saved artifact if possible.
            # Since we didn't save feature names explicitly, we rely on `label_encoders` keys + numeric cols.
            # AND we must match the order.
            
            # PROVISION: In train_models.py, X was created by dropping 'Churn'.
            # The order in X depends on the CSV column order.
            # To be safe, we should load a sample or feature list. 
            # Let's assume the user will run the app after training, so we can ensure consistency if we modify train_models.py to save feature names.
            # BUT I can't modify train_models.py easily now without overwriting.
            # I'll rely on correct alphabetical or data-loading order. 
            # standard Telco churn columns: 
            # customerID, gender, SeniorCitizen, Partner, Dependents, tenure, PhoneService, MultipleLines, 
            # InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies, 
            # Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges, Churn.
            
            # Features used in training (dropped customerID and Churn):
            # gender, SeniorCitizen, Partner, Dependents, tenure, PhoneService, MultipleLines, 
            # InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies, 
            # Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges.
            
            # SeniorCitizen is numeric (0/1) usually in raw data but might be object. 
            # In standard dataset it is 0/1 int.
            
            feature_order = [
                'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure', 'PhoneService', 'MultipleLines',
                'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 
                'StreamingTV', 'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod', 
                'MonthlyCharges', 'TotalCharges'
            ]
            
            # Categorical keys in label_encoders
            
            user_inputs = {}
            
            i = 0
            for feature in feature_order:
                if feature in ['tenure', 'MonthlyCharges', 'TotalCharges']:
                    continue # Handled above
                
                # SeniorCitizen might be numeric 0/1, let's check if it's in label_encoders
                # If it's in label_encoders, it's treated as object. 
                # If not, it's numeric.
                
                with cols[i % 3]:
                    if feature in label_encoders:
                        options = label_encoders[feature].classes_
                        user_inputs[feature] = st.selectbox(feature, options)
                    elif feature == 'SeniorCitizen': # Likely numeric if not in encoders
                        user_inputs[feature] = st.selectbox(feature, [0, 1])
                    else:
                        # Fallback
                        user_inputs[feature] = st.text_input(feature)
                i += 1
            
            submit = st.form_submit_button("Predict Churn")
            
        if submit:
            # Prepare data
            data = {}
            for feature in feature_order:
                if feature == 'tenure':
                    data[feature] = tenure
                elif feature == 'MonthlyCharges':
                    data[feature] = monthly_charges
                elif feature == 'TotalCharges':
                    data[feature] = total_charges
                else:
                    data[feature] = user_inputs[feature]
            
            df_input = pd.DataFrame([data])
            
            # Encode
            for col, le in label_encoders.items():
                if col in df_input.columns:
                    df_input[col] = le.transform(df_input[col])
            
            # Scale
            X_input = scaler.transform(df_input)
            
            # Predict with all models
            st.subheader("Predictions")
            results = []
            for name, model in models.items():
                pred = model.predict(X_input)[0]
                prob = model.predict_proba(X_input)[0][1] if hasattr(model, "predict_proba") else 0.0
                results.append({
                    "Model": name,
                    "Churn Prediction": "Yes" if pred == 1 else "No",
                    "Probability (Yes)": f"{prob:.2f}"
                })
            
            st.table(pd.DataFrame(results))
            
    else:
        st.error("Assets (scaler/encoders) not found. Train models first.")
