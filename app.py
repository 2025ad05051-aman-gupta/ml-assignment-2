import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score, 
    recall_score, f1_score, matthews_corrcoef, 
    confusion_matrix, classification_report
)

st.set_page_config(
    page_title="Telco Churn Classification App",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Machine Learning Classification & Model Evaluation App")
st.markdown("### By- Aman Gupta (2025ad05051) WILP - BITS Pilani (ML Assignment 2)")

# Sidebar - Data Source Selection
st.sidebar.header("1. Select Test Data Source")
data_source = st.sidebar.radio(
    "Choose Data Source:",
    ("Use Pre-loaded test_data.csv", "Upload Custom CSV File")
)

df = None

if data_source == "Use Pre-loaded test_data.csv":
    if os.path.exists("test_data.csv"):
        df = pd.read_csv("test_data.csv")
        st.sidebar.success("Loaded default test_data.csv successfully!")
    else:
        st.sidebar.error("Default `test_data.csv` file not found in repository.")
else:
    uploaded_file = st.sidebar.file_uploader("Upload CSV test data", type=["csv"])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)

# Sidebar - Model Selection
st.sidebar.header("2. Select Model")
model_choice = st.sidebar.selectbox(
    "Choose Classification Model:",
    (
        "Logistic Regression", 
        "Decision Tree", 
        "kNN", 
        "Naive Bayes", 
        "Random Forest", 
        "Gradient Boosting"
    )
)

if df is not None:
    st.subheader("📋 Test Dataset Preview")
    st.dataframe(df.head())
    
    if 'Churn' not in df.columns:
        st.error("Error: The CSV file must contain the target column 'Churn'.")
    else:
        X_test = df.drop(columns=['Churn'])
        y_test = df['Churn']
        
        # Load Model Artifact
        model_filename = f"model/{model_choice.lower().replace(' ', '_')}.pkl"
        if not os.path.exists(model_filename):
            st.error(f"Model file `{model_filename}` not found. Please run train.py first.")
        else:
            model = joblib.load(model_filename)
            
            # Predict
            y_pred = model.predict(X_test)
            if hasattr(model, "predict_proba"):
                y_proba = model.predict_proba(X_test)[:, 1]
            else:
                y_proba = y_pred

            # Calculate Metrics
            acc = accuracy_score(y_test, y_pred)
            auc = roc_auc_score(y_test, y_proba)
            prec = precision_score(y_test, y_pred)
            rec = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            mcc = matthews_corrcoef(y_test, y_pred)
            
            st.markdown(f"## 📈 Metrics for **{model_choice}**")
            col1, col2, col3, col4, col5, col6 = st.columns(6)
            col1.metric("Accuracy", f"{acc:.4f}")
            col2.metric("AUC Score", f"{auc:.4f}")
            col3.metric("Precision", f"{prec:.4f}")
            col4.metric("Recall", f"{rec:.4f}")
            col5.metric("F1 Score", f"{f1:.4f}")
            col6.metric("MCC Score", f"{mcc:.4f}")
            
            st.markdown("---")
            col_left, col_right = st.columns(2)
            
            with col_left:
                st.subheader("📌 Confusion Matrix")
                cm = confusion_matrix(y_test, y_pred)
                fig, ax = plt.subplots(figsize=(5, 4))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                            xticklabels=['No Churn', 'Churn'],
                            yticklabels=['No Churn', 'Churn'])
                plt.ylabel('Actual Label')
                plt.xlabel('Predicted Label')
                st.pyplot(fig)
                
            with col_right:
                st.subheader("📑 Detailed Classification Report")
                report_dict = classification_report(y_test, y_pred, output_dict=True)
                report_df = pd.DataFrame(report_dict).transpose()
                st.dataframe(report_df.style.highlight_max(axis=0))
else:
    st.info("👈 Please select 'Use Pre-loaded test_data.csv' or upload a CSV file using the sidebar to run predictions.")