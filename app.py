import streamlit as st
import pandas as pd
import os
import time

# Internal imports
from utils.preprocessing import feature_engineering
from models.anomaly_detector import rule_based_anomaly_detection
from models.ml_models import train_isolation_forest, train_lof, train_logistic_regression, get_ensemble_score
from utils.visualizations import plot_scatter_anomalies, plot_zscore_histogram, plot_amount_boxplot, plot_fraud_pie_chart
from utils.report_gen import generate_pdf_report, generate_csv_export

# Page config
st.set_page_config(page_title="Smart Financial Fraud Analyzer", page_icon="🛡️", layout="wide")

# Load CSS
def load_css():
    css_path = 'assets/style.css'
    if os.path.exists(css_path):
        with open(css_path) as f:
            st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)
            
load_css()

# Session State Initialization
if 'df_processed' not in st.session_state:
    st.session_state.df_processed = None
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False

# Sidebar
st.sidebar.image("https://img.icons8.com/color/96/000000/security-checked--v1.png", width=60)
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Dashboard", "Real-Time Simulation", "Export & Reports"])

st.sidebar.markdown("---")
st.sidebar.header("Data Source")
uploaded_file = st.sidebar.file_uploader("Upload Transaction Data (CSV)", type="csv")

# Load data function
@st.cache_data(show_spinner=False)
def load_data(file_or_path):
    return pd.read_csv(file_or_path)

# Main Execution
st.title("🛡️ Smart Financial Fraud Analyzer")
st.markdown("*AI-Powered Anomaly Detection using Z-Score Normalization & Median Aggregation*")

df = None
if uploaded_file is not None:
    df = load_data(uploaded_file)
else:
    # Load default dataset if available
    default_path = 'dataset/synthetic_transactions.csv'
    if os.path.exists(default_path):
        df = load_data(default_path)
    else:
        st.warning("No dataset found. Please generate the synthetic dataset or upload a CSV file.")

if df is not None:
    if not st.session_state.model_trained:
        with st.spinner("Processing Data and Training Models..."):
            # Preprocessing
            df_processed = feature_engineering(df)
            
            # Rule based detection
            df_processed = rule_based_anomaly_detection(df_processed)
            
            # ML Models
            df_processed, _ = train_isolation_forest(df_processed)
            df_processed, _ = train_lof(df_processed)
            # Try logistic regression if ground truth exists
            if 'is_fraud' in df_processed.columns:
                df_processed, _ = train_logistic_regression(df_processed, target='is_fraud')
                
            # Ensemble
            df_processed = get_ensemble_score(df_processed)
            
            st.session_state.df_processed = df_processed
            st.session_state.model_trained = True

    df_processed = st.session_state.df_processed

    if page == "Dashboard":
        # Metrics
        st.header("Overall Analytics")
        total_tx = len(df_processed)
        anomalies = df_processed[df_processed['risk_level'].isin(['Suspicious', 'High Risk'])]
        total_anomalies = len(anomalies)
        high_risk = len(df_processed[df_processed['risk_level'] == 'High Risk'])
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Transactions", f"{total_tx:,}")
        col2.metric("Flagged Transactions", f"{total_anomalies:,}")
        col3.metric("High Risk", f"{high_risk:,}")
        col4.metric("Anomaly Rate", f"{(total_anomalies/total_tx)*100:.2f}%")
        
        st.markdown("---")
        
        # Visualizations
        st.header("Fraud Visualizations")
        
        col_chart1, col_chart2 = st.columns(2)
        with col_chart1:
            st.plotly_chart(plot_scatter_anomalies(df_processed), use_container_width=True)
            st.plotly_chart(plot_zscore_histogram(df_processed), use_container_width=True)
            
        with col_chart2:
            st.plotly_chart(plot_fraud_pie_chart(df_processed), use_container_width=True)
            st.plotly_chart(plot_amount_boxplot(df_processed), use_container_width=True)
            
        st.markdown("---")
        st.header("Recent High-Risk Transactions")
        high_risk_df = df_processed[df_processed['risk_level'] == 'High Risk'].sort_values(by='ensemble_fraud_prob', ascending=False)
        
        # Style the dataframe
        def highlight_risk(val):
            if val == 'High Risk':
                return 'color: #F92F60; font-weight: bold'
            elif val == 'Suspicious':
                return 'color: #FFC107; font-weight: bold'
            return 'color: #00D26A'
            
        display_cols = ['transaction_id', 'user_id', 'transaction_amount', 'merchant', 'z_score', 'ensemble_fraud_prob', 'risk_level']
        st.dataframe(high_risk_df[display_cols].head(10).style.map(highlight_risk, subset=['risk_level']), use_container_width=True)

    elif page == "Real-Time Simulation":
        st.header("Real-Time Fraud Alert Simulation")
        st.markdown("Simulating live incoming transactions and detecting anomalies on the fly.")
        
        start_sim = st.button("Start Simulation")
        stop_sim = st.button("Stop Simulation")
        
        placeholder = st.empty()
        
        if start_sim:
            for i in range(20): # Simulate 20 txs
                sample = df_processed.sample(1).iloc[0]
                
                risk = sample['risk_level']
                if risk == 'High Risk':
                    st.toast(f"🚨 High Risk Transaction Detected! TX: {sample['transaction_id']}", icon="🚨")
                    alert_color = "#F92F60"
                elif risk == 'Suspicious':
                    st.toast(f"⚠️ Suspicious Transaction. TX: {sample['transaction_id']}", icon="⚠️")
                    alert_color = "#FFC107"
                else:
                    alert_color = "#00D26A"
                    
                with placeholder.container():
                    st.markdown(f"""
                    <div style="padding: 20px; border-radius: 10px; border-left: 5px solid {alert_color}; background-color: #1E2129;">
                        <h3>New Transaction: {sample['transaction_id']}</h3>
                        <p><b>User:</b> {sample['user_id']} | <b>Amount:</b> ${sample['transaction_amount']} | <b>Merchant:</b> {sample['merchant']}</p>
                        <p><b>Z-Score:</b> {sample['z_score']:.2f} | <b>Risk:</b> <span style="color:{alert_color}; font-weight:bold;">{risk}</span></p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                time.sleep(1.5)
                
    elif page == "Export & Reports":
        st.header("Reports & Export")
        st.markdown("Download comprehensive analysis reports or raw flagged transaction data.")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("PDF Fraud Report")
            st.markdown("Generates a detailed PDF report containing the executive summary and top anomalies.")
            if st.button("Generate PDF Report"):
                with st.spinner("Generating PDF..."):
                    pdf_path = generate_pdf_report(df_processed)
                    with open(pdf_path, "rb") as f:
                        st.download_button("Download PDF", data=f, file_name="Fraud_Report.pdf", mime="application/pdf")
                        
        with col2:
            st.subheader("CSV Export")
            st.markdown("Export all flagged (Suspicious & High Risk) transactions for external analysis.")
            if st.button("Generate CSV Export"):
                with st.spinner("Generating CSV..."):
                    csv_path = generate_csv_export(df_processed)
                    with open(csv_path, "rb") as f:
                        st.download_button("Download CSV", data=f, file_name="Suspicious_Transactions.csv", mime="text/csv")
                        
else:
    st.info("Waiting for dataset to be loaded...")
