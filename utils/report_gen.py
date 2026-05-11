from fpdf import FPDF
import pandas as pd
import os
from datetime import datetime

def generate_pdf_report(df, output_path="reports/fraud_report.pdf"):
    """
    Generates a PDF report summarizing the fraud analysis.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Filter high risk / anomalies
    if 'risk_level' in df.columns:
        anomalies = df[df['risk_level'].isin(['Suspicious', 'High Risk'])]
    elif 'iforest_fraud' in df.columns:
        anomalies = df[df['iforest_fraud'] == 1]
    else:
        anomalies = df[df['is_fraud'] == 1]
        
    total_tx = len(df)
    total_anomalies = len(anomalies)
    anomaly_rate = (total_anomalies / total_tx) * 100 if total_tx > 0 else 0
    
    pdf = FPDF()
    pdf.add_page()
    
    # Title
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(200, 10, txt="Smart Financial Fraud Analysis Report", ln=True, align='C')
    
    pdf.set_font("Arial", '', 12)
    pdf.cell(200, 10, txt=f"Date Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True, align='C')
    pdf.ln(10)
    
    # Summary
    pdf.set_font("Arial", 'B', 14)
    pdf.cell(200, 10, txt="Executive Summary", ln=True)
    
    pdf.set_font("Arial", '', 12)
    pdf.cell(200, 10, txt=f"Total Transactions Analyzed: {total_tx}", ln=True)
    pdf.cell(200, 10, txt=f"Total Suspicious/High-Risk Transactions: {total_anomalies}", ln=True)
    pdf.cell(200, 10, txt=f"Anomaly Rate: {anomaly_rate:.2f}%", ln=True)
    pdf.ln(10)
    
    # Top Anomalies Table
    pdf.set_font("Arial", 'B', 14)
    pdf.cell(200, 10, txt="Top 10 Highest Risk Transactions", ln=True)
    
    pdf.set_font("Arial", 'B', 10)
    # Header
    col_width = 38
    pdf.cell(col_width, 10, "TX ID", border=1)
    pdf.cell(col_width, 10, "User ID", border=1)
    pdf.cell(col_width, 10, "Amount", border=1)
    pdf.cell(col_width, 10, "Z-Score", border=1)
    pdf.cell(col_width, 10, "Risk Level", border=1)
    pdf.ln()
    
    pdf.set_font("Arial", '', 10)
    
    top_anomalies = anomalies.sort_values(by='z_score', ascending=False).head(10)
    
    for _, row in top_anomalies.iterrows():
        pdf.cell(col_width, 10, str(row['transaction_id']), border=1)
        pdf.cell(col_width, 10, str(row['user_id']), border=1)
        pdf.cell(col_width, 10, f"${row['transaction_amount']:.2f}", border=1)
        z_score_val = row.get('z_score', 0)
        pdf.cell(col_width, 10, f"{z_score_val:.2f}", border=1)
        risk = row.get('risk_level', 'High Risk')
        pdf.cell(col_width, 10, str(risk), border=1)
        pdf.ln()
        
    pdf.ln(10)
    pdf.set_font("Arial", 'I', 10)
    pdf.cell(200, 10, txt="This report is generated automatically by the AI Fraud Analyzer System.", ln=True)
    
    pdf.output(output_path)
    return output_path

def generate_csv_export(df, output_path="reports/suspicious_transactions.csv"):
    """
    Exports only the suspicious transactions to CSV.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    if 'risk_level' in df.columns:
        anomalies = df[df['risk_level'].isin(['Suspicious', 'High Risk'])]
    else:
        anomalies = df[df['is_fraud'] == 1]
        
    anomalies.to_csv(output_path, index=False)
    return output_path
