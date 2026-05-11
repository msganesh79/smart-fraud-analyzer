import pandas as pd

def rule_based_anomaly_detection(df, z_threshold=3.0, median_dev_threshold=5.0):
    """
    Detects anomalies using a combination of Z-Score and Median Deviation.
    
    Rules:
    - Normal: z_score <= threshold AND median_deviation <= median_dev_threshold
    - Suspicious: Exceeds one threshold
    - High Risk: Exceeds both thresholds
    """
    # Ensure necessary columns exist
    if 'z_score' not in df.columns or 'median_deviation_score' not in df.columns:
        raise ValueError("Dataframe must contain 'z_score' and 'median_deviation_score'. Run preprocessing first.")
        
    def classify_risk(row):
        z_flag = abs(row['z_score']) > z_threshold
        med_flag = row['median_deviation_score'] > median_dev_threshold
        
        if z_flag and med_flag:
            return 'High Risk'
        elif z_flag or med_flag:
            return 'Suspicious'
        else:
            return 'Normal'
            
    df['risk_level'] = df.apply(classify_risk, axis=1)
    
    # Map risk to a fraud probability (heuristic)
    risk_prob_mapping = {
        'Normal': 0.05,
        'Suspicious': 0.65,
        'High Risk': 0.95
    }
    df['fraud_probability'] = df['risk_level'].map(risk_prob_mapping)
    
    return df
