import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

def train_isolation_forest(df, features=['transaction_amount', 'z_score', 'median_deviation_score', 'amount_to_balance_ratio']):
    """
    Trains an Isolation Forest model to detect anomalies.
    Returns the dataframe with predictions and the model.
    """
    X = df[features].fillna(0)
    
    # Isolation Forest
    clf = IsolationForest(contamination=0.05, random_state=42)
    df['iforest_anomaly'] = clf.fit_predict(X)
    
    # Map: 1 = Normal, -1 = Anomaly -> Convert to 0 = Normal, 1 = Anomaly
    df['iforest_fraud'] = df['iforest_anomaly'].map({1: 0, -1: 1})
    
    return df, clf

def train_lof(df, features=['transaction_amount', 'z_score', 'median_deviation_score', 'amount_to_balance_ratio']):
    """
    Trains a Local Outlier Factor model.
    """
    X = df[features].fillna(0)
    
    clf = LocalOutlierFactor(n_neighbors=20, contamination=0.05)
    df['lof_anomaly'] = clf.fit_predict(X)
    
    # Map: 1 = Normal, -1 = Anomaly -> Convert to 0 = Normal, 1 = Anomaly
    df['lof_fraud'] = df['lof_anomaly'].map({1: 0, -1: 1})
    
    return df, clf

def train_logistic_regression(df, features=['transaction_amount', 'z_score', 'median_deviation_score', 'amount_to_balance_ratio'], target='is_fraud'):
    """
    Trains a Logistic Regression model if ground truth labels are available.
    """
    if target not in df.columns:
        return df, None
        
    X = df[features].fillna(0)
    y = df[target]
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    clf = LogisticRegression(class_weight='balanced', random_state=42)
    clf.fit(X_scaled, y)
    
    df['lr_fraud_prob'] = clf.predict_proba(X_scaled)[:, 1]
    df['lr_prediction'] = clf.predict(X_scaled)
    
    return df, clf

def get_ensemble_score(df):
    """
    Combines predictions from rules and ML models to create a robust final risk score.
    """
    # Assuming rule_based risk exists and IF/LOF exists
    # If a transaction is flagged by multiple models, increase its risk score
    
    base_prob = df['fraud_probability'] # from rule based
    
    if 'iforest_fraud' in df.columns:
        base_prob += df['iforest_fraud'] * 0.2
        
    if 'lof_fraud' in df.columns:
        base_prob += df['lof_fraud'] * 0.1
        
    if 'lr_fraud_prob' in df.columns:
        base_prob = (base_prob + df['lr_fraud_prob']) / 2
        
    # Cap at 0.99
    df['ensemble_fraud_prob'] = base_prob.clip(upper=0.99)
    
    return df
