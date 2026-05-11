import pandas as pd
import numpy as np

def preprocess_data(df):
    """
    Cleans and preprocesses the dataset.
    - Handles missing values
    - Removes duplicates
    """
    df = df.drop_duplicates()
    df = df.ffill()  # Forward fill for missing values
    return df

def apply_z_score_normalization(df):
    """
    Applies Z-Score normalization on transaction amounts per user.
    Formula: z = (x - mean) / std
    """
    # Calculate mean and std per user
    user_stats = df.groupby('user_id')['transaction_amount'].agg(['mean', 'std']).reset_index()
    user_stats.rename(columns={'mean': 'user_mean', 'std': 'user_std'}, inplace=True)
    
    # Avoid division by zero by setting a minimum std
    user_stats['user_std'] = user_stats['user_std'].replace(0, 1)
    
    # Merge stats back to the dataframe
    df = df.merge(user_stats, on='user_id', how='left')
    
    # Calculate Z-score
    df['z_score'] = (df['transaction_amount'] - df['user_mean']) / df['user_std']
    return df

def apply_median_aggregation(df):
    """
    Calculates median spending behavior per user and median deviation score.
    """
    # Calculate median transaction per user
    user_median = df.groupby('user_id')['transaction_amount'].median().reset_index()
    user_median.rename(columns={'transaction_amount': 'user_median'}, inplace=True)
    
    # Merge median back to the dataframe
    df = df.merge(user_median, on='user_id', how='left')
    
    # Calculate median deviation score (ratio of amount to median)
    # Avoid division by zero by adding a small epsilon
    epsilon = 1e-5
    df['median_deviation_score'] = df['transaction_amount'] / (df['user_median'] + epsilon)
    
    return df

def feature_engineering(df):
    """
    Runs the entire preprocessing pipeline and adds time-based features.
    """
    df = preprocess_data(df)
    
    # Time based features
    df['transaction_time'] = pd.to_datetime(df['transaction_time'])
    df['hour'] = df['transaction_time'].dt.hour
    df['day_of_week'] = df['transaction_time'].dt.dayofweek
    
    df = apply_z_score_normalization(df)
    df = apply_median_aggregation(df)
    
    # Ratio of transaction to balance
    df['amount_to_balance_ratio'] = df['transaction_amount'] / (df['account_balance'] + 1e-5)
    
    return df
