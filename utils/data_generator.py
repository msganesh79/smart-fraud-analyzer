import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os

def generate_synthetic_data(num_records=5000, anomaly_ratio=0.03):
    np.random.seed(42)
    random.seed(42)

    user_ids = [f"USR_{i:04d}" for i in range(1, 101)]  # 100 users
    merchants = ['Amazon', 'Walmart', 'Target', 'Starbucks', 'Uber', 'Netflix', 'Steam', 'Apple', 'BestBuy', 'Shell']
    locations = ['New York', 'Los Angeles', 'Chicago', 'Houston', 'Phoenix', 'London', 'Tokyo', 'Paris', 'Berlin', 'Sydney']
    transaction_types = ['Online Purchase', 'In-Store', 'Subscription', 'Transfer', 'Withdrawal']

    data = []
    
    start_date = datetime.now() - timedelta(days=180)

    # Pre-assign base behaviors to users
    user_behaviors = {}
    for uid in user_ids:
        # Base transaction mean and std for each user to make them unique
        base_mean = np.random.uniform(20, 200)
        base_std = np.random.uniform(10, 50)
        user_behaviors[uid] = {'mean': base_mean, 'std': base_std}

    num_anomalies = int(num_records * anomaly_ratio)
    num_normal = num_records - num_anomalies

    # Generate normal records
    for i in range(num_normal):
        uid = random.choice(user_ids)
        mean = user_behaviors[uid]['mean']
        std = user_behaviors[uid]['std']
        
        amount = max(1.0, np.random.normal(mean, std))
        amount = round(amount, 2)
        
        t_time = start_date + timedelta(days=random.randint(0, 180), minutes=random.randint(0, 24*60))
        
        # Account balance is roughly 10-50 times the amount
        balance = round(amount * np.random.uniform(10, 50), 2)
        
        data.append({
            'transaction_id': f"TXN_{len(data)+1:06d}",
            'user_id': uid,
            'transaction_amount': amount,
            'transaction_type': random.choice(transaction_types),
            'merchant': random.choice(merchants),
            'transaction_time': t_time.strftime("%Y-%m-%d %H:%M:%S"),
            'location': random.choice(locations),
            'account_balance': balance,
            'is_fraud': 0  # 0 for normal, 1 for fraud (for our reference in testing)
        })

    # Generate anomalies (fraudulent records)
    for i in range(num_anomalies):
        uid = random.choice(user_ids)
        mean = user_behaviors[uid]['mean']
        
        # Anomalies are significantly larger than mean (e.g., 5-20 times the mean)
        amount = round(mean * np.random.uniform(5, 20), 2)
        
        t_time = start_date + timedelta(days=random.randint(0, 180), minutes=random.randint(0, 24*60))
        
        # Fraud often happens with lower balance or depletes it completely
        balance = round(amount * np.random.uniform(0.5, 2), 2)
        
        data.append({
            'transaction_id': f"TXN_{len(data)+1:06d}",
            'user_id': uid,
            'transaction_amount': amount,
            'transaction_type': random.choice(transaction_types),
            'merchant': random.choice(merchants),
            'transaction_time': t_time.strftime("%Y-%m-%d %H:%M:%S"),
            'location': random.choice(locations),
            'account_balance': balance,
            'is_fraud': 1
        })

    # Shuffle the dataset
    random.shuffle(data)
    
    df = pd.DataFrame(data)
    
    # Sort by time just to make it realistic
    df['transaction_time'] = pd.to_datetime(df['transaction_time'])
    df = df.sort_values(by='transaction_time').reset_index(drop=True)
    
    # Ensure directory exists
    os.makedirs('dataset', exist_ok=True)
    
    # Save to CSV
    csv_path = 'dataset/synthetic_transactions.csv'
    df.to_csv(csv_path, index=False)
    print(f"Successfully generated {num_records} transactions ({num_anomalies} anomalies).")
    print(f"Saved to: {csv_path}")

if __name__ == "__main__":
    generate_synthetic_data(10000, 0.05)
