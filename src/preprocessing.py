import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def preprocess_data(df):
    # Convert last_purchase to recency in days
    df['recency'] = pd.to_datetime('now') - pd.to_datetime(df['last_purchase'])
    df['recency'] = df['recency'].dt.days
    
    # Select features for clustering
    features = ['recency', 'purchase_frequency', 'spending_score']
    X = df[features].copy()
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    return X_scaled, features, scaler

def process_customer_data():
    df = pd.read_csv('data/customer_data.csv')
    X_scaled, features, scaler = preprocess_data(df)
    return df, X_scaled, features, scaler

if __name__ == "__main__":
    process_customer_data()