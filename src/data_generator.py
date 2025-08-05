import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import secrets

def generate_customer_data(num_records=1000):
    np.random.seed(42)
    
    data = {
        'customer_id': range(1, num_records + 1),
        'age': np.random.normal(45, 15, num_records).astype(int),
        'income': np.random.normal(60000, 20000, num_records),
        'spending_score': np.random.normal(50, 25, num_records),
        'purchase_frequency': np.random.normal(30, 10, num_records),
        'last_purchase': [(datetime.now() - timedelta(days=secrets.SystemRandom().randint(1, 365))).strftime('%Y-%m-%d') 
                         for _ in range(num_records)]
    }
    
    # Ensure realistic data bounds
    data['age'] = np.clip(data['age'], 18, 90)
    data['income'] = np.clip(data['income'], 20000, 150000)
    data['spending_score'] = np.clip(data['spending_score'], 0, 100)
    data['purchase_frequency'] = np.clip(data['purchase_frequency'], 1, 100)
    
    df = pd.DataFrame(data)
    df.to_csv('data/customer_data.csv', index=False)
    return df

if __name__ == "__main__":
    import os
    os.makedirs('data', exist_ok=True)
    generate_customer_data()
    print("Customer data generated successfully!")
