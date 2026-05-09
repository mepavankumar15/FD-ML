import numpy as np
import pandas as pd
import os
from datetime import datetime, timedelta

np.random.seed(42)

N_CUSTOMERS    = 50
N_TRANSACTIONS = 5000
N_FRAUD        = 150
START_DATE     = datetime(2024, 1, 1)
END_DATE       = datetime(2024, 3, 31)

print("Step 1 - Setup and constants completed.")

# Step 2 - Customer profiles
cities = ['New York', 'Los Angeles', 'Chicago', 'Houston', 'Phoenix',
          'Philadelphia', 'San Antonio', 'San Diego', 'Dallas', 'San Jose']

CUSTOMER_PROFILES = {}
for i in range(1, N_CUSTOMERS + 1):
    cust_id = f"C{i:03d}"
    avg_spend = np.random.uniform(30, 500)
    home_city = np.random.choice(cities)
    start_hour = np.random.randint(6, 12)
    end_hour = np.random.randint(18, 23)
    max_daily_tx = np.random.randint(3, 13)
    CUSTOMER_PROFILES[cust_id] = {
        'avg_spend': avg_spend,
        'home_city': home_city,
        'typical_hour_range': (start_hour, end_hour),
        'max_daily_tx': max_daily_tx
    }

print("Step 2 - Customer profiles created.")

# Step 3 - Generate normal transactions
categories = ['grocery', 'restaurant', 'gas_station', 'retail', 'online',
              'pharmacy', 'entertainment', 'travel', 'utilities', 'healthcare']

normal_count = N_TRANSACTIONS - N_FRAUD
transactions = []

for i in range(normal_count):
    cust_id = f"C{np.random.randint(1, N_CUSTOMERS + 1):03d}"
    profile = CUSTOMER_PROFILES[cust_id]
    
    random_seconds = np.random.randint(0, int((END_DATE - START_DATE).total_seconds()))
    timestamp = START_DATE + timedelta(seconds=random_seconds)
    
    mu = np.log(profile['avg_spend'])
    amount = np.random.lognormal(mean=mu, sigma=0.5)
    amount = np.clip(amount, 1.0, 5000.0)
    
    category = np.random.choice(categories)
    
    if np.random.rand() < 0.85:
        city = profile['home_city']
    else:
        city = np.random.choice([c for c in cities if c != profile['home_city']])
        
    hour = np.random.randint(profile['typical_hour_range'][0], profile['typical_hour_range'][1] + 1)
    timestamp = timestamp.replace(hour=hour % 24)
    
    transactions.append({
        'transaction_id': f"TXN_{i:06d}",
        'customer_id': cust_id,
        'timestamp': timestamp,
        'amount': amount,
        'merchant_category': category,
        'city': city,
        'hour': hour % 24,
        'is_fraud': 0
    })

print("Step 3 - Normal transactions generated.")

# Step 4 - Inject fraud patterns
# Pattern A: Large Amount Spike (40 rows)
for i in range(40):
    cust_id = f"C{np.random.randint(1, N_CUSTOMERS + 1):03d}"
    profile = CUSTOMER_PROFILES[cust_id]
    amount = profile['avg_spend'] * np.random.uniform(8, 25)
    city = np.random.choice(['London', 'Paris', 'Tokyo', 'Sydney', 'Berlin'])
    hour = np.random.randint(0, 6)
    category = np.random.choice(['online', 'retail', 'travel'])
    
    random_seconds = np.random.randint(0, int((END_DATE - START_DATE).total_seconds()))
    timestamp = START_DATE + timedelta(seconds=random_seconds)
    timestamp = timestamp.replace(hour=hour)
    
    transactions.append({
        'transaction_id': f"TXN_FA_{i:06d}",
        'customer_id': cust_id,
        'timestamp': timestamp,
        'amount': amount,
        'merchant_category': category,
        'city': city,
        'hour': hour,
        'is_fraud': 1
    })

# Pattern B: Velocity Burst (40 rows)
for i in range(5):
    cust_id = f"C{np.random.randint(1, N_CUSTOMERS + 1):03d}"
    profile = CUSTOMER_PROFILES[cust_id]
    
    random_seconds = np.random.randint(0, int((END_DATE - START_DATE).total_seconds()))
    base_timestamp = START_DATE + timedelta(seconds=random_seconds)
    hour = base_timestamp.hour
    
    for j in range(8):
        amount = profile['avg_spend'] * np.random.uniform(0.5, 2.0)
        timestamp = base_timestamp + timedelta(minutes=np.random.randint(1, 55))
        
        transactions.append({
            'transaction_id': f"TXN_FB_{i}_{j}",
            'customer_id': cust_id,
            'timestamp': timestamp,
            'amount': amount,
            'merchant_category': 'online',
            'city': profile['home_city'],
            'hour': timestamp.hour,
            'is_fraud': 1
        })

# Pattern C: Geographic Anomaly (35 rows)
foreign_cities = ['Lagos', 'Bucharest', 'Kiev', 'Manila', 'Bogota']
for i in range(35):
    cust_id = f"C{np.random.randint(1, N_CUSTOMERS + 1):03d}"
    profile = CUSTOMER_PROFILES[cust_id]
    city = np.random.choice(foreign_cities)
    amount = profile['avg_spend'] * np.random.uniform(1.5, 4.0)
    hour = np.random.randint(2, 7)
    category = np.random.choice(['online', 'retail'])
    
    random_seconds = np.random.randint(0, int((END_DATE - START_DATE).total_seconds()))
    timestamp = START_DATE + timedelta(seconds=random_seconds)
    timestamp = timestamp.replace(hour=hour % 24)
    
    transactions.append({
        'transaction_id': f"TXN_FC_{i:06d}",
        'customer_id': cust_id,
        'timestamp': timestamp,
        'amount': amount,
        'merchant_category': category,
        'city': city,
        'hour': hour % 24,
        'is_fraud': 1
    })

# Pattern D: Unusual Hour + High Amount (35 rows)
for i in range(35):
    cust_id = f"C{np.random.randint(1, N_CUSTOMERS + 1):03d}"
    profile = CUSTOMER_PROFILES[cust_id]
    hour = np.random.randint(1, 5)
    amount = profile['avg_spend'] * np.random.uniform(5, 15)
    
    random_seconds = np.random.randint(0, int((END_DATE - START_DATE).total_seconds()))
    timestamp = START_DATE + timedelta(seconds=random_seconds)
    timestamp = timestamp.replace(hour=hour)
    
    transactions.append({
        'transaction_id': f"TXN_FD_{i:06d}",
        'customer_id': cust_id,
        'timestamp': timestamp,
        'amount': amount,
        'merchant_category': 'online',
        'city': profile['home_city'],
        'hour': hour,
        'is_fraud': 1
    })

print("Step 4 - Fraud patterns injected.")

# Step 5 - Combine and engineer features
df = pd.DataFrame(transactions)
df = df.sort_values('timestamp').reset_index(drop=True)
df['transaction_id'] = [f"TXN_{str(i+1).zfill(6)}" for i in range(len(df))]

df['day_of_week'] = df['timestamp'].dt.dayofweek
df['is_weekend'] = df['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)
df['is_night'] = df['hour'].apply(lambda x: 1 if x in range(0, 6) or x in range(22, 24) else 0)
df['amount_log'] = np.log1p(df['amount'])

customer_home_cities = {k: v['home_city'] for k, v in CUSTOMER_PROFILES.items()}
df['city_is_home'] = df.apply(lambda row: 1 if row['city'] == customer_home_cities[row['customer_id']] else 0, axis=1)

print("Engineering velocity features...")
df = df.sort_values(by=['customer_id', 'timestamp'])

def count_in_window(group, window_hours):
    group_indexed = group.set_index('timestamp')
    counts = group_indexed['transaction_id'].rolling(f'{window_hours}h').count() - 1
    return counts.values

tx_count_1h = []
tx_count_24h = []
for _, group in df.groupby('customer_id'):
    tx_count_1h.extend(count_in_window(group, 1))
    tx_count_24h.extend(count_in_window(group, 24))

df['tx_count_1h'] = tx_count_1h
df['tx_count_24h'] = tx_count_24h

cust_stats = df.groupby('customer_id')['amount'].agg(['mean', 'median']).reset_index()
df = df.merge(cust_stats, on='customer_id', how='left')
df['amount_vs_avg'] = df['amount'] / df['mean']
df['amount_vs_median'] = df['amount'] / df['median']
df.drop(['mean', 'median'], axis=1, inplace=True)

df = df.sort_values('timestamp').reset_index(drop=True)

print("Step 5 - Features engineered.")

# Step 6 - Save
os.makedirs("data", exist_ok=True)
df.to_csv("data/transactions.csv", index=False)

fraud_pct = df['is_fraud'].sum() / len(df) * 100

print("\nDataset generated:")
print(f"  Total rows: {len(df)}")
print(f"  Fraud rows: {df['is_fraud'].sum()} ({fraud_pct:.1f}%)")
print(f"  Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
print(f"  Unique customers: {df['customer_id'].nunique()}")
print(f"  Columns: {list(df.columns)}")
