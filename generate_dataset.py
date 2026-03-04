import pandas as pd
import numpy as np

np.random.seed(42)
n = 10000

df = pd.DataFrame({
    'TransactionID': range(1, n+1),
    'TransactionAmount': np.round(np.random.uniform(1, 5000, n), 2),
    'TransactionHour': np.random.randint(0, 24, n),
    'Age': np.random.randint(18, 75, n),
    'Gender': np.random.choice(['Male', 'Female'], n),
    'CardType': np.random.choice(['Visa', 'MasterCard', 'Amex', 'Discover'], n),
    'MerchantCategory': np.random.choice(['Retail', 'Travel', 'Food', 'Online', 'Entertainment'], n),
    'NumTransactionsToday': np.random.randint(1, 15, n),
    'AccountAgeDays': np.random.randint(1, 3650, n),
    'IsInternational': np.random.choice([0, 1], n),
    'IsNewDevice': np.random.choice([0, 1], n),
    'FailedPinAttempts': np.random.randint(0, 5, n),
    'DistanceFromHome': np.round(np.random.uniform(0, 1000, n), 2),
})

# Generate fraud based on logic
fraud_prob = (
    (df['TransactionAmount'] > 3000).astype(int) * 0.3 +
    (df['IsInternational'] == 1).astype(int) * 0.2 +
    (df['FailedPinAttempts'] > 2).astype(int) * 0.2 +
    (df['IsNewDevice'] == 1).astype(int) * 0.15 +
    (df['NumTransactionsToday'] > 10).astype(int) * 0.1 +
    (df['AccountAgeDays'] < 30).astype(int) * 0.05
)
fraud_prob = fraud_prob / fraud_prob.max()
df['Fraud'] = (np.random.rand(n) < fraud_prob).astype(int)

df.to_csv('fraud_dataset.csv', index=False)
print(f"Dataset created! Shape: {df.shape}")
print(f"Fraud rate: {df['Fraud'].mean():.2%}")
