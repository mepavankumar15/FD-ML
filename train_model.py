import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import joblib

FEATURES = [
    'amount_log',
    'hour',
    'is_night',
    'is_weekend',
    'city_is_home',
    'tx_count_1h',
    'tx_count_24h',
    'amount_vs_avg',
    'amount_vs_median',
    'day_of_week',
]

def main():
    print("Loading data...")
    df = pd.read_csv("data/transactions.csv", parse_dates=['timestamp'])
    print(f"Shape: {df.shape}")
    print(f"True fraud rate: {(df['is_fraud'].mean() * 100):.1f}%\n")
    
    X = df[FEATURES]
    
    print("Fitting StandardScaler...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, "models/scaler.pkl")
    
    print("Training Isolation Forest (200 trees, contamination=0.04)...")
    iso_forest = IsolationForest(
        n_estimators=200,
        max_samples='auto',
        contamination=0.04,
        max_features=1.0,
        bootstrap=False,
        random_state=42,
        n_jobs=-1
    )
    iso_forest.fit(X_scaled)
    
    raw_preds = iso_forest.predict(X_scaled)
    fraud_pred = (raw_preds == -1).astype(int)
    
    raw_scores = iso_forest.decision_function(X_scaled)
    anomaly_score = -raw_scores
    
    score_scaler = MinMaxScaler(feature_range=(0, 100))
    normalized_scores = score_scaler.fit_transform(anomaly_score.reshape(-1, 1)).flatten()
    
    print("Training Local Outlier Factor...")
    lof = LocalOutlierFactor(
        n_neighbors=20,
        contamination=0.04,
        novelty=False,
        n_jobs=-1
    )
    lof_preds_raw = lof.fit_predict(X_scaled)
    lof_fraud = (lof_preds_raw == -1).astype(int)
    
    print("\n=== Isolation Forest Evaluation (post-hoc with fraud labels) ===")
    print(classification_report(y_true=df['is_fraud'], y_pred=fraud_pred))
    
    print("\n=== LOF Evaluation ===")
    print(classification_report(y_true=df['is_fraud'], y_pred=lof_fraud))
    
    print("\nNote: Labels were NOT used in training. This evaluation shows how well unsupervised detection aligns with known fraud patterns.\n")
    
    df['iso_fraud_pred'] = fraud_pred
    df['iso_anomaly_score'] = normalized_scores
    df['lof_fraud_pred'] = lof_fraud
    df['ensemble_fraud'] = np.where((df['iso_fraud_pred'] == 1) & (df['lof_fraud_pred'] == 1), 1, df['iso_fraud_pred'])
    
    df.to_csv("data/transactions_scored.csv", index=False)
    joblib.dump(iso_forest, "models/iso_forest.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    print("All models saved \n")
    
    print("Top features by anomaly proxy importance:")
    proxy_importance = {}
    for feature in FEATURES:
        threshold = df[feature].quantile(0.75)
        high_values_idx = df[feature] >= threshold
        if high_values_idx.sum() > 0:
            mean_score = df.loc[high_values_idx, 'iso_anomaly_score'].mean()
            proxy_importance[feature] = mean_score
        else:
            proxy_importance[feature] = 0
            
    sorted_features = sorted(proxy_importance.items(), key=lambda x: x[1], reverse=True)
    for i, (feat, score) in enumerate(sorted_features[:5]):
        print(f"  {i+1}. {feat:20s} {score:.3f}")

if __name__ == "__main__":
    main()
