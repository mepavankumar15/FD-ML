import os
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.preprocessing import MinMaxScaler

FEATURES = [
    'amount_log', 'hour', 'is_night', 'is_weekend',
    'city_is_home', 'tx_count_1h', 'tx_count_24h',
    'amount_vs_avg', 'amount_vs_median', 'day_of_week'
]

FEATURE_LABELS = {
    'amount_log':       'Log Transaction Amount',
    'hour':             'Transaction Hour',
    'is_night':         'Night Transaction (0/1)',
    'is_weekend':       'Weekend Transaction (0/1)',
    'city_is_home':     'Home City Match (0/1)',
    'tx_count_1h':      'Transactions in Last Hour',
    'tx_count_24h':     'Transactions in Last 24h',
    'amount_vs_avg':    'Amount vs Customer Average',
    'amount_vs_median': 'Amount vs Customer Median',
    'day_of_week':      'Day of Week (0=Mon, 6=Sun)',
}

FRAUD_REASONS = {
    'amount_vs_avg':    ('amount_vs_avg', 3.0,  'Amount is {:.1f}x higher than this customer\'s normal spending'),
    'tx_count_1h':      ('tx_count_1h',  4,    '{:.0f} rapid transactions in just 1 hour — suspicious velocity'),
    'is_night':         ('is_night',     0.5,   'Transaction happened at an unusual late-night hour ({hour}:00)'),
    'city_is_home':     ('city_is_home', 0.5,   'Location mismatch: Transaction happened far from home ({city})'),
    'amount_vs_median': ('amount_vs_median', 4.0, 'Amount is {:.1f}x higher than median spending'),
}

try:
    iso_forest = joblib.load("models/iso_forest.pkl")
    scaler = joblib.load("models/scaler.pkl")
except FileNotFoundError:
    print("Models not found. Run train_model.py first.")

def load_scored_data() -> pd.DataFrame:
    df = pd.read_csv("data/transactions_scored.csv", parse_dates=['timestamp'])
    return df

def score_new_transactions(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if 'timestamp' not in df.columns:
        return df
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df['is_weekend'] = df['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)
    df['is_night'] = df['hour'].apply(lambda x: 1 if x in range(0, 6) or x in range(22, 24) else 0)
    df['amount_log'] = np.log1p(df['amount'])
    
    customer_cities = df.groupby('customer_id')['city'].agg(lambda x: x.value_counts().index[0]).to_dict()
    df['city_is_home'] = df.apply(lambda row: 1 if row['city'] == customer_cities.get(row['customer_id'], row['city']) else 0, axis=1)
    
    df = df.sort_values(by=['customer_id', 'timestamp'])
    
    def count_in_window(group, window_hours):
        group_indexed = group.set_index('timestamp')
        counts = group_indexed.get('amount', pd.Series(dtype=float)).rolling(f'{window_hours}h').count() - 1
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
    
    X = df[FEATURES]
    X_scaled = scaler.transform(X)
    
    raw_preds = iso_forest.predict(X_scaled)
    df['iso_fraud_pred'] = (raw_preds == -1).astype(int)
    
    raw_scores = iso_forest.decision_function(X_scaled)
    anomaly_score = -raw_scores
    
    df['iso_anomaly_score'] = MinMaxScaler(feature_range=(0,100)).fit_transform(anomaly_score.reshape(-1,1)).flatten()
    
    return df

def get_summary_stats(df: pd.DataFrame) -> dict:
    if len(df) == 0: return {}
    flagged = df[df['iso_fraud_pred'] == 1]
    stats = {
        'total_transactions': len(df),
        'flagged_count': int(df['iso_fraud_pred'].sum()),
        'flagged_pct': float(df['iso_fraud_pred'].sum() / len(df) * 100),
        'total_amount': float(df['amount'].sum()),
        'flagged_amount': float(flagged['amount'].sum()) if not flagged.empty else 0.0,
        'avg_anomaly_score': float(df['iso_anomaly_score'].mean()),
        'high_risk_count': int((df['iso_anomaly_score'] >= 70).sum()),
        'date_range': (df['timestamp'].min(), df['timestamp'].max()),
        'top_fraud_category': flagged['merchant_category'].mode().iloc[0] if not flagged.empty else "N/A",
        'top_fraud_city': flagged['city'].mode().iloc[0] if not flagged.empty else "N/A",
    }
    return stats

def get_fraud_reasons(row: pd.Series) -> list[str]:
    reasons = []
    if row.get('amount_vs_avg', 0) >= FRAUD_REASONS['amount_vs_avg'][1]:
        reasons.append(FRAUD_REASONS['amount_vs_avg'][2].format(row['amount_vs_avg']))
    if row.get('tx_count_1h', 0) >= FRAUD_REASONS['tx_count_1h'][1]:
        reasons.append(FRAUD_REASONS['tx_count_1h'][2].format(row['tx_count_1h']))
    if row.get('is_night', 0) == 1:
        reasons.append(FRAUD_REASONS['is_night'][2].format(hour=int(row['hour'])))
    if row.get('city_is_home', 1) == 0:
        reasons.append(FRAUD_REASONS['city_is_home'][2].format(city=row['city']))
    if row.get('amount_vs_median', 0) >= FRAUD_REASONS['amount_vs_median'][1]:
        reasons.append(FRAUD_REASONS['amount_vs_median'][2].format(row['amount_vs_median']))
    if not reasons:
        reasons.append("Unusual combination of features detected")
    return reasons

def get_scatter_chart(df: pd.DataFrame):
    fig = px.scatter(
        df, x='timestamp', y='amount', 
        color='iso_anomaly_score', 
        size=df['iso_anomaly_score'].clip(lower=4, upper=16),
        symbol=df['iso_fraud_pred'].map({0: 'circle', 1: 'x'}),
        hover_data=['transaction_id', 'customer_id', 'amount', 'city', 'merchant_category', 'iso_anomaly_score'],
        color_continuous_scale='RdYlGn_r',
        log_y=True,
        labels={
            'timestamp': 'Date & Time', 'amount': 'Amount ($)', 
            'iso_anomaly_score': 'Risk Score', 'transaction_id': 'Transaction ID',
            'customer_id': 'Customer ID', 'merchant_category': 'Category',
            'iso_fraud_pred': 'Prediction'
        },
        title="Transaction Anomaly Map — Size & Color = Risk Score"
    )
    if not df.empty:
        p95 = df['amount'].quantile(0.95)
        fig.add_hline(y=p95, line_dash="dash", line_color="gray", annotation_text="95th Percentile")
    fig.update_layout(template='plotly_dark')
    return fig

def get_velocity_chart(df: pd.DataFrame):
    if df.empty: return go.Figure()
    daily = df.groupby(df['timestamp'].dt.date).agg(
        total=('transaction_id', 'count'),
        flagged=('iso_fraud_pred', 'sum')
    ).reset_index()
    fig = make_subplots(specs=[[{'secondary_y': True}]])
    fig.add_trace(go.Bar(x=daily['timestamp'], y=daily['total'], name='Total Transactions', marker_color='#4A90D9'), secondary_y=False)
    fig.add_trace(go.Scatter(x=daily['timestamp'], y=daily['flagged'], name='Flagged', marker_color='#E74C3C', mode='lines+markers'), secondary_y=True)
    fig.update_layout(title="Daily Transaction Volume vs Fraud Flags", template='plotly_dark')
    return fig

def get_amount_distribution(df: pd.DataFrame):
    fig = go.Figure()
    normal = df[df['iso_fraud_pred'] == 0]['amount']
    flagged = df[df['iso_fraud_pred'] == 1]['amount']
    fig.add_trace(go.Histogram(x=normal, name='Normal', marker_color='#4A90D9', opacity=0.6, nbinsx=50))
    fig.add_trace(go.Histogram(x=flagged, name='Flagged', marker_color='#E74C3C', opacity=0.8, nbinsx=50))
    fig.update_layout(barmode='overlay', title="Amount Distribution: Normal vs Flagged", xaxis_type='log', template='plotly_dark')
    return fig

def get_heatmap(df: pd.DataFrame):
    if df.empty: return go.Figure()
    pivot = df.groupby(['hour', 'day_of_week'])['iso_fraud_pred'].mean() * 100
    pivot = pivot.reset_index().pivot(index='hour', columns='day_of_week', values='iso_fraud_pred').fillna(0)
    for h in range(24):
        if h not in pivot.index: pivot.loc[h] = 0
    for d in range(7):
        if d not in pivot.columns: pivot[d] = 0
    pivot = pivot.sort_index()[list(range(7))]
    fig = px.imshow(pivot, color_continuous_scale='Reds', title="Fraud Rate Heatmap — Hour vs Day of Week (%)", labels={'x': 'Day of Week', 'y': 'Hour of Day', 'color': 'Fraud Rate %'})
    fig.update_xaxes(tickvals=list(range(7)), ticktext=['Mon','Tue','Wed','Thu','Fri','Sat','Sun'])
    fig.update_layout(template='plotly_dark')
    return fig

def get_customer_risk_chart(df: pd.DataFrame):
    if df.empty: return go.Figure()
    cust_risk = df.groupby('customer_id').agg(
        total=('transaction_id', 'count'),
        flagged=('iso_fraud_pred', 'sum'),
        avg_score=('iso_anomaly_score', 'mean')
    ).reset_index().sort_values('flagged', ascending=False).head(20)
    cust_risk = cust_risk[cust_risk['flagged'] > 0].sort_values('flagged', ascending=True)
    fig = px.bar(cust_risk, x='flagged', y='customer_id', color='avg_score', 
                 hover_data={'total': True, 'flagged': True, 'avg_score': ':.1f', 'customer_id': False}, 
                 labels={'flagged': 'Fraudulent Transactions', 'customer_id': 'Customer', 'avg_score': 'Average Risk Score', 'total': 'Total Transactions'},
                 color_continuous_scale='Reds', orientation='h', title="Top 20 Customers by Fraud Flag Count")
    fig.update_layout(template='plotly_dark')
    return fig

def get_feature_radar(row: pd.Series):
    vals, normal_vals = [], []
    
    try:
        df_for_radar = pd.read_csv("data/transactions_scored.csv")
        radar_min = df_for_radar[FEATURES].min()
        radar_max = df_for_radar[FEATURES].max()
        radar_mean = df_for_radar[df_for_radar['iso_fraud_pred']==0][FEATURES].mean()
        
        for f in FEATURES:
            val = row.get(f, 0)
            range_f = (radar_max[f] - radar_min[f]) if (radar_max[f] - radar_min[f]) != 0 else 1
            vals.append((val - radar_min[f]) / range_f)
            normal_vals.append((radar_mean[f] - radar_min[f]) / range_f)
    except:
        for f in FEATURES:
            vals.append(0.5)
            normal_vals.append(0.5)
            
    fig = go.Figure()
    labels = [FEATURE_LABELS[f] for f in FEATURES]
    fig.add_trace(go.Scatterpolar(r=vals, theta=labels, fill='toself', name='Transaction'))
    fig.add_trace(go.Scatterpolar(r=normal_vals, theta=labels, fill='toself', name='Normal Average'))
    fig.update_layout(polar=dict(radialaxis=dict(visible=False, range=[0, 1])), showlegend=True, title="Feature Profile vs Normal Average", template='plotly_dark')
    return fig

def get_anomaly_score_dist(df: pd.DataFrame):
    if df.empty: return go.Figure()
    scores = df['iso_anomaly_score']
    colors = ['green' if s < 40 else 'yellow' if s < 70 else 'red' for s in scores]
    fig = go.Figure(data=[go.Histogram(x=scores, marker_color=colors, nbinsx=40)])
    fig.add_vline(x=50, line_dash="dash", line_color="white", annotation_text="Threshold (50)")
    fig.update_layout(title="Anomaly Score Distribution", template='plotly_dark')
    return fig
