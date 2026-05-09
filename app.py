import streamlit as st
import pandas as pd
from detector import (
    load_scored_data, get_summary_stats, get_fraud_reasons,
    get_scatter_chart, get_velocity_chart, get_amount_distribution,
    get_heatmap, get_customer_risk_chart, get_feature_radar,
    get_anomaly_score_dist
)

st.set_page_config(
    page_title="Fraud Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
body { background-color: #0E1117; }
.css-18e3th9 { padding-top: 1rem; }
.metric-card {
    background-color: #1C2333;
    border-radius: 10px;
    padding: 15px;
    border: 1px solid #333;
}
</style>
""", unsafe_allow_html=True)

st.sidebar.title("🔍 Fraud Detector")
st.sidebar.markdown("**Powered by Isolation Forest**")
st.sidebar.divider()

data_source = st.sidebar.radio("Data Source", ["Use Sample Dataset", "Upload CSV"])

@st.cache_data
def get_data():
    return load_scored_data()

if data_source == "Use Sample Dataset":
    try:
        df = get_data()
    except:
        st.error("Sample dataset not found. Please run train_model.py first.")
        st.stop()
else:
    uploaded_file = st.sidebar.file_uploader("Upload Transactions", type=['csv'])
    if uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)
        from detector import score_new_transactions
        df = score_new_transactions(raw_df)
    else:
        st.warning("Please upload a CSV file.")
        st.stop()

st.sidebar.divider()
st.sidebar.markdown("**Filters**")

min_date = df['timestamp'].min().date()
max_date = df['timestamp'].max().date()
date_range = st.sidebar.date_input("Date Range", [min_date, max_date])

customers = ['All'] + list(df['customer_id'].unique())
selected_customers = st.sidebar.multiselect("Customer filter", customers, default='All')

threshold = st.sidebar.slider("Anomaly score threshold", 0, 100, 50)

categories = ['All'] + list(df['merchant_category'].unique())
selected_categories = st.sidebar.multiselect("Category filter", categories, default='All')

show_flagged = st.sidebar.checkbox("Show only flagged", value=False)

st.sidebar.divider()
st.sidebar.markdown("**Model Info**")
st.sidebar.markdown("""
- Algorithm: Isolation Forest
- Estimators: 200 trees
- Contamination: 4%
- Comparison: Local Outlier Factor
""")

filtered_df = df.copy()

if len(date_range) == 2:
    start_dt, end_dt = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
    filtered_df = filtered_df[(filtered_df['timestamp'] >= start_dt) & (filtered_df['timestamp'] <= end_dt)]

if 'All' not in selected_customers and len(selected_customers) > 0:
    filtered_df = filtered_df[filtered_df['customer_id'].isin(selected_customers)]

if 'All' not in selected_categories and len(selected_categories) > 0:
    filtered_df = filtered_df[filtered_df['merchant_category'].isin(selected_categories)]

if show_flagged:
    filtered_df = filtered_df[filtered_df['iso_fraud_pred'] == 1]

st.title("🔍 Real-Time Fraud Detection Dashboard")
st.caption("Unsupervised anomaly detection using Isolation Forest — no fraud labels required")
st.divider()

stats = get_summary_stats(filtered_df)
if stats:
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Transactions", f"{stats['total_transactions']:,}")
    col2.metric("Flagged as Fraud", f"{stats['flagged_count']:,}", delta=f"{stats['flagged_pct']:.1f}%", delta_color="inverse")
    col3.metric("High Risk (Score>70)", f"{stats['high_risk_count']:,}")
    col4.metric("Flagged Amount", f"${stats['flagged_amount']:,.0f}")
    col5.metric("Avg Anomaly Score", f"{stats['avg_anomaly_score']:.1f}/100")
st.divider()

r1c1, r1c2 = st.columns([3, 2])
with r1c1:
    st.plotly_chart(get_scatter_chart(filtered_df), use_container_width=True)
with r1c2:
    tab1, tab2 = st.tabs(["Amount Distribution", "Anomaly Score Dist"])
    with tab1:
        st.plotly_chart(get_amount_distribution(filtered_df), use_container_width=True)
    with tab2:
        st.plotly_chart(get_anomaly_score_dist(filtered_df), use_container_width=True)

r2c1, r2c2 = st.columns(2)
with r2c1:
    st.plotly_chart(get_velocity_chart(filtered_df), use_container_width=True)
with r2c2:
    st.plotly_chart(get_heatmap(filtered_df), use_container_width=True)
st.divider()

r3c1, r3c2 = st.columns([2, 1])
with r3c1:
    st.plotly_chart(get_customer_risk_chart(filtered_df), use_container_width=True)
with r3c2:
    if stats:
        st.info(f"**Top fraud merchant category:** {stats['top_fraud_category']}")
        st.info(f"**Top fraud city:** {stats['top_fraud_city']}")
        
        peak_hour = filtered_df[filtered_df['iso_fraud_pred']==1]['hour'].mode()
        peak_hour_val = peak_hour.iloc[0] if not peak_hour.empty else 'N/A'
        st.info(f"**Peak fraud hour:** {peak_hour_val}:00")
        
        most_at_risk = filtered_df[filtered_df['iso_fraud_pred']==1]['customer_id'].value_counts().index
        most_at_risk_val = most_at_risk[0] if len(most_at_risk)>0 else 'N/A'
        st.info(f"**Most at-risk customer:** {most_at_risk_val}")
st.divider()

st.subheader("⚠️ Active Fraud Alerts")
st.caption(f"Showing transactions with anomaly score ≥ {threshold}")

alert_df = filtered_df[filtered_df['iso_anomaly_score'] >= threshold].sort_values('iso_anomaly_score', ascending=False).head(20)

for _, row in alert_df.iterrows():
    with st.expander(f"🚨 {row['transaction_id']} | {row['customer_id']} | ${row['amount']:.2f} | Score: {row['iso_anomaly_score']:.0f}"):
        ec1, ec2 = st.columns(2)
        with ec1:
            st.write(f"**City:** {row['city']}  |  **Category:** {row['merchant_category']}  |  **Time:** {row['timestamp']}")
            reasons = get_fraud_reasons(row)
            for r in reasons:
                st.warning(f"• {r}")
        with ec2:
            st.plotly_chart(get_feature_radar(row), use_container_width=True)

st.divider()

st.subheader("📊 Transaction Data")
tab_all, tab_flagged, tab_export = st.tabs(["All Transactions", "Flagged Only", "Export"])

display_cols = {
    'transaction_id': 'Transaction ID',
    'customer_id': 'Customer ID',
    'timestamp': 'Date & Time',
    'amount': 'Amount',
    'merchant_category': 'Category',
    'city': 'City',
    'iso_anomaly_score': 'Risk Score (0-100)',
    'iso_fraud_pred': 'Status'
}
display_df = filtered_df[list(display_cols.keys())].rename(columns=display_cols)
display_df['Status'] = display_df['Status'].map({0: '✅ Normal', 1: '🚨 Fraudulent'})

with tab_all:
    st.dataframe(display_df, use_container_width=True, column_config={
        'Risk Score (0-100)': st.column_config.ProgressColumn(min_value=0, max_value=100),
        'Amount': st.column_config.NumberColumn(format="$%.2f")
    })

with tab_flagged:
    st.dataframe(display_df[display_df['Status'] == '🚨 Fraudulent'], use_container_width=True, column_config={
        'Risk Score (0-100)': st.column_config.ProgressColumn(min_value=0, max_value=100),
        'Amount': st.column_config.NumberColumn(format="$%.2f")
    })

with tab_export:
    st.download_button("Download All CSV", filtered_df.to_csv(index=False), "transactions.csv", "text/csv")
    st.download_button("Download Flagged CSV", filtered_df[filtered_df['iso_fraud_pred'] == 1].to_csv(index=False), "flagged.csv", "text/csv")

st.divider()

st.subheader("🧠 About the Detection Model")
with st.expander("How does Isolation Forest work?"):
    st.markdown("""
    - Builds random trees that try to isolate each transaction
    - Fraud transactions are isolated quickly (need fewer splits)
    - Normal transactions take many splits to isolate — they blend in
    
    *Like finding a needle in a haystack — fraud is the needle, normal transactions are the hay. A needle is easy to pick up alone; hay takes many tries.*
    """)

st.divider()
st.caption("⚠️ For demonstration only. Not for production fraud prevention. Always combine ML with human review.")
