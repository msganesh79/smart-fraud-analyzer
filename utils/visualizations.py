import plotly.express as px
import plotly.graph_objects as go

def plot_scatter_anomalies(df):
    """
    Scatter plot showing transactions: Amount vs Time, colored by Fraud prediction.
    """
    color_map = {0: '#1f77b4', 1: '#ff7f0e'}  # Blue for normal, Orange for fraud
    if 'ensemble_fraud_prob' in df.columns:
        color_col = df['ensemble_fraud_prob'] > 0.6
    else:
        color_col = df['is_fraud'] if 'is_fraud' in df.columns else df['iforest_fraud']
        
    fig = px.scatter(df, x='transaction_time', y='transaction_amount', 
                     color=color_col,
                     title="Transaction Amount Over Time (Anomalies Highlighted)",
                     labels={'transaction_time': 'Time', 'transaction_amount': 'Amount ($)', 'color': 'Is Fraud'},
                     color_discrete_sequence=['#00D26A', '#F92F60'])
    fig.update_layout(template="plotly_dark", plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
    return fig

def plot_zscore_histogram(df):
    """
    Histogram of Z-scores to show the distribution and outliers.
    """
    fig = px.histogram(df, x="z_score", nbins=50, title="Distribution of Z-Scores",
                       color_discrete_sequence=['#4285F4'])
    
    # Add vertical lines for thresholds
    fig.add_vline(x=3.0, line_dash="dash", line_color="red", annotation_text="Threshold (+3)")
    fig.add_vline(x=-3.0, line_dash="dash", line_color="red", annotation_text="Threshold (-3)")
    
    fig.update_layout(template="plotly_dark", plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
    return fig

def plot_amount_boxplot(df):
    """
    Boxplot of transaction amounts to visualize outliers.
    """
    fig = px.box(df, y="transaction_amount", title="Transaction Amount Boxplot (Outlier Detection)",
                 color_discrete_sequence=['#9C27B0'])
    fig.update_layout(template="plotly_dark", plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
    return fig

def plot_fraud_pie_chart(df):
    """
    Pie chart showing the proportion of normal vs suspicious/high-risk transactions.
    """
    if 'risk_level' in df.columns:
        counts = df['risk_level'].value_counts().reset_index()
        counts.columns = ['Risk Level', 'Count']
        fig = px.pie(counts, values='Count', names='Risk Level', title="Transaction Risk Distribution",
                     color='Risk Level', color_discrete_map={'Normal': '#00D26A', 'Suspicious': '#FFC107', 'High Risk': '#F92F60'})
    else:
        # Fallback
        counts = df['is_fraud'].value_counts().reset_index()
        counts.columns = ['Status', 'Count']
        counts['Status'] = counts['Status'].map({0: 'Normal', 1: 'Fraud'})
        fig = px.pie(counts, values='Count', names='Status', title="Fraud vs Normal Transactions",
                     color='Status', color_discrete_map={'Normal': '#00D26A', 'Fraud': '#F92F60'})
                     
    fig.update_layout(template="plotly_dark", plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
    return fig
