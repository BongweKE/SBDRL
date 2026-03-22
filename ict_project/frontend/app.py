import streamlit as st
import requests
import os
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime

# ==========================================
# Configuration & Setup
# ==========================================
st.set_page_config(
    page_title="Silver Bullet FDDR",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a professional look
st.markdown("""
<style>
    .reportview-container .main .block-container {
        padding-top: 2rem;
    }
    .metric-card {
        background-color: #1E1E1E;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
        border-left: 5px solid #00E676;
    }
    .metric-title {
        color: #B0BEC5;
        font-size: 14px;
        font-weight: 600;
        text-transform: uppercase;
        margin-bottom: 10px;
    }
    .metric-value {
        color: #FFFFFF;
        font-size: 32px;
        font-weight: bold;
    }
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        height: 50px;
        font-weight: bold;
        background-color: #2962FF;
        color: white;
    }
    .stButton>button:hover {
        background-color: #1565C0;
    }
</style>
""", unsafe_allow_html=True)

API_URL = os.getenv("API_URL", "http://localhost:8080")

# ==========================================
# Helper Functions
# ==========================================
@st.cache_data(ttl=5)
def check_api_health():
    try:
        res = requests.get(f"{API_URL}/health", timeout=3)
        return res.status_code == 200, res.json()
    except:
        return False, {}

def fetch_prediction():
    try:
        res = requests.get(f"{API_URL}/predict", timeout=10)
        res.raise_for_status()
        return res.json()
    except Exception as e:
        st.error(f"API Request Failed: {str(e)}")
        return None

def fetch_history():
    try:
        res = requests.get(f"{API_URL}/stats", timeout=5)
        if res.status_code == 200:
            return res.json().get('history', [])
        return []
    except:
        return []

# ==========================================
# Sidebar UI
# ==========================================
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/c/ca/Math-Function-Icon.svg/512px-Math-Function-Icon.svg.png", width=80)
    st.title("FDDR Engine")
    st.markdown("---")
    
    st.subheader("System Status")
    is_healthy, health_data = check_api_health()
    if is_healthy:
        st.success("✅ Backend API Online")
        if health_data.get('models_loaded'):
            st.info(f"🧠 Models Active:\n" + "\n".join([f"- {m.upper()}" for m in health_data['models_loaded']]))
        else:
            st.warning("⚠️ No strictly loaded models (Using Mock inference)")
    else:
        st.error("❌ Backend API Offline")
        st.stop()
        
    st.markdown("---")
    st.subheader("Configuration")
    st.text_input("GCP Bucket Name", "cloud-ai-platform-xyz", disabled=True)
    st.text_input("Data Blob Path", "SPX/DAT_MT_SPXUSD_M1.csv", disabled=True)
    
    st.markdown("---")
    st.markdown("### Resources")
    st.markdown("[TensorBoard Logs](http://localhost:6006)") # Placeholder link
    st.markdown("[Model Registry (Vertex AI)](https://console.cloud.google.com/vertex-ai)")

# ==========================================
# Main Layout
# ==========================================
st.title("🎯 ICT Silver Bullet: RL Agent Inference")
st.markdown("Real-time inference microservice leveraging Soft-Voting A2C + Recurrent PPO Ensembles.")

# Top Action Bar
col1, col2 = st.columns([1, 4])
with col1:
    action_button = st.button("Query Live Market")

# Data Presentation
if action_button:
    with st.spinner("Fetching latest 1-min market data and running forward pass..."):
        data = fetch_prediction()
        
        if data:
            st.markdown("### 📊 Live Inference Results")
            
            # Metrics Row
            m1, m2, m3, m4 = st.columns(4)
            
            # Dynamic coloring for action
            action_color = "#00E676" if data['action_label'] == "LONG" else "#FF1744" if data['action_label'] == "SHORT" else "#B0BEC5"
            
            with m1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-title">S&P 500 Price</div>
                    <div class="metric-value">${data['current_price']:.2f}</div>
                </div>
                """, unsafe_allow_html=True)
            with m2:
                st.markdown(f"""
                <div class="metric-card" style="border-left-color: {action_color}">
                    <div class="metric-title">Agent Action</div>
                    <div class="metric-value" style="color: {action_color}">{data['action_label']}</div>
                </div>
                """, unsafe_allow_html=True)
            with m3:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-title">Confidence</div>
                    <div class="metric-value">{data['confidence']:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)
            with m4:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-title">Latency</div>
                    <div class="metric-value">{(datetime.now().timestamp() - data['timestamp']) * 1000:.0f} ms</div>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("---")
            
            # Detailed breakdown and charts
            col_chart, col_details = st.columns([2, 1])
            
            with col_chart:
                st.markdown("### 📈 Recent Price Action (60m)")
                if 'ohlc' in data and data['ohlc']:
                    df_ohlc = pd.DataFrame(data['ohlc'])
                    fig = go.Figure(data=[go.Candlestick(x=df_ohlc['datetime'],
                                    open=df_ohlc['Open'],
                                    high=df_ohlc['High'],
                                    low=df_ohlc['Low'],
                                    close=df_ohlc['Close'])])
                    
                    if 'market_context' in data:
                        fig.add_hline(y=data['market_context']['BSL_15m'], line_dash="dash", line_color="green", annotation_text="15m BSL")
                        fig.add_hline(y=data['market_context']['SSL_15m'], line_dash="dash", line_color="red", annotation_text="15m SSL")
                    
                    fig.update_layout(xaxis_rangeslider_visible=False, height=400, margin=dict(l=0, r=0, t=30, b=0), template="plotly_dark")
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.warning("OHLC data not available.")

            with col_details:
                if 'probabilities' in data:
                    st.markdown("#### 🧠 Action Probability Distribution")
                    prob_df = pd.DataFrame(list(data['probabilities'].items()), columns=['Action', 'Probability (%)'])
                    prob_df.set_index('Action', inplace=True)
                    st.bar_chart(prob_df, height=200)

                if 'market_context' in data:
                    st.markdown("#### 📐 Market Context")
                    st.info(f"**Current 14-Period ATR:** {data['market_context']['ATR']:.2f} points\n\n"
                            f"**15m BSL:** {data['market_context']['BSL_15m']:.2f}\n\n"
                            f"**15m SSL:** {data['market_context']['SSL_15m']:.2f}")

                st.markdown("#### 🤖 Ensemble Voting Breakdown")
                votes = data.get('ensemble_votes', {})
                for model_name, vote in votes.items():
                    label = "LONG" if vote == 1 else "SHORT" if vote == 2 else "FLAT"
                    st.info(f"**{model_name.upper()}**: {label} (Code {vote})")
                    
                st.markdown("#### ⚙️ Technical Details")
                st.json({
                    "inference_timestamp": datetime.fromtimestamp(data['timestamp']).isoformat(),
                    "environment_status": "Normalized (Fuzzy DRL)",
                    "models_in_consensus": len(votes)
                })

            st.markdown("---")

            # --- Prediction History ---
            if 'prediction_history' in data and data['prediction_history']:
                st.markdown("### 🕒 Recent Prediction History")
                hist_df = pd.DataFrame(data['prediction_history'])
                st.dataframe(hist_df, use_container_width=True, hide_index=True)

# Render Historical Chart independently
history_data = fetch_history()
if history_data and len(history_data) > 1:
    st.markdown("### 📈 Recent Inference Trajectory")
    
    df_hist = pd.DataFrame(history_data)
    df_hist['time_str'] = pd.to_datetime(df_hist['timestamp'], unit='s').dt.strftime('%H:%M:%S')
    
    # Create dual-axis Plotly chart
    fig = go.Figure()
    
    # Add Price Line
    fig.add_trace(go.Scatter(
        x=df_hist['time_str'], 
        y=df_hist['current_price'],
        mode='lines+markers',
        name='S&P 500 Price',
        line=dict(color='#2962FF', width=2)
    ))
    
    # Map actions to marker colors
    colors = df_hist['recommended_action'].map({1: 'green', 2: 'red', 0: 'gray'})
    
    fig.add_trace(go.Scatter(
        x=df_hist['time_str'],
        y=df_hist['current_price'],
        mode='markers',
        name='Action Signal',
        marker=dict(size=df_hist['confidence']/5, color=colors, line=dict(width=1, color='white')),
        text=df_hist['action_label'] + ' (' + df_hist['confidence'].round(1).astype(str) + '%)',
        hoverinfo='text'
    ))
    
    fig.update_layout(
        template="plotly_dark",
        margin=dict(l=20, r=20, t=40, b=20),
        height=400,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    st.plotly_chart(fig, use_container_width=True)
elif action_button:
    st.info("Query more data to build the historical inference trajectory chart.")
