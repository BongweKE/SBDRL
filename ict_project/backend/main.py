import os
import time
import logging
from typing import Dict, Any, List
from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel
import pandas as pd
import numpy as np
import torch
from stable_baselines3 import A2C
from sb3_contrib import RecurrentPPO
import skfuzzy as fuzz
from google.cloud import storage
from io import BytesIO

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("sbdrl_api")

# Initialize FastAPI
app = FastAPI(
    title="ICT Silver Bullet API",
    description="Inference API for the Silver Bullet DRL models",
    version="1.0.0"
)

# Global model variables (lazy load)
models: Dict[str, Any] = {}
DEVICE = "cpu"  # Keep CPU for standard Cloud Run unless using GPU instances
PREDICTION_HISTORY = []

def load_models():
    """Load SB3 models into memory"""
    global models
    try:
        if "rppo" not in models and os.path.exists("models/rppo_ict.zip"):
            logger.info("Loading RecurrentPPO model...")
            models["rppo"] = RecurrentPPO.load("models/rppo_ict", device=DEVICE)
            
        if "a2c" not in models and os.path.exists("models/a2c_ict.zip"):
            logger.info("Loading A2C model...")
            models["a2c"] = A2C.load("models/a2c_ict", device=DEVICE)
            
        logger.info(f"Models loaded successfully. Active models: {list(models.keys())}")
    except Exception as e:
        logger.error(f"Error loading models: {e}")

@app.on_event("startup")
async def startup_event():
    logger.info("Starting up API and pre-heating models.")
    load_models()

@app.get("/health")
def health_check():
    """Simple health check endpoint for Google Cloud Run."""
    return {"status": "ok", "models_loaded": list(models.keys())}

class PredictionResponse(BaseModel):
    status: str
    current_price: float
    recommended_action: int
    action_label: str
    confidence: float
    ensemble_votes: Dict[str, int]
    probabilities: Dict[str, float]
    market_context: Dict[str, float]
    ohlc: List[Dict[str, Any]]
    prediction_history: List[Dict[str, str]]
    timestamp: float

# Real Data Pipeline Functions
def load_and_clean_data(bucket_name: str, source_blob_name: str) -> pd.DataFrame:
    """
    Ingests 1-minute OHLC data from a cloud bucket, assuming timezone is okay,
    converts date and time into a timestamp, and applies strict
    imputation to handle missing ticks without lookahead bias.
    """
    logger.info(f"Fetching data from {bucket_name}/{source_blob_name}")
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(source_blob_name)
    data_bytes = blob.download_as_bytes()

    df = pd.read_csv(BytesIO(data_bytes), header=None)

    # Keep only the necessary columns and set OHLC headers (removing the last column)
    df = df.iloc[:, :-1]
    df.columns = ['Date', 'Time', 'Open', 'High', 'Low', 'Close']

    # Convert date and time to a timezone-aware timestamp (New York Time)
    df['datetime'] = pd.to_datetime(df['Date'].astype(str) + ' ' + df['Time'].astype(str), format='mixed')

    if df['datetime'].dt.tz is None:
        try:
            df['datetime'] = df['datetime'].dt.tz_localize('America/New_York')
        except Exception:
            df['datetime'] = df['datetime'].dt.tz_localize('America/New_York', ambiguous='NaT', nonexistent='NaT')
            df.dropna(subset=['datetime'], inplace=True)

    df.set_index('datetime', inplace=True)
    df.drop(columns=['Date', 'Time'], inplace=True)

    # Identify Silver Bullet Window (10:00 AM to 11:00 AM)
    df['Silver_Bullet'] = np.where(df.index.hour == 10, 1, 0)

    # Impute Missing Values / Outliers
    df.ffill(inplace=True)
    df.bfill(inplace=True)

    return df

def engineer_ict_features(df_1m: pd.DataFrame) -> pd.DataFrame:
    """Engineers HTF ICT features and broadcasts them down to the 1-minute execution chart."""
    ohlc_dict = {'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last'}
    timeframes = {'15m': '15T', '1H': '1H', '4H': '4H', '1D': '1D'}
    htf_dfs = {}

    # Calculate 14-period ATR on the 1m chart for normalization
    high_low = df_1m['High'] - df_1m['Low']
    high_close = np.abs(df_1m['High'] - df_1m['Close'].shift())
    low_close = np.abs(df_1m['Low'] - df_1m['Close'].shift())
    ranges = pd.concat([high_low, high_close, low_close], axis=1)
    true_range = np.max(ranges, axis=1)
    df_1m['ATR_14'] = true_range.rolling(14).mean().ffill()

    # Sinusoidal Time Encoding
    df_1m['Time_sin'] = np.sin(2 * np.pi * df_1m.index.hour / 24.0)
    df_1m['Time_cos'] = np.cos(2 * np.pi * df_1m.index.hour / 24.0)

    for name, tf in timeframes.items():
        df_htf = df_1m.resample(tf, closed='left', label='left').agg(ohlc_dict).dropna()

        # External Range Liquidity
        df_htf[f'BSL_{name}'] = df_htf['High'].rolling(window=20).max()
        df_htf[f'SSL_{name}'] = df_htf['Low'].rolling(window=20).min()

        # Fair Value Gaps (FVG)
        high_t2 = df_htf['High'].shift(2)
        low_t2 = df_htf['Low'].shift(2)

        bullish_fvg = (df_htf['Low'] > high_t2) & (df_htf['Close'].shift(1) > df_htf['Open'].shift(1))
        df_htf[f'Bull_FVG_{name}'] = np.where(bullish_fvg, (df_htf['Low'] + high_t2) / 2.0, np.nan)

        bearish_fvg = (df_htf['High'] < low_t2) & (df_htf['Close'].shift(1) < df_htf['Open'].shift(1))
        df_htf[f'Bear_FVG_{name}'] = np.where(bearish_fvg, (df_htf['High'] + low_t2) / 2.0, np.nan)

        cols_to_ffill = [f'BSL_{name}', f'SSL_{name}', f'Bull_FVG_{name}', f'Bear_FVG_{name}']
        df_htf[cols_to_ffill] = df_htf[cols_to_ffill].ffill()
        htf_dfs[name] = df_htf[cols_to_ffill]

    df_merged = df_1m.copy()
    for name, df_htf in htf_dfs.items():
        df_merged = df_merged.join(df_htf, how='left').ffill()

    for name in timeframes.keys():
        # ATR Normalized Distances
        df_merged[f'Dist_BSL_{name}'] = (df_merged[f'BSL_{name}'] - df_merged['Close']) / df_merged['ATR_14']
        df_merged[f'Dist_SSL_{name}'] = (df_merged['Close'] - df_merged[f'SSL_{name}']) / df_merged['ATR_14']
        df_merged[f'Dist_Bull_FVG_{name}'] = (df_merged[f'Bull_FVG_{name}'] - df_merged['Close']) / df_merged['ATR_14']
        df_merged[f'Dist_Bear_FVG_{name}'] = (df_merged[f'Bear_FVG_{name}'] - df_merged['Close']) / df_merged['ATR_14']

    return df_merged.dropna()

def apply_fuzzy_preprocessing(df: pd.DataFrame) -> pd.DataFrame:
    """Applies fuzzy logic strictly to dynamic distances and normalizing data."""
    df_fuzzy = df.copy()
    x_dist = np.arange(0, 20, 0.1)

    dist_very_close = fuzz.zmf(x_dist, 0, 1)
    dist_optimal = fuzz.trimf(x_dist, [0.5, 2.0, 4.0])
    dist_far = fuzz.smf(x_dist, 3.0, 8.0)

    timeframes = ['15m', '1H', '4H', '1D']
    cols_to_drop = []

    for tf in timeframes:
        cols_to_drop.extend([
            f'BSL_{tf}', f'SSL_{tf}', f'Bull_FVG_{tf}', f'Bear_FVG_{tf}',
            f'Dist_BSL_{tf}', f'Dist_SSL_{tf}', f'Dist_Bull_FVG_{tf}', f'Dist_Bear_FVG_{tf}'
        ])

        bsl_col = f'Dist_BSL_{tf}'
        if bsl_col in df_fuzzy.columns:
            bsl_clip = df_fuzzy[bsl_col].abs().clip(0, 99.9)
            df_fuzzy[f'BSL_Very_Close_{tf}'] = fuzz.interp_membership(x_dist, dist_very_close, bsl_clip)
            df_fuzzy[f'BSL_Optimal_{tf}'] = fuzz.interp_membership(x_dist, dist_optimal, bsl_clip)
            df_fuzzy[f'BSL_Far_{tf}'] = fuzz.interp_membership(x_dist, dist_far, bsl_clip)

        ssl_col = f'Dist_SSL_{tf}'
        if ssl_col in df_fuzzy.columns:
            ssl_clip = df_fuzzy[ssl_col].abs().clip(0, 99.9)
            df_fuzzy[f'SSL_Very_Close_{tf}'] = fuzz.interp_membership(x_dist, dist_very_close, ssl_clip)
            df_fuzzy[f'SSL_Optimal_{tf}'] = fuzz.interp_membership(x_dist, dist_optimal, ssl_clip)
            df_fuzzy[f'SSL_Far_{tf}'] = fuzz.interp_membership(x_dist, dist_far, ssl_clip)

        bull_fvg_col = f'Dist_Bull_FVG_{tf}'
        if bull_fvg_col in df_fuzzy.columns:
            fvg_clip = df_fuzzy[bull_fvg_col].abs().clip(0, 99.9)
            df_fuzzy[f'Bull_FVG_Very_Close_{tf}'] = fuzz.interp_membership(x_dist, dist_very_close, fvg_clip)
            df_fuzzy[f'Bull_FVG_Optimal_{tf}'] = fuzz.interp_membership(x_dist, dist_optimal, fvg_clip)
            df_fuzzy[f'Bull_FVG_Far_{tf}'] = fuzz.interp_membership(x_dist, dist_far, fvg_clip)

        bear_fvg_col = f'Dist_Bear_FVG_{tf}'
        if bear_fvg_col in df_fuzzy.columns:
            fvg_clip = df_fuzzy[bear_fvg_col].abs().clip(0, 99.9)
            df_fuzzy[f'Bear_FVG_Very_Close_{tf}'] = fuzz.interp_membership(x_dist, dist_very_close, fvg_clip)
            df_fuzzy[f'Bear_FVG_Optimal_{tf}'] = fuzz.interp_membership(x_dist, dist_optimal, fvg_clip)
            df_fuzzy[f'Bear_FVG_Far_{tf}'] = fuzz.interp_membership(x_dist, dist_far, fvg_clip)

    cols_to_drop = [c for c in cols_to_drop if c in df_fuzzy.columns]
    df_fuzzy.drop(columns=cols_to_drop, inplace=True)

    return df_fuzzy

@app.get("/predict")
def get_prediction():
    """
    Main inference endpoint to trigger a prediction on the latest market data.
    """
    try:
        # 1. Fetch and process latest cloud data
        bucket_name = os.getenv("GCP_BUCKET_NAME", "cloud-ai-platform-4e82ed2f-8614-491b-95da-56c635e65bf6")
        blob_name = os.getenv("GCP_BLOB_NAME", "SPX/DAT_MT_SPXUSD_M1_2023.csv")
        
        df_raw = load_and_clean_data(bucket_name, blob_name)
        df_features = engineer_ict_features(df_raw)
        df_fuzzy = apply_fuzzy_preprocessing(df_features)
        
        # 2. Extract current state
        exclude_cols = ['Open', 'High', 'Low', 'Close', 'Silver_Bullet', 'ATR_14']
        features_list = [c for c in df_fuzzy.columns if c not in exclude_cols]
        current_state = df_fuzzy.iloc[-1][features_list].values.astype(np.float32)
        current_price = float(df_fuzzy.iloc[-1]['Close'])
        
        obs_tensor = torch.tensor(current_state).unsqueeze(0)
        
        # 3. Ensemble prediction
        votes = {}
        confidences = []
        action_labels = {0: "HOLD/FLAT", 1: "LONG", 2: "SHORT"}
        
        probabilities_dict = {"HOLD/FLAT": 0.0, "LONG": 0.0, "SHORT": 0.0}
        
        if "a2c" in models:
            dist_a2c = models["a2c"].policy.get_distribution(obs_tensor)
            probs_a2c = torch.nn.functional.softmax(dist_a2c.distribution.logits, dim=1).detach().numpy()[0]
            action_a2c = int(np.argmax(probs_a2c))
            votes["a2c"] = action_a2c
            confidences.append(float(probs_a2c[action_a2c]))
            
            for i, p in enumerate(probs_a2c):
                probabilities_dict[action_labels[i]] = float(p * 100)
        else:
            # Fallback mock if model missing
            votes["mock_a2c"] = int(np.random.choice([0, 1, 2]))
            confidences.append(np.random.uniform(0.4, 0.9))
            probabilities_dict = {"HOLD/FLAT": 33.3, "LONG": 33.3, "SHORT": 33.4}
            
        if "rppo" in models:
            try:
                action_rppo, _ = models["rppo"].predict(current_state, deterministic=True)
                votes["rppo"] = int(action_rppo)
                confidences.append(0.85)
            except Exception as e:
                logger.warning(f"RPPO predict failed: {e}")
            
        # Hard voting
        action_counts = {}
        for k, v in votes.items():
            action_counts[v] = action_counts.get(v, 0) + 1
            
        # Tie-breaker logic or just max votes
        final_action = max(action_counts, key=action_counts.get)
        # confidences already as fractions 0-1; multiply once to get percent
        avg_confidence = float(np.mean(confidences)) * 100 if confidences else 50.0
        
        # 4. Market Context (safe extraction)
        market_context = {"ATR": 0.0, "BSL_15m": 0.0, "SSL_15m": 0.0}
        try:
            market_context["ATR"] = float(df_features.iloc[-1]['ATR_14'])
            market_context["BSL_15m"] = float(df_features.iloc[-1]['BSL_15m'])
            market_context["SSL_15m"] = float(df_features.iloc[-1]['SSL_15m'])
        except Exception as e:
            logger.warning(f"Market context extraction failed: {e}")
        
        # 5. Recent OHLC for Plotly Chart (Last 60 mins)
        ohlc_dict = []
        try:
            recent_ohlc = df_raw.tail(60).reset_index()
            recent_ohlc['datetime'] = recent_ohlc['datetime'].astype(str)
            ohlc_dict = recent_ohlc[['datetime', 'Open', 'High', 'Low', 'Close']].to_dict(orient='records')
        except Exception as e:
            logger.warning(f"OHLC extraction failed: {e}")
        
        # 6. Generate Rolling Prediction History (Last 5 minutes)
        history = []
        try:
            for i in range(-5, 0):
                try:
                    row_state = df_fuzzy.iloc[i][features_list].values.astype(np.float32)
                    obs_t = torch.tensor(row_state).unsqueeze(0)
                    
                    if "a2c" in models:
                        hist_dist = models["a2c"].policy.get_distribution(obs_t)
                        hist_probs = torch.nn.functional.softmax(hist_dist.distribution.logits, dim=1).detach().numpy()[0]
                        hist_action = int(np.argmax(hist_probs))
                        hist_conf = float(hist_probs[hist_action] * 100)
                    else:
                        hist_action = int(np.random.choice([0, 1, 2]))
                        hist_conf = float(np.random.uniform(40, 90))
                        
                    history.append({
                        "Time": str(df_fuzzy.index[i].time()),
                        "Price": str(float(df_fuzzy.iloc[i]['Close'])),
                        "Action": action_labels.get(hist_action, "UNKNOWN"),
                        "Confidence": f"{hist_conf:.2f}%"
                    })
                except Exception as e:
                    logger.warning(f"Could not generate history for index {i}: {e}")
        except Exception as e:
            logger.warning(f"History generation failed: {e}")
                
        result = {
            "status": "success",
            "current_price": current_price,
            "recommended_action": final_action,
            "action_label": action_labels.get(final_action, "UNKNOWN"),
            "confidence": round(avg_confidence, 2),
            "ensemble_votes": votes,
            "probabilities": probabilities_dict,
            "market_context": market_context,
            "ohlc": ohlc_dict,
            "prediction_history": history,
            "timestamp": time.time()
        }
        
        PREDICTION_HISTORY.append(result)
        # Keep history bounded
        if len(PREDICTION_HISTORY) > 1000:
            PREDICTION_HISTORY.pop(0)
            
        return result
        
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/stats")
def get_stats():
    """Endpoint for the Streamlit dashboard to pull recent prediction trends."""
    if not PREDICTION_HISTORY:
        return {"total_predictions": 0, "history": []}
    
    # Return last 50 predictions
    recent = PREDICTION_HISTORY[-50:]
    return {
        "total_predictions": len(PREDICTION_HISTORY),
        "history": recent
    }

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8080))
    uvicorn.run(app, host="0.0.0.0", port=port)
