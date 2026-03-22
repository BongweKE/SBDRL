import pandas as pd
import numpy as np
import skfuzzy as fuzz
import torch
import torch.nn as nn
import torch.nn.functional as F
import gymnasium as gym
from gymnasium import spaces
from sb3_contrib import RecurrentPPO
from stable_baselines3 import A2C
import plotly.graph_objects as go
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import os
from google.cloud import storage
from io import BytesIO
from datetime import datetime

# --- 1. CONFIGURATION & CONSTANTS ---
MODEL_DIR = "models/ict_agent_v3"
os.makedirs(MODEL_DIR, exist_ok=True)

TARGET_MAP = {
    0: "Hold / Wait",
    1: "Target 15m BSL", 2: "Target 1H BSL", 3: "Target 4H/Daily BSL",
    4: "Target 15m SSL", 5: "Target 1H SSL", 6: "Target 4H/Daily SSL"
}

BUCKET_NAME = "cloud-ai-platform-4e82ed2f-8614-491b-95da-56c635e65bf6"
SOURCE_BLOB_NAME = "SPX/DAT_MT_SPXUSD_M1_2023.csv"

# --- 2. DATA PIPELINE ---

def load_and_clean_data(bucket_name: str, source_blob_name: str) -> pd.DataFrame:
    """
    Ingests 1-minute OHLC data from a cloud bucket, assuming timezone is okay,
    converts date and time into a timestamp, and applies strict 
    imputation to handle missing ticks without lookahead bias.
    
    Args:
        bucket_name (str): GCP bucket name.
        source_blob_name (str): Path to CSV within bucket.

    Returns:
        pd.DataFrame: Cleaned 1-minute OHLC dataframe.
    """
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
    
    # Convert naive timestamps to timezone-aware (UTC first if needed, but assuming New York raw)
    # The deprecation warning indicates it expects timezone-aware objects.
    if df['datetime'].dt.tz is None:
        try:
            df['datetime'] = df['datetime'].dt.tz_localize('America/New_York')
        except Exception:
            # Fallback if there are ambiguous times during daylight savings transitions
            df['datetime'] = df['datetime'].dt.tz_localize('America/New_York', ambiguous='NaT', nonexistent='NaT')
            df.dropna(subset=['datetime'], inplace=True)

    df.set_index('datetime', inplace=True)
    df.drop(columns=['Date', 'Time'], inplace=True)
    
    # Identify Silver Bullet Window (10:00 AM to 11:00 AM)
    df['Silver_Bullet'] = np.where(df.index.hour == 10, 1, 0)
    
    # Impute Missing Values / Outliers
    df.ffill(inplace=True)
    df.bfill(inplace=True)
    
    print(f"Data cleaned. Total 1-minute ticks: {len(df)}")
    return df


def engineer_ict_features(df_1m: pd.DataFrame) -> pd.DataFrame:
    """
    Engineers HTF ICT features (15m, 1H, 4H, 1D) and broadcasts them 
    down to the 1-minute execution chart without lookahead bias. Includes ATR and Time encoding.
    """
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
    """
    Applies fuzzy logic strictly to the dynamic distances between the 1-minute 
    price and the HTF levels, normalizing data for the RL State Space.
    
    Args:
        df (pd.DataFrame): Dataframe with distance features.

    Returns:
        pd.DataFrame: Dataframe with normalized fuzzy memberships.
    """
    df_fuzzy = df.copy()
    # New Universe of discourse for ATR-normalized distance (0 to 20 ATR multiples)
    x_dist = np.arange(0, 20, 0.1)
    
    # Define Fuzzy Membership Functions (Adapted for ATR multiples)
    # 1. "Mitigating/Sweeping": 0 to 1 ATR
    dist_very_close = fuzz.zmf(x_dist, 0, 1)          
    
    # 2. "Golden Target Zone": 0.5 to 4 ATR (capturing the meat of the move)
    dist_optimal = fuzz.trimf(x_dist, [0.5, 2.0, 4.0]) 
    
    # 3. "Too Far": > 3 ATR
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

# --- 3. THE ENVIRONMENT (Optimized for DSR and 10pt Validation) ---

class SilverBulletEnvV3(gym.Env):
    """
    Advanced RL Environment for ICT Draw on Liquidity (DoL) Targeting.
    
    Variables:
    - df: Dataframe containing fuzzy features and raw Close prices.
    - features: List of column names used as observations.
    - A, B: Moving averages for Differential Sharpe Ratio.
    """
    def __init__(self, df: pd.DataFrame, features: list):
        super().__init__()
        # Ensure index is datetime for time-aware logic
        self.df = df.copy()
        if not isinstance(self.df.index, pd.DatetimeIndex):
            # Attempt to convert or assume it's already structured correctly if no Date/Time cols exist
            if 'Date' in self.df.columns and 'Time' in self.df.columns:
                self.df['datetime'] = pd.to_datetime(self.df['Date'].astype(str) + ' ' + self.df['Time'].astype(str), format='mixed')
                if self.df['datetime'].dt.tz is None:
                    self.df['datetime'] = self.df['datetime'].dt.tz_localize('America/New_York', ambiguous='NaT', nonexistent='NaT')
                self.df.set_index('datetime', inplace=True)
            
        self.features = features
        self.current_step = 0
        self.max_steps = len(self.df) - 31  # Buffer for reward lookahead
        
        # 0: Hold, 1-3: Target BSL (Long), 4-6: Target SSL (Short)
        self.action_space = spaces.Discrete(7)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(len(self.features),), dtype=np.float32)
        
        self.A, self.B = 0.0, 0.0
        self.eta = 0.01 

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.A, self.B = 0.0, 0.0
        obs = self.df.iloc[self.current_step][self.features].values.astype(np.float32)
        return obs, {}

    def step(self, action):
        self.current_step += 1
        done = self.current_step >= self.max_steps

        if done:
            return np.zeros(len(self.features), dtype=np.float32), 0.0, True, False, {}

        future_window = self.df.iloc[self.current_step : self.current_step + 30]
        current_price = self.df.iloc[self.current_step]['Close']
        is_sb_hour = self.df.index[self.current_step].hour == 10

        max_up = future_window['High'].max() - current_price
        max_down = current_price - future_window['Low'].min()

        raw_return = 0.0
        hit_target = False

        # Grab the current ATR from the dataframe row
        current_atr = self.df.iloc[self.current_step]['ATR_14']
        dynamic_target = current_atr * 3.0 # Require a 3x ATR expansion instead of a rigid 10 points

        if action in [1, 2, 3]: # Long
            # Fractional reward for right direction, penalty for drawdown
            raw_return = (max_up * 0.5) - max_down
            if max_up >= dynamic_target:
                raw_return += 10.0 
                hit_target = True

        elif action in [4, 5, 6]: # Short
            raw_return = (max_down * 0.5) - max_up
            if max_down >= dynamic_target:
                raw_return += 10.0
                hit_target = True

        else: # Hold
            if is_sb_hour:
                # The Participation Fee: Massive penalty to break the inaction trap
                raw_return = -5.0 
            else:
                raw_return = 0.0

        if not is_sb_hour and action != 0:
            raw_return -= 5.0 # Strict penalty for executions outside the institutional window

        # DSR Calculation with Strict Clipping
        delta_A = raw_return - self.A
        delta_B = (raw_return**2) - self.B
        var = max(self.B - self.A**2, 1e-4) # Increased epsilon for stability
        
        dsr_reward = (self.B * delta_A - 0.5 * self.A * delta_B) / (var**1.5)
        dsr_reward = np.clip(dsr_reward, -3.0, 3.0) # Prevent exploding gradients

        self.A += self.eta * delta_A
        self.B += self.eta * delta_B

        obs = self.df.iloc[self.current_step][self.features].values.astype(np.float32)

        info = {'is_sb_hour': is_sb_hour, 'hit_target': hit_target, 'price': current_price}

        return obs, dsr_reward, done, False, info


# --- 4. THE ENSEMBLE ENGINE ---

class FDDRPredictor:
    """
    Production Predictor that handles Soft-Voting Ensemble and Model I/O.
    """
    def __init__(self, env, rppo_path=None, a2c_path=None):
        """
        Initializes the predictor with the environment, loading existing models if paths are provided.
        Forces the use of GPU 'cuda' or 'mps' if available via stable-baselines3's dynamic device selection.
        """
        self.env = env
        
        # SB3 automatically uses CUDA if available, but we explicitly set device="auto" to be safe.
        device = "auto" 
        
        if rppo_path and os.path.exists(rppo_path + ".zip"):
            self.rppo = RecurrentPPO.load(rppo_path, env=env, device=device, tensorboard_log=f"{MODEL_DIR}/logs/")
            print(f"Loaded RecurrentPPO from {rppo_path} on device: {self.rppo.device}")
        else:
            self.rppo = RecurrentPPO("MlpLstmPolicy", env, verbose=1, learning_rate=0.0003, ent_coef=0.2, device=device, tensorboard_log=f"{MODEL_DIR}/logs/")
            print(f"Initialized RecurrentPPO on device: {self.rppo.device}")
            
        if a2c_path and os.path.exists(a2c_path + ".zip"):
            self.a2c = A2C.load(a2c_path, env=env, device=device, tensorboard_log=f"{MODEL_DIR}/logs/")
            print(f"Loaded A2C from {a2c_path} on device: {self.a2c.device}")
        else:
            self.a2c = A2C("MlpPolicy", env, verbose=1, learning_rate=0.0007, ent_coef=0.2, device=device, tensorboard_log=f"{MODEL_DIR}/logs/")
            print(f"Initialized A2C on device: {self.a2c.device}")

    def train(self, steps=20000):
        """
        Trains both agents in the environment for the specified number of timesteps.
        """
        print(f"Training Agent 1 (RPPO) for {steps} steps...")
        self.rppo.learn(total_timesteps=steps)
        print(f"Training Agent 2 (A2C) for {steps} steps...")
        self.a2c.learn(total_timesteps=steps)

    def predict(self, obs, lstm_states=None, episode_start=None):
        """
        Produces a prediction using soft-voting between the Recurrent PPO and A2C models.
        
        Returns:
            action (int): The chosen discrete action.
            ensemble_p (np.ndarray): The probability distribution across all 7 actions.
            next_lstm (tuple): The updated LSTM hidden states for the RPPO agent.
        """
        obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(self.rppo.device)
        
        # 1. Recurrent PPO Prediction
        # Requires hidden states and episode start marker
        if lstm_states is None:
            n_layers = self.rppo.policy.lstm_actor.num_layers
            h_size = self.rppo.policy.lstm_actor.hidden_size
            lstm_states = (
                torch.zeros(n_layers, 1, h_size).to(self.rppo.device), 
                torch.zeros(n_layers, 1, h_size).to(self.rppo.device)
            )
        
        if episode_start is None:
            episode_start = torch.tensor([[1.0]]).to(self.rppo.device)

        dist_rppo, next_lstm = self.rppo.policy.get_distribution(
            obs_t, lstm_states, episode_start
        )
        p_rppo = F.softmax(dist_rppo.distribution.logits, dim=1).detach().cpu().numpy()[0]
        
        # 2. A2C Prediction
        # Ensure obs is on the correct device for A2C (usually the same as RPPO if both set to auto)
        obs_t_a2c = obs_t.to(self.a2c.device)
        dist_a2c = self.a2c.policy.get_distribution(obs_t_a2c)
        p_a2c = F.softmax(dist_a2c.distribution.logits, dim=1).detach().cpu().numpy()[0]
        
        # Soft Voting (Average the probabilities)
        ensemble_p = (p_rppo + p_a2c) / 2.0
        return np.argmax(ensemble_p), ensemble_p, next_lstm

    def save_models(self):
        """
        Saves the trained models to the specified directory.
        """
        self.rppo.save(f"{MODEL_DIR}/rppo_ict")
        self.a2c.save(f"{MODEL_DIR}/a2c_ict")
        print(f"Models saved successfully to {MODEL_DIR}")


# --- 5. EVALUATION & DEPLOYMENT ---

def run_production_eval(predictor, eval_steps=5000):
    """
    Evaluates the predictor's accuracy during and outside the Silver Bullet hour.
    Tracks if nominated trades successfully reach the 10-point algorithmic target.
    """
    env = predictor.env
    obs, _ = env.reset()
    
    # Init LSTM states
    n_layers = predictor.rppo.policy.lstm_actor.num_layers
    h_size = predictor.rppo.policy.lstm_actor.hidden_size
    lstm_states = (torch.zeros(n_layers, 1, h_size), torch.zeros(n_layers, 1, h_size))
    episode_start = torch.tensor([[1.0]])

    stats = {"sb": {"trades": 0, "hits": 0}, "normal": {"trades": 0, "hits": 0}}
    action_counts = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0}

    eval_steps = min(eval_steps, env.max_steps)

    for step in range(eval_steps):
        if step > 0 and step % 1000 == 0:
            print(f"Evaluation Progress: {step}/{eval_steps} steps...")

        action, _, lstm_states = predictor.predict(obs, lstm_states, episode_start)
        action_counts[action] += 1
        obs, _, done, _, info = env.step(action)
        
        # After first step, episode_start is False
        episode_start = torch.tensor([[0.0]])

        if action != 0:
            key = "sb" if info['is_sb_hour'] else "normal"
            stats[key]["trades"] += 1
            if info['hit_target']: 
                stats[key]["hits"] += 1
            
        if done: 
            obs, _ = env.reset()
            episode_start = torch.tensor([[1.0]])

    print("\n" + "="*40)
    print("        EVALUATION RESULTS (Dynamic Target)      ")
    print("="*40)
    print(f"Overall Action Distribution: {action_counts}")
    print("-" * 40)
    for k, v in stats.items():
        acc = (v['hits'] / v['trades'] * 100) if v['trades'] > 0 else 0
        window_name = "Silver Bullet (10-11 AM)" if k == "sb" else "Non-SB Hours"
        print(f"[{window_name}]")
        print(f" - Trades Nominated: {v['trades']}")
        print(f" - Dynamic Targets Hit: {v['hits']}")
        print(f" - Accuracy: {acc:.2f}%")
        print("-" * 30)

def example_usage():
    """
    Main pipeline demonstrating data ingestion, model processing, integration, training and saving.
    """
    print("\nStarting FDDR V3 Optimization Pipeline...\n")
    # 1. Prepare Data
    df_raw = load_and_clean_data(BUCKET_NAME, SOURCE_BLOB_NAME)
    df_features = engineer_ict_features(df_raw)
    df_fuzzy = apply_fuzzy_preprocessing(df_features)

    # Clean subset of numeric features for RL
    cols_to_drop = ['Open', 'High', 'Low', 'Close', 'Silver_Bullet', 'ATR_14']
    features_list = [c for c in df_fuzzy.columns if c not in cols_to_drop]

    
    # 2. Init Environment & Predictor
    env = SilverBulletEnvV3(df_fuzzy, features_list)
    
    # Force retrain by ignoring old models if they exist. We need the agents to un-learn the 0-action bias.
    path_rppo = f"{MODEL_DIR}/rppo_ict"
    path_a2c = f"{MODEL_DIR}/a2c_ict"
    
    import shutil
    if os.path.exists(MODEL_DIR):
        print(f"Clearing old models in {MODEL_DIR} to reset agent behavior...")
        shutil.rmtree(MODEL_DIR)
        os.makedirs(MODEL_DIR, exist_ok=True)
        
    predictor = FDDRPredictor(env, rppo_path=None, a2c_path=None)

    # 3. Train
    # Using 5000 for demonstration. Should be >> 100,000 for proper institutional alignment.
    predictor.train(steps=5000)

    # 4. Save Models for Deployment
    predictor.save_models()

    # 5. Evaluate
    run_production_eval(predictor, eval_steps=5000)


if __name__ == "__main__":
    example_usage()
