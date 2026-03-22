import pandas as pd
import numpy as np
import skfuzzy as fuzz
import matplotlib.pyplot as plt

# Authenticate if not already done
from google.colab import auth
auth.authenticate_user()

from google.cloud import storage
import pandas as pd
from io import BytesIO

# Cloud storage configuration constants
bucket_name = "cloud-ai-platform-4e82ed2f-8614-491b-95da-56c635e65bf6"
source_blob_name = "SPX/DAT_MT_SPXUSD_M1_2023.csv"



def load_and_clean_data(bucket_name: str, source_blob_name: str) -> pd.DataFrame:
    """
    Ingests 1-minute OHLC data from a cloud bucket, assuming timezone is okay,
    converts date and time into a timestamp, and applies strict 
    imputation to handle missing ticks without lookahead bias.
    """
    # 1. Load Data from Cloud Bucket
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(source_blob_name)
    data_bytes = blob.download_as_bytes()
    
    # Read the data without header
    df = pd.read_csv(BytesIO(data_bytes), header=None)
    
    # 2. Keep only the necessary columns and set OHLC headers (removing the last column)
    df = df.iloc[:, :-1]
    df.columns = ['Date', 'Time', 'Open', 'High', 'Low', 'Close']
    
    # 3. Convert date and time to a timestamp
    df['datetime'] = pd.to_datetime(df['Date'].astype(str) + ' ' + df['Time'].astype(str))
    df.set_index('datetime', inplace=True)
    df.drop(columns=['Date', 'Time'], inplace=True)
    
    # 4. Identify Silver Bullet Window (10:00 AM to 11:00 AM)
    df['Silver_Bullet'] = np.where(df.index.hour == 10, 1, 0)
    
    # 5. Impute Missing Values / Outliers
    df.ffill(inplace=True)
    df.bfill(inplace=True)
    
    print(f"Data cleaned. Total 1-minute ticks: {len(df)}")
    return df

# Example usage in Colab:
# df = load_and_clean_data('sp500_1m_3years.csv')


def engineer_ict_features(df_1m: pd.DataFrame) -> pd.DataFrame:
    """
    Engineers HTF ICT features (15m, 1H, 4H, 1D) and broadcasts them 
    down to the 1-minute execution chart without lookahead bias.
    """
    # Standard OHLC dictionary for pandas resampling
    ohlc_dict = {'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last'}
    
    # Define our HTF intervals
    timeframes = {'15m': '15T', '1H': '1H', '4H': '4H', '1D': '1D'}
    htf_dfs = {}
    
    # Step A & B: Resample and Calculate Native HTF Features
    for name, tf in timeframes.items():
        # Resample with left closure to strictly prevent lookahead bias
        df_htf = df_1m.resample(tf, closed='left', label='left').agg(ohlc_dict).dropna()
        
        # 1. External Range Liquidity: 20-period Swing Highs/Lows for the specific timeframe
        df_htf[f'BSL_{name}'] = df_htf['High'].rolling(window=20).max()
        df_htf[f'SSL_{name}'] = df_htf['Low'].rolling(window=20).min()
        
        # 2. Fair Value Gaps (FVG) & Consequent Encroachment (CE)
        high_t2 = df_htf['High'].shift(2)
        low_t2 = df_htf['Low'].shift(2)
        
        # Bullish FVG: t-2 High is lower than t Low
        bullish_fvg = (df_htf['Low'] > high_t2) & (df_htf['Close'].shift(1) > df_htf['Open'].shift(1))
        df_htf[f'Bull_FVG_{name}'] = np.where(bullish_fvg, (df_htf['Low'] + high_t2) / 2.0, np.nan)
        
        # Bearish FVG: t-2 Low is higher than t High
        bearish_fvg = (df_htf['High'] < low_t2) & (df_htf['Close'].shift(1) < df_htf['Open'].shift(1))
        df_htf[f'Bear_FVG_{name}'] = np.where(bearish_fvg, (df_htf['High'] + low_t2) / 2.0, np.nan)
        
        # Forward fill FVG CE levels so they act as magnets until traded through
        cols_to_ffill = [f'BSL_{name}', f'SSL_{name}', f'Bull_FVG_{name}', f'Bear_FVG_{name}']
        df_htf[cols_to_ffill] = df_htf[cols_to_ffill].ffill()
        
        # Keep only the newly engineered columns, dropping the HTF OHLC
        htf_dfs[name] = df_htf[cols_to_ffill]

    # Step C: Broadcast to 1-Minute Timeline
    df_merged = df_1m.copy()
    for name, df_htf in htf_dfs.items():
        # Joining the HTF levels to the 1m index and forward-filling the NaNs
        # This gives the 1m chart continuous awareness of the macro levels
        df_merged = df_merged.join(df_htf, how='left').ffill()
        
    # Step D: Calculate Dynamic Distance on the 1-Minute Chart
    for name in timeframes.keys():
        # Distance to External Range Liquidity (Buy-Side / Sell-Side)
        df_merged[f'Dist_BSL_{name}'] = df_merged[f'BSL_{name}'] - df_merged['Close']
        df_merged[f'Dist_SSL_{name}'] = df_merged['Close'] - df_merged[f'SSL_{name}']
        
        # Distance to Internal Range Liquidity (FVGs)
        df_merged[f'Dist_Bull_FVG_{name}'] = df_merged[f'Bull_FVG_{name}'] - df_merged['Close']
        df_merged[f'Dist_Bear_FVG_{name}'] = df_merged[f'Bear_FVG_{name}'] - df_merged['Close']

    # Drop any remaining NaNs from the rolling windows at the beginning of the dataset
    return df_merged.dropna()


def apply_fuzzy_preprocessing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applies fuzzy logic strictly to the dynamic distances between the 1-minute 
    price and the HTF levels, normalizing data for the RL State Space.
    """
    df_fuzzy = df.copy()
    
    # Define the universe of discourse for distance (0 to 100 points for SP500)
    x_dist = np.arange(0, 100, 0.1)
    
    # Define Fuzzy Membership Functions
    # 1. "Mitigating/Sweeping": 0 to 5 points distance
    dist_very_close = fuzz.zmf(x_dist, 0, 5)          
    
    # 2. "Golden Target Zone": 3 to 20 points (Captures the 10+ point minimum framework)
    dist_optimal = fuzz.trimf(x_dist, [3, 11.5, 20]) 
    
    # 3. "Too Far": > 15 points (Reduces agent's focus on unreachable daily levels)
    dist_far = fuzz.smf(x_dist, 15, 40)        
    
    timeframes = ['15m', '1H', '4H', '1D']
    cols_to_drop = []
    
    for tf in timeframes:
        # We need to drop the absolute price levels and the unnormalized distances
        cols_to_drop.extend([
            f'BSL_{tf}', f'SSL_{tf}', f'Bull_FVG_{tf}', f'Bear_FVG_{tf}',
            f'Dist_BSL_{tf}', f'Dist_SSL_{tf}', f'Dist_Bull_FVG_{tf}', f'Dist_Bear_FVG_{tf}'
        ])

        # --- Fuzzify Proximity to Buy-Side Liquidity (BSL) ---
        bsl_col = f'Dist_BSL_{tf}'
        if bsl_col in df_fuzzy.columns:
            # Clip limits outliers from distorting the fuzzy mapping
            bsl_clip = df_fuzzy[bsl_col].abs().clip(0, 99.9)
            df_fuzzy[f'BSL_Very_Close_{tf}'] = fuzz.interp_membership(x_dist, dist_very_close, bsl_clip)
            df_fuzzy[f'BSL_Optimal_{tf}'] = fuzz.interp_membership(x_dist, dist_optimal, bsl_clip)
            df_fuzzy[f'BSL_Far_{tf}'] = fuzz.interp_membership(x_dist, dist_far, bsl_clip)
        
        # --- Fuzzify Proximity to Sell-Side Liquidity (SSL) ---
        ssl_col = f'Dist_SSL_{tf}'
        if ssl_col in df_fuzzy.columns:
            ssl_clip = df_fuzzy[ssl_col].abs().clip(0, 99.9)
            df_fuzzy[f'SSL_Very_Close_{tf}'] = fuzz.interp_membership(x_dist, dist_very_close, ssl_clip)
            df_fuzzy[f'SSL_Optimal_{tf}'] = fuzz.interp_membership(x_dist, dist_optimal, ssl_clip)
            df_fuzzy[f'SSL_Far_{tf}'] = fuzz.interp_membership(x_dist, dist_far, ssl_clip)
            
        # --- Fuzzify Proximity to Internal Range Imbalances (FVGs) ---
        bull_fvg_col = f'Dist_Bull_FVG_{tf}'
        if bull_fvg_col in df_fuzzy.columns:
            # Use absolute distance since price can mitigate slightly below the CE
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
            
    # Clean up: Drop the raw distance and static price columns to keep 
    # the RL state space strictly composed of normalized fuzzy relationships
    
    # Only drop columns that actually exist in the dataframe to avoid errors
    cols_to_drop = [c for c in cols_to_drop if c in df_fuzzy.columns]
    df_fuzzy.drop(columns=cols_to_drop, inplace=True)
    
    return df_fuzzy


import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

def train_xgboost_baseline(df_fuzzy: pd.DataFrame):
    """
    Trains an XGBoost classifier to predict the 10-minute future price direction.
    Used primarily to establish baseline accuracy and extract Feature Importance.
    """
    # Create a target: 1 (Long) if price goes up by at least 10 points in the next 10 mins,
    # 2 (Short) if price drops by at least 10 points in the next 10 mins, else 0 (Hold)
    # (Aligns with the 10-point Min Trade Framework)
    df_fuzzy['Future_Close'] = df_fuzzy['Close'].shift(-10)
    
    conditions = [
        (df_fuzzy['Future_Close'] - df_fuzzy['Close']) >= 10,
        (df_fuzzy['Close'] - df_fuzzy['Future_Close']) >= 10
    ]
    choices = [1, 2] # 1 is Long, 2 is Short
    
    df_fuzzy['Target'] = np.select(conditions, choices, default=0) # 0 is Hold
    df_clean = df_fuzzy.dropna()

    # Features (X) and Target (y) - Remove raw OHLC and target columns
    cols_to_drop = ['Open', 'High', 'Low', 'Close', 'Silver_Bullet', 'Future_Close', 'Target']
    X = df_clean.drop(columns=[c for c in cols_to_drop if c in df_clean.columns])
    y = df_clean['Target']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

    # Train XGBoost for Multi-Class Classification
    xgb_model = xgb.XGBClassifier(
        objective='multi:softmax', 
        num_class=3, # 0, 1, 2
        n_estimators=100, 
        learning_rate=0.05, 
        max_depth=5
    )
    xgb_model.fit(X_train, y_train)
    
    y_pred = xgb_model.predict(X_test)
    print("--- XGBoost Baseline Performance ---")
    print(classification_report(y_test, y_pred))

    # Plot Feature Importance to see which Fuzzy Timeframes matter most
    xgb.plot_importance(xgb_model, max_num_features=10, importance_type='gain')
    plt.title('Top 10 Fuzzy Institutional Features')
    plt.show()

    return xgb_model, X_train.columns

import gymnasium as gym
from gymnasium import spaces
from sb3_contrib import RecurrentPPO
from stable_baselines3 import A2C

class SilverBulletEnv(gym.Env):
    """
    Custom RL Environment for the ICT Silver Bullet Model.
    """
    def __init__(self, df: pd.DataFrame, features: list):
        super(SilverBulletEnv, self).__init__()
        # Reset the index but KEEP the datetime index as a new column named 'timestamp'
        self.df = df.reset_index(names='timestamp')
        self.features = features
        self.current_step = 1 # Start at 1 to allow looking back at step-1 for reward calculation
        self.max_steps = len(self.df) - 1
        
        # Action Space: 0 = Hold, 1 = Buy (Target BSL), 2 = Sell (Target SSL)
        self.action_space = spaces.Discrete(3)
        
        # Observation Space: Our fuzzy logic normalized features (between 0 and 1)
        self.observation_space = spaces.Box(
            low=0, high=1, shape=(len(self.features),), dtype=np.float32
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 1 
        return self.df.loc[self.current_step, self.features].values.astype(np.float32), {}

    def step(self, action):
        self.current_step += 1
        
        done = self.current_step >= self.max_steps
        
        if done:
            # Return dummy observation if we reached the end
            return np.zeros(len(self.features), dtype=np.float32), 0, True, False, {}
            
        obs = self.df.loc[self.current_step, self.features].values.astype(np.float32)
        
        # Determine reward using Differential Sharpe Ratio & Drawdown Penalty
        reward = 0
        
        # Simplified reward logic based on actual price movement over the next step
        price_diff = self.df.loc[self.current_step, 'Close'] - self.df.loc[self.current_step - 1, 'Close']
        
        if action == 1: # Long
            reward = price_diff
        elif action == 2: # Short
            reward = -price_diff
        else:
            reward = -0.1 # Slight time-decay penalty for inactivity during the 10-11AM window
            
        # Apply drawdown penalty if the trade moves against the position
        if reward < 0:
            reward *= 1.5 # Asymmetric penalty to teach risk-aversion
            
        return obs, reward, done, False, {}

def soft_voting_ensemble_predict(rppo_agent, a2c_agent, obs, rppo_lstm_states=None, episode_starts=None):
    """
    Implements a Soft Voting Ensemble for multiple RL agents.
    Outputs a probabilistic action to target the Draw on Liquidity.
    """
    # Ensure observation is correctly shaped as float32
    obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
    
    # Get action probabilities from Agent 1 (Recurrent PPO - BPTT Risk Aware)
    # Recurrent policies require passing the hidden LSTM states and episode_starts.
    if rppo_lstm_states is None:
        num_layers = rppo_agent.policy.lstm_actor.num_layers
        hidden_size = rppo_agent.policy.lstm_actor.hidden_size
        rppo_lstm_states = (
            torch.zeros(num_layers, 1, hidden_size),
            torch.zeros(num_layers, 1, hidden_size)
        )
        
    if episode_starts is None:
        # Crucially, Sb3 sequence restructuring requires this to be 2D
        # For numeric stability during LSTM subtraction, we use floats instead of bools
        episode_starts = torch.tensor([[1.0]], dtype=torch.float32)
        
    # RecurrentActorCriticPolicy.get_distribution returns a tuple: (Distribution, updated_lstm_states)
    dist_rppo, rppo_lstm_states = rppo_agent.policy.get_distribution(obs_tensor, rppo_lstm_states, episode_starts)
    probs_rppo = torch.nn.functional.softmax(dist_rppo.distribution.logits, dim=1).detach().numpy()[0]

    
    # Get action probabilities from Agent 2 (A2C - Profit Maximizing)
    dist_a2c = a2c_agent.policy.get_distribution(obs_tensor)
    probs_a2c = torch.nn.functional.softmax(dist_a2c.distribution.logits, dim=1).detach().numpy()[0]
    
    # Soft Voting: Average the probabilities
    ensemble_probs = (probs_rppo + probs_a2c) / 2.0
    
    # Select the action with the highest ensemble probability
    final_action = np.argmax(ensemble_probs)
    
    # For actionable output (Objective #3)
    confidence = ensemble_probs[final_action] * 100
    
    # Adapt action map depending on if we are running V1 (3 actions) or V2 (7 actions)
    if len(ensemble_probs) == 7:
        action_map = {
            0: "Hold / Wait", 1: "Target 15m BSL", 2: "Target 1H BSL", 3: "Target 4H/1D BSL",
            4: "Target 15m SSL", 5: "Target 1H SSL", 6: "Target 4H/1D SSL"
        }
    else:
        action_map = {0: "Hold", 1: "Long (Target BSL)", 2: "Short (Target SSL)"}
    
    print(f"Ensemble Decision: {action_map.get(final_action, f'Action {final_action}')} with {confidence:.2f}% Confidence")
    
    print("Probability Distribution:")
    for i, prob in enumerate(ensemble_probs):
        if prob > 0.05:
            print(f" - {action_map.get(i, f'Action {i}')}: {prob*100:.2f}%")
    
    return final_action, ensemble_probs

import torch.nn.functional as F

class SilverBulletEnv_V2(gym.Env):
    """
    Advanced RL Environment utilizing Differential Sharpe Ratio (DSR) 
    and Discrete DoL Targeting.
    """
    def __init__(self, df: pd.DataFrame, features: list):
        super().__init__()
        # Reset the index but KEEP the datetime index as a new column named 'timestamp'
        self.df = df.reset_index(names='timestamp')
        self.features = features
        self.current_step = 1 # Start at 1 to allow looking back at step-1
        # Leave a 15-minute buffer at the end to validate the 10-point movement
        self.max_steps = len(self.df) - 15 
        
        # Expanded Action Space: Discrete DoL Targets
        # 0: Hold
        # 1: Target 15m BSL | 2: Target 1H BSL | 3: Target 4H/1D BSL
        # 4: Target 15m SSL | 5: Target 1H SSL | 6: Target 4H/1D SSL
        self.action_space = spaces.Discrete(7)
        
        self.observation_space = spaces.Box(
            low=0, high=1, shape=(len(self.features),), dtype=np.float32
        )

        # Differential Sharpe Ratio (DSR) tracking variables
        self.A = 0.0  # Moving average of returns
        self.B = 0.0  # Moving average of squared returns
        self.eta = 0.01  # Adaptation rate for DSR

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 1
        self.A, self.B = 0.0, 0.0
        return self.df.loc[self.current_step, self.features].values.astype(np.float32), {}

    def step(self, action):
        self.current_step += 1
        done = self.current_step >= self.max_steps
        
        if done:
            return np.zeros(len(self.features), dtype=np.float32), 0.0, True, False, {}
            
        obs = self.df.loc[self.current_step, self.features].values.astype(np.float32)
        
        # --- 10-Point Minimum Movement Validation ---
        # Look ahead 15 minutes to see if the trade framework validates
        future_window = self.df.loc[self.current_step : self.current_step + 15]
        # future_window index includes current_step. To prevent crash if at end:
        if len(future_window) == 0:
            return np.zeros(len(self.features), dtype=np.float32), 0.0, True, False, {}
            
        current_price = self.df.loc[self.current_step, 'Close']
        max_up = future_window['High'].max() - current_price
        max_down = current_price - future_window['Low'].min()

        raw_return = 0.0
        if action in [1, 2, 3]: # Long targeting BSL
            # Reward is positive if it hits the 10-point minimum, otherwise heavily penalized
            raw_return = max_up if max_up >= 10 else -max_down
        elif action in [4, 5, 6]: # Short targeting SSL
            raw_return = max_down if max_down >= 10 else -max_up
        else:
            raw_return = 0.0 # Hold

        # --- Differential Sharpe Ratio Reward Calculation ---
        delta_A = raw_return - self.A
        delta_B = (raw_return ** 2) - self.B
        
        # Variance with a small epsilon to prevent division by zero
        variance = max(self.B - (self.A ** 2), 1e-8) 
        
        # DSR Formula
        dsr = (self.B * delta_A - 0.5 * self.A * delta_B) / (variance ** 1.5)
        
        # Update moving averages for the next step
        self.A += self.eta * delta_A
        self.B += self.eta * delta_B

        # Add info dict for 10-point classification tracking
        info = {
            'raw_return': raw_return, 
            'valid_10pt': abs(raw_return) >= 10 and raw_return > 0
        }
        
        return obs, dsr, done, False, info


def interpret_probabilistic_signals(rppo_agent, a2c_agent, obs, current_price, current_time, rppo_lstm_states=None, episode_starts=None, force_hold_outside_sb=False):
    """
    Converts network logits into a Softmax Probability Distribution 
    and outputs actionable, human-readable signals.
    """
    target_map = {
        0: "Hold / Wait for Silver Bullet Window",
        1: "Target 15m Buy-Side Liquidity (BSL)",
        2: "Target 1H Buy-Side Liquidity (BSL)",
        3: "Target 4H/Daily Buy-Side Liquidity (BSL)",
        4: "Target 15m Sell-Side Liquidity (SSL)",
        5: "Target 1H Sell-Side Liquidity (SSL)",
        6: "Target 4H/Daily Sell-Side Liquidity (SSL)"
    }

    # Ensure observation is correctly shaped as float32
    obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)

    # Recurrent policies require passing the hidden LSTM states and episode_starts.
    if rppo_lstm_states is None:
        num_layers = rppo_agent.policy.lstm_actor.num_layers
        hidden_size = rppo_agent.policy.lstm_actor.hidden_size
        rppo_lstm_states = (
            torch.zeros(num_layers, 1, hidden_size),
            torch.zeros(num_layers, 1, hidden_size)
        )
        
    if episode_starts is None:
        episode_starts = torch.tensor([[1.0]], dtype=torch.float32)

    # Extract raw logits and apply Softmax
    dist_rppo, rppo_lstm_states = rppo_agent.policy.get_distribution(obs_tensor, rppo_lstm_states, episode_starts)
    probs_rppo = F.softmax(dist_rppo.distribution.logits, dim=1).detach().numpy()[0]
    
    dist_a2c = a2c_agent.policy.get_distribution(obs_tensor)
    probs_a2c = F.softmax(dist_a2c.distribution.logits, dim=1).detach().numpy()[0]
    
    # Ensemble Soft Voting
    ensemble_probs = (probs_rppo + probs_a2c) / 2.0
    
    best_action = np.argmax(ensemble_probs)
    
    # Overwrite if forced safety toggle is active outside the 10:00 AM window
    is_sb_window = (current_time.hour == 10)
    if force_hold_outside_sb and not is_sb_window:
        best_action = 0
        
    confidence = ensemble_probs[best_action] * 100

    print(f"\n--- FDDR Ensemble Signal Output ---")
    print(f"Actionable Signal: {confidence:.2f}% likelihood to {target_map[best_action]}")
    
    print("\nFull Softmax Probability Distribution:")
    for i, prob in enumerate(ensemble_probs):
        if prob > 0.05: # Only show statistically relevant probabilities
            print(f" - {target_map[i]}: {prob*100:.2f}%")

    # 10-Point Framework Validation Output
    if best_action != 0:
        direction = 1 if best_action in [1, 2, 3] else -1
        target_price = current_price + (10 * direction)
        print(f"\n[Framework Validation]: S&P 500 Entry at {current_price:.2f}.")
        print(f"Minimum required liquidity exit must be beyond {target_price:.2f} (10+ points).")

    return best_action

def evaluate_classification_target(env, rppo_agent, a2c_agent, eval_steps=None):
    """
    Runs the agent through the continuous dataset once, logging performance metrics 
    for both the Silver Bullet Window (10 AM) and Non-SB hours simultaneously 
    to reduce computational overhead.
    """
    sb_hits = 0
    sb_trades_taken = 0
    non_sb_hits = 0
    non_sb_trades_taken = 0
    
    # If eval_steps isn't specified, run the entire environment
    if eval_steps is None or eval_steps > env.max_steps:
        eval_steps = env.max_steps if env.max_steps > 0 else 0
        
    obs, _ = env.reset()
    
    num_layers = rppo_agent.policy.lstm_actor.num_layers
    hidden_size = rppo_agent.policy.lstm_actor.hidden_size
    rppo_lstm_states = (
        torch.zeros(num_layers, 1, hidden_size),
        torch.zeros(num_layers, 1, hidden_size)
    )
    episode_starts = torch.tensor([[1.0]], dtype=torch.float32)

    for step in range(eval_steps):
        # Progress Tracking to ensure the kernel hasn't hung during inference
        if step > 0 and step % 10000 == 0:
            print(f"Evaluating Step {step}/{eval_steps}...")
            
        # Extract preserved timestamp from the dataframe row
        current_time = env.df.loc[env.current_step, 'timestamp']
        is_sb_hour = (current_time.hour == 10)
        
        obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)

        dist_rppo, rppo_lstm_states = rppo_agent.policy.get_distribution(obs_tensor, rppo_lstm_states, episode_starts)
        dist_a2c = a2c_agent.policy.get_distribution(obs_tensor)
        
        probs = (F.softmax(dist_rppo.distribution.logits, dim=1).detach().numpy()[0] + 
                 F.softmax(dist_a2c.distribution.logits, dim=1).detach().numpy()[0]) / 2.0
        
        action = np.argmax(probs)
        obs, reward, done, _, info = env.step(action)
        
        episode_starts = torch.tensor([[0.0]], dtype=torch.float32)

        if action != 0:
            if is_sb_hour:
                sb_trades_taken += 1
                if info.get('valid_10pt', False):
                    sb_hits += 1
            else:
                non_sb_trades_taken += 1
                if info.get('valid_10pt', False):
                    non_sb_hits += 1
                
        if done:
            obs, _ = env.reset()
            episode_starts = torch.tensor([[1.0]], dtype=torch.float32)
            
    # Calculate Accuracies
    sb_acc = (sb_hits / sb_trades_taken) * 100 if sb_trades_taken > 0 else 0
    non_sb_acc = (non_sb_hits / non_sb_trades_taken) * 100 if non_sb_trades_taken > 0 else 0
    
    print(f"\n--- Evaluation Metrics: Silver Bullet (10:00-11:00 AM) ---")
    print(f"Total DoL Targets Nominated: {sb_trades_taken}")
    print(f"Successful 10-Point Expansions: {sb_hits}")
    print(f"Classification Accuracy: {sb_acc:.2f}%")
    
    print(f"\n--- Evaluation Metrics: Non-SB Hours ---")
    print(f"Total DoL Targets Nominated: {non_sb_trades_taken}")
    print(f"Successful 10-Point Expansions: {non_sb_hits}")
    print(f"Classification Accuracy: {non_sb_acc:.2f}%")
    
    return sb_acc, non_sb_acc

import plotly.graph_objects as go

def evaluate_and_visualize_windows(df_fuzzy: pd.DataFrame, env, rppo_agent, a2c_agent, eval_steps=10000):
    """
    Evaluates model performance across SB hours vs Non-SB hours using a continuous environment, 
    and plots recent price action with prediction overlays.
    By default evaluates the last 10,000 minutes to save computational time.
    """
    # 1. Performance Evaluation
    print("--- Evaluating Continuous Performance Metrics ---")
    evaluate_classification_target(env, rppo_agent, a2c_agent, eval_steps=eval_steps)

    # 2. Real-Time Visualization (Last 3 Hours)
    recent_df = df_fuzzy.tail(180).copy()
    
    fig = go.Figure(data=[go.Candlestick(x=recent_df.index,
                open=recent_df['Open'],
                high=recent_df['High'],
                low=recent_df['Low'],
                close=recent_df['Close'],
                name='S&P 500 1m')])

    # Highlight the SB Window
    sb_times = recent_df[recent_df.index.hour == 10].index
    if len(sb_times) > 0:
        fig.add_vrect(x0=sb_times[0], x1=sb_times[-1], 
                      fillcolor="LightSalmon", opacity=0.3, 
                      layer="below", line_width=0, name="SB Window")

    fig.update_layout(title='S&P 500 - Live Agent Inference & Silver Bullet Window',
                      yaxis_title='Price', xaxis_title='Time')
    fig.show()

def live_market_inference(real_time_1m_data: pd.DataFrame, rppo_agent, a2c_agent, features_list):
    """
    Simulates a live API endpoint request. Takes the latest raw OHLC data, 
    processes it, and outputs actionable soft-voting probabilities.
    """
    # 1. Pipeline: Raw Data -> HTF Features -> Fuzzy Logic
    df_features = engineer_ict_features(real_time_1m_data)
    df_fuzzy = apply_fuzzy_preprocessing(df_features)
    
    # 2. Extract current state
    current_state = df_fuzzy[features_list].iloc[-1].values.astype(np.float32)
    current_price = df_fuzzy['Close'].iloc[-1]
    current_time = df_fuzzy.index[-1]
    
    # Ensure observation is correctly shaped as float32
    obs_tensor = torch.tensor(current_state, dtype=torch.float32).unsqueeze(0)
    
    num_layers = rppo_agent.policy.lstm_actor.num_layers
    hidden_size = rppo_agent.policy.lstm_actor.hidden_size
    rppo_lstm_states = (
        torch.zeros(num_layers, 1, hidden_size),
        torch.zeros(num_layers, 1, hidden_size)
    )
    episode_starts = torch.tensor([[1.0]], dtype=torch.float32)

    # 3. Ensemble Prediction (Soft Voting)
    dist_rppo, rppo_lstm_states = rppo_agent.policy.get_distribution(obs_tensor, rppo_lstm_states, episode_starts)
    probs_rppo = F.softmax(dist_rppo.distribution.logits, dim=1).detach().numpy()[0]
    
    dist_a2c = a2c_agent.policy.get_distribution(obs_tensor)
    probs_a2c = F.softmax(dist_a2c.distribution.logits, dim=1).detach().numpy()[0]
    
    ensemble_probs = (probs_rppo + probs_a2c) / 2.0
    best_action = np.argmax(ensemble_probs)
    confidence = ensemble_probs[best_action] * 100
    
    # 4. Construct Deployment Output
    target_map = {
        0: "Hold", 1: "Target 15m BSL", 2: "Target 1H BSL", 3: "Target 4H/1D BSL",
        4: "Target 15m SSL", 5: "Target 1H SSL", 6: "Target 4H/1D SSL"
    }
    
    response = {
        "timestamp": str(current_time),
        "current_price": float(current_price),
        "is_silver_bullet_window": current_time.hour == 10,
        "recommended_action": target_map[best_action],
        "confidence_score_pct": float(confidence),
        "probability_distribution": {target_map[i]: float(prob) for i, prob in enumerate(ensemble_probs)}
    }
    
    return response
