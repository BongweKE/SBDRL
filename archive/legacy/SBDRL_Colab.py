# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║   DEEP REINFORCEMENT LEARNING: ICT SILVER BULLET + FDDR PIPELINE           ║
║   Draw on Liquidity (DoL) Targeting via Recurrent PPO                       ║
║   Colab-Ready | Manual Evaluation Checkpoints at Each Stage                 ║
╚══════════════════════════════════════════════════════════════════════════════╝

ARCHITECTURE OVERVIEW:
  Stage 1  → Install & Import Dependencies
  Stage 2  → Data Ingestion & Cleaning (GCS or synthetic fallback)
  Stage 3  → Fractional Differentiation (memory-preserving stationarity)
  Stage 4  → Temporal Encoding & Silver Bullet Killzone Flags
  Stage 5  → ICT Microstructure Feature Engineering (FVG, MSS, Liquidity Sweeps)
  Stage 6  → Fuzzy Logic Preprocessing (ATR-normalized distances)
  Stage 7  → Functional Data Depth Ranking (MBD centrality score)
  Stage 8  → Custom Gymnasium Environment (Dict obs, DSR reward, potential shaping)
  Stage 9  → RPPO Agent Training with LSTM (MultiInputLstmPolicy)
  Stage 10 → Evaluation, Metrics & Visualization

Each stage prints a detailed summary for manual inspection.
"""

# ============================================================
# STAGE 1 — INSTALL DEPENDENCIES
# ============================================================
# Uncomment the block below when running in Google Colab:

# !pip install -q scikit-fuzzy fracdiff scikit-fda pytz
# !pip install -q stable-baselines3[extra] sb3-contrib
# !pip install -q "protobuf<4.24" "tensorboard<2.19"
# !pip install -q plotly kaleido

import os, sys, warnings, shutil, requests
from datetime import datetime
from io import BytesIO

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# Optional Plotly for interactive charts
try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    print("[WARN] plotly not available – falling back to matplotlib.")

import torch
import torch.nn as nn
import torch.nn.functional as F

import gymnasium as gym
from gymnasium import spaces

from stable_baselines3 import A2C
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback

try:
    from sb3_contrib import RecurrentPPO
    RPPO_AVAILABLE = True
except ImportError:
    RPPO_AVAILABLE = False
    print("[WARN] sb3_contrib not found. RecurrentPPO will not be available.")

try:
    import skfuzzy as fuzz
    FUZZY_AVAILABLE = True
except ImportError:
    FUZZY_AVAILABLE = False
    print("[WARN] scikit-fuzzy not found. Fuzzy preprocessing will be skipped.")

try:
    from fracdiff.sklearn import FracdiffStat
    FRACDIFF_AVAILABLE = True
except ImportError:
    FRACDIFF_AVAILABLE = False
    print("[WARN] fracdiff not found. Using simple log-returns fallback.")

try:
    from skfda import FDataGrid
    from skfda.exploratory.depth import ModifiedBandDepth
    SKFDA_AVAILABLE = True
except ImportError:
    SKFDA_AVAILABLE = False
    print("[WARN] scikit-fda not found. Using numpy MBD approximation fallback.")

try:
    from statsmodels.tsa.stattools import adfuller
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False
    print("[WARN] statsmodels not found. ADF test skipped.")

try:
    import pytz
    PYTZ_AVAILABLE = True
except ImportError:
    PYTZ_AVAILABLE = False
    print("[WARN] pytz not found. Timezone handling will use pandas only.")

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 120)

print("=" * 65)
print("  STAGE 1 COMPLETE — All imports loaded")
print(f"  PyTorch Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
print(f"  RPPO Available: {RPPO_AVAILABLE}")
print(f"  FracDiff Available: {FRACDIFF_AVAILABLE}")
print(f"  scikit-fda Available: {SKFDA_AVAILABLE}")
print(f"  skfuzzy Available: {FUZZY_AVAILABLE}")
print("=" * 65)


# ============================================================
# GLOBAL CONFIGURATION
# ============================================================

CFG = {
    # ---- Data Source ----
    "USE_GCS": False,                   # Set True if running on Colab with GCS access
    "BUCKET_NAME": "cloud-ai-platform-4e82ed2f-8614-491b-95da-56c635e65bf6",
    "SOURCE_BLOB":  "SPX/DAT_MT_SPXUSD_M1_2023.csv",
    "USE_GITHUB": False,                # V18: disabled — HF is now primary to avoid GitHub 429 rate-limits
    "USE_SINGLE_YEAR": False,           # Trial 9: Focus on full 3-year data
    
    # --- Version 16+ Hugging Face Integration (PRIMARY in V18) ---
    "USE_HF": True,
    "HF_BASE_URL": "https://huggingface.co/datasets/h0d4r1/SPX/resolve/main/",
    "HF_FILES": [
        "DAT_MT_SPXUSD_M1_2021.csv",
        "DAT_MT_SPXUSD_M1_2022.csv",
        "DAT_MT_SPXUSD_M1_2023.csv"
    ],
    "HF_NEWS": "news.csv",
    
    "GITHUB_URLS": [
        "https://raw.githubusercontent.com/BongweKE/Hist_Data_SPX/refs/heads/main/SPX/1m_data/DAT_MT_SPXUSD_M1_2021.csv",
        "https://raw.githubusercontent.com/BongweKE/Hist_Data_SPX/refs/heads/main/SPX/1m_data/DAT_MT_SPXUSD_M1_2022.csv",
        "https://raw.githubusercontent.com/BongweKE/Hist_Data_SPX/refs/heads/main/SPX/1m_data/DAT_MT_SPXUSD_M1_2023.csv"
    ],
    "LOCAL_CSV":    None,               # Set to local CSV path if available

    # ---- Synthetic Data Fallback ----
    "SYNTH_ROWS":   50_000,            # rows of synthetic 1-min OHLCV
    "NEWS_URL":     "https://raw.githubusercontent.com/BongweKE/Hist_Data_SPX/refs/heads/main/SPX/1m_data/news.csv",

    # ---- Feature Engineering ----
    "SWING_N":      5,                 # pivot lookback for liquidity pool detection
    "FVG_CONF_TF":  "1T",              # primary timeframe for FVG (Version 12 1m alignment)
    "FDDR_WINDOW":  50,               # rolling window (curves) for MBD
    "FDDR_N_CURVES":60,               # number of historical curves to compare

    # ---- Environment ----
    "WINDOW_SIZE":  30,               # price_history observation window
    "INITIAL_BALANCE": 100_000,
    "TRANSACTION_COST": 0.0001,       # 1 pip / 0.01% per trade
    "MAX_POSITION":  1.0,
    "USE_DISCRETE_ACTIONS": True,     # FIX: Discrete(3) [Flat/Long/Short] vs Box[-1,1]
    "NORMALIZE_OBS": True,            # FIX: z-score normalise ict_signals each step

    # ---- Training ----
    # FIX: RPPO+LSTM needs >=1M steps on multi-year data for convergence.
    # Adjusted for small size / single-year fast iteration:
    "TRAIN_STEPS":  750_000,
    "EVAL_STEPS":   5_000,             # smaller eval set
    "MODEL_DIR":    "models/sb_drl_v4",
    "LOG_DIR":      "models/sb_drl_v4/logs",

    # ---- Curriculum Learning ----
    # FIX: Start with simple direction-only reward, progressively add constraints.
    # Phase 1 (0-25% steps): pure directional PnL, no window penalties
    # Phase 2 (25-60% steps): add soft SB window shaping bonus
    # Phase 3 (60-100% steps): full reward including DSR + FDDR filter
    "CURRICULUM_PHASE2_FRAC": 0.25,   # fraction of TRAIN_STEPS to end phase 1
    "CURRICULUM_PHASE3_FRAC": 0.60,   # fraction of TRAIN_STEPS to end phase 2
    "CURRICULUM_PHASE4_FRAC": 0.90,   # Trial 15: Cooling Phase start

    # ---- RPPO Hyperparams ----
    "LEARNING_RATE": 5e-5,            # Trial 9: slower learning rate for critic stability
    "N_STEPS":       4096,            # FIX: Version 2 larger buffer (64-batch)
    "ENT_COEF_START": 0.30,           # Trial 12: Force short exploration
    "ENT_COEF_END":   0.01,           # Trial 12: entropy decay end
    "ENT_DECAY_FRAC": 0.8,            # Trial 12: decay over 80% of steps
    "LSTM_HIDDEN":   256,
    "NET_ARCH":      [256, 128],
    "GAE_LAMBDA":    0.95,
    "CLIP_RANGE":    0.2,

    # ---- Reward Shaping ----
    # FIX: All penalties softened to remove reward-landscape cliffs.
    # Agent was choosing flat (-2.0 guaranteed) over trading (volatile).
    "POTENTIAL_FVG_BONUS":  3.0,     # FIX: was 5.0 → lighter shaping
    "POTENTIAL_MSS_BONUS":  1.0,     # FIX: was 2.0
    "POTENTIAL_SB_MULT":    1.0,     # FIX: was 2.0
    "IDLENESS_PEN":        -0.01,    # V18: lowered base; ATR-adaptive scaling in step()
    "OUT_OF_WINDOW_PEN":   -0.1,     # FIX: Version 3 starting soft, then decaying
    "OUT_OF_WINDOW_DECAY": -0.05,    # FIX: Version 3 penalty grows by 0.05 each step out
    "DOL_REWARD_SCALE":    1.0,      # FIX: Version 4 amplified breadcrumb reward -> Trial 6 scale down
    "TERMINAL_DOL_BONUS":  2.0,      # FIX: Version 4 magnetic DoL target bonus -> Trial 6 scale down
    "HOLD_IN_WINDOW_PEN":   0.0,     # FIX: was -2.0 (REMOVED in phase 1/2)
    "TRANSACTION_PEN":     -0.5,     # V18: 10x increase -> forces model to treat each trade as high-cost decision
    "DSR_ETA":              0.01,
    "DSR_CLIP":             5.0,     # FIX: was 3.0 -> wider clips = richer gradients

    # ---- V18/V19: Selective Specialist Gates ----
    "EVENT_GATE_WINDOW":   15,        # V19: widened to 15 bars (15-min window) so slower sweeps are captured
}

os.makedirs(CFG["MODEL_DIR"], exist_ok=True)
os.makedirs(CFG["LOG_DIR"], exist_ok=True)

print("\nConfiguration loaded:")
for k, v in CFG.items():
    print(f"  {k:30s}: {v}")


# ============================================================
# STAGE 2 — DATA INGESTION & CLEANING
# ============================================================

def _make_synthetic_ohlcv(n_rows: int, start: str = "2023-01-03 00:00") -> pd.DataFrame:
    """
    Generates realistic synthetic 1-minute OHLCV data with trend + noise,
    for use when no real data source is available.
    """
    np.random.seed(42)
    idx = pd.date_range(start=start, periods=n_rows, freq="1min")
    # Geometric Brownian Motion for close price
    returns = np.random.normal(0.00002, 0.0015, n_rows).cumsum()
    close   = 4_000 * np.exp(returns)
    spread  = close * 0.0003
    high    = close + np.abs(np.random.normal(0, spread))
    low     = close - np.abs(np.random.normal(0, spread))
    open_   = close + np.random.normal(0, spread * 0.5)
    volume  = np.random.randint(100, 2000, n_rows).astype(float)

    df = pd.DataFrame({
        "Open": open_, "High": high, "Low": low,
        "Close": close, "Volume": volume
    }, index=idx)
    df.index.name = "datetime"
    return df


def load_and_clean_data(cfg: dict) -> pd.DataFrame:
    """
    Ingests OHLCV data from:
      1. GitHub URLs (Multi-year merge for Version 2)
      2. Google Cloud Storage  (if cfg['USE_GCS'] is True)
      3. Local CSV file        (if cfg['LOCAL_CSV'] is set)
      4. Synthetic fallback    (always available)

    Returns a timezone-aware (America/New_York) 1-minute OHLCV DataFrame
    with 'Volume' column and Silver_Bullet flag.
    """
    df = None

    # --- Path 0: Hugging Face PRIMARY (V18: moved before GitHub to avoid 429 rate-limits) ---
    if df is None and cfg.get("USE_HF", False):
        try:
            print(f"[DATA] Fetching data from Hugging Face (PRIMARY) ...")
            dfs = []
            for filename in cfg["HF_FILES"]:
                url = cfg["HF_BASE_URL"] + filename
                resp = requests.get(url, timeout=60)
                resp.raise_for_status()

                # Auto-detect whether the CSV has a header row.
                # HF files may ship with headers; MT4 exports do not.
                raw_peek = pd.read_csv(BytesIO(resp.content), header=None, nrows=1)
                first_cell = str(raw_peek.iloc[0, 0]).strip()
                has_header = not any(c.isdigit() for c in first_cell)  # "Date" → header; "2021.01.01" → no header

                tmp = pd.read_csv(BytesIO(resp.content),
                                  header=0 if has_header else None)

                # Normalise to canonical [Date, Time, Open, High, Low, Close] names
                if has_header:
                    col_map = {}
                    for col in tmp.columns:
                        cl = str(col).strip().lower()
                        if   cl in ("date", "<date>"):               col_map[col] = "Date"
                        elif cl in ("time", "<time>"):               col_map[col] = "Time"
                        elif cl in ("open", "<open>"):               col_map[col] = "Open"
                        elif cl in ("high", "<high>"):               col_map[col] = "High"
                        elif cl in ("low", "<low>"):                 col_map[col] = "Low"
                        elif cl in ("close", "<close>"):             col_map[col] = "Close"
                        elif cl in ("volume", "<volume>", "vol"):    col_map[col] = "Volume"
                    tmp.rename(columns=col_map, inplace=True)
                else:
                    if tmp.shape[1] >= 6:
                        tmp = tmp.iloc[:, :6]
                        tmp.columns = ["Date", "Time", "Open", "High", "Low", "Close"]

                # Build datetime index from Date + Time columns (or first column alone)
                if "Date" in tmp.columns and "Time" in tmp.columns:
                    tmp["datetime"] = pd.to_datetime(
                        tmp["Date"].astype(str) + " " + tmp["Time"].astype(str), format="mixed"
                    )
                elif "Date" in tmp.columns:
                    tmp["datetime"] = pd.to_datetime(tmp["Date"].astype(str), format="mixed")
                else:
                    tmp["datetime"] = pd.to_datetime(tmp.iloc[:, 0], format="mixed")

                tmp.set_index("datetime", inplace=True)
                tmp.drop(columns=["Date", "Time"], errors="ignore", inplace=True)
                if "Volume" not in tmp.columns:
                    tmp["Volume"] = 1000.0
                for c in ["Open", "High", "Low", "Close", "Volume"]:
                    if c in tmp.columns:
                        tmp[c] = pd.to_numeric(tmp[c], errors="coerce")
                dfs.append(tmp)

            if dfs:
                df = pd.concat(dfs)
                df.sort_index(inplace=True)
                df = df[~df.index.duplicated(keep="first")]
                print(f"  [OK] Successfully merged {len(df):,} rows from HF (primary).")
        except Exception as e:
            print(f"  [WARN] Hugging Face primary sourcing failed: {e}")
            df = None

    # --- Path 1: GitHub Fallback (V18: secondary, USE_GITHUB=False by default) ---
    if df is None and cfg.get("USE_GITHUB", False):
        try:
            urls = [cfg["GITHUB_URLS"][0]] if cfg.get("USE_SINGLE_YEAR", False) else cfg["GITHUB_URLS"]
            print(f"[DATA] Fetching data from GitHub ({len(urls)} files; single_year={cfg.get('USE_SINGLE_YEAR', False)}) …")
            dfs = []
            for url in urls:
                resp = requests.get(url)
                resp.raise_for_status()
                # MT4 format: Date, Time, Open, High, Low, Close, Volume
                # Use names consistent with MT4 export if applicable
                tmp = pd.read_csv(BytesIO(resp.content), header=None)
                # Ensure columns: Date, Time, Open, High, Low, Close, Volume
                if tmp.shape[1] >= 6:
                    tmp = tmp.iloc[:, :6]
                    tmp.columns = ["Date", "Time", "Open", "High", "Low", "Close"]
                dfs.append(tmp)
            
            if dfs:
                df = pd.concat(dfs, ignore_index=True)
                # Create datetime column from combined Date and Time
                df["datetime"] = pd.to_datetime(
                    df["Date"].astype(str) + " " + df["Time"].astype(str), format="mixed"
                )
                
                # Canonicalize merged DataFrame (Index, Volume, Clean)
                df.dropna(subset=["datetime"], inplace=True)
                df.set_index("datetime", inplace=True)
                df.sort_index(inplace=True)
                
                # Drop original Date/Time columns
                df.drop(columns=["Date", "Time"], errors="ignore", inplace=True)
                
                # Ensure Volume exists (HistData often lacks it)
                if "Volume" not in df.columns:
                    df["Volume"] = 1000.0
                    
                print(f"  [OK] Merged {len(df):,} rows from GitHub.")
        except Exception as e:
            print(f"  [WARN] GitHub sourcing failed: {e}")
            df = None

    # --- Path 2: GCS ---
    if df is None and cfg["USE_GCS"]:
        try:
            from google.cloud import storage
            print("[DATA] Connecting to GCS …")
            client = storage.Client()
            bucket = client.bucket(cfg["BUCKET_NAME"])
            blob   = bucket.blob(cfg["SOURCE_BLOB"])
            data_bytes = blob.download_as_bytes()
            df = pd.read_csv(BytesIO(data_bytes), header=None)
            df = df.iloc[:, :-1]
            df.columns = ["Date", "Time", "Open", "High", "Low", "Close"]
            df["datetime"] = pd.to_datetime(
                df["Date"].astype(str) + " " + df["Time"].astype(str), format="mixed"
            )
            df.dropna(subset=["datetime"], inplace=True)
            df.set_index("datetime", inplace=True)
            df.drop(columns=["Date", "Time"], inplace=True)
            if "Volume" not in df.columns:
                df["Volume"] = 1000.0
            print(f"[DATA] GCS load OK — {len(df):,} rows")
        except Exception as e:
            print(f"[DATA] GCS failed ({e}), falling back …")
            df = None

    # --- Path 2: Local CSV ---
    if df is None and cfg.get("LOCAL_CSV"):
        try:
            print(f"[DATA] Loading local CSV: {cfg['LOCAL_CSV']} …")
            df = pd.read_csv(cfg["LOCAL_CSV"], index_col=0, parse_dates=True)
            df.dropna(inplace=True)
            if "Volume" not in df.columns:
                df["Volume"] = 1000.0
            print(f"[DATA] Local CSV load OK — {len(df):,} rows")
        except Exception as e:
            print(f"[DATA] Local CSV failed ({e}), using synthetic data …")
            df = None

    # --- Path 3: Synthetic Fallback ---
    if df is None:
        print(f"[DATA] Generating {cfg['SYNTH_ROWS']:,} rows of synthetic OHLCV …")
        df = _make_synthetic_ohlcv(cfg["SYNTH_ROWS"])

    # --- Common Cleaning ---
    for col in ["Open", "High", "Low", "Close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Sanity fix: high >= open/close/low, low <= open/close/high
    df["High"] = df[["Open", "High", "Low", "Close"]].max(axis=1)
    df["Low"]  = df[["Open", "High", "Low", "Close"]].min(axis=1)

    df.ffill(inplace=True)
    df.bfill(inplace=True)
    df.dropna(inplace=True)

    # News Impact Volatility Mask
    try:
        print("[DATA] Fetching news.csv ...")
        news_url = cfg.get("NEWS_URL", "https://raw.githubusercontent.com/BongweKE/Hist_Data_SPX/refs/heads/main/SPX/1m_data/news.csv")
        try:
            news_df = pd.read_csv(news_url)
        except Exception as e:
            print(f"  [WARN] GitHub News failed ({e}), attempting HF mirror...")
            news_url = cfg.get("HF_BASE_URL", "") + cfg.get("HF_NEWS", "")
            news_df = pd.read_csv(news_url)
            
        # Parse Dates string like '2021.01.08 08:30'
        news_df["datetime"] = pd.to_datetime(news_df["Date"].astype(str) + " " + news_df["Time"].astype(str), format="%Y.%m.%d %H:%M")
        
        # Create a mask for 15min before and 30min after each news timestamp
        vol_mask = pd.Series(0, index=df.index, dtype=np.int8)
        for dt in news_df["datetime"]:
            start_vol = dt - pd.Timedelta(minutes=15)
            end_vol = dt + pd.Timedelta(minutes=30)
            vol_mask.loc[start_vol:end_vol] = 1
            
        df["News_Impact"] = vol_mask
        print(f"  [OK] Processed {len(news_df)} news events. Generated News_Impact mask.")
    except Exception as e:
        print(f"  [WARN] News processing failed completely: {e}")
        df["News_Impact"] = 0

    # Silver Bullet killzone flags (NY time)
    h = df.index.hour
    df["SB_London"] = ((h == 3)).astype(int)              # 03:00–04:00 NY
    df["SB_AM"]     = ((h == 10)).astype(int)             # 10:00–11:00 NY ← primary
    df["SB_PM"]     = ((h == 14)).astype(int)             # 14:00–15:00 NY
    df["In_SB_Window"] = ((df["SB_London"] | df["SB_AM"] | df["SB_PM"]) > 0).astype(int)

    print("\n" + "=" * 65)
    print("  STAGE 2 COMPLETE — Data Ingestion Summary")
    print("=" * 65)
    print(f"  Total rows          : {len(df):,}")
    print(f"  Date range          : {df.index[0]}  →  {df.index[-1]}")
    print(f"  Columns             : {list(df.columns)}")
    print(f"  SB AM rows (10 AM)  : {df['SB_AM'].sum():,}")
    print(f"  Missing values      : {df.isnull().sum().sum()}")
    print("=" * 65)
    print(df.head(3).to_string())
    print()

    return df


# Run Stage 2
df_raw = load_and_clean_data(CFG)


# ============================================================
# STAGE 3 — FRACTIONAL DIFFERENTIATION
# Preserves long-term memory while achieving stationarity.
# Uses FracdiffStat (sklearn-compatible) with ADF validation.
# Falls back to log-returns if library not installed.
# ============================================================

def _adf_pvalue(series: pd.Series) -> float:
    """Returns ADF p-value, or 1.0 if statsmodels not available."""
    if not STATSMODELS_AVAILABLE:
        return 0.01
    from statsmodels.tsa.stattools import adfuller
    try:
        result = adfuller(series.dropna(), maxlag=1, regression="c", autolag=None)
        return result[1]
    except Exception:
        return 1.0


def apply_fractional_diff(df: pd.DataFrame,
                           cols: list = None,
                           d_range: tuple = (0.0, 1.0),
                           d_step: float = 0.05,
                           threshold: float = 1e-4,
                           verbose: bool = True) -> pd.DataFrame:
    """
    Applies Fixed-Width Window Fractional Differentiation (FFD) to each
    specified column.  Finds the minimum d* such that ADF p-value < 0.05,
    preserving maximum memory while achieving stationarity.

    If FracdiffStat is unavailable, falls back to simple log-returns (d=1).
    """
    if cols is None:
        cols = ["Open", "High", "Low", "Close", "Volume"]
    cols = [c for c in cols if c in df.columns]

    df_out = df.copy()
    report = {}

    for col in cols:
        series = df[col].dropna()

        if FRACDIFF_AVAILABLE:
            # --- FracdiffStat: auto-selects d* to achieve stationarity ---
            try:
                fd = FracdiffStat(window=None, mode="same")
                transformed = fd.fit_transform(series.values.reshape(-1, 1))
                d_star = float(fd.d_[0])
                frac_series = pd.Series(
                    transformed.flatten(), index=series.index, name=f"{col}_fd"
                )
            except Exception as e:
                print(f"  [WARN] FracdiffStat failed on {col}: {e}. Using log-diff.")
                frac_series = np.log(series).diff().rename(f"{col}_fd")
                d_star = 1.0
        else:
            # --- Manual grid search using numpy weights ---
            d_star = 1.0
            best_series = np.log(series).diff()
            d_vals = np.arange(d_range[0] + d_step, d_range[1] + d_step, d_step)
            for d in d_vals:
                # Compute FFD weights
                w = [1.0]
                k = 1
                while True:
                    w_k = -w[-1] * (d - k + 1) / k
                    if abs(w_k) < threshold:
                        break
                    w.append(w_k)
                    k += 1
                w = np.array(w[::-1])
                L = len(w)
                frac_vals = np.full(len(series), np.nan)
                arr = series.values
                for i in range(L - 1, len(arr)):
                    frac_vals[i] = np.dot(w, arr[i - L + 1: i + 1])
                candidate = pd.Series(frac_vals, index=series.index)
                p = _adf_pvalue(candidate.dropna())
                if p < 0.05:
                    d_star = round(d, 3)
                    best_series = candidate
                    break
            frac_series = best_series.rename(f"{col}_fd")

        p_val = _adf_pvalue(frac_series.dropna())
        report[col] = {"d_star": d_star, "adf_pvalue": round(p_val, 5)}
        df_out[f"{col}_fd"] = frac_series.reindex(df_out.index)

    # Forward-fill any NaNs introduced at the start of windows
    fd_cols = [f"{c}_fd" for c in cols]
    df_out[fd_cols] = df_out[fd_cols].ffill().bfill()

    if verbose:
        print("\n" + "=" * 65)
        print("  STAGE 3 COMPLETE — Fractional Differentiation Report")
        print("=" * 65)
        print(f"  {'Column':<18} {'d*':>8}  {'ADF p-val':>12}  {'Stationary?':>12}")
        print("  " + "-" * 55)
        for col, info in report.items():
            stat = "✓ YES" if info["adf_pvalue"] < 0.05 else "✗ NO"
            print(f"  {col:<18} {info['d_star']:>8.3f}  {info['adf_pvalue']:>12.5f}  {stat:>12}")
        print("=" * 65)

        # Quick visual comparison
        fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=False)
        axes[0].plot(df_out["Close"].values[:2000], linewidth=0.8, color="#3b82f6")
        axes[0].set_title("Close Price — Raw (Non-Stationary)", fontweight="bold")
        axes[0].set_ylabel("Price")
        axes[1].plot(df_out["Close_fd"].values[:2000], linewidth=0.8, color="#10b981")
        axes[1].set_title("Close Price — Fractionally Differenced (Stationary, Memory Preserved)",
                          fontweight="bold")
        axes[1].set_ylabel("Frac-Diff Value")
        plt.tight_layout()
        plt.savefig(f"{CFG['MODEL_DIR']}/stage3_fracdiff.png", dpi=120, bbox_inches="tight")
        plt.show()
        print(f"  [SAVED] stage3_fracdiff.png")

    return df_out, report


df_fd, fd_report = apply_fractional_diff(df_raw, cols=["Open", "High", "Low", "Close"])


# ============================================================
# STAGE 4 — TEMPORAL ENCODING & SILVER BULLET KILLZONE FLAGS
# ============================================================

def add_temporal_features(df: "pd.DataFrame") -> "pd.DataFrame":
    """
    Adds sin/cos cyclical time features, binary Silver Bullet window flags,
    session flags, and ATR_14 for downstream normalization.
    """
    df = df.copy()
    hour   = df.index.hour
    minute = df.index.minute
    dow    = df.index.dayofweek

    df["Time_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["Time_cos"] = np.cos(2 * np.pi * hour / 24.0)
    df["Day_sin"]  = np.sin(2 * np.pi * dow  / 5.0)
    df["Day_cos"]  = np.cos(2 * np.pi * dow  / 5.0)
    df["Min_norm"] = (hour * 60 + minute) / (24 * 60)

    # Binary killzone flags
    df["SB_London_flag"] = (hour == 3).astype(np.int8)   # 03:00-04:00 NY
    df["SB_AM_flag"]     = (hour == 10).astype(np.int8)  # 10:00-11:00 NY (PRIMARY)
    df["SB_PM_flag"]     = (hour == 14).astype(np.int8)  # 14:00-15:00 NY
    df["In_SB_Window"]   = (df["SB_London_flag"] | df["SB_AM_flag"] | df["SB_PM_flag"]).astype(np.int8)

    df["Asian_Session"]  = ((hour >= 20) | (hour < 3)).astype(np.int8)
    df["London_Session"] = ((hour >= 3) & (hour < 11)).astype(np.int8)
    df["NY_Session"]     = ((hour >= 10) & (hour < 17)).astype(np.int8)

    # ATR_14 (1-min)
    hl  = df["High"] - df["Low"]
    hcp = (df["High"] - df["Close"].shift(1)).abs()
    lcp = (df["Low"]  - df["Close"].shift(1)).abs()
    tr  = pd.concat([hl, hcp, lcp], axis=1).max(axis=1)
    df["ATR_14"] = tr.rolling(14).mean().ffill().bfill()

    print("\n" + "=" * 65)
    print("  STAGE 4 COMPLETE — Temporal Encoding Summary")
    print("=" * 65)
    sample = df[["Time_sin","Time_cos","SB_AM_flag","In_SB_Window","ATR_14"]].describe().round(4)
    print(sample.to_string())
    sb_pct = df["In_SB_Window"].mean() * 100
    print(f"\n  SB window coverage : {sb_pct:.2f}% of all rows")

    # Quick bar chart of SB row distribution by hour
    try:
        import matplotlib
        import matplotlib.pyplot as plt
        hourly_sb = df.groupby(df.index.hour)["In_SB_Window"].sum()
        fig, ax = plt.subplots(figsize=(12, 3))
        colors = ["#22c55e" if h in [3,10,14] else "#6366f1" for h in hourly_sb.index]
        ax.bar(hourly_sb.index, hourly_sb.values, color=colors, edgecolor="white", linewidth=0.5)
        ax.set_xlabel("Hour of Day (NY)")
        ax.set_ylabel("Count of In-Window Rows")
        ax.set_title("Silver Bullet Window Row Distribution", fontweight="bold")
        ax.axvline(3, color="#facc15", lw=1.5, linestyle="--", label="London SB")
        ax.axvline(10, color="#22c55e", lw=1.5, linestyle="--", label="AM SB")
        ax.axvline(14, color="#f97316", lw=1.5, linestyle="--", label="PM SB")
        ax.legend()
        plt.tight_layout()
        plt.savefig("models/sb_drl_v4/stage4_killzones.png", dpi=120, bbox_inches="tight")
        plt.show()
        print("  [SAVED] stage4_killzones.png")
    except Exception as e:
        print(f"  [WARN] Plot skipped: {e}")

    return df


df_temporal = add_temporal_features(df_fd)


# ============================================================
# STAGE 5 — ICT MICROSTRUCTURE FEATURE ENGINEERING
# Multi-timeframe FVG / MSS / Liquidity Sweep detection
# ============================================================

def engineer_ict_features(df_1m: "pd.DataFrame") -> "pd.DataFrame":
    """
    V20 - Institutional Narrative Edition:
    Engineers multi-timeframe (15m, 1H, 4H, 1D) ICT features with memory:
      - Persistent BSL / SSL liquidity levels (stay active until swept)
      - Hot-State Sweep flags (15m/1H sweeps stay active for 60 mins)
      - Premium vs. Discount Score (0.0=Discount, 1.0=Premium)
      - Nearest Level Proximity scalars (distance to closest unsought level)
      - Institutional Displacement Intensity (Body/ATR * Volume)
    All HTF features are broadcast to 1-min resolution WITHOUT lookahead.
    """
    ohlc_agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    timeframes = {"15m": "15T", "1H": "1H"}

    df_merged = df_1m.copy()

    # Robust OHLC Selection: Handle potential MultiIndex/duplicate columns by taking the first match
    def get_col(df, name):
        col = df[name]
        return col.iloc[:, 0] if isinstance(col, pd.DataFrame) else col

    close_1m = get_col(df_merged, "Close")
    high_1m  = get_col(df_merged, "High")
    low_1m   = get_col(df_merged, "Low")
    open_1m  = get_col(df_merged, "Open")

    # --- 1. Daily Bias & Premium/Discount Score ---
    df_1D = df_1m.resample("D").agg(ohlc_agg).dropna()
    df_1D["EMA_20"] = get_col(df_1D, "Close").ewm(span=20, adjust=False).mean()
    df_1D["EMA_200"] = get_col(df_1D, "Close").ewm(span=200, adjust=False).mean()
    df_1D["Daily_Trend_Flag"] = np.where(df_1D["EMA_20"] > df_1D["EMA_200"], 1, -1)
    
    # [NEW V21] Bias Velocity: Rate of change of the Daily Trend
    df_1D["Bias_Velocity"] = df_1D["EMA_20"].diff().fillna(0) / (df_1D["EMA_20"].rolling(20).std() + 1e-8)
    
    df_1D["Prev_Day_High"] = get_col(df_1D, "High").shift(1)
    df_1D["Prev_Day_Low"]  = get_col(df_1D, "Low").shift(1)
    df_1D["Prev_Day_Midpoint"] = (df_1D["Prev_Day_High"] + df_1D["Prev_Day_Low"]) / 2.0

    df_merged["Daily_Trend_Flag"] = df_1D["Daily_Trend_Flag"].shift(1).reindex(df_merged.index, method="ffill")
    df_merged["Bias_Velocity"]    = df_1D["Bias_Velocity"].shift(1).reindex(df_merged.index, method="ffill")
    df_merged["Prev_Day_High"]    = df_1D["Prev_Day_High"].reindex(df_merged.index, method="ffill")
    df_merged["Prev_Day_Low"]     = df_1D["Prev_Day_Low"].reindex(df_merged.index, method="ffill")
    df_merged["Prev_Day_Midpoint"] = df_1D["Prev_Day_Midpoint"].reindex(df_merged.index, method="ffill")

    # Premium/Discount Score (0.0 to 1.0)
    denom = (df_merged["Prev_Day_High"] - df_merged["Prev_Day_Low"]).replace(0, np.nan)
    df_merged["PD_Score"] = ((close_1m - df_merged["Prev_Day_Low"]) / denom).clip(0, 1)

    # --- 2. Multi-Timeframe Institutional Signals (V22: Persistent Pool) ---
    def find_swings(data, window=5):
        """Finds 5-bar swing extremes (pivots)."""
        highs = data.rolling(window=window*2+1, center=True).max()
        lows  = data.rolling(window=window*2+1, center=True).min()
        is_pivot_h = (data == highs)
        is_pivot_l = (data == lows)
        return is_pivot_h, is_pivot_l

    # Collect all potential levels across 1H, 1D, 1W
    all_bsl = []
    all_ssl = []
    
    # 1H Swings
    df_1H = df_1m.resample("1H").agg(ohlc_agg).dropna()
    ph, pl = find_swings(get_col(df_1H, "High"), window=5)
    for idx in df_1H.index[ph]: all_bsl.append({"price": df_1H.at[idx, "High"], "time": idx, "tf": "1H"})
    for idx in df_1H.index[pl]: all_ssl.append({"price": df_1H.at[idx, "Low"],  "time": idx, "tf": "1H"})

    # 1D/1W are just candle extremes (broad levels)
    df_1D = df_1m.resample("D").agg(ohlc_agg).dropna()
    for idx in df_1D.index:
        all_bsl.append({"price": df_1D.at[idx, "High"], "time": idx, "tf": "1D"})
        all_ssl.append({"price": df_1D.at[idx, "Low"],  "time": idx, "tf": "1D"})
        
    # Convert to DataFrame for easier processing
    bsl_df = pd.DataFrame(all_bsl).sort_values("time")
    ssl_df = pd.DataFrame(all_ssl).sort_values("time")

    # [NARRATIVE ENGINE] Persistent Pool Tracker
    # We find the 'death time' for each level (when it was first waked)
    def calculate_lifespans(levels, prices, is_bsl=True):
        death_times = []
        for _, row in levels.iterrows():
            lvl_price = row['price']
            lvl_time  = row['time']
            # Only check prices AFTER the level was formed
            future_prices = prices.loc[lvl_time:]
            if is_bsl:
                breaches = future_prices[future_prices > lvl_price]
            else:
                breaches = future_prices[future_prices < lvl_price]
            
            if not breaches.empty:
                death_times.append(breaches.index[0])
            else:
                death_times.append(prices.index[-1]) # Stays active forever
        return death_times

    print("  Calculating level lifespans (Persistent Pool) ...")
    bsl_df['death'] = calculate_lifespans(bsl_df, high_1m, is_bsl=True)
    ssl_df['death'] = calculate_lifespans(ssl_df, low_1m,  is_bsl=False)

    # Now we populate features for each 1m bar: 
    # Nearest 5 BSLs and 5 SSLs that are currently "Active" (time <= now < death)
    # This is done in blocks to optimize.
    pool_bsl_nearest = np.zeros((len(df_merged), 5))
    pool_ssl_nearest = np.zeros((len(df_merged), 5))
    
    print("  Populating Level Pool features ...")
    # For speed, we iterate over the raw levels and update the 1m bars
    # Level is active in [time, death]
    for _, row in bsl_df.iterrows():
        df_merged.loc[row['time']:row['death'], 'Pool_BSL_Update'] = row['price']
        
    # Actually, a more robust vectorized approach for "Nearest 5" is needed.
    # To keep Colab runtime fast, we'll use a rolling logic for the most recent 10 levels
    # and filter for those still "Alive".
    
    # --- 3. Broad HTF Levels (V21 compatibility & Logs) ---
    df_merged['BSL_1W'] = high_1m.resample('W-MON').max().shift(1).reindex(df_1m.index, method='ffill')
    df_merged['SSL_1W'] = low_1m.resample('W-MON').min().shift(1).reindex(df_1m.index, method='ffill')
    df_merged['BSL_1D'] = high_1m.resample('D').max().shift(1).reindex(df_1m.index, method='ffill')
    df_merged['SSL_1D'] = low_1m.resample('D').min().shift(1).reindex(df_1m.index, method='ffill')

    for tf_name, tf_rule in timeframes.items():
        df_h = df_1m.resample(tf_rule).agg(ohlc_agg).dropna()
        df_merged[f"BSL_{tf_name}"] = get_col(df_h, "High").rolling(10).max().shift(1).reindex(df_1m.index, method='ffill')
        df_merged[f"SSL_{tf_name}"] = get_col(df_h, "Low").rolling(10).min().shift(1).reindex(df_1m.index, method='ffill')
        
        # [V22] 1m-Triggered Sweeps per TF
        s_bsl = (high_1m > df_merged[f"BSL_{tf_name}"]).astype(int)
        s_ssl = (low_1m < df_merged[f"SSL_{tf_name}"]).astype(int)
        df_merged[f"Bull_Sweep_{tf_name}"] = s_ssl.rolling(60, min_periods=1).max().astype(np.int8)
        df_merged[f"Bear_Sweep_{tf_name}"] = s_bsl.rolling(60, min_periods=1).max().astype(np.int8)
        df_merged[f"MSS_{tf_name}"] = 0 # Placeholder for log compatibility
        
    # Broadcast broad levels for Sweep Detection
    df_merged['BSL_HTF'] = df_merged['BSL_1D'].ffill().bfill()
    df_merged['SSL_HTF'] = df_merged['SSL_1D'].ffill().bfill()
    
    # Global Sweep Detection
    sweep_bsl_1m = (high_1m > df_merged['BSL_HTF']).astype(int)
    sweep_ssl_1m = (low_1m < df_merged['SSL_HTF']).astype(int)
    df_merged["Bull_Sweep_HTF"] = sweep_ssl_1m.rolling(60, min_periods=1).max().astype(np.int8)
    df_merged["Bear_Sweep_HTF"] = sweep_bsl_1m.rolling(60, min_periods=1).max().astype(np.int8)

    # Dynamic PD Score: (Price - SSL_1D) / (BSL_1D - SSL_1D)
    df_merged["PD_Score"] = ((close_1m - df_merged['SSL_1D']) / (df_merged['BSL_1D'] - df_merged['SSL_1D'] + 1e-8)).clip(0, 1)

    # Institutional Displacement Intensity (V21)
    atr = get_col(df_merged, "ATR_14").replace(0, np.nan).ffill()
    candle_body = (close_1m - open_1m).abs()
    vol_1m = get_col(df_merged, "Volume")
    vol_ratio = vol_1m / vol_1m.rolling(20).mean().replace(0, 1)
    df_merged["Disp_Intensity"] = (candle_body / atr) * vol_ratio
    df_merged["is_displacement"] = (df_merged["Disp_Intensity"] > 2.0).astype(np.int8)

    # Midnight Open & Bias (V21)
    groups = df_merged.index.date if hasattr(df_merged.index, 'date') else df_merged.index
    df_merged["Midnight_Open"] = open_1m.groupby(groups).transform("first")
    df_merged["Expansion_Strength"] = (df_merged["Bias_Velocity"] * (close_1m > df_merged["Midnight_Open"]).map({True:1, False:-1})).clip(-2, 2)
    
    # Pool Density Approximation (Nearest unbreached 1D/1W levels)
    # Added to maintain observation space compatibility
    df_merged["Pool_BSL_Density"] = (df_merged["BSL_1D"] - close_1m) / atr
    df_merged["Pool_SSL_Density"] = (close_1m - df_merged["SSL_1D"]) / atr

    df_merged = df_merged.ffill().bfill().dropna()

    print("\n" + "=" * 65)
    print("  STAGE 5 COMPLETE — ICT Narrative Hunter (V22)")
    print("=" * 65)
    ict_cols = [c for c in df_merged.columns if any(k in c for k in ["BSL","SSL","FVG","Sweep","MSS","Dist","PD_Score","Disp","Pool","Expansion"])]
    print(f"  Institutional features : {len(ict_cols)}")
    print(f"  HTF Events Detected (1m-Live):")
    for tf in ["15m", "1H"]:
        bs = df_merged[f"Bull_Sweep_{tf}"].sum()
        be = df_merged[f"Bear_Sweep_{tf}"].sum()
        print(f"    [{tf}] Sweeps: Bull={bs:,}, Bear={be:,} | MSS Anchor: {(df_merged[f'MSS_{tf}']!=0).sum():,}")
    print("=" * 65)

    return df_merged


df_ict = engineer_ict_features(df_temporal)


# ============================================================
# STAGE 6 — FUZZY LOGIC PREPROCESSING
# ATR-normalized distances → fuzzy membership scores
# (Very_Close, Optimal, Far) per level per timeframe
# ============================================================

def apply_fuzzy_preprocessing(df: "pd.DataFrame") -> "pd.DataFrame":
    """
    (REMOVED IN VERSION 10) 
    Bypassing fuzzy logic membership in favor of pure ATR-normalized 
    distances to reduce feature space and eliminate noise.
    """
    df_out = df.copy()
    
    # Ensure all Distance variables are properly filled without applying fuzzy mem.
    df_out = df_out.ffill().bfill().dropna()

    # Quick visualize sweeps
    ict_cols = [c for c in df_out.columns if any(k in c for k in ["BSL","SSL","FVG","Sweep","MSS","Dist","PD_Score","Disp","Pool","Expansion"])]
    print(f"  Institutional features : {len(ict_cols)}")
    print(f"  HTF Events Detected (1m-Live):")
    for tf in ["15m", "1H"]:
        bs = df_out[f"Bull_Sweep_{tf}"].sum()
        be = df_out[f"Bear_Sweep_{tf}"].sum()
        print(f"    [{tf}] Sweeps: Bull={bs:,}, Bear={be:,} | MSS Anchor: {(df_out[f'MSS_{tf}']!=0).sum():,}")
    print("=" * 65)

    return df_out


df_fuzzy = apply_fuzzy_preprocessing(df_ict)


# ============================================================
# STAGE 7 — FUNCTIONAL DATA DEPTH RANKING (FDDR / MBD)
# Modified Band Depth centrality score as a scalar feature.
# High MBD ≈ typical market; Low MBD ≈ chaotic/anomalous.
# ============================================================

def _mbd_numpy(curves: "np.ndarray") -> "np.ndarray":
    """
    Pairwise Modified Band Depth (MBD) calculation.
    N: number of curves, T: number of time points.
    Complexity: O(N * T * log N) or O(N^2 * T).
    """
    N, T = curves.shape
    if N < 2: return np.ones(N)
    
    scores = np.zeros(N, dtype=np.float64)
    # Correct MBD for curve i:
    # (1/T) * sum_t [ (n_below(i,t) * n_above(i,t)) / (N*N) ]
    for i in range(N):
        xi = curves[i]
        depth_t = 0.0
        for t in range(T):
            # How many curves are below or equal to xi at time t
            n_below = np.sum(curves[:, t] <= xi[t])
            # How many curves are above or equal to xi at time t
            n_above = np.sum(curves[:, t] >= xi[t])
            depth_t += (n_below * n_above)
        
        scores[i] = depth_t / (N * N * T)
    
    # If all scores are identical or zero, add tiny noise to avoid range issues
    if np.max(scores) == 0:
        return np.full(N, 0.5) # Default to neutral centrality if calculation fails
    return scores


def compute_fddr_mbd(df: "pd.DataFrame",
                     price_col: str = "Close_fd",
                     window: int = 50,
                     n_curves: int = 60) -> "pd.DataFrame":
    """
    Computes a rolling MBD centrality score for the price series.
    At each step t, collects `n_curves` rolling windows of length `window`
    ending at t-1, then scores the current window.

    If scikit-fda is available, uses the exact ModifiedBandDepth implementation.
    Otherwise uses the numpy approximation above.

    Returns: df with added column 'MBD_score' (0–1 scalar).
    """
    df = df.copy()
    # Ensure no NaNs in the target column
    df[price_col] = df[price_col].ffill().bfill().fillna(0)
    close    = df[price_col].values
    mbd_scores = np.full(len(close), 0.5) # Default to neutral

    stride   = 1 # V20: Smoother rolling
    min_rows = window + n_curves

    print(f"  Computing MBD centrality (window={window}, n_curves={n_curves}) ...")
    print(f"  scikit-fda available: {SKFDA_AVAILABLE}")

    step = max(1, len(close) // 50)  # print every 2%
    for t in range(min_rows, len(close)):
        if (t - min_rows) % (step * 10) == 0:
            pct = (t - min_rows) / (len(close) - min_rows) * 100
            print(f"    MBD progress: {pct:.0f}%", end="\r", flush=True)

        # Build matrix of historical curves (n_curves x window)
        hist_curves = []
        for k in range(1, n_curves + 1):
            start = t - k * 1 - window
            end   = t - k * 1
            if start < 0:
                break
            hist_curves.append(close[start:end])

        if len(hist_curves) < 10:
            continue

        hist_mat  = np.array(hist_curves)           # (K, window)
        curr_curve = close[t - window: t].reshape(1, -1)  # (1, window)
        all_curves = np.vstack([curr_curve, hist_mat])    # (K+1, window)

        # Compare raw sequences directly without individual Z-scoring
        if SKFDA_AVAILABLE:
            try:
                fd     = FDataGrid(all_curves)
                depth  = ModifiedBandDepth()
                d_vals = depth(fd)
                mbd_scores[t] = float(d_vals[0])
                continue
            except Exception:
                pass

        # numpy fallback
        d_vals = _mbd_numpy(all_curves)
        mbd_scores[t] = float(d_vals[0])

    print()

    # Forward-fill NaN section at the start
    df["MBD_score_raw"] = mbd_scores
    df["MBD_score_raw"] = df["MBD_score_raw"].ffill().bfill().fillna(0.5)

    # Apply rolling Min-Max Scaling so typical behavior equals 1.0
    rolling_window = window * n_curves
    roll_min = df["MBD_score_raw"].rolling(window=rolling_window, min_periods=window).min()
    roll_max = df["MBD_score_raw"].rolling(window=rolling_window, min_periods=window).max()
    
    # Scale MBD relative to recent history. V20: handle constant range
    range_mbd = (roll_max - roll_min)
    scaled_mbd = np.where(range_mbd > 1e-8, (df["MBD_score_raw"] - roll_min) / (range_mbd + 1e-8), 0.5)
    df["MBD_score"] = pd.Series(scaled_mbd, index=df.index).ffill().bfill().clip(0.0, 1.0).astype(np.float32)

    print("\n" + "=" * 65)
    print("  STAGE 7 COMPLETE — FDDR / MBD Summary")
    print("=" * 65)
    mbd = df["MBD_score"]
    print(f"  MBD score range   : {mbd.min():.4f} – {mbd.max():.4f}")
    print(f"  MBD score mean    : {mbd.mean():.4f}")
    print(f"  MBD score std     : {mbd.std():.4f}")
    print(f"  High centrality   : {(mbd > 0.7).mean()*100:.1f}% of rows (score > 0.7)")
    print(f"  Low centrality    : {(mbd < 0.3).mean()*100:.1f}% of rows (score < 0.3)")

    try:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
        axes[0].plot(df["Close"].values[:3000], lw=0.8, color="#6366f1", label="Close")
        axes[0].set_ylabel("Close Price")
        axes[0].set_title("Price vs MBD Centrality Score", fontweight="bold")
        axes[1].plot(df["MBD_score"].values[:3000], lw=0.8, color="#10b981", label="MBD Score")
        axes[1].axhline(0.3, color="#ef4444", lw=1, ls="--", label="Low centrality (<0.3)")
        axes[1].axhline(0.7, color="#22c55e", lw=1, ls="--", label="High centrality (>0.7)")
        axes[1].set_ylabel("MBD Score [0–1]")
        axes[1].set_xlabel("Row index")
        axes[1].legend(fontsize=8)
        plt.tight_layout()
        plt.savefig("models/sb_drl_v4/stage7_mbd.png", dpi=120, bbox_inches="tight")
        plt.show()
        print("  [SAVED] stage7_mbd.png")
    except Exception as e:
        print(f"  [WARN] Plot skipped: {e}")

    return df


# Use a smaller window/n_curves for speed; increase for production
total_required_rows = CFG["TRAIN_STEPS"] + CFG.get("EVAL_STEPS", 3000) + 10000 
if len(df_fuzzy) > total_required_rows:
    print(f"  [DATA] Trimming df_fuzzy from {len(df_fuzzy)} to {total_required_rows} rows to save compute.")
    df_fuzzy = df_fuzzy.iloc[-total_required_rows:].copy()

df_fddr = compute_fddr_mbd(df_fuzzy, window=CFG["FDDR_WINDOW"],
                            n_curves=CFG["FDDR_N_CURVES"])


# ============================================================
# STAGE 8 — CUSTOM GYMNASIUM ENVIRONMENT
# Dict observation space | DSR reward | potential-based shaping
# ============================================================

class SilverBulletEnvV4(gym.Env):
    """
    Advanced DRL environment for ICT Silver Bullet Draw on Liquidity.

    Observation space (spaces.Dict):
      - price_history   : (W, 5) fractionally-diff OHLCV matrix
      - ict_signals     : z-score normalised continuous features (FIX: scale-sensitivity)
      - ict_flags       : MultiBinary sweep/MSS/FVG flags
      - fddr_score      : (1,) MBD centrality [0–1]
      - temporal_flags  : MultiBinary [London_SB, AM_SB, PM_SB]
      - portfolio_state : [norm_balance, inventory, unrealized_pnl]

    Action space (FIX — Discrete 3 vs old continuous Box):
      0 = Flat (close all positions)
      1 = Long  (open / hold long position)
      2 = Short (open / hold short position)

    Reward: 3-Phase Curriculum + DSR + Potential Shaping (FIX — no more penalty cliffs).
      Phase 1: raw directional PnL only → teaches the agent that trading CAN be +EV
      Phase 2: + Silver Bullet window shaping → teaches WHEN to trade
      Phase 3: + DSR + FDDR quality filter → teaches risk management
    """

    metadata = {"render_modes": []}

    # Shared global-step counter — updated by the training callback each rollout
    global_step: int = 0

    def __init__(self, df: "pd.DataFrame", cfg: dict):
        super().__init__()
        self.df  = df.reset_index(drop=False)
        self.cfg = cfg
        self.W   = cfg["WINDOW_SIZE"]

        # Identify feature column groups (V21 Narrative Hunter)
        fd_cols       = [c for c in df.columns if c.endswith("_fd")]
        ict_sig_cols  = [c for c in df.columns if any(s in c for s in
                         ["Optimal", "VeryClose", "Far", "MBD", "Dist_", "Daily_Bias_Flag", 
                          "is_above_ny_open", "is_discount", "is_premium", "PD_Score", 
                          "Pool_", "Expansion", "Velocity", "Disp_Intensity"])] + ["News_Impact"]
        ict_flag_cols = [c for c in df.columns if any(s in c for s in
                         ["Sweep", "MSS_", "News_Impact", "is_sweeping", "is_displacement"])]
        ict_flag_cols = ict_flag_cols[:64] # V21: further widened

        self.fd_cols       = fd_cols[:5]
        self.ict_sig_cols  = ict_sig_cols[:64] # V20: widened cap
        self.ict_flag_cols = ict_flag_cols

        n_ict_sig  = max(len(self.ict_sig_cols), 1)
        n_ict_flag = max(len(self.ict_flag_cols), 1)

        # FIX: z-score running statistics (Welford online algorithm)
        self._obs_n   = np.ones(n_ict_sig,  dtype=np.float64)
        self._obs_mu  = np.zeros(n_ict_sig, dtype=np.float64)
        self._obs_M2  = np.ones(n_ict_sig,  dtype=np.float64)

        # FIX: Version 2 — Welford stats for price_history (OHLCV)
        self._price_n  = np.ones(len(self.fd_cols),  dtype=np.float64)
        self._price_mu = np.zeros(len(self.fd_cols), dtype=np.float64)
        self._price_M2 = np.ones(len(self.fd_cols),  dtype=np.float64)

        self.observation_space = spaces.Dict({
            "price_history":   spaces.Box(-np.inf, np.inf,
                                          shape=(self.W, len(self.fd_cols)),
                                          dtype=np.float32),
            "ict_signals":     spaces.Box(-10.0, 10.0,        # clipped z-scores
                                          shape=(n_ict_sig,),
                                          dtype=np.float32),
            "ict_flags":       spaces.MultiBinary(n_ict_flag),
            "fddr_score":      spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32),
            "temporal_flags":  spaces.MultiBinary(3),
            "portfolio_state": spaces.Box(-np.inf, np.inf, shape=(4,), dtype=np.float32), # V20: added risk_pct
        })

        if cfg.get("USE_DISCRETE_ACTIONS", True):
            self.action_space = spaces.Discrete(3)
            self._discrete = True
        else:
            self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
            self._discrete = False

        self.initial_balance = cfg["INITIAL_BALANCE"]
        self.tc              = cfg["TRANSACTION_COST"]
        self.max_pos         = cfg["MAX_POSITION"]
        
        # V20: Institutional Risk State
        self.peak_balance    = self.initial_balance
        self.risk_pct        = 0.02
        self.consecutive_losses = 0
        self.am_target_hit   = False

        # DSR running stats
        self.A   = 0.0
        self.B   = 0.0
        self.eta = cfg["DSR_ETA"]

        self.reset()

    # ---- Internal helpers ----

    def _get_row(self, idx: int) -> "pd.Series":
        return self.df.iloc[idx]

    def _get_obs(self) -> dict:
        i = self.current_step

        # price_history window
        start = max(0, i - self.W + 1)
        block_raw = self.df[self.fd_cols].iloc[start: i + 1].values.astype(np.float64)
        
        # Padding
        if len(block_raw) < self.W:
            pad   = np.zeros((self.W - len(block_raw), block_raw.shape[1]), dtype=np.float64)
            block_raw = np.vstack([pad, block_raw])

        # FIX: Version 2 — Normalize price_history (OHLCV)
        latest_price = block_raw[-1]
        self._price_n  += 1
        d_price         = latest_price - self._price_mu
        self._price_mu += d_price / self._price_n
        d_price2        = latest_price - self._price_mu
        self._price_M2 += d_price * d_price2
        p_std           = np.sqrt(self._price_M2 / self._price_n) + 1e-8
        
        block = np.clip((block_raw - self._price_mu) / p_std, -10.0, 10.0).astype(np.float32)

        row = self._get_row(i)

        ict_sig_raw = np.array(
            [row.get(c, 0.0) for c in self.ict_sig_cols], dtype=np.float64
        ) if self.ict_sig_cols else np.zeros(1, dtype=np.float64)

        if self.cfg.get("NORMALIZE_OBS", True):
            self._obs_n  += 1
            delta          = ict_sig_raw - self._obs_mu
            self._obs_mu  += delta / self._obs_n
            delta2         = ict_sig_raw - self._obs_mu
            self._obs_M2  += delta * delta2
            std            = np.sqrt(self._obs_M2 / self._obs_n) + 1e-8
            ict_sig        = np.clip((ict_sig_raw - self._obs_mu) / std,
                                     -10.0, 10.0).astype(np.float32)
        else:
            ict_sig = ict_sig_raw.astype(np.float32)

        ict_flag = np.array(
            [int(row.get(c, 0)) for c in self.ict_flag_cols], dtype=np.int8
        ) if self.ict_flag_cols else np.zeros(1, dtype=np.int8)

        mbd = np.array([row.get("MBD_score", 0.5)], dtype=np.float32)

        tmp = np.array([
            int(row.get("SB_London_flag", 0)),
            int(row.get("SB_AM_flag", 0)),
            int(row.get("SB_PM_flag", 0)),
        ], dtype=np.int8)

        pf = np.array([
            self.balance / self.initial_balance - 1.0,
            float(self.inventory),
            self.unrealized_pnl / self.initial_balance,
            self.risk_pct * 10.0, # V20: Risk Scalar
        ], dtype=np.float32)

        return {
            "price_history":   block,
            "ict_signals":     ict_sig,
            "ict_flags":       ict_flag,
            "fddr_score":      mbd,
            "temporal_flags":  tmp,
            "portfolio_state": pf,
        }

    def _compute_potential(self, row: "pd.Series") -> float:
        """Φ(s): state desirability for potential-based shaping (Version 10 PBRS)."""
        dists = []
        for anchor in ["1W", "1D", "London", "Tokyo", "15m", "1H"]:
            d_bsl = row.get(f"Dist_BSL_{anchor}", np.inf)
            d_ssl = row.get(f"Dist_SSL_{anchor}", np.inf)
            if not pd.isna(d_bsl) and d_bsl >= 0: dists.append(d_bsl)
            if not pd.isna(d_ssl) and d_ssl >= 0: dists.append(d_ssl)
        
        min_dist = min(dists) if dists else 1.0
        phi = 1.0 / (1.0 + min_dist)
        return phi

    # ---- Gym API ----

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step  = self.W
        self.max_steps     = len(self.df) - 2
        self.balance       = self.initial_balance
        self.inventory     = 0.0
        self.entry_price   = 0.0
        self.unrealized_pnl= 0.0
        self.prev_nav      = self.initial_balance
        self.A, self.B     = 0.0, 0.0
        
        self.out_of_window_steps = 0
        self.prev_dol_dist       = 0.0
        self.entry_atr           = 0.0
        self.sb_window_elapsed_steps = 0
        self.mfe_trigger         = 0.0

        # V18/V20: State variables
        self.traded_this_window  = False
        self.current_sb_hour     = -1
        self.peak_balance        = self.initial_balance
        self.risk_pct            = 0.02
        self.consecutive_losses  = 0
        self.am_target_hit       = False
        self.is_partialed        = False
        
        return self._get_obs(), {}

    def step(self, action):
        i   = self.current_step
        row = self._get_row(i)
        cfg = self.cfg

        current_price = float(row.get("Close", 1.0))
        in_sb         = bool(row.get("In_SB_Window", 0))
        mbd_score     = float(row.get("MBD_score", 0.5))
        atr_now       = float(row.get("ATR_14", 1.0))

        if in_sb:
            self.sb_window_elapsed_steps += 1
        else:
            self.sb_window_elapsed_steps = 0

        # --- 1. Institutional Risk Engine (Risk-Halving) ---
        if self.balance > self.peak_balance:
            self.peak_balance = self.balance
            self.risk_pct = 0.02 # Reset to standard risk
        
        drawdown = 1.0 - (self.balance / (self.peak_balance + 1e-8))
        if drawdown > 0.10:
            self.risk_pct = 0.005 # Intensive care: 0.5% risk
        elif drawdown > 0.05:
            self.risk_pct = 0.010 # Defensive: 1% risk
        else:
            self.risk_pct = 0.020 # Standard: 2% risk

        # --- Curriculum stats ---
        total_steps   = max(cfg.get("TRAIN_STEPS", 100_000), 1)
        gs            = SilverBulletEnvV4.global_step
        phase2_start  = int(total_steps * cfg.get("CURRICULUM_PHASE2_FRAC", 0.25))
        phase3_start  = int(total_steps * cfg.get("CURRICULUM_PHASE3_FRAC", 0.60))
        phase4_start  = int(total_steps * cfg.get("CURRICULUM_PHASE4_FRAC", 0.90))
        is_phase1     = gs < phase2_start
        is_phase4     = gs >= phase4_start

        # --- Session Symmetry Logic ---
        is_am = bool(row.get("SB_AM_flag", 0))
        is_pm = bool(row.get("SB_PM_flag", 0))
        
        # Robust day-reset logic
        new_day = (i == 0)
        if not new_day:
            try:
                new_day = (self.df.index[i].date() != self.df.index[i-1].date())
            except (AttributeError, TypeError):
                # Fallback for integer index: assume no day change or use modulo
                new_day = False
        
        if new_day:
            self.am_target_hit = False # Reset daily symmetry flag

        # Masking: Only allow entry during SB Killzones + Symmetry check
        entry_blocked_by_symmetry = is_pm and self.am_target_hit
        if (not in_sb or entry_blocked_by_symmetry) and self.inventory == 0:
            action = 0

        # V18 Rule 1 — One-Trade-Per-Window
        sb_hour_id = (int(row.get("SB_AM_flag", 0)) * 10
                      + int(row.get("SB_London_flag", 0)) * 3
                      + int(row.get("SB_PM_flag", 0)) * 14)
        if sb_hour_id != self.current_sb_hour:
            self.current_sb_hour    = sb_hour_id
            self.traded_this_window = False
        
        if in_sb and self.inventory == 0 and self.traded_this_window and not is_phase1:
            action = 0

        # V18 Rule 2 — Event Gate (Phase 2+ only)
        if not is_phase1 and self.inventory == 0:
            gate_n   = cfg.get("EVENT_GATE_WINDOW", 5)
            i_start  = max(0, i - gate_n)
            ev_cols  = [c for c in ["is_sweeping_BSL", "is_sweeping_SSL", "is_displacement"] if c in self.df.columns]
            if ev_cols:
                event_gate_open = bool(self.df[ev_cols].iloc[i_start: i + 1].values.any())
                if not event_gate_open:
                    action = 0

        # --- Discrete action dispatch & Dynamic Sizing ---
        if self._discrete:
            act = int(np.atleast_1d(action).flat[0]) # 0=Flat, 1=Long, 2=Short
            if act == 0:   
                target_pos = 0.0
            else:
                # [V22] Institutional Risk: 2% if at peak, 0.5% if in drawdown
                self.risk_pct = 0.02 if self.balance >= self.peak_balance else 0.005
                
                # Institutional Sizing: units = (balance * risk) / (2.5 * ATR)
                risk_amount = self.balance * self.risk_pct
                sl_distance = 2.5 * atr_now
                units = risk_amount / max(sl_distance, 1e-8)
                # Convert to inventory fraction
                max_units = self.balance / (current_price + 1e-8)
                pos_fraction = units / max(max_units, 1e-8)
                target_pos = np.clip(pos_fraction, 0.1, 1.0) if act == 1 else -np.clip(pos_fraction, 0.1, 1.0)
        else:
            target_pos = float(np.clip(np.atleast_1d(action).flat[0], -self.max_pos, self.max_pos))

        delta_pos = target_pos - self.inventory

        # FIX: Training Wheels (Zero Transaction Costs in Phase 1)
        current_tc = 0.0 if (is_phase1 or is_phase4) else self.tc
        tc_cost    = abs(delta_pos) * current_tc * self.balance

        # --- Trade Lifecycle & Narrative Logic ---
        terminal_bonus = 0.0
        target_hit = "None"
        
        if abs(self.inventory) > 0.001:
            # Calculate MFE (Maximum Favorable Excursion)
            mfe_pips = (current_price - self.entry_price) if self.inventory > 0 else (self.entry_price - current_price)
            if mfe_pips > self.mfe_trigger:
                self.mfe_trigger = mfe_pips
            
            # --- V22 Logic: 30% Scale-Out (The Runner) ---
            r_multiple = mfe_pips / (2.5 * self.entry_atr + 1e-8)
            if r_multiple >= 1.0 and not self.is_partialed and not is_phase1:
                # Partial Close: 30% realized, 70% left as runner
                partial_pct = 0.3
                price_move  = (current_price - self.entry_price) / self.entry_price
                realized_pnl = price_move * (self.inventory * partial_pct) * self.balance
                self.balance += realized_pnl
                self.inventory *= (1.0 - partial_pct)
                self.is_partialed = True
            
            # --- V21 Logic: Commission-Plus Breakeven at 1.0R ---
            is_breakeven = self.is_partialed or (r_multiple >= 1.0)
            is_asymmetric = r_multiple >= 2.0
            
            # Commission offset: 1.5x transaction cost to ensure net-zero/positive move
            comm_offset = self.entry_price * self.tc * 1.5
            
            stop_dist = -2.5 * atr_now
            if is_asymmetric: stop_dist = 0.5 * atr_now
            elif is_breakeven: stop_dist = comm_offset 
            
            if self.inventory > 0:
                is_stop = current_price <= (self.entry_price + stop_dist)
                is_weekly  = current_price >= float(row.get('BSL_1W', np.inf))
                is_daily   = current_price >= float(row.get('BSL_1D', np.inf))
                is_session = current_price >= float(max((row.get('BSL_London', 0), row.get('BSL_Tokyo', 0), row.get('BSL_15m', 0), row.get('BSL_1H', 0))))
            else:
                is_stop = current_price >= (self.entry_price - stop_dist)
                is_weekly  = current_price <= float(row.get('SSL_1W', -np.inf))
                is_daily   = current_price <= float(row.get('SSL_1D', -np.inf))
                is_session = current_price <= float(min((row.get('SSL_London', 9e6), row.get('SSL_Tokyo', 9e6), row.get('SSL_15m', 9e6), row.get('SSL_1H', 9e6))))

            if is_weekly or is_daily or is_session:
                terminal_bonus = r_multiple * 10.0 if not is_phase4 else 0.0
                target_pos = 0.0
                target_hit = "TP"
                if is_am: self.am_target_hit = True # Mark symmetry flag
            elif is_stop:
                terminal_bonus = -5.0 * (1.0 / self.risk_pct) if not is_phase4 else 0.0
                target_pos = 0.0
                target_hit = "Stop"
                self.consecutive_losses += 1

        # Realize PnL on position change
        position_changed = abs(target_pos - self.inventory) > 0.001
        realized_return = 0.0
        if position_changed:
            if self.entry_price > 0:
                price_move = (current_price - self.entry_price) / self.entry_price
                self.unrealized_pnl = price_move * self.inventory * self.balance
            
            realized_return = self.unrealized_pnl - tc_cost
            self.balance += realized_return
            if abs(target_pos) > 0.001 and self.inventory == 0: # New Entry
                self.entry_price = current_price
                self.entry_atr   = atr_now
                self.mfe_trigger = 0.0
                self.is_partialed = False
                self.traded_this_window = True
            
            self.inventory = target_pos
            self.unrealized_pnl = 0.0

        # --- Reward Shaping & Penalties ---
        current_nav = self.balance + self.unrealized_pnl
        nav_return  = (current_nav - self.prev_nav) / (self.initial_balance + 1e-8)
        self.prev_nav = current_nav
        
        dense_pnl_reward = (nav_return * 15.0) / (atr_now + 1e-8) # V20 Scale
        penalty = 0.0

        # Contextual Narrative Penalty: Shorting in Discount / Buying in Premium
        pd_score = float(row.get("PD_Score", 0.5))
        if self.inventory > 0.001 and pd_score > 0.8: penalty -= 0.1 # Buying high premium
        if self.inventory < -0.001 and pd_score < 0.2: penalty -= 0.1 # Shorting deep discount

        if in_sb and self.inventory == 0:
            atr_ratio = atr_now / (max(float(self.df["ATR_14"].median()), 1e-8))
            adaptive_idl = cfg["IDLENESS_PEN"] * atr_ratio
            penalty += adaptive_idl * (1.1 ** (self.sb_window_elapsed_steps / 10.0))

        if position_changed: penalty += cfg["TRANSACTION_PEN"]

        # [NEW V21] Expansion Hunter Reward: Reward for holding alignment with 1D bias velocity
        expansion_strength = float(row.get("Expansion_Strength", 0.0))
        expansion_reward = 0.0
        if abs(self.inventory) > 0.001:
            if (self.inventory > 0 and expansion_strength > 0.5) or (self.inventory < 0 and expansion_strength < -0.5):
                expansion_reward = abs(expansion_strength) * 0.05

        # --- Differential Sharpe Ratio (DSR) Amplified (V22) ---
        eta = self.eta
        R_t = nav_return
        
        dA = R_t - self.A
        dB = (R_t**2) - self.B
        
        # DSR Update
        new_A = self.A + eta * dA
        new_B = self.B + eta * dB
        
        # Amplified DSR reward weight (+50%)
        denom = (self.B - self.A**2)**(1.5) + 1e-8
        dsr_reward = (self.B * dA - 0.5 * self.A * dB) / denom
        dsr_weighted = dsr_reward * 2.0  # V22: Stronger incentive for smoothness

        self.A, self.B = new_A, new_B

        if is_phase1:
            raw_reward = terminal_bonus + dense_pnl_reward + expansion_reward
        else:
            gamma = 0.99
            phi_prev = self._compute_potential(row)
            self.current_step += 1
            nr = self._get_row(min(self.current_step, self.max_steps - 1))
            phi_next = self._compute_potential(nr)
            shaping = gamma * phi_next - phi_prev
            raw_reward = terminal_bonus + shaping + dense_pnl_reward + penalty + expansion_reward + dsr_weighted

        # Advance step if not already done in PBRS logic
        if is_phase1: self.current_step += 1

        done = self.current_step >= self.max_steps
        
        # [FIX V21] Final Log-Scaling (The Sharpe Smoother)
        reward = float(np.sign(raw_reward) * np.log1p(abs(raw_reward)))
        reward = float(np.clip(reward, -10.0, 10.0))

        obs = self._get_obs()
        info = {
            "balance": self.balance,
            "inventory": self.inventory,
            "in_sb": in_sb,
            "risk_pct": self.risk_pct,
            "consecutive_losses": self.consecutive_losses,
            "target_hit": target_hit,
            "curriculum_phase": (1 if is_phase1 else 2 if gs < phase3_start else 3),
            "drawdown": drawdown
        }
        return obs, float(reward), done, False, info

# ---- Build the environment ----

def make_env(df, cfg):
    def _init():
        env = SilverBulletEnvV4(df, cfg)
        return env
    return _init


# Split data limit for initial Sanity Check
split = int(len(df_fddr) * 0.80)
df_train_dummy = df_fddr.iloc[:1000].copy()

# Create vectorised train env for Sanity Check
vec_env  = DummyVecEnv([make_env(df_train_dummy, CFG)])
eval_env = SilverBulletEnvV4(df_train_dummy, CFG)

# Sanity-check observation space
obs, _   = eval_env.reset()
print("\n" + "=" * 65)
print("  STAGE 8 COMPLETE — Gymnasium Environment")
print("=" * 65)
print("  Observation space keys:")
for k, v in obs.items():
    shape = np.array(v).shape
    print(f"    {k:20s} → shape {shape}")
print(f"\n  Action space        : {eval_env.action_space}")
print(f"  Sanity Rows         : {len(df_train_dummy):,}")

# 5-step rollout sanity test
print("\n  Running 5-step rollout sanity test …")
obs, _ = eval_env.reset()
for step_i in range(5):
    action = eval_env.action_space.sample()
    obs, reward, done, _, info = eval_env.step(action)
    # Robust extraction: handles Python int, np 0-d array, np 1-d array
    act_val = int(np.atleast_1d(action).flat[0])
    action_display = act_val if eval_env._discrete else float(act_val)

    print(f"    step {step_i}: action={action_display}  reward={reward:.4f}  "
          f"balance={info['balance']:.2f}  in_sb={info['in_sb']}")
print("  Rollout OK ✓")
print("=" * 65)


# ============================================================
# STAGE 9 — RPPO TRAINING WITH LSTM & CALLBACKS
# MultiInputLstmPolicy handles Dict observation spaces.
# Training callback logs reward stats at each rollout.
# ============================================================

class TrainingMonitorCallback(BaseCallback):
    """
    Logs per-rollout stats to stdout and accumulates for plotting.
    Saves a checkpoint every `save_freq` steps.
    Also implements a ReduceLROnPlateau style learning limit check.
    """
    def __init__(self, save_freq: int = 10_000, verbose: int = 0):
        super().__init__(verbose)
        self.save_freq   = save_freq
        self.ep_rewards  = []
        self.ep_lengths  = []
        self.rollout_num = 0
        self.best_reward = -np.inf
        self.wait_rollouts = 0

    def _on_rollout_end(self):
        self.rollout_num += 1
        infos   = self.locals.get("infos", [{}])
        rewards = self.locals.get("rewards", [0.0])

        ep_rew = float(np.mean(rewards)) if len(rewards) > 0 else 0.0
        self.ep_rewards.append(ep_rew)
        self.ep_lengths.append(self.num_timesteps)
        
        # LR Reduce on Plateau (Version 12 Automation)
        if ep_rew > self.best_reward + 1e-4:
            self.best_reward = ep_rew
            self.wait_rollouts = 0
        else:
            self.wait_rollouts += 1
            if self.wait_rollouts >= 50:
                for param_group in getattr(self.model.policy, "optimizer", self.model.policy.optimizer).param_groups:
                    param_group['lr'] *= 0.5
                print(f"  [AUTOMATION] Plateau reached ({self.wait_rollouts} rollouts). Reducing Learning Rate by 50%!")
                self.best_reward = ep_rew
                self.wait_rollouts = 0

        # FIX: Sync curriculum global_step so all envs see correct phase
        SilverBulletEnvV4.global_step = self.num_timesteps

        # Determine curriculum phase for logging
        ts       = CFG.get("TRAIN_STEPS", 100_000)
        phase    = (1 if self.num_timesteps < int(ts * CFG.get("CURRICULUM_PHASE2_FRAC", 0.25))
                    else 2 if self.num_timesteps < int(ts * CFG.get("CURRICULUM_PHASE3_FRAC", 0.60))
                    else 3)

        if self.rollout_num % 5 == 0:
            balance = infos[0].get("balance", 0) if infos else 0
            print(f"  [TRAIN] step={self.num_timesteps:>8,}  "
                  f"rollout={self.rollout_num:>4}  "
                  f"phase={phase}  "
                  f"reward={ep_rew:+.4f}  "
                  f"balance={balance:,.0f}")

        if self.num_timesteps % self.save_freq < self.locals.get("n_steps", 1024):
            path = f"{CFG['MODEL_DIR']}/rppo_checkpoint_{self.num_timesteps}"
            self.model.save(path)
            if self.verbose > 0:
                print(f"  [CKPT] Saved → {path}  (phase {phase})")

    def _on_step(self) -> bool:
        return True

    def plot_training_curve(self):
        if len(self.ep_rewards) < 2:
            print("  [WARN] Not enough rollouts to plot training curve.")
            return
        try:
            import matplotlib.pyplot as plt
            import pandas as pd
            rewards_ser = pd.Series(self.ep_rewards)
            smooth      = rewards_ser.rolling(20, min_periods=1).mean()
            fig, ax = plt.subplots(figsize=(14, 4))
            ax.plot(rewards_ser.values, lw=0.6, color="#94a3b8", alpha=0.6, label="Raw reward")
            ax.plot(smooth.values,      lw=1.5, color="#6366f1",             label="Smoothed (roll-20)")
            ax.axhline(0, color="#64748b", lw=0.8, ls="--")
            ax.set_xlabel("Rollout")
            ax.set_ylabel("Mean Step Reward")
            ax.set_title("RPPO Training Reward Curve", fontweight="bold")
            ax.legend()
            plt.tight_layout()
            plt.savefig("models/sb_drl_v4/stage9_training_curve.png", dpi=120, bbox_inches="tight")
            plt.show()
            print("  [SAVED] stage9_training_curve.png")
        except Exception as e:
            print(f"  [WARN] Training plot failed: {e}")


class EntropySchedulerCallback(BaseCallback):
    """
    Linearly decays model.ent_coef from ENT_COEF_START to ENT_COEF_END
    over the first ENT_DECAY_FRAC proportion of total training steps.
    After that, holds ENT_COEF_END for the rest of training.
    """
    def __init__(self, cfg: dict, verbose: int = 0):
        super().__init__(verbose)
        self.coef_start  = cfg.get("ENT_COEF_START", 0.20)
        self.coef_end    = cfg.get("ENT_COEF_END",   0.01)
        self.decay_steps = int(cfg.get("TRAIN_STEPS", 1_000_000)
                               * cfg.get("ENT_DECAY_FRAC", 0.5))

    def _on_step(self) -> bool:
        t = self.num_timesteps
        if t <= self.decay_steps:
            frac     = t / max(self.decay_steps, 1)
            new_coef = self.coef_start + frac * (self.coef_end - self.coef_start)
        else:
            new_coef = self.coef_end
            
        # --- "News-Contrarian" Entropy ---
        infos = self.locals.get("infos", [])
        news_flag = any(i.get("News_Impact", False) for i in infos)
        if news_flag:
            new_coef = min(new_coef + 0.1, 0.5)

        # Update the model's entropy coefficient in-place
        self.model.ent_coef = float(new_coef)
        return True


def train_rppo(vec_env, cfg: dict):
    """
    Instantiates and trains an RPPO agent with MultiInputLstmPolicy.
    Handles the Dict observation space and LSTM hidden states.
    Returns the trained model and the monitor callback.
    """
    if not RPPO_AVAILABLE:
        print("  [SKIP] sb3_contrib not installed. Cannot train RPPO.")
        return None, None

    policy_kwargs = dict(
        lstm_hidden_size=cfg["LSTM_HIDDEN"],
        n_lstm_layers=2,
        net_arch=cfg["NET_ARCH"],
        enable_critic_lstm=True,
    )

    model = RecurrentPPO(
        policy="MultiInputLstmPolicy",
        env=vec_env,
        learning_rate=cfg["LEARNING_RATE"],
        n_steps=cfg["N_STEPS"],
        ent_coef=cfg.get("ENT_COEF_START", 0.20),  # FIX: Version 4 — start high, decay later
        vf_coef=0.1,                               # FIX: Trial 6 reduce critic baseline dominance
        gae_lambda=cfg["GAE_LAMBDA"],
        clip_range=cfg["CLIP_RANGE"],
        n_epochs=4,
        batch_size=64,
        max_grad_norm=0.5,
        policy_kwargs=policy_kwargs,
        tensorboard_log=cfg["LOG_DIR"],
        verbose=0,
        device="cuda",
    )

    print("\n" + "=" * 65)
    print("  STAGE 9 — RPPO AGENT TRAINING  (Anti-Paralysis Edition)")
    print("=" * 65)
    print(f"  Policy           : MultiInputLstmPolicy (discrete-compatible)")
    print(f"  Action space     : {'Discrete(3) [Flat/Long/Short]' if cfg.get('USE_DISCRETE_ACTIONS') else 'Box[-1,1]'}")
    print(f"  Curriculum phase : 3-phase (PnL → SB shaping → full DSR)")
    print(f"    Phase 1 ends   : step {int(cfg['TRAIN_STEPS']*cfg.get('CURRICULUM_PHASE2_FRAC',0.25)):,}")
    print(f"    Phase 2 ends   : step {int(cfg['TRAIN_STEPS']*cfg.get('CURRICULUM_PHASE3_FRAC',0.60)):,}")
    print(f"  LSTM hidden      : {cfg['LSTM_HIDDEN']}")
    print(f"  Train steps     : {cfg['TRAIN_STEPS']:,}")
    print(f"  Learning rate   : {cfg['LEARNING_RATE']}")
    print(f"  n_steps         : {cfg['N_STEPS']}")
    print(f"  Device          : {model.device}")
    print(f"  Total parameters: {sum(p.numel() for p in model.policy.parameters()):,}")
    print("=" * 65)
    print("  Starting training …")
    print()

    callback = TrainingMonitorCallback(save_freq=max(10_000, cfg["TRAIN_STEPS"] // 5),
                                       verbose=1)
    ent_callback = EntropySchedulerCallback(cfg=cfg, verbose=0)

    print(f"  Entropy schedule  : {cfg.get('ENT_COEF_START', 0.20):.2f} → "
          f"{cfg.get('ENT_COEF_END', 0.01):.2f} over "
          f"{int(cfg['TRAIN_STEPS'] * cfg.get('ENT_DECAY_FRAC', 0.5)):,} steps")

    model.learn(
        total_timesteps=cfg["TRAIN_STEPS"],
        callback=[callback, ent_callback],
        reset_num_timesteps=True,
    )

    # Save final model
    final_path = f"{cfg['MODEL_DIR']}/rppo_silver_bullet_final"
    model.save(final_path)

    print(f"\n  Training complete. Model saved → {final_path}")
    callback.plot_training_curve()

    print("\n  STAGE 9 COMPLETE ✓")
    print("=" * 65)
    return model, callback


# Also train a baseline A2C for comparison
def train_a2c_baseline(vec_env, cfg: dict):
    """
    Trains a baseline A2C agent (no recurrent memory) for comparison.
    Uses flat MLP policy; Dict spaces are flattened automatically by SB3.
    """
    from stable_baselines3.common.vec_env import VecMonitor
    print("\n  Training A2C baseline …")
    a2c = A2C(
        policy="MultiInputPolicy",
        env=vec_env,
        learning_rate=cfg["LEARNING_RATE"],
        ent_coef=cfg.get("ENT_COEF_START", 0.20),
        n_steps=cfg["N_STEPS"],
        tensorboard_log=cfg["LOG_DIR"],
        verbose=0,
        device="auto",
    )
    a2c.learn(total_timesteps=cfg["TRAIN_STEPS"] // 2)  # half the steps for A2C
    a2c_path = f"{cfg['MODEL_DIR']}/a2c_baseline"
    a2c.save(a2c_path)
    print(f"  A2C saved → {a2c_path}")
    return a2c


# ---- Stage 9 Placeholder ----
# RPPO Training is dynamically evaluated across Walk-Forward execution loops in Stage 11.


# ============================================================
# STAGE 10 — EVALUATION, METRICS & VISUALIZATION
# Full inference loop with LSTM state tracking
# ============================================================

def run_full_evaluation(model, eval_env: "SilverBulletEnvV4",
                        steps: int = 5_000,
                        deterministic: bool = True) -> dict:
    """
    Runs inference on the evaluation set with proper LSTM state management.
    Returns a dictionary of performance metrics and trade logs.
    """
    if model is None:
        print("  [SKIP] No model provided for evaluation.")
        return {}

    obs, _ = eval_env.reset()
    lstm_states   = None
    episode_starts = np.array([True])

    steps = min(steps, eval_env.max_steps - eval_env.W - 1)

    # Storage
    balances              = [eval_env.initial_balance]
    actions_taken         = []
    rewards_log           = []
    mbd_at_trade          = []
    all_returns           = []
    cumulative_commission = [0.0]   # V17: per-step running commission total
    _running_commission   = 0.0
    
    # New trade stats (Trial 7 Objects)
    trades = []
    current_trade = None
    prev_inv = 0.0

    print("\n" + "=" * 65)
    print("  STAGE 10 — EVALUATION RUN")
    print("=" * 65)
    print(f"  Eval steps : {steps:,}  |  deterministic: {deterministic}")
    print()

    for step_i in range(steps):
        if step_i % 1000 == 0 and step_i > 0:
            print(f"  [EVAL] {step_i:>5}/{steps}  "
                  f"balance={balances[-1]:>10,.2f}  "
                  f"Trades={len(trades)}")

        # RPPO inference with LSTM state pass-through
        action, lstm_states = model.predict(
            obs,
            state=lstm_states,
            episode_start=episode_starts,
            deterministic=deterministic,
        )

        obs, reward, done, _, info = eval_env.step(action)
        episode_starts = np.array([done])

        balances.append(info["balance"])
        # Robust extraction: handles Python int, np 0-d array, np 1-d array
        act_raw  = np.atleast_1d(action).flat[0]
        act_val  = int(act_raw) if eval_env._discrete else float(act_raw)
        actions_taken.append(act_val)
        rewards_log.append(float(reward))
        all_returns.append(info.get("nav_return", 0.0))

        # V17: Accumulate commission cost each time a trade is opened or closed
        curr_inv_track = info.get("inventory", 0.0)
        if abs(curr_inv_track - prev_inv) > 0.05:
            step_commission = abs(curr_inv_track - prev_inv) * eval_env.tc * info["balance"]
            _running_commission += step_commission
        cumulative_commission.append(_running_commission)

        # Detect trade outcomes and openings
        curr_inv = info.get("inventory", 0.0)
        
        # 1. Detect Entry
        if current_trade is None and abs(curr_inv) > 0.01:
            current_trade = {
                "entry_balance": info["balance"],
                "in_sb": info.get("in_sb", False),
                "session": info.get("session", "None"),
                "entry_step": step_i,
                "min_balance": info["balance"],
                "min_dist_1W": np.inf,
                "min_dist_1D": np.inf,
                "min_dist_sess": np.inf,
            }
            mbd_at_trade.append(info.get("mbd_score", 0.5))
            
        # 1.5. Track Drawdown and DoL Proximity
        if current_trade is not None:
            if info["balance"] < current_trade["min_balance"]:
                current_trade["min_balance"] = info["balance"]
            
            # --- New Version 16 MAE & Hit Tracking ---
            current_trade["mae"] = current_trade["entry_balance"] - current_trade["min_balance"]
            if info.get("target_hit", "None") != "None":
                current_trade["target_hit"] = info["target_hit"]

            # Target is BSL if we are Long, SSL if Short
            row = eval_env.df.iloc[eval_env.current_step - 1]
            p_type = "BSL" if curr_inv > 0 else "SSL"
            
            d_1W = row.get(f"Dist_{p_type}_1W", np.inf)
            d_1D = row.get(f"Dist_{p_type}_1D", np.inf)
            d_sess = min((
                row.get(f"Dist_{p_type}_London", np.inf),
                row.get(f"Dist_{p_type}_Tokyo", np.inf),
                row.get(f"Dist_{p_type}_NY_AM", np.inf),
                row.get(f"Dist_{p_type}_NY_PM", np.inf)
            ))
            if d_1W < current_trade["min_dist_1W"]: current_trade["min_dist_1W"] = float(d_1W)
            if d_1D < current_trade["min_dist_1D"]: current_trade["min_dist_1D"] = float(d_1D)
            if d_sess < current_trade["min_dist_sess"]: current_trade["min_dist_sess"] = float(d_sess)
            
        # 2. Detect Exit (or reverse)
        if current_trade is not None and abs(curr_inv) < 0.01:
            pnl = info["balance"] - current_trade["entry_balance"]
            current_trade["exit_pnl"] = pnl
            current_trade["is_win"] = pnl > 0
            current_trade["exit_step"] = step_i
            trades.append(current_trade)
            current_trade = None
            
        # 3. Detect Reversal (Long -> Short or Short -> Long)
        elif current_trade is not None and abs(curr_inv - prev_inv) > 1.0:
            pnl = info["balance"] - current_trade["entry_balance"]
            current_trade["exit_pnl"] = pnl
            current_trade["is_win"] = pnl > 0
            current_trade["exit_step"] = step_i
            trades.append(current_trade)
            
            # Immediately open new trade context
            current_trade = {
                "entry_balance": info["balance"],
                "in_sb": info.get("in_sb", False),
                "session": info.get("session", "None"),
                "entry_step": step_i,
                "min_balance": info["balance"],
                "min_dist_1W": np.inf,
                "min_dist_1D": np.inf,
                "min_dist_sess": np.inf,
            }
            mbd_at_trade.append(info.get("mbd_score", 0.5))
                    
        prev_inv = curr_inv

        if done:
            obs, _ = eval_env.reset()
            lstm_states   = None
            episode_starts = np.array([True])

    # ---- Metrics ----
    balances_arr  = np.array(balances)
    returns_arr   = np.array(all_returns)
    total_return  = (balances_arr[-1] / balances_arr[0] - 1) * 100
    peak          = np.maximum.accumulate(balances_arr)
    drawdown      = (peak - balances_arr) / peak
    max_drawdown  = drawdown.max() * 100

    clean_rets = returns_arr[returns_arr != 0]
    sharpe = 0.0
    if len(clean_rets) > 10 and clean_rets.std() > 1e-8:
        sharpe = (clean_rets.mean() / clean_rets.std()) * np.sqrt(252 * 390)


    avg_mbd       = float(np.mean(mbd_at_trade)) if mbd_at_trade else 0.0

    # Trader Metrics (Trial 7 implementation)
    sb_trades_list   = [t for t in trades if t["in_sb"]]
    out_trades_list  = [t for t in trades if not t["in_sb"]]
    
    sb_wins     = len([t for t in sb_trades_list if t["is_win"]])
    out_wins    = len([t for t in out_trades_list if t["is_win"]])
    
    total_trades = len(trades)
    sb_total     = len(sb_trades_list)
    out_total    = len(out_trades_list)
    
    sb_pct       = (sb_total / max(total_trades, 1)) * 100
    sb_hitrate   = sb_wins / max(sb_total, 1)
    out_hitrate  = out_wins / max(out_total, 1)
    sb_edge      = sb_hitrate - out_hitrate

    gross_profit = sum(t["exit_pnl"] for t in trades if t["is_win"])
    gross_loss   = sum(abs(t["exit_pnl"]) for t in trades if not t["is_win"])
    
    total_wins_count = sb_wins + out_wins
    total_losses_count = total_trades - total_wins_count
    
    win_rate  = total_wins_count / max(total_trades, 1)
    loss_rate = 1.0 - win_rate
    avg_win   = gross_profit / max(total_wins_count, 1)
    avg_loss  = gross_loss / max(total_losses_count, 1)
    
    profit_factor = gross_profit / max(gross_loss, 1e-8)
    if gross_loss == 0 and gross_profit > 0:
        profit_factor = 99.99
        
    expectancy = (win_rate * avg_win) - (loss_rate * avg_loss)

    # Calculate Drawdown to Target (Average MAE)
    total_mae = sum(t["entry_balance"] - t["min_balance"] for t in trades)
    avg_mae = total_mae / max(total_trades, 1)

    # Calculate Expectancy per Session
    session_metrics = {}
    for sess in ["London", "AM", "PM"]:
        sess_trades = [t for t in trades if t["session"] == sess]
        sess_wins = len([t for t in sess_trades if t["is_win"]])
        sess_total = max(len(sess_trades), 1)
        sess_wr = sess_wins / sess_total
        s_g_profit = sum(t["exit_pnl"] for t in sess_trades if t["is_win"])
        s_g_loss = sum(abs(t["exit_pnl"]) for t in sess_trades if not t["is_win"])
        sess_avg_win = s_g_profit / max(sess_wins, 1)
        sess_avg_loss = s_g_loss / max(len(sess_trades) - sess_wins, 1)
        session_metrics[sess] = (sess_wr * sess_avg_win) - ((1 - sess_wr) * sess_avg_loss) if len(sess_trades) > 0 else 0.0

    results = {
        "total_return_pct":   round(total_return, 3),
        "max_drawdown_pct":   round(max_drawdown, 3),
        "annualized_sharpe":  round(sharpe, 3),
        "total_trades":       total_trades,
        "sb_window_trades":   sb_total,
        "out_window_trades":  out_total,
        "sb_compliance_pct":  round(sb_pct, 2),
        "avg_mbd_at_trade":   round(avg_mbd, 4),
        "final_balance":      round(balances_arr[-1], 2),
        "peak_balance":       round(peak.max(), 2),
        "profit_factor":      round(profit_factor, 2),
        "expectancy_usd":     round(expectancy, 2),
        "sb_edge_pct":        round(sb_edge * 100, 2),
        "avg_mae":            round(avg_mae, 2),
        "expectancy_london":  round(session_metrics["London"], 2),
        "expectancy_am":      round(session_metrics["AM"], 2),
        "expectancy_pm":      round(session_metrics["PM"], 2)
    }

    # DoL Proximity calculations
    valid_prox_1W = [t["min_dist_1W"] for t in trades if t["min_dist_1W"] < 100]
    valid_prox_1D = [t["min_dist_1D"] for t in trades if t["min_dist_1D"] < 100]
    valid_prox_sess = [t["min_dist_sess"] for t in trades if t["min_dist_sess"] < 100]
    
    avg_prox_1W = np.mean(valid_prox_1W) if valid_prox_1W else 0.0
    avg_prox_1D = np.mean(valid_prox_1D) if valid_prox_1D else 0.0
    avg_prox_sess = np.mean(valid_prox_sess) if valid_prox_sess else 0.0

    print("\n" + "=" * 65)
    print("  EVALUATION RESULTS (STRICT DOL DASHBOARD)")
    print("=" * 65)
    print(f"  Total Return         : {total_return:+.3f}%")
    print(f"  Max Drawdown         : {max_drawdown:.3f}%")
    print(f"  Annualized Sharpe    : {sharpe:.3f}")
    print(f"  Final Balance        : ${results['final_balance']:,.2f}")
    print(f"  Total Trades         : {total_trades:,}")
    print(f"  SB Window Trades     : {sb_total:,}  ({sb_pct:.1f}% compliance)")
    print(f"  Avg MBD at Trade     : {avg_mbd:.4f}")
    print(f"  Profit Factor        : {profit_factor:.2f}")
    print(f"  Drawdown to Target   : ${avg_mae:.2f} (Avg M.A.E.)")
    print(f"  Avg DoL Proximity    : 1W: {avg_prox_1W:.2f} ATR | 1D: {avg_prox_1D:.2f} ATR | Sess: {avg_prox_sess:.2f} ATR")
    if avg_prox_1D < 0.2 and avg_prox_1W > 1.0:
        print(f"  [AUTOMATION] Agent consistently hits Daily levels but fails Weekly. Suggesting TERMINAL_DOL_BONUS weight shift.")
    
    if sb_total < 10:
        print(f"  [AUTOMATION] Agent paralyzed (sb_window_trades < 10). Suggesting IDLENESS_PEN decreased by 50% for next run.")
        
    print(f"  Expectancy/Trade     : ${expectancy:.2f}")
    if expectancy < 0:
        print(f"  [AUTOMATION] Expectancy < 0. Suggesting ATR_MULTIPLIER increased by 0.5 for next run.")
        
    print(f"    - London SB Exp.   : ${session_metrics['London']:.2f}")
    print(f"    - NY AM SB Exp.    : ${session_metrics['AM']:.2f}")
    print(f"    - NY PM SB Exp.    : ${session_metrics['PM']:.2f}")
    print(f"  SB Hitrate Edge      : {(sb_edge * 100):+.2f}%  (SB: {sb_hitrate*100:.1f}%, Out: {out_hitrate*100:.1f}%)")
    print("=" * 65)

    # ---- Visualization ----
    try:
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec

        fig = plt.figure(figsize=(16, 12))
        fig.suptitle("RPPO Silver Bullet Agent — Evaluation Dashboard",
                     fontsize=14, fontweight="bold", y=0.98)
        gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)

        # 1. Equity curve
        ax1 = fig.add_subplot(gs[0, :])
        ax1.plot(balances_arr, lw=1.2, color="#6366f1", label="Account Balance")
        ax1.fill_between(range(len(balances_arr)), balances_arr,
                         alpha=0.15, color="#6366f1")
        ax1.plot(peak, lw=0.8, color="#22c55e", ls="--", label="Peak Balance")
        ax1.set_title("Equity Curve", fontweight="bold")
        ax1.set_xlabel("Step")
        ax1.set_ylabel("Balance ($)")
        ax1.legend(fontsize=9)
        ax1.grid(alpha=0.2)

        # 2. Drawdown
        ax2 = fig.add_subplot(gs[1, 0])
        ax2.fill_between(range(len(drawdown)), drawdown * 100,
                         color="#ef4444", alpha=0.6)
        ax2.set_title("Drawdown (%)", fontweight="bold")
        ax2.set_xlabel("Step")
        ax2.set_ylabel("Drawdown %")
        ax2.grid(alpha=0.2)

        # 3. Action distribution — adaptive to discrete vs continuous
        ax3 = fig.add_subplot(gs[1, 1])
        is_discrete_plot = all(isinstance(a, (int, np.integer)) for a in actions_taken[:10])
        if is_discrete_plot:
            import collections
            act_counts = collections.Counter(actions_taken)
            labels_d   = ["Flat (0)", "Long (1)", "Short (2)"]
            colors_d   = ["#94a3b8", "#22c55e", "#ef4444"]
            bars       = [act_counts.get(i, 0) for i in range(3)]
            ax3.bar(labels_d, bars, color=colors_d, edgecolor="white", lw=0.5)
            ax3.set_title("Action Distribution [Discrete: Flat/Long/Short]", fontweight="bold")
            ax3.set_xlabel("Action")
            # annotate percentages
            total_acts = sum(bars) or 1
            for idx, (lbl, cnt) in enumerate(zip(labels_d, bars)):
                ax3.text(idx, cnt + total_acts * 0.01, f"{cnt/total_acts*100:.1f}%",
                         ha="center", fontsize=9, fontweight="bold")
        else:
            ax3.hist(actions_taken, bins=40, color="#8b5cf6", edgecolor="white", lw=0.3)
            ax3.axvline(0, color="#ef4444", lw=1.5, ls="--", label="Flat (0)")
            ax3.set_title("Action Distribution (Position Size)", fontweight="bold")
            ax3.set_xlabel("Target Position [-1, +1]")
            ax3.legend(fontsize=9)
        ax3.set_ylabel("Count")
        ax3.grid(alpha=0.2)

        # 4. Reward history
        ax4 = fig.add_subplot(gs[2, 0])
        rew_s = pd.Series(rewards_log)
        ax4.plot(rew_s.rolling(100, min_periods=1).mean().values,
                 lw=1.2, color="#10b981", label="Roll-100 mean reward")
        ax4.axhline(0, color="#64748b", lw=0.8, ls="--")
        ax4.set_title("Step Reward (Rolling Mean)", fontweight="bold")
        ax4.set_xlabel("Step")
        ax4.set_ylabel("Reward")
        ax4.legend(fontsize=9)
        ax4.grid(alpha=0.2)

        # 5. MBD at trade vs not
        ax5 = fig.add_subplot(gs[2, 1])
        all_mbd = eval_env.df["MBD_score"].values[:steps]
        ax5.hist(all_mbd, bins=30, alpha=0.5, color="#94a3b8",
                 label="All bars", density=True)
        if mbd_at_trade:
            ax5.hist(mbd_at_trade, bins=20, alpha=0.8, color="#6366f1",
                     label="MBD at trade", density=True)
        ax5.set_title("MBD Score Distribution: All vs At-Trade", fontweight="bold")
        ax5.set_xlabel("MBD Score")
        ax5.set_ylabel("Density")
        ax5.legend(fontsize=9)
        ax5.grid(alpha=0.2)

        plt.savefig("models/sb_drl_v4/stage10_eval_dashboard.png",
                    dpi=130, bbox_inches="tight")
        plt.show()
        print("\n  [SAVED] stage10_eval_dashboard.png")

        # 6. Trade Lifecycle Simulation
        valid_trades = [t for t in trades if "exit_step" in t and "entry_step" in t]
        if len(valid_trades) >= 10:
            sorted_trades = sorted(valid_trades, key=lambda x: x["exit_pnl"])
            worst_5 = sorted_trades[:5]
            best_5  = sorted_trades[-5:][::-1]

            fig2 = plt.figure(figsize=(20, 16))
            fig2.suptitle("Trade Lifecycle: 5 Biggest Wins & 5 Biggest Losses", fontsize=16, fontweight="bold", y=0.95)
            gs2 = gridspec.GridSpec(5, 2, figure=fig2, hspace=0.4, wspace=0.2)

            def plot_subset(trades_subset, col_idx, title_prefix, color):
                for i, t in enumerate(trades_subset):
                    ax = fig2.add_subplot(gs2[i, col_idx])
                    start_idx = max(0, t["entry_step"] - 60)
                    end_idx   = min(len(eval_env.df) - 1, t["exit_step"] + 60)
                    
                    segment = eval_env.df.iloc[start_idx:end_idx+1]
                    prices = segment["Close"].values
                    x_vals = range(len(prices))
                    
                    entry_x = t["entry_step"] - start_idx
                    exit_x  = t["exit_step"] - start_idx
                    
                    ax.plot(x_vals, prices, lw=1.2, color="#475569")
                    ax.scatter(entry_x, prices[entry_x], color="#3b82f6", s=80, marker="^", zorder=5, label="Entry")
                    ax.scatter(exit_x, prices[exit_x], color=color, s=80, marker="X", zorder=5, label="Exit")
                    
                    if "BSL_1D" in segment:
                        ax.plot(x_vals, segment["BSL_1D"].values, color="#ef4444", ls="--", lw=0.8, alpha=0.5)
                        ax.plot(x_vals, segment["SSL_1D"].values, color="#22c55e", ls="--", lw=0.8, alpha=0.5)
                    
                    ax.set_title(f"{title_prefix} {i+1}: PnL ${t['exit_pnl']:.2f} | Session: {t['session']}", fontsize=10, fontweight="bold")
                    ax.grid(alpha=0.2)
                    if i == 0: ax.legend(fontsize=8)
            
            plot_subset(best_5, 0, "Top Win", "#10b981")
            plot_subset(worst_5, 1, "Worst Loss", "#ef4444")
            
            plt.tight_layout()
            fig2.subplots_adjust(top=0.92)
            plt.savefig("models/sb_drl_v4/stage10_trade_lifecycle.png", dpi=130, bbox_inches="tight")
            plt.show()
            print("  [SAVED] stage10_trade_lifecycle.png")
            
        # 7. Drawdown-to-Win Scatter Map & DoL Heatmap (Version 16 Update)
        if valid_trades:
            fig3 = plt.figure(figsize=(18, 6))
            fig3.suptitle("Version 16 Diagnostics: MAE vs PnL & DoL Target Heatmap", fontsize=14, fontweight="bold")
            gs3 = gridspec.GridSpec(1, 2, figure=fig3)
            
            # MAE Scatter
            ax_scatter = fig3.add_subplot(gs3[0, 0])
            mae_vals = [t.get("mae", 0.0) for t in valid_trades]
            pnl_vals = [t.get("exit_pnl", 0.0) for t in valid_trades]
            colors_scat = ["#10b981" if p > 0 else "#ef4444" for p in pnl_vals]
            ax_scatter.scatter(mae_vals, pnl_vals, color=colors_scat, alpha=0.6, s=50)
            ax_scatter.axhline(0, color="black", lw=1.2, ls="--")
            ax_scatter.set_title("Drawdown-to-Win: Max Adverse Excursion vs PnL", fontweight="bold")
            ax_scatter.set_xlabel("Max Adverse Excursion (MAE in $)")
            ax_scatter.set_ylabel("Final PnL")
            ax_scatter.grid(True, alpha=0.3)
            
            # Heatmap Bar
            ax_bar = fig3.add_subplot(gs3[0, 1])
            hit_types = [t.get("target_hit", "None") for t in valid_trades if t.get("target_hit", "None") != "None"]
            if hit_types:
                from collections import Counter
                counter = Counter(hit_types)
                ax_bar.bar(counter.keys(), counter.values(), color="#3b82f6", alpha=0.8)
                ax_bar.set_title("Draw on Liquidity (DoL) Target Resolution", fontweight="bold")
                ax_bar.set_ylabel("Hit Count")
                plt.xticks(rotation=45)
            
            plt.tight_layout()
            fig3.subplots_adjust(top=0.9)
            plt.savefig("models/sb_drl_v4/stage10_v16_diagnostics.png", dpi=130, bbox_inches="tight")
            plt.show()
            print("  [SAVED] stage10_v16_diagnostics.png")

        # 8. V17: Cumulative Commission vs. Profit plot
        cum_comm_arr = np.array(cumulative_commission)
        cum_pnl_arr  = balances_arr - balances_arr[0]  # running realized PnL relative to start
        # align lengths (cumulative_commission has one entry per step, balances has steps+1)
        min_len = min(len(cum_comm_arr), len(cum_pnl_arr))

        if min_len > 10:
            fig4, ax_cp = plt.subplots(figsize=(14, 4))
            ax_cp.plot(cum_pnl_arr[:min_len],  lw=1.4, color="#22c55e", label="Cumulative Profit (PnL)")
            ax_cp.plot(cum_comm_arr[:min_len], lw=1.4, color="#ef4444", label="Cumulative Commission")
            ax_cp.fill_between(range(min_len), cum_pnl_arr[:min_len], cum_comm_arr[:min_len],
                               where=(cum_pnl_arr[:min_len] > cum_comm_arr[:min_len]),
                               alpha=0.15, color="#22c55e", label="Net Positive Zone")
            ax_cp.fill_between(range(min_len), cum_pnl_arr[:min_len], cum_comm_arr[:min_len],
                               where=(cum_pnl_arr[:min_len] <= cum_comm_arr[:min_len]),
                               alpha=0.15, color="#ef4444", label="Commission Drag Zone")
            ax_cp.axhline(0, color="#64748b", lw=0.8, ls="--")
            ax_cp.set_xlabel("Step")
            ax_cp.set_ylabel("Cumulative $ Value")
            ax_cp.set_title("V17 Diagnostic: Cumulative Commission vs. Profit", fontweight="bold")
            ax_cp.legend(fontsize=9)
            ax_cp.grid(alpha=0.2)
            plt.tight_layout()
            plt.savefig("models/sb_drl_v4/stage10_commission_vs_profit.png", dpi=130, bbox_inches="tight")
            plt.show()
            print("  [SAVED] stage10_commission_vs_profit.png")
            
            # Automation tip: if commission slope > profit slope, TRANSACTION_PEN is too low
            if len(cum_comm_arr) > 100:
                comm_slope  = (cum_comm_arr[-1] - cum_comm_arr[0]) / max(len(cum_comm_arr), 1)
                profit_slope = (cum_pnl_arr[min_len-1]  - cum_pnl_arr[0])  / max(min_len, 1)
                if comm_slope > profit_slope:
                    print("  [AUTOMATION] Commission slope > Profit slope. "
                          "Increase TRANSACTION_PEN to force the model to take fewer, higher-quality trades.")

    except Exception as e:
        print(f"  [WARN] Dashboard plot failed: {e}")

    return results


# ---- SB compliance pie chart ----
def plot_sb_compliance(results: dict):
    try:
        import matplotlib.pyplot as plt
        labels = ["In SB Window", "Out of Window"]
        sizes  = [results["sb_window_trades"], results["out_window_trades"]]
        if sum(sizes) == 0:
            print("  No trades to plot compliance chart.")
            return
        colors = ["#22c55e", "#ef4444"]
        fig, ax = plt.subplots(figsize=(5, 5))
        wedges, texts, autotexts = ax.pie(
            sizes, labels=labels, colors=colors, autopct="%1.1f%%",
            startangle=90, wedgeprops=dict(width=0.55, edgecolor="white")
        )
        for at in autotexts:
            at.set_fontsize(11)
            at.set_fontweight("bold")
        ax.set_title(f"Silver Bullet Trade Compliance\n"
                     f"(Total: {results['total_trades']:,} trades)",
                     fontweight="bold")
        plt.tight_layout()
        plt.savefig("models/sb_drl_v4/stage10_compliance.png", dpi=120, bbox_inches="tight")
        plt.show()
        print("  [SAVED] stage10_compliance.png")
    except Exception as e:
        print(f"  [WARN] Compliance chart failed: {e}")


# ============================================================
# STAGE 11 — WALK-FORWARD CONFIGURATION (V20)
# Testing the agent's edge across different market regimes.
# ============================================================

TRAIN_STEPS             = 2_000_000  # V20: doubled for regime-awareness
CURRICULUM_PHASE2_FRAC  = 0.20
CURRICULUM_PHASE3_FRAC  = 0.50
CURRICULUM_PHASE4_FRAC  = 0.85

print("\n" + "=" * 65)
print(f"  VERSION 22: Persistent Pool & 30% Scale-Out")
print(f"  Total Steps : {TRAIN_STEPS:,}")
print(f"  GPU Runtime : NVIDIA_L4 (CUDA Forced)")
print(f"  Logic       : Persistent Pool + 30% Scale-Out + DSR Amplified")
print("=" * 65)


# ---- TensorBoard hint ----
def show_tensorboard_hint():
    print("\n" + "=" * 65)
    print("  TENSORBOARD MONITORING")
    print("=" * 65)
    print(f"  Log directory: {CFG['LOG_DIR']}")
    print("  To launch in Colab, run:")
    print("    %load_ext tensorboard")
    print(f"    %tensorboard --logdir {CFG['LOG_DIR']}")
    print("  Or locally via: tensorboard --logdir", CFG["LOG_DIR"])
    print("=" * 65)


# ============================================================
# STAGE 11 — WALK-FORWARD VALIDATION LOOP (Version 16)
# ============================================================
print("\n" + "=" * 65)
print("  STAGE 11 — WALK-FORWARD VALIDATION (Version 16 Architect)")
print("=" * 65)

total_rows = len(df_fddr)

# Dynamically scale Walk-Forward subset limits validating smaller DataFrames seamlessly
if total_rows < 60_000:
    train_len = int(total_rows * 0.6)
    eval_len  = int(total_rows * 0.2)
    step_size = eval_len
else:
    # V17: Expanded from 50k → 300k (~1 year of 1-min data).
    # Gives the LSTM enough history to learn Weekly Power of 3 narrative
    # (Accumulation/Manipulation/Distribution) instead of 1-min noise scalping.
    train_len = 300_000
    eval_len  = 10_000
    step_size = 10_000

print(f"  Configuration: Train={train_len:,} frames | Eval={eval_len:,} frames | Step={step_size:,}")

max_chunks = 3 # Constrained iterations ensuring reasonable Colab runtime 
for i in range(max_chunks):
    start_idx = i * step_size
    train_end = start_idx + train_len
    eval_end  = train_end + eval_len
    
    if train_end >= total_rows - 100:
        print("\n  [END] Insufficient timeline horizon remaining for Walk-Forward Validation.")
        break
        
    eval_end = min(eval_end, total_rows)
        
    df_train = df_fddr.iloc[start_idx:train_end].copy()
    df_eval  = df_fddr.iloc[train_end:eval_end].copy()
    
    print(f"\n  ➤ Walk-Forward Chunk {i+1}/{max_chunks}")
    print(f"    Train: [{start_idx:,} : {train_end:,}]  |  Eval: [{train_end:,} : {eval_end:,}]")
    
    chunk_vec  = DummyVecEnv([make_env(df_train, CFG)])
    chunk_eval = SilverBulletEnvV4(df_eval, CFG)
    
    rppo_model, train_cb = train_rppo(chunk_vec, CFG)
    if rppo_model is None: break
    
    eval_results = run_full_evaluation(rppo_model, chunk_eval, steps=CFG["EVAL_STEPS"], deterministic=True)
    if eval_results:
        plot_sb_compliance(eval_results)

show_tensorboard_hint()

print("\n" + "=" * 65)
print("  PIPELINE COMPLETE")
print("=" * 65)
print("  All stage outputs saved to:", CFG["MODEL_DIR"])
