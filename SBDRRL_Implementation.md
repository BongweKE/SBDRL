## What was built

| Stage | Content |
|-------|---------|
| **1** | Installs (commented), all imports, device detection, and a `CFG` config dict you can tune at the top |
| **2** | `load_and_clean_data()` — tries GCS → local CSV → **synthetic OHLCV fallback** automatically |
| **3** | `apply_fractional_diff()` — uses `FracdiffStat` if installed, otherwise a manual FFD grid-search with ADF p-value validation; plots raw vs fractionally-differenced price |
| **4** | `add_temporal_features()` — sin/cos hour/day encoding, binary Silver Bullet killzone flags (London 03:00, AM 10:00, PM 14:00 NY), session masks, ATR_14 |
| **5** | `engineer_ict_features()` — multi-TF (15m/1H/4H/1D) FVG bounds, MSS (+1/-1/0), liquidity sweep detection, ATR-normalised distances, all broadcast to 1-min without lookahead |
| **6** | `apply_fuzzy_preprocessing()` — zmf/trimf/smf memberships via `skfuzzy` (sigmoid fallback) for very-close / optimal / far zones |
| **7** | `compute_fddr_mbd()` — rolling Modified Band Depth centrality score; uses `scikit-fda` if available, otherwise numpy envelope approximation |
| **8** | `SilverBulletEnvV4` — full `spaces.Dict` Gym environment: `price_history`, `ict_signals`, `ict_flags`, `fddr_score`, `temporal_flags`, `portfolio_state`. DSR reward + potential-based shaping (Ng et al.) |
| **9** | `train_rppo()` — `MultiInputLstmPolicy` RPPO with 2-layer LSTM, `TrainingMonitorCallback` checkpointing + training curve plot. A2C baseline available optionally |
| **10** | `run_full_evaluation()` — full inference loop with correct LSTM state hand-off, equity curve, drawdown, action histogram, reward rolling mean, MBD-at-trade distribution, and SB compliance pie chart |

## How to use in Colab
1. Upload the file or paste it as cells
2. Uncomment the `!pip install` block at the top (Stage 1)
3. Set `CFG["USE_GCS"] = True` and fill your bucket details **or** set `CFG["LOCAL_CSV"]` — it will auto-fallback to synthetic data if neither works
4. Run all cells sequentially; each stage prints a summary table and saves a PNG

## Key knobs to turn
- `CFG["TRAIN_STEPS"]` — currently `100_000`; increase to `≥2,000,000` for real convergence
- `CFG["FDDR_WINDOW"]` / `CFG["FDDR_N_CURVES"]` — reduce for speed during prototyping
- `CFG["LSTM_HIDDEN"]` / `CFG["NET_ARCH"]` — model capacity


########################################################

## What was changed and why

### Fix 1 — Penalty Cliff Removal (CFG)
| Key | Old | New | Why |
|-----|-----|-----|-----|
| `OUT_OF_WINDOW_PEN` | **-3.0** | **-0.3** | Gradient cliff → soft slope. Agent no longer prefers flat (-2.0) over the risk of trading. |
| `HOLD_IN_WINDOW_PEN` | **-2.0** | **0.0** | Completely removed during phases 1 & 2 so agent can first *discover* SB windows are good |
| `TRANSACTION_PEN` | **-0.5** | **-0.05** | Tiny friction signal, not a barrier to action |
| `DSR_CLIP` | 3.0 | 5.0 | Wider clip = richer gradient signal for the Critic |
| `ENT_COEF` | 0.02 | **0.05** | Higher entropy coefficient fights premature convergence onto flat |
| `N_STEPS` | 512 | **1024** | Longer rollout buffer gives LSTM enough context to see full SB sequences |
| `TRAIN_STEPS` | 50k | **100k** (→ 2M for prod) | Comment tells user the production requirement clearly |

### Fix 2 — Discrete Action Space
Replaced `Box[-1, 1]` with `Discrete(3)`: **0=Flat, 1=Long, 2=Short**. This forces the agent to make a *conviction choice* instead of hiding at `position=0.0001`. Toggle with `CFG["USE_DISCRETE_ACTIONS"]`.

### Fix 3 — Observation Z-Score Normalisation (Welford)
`_get_obs()` now runs an **online Welford algorithm** to z-score `ict_signals` at each step without lookahead bias. Prevents raw FVG price bounds (e.g. 4500.25) from drowning out small fuzzy membership scores (e.g. 0.5) in the network's gradient computation. Toggle with `CFG["NORMALIZE_OBS"]`.

### Fix 4 — 3-Phase Curriculum Learning
The `step()` reward now uses the curriculum phase from `SilverBulletEnvV4.global_step` (synced by the training callback each rollout):

| Phase | Steps (default) | Reward signal | Goal |
|-------|----------------|---------------|------|
| **1** | 0 → 25k | `PnL × 1000` only, no penalties | Prove trading is +EV |
| **2** | 25k → 60k | + SB window shaping, soft out-of-window slope | Learn *when* to trade |
| **3** | 60k → done | Full DSR + FDDR filter + all penalties | Learn *risk management* |

The `[TRAIN]` log lines now print `phase=1/2/3` so you can watch the curriculum transition in real-time.

### Robust Action Extraction
When using SB3's `RecurrentPPO` with a `Discrete` action space, `model.predict` returns a **0-dimensional numpy array** (e.g., `shape=()`). Standard indexing like `action[0]` will raise an `IndexError`.
- **Hardening Fix:** Every iteration loop now uses `np.atleast_1d(action).flat[0]`.
- **Reason:** This idiom is robust; it correctly extracts the scalar value from Python `int`, `np.array(scalar)`, or `np.array([scalar])`.

```python
# Use this idiom for all SB3 + Discrete action indexing:
act_val = int(np.atleast_1d(action).flat[0])
```

---

## Expected TensorBoard changes after these fixes
- **Explained variance** should climb from ~0 → 0.3+ within Phase 1 (Critic starts seeing signal)
- **Policy gradient loss** magnitude should grow as the agent actively changes its distribution
- **Action distribution** should spread across 0/1/2 rather than spiking at 0

###############################################################################

### Key Hardening Fixes
1.  **Robust Action Extraction:** Replaced all `action[0]` and `np.isscalar(action)` checks with a universal pattern: `int(np.atleast_1d(action).flat[0])`.
    *   **Why:** `model.predict` in SB3 returns a 0-dimensional numpy array for discrete actions. `np.isscalar` incorrectly returns `False` for these, leading to `IndexError` on `action[0]`. The new pattern handles Python `int`, 0-d arrays, and 1-d arrays identically.
2.  **Environment Stability:** Verified that `SilverBulletEnvV4.step` uses `int(action)`, which is naturally safe for numpy scalars.
3.  **Trade Detection:** Updated the evaluation loop to detect trades based on *inventory state change* rather than just action magnitude, which is more reliable across both discrete and continuous modes.
4.  **Adaptive Visualization:** The action histogram in Stage 10 now automatically detects if actions are discrete and renders a labeled bar chart instead of a continuous histogram.

You can now run the **Stage 8 Sanity Test** and **Stage 10 Evaluation** without encountering the `IndexError`. All 10 stages are fully implemented and hardened.

See the updated [SBDRRL_Implementation.md](file:///home/pro-g/ProG/SBDRL/SBDRRL_Implementation.md) for full technical details on these changes.


######################################################################

### Key Changes in Version 2

1.  **Multi-Year Data (2021-2023):**
    *   Updated Stage 2 to fetch and merge SPX 1-minute data from GitHub for years 2021, 2022, and 2023.
    *   This provides a much larger dataset (~1.5M rows) for the 1M-step training regime.
2.  **Dense NAV Reward:**
    *   Switched from sparse "realized return" to dense "step-to-step NAV change" (Account Value = Balance + Unrealized PnL).
    *   This ensures the agent receives a continuous gradient signal whenever price moves, rather than only at trade closure.
3.  **Frictionless Phase 1 (Training Wheels):**
    *   In the first 25% of training (Phase 1), **Transaction Costs** and **Penalties** are set to **zero**.
    *   This allows the agent to discover market directionality without being penalized for exploration.
4.  **Idleness Penalty:**
    *   Added a small penalty (`-0.01`) if the agent remains **Flat** during a Silver Bullet window.
    *   This forces the agent to overcome its "professional quitter" bias and engage with the ICT features.
5.  **Observation Normalization (Price History):**
    *   Implemented Welford online normalization for `price_history` in `_get_obs`.
    *   This prevents high-magnitude price values from drowning out smaller ICT signals in the network layers.
6.  **Scale-Up:**
    *   Increased `TRAIN_STEPS` to **1,000,000** and `N_STEPS` to **2048**.


####################################################

V4

Entropy Decay Proportion: ENT_DECAY_FRAC is explicitly implemented by EntropySchedulerCallback allowing ENT_COEF_START at 0.20 to gracefully decay to 0.01 over the first 50% of your training steps.
Amplified Triggers: Checked the codebase to confirm DOL_REWARD_SCALE is 10.0 and TERMINAL_DOL_BONUS is precisely 20.0 when distances reach exactly 0.0.
Data Accuracy: Addressed the ffill() bug in engineer_ict_features. Now, only newly calculated Distance columns receive ffill(), actively defending and preserving existing flags like SB_AM_flag from unintended obscuration & shifting.
Data Sourcing and Hyperparams: Left USE_SINGLE_YEAR = True as the controlling variable to parse only the 2021 GitHub URL and reduced TRAIN_STEPS to 150_000 and EVAL_STEPS to 3_000 so your reset agent can train significantly faster while isolating single-year data first.

#############################################################

 Improving MBD and Data Preparation Pipeline
Changes Made
MBD Min-Max Scaling: Modified 
SBDRL_Colab.py
 inside the 
compute_fddr_mbd
 function to apply a rolling min-max scaling across a dynamic window of window * n_curves. This ensures that the MBD score is naturally distributed between 0 and 1 relative to recent historical market behavior, allowing 1.0 to constantly represent the most currently typical price action.
Reduce Curve Volatility (MBD Score Extraction): Swapped out the individual Z-score normalization of each rolling window curve before calculating Modified Band Depth (MBD). Instead, the MBD formula now directly compares the actual fractionally differenced sequences (Close_fd), removing unwanted volatility and signal loss that individual normalization introduced.
Breadcrumb Calibration: Lowered the standard of excellence for the RL Agent inside SilverBulletEnvV4._compute_potential. The POTENTIAL_FVG_BONUS requirement uses the newly bounded MBD, scaling trigger logic down from 0.6 to 0.4, thereby rewarding exploration earlier based on relative (not absolute) typicality.
