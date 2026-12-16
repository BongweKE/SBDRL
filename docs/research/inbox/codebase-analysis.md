# SBDRL Codebase Analysis — `/home/pro-g/ProG/SBDRL` (remote `BongweKE/SBDRL`)

**Date:** 2026-03-30 · **HEAD:** `10a5cc66` "v19" (2026-03-27), branch `main`, 8 commits total.
**Current/main pipeline:** `SBDRL_Colab.py` (2,419 lines, 106 KB, last modified 2026-03-29 — the only file touched by the v13–v19 commits). All other `.py` files are frozen Colab exports from 2026-03-16 or earlier.

---

## 0. File inventory & which file is "current"

| File | Lines | Role | Status |
|---|---|---|---|
| `SBDRL_Colab.py` | 2419 | **Current** staged pipeline (Stage 1–11), V19/V22 logic | ✅ keep — active development (v13→v19 commits) |
| `working _version_FDDR_SB.py` | 534 | Colab export "working FDDR+SB" — GCS-only loader, FVG/ATR-dist features, real fuzzy preprocessing, `SilverBulletEnvV3` (Discrete 7, DSR reward), `FDDRPredictor` (RPPO+A2C soft-vote ensemble) | ⚠️ superseded by Colab file, but **only place with working FVG + fuzzy + tz_localize code** — salvage from here |
| `optimized_sbdrl.py` | 497 | Near-clone of `working _version_FDDR_SB.py` (327 diff lines, mostly header; fuzzy universe 0–20 ATR) | ⚠️ duplicate |
| `new.py` / `old.py` / `FuzzyDRL.py` | 676 / 773 / 681 | Near-identical Colab exports (timestamps differ): GCS loader, ICT features, fuzzy (0–5 pt distance universe in old/new/FuzzyDRL), XGBoost baseline, `SilverBulletEnv` (Discrete 3, price-diff reward), ensemble + `interpret_probabilistic_signals` + `live_market_inference` | ❌ dead duplicates of each other |
| `append_v2.py` | 204 | Fragment: only `SilverBulletEnv_V2` + interpret/evaluate functions (subset of FuzzyDRL.py) | ❌ dead fragment |
| `SBDRL.py` | 580 | Oldest approach (Mar 2025, mirrors `New_SB.ipynb`): 15-min FVG detection, weekly/daily shifted levels, `SBEnvironment`, **Keras DQN** (`dqn_SB_model.keras`) | ❌ dead, different paradigm (supervised-ish DQN) |
| `New_SB.ipynb` | 65 cells | Notebook twin of `SBDRL.py`; the **only** place that does `tz_localize('UTC').tz_convert('America/New_York')` | ❌ dead (reference for tz intent) |
| `ict_project/` | — | Deployment microservice: FastAPI backend (`main.py`, loads `models/rppo_ict.zip` + `a2c_ict.zip` — both committed, GCS fetch, ensemble predict) + Streamlit frontend (`app.py`) + Dockerfiles + README (Cloud Run deploy) | ⚠️ separate deployable, depends on the dead `working`-style pipeline; models are stale artifacts |
| `news.csv` | 105 rows | News calendar 2021–2023, schema `Date,Time,News` (all 08:30; NFP/CPI/PPI) | ✅ used by Colab Stage 2 |
| `SB Theory.md` / `SBDRRL_Implementation.md` | — | Docs; implementation doc is a **version changelog (V13–V19)** describing each fix — key to understanding the FIX/Trial comments | ✅ reference |
| `Algorithmic Trading Framework n DRL.pdf` | — | Paper: "Algorithmic Liquidity Provision and Predictive Institutional Order Flow: A DRL Framework for the ICT Silver Bullet Model on GCP" | ✅ theory reference |
| `DAT_MT_SPXUSD_M1_YYYY.csv` | — | **Not in repo** (gitignored/absent); fetched at runtime (see §1) | — |

Git history confirms it: commits `V13…v19` all touch `SBDRL_Colab.py` (+docs); the other `.py` files entered at "first commit"/Mar-16 and never changed.

---

## 1. Stage-by-stage architecture map (`SBDRL_Colab.py`)

Docstring (lines 5–20) lists Stage 1–10; the code actually has **two "Stage 11" blocks** (line 2332 config, line 2363 walk-forward loop).

| Stage | Lines | Function | What it does |
|---|---|---|---|
| 1 | 24–119 | imports + capability flags | optional deps: plotly, sb3_contrib (RPPO), skfuzzy, fracdiff, skfda, statsmodels, pytz — each with `[WARN]` fallback print |
| CFG | 125–220 | `CFG` dict | all hyperparams (see §2–§5) |
| 2 | 226–478 | `load_and_clean_data(cfg)` | ingestion §1 |
| 3 | 482–602 | `apply_fractional_diff` | fracdiff §3.1 |
| 4 | 605–675 | `add_temporal_features` | time encoding + killzones + ATR_14 §3.2 |
| 5 | 678–866 | `engineer_ict_features` | ICT microstructure §3.3 |
| 6 | 870–900 | `apply_fuzzy_preprocessing` | **REMOVED in V10** — now a pass-through (ffill/bfill only) §3.4 |
| 7 | 903–1057 | `compute_fddr_mbd` / `_mbd_numpy` | MBD centrality §3.5 |
| 8 | 1060–1578 | `SilverBulletEnvV4` + `make_env` + sanity rollout | env §4 |
| 9 | 1582–1813 | `train_rppo`, `train_a2c_baseline`, `TrainingMonitorCallback`, `EntropySchedulerCallback` | training §5 (note: actual training is invoked from Stage 11) |
| 10 | 1816–2330 | `run_full_evaluation`, `plot_sb_compliance` | evaluation §6 |
| 11a | 2332–2360 | walk-forward **config** (redefines `TRAIN_STEPS=2_000_000` as a module global — **not in CFG, so it does not affect the env**) | config |
| 11b | 2363–2419 | walk-forward loop: `max_chunks=3`, per chunk `train_rppo` + `run_full_evaluation` | §6.3 |

Top-level execution is script-style: `df_raw = load_and_clean_data(CFG)` → `df_fd` → `df_temporal` → `df_ict` → `df_fuzzy` → trim to `TRAIN_STEPS+EVAL_STEPS+10_000` rows (line ~1055) → `df_fddr` → sanity env on first 1000 rows (`df_train_dummy`, line 1549; the `split = int(len*0.80)` at line 1546 is **computed but unused**) → walk-forward loop.

---

## 2. (a) Data ingestion — Stage 2 (`load_and_clean_data`, lines 253–478)

**Source priority (V18):** HF primary → GitHub (disabled) → GCS (off) → local CSV → synthetic fallback.

- **Hugging Face (primary, `USE_HF=True`)**: base `https://huggingface.co/datasets/h0d4r1/SPX/resolve/main/` + files `DAT_MT_SPXUSD_M1_2021.csv`, `_2022.csv`, `_2023.csv` (CFG lines 137–144). Files are concatenated, sorted, deduped (`keep="first"`).
- **GitHub fallback** (`USE_GITHUB=False`): `https://raw.githubusercontent.com/BongweKE/Hist_Data_SPX/refs/heads/main/SPX/1m_data/DAT_MT_SPXUSD_M1_202{1,2,3}.csv` (disabled in V18 "to avoid 429 rate-limits", line 135).
- **GCS** (`USE_GCS=False`): bucket `cloud-ai-platform-4e82ed2f-8614-491b-95da-56c635e65bf6`, blob `SPX/DAT_MT_SPXUSD_M1_2023.csv`.
- **Synthetic fallback** (`_make_synthetic_ohlcv`, line 229): GBM close from 4000, 50k rows, seed 42 — silently used if all sources fail.

**CSV schema of `DAT_MT_SPXUSD_M1_YYYY.csv` (MT4 export):** no header (auto-detected by peeking first cell for digits, lines 296–300), columns `Date, Time, Open, High, Low, Close[, Volume?]` with `Date` like `2021.01.01`, `Time` like `09:30`. Header variants `<DATE>`/`<TIME>`/`<OPEN>`… are normalized. Datetime built via `pd.to_datetime(Date+" "+Time, format="mixed")` → **naive** DatetimeIndex named `datetime`. Volume missing → filled with `1000.0`.

**Timezone handling — IMPORTANT FINDING:** the Stage-2 docstring (line 261) claims "Returns a timezone-aware (America/New_York) DataFrame", but **there is no `tz_localize`/`tz_convert` anywhere in `SBDRL_Colab.py`** (grep confirms). The index stays **naive**; all hour-based logic assumes the MT4 timestamps are already New York time. By contrast:
- `working _version_FDDR_SB.py` (line ~99) and `ict_project/backend/main.py` do `tz_localize('America/New_York', ambiguous='NaT', nonexistent='NaT')` — i.e. they *label* raw timestamps as NY (no conversion).
- `New_SB.ipynb`/`SBDRL.py` do `tz_localize('UTC').tz_convert('America/New_York')` — i.e. they assume raw = UTC and convert.
So the three code paths disagree on whether raw MT4 time is UTC or NY. There is **no EST-vs-GMT/DST handling in the current pipeline**: if the data is server (EET/GMT) time, the killzones fire at the wrong NY hours, and around DST transitions `tz_localize('America/New_York')` would silently drop or duplicate an hour (handled only in the dead files via `ambiguous/nonexistent='NaT'`).

**Silver Bullet killzone flags (Stage 2, lines 456–460, repeated in Stage 4 lines 624–627):**
```
h = df.index.hour   # naive index
SB_London = (h == 3)    # 03:00–04:00 "NY"
SB_AM     = (h == 10)   # 10:00–11:00 NY  ← primary
SB_PM     = (h == 14)   # 14:00–15:00 NY
In_SB_Window = SB_London | SB_AM | SB_PM
```
Note: flag = the *single* hour 10:00–10:59 (60 one-minute bars), not the full 10:00–11:00 window; London/PM are 1-hour windows as well. Older files use only `hour == 10` (`Silver_Bullet` column). Sessions in Stage 4: `Asian (h≥20 or h<3)`, `London (3≤h<11)`, `NY (10≤h<17)`.

**news.csv usage (lines 431–452):** fetched from GitHub `…/1m_data/news.csv` with HF mirror fallback (`HF_BASE_URL + "news.csv"`). Schema: `Date,Time,News` e.g. `2021.01.08,08:30,NFP`; parsed with `format="%Y.%m.%d %H:%M"` → **naive** timestamps, then a mask `News_Impact = 1` for `[t−15min, t+30min]` around each event (note: assignment `vol_mask.loc[start_vol:end_vol] = 1` uses label slicing on the 1-min index; gaps in the index mean no marking). All 105 events are 08:30 (NFP/CPI/PPI), 2021–2023. `News_Impact` is included in `ict_signals` (line 1101) and in the entropy callback's "news-contrarian" bump — **but the env's `info` dict never contains `News_Impact`**, so `EntropySchedulerCallback` (line 1698) always sees `news_flag=False`: dead code.

**Cleaning:** OHLC to numeric, `High = max(O,H,L,C)`, `Low = min(O,H,L,C)`, ffill/bfill/dropna.

---

## 3. (b) Feature engineering

### 3.1 Stage 3 — Fractional differentiation (`apply_fractional_diff`, lines 500–602)
- Applied to `Open, High, Low, Close` only (Volume excluded in the actual call, line 601) → columns `*_fd`.
- If `fracdiff` installed: `FracdiffStat(window=None, mode="same")` — library auto-selects `d*`; result stored as `<col>_fd`, `d_star = fd.d_[0]`.
- Else manual **fixed-window FFD grid search**: `d ∈ {0.05, 0.10, …, 1.0}`, weights `w_k = −w_{k−1}(d−k+1)/k` truncated at `|w_k| < 1e-4`, `frac[i] = Σ w_k·x_{i−k}`; first `d` with **ADF p < 0.05** (`adfuller(maxlag=1, regression="c")`) wins; fallback log-diff (d=1). ADF helper `_adf_pvalue` returns 1.0 on error and 0.01 if statsmodels missing.
- NaNs ffill/bfill; PNG report saved to `models/sb_drl_v4/stage3_fracdiff.png`.

### 3.2 Stage 4 — Temporal (`add_temporal_features`, lines 608–675)
- `Time_sin/cos = sin/cos(2π·hour/24)`, `Day_sin/cos = sin/cos(2π·dow/5)`, `Min_norm = (hour·60+min)/1440`.
- Killzone flags as above (`SB_London_flag/SB_AM_flag/SB_PM_flag/In_SB_Window`), sessions.
- **ATR_14** (1-min): `TR = max(H−L, |H−C₁|, |L−C₁|)`, `ATR_14 = TR.rolling(14).mean()`.

### 3.3 Stage 5 — ICT microstructure (`engineer_ict_features`, lines 682–866) — "V22 Narrative Hunter"
Current code (note: docstring still advertises FVG/MSS; **FVG and MSS are not computed here** — `MSS_{tf}` is a literal `0` placeholder, line 815):
- **Daily bias**: resample `D`, `EMA_20/EMA_200` (ewm), `Daily_Trend_Flag = sign(EMA20−EMA200)`, `Bias_Velocity = ΔEMA20 / (rolling20 std EMA20 + 1e-8)`; `Prev_Day_High/Low/Midpoint` — all `shift(1)` + ffill broadcast to 1m (no lookahead).
- **Swing pivots** (`find_swings`, window=`SWING_N`=5 hardcoded, rolling 11 centered max/min): pivot highs/lows on 1H → BSL/SSL candidate pools; every 1D high/low added as 1D level. `calculate_lifespans` marks each level's "death" = first future 1m bar that trades beyond it (else last index). **The `Pool_BSL_Update` loop (lines 793–795) writes a single column and is immediately abandoned** ("Actually, a more robust vectorized approach…") — dead/vestigial; `pool_bsl_nearest/pool_ssl_nearest` arrays are computed but never used.
- **Broad levels**: `BSL_1W/SSL_1W` (W-MON max/min, shift 1), `BSL_1D/SSL_1D` (D, shift 1); per-TF (`15m`,`1H`): `BSL_{tf} = rolling(10).max().shift(1)`, `SSL_{tf}` likewise.
- **Liquidity sweeps** (1m-triggered): `Bull_Sweep_{tf} = (Low < SSL_{tf})`, `Bear_Sweep_{tf} = (High > BSL_{tf})`, each sticky for **60 bars** via `rolling(60, min_periods=1).max()`; plus HTF variants vs 1D levels (`Bull_Sweep_HTF/Bear_Sweep_HTF`). (`is_sweeping_BSL/SSL` referenced later by the event gate **do not exist** — only `is_displacement`.)
- **Premium/Discount**: `PD_Score = clip((Close − SSL_1D)/(BSL_1D − SSL_1D), 0, 1)` (overwrites the prev-day-range version computed earlier — first one is dead).
- **Displacement**: `Disp_Intensity = (|C−O|/ATR_14) · (Vol / rolling20 mean Vol)`; `is_displacement = Disp_Intensity > 2.0`.
- **Midnight open / expansion**: `Midnight_Open` = first open of the day; `Expansion_Strength = clip(Bias_Velocity · sign(Close>Midnight_Open), −2, 2)`.
- **Pool density**: `Pool_BSL_Density = (BSL_1D−Close)/ATR`, `Pool_SSL_Density = (Close−SSL_1D)/ATR`.
- **FVG (only in dead files)**: `working _version_FDDR_SB.py` lines 151–159 — 3-candle HTF gap: bullish if `Low_t > High_{t−2}` and prev candle bullish → midpoint `(Low_t + High_{t−2})/2`; bearish mirrored. `SBDRL.py` `detect_fvg` lines 149–191: same 3-candle rule on 15-min bars (`High_{t−2} < Low_t` → bullish FVG `[High_{t−2}, Low_t]`), plus stop = prev candle Low/High and targets = nearest weekly/daily swing levels above/below.
- **Order blocks / MSS**: **not implemented anywhere**; `MSS_{tf}=0` placeholder only (Stage-5 print even reports "MSS Anchor: 0").

### 3.4 Stage 6 — Fuzzy preprocessing (`apply_fuzzy_preprocessing`, lines 875–900)
**Removed in Version 10** (docstring: "Bypassing fuzzy logic membership in favor of pure ATR-normalized distances"). Current body = copy + ffill/bfill/dropna + logging. The **real** fuzzy code survives only in `working _version_FDDR_SB.py` lines 179–244: universe `x = 0..20 step 0.1` ATR multiples; memberships `very_close = zmf(x,0,1)`, `optimal = trimf(x,[0.5,2,4])`, `far = smf(x,3,8)`; per TF `{15m,1H,4H,1D}` × `{BSL,SSL,Bull_FVG,Bear_FVG}`: `*_Very_Close/_Optimal/_Far = interp_membership(x, mf, |Dist| clipped to 99.9)`; raw level/dist columns dropped. (old/new/FuzzyDRL use a 0–5 *point* universe instead — inconsistent units.)

### 3.5 Stage 7 — FDDR / MBD (`compute_fddr_mbd`, lines 938–1057; `_mbd_numpy` 908–936)
- On `Close_fd`. For each `t ≥ window + n_curves` (window=50 `FDDR_WINDOW`, n_curves=60 `FDDR_N_CURVES`, stride 1): build `n_curves` historical windows of length 50 ending at `t−k`, plus current window `close[t−50:t]`; score current curve by **Modified Band Depth**: `MBD_i = (1/(N²·T)) Σ_t n_below(i,t)·n_above(i,t)` (skfda `ModifiedBandDepth` if available, else the O(N²·T) numpy version — very slow on ~760k rows).
- Rolling min-max scale over `window*n_curves=3000` bars → `MBD_score ∈ [0,1]` (0.5 if range ≈ 0). High MBD = typical, low = anomalous; used as `fddr_score` obs and eval "avg MBD at trade".

---

## 4. (c) Gymnasium environment — `SilverBulletEnvV4` (lines 1064–1537)

**Observation space** — `spaces.Dict`:
| key | space | content |
|---|---|---|
| `price_history` | `Box(-inf,inf,(W=30, 5))` float32 | last 30 rows of `*_fd` cols (capped at 5), zero-padded, **Welford z-scored** per-column with running stats, clipped ±10 |
| `ict_signals` | `Box(-10,10,(≤64,))` | cols matching `Optimal|VeryClose|Far|MBD|Dist_|Daily_Bias_Flag|is_above_ny_open|is_discount|is_premium|PD_Score|Pool_|Expansion|Velocity|Disp_Intensity` + `News_Impact`; Welford z-scored, clipped ±10 |
| `ict_flags` | `MultiBinary(≤64)` | cols matching `Sweep|MSS_|News_Impact|is_sweeping|is_displacement` |
| `fddr_score` | `Box(0,1,(1,))` | `MBD_score` |
| `temporal_flags` | `MultiBinary(3)` | `[SB_London_flag, SB_AM_flag, SB_PM_flag]` |
| `portfolio_state` | `Box(-inf,inf,(4,))` | `[balance/init−1, inventory, unrealized_pnl/init, risk_pct·10]` |

**Action space:** `Discrete(3)` (`USE_DISCRETE_ACTIONS=True`; FIX vs old `Box[-1,1]`): 0=Flat, 1=Long, 2=Short. Non-discrete path clips to `MAX_POSITION=1.0`.

**Position sizing (V22 institutional):** on entry, `risk_pct = 0.02` if `balance ≥ peak` else `0.005`; `units = balance·risk_pct / (2.5·ATR_14)`; `pos_fraction = units / (balance/price)`, clipped to **[0.1, 1.0]** (min 10% position); short = negative.

**Transaction cost:** `tc_cost = |Δpos| · TRANSACTION_COST(0.0001) · balance` per step where position changes — **but zeroed in Phase 1 and Phase 4** ("Training Wheels", line 1380). Plus flat `TRANSACTION_PEN = −0.5` per position change (V18: raised 10× from −0.05).

**Trade lifecycle (step, lines 1281–1537):**
- Entry masking: outside SB window (or PM after AM target hit — "session symmetry") with flat inventory → action forced to 0. One-trade-per-SB-hour (V18 Rule 1). Event gate (Phase ≥2, `EVENT_GATE_WINDOW=15` bars): entry blocked unless some event flag in `[is_sweeping_BSL, is_sweeping_SSL, is_displacement]` over last 15 bars — but only `is_displacement` exists, so gate = displacement-only.
- **MFE tracking**, **30% scale-out at ≥1R** (`r = MFE/(2.5·entry_ATR)`, phase ≥2, once per trade); breakeven stop at `entry + 1.5·tc·entry` once ≥1R; asymmetric (≥2R) stop moved to `+0.5·ATR`.
- **Stop**: `−2.5·ATR` from entry → `terminal_bonus = −5.0 / risk_pct` (i.e. −250 at 2% risk), `consecutive_losses += 1`. **TP (DoL)**: price touches `BSL_1W` / `BSL_1D` / max(session BSLs) (long) or mirror SSLs (short) → `terminal_bonus = r_multiple·10`, closing the trade; hitting AM target sets `am_target_hit` (blocks PM entries).
- Risk engine: `risk_pct` = 0.02 standard, 0.010 if drawdown >5%, 0.005 if >10% (peak-to-balance).

**Reward (lines 1455–1533):**
```
nav_return   = (balance + unrealized − prev_nav) / initial_balance
dense_pnl    = nav_return · 15.0 / ATR_14                       # V20 ATR-normalized PnL
penalty      = −0.1·(long & PD>0.8) − 0.1·(short & PD<0.2)      # narrative penalty
             + IDLENESS_PEN·(ATR/median ATR)·1.1^(sb_elapsed/10)  if flat & in SB
             + TRANSACTION_PEN if position changed
expansion    = |Expansion_Strength|·0.05 if aligned with 1D bias velocity & in position
DSR          = (B·dA − 0.5·A·dB) / (B − A²)^1.5,  A,B = running mean/mean² of nav_return with eta=0.01 (DSR_ETA)
dsr_weighted = 2.0 · DSR                                          # V22 amplification
phase 1:  raw = terminal_bonus + dense_pnl + expansion
phase ≥2: raw = terminal_bonus + (γ·Φ(s') − Φ(s)) + dense_pnl + penalty + expansion + dsr_weighted   (γ=0.99, PBRS)
reward = clip(sign(raw)·log1p(|raw|), −10, +10)                   # [FIX V21] log scaling
```
⚠️ `_compute_potential` (lines 1238–1250) reads `Dist_BSL_{1W,1D,London,Tokyo,15m,1H}` / `Dist_SSL_*` — **none of these columns exist in the current Stage 5 output**, so `dists` is always empty → `Φ ≡ 1/(1+1) = 0.5` constant → the PBRS shaping term is exactly 0. The CFG shaping constants `POTENTIAL_FVG_BONUS/MSS_BONUS/SB_MULT/DOL_REWARD_SCALE/TERMINAL_DOL_BONUS/OUT_OF_WINDOW_PEN*` are **all dead** — referenced only in comments, never in `step()`.

**Curriculum** (driven by class-global `SilverBulletEnvV4.global_step`, synced by `TrainingMonitorCallback` line 1625): phase boundaries at fractions of `CFG["TRAIN_STEPS"]=750_000`: Phase 1 `< 0.25` (pure PnL, no tc, no gates), Phase 2 `< 0.60` (adds gates/shaping), Phase 3 `< 0.90`, Phase 4 `≥ 0.90` "cooling" (tc=0 again, terminal bonuses zeroed). ⚠️ Stage 11 redefines `TRAIN_STEPS = 2_000_000` as a **module-level global, not in CFG**, so the env still uses 750k — inconsistent.

**Done:** `current_step ≥ max_steps = len(df)−2`; `truncated` always `False`. `reset()` starts at step W=30 with balance=100_000 (`INITIAL_BALANCE`).

---

## 5. (d) Training — Stage 9 (lines 1582–1813)

- **Agent:** `sb3_contrib.RecurrentPPO("MultiInputLstmPolicy")`; `policy_kwargs = lstm_hidden_size=256 (LSTM_HIDDEN), n_lstm_layers=2, net_arch=[256,128], enable_critic_lstm=True`.
- **Hyperparams (CFG):** `LEARNING_RATE=5e-5` (Trial 9), `N_STEPS=4096`, `batch_size=64`, `n_epochs=4`, `ent_coef` 0.30→0.01 linear over 80% of steps (`ENT_COEF_START/END/DECAY_FRAC`, via `EntropySchedulerCallback`), `vf_coef=0.1` (Trial 6), `GAE_LAMBDA=0.95`, `CLIP_RANGE=0.2`, `max_grad_norm=0.5`, `TRAIN_STEPS=750_000`, `EVAL_STEPS=5_000`, **`device="cuda"` hardcoded (line 1739) — crashes on CPU-only machines**.
- **Callbacks:** `TrainingMonitorCallback(save_freq=max(10k, TRAIN_STEPS//5))` — logs every 5 rollouts, syncs `global_step`, saves `rppo_checkpoint_<step>` into `models/sb_drl_v4/`, **halves LR after 50 non-improving rollouts** ("ReduceLROnPlateau", line 1640 — note the `getattr(self.model.policy, "optimizer", self.model.policy.optimizer)` oddity), plots training curve. `EntropySchedulerCallback` — linear ent decay + dead news-contrarian bump.
- **Baseline:** `train_a2c_baseline` — `A2C("MultiInputPolicy")` for `TRAIN_STEPS//2`, saved `a2c_baseline` (defined but **not called** in Stage 11).
- **Saving:** TensorBoard → `models/sb_drl_v4/logs`; final model → `models/sb_drl_v4/rppo_silver_bullet_final.zip`; stage PNGs (`stage3_fracdiff.png`, `stage4_killzones.png`, `stage7_mbd.png`, `stage9_training_curve.png`, `stage10_*.png`) → `models/sb_drl_v4/`. All under `MODEL_DIR="models/sb_drl_v4"` (created at import, lines 217–218).
- Stage 9 itself only *defines* trainers ("Placeholder", line 1815); actual training happens per walk-forward chunk in Stage 11 (line 2405: `train_rppo(chunk_vec, CFG)` with full 750k steps per chunk, `max_chunks=3`).

---

## 6. (e) Evaluation — Stage 10 + walk-forward (lines 1820–2419)

`run_full_evaluation(model, eval_env, steps=5000)`: deterministic `model.predict` with LSTM state pass-through (`state=`, `episode_starts=`); resets env on `done`.

**Metrics computed (lines 1985–2085):** total return %, max drawdown %, annualized Sharpe = `mean/std(returns)·√(252·390)` (1-min bars), final/peak balance, trade count split SB vs non-SB (`sb_compliance_pct`, hit-rate edge), profit factor, expectancy $, win/loss rate, avg MAE (drawdown-to-target), per-session expectancy (London/AM/PM), avg MBD at trade, avg DoL proximity (Dist to 1W/1D/session level in ATR).
⚠️ **Broken metrics:** env `info` lacks `nav_return`, `session`, `mbd_score` keys → `all_returns` all 0 ⇒ **Sharpe always 0.0**; all trades get `session="None"` ⇒ session expectancies always 0; `mbd_at_trade` always 0.5. Also `Dist_*_{NY_AM,NY_PM}` reads (line 1925) never exist ⇒ DoL-sess proximity = inf filtered out.

**Plots (all → `models/sb_drl_v4/`):** equity curve, drawdown, action distribution, rolling reward, MBD histogram at-trade vs all (`stage10_eval_dashboard.png`), top-5/bottom-5 trade lifecycle panels (`stage10_trade_lifecycle.png`), MAE-vs-PnL scatter + DoL hit-count bar (`stage10_v16_diagnostics.png`), cumulative commission vs profit (`stage10_commission_vs_profit.png`), SB compliance pie (`stage10_compliance.png`).

**Walk-forward (Stage 11, lines 2363–2419):** if `len(df) ≥ 60_000`: `train_len=300_000`, `eval_len=10_000`, `step=10_000`, `max_chunks=3` (expanding-window chunks `[i·10k : i·10k+300k]` train, next 10k eval); else 60/20/20% splits. Each chunk trains a **fresh RPPO for the full 750k steps** then evaluates 5k steps. No purging/embargo between train and eval windows; no cross-chunk metric aggregation (results printed per chunk only).

---

## 7. (f) FIX / WARN / Trial-N comments — what they imply

All in `SBDRL_Colab.py` (line: text → implication):
- 51–105: eight `[WARN]` import fallbacks → pipeline runs degraded (no RPPO / no fracdiff / no fuzzy / no MBD / no ADF) without failing — silent quality loss.
- 132 `Trial 9: full 3-year data`; 166–167 `FIX: Discrete(3)`, `FIX: z-score normalise` (scale sensitivity); 170 `FIX: RPPO+LSTM needs ≥1M steps`; 178 `FIX: 3-phase curriculum`; 184 `Trial 15 cooling`; 187 `Trial 9: slower LR for critic stability`; 188 `FIX: V2 larger buffer 4096`; 189–191 `Trial 12 entropy decay 0.30→0.01`; 198–211 `FIX: penalties softened to remove reward-landscape cliffs — agent was choosing flat (−2.0 guaranteed) over trading` ⇒ **reward hacking / paralysis observed**; 200–202 bonuses reduced 5→3, 2→1, 2→1; 204–205 out-of-window penalty decay; 206–207 `Trial 6 scale down` DoL rewards; 208 hold-in-window penalty removed; 211 `FIX: DSR_CLIP 3→5 richer gradients`; 328/370/435/452 `[WARN]` source failovers; 1115/1120/1179 Welford normalization fixes; 1380 "Training Wheels" zero tc in phase 1; 1519 `[FIX V21] log-scaling (Sharpe smoother)`; 1624 global_step sync fix; 1070–1081 env docstring FIX notes.
- `SBDRRL_Implementation.md` changelog confirms the narrative: V17 stop penalty ATR-relative + `is_sweeping_*` flags; V18 "Selective Specialist" (TRANSACTION_PEN ×10, event gate, one-trade-per-window, ATR-adaptive idleness) expecting trade count to collapse 291→20–50; V19 HF-primary.
- **Net implication:** the project has been iterating against **agent paralysis (always-flat), reward cliffs, critic instability, commission drag dominating PnL, and GitHub 429s** — i.e. training instability and reward-shaping fragility are the core known issues, addressed by softening penalties, curriculum, entropy decay, and log-scaled rewards rather than by changing the task.

**Latent bugs found in current code (beyond comments):**
1. No timezone conversion in the current pipeline despite docstring (see §2); dead files disagree (UTC→NY vs label-as-NY).
2. `_compute_potential` reads nonexistent `Dist_BSL_*`/`Dist_SSL_*` columns ⇒ PBRS shaping ≡ 0; all `POTENTIAL_*/DOL_*/OUT_OF_WINDOW_*` CFG constants dead.
3. Event gate checks `is_sweeping_BSL/SSL` which don't exist ⇒ gate reduces to `is_displacement` only.
4. TP session-level check reads `BSL_London/BSL_Tokyo` (absent → 0 / 9e6 defaults) ⇒ session TP effectively uses only 15m/1H levels.
5. Eval metrics broken: `nav_return`/`session`/`mbd_score` missing from `info` ⇒ Sharpe ≡ 0, session expectancy ≡ 0, MBD-at-trade ≡ 0.5.
6. `EntropySchedulerCallback` news bump dead (`News_Impact` not in `info`).
7. `SWING_N` CFG key never used (`find_swings` hardcodes window=5); `pool_bsl_nearest` arrays + `Pool_BSL_Update` loop vestigial; first `PD_Score` computation overwritten; `split` var unused; Stage 11's `TRAIN_STEPS=2M` global doesn't reach the env (curriculum still keyed to 750k); two blocks both labeled "STAGE 11".
8. `device="cuda"` hardcoded ⇒ CPU crash; MBD numpy fallback is O(N²·T) over ~760k rows ⇒ very slow on CPU; `calculate_lifespans` is O(levels × rows) python loops.
9. News mask uses label-slicing on possibly gappy 1-min index; news timestamps naive — misaligned if price index is tz-aware.

---

## 8. (g) Data schemas

- **`DAT_MT_SPXUSD_M1_YYYY.csv`** (per year 2021/2022/2023, remote-only): headerless MT4 export, columns `Date (YYYY.MM.DD), Time (HH:MM), Open, High, Low, Close[, extra col dropped]`; 1-minute bars; Volume usually absent (filled 1000.0). Header variants `<DATE>…<CLOSE>` tolerated. ~390 bars/day × 252 days ≈ ~98k rows/year (SPX CFD 24h: ~1.4M rows/yr if 24h — the code treats index hour as NY time).
- **`news.csv`** (committed): header `Date,Time,News`; `Date=YYYY.MM.DD`, `Time=HH:MM` (all `08:30`), `News ∈ {NFP, CPI, PPI}`; 105 events covering 2021-01-08 → 2023-12-13 (monthly triple-release pattern).

---

## 9. Duplication & dead code across files

- `new.py`, `old.py`, `FuzzyDRL.py` are the **same Colab export** (diff = timestamps/Colab repo IDs + minor cell order; same function set: `load_and_clean_data`, `engineer_ict_features`, `apply_fuzzy_preprocessing`, `train_xgboost_baseline`, `SilverBulletEnv`, `soft_voting_ensemble_predict`, `SilverBulletEnv_V2`, `interpret_probabilistic_signals`, `evaluate_classification_target`, `evaluate_and_visualize_windows`, `live_market_inference`). `append_v2.py` is a fragment of the same. `optimized_sbdrl.py` ≈ `working _version_FDDR_SB.py` (327-line diff, mostly header; fuzzy universe differs: 0–20 ATR vs 0–5 points).
- `SBDRL.py` + `New_SB.ipynb` = the original Mar-2025 DQN/FVG prototype (Keras DQN, 15-min FVG, UTC→NY tz) — superseded.
- Shared lineage: every variant has `load_and_clean_data` (GCS bucket `cloud-ai-platform-…`, blob `SPX/DAT_MT_SPXUSD_M1_2023.csv`) and `Silver_Bullet = hour==10`; the newer Colab file generalizes to 3 killzones + HF sourcing.
- `ict_project/` (backend FastAPI + Streamlit frontend + committed `rppo_ict.zip`/`a2c_ict.zip`) is a deploy shell for the **old** 7-action ensemble pipeline (`FDDRPredictor`), not the current V22 env.
- Truly unique salvageable code: real FVG + fuzzy membership + tz_localize live only in `working _version_FDDR_SB.py` / `optimized_sbdrl.py`; DQN/FVG-target logic only in `SBDRL.py`/`New_SB.ipynb`; UTC→NY conversion only in the notebook.

---

## 10. What to keep vs rewrite

**Keep**
- `SBDRL_Colab.py` as the single pipeline (make it importable: wrap stages in functions/`main()`, remove top-level execution).
- HF-primary ingestion + header auto-detect + multi-year merge; synthetic fallback for tests.
- Stage 3 fracdiff (FracdiffStat with ADF grid-search fallback) and Stage 7 MBD (keep, but vectorize / use skfda path; cap rows).
- Stage 4 temporal encoding + 3 killzones; Stage 5 persistent BSL/SSL pools, 60-bar sticky sweeps, PD_Score, Disp_Intensity, Expansion_Strength.
- `SilverBulletEnvV4` Dict obs + Welford normalization, Discrete(3), curriculum phases, risk-based sizing (2.5·ATR), 30% scale-out at 1R, TP-at-DoL / SL-at-2.5·ATR, DSR reward with log-scaling, walk-forward skeleton, checkpointing + TensorBoard layout, eval dashboard plots.
- `news.csv` mask (fix alignment), `SBDRRL_Implementation.md` changelog, PDF/Theory docs.

**Rewrite / fix**
1. **Timezone**: one canonical convention — parse MT4 time, `tz_localize` the *source* tz (or document "already NY"), `tz_convert('America/New_York')` with `ambiguous/nonexistent` handling; define killzones as time ranges (`between_time`) not `hour==10`; apply the same in news mask.
2. Make Stage 5 actually produce `Dist_BSL_*/Dist_SSL_*` (ATR-normalized, as in the dead files) or delete `_compute_potential` and the dead CFG shaping constants; implement real FVG/MSS/order-block if the theory requires them (currently placeholder `MSS=0`); remove `Pool_BSL_Update` vestige; use `SWING_N`.
3. Fix env `info` to include `nav_return`, `session`, `mbd_score`, `News_Impact` so eval metrics and entropy bump work; add `Dist_*` columns used by eval DoL proximity.
4. Single source of truth for `TRAIN_STEPS` (CFG only); remove duplicate "Stage 11"; replace `device="cuda"` with `"auto"`; use `split` or delete it.
5. Consolidate the 6 legacy `.py` files + notebook into one `features.py`/`env.py` (or delete); keep `working _version_FDDR_SB.py` only as reference for fuzzy/FVG code; re-point `ict_project` at the V4 env/model or retire it.
6. Walk-forward: add embargo/purge gap, aggregate metrics across chunks, report out-of-sample Sharpe with the fixed `info` keys; consider walk-forward *refit* cost (750k × 3 chunks is heavy — chunk steps vs CFG steps need reconciliation).
7. Performance: vectorize MBD (skfda or numba) and `calculate_lifespans`; the python-loop lifespan calc is O(levels×rows).

---

## Appendix: key line references (`SBDRL_Colab.py`)

- Docstring stages: 5–20 · CFG: 125–220 · HF URLs: 137–144 · GitHub URLs: 146–151 · GCS: 129–131
- Ingestion: 253–478 (HF parse 283–344, GitHub 347–380, GCS 383–412, local 415–425, synthetic 229–251, cleaning 426–430, news 431–452, killzones 456–460)
- Fracdiff: 488–602 (call at 601) · Temporal: 608–675 (ATR 636–641, killzones 623–627)
- ICT features: 682–866 (swings 736–743, lifespans 766–790, levels 799–812, sweeps 813–827, PD 829, displacement 832–836, expansion 839–841)
- Fuzzy (removed): 875–900 · MBD: 908–1057 (trim at ~1055)
- Env: class 1064–1537 (obs 1165–1235, potential 1238–1250, reset 1253–1278, step 1281–1535, reward 1455–1533, done 1518) · make_env 1538–1553 · sanity 1546–1578
- Training: callbacks 1587–1705, `train_rppo` 1707–1785 (device cuda 1739, save 1780), A2C 1787–1813
- Eval: 1820–2300 (metrics 1985–2085, prints 2087–2130, plots 2135–2297) · SB pie 2303–2329 · WF config 2332–2348 · WF loop 2363–2419
