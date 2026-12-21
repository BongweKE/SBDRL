# Sizing, between-trade risk management, and news utilization — gate-able experiment specs (W44 research, 2026-12-19)

Branch `feat/w44-sizing-risk-news` on main @ `ab9ad96`. **Docs-only**: this file is the only
change; no code, no gate-contract change. Every proposal that would alter the gate, the label
contract, or the promoted feature contract is tagged **NEEDS-ADR** per AGENTS.md §4. Literature
was re-searched 2026-12-19 (sources + key numbers in §5); repo numbers are quoted from
`docs/council/ROUND31-w40.md`, `ROUND32-w41.md`, `ROUND33-w42.md`,
`docs/research/exit-sizing-2026-12-19.md`, `docs/research/news-features-2026-12-19.md`,
`docs/research/council-critique-2026-12-19.md`, `scripts/eval_gate.py`, `src/sbdrl/train.py`,
`src/sbdrl/labels.py`, `src/sbdrl/config.py`.

**Standing falsifications (do NOT re-recommend):** plain Kelly / conf-Kelly at pooled b<1
(W40, ROUND31: sized cum_R +9.3R/+4.9R vs unit +77.1R because pooled val payoff b=0.557);
hard exit-time caps (W40: 15:30 cap flips PM to −0.218 — PM winners arrive after 15:30 NY);
per-killzone GBMs, meta-labeling v1 (dropped 0/408 acts), beta calibration, timecaps as a PM fix,
Kelly sizing promotion, 6-sym density (US30 anti-predictive), news_/ote_/sess_ as gate features
(W41: full 62-col set 17/21, worse than the 108-feat base 18/21; news-only A3 18/21 with best AM
ci_lo +0.038 but lower pooled ci_lo +0.004), longer OOS, fill-prob haircut, hard 1h-bias
direction filter (W16–W18), `mindol` distance axis (W16), min-act floor moves (W42: non-binding
both directions), symbol-subset n fixes (W42: 4sym/3sym raise quality but shrink n to 250/247 and
PM ci_lo to −0.98).

**Where we stand (champion `pool-w37-5sym-shrink-mon-s15-375a56f-20261218-212115`, HF
`e2472658`):** gate v2 18/21; gate v4 (ADR-0016) **19/20 — the only gating FAIL is
`n_trades 277 < 300`**; PM per-kz is honestly **INSUFFICIENT** (n_PM=30 < MIN_N_KZ=40; exp
+0.069R, ci_lo −0.612). Pooled +0.278R (ci_lo +0.012), AM +0.304R (ci_lo +0.014), ECE 0.0487,
PBO 0.009, DSR 0.9998 (N=95), breakeven 3.48R, unit-size excl-London cum_R **+77.1R**. The 18/21
v2 ceiling has held across W21–W42 (91 pool runs).

---

## 1. Sizing beyond Kelly — four arms with exact formulas

### 1.0 Deriving per-event b from our triple-barrier params (the W40 follow-up, done)

Champion label `w45_slsweep_tpdol` (`src/sbdrl/config.py`, `labels.py`):
`window=45` confluence, `sl_mode="sweep_extreme"` → per-event risk
`R_e = |entry − sweep_extreme_price|`; `tp_mode="dol_r"` (capped DoL) →
`tp_price = clip(opposing_DoL, entry ± tp_r·R_e)` with `tp_r = 2.0`, so **the TP payoff is
`ret_R = min(dist_dol_R, tp_r)` where `dist_dol_R = |DoL − entry| / R_e`** (entry-time, causal —
already materialized as features `dist_dol_buy_R` / `dist_dol_sell_R`, `features/ict_ext.py:192`);
SL pays exactly `−1`; the 60-bar vertical pays the realized close. Therefore the **structural
per-event payoff ratio** is

> **`b_e = min(dist_dol_buy_R, tp_r)` for direction +1, `b_e = min(dist_dol_sell_R, tp_r)` for −1**, with `tp_r = 2.0`.

This is the quantity W40 lacked: the pooled *realized* val payoff b=0.557 mixes TP hits (up to
2R), SLs (−1) and vertical flats (~0) over the acted tail — it is `E[ret_R | win]·p + (−1)·(1−p)`
blended, not the per-event odds. The structural `b_e` flips the Kelly sign per event: events with
`dist_dol_R ≥ 1` have `b_e ≥ 1` and positive Kelly fraction at `p_cal > 1/(1+b_e)`; events with a
close DoL (`dist_dol_R < 1`) correctly shrink to ~0. W40's per-fold `payoff_R_per_fold` ranged
0.08–8.2 — a single pooled b is too coarse (ROUND31 §3.3).

Kelly with per-event b: `f*_e = p_cal − (1−p_cal)/b_e`. With edge estimated from `n` val trades,
Thorp (2006) shows estimation error in the edge makes full Kelly dangerous (it takes ~2M trials
to detect a 0.1% edge difference at 84% confidence; if the true edge is half the estimate,
**half-Kelly on the estimate IS full Kelly on the truth**) → shrink by a fractional-Kelly
factor κ (Vince: optimal f for realistic asymmetric payoffs is < Kelly; κ≈½ is the standard
ruin-control choice). With `n_val_acted ≈ 1165` (W40), edge SE is still material → κ=1/2.

### 1.1 The four sizing arms (all post-hoc on the frozen OOS parquet — zero retrain)

The frozen OOS parquet (`runs/<run>/artifacts/oos_predictions.parquet`) already carries `y,
proba_cal, act, pos, ret_R, killzone, symbol, fold, direction` (+ `size` on W40 sizing runs);
`dist_dol_*_R`, ATR and set size join by index from `features_pool_..._v2.parquet`. The gate's
`--oos` recompute already emits sized advisory keys `cost_sweep_sized` / `oos_trading_sized`
(`scripts/eval_gate.py:868–929`, `pos*size`). Arms — size in R per event, `cap_R = 5`:

| arm | exact formula | literature anchor |
|---|---|---|
| **S1 `perb_kelly_frac`** | `b_e = min(dist_dol_R, 2.0)`; `size_e = clip( κ·(p_cal − (1−p_cal)/b_e), 0, 5 )`, κ = 1/2 | Thorp 2006 (estimation-error shrink → half-Kelly); Vince optimal-f/fractional-Kelly (asymmetric payoffs → κ<1) |
| **S2 `vol_scaled`** | `size_e = clip( w0 · (σ_ref,kz / σ̂_e) · 2·(p_cal − 0.5), 0, 5 )`; `σ̂_e = ATR14(symbol, event bar)` (variant S2b: `σ̂_e` = 1h GJR-GARCH(1,1) conditional vol, per-bar); `σ_ref,kz` = pooled val median σ̂ per killzone; w0 = 1R | Moreira & Muir 2017 RFS: inverse-lagged-vol scaling lifts market Sharpe +25%, momentum Sharpe 0.39→0.77 (≈2×); Daniel & Moskowitz 2016 JFE: GJR-GARCH vol-timing ≈ doubles momentum Sharpe — vol *timing* works even where direction filters don't |
| **S3 `conf_width_scaled`** | `size_e = clip( w0 · (1/set_size_e) · 2·(p_cal − 0.5), 0, 5 )`, set_size ∈ {1,2,3} from the Mondrian set at the event | Conformal Kelly, arXiv:2608.01494 — interval width as capped fractional-Kelly scale; **caution**: their pre-registered sealed-window log growth (7.0–8.5%) did NOT beat an unlevered equal-weight book (9.5%) even though coverage transferred (0.745 vs 0.75) → statistically valid, economics unproven; run as advisory only |
| **S4 `dd_delever`** | `size_e = base_e · max(0, 1 − DD_t/DD_max)`; `DD_t = peak(cum_R_sized[≤t]) − cum_R_sized[t]` in R, computed causally over the OOS sequence; `DD_max = 20R` pre-registered; `base_e` = S1 or S2 | Grossman & Zhou 1993 (Math. Finance): optimal drawdown control is CPPI-cushion scaling, exposure ∝ (W − αM) → the `(1 − DD/DD_max)` rule; Jiang & Liang 2017 (arXiv:1706.10059) use MDD as the DDPG reward penalty — ADR-0002 keeps DRL as optional meta-layer only, S4 is its closed-form analog |

Risk parity across killzones is folded into S2 as the per-kz reference `σ_ref,kz` (AM vs PM): with
one position at a time, cross-kz parity reduces to per-kz vol scaling, so PM (thinner, higher
outcome variance, realistic cost 0.125R) gets systematically less size than AM at equal
confidence. Max-concurrent = 1 is already true (events are sequential, one at a time) — keep, no
arm needed.

### 1.2 Evaluation protocol (gate-able)

On the frozen champion OOS (and, for confirmation, W41 A3's OOS): compute per arm the **sized**
series `ret_R·size − cost·|pos|·size` and report, vs unit (+77.1R excl-London):

1. `sized cum_R`, sized Sharpe/Sortino/Calmar/maxDD (`trading_metrics_R` on the sized series —
   the `oos_trading_sized` block already computes this), and day-block-bootstrap CI of sized
   expectancy per killzone (same bootstrap as the gate, by day);
2. **falsification criteria, pre-registered**: an arm is REJECTED if sized cum_R < unit cum_R
   AND sized maxDD not materially lower (sizing must buy either cum_R or drawdown, not neither);
   S1 is additionally rejected if mean size < 0.3R (that's just W40's shrink repeating);
3. gate checks targeted: v3 additive `trading_ext.*` (profit_factor, calmar, sortino_ann,
   kelly_f — all PASS at unit today: 2.86 / 26.9 / 16.7 / 0.51) and the **sized advisory rows**.

**Gate contract note (NEEDS-ADR):** the gate reads unit-size rows by design
(`eval_gate.py:868–929`: "gated rows stay unit-size"). Sizing can never affect promotion until a
**profile v5 = v2/v4 checks re-run on `cost_sweep_sized[1.0]` + `oos_trading_sized`** is added as a
NEW profile (v1–v4 byte-untouched, exactly the ADR-0016 precedent). Draft as **ADR-0017**
("gate v5 sized profile"): promotion requires v4 PASS on unit rows AND v5 PASS on sized rows, so
sizing must improve the gate, not just the advisory keys. Until then all sizing arms are evaluated
post-hoc on frozen OOS only.

---

## 2. Risk management between trades — five arms

All arms are **post-hoc filters on the frozen OOS acted sequence** (zero retrain; re-run
`scripts/eval_gate.py --profile v4 --oos` with a row mask). One structural tension to respect:
**v4's only gating FAIL is `n_trades 277 < 300`**, and PM is INSUFFICIENT at n=30 — so any rule
that *drops* trades moves n the wrong way unless it buys enough expectancy; rules that *resize*
(size-down, cooldown = skip rest of killzone) don't reduce n below the day's remaining events but
do remove some. Evaluate every arm on **both** n and per-kz expectancy CI.

| arm | rule (exact) | rationale / literature | gate check targeted |
|---|---|---|---|
| **R1 daily loss limit** | stop trading the rest of the NY day after cumulative sized R for that day ≤ −2R | classic prop risk rule; MinTRL (Bailey–López de Prado 2014/SSRN 2308659: MinTRL = 1 + [1 − γ₃SR + ((γ₄−1)/4)SR²]·(z/(SR−SR*))²; ≈296 daily obs needed for SR=2.0 vs 0 @95%) says small-n CIs are noise-dominated — cutting a losing day removes exactly the low-information tail | n (down), pooled ci_lo, maxDD |
| **R2 killzone cooldown ("no revenge trading")** | after a −1R (SL) event in killzone k, skip all remaining events in k that day | Coval & Shumway 2005 (JF, CBOT floor traders): after a losing morning the probability of above-average afternoon risk-taking rises to **31.2% vs 27.0%** after gains — loss-induced risk escalation is measurable and real; ICT desk rule maps it to "don't re-enter the same killzone after a stop-out" | PM ci_lo (n_PM down — must be offset by higher PM expectancy), pooled ci_lo |
| **R3 max concurrent = 1** | keep (already true) | — | — |
| **R4 session/weekday filters** | first run the **free diagnostic**: per-dow × per-kz expectancy on the frozen OOS acted set (we have per-year stats; dow join is by event date). Only if Mon/Fri (esp. PM) show negative point expectancy, propose `--exclude-kz-days SB_PM:[Fri]`-style arms chosen on val only | Schwager TA ch.14 weekly seasonality; lit-review #7 (dow one-hots, kz×dow) — untested on the pool | PM ci_lo, n |
| **R5 FOMC / high-impact ±30 min (PM-FOMC conditioning — the specific untested gap)** | arms: **(a) drop** PM events whose entry is within [−30, +30] min of a high-impact event (FOMC statement 14:00 ET lands at the PM window open → drops 14:00–14:30 entries on the ~8 statement days/yr; minutes days 14:00 too); **(b) size-down ×0.5** instead of drop (keeps n); **(c) keep** (control). Run the **free diagnostic first**: split PM acted trades by `news_fomc_day` / `news_high_impact_within_2h` (both already in the 127-feat news-only cell) and compare expectancy | Lucca & Moench 2015 (JF 70(1), NY Fed sr512): S&P 500 **+49 bps avg excess return in the 24h before FOMC**, a large share of the annual equity premium over 1994–2011 (drift weakened post-2015 per the 2020 "disappearing drift" follow-up); vol/volume **suppressed into the 14:00 print, sharp jump at release — unique to FOMC** among macro releases. Cieslak & Schrimpf 2019 (BIS WP 761): ~40% of announcement-day moves are non-monetary "Fed information effect". Kuttner 2001 (JME 47(3)): 25bp target surprise → immediate rate reaction. Saporosz (SSRN 4131740): ~60% of post-FOMC returns reversed within the FOMC cycle + volume surge → FOMC-window chop. Andersen/Bollerslev/Diebold and Ederington/Lee event studies: most price adjustment to CPI/NFP within the **first 30 min**, vol+volume jump, liquidity withdrawal; ECB WP 1901: drift begins ~30 min pre-release. Net: the ±30 min window is the right boundary; direction of the PM-FOMC effect is empirically mixed (pre-print drift positive vs post-print chop) → test, don't assume | **`per_kz_expectancy.SB_PM` (v4 INSUFFICIENT → more power or higher expectancy), pooled ci_lo, n** |

Note: W41's pooled news ablation was neutral (A3 18/21), but that tested news as *features*, not
news as *between-trade conditioning* — PM-FOMC conditioning is untested and is precisely where the
PM window opens (14:00 = FOMC release). This is the top DO-NEXT (§4).

---

## 3. News utilization — fix the coverage mismatch first

### 3.0 The mismatch (flagged)

Our two news sources cover **disjoint slices** of the 2010–2023 bar history: the calendar
`news.csv` (108 rows, all 08:30 ET: NFP 36 / CPI 36 / PPI 36) covers **2021–2023 only**;
the ashraq headline flow (1,845,559 rows, day-granular `00:00:00` timestamps → 24h embargo)
covers **2008–2020-06 only**. So the 2021–2023 OOS tail — where the PM blocker and the n≥300
fail live — has calendar features but **zero headline flow**, and the 2010–2020 OOS has
headlines but no calendar. W41 showed the pooled `news_` group is gate-neutral (A3 18/21,
pooled ci_lo +0.004 < base +0.012; AM ci_lo +0.038 best-seen), so the fix is not "more of the
same features" but **coverage where the blockers are (2021–23, intraday)** + conditioning (§2 R5).

### 3.1 (a) Intraday-timestamped news for 2021–2023, free: GDELT 2.0

- **GDELT 2.0** (events + GKG) updates every **15 min from Feb 2015 → present**; free.
  BigQuery public dataset `gdelt-bq.gdeltv2.gkg` / `.events` (date-partitioned; **first 1 TiB/month
  free**, then $6.25/TiB → a 2021–2023 US-source ECON-themed query is well under the free tier,
  ≈ $0). DOC 2.0 API is free/no-key but only the last ~3 months → use BigQuery for history.
- Query spec: `gdelt-bq.gdeltv2.gkg`, `DATE BETWEEN 20210101 AND 20231231`, English sources
  (US), `V2Themes LIKE 'ECON_%' OR 'MARKET_%' OR 'INVESTOR_%'` (also `WB_*` business), keep
  `DATEADDED` (15-min stamp), `V2Tone`/`Tone`, `DocumentIdentifier`. 15-min embargo (event
  visible iff `t + 15min ≤ bar close`) — tighter than the current 24h headline embargo.
- Secondary: **ICEWS** (daily events, free via Harvard Dataverse; 1995→ with lag) as a
  macro-event cross-check. Avoid NewsAPI/MarketAux free tiers (24h-delay, real-time only —
  useless for 2021–23 backfill).
- Ingest: new `--job ingest-gdelt` Modal function (BigQuery client or raw-file download to
  `/data/raw`, processed UTC parquet to `/data/processed`, same idempotent pattern as
  `ingest-news`); features in `features/news.py` reuse the existing window machinery with the
  15-min embargo — the code already supports intraday-timestamped sources ("with a future
  intraday-timestamp source the same code aggregates the true per-hour flow", news-features
  §3.2).

### 3.2 (b) FinBERT sentiment on the 1.85M headlines — Modal batch job

- Model: `yiyanghkust/finbert-tone` (**Apache-2.0**) — license-safe; `ProsusAI/finbert` weights
  are **CC BY-NC-SA 4.0** (non-commercial; fine for internal research, flag before any commercial
  use). Validation set already in-repo: `zeroshot/twitter-financial-news-sentiment` (11,932
  FinBERT-labeled rows; our lexicon agreed 68.98% — use FinBERT as the reference labeler).
- Job: Modal batch inference over `news_headlines.parquet` (1.85M rows × ~25 tokens ≈ 46M
  tokens), batched on **T4 @ $0.54/h** (`modal_app/app.py:183`; L4 ≈ $0.74–0.80/h on-demand) →
  est. 30–90 min → **≈ $0.30–0.80**; CPU fallback < $5. Write per-headline `sent_finbert`
  ∈ {neg, neu, pos} + p to `/data/processed/news_headlines_finbert.parquet`.
- Features: `news_sent_finbert_last_{1,4}h`, `news_sent_finbert_mean/std`, `news_headline_count_relevant` — same embargo convention as now (24h for day-granular ashraq; 15 min once GDELT lands). Group stays `news_` so `--extra-drop-cols news_` ablates it.

### 3.3 (c) News/vol as a regime label — NOT a direction filter

- Fit **GJR-GARCH(1,1) on 1h ES** conditional vol (Hansen & Lunde 2005, JAE: across 330 ARCH
  models nothing beats GARCH(1,1) for FX; for equities asymmetric/leverage models win → GJR on
  1h ES); regime = `σ̂_1h > q80(20d rolling)` → high-vol regime flag; optionally ×
  `news_high_impact_day` interaction.
- Use regime as (i) a **Mondrian group** (per-kz already; add regime) for coverage honesty
  under drift, and (ii) the **sizing scale** in arm S2b (`σ̂_e` = GJR conditional vol). Do NOT use
  it as a direction filter — W16–W18 falsified the 1h ARIMA/GARCH *sign* filter (unstable, n
  collapse); Daniel & Moskowitz 2016 show vol *timing* (≈2× Sharpe) is the part that works.
- Distinct from news: also test `news_fomc_day` × regime as the R5 conditioning variable.

### 3.4 (d) Surprise-based features: actual − consensus for CPI/NFP/PPI (+ FOMC surprise proxy)

- Free consensus sources covering 2021–2023 (pick one, cross-check another): Kaggle
  `randelltsen` "Forex Factory Entire Dataset" (to 2024-08, actual vs forecast); HF
  `Ehsanrs2/Forex_Factory_Calendar` (2007–2025, actual+forecast+impact); GitHub
  `ehsanrs2/forexfactory-scraper` (2007–2025 CSV snapshots); `financecalendar.com` free API
  (2013–2026, consensus/actual/prior). Ingest alongside `ingest-news`.
- Features: `news_surprise_z_{cpi,nfp,ppi} = (actual − consensus) / rolling_std(surprises, 1y)`,
  visible only after `event_time + 5min embargo` (same contract as other occurrence features).
- FOMC surprise: no consensus for the statement, so compute the Kuttner-style surprise from our
  own 1m bars (Kuttner 2001, JME 47(3): 25bp target surprise → immediate rate reaction): ES return
  13:55→14:30 on statement day (we lack fed-funds futures in the pool; ES proxy is the free
  option), z-scored over the trailing year. Feature `news_fomc_surprise_z`, causal from 14:30.

---

## 4. Ranked backlog (idea · data needed · Modal cost · gate check targeted · priority)

Costs: local gate re-runs on frozen OOS = $0; pooled training arm ≈ 6–10 min on L40S @ $1.99/h
(≈ $0.20–0.35) + features ×5 + pool build (per W41/W42 records); GPU prices from
`modal_app/app.py:183` (T4 $0.54, A10G $1.00, L40S $1.99, A100 $2.19, H100 $4.29 /h).

| # | idea | data needed | Modal cost | gate check it targets | priority |
|---|---|---|---|---|---|
| 1 | **PM-FOMC conditioning** (§2 R5): free diagnostic (PM acted split by `news_fomc_day`/`news_high_impact_within_2h`) then arms drop / size-down ×0.5 / keep on frozen OOS | none (features + OOS parquet already on volumes) | $0 (local `--oos` re-gate) | `per_kz_expectancy.SB_PM` (v4 INSUFFICIENT→power/expectancy), pooled ci_lo, n | **DO-NEXT #1** |
| 2 | **Per-event b sizing S1** (`b_e = min(dist_dol_R, 2.0)`, κ=½) on frozen OOS + sized-vs-unit cum_R CI | none (join `dist_dol_*_R` by index) | $0 | sized advisory rows; v3 trading_ext (calmar/maxDD); future v5 | **DO-NEXT #2** |
| 3 | **Vol-scaled sizing S2/S2b** (ATR14; GJR-GARCH 1h variant) + **S4 dd-delever** on frozen OOS | 1h GJR fit (tiny) | $0–0.10 (tiny Modal or local) | sized maxDD/Calmar/DSR; v3 `trading_ext.calmar` | **DO-NEXT #3** |
| 4 | **Between-trade rules R1/R2/R4**: daily −2R limit, kz cooldown, per-dow diagnostic + val-chosen day filters | none | $0 | n vs pooled/PM ci_lo trade-off (v4 n_trades is THE gating fail) | **DO-NEXT #4** |
| 5 | **ADR-0017 draft: gate v5 sized profile** (v4 checks on `cost_sweep_sized[1.0]`; v1–v4 untouched) + S3 conf-width arm as advisory | none | $0 (docs) + code wave | makes sizing promotable; NEEDS-ADR | **DO-NEXT #5** |
| 6 | GDELT 2.0 ingest (`--job ingest-gdelt`, BigQuery public dataset) + 15-min-embargo `news_` features for 2021–23 | GDELT GKG 2021–23 (BQ < 1 TiB free) | $0 data + small Modal job (~$0.50) | PM/pooled ci_lo via richer 2021–23 news; coverage band | high (after 1–5) |
| 7 | FinBERT batch on 1.85M headlines (`--job news-finbert`, T4) + `news_sent_finbert_*` | ashraq parquet (have) + HF model | ≈ $0.30–0.80 T4 | pooled ci_lo, ECE (better p̂) on 2010–20 slice | high |
| 8 | Surprise features `news_surprise_z_*` (CPI/NFP/PPI) + FOMC surprise proxy from bars | Kaggle/HF ForexFactory calendar 2021–23 | $0 data + ingest job | PM-FOMC conditioning precision (R5), pooled ci_lo | medium-high |
| 9 | GJR-GARCH(1,1) 1h vol-regime label → Mondrian group + S2b scale | 1h bars (have) | tiny | coverage band per-kz, ECE under drift; sized Calmar | medium |
| 10 | Per-kz conformal alpha override (W42 B6 — code change, not a flag) | none | code wave + retrain ≈ $0.35/arm | PM n/power (wider PM sets → more PM acts) — but see ROUND32 §1c: direction ambiguous; test | medium |
| 11 | 6–7sym pool expansion (add SPX500USD, WTICO_USD — both in dataset @eff0dac) | dataset (have) | features+pool+train ≈ $1–2/wave | **n_trades ≥ 300 (the only v4 gating FAIL)** and PM n | medium (density lever; W42 showed subsets shrink n — expansion is the untested direction) |
| 12 | Meta-labeler v2 (`bias_conf`, ensemble std, `dist_dol_R`, spread, `cost_R`) | frozen OOS + features | 1 retrain ≈ $0.35 | PM ci_lo via precision, n feasibility | standing (ROUND32 §6.5) |

**Top-5 DO-NEXT = rows 1–5.** Row 1 is the specific proposal for the PM blocker: the PM window
opens at 14:00 ET, exactly the FOMC statement release; `news_fomc_day` and
`news_high_impact_within_2h` are already in the news-only cell, the diagnostic is free, and the
drop-vs-size-down arms decide whether FOMC-window PM events are chop (Saporosz: ~60% post-FOMC
reversal) or drift (Lucca–Moench: +49 bps pre-print) — the literature says both exist, so we
measure which one our SB events capture. Row 11 attacks the only *gating* v4 fail (n≥300).

---

## 5. Sources

**Repo (main @ ab9ad96):** `docs/council/ROUND31-w40.md`, `ROUND32-w41.md`, `ROUND33-w42.md`;
`docs/research/exit-sizing-2026-12-19.md` (W40 caps/sizing table, per-fold b 0.08–8.2, pooled
b=0.5571, sized +9.3R/+4.9R vs unit +77.1R); `docs/research/news-features-2026-12-19.md`
(108 events 2021–23 @08:30; ashraq 1.85M 2008–2020 day-granular, 24h embargo; lexicon 68.98% vs
FinBERT; FOMC static calendar); `docs/research/council-critique-2026-12-19.md` (PM power wall,
gate options, NEEDS-ADR list); `docs/research/lit-review-2026-12-18.md` (AFML ch.10 z-map,
Conformal Kelly arXiv:2608.01494, seasonality #7); `scripts/eval_gate.py` (v4 `V4_MIN_N_KZ=40`
ADR-0016; sized advisory keys :868–929; gate reads unit-size rows by contract);
`src/sbdrl/train.py` (oos parquet columns; sizing modes `kelly_p`/`conf_kelly`, `cap_R=5`);
`src/sbdrl/labels.py` + `src/sbdrl/config.py` (`w45_slsweep_tpdol`: window 45,
sl_mode="sweep_extreme" → risk=|entry−sweep extreme|; tp_mode="dol_r" → TP ret_R =
min(dist_dol_R, tp_r=2.0); vertical 60); `src/sbdrl/features/ict_ext.py:192`
(`dist_dol_buy_R`/`dist_dol_sell_R`, entry-time causal); `modal_app/app.py:183` (GPU $/h:
T4 0.54, A10G 1.00, L40S 1.99, A100 2.19, H100 4.29); `docs/adrs/0016-gate-v4-perkz-insufficient.md`.

**Literature (searched 2026-12-19):**
- Thorp (2006), "The Kelly Criterion in Blackjack, Sports Betting, and the Stock Market",
  Handbook of Asset & Liability Management — f*=(bp−q)/b; estimation error → underbet;
  half-Kelly absorbs a 2× edge overestimate; ~2M trials to detect 0.1% edge at 84%.
- Vince, *The Mathematics of Money Management* (1990) / *Portfolio Management Formulas* (1992) —
  optimal f = (HPR·W − LPR·L)/(HPR·LPR); for asymmetric/heavy-tailed payoffs optimal f < Kelly;
  fractional Kelly κ≈½ for ruin control.
- Moreira & Muir (2017), "Volatility-Managed Portfolios", *Review of Financial Studies* 30(4) —
  inverse-lagged-vol scaling: market Sharpe +25%; momentum Sharpe 0.39 → 0.77 (≈2×); appraisal
  ratios 0.33–0.91.
- Daniel & Moskowitz (2016), "Momentum Crashes", *J. Financial Economics* 122(2):221–247 —
  GJR-GARCH vol-timing of momentum ≈ doubles Sharpe and alpha (vol timing works; direction
  filters don't).
- Hansen & Lunde (2005), "A forecast comparison of volatility models: does anything beat a
  GARCH(1,1)?", *J. Applied Econometrics* 20(2) — 330 ARCH models; GARCH(1,1) unbeaten for FX,
  asymmetric (leverage) models better for equities → GJR-GARCH on 1h ES.
- Grossman & Zhou (1993), "Optimal Investment Strategies for Controlling Drawdowns",
  *Mathematical Finance* 3(3) — optimal drawdown control = CPPI cushion, exposure ∝ (W − αM) →
  practical rule size ×= (1 − DD/DD_max). Jiang & Liang (2017), arXiv:1706.10059 — DDPG portfolio
  with MDD reward penalty (ADR-0002 confines DRL to the optional sizing meta-layer).
- arXiv:2608.01494, "Conformal Kelly: When Marginal Coverage Transfers and the Economics Do Not"
  — conformal interval half-width as capped fractional-Kelly scale; pre-registered sealed-window
  log growth 7.0–8.5% < unlevered EW 9.5% (coverage 0.745 vs 0.75 transferred) → valid
  statistically, economics unproven; advisory only.
- Bailey & López de Prado (2014), "Pseudo-mathematics and financial charlatanism", *Notices AMS*
  61(5) / SSRN 2308659; SSRN 2507040 — MinTRL = 1 + [1 − γ₃·SR + ((γ₄−1)/4)·SR²]·(z/(SR−SR*))²;
  ≈296 daily observations for SR=2.0 vs 0 at 95% → with n_PM≈30 autocorrelated outcomes the
  expectancy CI cannot clear 0 (supports the v4 INSUFFICIENT reading).
- Lucca & Moench (2015), "The Pre-FOMC Announcement Drift", *J. Finance* 70(1):157–182 (NY Fed
  sr512) — S&P 500 **+49 bps** avg excess return in the 24h pre-FOMC (1994–2011), a large share
  of the annual equity premium; vol/volume suppressed into the 14:00 print, sharp jump at the
  release, unique to FOMC. "The disappearing pre-FOMC announcement drift" (2020, PMC7525326) —
  drift weakened post-2015.
- Cieslak & Schrimpf (2019), "Non-monetary news in central bank communication", RFS / BIS WP 761 —
  non-monetary "Fed information effect" ≈ 40% of announcement-day stock-bond comovement.
- Kuttner (2001), "Monetary policy surprises and interest rates", *J. Monetary Economics*
  47(3):523–544 — 25bp target surprise → immediate short-end rate reaction (fed funds futures).
- Saporosz, SSRN 4131740 — ~60% of post-FOMC announcement returns reversed within the FOMC
  cycle; post-announcement volume surge (FOMC-window chop/reversal).
- Andersen/Bollerslev/Diebold and Ederington & Lee event studies — most price adjustment to
  CPI/NFP within the first 30 min; vol + volume jump, liquidity withdrawal; ECB WP 1901 — price
  drift begins ~30 min before releases.
- Coval & Shumway (2005), *J. Finance* (CBOT floor-trader study) — after a losing morning,
  probability of above-average afternoon risk-taking **31.2% vs 27.0%** after gains
  (loss-induced risk escalation → cooldown rationale).
- GDELT 2.0 — events/GKG updated every 15 min from Feb 2015→present; BigQuery public dataset
  `gdelt-bq.gdeltv2.gkg`/`.events` (date-partitioned; first 1 TiB/mo free, then $6.25/TiB);
  DOC 2.0 API free/no-key but last ~3 months only; GKG V2Themes incl. ECON_*, V2Tone.
- Consensus calendars (free, cover 2021–23): Kaggle `randelltsen` Forex-Factory dataset (to
  2024-08); HF `Ehsanrs2/Forex_Factory_Calendar` (2007–2025); GitHub `ehsanrs2/forexfactory-scraper`;
  `financecalendar.com` free API (2013–2026).
- FinBERT: `ProsusAI/finbert` weights **CC BY-NC-SA 4.0** (non-commercial); `yiyanghkust/finbert-tone`
  **Apache-2.0**. Modal GPU list prices (repo `modal_app/app.py:183`; market ~$0.74–0.80/h L4
  on-demand Dec 2026): T4 $0.54/h → 1.85M-headline FinBERT batch ≈ $0.30–0.80.

*Date: 2026-12-19 (UTC). Author: W44 research agent, branch `feat/w44-sizing-risk-news`.
Docs-only change: this file only; no src/scripts/modal_app/evals changes, no ADR filed yet
(ADR-0017 v5-sized-profile is a proposed draft, row 5 of §4).*
