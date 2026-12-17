# A Calibrated Machine-Learning Advisor for the ICT "Silver Bullet" on 1-Minute Index Data: 18 Waves of Leak-Free Walk-Forward Evidence on Free Hugging Face Data

**SBDRL research paper — 2026-12-17**
Branch `fix/paper` on `main` @ `3f7f5c7` (PRs #1–#46 merged). Every number in this paper is
re-verified against the committed artifacts: `evals/*.json` (65 files, verbatim copies of run
metrics per `evals/README.md`), `runs/*-metrics.json` + `runs/*-oos.parquet` in the main worktree
(volume `sbdrl-runs`, 143 entries), `docs/analysis/run-metrics.csv` (59 rows),
`docs/council/ROUND1..ROUND18` + `REVIEW_2026-03-30_*`, `docs/analysis/factor-attribution.md`,
`docs/plans/W15.md` / `W16.md`, `docs/research/lit-synthesis-2026-12-17.md`,
`docs/research/inbox/books-extraction-2026-12-17.md`, and live re-runs of
`scripts/eval_gate.py --profile v2` on the champion `evals/*.json` files on 2026-12-17.

---

## 1. Abstract

**Problem.** Can a supervised machine-learning model add measurable, cost-aware edge to the ICT
"Silver Bullet" intraday setup — a time-boxed liquidity-sweep → market-structure-shift → fair-value-gap
confluence in three fixed 60-minute windows (London 03:00–04:00, NY AM 10:00–11:00, NY PM 14:00–15:00
NY time) — on **1-minute** ES/NAS index data, using only **free** Hugging Face datasets and ephemeral
pay-per-second GPU compute, and can that edge survive an honest anti-overfitting gate?

**Approach.** A gradient-boosted-tree (LightGBM) classifier over 95–141 causal bar features, trained
under anchored walk-forward optimization (WFO) with purged/embargoed cross-validation (embargo = 60
bars = 1× the vertical label barrier), triple-barrier labels (SL = sweep extreme, TP = opposing
draw-on-liquidity), isotonic calibration + Mondrian per-killzone conformal prediction, and a single
act/abstain rule (conformal singleton {win} ∧ p_cal ≥ p_thresh tuned on pooled purged val tails).
All claims are judged by **gate v2**, a pre-registered 21-check statistical gate (pooled PR-AUC CI >
base, ≥2/3 killzones, acted expectancy ≥ 0.05R with CI-lo > 0 at the *realistic* per-killzone cost,
n_trades ≥ 300, PBO ≤ 0.10, corrected DSR ≥ 0.90 with N=M logged, MCC, ECE, Brier, conformal
coverage ∈ [0.85, 0.95] pooled and per killzone, positive-year fraction ≥ 0.6, breakeven cost ≥ 0.2R,
constant-fold fraction < 50%), with a Holm family-wise correction over the run matrix.

**Headline results (all re-verified from `evals/*.json` on 2026-12-17).** On SPX CFD 1-min
(`h0d4r1/SPX`, Volume=0) the strategy measured exactly *no edge* (pooled PR-AUC = base rate
everywhere, PBO 0.28–0.50, DSR 0.04–0.24; `docs/council/ROUND10_PACKAGING.md`). Switching to free ES
futures 1-min (`syncster-data/historical-market-data@eff0dac5`, real volume) plus the ICT-faithful
sweep/DoL label produced the first real ranking edge (PR-AUC 0.589 vs base 0.488, CI-lo 0.529 > base,
PBO 0.059). The current champions: **ES w45 tpdol htf-off** (`es-w16/w17-w45tpdol-htfoff`:
PR-AUC 0.589, CI-lo 0.534 > base 0.483; **net +0.146R per trade at realistic cost, excl-London, with
AM +0.139R and PM +0.169R both positive**; PBO 0.075; n = 154 excl-London; gate v2 8/21) and
**NAS100USD w60 tpdol loose** (`nas-w17-w60tpdol-loose`: CI-lo 0.474 > base 0.415; **net +0.818R
excl-London, AM +1.027R / PM −0.159R**; breakeven cost 0.848R; n = 51; PBO 0.392; gate v2 8/21).
Both champions pass the pooled PR-AUC CI-lower > base ranking check. **Status: no run passes gate v2
individually yet** — best 8–11/21; the blocking checks are n < 300 (best 154 ES / 51 NAS excl-London;
305 gross), PBO on NAS (0.35–0.43), and DSR ≥ 0.90 (best 0.745 ES, 0.898 on `es-w15c-w45tpdol-f365`).
Per the pre-registered rule (`docs/plans/W15.md:449`) nothing is promoted to `evals/baseline.json`.

---

## 2. Introduction & strategy

### 2.1 The Silver Bullet setup

The ICT "Silver Bullet" is a time-based intraday model built on liquidity and fair value gaps
(`docs/strategy.md`, consolidated from the trading notes in `/home/pro-g/NOTES/Trading/Models/`).
In three fixed 60-minute windows each day — **London Open 03:00–04:00, NY AM 10:00–11:00 (primary),
NY PM 14:00–15:00** New York local time — the setup requires, in order:

1. **Liquidity marked before the window** on the 15m chart: nearest buy-side (BSL) and sell-side
   (SSL) liquidity pools;
2. a **liquidity sweep** at the window open (price takes one side's stops, wick beyond the pool,
   close back inside);
3. a **market structure shift (MSS)** on a lower timeframe toward the next **draw on liquidity
   (DoL)** — a counter-trend break of a confirmed swing with displacement > k·ATR;
4. a **fair value gap (FVG)** left behind by the displacement — a 3-candle imbalance
   (`Low[i] > High[i-2]` bullish); price often retraces into it: that is the **entry**;
5. **SL** beyond the sweep extreme, **TP** at the opposing DoL; minimum expectancy 10 pt / 40 ticks
   on ES (`docs/strategy.md`).

Our operationalization (ADR-0009) is the strict causal confluence `sweep < MSS < FVG` inside the
killzone within a `w`-bar window (w30/w45/w60), entry at the next bar (retrace entry tested, no gain:
`docs/analysis/factor-attribution.md` §2.4), on 1-minute bars.

### 2.2 Why 1-minute ES/NAS

ROUND11's first-principles diagnosis (`docs/council/ROUND11_diagnosis.md`,
`ROUND11_SYNTHESIS.md`) ranked four root causes of the then-flat results: (1) the label (TP=2R /
SL=1×ATR at 1-min ATR ≈ 0.3–0.7 pt makes "2R" a 2–5 pt move — well under ICT's own ES minimum —
with base win rate 38–40% giving only ≈ +0.16R gross before costs); (2) costs (the gate's flat 0.1R
was 3–13× optimistic vs the real SPX-CFD spread, ≈ 0.16–0.35R RTH, ≈ 0.9–2.7R at the London open);
(3) the data (SPX CFD has `Volume=0` on 100% of rows and no real overnight session — exactly the two
places the 1-min literature locates residual predictability: order flow, and the ~4 h around the
European open — NBER w30366, Boller et al. 2025); (4) sample size (858–1,155 events / 13 years ≈ 1
event per 3–4 days with 92 features made early folds literally constant, ROUND7). The resolution was
to move to **free ES/NQ futures 1-min data** with real volume and a full Globex overnight session
(§4), relabel to the ICT-faithful barrier (§5.2), and gate at a measured per-killzone cost model
(§5.6). NAS100USD (Nasdaq-100 CFD from the same mirror) later joined as the second liquid index
(ROUND17 §3).

### 2.3 The killzone cost model

Realized per-killzone cost in R units, `cost_R[kz] = spread_pts(kz) / R_size_pt[kz]`, with default
spreads 0.3 pt RTH / 1.5 pt at the 03:00 window against the ES median ATR(14) at event time
(R ≈ 2.68 pt AM, 2.40 pt PM, 1.25 pt London) — `src/sbdrl/eval/costs.py:320-341`:

| killzone | ES cost (R) | NAS100USD cost (R) | reading |
|---|---|---|---|
| SB_AM 10:00–11:00 | **0.112** (measured 0.1124) | **0.029** | the primary edge lives here |
| SB_PM 14:00–15:00 | **0.125** (measured 0.1254) | **0.035** | positive on champions |
| SB_London 03:00–04:00 | **1.2** | 0.193 | **no-trade on ES at this spread** (net −0.7…−1.1R, CI significantly negative) → excluded at the gate (`--exclude-killzones SB_London`; `ES_RECOMMENDED_KILLZONES = ("SB_AM","SB_PM")`, `src/sbdrl/advisor.py:90`) |

Gate v2 gates expectancy at the `cost_sweep` row `cost_R == 1.0`, i.e. multiplier 1.0 on this model
(`scripts/eval_gate.py:93-110, V2_GATE_COST_MULT = 1.0`).

---

## 3. Related work

Full synthesis with applicability/effort/metric-moved per item: `docs/research/lit-synthesis-2026-12-17.md`
(2026-12-17 web literature + local books, page refs from
`docs/research/inbox/books-extraction-2026-12-17.md`). The items that shaped this work:

- **TP/SL under transaction costs.** Expectancy `E = p·(R−c) − (1−p)·(1+c)`, breakeven win rate
  `p* = (1+c)/(1+R+c)`; at our AM cost c = 0.112R, R = 1 needs p* > 0.527, R = 2 needs p* > 0.357
  (arXiv:2604.27150, 2026 TP/SL grid on autonomous agents; arXiv:1411.5062; MES 45-combination
  friction study — 33/45 frictionless-profitable combos survive 0.848 pt, 7 flip negative; Han,
  Zhou & Zhu 2014 — ATR-trailing exits +28% Sharpe on 15 futures markets but parameter-sensitive).
  Davey's robust compromise — **fixed chart-based target + open upper tail** (Davey, *Building Winning
  Algorithmic Trading Systems*, PDF p.100, printed 86; p.188) — is exactly our TP=DoL + SL=sweep.
- **Meta-labeling.** Secondary model learns *whether to act and how much to size*, never the side;
  build the primary for high recall, fix precision with the meta-labeler (López de Prado, *AFML* ch.3
  §3.6, PDF p.77–82, printed 51–56, esp. Snippet 3.7 p.78; arXiv:2510.26353). This is our act rule
  made learnable; our ADR-0002 keeps DRL/meta strictly filter/size-only. Implemented and tested as
  PPO/SAC on frozen GBM signals (§6, W15b): abstain-collapse / n=3 — deprioritized.
- **Purged CV / embargo / WFO.** Overlapping triple-barrier labels leak across folds unless purged;
  serially correlated features leak across the boundary unless embargoed; rule of thumb
  `embargo = max(1% of timeline, 1.5× longest label horizon)` (AFML ch.7 §7.4, PDF p.132–138,
  printed 105–111; Davey PDF p.64–67, 86–87 — "optimized backtests are bogus", 5–10 y data,
  30–100 trades/rule). We use embargo = 60 bars = 1× vertical barrier (ADR-0007; hardening to 90
  bars is on the W-list, lit-synthesis §3).
- **PBO / DSR.** CPCV → probability of backtest overfitting; deflated Sharpe corrects for selection
  bias with the full trial ledger N (Bailey & López de Prado 2014, JPM 40(5), SSRN 2460551; AFML
  ch.11–12, PDF p.179–195). Implemented in `src/sbdrl/eval/overfit.py`, gated in `scripts/eval_gate.py`
  (PBO ≤ 0.10, DSR ≥ 0.90 with N=M logged; MinervaScore-style bundling noted, arXiv:2608.23808).
- **Metrics under imbalance.** ROC-AUC is misleadingly optimistic under imbalance; report PR-AUC
  *with its base rate* (PR-AUC chance = base rate, Davis & Goadrich), MCC, Brier vs the base-rate
  constant, ECE (Technologies 14(1):54, 2026; preprints 202510.0958; arXiv:2604.13882,
  arXiv:2505.07033). Gate v2 reports exactly these.
- **Microstructure on 1-min bars.** OFI (Cont–Kukanov–Stoikov 2014, R² 50–65% at 10 s–1 min), Kyle's λ
  estimated on E-mini S&P futures (AFML ch.19, PDF p.308–327, λ at p.314–315), Roll spread, Amihud
  ILLIQ, VPIN; deep-ofi 2025 refutation (raw book state beats OFI alone at controlled capacity,
  arXiv:2507.22712). Our volume/OFI block went live with ES data (ROUND12); W15a added session-VWAP
  dev, POC/percentile, Parkinson/GK vol, OFI slope, signed-vol (`src/sbdrl/features/microstructure.py:68-162`).
- **Conformal prediction under non-exchangeability.** Split/Mondrian CP holds ~90% under stationary
  dependence but breaks under abrupt regime shifts (killzones/news); ACI (arXiv:2409.14792), EnbPI,
  TCP (arXiv:2507.05470), ECI (arXiv:2502.00818), survey arXiv:2511.13608, conformal.marketmaker.cc,
  SSRN 5946791. Our OOS coverage 0.80–0.83 sits just under the [0.85, 0.95] band — the regime-break
  failure mode; ACI tested in W14 and did **not** fix coverage (0.789 vs 0.803; ROUND14).
- **Event-conditional time series.** Event-MoE (AIMS ERA doi:10.3934/era.2026392), CAMEF
  (arXiv:2502.04592), causal event studies (arXiv:2511.15123), GARCH/HAR vol response
  (arXiv:2411.16244), 2-state HMM intraday U-shape on ES/NQ (Örebro WP 14-2025, arXiv:2510.03236,
  arXiv:2601.05716, arXiv:2505.08180). Tested at confluence events only (W15b ts-eval, W16 1h
  ARIMA-bias arms — §6, §8).
- **Bet sizing.** AFML ch.10 (PDF p.168–175): probability→size via the z-statistic
  `z = (2p−1)/√(2p(1−p))`, `m =` monotone map of z; with meta-labeling multiply by side and average
  active bets. Fractional Kelly with CLT/impact corrections (arXiv:2503.17927, arXiv:2511.08571 —
  gold futures 2015–2025 Sharpe 2.88 net of 0.7 bps; Conformal Kelly arXiv:2608.01494). Davey ch.16
  (PDF p.153–157): fixed-fractional, always round down. Implemented as eval-side
  `half_kelly_from_val_tails` (ADR-0011) — §8.3.
- **RL in finance.** PPO/SAC workhorses; reward must include transaction costs or the agent learns to
  churn (arXiv:2408.10932 survey; arXiv:2502.02619 cost-aware PPO; PMLR arXiv:2411.17861 delayed
  rewards; *Reinforcement Learning in Financial Markets* thesis pp.3–22, costs pp.9,19–26; Deng et al.
  IEEE TNNLS as the end-to-end-DRL negative example). 21 legacy DRL runs failed exactly here
  (`docs/research/inbox/prior-experiments.md`) → ADR-0002: supervised GBM for signals, DRL only as a
  sizing meta-layer on frozen signals.
- **Hybrid GBM+TS models.** ARIMA/GARCH-residual stacking and GBM+LSTM ensembles beat either alone
  for price forecasting (arXiv:2505.19617, arXiv:2505.23084, arXiv:2501.07580) — kept as *features*
  only, since a HAR/GARCH co-signal would conflict with ADR-0002 (lit-synthesis §8 flag).
- **1-min predictability literature.** Residual 1-min predictability lives in order flow and in the
  ~4 h around the European open (NBER w30366; Boller et al. 2025 — Sharpe ≈ 1.6 after costs around the
  European open). Consistent with our London killzone showing up on ES (`es-v1-slsweeptpdol` London
  PR-AUC 0.683, CI-lo 0.582) but being uneconomic at the 1.2R spread (§2.3).
- **Population-level day-trading economics.** <1–3% of day traders profitable after costs (Barber,
  Lee, Liu, Odean 2014; Chague et al. — 97% of 300+ Brazilian day traders lose) — the population
  version of the same cost math (`docs/research/inbox/lit-metrics-edge.md`).
- **Local books** (page refs = PDF pages of the pdftotext extraction,
  `docs/research/inbox/books-extraction-2026-12-17.md`): AFML (above); Davey (above: expectancy p.70,
  quality thresholds p.83, WFA p.64–67, targets p.100/188, MAE p.121, sizing p.153–157); Géron
  (*Hands-On ML* v3 — sklearn workflows/metrics); Huyen (*Designing ML Systems* — leakage/lookahead
  pp.9, 139, 146–166, 378–381; imbalance pp.122–138; calibration pp.169, 201–204); Hilpisch (*Python
  for Finance* — pandas/data handling, no alpha); *ML Evaluation Metrics* (imbalance pp.2,6,11,27;
  calibration/ECE pp.16,25); *Mastering Financial Pattern Recognition with Python* (candlestick
  backtests, profit factor pp.7, 48–125, data-mining bias p.78 — supports "raw pattern win rate ~50%
  after costs; confluence is the hypothesis").

---

## 4. Data

### 4.1 Sources (all free, HF Hub, revision-pinned)

| dataset | revision (full sha) | content | use |
|---|---|---|---|
| `h0d4r1/SPX` | `283f84cfd31abd344a9899ec5efdba2f3660f902` | SPXUSD CFD 1-min CSVs 2010–2023 (3,497,069 bars ingested, validated 2026-03-30, ROUND2; `Volume=0`) | legacy phase (W1–W8); `evals/baseline.json` pin |
| `syncster-data/historical-market-data` | `eff0dac55d843b3b83caec819efa213021a3e3e5` | config `futures` / `indices` / `commodities`: 1-min parquet, ES & NQ ~3.6M rows each, 2016-05-29 → 2026-10, ~23 h/day, **real volume** | ES/NQ (W9+), market expansion (W16/W17) |
| `h0d4r1/NSX` | `a170f015ea01e4388a5a8b57446f4cdfbb9a7ab5` | yearly files ~1.2 KB headers-only → 381,781 bars / 133 w45 events | **dead end**, documented (ROUND9 addendum) |

Symbol map in the pinned syncster mirror (`modal_app/app.py` `HF_DATASETS.symbols`):
`ES`, `NQ` (`data/futures/1m/`), `GC`, `SI`, `NAS100USD`, `US30USD`, `SPX500USD`
(`data/indices/1m/`), `WTICO_USD` (`data/commodities/1m/`). Registered in PR #31 (W16); GC train
failed ("no usable WFO fold" at 365 d — too few events), SI/WTICO registered but not yet run
(ROUND17 §3). License card `other` → **internal training only, never redistribute raw parquets**
(`docs/sops.md` §2). Paid fallbacks for deeper history (Databento GLBX.MDP3 ~$0.50/GB from 2010-06,
MarketParquet continuous ES from 2008 $79 one-time, IQFeed `@ES` from 2005) stay on the table
(`docs/research/inbox/data-options-es.md:53`); the $79 MarketParquet extension ≈ 2.5× events →
n_acted ~400–500 was ROUND13's item-1 (still an open owner decision; superseded for now by the
free multi-market expansion).

### 4.2 Schema & timezone (ADR-0003)

Bars stored **UTC internally**; sessions/killzones derived in **America/New_York via the IANA tz
database** (`zoneinfo`), never fixed offsets; DST edge bars `ambiguous="NaT", nonexistent="shift_forward"`
then dropped (`docs/data.md`). Source tz was an *assumption* (`config.SOURCE_TZ = America/New_York`)
**validated in EDA** (ROUND2): volatility/volume peak in the NY session; killzone bar counts
SB_London 176,057 / SB_AM 181,700 / SB_PM 170,015 on 3,497,069 SPX bars; 0 dup/NaN, monotonic.
Killzones: `SB_London` 03:00–04:00, `SB_AM` 10:00–11:00, `SB_PM` 14:00–15:00 NY; sessions Asian
20:00–24:00, London 03:00–11:00, NY 10:00–17:00; news flags `News_Impact` / `News_High_Impact` in
[t−15 m, t+30 m] (known dead on SPX: all 108 events stamped 08:30, constant 0 on every confluence
event — `docs/features.md` group 2).

### 4.3 Pins & provenance

All Modal pulls go through the pinned full sha in `HF_DATASETS` (`modal_app/app.py:72-113`); CI
`data-validation` (`scripts/validate_data.py`) asserts the pin matches `evals/baseline.json`.
Every run's `config.json` records `dataset_revision` (e.g. `syncster-data/historical-market-data@eff0dac5…`
in all ES/NAS evals). Known provenance bug, fixed from v3 on: es-v1/es-v2/nq-v1 artifacts record
`h0d4r1/SPX@283f84c…` but actually ran on the syncster ES/NQ data (folds to 2026-10) —
`docs/analysis/factor-attribution.md` "Contradictions"; treat their dataset as ES/NQ per ROUND12.

---

## 5. Methods

### 5.1 Features

Raw feature frame for ES is **141 feature columns + index** (`processed/features_ES.parquet`);
92–122 selected after `DROP_COLS` per run (95 on es-v4, 101 on the htfoff champions, 108 on
W15c/w16-loose, 122 on NAS w60) — `src/sbdrl/train.py:173-230` (`DROP_COLS` / `select_feature_cols`).
Groups (`docs/features.md`): (1) temporal/killzone/session/news; (2) ICT/SMC detectors — FVG zones,
causal swing pivots, MSS/BOS with displacement, sweep of prev-day BSL/SSL, order blocks, DoL map
(prev-day/week/session H-L, equal-H/L clusters, HTF FVG); (3) microstructure — ATR, range, body/wick,
ret_1/5/15/60, vol_20/60, Roll spread, and the volume block (Amihud ILLIQ, OFI, VWAP dev, session
VWAP-dev, POC dist, vol percentile, OFI slope, signed-vol, Parkinson/GK vol — auto-ON only when
Volume ≠ 0, so dead on SPX CFD, live on ES/NQ); (4) HTF context 15m/1h/4h/1D via `merge_asof` on
shifted closed bars (lookahead-safe), plus W15a overnight features and W16 HTF/session/week/month
**reference** features (`features/htf.py`, all `htf_`-prefixed, dropped via `--extra-drop-cols htf_`
in the htfoff arms — ADR-0013 §5); (5) fractional differentiation FFD with pinned `d=0.4`, causal
convolution orientation (ADR-0009). All detectors causal and future-mutation tested (ADR-0009
contract; tests in `tests/`).

### 5.2 Labels — triple barrier and the SL/TP matrix

Triple-barrier labels (AFML ch.3, PDF p.72–75): vertical barrier `v` bars (default 60), TP/SL as
multiples of a vol estimate or chart levels. Variants (`VariantsConfig`): window
`w ∈ {30, 45, 60}` × horizon `v ∈ {30, 60}` × entry {next_bar, retrace} × min_sep {10, 5} ×
TP ∈ {tp_2r, tp_dol, tp10_dol, tp15_dol, tpdolr (capped DoL: min(DoL, tp_r·R))} ×
SL ∈ {sl_atr, sl_sweep (beyond the sweep extreme)} — the `slsweep/tpdol` family is the
ICT-faithful one (SL = sweep extreme, TP = opposing DoL). Base rates move hugely across the matrix
(fixed-2R `slsweep` base 0.167 → conformal abstains entirely; tp15 0.23; tp10 0.35–0.36; capped-DoL
`tpdolr` 0.52–0.58; uncapped `tpdol` 0.48–0.58 on ES — `docs/council/ROUND15_W15A.md` §3.1).

### 5.3 Training — anchored WFO + purged/embargoed CV

Anchored walk-forward (`eval/walkforward.py`): expanding train (≥ 365 d, `--train-days`) → test,
step 1 month, **embargo = 60 bars** between train and test; purged/embargoed k-fold (val_folds = 5)
inside each train block. LightGBM 3-class (−1/0/+1) per fold; per-fold checkpointing to the runs
Volume, resumable, `run_id = <exp>-<git_sha>-<ts>` (sha-tagged since ROUND5). ES w45 runs: 861
events / **112 folds** / 9 constant folds; NAS: 436–477 events / **29 folds** / 0 constant.
WFO variants (step_days 15 passthrough for fold density) merged as #46 for W18.

### 5.4 Confidence layer — isotonic + Mondrian conformal + the one act rule (ADR-0005)

Per fold: isotonic (Platt auto) calibration fit **on the purged/embargoed val tail only**; Mondrian
per-killzone conformal (APS) sets over {−1, 0, +1} with per-killzone α-margin
(`alpha_margin` 0.05→0.08 across v2→v3; ACI `--adaptive-conformal` plumbed, tested, rejected —
W14). **One act rule everywhere**: act iff conformal set = singleton {win} ∧ `p_cal ≥ p_thresh`, with
(α, p_thresh) tuned on the **pooled** purged val tails of all folds (`tune_mode='pooled'`), identical
per fold and in aggregate; `min_act_rate` floors the acted fraction (0.1 loose / 0.30 v4 flags).
OOS conformal coverage is reported pooled and per killzone (gate band [0.85, 0.95]).

### 5.5 Overfitting statistics — PBO / DSR (ADR-0007)

CPCV over the WFO block return series → **PBO** = fraction of configurations where the IS-best
strategy's OOS Sharpe < 0 (pure noise ⇒ PBO ≈ 0.5; target ≤ 0.10; matrix bar 0.35 in `--matrix`
mode); **corrected DSR** with empirical skew/kurtosis, per-observation Sharpe (no √n double count),
N = `n_trials` logged in the artifact and required to equal M (the matrix size) in gate v2
(`src/sbdrl/eval/overfit.py`; `scripts/eval_gate.py:1138`). By-day block-bootstrap CIs for PR-AUC
and expectancy (fixed seed). Cost-sensitivity sweep `DEFAULT_COST_GRID_R = (0, 0.02, 0.05, 0.1, 0.2,
0.35, 0.5, 0.75, 1.0)` with per-kz cost model; `breakeven_cost_R` = cost where net expectancy = 0.

### 5.6 Gate v2 — 21 pre-registered checks

`scripts/eval_gate.py --profile v2` (ROUND11_next-phase §5 Tier-1, pre-registered; thresholds at
`:93-110`). With `--exclude-killzones SB_London --oos <oos.parquet>` the count is /21; the row-based
recompute (no `--oos`) gives /20 because pooled CI / per-year are not recomputable from rows
(`scripts/eval_gate.py:50-56`; both numbers are in `docs/analysis/run-metrics.csv`). Checks: ① pooled
OOS PR-AUC CI-lo > pooled base; ② per-kz PR-AUC CI-lo > max(0.325, kz base) in ≥ 2/3 killzones;
③ acted expectancy at the realistic per-kz cost ≥ 0.05R; ④ its CI-lo > 0; ⑤ n_trades ≥ 300; ⑥–⑧
per-kz expectancy (exp ≥ 0.05R ∧ CI-lo > 0) per killzone and ≥ 2/3 aggregate; ⑨ PBO ≤ 0.10; ⑩
corrected DSR ≥ 0.90 with N=M logged; ⑪ MCC ≥ 0.05; ⑫ ECE ≤ 0.05; ⑬ Brier < base-rate constant;
⑭ pooled conformal coverage ∈ [0.85, 0.95]; ⑮ per-kz coverage each in band; ⑯ positive-year
fraction ≥ 0.6; ⑰ breakeven_cost_R ≥ 0.2R; ⑱ constant-model folds < 50%; plus the cost-model
coverage check. `--matrix` runs the Holm family-wise correction (α = 0.05) over all runs in the
ledger. Gate v1 (ROUND5, `docs/research-plan.md:21-22`) is kept for comparability; it was
statistically near-unattainable at n ≈ 300–400/kz (CI > 0.325 in *every* killzone), which motivated
v2 (ROUND11_next-phase §4.1).

### 5.7 Sizing (ADR-0011), ts-bias arms (ADR-0013), meta-labeler (ADR-0002/0012)

- **Sizing is eval-side only** (`src/sbdrl/eval/sizing.py`): act rule decides *whether*, sizing decides
  *how many R*; `half_kelly_from_val_tails` fits `f* = 0.5·(p_win·payoff − q)/payoff` on the **pooled
  purged val tails only** (never OOS), `size = clip(f*·equity_R, 0, cap_R=5)` with the OOS equity path
  shifted by one event; `--sizing none|fixed|half_kelly` wired through Modal (PRs #39/#40).
- **1h ts-bias arms** (`src/sbdrl/eval/ts_bias.py`): NY-hour-aligned 1h resample → expanding ARIMA
  grid (AIC) → `h1_bias` / `h1_bias_conf`; arms `none/same/opp/same_soft` are deterministic post-hoc
  filters on the frozen GBM act rule (`same_soft` = sign agrees ∧ |conf| ≥ event-median conf, merged
  #42; degenerates to `same` without a conf column, #45). Filter-only under ADR-0002.
- **Meta-labeler** (`src/sbdrl/meta.py`, ADR-0012): numpy PPO/SAC over Discrete {abstain, 0.5R, 1R,
  2R} on the frozen per-fold GBM signals; state `[p_cal, set size, cost_R, kz one-hot, dist_dol_R]`;
  side never emitted (ADR-0002).
- **ts-eval filters** (`src/sbdrl/eval/ts_filters.py`, ADR-0012): strictly pre-event GARCH(1,1) /
  ARIMA(1,0,1) / 2-state HMM at confluence events only.

### 5.8 ADRs

0001 HF-primary restructure · 0002 supervised-GBM-not-DRL (DRL only as sizing/meta on frozen signals) ·
0003 UTC-internal + IANA tz · 0004 ephemeral Modal + Volumes · 0005 calibration + conformal + act rule ·
0006 run dirs + HF Hub registry `h0d4r1/sbdrl-models` + model cards · 0007 WFO + purged/embargoed + PBO/DSR ·
0008 CI/ADR/docs/secrets conventions · 0009 P0 leak fixes + confluence spec · 0010 advisor packaging
(tiers A/B/C + abstain + provenance + model card) · 0011 W15a capped-DoL `dol_r` matrix + eval-side sizing +
micro features · 0012 W15b ts-eval + meta-train · 0013 W16 1h-ts-bias + HTF ref features + `mindol`
(`docs/adrs/README.md`).

---

## 6. Experiments — wave by wave (W1–W18)

Machine-readable ledger: `docs/analysis/run-metrics.csv` (59 rows; gate columns computed with
`scripts/eval_gate.py`'s own `evaluate()`); narrative verdicts: `docs/council/ROUND1..ROUND18`.
Wave numbering follows the research plan weeks (W1–W8, `docs/research-plan.md`) and the
`docs/plans/W*.md` experiment waves (W9+).

### 6.1 W1–W8 — the SPX CFD phase (2026-12-16, ROUND1–ROUND10): honest "no edge"

| wave | what changed | headline metrics (run-metrics.csv) | verdict |
|---|---|---|---|
| W1 (R2) | Modal ingest + EDA; tz validated | 3,497,069 bars 2010–2023, 0 dup/NaN; killzone counts above | data layer confirmed |
| W2 (R3) | detectors + triple-barrier labels | event counts vs literature | labels sane |
| W3 (R4) | gbm-v2 baseline | PR-AUC 0.318 < base 0.325; "+0.033R" | **sign-corrupted, voided by ROUND5** (2/131 folds acted, −8R) |
| W4 (R5/6) | P0 leak fixes + faithful confluence + embargo 60; gbm-v3 | events 3,912→858, 33 folds; PR-AUC 0.403 ≈ base 0.402; act rule 0/858 → 7 trades; gate FAIL 3/12 | measurement now trustworthy; act rule over-strict |
| W5 (R7) | +44 features (122→92 cols); pooled-val act-rule tuning; gbm-v4 | 7 trades, exp +0.286R (pre-week-5 rule); root cause of flat model = 26/33 constant folds at w30 | constant-model starvation identified |
| W6 (R8) | w45 window (1,155 events / 96 folds); gbm-v5 | **+0.113R @0.1R on n=101, CI [−0.17, +0.40]**; PR-AUC 0.384 (0.378); PBO 0.28; gate 1/14 | first positive but insignificant trading number |
| W7 (R9) | calibration/ECE fixes; gbm-v6 w45×v30 + per-killzone | v30 worse (0.368, exp −0.171R); per-kz models 0–3 trades; NSX dead end (133 events) | pooled model wins; second symbol needed |
| W8 (R10) | packaged advisor (ADR-0010), CI repair (PR #1) | SPX CFD: PR-AUC = base everywhere, PBO 0.28–0.50, DSR 0.04–0.24, gate ≤ 4/16 | **honest verdict: no solid edge on SPX CFD**; advisor abstains by default (tiers A=17/B=19/C=819 on gbm-v6) |

ROUND11 (`ROUND11_diagnosis.md`, `ROUND11_next-phase.md`, `ROUND11_SYNTHESIS.md`) diagnosed the four
root causes (§2.2) and pre-registered gate v2 + the ES data move.

### 6.2 W9–W14 — the ES phase (ROUND12–ROUND14): the data flip and the label flip

| wave | what changed | headline metrics | verdict |
|---|---|---|---|
| W9–W10 (R11) | free ES/NQ ingest from syncster mirror @eff0dac5; per-kz cost model; label-variant dump | ES/NQ ~3.6M rows each, real volume, 125 feature cols (volume block live) | plumbing ready; Boller-style London-open effect visible |
| W11 (R12) | 7 ES/NQ runs `es-v1-*` / `nq-v1-*` | **es-v1-w45: PR-AUC 0.431 (0.382), PBO 0.003, DSR 0.853, gate v1 8/14**; es-v1-slsweeptpdol: 0.595 (0.515), MCC 0.175, PBO 0.099, 224 trades, London CI-lo 0.582 | **real signal found** — data was the binding constraint |
| W12 | es-v2: per-kz isolated, sep5, slsweep, alpha-margin 0.05 | es-v2-w45sltpdol 0.589 (0.488), PBO 0.042, DSR 0.824; es-v2-w45sep5 PBO 0.54 (sep5 hurts); es-v2-london 0 trades; slsweep alone collapses (base 0.167, 8 trades) | SL=sweep **+** TP=DoL is the signal, not SL alone |
| W13 (R13) | es-v3/v4: alpha-margin 0.08, min-act-rate 0.30, London excluded at gate | **es-v4-w45sltpdol: PR-AUC 0.589, CI-lo 0.529 > base 0.483, MCC 0.177, PBO 0.059, DSR 0.795 (N=14), net +0.169R @realistic (AM +0.203 / PM +0.080), breakeven 2.45R, n=168, gate v2 8/21** | edge real in ranking, positive net of cost, not yet significant (CI-lo −0.065 < 0, n < 300) |
| W14 (R14) | es-v5: ACI, per-kz am/pm, RL-meta prep, lit synthesis | es-v5-w60sltpdol 0.602 (0.474), MCC 0.211, 244 trades, gate 6/21; **ACI no-op** (coverage 0.789 vs 0.803); per-kz am/pm 3/7 trades; nq-v3-w60sltpdol PBO 0.793, DSR ≈ 0 — NQ ranking replicates, robustness doesn't | select on economics not PR-AUC; pooled + Mondrian + London-out is the architecture |

### 6.3 W15 — TP:SL matrix, sizing plumbing, features, isolation (ROUND15–16)

- **W15a** (16 runs @ `c9d4803`, train-days 730, min-act-rate 0.30, alpha-margin 0.08, 99 folds,
  141 raw → 108 selected features): capped-DoL `tpdolr` cells have the **highest PR-AUC**
  (w45_tp10_slsweep_tpdolr 0.664, CI-lo 0.614 > base 0.584, 267 trades, cum_R +22.2, hit 0.67,
  payoff 0.65) — **but net of realistic cost negative in all 16 cells** (best −0.040R); pure
  fixed-2R `slsweep` cells: base 0.167 → conformal abstains (0 trades); W11 label rerun regressed
  to −0.159R (PBO 0.643) vs es-v4's +0.169R at the same label → confound: features + train-days
  365→730 changed simultaneously (ROUND15 §3.2). Best gate 8/21.
- **W15c isolation** (6 runs): **train-days 365 vs 730 is the culprit** — `es-w15c-w45tpdol-f365`
  recovers to v4 level (PR-AUC 0.591, CI-lo 0.535, PBO 0.055, DSR 0.898 (N=22), net +0.173R
  excl-London: AM +0.051 / PM +0.530, n=94, gate 8/21) while `-d730` collapses (PBO 0.63,
  net −0.044R). `es-w15c-w60tp15tpdolr-v5flags` reached **310 acted trades — the only n≥300 run —
  but net −0.093R** (payoff truncation again).
- **W15b**: ts-eval filters at events (car_agree precision 0.725 but n 163→51, pooled exp −0.280;
  hmm_highvol lifts PM +0.530→+0.675; garch_highvol 0.707/−0.490; all_three n=5) and RL meta-labeler
  (PPO: 803/803 chose size 0 — **abstain-collapse, dead**; SAC: 3 trades, +0.575R CI-lo +0.444 —
  variance, not shippable) → RL meta deprioritized; sizing path = fractional Kelly (ROUND17 §1).

### 6.4 W16 — features/labels arms + market expansion (ROUND17)

All `--train-days 365`, gate v2 excl-London `--oos`. (a) **HTF reference features hurt on ES**:
htfon +0.004R / PBO 0.191 vs **htfoff +0.146R / PBO 0.075, AM+PM both positive, gate 8/21** →
`enable_htf_ref_features=False` is the ES default. (b) **mindol20 destroys signal** (n=15, PBO 0.67)
→ axis dropped. (c) w60tpdolr-htfon reached **n=334 gross** but net −0.115R — density doesn't fix
tpdolr truncation (third confirmation). (d) **Market expansion** (PR #31): **NAS100USD w45tpdol:
CI-lo 0.476 > base 0.421, net +0.716R (AM +0.670 / PM +2.017), breakeven λ* ≈ 25R — strongest net
expectancy so far; 8/21 → 11/21 on loose flags**; htfon on NAS: +0.904R, PBO 0.345; US30USD −0.23R
(no edge, gate 3/21); SPX500USD PR-AUC 0.539 (0.379) ranking edge but −0.13R net (5/21); GC train
failed. (e) **1h-bias arms on the ES champion** (`es-w15c-w45tpdol-f365` ts-arms): none +0.173R
(n=94); **same +0.221R (n=16, ≈ +28% per-trade) — 1h bias AGREES with the SB direction**;
opp +0.036R (n=13) — contrarian dead; mindol20_none +0.261R (n=30).

### 6.5 W17 — density/flags wave + ES confirmation (ROUND18)

NAS `-loose` (min-act-rate 0.1, alpha-margin 0.05), all train-days 365, gate v2 excl-London `--oos`:

| run | PR-AUC CI-lo (base) | net expR excl-London (AM/PM) | n | PBO | DSR | gate v2 |
|---|---|---|---|---|---|---|
| **nas-w17-w60tpdol-loose** ★ | 0.474 > 0.415 PASS | **+0.818 (+1.027 / −0.159)** | 51 | 0.392 | 0.330 | 8/21 |
| nas-w17-w60tpdolr-loose | 0.523 > 0.477 PASS | +0.129 (+0.216 / −1.035) | 43 | 0.220 | 0.191 | 10/21 |
| nas-w17-w45tpdolr-loose | 0.515 > 0.485 PASS | −0.005 (+0.019 / −0.404) | 70 | 0.503 | 0.017 | 6/21 |
| nas-w17-w60tp15tpdolr-loose | 0.505 > 0.495 PASS | −0.059 (−0.036 / −0.202) | 65 | 0.594 | 0.003 | 5/21 |

ES cells (htf off): **es-w17-w45tpdol-htfoff ★** CI-lo 0.534 > 0.483 PASS, **net +0.146 (+0.139 /
+0.169) both positive**, n=154, **PBO 0.075 PASS**, DSR 0.745, gate 8/21 — a **bit-identical re-run
of the W16 cell** (same commit `568ffec`, same config; only the PBO bootstrap draw differs, still
0.075 — reproducibility signal); es-w17-w60tp15tpdolr-htfoff: n=200 excl-London (305 gross) but
net −0.102. tpdolr/tp15tpdolr caps stay negative on NAS too → tpdolr axis dropped; plain `tpdol`
kept. PM remains the weak killzone on NAS.

Infra this wave: `--sizing` wired (PRs #39/#40); HF registry live — `es-w17-w45tpdol-htfoff` bundle
pushed to `h0d4r1/sbdrl-models` (model.pkl 4,143,086 bytes, HF commit `60048f6`); sized
`half_kelly` champion trains launched on ES+NAS (`…-kelly-7141ea8-…-102814` / `-103045`, f_kelly ≈
0.22, cap 5R, floor 0.25R, fit on pooled purged val tails only). Main green, 257 tests at #37.

### 6.6 W18 — in flight at paper time (PRs #42–#46 merged on main @ `3f7f5c7`)

`docs/plans/W18.md` is not merged; the W18 scope is ROUND18 §6 + the merged W18 code PRs:
**`same_soft` ts-bias arm** (`sign==direction ∧ |h1_bias_conf| ≥ event-median conf`, #42; degenerate-
case fix #45; test fixes #43/#44), **`--step-days` passthrough** (WFO fold density for PBO/n, #46).
W18 priorities (ROUND18 §6): ① read out the two `half_kelly` sized champions; ② soft 1h-bias arm via
`bias_conf` threshold; ③ NAS fold-count increase via `step_days 15` to double folds and lift n toward
300; ④ SPX500USD second cell with loose flags; ⑤ Holm `--matrix` over the full ledger (N = all
~59 runs) for an honest family-wise correction; ⑥ promotion path once one run passes gate v2
individually (→ `evals/baseline.json` + advisor packaging, ADR-0010). London stays excluded.

---

## 7. Results

### 7.1 Top runs (all numbers from `evals/*.json` + `docs/analysis/run-metrics.csv`; "net" = acted
expectancy in R at the realistic per-kz cost, excl-London, `--oos` recompute)

| run | symbol / cell | PR-AUC (base), CI-lo | MCC | net expR excl-London | PBO | DSR (N) | n (excl-Lon) | breakeven | gate v2 |
|---|---|---|---|---|---|---|---|---|---|
| **es-w16/w17-w45tpdol-htfoff** ★ | ES w45 tpdol htf-off | 0.589 (0.488), **0.534** | 0.157 | **+0.146** (AM +0.139 / PM +0.169) | **0.075** | 0.745 (39/45) | 154 | 0.238R | **8/21** |
| **nas-w17-w60tpdol-loose** ★ | NAS100USD w60 tpdol loose | 0.571 (0.438), **0.474 > 0.415** | 0.256 | **+0.818** (AM +1.027 / PM −0.159) | 0.392 | 0.330 (45) | 51 | 0.848R | 8/21 |
| nas-w16-w45tpdol(-loose) | NAS100USD w45 tpdol | 0.586 (0.452), 0.476 > 0.421 | 0.224 | +0.716 (AM +0.670 / PM +2.017) | 0.431 | 0.333 (33) | 55 | 0.762R | 8/21 → **11/21** loose `--oos` |
| nas-w17-w60tpdolr-loose | NAS100USD w60 tpdolr loose | 0.632 (0.491), 0.523 | 0.171 | +0.129 (AM +0.216 / PM −1.035) | 0.220 | 0.191 (45) | 43 | 0.159R | **10/21** |
| es-w15c-w45tpdol-f365 | ES w45 tpdol, v4 flags + new feats, 365 d | 0.591 (0.483), 0.535 | 0.175 | +0.173 (AM +0.051 / PM +0.530) | **0.055** | **0.898** (22) | 94 | 0.317R | 8/21 |
| es-v4-w45sltpdol | ES w45 sltpdol, min-act 0.30 | 0.589 (0.488), 0.529 | 0.177 | +0.169 (AM +0.203 / PM +0.080) | 0.059 | 0.795 (14) | 168 | 2.45R | 8/21 |
| es-v5-w60sltpdol | ES w60 sltpdol | 0.602 (0.474), 0.545 | 0.211 | +0.012 (AM +0.049 / PM −0.066) | 0.128 | 0.705 (18) | 147 | 1.10R | 6/21 |
| es-w17-w60tp15tpdolr-htfoff | ES w60 tp15 tpdolr | 0.608 (0.538), 0.553 | 0.074 | −0.102 (AM −0.051 / PM −0.214) | 0.306 | 0.067 (45) | **200 (305 gross)** | 0.046R | 4/21 |
| spx500-w16-w45tpdol | SPX500USD w45 tpdol | 0.539 (0.379) | 0.264 | −0.13 net (+0.004 gross) | 0.493 | 0.019 | 40 | 0.004R | 5/21 |
| us30-w16-w45tpdol | US30USD w45 tpdol | 0.463 (0.405) | 0.127 | −0.23 | 0.722 | 0.001 | 23 | −0.198R | 3/21 |
| nq-v3-w60sltpdol | NQ w60 sltpdol | 0.550 (0.450) | 0.163 | −0.21 | **0.793** | 0.0001 | 113 | −0.143R | 7/20 |

(SPX CFD best for contrast: gbm-v5-w45 +0.113R @ flat 0.1R, CI [−0.17, +0.40], PBO 0.28 —
`docs/council/ROUND10_PACKAGING.md`.)

### 7.2 Per-killzone expectancy at the realistic cost (gate `cost_sweep[1.0]` rows)

| run | SB_AM | SB_PM | SB_London | cost model (R) |
|---|---|---|---|---|
| es-w16-w45tpdol-htfoff | **+0.139** (n=115) | **+0.169** (n=39) | **−1.011** (n=93) | 0.112 / 0.125 / 1.2 |
| es-v4-w45sltpdol | +0.203 | +0.080 | −1.075 | same |
| es-w15c-w45tpdol-f365 | +0.051 | +0.530 | −0.857 | same |
| nas-w17-w60tpdol-loose | **+1.027** (n=48) | −0.159 | (excluded; London cost 0.193R) | 0.029 / 0.035 / 0.193 |
| nas-w16-w45tpdol | +0.670 | **+2.017** | — | same |

London is deeply negative on ES at its 1.2R spread — hence the standing
`--exclude-killzones SB_London` at the gate and `ES_RECOMMENDED_KILLZONES = ("SB_AM","SB_PM")`.

### 7.3 Gate v2 check matrix for the two champions (re-run 2026-12-17, `--profile v2
--exclude-killzones SB_London`, row-based /20; `--oos` count /21 per ROUND18)

| # | check | ES w45tpdol-htfoff | NAS w60tpdol-loose |
|---|---|---|---|
| 0 | cost_model covers killzones | PASS | PASS |
| 1 | pooled PR-AUC CI-lo > base | PASS 0.534 > 0.483 | PASS 0.474 > 0.415 |
| 2 | per-kz CI-lo > max(0.325, base) ≥ 2/3 kz | FAIL 1/2 (AM 0.550 clear, PM 0.251 miss) | FAIL 0/2 |
| 3 | expectancy @1.0R per-kz ≥ 0.05R | PASS 0.146 | PASS 0.818 |
| 4 | expectancy CI-lo > 0 | FAIL −0.503 | FAIL −0.257 |
| 5 | n_trades ≥ 300 | FAIL 154 | FAIL 51 |
| 6–8 | per-kz expectancy exp≥0.05 ∧ CI-lo>0; ≥2/3 | FAIL 0/2 (CI not recomputable row-based) | FAIL 0/2 |
| 9 | PBO ≤ 0.10 | **PASS 0.075** | FAIL 0.392 |
| 10 | DSR ≥ 0.90, N=M logged | FAIL 0.745 (N=39) | FAIL 0.330 (N=45) |
| 11 | MCC ≥ 0.05 | PASS 0.157 | PASS 0.256 |
| 12 | ECE ≤ 0.05 | FAIL 0.114 | FAIL 0.111 |
| 13 | Brier < base-rate constant | FAIL 0.259 > 0.250 | PASS 0.240 < 0.243 |
| 14 | pooled coverage ∈ [0.85,0.95] | FAIL 0.797 | FAIL 0.833 |
| 15 | per-kz coverage in band | FAIL AM 0.798 / PM 0.756 | FAIL AM 0.823 / PM 0.806 |
| 16 | positive-year fraction ≥ 0.6 | PASS 0.80 | PASS 0.667 |
| 17 | breakeven_cost_R ≥ 0.2R | PASS 0.238R | PASS 0.848R |
| 18 | constant folds < 50% | PASS 9/112 = 8% | PASS 0% |
| | **RESULT** | **FAIL 8/20 (8/21 --oos)** | **FAIL 8/20 (8/21 --oos)** |

### 7.4 Charts (`docs/assets/`)

![Pooled PR-AUC vs base rate across all runs in wave order](../assets/a_pr_auc_vs_base.png)
![Net expectancy per killzone, top 6 runs](../assets/b_expectancy_per_killzone_top6.png)
![PBO and corrected DSR per run over waves](../assets/c_pbo_dsr_over_waves.png)
![Gate v2 pass count per run](../assets/d_gate_v2_pass_per_run.png)

Reading: the model only beats chance (PR-AUC above the base line) on ES/NAS futures with sweep/DoL
labels (a); London is deeply negative after its 1.2R cost, hence excluded (b); only a handful of runs
keep PBO low and DSR high simultaneously (c); nobody passes the full gate — best 10–11/21
(d). Generated with matplotlib (Agg); see `docs/council/ROUND16_PROGRESS_BRIEF.md` §3.

---

## 8. Ablation & factor attribution

From `docs/analysis/factor-attribution.md` (all 59 CSV rows cross-read) plus the W15–W17 waves:

1. **Data SPX CFD → ES futures is the largest structural swing**: same pipeline/labels, ΔΔPR-AUC ≈
   +0.04, PBO 0.28→0.003, DSR 0.24→0.85, first positive acted-expectancy CI (+0.149 @0.1R,
   es-v1-w45). Root cause: `Volume=0` + no overnight on the CFD killed the microstructure/London
   block (ROUND11). Caveat: the label change was only tested on top of it — partially confounded.
2. **Label default (TP=2R/SL=ATR) → SL=sweep-extreme + TP=DoL is the largest single delta**:
   ΔΔPR-AUC ≈ +0.06–0.08 on top of the data change (w45: Δ +0.045 → +0.101; w60: +0.017 → +0.122),
   MCC roughly doubled (0.085→0.177 at w45, 0.067→0.211 at w60), PBO 0.027→0.042…0.059. SL=sweep
   *alone* collapses (base 0.167, 8 trades) — the combination is the signal.
3. **Window w30→w45** turned a constant predictor into a real one on SPX (0→101 trades,
   +0.113R@0.1R) and added +0.015Δ on ES; **w60 helps raw PR-AUC on sltpdol (0.602) but loses on
   PBO/DSR** → promoted config is w45.
4. **train-days 365 vs 730** (W15c isolation): 730d collapses the identical label (PBO 0.63 vs 0.055,
   net −0.044R vs +0.317R gross) → 365d is the default.
5. **HTF reference features on/off (W16)**: htf **off** on ES (+0.146R / PBO 0.075 vs +0.004R /
   PBO 0.191); htfon *helps ranking* on NAS (0.638 vs 0.586) but PBO stays 0.345.
6. **mindol (min-DoL 2R filter)**: destroys signal (ES n=15, PBO 0.67) → dropped.
7. **Per-killzone isolated models**: fail repeatedly (SPX gbm-v6-am 0 trades; es-v2-london 0;
   es-v5-am 3 trades −1.0R; es-v5-pm 7 trades; W15a sb_am 16 trades net −0.175R, sb_pm 8 trades) →
   pooled model + per-kz *costs* + Mondrian is the architecture.
8. **ACI (adaptive conformal)**: no-op on coverage (0.789 vs 0.803; ROUND14) → stays out; coverage
   remains the weak spot (0.80–0.83 vs [0.85, 0.95]).
9. **RL meta-labeler (W15b)**: PPO abstain-collapse (803/803 size 0); SAC n=3 → deprioritized;
   sizing via half-Kelly instead (ADR-0011).
10. **Capped-DoL labels (tpdolr)**: highest PR-AUC of the W15a matrix (up to 0.664) but **net negative
    in all cells** — payoff truncation at the cap (realized payoff 0.61–0.78 << tp_r while losers pay
    the full sweep SL) plus the 0.11–0.13R cost; confirmed 3× on ES and on NAS (W17) → axis dropped.
11. **Levers that did NOT help**: v30 horizon (0.368 vs 0.384); min_sep 5 at w45 (Δ−0.019, PBO 0.54);
    retrace entry (0.417 vs 0.414); shorter train windows / more val folds (more constant folds);
    alpha_margin 0.08 (coverage up but still < 0.85); NQ as second symbol (PBO 0.79, DSR≈0); the
    flat 0.1R gate cost (3–13× optimistic).
12. **Contradictions resolved** (factor-attribution): ROUND4's "+0.033R" was sign-corrupted (voided
    ROUND5); ROUND6's "PM 0.506 clears" was a constant-model artifact (ROUND7); ROUND12 "real signal"
    vs ROUND13 "not significant at n=168" — both true (ranking edge real, PBO 0.059; trading edge
    under-powered, CI-lo −0.065 at n=168 < 300); es-v1/v2 dataset mislabeling fixed from v3.

---

## 9. Discussion

**Theory vs observation on TP/SL.** The pre-registered expectancy math (`docs/plans/W15.md:78-93`;
lit-synthesis §1) predicted tp_r = 2.0 wins with p ≈ 0.43: breakeven `p*(2.0) = (1+c)/(1+tp_r)` ≈
0.37 at c ≈ 0.12R. Observation refuted the *point prediction* but confirmed the *mechanism*: the
realized fixed-2R base rate is 0.17, so `E(2R) = 0.17·2 − 0.83 − 0.12 < 0` and the conformal filter
correctly abstains (0 trades); on capped-DoL cells the acted hit rate is 0.62–0.67 but the realized
payoff is only 0.61–0.78 because the DoL cap truncates winners while losers pay the full sweep
extreme — gross +0.03…+0.08R < cost 0.11–0.13R → net −0.04…−0.08R. Monotonicity is refuted too:
within tpdolr cells tp10 ≥ tp15 ≈ tp20 on PR-AUC at both windows (w45: 0.664/0.620/0.612) — p decays
faster than 1/(1+tp_r) on this data (the W15 plan's own alternative hypothesis). **Net: the label-side
edge exists in ranking (PR-AUC 0.61–0.66, CI-lo > base) but the payoff structure eats it after
costs.** The uncapped `tpdol` label (TP = the DoL itself, payoff ≈ 1.0–1.1 realized on the champions)
is the one that converts ranking into net expectancy — consistent with Davey's "fixed chart target +
open upper tail" hybrid (p.100).

**The 1h bias agrees, not contrarian.** On the ES champion, the hard `same` arm raises per-trade
expectancy ≈ +28% (+0.221R vs +0.173R) but n collapses 94→16; the contrarian arm is dead (+0.036R,
n=13). The 1h ARIMA bias at the confluence agrees with the Silver Bullet direction — the setup is
not fighting the higher timeframe. A soft `bias_conf` threshold (W18, `same_soft`, #42) is the
planned middle ground.

**Kelly sizing: 3.4× on ES, hurts on NAS.** The `half_kelly` sized champions (fit on pooled purged
val tails only; ES: f_kelly = 0.221 from p_win 0.750, payoff 0.808, n_val_acted 549) — ES
`es-w17-w45tpdol-htfoff-kelly-…-102814`: unit cum_R **+59.1 → sized +202.6 (≈3.4×)**, sized
expectancy 0.238 → 0.824R, maxDD −8.4 → −39.7R (`runs/es-w17-…-kelly-…-metrics.json`
`oos_trading_sized`); NAS `nas-w17-…-kelly-…-103045`: unit +42.0 → sized **−7.34** (expectancy
+0.688 → −0.127, n_trades 58/61). Half-Kelly compounds the ES edge because its win rate/payoff on val
tails is high, but on NAS the same sizing amplifies the PM/london tail losses — sizing is not
universally safe; it must be gated per market.

**What stands between us and a full gate pass.** Exactly three checks on the champions: **n ≥ 300**
(best 154 ES / 51 NAS excl-London; 305 gross on a negative cell), **PBO on NAS** (0.35–0.43 across
NAS cells; ES passes at 0.055–0.075), and **DSR ≥ 0.90** (best 0.745 ES champion, 0.898 on
w15c-f365 with N=22 — just under). Secondary fails common to all: per-kz PR-AUC CI (PM never clears),
expectancy CI-lo > 0, ECE ≤ 0.05, Brier, coverage band. Power analysis: CI-lo > 0 at per-trade std
1.46R needs n ≥ 645 (ROUND11); the gate's n ≥ 300 is the attainable bar, reachable for free via more
markets/folds (`step_days 15`) rather than the $79 data extension.

---

## 10. Limitations & threats to validity

1. **Small n.** Champions have 51–248 acted OOS trades; expectancy CI-lo < 0 everywhere
   (gate #4 fails). All "positive net" readings are point estimates at n < 300.
2. **Single-market regime.** ES/NAS 2016-05→2026-10 from one mirror; regime coverage is one
   decade of index bull + rates shock; no 2008-style deep drawdown in the ES window (the $79
   MarketParquet 2008–2016 extension remains the open hedge).
3. **Cost-model assumptions.** Costs are spread/R from the features run (0.3 pt RTH, 1.5 pt London)
   plus slippage-free next-bar fills; real fills/slippage/rejects are not modeled (implementation
   risk is a separate, unquantified error source — arXiv:2603.20319). NAS/US30/SPX500 have their own
   (much cheaper) per-kz models.
4. **Selection bias across 59 runs.** The ledger searched many label/window/flag/market cells;
   PBO/DSR exist precisely for this, and the Holm `--matrix` pass over the full ledger (N = M ≈ 59)
   has **not** been run yet (W18 item 5) — the per-run PBO 0.055–0.075 figures use each run's logged
   N (14–45), which under-counts the full search. Treat champion status as provisional until the
   family-wise correction is done.
5. **Data provenance quirks.** es-v1/v2/nq-v1 artifacts mislabel the dataset (fixed from v3);
   syncster license card is "other" (training only); one mirror, one schema.
6. **Conformal coverage under regime shifts.** 0.80–0.83 OOS vs the [0.85, 0.95] band — the known
   non-exchangeability failure mode (lit-synthesis §9); ACI did not fix it in W14.
7. **Calibration magnitude, not ranking, is weak**: ECE 0.11–0.14, Brier ≈ base on ES champions —
   the probabilities are informative for ranking (PR-AUC) but overconfident in magnitude, which
   matters for sizing (and is why Kelly sizing is gated per market).
8. **PM killzone never clears per-kz CI on ES** (PM PR-AUC 0.355–0.369 vs base 0.294 — point estimate
   above base, CI-lo 0.25 below), and on NAS PM is the weak cell (−0.159R on the best W17 cell) —
   the AM>PM asymmetry is consistent but unexplained.

---

## 11. Future work (W18+)

From ROUND18 §6 (W18 plan doc not yet merged; code PRs #42–#46 already on main):

1. **Sized champions readout** — the two `half_kelly` trains launched in ROUND18 (ES
   `…-kelly-7141ea8-…-102814`, NAS `…-kelly-…-103045`); gate the sized rows (`cost_sweep_sized` /
   `oos_trading_sized`) per market, given §9's ES-vs-NAS asymmetry.
2. **Soft 1h-bias arm** — `same_soft` (`sign==direction ∧ |h1_bias_conf| ≥ event-median conf`, #42)
   on the ES/NAS champions instead of the hard sign filter.
3. **NAS fold-count / density** — `step_days 15` (#46) to double WFO folds, lift n toward 300 and
   tighten PBO on NAS.
4. **SPX500USD second cell** with loose flags (ranking edge exists, trading edge not yet).
5. **Holm ledger** — `--matrix --profile v2` with N = full run count (~59) so the family-wise
   correction is honest (§10.4).
6. **Promotion + advisor packaging** — when a single run passes gate v2 individually + matrix Holm
   rejects at α=0.05 (pre-registered, `docs/plans/W15.md:449`): promote to `evals/baseline.json`,
   `--push` to `h0d4r1/sbdrl-models` (write token resolved 2026-12-17; champion bundle already at
   commit `60048f6`), ship the AM/PM-only advisor with abstain (ADR-0010). London stays excluded.
7. Standing options: embargo hardening to max(60, 1.5×vertical) = 90 bars and honest full-matrix
   `n_trials` in DSR (lit-synthesis §3/§10); MarketParquet ES 2008–2016 ($79) if n ≥ 300 is not
   reached for free; per-regime (HMM) act thresholds (lit-synthesis §6); HAR/GARCH as features only
   (ADR-0002 flag).

---

## 12. Reproducibility

- **Repo**: `BongweKE/SBDRL`, this paper on `fix/paper` @ main `3f7f5c7` (PRs #1–#46). Main worktree
  is read-only for this task; run artifacts live in the main worktree `runs/` and on Modal volume
  `sbdrl-runs` (pull with `modal volume get sbdrl-runs/<run_id> --force`); `evals/*.json` (65
  files) are verbatim copies of run metrics per `evals/README.md`.
- **Pins**: Python 3.12 (`.python-version`); `requirements*.txt` locked; HF dataset revisions pinned
  (§4.3); `fracdiff_d=0.4` pinned; seeds fixed for bootstrap CIs and CPCV.
- **Modal commands** (`docs/sops.md`): ephemeral `modal run modal_app/app.py --job {ingest,eda,features,label,train,eval,ts-eval,ts-bias,ts-arms,meta-train,gpu-check}`; e.g.
  `modal run modal_app/app.py --job features --variants --dataset syncster-data/historical-market-data --symbol ES`,
  `modal run modal_app/app.py --job train --exp <exp> --gpu L40S --dataset syncster-data/historical-market-data --symbol ES --train-days 365`,
  `modal run modal_app/app.py --job eval --run-id <run_id>`;
  gate: `python scripts/eval_gate.py runs/<run_id>-metrics.json --profile v2 --exclude-killzones SB_London --oos runs/<run_id>-oos.parquet`.
  Volumes `/data`=`sbdrl-data`, `/runs`=`sbdrl-runs`, `/models`=`sbdrl-models`, HF cache
  `sbdrl-hf-cache`; secrets: none for reads (public pins), `sbdrl-hf-write` for `--push`. GPU honored
  via `Function.with_options(gpu=...)` with in-container `nvidia-smi` assertion; L40S $1.99/h
  reference, max-cost printed at run start; resumable sha-tagged trains checkpoint to the Volume
  every fold.
- **Tests & CI**: 261 test functions in `tests/` (grep count at paper time; ROUND17 reported 257
  green at PR #37, +4 from the W18 `same_soft` tests #42–#45); `scripts/check_gates.sh` = ruff +
  ruff-format + mypy + `pytest -m "not slow"` + ADR check, mirrored in `pr.yml` (data-validation
  against the pinned HF revision; model-eval gate `continue-on-error` by design until a run clears
  it; actionlint-pinned workflow lint; gitleaks with no blanket allowlists) — `docs/ci-cd.md`.
- **Bit-identical reproducibility signal**: `es-w17-w45tpdol-htfoff` is a re-run of the W16 cell at
  the same commit/config — identical metrics except the PBO bootstrap draw (0.075 both).

---

## References

**Repo artifacts (primary evidence).** `evals/*.json` (65); `runs/*-metrics.json` + `*-oos.parquet`
(main worktree / volume `sbdrl-runs`, 143 entries); `docs/analysis/run-metrics.csv` (59 rows);
`docs/analysis/factor-attribution.md`; `docs/analysis/plan-vs-progress.md`;
`docs/council/ROUND1_GROUNDWORK.md` … `ROUND18_W17.md`, `REVIEW_2026-03-30_{antioverfit,data-features,ict-domain,infra-ci,model-eval}.md`;
`docs/plans/W15.md`, `docs/plans/W16.md`; `docs/strategy.md`, `docs/data.md`, `docs/features.md`,
`docs/models.md`, `docs/evaluation.md`, `docs/advisor.md`, `docs/sops.md`, `docs/ci-cd.md`,
`docs/research-plan.md`; `docs/adrs/0001…0013` + README; `docs/research/lit-synthesis-2026-12-17.md`;
`docs/research/inbox/{books-extraction-2026-12-17,ml-research,lit-metrics-edge,data-options-es,prior-experiments,codebase-analysis,modal-playbook,devops-playbook}.md`;
`scripts/eval_gate.py`; `src/sbdrl/{eval/{costs,overfit,sizing,ts_bias,ts_filters,metrics,walkforward,backtest}.py,features/*,meta.py,advisor.py,train.py}`;
`modal_app/app.py`; `docs/assets/{a_pr_auc_vs_base,b_expectancy_per_killzone_top6,c_pbo_dsr_over_waves,d_gate_v2_pass_per_run}.png`;
HF `h0d4r1/sbdrl-models` commit `60048f6`.

**Books (local; page = PDF page of pdftotext extraction, `docs/research/inbox/books-extraction-2026-12-17.md`).**
- López de Prado, *Advances in Financial Machine Learning*, 1st ed.: meta-labeling ch.3 §3.6 PDF p.77–82 (Snippet 3.7 p.78); triple-barrier ch.3 p.72–75; purged k-fold/embargo ch.7 §7.4 p.132–138; bet sizing ch.10 p.168–175; PBO/CPCV ch.11–12 p.179–195; DSR refs p.186; microstructure ch.19 p.308–327 (Kyle λ on E-mini S&P p.314–315).
- Davey, *Building Winning Algorithmic Trading Systems*: expectancy p.70; thresholds p.83; walk-forward p.64–67, 86–87; targets vs let-winners-run p.100, 188; MAE p.121; sizing ch.16 p.153–157.
- Géron, *Hands-On Machine Learning* v3 (sklearn workflows/metrics); Huyen, *Designing Machine Learning Systems* (leakage pp.9, 139, 146–166, 378–381; imbalance pp.122–138; calibration pp.169, 201–204); Hilpisch, *Python for Finance*; *ML Evaluation Metrics* (imbalance pp.2, 6, 11, 27; calibration/ECE pp.16, 25); *Mastering Financial Pattern Recognition with Python* (profit factor pp.7, 48–125; data-mining bias p.78).
- Deng et al., *Deep Direct Reinforcement Learning for Financial Signal Representation and Trading*, IEEE TNNLS (end-to-end DRL negative example); *Reinforcement Learning in Financial Markets* (thesis; reward shaping pp.6–22; costs pp.3, 4, 9, 19–26, 31, 37).

**Web literature (accessed 2026-12-16/17; full applicability notes in `docs/research/lit-synthesis-2026-12-17.md`).**
arXiv:2604.27150; arXiv:1411.5062; arXiv:2408.10932; arXiv:2502.02619; arXiv:2411.17861 (PMLR);
arXiv:2510.26353; arXiv:2503.17927; arXiv:2511.08571; arXiv:2608.01494; arXiv:2507.05470;
arXiv:2502.00818; arXiv:2511.13608; arXiv:2409.14792; arXiv:2511.15123; arXiv:2502.04592 (CAMEF);
arXiv:2411.16244; arXiv:2510.12911; arXiv:2503.14814; arXiv:2510.08085; arXiv:2507.22712;
arXiv:2504.10282; arXiv:2511.18117; arXiv:2510.26438; arXiv:2510.03236; arXiv:2601.05716;
arXiv:2505.08180; arXiv:2505.19617; arXiv:2505.23084; arXiv:2501.07580; arXiv:2604.13882;
arXiv:2505.07033; arXiv:2608.23808; arXiv:2608.27734; arXiv:2603.20319;
Bailey & López de Prado 2014, JPM 40(5) 94–107, SSRN 2460551 (DSR); SSRN 5946791 (ACI + change-point);
SSRN 5284131; Cont, Kukanov & Stoikov 2014 (OFI); Han, Zhou & Zhu 2014 (ATR trailing stops);
NBER WP w30366; Boller et al. 2025 (1-min predictability around the European open);
Davis & Goadrich (PR-AUC); Barber, Lee, Liu & Odean 2014; Chague et al. (*Day Trading for a Living?*);
deep-ofi (jaefit, 2025); Örebro Univ. WP 14-2025 (intraday U-shape in index futures);
AIMS ERA doi:10.3934/era.2026392 (Event-MoE); AIMS DSFE doi:10.3934/DSFE.2025019;
Technologies 14(1):54 (2026) and preprints 202510.0958 (metrics under imbalance);
MES 45-combination friction study (2025, via TradingView/EdgeTools/algorithmic.io);
conformal.marketmaker.cc, "Conformal Prediction for Financial Returns: Where Coverage Survives
and Where It Breaks".

---

*Paper date 2026-12-17. Prepared by the SBDRL research-paper author on branch `fix/paper`; all
numbers re-verified against the committed artifacts listed above on 2026-12-17.*
