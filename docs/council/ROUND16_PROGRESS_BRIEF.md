# ROUND 16 — Progress brief for the owner (2026-12-17)

Plain-language status of the SBDRL project: where we are, what the numbers say, what worked,
what did not, and what we need from you. Every number below comes from a file in this repo
(cited in brackets); the four charts are in `docs/assets/`.

---

## 1. What we are building (one paragraph)

We are building a **machine-learning advisor** for the **ICT "Silver Bullet"** intraday trading
setup on **1-minute ES (S&P 500 futures) bars**. The Silver Bullet is a time-based pattern: in a
fixed 60-minute window each day (NY AM 10:00–11:00, NY PM 14:00–15:00, London 03:00–04:00 NY time),
price sweeps a liquidity level, shifts market structure, and then runs toward the opposite
"draw on liquidity" (`docs/strategy.md`). Our advisor does **not** place trades itself — it looks at
the same 1-minute bars and outputs a calibrated probability that the setup will win, plus a
confidence filter so it stays quiet when unsure. The model is a gradient-boosted tree (GBM) trained
on **free** historical futures data from Hugging Face, trained on **ephemeral Modal GPUs** (L40S,
pay-per-second, nothing runs on your machine), evaluated with **leak-free walk-forward**
(the model never sees the future; training and testing windows are separated by a purge + embargo),
and judged by an **honest "gate"** — a checklist of statistical tests (PBO/DSR/costs) that a run must
pass before we trust it, so we don't fool ourselves with backtest luck. Sources:
`docs/strategy.md`, `docs/evaluation.md`, `scripts/eval_gate.py`, `modal_app/app.py`,
`docs/council/ROUND1_GROUNDWORK.md`, `docs/council/ROUND11_next-phase.md`.

---

## 2. Experiments so far

| Wave | What we tried | Headline result |
|---|---|---|
| **SPX weeks** (ROUND 4–11) | GBM on SPX CFD 1-min from HF `h0d4r1/SPX` (no real volume) | PR-AUC ≈ base rate everywhere (0.32–0.40 vs 0.33–0.39), PBO 0.28–0.5, gate ≤ 4/16. **No signal** — the CFD data lacked volume/overnight, which killed the microstructure signal (`docs/council/ROUND11_diagnosis.md`, `docs/analysis/run-metrics.csv`) |
| **ES v1** (ROUND 12 / W11) | Switched to **free ES/NQ futures 1-min** (real volume), sweep/DoL labels | **Real signal found**: es-v1-slsweeptpdol PR-AUC 0.595 (base 0.512), PBO 0.099, DSR 0.60; es-v1-w45 gate 8/14 (`docs/council/ROUND12_ES.md`) |
| **ES v2–v3** (W12/W13) | Per-killzone models, label/window combos | es-v2-w45sltpdol PBO 0.042 / DSR 0.82; es-v3-w45sltpdol gate 10/22 — best so far, but n trades < 300 (`docs/council/ROUND13_W13.md`) |
| **ES v4** (W14 / ROUND 13) | min-act-rate 0.30, alpha-margin 0.08, London excluded at the gate | **es-v4-w45sltpdol**: net **+0.169R** (AM +0.203 / PM +0.080), PBO 0.059, gate 8/21 — best net-of-cost run (`docs/council/ROUND13_W13.md`, `docs/council/ROUND15_W15A.md` §2) |
| **ES v5** (W14 / ROUND 14) | ACI conformal, per-killzone isolated models | ACI did **not** help coverage (0.789 vs 0.803); isolated AM/PM models too few trades (16/8). es-v5-w60sltpdol net +0.012R, PBO 0.128 (`docs/council/ROUND14_W14_RESEARCH.md`) |
| **W15a** (ROUND 15, 16 runs) | TP:SL sweep labels (capped DoL `tpdolr`) + new features + **train-days 730** | Ranking edge up (PR-AUC to 0.664, CI-lo > base) but **net of realistic cost negative in all 16 cells** (best −0.040R); PBO 0.19–0.64. Regression traced to features/730d, not the label (`docs/council/ROUND15_W15A.md`) |
| **W15c** (isolation, 6 runs) | Isolate train-days 365 vs 730 on the new features | **730d is the culprit**: es-w15c-w45tpdol-**f365** recovers to v4 level (PR-AUC 0.591, PBO 0.055, DSR 0.898), while **d730** collapses (PBO 0.63, net −0.044R) (`docs/plans/W16.md` §0, `runs/es-w15c-*-metrics.json`) |

---

## 3. What the numbers say

Top runs (full ids in `runs/*-metrics.json`, `evals/*.json`, `docs/analysis/run-metrics.csv`).
"Net AM/PM/London" = **net expectancy in R per trade at the realistic per-killzone cost**
(ES costs: AM 0.112R, PM 0.125R, London 1.2R — `src/sbdrl/eval/costs.py:335`), computed by
`scripts/eval_gate.py --profile v2 --oos runs/<id>-oos.parquet` **without** `--exclude-killzones`
so all three killzones are shown. Gate v2 = the advisor gate with London excluded
(`--exclude-killzones SB_London`). PR-AUC = ranking skill (0.5 = random); base = share of
winning setups.

| Run | Wave | PR-AUC (base) | net AM | net PM | net London | PBO | DSR | n trades | gate v2 |
|---|---|---|---|---|---|---|---|---|---|
| `es-w15c-w45tpdol-f365` ★ | W15c | 0.591 (0.483) | +0.051R | **+0.530R** | −0.857R | **0.055** | **0.898** | 163 | **8/21** |
| `es-v4-w45sltpdol` | ES v4 | 0.589 (0.488) | **+0.203R** | +0.080R | −1.075R | 0.059 | 0.795 | 275 | 8/20 |
| `es-w15c-w60tpdolr-v5flags` | W15c | 0.630 (0.523) | +0.039R | −0.183R | −0.982R | 0.084 | 0.445 | 234 | 8/21 |
| `es-v5-w60sltpdol` | ES v5 | 0.602 (0.480) | +0.049R | −0.066R | −0.913R | 0.128 | 0.705 | 244 | 5/20 |
| `es-w15c-w60tp15tpdolr-v5flags` | W15c | 0.611 (0.534) | −0.093R | −0.111R | −1.077R | 0.266 | 0.105 | 310 | 5/21 |
| `es-w15c-w60tpdol-v5flags` | W15c | 0.585 (0.474) | −0.034R | −0.034R | −1.112R | 0.271 | 0.120 | 291 | 6/21 |

★ champion. **PBO** = probability the backtest is overfit (lower is better; gate ≤ 0.10).
**DSR** = deflated Sharpe ratio, corrected for how many variants we tried (higher is better;
gate ≥ 0.90). **n trades** = trades the act-rule actually took out-of-sample.

### Chart (a) — pooled PR-AUC vs base rate, all 56 runs in wave order
![PR-AUC vs base rate across all runs](../assets/a_pr_auc_vs_base.png)

### Chart (b) — net expectancy per killzone, top 6 runs (all 3 killzones shown)
![Net expectancy per killzone, top 6 runs](../assets/b_expectancy_per_killzone_top6.png)

### Chart (c) — PBO and corrected DSR per run over waves
![PBO and DSR over waves](../assets/c_pbo_dsr_over_waves.png)

### Chart (d) — gate v2 pass count per run (bar)
![Gate v2 pass count per run](../assets/d_gate_v2_pass_per_run.png)

**How to read these:** the model only beats chance (PR-AUC above the dashed base line) on ES
futures with sweep/DoL labels (chart a). London is deeply negative after its 1.2R cost, which is
why the advisor excludes it (chart b). Only a handful of runs keep PBO low and DSR high at the
same time (chart c). Nobody passes the full gate yet — the best is 10/20 (es-v3-w45sltpdol) and the
champion's 8/21 (chart d).

---

## 4. What worked / what did not

**Worked:**
- **ES futures data over SPX CFD** — real volume + overnight sessions unlocked the signal
  (SPX: PR-AUC = base; ES sweep/DoL: 0.59–0.66 vs base 0.48–0.58). (`ROUND12_ES.md`)
- **SL = sweep extreme + TP = opposing Draw-on-Liquidity (`slsweeptpdol` labels)** — the best
  label family by far. (`ROUND12/13`, `runs/es-v*-sltpdol-*-metrics.json`)
- **Train-days 365** (not 730) — W15c proved 730d is what broke W15a. (`ROUND15_W15A.md` §3.2, `W16.md` §0)
- **Pooled model + per-killzone conformal confidence, London excluded** — the current architecture;
  it is what the champion and the advisor gate use. (`docs/evaluation.md`, `src/sbdrl/advisor.py:90`)

**Did not work:**
- **DRL / reinforcement-learning signals** — 21 prior DRL runs were unstable (paralysis, reward
  hacking); 2026 research says supervised GBMs beat pure DRL on tabular bars. Pivoted away in
  ROUND 1. (`docs/council/ROUND1_GROUNDWORK.md`, `research/inbox/prior-experiments.md`)
- **Per-killzone isolated models** — too few trades each (AM 16, PM 8), variance-dominated,
  fails again in W15a (`sb_am`/`sb_pm`). (`ROUND14`, `ROUND15_W15A.md` §1)
- **Fixed 1:1 / 2:1 TP (fixed 2R barrier)** — realized base rate at a fixed 2R target is only ~0.17,
  so expected value is negative and the conformal filter abstains entirely (0 trades). (`ROUND15_W15A.md` §3.1)
- **730-day training window** — PBO jumps to 0.63, net −0.044R on the identical label. (`W15c`, `W16.md` §0)
- **ACI (adaptive conformal)** — did not move OOS coverage (0.789 vs 0.803 without). (`ROUND14_W14_RESEARCH.md:44`)
- **RL meta-labeler (PPO)** — code merged in W15b (#26) but stays gated behind the W15a+W15c
  readout; not yet shown to add edge. (`docs/plans/W15.md`, `docs/plans/W16.md`)

---

## 5. Where we are now

The **champion is `es-w15c-w45tpdol-f365`** (w45 window, SL=sweep + TP=DoL, v4 flags + new
features, **train-days 365**): out-of-sample PR-AUC **0.591** (base 0.483, CI-lower 0.535 > base),
net expectancy at realistic cost **+0.173R** with London excluded (**AM +0.051R, PM +0.530R**),
**PBO 0.055**, corrected **DSR 0.898** (gate wants ≥ 0.90), **gate v2 8/21**, **n = 94** filtered
trades at the realistic-cost row (163 acted overall). Source: `runs/es-w15c-w45tpdol-f365-c9d4803-20261217-073613-metrics.json`
+ `-oos.parquet`, gate output from
`scripts/eval_gate.py runs/...-metrics.json --profile v2 --exclude-killzones SB_London --oos runs/...-oos.parquet`.

**Honest caveat:** the edge is real in *ranking* and positive net of cost, but **n is still below
the 300-trade significance bar** (gate check `n_trades >= 300` fails at 94), so the
confidence interval on expectancy still dips below zero. We are **not** promoting anything to
`evals/baseline.json` yet — the pre-registered promotion rule needs a full gate-v2 pass plus the
matrix Holm test (`docs/plans/W15.md:449`).

---

## 6. What's next

1. **W16 wave** (design ready, `docs/plans/W16.md`, ADR-0013): (a) **1-hour ARIMA/GARCH bias
   arms** — act only when the 1h forecast agrees with the setup (H1/H2); (b) **HTF
   session/week/month reference features** (H3); (c) **`mindol` minimum-distance filter** — drop
   setups whose opposing DoL is closer than 2R, since the DoL cap truncates winners (H4).
   All evaluated under gate v2 with Holm over the pre-registered matrix.
2. **Market expansion** — GC, SI, NAS100USD, US30USD, SPX500USD, WTI are now registered from the
   pinned syncster mirror (**PR #31**, commit `bec8612`). More markets = more events = the
   free way to reach n ≥ 300.
3. **Sizing layer** — once a run passes the gate, add the WFO sizing layer (already coded,
   `oos_trading_sized`) on top of the frozen GBM signal.

---

## 7. Open owner items

1. **Hugging Face write token is INVALID.** `huggingface-cli whoami` failed on **2026-12-17**,
   so we cannot push trained models to `h0d4r1/sbdrl-models`. The Modal secret **`sbdrl-hf-write`**
   exists but currently holds the bad token — it needs to be **re-issued with a fresh write-scoped
   token** and re-created (`modal secret create sbdrl-hf-write HF_TOKEN=<new> --force`).
   Mechanism documented in `docs/advisor.md:123-127`; the gap itself is tracked as HIGH-5 in
   `docs/council/REVIEW_2026-03-30_infra-ci.md:108-116`. Until this is fixed, `--push` model
   uploads fail.
2. **n ≥ 300** — now reachable **for free** by running the existing pipeline on the newly
   registered markets (PR #31), instead of buying the $79 MarketParquet ES 2008–2016 extension
   (decision still open: `docs/research/inbox/data-options-es.md:53`, `ROUND15_W15A.md` §3.3).
3. `evals/baseline.json` promotion stays blocked until a run passes the full gate v2 + matrix
   Holm (`docs/plans/W15.md:449`).

---

*Data sources for every number: `evals/*.json`, `docs/analysis/run-metrics.csv`,
`runs/*-metrics.json` + `runs/*-oos.parquet` (main worktree, volume `sbdrl-runs`), gate outputs
of `scripts/eval_gate.py` (profile v2; per-killzone chart from the no-`--exclude-killzones` run),
`docs/council/ROUND*.md`, `docs/plans/W15.md` / `W16.md`. Charts generated with matplotlib (Agg)
into `docs/assets/` — see `a_pr_auc_vs_base.png`, `b_expectancy_per_killzone_top6.png`,
`c_pbo_dsr_over_waves.png`, `d_gate_v2_pass_per_run.png`. Date: 2026-12-17.*
