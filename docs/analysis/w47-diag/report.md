# W47 diagnostics — frozen champion OOS (read-only)

**Scope.** Free diagnostics on the frozen champion OOS parquet. No training, no code
changes, no writes to any run artifact. All files live under `docs/analysis/w47-diag/`
(`scripts/run_diag.py`, `results.json`, `tables.md`, this report).

**Inputs (read-only).**
- OOS parquet + metrics: `/home/pro-g/w46-alpha-wt/runs/pool-w46-p6-ctrl-a5ab2e3-20261221-171124-oos.parquet`
  (+ `-metrics.json`) — the P6 control run, byte-identical metrics to champion
  `pool-w37-5sym-shrink-mon-s15-375a56f-20261218-212115` (v2 18/21, v4 19/20, v5-unit 23/24; only
  `n_trades` gating). 2336 OOS events (2017-06..2026-10), 414 acted incl. London, **287 acted
  excl. SB_London** (matches `scripts/eval_gate.py --profile v2 --exclude-killzones SB_London
  --oos ...` recompute: 1717/2336 events kept, expectancy@1.0R = 0.2747R, ci_lo = +0.0039 —
  reproduced exactly by this analysis).
- Labels pool `labels_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet` (entry/exit
  geometry: `ret_R, mfe_R, mae_R, bars_held, exit_time, entry_price, sl_source, tp_source`),
  joined 1:1 on `(event_time, symbol)` — parquet `ret_R` == label `ret_R` (gross; cost applied
  by the gate per row at `cost_model[symbol][killzone]` × multiplier).
- Per-symbol 1-min bars `raw/data/{futures,indices}/1m/{ES,NQ,GC,SI,NAS100USD}.parquet`
  (sbdrl-data volume) for MFE/MAE path reconstruction.

**Method.** `scripts/run_diag.py` (pandas/numpy only). CIs = day-block bootstrap percentile
(2000 resamples of whole UTC days, seed 42) — same convention as
`sbdrl.eval.metrics.block_bootstrap_stat_ci`. "Net@1.0R" = `ret_R − cost_model[sym][kz]` on
acted rows (multiplier 1.0 = realistic per-kz cost; ES AM 0.112R / PM 0.125R, NQ AM 0.027R,
SI AM 3.56R / London 27.8R / PM 5.03R …). Primary view = **excl. SB_London** (the champion
gate view); all-kz tables in `results.json`/`tables.md`. Path reconstruction recovers each
event's 1R risk exactly from the label's clipped mfe_R/mae_R (max abs diff 0.0 over all 2336
events; 292 flat-window events fall back to the barrier-hit interval, flagged
`risk_approx`); TP scan replays the labeler's barrier logic (SL at −1R by construction).

Reproduce:
```bash
.venv/bin/python docs/analysis/w47-diag/scripts/run_diag.py \
  --oos <champion-oos.parquet> --metrics <champion-metrics.json> \
  --labels <labels_pool_..._v2.parquet> --bars-dir <dir with bars_<SYM>.parquet> \
  --out docs/analysis/w47-diag
```

---

## D1 — Acted expectancy by p_cal decile and killzone × p_cal (where is the edge?)

Acts fire only at p_cal ≳ 0.635 (conformal singleton + tuned p_thresh). **The edge is
concentrated in the p_cal 0.635–0.746 decile**: exp_net +0.64R, ci_lo **+0.024**, n=114,
cum +73.1R of +78.8R total net (93%). The top decile (≥0.746) is only +0.039R with
ci_lo −0.138 (n=172) — **not** significant.

| p_cal decile (excl-London) | n_ev | n_act | exp_gross_R | exp_net_R@1.0 | ci_lo | ci_hi | cum_net_R |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ≤0.567 (7 deciles) | 1203 | 1 | −1.00 | −1.04 | nan | nan | −1.04 |
| (0.567, 0.635] | 171 | 1 | −1.00 | −1.04 | nan | nan | −1.04 |
| **(0.635, 0.746]** | **172** | **114** | **0.741** | **+0.641** | **+0.024** | +1.571 | **+73.12** |
| (0.746, 1.0] | 172 | 172 | 0.156 | +0.039 | −0.138 | +0.197 | +6.75 |

Killzone × p_cal bin (excl-London; full grid in `tables.md`):

| kz | p_cal bin | n_ev | n_act | exp_net_R@1.0 | ci_lo | cum_net_R |
| --- | --- | --- | --- | --- | --- | --- |
| SB_AM | (0.5, 0.7] | 405 | 27 | +0.655 | −0.163 | +17.68 |
| SB_AM | (0.7, 1.0] | 227 | 227 | +0.276 | −0.010 | +62.70 |
| SB_PM | (0.5, 0.7] | 97 | 17 | **−0.638** | **−0.946** | −10.84 |
| SB_PM | (0.7, 1.0] | 16 | 16 | +0.581 | −0.598 | +9.29 |
| SB_London | (0.5, 0.7] | 196 | 18 | −2.132 | −5.847 | −38.38 |
| SB_London | (0.7, 1.0] | 109 | 109 | −0.533 | −0.800 | −58.13 |

**Reading.** AM edge is broad across acted slices; **PM edge exists only in the
p_cal ≥ 0.7 slice** (n=16) while PM p_cal 0.5–0.7 is *significantly negative* — exactly the
slice W46's uniform `alpha_kz ≥ 0.30` arms added (and broke ci_lo). London is negative at
realistic cost in every bin (1.2R+ spread cost) — supports the existing SB_London exclusion.

## D2 — Calendar: per-dow / per-month / per-year acted expectancy, AM vs PM (excl-London)

Per-dow (NY), AM:

| dow (NY) | kz | n_act | exp_net_R@1.0 | ci_lo | cum_net_R |
| --- | --- | --- | --- | --- | --- |
| Mon=0 | SB_AM | 72 | **+1.096** | **+0.216** | **+78.88** |
| Tue=1 | SB_AM | 48 | +0.060 | −0.228 | +2.87 |
| Wed=2 | SB_AM | 45 | +0.045 | −0.163 | +2.04 |
| Thu=3 | SB_AM | 41 | +0.091 | −0.108 | +3.75 |
| Fri=4 | SB_AM | 48 | −0.149 | −0.543 | −7.16 |

**98% of the AM net R (+78.9R of +80.4R) comes from Mondays** (ci_lo > 0 only on Monday).
PM is negative on Mon/Thu, mixed elsewhere (n ≤ 11 per cell — noise). Per-year: AM positive
in 9/10 years (2017 slightly negative, n=3); PM net negative in 7/10 years. Per-month:
AM April stands out (+2.46R, n=26, cum +63.9R) — but April ≈ the 2024 cluster, not a
repeatable month effect. Full tables in `tables.md` (D2 dow/month/year, excl-London and
all-kz in `results.json`).

**Reading.** No evidence for calendar *kill* rules (positive_year_fraction = 1.0 already);
the only calendar-shaped signal is the Monday concentration of the AM edge — a
dow-aware report/sizing knob, not a filter (removing non-Monday AM removes only ~1.5R of
noise while n drops 72%).

## D3 — MFE/MAE path: optimal exit bar and optimal TP multiple (per kz)

Path reconstruction exact for all 2336 events (max |Δmfe|, |Δmae| = 0). Cum net R vs
close-exit bar (acted, excl-London, all 60 bars in `tables.md` D3b):

| exit bar | 1 | 2 | 3–11 | 12–29 | 30 | 35–45 | 60 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mean net R | +0.12 | **+0.23** | −0.09…−0.22 | ~0…+0.23 | +0.21 | **+0.36…+0.44** | +0.26 |

Actual exit bar (bars_held) expectancy (D3c/D4a): AM positive for holds of 5–30 bars
(+0.39…+1.20 net), **negative beyond 45 bars** (−0.43 net, n=14); median hold = 5 bars,
75.6% of trades ≤ 15 min. PM negative for 15–45 min holds (n small).

TP-multiple scan (SL fixed at −1R, vertical at close of bar 60 — counterfactual vs the
label's flat-0 vertical; acted, excl-London):

| TP_R | 0.5 | 1.0 | 1.5 | 2.0 | 2.5 | 3.0 | 4.0 | 5.0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| exp_net pooled | +0.080 | **+0.075** | +0.039 | +0.053 | −0.033 | −0.056 | −0.167 | −0.237 |
| mean bars held (AM) | 19.7 | 31.7 | 37.6 | 40.4 | 42.8 | 43.8 | 44.8 | 45.6 |

MFE/MAE (acted): AM mean mfe_R 0.54 / mae_R −0.26, only 9.5% reach mfe ≥ 1R, 5.5% hit
mae ≤ −1R (SL); PM mfe_R 0.99, 30% hit SL. All acted trades have tp_source=dol,
sl_source=sweep_extreme.

**Reading (user's "optimal time to close"):** the payoff is made **early (bars 1–2) or
late (bars 30–45)**; the 3–15 bar window is negative. TP multiple: **1–2R is the flat
optimum; ≥2.5R monotonically destroys expectancy** (fewer, longer trades). Current DoL-TP
(uncapped) mostly realizes < 2R anyway. A time-stop ≈ 30–45 bars (cut the > 45 bar tail,
which is −0.43R net in AM) is the evidence-backed exit change; do NOT raise TP above 2R.

## D4 — Time-in-trade distribution

Acted excl-London: n=287, mean hold **11.8 bars**, median **5 bars** (wall-clock == bars here),
75.6% ≤ 15 min, 89.6% ≤ 30 min. Expectancy vs holding minutes (D4a): AM +0.07R (≤5m),
**+0.61R (5–15m)**, +1.20R (15–30m), −0.00R (30–45m), **−0.43R (>45m)**; PM negative from
15m on. Full table in `tables.md`.

## D5 — Symbol-level acted expectancy (excl-London)

| sym | n_act | cost_R_mean | exp_gross_R | exp_net_R@1.0 | ci_lo | cum_net_R |
| --- | --- | --- | --- | --- | --- | --- |
| NAS100USD | 78 | 0.032 | +0.780 | **+0.751** | **+0.060** | +58.56 |
| ES | 102 | 0.117 | +0.471 | **+0.356** | **+0.032** | +36.35 |
| NQ | 99 | 0.031 | +0.002 | −0.027 | −0.175 | −2.63 |
| GC | 4 | 0.129 | +0.151 | +0.053 | −0.068 | +0.21 |
| SI | 4 | **4.220** | +0.144 | **−3.415** | −3.559 | **−13.66** |

Per symbol × kz (D5b): NQ's AM slice is +0.046R but NQ PM is −0.674R (n=10); SI AM alone
−3.415R/trade because the SI cost model (3.56R AM) dwarfs the 0.14R gross edge.

**Reading.** **Drop SI** (cost >> edge; −13.7R of the +78.8R total). NQ is net-zero
(−2.6R cum, CI spans 0) — candidate to drop or to restrict to AM/p_cal≥0.7; GC has n=4,
no decision possible. NAS100USD + ES carry the entire edge (both ci_lo > 0).

## D6 — Cost sensitivity (acted, excl-London; multiplier on per-kz realistic cost)

| cost_mult | 0.0 | 0.5 | 0.75 | **1.0** | 1.25 | 1.5 | 1.75 | 2.0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| exp_net_R | +0.384 | +0.330 | +0.302 | **+0.275** | +0.247 | +0.220 | +0.192 | +0.165 |
| ci_lo | +0.129 | +0.071 | +0.038 | **+0.004** | −0.031 | −0.064 | −0.100 | −0.134 |
| exp_AM | +0.428 | +0.372 | +0.344 | +0.316 | +0.289 | +0.261 | +0.233 | +0.205 |
| exp_PM | +0.046 | −0.000 | −0.024 | −0.047 | −0.070 | −0.094 | −0.117 | −0.140 |

Breakeven = **3.50×** the realistic cost model (matches the gate's 3.5046R). The pooled
CI lower bound crosses 0 at ≈ **1.1×** cost; AM stays positive to ~1.5×; **PM is negative at
every multiplier ≥ 0.5×** — PM has zero cost cushion.

---

## Ranked implications for W48 (evidence-ranked)

1. **PM killzone: raise the PM act threshold (PM-only p_cal ≥ ~0.7), do not lower it
   globally.** D1b: PM 0.5–0.7 acts are significantly negative (−0.64R, ci_lo −0.95,
   n=17); PM ≥ 0.7 is +0.58R (n=16). D6: PM expectancy is negative at every cost
   multiplier ≥ 0.5×. This is consistent with W46's lesson that uniform alpha_kz ≥ 0.30
   adds exactly the harmful PM 0.5–0.7 slice. A *per-killzone* threshold (Mondrian-style)
   is the evidence-backed change — not a uniform one.
2. **Drop SI from the pool (or re-cost it).** D5: SI net −3.42R/trade at realistic cost
   (cost model 3.56R AM / 5.03R PM / 27.8R London vs 0.14R gross edge), cum −13.7R.
   Secondary: restrict NQ to AM/top-p_cal (NQ PM −0.67R, n=10) or drop NQ (net-zero
   −2.6R). Pool change ⇒ retrain + ADR per gate rules.
3. **Time-stop ≈ 30–45 bars on AM.** D3c/D4: holds > 45 bars are −0.43R net (AM, n=14)
   and the close-exit curve is negative for bars 3–15; the payoff is at bars 1–2 and
   30–45. Also: **keep TP ≤ 2R** — the TP scan degrades monotonically beyond 2.5R
   (−0.24R at 5R). Do not adopt a wider TP.
4. **Cost model accuracy is the binding constraint.** D6: pooled ci_lo crosses 0 at
   ~1.1× the current cost model; breakeven 3.5×. The edge is real but thin relative to
   cost assumptions — prioritize cost-model refinement (spread/fill) over more signal
   features; PM has no cushion at all.
5. **Monday AM concentration (98% of AM net R, ci_lo > 0 only on Monday).** No evidence
   for calendar kills; if anything, W48 should *report* dow-split expectancy (and
   consider dow-aware sizing), not filter — removing non-Monday AM trades costs ~72% of
   n for ~2R of noise.
6. **Edge location vs confidence:** the significant slice is p_cal 0.635–0.746, NOT the
   top decile (top decile +0.04R, ci_lo −0.14, n=172). Any W48 "act more at higher
   confidence" arm should expect the marginal top-decile acts to be ~zero expectancy;
   the W46 quality-ceiling read (18/21 v2) is confirmed.

## Caveats
- n is small in PM (33) and per-symbol cells (GC/SI n=4) — day-block CIs are wide there;
  v4 INSUFFICIENT logic applies to PM (n < 40).
- D3 TP-scan vertical exits credit close-at-bar-60, while the trained label realizes
  vertical exits as 0 (hit mode) — the scan is a counterfactual exit study, not the
  trained P&L; directionally consistent with D3c.
- 292/2336 events use the approximate (interval-midpoint) risk recovery — all flat-window
  events; mfe/mae validation is exact (diff 0) for the remaining 2044, and path stats
  use acted events where 95%+ recover exactly.
