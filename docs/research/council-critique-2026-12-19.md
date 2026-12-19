# Council critique 2026-12-19 — first-principles read on where SBDRL stands, and what to try in W41+

Branch `feat/w41-critique`, main @ `f427791` (post PR #86/#87/#88/#89/#90/#91). Docs-only: this is the
single new file `docs/research/council-critique-2026-12-19.md` (`docs/research/` has no index file —
`docs/index.md` links the directory, not individual reports — so no index line is added). All repo
numbers below are quoted from `evals/baseline.json`, `scripts/eval_gate.py`, `src/sbdrl/train.py`,
`src/sbdrl/labels.py`, `src/sbdrl/eval/metrics.py`, and `docs/council/ROUND20`–`ROUND31`; literature
was re-searched 2026-12-19 (sources in §7). Every recommendation is tagged **DO / DON'T / NEEDS-ADR**
per the ADR rule (AGENTS.md §4: any eval-threshold change is an ADR).

---

## 0. Where we actually stand (precise gate mechanics)

Gate v2 = `scripts/eval_gate.py <metrics.json> --profile v2 --exclude-killzones SB_London --oos <oos.parquet>`
= **21 checks**. With London excluded, the `--oos` recompute rebuilds `cost_sweep[1.0].per_killzone`
over the **2 remaining killzones (AM, PM)**, so the summary check `per_kz_expectancy>=2/3` needs
`ceil(2/3 × 2) = 2` — **the ≥2/3 rule degenerates to "both AM and PM must pass"**. The W37/W40
champion `pool-w37-5sym-shrink-mon-s15-375a56f-…` scores **18/21**, failing exactly:

1. `n_trades>=300` — 277 acted excl-London (PM only 30);
2. `per_kz_expectancy.SB_PM@1.0R` — PM point **+0.069R ≥ 0.05R but `expectancy_ci_lower = −0.612`** (day-block bootstrap over ~30 acted PM trades at the realistic PM cost 0.125R);
3. `per_kz_expectancy>=2/3` — 1/2 (AM passes: +0.304R, ci +0.014).

Everything else passes: pooled +0.278R CI [+0.012, …], pooled PR-AUC CI-lo 0.619 > base 0.459, per-kz
PR-AUC CI-lo pass in both AM (0.716) and PM (0.376), ECE 0.0487 ≤ 0.05, Brier < base, coverage pooled
0.887 and per-kz in [0.85, 0.95], PBO 0.009, DSR 0.9998 with N=95 logged, breakeven 3.48R,
positive-years, constant-folds. Gate **v3** (additive W40 trading block) = 22/25 on the same run
(profit_factor 2.86, calmar 26.9, sortino_ann 16.7, kelly_f 0.51 — all pass; the 3 fails are the v2
ones). Promoted pair (`evals/baseline.json` `variants`): PRIMARY `pool-w30-3sym-m12-vf8-s20-mon-auto-ma20-9bf6dd1`
(n=318, pooled +0.264R CI [+0.045, +0.58], ECE 0.0698 FAIL, PM +0.36 CI −0.51 FAIL) and CALIBRATED
`pool-w37-5sym-shrink-mon-s15-375a56f` (above). **The 18/21 ceiling has held across W21–W40 (80 pool
runs)**; the trio {n≥300, ECE≤0.05, pooled CI>0} has never co-occurred (W36 s15 got ECE+pooled CI at
n=265; W39 m10 got n=311 but pooled CI −0.023).

Two structural facts frame everything below:

- **The gated ECE/Brier/PR-AUC are computed on ALL labeled OOS events, not acted-only**
  (`train.py:1634`: `mask = oos_true >= 0`; `agg_cls = classification_metrics(oos_true[mask],
  oos_proba_cal[mask])`; the gate `--oos` per-kz classification likewise runs on `kept`, not `acted`).
  Only the cost-sweep/expectancy/n_trades checks are acted-only.
- **The act rule is conformal singleton {win} ∧ p_cal ≥ p_thresh**, tuned on the pooled
  purged/embargoed val tails (`train.py` "ONE act rule"); W39 added an optional meta gate
  `act = primary_act ∧ meta_p ≥ τ` which dropped **0/408** OOS acts (gate-identical 18/21).

---

## 1. The PM killzone blocker: why PM ci>0 never clears while AM is solid

**What the data says.** Acted PM trades sit at **~26–33 per wave** against a PM base rate ~0.246. PM
point expectancy has been positive in most arms (+0.069 base; +0.391 at the 16:00 cap with n=18;
+0.347 beta-meta with n=11–12), but the day-block bootstrap CI lower bound is **−0.51 to −0.83** —
the CI half-width (~0.6–0.8R) is 2–10× the point estimate. This is a **statistical-power wall, not
evidence of no edge**: Bailey & López de Prado's MinTRL analysis ("Pseudo-mathematics and financial
charlatanism", AMS Notices 2014 / SSRN 2308659; SSRN 2507040) shows that with n≈30 autocorrelated
trade outcomes a 95% CI on expectancy cannot clear zero unless the Sharpe is implausibly high, and
block bootstrap undercovers at small n. AM clears because it has ~247 acted trades.

**(a) Afternoon liquidity/volume decay.** The 14:00–15:00 NY window sits at the bottom of the
intraday U in ES volume/volatility (high at 9:30 open and 15:00–16:00 close, lull at midday;
Örebro Univ. WP 14/2025, oru.se wp-14-2025.pdf; Brown, "Intraday Microstructure Dynamics of
E-mini S&P 500", SSRN 6847024 — L-shaped liquidity decay through the session; AB
Kozyreva "Intraday Trading Invariance in E-mini S&P 500", nes.ru/aobizhaeva/ABKO-intradayinv.pdf).
Thin afternoon liquidity ⇒ fewer clean sweeps, more stop-runs, higher outcome variance per trade —
exactly what inflates the PM CI. Compounding this, **W40 showed the PM winners materialize after
15:30 NY** (hard 15:30 cap flips PM to −0.218; 16:00 cap gives the best PM point +0.391 but n=18),
so the PM edge is late-arriving by nature and the 60-bar vertical barrier is doing real work.

**(b) News-event clustering at 14:00.** The PM window opens **exactly at the FOMC statement release
(14:00 ET, 8 meeting days/year)** — Lucca & Moench, "The Pre-FOMC Announcement Drift", JF 2015:
vol/volume suppressed before the release, a drift into it, and a sharp jump at the announcement,
unique to FOMC among macro releases. CPI/PPI/NFP print at 08:30 ET — *before* the 10:00 AM window
opens, so the AM window trades the post-release drift while the PM window trades *into* the release
on event days. Event days break the exchangeability that Mondrian conformal and the day-block
bootstrap assume (Barber, Candès, Ramdas, Tibshirani, "Conformal Prediction Beyond Exchangeability",
AoS 2023 / arXiv:2202.13415 — validity is marginal within groups under exchangeability; conditional
coverage is impossible distribution-free; under drift you need ACI — Gibbs & Candès 2021,
arXiv:2107.07048, and the anytime-valid/temporal-CP line already in `lit-review-2026-12-18.md`
(arXiv:2611.20905, 2604.13253, 2507.05470, 2511.13608)). Our PR #88 `news_` features (FOMC-day
flag, event-in-killzone, minutes-to-next-event) are the direct, leak-free attack on this — and
**no wave has enabled them yet** (all W40 runs are 108 feats).

**(c) Conformal under small n per class.** Mondrian gives group-conditional coverage only under
within-group exchangeability, with the ⌈(1−α)(n+1)⌉/n quantile correction (Vovk et al. 2005,
*Algorithmic Learning in a Random World*); at n≈30 calibration scores the quantile is the 28th of 30
— valid but high-variance, and any regime shift (PM news clustering, afternoon liquidity decay) voids
it. **Asymmetric alpha per killzone is the wrong lever for this blocker**: raising PM α widens PM
sets → *fewer* PM singletons → even fewer PM acts → lower n → wider expectancy CI. Lowering PM α
buys acts but at the cost of expectancy (W38: looser margin buys n, kills PM CI). The conformal side
is not what's failing; the **expectancy CI's power** is.

**Gate redesign options (all NEEDS-ADR — eval-threshold change, AGENTS.md §4; implement as a NEW
profile, never edit v1/v2/v3):**

| option | mechanics | risk |
|---|---|---|
| **A. Three-valued per-kz verdict (RECOMMENDED)** | profile v4 keeps all 21 v2 checks byte-identical, but per-kz expectancy checks emit PASS / FAIL / **INSUFFICIENT** when `n_kz < n_min` (pre-register n_min=50; report point+CI, don't gate). Summary `>=2/3` counts PASS only, and the overall verdict becomes CONDITIONAL PASS with the insufficient cells listed. | Goalpost-moving accusation — mitigate by ADR + pre-registration + v2/v3 untouched (the v3-additive precedent). Insufficient ≠ pass: we still don't claim PM edge. |
| B. Min-n waiver with wider CI | at n_kz < 50 use a 99% CI instead of 95% | Self-defeating: wider CI makes ci>0 *harder*. The CI is already honest; the problem is power. DON'T. |
| C. Pooled-only expectancy gating | drop the per-kz expectancy checks, keep per-kz PR-AUC ≥2/3 (both pass today) → 20/21, only n≥300 fails | Removes the only per-kz *trading* evidence; exactly the silent goalpost move the ADR rule exists to prevent. Only as pre-registered v4 with rationale, not ad hoc. |
| D. Asymmetric Mondrian α (AM 0.10 / PM 0.15–0.20) | wider PM sets, more conservative PM acts | Wrong direction for ci>0 (fewer PM acts, lower n). DON'T as a PM fix; MAY be justified for coverage honesty under drift (with ACI). |
| E. Report PM as "insufficient evidence" without a new profile | doc-only: gate output already prints point+CI; council reads PM as unproven | Zero code risk, zero gate change; but no mechanical enforcement. DO as the interim convention, superseded by A when ADR'd. |

**Ranked recommendations (Q1):** **DO** adopt option E now and file the ADR for option A (v4
three-valued per-kz, n_min pre-registered) — this stops the 18/21 ceiling from being misread as
"PM fails" when it actually means "PM n≈30 cannot yet resolve +0.07…+0.39R"; **DO** attack PM
*density and expectancy* with the already-landed levers — news on/off ablation (PR #88, FOMC-day in
the PM window), ote_/sess_ ablation (PR #90), per-kz `p_thresh` (W33 `mondrian_pthresh`) tuned on val
only; **DO** add ACI per killzone (already plumbed via `--adaptive-conformal`) for coverage honesty
under PM drift; **DON'T** waive or widen the PM ci>0 threshold silently (B/C ad hoc); **DON'T**
use asymmetric α to "fix" PM (D); **NEEDS-ADR** any change to the v2/v3 check set or thresholds.

---

## 2. Selection bias: is acted-only ECE the right target?

**Repo fact:** the gated ECE (0.0487 on the champion) is **all-events** ECE; acted-only ECE is not
computed anywhere (the `--oos` per-kz classification also runs on all kept events).

**Theory.** In the population limit, calibration `E[Y|p]=p` **is preserved under selection on p
alone**: Y ⊥ 1{p≥t} | p, so E[Y | p ∈ bin, p ≥ t] = E[p | p ∈ bin, p ≥ t] — thresholding a *perfectly*
calibrated score keeps it calibrated within the acted region (Guo et al. 2017, "On Calibration of
Modern Neural Networks"). Two finite-sample caveats break the guarantee in practice: (i) p̂ is
estimated, and selecting on the *estimated* score induces selection bias unless the calibration set
is thresholded identically — this is exactly **selective conformal / selective calibration**
(arXiv:2301.00584, "Selective Conformal Inference with False Coverage-statement Rate Control";
arXiv:2208.12084, "Calibrated Selective Classification"); (ii) our act rule selects on the
**conformal set** (singleton {win}), which depends on all class scores, not just p_win — so only
marginal (per-kz) coverage is guaranteed, not conditional-on-acted. APS/RAPS (Romano et al. 2020,
arXiv:2006.02544; Angelopoulos et al. 2021, arXiv:2009.14715) shrink sets → more singletons → higher
act rate (the n≥300 lever) but the same caveat applies to the acted subset.

**Implication:** all-events ECE is the *right primary gate target* (it's what the calibrator
optimizes and what Mondrian guarantees marginally); acted-only ECE at n=277 is a **noisy secondary
diagnostic, not a gate** — selecting on p̂ + set keeps it calibrated in expectation but with wide
sampling error. **Ranked recommendations (Q2):** **DO** keep all-events ECE ≤ 0.05 as the gate (as
today); **DO** add acted-only ECE + selective-conformal (threshold-the-calibration-set-too) coverage as
*reported* diagnostics in metrics.json, and test RAPS/APS (`--conformal-method raps` is plumbed,
untried) for singleton rate toward n≥300; **DON'T** gate on acted-only ECE alone (small-n noise
would flip the verdict run to run); **NEEDS-ADR** if the ECE gate population ever changes
(all-events → acted).

---

## 3. Pure-SB first principles: spec-vs-implementation audit

**Canonical SB (docs/strategy.md, from the owner's ICT notes):** liquidity sweep + MSS + FVG inside
one of three fixed 60-min NY windows; entry on retrace into the FVG; SL at the sweep extreme; TP at
the opposing DoL; minimum framework 10 pts ES / 15 pips FX; DOL from prior session/week. **Volume is
NOT in the entry definition** (it appears in the MMXM playlist only as *confluence*).

**Audit of the implementation:**

| strict-SB criterion | implementation | status |
|---|---|---|
| killzone window (time) | `SB_London/AM/PM` flags, IANA tz; event members must be in-kz (`require_killzone_members=True`) | ✅ strict |
| sweep → MSS → FVG, causal order | `confluence_events` (`labels.py:463`): `sweep < mss < fvg` within `window` bars | ✅ strict |
| entry on FVG retrace | `entry_mode="fvg_retrace"` default, fill at zone edge (`labels.py` docstring) | ✅ strict (variants `fvg_bar`/`tick<n>`/`ote*` exist, default off) |
| SL at sweep extreme | `sl_mode="sweep_extreme"` in the champion label `w45_slsweep_tpdol` | ✅ |
| TP at opposing DoL | `tp_mode="dol"` in the same label | ✅ |
| min framework (10 pts ES) | `min_move_atr` exists, **default 0 = OFF**; `min_dol_range_pts` (dr10) exists, **default OFF** (W21 dr10 cell was good: 15/21, PM +0.425 point, n=248 kept) | ⚠️ implemented but off; W16's *distance* axis `min_dol_r` REJECTED (n 248→15) — don't confuse the two |
| DOL | `add_dol_map` (PDH/PDL, prev-week, session, equal-H/L, HTF FVG) | ✅ |
| **volume** | **not in the event; enters only as features** — microstructure volume block `ofi`, `ofi_slope_20`, `signed_vol_20`, `poc_dist_atr`, `vol_pctile_session`, `illiq_amihud`, `vwap_dev`, volume-weighted session VWAP (`microstructure.py`) | ⚠️ where it "crept in": the feature set, not the event |
| added confluence beyond strict SB | `news_` (19, PR #88), `ote_`/`sess_` (43, PR #90), premium/discount, FVG metrics, MSS displacement, sweep quality, `htf_` (dropped every wave), temporal/fracdiff | ⚠️ confluence layers, all ablatable by prefix |

**Audit finding:** the W19 "pure-SB" ablation dropped `htf_,vol_,ofi,poc_,signed_vol` — but
`illiq_amihud` and `vwap_dev`/`vwap_session_dev_atr` are volume-derived and **survived** (prefix
mismatch), so that ablation was not fully pure. Its result stands directionally though: on ES,
pure-SB keeps the *ranking* edge (PR-AUC CI-lo 0.538/0.527 > base 0.483/0.474) but nets ≈ 0
(−0.018/−0.001) vs the volume-featured champion +0.146R; on NAS (synthetic volume) pure-SB alone nets
+1.005R. ROUND21 verdict: **SB geometry is the ranking signal; volume/microstructure is a
confluence layer that converts ranking into net expectancy on real-volume data** (consistent with
the MMXM playlist: volume as confluence, never as trigger). External literature agrees that the
textbook concepts alone don't pay: Mahadzva, "Smart Money or Costly Folklore?" (SSRN 7430998) — G10 FX,
ICT/SMC rules don't work as taught and liquidity sweeps predict *continuation*, not reversal; Barot,
"Fair Value Gaps Work — Until You Try to Trade Them" (SSRN 7148099) — FVG reaction ~5pp above random
but no tradeable edge; 2026 preprint — six ICT/SMC rules under walk-forward + permutation tests, no
evidence as literally taught (sweeps → continuation). Our own `docs/research/inbox/ml-research.md`
already recorded ~50% raw FVG win rate after costs. The confluence (sweep+MSS+FVG+killzone+DoL) is the
hypothesis — and the ML feature layer is where any residual edge must live.

**Minimal strict-SB event definition (recommendation):** keep the champion label
`w45_slsweep_tpdol` and turn ON the two ICT filters that exist but default off — `min_move_atr ≈ 4`
(10 pts ES at AM ATR ≈ 4·ATR) and `min_dol_range_pts = 10` (dr10) — with entry `fvg_retrace`. That is
the strict-SB event set.

**Ranked recommendations (Q3):** **DO** run one strict-SB-only control arm on the 5sym pool:
labels `w45_slsweep_tpdol_dr10` + `min_move_atr≈4`, features with **all** non-ICT-geometry groups
dropped with a *corrected* prefix list (`news_, ote_, sess_, htf_, vol_, ofi, poc_, signed_vol,
illiq_, vwap_, frac_, overnight`) — expectation from W19 + the external ICT literature: fewer,
purer events, ranking-only on ES → treat as a **falsification/control**, not a promotion candidate;
**DON'T** re-litigate "pure SB pays on ES" — three independent bodies of evidence say it doesn't;
**DON'T** reuse the W16 `mindol` *distance* axis (it collapsed n 248→15) — dr10 (pool *range*) is the
correct form of the ICT minimum and already showed PM +0.425 point in W21; **NEEDS-ADR** turning
`min_move_atr`/`min_dol_range_pts` on in the default label config (label-contract change), or adding
`news_`/`ote_`/`sess_` to the promoted feature contract.

---

## 4. Hybrid: 1h ARIMA/GARCH directional bias as a filter on 1m SB signals

**What we already ran (don't re-run):** W16/ADR-0013 1h ARIMA-by-AIC + GARCH(1,1)/EGARCH bias arms on
the ES champion (`src/sbdrl/eval/ts_bias.py`): `car_agree` (1h ARIMA sign agrees) raised precision
(per-kz 0.71–0.82) but cut n 163→51 and netted **−0.280**; `same` raised per-trade expectancy ~28% but
was **unstable across runs** (W18: `same` −0.024R vs base +0.146R, sign flips); `same_soft` was
byte-identical to `same` (conf threshold never bound); `opp` (contrarian) is dead (+0.036 at n=13).
W18 kill-criteria triggered → **the hard 1h-bias filter is NOT shipped**; `ts_bias.py` is
diagnostic-only. W39 meta-labeling (which is the soft version) dropped 0/408 acts with the current
thin meta features [p_cal, set_size, cost_R, kz one-hots].

**Literature.** Multi-timeframe "trend filter on lower-timeframe entries" evidence is mostly
practitioner-grade (claimed 15–25% win-rate gains; e.g., Romao Adey, Longdom 2025); the academic trend
literature (Clare et al. 2013; Zakamulin 2017) finds daily/monthly trend signals broadly similar — i.e.,
HTF adds a *filter*, not a forecast edge. Where GARCH genuinely helps academically is **volatility
timing, not direction filtering**: Daniel & Moskowitz, "Momentum Crashes" (JFE 2016) — GJR-GARCH
vol forecasts time momentum and roughly double its Sharpe, because momentum crashes are
high-vol-after-decline states. That maps to our vol-regime features (`atr_pctile_20d` etc.), not to a
sign filter on 1m signals. For combining a HTF *statistical* forecast with a LTF pattern signal, the
honest summary is: no strong academic evidence that a 1h ARIMA sign filter improves 1m pattern
entries; our own W16–W18 evidence says it trades n for precision and is unstable.

**Cheapest informative test (no retrain needed first):** on the **frozen W37 OOS parquet**, join the
already-computed 1h bias (`--job ts-arms` machinery) and evaluate the three arms (same / opp /
same∧conf) against the frozen acted set — this is exactly what W17/W18 did, and it falsified the
hard filter. The remaining cheap, informative test is a **meta-labeler v2 with richer features**
(per the W39 follow-up note): add `bias_conf`, fold-ensemble std, `dist_dol_R`, spread, `cost_R` to
the meta GBM instead of the hard filter — one retrain on the 5sym pool, gate v2+v3, expect it to
drop a few PM losers if the bias carries PM-specific information.

**Ranked recommendations (Q4):** **DO** meta-labeler v2 with the richer feature set (one run, cheap,
ADR-0002-safe — the side stays the frozen GBM; AFML ch.3 §3.6–3.7); **DO** keep `ts_bias.py` as a
diagnostic (report act∧same vs act∧opp per wave); **DON'T** ship a hard same/opposite 1h-bias filter
(W18 falsified: unstable sign, n collapse); **DON'T** use the 1h GARCH *vol* forecast as a direction
filter — if anything, use it for vol-regime sizing (but see §5: sizing at b<1 shrinks); **NEEDS-ADR**
if any ts-bias signal becomes part of the advisor's act rule (model-contract change).

---

## 5. Exit / management: what the literature says and how to rank exits

**Our own evidence (W40, ROUND31):** hard exit caps are **REJECTED** — the default AM 12:30 / PM 15:30
cap collapses the wave to 13/21 (PM point flips to −0.218) because **PM winners arrive after 15:30**;
even the loosest cap (PM 16:00) only reaches 16/21 (PM +0.391 ci −0.721, n=18, pooled ci −0.024).
Kelly/conf-Kelly sizing is **REJECTED for now** because pooled val payoff b≈0.557 < 1 → half-Kelly
shrinks to mean size 0.17R and cuts sized cum_R +77.1R → +9.3R. Breakeven cost is 3.48R vs realistic
0.11–0.13R, so **cost is not the binding constraint; time is**.

**Literature.** Intraday predictability in index futures is strongest at the 30-min+ horizon —
"Intraday Momentum: the first half-hour return predicts the last half-hour return" (SSRN 2440866;
gross Sharpe ≈ 0.9 pre-cost) and "Hedging demand and market intraday momentum" (JFE 2021) — while
1–5 min signals are microstructure-noise and cost dominated, and mean reversion dominates at the
very shortest horizons. Practical read for our 1-min SB events: exits should be anchored to
*structural* levels (SL/TP/VWAP) or to a horizon of tens of minutes, not to clock caps; and the
close-period uptick (15:00–16:00 NY) is where PM resolution happens — consistent with W40.

**Ranked by expected value:**

1. **DO keep the status quo: vertical 60-bar barrier + SL at sweep extreme + TP at DoL/2R** (the
   champion label). W40 falsified caps; the literature says patience (tens of minutes) is where the
   afternoon edge lives.
2. **DO (free) MFE/MAE path analysis on the frozen OOS**: when do PM trades hit TP (median bars,
   % resolving after 15:30)? MFE/MAE in R are already recorded per label — zero-cost diagnostic that
   directly sizes the PM power problem. No ADR (reporting only).
3. **DO test a VWAP-reclaim exit as an advisory label variant** (session-VWAP deviation feature
   `vwap_session_dev_atr` already exists): exit when price reclaims session VWAP, vs the vertical
   barrier — principled (VWAP = auction fair value; reclaim = thesis invalidated) and matches the
   30-min-horizon literature. Gate it as a variant, compare v3.
4. **DON'T** hard time caps (W40), **DON'T** Kelly sizing until per-event b is estimated from
   distance-to-TP/DoL (W40 follow-up; b≈tp_r≥1 would flip f* positive) — **NEEDS-ADR** before any
   sizing promotion (gate currently reads unit-size rows by contract).
5. **NEEDS-ADR** any change to the gated label semantics (exit caps/vertical/TP-SL are the gate's
   input contract).

---

## 6. W41+ agenda — consolidated DO / DON'T / NEEDS-ADR

**DO (in priority order):**
1. **News on/off ablation on the 5sym pool** (`--extra-drop-cols news_` vs W40 base) — PR #88 landed
   leak-free but is in no wave; FOMC-at-14:00 sits inside the PM window, so this is the most direct
   attack on the PM blocker (§1b).
2. **ote_/sess_ ablations** per the PR #90 plan (`--extra-drop-cols ote_,sess_`) on the same base.
3. **Gate v4 ADR + implementation**: three-valued per-kz expectancy verdict (PASS/FAIL/INSUFFICIENT
   at pre-registered n_min), v1/v2/v3 byte-untouched; interim convention: council reads PM ci as
   "insufficient evidence", not "fail" (§1).
4. **Strict-SB-only control arm** (dr10 + min_move_atr labels, corrected full prefix drop incl.
   `illiq_`,`vwap_`) as falsification/control (§3).
5. **RAPS/APS conformal + selective-conformal acted-coverage diagnostics**; ACI per killzone
   (`--adaptive-conformal`) for PM drift (§1c, §2).
6. **Meta-labeler v2** with richer features (`bias_conf`, ensemble std, `dist_dol_R`, spread) (§4).
7. **Free diagnostics on frozen OOS**: PM MFE/MAE post-15:30 path analysis; acted-only ECE report (§2, §5).
8. **Per-event b** from distance-to-TP/DoL, then re-test kelly_p (§5).

**DON'T (evidence-backed rejections):** hard exit-time caps (W40); Kelly/conf-Kelly at pooled b<1
(W40); beta calibration (W39, ECE 0.0563 — shrink+Mondrian stays); per-killzone GBMs (W35); hard or
soft 1h-bias act filter (W16–W18, unstable, n collapse); `mindol` distance axis (W16, n→15); 9:30-gap
standalone claims (W20 gap930 falsified: 48.8% ES, top-quartile 31.6%); longer-OOS-span via shorter
train (W38 rejected); looser global margin to buy n (W38/W39: kills pooled/PM CI); asymmetric α as a
PM-expectancy fix (§1c); acted-only ECE as the gate (§2); silently waiving PM ci>0 (§1).

**NEEDS-ADR (eval-threshold / contract changes):** gate v4 or any v2/v3 threshold edit; default-on
`min_move_atr`/`min_dol_range_pts` (label contract); adding `news_`/`ote_`/`sess_` groups to the
promoted feature contract; any sizing promotion (gate reads unit-size rows by design); any ts-bias
signal in the act rule.

---

## 7. Sources

Repo (read 2026-12-19, main @ f427791): `AGENTS.md`; `docs/strategy.md`; `docs/research-plan.md`;
`docs/council/ROUND20_W19-W20.md` (pure-SB ablation, gap930, kz-control), `ROUND21_W22-W25.md`
(dr10 cells), `ROUND26_W35`–`ROUND31-w40.md` (shrink+Mondrian, s15, W37 FINAL, W38, W39 meta/beta,
W40 caps/sizing, ceiling 18/21 across W21–W40); `docs/research/lit-review-2026-12-18.md`,
`lit-synthesis-2026-12-17.md`, `exit-sizing-2026-12-19.md`, `news-features-2026-12-19.md`,
`ote-session-features-2026-12-19.md`, `trading-metrics-spec-2026-12-19.md`,
`docs/research/inbox/ict-playlists-2026-12-17.md`, `ict-sb-validation-spec-2026-12-17.md`,
`ml-research.md`; `evals/baseline.json`; `scripts/eval_gate.py` (v1/v2/v3 check sets,
`per_kz_expectancy>=2/3` = ceil(2/3·|kz present|) — 2/2 after London exclusion; `--oos` recompute);
`src/sbdrl/train.py` (act rule, `mask = oos_true >= 0` all-events classification, W39 meta);
`src/sbdrl/labels.py` (`confluence_events`, `triple_barrier_label`, ConfluenceConfig defaults);
`src/sbdrl/config.py` (`ConfluenceConfig`); `src/sbdrl/features/microstructure.py` (volume block),
`features/__init__.py` (FEATURE_GROUPS), `features/news.py`, `features/ote.py`;
`src/sbdrl/eval/metrics.py` (`classification_metrics`, `expected_calibration_error`);
`src/sbdrl/eval/ts_bias.py`, `docs/adrs/0013-w16-1h-ts-bias-htf-ref-mindol.md`.

Literature (web, 2026-12-19):
- Lucca & Moench, "The Pre-FOMC Announcement Drift", *J. Finance* 70(1), 2015 (JF2015 pdf) — pre-announcement drift, vol/volume suppression then jump at the 14:00 ET release; unique to FOMC.
- Örebro Univ. School of Business WP 14/2025 (oru.se …/wp-14-2025.pdf) — U-shaped intraday vol/volume ES/NQ; Brown, "Intraday Microstructure Dynamics of E-mini S&P 500 Futures", SSRN 6847024 — liquidity decay; Kozyreva, "Intraday Trading Invariance in E-mini S&P 500 Futures" (nes.ru/aobizhaeva/ABKO-intradayinv.pdf).
- Barber, Candès, Ramdas, Tibshirani, "Conformal Prediction Beyond Exchangeability", *Ann. Statist.* 51(2), 2023, arXiv:2202.13415 — marginal vs conditional validity; Mondrian = within-group exchangeability; Vovk, Gammerman, Shafer, *Algorithmic Learning in a Random World*, 2005 — ⌈(1−α)(n+1)⌉/n quantile; Gibbs & Candès, "Adaptive Conformal Inference Under Distribution Shift", 2021, arXiv:2107.07048 (ACI); anytime-valid/temporal CP: arXiv:2611.20905, 2604.13253, 2507.05470, 2511.13608.
- Romano, Patterson, Candès, "Classification with Valid and Adaptive Coverage", NeurIPS 2020, arXiv:2006.02544 (APS); Angelopoulos et al., "Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control", 2021, arXiv:2009.14715 (RAPS).
- Selective calibration/conformal: arXiv:2301.00584 (FCR control), arXiv:2208.12084 (calibrated selective classification); Guo et al., "On Calibration of Modern Neural Networks", ICML 2017.
- Bailey & López de Prado, "Pseudo-mathematics and Financial Charlatanism", *Notices AMS* 2014 / SSRN 2308659; SSRN 2507040 — small-n CI undercoverage, MinTRL, block bootstrap.
- Mahadzva, "Smart Money or Costly Folklore? A Systematic Evaluation of ICT/SMC Trading Rules in G10 FX", SSRN 7430998 — ICT rules don't work as taught; sweeps → continuation; Barot, "Fair Value Gaps Work — Until You Try to Trade Them", SSRN 7148099; 2026 preprint, six ICT/SMC rules under WFO/permutation on intraday FX — no evidence as literally taught.
- Romao Adey, "Using Multiple Timeframe Analysis for Sharper Entries", Longdom 2025 (practitioner-grade MTF filter claims); Clare et al. 2013; Zakamulin 2017 (HTF trend signals similar across horizons); Daniel & Moskowitz, "Momentum Crashes", *JFE* 2016 — GJR-GARCH vol-timing doubles momentum Sharpe (vol scaling, not direction filter).
- "Intraday Momentum: The First Half-Hour Return Predicts the Last Half-Hour Return", SSRN 2440866; "Hedging Demand and Market Intraday Momentum", *JFE* 2021 — 30-min-horizon intraday predictability strongest in index futures; 1–5 min signals cost/noise dominated.

*Date: 2026-12-19 (UTC). Author: council critique agent, branch `feat/w41-critique`. Docs-only change:
this file only.*
