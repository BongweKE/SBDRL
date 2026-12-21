# W44 arms — EV act rule (`--act-rule ev`), pipeline-audit DO-NEXT #1 — 2026-12-19/21

Branch `feat/w44-actrule`, code sha `ac3402f` (PR **#105**, open). Part 1 implemented the EV act rule
(`act iff p_cal*b_e*ev_mult > (1-p_cal)+cost_R`, `b_e = min(dist_dol_R, tp_r)` from entry-time
`dist_dol_buy_R`/`dist_dol_sell_R`, `cost_R` = pooled per-(symbol,killzone) cost model; design:
`docs/research/w44-actrule-2026-12-19.md`). Part 2 ran 5 arms on Modal at `ac3402f` (train+eval
budget 5/5 used; two `features-pool` label merges are CPU concat jobs, not train/eval runs). All gates
run locally in this worktree, excl-London with the `--oos` recompute, N=95 (`--matrix-size 95` at
eval):

```bash
PYTHONPATH=src .venv/bin/python scripts/eval_gate.py runs/<run_id>-metrics.json --profile v2 \
  --exclude-killzones SB_London --oos runs/<run_id>-oos.parquet
PYTHONPATH=src .venv/bin/python scripts/eval_gate.py runs/<run_id>-metrics.json --profile v4 \
  --exclude-killzones SB_London --oos runs/<run_id>-oos.parquet
```

Gate outputs: `/tmp/w44-gates/<run_id>-{v2,v4}.txt` (agent scratch; rerun the commands above to
reproduce). Machine-readable: `docs/analysis/w44/w44-arms.json`.

## 0. Setup

- **Base config (W42/W43 news-only cell, copied from `runs/pool-w41-5sym-s15-a4dropall-...-config.json`):**
  5sym pool v2 `features_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet` (239 cols) +
  `labels_pool_..._v2.parquet` (2531 events) on `sbdrl-data/processed`;
  `--symbol POOL --dataset syncster-data/historical-market-data --gpu L40S --train-days 365
  --step-days 15 --val-folds 8 --min-train-events 30 --alpha-margin 0.12 --min-act-rate 0.20
  --cal-method shrink --cal-mondrian --extra-drop-cols htf_,ote_,sess_` (news-only, 127 feats;
  note: the task said "news-only = --extra-drop-cols ote_ sess_" — the W42/W43 "news-only" cell is
  `htf_,ote_,sess_` (W41 A3, 127 feats), which is what "base config as W42/W43" means, so that is
  what was run); eval `--job eval --matrix-size 95 --symbol POOL`. 223 WFO folds per arm (D4: 1908
  events at window 30).
- **Label variants (D3/D4)** via the existing variants machinery: per-symbol
  `labels_<s>_w45_tp15_slsweep_tpdolr.parquet` and `labels_<s>_tp30.parquet` (already on the volume
  from the W43 `--job features --variants` runs) merged with
  `--job features-pool --symbols ES,NAS100USD,NQ,GC,SI --label-suffix w45_tp15_slsweep_tpdolr` and
  `--label-suffix tp30` (both EXIT=0; 2531 and 1908 pool events; identical 5sym merged cost model,
  so `features_label_summary_POOL.json` was unchanged in content). D3 = w45, tp_r=1.5, sl=sweep,
  tp_mode dol_r (`--ev-tp-r 1.5`); D4 = `tp30` cell = window 30, tp_r=3.0, sl=atr 1.0, fixed 3R TP
  (`--ev-tp-r 3.0`) — **confound: no `w45_tp30` combo exists in `VariantsConfig.extra_combos`, so
  D4 also moves the confluence window 45→30** (1908 vs 2531 events).
- **EV wiring verified on the runs:** `config.json` carries `act_rule_mode="ev"`, `ev_mult`,
  `ev_tp_r`, `ev_cost_source="pooled_by_symbol"`; `metrics.json[tuning]` carries `act_rule="ev"`,
  `ev_mult`, and grid rows keyed by `mult`; `acted_rule.act_rule_mode/ev_mult` recorded per arm.

## 1. Arms

| arm | lever | labels | act-rule flags | alpha-kz |
|---|---|---|---|---|
| D1 | ev, mult 1.0 (base alpha) | `_v2` | `--act-rule ev --ev-mult 1.0` | — |
| D2 | ev + PM alpha override above grid+margin | `_v2` | `--act-rule ev --ev-mult 1.0` | `SB_PM=0.35` |
| D3 | label tp_r=1.5 sl=sweep (dol_r) + ev | `w45_tp15_slsweep_tpdolr` | `--act-rule ev --ev-mult 1.0 --ev-tp-r 1.5` | — |
| D4 | label tp_r=3 sl=atr1.0 (3R fixed) + ev | `tp30` | `--act-rule ev --ev-mult 1.0 --ev-tp-r 3.0` | — |
| D5 | ev mult 0.8 + PM alpha 0.35 | `_v2` | `--act-rule ev --ev-mult 0.8` | `SB_PM=0.35` |

Tuned (pooled val tails): D1/D2/D3/D4 selected `alpha=0.05, ev_mult=1.0` (EV act is independent of
alpha — the sets only feed coverage — so all alpha rows act identically; the tuner's alpha choice
is now coverage-only). D2/D5 `alpha_kz={SB_PM:0.35}` → PM `alpha_eff=0.23` (above the 0.08 floor,
per the W43 finding) but `constraints_met=False` (PM coverage 0.77 < band). Val net R at the
per-event cost: D1/D2 −9.8, D3 −37.8, **D4 +514.9**, D5 +146.7.

## 2. Results — gate v2 (21 checks) and v4 (three-valued per-kz, ADR-0016), excl-London `--oos`, N=95

| arm | run_id (suffix) | v2 | v4 | n (AM/PM) | pooled expR (ci_lo) | AM expR (ci_lo) | PM expR (ci_lo) | ECE | PBO | DSR | breakeven | v4 per-kz line |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| champion ref (W37 s15) | `375a56f-20261218-212115` | 18/21 | 19/20 | 277 (247/30) | +0.278 (+0.012) | +0.304 (+0.014) | +0.069 (−0.612) | 0.0487 | 0.009 | 0.9998 | 3.48R | PM n=30<40 INSUFFICIENT |
| D1 ev mult 1.0 | `d1-ev-ac3402f-20261221-132848` | 8/21 | 8/21 | **925** (697/228) | −0.108 (−0.221) FAIL | −0.006 (−0.143) FAIL | −0.421 (−0.595) FAIL | 0.0440 | 0.738 | 0.0001 | −0.87R | 0 PASS/2 FAIL/0 INSUFF (AM n=697, PM n=228) |
| D2 ev + SB_PM=0.35 | `d2-ev-pm35-...-132850` | 9/21 | 9/21 | 925 (697/228) | −0.108 (−0.221) | −0.006 (−0.143) | −0.421 (−0.595) | 0.0440 | 0.738 | 0.0001 | −0.87R | identical to D1 on every act-dependent check |
| D3 tp15 slsweep dolr + ev | `d3-ev-tp15-...-132851` | 8/21 | 8/21 | **980** (692/288) | −0.084 (−0.147) | −0.022 (−0.096) | −0.233 (−0.360) | 0.0476 | 0.675 | 0.0002 | −0.42R | 0/2 FAIL |
| D4 tp30 (3R, atr) + ev | `d4-ev-tp30-...-132852` | 8/21 | 8/21 | **600** (307/293) | **+0.104 (−0.060)** | **+0.235 (+0.005) PASS** | −0.032 (−0.257) FAIL | 0.1008 FAIL | 0.137 | 0.268 | **2.72R** | AM PASS n=307 / PM FAIL n=293, 0 INSUFF |
| D5 ev mult 0.8 + SB_PM=0.35 | `d5-ev08-pm35-...-132852` | 9/21 | 9/21 | 726 (556/170) | −0.062 (−0.201) | +0.044 (−0.120) | −0.407 (−0.612) | 0.0440 | 0.632 | 0.0010 | −0.08R | 0/2 FAIL |

`n` = acted trades at the realistic per-kz cost after the excl-London filter (gate `n_trades>=300`
row); AM/PM from `metrics.json[acted_rule][per_killzone]` (matches the gate's per-kz n exactly).

## 3. Verdicts

1. **Did EV-act reach n>=300 with pooled ci_lo>0 (v4 20/20)? n>=300 YES (all 5 arms: 600-980, the
   check PASSES everywhere — the EV rule massively raises act density vs the champion's 277), but
   pooled ci_lo>0 NO on 4/5 arms; v4 20/20 NO (all arms FAIL 8-9/21). Best pooled ci_lo is D4
   −0.060. The EV rule with mult 1.0 over-acts: `p > (1+cost)/(1+b*mult)` acts from p≈0.37 (b=2),
   and at the realistic per-kz cost (SI 3.6-5R, London 1.2-27.8R) the extra ~650 trades are net
   negative (pooled −0.108R on D1, PBO 0.738, breakeven −0.87R). The val tuner saw the same
   (val net R −9.8 on D1) — there was no positive-EV grid point at mult∈{0.8,1.0,1.2} on the w45
   labels. **Not promotable**; champion remains `pool-w37-5sym-shrink-mon-s15-375a56f-20261218-212115`;
   `evals/baseline.json` untouched.
2. **Did PM n rise above 40 / ci_lo>0 with alpha 0.35? n YES (228-293, far above 40 — PM is no
   longer INSUFFICIENT, it is a powered FAIL), ci_lo>0 NO (best −0.257 on D4). Key structural
   finding: under the EV rule `alpha_kz` is **inert on acting** — the EV inequality does not use the
   conformal sets, so D2 is bit-identical to D1 on every act-dependent check (only coverage rows
   moved; PM coverage fell out of band → `constraints_met=False`). The W43 "alpha override must be
   above grid+margin to widen acting" lever does not transfer to the EV rule; PM power must come
   from the EV inequality itself (mult / b_e / cost), not from alpha.
3. **Which label variant helps? D4 (`tp30`: tp_r=3, sl=atr 1.0, fixed 3R TP — at window 30) is the
   only arm with positive pooled expectancy (+0.104R) and a PASSING AM cell (+0.235, ci_lo +0.005,
   n=307), breakeven 2.72R, positive_year_fraction 1.0, PBO 0.137, DSR 0.268 — but PM still fails
   (−0.032, ci_lo −0.257, n=293) and ECE 0.101 fails, so 8/21. D3 (tp_r=1.5 slsweep dol_r at w45)
   is slightly better than D1 on pooled/PM (−0.084 vs −0.108; PM −0.233 vs −0.421) but still negative.
   The 3:1 reward:risk label cell (fixed 3R TP vs 1xATR SL) is the promising direction — the EV rule
   then prices b_e=min(dist_dol,3) and the val net R is strongly positive (+514.9), unlike the
   w45 dol labels. Confound: D4 also changes window 45→30 (no `w45_tp30` combo exists).
4. **mult 0.8 (D5)** cuts n 925→726 and lifts AM expectancy to +0.044 (still ci_lo<0) but pooled
   stays negative; a lower mult is not sufficient on the w45 labels.
5. **Mechanics note:** under `ev` the conformal sets still gate coverage only; `alpha`/`alpha_kz`
   no longer influence acting, so the (alpha, p_thresh) tuning degenerates to a coverage choice —
   recorded here so W45 does not misread the tuning grid (grid rows are keyed by `mult`, `p_thresh`
   is None in ev mode).

## 4. Files cited

- Runs (sbdrl-runs volume; pulled to `runs/<id>-{metrics.json,config.json,oos.parquet}` in this
  worktree): `pool-w44-d1-ev-ac3402f-20261221-132848`,
  `pool-w44-d2-ev-pm35-ac3402f-20261221-132850`,
  `pool-w44-d3-ev-tp15-ac3402f-20261221-132851`,
  `pool-w44-d4-ev-tp30-ac3402f-20261221-132852`,
  `pool-w44-d5-ev08-pm35-ac3402f-20261221-132852`.
- Data (sbdrl-data volume, `/processed/`): NEW pool label variants
  `features_pool_ES-NAS100USD-NQ-GC-SI_w45_tp15_slsweep_tpdolr.parquet` (+ labels) and
  `features_pool_ES-NAS100USD-NQ-GC-SI_tp30.parquet` (+ labels) from the two `features-pool` runs;
  canonical 5sym v2 pool + `features_label_summary_POOL.json` unchanged (same 5 symbols).
- Code: `src/sbdrl/train.py`, `src/sbdrl/advisor.py`, `modal_app/app.py`, `tests/test_w44_actrule.py`,
  `docs/models.md`, `docs/research/w44-actrule-2026-12-19.md` (PR #105, branch `feat/w44-actrule`).
- Prior: `docs/analysis/w43/w43-arms.md`, `docs/analysis/w42/w42-arms.md`,
  `docs/research/pipeline-audit-2026-12-19.md` (Q7).
- Date: 2026-12-21 (UTC; runs), design note dated 2026-12-19.
