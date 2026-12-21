# W45 SSL `dl_` embeddings into the GBM — results — 2026-12-21

Branch `feat/w45-ssl`, PR **#109**, code sha `41f754e`. Design: `docs/research/w45-ssl-2026-12-19.md`
(lit-dl-drl DO-NEXT #2). Machine-readable: `w45-ssl.json` in this dir. All Modal jobs EXIT=0; local
gates (ruff / mypy / pytest `-m 'not slow'`) green.

## 0. Pipeline runs (Modal, L40S)

| step | job | result |
|---|---|---|
| pretrain | `ssl-pretrain --gpu L40S --ssl-tag w45 --ssl-epochs 30` | 30 epochs on all 8,575,692 pool bars (ES 3.65M, NQ 3.62M, NAS100USD 0.58M, GC 0.37M, SI 0.36M); masked-patch loss **0.9289 → 0.8609** (mean last-3 0.8612, ~7.5 s/epoch); ckpt `/models/ssl-w45/encoder.pt`, curve `/runs/ssl_pretrain_w45.json`, revision `syncster…@eff0dac5` |
| embed | `ssl-embed --gpu L40S --ssl-tag w45` | all 8,575,692 bars embedded in 338 s → sidecar `/data/processed/dl_emb_w45.parquet` keyed `(event_time, symbol)`, `dl_emb_0..63` float32, **finite_all=true** (zero-NaN) |
| join (features-job glue) | `ssl-join --join-pool features_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet` | one_to_one on `(event_time, symbol)` → **v3 pool** `features_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2_dlv3.parquet`: 8,575,692 rows × 302 cols (238 + 64 `dl_`), pre-existing columns bit-identical, `dl_nan=0` — report `/runs/ssl_join_dlv3.json` |

Leakage: future-mutation tests pass at the numpy level AND through the real encoder
(`tests/test_dl_ssl.py`): embeddings at `t ≤ T` are invariant to mutating all bars `> T`
(right-aligned window `[t−255, t]` + per-window instance normalization).

## 1. Arms (3 train+eval runs on L40S; W44 base-cell flags; gate v2+v4 excl-London `--oos`, N=95)

Base: `--symbol POOL --dataset syncster-data/historical-market-data --gpu L40S --train-days 365
--step-days 15 --val-folds 8 --min-train-events 30 --alpha-margin 0.12 --min-act-rate 0.20
--cal-method shrink --cal-mondrian`, features = v3 pool (dlv3), labels =
`labels_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet` (2531 events, 223 folds),
eval `--job eval --matrix-size 95 --symbol POOL`.

| arm | drops | feats | run_id | v2 | v4 | n (AM/PM) | pooled expR (ci_lo) | AM expR (ci_lo) | PM expR (ci_lo) | PR-AUC [ci_lo] | PBO | DSR | ECE | breakeven |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **X2 control** (news-only, no dl_) | `htf_,ote_,sess_,dl_` | **127** | `…x2-ctrl-…-151040` | **18/21** | **19/20 +1 INS** | 287 (254/33) | **+0.275 (+0.004)** | +0.316 (+0.038) | −0.047 (−0.674) | 0.660 [0.619] | 0.008 | 1.000 | 0.0440 | 3.50R |
| X1 news-only **+ dl_** | `htf_,ote_,sess_` | 191 | `…x1-dl-…-150311` | 16/21 | 16/20 +1 INS | 266 (251/15) | +0.206 (**−0.083**) | +0.262 (−0.049) | −0.724 (−1.018) | 0.628 [0.587] | 0.083 | 0.942 | 0.0420 | 2.63R |
| X3 full **+ dl_** | (none) | 255 | `…x3-full-…-151801` | 16/21 | 16/20 +1 INS | 295 (278/17) | +0.190 (−0.045) | +0.202 (−0.042) | +0.005 (−0.554) | **0.698 [0.659]** | 0.004 | 1.000 | 0.0409 | 2.62R |
| champion ref (W37 s15) | `htf_` | 108 | `375a56f-…-212115` | 18/21 | 19/20 +1 INS | 277 (247/30) | +0.278 (+0.012) | +0.304 (+0.014) | +0.069 (−0.612) | [0.619] | 0.009 | 0.9998 | 0.0487 | 3.48R |

Reproduction check (X2): trained on the **v3** parquet with `dl_` dropped → `n_features = 127`,
exactly the W44 news-only cell's feature count, and the gate profile (v2 18/21, v4 19/20 + PM
INSUFFICIENT, only `n_trades` failing) matches the champion/W44 base cell — the join is clean
(pre-existing columns bit-identical, asserted by `ssl-join`).

## 2. Verdict — do `dl_` embeddings lift pooled ci_lo / PR-AUC over the news-only cell?

**No.** X1 (news-only + `dl_`) is **worse than the X2 control on every gate axis**:
pooled ci_lo −0.083 vs **+0.004**, PR-AUC ci_lo 0.587 vs **0.619**, n 266 vs 287, AM ci_lo
−0.049 vs +0.038, PBO 0.083 vs 0.008, breakeven 2.63R vs 3.50R. X3 (full 239 + `dl_`) reaches the
highest PR-AUC (0.698, ci_lo 0.659) but its pooled expectancy ci_lo is still negative (−0.045)
and AM ci_lo flips negative — with no full-cell-without-dl_ control run, the PR-AUC gain cannot
be attributed to `dl_` (the 239-col cell differs from the news-only cell in 128 engineered
columns). The pre-registered kill rule fires: at n=2531 events the frozen SSL embeddings are
**redundant with (here: harmful to) the engineered features** — exactly what the lit review
§1.0 predicts for DL features vs GBM at this scale (2207.08815, 2305.02997, 2402.09338).

**Promotion candidate? NO.** The champion `pool-w37-5sym-shrink-mon-s15-375a56f-20261218-212115`
(v2 18/21, v4 19/20, pooled +0.278 [+0.012], only `n_trades 277<300` gating) is unchanged. The
`dl_` group stays registered in `FEATURE_GROUPS` and ablatable via `--extra-drop-cols dl_`
(that is how X2 was produced), the sidecar/join artifacts stay on the volumes for any future
re-run with a better-trained encoder (more epochs / larger d_model), but no promotion.

## 3. Cost

pretrain 30 epochs ≈ 4.5 min + embed 5.6 min + join ~3 min + 3× (train ~7 min + eval ~1 min) on
L40S ≈ **$0.45 total** at $1.99/h (timeouts were the caps: 5400/3600/3600/21600 s).

*Date: 2026-12-21 (UTC). Author: build agent, branch `feat/w45-ssl` (PR #109).*
