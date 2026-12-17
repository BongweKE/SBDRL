# ADR-0014: W19 — pooled multi-symbol training (ES + NAS100USD): one GBM with a symbol one-hot, pooled per-symbol cost model at the gate
- **Status:** accepted
- **Date:** 2026-12-17

## Context
Pre-registered as W18 §4.1 / ROUND19 §5.1 for the n ≥ 300 gate gap: the best runs are
`nas-w18-w60tpdol-s15` (n = 50 excl-London, net +1.088R, gate 11/21) and
`es-w17-w45tpdol-htfoff` (n = 154, net +0.146R, gate 8/21) — no run reaches the gate v2
`n_trades ≥ 300` excl-London bar, and expectancy CI-lo > 0 fails everywhere (n < 300 →
underpowered, ROUND11 power analysis n ≥ 645). Pooling ES + NAS100USD excl-London events
(154 + 50 ≈ 204 today, higher at NAS step-15) moves toward n ≥ 300 "for free" — no new data,
no new labels, no threshold change. This changes the dataset contract (one pooled frame
instead of one per symbol) and the gate's cost contract (per-row cost keyed by
(symbol, killzone)), so it is recorded here per the ADR rule (AGENTS.md §4).

## Decision
1. **Pool assembly** (`src/sbdrl/pool.py::build_pool`, driven by the new Modal CPU job
   `--job features-pool --symbols ES,NAS100USD[,NQ] [--label-suffix w45_slsweep_tpdol]` in
   `modal_app/app.py`): reads `processed/features_<SYM>.parquet` + the requested label
   variant per symbol (same suffix, e.g. `labels_ES_w45_slsweep_tpdol.parquet`), and writes
   `processed/features_pool_<SUFFIX>.parquet` + `processed/labels_pool_<SUFFIX>.parquet`.
   Every pooled row carries a `symbol` string column plus one `sym_<SYM>` one-hot per pooled
   symbol (exactly one hot per row, asserted); labels carry `symbol` too.
2. **Causality contract (unchanged, extended)**: per-symbol frames are already causal
   (closed bars only, ADR-0009); pooling is a pure row-wise concat over IDENTICAL columns —
   all inputs asserted UTC-indexed (ADR-0003, no timezone mixing), per-symbol feature/label
   column sets asserted equal (only the added `symbol`/`sym_*` columns may differ), and
   concat-introduced NaN asserted impossible (per-column NaN count of the pool == sum of
   per-symbol counts). Event times MAY coincide across symbols → the pooled index has
   duplicates, so `train.load_event_dataset` aligns pooled frames on `(event_time, symbol)`
   (`merge(validate="one_to_one")`), never by index label; all downstream meta access is
   positional (`killzone_array_pos`). Future-mutation leak test on the pooled frame is in
   `tests/test_pool.py`.
3. **Training** (`src/sbdrl/train.py`): `train_advisor` consumes the pooled files directly
   (`--features-file features_pool_w45_slsweep_tpdol.parquet --labels-file
   labels_pool_w45_slsweep_tpdol.parquet --symbol POOL`). `DROP_COLS` gains the raw `symbol`
   string column (metadata, not a feature); the numeric `sym_*` one-hots are KEPT — they are
   the symbol signal. Mondrian conformal stays keyed by killzone (pooled val tails, unchanged);
   symbol enters through the one-hots. The OOS parquet gains a `symbol` column iff the labels
   carry one (single-symbol parquets are byte-identical). `runs/<run_id>/config.json` records
   the `symbols` list. One pooled GBM — never per-killzone and never per-symbol models.
4. **Pooled cost model** (`src/sbdrl/eval/costs.py` + `scripts/eval_gate.py`): the pool job
   writes `runs/features_label_summary_POOL.json` with `cost_model = {SYM: {kz:
   {r_size_pt, spread_pts, cost_R}}}` (`cost_model_kind = "pooled_by_symbol"`) — the
   per-symbol cost models merged under each symbol (`merge_cost_models`, fails loudly on a
   missing per-symbol model). The eval job with `--symbol POOL` copies it into
   `metrics.json["cost_model"]` (nested form preserved + normalized `cost_model_pooled`).
   `cost_sweep`/`cost_sweep_with_ci` gain `symbol=` + `cost_R_by_symbol_killzone=` — per-row
   base cost = `pool[symbol][killzone]` (missing pair → multiplier default 1.0), grid values
   remain multipliers so the `cost_R == 1.0` row is the realistic pooled cost.
   `is_pooled_cost_model` / `pooled_cost_R_map` / `symbol_killzone_cost_series` implement the
   shape detection/normalization; `cost_R_map` returns `{}` for a pooled model, so
   single-symbol behavior is byte-identical. Gate v2 `--oos` on a pooled run (oos parquet has
   a `symbol` column + pooled cost model) recomputes the sweep, the per-kz CI at the 1.0 row,
   and the sized advisory with the per-row (symbol, killzone) cost; the
   `killzone_filter` stamp records `pooled_cost_model` + `symbols_present`.
5. **Modal wiring**: `--job features-pool` (CPU, BASE_IMAGE); `--symbol POOL` in the
   entrypoint resolves the dataset revision via the entry's default symbol and defaults the
   files to `features_pool.parquet` / `labels_pool.parquet` (pass the variant files
   explicitly); the train job passes the files through unchanged; the eval job's cost-model
   lookup finds `features_label_summary_POOL.json` for `--symbol POOL`. No Modal job is run
   by this PR — the wiring is tested locally (synthetic pool) and gates stay green.

## Alternatives considered
- **Per-symbol models (status quo)** — REJECTED by the evidence: W14/W15 fold starvation
  (35–56 events/fold on NAS) is exactly what pooling fixes; separate ES/NAS models cannot
  share folds, so each stays underpowered (n = 50 / 154) and neither passes the n ≥ 300
  gate. (The one-model-per-symbol rule stays for SINGLE-symbol runs.)
- **Buying more data** (MarketParquet ES 2008–2016, ~2.5× events, $79,
  `docs/research/inbox/data-options-es.md:53`) — DECLINED for now: paid, license "other",
  and pooling is free and pre-registered; revisit only if the pool still misses n ≥ 300
  (W18 §4.3 / ROUND19 §5.5).
- **Mondrian conformal keyed by (symbol, killzone)** — DEFERRED: group sizes shrink
  (per-symbol × per-killzone val tails); killzone-keyed Mondrian on the pooled tails is kept
  and the symbol signal enters via the one-hots. Revisit if per-symbol coverage diverges
  (audit key `conformal_coverage_oos_per_killzone` on pooled runs).
- **Symbol as a raw string feature** — REJECTED: dropped by `DROP_COLS`; only the numeric
  one-hots are features (a string column is not numeric and would be dropped anyway).

## Risks
- **Regime differences across symbols** (ES futures vs NAS100USD CFD: different session
  structure, spread, R size). Mitigations: per-symbol cost model at the gate (this ADR §4),
  symbol one-hots let the GBM learn per-symbol intercepts/splits, and the gate still
  reports per-killzone metrics on the pooled OOS. Watch: pooled PR-AUC CI could mask a
  one-symbol-only edge — the run ledger records `symbols` in config.json and the oos
  parquet carries `symbol` for per-symbol cuts.
- **Symbol one-hot leakage**: none — symbol is static per row (never derived from the
  label/outcome), so the one-hot cannot encode future information. The future-mutation
  leak test on the pooled frame covers the pooling step itself.
- **Duplicate event times** across symbols break naive index-label alignment — handled by
  the `(event_time, symbol)` merge + positional meta access (regression-tested: duplicate
  timestamps across symbols all survive into X).
- **Cost-model shape ambiguity**: a pooled model is structurally close to the flat summary
  form; detection requires nesting depth / entry keys (`is_pooled_cost_model`) and writers
  always emit the nested form + `cost_model_kind` marker. Single-symbol metrics are
  byte-identical (tests pin this).

## Tests (tests/test_pool.py + existing suites)
- pool build on synthetic frames: column alignment (mismatch → ValueError), UTC-tz assert,
  no-NaN mixing, one-hot sums to 1, symbol column ↔ one-hot consistency, labels carry
  symbol, row counts;
- duplicate event times across symbols survive into the training matrix (merge alignment);
- cost-model pooling known answers (`merge_cost_models`, `pooled_cost_R_map`,
  `is_pooled_cost_model`, `cost_R_map` single-symbol unchanged);
- `cost_sweep_with_ci` with `symbol=` + pool map: known per-row costs; flat/per-kz paths
  unchanged;
- gate on a synthetic pooled oos parquet: `apply_killzone_filter(..., --oos)` prices rows at
  `pool[symbol][killzone]` (known-answer expectancy at the 1.0 row), v2 `cost_model` check
  accepts the pooled shape;
- train smoke on a tiny synthetic pool: config.json `symbols`, oos `symbol` column,
  `sym_*` in feature cols, raw `symbol` dropped;
- future-mutation leak test on the pooled frame (mutating a later row of one symbol
  changes no earlier row of any symbol and no label).
