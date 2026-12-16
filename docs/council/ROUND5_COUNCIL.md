# Council ROUND 5 — full-stack review of groundwork + week-4 gate (2026-03-30)

Five expert reviewers audited `feat/groundwork-v2` @ `6b51540` (PR #1, CI green). Individual reports:
`REVIEW_2026-03-30_{ict-domain,model-eval,antioverfit,data-features,infra-ci}.md`.

## Verdicts

| Reviewer | Verdict | Headline |
|---|---|---|
| ICT domain | PROCEED WITH CHANGES | Operationalization is faithful (FVG/sweep/MSS verified vs source notes), but MSS lacks trend state and DoL/premium-discount/min-move layer is missing |
| Model & eval | NOT a trustworthy claim | PR-AUC 0.318 < base 0.325; reported +0.033R expectancy is sign-corrupted and not from the advisor's own act rule (2/131 folds acted, −8R) |
| Anti-overfit | NO EDGE | DSR≈1.0 is an artifact; PBO never computed; Brier 0.319 > base-rate 0.2195; ECE 0.273 |
| Data & features | NEEDS WORK | tz/killzones SOLID; but HTF join ~93–99% NaN, swing-pivot lookahead in MSS, OB `shift(-1)` leak, mirrored FFD weights, volume features dead (Volume=0), news flags never overlap killzones |
| Infra/CI | Conditionally sound | `--gpu` silently ignored; checkpoint/resume is a no-op and volume writes lost on timeout; `nogit` run_ids; unpinned HF revision; 3 secret names; stub eval gate |

## P0 — must fix before any week-4 training run (all confirmed with repros)

1. **Lookahead leaks** (antioverfit §1, data-features §2):
   - `features/ict.py` `detect_swings` uses centered window `[i-swing_n, i+swing_n]` → future bars; `detect_mss` `ffill`s those pivots ⇒ up to `swing_n` bars of lookahead in every MSS/confluence event. Make pivots causal: pivot at bar `i` confirmed only at `i+swing_n`, and MSS may use a pivot only once confirmed (i.e. at `t >= i+swing_n`), implemented via shifted/right-aligned rolling windows.
   - `features/ict.py:117` `detect_order_blocks` uses `shift(-1)` — explicit next-bar leak. Replace with close-vs-prior-close or shift(1) logic.
   - `features/temporal.py:24` exact-index HTF `join` leaves HTF columns ~93–99% NaN → whole HTF group effectively missing. Use `merge_asof` on closed/label='left' + `shift(1)` (pattern already correct at `temporal.py:20-22`).
   - `features/temporal.py:79` mirrored FFD weights — fix orientation (verified numerically by reviewer).
   - `eval/walkforward.py:37` WFO has **zero embargo** between train and test while labels carry a 60-bar vertical horizon ⇒ train events near the boundary have outcomes computed from test bars. Add `embargo = vertical_bars` (config-driven) between train_end and test_start; update `tests/test_eval.py` to assert the gap.
2. **Sign bug**: `ret_R` is already trade-signed; `pos*ret_R` in `train.py:168,196` double-flips shorts (payoff_ratio 0.967 should be 2.0). Fix and add a known-answer test with a short trade.
3. **Act-rule inconsistency**: per-fold rule (conformal singleton ∧ p≥0.5) fired 2/131 folds; aggregate used p≥0.5 only (918 trades). Unify on one rule; tune `(α, p_thresh)` on a purged validation slice per fold (not in-sample); report OOS conformal coverage.
4. **In-sample calibration**: isotonic + conformal quantile fit on the same `Xtr` the model was fit on (`train.py:141-146`) → `cal_brier=0`, `act_rate=0` in 129/131 folds. Fit calibration on the embargoed/purged tail of the train fold only.
5. **Confluence not faithful to Silver Bullet** (data-features §3, ict-domain): enforce causal order `idx_sweep < idx_mss < idx_fvg` **inside the killzone**, window 15–30 bars (fix 30-vs-60 drift between `pipeline.py` and `cli.py`); entry on retrace into FVG; add label variants SL-beyond-sweep-extreme and TP-at-opposing-DoL; add trend-aware MSS (BOS/CHoCH state machine), not raw pivot breaks.
6. **Dead/wrong features**: volume block (`illiq_amihud`, `ofi`, `vwap_dev`) is NaN on all bars (SPX CFD `Volume=0`) — drop or gate; news flags constant-0 on all events (all news stamped 08:30; no FOMC 14:00) — fix scheduling or drop for now; `DROP_SUBSTR` `"atr"` also drops `range_atr_ratio` — replace with exact-name drops.

## P1 — eval honesty & statistics (week 4, before any "edge" claim)

- Implement real **CPCV → PBO** (`pbo_from_returns` is currently an unused stub) and **corrected DSR** (current formula double-counts √n over N=131 overlapping folds; corrected ≈0.78 at N=1 / ≈0.03 at N=131 — report N=1 pooled and per-killzone).
- Real cost model: spread+commission per trade in R (not flat 1e-4R); **cost sweep** 0–0.2R; breakeven ≈0.033R/trade means realistic costs flip cum_R negative — must be shown, not hidden.
- Report pooled OOS **PR-AUC with bootstrap CI per killzone**, Brier ≤ base-rate 0.2195, ECE ≤ 0.05, conformal coverage ∈ [0.85, 0.95], MCC (with fixed label), feature ablation, uniqueness-weighted labels.
- **Edge gate** (agreed by antioverfit reviewer; encode in `scripts/eval_gate.py` so CI's `model-eval-gate` is no longer a stub): CPCV→PBO ≤ 0.10; corrected DSR ≥ 0.95; pooled OOS PR-AUC ≥ 0.36 with bootstrap CI > 0.325 in **every** killzone; MCC ≥ 0.05; acted-rule expectancy ≥ 0.05R at 0.1R cost with CI > 0; n_trades ≥ 300; positive in ≥ 70% of years; ECE ≤ 0.05; Brier ≤ 0.2195; coverage ∈ [0.85,0.95]. Populate `evals/baseline.json`.
- Pin dataset revision (`283f84c…`) **in run artifacts** (`runs/<id>/config.json` must record data hash + revision), not just `evals/baseline.json`.

## P1 — infra/CI (week 4, before heavy GPU runs)

- `modal_app/app.py`: honor `--gpu` (pass `gpu=` to the Modal function; CI gpu-smoke must assert GPU actually present, e.g. torch/nvidia-smi in logs).
- Real checkpoint/resume: commit checkpoint to the Volume **every N folds** (not only at exit), make `--resume` idempotent (dedupe `metrics.jsonl` by fold id), so a timeout-killed run resumes.
- `run_id`: pass git sha from entrypoint (no more `nogit`).
- Pin HF dataset revision in code (`revision="283f84c…"`), consolidate secrets to `sbdrl-secrets` (read) + `sbdrl-hf-write` (push).
- Tighten gitleaks allowlist (docs/+tests/ blanket allow is too broad); fix `check_gates.sh` swallowing `ruff format` with `|| true`; pin `.python-version` = 3.12; lock `requirements-modal.txt`; fix `add_local_dir("./src")` CWD-relative; drop `HF_HUB_ENABLE_HF_TRANSFER` unless `hf_transfer` installed; print max possible cost (timeout × $/h) at run start. Do **not** adopt self-hosted MLflow in v1 (amend ADR-0006).

## P2 — week-4 feature additions (after P0 fixes, re-baseline events first)

Ranked (data-features §5): ① distance-to-DoL in ATR with DoL = min of prev-day/week/session H-L, equal-H/L cluster, HTF FVG, `has_dol_within_2R`; ② premium/discount `pd_pos` vs 0.5; ③ FVG size/ATR, age, mitigation, bars-to-retrace; ④ MSS displacement in ATR + causal gaps; ⑤ sweep wick/close-back in ATR + both-sides-swept; ⑥ equal H/L pools, HTF slopes/alignment (after join fix), bars-since-killzone-open, ATR percentile; plus fixed news-scheduling features and (decision pending) ES futures for the 03:00 killzone.

## Plan adjustments (research-plan.md updated accordingly)

- Week 4 = **fix-and-rebaseline**: P0 leak fixes + faithful confluence + corrected WFO/embargo, re-run detectors, re-baseline event count, then train GBM v3 on Modal with checkpointing; report PBO/DSR/PR-AUC-CI.
- Week 5 = confidence layer done honestly (calibration on purged tail, conformal coverage reported, unified act rule tuned on validation).
- Week 6 = overfitting audit vs the edge gate + cost sweep + ablations; only then packaging/advisor.
- Legacy archived docs stay out of the tree (git history only) to keep CI lean — confirmed no impact.
