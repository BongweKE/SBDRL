# W46 arms readout — hmm_ regime features + seed-bag (2026-12-21, UTC)

Branch `feat/w46-hmm-bag` (PR #111, sha dfe5c8a). Design:
`docs/research/w46-hmm-seedbag-2026-12-19.md`. Pool:
`features_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet` (239 cols) +
`labels_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet`, news-only cell
`--extra-drop-cols htf_,ote_,sess_,dl_` (127 feats; H1/H3 add the 5 `hmm_` cols → 132).
Train flags (champion cell): `--train-days 365 --step-days 15 --val-folds 8
--min-train-events 30 --alpha-margin 0.12 --min-act-rate 0.20 --cal-method shrink
--cal-mondrian`, GPU L40S. Eval job `--matrix-size 95 --symbol POOL`; gate locally
`scripts/eval_gate.py <m.json> --profile v2|v4 --exclude-killzones SB_London --oos
<oos.parquet>` (N=95). Raw gate outputs: `pool-w46-*/gate-v{2,4}.txt`.

## Arms

| arm | flags | run_id |
|---|---|---|
| H1 | `--hmm-regimes 3` | `pool-w46-h1-hmm-dfe5c8a-20261221-163222` |
| H2 | `--seed-bag 5` | `pool-w46-h2-bag5-dfe5c8a-20261221-162347` |
| H3 | `--hmm-regimes 3 --seed-bag 5` | `pool-w46-h3-hmm-bag5-dfe5c8a-20261221-164226` |
| H4 | (none — control) | `pool-w46-h4-control-dfe5c8a-20261221-161611` |

## Per-arm table (gate v2/v4, excl SB_London, realistic per-kz cost, N=95)

| arm | v2 verdict | v4 verdict | n_trades (gate, <300 FAIL) | pooled exp ci_lo | AM exp / ci_lo (n) | PM exp / ci_lo (n) | PR-AUC pooled (ci_lo) | AM / PM PR-AUC ci_lo | ECE | PBO | coverage |
|---|---|---|---|---|---|---|---|---|---|---|---|
| H4 control | FAIL 18/21 | FAIL 19/20 — AM **PASS**, PM INSUFFICIENT | **287** | **+0.0039 PASS** | 0.316 / +0.038 (254) PASS | −0.047 / −0.674 (33) INSUFF | 0.6604 (**0.6195**) | 0.7101 / 0.3794 | 0.0440 | 0.008 | 0.882 |
| H1 hmm | FAIL 15/21 | FAIL 15/20 — AM FAIL, PM INSUFF | 284 | −0.1095 | 0.214 / −0.072 (256) | −0.398 / −0.836 (28) INSUFF | 0.6637 (**0.6240**) | 0.7148 / 0.3850 | **0.0553 FAIL** | 0.017 | 0.889 |
| H2 bag5 | FAIL 16/21 | FAIL 16/20 — AM FAIL, PM INSUFF | **294** | −0.0620 | 0.195 / −0.061 (266) | −0.037 / −0.579 (28) INSUFF | 0.6708 (**0.6299**) | 0.7121 / 0.3805 | 0.0451 | 0.012 | 0.881 |
| H3 hmm+bag5 | FAIL 16/21 | FAIL 16/20 — AM FAIL, PM INSUFF | **294** | −0.0718 | 0.216 / −0.058 (268) | −0.231 / −0.733 (26) INSUFF | 0.6751 (**0.6359**) | 0.7213 / 0.3853 | 0.0458 | 0.013 | 0.884 |

(`n_trades` = gate-recomputed acted count at realistic cost on the excl-London set;
`acted_rule.n_trades` all-killzone = 414/407/430/430. All arms: pooled PR-AUC ci_lo
> base 0.4589 PASS; per-kz PR-AUC ci_lo CLEAR 2/2; DSR-corrected ≥ 0.90 PASS N=95;
Brier < base PASS; positive-year 1.0 PASS; breakeven ≥ 0.2R PASS; constant-model folds 0.)

## Verdict (pre-registered rule: promote only if pooled ci_lo AND PR-AUC ci_lo lift
over H4 without degrading ECE / coverage / PBO; any v4 20/20 = champion candidate)

- **Neither `hmm_` nor `seed-bag` lifts the pooled expectancy ci_lo** — H4 control is the
  only arm with pooled ci_lo > 0 (+0.0039); H1/H2/H3 all push it negative
  (−0.11 / −0.06 / −0.07) and flip AM from PASS (ci_lo +0.038) to FAIL (ci_lo −0.06..−0.07).
  → **not promotion candidates on the gate; champion unchanged**
  (`pool-w37-5sym-shrink-mon-s15-375a56f-20261218-212115`, gate n=277 < 300).
- **PR-AUC ci_lo IS lifted by every treatment arm**: pooled 0.6195 → 0.6240 (H1) /
  0.6299 (H2) / **0.6359 (H3)**; AM PR-AUC ci_lo 0.6633 → 0.6689 / 0.6649 / 0.6767. The
  levers improve ranking skill at fixed n (H3 = hmm+bag best) but the act rule does not
  convert it into traded expectancy — consistent with the audit Q6 caveat that ensembling
  shrinks p̂ variance, not the outcome CI.
- **n_trades**: no arm reaches 300 (287/284/294/294); seed-bag gets closest (294) but the
  n≥300 blocker stands. **No v4 20/20 anywhere** — PM is INSUFFICIENT (n=26–33 < 40,
  ADR-0016 MIN_N_KZ) in every arm incl. the control.
- **ECE**: H1 (hmm alone) degrades ECE to 0.0553 (FAIL > 0.05); H2/H3 stay ~0.045.
  PBO stays tiny everywhere (0.008–0.017). Coverage in band everywhere (0.881–0.889).
- H4 control on the v2 pool reproduces the news-only cell (127 feats; gate n=287 vs the
  W37 champion's 277 on the v1 pool — same picture: AM-only edge, PM power wall).

## Notes / follow-ups

- `hmm_` costs nothing at train time (~4 min for the 5sym pool inside the train job,
  computed from the pool parquet's Close — no rebuild) and is zero-NaN / leakage-tested;
  its only gate cost here is a slightly worse ECE when used alone.
- Seed-bag B=5 is the closest arm to n≥300 and the best pooled PR-AUC ci_lo among
  single-lever arms; a B=10 arm is the queued DO-NEXT if the n-blocker is attacked again
  (audit Q6's B∈{5,10}), together with the untested alpha_kz ≥ 0.30 direction.
- The hmm_ group stays registered and ablatable (`--extra-drop-cols hmm_`); the features
  are causal (future-mutation test in `tests/test_w46_hmm_bag.py`).
