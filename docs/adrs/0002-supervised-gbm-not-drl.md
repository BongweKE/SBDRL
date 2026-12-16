# ADR-0002: Supervised GBM for signals; DRL only as an optional sizing meta-layer
- **Status:** accepted
- **Date:** 2026-03-30
- **Deciders:** project owner + agent

## Context
21 prior end-to-end DRL runs (RPPO+LSTM on a custom gym env, git history (pre-groundwork commits; recover via `git checkout <sha> -- git history (pre-groundwork commits)`),
`docs/research/inbox/prior-experiments.md`) were unstable: agent paralysis (2–13 trades/run),
reward hacking (flat optimal under cliff penalties), degenerate metrics (Sharpe 0/±160), killzone
misalignment, in-sample-only eval, no persistent storage, CPU-only training. 2024–2026 evidence
(`docs/research/inbox/ml-research.md` §2) shows gradient-boosted trees beat deep nets and pure DRL
on tabular OHLCV entry signals (stability, sample efficiency, no reward hacking).

## Decision
- **Signal generation = supervised LightGBM (fallback XGBoost/CatBoost) 3-class classifier** on
  engineered 1-min features, trained on killzone confluence events, under walk-forward (ADR-0007).
- End-to-end DRL is **not** used for signals. It remains available (`requirements-drl.txt`) only as a
  research sandbox, e.g. a small PPO/SAC **meta-labeler for bet-sizing** on frozen GBM signals.

## Consequences
- Far more stable, debuggable, and sample-efficient; metrics become meaningful (PR-AUC/Brier +
  trading metrics instead of a hacked reward). DRL skills aren't wasted — they move to the sizing
  layer where RL is appropriate.
