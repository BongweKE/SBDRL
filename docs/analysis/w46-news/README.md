# W46 news2 analysis — extended calendar + `news2_` arms (2026-12-21)

Branch `feat/w46-news2` @ `83f332d`. Design + data probe: `docs/research/w46-news2-2026-12-19.md`;
ADR-0018. Data on `sbdrl-data`: `processed/news2_events.parquet` (13,003 USD high/med events,
2007-01-03 → 2028-02-16 UTC, 9,213 with surprise, 385 FOMC-statement rows) and
`processed/features_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2_news2.parquet`
(8,575,692 × 260 = 238 + 22 `news2_`, zero-NaN asserted at join).

- [arms.md](arms.md) — N1/N2/N3 train+eval arms, gate v2/v4 tables, verdict, and the free
  FOMC-window diagnostic on the champion's frozen OOS.

Run ids (all @ `83f332d`, L40S, 223 WFO folds, base cell = W41 A4/W37 champion):
`pool-w46-n1-news2-83f332d-20261221-163129`, `pool-w46-n2-full-news2-83f332d-20261221-164030`,
`pool-w46-n3-control-83f332d-20261221-164928` (control; eval matrix 95 each).
