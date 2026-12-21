# W44 part B — FOMC/news conditioning on the PM INSUFFICIENT cell — 2026-12-21

Branch `feat/w44-fomc-pm` on main @ `61b70d2`. **Gate re-runs on existing OOS parquets only —
no training, no Modal compute** (Modal used solely to pull two data files, see §0). No changes
to `src/`, `scripts/eval_gate.py`, `modal_app/`, `evals/`, `docs/council/`, `docs/changes.md`,
`dashboard/`; no gate/threshold change, so no ADR. All files under `docs/analysis/w44-fomc/`
(this note, `w44-fomc.json`, `scripts/w44_fomc_diag.py`, `scripts/w44_fomc_arms.py`).

**Verdict up front:** FOMC/news conditioning does **not** explain the PM INSUFFICIENT cell.
The PM edge lives in **non-FOMC** PM days (+0.132R, n=25); FOMC-day PM acted trades are
negative (−0.250R, n=5). The ±30/±60-minute event arms (E1/E4) are **no-ops** — the shipped
news calendar never comes near the 14:00–15:00 NY PM window. **No row filter on the existing
OOS parquet lifts PM `ci_lo > 0` or `n_PM >= 40` without slightly worsening the pooled CI.**
The PM cell is a power wall (n=30 < 40, day-block CI half-width ~0.8R around a +0.069R point),
not a FOMC artifact. Details + tables below.

## 0. Setup — what the OOS parquet carries, and the news join

- Champion run `pool-w37-5sym-shrink-mon-s15-375a56f-20261218-212115`
  (`evals/pool-w37-5sym-shrink-mon-s15-375a56f-20261218-212115-metrics.json`).
  OOS parquet: `/home/pro-g/w41-wt/runs/pool-w41-5sym-s15-a4dropall-f427791-20261219-144258-oos.parquet`
  (byte-identical to the W37 champion OOS). **2336 rows, index = `event_time` (UTC), 12
  columns (`y, proba_raw, proba_cal, act, act_primary, pos, conformal_covered, fold,
  direction, ret_R, killzone, symbol`) — NO `news_` columns**, so the join was needed.
- The 19 `news_` columns (`NEWS_FEATURE_COLUMNS`, `src/sbdrl/features/news.py`) were extracted
  from `sbdrl-data/processed/features_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet`
  at the 2336 `(event_time, symbol)` keys via a throwaway Modal file-pull job
  (`modal run` of a scratch script outside the repo; volumes `sbdrl-data`/`sbdrl-runs` only).
  **2336/2336 keys matched, 0 missing** → slim `oos_news_join.parquet` pulled locally.
- Raw calendar: `sbdrl-data/processed/news_events.parquet` — **108 rows, 2021-01 … 2023-12,
  NFP/CPI/PPI only, every one at 13:30 UTC (08:30 NY), zero FOMC-named rows**
  (`news.csv` carries only NFP/CPI/PPI — see `src/sbdrl/features/news.py` L82 comment).
- Consequence for the PM window: `news_fomc_day` = static `FOMC_ANNOUNCE_DATES_NY` calendar
  (**2021–2023 only**) OR `news_ev_fomc` (never fires). FOMC statements release at 14:00 NY =
  **exactly the PM window open**. No calendar event ever falls inside 14:00–15:00 NY, so for
  all 610 PM OOS rows `news_high_impact_within_2h = 0` and
  `news_minutes_to_next_event, news_minutes_since_last_event > 120` (all in the `>120/none`
  bucket). The **only PM-relevant `news_` feature is `news_fomc_day`** (31 PM rows, 5 acted,
  all 2021–2023).
- Net per acted event = `ret_R − cost_model[symbol][killzone].cost_R · |pos|` — exactly what
  `scripts/eval_gate.py --oos` recomputes at the `cost_R == 1.0` pooled sweep row. CIs are the
  gate's own `expectancy_ci_by_day` (day-block bootstrap, n_boot=2000, seed=42, alpha=0.05).
- Gate command per arm (unchanged script):
  `scripts/eval_gate.py evals/pool-w37-...-metrics.json --profile v2|v4 --exclude-killzones SB_London --oos <arm.parquet>`
  (run with the project `.venv`; arm parquets are row-filtered copies of the champion parquet,
  identical schema).

## 1. Diagnostics — where is the PM edge? (PM acted n=30, expR +0.069, CI [−0.612, +0.934])

Expectancy R of **acted** trades per bucket, day-block bootstrap 95% CI:

| bucket | PM: n_ev / n_act | PM expR [ci_lo, ci_hi] | AM (control): n_act | AM expR [ci_lo, ci_hi] |
|---|---|---|---|---|
| `news_fomc_day = 0` | 579 / 25 | **+0.132 [−0.684, +1.186]** | 244 | +0.304 [+0.012, +0.733] |
| `news_fomc_day = 1` (2021–23) | 31 / 5 | **−0.250 [−1.125, +0.240]** | 3 | +0.316 [+0.281, +0.385] |
| fomc_day extended (official 2017–2026 calendar, diag-only) = 1 | 70 / 6 | −0.161 [−0.773, +0.255] | 10 | +0.307 [+0.222, +0.485] |
| `news_high_impact_within_2h = 1` | 0 / 0 | — (all 610 PM rows are 0) | 1 | — |
| `minutes_to_next_event ≤ 30 / 30–120` | 0 / 0 | — | 0 / 0 | — |
| `minutes_since_last_event ≤ 30 / 30–120` | 0 / 0 | — | 0 / 1 (30–120) | — |
| raw calendar event within ±30 min (high-impact) / ±60 min (any) | 0 / 0 | — (no PM row matches) | 0 / 0 | — |

- **PM edge is in non-FOMC days** (drift hypothesis rejected): +0.132R on non-FOMC vs −0.250R
  on FOMC-day PM (the 5 acted FOMC PM trades are all Wednesdays 2022–2023: 2022-05-04 ES −1.0R,
  2022-11-02 ES +0.30 / NQ +0.35, 2023-07-26 NQ +0.48 / −1.0 — a coin flip with cost drag).
  AM control is flat across `fomc_day` (+0.304 vs +0.316): news-day flags don't move AM either.
- The extended-calendar sensitivity (official federalreserve.gov statement dates 2017–2026;
  the shipped `news_fomc_day` misses 2017–2020 and 2024–2026) gives the same sign split
  (+0.126 non-FOMC n=24 vs −0.161 FOMC n=6).
- Per-dow PM acted (n small): Wed +0.533 (11), Fri +2.853 (3), Mon −0.636 (6), Thu −1.113 (7),
  Tue −0.252 (3) — no clean weekday story at n=30.
- Per-month PM acted: Feb +7.21 (2), Sep +0.96 (3) positive; Dec −1.10 (4), May −0.75 (4),
  Mar −0.65 (3) negative; Jun 0 acted, Jan 1 acted — nothing actionable at n≤4/month.
- PM acted by year: 2018 +0.83 (5), 2023 +1.77 (5), 2020 −0.48 (9), 2022 −0.44 (4),
  2019 −1.07 (3), 2025 −0.63 (3), 2026 (1); **2021 and 2024 have zero acted PM trades**
  (the act rule never fired in those PM windows).

## 2. Arms — gate re-runs on row-filtered OOS parquets (excl-London, `--oos` recompute)

Arms drop **PM rows only**; AM/London untouched. Same schema as the champion parquet.

| arm | filter (PM rows) | rows dropped (acted) | n_trades | pooled expR (ci_lo) | PM n / expR / ci_lo | v2 | v4 |
|---|---|---|---|---|---|---|---|
| BASE | — | 0 (0) | 277 | +0.279 (+0.012) | 30 / +0.069 / −0.612 | 18/21 | 19/20 + PM INSUFFICIENT |
| E1 | high-impact event within ±30 min (raw + feature mask) | **0 (0)** | 277 | +0.279 (+0.012) | 30 / +0.069 / −0.612 | 18/21 (identical) | 19/20 (identical) |
| E2 | `news_fomc_day == 1` | 31 (5) | 272 | +0.288 (+0.008) | **25 / +0.132 / −0.684** | 18/21 | 19/20 + PM INSUFFICIENT |
| E3 | keep ONLY `news_fomc_day == 1` (inverse) | 579 (25) | 252 | +0.293 (+0.011) | 5 / −0.250 / −1.125 | 17/21 | 18/20 + PM INSUFFICIENT |
| E4 | any event within ±60 min (raw + feature mask) | **0 (0)** | 277 | +0.279 (+0.012) | 30 / +0.069 / −0.612 | 18/21 (identical) | 19/20 (identical) |
| E5 (diag) | extended official FOMC days 2017–2026 | 70 (6) | 271 | +0.288 (+0.011) | 24 / +0.126 / −0.691 | 18/21 | 19/20 + PM INSUFFICIENT |

v2 fail sets: BASE/E1/E2/E4/E5 = the champion's 3 (`n_trades>=300` 277/272/271, PM
`per_kz_expectancy` ci_lo<0, `per_kz_expectancy>=2/3` 1/2). E3 adds
`per_kz_ci_lower ... >=2/2 kz` (dropping 579 PM events shrinks the PM classification cell
below the >30-row CI floor). v4 fail set everywhere = `n_trades>=300` only, with PM reported
INSUFFICIENT (n<40) per ADR-0016.

## 3. Verdict

1. **Does FOMC conditioning explain the PM cell? No.** Dropping FOMC-day PM rows (E2) raises
   the PM point expectancy (+0.069 → +0.132) — i.e. the FOMC-day subset was a mild drag, not
   the source of the edge — but n falls 30 → 25 (still < 40 ⇒ v4 INSUFFICIENT; v2 ci_lo
   −0.684 still < 0) and the pooled ci_lo slightly **worsens** (+0.012 → +0.008). Keeping only
   FOMC-day PM rows (E3) makes PM clearly negative (−0.250, n=5). The pre-FOMC drift
   (Lucca-Moench) / post-FOMC reversal (Saporosz) narrative is not where this model's PM edge
   sits; it is a **technical, non-FOMC PM effect** (and AM is flat across news flags).
2. **E1/E4 are no-ops by construction of the shipped calendar**: `news_events.parquet` has only
   08:30-NY NFP/CPI/PPI rows for 2021–2023, so no PM (14:00–15:00 NY) row ever has an event
   within ±60 min — confirmed both from the raw calendar and the shipped features
   (`hi2h=0`, `minutes_to_next/since > 120` for all 610 PM rows). Gate outputs are byte-identical
   to BASE. Any "±30/±60 min" PM news filter is vacuous until the calendar carries 14:00-NY
   events (FOMC statements/minutes, Beige Book, speeches) — a **data-side backlog item**, not
   a gate arm.
3. **Which filter lifts PM ci_lo>0 or n_PM≥40 without wrecking pooled ci? None of E1–E5.**
   The PM cell is the ADR-0016 power wall: n=30 acted with a day-block bootstrap CI
   half-width of ~0.8R around +0.069R. Lifting it needs **more PM acts** (act-rule/alpha work on
   the training side — W43 showed per-kz alpha overrides need ≥ ~0.33 to add PM acts) or
   accepting v4's INSUFFICIENT semantics, not news row filters.
4. **Coverage gap to fix on the data side**: shipped `news_fomc_day` flags 2021–2023 only
   (`FOMC_ANNOUNCE_DATES_NY`); 2017–2020 and 2024–2026 FOMC days are unflagged (E5's extended
   calendar changes nothing here — same verdict — but the flag should cover the full OOS
   span before any future FOMC-conditioning arm).

## 4. Reproduce

```bash
# 0. news join (Modal file pull only; scratch script outside the repo)
#    upload champion oos -> sbdrl-runs/w44-fomc/champion-oos.parquet; modal run <slim job>
#    reads /data/processed/features_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet,
#    writes /runs/w44-fomc/oos_news_join.parquet; modal volume get sbdrl-runs w44-fomc/...
#    + modal volume get sbdrl-data processed/news_events.parquet
PY=.venv/bin/python
$PY docs/analysis/w44-fomc/scripts/w44_fomc_diag.py \
  --oos /home/pro-g/w41-wt/runs/pool-w41-5sym-s15-a4dropall-f427791-20261219-144258-oos.parquet \
  --news-join oos_news_join.parquet --events news_events.parquet \
  --metrics evals/pool-w37-5sym-shrink-mon-s15-375a56f-20261218-212115-metrics.json \
  --out-json w44-fomc-diag.json
$PY docs/analysis/w44-fomc/scripts/w44_fomc_arms.py \
  --repo . --python $PY \
  --oos /home/pro-g/w41-wt/runs/pool-w41-5sym-s15-a4dropall-f427791-20261219-144258-oos.parquet \
  --news-join oos_news_join.parquet --events news_events.parquet \
  --metrics evals/pool-w37-5sym-shrink-mon-s15-375a56f-20261218-212115-metrics.json \
  --arm-dir /tmp/w44-arms --out-json w44-fomc-arms.json   # runs the 16 gate commands itself
# single gate run, e.g. E2:
$PY scripts/eval_gate.py evals/pool-w37-5sym-shrink-mon-s15-375a56f-20261218-212115-metrics.json \
  --profile v4 --exclude-killzones SB_London --oos /tmp/w44-arms/E2_pm_fomc_day.parquet
```

Machine-readable: `docs/analysis/w44-fomc/w44-fomc.json` (diagnostics + arms + gate runs +
verdict). Gate outputs were captured in agent scratch (`/home/pro-g/w44-fomc-scratch/`);
the commands above reproduce them.
