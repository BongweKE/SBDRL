# News features spec — 2026-12-19 (W40)

Owner: news-data engineer (branch `feat/w40-news`). Scope: richer, **leak-free** news features for
the SB killzones (NY AM 10:00–11:00 primary, PM 14:00–15:00). Implementation:
`src/sbdrl/features/news.py` (features), `src/sbdrl/data/news.py` (loading/ingest),
`modal_app/app.py --job ingest-news`, `tests/test_news.py`.

---

## 1. Source survey (probed 2026-12-19 via the HF API / datasets-server)

| Source | Schema | Range / size | License | Verdict |
|---|---|---|---|---|
| `h0d4r1/SPX` `news.csv` (pinned rev `283f84c…`) | `Date,Time,News` — **108 rows**, all `Time=08:30` (source tz = America/New_York), values only **NFP (36) / CPI (36) / PPI (36)** | 2021-01-08 → 2023-12-13 | **apache-2.0** (card) | ✅ **(a) calendar events** — already loaded by `data/news.py::load_news_events`; extended here with event-type one-hots + recency + proximity. No FOMC rows → FOMC day flag comes from a static public calendar (§3). |
| `ashraq/financial-news` (rev `7fedd76…`) | single parquet `data/train-00000-of-00001-….parquet` (142 MB), columns **`headline, url, publisher, date (string), stock`** | **1,845,559 rows**; sampled 2,200 rows across the full file: dates 2010-03-04 → 2020-06-01 (dataset spans 2008–2020); **every sampled `date` is `00:00:00` — day-granular timestamps** | **none declared** (card: "obtained from" Kaggle `raw_partner_headlines.csv`, the Reuters-syndicated partner feed; publisher values are Seeking Alpha / Zacks / GuruFocus / IBD / … — no literal `Reuters` tag) → internal training use only | ✅ **(b) headline flow** — with the day-granularity embargo convention (§3). Per-`stock` ticker column + headline text make an SPY/QQQ/ES/index-relevance filter possible. |
| `zeroshot/twitter-financial-news-sentiment` (rev `ccbe24d…`) | CSVs `sent_train.csv` / `sent_valid.csv`, columns **`text, label`** only (0=Bearish, 1=Bullish, 2=Neutral — FinBERT labels) | 11,932 rows (9,543 train + 2,389 valid), collected ~2022 | **MIT** | ❌ **rejected as a feature source**: **no timestamp and no ticker column** (tickers embedded as `$TICK` in text), so it cannot be joined causally by date+ticker — any join would either leak or be arbitrary. Used instead to **validate the lexicon** (§2.3). |

Coverage note: bars are 2010–2023 (SPX) / 2016–2026 (ES syncster). Calendar events cover
2021–2023 only; headline flow covers ≤ 2020-06 (ashraq end) → headline features are active for
the 2010–2020 (SPX) / 2016–2020 (ES) slice; calendar features for 2021–2023. Both feature families
emit well-defined (zero/capped) values outside their coverage — no NaN.

## 2. Choices

### 2.1 (a) Calendar events — `news.csv` + static FOMC calendar
`load_news_events` (existing) gives a UTC-indexed frame with a `news` name column. We extend with:

- `event_type` — deterministic classifier `classify_event(name)`: substring match on the upper-cased
  name → one of `fomc, cpi, ppi, nfp, gdp, pce, retail_sales, ism, other` (`EVENT_TYPES`).
- `high_impact` — name in `config.HIGH_IMPACT_NEWS` (NFP/CPI/PPI/FOMC/GDP/PCE/Retail Sales/ISM).
- **Static FOMC announcement calendar** `FOMC_ANNOUNCE_DATES_NY` (2021–2023 statement dates,
  14:00 ET, from the published federalreserve.gov schedule — `news.csv` has no FOMC rows). Used
  only for the `news_fomc_day` flag; any event literally named FOMC also sets it via the one-hot.

### 2.2 (b) Headline flow — ashraq, lexicon sentiment, hourly aggregation
Deterministic keyword lexicon (no model — reproducible, documented here). Positive/negative word
lists (`POSITIVE_WORDS` / `NEGATIVE_WORDS` in `features/news.py`) matched as lowercase substrings;
`headline_sentiment(text) = (p − n) / max(p + n, 1) ∈ [−1, 1]` (0 when no keyword hits).

**Lexicon validation against FinBERT labels** (`zeroshot/...`, 11,931 rows): a 3-class mapping
(+1→Bullish, −1→Bearish, 0→Neutral) with a **net-count threshold of 2** (`|p−n| ≥ 2` to fire)
agrees with the FinBERT label on **68.98%** vs a **64.91%** majority-class (Neutral) baseline —
a weak but real directional signal, appropriate for a *feature* (not a label). Threshold 1: 68.28%,
threshold 3: 65.85% → 2 chosen.

Relevance filter (market-wide flow, not single-stock noise): a headline is **market-relevant** iff
its `stock` ∈ `MARKET_TICKERS` (SPY, QQQ, DIA, IWM, SPX, ES, NQ + sector/ETF tickers XLF XLK XLE
XLI XLP XLY XLV XLB XLU XLC, EEM, VIX) **or** the headline matches any `MARKET_KEYWORDS`
(s&p 500, dow jones, nasdaq, fed, fomc, cpi, ppi, nfp, nonfarm, payroll, inflation, interest rate,
treasury, ecb, recession, gdp, pce, pmi, ism, retail sales, rate hike, rate cut, hawkish, dovish,
tariff, opec, crude, china, default). All lists are module constants — documented, deterministic.

### 2.3 (c) Scheduled-event proximity
`minutes_to_next_event` / `event_in_killzone` use **only the event schedule** (public ex-ante for
calendar events — no outcome information), never the event result. See leakage contract §3.

## 3. Leakage contract (enforced in `features/news.py` + `tests/test_news.py`)

1. **Occurrence features** (`news_minutes_since_last_event`, `news_ev_<type>`,
   `news_n_events_last_4h`, `news_high_impact_within_2h`, `news_fomc_day` via one-hot): an event is
   *visible* at bar `t` iff `event_time + NEWS_EMBARGO_MIN ≤ t` (bar close time; `NEWS_EMBARGO_MIN`
   = 5 min, config knob). An event at 10:00 never flags the 09:59 bar (tested).
2. **Headline flow** (`news_headline_count_last_{1,4}h`, `news_headline_sentiment_last_{1,4}h`):
   ashraq `date` is **day-granular** (`00:00:00`), so a headline dated `D` may have been published
   any time during day `D`. Convention: `effective_time = D + NEWS_HEADLINE_EMBARGO_H` (default
   **24 h**, i.e. known from `D+1 00:00 UTC`) — a headline only enters a window once
   `effective_time ≤ t`. No intraday publication-time leakage is possible. (With a future
   intraday-timestamp source the same code aggregates the true per-hour flow.)
3. **Schedule features** (`news_minutes_to_next_event`, `news_event_in_killzone`): computed from
   the public event *schedule* (times known ex-ante for calendar events) — schedule knowledge is
   not outcome leakage. Documented here because it is the only forward-looking piece.
4. Killzone relevance: `news_event_in_killzone` = the next scheduled event falls inside any SB
   killzone window (NY hours from `config.KILLZONES`, IANA tz).
5. All outputs are finite (caps/zeros — **no NaN**): no next event within the 7-day horizon →
   `news_minutes_to_next_event = NEWS_HORIZON_MIN`; no past event → `news_minutes_since_last_event`
   = `NEWS_HORIZON_MIN`; empty headline window → sentiment 0, count 0.

## 4. Feature list (all `news_`-prefixed → `--extra-drop-cols news_` ablates the whole group)

Registered as group `"news"` in `src/sbdrl/features/__init__.py` (`FEATURE_GROUPS`).

| Column | dtype | Meaning |
|---|---|---|
| `news_minutes_to_next_event` | float32 | minutes to next scheduled event (schedule only; capped at 10080 = 7 d, incl. before-first-event bars) |
| `news_minutes_since_last_event` | float32 | minutes since last *visible* event (capped at 10080 when none within the horizon) |
| `news_event_in_killzone` | int8 | next scheduled event inside a SB killzone window (NY) |
| `news_ev_fomc / _cpi / _ppi / _nfp / _gdp / _pce / _retail_sales / _ism / _other` | int8 | visible event of that type within last 24 h (one-hot per type) |
| `news_n_events_last_4h` | int32 | count of visible events in (t−4 h, t] |
| `news_high_impact_within_2h` | int8 | visible high-impact event with t − event ≤ 120 min |
| `news_headline_count_last_1h` / `_last_4h` | int32 | market-relevant headlines with effective_time in (t−1 h, t] / (t−4 h, t] |
| `news_headline_sentiment_last_1h` / `_last_4h` | float32 | lexicon mean sentiment over the same windows (0 if empty) |
| `news_fomc_day` | int8 | bar's NY date is a FOMC statement day (static 2021–2023 calendar) or a visible FOMC event in last 24 h |

19 columns total. All strictly causal except the two schedule features (§3.3).

## 5. Ingest (`modal run modal_app/app.py --job ingest-news`)

Downloads `news.csv` (h0d4r1/SPX @ pinned rev) and the ashraq headline parquet (pinned rev
`7fedd76a179cb2b6e1230a0d095c5a290ed4c2f0`) to `/data/raw/`, writes UTC-indexed
`/data/processed/news_events.parquet` (index `utc`, column `news`) and
`/data/processed/news_headlines.parquet` (columns `ts` (raw UTC day), `headline`, `stock`,
`publisher`; `effective_time`/`sentiment`/`relevant` are derived in the loader, not stored).
Idempotent: existing non-empty outputs are not rewritten (re-run with `force=True` to rebuild).
The features job reads the processed parquets when present (`data/news.py::load_cached_news_*`);
calendar events still fall back to the direct HF `news.csv` download when the parquet is absent.
