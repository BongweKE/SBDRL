# Data Options for ES/NQ Futures 1-Min — research brief for the Silver Bullet advisor

**Date:** 2026-12-16 · **Author:** research subagent · **Scope:** web research (all URLs accessed 2026-12-16) + live checks of Hugging Face / GitHub / Kaggle via their public APIs + repo context (`docs/council/ROUND5..ROUND10`, `docs/data.md`, `evals/*.json`).
**Question:** what are our realistic options for better data (real volume, overnight session, futures) for the Silver Bullet advisor? We have `h0d4r1/SPX` (public, Apache-2.0, SPXUSD CFD 1-min 2010–2023, `Volume=0`) and found `h0d4r1/NSX` empty (headers only — ROUND9 addendum).

---

## 0. TL;DR — recommendation

1. **Free first step (do now):** add `syncster-data/historical-market-data` (config `futures`: **ES and NQ 1-min bars, 2016-05-29 → 2026-10-20, real volume, 3.6M rows each, 35–41 MB parquet — verified by direct download**) plus `Khanhpham1992/es-futures-1m` (ES 1-min 2020-11 → ~2023, 1.28M rows, volume present) to the existing `HF_DATASETS` registry (multi-symbol plumbing shipped in ROUND10). Zero cost, minutes of setup, fits the current `sbdrl ingest` path. Validate roll handling + tz before training (see §8 caveats).
2. **Paid fallback (budget ≤ ~$300):** **Databento** GLBX.MDP3 `OHLCV-1m` for ES+NQ from **2010-06-06** — pay-as-you-go ≈ **$0.50/GB** (confirm with `Historical.metadata.get_cost`; bars-only is likely low tens of $), or Standard plan **$199/mo** ($74 first month after $125 credit) if we also want live/trades. Exchange-grade provenance (raw CME MDP 3.0), no venue license needed for internal T+1 use.
3. **Cheapest way to fill the 2008–2016 gap:** **MarketParquet** continuous ES 1-min from **Jan 2008**, **$79 one-time**, exportable files, internal-use license OK (no redistribution — fine, we only train).
4. **Later, if a live feed is needed:** IQFeed ≈ **$108/mo** + $50 setup, ES 1-min since **Sep 2005**, API included.
5. **SPX options data:** defer. If wanted: ThetaData **$40/mo** (4 y options history) or Databento OPRA.PILLAR (~$2k for 7 y SPX) or CBOE DataShop (~$2.2k for 8 y SPX+SPXW). Free delayed quotes exist on cboe.com but are not bulk history.
6. **Not viable for 1-min training:** Stooq (no 1-min; 5m/1h only ~1–2 months back), Yahoo (1m = 7 days, 5m = 60 days), Alpha Vantage free (~100 points), Tiingo (IEX-only, ~2,000 intraday points, no futures), Alpaca free (stocks only, 7+ y 1-min but 15-min delayed — useful as an SPY proxy, not ES), Kaggle/GitHub mirrors (short windows or unreliable volume).

Full ranking with quality × cost × effort scores in §9.

---

## 1. Why we need better data — what our actual numbers say

**Our data today** (`docs/data.md`, ROUND2 EDA): `h0d4r1/SPX` = MT4 export of a **SPXUSD CFD**, 3,497,069 1-min bars 2010-11-14 → 2023-12-29 (no 2013), CSV `Time` = America/New_York (validated), **~20 h/day** (nights+weekends missing, reported not filled), a **CFD reset bar** near the daily roll, and **`Volume = 0` on every bar**. Consequences already measured:

- ROUND5 (data-features review): the whole volume block (`illiq_amihud`, `ofi`, `vwap_dev`) is **NaN on all bars** → dead features; news flags constant-0.
- The **03:00–04:00 "London" killzone has no real overnight session** in a CFD feed (176,057 killzone bars vs AM 181,700 / PM 170,015 — the bars exist but the market behind them is thin/synthetic).
- ROUND9/ROUND10 honest conclusion on this data: **no statistically solid ranking edge in any killzone** (gate FAIL on all runs). Concrete numbers from `evals/`:

| run | events | pooled PR-AUC (base) | per-killzone PR-AUC CI-lower | acted trades | expectancy @0.1R | coverage | gate |
|---|---|---|---|---|---|---|---|
| gbm-v3-leakfree (w30×v60) | 858 | 0.403 (0.402) | — | 7 | +0.286R (old rule) | 0.945 | FAIL |
| gbm-v5-w45 (w45×v60) | 1,155 | **0.384 (0.378)** | Lon 0.323 / AM 0.330 / PM 0.314 | 100 | **+0.113R, CI includes 0** | 0.68 | FAIL 3/14 |
| gbm-v6-w45v30 | 1,155 | 0.368 (0.377) | all ≤ 0.32 | 17 | −0.171R | 0.74 | FAIL 2/14 |
| gbm-v6-am (AM only) | 544 | 0.377 (0.364) | — | 0 | — | 0.92 | MCC **+0.062** |

**What the literature says is achievable at 1-min** (so we calibrate expectations):

- Boller, Leippold & Wang, *"Intraday Market Return Predictability Culled from the Factor Zoo"* (Management Science 71(9):7731–7751, 2025; https://ideas.repec.org/a/inm/ormnsc/v71y2025i9p7731-7751.html, Duke PDF https://public.econ.duke.edu/~boller/Papers/HFML_Sup_App.pdf): at **1-minute horizons most ML models get R² < 0.05%**, the best individual models ~**0.3%**; a **4-hour window around the European open carries the entire average market return with Sharpe ≈ 1.6 robust after transaction costs**. Note 03:00–04:00 NY ≈ 07:00–08:00 GMT — our "London" killzone overlaps the European open, i.e. the one window where the literature finds persistent intraday predictability.
- arXiv:2508.06788, *"Returns and Order Flow Imbalances: Intraday Dynamics and Macroeconomic News Effects"* (https://arxiv.org/abs/2508.06788): on **E-mini S&P 1-second BBO data**, order-flow imbalance strongly predicts returns at high frequency, but macro news changes the price-impact/flow-impact regime — i.e. volume/OFI features only work **with real volume**, which SPX CFD lacks.
- arXiv:2512.12924, *"Interpretable Hypothesis-Driven Trading: rigorous walk-forward validation for microstructure signals"* (https://arxiv.org/html/2512.12924v1): realistic, cost-aware walk-forward microstructure signals on US equities yield **modest** results (≈ Sharpe 0.33 after costs) — a caution that our gate (PR-AUC ≥ 0.36 with CI > 0.325 in every killzone, DSR ≥ 0.95) is **stricter than what the literature says is generally attainable at 1-min**; PR-AUC ≈ base (our 0.384 vs 0.378) is exactly the literature's "no measurable ranking edge" zone.

**Interpretation:** our pipeline is now trustworthy (leak-free, embargoed, honest calibration — ROUND6–9), and the flat result is most plausibly a *data* problem (dead volume features + synthetic overnight), not only a modeling problem. ES/NQ futures 1-min with real volume is the highest-value next input (ROUND9 decision point #1).

---

## 2. Paid vendors — ES/NQ 1-min historical, 2026 pricing (accessed 2026-12-16)

| Vendor | Data | 1-min depth | Cost (2026) | License for our use (training only) | Fit |
|---|---|---|---|---|---|
| **Databento** (GLBX.MDP3) | CME Globex MDP 3.0 raw + derived bars | **1-min bars from 2010-06-06**; MBO (order book) only from 2017-05-21; top-of-book 1 y on Standard | Pay-as-you-go **from $0.50/GB** (exact rate in portal; use `Historical.metadata.get_cost` before buying; batch re-download free 30 d). **Standard $199/mo** ($74 first month w/ $125 new-user credit) incl. 16+ y bars, 1 y trades, 1 mo depth | Historical T+1: **no exchange license needed for internal use**; redistribution needs Plus/Unlimited + venue license | **Best provenance (raw CME)**; API + DBN decode ≈ 1 day effort. https://databento.com/datasets/GLBX.MDP3 , https://databento.com/docs/api-historical/metadata/metadata-get-cost , https://databento.com/docs/faqs/usage-pricing-and-data-credits , license https://databento.com/legal/user-agreement |
| **CME DataMine** | CME's own archive, 450+ TB, benchmark markets to the 1970s | MDP 3.0 intraday from ~2008+ (quote-based) | **Not publicly priced** — per-dataset order, request a quote | Internal use standard; redistribution licensed separately | Enterprise-grade; onboarding in days-weeks; overkill unless institutional. https://datamine.cmegroup.com |
| **IQFeed (DTN)** | Live feed + full history API | ES 1-min **since Sep 2005** | **≈ $108.15/mo + $50 setup** | Internal use OK | Best "live + deep history" combo; good later for a live advisor. https://londonstrategicedge.com/directory/data-providers/dtn-iqfeed/ , https://thortradecopier.com/blog/best-futures-data-feeds-compared |
| **MarketParquet** | Continuous futures bars, exportable files | Continuous **ES 1-min from Jan 2008** (MES from May 2019) | **$79 one-time**; free samples + 1 wk of 1-min | Internal use OK; **no redistribution/repackaging** | Cheapest $/year of history; fills the 2008–2016 gap Databento lacks. https://marketparquet.com/guides/free-es-mes-futures-historical-data , license https://marketparquet.com/license |
| **Kibot** | Continuous futures 1/5/15/30-min + separate tick package, 83 symbols | ES 1-min since **2009-09-27** | **$520 one-time** (83 symbols 1-min); tick package **$1,420** | Internal use only, **redistribution prohibited**; downloaded data stays yours | More symbols/ticks than we need. https://www.kibot.com/historical-data/continuous-futures-contracts-1-minute-intraday-data.html , license https://www.kibot.com/license.html |
| **Sierra Chart** | CME historical feed | 1-min from **Jun 2008**, trades from 2011 | **from $26/mo** | **In-platform only** — cannot be used outside the program | Poor fit for our Modal/parquet pipeline (export is laborious). thortradecopier table 2026-11 |
| **Polygon.io → Massive** | Stocks/options/futures APIs | Futures: CME venues, 1-min bars from ~2008–2011 per sources; no futures L2 (top-of-book only) | Futures plans **$0 / $29 / $79 / $199 per mo** (Advanced $199 non-professional); stocks: Basic $0 (2 y, EOD), Starter $29 (5 y), Developer $79 (10 y), Advanced $199 (20+ y, real-time) | Redistribution requires paid/commercial license | Convenient API if we want a subscription instead of files. https://polygon.io/pricing , https://massive.com/compare/massive-vs-tiingo |
| **ThetaData** | Options (NBBO, trades, Greeks computable) + EOD; futures limited | Options history **4 / 8 / 12 y** by tier | **Options Value $40/mo ($32 annual), Standard $80 ($64), Pro $160 ($128)**; free tier = 1 y EOD stocks+options, 20 req/min, 1-day delay | **Personal use only; delete data within 30 days of canceling** | Cheapest options history (see §6). https://thetadata.net/docs/Articles/Getting-Started/Subscriptions.html |
| **Alpaca** | US stocks (SIP), options on paid | Stocks 1-min **7+ y** on **free Basic** (only data >15 min old; 200 req/min); real-time SIP = **$99/mo** (Algo Trader Plus, also OPRA options) | $0 / $99/mo | Free tier = personal/non-commercial display rules | **No futures** — not an ES source; free SPY 1-min is a possible equity proxy. aistocktradingbots.com/blog/alpaca-api-pricing/ |
| **Tiingo** | IEX-only intraday + EOD | Intraday ≈ last **2,000 points**; EOD 30+ y | $30–$50/mo | Commercial license for redistribution | **No futures, no deep intraday** — not usable. https://www.tiingo.com/about/pricing |

Consolidated comparison tables (accessed 2026-12-16): https://thortradecopier.com/blog/historical-futures-data-sources , https://www.quantvps.com/blog/cme-historical-data-complete-guide , https://www.quantvps.com/blog/best-sources-for-tick-aggregated-futures-data .

**Which give 1-min bars back to 2010–2020 (our window of interest):** Databento (2010-06 ✓), IQFeed (2005 ✓), MarketParquet (2008 ✓), Kibot (2009 ✓), Sierra Chart (2008 ✓, in-platform), Massive futures (~2008–2011, plan-dependent), CME DataMine (~2008+, quote). **Not:** ThetaData (options-centric), Alpaca, Tiingo, Stooq, Yahoo, Alpha Vantage free.

---

## 3. Free alternatives — what actually exists (verified 2026-12-16 via HF/GitHub/Kaggle APIs)

### 3.1 Hugging Face — the best free options

| Dataset | Contents (verified by direct download / datasets-server API) | Range / size | License | Verdict |
|---|---|---|---|---|
| **`syncster-data/historical-market-data`** (mirror: `Garyliuwen/historical-market-data`, 134k downloads) | Config `futures`: **`data/futures/1m/ES.parquet` (35.3 MB), `NQ.parquet` (41.2 MB)**, GC, SI — columns `ts, symbol, open, high, low, close, volume`, ts = tz-aware **UTC** | **ES: 3,645,280 bars, 2016-05-29 → 2026-10-20; NQ: 3,622,049 bars, same range.** 0 zero-volume bars; ~350k bars/y (≈23 h/day); RTH (09:30–16:00 NY) = **78.6% of volume**, peak hours 15:00/10:00/09:00 NY | card says `license: other` (no explicit license) — **internal training OK, do not redistribute** | **Best free source: real volume + full overnight + parquet + HF-registry-ready** |
| **`Khanhpham1992/es-futures-1m`** (mirror `msj-21/es-futures-1m`) | `es_continuous_1m.parquet` (14.9 MB) + `es_features_ready.parquet` (267 MB); cols `instrument_id, open..close, volume, adj_*, datetime` | **1,280,878 rows from 2020-11-17** (≈ 24 h 1-min → ends ≈ mid-2023), volume present | none set | Free ES 1-min overlapping our SPX 2021–2023 window — good for a head-to-head vs SPX CFD |
| **`brkly03/CME-Globex-MDP-3.0`** (Kronos benchmark) | `kronos_dataset/ES_1m_all.csv` (330 MB, ~4.69M rows), `NQ_1m_all.csv` (321 MB), `GC_1m_all.csv` (169 MB); cols `timestamps,open,high,low,close,volume,amount` | ~4.7M 1-min bars each (≈ 9 y at 24 h) | none set | **MDP 3.0 provenance (exchange-grade)** but the `timestamps` column is a plain integer row index (0,1,2,…) — timestamps must be reconstructed/verified before use |
| HF full-text search for other ES/NQ 1-min | `Francois/futures_es` (empty); no other quality NQ 1-min hits | — | — | nothing else of note |

### 3.2 GitHub / Kaggle / misc free

- **GitHub `mihaixc/nq-data`**: daily 1-min + 5-min NQ front-month CSVs per CME session, auto-fetched from **Yahoo Finance** — README itself warns "volume on futures from Yahoo is unreliable; Yahoo only keeps 1m for ~7 days, so gaps if the workflow stops". Useful for shape, not for volume. https://github.com/mihaixc/nq-data
- **GitHub `TamaraKGreen/nq-futures-stats-research`**: claims NQ from 2010, ES from 2011, gold from 2013 1-min — but the data lives in a **separate private repo** (`TamaraKGreen/nq-research-data`), not committed. Not accessible without asking the author. https://github.com/TamaraKGreen/nq-futures-stats-research
- **Kaggle**: `tgtanalytics/nq-futures-1min-bar-2022-2025` (NQ 1-min 2022-12-26 → 2025-12-11); `youneseloiarm/nasdaq-cme-future-nq` (TradingView-sourced multi-timeframe NQ). Short windows; TradingView data redistribution restricted. https://www.kaggle.com/datasets/tgtanalytics/nq-futures-1min-bar-2022-2025 , https://www.kaggle.com/datasets/youneseloiarm/nasdaq-cme-future-nq
- **Stooq**: free, but **no 1-min**; 5-min and 1-hour bulk CSVs only, rolling **~1–2 months** back; daily goes back decades (`ES.F` daily is free and deep). Commercial use/redistribution prohibited. https://stooq.com , stockmarketstack.com/tools/stooq
- **Yahoo Finance** (via yfinance/chart API): **1m = last 7 days; 5m/15m/30m/60m = 60 days; 1h = 730 days**; daily deep (^GSPC since 1928). Personal use only. So Yahoo can never backfill 1-min — the mihaixc trick only accumulates going forward.
- **Alpha Vantage free**: intraday 1min supported but only ~**last 100 points**, 25 calls/day; extended intraday is premium. Not viable.
- Our own GitHub mirror `BongweKE/Hist_Data_SPX` = same SPX CFD data as `h0d4r1/SPX` (HF primary per `docs/data.md`).

---

## 4. `h0d4r1` account audit (HF API `?author=h0d4r1`, accessed 2026-12-16)

| Dataset | What it actually is | Market data? |
|---|---|---|
| `h0d4r1/SPX` | Our SPXUSD CFD 1-min 2010–2023 + news.csv, Apache-2.0 | ✅ (Volume=0) |
| `h0d4r1/NSX` | `DAT_MT_NSXUSD_M1_*.csv` 2010–2024, WTFPL — **yearly files ~1.2 KB, headers only** (ROUND9 addendum: 381,781 bars ingested, 133 w45 events — dead end) | ❌ empty |
| `h0d4r1/hakilendi` | `transactions.csv` (User, Product, Interaction, ProductName) — bank product-interaction data | ❌ |
| `h0d4r1/fraud_dataset`, `h0d4r1/BDF_Fraud_AML` | fraud/AML transaction datasets | ❌ |
| `h0d4r1/FRAMES_ForestStructureTreeRingWidth`, `h0d4r1/DendochronologyAfrica` | forestry / tree-ring CSVs | ❌ |
| `h0d4r1/PublicFabricDataLakeParquetUploads` | generic parquet uploads | ❌ |

**Conclusion:** nothing else on the account is market data; `NSX` is confirmed empty. A second real dataset must come from §2/§3.

---

## 5. SPX cash vs ES futures — does it matter for our killzones? Yes.

- **Hours:** ES trades on CME Globex **Sun 18:00 → Fri 17:00 ET (≈23 h/day, 17:00–18:00 maintenance break)**; the SPX cash index exists only 09:30–16:00 ET. Our SPXUSD **CFD** feed covers only ~20 h/day and inserts a **CFD reset bar** at the daily roll. (https://spxtospy.com/articles/es-futures-trading-hours.html , https://ordermap.si/blog/es-futures-trading-hours-sessions)
- **Overnight volume is real in ES:** ETH (18:00–09:30 ET) typically carries **25–35% of RTH volume**; in the free syncster ES series we measured **21.4% of all volume outside 09:30–16:00 NY**, with genuine volume peaks at 09:00–11:00 and 15:00 NY. So the **03:00–04:00 "London" killzone has real order flow in ES but only a synthetic/thin stream in the SPX CFD** — this is exactly the killzone ROUND9 flagged as most affected. (Academic: daytime-vs-overnight studies in equity index futures, https://www.researchgate.net/publication/267858545_Daytime_vs_Overnight_Trading_in_Equity_Index_Futures_Markets)
- **Lead-lag:** ES futures **lead** the SPX cash index, especially overnight (electronic, nearly 24/5; market makers reprice off ES before the cash open). Overnight ES is the standard real-time fair-value/sentiment gauge. So ES is both the tradable instrument and the better information source.
- **Settlement differs:** ES settles 16:15 ET (CME), SPX at the 16:00 ET close auction — matters for prev-day H/L "draw on liquidity" definitions.
- **ICT-native:** the Silver Bullet was designed on **ES and NQ** (`/home/pro-g/NOTES/Trading/Models/Silver Bullet.md`: "designed and experimented on the index like NASDAQ (NQ Futures) and E-mini (S&P 500)"). Our SPX CFD is a proxy; ES is the instrument the confluence was defined on.
- **Feature impact:** with ES volume, the dead block from ROUND5 (`illiq_amihud`, `ofi`, `vwap_dev`) comes alive — and the literature (§1) says OFI/volume features are precisely what carry 1-min predictability.

---

## 6. SPX options data (options volume as sentiment) — cost/availability 2026

| Source | Depth | Cost (2026) | Notes |
|---|---|---|---|
| **CBOE DataShop** | SPX/SPXW options from **Jan 2012** | per-file: 1 day full-US EOD summary $50, option trades $132, 1-min quotes $740; **SPX+SPXW 8 y ≈ $2,200** | official exchange files; IV/Greeks add-on. stockmarketstack.com/tools/cboe-datashop |
| **Databento OPRA.PILLAR** | tick-level US options from **2013** | pay-as-you-go/subscription from $199/mo; **7 y of SPX options ≈ $2,018** | no precomputed IV/Greeks (compute yourself). concretumgroup.substack.com/p/spx-options-database-databento-vs |
| **ThetaData** | options **4/8/12 y** | **$40 / $80 / $160 per mo**; free 1 y EOD | personal-use license, delete ≤30 d after cancel; NBBO quotes. thetadata.net |
| **Massive (Polygon) options** | ≤5+ y by tier | $0–$199/mo | API convenience. polygon.io/pricing |
| **CBOE delayed quotes on cboe.com** | 15-min delayed, free | free | context only, not bulk history |

**Recommendation:** defer options data. It is a *sentiment* add-on, not a replacement for 1-min price/volume; cheapest history is ThetaData $40/mo if we want it later. Budget the money for ES/NQ bars instead.

---

## 7. Licensing / redistribution — we only need it for training

- **We do NOT redistribute** purchased data; we train on it and keep derived artifacts (features/labels/models) internal or publish only metrics/model cards. Under that constraint **every paid option in §2 is usable**: Kibot and MarketParquet explicitly allow internal use and prohibit only redistribution/resale (https://www.kibot.com/license.html , https://marketparquet.com/license); Databento needs **no venue license for T+1 historical data unless redistributing** (redistribution needs Plus/Unlimited, https://databento.com/legal/user-agreement); CME DataMine and IQFeed likewise license internal use; ThetaData is personal-use + delete-after-cancel; Massive redistribution needs a commercial license.
- **HF datasets with `license: other`/unset** (syncster, es-futures-1m, brkly03): fine for internal training, **do not re-publish the raw files**; note the license in the dataset card we create.
- **`h0d4r1/SPX` is Apache-2.0** — redistributable; anything we derive and publish should stay limited to permissively licensed data or stay private.
- **Stooq/Yahoo/Alpha Vantage free tiers: personal-use ToS** — OK to train on locally, not to redistribute or use commercially.
- Practical rule for the repo: purchased/downloaded raw data lives in the **private** HF dataset or GCS bucket; only the Apache-2.0 SPX-derived artifacts (and metrics) go public. Pin `revision=` in `HF_DATASETS` as we already do (ROUND5/ROUND10).

---

## 8. Caveats & verification steps before training on any new source

1. **Roll handling** of the continuous series (syncster `ES` is a single back-adjusted-or-front-month series — the card doesn't say which; check quarterly roll windows for jumps before trusting long-window features). Databento/MarketParquet/Kibot ship explicit continuous contracts with documented roll rules — an advantage.
2. **Timezone:** syncster `ts` is UTC (verified tz-aware); convert to America/New_York via zoneinfo exactly like the SPX pipeline (ADR-0003). brkly03 Kronos CSVs have integer timestamps — must be mapped to real datetimes and verified against a known date.
3. **Validate against a known-good sample:** cross-check any free source against a Databento free sample / CME settlement prices (e.g. 2020-03-12 ES −10.7% daily move appears in syncster — good sign; check more days).
4. **Cost discipline for Databento:** call `Historical.metadata.get_cost` before any batch download; batch downloads re-downloadable free for 30 days.
5. Re-run the full ROUND5 protocol on the new data: EDA tz validation, gap report, killzone counts, event re-baseline, then WFO + gate. Primary KPIs for the ES switch: **London-killzone PR-AUC CI lower > base, volume-feature block non-NaN, event counts, acted expectancy CI > 0**.

---

## 9. Ranking — (data quality for our use case) × (cost) × (setup effort)

Scores: quality = 1-min depth into 2010–2020 + real volume + overnight + exportable to our parquet/HF pipeline + provenance; cost = total $; effort = hours to first training run. (H=high, M=medium, L=low)

| Rank | Option | 1-min depth | Cost | Effort | Quality | Notes |
|---|---|---|---|---|---|---|
| **1** | **HF `syncster-data/historical-market-data` (futures cfg: ES+NQ)** | 2016-05 → 2026-10 ✓ (2016 start, not 2010) | **$0** | **L** (HF registry already supported) | M-H (volume+overnight verified; provenance/license "other"; rolls unverified) | **Do now** |
| **2** | **HF `Khanhpham1992/es-futures-1m`** (+msj-21 mirror) | 2020-11 → ~2023 ✓ overlaps SPX window | $0 | L | M-H | head-to-head ES vs SPX CFD on identical dates |
| **3** | **Databento GLBX.MDP3 OHLCV-1m** | **2010-06 → now ✓** | ~$0.50/GB pay-as-you-go (bars-only likely low tens of $; confirm via get_cost) or $199/mo | M (API+DBN ≈ 1 day) | **H (raw CME MDP3.0)** | **Paid fallback #1** — best provenance, full 2010+ depth |
| **4** | **MarketParquet continuous ES 1-min** | **2008-01 → now ✓** | **$79 one-time** | L (files → upload to private HF/GCS) | H (documented continuous contract) | **Paid fallback #2** — cheapest way to fill 2008–2016 |
| 5 | IQFeed subscription | 2005-09 → now ✓ + live | ~$108/mo + $50 | M | H | if/when a live advisor is needed |
| 6 | Kibot 83-symbol 1-min | 2009-09 → now ✓ | $520 one-time (+$1,420 ticks) | L | H | overkill for ES/NQ only |
| 7 | Massive/Polygon futures API | ~2008–2011 → now | $199/mo | M | M-H (no futures L2) | if API subscription preferred over files |
| 8 | brkly03 Kronos MDP3.0 CSVs | ~9 y (timestamps broken) | $0 | M (repair timestamps) | M (MDP3.0 provenance) | backup free source |
| 9 | CME DataMine | 2008+ / 1970s benchmarks | quote-based (enterprise) | H | H | only if institutional budget |
| 10 | Sierra Chart feed | 2008-06 → now | $26/mo | H for us (in-platform only) | H | poor fit for Modal pipeline |
| — | Stooq / Yahoo / AV free / Tiingo / Alpaca / Kaggle mirrors | 1m ≤ 7–60 d, or no futures, or short windows | $0 | L | L for this use case | not viable for 1-min training; Stooq daily + Alpaca SPY 1-min (7+ y) usable as free context |
| — | SPX options (CBOE DataShop / Databento OPRA / ThetaData / Massive) | 2012–2013 → now | $40/mo → ~$2.2k | M | sentiment add-on | **defer** |

**Concrete plan:**
- **Free first step (this week):** register `syncster-data/historical-market-data` (futures config) as dataset `ES`/`NQ` and `Khanhpham1992/es-futures-1m` as `ES2` in `HF_DATASETS` (pin revisions); validate §8; run `sbdrl ingest/eda/features` on ES 2016–2023; rerun the gbm-v6-w45 config under the same WFO+gate; compare London-killzone metrics and volume-feature revival vs the SPX run; also run the ES-vs-SPX head-to-head on 2020–2023.
- **Paid fallback (owner decision, budget ≤ ~$300):** Databento pay-as-you-go for GLBX.MDP3 `OHLCV-1m` ES+NQ 2010-06 → 2023-12 (get_cost first), and/or MarketParquet $79 for the 2008–2016 continuous ES. Store raw files in the **private** HF dataset/GCS; register as pinned revisions; never redistribute.
- **Later:** IQFeed if live data is needed; ThetaData $40/mo if SPX options sentiment is wanted.

---

## 10. Key URLs (all accessed 2026-12-16)

- Databento: https://databento.com/datasets/GLBX.MDP3 · https://databento.com/docs/venues-and-datasets/glbx-mdp3 · https://databento.com/docs/api-historical/metadata/metadata-get-cost · https://databento.com/docs/faqs/usage-pricing-and-data-credits · https://databento.com/legal/user-agreement · https://databento.com/pricing
- CME DataMine: https://datamine.cmegroup.com · catalog https://datamine.new.cmegroup.com
- IQFeed: https://www.iqfeed.net · profile https://londonstrategicedge.com/directory/data-providers/dtn-iqfeed/ · https://thortradecopier.com/blog/best-futures-data-feeds-compared
- MarketParquet: https://marketparquet.com/guides/free-es-mes-futures-historical-data · license https://marketparquet.com/license
- Kibot: https://www.kibot.com/historical-data/continuous-futures-contracts-1-minute-intraday-data.html · license https://www.kibot.com/license.html
- Massive/Polygon: https://polygon.io/pricing · https://massive.com/compare/massive-vs-tiingo
- ThetaData: https://thetadata.net/docs/Articles/Getting-Started/Subscriptions.html
- Alpaca: https://aistocktradingbots.com/blog/alpaca-api-pricing/
- Tiingo: https://www.tiingo.com/about/pricing
- Stooq: https://stooq.com · review https://stockmarketstack.com/tools/stooq
- Yahoo limits: https://www.ml4trading.io/docs/data/providers/yahoo/
- Consolidated vendor tables (2026): https://thortradecopier.com/blog/historical-futures-data-sources · https://www.quantvps.com/blog/cme-historical-data-complete-guide · https://www.quantvps.com/blog/best-sources-for-tick-aggregated-futures-data
- Options data: https://concretumgroup.substack.com/p/spx-options-database-databento-vs · https://stockmarketstack.com/tools/cboe-datashop · https://www.quantvps.com/blog/download-historical-options-data
- HF datasets (API-verified 2026-12-16): https://huggingface.co/datasets/syncster-data/historical-market-data · https://huggingface.co/datasets/Garyliuwen/historical-market-data · https://huggingface.co/datasets/Khanhpham1992/es-futures-1m · https://huggingface.co/datasets/msj-21/es-futures-1m · https://huggingface.co/datasets/brkly03/CME-Globex-MDP-3.0 · author listing https://huggingface.co/api/datasets?author=h0d4r1
- GitHub/Kaggle: https://github.com/mihaixc/nq-data · https://github.com/TamaraKGreen/nq-futures-stats-research · https://www.kaggle.com/datasets/tgtanalytics/nq-futures-1min-bar-2022-2025 · https://www.kaggle.com/datasets/youneseloiarm/nasdaq-cme-future-nq
- ES hours/sessions: https://spxtospy.com/articles/es-futures-trading-hours.html · https://ordermap.si/blog/es-futures-trading-hours-sessions
- Literature: https://ideas.repec.org/a/inm/ormnsc/v71y2025i9p7731-7751.html (Boller et al. 2025) · https://public.econ.duke.edu/~boller/Papers/HFML_Sup_App.pdf · https://arxiv.org/abs/2508.06788 · https://arxiv.org/html/2512.12924v1 · https://www.researchgate.net/publication/267858545_Daytime_vs_Overnight_Trading_in_Equity_Index_Futures_Markets
- Repo: `docs/data.md`, `docs/council/ROUND5_COUNCIL.md` … `ROUND10_PACKAGING.md`, `evals/gbm-v5-w45.json`, `evals/gbm-v6-*.json`, `docs/research/inbox/ml-research.md`
