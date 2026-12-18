# Zero-shot transfer test: promoted pool model on US30USD + GC (2026-12-18)

**Question.** The promoted working baseline (`pool-w30-3sym-m12-vf8-s20-mon-auto-ma20-9bf6dd1-20261218-062000`,
trained on the **ES + NAS100USD + NQ** pool only) pays net +0.264R/trade on its own out-of-pool
events. Does that edge **transfer zero-shot** to instruments it never saw — the Dow CFD
(**US30USD**) and **Gold (GC)** from `syncster-data/historical-market-data`?

**Answer: no.** On US30USD the acted trades are *frequent winners but small* (win rate 73%,
expectancy **−0.019R** — DoL-capped winners vs full −1R losers), so a $10k account at 1% risk
ends at **$9,944.99 (−0.55%)**; at 0.5% **$9,973.98**. On GC (only ~1 year of history, 85
events, **1** acted trade) the sim is a single +0.19R trade → **$10,019.03** at 1%. Net of a
flat 0.1R/trade cost, US30USD ends at **$9,689.57**. There is no evidence of transferable
edge; the point estimates are within noise of zero, consistent with the pooled Holm result
(0/44 rejected at α=0.05).

---

## 1. Method

1. **Data** (Modal volume `sbdrl-data`, read-only): `processed/features_US30USD.parquet`
   (576,497 1m bars, 2023-02-14 → 2026-10-02), `processed/features_GC.parquet` (371,350 bars,
   2025-09-19 → 2026-10-08), and the matching `labels_{SYM}_w45_slsweep_tpdol.parquet`
   (400 / 85 SB events; index `event_time` UTC, columns include `direction`, `ret_R`,
   `killzone`). Labels are the promoted run's triple-barrier variant: window w45, SL =
   sweep-extreme, TP = distance-to-opposite-liquid-side (DoL, capped at `tp_r`), so
   losers are exactly −1R and winners are capped — this geometry drives the
   high-win-rate / negative-expectancy pattern below.
2. **Model**: `huggingface_hub.hf_hub_download("h0d4r1/sbdrl-models", "model.pkl")` (public),
   md5 `6279e6cf6f779b0516f76440af429276` — verified **byte-identical** to the Modal
   `sbdrl-models` volume copy (`pool-w30-3sym-m12-vf8-s20-mon-auto-ma20/model.pkl`). The
   published bundle is slim (`{models: 167 fold LGBMs, feature_cols: 106}`); the advisor half
   (Mondrian isotonic calibrators + Mondrian conformal + tuned `p_thresh`) is **not**
   persisted, so it was refit on the promoted run's *pooled OOS events* (`sbdrl-runs`,
   2,175 events, ES/NQ/NAS100USD only — never US30USD/GC) with the run's tuned
   `alpha=0.2, p_thresh=0.5, alpha_margin=0.12, flat_mass=0.0`, binary target
   `y=(label==1)` / conformal `y3=±1` exactly as `train.py`. Sanity: the refit act rule fires
   on 18.4% of the pool OOS events vs the run's stored 20.1%.
3. **Scoring**: `sbdrl.advisor.advise_bars(features_path, bundle, labels_path,
   killzones=["SB_AM","SB_PM"])` per symbol over its **full history** (W13: London is
   no-trade). Acted = the one act rule (Mondrian conformal singleton {win} ∧ `p_cal ≥ 0.5`).
   Advice rows are joined with the labels on event time to get `ret_R` per event.
4. **Simulation**: account starts at **$10,000**; for each acted event in time order
   `pnl = equity × risk_frac × ret_R` with `risk_frac ∈ {0.01, 0.005}`, compounded
   (`equity += pnl`). A net variant subtracts a flat **0.1R per trade**. Breakdowns:
   per-year / per-month / per-ISO-week of acted trades; seasonality (all SB events, acted or
   not) by day-of-week, month-of-year, week-of-month, killzone. All pipeline code:
   `dashboard/scripts/make_transfer.py`; data+charts: `dashboard/public/data/transfer.json`,
   `dashboard/public/assets/transfer-*.png`.

## 2. Results

| symbol | history | scored AM/PM bars | SB events | acted | act rate | win rate | total R | expectancy R | max DD (R / $ @1%) | final eq 1% | final eq 0.5% | final eq 1% net 0.1R |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| US30USD | 2023-02 → 2026-10 | 110,503 | 400 | **26** | 6.5% | **73.1%** | **−0.49** | **−0.019** | −2.37 / −$240.08 | **$9,944.99** | $9,973.98 | $9,689.57 |
| GC | 2025-09 → 2026-10 | 31,919 | 85 | **1** | 1.2% | 100% | +0.19 | +0.19 | 0 / 0 | **$10,019.03** | $10,009.51 | $10,009.03 |
| pooled | — | 142,422 | 485 | 27 | 5.6% | 74.1% | −0.30 | −0.011 | — | — | — | — |

Per-year US30USD (trades, R, win rate): 2023 (7, −0.12, 57%), 2024 (10, **+1.64**, 90%),
2025 (3, −0.64, 67%), 2026 (6, −1.37, 67%). GC: 2026 only (1, +0.19).

Seasonality (pooled, acted trades; all 485 events tracked): **all 27 acted trades are in
SB_AM** — SB_PM produced 0 acted of 149 events and London 0 of 54 (no-trade zone). By
day-of-week: Mon +1.64R (6), Tue +2.38R (3), Wed −2.07R (7), Thu −1.24R (4), Fri −1.00R (7);
no weekend events. By month: Apr +1.60R (6), Jul +0.87R (3) positive; Aug −1.04R (4),
Sep −0.86R (7) negative; Jan/Dec 0 acted of 63 events. By week-of-month: week 1
−1.81R (3), weeks 2–5 roughly flat. None of these cells has enough n to mean anything
individually (27 trades total), but nothing here suggests a exploitable calendar pattern.

Charts: `transfer-equity.png` (both equity curves at 1%), `transfer-yearly.png`,
`transfer-dow-month-heatmap.png` (month × dow acted PnL), `transfer-seasonality.png`
(dow + killzone panels), `transfer-perkz.png`.

## 3. Honest caveats

- **CFD data quality**: US30USD/NAS100USD are CFD 1m files with synthetic volume (see
  `docs/council/ROUND21_W22-W25.md` §3) — the volume features the model leans on are not
  real book flow on these symbols; GC is a futures file but its history here is only ~13
  months / 85 events / **1 acted trade** — the GC result is statistically empty.
- **Slim published bundle**: `model.pkl` ships only `{models, feature_cols}`; the
  calibrator/conformal were refit on the promoted run's pooled OOS (a held-out set w.r.t.
  each fold, but not the exact val-tail objects the run used — refit act rate 18.4% vs
  stored 20.1%). The act rule is therefore *reconstructed*, not byte-identical.
- **No microstructure cost model** in the headline sim (spread/slippage per symbol-killzone
  as in `sbdrl.eval.costs`); only the flat **0.1R/trade** variant is included. On the pool,
  realistic AM/PM cost was ~0.11–0.13R, so the net variant is the more realistic one.
- **Label geometry**: winners are DoL-capped (`tp_source="dol"`), losers exactly −1R, so
  win rate and expectancy decouple — the 73% win rate on US30USD coexists with negative
  expectancy. This is a property of the label, not of the transfer per se.
- **Selection**: the promoted run was itself selected from a 44-config ledger with
  Holm 0/44 rejected — so even the in-pool edge is not 5%-significant; a null transfer
  result is the expected outcome, not a surprise.

## 4. Conclusion on transferability

The promoted model's ranking edge does **not** transfer to US30USD or GC at the traded
killzones: 27 acted trades, expectancy −0.011R pooled, and a $10k account at 1% risk ends
slightly below start on US30USD ($9,944.99) with a single scratch-positive trade on GC
($10,019.03). The AM/PM-only abstention rule stays conservative out-of-pool (5.6% act rate),
which is the designed behavior, but the acted set on new instruments is too small and too
unprofitable to trade. Treat the model as **pool-specific (ES/NQ/NAS100USD)** until a
multi-asset pool that *includes* the target instrument is trained and gated.

---

Reproduce:

```bash
cd /tmp/dash-transfer   # worktree, branch feat/dashboard-transfer
SBDRL_TRANSFER_DATA_DIR=/tmp/sbdrl-transfer-data \
  /home/pro-g/ProG/SBDRL/.venv/bin/python dashboard/scripts/make_transfer.py
# inputs are auto-pulled from modal volumes sbdrl-data / sbdrl-runs / sbdrl-models and
# h0d4r1/sbdrl-models if missing (see the module docstring for the exact commands)
```
