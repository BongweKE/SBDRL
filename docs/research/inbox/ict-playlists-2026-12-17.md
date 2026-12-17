# ICT playlist gist — 2026-12-17 (owner-supplied playlists)

Playlists (owner, 2026-12-17):
- `PL0cVne9BCLXzx7A4A-kFSTT_TG9bxu4Eb` — "ICT Silver Bullet" (42 vids: SB time-based model,
  FVG/SB live examples, Judas swing, executions, market structure, OTE pattern recognition
  series vol 1-20, orderblocks, reclaimed OB, FVG, NWOG/NDOG, 2024/2025 lectures).
- `PLPW0fzwcsquk4ABIJ09Ult6MOuU0ftXQu` — "ICT MMXM curated" (9 vids: micro market structure,
  time & price, orderflow & volume imbalances, market maker sell model, IPDA vs Wyckoff,
  market maker series, trading plan, HTF daytrade integration).
- `PL0cVne9BCLXxjwhZ_gwcCBBUxVTw21yzX` — "ICT Mentorship Core Content" (elements of a trade
  setup, how market makers condition the market, institutional market structure, macro→micro,
  selecting explosive markets).

## Gist (titles + our existing docs/strategy.md consolidation)
The canonical Silver Bullet entry model is **price + time only**: killzone window (e.g. 10-11,
14-15, 20-21 NY), liquidity sweep of a prior high/low, MSS/CHoCH, FVG, retrace entry, TP at
opposing liquidity/DoL, optional OTE (62-79% fib of the dealing range), Judas swing/AMD around
the open, NWOG/NDOG and PD arrays as context. Volume appears in ICT teaching only as a
*confluence* concept ("orderflow & volume imbalances"), never as part of the SB entry trigger.

## Consequence for our pipeline (first-principles check, owner question 2026-12-17)
Volume entered our model two ways that the canonical SB does NOT require:
1. **Data choice**: SPX CFD (Volume=0) showed no edge; ES/NAS futures (real volume) flipped it.
   Volume may be acting as a regime/proxy feature, not an SB feature.
2. **W15a microstructure features**: `vol_*`, `ofi*`, `poc_dist_atr`, `signed_vol_20`,
   `vol_pctile_session` (all volume-derived). Parkinson/GK `*_vol_20` are OHLC-range only
   (price, keep).

**Experiment (W19 pure-SB ablation, launched 2026-12-17)**: retrain the champion cells with
`--extra-drop-cols htf_,vol_,ofi,poc_,signed_vol` (drops every volume-derived column; keeps all
ICT geometry: sweep/MSS/FVG/OB/DoL/premium-discount/HTF-align/killzone-time + price-range vol):
- es-w19-puresb-w45tpdol-s30, es-w19-puresb-w60tpdol-s30
- nas-w19-puresb-w60tpdol-s15, nas-w19-puresb-w45tpdol-s15
Compare gate v2 (excl-London, --oos) vs the volume-featured champions
(es-w17-w45tpdol-htfoff +0.146R/PBO 0.075; nas-w18-w60tpdol-s15 +1.088R/PBO 0.167).
If pure-SB ≈ champions, the edge is the SB price+time model and volume was incidental;
if pure-SB loses, volume carries real information (regime) and we keep it as a documented
confluence feature, citing the MMXM playlist.

Owner also offered NotebookLM summaries of the 3 playlists — pending; fold into this note
when they arrive.
