# SBDRL docs — index

Canonical docs for the Silver Bullet ML advisor. Read `AGENTS.md` (repo root) first for the rules.

## Orientation
- [architecture.md](architecture.md) — system architecture & data flow (start here)
- [strategy.md](strategy.md) — the ICT Silver Bullet strategy, consolidated from trading notes
- [research-plan.md](research-plan.md) — prioritized research & build plan (weeks 1–6 + optional RL)
- [../README.md](../README.md) — quickstart

## Reference
- [data.md](data.md) — data sources (HF `h0d4r1/SPX`), schema, timezone/DST rules, ingestion, EDA plan
- [features.md](features.md) — feature catalog: ICT detectors, microstructure, HTF, fracdiff, killzones/news
- [models.md](models.md) — model family, training, calibration/conformal confidence, registry & versioning
- [evaluation.md](evaluation.md) — walk-forward, purged/embargoed CV, PBO/DSR, metrics, anti-overfitting checklist
- [sops.md](sops.md) — dev-vs-cloud SOP: local dev, Modal ephemeral runs, volumes, secrets, run storage
- [ci-cd.md](ci-cd.md) — CI/CD: PR gates, model-eval gate, secrets, hooks, releases, model versioning
- [changes.md](changes.md) — changelog (newest first)

## Decisions
- [adrs/](adrs/README.md) — Architecture Decision Records (MADR 4.0)

## Expert review & research
- [council/](council/) — council-of-experts round syntheses (dated, verdicts + action items)
- [council/ROUND29_W38.md](council/ROUND29_W38.md) — latest round (2026-12-19): W38 wave (3 runs + 1 gate-side fp08 variant, gate v2 excl-London `--oos` re-run in-worktree, byte-identical to wave-time) — **longer-OOS-span hypothesis REJECTED** (td300 13/21: n=289, pooled ci −0.144, ECE 0.0505 FAIL, DSR 0.742 FAIL; td330 15/21, ECE 0.0658; older OOS events degrade CI/ECE/DSR, PM acted count 27/26 vs 30 at W37); **`--fill-prob 0.8` haircut is a pure linear scale** (PM +0.037 ci −0.345 = 0.8×, can never lift ci_lo>0); **looser margin 0.12→0.10 buys n=327 PASS at the cost of PM −0.159 + PM coverage 0.842 FAIL** (15/21); **ceiling 18/21 holds across W21–W38 (70 pool runs)**; PM per-kz ci>0 unsolved in every wave (~26–33 acted PM trades, base ~0.245); W39 plan: AFML meta-labeling act rule + beta/GETS per-kz calibration (lit-review PR #81 top recs)
- [council/ROUND28_W37_FINAL.md](council/ROUND28_W37_FINAL.md) — previous round (2026-12-18): W37 FINAL wave (3 runs, gate v2 excl-London `--oos` re-run in-worktree, byte-identical to wave-time) — **gate ceiling 18/21 confirmed across W21–W37 (67 pool runs)**; `pool-w37-5sym-shrink-mon-s15` **18/21** with ECE **0.0487 PASS** + pooled CI **+0.012** + AM ci **+0.014** (n=277, HF commit `e2472658`); `pool-w37-6sym-s15` 15/21 — n=302 PASS + ECE 0.0392 PASS but pooled CI −0.147 FAIL / DSR 0.809 FAIL because **US30USD acted trades are anti-predictive out-of-pool (net −0.22R each)**, consistent with PR #73 (6sym REJECTED); 5sym-s20 control 16/21 (n=297, ci −0.052); the trio n≥300+ECE≤0.05+CI>0 never co-occurs; PM ci>0 unsolved in every run ever (30 acted PM trades, base 0.246); **dual-variant promotion record** in `evals/baseline.json` `variants`: PRIMARY `pool-w30-3sym-m12-vf8-s20-mon-auto-ma20` (n=318, CI +0.045, breakeven 5.36R) + NEW calibrated variant `pool-w37-5sym-shrink-mon-s15` (ECE pass, CI>0, n=277) for when calibrated probabilities matter more than trade count
- [council/ROUND27_W36.md](council/ROUND27_W36.md) — previous round (2026-12-18): W36 wave (4 runs, gate v2 excl-London `--oos` re-run in-worktree, byte-identical) — step-days 20→15 is the only effective lever: `pool-w36-3sym-shrink-mon-ma20-s15` **18/21** with ECE **0.0499 PASS** and pooled CI **+0.0267** co-occurring for the first time, but n drops 287→265; min-act 0.15 is a no-op (`ma15-s15` bit-identical to `ma20-s15`); 4sym s15 worse (PM −0.151, ECE 0.0584); PM ci>0 fails everywhere (26 acted PM trades, base 0.245); re-gate nuance: promoted baseline re-gates at 16/21 on the current `--oos` path vs ROUND25's 18/21 (same run, recompute-path) — promotion stands (`pool-w30-3sym-m12-vf8-s20-mon-auto-ma20`); calibrated-variant candidate `pool-w36-3sym-shrink-mon-ma20-s15` framed as an owner decision (ECE pass vs n≥300); ceiling stays 18/21; W37 plan: 5sym/6sym pools at s15/s20 shrink-mon for n≥300
- [council/ROUND26_W35.md](council/ROUND26_W35.md) — previous round (2026-12-18): W35 wave (5 runs, PR #75 shrink calibrator + per-kz GBMs; PR #74 self-contained HF model.pkl @ `b80baff` verified live on yfinance ES 1m; PRs #76/#77 CI+dashboard docs) — shrink+Mondrian solves the ECE blocker honestly (4sym ECE 0.0464 PASS, n=300), 3sym keeps pooled CI>0 (+0.021) but n=287/ECE 0.0513; per-kz GBMs REJECTED (10/21, 12/21); the two remaining blockers now split across runs (shrink flattens probas, same failure mode as global Platt); gate ceiling stays 18/21 (promoted `pool-w30-3sym-...-mon-auto-ma20`); W36 plan: 3sym/4sym × shrink-mon × ma15/ma20 × s15/s20 to combine ECE pass + n≥300 + CI>0
- [PROGRESS_BRIEF_2026-12-18.md](PROGRESS_BRIEF_2026-12-18.md) — owner-facing plain-language brief (2026-12-18): W21→W34 arc, promoted working baseline `pool-w30-3sym-m12-vf8-s20-mon-auto-ma20` (18/21 honest, PM ci<0 + ECE documented, Holm 0/44), what the model does/doesn't do, remaining directions
- [council/ROUND25_W33-W34_FINAL.md](council/ROUND25_W33-W34_FINAL.md) — previous round (2026-12-18): W33+W34 FINAL waves (8 runs, all `--mondrian-pthresh` PR #63 + min-act 0.10; best `pool-w33-4sym-monauto-ma20-mp` 18/21 PBO 0.006), final honest re-gate of top-5 post-#62+#65 (all 18/21), Holm matrix over the 44-run ledger 0/44 rejected (best p=0.228, matrix-mode caveat noted), PROMOTION DECISION: `pool-w30-3sym-m12-vf8-s20-mon-auto-ma20-9bf6dd1-20261218-062000` as working baseline (CIlo +0.045R, n=318, PBO 0.011, DSR 0.9996, breakeven 5.36R; caveats PM ci<0, ECE 0.0698)
- [council/ROUND24_W31-W33.md](council/ROUND24_W31-W33.md) — previous round (2026-12-18): W31+W32 pooled readout incl. PR #62 honest per-kz CI re-gate (best now 18/21 — `pool-w30-3sym-m12-vf8-s20-mon-auto-ma20`, `pool-w30-4sym-…-mon-auto-ma20`, `pool-w32-4sym-m12-vf8-s15-monauto-ma20` — AM ci_lo>0 in 3 runs but PM ci_lo<0 everywhere; remaining blockers PM ci>0 + ECE≤0.05) and PR #63 `--mondrian-pthresh` per-kz act threshold; W33 in flight
- [council/ROUND23_W27-W30.md](council/ROUND23_W27-W30.md) — previous round (2026-12-18): W27–W30 pooled readout incl. PR #60 Mondrian calibration (best `pool-w30-3sym-m12-vf8-s20-mon-auto-ma20` 20/21 as-run, n=318, net +0.264R, AM +0.256 / PM +0.361, PBO 0.011, DSR 0.9996 — gate then blocked on ECE≤0.05 alone; ECE-vs-PM tradeoff mapped, 4sym pool solves n≥300, W31 in flight)
- [council/ROUND22_W25-W27.md](council/ROUND22_W25-W27.md) — previous round (2026-12-18): W25+W26 pooled readout (best `pool-w26-3sym-plain-m12-vf8-s20` 19/21, net +0.313R, AM +0.293 / PM +0.571, PBO 0.007, DSR 0.9998 — gate then blocked only on n≥300 + ECE≤0.05), PR #58 `--cal-method` ECE arm, W27 in flight
- [council/ROUND21_W22-W25.md](council/ROUND21_W22-W25.md) — previous round (2026-12-17): W21–W24 pooled readout (best `pool-w24-3sym-dr10-m10` 17/21, PBO 0.071, DSR 0.996; `pool-w21-w45-dr10-s30` +0.276R both-kz positive), pool filename collision fix (#56), pure-SB ablation verdict, 9:30-gap 70% claim falsified (ES top-quartile 31.6%), W25 plan
- [council/RESEARCH_PAPER_2026-12-17.md](council/RESEARCH_PAPER_2026-12-17.md) — research paper (2026-12-17): 18 waves of leak-free WFO evidence, gate-v2 status, champions (ES w45tpdol htfoff +0.146R net excl-London PBO 0.075; NAS100USD w60tpdol-loose +0.818R AM +1.03), every number cited to `evals/*.json` / `runs/*-metrics.json` / `docs/analysis/run-metrics.csv`
- [research/](research/) — raw research reports from the groundwork subagents (`research/inbox/`)

## Archive
- [archive/](archive/) — superseded docs (empty in tree; legacy pre-groundwork scripts/notebooks live in
  **git history** only — recover via `git checkout <pre-groundwork-sha> -- archive/legacy/`; their key
  learnings are captured in `docs/research/inbox/` and `docs/council/`).
- [Showcase dashboard](dashboard.md) — Railway-hosted Next.js app: story/EDA/model/evaluations/XAI/live/transfer, yfinance 1m limits, Modal live endpoint
