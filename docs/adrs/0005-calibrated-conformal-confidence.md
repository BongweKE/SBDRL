# ADR-0005: Calibrated + conformal confidence; act/abstain rule
- **Status:** accepted
- **Date:** 2026-03-30

## Context
The user wants advice **with metrics showing confidence in the decision**, not just a direction.
Raw classifier probabilities are overconfident; we need calibrated probabilities and a principled
abstention mechanism.

## Decision
- Per-fold **isotonic** calibration (temperature if stacking nets) on a purged calibration slice;
  report reliability diagram + ECE + Brier per killzone.
- **Conformal prediction** (APS/RAPS, or temporal CP for time series; MAPIE or `models/calibration.py`)
  at 90–95% coverage over `{short, flat, long}` → prediction set. Ensemble std across seeds as a
  second uncertainty channel.
- Advisor emits `{direction, p̂, conformal_set, tier}`. **Act only when** `p̂ ≥ threshold` **and** the
  conformal set is a singleton **and** ensemble std is low; otherwise flat/abstain.

## Consequences
- Confidence is quantified and honest (calibration metrics reported); the advisor abstains when
  uncertain instead of forcing a trade — directly addressing the legacy "paralysis vs churn" failure.
