# ADR-0003: UTC internal storage; IANA timezones for NY killzones
- **Status:** accepted
- **Date:** 2026-03-30

## Context
The MT4 CSV `Time` column has no timezone. Legacy code treated the raw bar hour as the NY hour with
no localisation and no DST handling — killzones could be misaligned, and `tz` was never localised.

## Decision
- Store all timestamps in **UTC** internally (canonical `DatetimeIndex` name `"utc"`).
- Derive New York sessions/killzones via the **IANA tz database** (`zoneinfo`, `America/New_York`),
  converting UTC→NY — never fixed UTC offsets (DST-safe). DST-ambiguous bars dropped, nonexistent
  bars shifted forward.
- The CSV source timezone is an explicit, configurable **assumption** (`config.SOURCE_TZ`, default
  `America/New_York`) that **must be validated in EDA** (expect NY-session volatility peak).

## Consequences
- Killzones (03/10/14 NY) are correct across DST; the source-tz assumption is made visible and
  testable rather than implicit. Tests cover DST spring-forward and killzone alignment.
