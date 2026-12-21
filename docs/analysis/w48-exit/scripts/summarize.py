#!/usr/bin/env python3
"""W48-exit summarizer — per-arm row for the arms table.

Reads runs/<run_id>-{metrics,config}.json (worktree) + /tmp/w48-gates/<run_id>-{v2,v4}.txt
and emits one JSON object per arm with the fields the report table needs:
run_id, arm flags (alpha_kz / min_act_rate), v2, v4, n total (AM/PM),
pooled/AM/PM exp+ci_lo, ECE, PBO, DSR (N=95), breakeven, v4 INSUFFICIENT lines.

Usage: PYTHONPATH=src .venv/bin/python docs/analysis/w46/scripts/summarize.py <run_id> [...]
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
GATES = Path("/tmp/w48-gates")


def gate_txt(run_id: str, profile: str) -> str:
    p = GATES / f"{run_id}-{profile}.txt"
    return p.read_text() if p.exists() else ""


def gate_result(txt: str) -> str:
    m = re.search(r"RESULT: \w+ \((\d+)/(\d+) checks passed\)", txt)
    return f"{m.group(1)}/{m.group(2)}" if m else "?/?"


def val(txt: str, pattern: str) -> str:
    m = re.search(pattern, txt)
    return m.group(1) if m else "?"


def insuff_lines(txt: str) -> list[str]:
    return [ln.strip() for ln in txt.splitlines() if "INSUFFICIENT" in ln]


def arm(run_id: str) -> dict:
    m = json.loads((ROOT / "runs" / f"{run_id}-metrics.json").read_text())
    c = json.loads((ROOT / "runs" / f"{run_id}-config.json").read_text())
    g2, g4 = gate_txt(run_id, "v2"), gate_txt(run_id, "v4")
    pk = m.get("acted_rule", {}).get("per_killzone", {})
    tuning = m.get("tuning", {})
    return {
        "run_id": run_id,
        "exp": c.get("exp"),
        "alpha_kz": tuning.get("alpha_kz", c.get("alpha_kz", {})),
        "alpha_eff_per_killzone": tuning.get("alpha_eff_per_killzone"),
        "min_act_rate": c.get("min_act_rate"),
        "tuned_rule": {k: tuning.get(k) for k in ("alpha", "p_thresh", "constraints_met")},
        "n_events": c.get("n_events"),
        "n_features": c.get("n_features"),
        "v2": gate_result(g2),
        "v4": gate_result(g4),
        "n_trades_gate": val(g2, r"n_trades>=300 value=([0-9]+)"),
        "n_am": pk.get("SB_AM", {}).get("n_acted"),
        "n_pm": pk.get("SB_PM", {}).get("n_acted"),
        "pooled_exp": val(g2, r"expectancy_R@1\.0R\(per-kz\)>=0\.05R value=([-0-9.e]+)"),
        "pooled_ci_lo": val(g2, r"expectancy_ci_lower>0 @per-kz cost value=([-0-9.e]+)"),
        "am_exp": val(g2, r"per_kz_expectancy\.SB_AM@1\.0R\(exp>=0\.05R,ci>0\) value=([-0-9.e]+)"),
        "am_ci_lo": val(g2, r"SB_AM at the realistic per-kz cost: expectancy_R [-0-9.e]+ must be >= 0\.05R and CI lower \(([-0-9.e]+)\)"),
        "pm_exp": val(g2, r"per_kz_expectancy\.SB_PM@1\.0R\(exp>=0\.05R,ci>0\) value=([-0-9.e]+)"),
        "pm_ci_lo": val(g2, r"SB_PM at the realistic per-kz cost: expectancy_R [-0-9.e]+ must be >= 0\.05R and CI lower \(([-0-9.e]+)\)"),
        "pr_auc_ci_lo": val(g2, r"pr_auc>=0\.60.*ci_lower=([-0-9.e]+)") or val(g2, r"pr_auc[^\n]*ci_lower[= ]?([-0-9.e]+)"),
        "ece": val(g2, r"ece<=0\.05 value=([-0-9.e]+)"),
        "pbo": val(g2, r"pbo<=0\.10 value=([-0-9.e]+)"),
        "dsr": val(g2, r"dsr_corrected>=0\.90 & N logged value=([-0-9.e]+)"),
        "breakeven": val(g2, r"breakeven_cost_R>=0\.2R value=([-0-9.e]+)"),
        "val_net_R": tuning.get("val_net_R"),
        "v4_insufficient_lines": insuff_lines(g4),
        "v2_fail_lines": [ln.strip() for ln in g2.splitlines() if re.search(r"\bFAIL\b", ln)],
    }


def main() -> None:
    rows = [arm(r) for r in sys.argv[1:]]
    print(json.dumps(rows, indent=1, default=str))


if __name__ == "__main__":
    main()
