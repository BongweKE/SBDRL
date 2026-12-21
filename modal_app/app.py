"""Modal app: ephemeral, pay-only-while-running compute for SBDRL.

Pattern (from trees-significance / ModalDocs, see docs/research/inbox/modal-playbook.md):
- One Modal App ``sbdrl``. Functions are short-lived; ``modal run`` starts them,
  they do work, write artifacts to Volumes, and exit (you pay only while running).
- Volumes: /data (cached HF datasets), /runs (run artifacts), /models (weights).
  HF cache at /root/.cache/huggingface so datasets download once per volume lifetime.
- Secrets: dataset h0d4r1/SPX is public (pinned revision) so reads need none; ``sbdrl-hf-write`` (write token) is mounted only with ``--push`` for h0d4r1/sbdrl-models.
  MODAL_TOKEN_* is CLI auth only, never mounted. See docs/sops.md §5.
- GPU: ``--gpu`` is applied via ``Function.with_options(gpu=...)`` and the container FAILS
  loudly if a GPU was requested but is not visible (ROUND5 infra-ci CRITICAL-1).
- Cost guardrails: timeout on every function (the hard budget cap), max-cost printed at run
  start, checkpoints committed to the Volume every N folds inside the fold loop.

Run (workspace ciforicraf-ai, secret names per docs/sops.md):
      modal run modal_app/app.py --job ingest --years 2021 2022 2023
      modal run modal_app/app.py --job ingest-news [--force]   # W40: news.csv + headline parquet -> /data/{raw,processed}
      modal run modal_app/app.py --job eda
      modal run modal_app/app.py --job train --exp gbm-baseline --gpu L40S [--push] [--resume --run-id <id>] [--min-act-rate 0.30]
      modal run modal_app/app.py --job gpu-check --gpu T4     # tiny: assert GPU wiring
      modal run modal_app/app.py --job eval --run-id <id>     # writes metrics_summary.json
      modal run modal_app/app.py --job ts-eval --run-id <id> --symbol ES        # W15b: TS filters on the run's OOS events (CPU)
      modal run modal_app/app.py --job ts-bias --symbol ES --dataset syncster-data/historical-market-data  # W16: 1h bias frame -> features_ES_h1.parquet (CPU)
      modal run modal_app/app.py --job ts-arms --run-id <id> --symbol ES --arms none,same,opp --mindol-r 2.0  # W16: arm parquets + ts_arms in metrics.json (CPU)
      modal run modal_app/app.py --job meta-train --run-id <id> --algo ppo --gpu L40S --symbol ES  # W15b: meta-labeler on frozen GBM signals

W20 (ADR-0015, owner spec docs/research/inbox/ict-sb-validation-spec-2026-12-17.md) — two more
CPU jobs, additive on all previous ones (none of them modified):
      modal run modal_app/app.py --job kz-control --run-id <id> --symbol ES \
          [--labels-file labels_ES_kzall.parquet]   # killzone control: inside-vs-outside
          # SB-window arms of the run's OOS acts (spec Part C-2) -> arm parquets +
          # kz_control section in metrics.json. Needs a run trained on the all-day
          # labels_ES_kzall.parquet (killzone=None variant from --job features --variants).
      modal run modal_app/app.py --job gap930 --symbol ES \
          --dataset syncster-data/historical-market-data   # 9:30-gap CE-by-10:00 claim
          # (spec Part A/B-3/C-1): per-session gap table, hit-rate per 'large' threshold +
          # Wilson CI -> /runs/gap930_<SYM>.json. Pure claim validation, NO trading.

Multi-symbol (ROUND11 W9): --dataset/--symbol resolve through HF_DATASETS. ES/NQ futures
(free, pinned syncster-data/historical-market-data, parquet layout — ingest happens
automatically via load_ohlcv on the features job):
      modal run modal_app/app.py --job features --variants \
          --dataset syncster-data/historical-market-data --symbol ES

W19 pooled multi-symbol (ADR-0014, pre-registered W18 §4.1) — pool the per-symbol frames
into one dataset (symbol column + sym_* one-hots, merged per-symbol cost model), then
train ONE pooled GBM on it with --symbol POOL (cost-model lookup reads
features_label_summary_POOL.json; the gate's --oos prices each row at
cost_model_pool[symbol][killzone]):
      modal run modal_app/app.py --job features-pool --symbols ES,NAS100USD \
          --label-suffix w45_slsweep_tpdol \
          --dataset syncster-data/historical-market-data        # CPU, writes
          #   /data/processed/features_pool_w45_slsweep_tpdol.parquet
          #   /data/processed/labels_pool_w45_slsweep_tpdol.parquet
          #   /runs/features_label_summary_POOL.json
      modal run modal_app/app.py --job train --exp pool-w19-w45tpdol --gpu L40S \
          --dataset syncster-data/historical-market-data --symbol POOL \
          --features-file features_pool_w45_slsweep_tpdol.parquet \
          --labels-file labels_pool_w45_slsweep_tpdol.parquet [--step-days 15 ...]
      modal run modal_app/app.py --job eval --run-id <run_id> --matrix-size 69 --symbol POOL

W45 (lit-dl-drl DO-NEXT #2, docs/research/w45-ssl-2026-12-19.md) — self-supervised masked-
patch pretraining + frozen-encoder dl_ embeddings as a new ablatable feature group:
      modal run modal_app/app.py --job ssl-pretrain --gpu L40S --ssl-tag w45 [--push]   # dataset: --ssl-dataset (default syncster)
      modal run modal_app/app.py --job ssl-embed --gpu L40S --ssl-tag w45
      modal run modal_app/app.py --job ssl-join \
          --join-pool features_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet
      # then train arms on the joined pool (features_pool_..._v2_dlv3.parquet), e.g.
      # X1 news-only+dl_: --extra-drop-cols htf_,ote_,sess_ ; X2 control: + dl_ ;
      # X3 full+d_l: no drops. Ablate dl_ with --extra-drop-cols dl_.

W46 (lit-dl-drl DO-NEXT "regime as input, never a hard filter" + pipeline-audit Q6
seed-bag, docs/research/w46-hmm-seedbag-2026-12-19.md) — train passthrough flags:
      modal run modal_app/app.py --job train --exp <exp> --gpu L40S --symbol POOL \
          ... [--hmm-regimes 3] [--seed-bag 5]
      # --hmm-regimes K>0: causal hmm_ regime features computed train-side from the
      #   features parquet's Close column (no pool rebuild); --seed-bag B: average the
      #   calibrated probas across B seeds before conformal. Both default off.
# W47 (audit Q5: APS/RAPS conformal sets, docs/research/w47-aps-2026-12-19.md) —
# train passthrough flags (all lowercase, at the END of the train region):
#       modal run modal_app/app.py --job train --exp <exp> --gpu L40S --symbol POOL \
#           ... [--conformal-mode aps|raps] [--raps-k-reg 1,2,3,5] [--raps-lambda 0.05,0.1,0.2]
#   --conformal-mode threshold (default) is byte-identical to pre-W47; aps/raps switch
#   the conformal SET construction (Mondrian per-killzone + act rule unchanged).
"""

from __future__ import annotations

import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import modal

APP_NAME = "sbdrl"
REPO_ROOT = Path(__file__).resolve().parents[1]  # .../SBDRL — anchor, never CWD (ROUND5 MEDIUM-10)
# Inside the Modal container app.py is mounted at /root/app.py (REPO_ROOT would be "/"),
# so the pinned requirements file is baked into the image at this path (see _image) and we
# prefer it there; locally we read it from the repo root.
_REQ_FILE_IN_IMAGE = Path("/root/requirements-modal.txt")
REQ_FILE = (
    _REQ_FILE_IN_IMAGE if _REQ_FILE_IN_IMAGE.exists() else REPO_ROOT / "requirements-modal.txt"
)

# ---- HF dataset pin (ROUND5 infra-ci HIGH-4) ---------------------------------
# All Modal data pulls go through this exact revision — the full sha recorded in
# evals/baseline.json `dataset_revision`. src/sbdrl/config.py keeps `main` for local dev;
# the pin contract for cloud runs is documented in docs/sops.md §2. Bump deliberately via PR
# together with evals/baseline.json.
HF_DATASET_REPO = "h0d4r1/SPX"
HF_DATASET_REVISION = "283f84cfd31abd344a9899ec5efdba2f3660f902"  # evals/baseline.json
HF_BASE_URL = f"https://huggingface.co/datasets/{HF_DATASET_REPO}/resolve/{HF_DATASET_REVISION}/"

# Free ES/NQ futures 1-min source (ROUND11 W9, verified 2026-12-16 by direct download):
# public HF dataset syncster-data/historical-market-data, config `futures`, pinned to
# this revision. License: card "other" (no explicit license) -> internal training only.
SYNCSTER_HF_REPO = "syncster-data/historical-market-data"
SYNCSTER_HF_REVISION = "eff0dac55d843b3b83caec819efa213021a3e3e5"

# Known HF datasets (public, pinned revisions). Add new symbols here.
#
# Entry schema: {"symbol": default symbol, "revision": pinned sha, "years": (y0, y1),
#                "format": "mt4_csv" (default) | "parquet",
#                "file": path inside the repo (parquet layout),
#                "symbols": {symbol: file} (multi-symbol parquet dataset)}
# "mt4_csv" entries keep working unchanged: yearly DAT_MT_<symbol>_M1_<YYYY>.csv files.
# "parquet" entries ship ONE parquet per symbol (ts already UTC, real volume) —
# ingest/features pick the right loader via DataConfig.source_format/source_file.
HF_DATASETS = {
    "h0d4r1/SPX": {"symbol": "SPXUSD", "revision": HF_DATASET_REVISION, "years": (2010, 2023)},
    "h0d4r1/NSX": {
        "symbol": "NSXUSD",
        "revision": "a170f015ea01e4388a5a8b57446f4cdfbb9a7ab5",
        "years": (2010, 2024),
    },
    # Free ES/NQ futures 1-min (ROUND11 W9; docs/research/inbox/data-options-es.md §3.1,
    # verified by direct download 2026-12-16): config `futures`, one parquet per symbol at
    # data/futures/1m/<SYM>.parquet, ~3.6M rows each, 2016-05-29 -> 2026-10, ~23h/day,
    # REAL volume. Schema: ts (timestamp us UTC), symbol, open/high/low/close, volume f64.
    # License: dataset card says "other" (no explicit license) — INTERNAL TRAINING ONLY,
    # do not redistribute the raw files.
    SYNCSTER_HF_REPO: {
        "symbol": "ES",  # default --symbol
        "revision": SYNCSTER_HF_REVISION,
        "years": (2016, 2026),
        "format": "parquet",
        "symbols": {  # --symbol -> file inside the dataset repo
            "ES": "data/futures/1m/ES.parquet",
            "NQ": "data/futures/1m/NQ.parquet",
            # W16 expansion (owner 2026-12-17: free 10y+ data in h0d4r1/historical-market-data
            # == this repo's mirror; all verified present at the pinned revision):
            "GC": "data/futures/1m/GC.parquet",  # gold — London-session relevance
            "SI": "data/futures/1m/SI.parquet",  # silver
            "NAS100USD": "data/indices/1m/NAS100USD.parquet",  # Nasdaq-100 CFD — AM/PM killzones
            "US30USD": "data/indices/1m/US30USD.parquet",  # Dow CFD
            "SPX500USD": "data/indices/1m/SPX500USD.parquet",  # S&P CFD (compare vs h0d4r1/SPX)
            "WTICO_USD": "data/commodities/1m/WTICO_USD.parquet",  # WTI crude
        },
    },
}


def _hf_base(dataset: str, revision: str) -> str:
    return f"https://huggingface.co/datasets/{dataset}/resolve/{revision}/"


def _dataset_meta(dataset: str, symbol: str = "") -> dict:
    """Resolve a HF_DATASETS entry (+ optional --symbol) to concrete ingest metadata.

    Returns a dict with keys symbol / revision / years / format / file. For multi-symbol
    parquet entries ("symbols" map) the per-symbol file lands in "file"; for plain mt4_csv
    entries "file" stays "" and the yearly DAT_MT_<symbol>_M1_<year>.csv naming applies.
    Fails loudly on unknown dataset/symbol (never silently falls back to SPX).
    """
    if dataset not in HF_DATASETS:
        raise SystemExit(f"unknown --dataset {dataset!r}; known: {sorted(HF_DATASETS)}")
    meta = dict(HF_DATASETS[dataset])
    sym = symbol or meta.get("symbol", "SPXUSD")
    symbols = meta.get("symbols") or {}
    if symbols:
        if sym not in symbols:
            raise SystemExit(
                f"unknown --symbol {sym!r} for dataset {dataset!r}; choose one of {sorted(symbols)}"
            )
        meta["file"] = symbols[sym]
    meta["symbol"] = sym
    meta.setdefault("format", "mt4_csv")
    meta.setdefault("file", "")
    meta.setdefault("revision", HF_DATASET_REVISION)
    meta.setdefault("years", (2010, 2023))
    return meta


# ---- GPU + cost (ROUND5 CRITICAL-1 / LOW-11) ---------------------------------
# Modal per-second rates (modal.com/pricing, checked 2026-03) work out to roughly these
# hourly figures. timeout_seconds is the only hard budget cap — Modal has no per-function
# spend limit — so we print max cost = timeout x hourly rate at every run start.
GPU_CHOICES = {
    "cpu": None,
    "T4": "T4",
    "A10G": "A10G",
    "L40S": "L40S",
    "A100": "A100-40GB",
    "H100": "H100",
}
GPU_PRICE_USD_HR = {"T4": 0.54, "A10G": 1.00, "L40S": 1.99, "A100": 2.19, "H100": 4.29}
CPU_PRICE_USD_HR = 0.13  # approx blended CPU-only container rate, for the cost print only

TRAIN_TIMEOUT_S = 6 * 3600
# W15b (ADR-0012): ts-eval is a cheap CPU job on an existing run's OOS events; meta-train is
# a GPU job capped at 4 h (plan cap $7.96/run at L40S $1.99/h).
TS_EVAL_TIMEOUT_S = 1800
META_TIMEOUT_S = 4 * 3600
# W16 (ADR-0013): ts-bias is a CPU job (1h resample + expanding ARIMA/GARCH refits, capped
# $0.13/run at the CPU rate); ts-arms is a tiny CPU job on a run's frozen OOS parquet.
TS_BIAS_TIMEOUT_S = 3600
# W20 (ADR-0015): kz-control and gap930 are cheap CPU jobs on an existing run's OOS
# parquet / the cached bars (1800 s cap each, ~$0.065/run at the CPU rate).
KZ_CONTROL_TIMEOUT_S = 1800
GAP930_TIMEOUT_S = 1800
# W45 (lit-dl-drl DO-NEXT #2): ssl-pretrain is the GPU-heavy one-off (masked-patch
# pretraining on the full 1m history of the pool symbols, ~30-60 min on L40S -> cap 90 min,
# ~$3.00 max at $1.99/h); ssl-embed (batched frozen-encoder pass over all pool bars) and
# ssl-join (sidecar -> pool parquet glue, CPU) are capped at 1 h each.
SSL_PRETRAIN_TIMEOUT_S = 5400
SSL_EMBED_TIMEOUT_S = 3600
SSL_JOIN_TIMEOUT_S = 3600
# Default W45 SSL geometry (docs/research/w45-ssl-2026-12-19.md): window 256 bars, patch 16,
# mask 40%, d_model 64, 4 layers; pretrain windows strided by one patch (non-overlapping).
SSL_DEFAULT_SYMBOLS = "ES,NQ,NAS100USD,GC,SI"  # the 5sym pool
SSL_DEFAULT_TAG = "w45"
# Commit the checkpoint (models Volume) every N folds inside the fold loop — NOT only at
# function exit, otherwise a timeout kill loses everything since the last commit
# (ROUND5 CRITICAL-2). N is configurable via env; default 10.
CHECKPOINT_EVERY_FOLDS = int(os.environ.get("SBDRL_CHECKPOINT_EVERY", "10"))


def _pinned_requirements() -> dict[str, list[str]]:
    """Parse requirements-modal.txt sections (locked image deps; ROUND5 MEDIUM-10)."""
    import re

    sections: dict[str, list[str]] = {}
    current = "misc"
    for raw in REQ_FILE.read_text().splitlines():
        m = re.match(r"#\s*---\s*([\w-]+)\s*---", raw)
        if m:
            current = m.group(1)
            continue
        line = raw.split("#", 1)[0].strip()
        if line and not line.startswith("-r"):
            sections.setdefault(current, []).append(line)
    return sections


_REQS = _pinned_requirements()
CORE_PIPS = _REQS["image-base"]  # ingest / eda / eval / gpu-check image
TRAIN_PIPS = _REQS["image-train"]  # added on top for the train image


def _image(extra_pips: list[str]) -> modal.Image:
    # add_local_dir must be the LAST build step (Modal mounts local files at startup).
    # Anchored to this file's location, not the CWD, so `modal run` works from any dir.
    # NOTE: no HF_HUB_ENABLE_HF_TRANSFER here — hf_transfer is not installed and downloads
    # go through `requests` in sbdrl.data.loaders (ROUND5 MEDIUM-10).
    return (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(*CORE_PIPS, *extra_pips)
        .env({"PYTHONPATH": "/root/src"})
        .add_local_file(str(REQ_FILE), str(_REQ_FILE_IN_IMAGE))
        .add_local_dir(str(REPO_ROOT / "src"), "/root/src")  # ship the sbdrl package
    )


BASE_IMAGE = _image([])  # ingest / eda / eval / gpu-check (light, CPU)
TRAIN_IMAGE = _image(TRAIN_PIPS)  # train — heavy, built on demand
# W45 (lit-dl-drl DO-NEXT #2): SSL image = train image + torch (requirements-modal.txt
# "image-ssl" section) for the masked-patch encoder jobs (ssl-pretrain / ssl-embed).
SSL_PIPS = _REQS.get("image-ssl", [])
SSL_IMAGE = _image(TRAIN_PIPS + SSL_PIPS)

VOLUMES = {
    "/data": modal.Volume.from_name("sbdrl-data", create_if_missing=True),
    "/runs": modal.Volume.from_name("sbdrl-runs", create_if_missing=True),
    "/models": modal.Volume.from_name("sbdrl-models", create_if_missing=True),
    "/root/.cache/huggingface": modal.Volume.from_name("sbdrl-hf-cache", create_if_missing=True),
}

# Secrets (ROUND5 HIGH-5, amended 2026-12-16): h0d4r1/SPX is PUBLIC at the pinned revision
# (huggingface.co/api/datasets/h0d4r1/SPX -> "private": false), so read jobs need NO secret
# and none is mounted by default. Model pushes to h0d4r1/sbdrl-models DO need a write token:
# the train entrypoint mounts 'sbdrl-hf-write' via with_options(secrets=[...]) only when
# --push is passed; required_keys makes a missing key fail loudly at container start.
#   modal secret create sbdrl-hf-write HF_TOKEN=<write-scoped token> --force
SECRETS: list = []
HF_MODEL_REPO = "h0d4r1/sbdrl-models"

app = modal.App(APP_NAME)


def _common(
    gpu: str | None,
    image: modal.Image,
    timeout: int,
    secrets: list | None = None,
):
    kwargs = dict(
        image=image,
        volumes=VOLUMES,
        secrets=secrets if secrets is not None else SECRETS,
        timeout=timeout,
    )
    if gpu:
        kwargs["gpu"] = gpu
    return kwargs


def _assert_gpu_visible(requested: str) -> dict:
    """Log GPU visibility and FAIL loudly if --gpu was given but no GPU is present.

    ROUND5 infra-ci CRITICAL-1: previously --gpu was silently ignored and runs executed on
    CPU while appearing green. The line ``GPU OK: ...`` is what CI gpu-smoke greps for.
    """
    import importlib.util

    modal_gpu = GPU_CHOICES.get(requested)
    if modal_gpu is None:
        print(f"[gpu] CPU run requested ({requested!r}); no GPU expected.")
        return {"gpu_requested": requested, "gpu_visible": False, "mode": "cpu"}
    try:
        out = (
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                timeout=60,
            )
            .decode()
            .strip()
        )
    except Exception as exc:  # noqa: BLE001 — any failure means "no GPU visible"
        raise RuntimeError(
            f"--gpu {requested} was requested but nvidia-smi failed ({exc!r}); "
            "refusing to continue silently on CPU"
        ) from exc
    if not out:
        raise RuntimeError(f"--gpu {requested} requested but nvidia-smi returned no GPUs")
    info = {"gpu_requested": requested, "gpu_visible": True, "nvidia_smi": out}
    if importlib.util.find_spec("torch") is not None:
        import torch

        info["torch_cuda_available"] = bool(torch.cuda.is_available())
        info["torch_device_count"] = int(torch.cuda.device_count())
        if not torch.cuda.is_available():
            raise RuntimeError(f"--gpu {requested} requested but torch.cuda is unavailable")
    print(f"GPU OK: {out}")  # asserted in CI logs (gpu-smoke.yml)
    return info


def _print_cost(timeout_s: int, gpu_label: str) -> None:
    """Print max possible cost = timeout_seconds x hourly rate (ROUND5 LOW-11)."""
    price = GPU_PRICE_USD_HR.get(gpu_label, CPU_PRICE_USD_HR)
    max_cost = timeout_s / 3600.0 * price
    print(
        f"[cost] gpu={gpu_label} timeout={timeout_s}s rate=${price}/h "
        f"-> max possible cost ${max_cost:.2f} (timeout is the hard budget cap)"
    )


def _install_checkpoint_hooks(checkpoint_every: int) -> None:
    """Make checkpoint/resume real from the Modal side (ROUND5 CRITICAL-2).

    Wraps ``sbdrl.train``'s per-fold ``append_metrics`` / ``save_checkpoint`` (the fold loop
    itself lives in src, owned by the training workstream) so that:
    - every appended ``metrics.jsonl`` row is deduped by fold id → ``--resume`` is idempotent
      and never duplicates rows;
    - the runs Volume is committed after every append, so a timeout kill keeps all
      completed folds;
    - the models Volume is committed every ``checkpoint_every`` folds INSIDE the fold loop,
      not only at function exit.
    """
    import json

    import sbdrl.train as train_mod
    from sbdrl.models import checkpoint as ckpt

    runs_vol = modal.Volume.from_name("sbdrl-runs")
    models_vol = modal.Volume.from_name("sbdrl-models")

    def _dedupe_key(row: dict):
        return row.get("fold", row.get("event"))

    def append_metrics_idempotent(run_dir, row: dict):
        p = run_dir / "metrics.jsonl"
        seen = set()
        if p.exists():
            for line in p.read_text().splitlines():
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                seen.add(_dedupe_key(rec))
        if _dedupe_key(row) in seen:
            print(f"[metrics] fold {row.get('fold')} already recorded — skipping (resume dedupe)")
            return p
        ckpt.append_metrics(run_dir, row)
        runs_vol.commit()  # commit per fold: survives a timeout kill
        return p

    state = {"n_checkpoints": 0}

    def save_checkpoint_committed(models_dir, exp, state_dict: dict):
        ckpt.save_checkpoint(models_dir, exp, state_dict)
        state["n_checkpoints"] += 1
        if state["n_checkpoints"] % checkpoint_every == 0:
            models_vol.commit()
            print(
                f"[checkpoint] models Volume committed at fold {state_dict.get('fold')} "
                f"(every {checkpoint_every} folds)"
            )

    train_mod.append_metrics = append_metrics_idempotent
    train_mod.save_checkpoint = save_checkpoint_committed


def _make_run_id(exp: str, sha: str) -> str:
    """run_id = <exp>-<git_sha_short>-<yyyymmdd-hhmmss> (UTC); sha passed from the entrypoint."""
    ts = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return f"{exp}-{sha}-{ts}"


@app.function(**_common(None, BASE_IMAGE, timeout=3600))  # CPU, IO-bound
def ingest(
    years: list[int],
    dataset: str = HF_DATASET_REPO,
    revision: str | None = None,
    symbol: str | None = None,
) -> dict:
    """Ingest HF 1-min data into the /data volume cache (CPU, IO-bound, pinned revision)."""
    import sys
    from dataclasses import replace
    from pathlib import Path

    sys.path.insert(0, "/root")
    from sbdrl.config import DataConfig, Paths
    from sbdrl.data.loaders import ingest_symbol

    paths = replace(
        Paths(),
        raw=Path("/data/raw"),
        processed=Path("/data/processed"),
        runs=Path("/runs"),
        models=Path("/models"),
    )
    # Pin the dataset revision for all cloud pulls (ROUND5 HIGH-4; contract in docs/sops.md).
    # _dataset_meta resolves --dataset/--symbol through HF_DATASETS incl. parquet entries
    # ("symbols" map -> per-symbol "file", "format": "parquet" -> the parquet ingest path).
    meta = _dataset_meta(dataset, symbol or "")
    revision = revision or meta["revision"]
    symbol = meta["symbol"]
    years_t = tuple(years) or tuple(meta["years"])
    data_cfg = replace(
        DataConfig(),
        hf_base_url=_hf_base(dataset, revision),
        symbol=symbol,
        years=years_t,
        source_format=meta["format"],
        source_file=meta.get("file", ""),
    )
    df = ingest_symbol(data_cfg, paths, years=years_t)
    modal.Volume.from_name("sbdrl-data").commit()
    return {
        "rows": int(len(df)),
        "symbol": symbol,
        "dataset": dataset,
        "file": meta.get("file", ""),
        "format": meta["format"],
        "dataset_revision": f"{dataset}@{revision}",
    }


# ---- ingest-news job block (W40: causal news features, docs/research/news-features-2026-12-19.md)
# Calendar events (news.csv from the pinned bars dataset) + headline flow parquet
# (ashraq/financial-news, pinned rev — no explicit license, internal training use only).
# Downloads land in /data/raw; UTC-indexed processed parquets in /data/processed
# (news_events.parquet, news_headlines.parquet) are consumed by --job features via
# sbdrl.data.news.load_cached_news_* and by sbdrl.features.news.add_news_features.
# Run:  modal run modal_app/app.py --job ingest-news [--force]
ASHRAQ_NEWS_REPO = "ashraq/financial-news"
ASHRAQ_NEWS_REVISION = "7fedd76a179cb2b6e1230a0d095c5a290ed4c2f0"
ASHRAQ_NEWS_FILE = "data/train-00000-of-00001-8ec327f23bbe0948.parquet"

# ---- W46 ingest-news2 pins (extended macro-event calendar; see the job block at EOF) ----
# Ehsanrs2/Forex_Factory_Calendar (MIT): 83,427 rows 2007-01-01 -> 2025-04-07, intraday
# times with explicit UTC offsets + actual/forecast/previous + impact.
FF_NEWS2_REPO = "Ehsanrs2/Forex_Factory_Calendar"
FF_NEWS2_REVISION = "5cf3d34732b7995b3bc455139495257e64b2e1b4"
FF_NEWS2_FILE = "forex_factory_cache.csv"
# XOOMAR/us-economic-release-calendar (US public domain): schedule-only UTC tail
# 2021 -> 2028-02 (fills 2025-04 -> 2026-10 where the FF snapshot ends; no actuals there).
XOOMAR_NEWS2_REPO = "XOOMAR/us-economic-release-calendar"
XOOMAR_NEWS2_REVISION = "7e4ae2088cec74375b082e19d9ab9b4ee324201a"
XOOMAR_NEWS2_FILE = "us-economic-release-calendar.csv"
NEWS2_EVENTS_PARQUET = "news2_events.parquet"


@app.function(**_common(None, BASE_IMAGE, timeout=1800))  # CPU, IO-bound (142 MB parquet)
def ingest_news(
    dataset: str = HF_DATASET_REPO,
    revision: str | None = None,
    headlines_dataset: str = ASHRAQ_NEWS_REPO,
    headlines_revision: str = ASHRAQ_NEWS_REVISION,
    headlines_file: str = ASHRAQ_NEWS_FILE,
    force: bool = False,
) -> dict:
    """W40: download news.csv + the headline parquet to /data/raw and write the UTC processed
    parquets (news_events.parquet, news_headlines.parquet) to /data/processed. IDEMPOTENT —
    existing non-empty outputs are not rewritten unless ``force=True`` (downloads themselves
    are cached by download_hf_file)."""
    import sys
    from dataclasses import replace
    from pathlib import Path

    sys.path.insert(0, "/root")
    from sbdrl.config import DataConfig, Paths
    from sbdrl.data.news import ingest_news_files

    paths = replace(
        Paths(),
        raw=Path("/data/raw"),
        processed=Path("/data/processed"),
        runs=Path("/runs"),
        models=Path("/models"),
    )
    meta = _dataset_meta(dataset, "")
    revision = revision or meta["revision"]
    data_cfg = replace(DataConfig(), hf_base_url=_hf_base(dataset, revision))
    summary = ingest_news_files(
        data_cfg,
        paths,
        headlines_file=headlines_file,
        headlines_base_url=_hf_base(headlines_dataset, headlines_revision),
        force=force,
    )
    summary["calendar_dataset_revision"] = f"{dataset}@{revision}"
    summary["headlines_dataset_revision"] = f"{headlines_dataset}@{headlines_revision}"
    modal.Volume.from_name("sbdrl-data").commit()
    return summary


@app.function(**_common(None, BASE_IMAGE, timeout=1800))  # CPU
def eda() -> dict:
    import json
    import sys
    from dataclasses import replace
    from pathlib import Path

    sys.path.insert(0, "/root")
    from sbdrl.config import Config, Paths
    from sbdrl.data.loaders import ingest_symbol, load_cached
    from sbdrl.data.sessions import (
        add_killzone_flags,
        add_session_flags,
        add_time_features,
        to_new_york,
    )

    cfg = Config()
    paths = replace(
        Paths(),
        raw=Path("/data/raw"),
        processed=Path("/data/processed"),
        runs=Path("/runs"),
        models=Path("/models"),
    )
    df = load_cached(paths=paths) or ingest_symbol(
        replace(cfg.data, hf_base_url=HF_BASE_URL), paths
    )
    df = add_time_features(add_session_flags(add_killzone_flags(df)))
    if "ret_1" not in df:
        df["ret_1"] = df["Close"].pct_change()
    ny_hour = to_new_york(df.index).hour
    summary = {
        "rows": int(len(df)),
        "killzone_counts": df[["SB_London", "SB_AM", "SB_PM"]].sum().to_dict(),
        "vol_by_ny_hour": df["ret_1"].groupby(ny_hour).std().round(8).to_dict(),
        "dataset_revision": f"{HF_DATASET_REPO}@{HF_DATASET_REVISION}",
    }
    out = Path("/runs/eda")
    out.mkdir(parents=True, exist_ok=True)
    (out / "eda_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    modal.Volume.from_name("sbdrl-runs").commit()
    return summary


@app.function(**_common(None, BASE_IMAGE, timeout=3600))  # CPU; 3.5M-bar feature+label build
def features(
    window: int = 60,
    variants: bool = False,
    symbol: str = "",
    dataset: str = HF_DATASET_REPO,
    revision: str | None = None,
    extra_combos: str = "",
) -> dict:
    """Build the full feature matrix + windowed confluence labels on the cached data (all years).

    ``--dataset/--symbol`` resolve through HF_DATASETS (SPX/NSX mt4_csv entries and the
    syncster ES/NQ parquet entries); missing cache is ingested automatically via
    load_ohlcv -> ingest_symbol (parquet layout uses the per-symbol file). Writes
    features_<symbol>.parquet + labels_<symbol>.parquet to /data/processed and a summary to
    /runs. With ``variants=True`` (ROUND7 week-6 event-scarcity levers) the SAME run also
    writes labels_w45.parquet (confluence window 45) and labels_v30/v20.parquet (barrier
    horizon 30/20) with per-variant event counts in the summary. ``extra_combos`` (W48,
    ``--extra-combos`` passthrough) is exported as env ``SBDRL_EXTRA_COMBOS`` so the run
    additionally emits those compound cells, e.g.
    ``w=45,v=45,sl=sweep_extreme,tp=dol`` -> labels_<symbol>_w45_v45_slsweep_tpdol.parquet
    (labels._variant_specs; same axis-lever gating as config extra_combos).
    """
    import sys
    from dataclasses import replace
    from pathlib import Path

    sys.path.insert(0, "/root")
    from sbdrl.config import Config, Paths
    from sbdrl.pipeline import run_features_and_labels

    if extra_combos:  # W48: per-run extra compound label cells (see labels.extra_combos_from_env)
        os.environ["SBDRL_EXTRA_COMBOS"] = extra_combos

    cfg = Config()
    # Resolve --dataset/--symbol through HF_DATASETS (parquet entries carry a per-symbol
    # "file" + "format": "parquet" -> ingest_symbol picks the parquet loader; the cached
    # frame lands at /data/processed/{SYMBOL}_M1_{y0}-{y1}_utc.parquet via load_cached).
    meta = _dataset_meta(dataset, symbol)
    revision = revision or meta["revision"]
    symbol = meta["symbol"]
    cfg = replace(
        cfg,
        data=replace(
            cfg.data,
            symbol=symbol,
            hf_base_url=_hf_base(dataset, revision),
            years=meta.get("years", cfg.data.years),
            source_format=meta["format"],
            source_file=meta.get("file", ""),
        ),
    )
    if variants:
        # --variants turns on ALL label-variant axes (window/vertical/barrier/entry/separation,
        # ROUND11 W9-B) so one features run emits the full experiment matrix. W16 (ADR-0013):
        # the filter (mindol) axis rides along too (labels_*_mdol*.parquet combo cells).
        cfg = replace(
            cfg,
            variants=replace(
                cfg.variants,
                enable_window_variants=True,
                enable_vertical_variants=True,
                enable_barrier_variants=True,
                enable_entry_variants=True,
                enable_separation_variants=True,
                enable_filter_variants=True,
            ),
        )
    paths = replace(
        Paths(),
        raw=Path("/data/raw"),
        processed=Path("/data/processed"),
        runs=Path("/runs"),
        models=Path("/models"),
    )
    summary = run_features_and_labels(
        cfg,
        paths,
        out_features=paths.processed / f"features_{symbol}.parquet",
        out_labels=paths.processed / f"labels_{symbol}.parquet",
        summary_path=paths.runs / f"features_label_summary_{symbol}.json",
        window=window,
    )
    summary["symbol"] = symbol
    summary["dataset_revision"] = f"{dataset}@{revision}"
    # W41: verify the ote_/sess_ feature groups (features/ote.py) landed in the written
    # parquet, are finite on sampled row groups, and pass a causal spot-check: rebuild
    # features on a truncated frame, mutate all bars after a cut T, and require every
    # ote_/sess_ value at bars <= T to be bit-identical. Cheap (30k-bar slice).
    try:
        import numpy as np
        import pandas as pd
        import pyarrow.parquet as pq

        from sbdrl.features import FEATURE_GROUPS

        ote_sess_cols = list(FEATURE_GROUPS["ote_"]) + list(FEATURE_GROUPS["sess_"])
        pf = pq.ParquetFile(paths.processed / f"features_{symbol}.parquet")
        groups = [0, pf.num_row_groups // 2, pf.num_row_groups - 1]
        sampled = pd.concat(
            [pf.read_row_group(g, columns=ote_sess_cols).to_pandas() for g in groups],
            ignore_index=True,
        )
        finite_frac = float(np.isfinite(sampled.to_numpy(dtype=float)).mean())
        n_rows = int(pf.metadata.num_rows)
        # leakage spot-check on a 30k-bar slice of the cached OHLCV
        from sbdrl.data.loaders import load_cached
        from sbdrl.pipeline import build_features

        raw = load_cached(symbol, cfg.data.years, paths)
        if raw is None:
            raise RuntimeError("no cached OHLCV for the leakage spot-check")
        sl = raw.iloc[:30000].copy()
        T = 15000
        news = pd.DataFrame(columns=["news"])
        base = build_features(sl, cfg, news_events=news)[ote_sess_cols].iloc[: T + 1]
        mut = sl.copy()
        rng = np.random.default_rng(0)
        for col in ("Open", "High", "Low", "Close"):
            mut.loc[mut.index[T + 1 :], col] = mut.loc[mut.index[T + 1 :], col] + rng.normal(
                0, 3.0, len(mut.index[T + 1 :])
            )
        after = build_features(mut, cfg, news_events=news)[ote_sess_cols].iloc[: T + 1]
        leak_ok = bool(
            np.allclose(base.to_numpy(dtype=float), after.to_numpy(dtype=float), equal_nan=True)
        )
        summary["ote_sess_verify"] = {
            "n_ote_sess_cols": len(ote_sess_cols),
            "cols_present": bool(set(ote_sess_cols) <= set(pf.schema_arrow.names)),
            "rows_total": n_rows,
            "finite_frac_sampled_row_groups": finite_frac,
            "leakage_spot_check_passed": leak_ok,
        }
    except Exception as e:  # verification must never kill the features run
        summary["ote_sess_verify"] = {"error": repr(e)}
    modal.Volume.from_name("sbdrl-data").commit()
    modal.Volume.from_name("sbdrl-runs").commit()
    return summary


@app.function(**_common(None, BASE_IMAGE, timeout=1800))  # CPU; concat + asserts only
def features_pool(
    symbols: str = "ES,NAS100USD",
    label_suffix: str = "",
    dataset: str = SYNCSTER_HF_REPO,
    revision: str | None = None,
) -> dict:
    """W19 pooled multi-symbol dataset (ADR-0014, pre-registered W18 §4.1) — CPU job.

    Reads ``/data/processed/features_<SYM>.parquet`` + the requested label variant per
    symbol (``labels_<SYM>_<label_suffix>.parquet``, same suffix as the per-symbol runs,
    e.g. ``w45_slsweep_tpdol``; empty = the default ``labels_<SYM>.parquet``), concatenates
    them with a ``symbol`` column + symbol one-hots (``sym_ES``, ``sym_NAS100USD``, …), and
    writes ``/data/processed/features_pool[_<suffix>].parquet`` +
    ``/data/processed/labels_pool[_<suffix>].parquet`` (labels carry ``symbol`` too).
    Causality: per-symbol frames are already causal (ADR-0009) and pooling is a pure
    row-wise concat over identical columns — all UTC (asserted), no timezone mixing, no
    NaN introduced (asserted in ``sbdrl.pool.build_pool``).

    Also writes ``/runs/features_label_summary_POOL.json`` merging the per-symbol cost
    models under each symbol (``cost_model = {SYM: {kz: {r_size_pt, spread_pts, cost_R}}}``,
    ``cost_model_kind = "pooled_by_symbol"``) so the eval job with ``--symbol POOL`` and
    gate v2 ``--oos`` price each pooled OOS row at ``cost_model_pool[symbol][killzone]``.

    Train on the pool with:
      modal run modal_app/app.py --job train --exp pool-w19-w45tpdol --gpu L40S \
          --dataset syncster-data/historical-market-data --symbol POOL \
          --features-file features_pool_w45_slsweep_tpdol.parquet \
          --labels-file labels_pool_w45_slsweep_tpdol.parquet ...
    """
    import json
    import sys
    from pathlib import Path

    import pandas as pd

    sys.path.insert(0, "/root")
    from sbdrl.pool import (
        build_pool,
        merge_cost_models,
        pool_features_name,
        pool_labels_name,
        symbol_labels_name,
    )

    # resolve the dataset revision via the entry's default symbol — the pool itself has
    # no single per-symbol file; each symbol's frame is read from /data/processed
    meta = _dataset_meta(dataset, "")
    revision = revision or meta["revision"]
    processed = Path("/data/processed")
    runs_dir = Path("/runs")
    syms = [s.strip() for s in symbols.split(",") if s.strip()]
    if not syms:
        raise SystemExit("--symbols empty — pass e.g. --symbols ES,NAS100USD")
    feats: dict[str, pd.DataFrame] = {}
    labs: dict[str, pd.DataFrame] = {}
    for s in syms:
        fp = processed / f"features_{s}.parquet"
        lp = processed / symbol_labels_name(s, label_suffix)
        if not fp.exists():
            raise SystemExit(f"missing {fp} — run --job features --symbol {s} first")
        if not lp.exists():
            raise SystemExit(
                f"missing {lp} — run --job features --variants --symbol {s} first "
                f"(or drop --label-suffix {label_suffix!r} for the default labels)"
            )
        feats[s] = pd.read_parquet(fp)
        labs[s] = pd.read_parquet(lp)
    feats_pool, labels_pool, report = build_pool(feats, labs, syms)
    syms = tuple(s.strip() for s in symbols.split(",") if s.strip())
    out_features = processed / pool_features_name(label_suffix, symbols=syms)
    out_labels = processed / pool_labels_name(label_suffix, symbols=syms)
    feats_pool.to_parquet(out_features)
    labels_pool.to_parquet(out_labels)
    # merged pool cost model: per-symbol summaries' cost_model under each symbol
    cost_models: dict[str, dict] = {}
    for s in syms:
        sp = runs_dir / f"features_label_summary_{s}.json"
        if not sp.exists():
            raise SystemExit(
                f"missing {sp} — run --job features --symbol {s} first (the summary carries "
                "the per-killzone cost_model the pool gate needs)"
            )
        cm = json.loads(sp.read_text()).get("cost_model")
        if not cm:
            raise SystemExit(f"{sp} has no 'cost_model' — rerun the features job for {s}")
        cost_models[s] = cm
    pool_cost = merge_cost_models(cost_models)
    summary = {
        **report,
        "symbols": syms,
        "label_suffix": label_suffix,
        "features_path": str(out_features),
        "labels_path": str(out_labels),
        "cost_model": pool_cost,
        "cost_model_kind": "pooled_by_symbol",
        "dataset_revision": f"{dataset}@{revision}",
    }
    (runs_dir / "features_label_summary_POOL.json").write_text(
        json.dumps(summary, indent=2, default=str)
    )
    modal.Volume.from_name("sbdrl-data").commit()
    modal.Volume.from_name("sbdrl-runs").commit()
    return summary


@app.function(**_common(None, TRAIN_IMAGE, timeout=TRAIN_TIMEOUT_S))
def train(
    exp: str,
    gpu: str = "L40S",
    resume: bool = False,
    run_id: str = "",
    sha: str = "",
    timeout_s: int = TRAIN_TIMEOUT_S,
    push: bool = False,
    labels_file: str = "labels.parquet",
    features_file: str = "features.parquet",
    train_days: int = 365,
    min_train_events: int = 30,
    val_folds: int = 5,
    dataset: str = HF_DATASET_REPO,
    revision: str | None = None,
    symbol: str = "SPXUSD",
    alpha_margin: float = 0.05,
    alpha_kz: str = "",  # W43: per-killzone conformal alpha, e.g. "SB_PM=0.15,SB_AM=0.10"
    min_act_rate: float = 0.10,
    adaptive_conformal: bool = False,
    min_data_in_leaf: int = 10,
    extra_drop_cols: str = "",
    sizing: str = "none",  # W15-a3/ADR-0011 + W40: none|fixed|half_kelly|kelly_p|conf_kelly (eval-side)
    exit_cap: str = "none",  # W40: none|default|SB_AM=11:00,SB_PM=15:00 (train-flag passthrough)
    step_days: int = 30,  # W18: WFO step (fold density; smaller -> more folds, lower PBO variance)
    cal_method: str = "isotonic",  # W27+W35: isotonic|platt|shrink|beta|auto (val-Brier selection) — ECE gate arm
    cal_mondrian: bool = False,  # W30: per-killzone calibrators (ECE gate arm)
    mondrian_pthresh: bool = False,  # W33: per-killzone act threshold
    per_kz_models: bool = False,  # W35: one GBM per killzone per fold (PM-ci gate arm)
    meta_label: bool = False,  # W39: AFML meta-labeling act rule v2 (lit-review #81 item A)
    act_rule: str = "threshold",  # W44: threshold (default, pre-W44) | ev (EV act rule)
    ev_mult: str = "",  # W44: pin the EV multiplier, e.g. "0.8" (empty -> tuned over 0.8/1.0/1.2)
    ev_tp_r: str = "",  # W44: payoff cap tp_r for label-variant arms, e.g. "1.5" (empty -> cfg default)
    hmm_regimes: int = 0,  # W46: 0=off | 2..6 — compute the causal hmm_ regime group train-side
    seed_bag: int = 1,  # W46: seed-bag ensemble B (avg calibrated probas across B seeds pre-conformal)
    conformal_mode: str = "threshold",  # W47: threshold (default, pre-W47) | aps | raps
    raps_k_reg: str = "5",  # W47: --raps-k-reg passthrough, comma list e.g. "1,2,3,5"
    raps_lambda: str = "0.1",  # W47: --raps-lambda passthrough, comma list e.g. "0.05,0.1,0.2"
) -> dict:
    """Train the GBM advisor under anchored walk-forward on /data; artifacts to /runs/<run_id>.

    ``min_act_rate`` (W13): feasibility floor for the pooled act-rule tuning — the tuned
    (alpha, p_thresh) must act on >= this fraction of the pooled val events (default 0.10);
    raise it (e.g. --min-act-rate 0.30) to target the gate's n_trades >= 300 acted-trade
    floor. Recorded in config.json ("min_act_rate") and metrics.json["tuning"].

    GPU: the entrypoint applies ``with_options(gpu=...)``; here we assert the GPU is actually
    visible and fail loudly otherwise, and log the startup record into metrics.jsonl.
    Checkpoint/resume (ROUND5 CRITICAL-2): metrics.jsonl is appended per fold (deduped by
    fold id) with the runs Volume committed per fold; the checkpoint is committed to the
    models Volume every CHECKPOINT_EVERY_FOLDS folds inside the fold loop. ``--resume``
    reloads the latest checkpoint via ``load_checkpoint`` and reuses the same run_id.
    """
    import sys
    from dataclasses import replace
    from pathlib import Path

    sys.path.insert(0, "/root")
    from sbdrl.config import Config, Paths
    from sbdrl.models import checkpoint as ckpt
    from sbdrl.train import train_advisor

    if gpu not in GPU_CHOICES:
        raise SystemExit(f"unknown --gpu {gpu!r}; choose one of {sorted(GPU_CHOICES)}")
    # W44: validate the act-rule passthrough flags early (loud, never silent)
    if act_rule not in ("threshold", "ev"):
        raise SystemExit(f"unknown --act-rule {act_rule!r}; choose threshold|ev")
    try:
        ev_mult_f = float(ev_mult) if str(ev_mult).strip() else None
        ev_tp_r_f = float(ev_tp_r) if str(ev_tp_r).strip() else None
    except ValueError as exc:
        raise SystemExit(f"bad --ev-mult/--ev-tp-r value: {exc!r}") from exc
    if act_rule == "ev" and ev_mult_f is not None and not (0.0 < ev_mult_f <= 10.0):
        raise SystemExit(f"--ev-mult must be in (0, 10], got {ev_mult_f!r}")
    # W46: validate the hmm / seed-bag passthrough flags early (loud, never silent)
    if hmm_regimes not in (0, 2, 3, 4, 5, 6):
        raise SystemExit(f"--hmm-regimes must be 0 (off) or 2..6, got {hmm_regimes!r}")
    if not (1 <= int(seed_bag) <= 50):
        raise SystemExit(f"--seed-bag must be in 1..50, got {seed_bag!r}")
    # W47: validate the conformal-mode / raps passthrough flags early (loud, never silent)
    if conformal_mode not in ("threshold", "aps", "raps"):
        raise SystemExit(f"unknown --conformal-mode {conformal_mode!r}; choose threshold|aps|raps")
    try:
        from sbdrl.models.calibration import parse_raps_grid

        raps_k_reg_t = parse_raps_grid(raps_k_reg, name="--raps-k-reg", integer=True)
        raps_lambda_t = parse_raps_grid(raps_lambda, name="--raps-lambda", integer=False)
    except ValueError as exc:
        raise SystemExit(f"bad --raps-k-reg/--raps-lambda: {exc!r}") from exc
    gpu_info = _assert_gpu_visible(gpu)
    _print_cost(timeout_s, gpu)

    meta = HF_DATASETS.get(dataset, {})
    revision = revision or meta.get("revision", HF_DATASET_REVISION)
    cfg = replace(
        Config(),
        data=replace(
            Config().data,
            symbol=symbol,
            hf_repo_id=dataset,
            hf_revision=revision,
            hf_base_url=_hf_base(dataset, revision),
        ),
    )
    paths = replace(
        Paths(),
        runs=Path("/runs"),
        models=Path("/models"),
        raw=Path("/data/raw"),
        processed=Path("/data/processed"),
    )
    if not sha:
        # never a silent 'nogit' — loud timestamp+random fallback (ROUND5 HIGH-3)
        import random
        import time

        sha = f"ts{int(time.time())}r{random.randint(0, 9999):04d}"
        print(f"[run_id] WARNING: no sha passed from entrypoint; using fallback {sha!r}")
    if not run_id:
        run_id = _make_run_id(exp, sha)
    run_dir = paths.runs / run_id
    print(f"[run] run_id={run_id} exp={exp} resume={resume} gpu={gpu}")

    if resume:
        # Actually load the checkpoint (ROUND5 CRITICAL-2: load_checkpoint had zero callers).
        state = ckpt.load_checkpoint(paths.models, exp)
        if state is None:
            print(
                f"[resume] no checkpoint found for exp={exp!r} under {paths.models} — starting fresh"
            )
        else:
            print(f"[resume] loaded checkpoint: fold={state.get('fold')} state={state}")
            run_dir.mkdir(parents=True, exist_ok=True)
            import json

            (run_dir / "resume_from.json").write_text(json.dumps(state, indent=2, default=str))

    _install_checkpoint_hooks(CHECKPOINT_EVERY_FOLDS)
    # startup record (dedupe key = event) so GPU/cost facts land in metrics.jsonl
    ckpt.append_metrics(
        run_dir,
        {
            "event": "startup",
            "exp": exp,
            "run_id": run_id,
            "git_sha": sha,
            "gpu": gpu_info,
            "timeout_s": timeout_s,
            "dataset_revision": f"{HF_DATASET_REPO}@{HF_DATASET_REVISION}",
        },
    )
    modal.Volume.from_name("sbdrl-runs").commit()

    # W40: --exit-cap passthrough (record + consistency check). The time cap itself is
    # applied at LABEL time by the features run's variants machinery (suffix token
    # "timecap"/"tc<kz><hhmm>..." on the labels file, e.g.
    # labels_<sym>_w45_slsweep_tpdol_timecap.parquet); here we record the requested cap
    # in the run's metrics.jsonl and fail loudly if the labels file does not carry the
    # matching token, so a sweep run can never silently train on uncapped labels.
    from sbdrl.labels import exit_cap_token

    if exit_cap != "none":
        tok = exit_cap_token(exit_cap)  # validates: "default" or "SB_AM=11:00,SB_PM=15:00"
        if tok not in labels_file:
            raise SystemExit(
                f"--exit-cap {exit_cap!r} -> token {tok!r} not found in --labels-file "
                f"{labels_file!r} — pass the timecap label variant (e.g. "
                f"labels_..._{tok}.parquet) so the run actually trains on the capped labels"
            )
    ckpt.append_metrics(
        run_dir,
        {"event": "exit_cap", "exit_cap": exit_cap, "labels_file": labels_file},
    )
    modal.Volume.from_name("sbdrl-runs").commit()

    result = train_advisor(
        features_path=paths.processed / features_file,
        labels_path=paths.processed / labels_file,
        cfg=cfg,
        paths=paths,
        exp=exp,
        resume=resume,
        run_id=run_id,
        train_size_days=train_days,
        min_train_events=min_train_events,
        val_folds=val_folds,
        alpha_margin=alpha_margin,
        alpha_kz=alpha_kz,  # W43: per-killzone conformal alpha passthrough (validated in train_advisor)
        min_act_rate=min_act_rate,  # W13: act-rate floor passthrough (n_trades>=300 gate)
        adaptive_conformal=adaptive_conformal,
        lgbm_params={"min_data_in_leaf": min_data_in_leaf},
        # W16 (ADR-0013): feature-drop prefixes for the features on/off arm (e.g. "htf_"),
        # recorded in runs/<run_id>/config.json under "extra_drop_cols"
        extra_drop_cols=tuple(p for p in extra_drop_cols.split(",") if p.strip()),
        sizing=sizing,
        step_days=step_days,
        cal_method=cal_method,  # W27+W35+W39: ECE gate arm (isotonic|platt|shrink|beta|auto)
        cal_mondrian=cal_mondrian,  # W30: per-killzone calibrators
        mondrian_pthresh=mondrian_pthresh,  # W33: per-killzone act threshold
        per_kz_models=per_kz_models,  # W35: per-killzone GBMs (PM-ci gate arm)
        meta_label=meta_label,  # W39: AFML meta-labeling act rule v2
        act_rule_mode=act_rule,  # W44: --act-rule passthrough (threshold|ev)
        ev_mult=ev_mult_f,  # W44: --ev-mult passthrough (pinned multiplier; None -> tuned)
        ev_tp_r=ev_tp_r_f,  # W44: --ev-tp-r passthrough (payoff cap for label variants)
        hmm_regimes=hmm_regimes,  # W46: --hmm-regimes passthrough (causal hmm_ regime group)
        seed_bag=seed_bag,  # W46: --seed-bag passthrough (avg calibrated probas over B seeds)
        conformal_mode=conformal_mode,  # W47: --conformal-mode passthrough (threshold|aps|raps)
        raps_k_reg=raps_k_reg_t,  # W47: --raps-k-reg passthrough (parsed tuple)
        raps_lambda=raps_lambda_t,  # W47: --raps-lambda passthrough (parsed tuple)
    )
    modal.Volume.from_name("sbdrl-runs").commit()
    modal.Volume.from_name("sbdrl-models").commit()

    if push:
        # HF Hub model registry push — only possible when the entrypoint mounted
        # 'sbdrl-hf-write' (--push); fail loudly otherwise instead of skipping silently.
        import os

        from sbdrl.models.registry import push_model_to_hf

        token = os.environ.get("HF_TOKEN", "")
        if not token.startswith("hf_"):
            raise SystemExit("--push set but sbdrl-hf-write/HF_TOKEN is not mounted")
        # train saves the bundle at /models/<exp>/model.pkl (train.py:1341); push that dir
        model_dir = paths.models / exp
        url = push_model_to_hf(
            model_dir, HF_MODEL_REPO, token=token, commit_message=f"run {run_id}"
        )
        print(f"[push] model artifacts -> {url}")
        ckpt.append_metrics(run_dir, {"event": "hf_push", "run_id": run_id, "url": url})
        modal.Volume.from_name("sbdrl-runs").commit()
    return result


@app.function(**_common(None, BASE_IMAGE, timeout=300))  # tiny: proves GPU wiring only
def gpu_check(gpu: str = "T4") -> dict:
    """Tiny GPU smoke: assert the requested GPU is visible inside the container and exit."""
    if gpu not in GPU_CHOICES:
        raise SystemExit(f"unknown --gpu {gpu!r}; choose one of {sorted(GPU_CHOICES)}")
    return _assert_gpu_visible(gpu)


@app.function(**_common(None, BASE_IMAGE, timeout=1800))  # CPU
def evaluate(run_id: str, matrix_size: int = 1, symbol: str = "") -> dict:
    """Recompute the full anti-overfitting summary for a finished run (ROUND5 MEDIUM-7).

    Reads /runs/<run_id>/artifacts/{metrics.json,oos_predictions.parquet}, computes pooled +
    per-killzone PR-AUC with day-block bootstrap CIs, CPCV->PBO, corrected DSR (pooled N=1
    and naive-artifact), conformal coverage, and the R-cost sweep; writes
    /runs/<run_id>/artifacts/metrics_summary.json. The CI edge gate (scripts/eval_gate.py)
    is run locally on the pulled metrics.json.
    """
    import json
    import sys
    from pathlib import Path

    sys.path.insert(0, "/root")
    import numpy as np
    import pandas as pd

    from sbdrl.eval.costs import (
        cost_R_map,
        cost_sweep_with_ci,
        is_pooled_cost_model,
        pooled_cost_R_map,
    )
    from sbdrl.eval.metrics import (
        classification_metrics_with_ci,
        dsr_per_group,
        pbo_from_returns,
    )
    from sbdrl.models.registry import save_run_artifact

    run_dir = Path("/runs") / run_id
    metrics_path = run_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text())
    oos = pd.read_parquet(run_dir / "artifacts" / "oos_predictions.parquet")

    y = oos["y"].to_numpy()
    p = oos["proba_cal"].to_numpy()
    pooled = classification_metrics_with_ci(oos.index, y, p, pos_label=1)
    metrics["pooled_oos_pr_auc"] = pooled["pr_auc"]
    metrics["pooled_oos_pr_auc_ci"] = pooled["pr_auc_ci"]
    for kz in ("SB_London", "SB_AM", "SB_PM"):
        m = (oos["killzone"] == kz).to_numpy()
        if m.sum() > 30:
            kzm = classification_metrics_with_ci(oos.index[m], y[m], p[m], pos_label=1)
            entry = metrics.setdefault("per_killzone", {}).setdefault(kz, {})
            for k in (
                "pr_auc",
                "pr_auc_ci",
                "pr_auc_ci_lower",
                "pr_auc_ci_upper",
                "brier",
                "ece",
                "mcc",
            ):
                entry[k] = kzm[k]
    metrics["conformal_coverage_oos"] = float(np.nanmean(oos["conformal_covered"].to_numpy()))

    # PBO from the per-fold OOS trade-return series (one block per fold)
    acted = oos[oos["act"]]
    fold_blocks = [grp["ret_R"].tolist() for _, grp in acted.groupby("fold")]
    pbo = pbo_from_returns(fold_blocks) if len(fold_blocks) >= 2 else None
    metrics["overfit"] = {
        "pbo": float(pbo.pbo) if pbo else None,
        "pbo_n_configs": pbo.n_configs if pbo else None,
        "pbo_n_test_blocks": pbo.n_test_blocks if pbo else None,
        "n_trials": int(matrix_size),
    }

    # corrected DSR on the pooled acted-trade series (N=1) + per killzone
    groups: dict[str, np.ndarray] = {}
    if len(acted):
        groups["pooled"] = acted["ret_R"].to_numpy()
        for kz in ("SB_London", "SB_AM", "SB_PM"):
            r = acted.loc[acted["killzone"] == kz, "ret_R"].to_numpy()
            if len(r) >= 2:
                groups[f"kz_{kz}"] = r
    dsr = (
        dsr_per_group(groups, n_trials=max(int(matrix_size), len(fold_blocks), 1))
        if groups
        else None
    )
    metrics["dsr_corrected"] = dsr["pooled"]["dsr"] if dsr else None
    metrics["dsr_corrected_detail"] = dsr
    metrics["dsr_naive_artifact"] = metrics.get("dsr")

    # cost model: per-symbol features-run summary (symbol passed from the entrypoint); fall
    # back to scanning all summaries for one carrying a cost_model.
    cost_model = None
    try:
        candidates = []
        if symbol:
            sp = Path("/runs") / f"features_label_summary_{symbol}.json"
            if sp.exists():
                candidates.append(sp)
        if not candidates:
            candidates.extend(sorted(Path("/runs").glob("features_label_summary_*.json")))
        for sp in candidates:
            s = json.loads(sp.read_text())
            if s.get("cost_model"):
                cost_model = s["cost_model"]
                break
    except Exception as exc:  # noqa: BLE001
        print(f"[eval] cost_model lookup failed: {exc!r}")
    if cost_model is not None:
        if is_pooled_cost_model(cost_model):
            # W19 (ADR-0014): --symbol POOL reads features_label_summary_POOL.json, whose
            # cost_model is the merged per-symbol model {SYM: {kz: {…}}} — keep it nested
            # (the gate detects the pooled shape) and also store the normalized flat map
            metrics["cost_model"] = cost_model
            metrics["cost_model_kind"] = "pooled_by_symbol"
            metrics["cost_model_pooled"] = pooled_cost_R_map(cost_model)
        else:
            metrics["cost_model"] = cost_R_map(cost_model)  # single-symbol: unchanged
    metrics["n_configs_effective"] = int(matrix_size)

    # cost sweep: flat-R grid (gate v1, row cost_R=0.1) + multiplier grid on the per-killzone
    # cost model (gate v2, row cost_R=1.0 == realistic per-kz cost) + per-year positivity
    if len(acted):
        # event level: each acted event is one round trip -> dpos = |pos| (docs/evaluation.md
        # cost contract; W13 fix — without it the sweep charged cost only on |Δpos| transitions)
        metrics["cost_sweep"] = cost_sweep_with_ci(
            acted["ret_R"], acted["pos"], grid=(0.0, 0.02, 0.05, 0.1, 0.2), dpos=acted["pos"].abs()
        )
        if cost_model is not None and "killzone" in oos.columns:
            # W19 pooled runs: the oos parquet has a 'symbol' column and the cost model is
            # pooled — price each row at cost_model_pool[symbol][killzone] (ADR-0014)
            pool_map = pooled_cost_R_map(cost_model) if is_pooled_cost_model(cost_model) else None
            use_pool = pool_map is not None and "symbol" in oos.columns
            if use_pool:
                mult_rows = cost_sweep_with_ci(
                    acted["ret_R"],
                    acted["pos"],
                    grid=(0.5, 1.0, 2.0),
                    dpos=acted["pos"].abs(),
                    killzone=acted["killzone"],
                    symbol=acted["symbol"],
                    cost_R_by_symbol_killzone=pool_map,
                )
            else:
                mult_rows = cost_sweep_with_ci(
                    acted["ret_R"],
                    acted["pos"],
                    grid=(0.5, 1.0, 2.0),
                    dpos=acted["pos"].abs(),
                    killzone=acted["killzone"],
                    cost_R_by_killzone=cost_R_map(cost_model),
                )
            for row in mult_rows:
                row["cost_R_multiplier"] = True
            metrics["cost_sweep"] += mult_rows
        yrs = pd.Series(acted["ret_R"].to_numpy(), index=pd.to_datetime(acted.index).year)
        per_year = yrs.groupby(level=0).sum()
        metrics["per_year"] = {int(a): float(b) for a, b in per_year.items()}
        metrics["positive_year_fraction"] = float((per_year > 0).mean()) if len(per_year) else None
    metrics["n_acted_trades"] = int(len(acted))

    # merge back into metrics.json so scripts/eval_gate.py reads one file
    metrics_path.write_text(json.dumps(metrics, indent=2, default=str))
    save_run_artifact(run_dir, "metrics_summary.json", {"run_id": run_id, **metrics})
    modal.Volume.from_name("sbdrl-runs").commit()
    return {
        "run_id": run_id,
        "status": "ok",
        "n_acted_trades": int(len(acted)),
        "pbo": metrics["overfit"]["pbo"],
        "dsr_corrected": metrics["dsr_corrected"],
    }


@app.function(**_common(None, BASE_IMAGE, timeout=TS_EVAL_TIMEOUT_S))  # CPU
def ts_eval(run_id: str, symbol: str = "", features_file: str = "") -> dict:
    """W15-b2 (ADR-0012): event-conditional TS baselines on an existing run's OOS events.

    Joins expanding pre-event GARCH(1,1) / ARIMA(1,0,1) / 2-state HMM filters (strictly
    causal — fits use only bars strictly before each event) to
    /runs/<run_id>/artifacts/oos_predictions.parquet + the bar-level features parquet, and
    writes /runs/<run_id>/artifacts/{ts_filters.parquet, ts_eval_summary.json} plus a
    ``ts_eval`` section merged into the run's metrics.json (existing keys untouched).
    Per-killzone precision/expectancy of 'TS filter AND GBM act' vs 'GBM act only' —
    filters only, never standalone trading.
    """
    import sys
    from pathlib import Path

    sys.path.insert(0, "/root")
    from sbdrl.eval.ts_filters import run_ts_eval

    symbol = symbol or "ES"
    features_file = features_file or f"features_{symbol}.parquet"
    run_dir = Path("/runs") / run_id
    if not (run_dir / "artifacts" / "oos_predictions.parquet").exists():
        raise SystemExit(
            f"no oos_predictions.parquet under {run_dir}/artifacts — run --job eval first"
        )
    summary = run_ts_eval(run_dir, Path("/data/processed") / features_file)
    modal.Volume.from_name("sbdrl-runs").commit()
    return summary


@app.function(
    **_common(None, TRAIN_IMAGE, timeout=TS_BIAS_TIMEOUT_S)
)  # CPU; TRAIN_IMAGE for the pinned statsmodels (image-train section)
def ts_bias(
    symbol: str = "",
    dataset: str = HF_DATASET_REPO,
    features_file: str = "",
    refit_sessions: int = 5,
    max_blocks: int = 500,
) -> dict:
    """W16 (ADR-0013): 1h TS-bias frame on the cached 1m features (CPU).

    Resamples the 1m features parquet to NY-hour-aligned 1h blocks (IANA tz, empty bins
    dropped, stored UTC), fits the expanding per-block ARIMA(p,d,q)-by-AIC (d from ADF/KPSS)
    + GARCH(1,1)/EGARCH(1,1)-by-AIC (reusing ts_filters helpers) + HAR-RV on blocks
    STRICTLY before each refit block (refit every ``refit_sessions`` sessions, window
    capped at ``max_blocks``), merges the bias causally onto the 1m frame (shift(1) +
    merge_asof — the add_htf_context contract), and writes:
      /data/processed/features_<symbol>_h1.parquet  (features + h1_* columns)
      /data/processed/ts_bias_1h_<symbol>.parquet (per-block bias frame)
      /runs/ts_bias_summary_<symbol>.json
    TRAIN_IMAGE (not BASE_IMAGE) because statsmodels is pinned in the image-train section of
    requirements-modal.txt; the job itself is CPU-only (no --gpu).
    """
    import sys
    from pathlib import Path

    sys.path.insert(0, "/root")
    from sbdrl.eval.ts_bias import run_ts_bias_features

    meta = _dataset_meta(dataset, symbol)
    symbol = meta["symbol"]
    features_file = features_file or f"features_{symbol}.parquet"
    processed = Path("/data/processed")
    summary = run_ts_bias_features(
        processed / features_file,
        out_features_h1=processed / f"features_{symbol}_h1.parquet",
        out_bias=processed / f"ts_bias_1h_{symbol}.parquet",
        summary_path=Path("/runs") / f"ts_bias_summary_{symbol}.json",
        refit_sessions=refit_sessions,
        max_blocks=max_blocks,
    )
    summary["symbol"] = symbol
    summary["dataset_revision"] = f"{dataset}@{meta['revision']}"
    modal.Volume.from_name("sbdrl-data").commit()
    modal.Volume.from_name("sbdrl-runs").commit()
    return summary


@app.function(
    **_common(None, TRAIN_IMAGE, timeout=TS_EVAL_TIMEOUT_S)
)  # CPU; TRAIN_IMAGE for pinned statsmodels (ts_bias import)
def ts_arms(
    run_id: str,
    symbol: str = "",
    features_file: str = "",
    arms: str = "none,same,opp",
    mindol_r: float = 2.0,
) -> dict:
    """W16 (ADR-0013): the 3 pre-registered ts-bias arms on a run's FROZEN OOS act rule (CPU).

    Reads /runs/<run_id>/artifacts/oos_predictions.parquet + the 1m features frame (default
    ``features_<symbol>_h1.parquet`` written by ``--job ts-bias``; if the h1_* columns are
    absent the bias is recomputed in memory — note BASE_IMAGE has no statsmodels, so pass the
    h1 file for full runs), applies the deterministic arm filters (act AND sign(h1_bias)==
    direction for "same", == -direction for "opp", unchanged for "none"; optional mindol
    mask = opposing-DoL distance at entry >= mindol_r), writes
    /runs/<run_id>/artifacts/{oos_predictions_bias_<arm>.parquet,
    oos_predictions_mindol<k>_bias_<arm>.parquet, ts_arms_summary.json} and merges a
    ``ts_arms`` section into the run's metrics.json (existing keys untouched). Filter-only
    (ADR-0002): no standalone trading. Gate each arm with
    ``scripts/eval_gate.py runs/<run_id>/metrics.json --profile v2 --exclude-killzones SB_London
    --oos runs/<run_id>/artifacts/oos_predictions_bias_<arm>.parquet``.
    """
    import sys
    from pathlib import Path

    sys.path.insert(0, "/root")
    from sbdrl.eval.ts_bias import ARMS, run_ts_arms

    symbol = symbol or "ES"
    features_file = features_file or f"features_{symbol}_h1.parquet"
    arms_t = tuple(a.strip() for a in arms.split(",") if a.strip())
    bad = [a for a in arms_t if a not in ARMS]
    if bad:
        raise SystemExit(f"unknown arms {bad!r}; choose from {list(ARMS)}")
    run_dir = Path("/runs") / run_id
    if not (run_dir / "artifacts" / "oos_predictions.parquet").exists():
        raise SystemExit(
            f"no oos_predictions.parquet under {run_dir}/artifacts — run --job eval first"
        )
    feats_path = Path("/data/processed") / features_file
    if not feats_path.exists():
        raise SystemExit(
            f"missing {feats_path} — run --job ts-bias --symbol {symbol} first "
            f"(or pass --features-file features_{symbol}.parquet to recompute in memory)"
        )
    summary = run_ts_arms(run_dir, feats_path, arms=arms_t, mindol_r=mindol_r)
    modal.Volume.from_name("sbdrl-runs").commit()
    return summary


@app.function(**_common(None, TRAIN_IMAGE, timeout=META_TIMEOUT_S))
def meta_train(
    run_id: str,
    algo: str = "ppo",
    gpu: str = "L40S",
    symbol: str = "",
    features_file: str = "",
    labels_file: str = "",
    total_timesteps: int = 20000,
    seed: int = 42,
    size_cap_R: float = 2.0,
    timeout_s: int = META_TIMEOUT_S,
) -> dict:
    """W15-b1 (ADR-0002/0012): PPO/SAC meta-labeler on a run's FROZEN GBM signals (GPU job).

    Replays each WFO fold's train block through the stored fold model (/models/<exp>/
    model.pkl) to get p_cal, trains a small numpy PPO (Discrete {abstain, 0.5R, 1R, 2R}) or
    discrete SAC on the train folds only with reward = net R after cost (abstain = 0),
    evaluates on the OOS ACTED set (the meta only filters/sizes — never originates a trade),
    and writes /runs/<run_id>-meta-<algo>/ (gate-compatible oos_predictions.parquet with
    act/pos/size/meta_action) plus a ``meta_metrics`` section in the base run's metrics.json.
    """
    import sys
    from dataclasses import replace
    from pathlib import Path

    sys.path.insert(0, "/root")
    from sbdrl.config import Paths
    from sbdrl.meta import ALGOS, run_meta_train

    if algo not in ALGOS:
        raise SystemExit(f"unknown --algo {algo!r}; choose one of {list(ALGOS)}")
    if gpu not in GPU_CHOICES:
        raise SystemExit(f"unknown --gpu {gpu!r}; choose one of {sorted(GPU_CHOICES)}")
    gpu_info = _assert_gpu_visible(gpu)
    _print_cost(timeout_s, gpu)
    paths = replace(
        Paths(),
        runs=Path("/runs"),
        models=Path("/models"),
        raw=Path("/data/raw"),
        processed=Path("/data/processed"),
    )
    symbol = symbol or "ES"
    features_file = features_file or f"features_{symbol}.parquet"
    labels_file = labels_file or f"labels_{symbol}.parquet"
    run_dir = paths.runs / run_id
    if not (run_dir / "metrics.json").exists():
        raise SystemExit(f"no metrics.json under {run_dir} — unknown --run-id {run_id!r}")
    print(f"[meta-train] run_id={run_id} algo={algo} gpu={gpu_info.get('nvidia_smi', gpu)}")
    result = run_meta_train(
        run_id,
        paths,
        algo=algo,
        features_path=paths.processed / features_file,
        labels_path=paths.processed / labels_file,
        symbol=symbol,
        total_timesteps=total_timesteps,
        seed=seed,
        size_cap_R=size_cap_R,
    )
    modal.Volume.from_name("sbdrl-runs").commit()
    modal.Volume.from_name("sbdrl-models").commit()
    return result


@app.function(**_common(None, BASE_IMAGE, timeout=KZ_CONTROL_TIMEOUT_S))  # CPU
def kz_control(run_id: str, symbol: str = "", labels_file: str = "") -> dict:
    """W20 (ADR-0015, spec Part C-2): killzone control — inside-vs-outside SB-window arms (CPU).

    Reads /runs/<run_id>/artifacts/oos_predictions.parquet + the all-day (``kzall``,
    killzone=None) label file /data/processed/labels_<SYM>_kzall.parquet (default), joins
    them by ``event_time``, masks events by NY time of day (03-04 / 10-11 / 14-15, IANA tz),
    and computes gate-style metrics (cost sweep at the run's per-killzone realistic cost
    + day-block bootstrap CIs — the same ``--oos`` machinery as scripts/eval_gate.py)
    for acts restricted to events INSIDE vs OUTSIDE the SB windows. Writes
    /runs/<run_id>/artifacts/{oos_predictions_kz_inside.parquet,
    oos_predictions_kz_outside.parquet, kz_control_summary.json} and merges a
    ``kz_control`` section into the run's metrics.json (existing keys untouched). Tests
    whether the time constraint adds genuine edge (falsifiability) — filter-only eval on
    the frozen run (ADR-0002), no standalone trading. Gate an arm via
    ``scripts/eval_gate.py runs/<run_id>/metrics.json --profile v2 --oos
    runs/<run_id>/artifacts/oos_predictions_kz_inside.parquet``.
    """
    import sys
    from pathlib import Path

    sys.path.insert(0, "/root")
    from sbdrl.eval.kz_control import run_kz_control

    symbol = symbol or "ES"
    labels_file = labels_file or f"labels_{symbol}_kzall.parquet"
    run_dir = Path("/runs") / run_id
    if not (run_dir / "artifacts" / "oos_predictions.parquet").exists():
        raise SystemExit(
            f"no oos_predictions.parquet under {run_dir}/artifacts — run --job eval first "
            "(and train the run on the all-day kzall labels for the outside arm to be non-empty)"
        )
    labels_path = Path("/data/processed") / labels_file
    summary = run_kz_control(run_dir, labels_path)
    modal.Volume.from_name("sbdrl-runs").commit()
    return summary


@app.function(**_common(None, BASE_IMAGE, timeout=GAP930_TIMEOUT_S))  # CPU
def gap930(
    symbol: str = "",
    dataset: str = SYNCSTER_HF_REPO,
    revision: str | None = None,
    gap_years: str = "",
) -> dict:
    """W20 (ADR-0015, spec Part A/B-3/C-1): the 9:30 opening-gap claim, standalone (CPU).

    Loads the cached 1m bars for ``--symbol`` (default ES; ``--gap-years`` overrides the
    dataset's year range, default = the entry's full range, 2016-2026 for the syncster
    futures) and runs ``sbdrl.eval.gap930.run_gap930``: per NY session, open gap =
    open(first bar with NY time >= 09:30) - prior NY session's last bar close (the
    documented settlement choice), and whether the gap's 50% CE is touched by 10:00 NY.
    Reports hit-rate per "large" threshold (top-quartile |gap|; |gap| >= k*ATR(14), k in
    0.25/0.5/1.0) with Wilson 95% CIs, and writes /runs/gap930_<SYM>.json. Pure claim
    validation — NO trading, no labels, no model.
    """
    import json
    import sys
    from dataclasses import replace
    from pathlib import Path

    sys.path.insert(0, "/root")
    from sbdrl.config import Paths
    from sbdrl.data.loaders import load_cached
    from sbdrl.eval.gap930 import run_gap930

    meta = _dataset_meta(dataset, symbol)
    revision = revision or meta["revision"]
    symbol = meta["symbol"]
    yrs = (
        tuple(int(y) for y in gap_years.split(",") if y.strip())
        if gap_years.strip()
        else tuple(meta.get("years", (2016, 2026)))
    )
    paths = replace(
        Paths(),
        raw=Path("/data/raw"),
        processed=Path("/data/processed"),
        runs=Path("/runs"),
        models=Path("/models"),
    )
    df = load_cached(symbol, yrs, paths)
    if df is None:
        raise SystemExit(
            f"no cached bars for {symbol} years {yrs} under /data/processed — "
            f"run --job ingest --dataset {dataset} --symbol {symbol} first"
        )
    out = Path("/runs") / f"gap930_{symbol}.json"
    summary = run_gap930(df, symbol, out_json=out)
    summary["dataset_revision"] = f"{dataset}@{revision}"
    summary["years"] = list(yrs)
    out.write_text(json.dumps(summary, indent=2, default=str))  # include the extra fields
    modal.Volume.from_name("sbdrl-runs").commit()
    return summary


# ---- W45 SSL block (lit-dl-drl DO-NEXT #2, docs/research/w45-ssl-2026-12-19.md) ------
# Three jobs:
#   ssl-pretrain  (GPU, SSL_IMAGE) — masked-patch PatchTST-style pretraining on the FULL 1m
#                 history of the pool symbols (self-supervised, no labels); checkpoint ->
#                 /models/ssl-<tag>/encoder.pt (+ optional HF push), loss curve ->
#                 /runs/ssl_pretrain_<tag>.json
#   ssl-embed     (GPU, SSL_IMAGE) — frozen-encoder embeddings for every bar of the pool
#                 symbols (right-aligned window [t-255, t]); sidecar ->
#                 /data/processed/dl_emb_<tag>.parquet keyed by (event_time, symbol)
#   ssl-join      (CPU, BASE_IMAGE) — features-job glue: join the sidecar onto the existing
#                 pool parquet -> NEW /data/processed/features_pool_..._<out_tag>.parquet
#                 (zero-NaN asserted, pre-existing columns bit-identical) + /runs report
#
# Run:
#   modal run modal_app/app.py --job ssl-pretrain --gpu L40S --ssl-tag w45 [--push]
#   modal run modal_app/app.py --job ssl-embed --gpu L40S --ssl-tag w45
#   modal run modal_app/app.py --job ssl-join --join-pool features_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet
#   modal run modal_app/app.py --job train --exp pool-w45-x1-dl --gpu L40S --symbol POOL \
#       --dataset syncster-data/historical-market-data \
#       --features-file features_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2_dlv3.parquet \
#       --labels-file labels_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet ...


def _ssl_load_frames(symbols: list[str], dataset: str, revision: str, paths) -> dict:
    """Load the cached full-history 1m OHLCV frames per symbol (ingest on cache miss)."""
    import sys
    from dataclasses import replace

    sys.path.insert(0, "/root")
    from sbdrl.config import DataConfig
    from sbdrl.data.loaders import ingest_symbol, load_cached

    meta = _dataset_meta(dataset, "")
    years = tuple(meta.get("years", (2016, 2026)))
    frames: dict = {}
    for sym in symbols:
        df = load_cached(sym, years, paths)
        if df is None:
            print(f"[ssl] no cache for {sym} — ingesting {dataset}@{revision}")
            cfg = replace(
                DataConfig(),
                hf_base_url=_hf_base(dataset, revision),
                symbol=sym,
                years=years,
                source_format=meta["format"],
                source_file=meta.get("symbols", {}).get(sym, ""),
            )
            df = ingest_symbol(cfg, paths, years=years)
            modal.Volume.from_name("sbdrl-data").commit()
        print(f"[ssl] {sym}: {len(df):,} bars ({df.index[0]} .. {df.index[-1]})")
        frames[sym] = df
    return frames


@app.function(**_common(None, SSL_IMAGE, timeout=SSL_PRETRAIN_TIMEOUT_S))
def ssl_pretrain(
    symbols: str = SSL_DEFAULT_SYMBOLS,
    dataset: str = SYNCSTER_HF_REPO,
    revision: str | None = None,
    tag: str = SSL_DEFAULT_TAG,
    gpu: str = "L40S",
    window: int = 256,
    patch: int = 16,
    mask_ratio: float = 0.4,
    d_model: int = 64,
    n_layers: int = 4,
    n_heads: int = 4,
    epochs: int = 10,
    batch_size: int = 512,
    lr: float = 1e-3,
    stride: int = 16,
    seed: int = 42,
    push: bool = False,
    sha: str = "",
    timeout_s: int = SSL_PRETRAIN_TIMEOUT_S,
) -> dict:
    """W45: self-supervised masked-patch pretraining on the full 1m history (GPU job).

    Trains the PatchTST-style encoder (src/sbdrl/models/ssl.py) on ALL bars of the pool
    symbols — no labels, right-aligned windows only (no lookahead). Writes the checkpoint to
    /models/ssl-<tag>/encoder.pt and the loss curve + config to /runs/ssl_pretrain_<tag>.json;
    with ``push=True`` also uploads the checkpoint dir to h0d4r1/sbdrl-models@ssl-<tag>/
    (needs the sbdrl-hf-write secret mounted by the entrypoint).
    """
    import json
    import sys
    from dataclasses import replace
    from pathlib import Path

    sys.path.insert(0, "/root")
    from sbdrl.config import Paths
    from sbdrl.models import ssl as ssl_mod

    if gpu not in GPU_CHOICES:
        raise SystemExit(f"unknown --gpu {gpu!r}; choose one of {sorted(GPU_CHOICES)}")
    gpu_info = _assert_gpu_visible(gpu)
    _print_cost(timeout_s, gpu)
    meta = _dataset_meta(dataset, "")
    revision = revision or meta["revision"]
    syms = [s.strip() for s in symbols.split(",") if s.strip()]
    if not syms:
        raise SystemExit("--symbols empty")
    paths = replace(
        Paths(),
        raw=Path("/data/raw"),
        processed=Path("/data/processed"),
        runs=Path("/runs"),
        models=Path("/models"),
    )
    device = "cuda" if ssl_mod._torch().cuda.is_available() else "cpu"
    print(f"[ssl-pretrain] tag={tag} symbols={syms} device={device} gpu={gpu_info.get('nvidia_smi', gpu)}")
    frames = _ssl_load_frames(syms, dataset, revision, paths)

    model, history = ssl_mod.pretrain_ssl(
        frames,
        window=window,
        patch=patch,
        mask_ratio=mask_ratio,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        stride=stride,
        seed=seed,
        device=device,
    )
    ckpt_dir = paths.models / f"ssl-{tag}"
    ckpt_path = ckpt_dir / "encoder.pt"
    ssl_mod.save_ssl_checkpoint(
        ckpt_path,
        model,
        {
            "tag": tag,
            "symbols": syms,
            "dataset_revision": f"{dataset}@{revision}",
            "git_sha": sha,
            "window": window,
            "patch": patch,
            "mask_ratio": mask_ratio,
            "epochs": epochs,
            "loss_first": history[0]["loss"] if history else None,
            "loss_last": history[-1]["loss"] if history else None,
        },
    )
    summary = {
        "tag": tag,
        "symbols": syms,
        "n_bars": {s: int(len(f)) for s, f in frames.items()},
        "config": {
            "window": window,
            "patch": patch,
            "mask_ratio": mask_ratio,
            "d_model": d_model,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "stride": stride,
            "seed": seed,
        },
        "history": history,
        "loss_first": history[0]["loss"] if history else None,
        "loss_last": history[-1]["loss"] if history else None,
        "loss_mean_last3": (
            float(sum(h["loss"] for h in history[-3:]) / len(history[-3:])) if history else None
        ),
        "checkpoint": str(ckpt_path),
        "gpu": gpu_info,
        "dataset_revision": f"{dataset}@{revision}",
        "git_sha": sha,
    }
    (paths.runs / f"ssl_pretrain_{tag}.json").write_text(json.dumps(summary, indent=2, default=str))
    modal.Volume.from_name("sbdrl-models").commit()
    modal.Volume.from_name("sbdrl-runs").commit()
    if push:
        import os

        from huggingface_hub import HfApi

        token = os.environ.get("HF_TOKEN", "")
        if not token.startswith("hf_"):
            raise SystemExit("--push set but sbdrl-hf-write/HF_TOKEN is not mounted")
        url = HfApi(token=token).upload_folder(
            folder_path=str(ckpt_dir),
            repo_id=HF_MODEL_REPO,
            repo_type="model",
            path_in_repo=f"ssl-{tag}",
            commit_message=f"W45 SSL encoder tag {tag} (sha {sha})",
        )
        print(f"[ssl-pretrain] pushed -> {url}")
        summary["hf_url"] = url
    return summary


@app.function(**_common(None, SSL_IMAGE, timeout=SSL_EMBED_TIMEOUT_S))
def ssl_embed(
    symbols: str = SSL_DEFAULT_SYMBOLS,
    dataset: str = SYNCSTER_HF_REPO,
    revision: str | None = None,
    tag: str = SSL_DEFAULT_TAG,
    gpu: str = "L40S",
    window: int = 256,
    patch: int = 16,
    batch_size: int = 1024,
    events_only: bool = False,
    labels_file: str = "",
    sidecar: str = "",
    timeout_s: int = SSL_EMBED_TIMEOUT_S,
) -> dict:
    """W45: frozen-encoder embeddings for the pool symbols (GPU job).

    Loads /models/ssl-<tag>/encoder.pt, computes the 64-d CLS embedding of the right-aligned
    window [t-255, t] for EVERY bar of each symbol (default; ``--events-only`` restricts to
    the rows of ``--labels-file``, keyed (event_time, symbol)) and writes the sidecar parquet
    /data/processed/dl_emb_<tag>.parquet (or --sidecar). Zero-NaN asserted on the embeddings.
    """
    import json
    import sys
    import time
    from dataclasses import replace
    from pathlib import Path

    import numpy as np
    import pandas as pd

    sys.path.insert(0, "/root")
    from sbdrl.config import Paths
    from sbdrl.features.dl_ssl import DL_FEATURE_COLUMNS, sidecar_from_embeddings
    from sbdrl.models import ssl as ssl_mod

    if gpu not in GPU_CHOICES:
        raise SystemExit(f"unknown --gpu {gpu!r}; choose one of {sorted(GPU_CHOICES)}")
    gpu_info = _assert_gpu_visible(gpu)
    _print_cost(timeout_s, gpu)
    meta = _dataset_meta(dataset, "")
    revision = revision or meta["revision"]
    syms = [s.strip() for s in symbols.split(",") if s.strip()]
    paths = replace(
        Paths(),
        raw=Path("/data/raw"),
        processed=Path("/data/processed"),
        runs=Path("/runs"),
        models=Path("/models"),
    )
    device = "cuda" if ssl_mod._torch().cuda.is_available() else "cpu"
    ckpt_path = paths.models / f"ssl-{tag}" / "encoder.pt"
    if not ckpt_path.exists():
        raise SystemExit(f"missing {ckpt_path} — run --job ssl-pretrain --ssl-tag {tag} first")
    model, ckpt_meta = ssl_mod.load_ssl_model(ckpt_path, device=device)
    print(f"[ssl-embed] loaded {ckpt_path} meta={ckpt_meta} device={device}")
    frames = _ssl_load_frames(syms, dataset, revision, paths)

    t0 = time.time()
    if events_only:
        if not labels_file:
            raise SystemExit("--events-only requires --labels-file (pool labels parquet)")
        labels = pd.read_parquet(paths.processed / labels_file)
        tcol = labels.index.name or "event_time"
        events = (
            labels.reset_index()[[tcol, "symbol"]]
            .rename(columns={tcol: "event_time"})
            .set_index("event_time")
        )
        # build per-symbol event positions
        blocks_t: list = []
        blocks_s: list[str] = []
        blocks_e: list = []
        for sym, df in frames.items():
            ev = events[events["symbol"] == sym]
            pos = ssl_mod.event_end_positions(df.index, ev.index)
            emb = ssl_mod.embed_frame(
                df, model, window=window, patch=patch, end_positions=pos,
                batch_size=batch_size, device=device,
            )
            blocks_t.extend(list(ev.index))
            blocks_s.extend([sym] * len(ev))
            blocks_e.append(emb)
        emb_all = np.concatenate(blocks_e, axis=0) if blocks_e else np.zeros((0, 64), np.float32)
        sidecar_df = sidecar_from_embeddings(blocks_t, blocks_s, emb_all)
    else:
        # full bars per symbol (cheap via batching): sidecar = every bar row
        blocks: list[pd.DataFrame] = []
        for sym, df in frames.items():
            emb = ssl_mod.embed_frame(df, model, window=window, patch=patch, batch_size=batch_size, device=device)
            blocks.append(sidecar_from_embeddings(list(df.index), [sym] * len(df), emb))
            print(f"[ssl-embed] {sym}: embedded {len(df):,} bars ({time.time() - t0:.0f}s)")
        sidecar_df = pd.concat(blocks, axis=0).sort_index(kind="stable")
    out_name = sidecar or f"dl_emb_{tag}.parquet"
    out_path = paths.processed / out_name
    sidecar_df.to_parquet(out_path)
    n_rows = int(len(sidecar_df))
    finite = bool(np.isfinite(sidecar_df[list(DL_FEATURE_COLUMNS)].to_numpy(dtype=np.float32)).all())
    summary = {
        "tag": tag,
        "sidecar": str(out_path),
        "n_rows": n_rows,
        "events_only": events_only,
        "labels_file": labels_file,
        "symbols": syms,
        "window": window,
        "patch": patch,
        "finite_all": finite,
        "sec": round(time.time() - t0, 1),
        "gpu": gpu_info,
        "ckpt_meta": ckpt_meta,
        "dataset_revision": f"{dataset}@{revision}",
    }
    if not finite:
        raise SystemExit("zero-NaN policy violated: non-finite dl_emb_* in sidecar")
    (paths.runs / f"ssl_embed_{tag}.json").write_text(json.dumps(summary, indent=2, default=str))
    modal.Volume.from_name("sbdrl-data").commit()
    modal.Volume.from_name("sbdrl-runs").commit()
    return summary


@app.function(**_common(None, BASE_IMAGE, timeout=SSL_JOIN_TIMEOUT_S))  # CPU; parquet IO
def ssl_join(
    pool_features: str = "features_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet",
    sidecar: str = "",
    tag: str = SSL_DEFAULT_TAG,
    out_tag: str = "dlv3",
    out_features: str = "",
) -> dict:
    """W45 features-job glue (CPU): join the dl_ sidecar onto the EXISTING pool parquet.

    Reads /data/processed/<pool_features> + /data/processed/<sidecar or dl_emb_<tag>.parquet>,
    joins on (event_time, symbol) via :func:`sbdrl.features.dl_ssl.join_dl_sidecar`
    (one_to_one; pre-existing columns bit-identical; zero-NaN + completeness asserted) and
    writes the NEW pool parquet /data/processed/<pool stem>_<out_tag>.parquet (default
    features_pool_..._v2_dlv3.parquet) + a /runs/ssl_join_<out_tag>.json report. Train the
    X-arms on it with --features-file <that name> (the labels parquet is unchanged).
    """
    import hashlib
    import json
    import sys
    from pathlib import Path

    import numpy as np
    import pandas as pd

    sys.path.insert(0, "/root")
    from sbdrl.features.dl_ssl import DL_FEATURE_COLUMNS, join_dl_sidecar, load_sidecar

    processed = Path("/data/processed")
    runs_dir = Path("/runs")
    sidecar_name = sidecar or f"dl_emb_{tag}.parquet"
    fp = processed / pool_features
    sp = processed / sidecar_name
    if not fp.exists():
        raise SystemExit(f"missing {fp} — run --job features-pool first")
    if not sp.exists():
        raise SystemExit(f"missing {sp} — run --job ssl-embed --ssl-tag {tag} first")
    feats = pd.read_parquet(fp)
    sc = load_sidecar(sp)
    joined = join_dl_sidecar(feats, sc, require_complete=True)
    out_name = out_features or (pool_features[: -len(".parquet")] + f"_{out_tag}.parquet")
    out_path = processed / out_name
    joined.to_parquet(out_path)

    def _sha(p: Path) -> str:
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 22), b""):
                h.update(chunk)
        return h.hexdigest()

    dl_vals = joined[list(DL_FEATURE_COLUMNS)].to_numpy(dtype=np.float32)
    report = {
        "pool_features_in": pool_features,
        "sidecar_in": sidecar_name,
        "out_features": out_name,
        "n_rows": int(len(joined)),
        "n_cols_in": int(feats.shape[1]),
        "n_cols_out": int(joined.shape[1]),
        "dl_cols": list(DL_FEATURE_COLUMNS),
        "dl_finite_all": bool(np.isfinite(dl_vals).all()),
        "dl_nan": int(np.isnan(dl_vals).sum()),
        "pre_existing_cols_identical": True,  # asserted inside join_dl_sidecar
        "sha256_in": _sha(fp),
        "sha256_sidecar": _sha(sp),
    }
    if report["dl_nan"] or not report["dl_finite_all"]:
        raise SystemExit("zero-NaN policy violated after join")
    (runs_dir / f"ssl_join_{out_tag}.json").write_text(json.dumps(report, indent=2, default=str))
    modal.Volume.from_name("sbdrl-data").commit()
    modal.Volume.from_name("sbdrl-runs").commit()
    return report


def _git_sha_short() -> str:
    """Entrypoint-side git sha so cloud run_ids carry the code version (ROUND5 HIGH-3).

    Fallback is timestamp+random with a loud warning — never a silent 'nogit'.
    """
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=REPO_ROOT,
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except Exception as exc:
        import random
        import time

        fallback = f"ts{int(time.time())}r{random.randint(0, 9999):04d}"
        print(f"[run_id] WARNING: git sha unavailable ({exc!r}); using fallback {fallback!r}")
        return fallback


@app.local_entrypoint()
def main(
    job: str,
    exp: str = "gbm-baseline",
    run_id: str = "",
    gpu: str = "L40S",
    resume: bool = False,
    push: bool = False,
    labels_file: str = "",
    features_file: str = "",
    dataset: str = HF_DATASET_REPO,
    revision: str = "",
    symbol: str = "",
    train_days: int = 365,
    min_train_events: int = 30,
    val_folds: int = 5,
    matrix_size: int = 1,
    alpha_margin: float = 0.05,
    alpha_kz: str = "",  # W43: --alpha-kz passthrough, e.g. "SB_PM=0.15,SB_AM=0.10"
    min_act_rate: float = 0.10,
    adaptive_conformal: bool = False,
    min_data_in_leaf: int = 10,
    sizing: str = "none",  # W15-a3/ADR-0011 + W40: none|fixed|half_kelly|kelly_p|conf_kelly
    exit_cap: str = "none",  # W40: none|default|SB_AM=11:00,SB_PM=15:00 (train-flag passthrough)
    step_days: int = 30,  # W18: WFO step in days (passthrough)
    window: int = 30,
    variants: bool = False,
    extra_combos: str = "",  # W48: --extra-combos passthrough to --job features (SBDRL_EXTRA_COMBOS)
    years: str = "2021,2022,2023",
    timeout_s: int = TRAIN_TIMEOUT_S,
    algo: str = "ppo",
    total_timesteps: int = 20000,
    seed: int = 42,
    # NB: modal's entrypoint CLI lowercases parameter names, so this must stay
    # all-lowercase (a `size_cap_R` param arrives as `size_cap_r` and TypeErrors —
    # found when W15b jobs failed post-merge; the remote fn keeps size_cap_R).
    size_cap_r: float = 2.0,
    meta_timeout_s: int = META_TIMEOUT_S,
    arms: str = "none,same,opp",
    mindol_r: float = 2.0,
    refit_sessions: int = 5,
    max_blocks: int = 500,
    extra_drop_cols: str = "",
    cal_method: str = "isotonic",  # W27+W35+W39: --cal-method passthrough (isotonic|platt|shrink|beta|auto)
    cal_mondrian: bool = False,  # W30: --cal-mondrian passthrough (per-killzone calibrators)
    mondrian_pthresh: bool = False,  # W33: --mondrian-pthresh passthrough
    per_kz_models: bool = False,  # W35: --per-kz-models passthrough (per-killzone GBMs)
    meta_label: bool = False,  # W39: --meta-label passthrough (AFML meta-labeling act rule v2)
    act_rule: str = "threshold",  # W44: --act-rule passthrough (threshold|ev)
    ev_mult: str = "",  # W44: --ev-mult passthrough (pin the EV multiplier; empty -> tuned)
    ev_tp_r: str = "",  # W44: --ev-tp-r passthrough (payoff cap tp_r; empty -> config default)
    symbols: str = "ES,NAS100USD",  # W19 (ADR-0014): --job features-pool --symbols ES,NAS100USD[,NQ]
    label_suffix: str = "",  # W19: label-variant suffix for the pool (e.g. w45_slsweep_tpdol)
    gap_years: str = "",  # W20 (ADR-0015): --job gap930 --gap-years 2016,2017,... (default: dataset years)
    force: bool = False,  # W40: --job ingest-news --force rebuilds the processed news parquets
    # W45 SSL jobs (lit-dl-drl DO-NEXT #2; all lowercase — modal CLI lowercases params)
    ssl_tag: str = SSL_DEFAULT_TAG,  # --ssl-tag w45: checkpoint tag for ssl-pretrain/ssl-embed
    ssl_dataset: str = SYNCSTER_HF_REPO,  # --ssl-dataset: HF dataset for the ssl jobs (default: syncster futures)
    ssl_symbols: str = "",  # --ssl-symbols ES,NQ,... (empty -> SSL_DEFAULT_SYMBOLS, the 5sym pool)
    ssl_epochs: int = 10,  # --ssl-epochs pretrain epochs
    ssl_window: int = 256,  # --ssl-window embedding window bars
    ssl_stride: int = 16,  # --ssl-stride pretrain window stride (bars)
    ssl_batch: int = 512,  # --ssl-batch pretrain batch size
    ssl_timeout_s: int = SSL_PRETRAIN_TIMEOUT_S,  # --ssl-timeout-s pretrain cap (gpu job)
    ssl_events_only: bool = False,  # --ssl-events-only: embed only label-event rows
    dl_sidecar: str = "",  # --dl-sidecar sidecar parquet name (default dl_emb_<tag>.parquet)
    join_pool: str = "",  # --join-pool pool features parquet for --job ssl-join
    out_tag: str = "dlv3",  # --out-tag output suffix for --job ssl-join (v3 pool = v2 + dl_)
    # W46 news2 jobs (all lowercase — modal CLI lowercases params)
    ff_dataset: str = FF_NEWS2_REPO,  # --job ingest-news2: FF calendar dataset
    ff_revision: str = FF_NEWS2_REVISION,  # pinned FF revision
    ff_file: str = FF_NEWS2_FILE,  # calendar CSV inside the FF repo
    xoomar_dataset: str = XOOMAR_NEWS2_REPO,  # --job ingest-news2: schedule-tail dataset
    xoomar_revision: str = XOOMAR_NEWS2_REVISION,
    xoomar_file: str = XOOMAR_NEWS2_FILE,
    news2_pool: str = "",  # --job news2-join: pool features parquet to extend (default: 5sym v2)
    news2_out: str = "",  # --job news2-join: output parquet name (default: <pool>_news2.parquet)
    news2_events_file: str = NEWS2_EVENTS_PARQUET,  # processed news2 events parquet name
    hmm_regimes: int = 0,  # W46: --hmm-regimes passthrough to --job train (0=off | 2..6)
    seed_bag: int = 1,  # W46: --seed-bag passthrough to --job train (B seeds, avg cal probas)
    conformal_mode: str = "threshold",  # W47: --conformal-mode passthrough (threshold|aps|raps)
    raps_k_reg: str = "5",  # W47: --raps-k-reg passthrough to --job train (comma list)
    raps_lambda: str = "0.1",  # W47: --raps-lambda passthrough to --job train (comma list)
):
    yrs = [int(y) for y in years.split(",") if y.strip()]
    # Resolve --dataset/--symbol through HF_DATASETS (incl. parquet "symbols" entries,
    # e.g. --dataset syncster-data/historical-market-data --symbol ES -> file
    # data/futures/1m/ES.parquet, format parquet, revision pinned in the registry).
    if symbol == "POOL":
        # W19 (ADR-0014) pooled multi-symbol run: the features/labels files are the POOL
        # parquets written by --job features-pool (pass them via --features-file /
        # --labels-file, e.g. features_pool_w45_slsweep_tpdol.parquet); the dataset
        # revision still resolves via the entry's default symbol (no per-symbol file is
        # read), and --symbol POOL makes the eval job read features_label_summary_POOL.json
        # for the merged per-symbol cost model.
        meta = _dataset_meta(dataset, "")
        meta["symbol"] = "POOL"
        revision = revision or meta["revision"]
        symbol = "POOL"
        features_file = features_file or "features_pool.parquet"
        labels_file = labels_file or "labels_pool.parquet"
    else:
        meta = _dataset_meta(dataset, symbol)
        revision = revision or meta["revision"]
        symbol = meta["symbol"]
        features_file = features_file or (
            f"features_{symbol}.parquet" if symbol != "SPXUSD" else "features.parquet"
        )
        labels_file = labels_file or (
            f"labels_{symbol}.parquet" if symbol != "SPXUSD" else "labels.parquet"
        )
    if gpu not in GPU_CHOICES:
        raise SystemExit(f"unknown --gpu {gpu!r}; choose one of {sorted(GPU_CHOICES)}")
    modal_gpu = GPU_CHOICES[gpu]
    sha = _git_sha_short()
    if job == "ingest":
        print(ingest.remote(yrs, dataset, revision, symbol))
    elif job == "ingest-news":
        # W40: news.csv + ashraq headline parquet -> /data/raw + UTC parquets -> /data/processed
        print(
            ingest_news.remote(
                dataset, revision, ASHRAQ_NEWS_REPO, ASHRAQ_NEWS_REVISION, ASHRAQ_NEWS_FILE, force
            )
        )
    elif job == "ingest-news2":
        # W46: extended ForexFactory calendar + XOOMAR schedule tail -> /data/raw +
        # processed/news2_events.parquet on /data/processed (consumed by --job news2-join
        # and by build_features via load_cached_news2_events)
        print(
            ingest_news2.remote(
                ff_dataset,
                ff_revision,
                ff_file,
                xoomar_dataset,
                xoomar_revision,
                xoomar_file,
                force,
            )
        )
    elif job == "news2-join":
        # W46: join the news2_ feature group onto an existing pool features parquet (CPU)
        print(
            news2_join.remote(
                news2_pool
                or "features_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet",
                news2_out,
                news2_events_file,
            )
        )
    elif job == "eda":
        print(eda.remote())
    elif job == "features":
        print(features.remote(window, variants, symbol, dataset, revision, extra_combos))
    elif job == "features-pool":
        # W19 (ADR-0014): pooled multi-symbol features/labels + merged pool cost model (CPU)
        print(features_pool.remote(symbols, label_suffix, dataset, revision))
    elif job == "gpu-check":
        print(gpu_check.with_options(gpu=modal_gpu).remote(gpu))
    elif job == "train":
        # --gpu is really applied here (ROUND5 CRITICAL-1): with_options(gpu=...) on the
        # decorated function; the container asserts visibility and fails loudly otherwise.
        _print_cost(timeout_s, gpu)
        opts: dict = {"gpu": modal_gpu, "timeout": timeout_s}
        if push:
            # write-scoped HF token for h0d4r1/sbdrl-models; fails loudly if the secret is absent
            opts["secrets"] = [modal.Secret.from_name("sbdrl-hf-write", required_keys=["HF_TOKEN"])]
        print(
            train.with_options(**opts).remote(
                exp=exp,
                gpu=gpu,
                resume=resume,
                run_id=run_id,
                sha=sha,
                timeout_s=timeout_s,
                push=push,
                labels_file=labels_file,
                features_file=features_file,
                train_days=train_days,
                min_train_events=min_train_events,
                val_folds=val_folds,
                dataset=dataset,
                revision=revision,
                symbol=symbol,
                alpha_margin=alpha_margin,
                alpha_kz=alpha_kz,  # W43: --alpha-kz passthrough (per-killzone conformal alpha)
                min_act_rate=min_act_rate,  # W13: --min-act-rate passthrough
                adaptive_conformal=adaptive_conformal,
                min_data_in_leaf=min_data_in_leaf,
                extra_drop_cols=extra_drop_cols,  # W16 (ADR-0013): e.g. "htf_"
                sizing=sizing,  # W15-a3/ADR-0011 + W40: + kelly_p|conf_kelly
                exit_cap=exit_cap,  # W40: --exit-cap passthrough (record + labels-file check)
                step_days=step_days,  # W18
                cal_method=cal_method,  # W27+W35+W39: --cal-method passthrough
                cal_mondrian=cal_mondrian,  # W30: --cal-mondrian passthrough
                mondrian_pthresh=mondrian_pthresh,  # W33: --mondrian-pthresh passthrough
                per_kz_models=per_kz_models,  # W35: --per-kz-models passthrough
                meta_label=meta_label,  # W39: --meta-label passthrough
                act_rule=act_rule,  # W44: --act-rule passthrough (threshold|ev)
                ev_mult=ev_mult,  # W44: --ev-mult passthrough (string; "" -> tuned over the grid)
                ev_tp_r=ev_tp_r,  # W44: --ev-tp-r passthrough (string; "" -> cfg default)
                hmm_regimes=hmm_regimes,  # W46: --hmm-regimes passthrough (hmm_ regime group)
                seed_bag=seed_bag,  # W46: --seed-bag passthrough (seed-bag ensemble B)
                conformal_mode=conformal_mode,  # W47: --conformal-mode passthrough (threshold|aps|raps)
                raps_k_reg=raps_k_reg,  # W47: --raps-k-reg passthrough (comma list)
                raps_lambda=raps_lambda,  # W47: --raps-lambda passthrough (comma list)
            )
        )
    elif job == "eval":
        print(evaluate.remote(run_id, matrix_size, symbol))
    elif job == "ts-eval":
        # W15b: CPU job on an existing run's OOS confluence events (ADR-0012)
        if not run_id:
            raise SystemExit("--job ts-eval requires --run-id <id>")
        print(ts_eval.remote(run_id, symbol, features_file))
    elif job == "ts-bias":
        # W16 (ADR-0013): 1h bias frame + causal merge into features_<sym>_h1.parquet (CPU)
        print(ts_bias.remote(symbol, dataset, features_file, refit_sessions, max_blocks))
    elif job == "ts-arms":
        # W16 (ADR-0013): 3 pre-registered arms on the run's frozen OOS act rule (CPU);
        # default features file is the h1-merged frame written by --job ts-bias
        if not run_id:
            raise SystemExit("--job ts-arms requires --run-id <id>")
        print(
            ts_arms.remote(
                run_id, symbol, features_file or f"features_{symbol}_h1.parquet", arms, mindol_r
            )
        )
    elif job == "meta-train":
        # W15b: GPU meta-labeler on the run's frozen GBM signals (ADR-0002/0012); --gpu is
        # really applied via with_options like train (ROUND5 CRITICAL-1)
        if not run_id:
            raise SystemExit("--job meta-train requires --run-id <id>")
        if algo not in ("ppo", "sac"):
            raise SystemExit(f"unknown --algo {algo!r}; choose ppo|sac")
        _print_cost(meta_timeout_s, gpu)
        print(
            meta_train.with_options(gpu=modal_gpu, timeout=meta_timeout_s).remote(
                run_id=run_id,
                algo=algo,
                gpu=gpu,
                symbol=symbol,
                features_file=features_file,
                labels_file=labels_file,
                total_timesteps=total_timesteps,
                seed=seed,
                size_cap_R=size_cap_r,
                timeout_s=meta_timeout_s,
            )
        )
    elif job == "kz-control":
        # W20 (ADR-0015): killzone control — inside/outside SB-window arms of the run's
        # frozen OOS acts (CPU); default all-day labels file labels_<SYM>_kzall.parquet
        if not run_id:
            raise SystemExit("--job kz-control requires --run-id <id>")
        sym = symbol or "ES"
        print(kz_control.remote(run_id, sym, labels_file or f"labels_{sym}_kzall.parquet"))
    elif job == "gap930":
        # W20 (ADR-0015): 9:30-gap CE-by-10:00 claim validation on the cached bars (CPU)
        print(gap930.remote(symbol, dataset, revision, gap_years))
    elif job == "ssl-pretrain":
        # W45 (lit-dl-drl DO-NEXT #2): masked-patch SSL pretraining on the full 1m history
        # (GPU via with_options like train; --push mounts sbdrl-hf-write for the HF upload)
        if gpu not in GPU_CHOICES:
            raise SystemExit(f"unknown --gpu {gpu!r}")
        _print_cost(ssl_timeout_s, gpu)
        opts: dict = {"gpu": GPU_CHOICES[gpu], "timeout": ssl_timeout_s}
        if push:
            opts["secrets"] = [modal.Secret.from_name("sbdrl-hf-write", required_keys=["HF_TOKEN"])]
        print(
            ssl_pretrain.with_options(**opts).remote(
                symbols=ssl_symbols or SSL_DEFAULT_SYMBOLS,
                dataset=ssl_dataset,
                revision="",  # resolved inside from --ssl-dataset meta
                tag=ssl_tag,
                gpu=gpu,
                window=ssl_window,
                patch=16,
                mask_ratio=0.4,
                d_model=64,
                n_layers=4,
                n_heads=4,
                epochs=ssl_epochs,
                batch_size=ssl_batch,
                lr=1e-3,
                stride=ssl_stride,
                seed=42,
                push=push,
                sha=sha,
                timeout_s=ssl_timeout_s,
            )
        )
    elif job == "ssl-embed":
        # W45: frozen-encoder embeddings -> sidecar parquet (GPU via with_options)
        if gpu not in GPU_CHOICES:
            raise SystemExit(f"unknown --gpu {gpu!r}")
        _print_cost(SSL_EMBED_TIMEOUT_S, gpu)
        print(
            ssl_embed.with_options(gpu=GPU_CHOICES[gpu], timeout=SSL_EMBED_TIMEOUT_S).remote(
                symbols=ssl_symbols or SSL_DEFAULT_SYMBOLS,
                dataset=ssl_dataset,
                revision="",  # resolved inside from --ssl-dataset meta
                tag=ssl_tag,
                gpu=gpu,
                window=ssl_window,
                patch=16,
                batch_size=max(ssl_batch, 1024),
                events_only=ssl_events_only,
                labels_file=labels_file or "labels_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet",
                sidecar=dl_sidecar,
                timeout_s=SSL_EMBED_TIMEOUT_S,
            )
        )
    elif job == "ssl-join":
        # W45: features-job glue — join the dl_ sidecar onto the existing pool parquet (CPU)
        print(
            ssl_join.remote(
                pool_features=join_pool
                or "features_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet",
                sidecar=dl_sidecar,
                tag=ssl_tag,
                out_tag=out_tag,
            )
        )
    else:
        raise SystemExit(
            f"unknown job {job!r} "
            "(ingest|ingest-news|ingest-news2|news2-join|eda|features|features-pool|gpu-check|"
            "train|eval|ts-eval|ts-bias|ts-arms|meta-train|kz-control|gap930|"
            "ssl-pretrain|ssl-embed|ssl-join)"
        )


# ---- ingest-news2 / news2-join job block (W46: extended macro calendar -> news2_ group)
# Ehsanrs2/Forex_Factory_Calendar (MIT, pinned rev) carries intraday times (explicit UTC
# offsets) + impact + actual/forecast/previous 2007 -> 2025-04; XOOMAR (US public domain)
# fills the schedule-only tail to 2028. USD high/medium events only. Downloads land in
# /data/raw; the UTC processed parquet /data/processed/news2_events.parquet is consumed by
# --job news2-join and by build_features via sbdrl.data.news.load_cached_news2_events.
# Run:  modal run modal_app/app.py --job ingest-news2 [--force]
#       modal run modal_app/app.py --job news2-join [--news2-pool features_pool_..._v2.parquet]


@app.function(**_common(None, BASE_IMAGE, timeout=1800))  # CPU, IO-bound (68 MB CSV)
def ingest_news2(
    ff_dataset: str = FF_NEWS2_REPO,
    ff_revision: str = FF_NEWS2_REVISION,
    ff_file: str = FF_NEWS2_FILE,
    xoomar_dataset: str = XOOMAR_NEWS2_REPO,
    xoomar_revision: str = XOOMAR_NEWS2_REVISION,
    xoomar_file: str = XOOMAR_NEWS2_FILE,
    force: bool = False,
) -> dict:
    """W46: download the FF calendar CSV + XOOMAR tail CSV to /data/raw and write the UTC
    processed ``/data/processed/news2_events.parquet`` (index ``event_time_utc``; columns
    ``event, currency, impact, event_type, fomc_statement, actual, consensus, forecast,
    previous, surprise_rel, surprise_z, surprise, source``). IDEMPOTENT — an existing
    non-empty output is kept unless ``force=True``."""
    import sys
    from dataclasses import replace
    from pathlib import Path

    sys.path.insert(0, "/root")
    from sbdrl.config import DataConfig, Paths
    from sbdrl.data.news import ingest_news2_files

    paths = replace(
        Paths(),
        raw=Path("/data/raw"),
        processed=Path("/data/processed"),
        runs=Path("/runs"),
        models=Path("/models"),
    )
    summary = ingest_news2_files(
        DataConfig(),
        paths,
        ff_dataset=ff_dataset,
        ff_revision=ff_revision,
        ff_file=ff_file,
        xoomar_dataset=xoomar_dataset,
        xoomar_revision=xoomar_revision,
        xoomar_file=xoomar_file,
        force=force,
    )
    summary["ff_dataset_revision"] = f"{ff_dataset}@{ff_revision}"
    summary["xoomar_dataset_revision"] = f"{xoomar_dataset}@{xoomar_revision}"
    modal.Volume.from_name("sbdrl-data").commit()
    return summary


@app.function(**_common(None, BASE_IMAGE, timeout=1800))  # CPU; pool join, no retrain
def news2_join(
    pool_features: str = "features_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet",
    out_name: str = "",
    events_file: str = NEWS2_EVENTS_PARQUET,
) -> dict:
    """W46: join the ``news2_`` feature group onto an existing pool features parquet.

    Reads ``/data/processed/<pool_features>`` + ``/data/processed/<events_file>``, computes
    the causal news2_ columns per symbol block (positional — the pooled index has duplicate
    timestamps across symbols), asserts the new columns are present and finite (no NaN),
    and writes ``/data/processed/<out_name>`` (default ``<pool_features>`` with
    ``.parquet`` -> ``_news2.parquet``). Train the N1/N2 arms on the joined parquet with
    ``--features-file <out_name>``; ablate the group with ``--extra-drop-cols news2_``.
    """
    import sys
    from pathlib import Path

    import numpy as np
    import pandas as pd

    sys.path.insert(0, "/root")
    from sbdrl.features.news2 import NEWS2_FEATURE_COLUMNS, add_news2_features_to_pool

    processed = Path("/data/processed")
    pf = processed / pool_features
    if not pf.exists():
        raise SystemExit(f"missing {pf} — pass --news2-pool <existing pool parquet>")
    ev_path = processed / events_file
    if not ev_path.exists():
        raise SystemExit(f"missing {ev_path} — run --job ingest-news2 first")
    pool = pd.read_parquet(pf)
    events = pd.read_parquet(ev_path)
    out = add_news2_features_to_pool(pool, events)
    missing = [c for c in NEWS2_FEATURE_COLUMNS if c not in out.columns]
    if missing:
        raise SystemExit(f"news2_ columns missing after join: {missing}")
    bad = {}
    for c in NEWS2_FEATURE_COLUMNS:
        arr = out[c].to_numpy(dtype="float64")
        nbad = int((~np.isfinite(arr)).sum())
        if nbad:
            first = int(np.flatnonzero(~np.isfinite(arr))[0])
            bad[c] = {"n_nonfinite": nbad, "first_row": first,
                      "first_ts": str(out.index[first]), "first_sym": str(out.iloc[first]["symbol"])}
    if bad:
        raise SystemExit(f"news2_ columns contain NaN/inf after join — refusing to write: {bad}")
    if not isinstance(pool.index, pd.DatetimeIndex) or str(pool.index.tz) != "UTC":
        raise SystemExit(f"pool index not UTC DatetimeIndex: {pool.index.dtype} {pool.index.tz}")
    out_name = out_name or pool_features.replace(".parquet", "_news2.parquet")
    out_path = processed / out_name
    out.to_parquet(out_path)
    summary = {
        "pool_features": pool_features,
        "out_features": out_name,
        "out_path": str(out_path),
        "rows": int(len(out)),
        "cols_before": int(pool.shape[1]),
        "cols_after": int(out.shape[1]),
        "news2_cols": list(NEWS2_FEATURE_COLUMNS),
        "news2_finite": True,
        "events_rows": int(len(events)),
        "events_span": [str(events.index.min()), str(events.index.max())],
    }
    modal.Volume.from_name("sbdrl-data").commit()
    return summary
