# Council Review 2026-03-30 — Infra / CI / Modal / cost guardrails

- **Reviewer:** infra-ci-modal council reviewer
- **Scope:** dev-vs-cloud setup, CI (`pr.yml`, `gpu-smoke.yml`), hooks, secret handling, Modal
  ephemeral + checkpoint/resume pattern, cost guardrails, readiness for week-4/6 GPU runs.
- **Branch/PR:** `feat/groundwork-v2`, PR #1, CI green. **Date:** 2026-03-30.
- **Evidence:** repo files cited as `file:line`; 2026 web evidence noted inline where used.

## Verdict

**Conditionally sound — do NOT start heavy week-4/6 GPU runs yet.** The pit-of-success
skeleton is genuinely good (ephemeral `modal run` + Volumes, protected-main hooks, pre-commit
binary/gitleaks gates, ADR enforcement, fork-safe CI), but I found **two critical correctness
bugs** that make the current Modal path unsafe for exactly the long GPU runs you are planning:

1. **`--gpu` is silently ignored** — GPU runs (and the CI GPU smoke) execute on CPU while
   appearing to succeed (`modal_app/app.py:199-201,268`).
2. **Checkpoint/resume is not actually implemented, and volume writes are only committed at
   function exit** — a timeout-killed run loses its checkpoints, and `--resume` would
   re-run from scratch and duplicate `metrics.jsonl` rows (`modal_app/app.py:233-234`,
   `src/sbdrl/train.py:103-105,182-190`, `src/sbdrl/models/checkpoint.py:20-37`).

Plus a set of high/medium issues: `nogit` run_ids on Modal, a "pinned revision" claim that is
not enforced, three different secret names across docs/code, a stubbed eval gate, a stale
gitleaks pin with an over-broad allowlist, and a gpu-smoke workflow that contradicts its own
docs. Details and fixes below.

## What is solid (keep as-is)

- **Ephemeral pattern is correct**: `modal run` functions that write to Volumes and exit, no
  `modal deploy` of GPU apps (`docs/sops.md:24-27`, ADR-0004, `modal_app/app.py` docstring).
  Pay-only-while-running is the right cost model.
- **Volume layout** `/data`→`sbdrl-data`, `/runs`→`sbdrl-runs`, `/models`→`sbdrl-models`,
  HF cache volume (`modal_app/app.py:78-82`) — right idea; see commit-timing fix below.
- **`timeout` on every function** (`app.py:99,122,163,199,238`) — the real cost cap; keep, and
  treat it as the budget (see cost table below).
- **Hooks/gates**: `.githooks/pre-push` protected-branch guard with explicit escape hatch;
  `scripts/install_hooks.sh`; pre-commit ruff + large-file + model-binary rejection +
  gitleaks (`.pre-commit-config.yaml`); `scripts/check_adrs.sh` numbering/frontmatter/index
  checks; conventional-title gate; CODEOWNERS on `/.github/`, `/modal_app/`, `/docs/adrs/`.
- **Fork-safe CI**: secrets never in `if:` (moved to env + bash guard, commit 220c6df);
  `model-eval-gate` skips when `HF_TOKEN` unset (`pr.yml:73-88`).
- **Root-anchored ignores** `/data/ /runs/ /models/` (commit f86572f) so `src/sbdrl/{data,models}`
  stay tracked — fixed correctly.

## Findings (severity-ordered)

### CRITICAL-1 — `--gpu` is accepted but never applied; `GPU_CHOICES` is dead code
`modal_app/app.py:27-34` defines `GPU_CHOICES`, but `train` is decorated with
`_common(None, TRAIN_IMAGE, timeout=6*3600)` (line 199) — GPU hardcoded to `None` — and the
`gpu` argument is passed into the function body (line 201) where it is never used;
`main()` calls `train.remote(exp, gpu, resume, run_id)` (line 268). Result: `--gpu L40S/H100/T4`
**silently runs on CPU**. The GPU smoke in CI (`gpu-smoke.yml:24`) would go green while proving
nothing about GPU wiring, and week-4/6 "GPU" runs would be billed as CPU and run ~10-50x
slower than planned — inside a 6h timeout, so they would die mid-run (see CRITICAL-2).
*Fix (2026-verified API):* in `main()`, do
`train.with_options(gpu=GPU_CHOICES.get(gpu) or gpu).remote(exp, resume=resume, run_id=run_id)`
(`Function.with_options(gpu=...)` is the documented dynamic-config mechanism), and validate
`gpu` against `GPU_CHOICES` with a hard error on unknown values. Inside the container, assert
the GPU is visible (e.g. `nvidia-smi`/`torch.cuda.device_count()`) and log it into
`metrics.jsonl` so a silent CPU fallback is detectable after the fact.

### CRITICAL-2 — checkpoint/resume is a no-op, and checkpoints are lost on timeout anyway
- `train_advisor(resume=True)` never calls `load_checkpoint` (`src/sbdrl/train.py:103-105` just
  reuses `run_id`; `src/sbdrl/models/checkpoint.py:31-37` `load_checkpoint` has **zero callers**).
  The saved state is `{"exp","fold","n_folds","models": len(models)}` (`train.py:183-190`) —
  no fitted models, no OOS arrays, no fold rows — so even if it were loaded, it could not
  continue. `--resume` today = rerun from scratch into the same `run_id`, and
  `append_metrics` (`checkpoint.py:40-47`) appends duplicate fold rows to `metrics.jsonl`.
- Volume commits happen **only at function exit** (`app.py:233-234`); per-fold
  `save_checkpoint`/`append_metrics` writes are never committed. Modal semantics (docs, checked
  2026-03): uncommitted Volume writes are lost if the container is killed — a `timeout` kill
  discards everything since the last commit (only a final-commit grace window applies, and a
  hard kill loses it). So the documented "owner rule 2026-03-30" (`docs/sops.md:44-53`) does not
  survive the exact scenario it exists for.
- `checkpoint_path` is keyed by `exp` only (`checkpoint.py:11-12`) → two concurrent runs with
  the same `exp` clobber `/models/<exp>/checkpoint_latest.pkl` (Volumes are last-write-wins,
  no locking).
*Fix:* (a) in the per-fold loop, after `save_checkpoint`/`append_metrics`, call
`modal.Volume.from_name("sbdrl-models").commit()` / `("sbdrl-runs").commit()` (pass the volume
handles into `train_advisor` or commit via a small callback); (b) make the checkpoint state real:
`{"run_id", "fold", "models": models, "oos_proba", "oos_true", "fold_rows", "feature_cols"}`
keyed by `run_id` (`/models/<run_id>/checkpoint_latest.pkl`), loaded on `--resume` to skip
completed folds and append only new metrics (dedupe `metrics.jsonl` by `fold` on read);
(c) for week-4/6 heavy fits, checkpoint inside the estimator loop (LightGBM callback every N
trees), not just per fold.

### HIGH-3 — every Modal run gets `run_id` with `nogit` (no code version in the id)
`git_sha_short()` falls back to `"nogit"` (`src/sbdrl/models/registry.py:19-23`), and the
Modal image ships only `src/` (`app.py:71`, no `.git`, and `git` may not even exist in
`debian_slim`). So every cloud run_id is `<exp>-nogit-<ts>` — the sops convention
`<exp>-<git_sha_short>-<ts>` (`docs/sops.md:56-60`, `config.py:84`) is silently broken on Modal,
which breaks run↔code reproducibility and the ADR-0006 model-card "git sha" field.
*Fix:* the `local_entrypoint` runs on your machine where git exists — compute the sha in
`main()` (`git rev-parse --short HEAD`), pass it as a `--sha` arg, and have `new_run_id` accept
a sha override (keep `nogit` only as last resort). Optionally bake `SBDRL_GIT_SHA` into the image
env at build time.

### HIGH-4 — "HF pinned by revision" is not enforced; CI validates `main` HEAD
`docs/ci-cd.md:16` and `scripts/validate_data.py:1` claim the dataset is pinned by revision,
and `evals/baseline.json:3` records `dataset_revision: h0d4r1/SPX@283f84cf…`, but
`HF_BASE_URL` is `…/resolve/main/` (`src/sbdrl/config.py:19`) and `validate_data.py:18`
downloads from it. Dataset drift on `main` would pass CI and invalidate the baseline comparison.
*Fix:* add `HF_REVISION` to `config.py`, build the URL as `resolve/<HF_REVISION>/`, have
`validate_data.py` assert the file at the pinned revision (and that `evals/baseline.json`'s
`dataset_revision` matches), and bump the revision deliberately via PR when the dataset changes.

### HIGH-5 — secret names are inconsistent across code/docs; no write token for model push
Code mounts `modal.Secret.from_name("acaicia-llm-secrets")` (`app.py:85-87`), but ADR-0004:14
says `hf-token`, `docs/sops.md:35-37,66-67` and `AGENTS.md:93-95` say `hf-token` (and
`acaicia-llm-secrets`), `scripts/setup_secrets.sh:11` prints `modal secret create hf-token …`,
while CI uses `MODAL_TOKEN_ID`/`MODAL_TOKEN_SECRET` (`gpu-smoke.yml:13-14`,
`setup_secrets.sh:9-10`) but `docs/sops.md:66` and `docs/ci-cd.md:31` say `MODAL_TOKEN`.
`acaicia-llm-secrets` also looks like a secret shared from another project — verify it contains
only `HF_TOKEN` and nothing else. Critically, `push_model_to_hf` (`registry.py:60-76`) has **no
caller** (no `sbdrl push` CLI, no Modal `push` job), and the documented dedicated write token
(`hf-token`) is referenced by no code — so the push to `h0d4r1/sbdrl-models` will use whatever
`HF_TOKEN` sits in `acaicia-llm-secrets`, which may be read-only.
*Fix:* pick one name per secret and align all docs: project-owned `sbdrl-secrets` (read) +
`sbdrl-hf-write` (write-scoped token for `h0d4r1/sbdrl-models`); GitHub CI secrets
`HF_TOKEN`, `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET` (fix `sops.md:66`, `ci-cd.md:31`, `AGENTS.md:95`
to say `MODAL_TOKEN_ID`/`MODAL_TOKEN_SECRET`). Add a `push` Modal job / `sbdrl push-model
--run-id` command that bundles `/models/<run_id>` + `metrics.json` + generated model card and
calls `push_model_to_hf` with the write secret; record `name@vX.Y.Z` in `docs/models.md` +
`docs/changes.md` (ADR-0006). Fail loudly at startup if the secret is missing (Modal's
`Secret.from_name` error is obscure otherwise).

### MEDIUM-6 — `gpu-smoke.yml` contradicts its docs and is not "tiny"
`docs/ci-cd.md:20-21` says the smoke is `workflow_dispatch` + label `gpu`; the workflow actually
triggers on **every PR touching `modal_app/**`** plus dispatch (`gpu-smoke.yml:5-9`) — unlabeled
GPU(?) runs on every infra PR = surprise cost and noise. It runs the **full** `train` job
(`gpu-smoke.yml:24`, 6h-timeout full WFO over all years, not a tiny slice), with no `run_id`,
depending on `/data` already containing `features.parquet` on the Volume (fresh workspace →
crash), secrets at job level (move to step), and — per CRITICAL-1 — `--gpu T4` currently
no-ops.
*Fix:* gate with
`if: github.event_name == 'workflow_dispatch' || github.event.label.name == 'gpu'`, add a
`--max-events`/years cap (e.g. `--years 2023` + first N events) and short timeout for the
smoke, pass an explicit `run_id`, assert GPU visibility inside the container, and keep the
fork guard.

### MEDIUM-7 — the "model-eval gate" and Modal `eval` are stubs
`scripts/eval_gate.py:15-26` only prints the baseline and `return 0` — the gate advertised in
`docs/ci-cd.md:17` ("fail if worse than `evals/baseline.json`") never fails; `evaluate` in
`modal_app/app.py:238-247` is a TODO scaffold; `sbdrl eval` (`src/sbdrl/cli.py:131-134`) just
prints a pointer. CI is green partly because these gates are hollow.
*Fix:* before week 4, implement eval-on-pinned-slice in `eval_gate.py` (reuse
`train.load_event_dataset` + `eval/metrics` on the pinned dataset revision; compare PR-AUC/
Brier/DSR vs `evals/baseline.json` with a tolerance), and implement the Modal `eval` job so
`--job eval --run-id` recomputes `metrics.json` from `/runs/<run_id>`.

### MEDIUM-8 — gitleaks: stale pin, unverified download, over-broad allowlist
- `.github/workflows/pr.yml:33` pipes `curl -sL …v8.18.4… | tar xz` with **no checksum/signature
  verification** — a compromised CDN answer executes in CI. Pin is v8.18.4 (2024); as of
  2026-03-21 the current release is **v8.30.1**. Same pin in `.pre-commit-config.yaml:17-19`.
  *Fix:* bump both to v8.30.x (or use the official gitleaks GitHub Action), and verify the
  tarball sha256 before extracting.
- `.gitleaks.toml:5-9` allowlists **all of `docs/` and `tests/`** by path — any real token pasted
  into a doc or test file is silently ignored (this is presumably why `docs/` is allowlisted: the
  generic rule fires on doc examples). *Fix:* narrow to specific fixture files
  (e.g. `tests/fixtures/.*`, `docs/adrs/000[0-9]-.*\.md`) or allowlist by regex on placeholder
  values (`hf_XXXX…`), and add rules for `ghp_`/`gho_`, Slack `xox…`, AWS `AKIA…`, plus an
  entropy-based generic rule.

### MEDIUM-9 — local gate bundle diverges from CI
`scripts/check_gates.sh:7` runs `ruff format --check … || true` — format failures pass locally
but fail CI (`pr.yml:40`). *Fix:* drop the `|| true` so "ALL GATES PASSED" means the same
thing everywhere.

### LOW/MEDIUM-10 — Modal image build gotchas
- `add_local_dir("./src", "/root/src")` (`app.py:71`) is **CWD-relative**: `modal run` from any
  directory other than the repo root builds a broken/empty image. *Fix:* resolve against
  `Path(__file__).parent.parent / "src"`.
- `HF_HUB_ENABLE_HF_TRANSFER=1` (`app.py:70`) but `hf_transfer` is not in `CORE_PIPS`
  (`app.py:38-47`): with `huggingface_hub` ≥1.x the flag is a silent no-op (hf_transfer
  deprecated in favor of hf-xet); with 0.2x–0.3x it raised — and the pin is unpinned
  (`huggingface_hub>=0.24`), so behavior depends on build date. Downloads actually go through
  `requests` (`loaders.py:37-54`), so the flag does nothing useful. *Fix:* drop the env var (or
  install `hf-xet` and rely on it), and pin image deps.
- Image pip lists use unpinned `>=` ranges (`app.py:38-59`) → images are not reproducible across
  rebuilds, and there are now **three** dependency lists to keep in sync (pyproject
  `dependencies`, `requirements*.txt`, `CORE_PIPS`/`TRAIN_PIPS`). *Fix:* generate the Modal
  image from a locked `requirements-modal.txt` (pip-compile/uv with hashes).
- `MODAL_TIMEOUT_S` in `config.py:108` is unused — `app.py` hardcodes timeouts; pick one source.
- Local `.venv` is Python 3.14 (`AGENTS.md:86`, `__pycache__ …cpython-314`) while CI and Modal
  images are 3.12 — you already got bitten once (commit 6b51540, "CI pandas 3.x"). *Fix:*
  commit `.python-version` = 3.12 (it's currently gitignored) so local == CI == Modal.

### LOW-11 — stale GPU price table (cost guardrails use wrong numbers)
`sops.md:39` and `app.py:26` list T4 $0.60, A10G $1.20, L40S $1.50, A100-40GB $2.40,
H100 $3.60/h. Early-2026 official per-second rates work out to roughly **T4 $0.54, A10G ~$1.00,
L40S ~$1.99, A100-40GB $2.19, H100 ~$4.29 /h** (modal.com/pricing, checked 2026-03). L40S is
still the best value per FLOP for GBM-adjacent work but the absolute numbers are ~30-40%
off, so a 6h-timeout H100 run caps at ~$26, not $21.6. *Fix:* refresh the table, and have the
entrypoint print `estimated max cost = timeout × GPU $/h` before launching (timeout is
your only hard budget cap — Modal has no per-function spend limit), e.g. via a
`GPU_PRICE_USD_HR` dict next to `GPU_CHOICES`.

### LOW-12 — workflow hardening
- No top-level `permissions:` in `pr.yml`/`gpu-smoke.yml` — add `permissions: contents: read`
  (GITHUB_TOKEN least privilege).
- `pr.yml:4-8` triggers `push` only on listed branch globs; pushes to any other branch get no
  CI (PRs from them still do) — acceptable, but document it.
- The pre-push hook is client-side only; verify **GitHub branch protection on `main`** (required
  status checks = the `pr.yml` jobs, CODEOWNERS already set) — the hook + `ALLOW_MAIN_PUSH=1`
  escape is not a server-side control.
- Volume guardrail "<50k files, last-write-wins" (`sops.md:71-73`) is documented but not
  enforced — add a pre-run check (count files under `/runs` for the exp) or a CI lint; re-check
  the current $/GiB-mo for `sbdrl-*` volumes.

## MLflow decision (asked explicitly)
ADR-0006 leaves MLflow "optional, self-hosted". Recommendation: **decide now — do not adopt
self-hosted MLflow in v1.** You already have run dirs + `metrics.jsonl` + config.json on the
`sbdrl-runs` Volume, a HF model registry with model cards (`registry.py:60-76`, ADR-0006), and
CI gates. A self-hosted MLflow server adds an ops surface for no v1 benefit. Record the decision
as a one-line ADR (or amend ADR-0006): "experiment tracking = run dirs on Volume + HF Hub;
MLflow stays in `requirements-ml.txt` as a sandbox only; revisit if the team grows >2"
(mirroring the W&B clause). This also keeps `.gitignore`'s `mlruns/` unambiguous.

## Checklist before heavy week-4/6 GPU runs

1. Fix `--gpu` plumbing (`with_options(gpu=…)`) + in-container GPU assertion logged to
   `metrics.jsonl` (`app.py:199,268`). **Blocker.**
2. Make checkpoint/resume real and commit volumes per checkpoint (fold-keyed by `run_id`,
   state includes models/OOS arrays, dedupe `metrics.jsonl`) (`train.py:103-190`,
   `checkpoint.py`, `app.py:233-234`). **Blocker for any run > timeout.**
3. Pass git sha from the local entrypoint so Modal run_ids are real (`registry.py:19-33`,
   `app.py:251-272`).
4. Pin the HF dataset revision in code and CI (`config.py:19`, `validate_data.py:18`,
   `evals/baseline.json:3`).
5. Consolidate secrets: `sbdrl-secrets` (read) / `sbdrl-hf-write` (push), align
   ADR-0004/sops/ci-cd/AGENTS/setup_secrets; add a `push` job that publishes
   `h0d4r1/sbdrl-models/<name>@vX.Y.Z` with a model card (`registry.py:60-76`).
6. Fix `gpu-smoke.yml` (label-gate, tiny slice, run_id, step-level secrets, GPU assert) and
   implement the real eval gate + Modal `eval` job.
7. gitleaks v8.30.x + sha256-verified install + narrowed allowlist; add `permissions:
   contents: read` to workflows.
8. Remove `|| true` in `check_gates.sh:7`; commit `.python-version`=3.12; refresh the GPU
   price table and print max-cost estimate per run; lock Modal image deps
   (`requirements-modal.txt`); fix `add_local_dir` CWD-relative path; drop or fix
   `HF_HUB_ENABLE_HF_TRANSFER`.
9. Record the MLflow = no decision (ADR-0006 amendment).

## Summary of concrete recommendations (pointer index)

| # | Fix | Pointer |
|---|-----|---------|
| 1 | `--gpu` actually applied + asserted | `modal_app/app.py:27-34,199-201,268` |
| 2 | commit Volumes per checkpoint; real resume state keyed by run_id | `modal_app/app.py:233-234`; `src/sbdrl/train.py:103-105,182-190`; `src/sbdrl/models/checkpoint.py:11-47` |
| 3 | real git sha in Modal run_ids | `src/sbdrl/models/registry.py:19-33`; `modal_app/app.py:71,251-272` |
| 4 | pin HF dataset revision | `src/sbdrl/config.py:19`; `scripts/validate_data.py:18`; `evals/baseline.json:3` |
| 5 | one secret name each; write token + `push` job for `h0d4r1/sbdrl-models` | `modal_app/app.py:85-87`; `docs/adrs/0004…:14`; `docs/sops.md:35-37,66-67`; `docs/ci-cd.md:31-32`; `AGENTS.md:91-95`; `scripts/setup_secrets.sh:9-11`; `src/sbdrl/models/registry.py:60-76` |
| 6 | label-gate gpu-smoke; tiny slice; step-level secrets | `.github/workflows/gpu-smoke.yml:5-24` vs `docs/ci-cd.md:20-21` |
| 7 | implement eval gate + Modal eval | `scripts/eval_gate.py:15-26`; `modal_app/app.py:238-247`; `src/sbdrl/cli.py:131-134` |
| 8 | gitleaks v8.30.x + verified download + narrow allowlist | `pr.yml:31-34`; `.pre-commit-config.yaml:17-19`; `.gitleaks.toml:5-9` |
| 9 | local gates == CI gates | `scripts/check_gates.sh:7` |
| 10 | image build: absolute `src` path, locked deps, hf_transfer flag, timeout source | `modal_app/app.py:38-71`; `src/sbdrl/config.py:108` |
| 11 | refresh GPU prices; print max-cost per run | `docs/sops.md:39`; `modal_app/app.py:26` |
| 12 | `permissions: contents: read`; verify server-side branch protection; `.python-version` | `pr.yml`, `gpu-smoke.yml`; `.githooks/pre-push`; `.gitignore` |
