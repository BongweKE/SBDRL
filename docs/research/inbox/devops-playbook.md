# SBDRL DevOps / CI/CD / ADR / Docs Playbook

**Date:** 2026-03-30 · **Author:** research subagent · **Target repo:** `BongweKE/SBDRL` (public, single `main` branch today, no `.github/`, no hooks, no root `requirements.txt`)

**Sources studied:**
- `/home/pro-g/ProG/hodaripay` (YucanPay — fintech, Dart/Flutter + Dart Frog + Neon + Railway + Cloudflare)
- `/home/pro-g/ProG/acAIcia` (ML RAG research assistant — Python FastAPI + React + Supabase + Railway, Modal legacy; has an **eval gate**)
- Skills: `hodaripay-adr`, `hodaripay-fintech-cicd`, `hodaripay-docs-workflow` (`/home/pro-g/.agents/skills/…/SKILL.md`)

**Tagging convention used below:** `[UNIVERSAL]` = applies to any repo · `[FINTECH]` = money-movement/regulatory only, skip or soften for SBDRL · `[ML]` = ML-repo-specific addition from acAIcia/SBDRL context.

---

## 0. SBDRL current state (what we're adapting onto)

- Git: single branch `main`, remote `git@github.com:BongweKE/SBDRL.git` (public → **branch protection/rulesets ARE available**, unlike hodaripay's private free plan). Commit history is informal (`v19`, `Version14`).
- Code: loose top-level scripts (`SBDRL.py`, `SBDRL_Colab.py`, `FuzzyDRL.py`, `optimized_sbdrl.py`, `working _version_FDDR_SB.py`) + `ict_project/` (FastAPI backend `ict_project/backend/main.py` lazy-loading SB3 `RecurrentPPO`/`A2C` models from `./models/`, Streamlit frontend `ict_project/frontend/app.py`, both with their own `requirements.txt` + Dockerfile).
- Data/models I/O: datasets pulled from Hugging Face at runtime — `SBDRL_Colab.py:136-142,271-272,436` (`HF_BASE_URL = https://huggingface.co/datasets/h0d4r1/SPX/...`, `news.csv`); model artifacts via `google-cloud-storage` (`ict_project/backend/requirements.txt`). → CI secrets needed: **`HF_TOKEN`** (private dataset/model pulls/uploads), **`MODAL_TOKEN`** (if GPU jobs run on Modal, cf. acAIcia `eval_runner.py` which uses `modal.Secret.from_name(...)` + an HF cache `modal.Volume`), GCS service-account JSON for model artifacts.
- No CI, no docs dir, no ADR dir, generic Python `.gitignore`. Everything below is net-new.

---

## 1. Repo layout (target)

Adapted from hodaripay `AGENTS.md:55-66` ("Repo layout") and acAIcia `CONTRIBUTING.md:56-66` ("Where things live"):

```
SBDRL/
├── src/sbdrl/            # or keep top-level scripts → move into package later [ML]
│   ├── data/             # dataset loading (HF dataset pinned by revision), feature engineering
│   ├── env/              # gymnasium trading env (session labels etc., SBDRL.py:24-33)
│   ├── models/           # agent definitions (A2C/PPO/RecurrentPPO/FuzzyDRL)
│   └── train.py / eval.py / backtest.py   # CLI entrypoints (argparse, seeds, --out)
├── ict_project/          # existing serving app: backend/ (FastAPI) + frontend/ (Streamlit)
├── notebooks/            # New_SB.ipynb etc. — experiments, not production
├── data/validation/      # data-validation suites + expected schemas [ML]
├── evals/                # eval datasets (golden set), eval runner, baseline metrics JSON [ML]
├── models/artifacts/     # versioned model checkpoints (or HF Hub / GCS — see §8)
├── docs/
│   ├── architecture.md  # system + agent design
│   ├── models.md         # model cards: architecture, data, metrics, training seed [ML]
│   ├── data.md           # dataset versions, sources (HF dataset @ revision), preprocessing [ML]
│   ├── api.md            # ict_project backend endpoints
│   ├── evaluation.md     # how to run evals, thresholds, baseline [ML]
│   ├── ci-cd.md          # pipeline runbook (this playbook, operationalized)
│   ├── adrs/             # ADRs — see §5 (acAIcia naming) or docs/decisions/ (hodaripay)
│   └── changes.md        # changelog / release log (hodaripay docs/changes.md pattern)
├── scripts/
│   ├── check-gates.sh    # local mirror of pr.yml
│   ├── check-adrs.sh
│   ├── install-hooks.sh
│   └── setup-github-secrets.sh
├── .githooks/pre-push    # blocks direct push to protected branches
├── .github/
│   ├── workflows/        # pr.yml, deploy-staging.yml, promote.yml, main-guard.yml, branch-hygiene.yml, eval-gate.yml, release-model.yml [ML], backup.yml (optional)
│   ├── CODEOWNERS
│   ├── pull_request_template.md
│   ├── ISSUE_TEMPLATE/   # bug / feature / task + config.yml
│   └── dependabot.yml
├── tests/                # pytest; pytest.ini (acAIcia pytest.ini:1-8)
├── requirements.txt      # root, locked (pip-compile/uv) — repo currently has none at root
├── pyproject.toml        # ruff/mypy/pytest config [ML]
├── AGENTS.md             # agent rules: docs rule, pipeline rule, ADR rule
├── CONTRIBUTING.md · SECURITY.md · README.md
└── .env.example          # never .env (hodaripay root has .env.example)
```

---

## 2. Branching, conventional commits, PR process

Two proven variants; **recommend the acAIcia two-branch model for SBDRL** because model experiments benefit from an integration branch, and SBDRL's `main` is public/protected-able.

### Variant A — hodaripay: one long-lived branch (`main` → staging → gated prod)
`hodaripay/CONTRIBUTING.md:10-40`; `docs/ci-cd.md:231-264` ("Branch & ref lifecycle"):
- `main` is the only long-lived branch; PR branches `feat/ fix/ docs/ chore/ ci/…` deleted on merge (`delete_branch_on_merge=true`); weekly `branch-hygiene.yml` sweep deletes merged-PR branches, reports stragglers, never touches `main` (`branch-hygiene.yml:84-175` in combined output).
- Refs: `staging-api` / `prod-api` tags force-moved **only by workflows** record last deployed commit per env (`docs/ci-cd.md:240-249`); release tags `vX.Y.Z` / `vX.Y.Z-staging`.
- Direct push to `main` blocked locally by `.githooks/pre-push` (override `ALLOW_MAIN_PUSH=1`) and detected server-side by `main-guard.yml` which fails + files a `process-violation` issue (`main-guard.yml:1-83`; `.githooks/pre-push:1-35`; `scripts/install-hooks.sh:1-19` sets `core.hooksPath=.githooks`).

### Variant B — acAIcia: two long-lived branches (`staging` + `main`) — RECOMMENDED for SBDRL
`acAIcia/CONTRIBUTING.md:13-45`; `docs/ci-cd.md` ("Branch & ref lifecycle"); `docs/sops/branch-and-pr-governance.md:1-148`:
```
feature ──PR──► staging ──(auto-deploy)──► STAGING ──► verify
                 staging ──PR──► main (merges deploy NOTHING) ──► promote.yml (gated) ──► PROD
```
- `main` = "approved for production", never auto-deploys (`acAIcia/AGENTS.md:203-215`; `promote.yml:88-92` comment).
- Branches: `feat/<issue-id>-<name>`, `fix/<issue-id>-<name>`, `docs/…`, `chore/…`, `ci/…` (`SOP 001 §3`, `branch-and-pr-governance.md:36-41`).
- 7-step lifecycle: issue → ADR/design → branch → local gates (`./scripts/check-gates.sh`) → PR (`gh pr create --base staging`, `Closes #N`) → CI green + review → merge (`gh pr merge --squash --delete-branch`) (`SOP 001 §3, steps 1-7`).
- Anti-patterns table (zero tolerance): direct push to main/staging, force-push, skipping local tests, direct SQL without migration file, weakening tests (`SOP 001 §4`).
- `main-guard.yml` watches **both** `main` and `staging` (`acAIcia/.github/workflows/main-guard.yml:147`); `.githooks/pre-push:21` blocks `refs/heads/main|refs/heads/staging`.

### Conventional commits + PR title gate [UNIVERSAL]
- Commit and PR titles are Conventional Commits; CI enforces the PR title with a bash regex (no third-party action):
  `pattern='^(feat|fix|docs|style|refactor|perf|test|build|ci|chore|revert)(\([a-zA-Z0-9._/-]+\))?!?: .+'`
  — `hodaripay/.github/workflows/pr.yml:15-31`; same in `acAIcia/.github/workflows/pr.yml:15-30`. For an ML repo add **`ml:`** (experiment/training change) and **`data:`** (dataset change) to the allowed types [ML].
- Branch names carry the type prefix; PR title is the squash-commit message (`docs/ci-cd.md:258-260` hodaripay).

### PR template + issue templates + CODEOWNERS [UNIVERSAL]
- `hodaripay/.github/pull_request_template.md:1-42` and `acAIcia/.github/pull_request_template.md:1-41`: What&why + `Closes #`, How-verified checklist (local gates, staging verification, tests), Risk & rollback, **Decision & docs checklist** (docs updated, ADR-NNNN or "n/a", no secrets), deployment notes, evidence. SBDRL version: swap "staging APK/web" for "staging endpoint + eval result" [ML].
- Issue forms: `1-bug-report.yml`, `2-feature-request.yml`, `3-task.yml`, `config.yml` with `blank_issues_enabled: false` + a private security-advisory contact link (`hodaripay/.github/ISSUE_TEMPLATE/config.yml:156-166`). Feature template asks for problem/solution/alternatives + area dropdown — the ADR seed.
- CODEOWNERS: default owner `*`; governance paths `/.github/`, `/scripts/`, `/.githooks/`; highest-risk paths (hodaripay: `/backend/api/routes/`, `/infra/`; acAIcia: `/backend/`, `/database/`, `/ingestion/`) — SBDRL: `/src/sbdrl/models/`, `/src/sbdrl/env/`, `/evals/`, `/docs/adrs/`, `/.github/`. Last matching pattern wins (`CODEOWNERS:8`).
- Branch protection: SBDRL is **public** so enable real rulesets (hodaripay couldn't — private free plan returns 403, `hodaripay/docs/ci-cd.md:266-280`): require PR ≥1 approval, dismiss stale approvals, require Code Owners review, required status checks = the `pr.yml` job names, linear history, no bypass (`docs/ci-cd.md:281-298` checklist). acAIcia lists the same toggles as open gap #3 (`acAIcia/docs/ci-cd.md:218-219`).

### Dependabot [UNIVERSAL]
- Weekly grouped patch/minor PRs, **majors ignored** (need real review), security updates never ignored, `chore(deps)` prefix: `hodaripay/.github/dependabot.yml:68-155` (pub + github-actions + docker); `acAIcia/.github/dependabot.yml` (pip at `/` and `/ingestion`, npm frontend, github-actions). For SBDRL: `pip` at `/` and `/ict_project/backend`, `pip` `/ict_project/frontend`, `github-actions` weekly, `docker` monthly.

---

## 3. CI stages for an ML repo (SBDRL `.github/workflows/`)

Baseline = `pr.yml` jobs from both repos; ML stages marked [ML]. All workflow actions pinned by SHA (hodaripay style, e.g. `actions/checkout@11d5960a… # v4`).

### `pr.yml` — every PR to `staging`/`main` (nothing deploys from a PR) [UNIVERSAL]
From `hodaripay/pr.yml:1-158` + `acAIcia/pr.yml:1-98`:
1. **Conventional PR title** (regex above).
2. **Secret scan** — `gitleaks/gitleaks-action@v3`, `fetch-depth: 0`, scans only PR commits, `GITLEAKS_ENABLE_COMMENTS: 'false'`, needs only `contents: read` + `pull-requests: read` (`pr.yml:33-50` hodaripay; ADR-0042). [UNIVERSAL] — covers `HF_TOKEN`, `MODAL_TOKEN`, GCS keys.
3. **Lint** — `ruff check` + `ruff format --check` (Python equivalent of `dart format --set-exit-if-changed`). [ML/UNIVERSAL]
4. **Typecheck** — `mypy src/ ict_project/backend/` (acAIcia analog: `npx tsc -b`, `acAIcia/pr.yml:62-64`). [UNIVERSAL]
5. **Unit/integration tests, CPU only** — `python -m pytest tests/ -q` with mock env vars (`acAIcia/pr.yml:66-90` uses `secrets.X || 'mock-…'` fallbacks so PRs from forks still run). `pytest.ini` with `testpaths`, `slow` marker (`acAIcia/pytest.ini:1-8`); CI runs `-m "not slow"` for the fast gate. [UNIVERSAL]
6. **Data validation** [ML] — run the schema/drift suite in `data/validation/` against a small pinned sample of the HF dataset (pinned by git revision, not `main`): fail on schema change, NaN ratio, session-label distribution drift, news-file freshness. (Analog: hodaripay migration lint `pr.yml:138-158` — naming + forbidden statements + balanced quotes; SBDRL's "migrations" are dataset versions.)
7. **Model-eval gate (fast subset)** [ML] — `eval-gate.yml` pattern: run `tests/test_evaluation_system.py`-style suite on PRs to staging/main (`acAIcia/.github/workflows/eval-gate.yml:1-35`). For SBDRL: load the **current production model checkpoint**, run inference on the golden eval set in `evals/`, compare metrics (e.g. Sharpe, max drawdown, win rate, reward mean) against `evals/baseline.json`, **fail if below threshold**. acAIcia persists eval runs/trends in DB (`acAIcia/AGENTS.md:85-89`: DeepEval faithfulness/relevancy + canary hallucination detection + `eval_baseline.json` in `tests/`); SBDRL keeps the baseline as a committed JSON so the gate works on forks.
8. **ADR validation** — `bash scripts/check-adrs.sh` (`hodaripay/pr.yml:130-136`; `acAIcia/pr.yml:92-98`).
9. **Optional GPU smoke** [ML] — job with `if: contains(github.head_ref, 'gpu')` or label: run one short training rollout on Modal (`modal run evals/smoke_gpu.py`) or a self-hosted GPU runner; assert env steps + checkpoint saves. Keep off the required path (cost); required only for PRs touching `src/sbdrl/models/` or `env/` — enforce via `paths:` filter on a separate required workflow.
10. **Build check** — build the serving image / `pip install -r requirements.txt` + import smoke (`python -c "import sbdrl"`; acAIcia builds frontend `npm run build`, `deploy-staging.yml:40-46`).
11. `permissions: contents: read` at top; `concurrency: group: pr-${{ … }}, cancel-in-progress: true` (`pr.yml:7-12` both repos).

### `deploy-staging.yml` — every push to `staging` [UNIVERSAL]
`acAIcia/deploy-staging.yml:1-85` (simpler) vs `hodaripay/deploy-staging.yml:1-192` (has change-detection). Stages: verify (tests+build) → deploy backend to staging (Railway `railway up --environment staging --ci`, `acAIcia/deploy-staging.yml:59-69`) → **smoke test** (`curl /settings` or SBDRL `/health`, accept 200/401, `acAIcia/deploy-staging.yml:71-85`) → [ML] **staging eval**: run the eval suite against the staging deployment, upload results as artifact + PR comment. hodaripay adds a `changes` job that diffs against the `staging-api` tag to skip backend deploy on docs-only pushes (`deploy-staging.yml:53-79`) — adopt for SBDRL to skip model redeploy when only notebooks change.

### `promote.yml` — manual, gated production [UNIVERSAL]
`acAIcia/promote.yml:86-98` + `hodaripay/promote.yml:1-265`:
- `workflow_dispatch` only; job 1 asserts `github.ref == refs/heads/main` (`promote.yml:31-36` hodaripay; `acAIcia:105-110`).
- Re-run tests + build (preflight).
- Deploy under GitHub `environment: production` with a **required reviewer** (the SoD gate — committer ≠ deployer; `[FINTECH]` hard requirement, `[UNIVERSAL]` recommended).
- Order matters when data/schema moves: **migrate data/DB before deploying code that reads it** (`hodaripay/promote.yml:102-128` runs Neon migrations before the API deploy; ADR-0022). For SBDRL: push the new model checkpoint to the artifact store **before** the serving deploy, and never let a git-source auto-deploy outrun it — **remove any git-source from the production Railway/Cloud Run service** (hodaripay ADR-0022/0024 incident 2026-09-03; `acAIcia/docs/ci-cd.md:193-195`).
- Smoke production (`promote.yml:235-265` hodaripay: `/health`, web 200, artifact link 200) + [ML] production eval canary: run a small live-inference sanity set against prod, compare to baseline, fail the promotion on regression.
- Move the `prod-api` (or SBDRL: `prod-model` + `prod-api`) tag only from the workflow (`promote.yml:161-164`) — tags are the rollback anchors.

### `main-guard.yml` + `branch-hygiene.yml` [UNIVERSAL]
- `main-guard.yml` on push to protected branches: query `repos/$REPO/commits/$SHA/pulls`; if 0 → file `process-violation` issue (dedup by short SHA) and fail (`hodaripay/main-guard.yml:28-83`; `acAIcia/main-guard.yml:158-208`). Detective complement to branch protection + local hook.
- `branch-hygiene.yml` weekly cron `0 5 * * 1`: delete branches whose PR is merged (compare PR state, not `git branch --merged` — squash merges), never delete open-PR branches or protected branches, report stragglers + PRs open >14 days in the run summary (`hodaripay/branch-hygiene.yml`; `acAIcia/branch-hygiene.yml:192-260`).

### Backups [FINTECH-hard / UNIVERSAL-soft]
hodaripay treats the ledger backup as the highest-value control (ADR-0048): nightly `backup.yml` (`backup.yml:11-70`) runs `scripts/backup-db.sh` — `pg_dump -Fc`, client-side OpenPGP AES-256, to object-locked R2 (WORM), read-only DB role + write-only bucket token + encryption key in a **separate** secret, SHA-256 + `pg_restore --list` integrity check, manifest per run; monthly `restore-drill.yml` restores into a throwaway DB and asserts (`restore-drill.yml:1-74`). For SBDRL [ML]: back up **model artifacts + eval baselines + dataset pointers** (versioned, immutable storage — HF Hub with version tags, or GCS with object versioning); the trading DB (if any) is disposable, so a weekly artifact sync + committed `evals/baseline.json` is the right-sized equivalent. Skip the 3-2-1 DB machinery unless SBDRL gains a stateful prod DB.

---

## 4. Secrets in CI [UNIVERSAL + ML specifics]

Rules from `hodaripay/docs/ci-cd.md:334-396` and `acAIcia/docs/ci-cd.md:166-184` + fintech-cicd skill:
- **Never in git**; gitleaks fails the PR (`pr.yml` secrets job). A leaked secret is **rotated, not just deleted** (`acAIcia/AGENTS.md:213`).
- GitHub Actions holds **only what CI needs**; runtime secrets live in the deploy platform's env vars (Railway per environment / Modal `modal.Secret.from_name` — see `acAIcia/eval_runner.py:17-26`; SBDRL serving on Cloud Run/Railway env vars).
- `scripts/setup-github-secrets.sh` pushes secrets/vars from the local machine via `gh secret set` / `gh variable set` (`hodaripay/scripts/setup-github-secrets.sh:1-40`; `acAIcia/scripts/setup-github-secrets.sh`).

SBDRL secret inventory:

| Secret (GitHub) | Used by | Purpose |
|---|---|---|
| `HF_TOKEN` | data-validation job, release-model.yml, GPU smoke | pull private `h0d4r1/SPX` dataset files at a pinned revision (`SBDRL_Colab.py:136-142`); push model repos |
| `MODAL_TOKEN` (token id+secret) | optional GPU smoke/training jobs | `modal` CLI auth in CI (acAIcia runs evals on Modal with `modal.Secret.from_name`) |
| `GCP_SA_KEY` (JSON, base64) | artifact upload, serving deploy | GCS read/write for `models/*.zip` (`ict_project/backend` loads via `google-cloud-storage`) |
| `RAILWAY_TOKEN_STAGING` / `RAILWAY_TOKEN_PRODUCTION` or Cloud Run deploy creds | deploy/promote | environment-scoped tokens created in dashboard, **cannot be minted from CLI**; if the deploy job is the only red one, check token expiry (`hodaripay/docs/ci-cd.md:365-380`) |
| `*_URL` as **variables** (not secrets) | smoke tests | `API_URL_STAGING`, `API_URL_PRODUCTION` |
| Test fallbacks | pr.yml | `HF_TOKEN || 'mock'` style defaults so fork PRs still run (`acAIcia/pr.yml:84-87` pattern) |

Least-privilege pattern from the backup job (`backup.yml:6-10`): read-only credential for reads, write-only scoped token for uploads, encryption key in a separate secret.

---

## 5. ADR convention [UNIVERSAL; location choice + ML triggers]

From `hodaripay-adr` SKILL.md + `hodaripay/docs/decisions/README.md:1-50` + `acAIcia/docs/adrs/` + `acAIcia/docs/sops/adr-policy.md`:

- **Format: MADR 4.0** (`https://adr.github.io/madr/`). Template at `docs/decisions/adr-template.md` (hodaripay, `adr-template.md:1-68`, YAML frontmatter `status/date/decision-makers/consulted/informed`) **or** the numbered-heading variant (`acAIcia/docs/adrs/adr-template.md:1-56`, bullets `Status/Date/Deciders/Related`). **Pick one; for SBDRL use the hodaripay MADR-4.0 frontmatter version** (stricter, CI-checkable). Sections: Context & Problem → Decision Drivers → Considered Options → Decision Outcome (+Consequences, +Confirmation) → Pros & Cons of Options → More Information.
- **Location:** `docs/decisions/` (hodaripay, 56 ADRs) or `docs/adrs/` (acAIcia, 18 ADRs) + `README.md` index table (`# | Title | Status | Date`) + `adr-template.md`. SBDRL: `docs/adrs/` (shorter, matches the ML sibling repo).
- **Naming:** `NNNN-title-with-dashes.md`, zero-padded sequential across the project.
- **Immutability:** accepted ADRs are never rewritten; reversal = new ADR with `superseded by ADR-NNNN`. Statuses: `proposed → accepted | rejected | deprecated | superseded`.
- **When to write one** (hodaripay `AGENTS.md:145-195`, acAIcia `adrs/README.md:78-89`): new external dependency/service; new data-model or contract change; new security/auth mechanism; **new CI/CD or deployment pattern; new infrastructure decision**; [FINTECH] new payment rail / money-flow; [ML] **new model architecture or training algorithm, change of embedding/data representation, new dataset or dataset version, change of eval metric or threshold** (acAIcia explicitly lists embedding/retrieval representation changes, `adrs/README.md:87`). NOT for bug fixes, refactors, dep bumps, hyperparameter tweaks that don't change the contract (record those in `docs/models.md` instead [ML]).
- **Process:** draft as `proposed` **before/with** the implementation (not retrospectively); ship the ADR in the same PR as the code; PR body says `Decision: ADR-NNNN`; set `accepted` on merge; commit message references it.
- **CI gate:** `scripts/check-adrs.sh` — sequential NNNN, required MADR headings, listed in README index, no duplicates (`hodaripay/scripts/check-adrs.sh:1-77`; acAIcia's is looser: status-or-decision + README + no dups, `acAIcia/scripts/check-adrs.sh:97-161`). Runs in `pr.yml` and in local `check-gates.sh`.

---

## 6. Docs requirements — "a feature is not done until docs are updated" [UNIVERSAL]

- The rule: hodaripay `AGENTS.md:22-53` ("Documentation rule", 9 numbered update targets) + `hodaripay-docs-workflow` SKILL.md docs map; acAIcia definition-of-done `docs/sops/change-management-deployment.md:29-38` (tests + docs + ADR + no secrets + verified on staging).
- PR template makes it a checklist item (`pull_request_template.md` "Decision & docs" section, both repos).
- SBDRL docs map:

| Doc | Update when… |
|---|---|
| `docs/architecture.md` | agent/env/serving topology changes |
| `docs/models.md` [ML] | new model, checkpoint, hyperparameter *contract*, training seed/run config |
| `docs/data.md` [ML] | dataset source/revision, feature or session-label change (`SBDRL.py:24-33`), news feed |
| `docs/evaluation.md` [ML] | eval set, metric, threshold, baseline change |
| `docs/api.md` | ict_project backend route changes |
| `docs/ci-cd.md` | pipeline, secrets, promotion steps change (this file's runbook) |
| `docs/adrs/` | architecturally significant decision |
| `docs/changes.md` | every release: newest-first entry + release/tag link (hodaripay `docs/changes.md` pattern, docs-workflow SKILL "Versioning & release documentation") |
| `AGENTS.md` | one-line gotcha/rule that cost time (hodaripay "Continuous learning rule" `AGENTS.md:13-20`) |

- Planning discipline for stateful work [UNIVERSAL, from hodaripay `AGENTS.md:125-143` + docs-workflow SKILL]: commit a mermaid state diagram / flow **before** coding complex features. For SBDRL [ML]: an experiment plan doc (hypothesis, dataset revision, seed, metrics, compute budget) in `docs/` or `evals/` before training runs — the trading-env "states" (Asian/London/NY sessions, position states) deserve the same treatment as onboarding flows did in fintech.

---

## 7. Local gates, git hooks, pre-commit [UNIVERSAL]

- `scripts/check-gates.sh` mirrors `pr.yml` locally so devs don't burn CI minutes: hodaripay `scripts/check-gates.sh:1-112` (ADRs → migration lint → per-package format/analyze/test, `--format` auto-fix); acAIcia `scripts/check-gates.sh:1-42` (ADR check → `.venv/bin/pytest tests/ -q` → `npm run build`). **SBDRL version:** `check-adrs.sh` → `ruff check && ruff format --check` → `mypy` → `pytest tests/ -q -m "not slow"` → data-validation smoke → `python -c "import sbdrl"` → (optional) `pytest evals/ -q` fast eval.
- Git hooks via `core.hooksPath=.githooks` (neither repo uses the pre-commit framework): `scripts/install-hooks.sh` (`hodaripay/scripts/install-hooks.sh:1-19`) + `.githooks/pre-push` refusing direct pushes to protected branches with documented `ALLOW_MAIN_PUSH=1` escape hatch (`hodaripay/.githooks/pre-push:1-35`; acAIcia blocks `main|staging`, `acAIcia/.githooks/pre-push:21`). Server-side backstop = `main-guard.yml`.
- **Add a pre-commit stage anyway for Python** [ML] (the fintech repos get format/analyze from CI only): a `.pre-commit-config.yaml` with `ruff` (lint+format), `mypy` (local hook), `check-added-large-files` + a **custom hook rejecting large model binaries** (`*.zip > 50MB` → must go to HF Hub/GCS, not git [ML]), `detect-private-key`/`gitleaks` as a local mirror of the CI scan, `end-of-file-fixer`/`trailing-whitespace`. Install with `pre-commit install`; keep `.githooks/pre-push` for the branch guard (the two compose fine: `core.hooksPath` and pre-commit can coexist via `pre-commit` managing its own hook dir — if both are used, let pre-commit own `pre-commit` stage and keep the repo hook for `pre-push` only).
- `.gitignore`: add `*.zip`, `*.pt`, `*.pth`, `*.safetensors`, `*.pkl`, `models/artifacts/`, `.env`, `data/raw/`, `mlruns/`, `wandb/`, `notebooks/.ipynb_checkpoints` [ML] (current `.gitignore` is generic Python only).

---

## 8. Release & versioning for models + code [UNIVERSAL + ML]

- Code: SemVer `vX.Y.Z` tags; linear history so tags are clean rollback anchors (`hodaripay/docs/ci-cd.md:289-291`). hodaripay's guardrails (`docs/versioning.md:50-59`, `release-apk-production.yml:54-98`): tag shape regex, tag↔version-file alignment assertion, production environment approval, signed artifact built **in CI** from current `main`, keystore decoded to `runner.temp` and deleted `if: always()`. SBDRL analog: tag must match `vX.Y.Z`, must equal `version` in `pyproject.toml`/`ict_project/backend/main.py` `version=`, build happens in CI.
- **Models are versioned separately from code** [ML]: every training run produces a checkpoint registered as `models/<name>@vX.Y.Z` (GCS object version / HF Hub tag) + a row in `docs/models.md` (metrics vs baseline, dataset revision, seed, commit SHA). A model release requires the eval gate green against `evals/baseline.json`. The serving app pins a model version via env var (`MODEL_VERSION`), not "latest" — same environment-pinning discipline as hodaripay's `API_URL_*` baked via `--dart-define` (`docs/ci-cd.md:409-425`).
- `release-model.yml` [ML]: `workflow_dispatch` on `main` with input `version`; runs eval suite on CPU (and optional GPU smoke), uploads checkpoint to HF Hub/GCS with the version tag, builds+pushes the serving image, creates a GitHub Release with the artifact links + metrics table, appends to `docs/changes.md` (newest-first, with release link), moves the `prod-model` tag. Production deploy of the new model version goes through `promote.yml` (gated), never by tag push.
- Rollback [UNIVERSAL]: `git revert` on a branch → PR → staging → promote; never force-push `main`; tags `prod-api`/`prod-model`/`vX.Y.Z` mark last-good (`hodaripay/docs/ci-cd.md:300-321`; acAIcia SOP 002 §6). For a bad model: repoint `MODEL_VERSION` to the previous registered model version via the same gated promote — models are data, so rollback = redeploy previous artifact, no "migration" needed.
- Changelog: `docs/changes.md` Releases table (version, tag, link, summary) — hodaripay docs-workflow SKILL "Versioning & release documentation".

---

## 9. CI stage checklist for SBDRL (copy-paste skeleton)

| Workflow | Trigger | Jobs (in order) | Source pattern |
|---|---|---|---|
| `pr.yml` | PR → staging/main | conventional-title → gitleaks → ruff → mypy → pytest (`-m "not slow"`) → data-validation → eval-gate (fast, vs baseline) → check-adrs.sh → build/import smoke | `hodaripay/pr.yml:1-158`, `acAIcia/pr.yml:1-98` |
| `eval-gate.yml` [ML] | PR → staging/main, paths `src/sbdrl/**`, `evals/**` | full golden-set eval of current prod model + candidate, fail below threshold, upload metrics artifact + PR comment | `acAIcia/eval-gate.yml:1-35` |
| `gpu-smoke.yml` [ML] | PR with label `gpu` or paths `src/sbdrl/models|env/**` | short rollout on Modal/self-hosted GPU, assert steps + checkpoint save | new; cf. `modal` skill, `acAIcia/eval_runner.py` |
| `deploy-staging.yml` | push to `staging` | verify → railway/GCR deploy staging → smoke `/health` → staging eval → artifact upload | `acAIcia/deploy-staging.yml:1-85`, `hodaripay/deploy-staging.yml:1-192` |
| `promote.yml` | manual dispatch on `main` + `production` env approval | assert main → tests → push model artifact (if release) → deploy prod → prod smoke + canary eval → move `prod-api`/`prod-model` tags | `hodaripay/promote.yml:1-265`, `acAIcia/promote.yml:86-98` |
| `release-model.yml` [ML] | manual dispatch on `main`, input version | tag↔version guard → eval gate → upload checkpoint (HF/GCS) → build image → GitHub Release → `docs/changes.md` row → `prod-model` tag | `hodaripay/release-apk-production.yml:1-166` + `docs/versioning.md` |
| `main-guard.yml` | push to main/staging | commit↔PR check; file `process-violation` issue + fail | `acAIcia/main-guard.yml:1-75` |
| `branch-hygiene.yml` | weekly cron | delete merged-PR branches, report stragglers/stale PRs | `acAIcia/branch-hygiene.yml:1-84` |
| `backup-artifacts.yml` [ML, optional] | weekly | sync `models/artifacts`, `evals/baseline.json`, dataset manifest to versioned/immutable storage | `hodaripay/backup.yml:1-70` (right-sized) |

---

## 10. Fintech-specific vs universal — quick triage

**Adopt as-is [UNIVERSAL]:** PR-only protected branches (hook + main-guard + rulesets), conventional-commit title gate, gitleaks, per-package lint/type/test jobs, ADR MADR convention + check script + PR link, docs-rule + PR checklist, staging-first + gated promote with `environment: production`, smoke tests, rollback-by-revert, branch hygiene sweep, CODEOWNERS, issue/PR templates, dependabot (weekly minor/patch, majors manual), `check-gates.sh` local mirror, secrets split (CI-only in GitHub, runtime in platform env), SHA-pinned actions, `permissions: contents: read` + concurrency groups.

**Adopt in spirit [ML]:** eval gate vs committed baseline (from acAIcia eval-gate + DeepEval/canary infra), data validation as the "migration lint" analog, model registry versioning + `MODEL_VERSION` pin, GPU smoke as optional labeled job, artifact upload/download in CI, experiment plan before training, HF Hub/GCS as the artifact store, `HF_TOKEN`/`MODAL_TOKEN`/GCS SA as the CI secrets.

**Skip or soften [FINTECH]:** segregation-of-duties for money movement (keep the `production` env approval — that's the universal part; the committer≠approver≠deployer triad and two-person reversals, ADR-0054, are [FINTECH]), ledger 3-2-1 encrypted off-site backups + restore drills (replace with model/dataset artifact versioning [ML]), kill-switch feature flags on payments, idempotency keys / reconciliation / STK-push concerns, signed APK release machinery (replace with signed/immutable model artifacts), migration-before-code ordering for SQL (keep the *principle*: dataset/model version before code that reads it), SBOM for app supply chain (nice-to-have: `pip-audit` + CycloneDX SBOM for the serving image [UNIVERSAL-ish]), audit-evidence deploy log (cheap to add: a `docs/changes.md` row + GitHub Release per deploy covers it), ChoiceBank/SmileID sandbox-vs-live URL pinning (SBDRL analog = HF dataset revision pinning + staging/prod model versions).

---

## 11. Key file:line references

**hodaripay** (`/home/pro-g/ProG/hodaripay/`)
- `.github/workflows/pr.yml:15-31` (title), `:33-50` (gitleaks), `:52-128` (per-package gates), `:130-136` (ADR), `:138-158` (migration lint)
- `.github/workflows/main-guard.yml:1-83`; `branch-hygiene.yml` (weekly sweep); `deploy-staging.yml:1-192` (push main → staging, change-detect `:53-79`); `promote.yml:1-265` (gated prod, migrate-before-API `:102-128`, `prod-api` tag `:161-164`, smoke `:235-265`); `backup.yml:1-70`; `restore-drill.yml:1-74`; `release-apk-production.yml:1-166` (env gate `:43`, tag/ version guards, keystore `:105-113`)
- `.github/CODEOWNERS:1-25`; `pull_request_template.md:1-42`; `dependabot.yml:68-155`; `ISSUE_TEMPLATE/config.yml:156-166`
- `.githooks/pre-push:1-35`; `scripts/install-hooks.sh:1-19`; `scripts/check-adrs.sh:1-77`; `scripts/check-gates.sh:1-112`; `scripts/setup-github-secrets.sh:1-40`
- `AGENTS.md:13-20` (learning rule), `:22-53` (docs rule), `:55-66` (layout), `:68-124` (pipeline), `:125-143` (diagrams first), `:145-195` (ADRs), `:323+` (conventions)
- `CONTRIBUTING.md:10-55`; `docs/ci-cd.md:13-56` (TL;DR), `:73-135` (workflows), `:231-264` (refs), `:266-298` (branch protection), `:300-321` (rollback), `:334-396` (secrets), `:409-425` (local conventions)
- `docs/decisions/adr-template.md:1-68`; `docs/decisions/README.md:1-50`; `docs/versioning.md:50-106`; `docs/developer-guide.md:293-316` (feature checklist)

**acAIcia** (`/home/pro-g/ProG/acAIcia/`)
- `.github/workflows/pr.yml:1-98`; `eval-gate.yml:1-35`; `main-guard.yml:1-75`; `deploy-staging.yml:1-85`; `promote.yml:86-98`; `branch-hygiene.yml:1-84`
- `.githooks/pre-push:1-35` (blocks main|staging); `scripts/check-gates.sh:1-42`; `scripts/check-adrs.sh:97-161`; `pytest.ini:1-8`
- `AGENTS.md:85-89` (eval subsystem), `:152-165` (envs/secrets), `:203-221` (governance rules)
- `CONTRIBUTING.md:13-54`; `TEST_INFRA.md:1-50+` (dual-track testing, TEST_MODE=mock/live); `docs/ci-cd.md` (workflows, secrets table `:166-184`, open gaps `:206-221`); `docs/sops/branch-and-pr-governance.md:1-148` (7-step lifecycle, anti-patterns); `docs/sops/change-management-deployment.md:1-82` (definition of done §3, migrations §4, promotion §5, rollback §6); `docs/sops/adr-policy.md:27-70`
- `docs/adrs/adr-template.md:1-56`; `docs/adrs/README.md:57-89` (incl. ML trigger `:87`); `eval_runner.py:1-50` (Modal app, HF cache volume, `modal.Secret.from_name`); `tests/eval_baseline.json`, `tests/test_evaluation_system.py`

**Skills** (`/home/pro-g/.agents/skills/`)
- `hodaripay-adr/SKILL.md` — MADR 4.0, `docs/decisions/`, immutable, `check-adrs.sh` in `pr.yml`, status lifecycle, PR linking
- `hodaripay-fintech-cicd/SKILL.md` — control table (PR gates, migration lint, gitleaks, staging-first, gated promote, env-pinned signed releases, version guard, rollback, 3-2-1 backups ADR-0048), gaps (SoD, SBOM, audit evidence, kill-switch, dep audit), auditor table (SOC2/CBK), ADR-0022 no-git-source-on-prod discipline
- `hodaripay-docs-workflow/SKILL.md` — docs map table, ship-with-docs workflow, `docs/changes.md` release entries, skills-vs-repo-docs rule

**SBDRL** (`/home/pro-g/ProG/SBDRL/`)
- `SBDRL_Colab.py:136-142,271-272,436` — HF dataset base URL `huggingface.co/datasets/h0d4r1/SPX` + file list + news.csv
- `ict_project/backend/main.py:1-40` — FastAPI, lazy SB3 model load from `./models/*.zip`, CPU device; `ict_project/backend/requirements.txt` (incl. `google-cloud-storage`); `ict_project/frontend/app.py` — Streamlit UI
- No `.github/`, no hooks, no root `requirements.txt`; single branch `main`, public remote `git@github.com:BongweKE/SBDRL.git`
