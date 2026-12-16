# archive/legacy — old SBDRL experiments (reference only, never imported)

Everything that was in the repo root before the 2026-03-30 groundwork (branch
`feat/groundwork-v2`) was moved here to keep the root clean:

- `SBDRL_Colab.py` — the v19 Colab pipeline (RPPO+LSTM, 21 experiments; see
  `docs/research/inbox/prior-experiments.md` for why it was unstable).
- `SBDRL.py`, `FuzzyDRL.py`, `new.py`, `old.py`, `optimized_sbdrl.py`,
  `working _version_FDDR_SB.py`, `append_v2.py` — earlier script variants (dead duplicates).
- `New_SB.ipynb` — old Keras-DQN prototype notebook.
- `SB Theory.md`, `SBDRRL_Implementation.md`, `Algorithmic Trading Framework n DRL.pdf` — notes/design.
- `news.csv` — legacy local copy of the news events (canonical copy is on HF `h0d4r1/SPX`).
- `ict_project/` — old FastAPI+Streamlit serving shell for the 7-action ensemble.

These are kept for reference and comparison only; the live code is `src/sbdrl/`.

Note: model binaries (`ict_project/backend/models/*.zip`) are **gitignored** per the repo rule
("no model binaries in git"); they remain on disk here and are recoverable from git history
(`git show <old-commit>:ict_project/backend/models/<file>.zip`).
