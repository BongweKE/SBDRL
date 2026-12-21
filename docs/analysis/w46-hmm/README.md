# W46 analysis — hmm_ regime features + seed-bag (arms H1–H4)

Design: `docs/research/w46-hmm-seedbag-2026-12-19.md`. Branch `feat/w46-hmm-bag`.
Pool: `features_pool_ES-NAS100USD-NQ-GC-SI_w45_slsweep_tpdol_v2.parquet` (239 cols, sbdrl-data),
labels suffix `w45_slsweep_tpdol_v2`, news-only cell `--extra-drop-cols htf_,ote_,sess_,dl_`
(127 feats). Gate: v2+v4, `--exclude-killzones SB_London --oos <oos.parquet>`.

Per-arm files: `arms.md` (table + verdict), plus the raw gate outputs `gate-<arm>-v2.txt` /
`gate-<arm>-v4.txt` and run ids. Filled after the Modal runs (2026-12-21+).
