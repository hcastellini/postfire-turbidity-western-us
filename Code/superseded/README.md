# Superseded scripts (v1 event-based design)

These are kept for the honest record of how the project evolved — they are **not**
part of `run_all.sh` and no current script imports them.

The first design was **cross-sectional**: one row per watershed-fire, target = the
post-fire peak *minus* pre-fire baseline, predicted from static watershed features +
burn severity + monthly precipitation. It gave no signal (turbidity R² = −0.09, DOC
0.04) — too few rows, no discharge, sparse grab samples, coarse monthly precip. The
project was then redesigned into the observation-level, discharge-aware, daily
framework in `../` (see `docs/PROCESS_NOTES.md`).

| File | Was |
|---|---|
| `step4_targets.py` | build the one-row-per-watershed delta targets |
| `step6_merge.py` | merge static features onto those targets |
| `step7_model_shap.py` | the v1 cross-sectional RF + SHAP |
| `fix_fig6.py` | first version of the worked-example figure (replaced by `../fix_fig6_v2.py`) |

The v1 data artifacts `data/modeling_table.csv` and `data/targets.csv` are the outputs
of this design; they are read only by these scripts.
