# Physical decay and institutional memory in national bridge-inspection records

**Canonical reproduction package for the paper**:

> Okauchi, R. and Chun, P.-J. (2026). *Physical decay and institutional memory in national bridge-inspection records.*

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This repository contains the complete analysis code, synthetic unit tests, pre-specified protocols (Japanese originals and English translations), OpenTimestamps Bitcoin proofs, aggregated measurement outputs, and figure/table source data (`Source_Data.xlsx` and 40 CSV panels) behind every number, table, and figure in the manuscript.

It is the companion national-audit repository to [`UT-Team-Chun/bridge-inspection-vlm`](https://github.com/UT-Team-Chun/bridge-inspection-vlm), which documents the training of the frozen Kanto vision–language raters.

## What is included

- **Report parsing, taxonomy and pairing (`alg/alg/core/inspection_record/`, `ml/src/cgm_ml/datasets/`)**: National PDF report parser, MLIT 26-type damage taxonomy, 300 m transitive site-unit clustering, perceptual duplicate screening, and longitudinal five-year photograph/element pairing.
- **Photograph audits, chalk forensics, counterfactuals and institutional models (`ml/src/cgm_ml/eval/`, `ml/src/cgm_ml/expert/`)**:
  - Frozen visual-rater audit scoring, site-unit cluster bootstrap, van Elteren regional contrasts, and corrosion-versus-coating boundary decomposition (`audit.py`, `region_contrast.py`, `answer_scoring.py`, `flagship_round2_extras.py`).
  - Field-chalk transcription, written crack-width stratification, counterfactual morphological de-chalking and synthetic width-anchoring interventions (`blackboard.py`, `chalk_counterfactual.py`, `institutional_dynamics.py`).
  - Mixed-effects record spread, digit-for-digit measurement carry-over, three-tier operational lot decomposition ($>300\text{ m}$ covariate-adjusted permutation tests), Mover–Stayer Markov sensitivity ($\gamma \in [0,1]$), office Soundness III assignment spread, bridge risk-ranking sensitivity, and prospective forecast registry (`panel_forecast.py`, `registry.py`, `registry_score.py`, `institutional_dynamics.py`).
  - Pre-specified blind two-photograph four-engineer evaluation design, workbook builder and inverse-probability-weighted analysis (`expert/change_study.py`, `expert/change_workbook.py`, `expert/change_analysis.py`).
- **Pre-specified protocol freezes and Bitcoin timestamps (`docs/research/`, `docs/research/en/`, `docs/research/measurements/TIMESTAMPS.md`)**: All frozen confirmatory plans, addenda, pre-committed FY2025 outcome sentences (`docs/paper/paper_national/drafts/confirm_outcome_text.tex`), and `.ots` OpenTimestamps proofs anchored in Bitcoin blocks `978352`, `978353`, and `978706`.
- **Aggregated outputs and Source Data (`docs/research/measurements/`, `docs/paper/paper_national/`)**: Every figure/table generation script and `Source_Data.xlsx` (40 panel sheets cross-checked against 185 manuscript values with 0 privacy findings).

## Quick start

Requires Python 3.12 and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Run synthetic unit tests (no raw photographs or bureau databases needed)
make test

# 2. Cross-check all 185 manuscript statistics and regenerate Source_Data.xlsx & tables
make verify-paper
```

To verify any OpenTimestamps Bitcoin proof independently:

```bash
pip install opentimestamps-client
ots verify docs/research/measurements/national_registry/v1/manifest.json.ots
ots verify docs/research/measurements/national_s1_confirm/final.json.ots
```

## Data and model-weight availability

National inspection reports, annual bridge lists and element records analyzed in this study were downloaded from MLIT's National Road Facility Inspection Database (xROAD; https://road-structures-db-bridge.mlit.go.jp/) under its terms of use, alongside regional archival records for the Kanto and Chubu cohorts held on university-controlled storage under data-use terms; in accordance with those terms (including Article 12(2)), raw inspection records and photographs cannot be redistributed and only aggregated analysis results are published here (zero bridge names, office names, organization names, or raw photographs). Because the fine-tuned LoRA adapter weights were trained on restricted inspection records, weights are not publicly redistributed under the data-use terms.

## License

MIT License (`LICENSE`). Citation metadata in `CITATION.cff` and `.zenodo.json`.
