# 2026-10-25 — S2 pre-registration: does the previous photograph foretell, beyond the records, the damages that progress to a severe grade 5 years later?

> English translation of [`2026-10-25_p1_s2_preregistration.md`](../2026-10-25_p1_s2_preregistration.md) (sha256 `9f5aea717e132cf02df8a1af8e091aff0501a36d53981c5322b8c6859b4d3496`, as committed in `8de452b`). Translated on 2026-12-04 for readers who do not read Japanese. The Japanese document is the registered version; where the two differ, the Japanese governs. Labels, numbers, hashes, paths and code are kept as in the original.

> Entry type: `analysis` (pre-registration). Plan: S2 (pillar E) of [../paper/p1_plan.md](../../paper/p1_plan.md)
> At the time this file is committed, no results on the confirmation sites (confirm) (whether the predictions of any model hit or miss) have ever been computed. The embeddings of the confirmation sites' photographs are being computed or have been computed, but the embeddings contain no results. Only the record counts of the confirmation sites (the numbers in the 3 classes of grade change) are given in the data card.
> Changes are written only in the change log at the end of this file.

## 1. What the exploration (training sites, fit) showed

`cgm_ml.eval.forecast` (site-grouped 5-fold, L2 logistic C=1, principal components of the SigLIP 2 embeddings). Recorded in [measurements/p1_forecast/fit_siglip2/forecast.json](../measurements/p1_forecast/fit_siglip2/forecast.json).

| Outcome | Damages | Events | Records only | + photograph (32 principal components) | Difference (AUROC) |
|---|---|---|---|---|---|
| Worsening (worse) | 3,834 | 217 | 0.840 | 0.844 | +0.005 [−0.013, +0.022] |
| To severe (to_severe) | 2,207 | 135 | 0.789 | 0.821 | +0.032 [+0.001, +0.067] |

- To severe: log loss −0.016 [−0.036, −0.001], Brier −0.006 [−0.012, −0.002]. Even against a model that only adds a probe that reads the grade from the embedding (ridge), the difference is +0.033 [+0.001, +0.068].
- Sensitivity to the number of principal components (AUROC for to severe): 16 components 0.828, 32 components 0.821, 64 components 0.789 (it disappears when the dimensions are too many for the 135 events).
- For worsening (overall), no effect of the photograph was seen.

## 2. Confirmatory tests (confirmation sites, confirm)

- **Population**: of the cross-cycle damages at the confirm sites (`inspection_pairs`, 8,222), those that had damage at the previous inspection (not a), are not at the top level of their type's scale, and were not severe at the previous inspection.
- **Outcome**: the record at the next inspection is severe (`severe1`).
- **Models** (`cgm_ml.eval.forecast`, the code in the same commit as this file):
  - records: previous grade (position on each type's scale), damage type, member, material, office, bridge age, salt-damage area (塩害地域), bridge kind (橋の種別), emergency transport road (緊急輸送道路), soundness (健全性), interval between the photographs (`Records`, L2 logistic C=1).
  - records+photo: records, plus **16** principal components (fitted on the training folds only, standardized) of the SigLIP 2 (google/siglip2-so400m-patch14-384, float16 on the Mac's mps) embedding of the previous photograph (the mean if there are several previous photographs), plus a probe that reads the grade from the embedding (ridge, α=10, fitted on the current photographs and records of the training folds).
- **Validation**: within the confirm sites, a site-unit 5-fold split (StratifiedGroupKFold, shuffle, random_state 0). Only out-of-fold predictions are used.
- **Primary test S2-H1**: the difference in log loss (records+photo − records) is estimated with a site-unit paired cluster bootstrap (B = 10,000, seed 0); **supported if the 95% interval lies entirely below 0**.
- **Secondary tests**:
  - S2-H2: the 95% interval of the AUROC difference lies entirely above 0.
  - S2-H3 (after the output of Miyabi wave P1-W1 arrives): the 95% interval of the log-loss difference records+state+photo − records+state lies entirely below 0. state is the "visible severity" (`cgm_ml.eval.audit.visible_severity`) of the greedy-decoding answer and the 8 samples with which E7 answered the previous photograph. This asks whether the photograph carries forward-looking information beyond the state that the trained VLM reads.
- **Descriptive only**: the results for worsening (worse), the results with 32 principal components (the default in the exploration), records+photo_grade.
- **Interpretation**:
  - H1 and H3 supported → the previous photograph foretells becoming severe 5 years later, beyond the records and the state at that time (the VLM's reading).
  - Only H1 supported → the photograph makes up for the coarseness and errors of the records, but no forward-looking information beyond the state that the VLM reads can be shown.
  - H1 not supported → at the confirmation sites, it cannot be said that the photograph foretells becoming severe beyond the records. The exploration result may have been overfitting.
- Whatever the results, everything is reported.

## 3. Execution

```
cd ml && PYTHONPATH=src:../alg uv run --group analysis python -m cgm_ml.eval.forecast \
    --confirmatory --pairs ../data/derived/inspection_vlm/v1/pairs/cross.jsonl.gz \
    --embeddings ../data/derived/inspection_vlm/v1/pairs/siglip2_cross_confirm.npz \
    --components 16 --n-boot 10000 --outcomes to_severe worse \
    --out ../docs/research/measurements/p1_forecast/confirm_siglip2
```

S2-H3 is run only once, after the output of P1-W1 arrives, by adding `--state-config configs/audit.yaml --state-rater E7` to the same command.

## Change log

(none)
