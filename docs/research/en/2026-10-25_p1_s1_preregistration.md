# 2026-10-25 — S1 pre-registration: can recorded changes across cycles be verified in the photographs? (an audit by a consistent rater)

> English translation of [`2026-10-25_p1_s1_preregistration.md`](../2026-10-25_p1_s1_preregistration.md) (sha256 `ed2c20bfe7c05d276864f424de2baae10729477fc3057ac77200bbd632b80f93`, as committed in `363d6de`). Translated on 2026-12-04 for readers who do not read Japanese. The Japanese document is the registered version; where the two differ, the Japanese governs. Labels, numbers, hashes, paths and code are kept as in the original.

> Entry type: `analysis` (pre-registration). Plan: S1 (pillar A) of [../paper/p1_plan.md](../../paper/p1_plan.md)
> At the time this file is committed, no quantity of the audit has ever been computed on half B of the confirmation sites. Only the results of half A (exploration) have been seen.
> Changes are written only in the change log at the end of this file.

## 1. What the exploration (half A) showed

`cgm_ml.eval.audit`; the instrument is greedy decoding and 8 samples from E7 and E14 ([measurements/p1_audit/half_a_n8/audit.json](../measurements/p1_audit/half_a_n8/audit.json)). Half A has 4,681 damages (unchanged 4,128, worsening 258, improvement 295).

| Quantity (AUROC) | E7 | E14 |
|---|---|---|
| Repairs visible (positive control) | 0.771 [0.722, 0.810] | 0.771 [0.720, 0.814] |
| Recorded worsening (excluding the site with the most worsening) | 0.630 [0.567, 0.682] | 0.667 [0.608, 0.712] |
| Concrete cracking (ひびわれ) (worsening 33) | 0.918 [0.826, 0.963] | 0.914 [0.830, 0.964] |
| Corrosion (腐食) (worsening 86) | 0.569 [0.493, 0.637] | 0.630 [0.573, 0.691] |
| Steel cracks (亀裂) (worsening 65, 60 of them at 1 site) | 0.201 | 0.194 |

- At 1 site, the c → e of 60 steel cracks does not show in the current photographs (E7 sees 98% of them as less severe).
- In unchanged records, the previous photograph looks slightly more severe (cycle difference +0.025). With the photographs and the instrument alone, the cycle difference cannot be separated from unrecorded worsening (the latter is estimated by two-phase sampling with experts, §4).
- With the instrument reduced to 1 greedy-decoding answer, the quantiles of the noise floor stuck to the end of the scale, and the quantities that use thresholds degenerated. The quantities registered here use no thresholds.

## 2. Confirmatory tests (half B of the confirmation sites)

- **Data**: of the cross-cycle damages at the confirm sites in `inspection_pairs` and the damages with several photographs from the same day, those that fall in half B by the salted hash of their site (`cgm_ml.eval.audit.half`).
- **Instrument**: E7 (primary), E14 (robustness). `ml/configs/audit.yaml` (greedy decoding and 8 samples). The visible severity of a damage counts only the answers in the family of the recorded type (the code in the same commit as this file).
- **Quantities**: `audit`. AUROC, with the 95% interval of a site-unit cluster bootstrap (B = 10,000, seed 0) and a one-sided p-value (the share of replicates at or below 0.5, `p_above`).
- **Tests (E7)**:
  - **S1-H1 (prerequisite, positive control)**: repairs are visible. For the AUROC of improvement records versus unchanged records (downward change), p_above < 0.05. If this is not met, the instrument is deemed unusable and H2–H4 are not interpreted.
  - **S1-H2**: recorded worsening of concrete cracking is distinguishable in the photographs (AUROC of cracking worsening versus unchanged > 0.5).
  - **S1-H3**: recorded worsening as a whole is distinguishable in the photographs (AUROC excluding the site with the most worsening > 0.5). The site to exclude is determined within half B (the site with the most worsening records).
  - **S1-H4**: recorded worsening of corrosion is distinguishable in the photographs (corrosion AUROC > 0.5).
  - H2–H4 are decided at α = 0.05 with Holm's correction applied to p_above. If a type has fewer than 15 worsening records in half B, that test is not decided (it is removed from the family).
- **Descriptive only**: the whole including the largest site, direction (looks more severe − looks less severe), the cycle difference, the table by type (15 or more worsenings), site × type clusters (10 or more worsenings), the same quantities with E14, the sizes of the strata in the sample for the experts.
- **Interpretation**:
  - H2 supported → for visible damage (cracking), recorded worsening follows the change in the photographs.
  - H4 not supported → changes in the grade of corrosion cannot be distinguished by the change that shows in 1 photograph (they are assigned on grounds that photographs do not show, or through variability in judgment).
  - The clusters are cases for the experts to check; they are not turned into claims about inspectors.
- Whatever the results, everything is reported.

## 3. Execution

```
cd ml && PYTHONPATH=src:../alg uv run --group analysis python -m cgm_ml.eval.audit \
    --confirmatory --config configs/audit.yaml --n-boot 10000 --sample 35 \
    --out ../docs/research/measurements/p1_audit/half_b_n8
```

## 4. Expert check (registered separately)

From the E7 strata of half B (recorded change 3 × visible change 3), 35 damages per stratum are drawn in salted order, and pairs of 2 photographs from the same day are mixed in as controls, about 1 in 10. The workbook is `cgm_ml.expert.change_workbook` (it hides the order of the photographs and does not show the recorded grade either). Inverse-probability weights are used to estimate the shares of "visible worsening that was not recorded" and "recorded worsening that does not show in the photographs". The method of analysis is pre-registered in a separate file before the workbook is handed out.

## Change log

(none)
