# 2026-11-22 — Pre-registration of S7 and S8: differences between sites in recorded change, and carry-over of records (confirm)

> English translation of [`2026-11-22_p1_s7s8_preregistration.md`](../2026-11-22_p1_s7s8_preregistration.md) (sha256 `8bca86529631de79e6614e3c4d4a9ccde06c32ff45dd5822decb5bde48dd2fd4`, as committed in `0188ee1`). Translated on 2026-12-04 for readers who do not read Japanese. The Japanese document is the registered version; where the two differ, the Japanese governs. Labels, numbers, hashes, paths and code are kept as in the original.

> Entry type: `analysis` (pre-registration). Plan: sections 0-3 (S7) and 0-4 (S8) of [../paper/national_plan.md](../../paper/national_plan.md). The code used for the confirmation is commit 197f7e8 (`ml/src/cgm_ml/eval/{panel_forecast,inherit,inherit_link}.py`).
> At the time this file was committed, none of these quantities had ever been computed on the confirm bridges: the hits and misses of the S7 predictions, the S8 agreement rates, or the relation between the two. The exceptions and preparations are the following 4.
> 1. In the exploration of the consequences of S8, for the damages with a photograph pair in half A of confirm (1,922), we looked at the counts in the groups by measured value (測定値): 793 identical down to the numbers, 239 larger, 381 smaller, 398 other, 111 worsening.
> 2. In the S1 confirmation (10/25), we computed the visible change in the photographs of half B for each recorded change. S1 also counted, in both halves, the site × type (種類) clusters in which records of worsening concentrate (in half A, 1 site has 60 cases of c → e for steel cracks (鋼の亀裂)).
> 3. As a preparation, we predicted the confirm keys with models trained on the fit bridges.
>    - Run record: gpu_node on onprem_k8s, job cgm-script-conf-blind-6662064000, commit 0c8bc32 (the working tree still held the user's changes unrelated to this analysis; since then, panel_forecast.py has only had a provenance record added, in e7eee4c).
>    - The confirm outcomes were not written to file (`--omit-outcomes`, [train_on_fit.json](../measurements/p1_panel_forecast/confirm_blind/train_on_fit.json)). Inside the prediction, the outcome function is called only to keep the keys whose grade (程度) is a to e.
>    - From those predictions and the numbers of value keys, we counted the eligible sites ([count_v2.json](../measurements/p1_inherit_link/confirm_blind/count_v2.json)). The count reads only whether a value is present, whether a row is folded, whether it is code 98, the set of predicted keys, and the number of expected events; it reads neither the outcomes, nor the agreement, nor the change in grade.
>    - For worsening, 43 sites (2 or more numbers) and 48 sites (all values); for new damage, 70 and 86. In half B alone, 17 sites for worsening.
>    - **These prediction files are used, as they are, as the expectation** (sha256: worsening `1c95ac39ece50e0bf0378785ba3bf030d76d47a53ec3d1b7c364c56e46e97e05`, new damage `5058553cead192690deaac0cfc303aa18cc1cdfcca01d441fe880a3c7fa98311`, panel `1ccf6ee9a98a693200cca0bbec3d4529c036242b3b2b54e57496b429531afbb5`).
> 4. We had the draft read 2 times by a separate reader (an agent) who had not seen the records. In response to its comments, we revised the following points and reran the analyses on fit with the revised definitions (section 1 below).
>    - how the outcome keys are chosen (not chosen by information from the later inspection), and the handling of folded rows and code 98
>    - how carry-over is counted
>    - the decision (permutation test) and multiplicity
>    - the power estimate
>    - how the expectation is obtained (the predictions made without seeing outcomes are used as they are, and the outcomes are computed from the panel)
>    - the interpretation
> Changes are written only in the change log at the end of this file.

## 1. What the exploration (215 fit bridges) found

These values are under the revised definitions (section 2 below) ([S7 v2](../2026-11-22_p1_s7_v2_exploration.md), [S8](../2026-11-22_p1_s8_exploration.md), [S7 × S8](../2026-11-22_p1_s7s8_link_exploration.md), [link_table.json](../measurements/p1_inherit_link/fit_v3/link_table.json), [link_physical_recal.json](../measurements/p1_inherit_link/fit_v3/link_physical_recal.json), [inherit.json (site unit)](../measurements/p1_inherit/fit_unit/inherit.json)).

- **S7**: the deviation of sites within the same office (SD of the logit) from the out-of-fold predictions of the transition table (type, member (部材), previous grade) is 1.19 (1.01 to 1.41) for worsening and 0.82 (0.72 to 0.95) for new damage.
- **S8**: of the keys with measured values in both cycles, 54.9% are identical down to the numbers. The chance level counted within the same stratum (bridge × type × unit of measurement) is 17.2%, and the difference is +38.2 points (33.0 to 43.5, site-unit bootstrap). For values with 2 or more numbers too: 58.8% versus 17.4%. The agreement rates of offices range from 3 to 70% (9 offices; permutation of office labels, p = 0.0005).
- **S7 × S8** (42 sites):
  - For worsening, the odds ratio per 0.1 of carry-over (2 or more numbers, grade unchanged) was 0.70 (0.60 to 0.86), with a one-sided p = 0.002 from permutation within offices. The coefficient of the site-unit regression was −0.27 (p = 0.015), and the range leaving out 1 site at a time was 0.67 to 0.75.
  - With the expectation from the rich model: 0.74 (0.67 to 0.91, p = 0.002).
  - For new damage: 0.82 (0.74 to 0.98, p = 0.01).

## 2. Population and definitions

- Of the confirm bridges in element panel v1 ([card](../measurements/20261122_element_panel_v1/card.md)), the bridges with `key_coverage >= 0.8`.
- **S7** and **S7 × S8** use all site units of confirm. **S8** uses only half B (`cgm_ml.eval.audit.half`). This is because of exception 1 above.
- **Definitions for S7 × S8** (`cgm_ml.eval.inherit_link`, default values):
  - **Carry-over (primary)**: among keys that have a measured value with 2 or more numbers in both cycles and the same grade, the share that are identical down to the numbers (per site). Keys that, in either cycle, come from a folded row or are filled in from code 98 are not counted.
  - **Outcome keys**: keys with no measured value in the previous cycle. Only keys that, in the previous cycle, come from a folded row or are filled in from code 98 are excluded. Keys that are folded rows or code 98 (grade a) on the 2024 side are kept in both O and E. Outcome keys do not overlap with the carry-over keys.
  - **Outcome**: computed from the panel with `panel_forecast.outcome`.
  - **Expectation**: the prediction files of preparation 3 above, from the models trained on fit (transition table, rich model). If a sha256 differs from the ones above, the run is stopped.
  - **Eligible sites**: 20 or more value keys (2 or more numbers, both cycles) and 5 or more expected events under the transition table (decided only by quantities that do not look at outcomes). L-H1 to L-H3 use the same set (`--eligibility-expectation table`).
  - **Office**: a site's office is the office that holds the most of its keys. Offices with fewer than 2 eligible sites are left out of the key-level model. The test-OOD offices (11 and 12) also enter under the same rule.
- Effects are expressed per 0.1 of carry-over (the effect per SD varies with the sample, so it is descriptive only).

## 3. Confirmatory tests

### S7 (differences between sites in recorded change, all confirm sites)

- `cgm_ml.eval.panel_forecast --confirmatory` (5 folds by site unit, seed 0). The model that includes the office (context) is not used.
- **S7-H1**: for worsening, with the out-of-fold predictions of the transition table as the offset, the lower bound of the 95% profile-likelihood interval for the SD of the site random intercepts within the same office is greater than 0.5 (0.5 is the size at which the odds of the sites at the 2.5th and 97.5th percentiles differ by a factor of about 7).
- **S7-H2**: the same for new damage.
- H1 and H2 are each decided on their own. Judging from the lower bounds in fit (1.01 and 0.72), they are likely to pass; they are checks that a large effect replicates.
- Sensitivity: the same quantity with the transition table after calibration (table_recal) as the offset.
- Descriptive only: the differences in AUROC, log loss and calibration, and the plan's pass conditions (`pass_marks`). For the judgement on S7 at gate 0 of the plan, the `pass_marks` of `physical_recal_minus_table_recal` for new damage are used. Worsening is descriptive only.

### S8 (carry-over of records, half B, site-unit bootstrap)

- `cgm_ml.eval.inherit --confirmatory --half B --cluster unit`.
- **S8-H1**: for keys with measured values in both cycles, the lower bound of the 95% interval (site-unit bootstrap, 1,000 resamples, seed 0) of "agreement rate − chance level" within the same stratum is greater than 0.
- **S8-H2**: the same for values with 2 or more numbers.
- **S8-H3**: the differences in agreement rate between offices exceed the differences between sites. The one-sided p of a test that permutes office labels among sites (2,000 permutations, offices with 2 or more sites) is below 0.025.
- The plan's S8 conditions (agreement of 50% or more; a spread of 30 points or more across offices with 200 or more keys) are judged on the point values and reported. If they are not met, this is written in the plan's progress table.
- Descriptive only: agreement of grade, agreement of grade and grading factors (判定要因), the table by type, and the spread across offices within type. The consequences of S8 (photographs) are not computed in this registration.

### S7 × S8 (carry-over and worsening recorded on other keys, all confirm sites)

- `cgm_ml.eval.inherit_link --confirmatory`. The expectation is the prediction files of preparation 3; the outcomes come from the panel.
- **Primary test L-H1**: for worsening, the key-level coefficient per 0.1 of carry-over (transition-table expectation, office fixed effects) is negative.
  - Decision: supported if the one-sided p of a test that permutes carry-over among sites within offices (2,000 permutations, seed 0; permutations in which the fitting fails are counted on the extreme side) is **below 0.025**.
  - Interval: a bootstrap that resamples sites within offices (1,000 resamples).
- **Secondary tests** (decided only when L-H1 is supported; Holm, one-sided 0.025):
  - L-H2: the same quantity as L-H1, with the expectation from the rich model (physical_recal).
  - L-H3: the coefficient of the site-unit regression (log((O+0.5)/(E+0.5)) on carry-over and office, weighted by E) is negative. p from the same permutation.
- If there are fewer than 20 eligible sites, or fewer than 20 sites in the key-level model, the tests are not decided and are descriptive only (the preparatory count found 43 sites).
- **Descriptive only**:
  - new damage
  - other ways of counting carry-over
  - the correlation across sites and the rank correlation within offices
  - the range leaving out 1 site at a time, and the value without the site with the most events in the model
  - the value without offices 11 and 12
  - the value for half B only
  - the value under the old rule (`--outcome-keys either --keep-folded`)

## 4. Power and interpretation

- **Power**: 43 eligible sites (preparatory count). From the interval in fit, the standard error of the coefficient is about 0.09 per 0.1, and at one-sided 0.025 with 80% power, effects as weak as an odds ratio of about 0.78 per 0.1 can be detected. The fit value of 0.70 is on the stronger side of the 8 variants explored (2 expectations × 4 ways of counting), so we expect a smaller effect in confirm.
- **Interpretation of L-H1** (p from the permutation, interval from the bootstrap):
  - Supported (p < 0.025): the more a site carries numbers over, the less likely worsening is to be recorded on other keys.
  - Same direction but weak (p ≥ 0.025, interval below 1): the direction is the same, but it does not reach the primary decision.
  - Undetermined (p ≥ 0.025, interval contains both 1 and the fit value 0.70): it cannot be judged at the size of confirm.
  - Does not replicate (p ≥ 0.025, interval contains 1 and does not contain 0.70): the relation in fit did not replicate in confirm.
- **Interpretation of the secondary tests**:
  - If L-H1 is supported and L-H2 is not supported, we could not show that the relation remains even under an expectation that includes the bridge attributes and the surrounding record.
  - If L-H3 is not supported, the relation could not be confirmed at the site-unit level (look at the range leaving out 1 site at a time).
- **What cannot be said**:
  - From the records alone, "a recording practice that carries the previous record forward" cannot be separated from "sites where the damage really is stable (or was judged to be so)".
  - Even for values with 2 or more numbers, the chance level within the same stratum is 17%, and chance agreement is not rare (only the dimensions for spalling and rebar exposure (剥離・鉄筋露出) are at 1%).
  - The relation is written up as an association that does not determine the mechanism.
- **Interpretation of S7 and S8**:
  - If S7-H1 and H2 are not supported, the differences between sites in recorded change are not as large in confirm as in fit.
  - S8-H3 only shows that the agreement rate of the records differs by office; it does not show that this is due to the recording practice. This is because the mix of damage types differs from office to office, and the chance level also differs by type, from 1 to 53%. It is read together with the spread across offices within type.
- **Headline and correction**: the candidates for the headline are S7-H1 and L-H1. No multiplicity correction is made across S7, S8 and S7 × S8 (they are reported as separate questions).
- **How it is written**: we do not write that these are inspectors' errors. Neither sites nor offices are named, and they are not ranked. Before anything goes outside, we check with Prof. Chun (全先生). Whatever the results, everything is reported.

## 5. Rules for failures

- If the fitting of a model after calibration fails, that model drops out automatically (it remains in `failed_models`). Tests that use it are not decided. The seed is not changed.
- If the key-level fitting on the observed values for L-H1 to L-H3 does not converge (`converged` is false), that test is not decided.
- Only when a job dies because of a machine fault or the like is it rerun, with the same commit and the same inputs. There are no reruns after the results have been seen.
- The output's `provenance` keeps the sha256 of the inputs (panel, predictions), the digest of the SALT, and the sha256 of the code (in all 3 modules).

## 6. Execution (gpu48_node on onprem_k8s, `render_jobs.py script --project ml`)

```
P=../data/derived/inspection_vlm/v1; M=../docs/research/measurements; B=$P/s7_predictions_confirm_blind
H="worse=1c95ac39ece50e0bf0378785ba3bf030d76d47a53ec3d1b7c364c56e46e97e05 new=5058553cead192690deaac0cfc303aa18cc1cdfcca01d441fe880a3c7fa98311"
python -m cgm_ml.eval.panel_forecast --confirmatory --name unit.json --out $M/p1_panel_forecast/confirm \
    --models table table_recal context_no_office physical physical_recal \
    --compare physical_recal:table_recal --heterogeneity table table_recal
python -m cgm_ml.eval.inherit --confirmatory --half B --cluster unit --out $M/p1_inherit/confirm_half_b
python -m cgm_ml.eval.inherit_link --confirmatory --predictions $B --predictions-sha256 $H --expectation table \
    --n-perm 2000 --n-boot-or 1000 --drop-offices 11 12 --out $M/p1_inherit_link/confirm
python -m cgm_ml.eval.inherit_link --confirmatory --predictions $B --predictions-sha256 $H --expectation physical_recal \
    --eligibility-expectation table --n-perm 2000 --n-boot-or 1000 --out $M/p1_inherit_link/confirm
python -m cgm_ml.eval.inherit_link --confirmatory --half B --predictions $B --predictions-sha256 $H --expectation table \
    --name link_table_half_b.json --out $M/p1_inherit_link/confirm
python -m cgm_ml.eval.inherit_link --confirmatory --predictions $B --predictions-sha256 $H --expectation table \
    --outcome-keys either --keep-folded --name link_table_old_rule.json --out $M/p1_inherit_link/confirm
```

## Change log

- 2026-11-22 (during the runs): when 4 of the 6 runs in §6 (S8, L-H2, half B, old rule) were placed on cpu_node_2 and cpu_node, they stopped at the node check inside the job (which accepts only gpu48_node or gpu_node), before reading any data. As the rule in §5 says, they were rerun on gpu48_node with the same commit (197f7e8) and the same inputs. S7 and L-H1 ran on gpu48_node from the start. The check script was fixed in fb55ab4.
