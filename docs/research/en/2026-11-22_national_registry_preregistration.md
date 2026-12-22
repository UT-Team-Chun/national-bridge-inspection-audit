# 2026-11-22 — National forecast registry (version 0) and rules for scoring

> English translation of [`2026-11-22_national_registry_preregistration.md`](../2026-11-22_national_registry_preregistration.md) (sha256 `e3ce6ebb9ac73ef86b8f2adfbc43de9327cd6438b9cccf057437d18fc19ae3a3`, as committed in `6a30dc9`). Translated on 2026-12-04 for readers who do not read Japanese. The Japanese document is the registered version; where the two differ, the Japanese governs. Labels, numbers, hashes, paths and code are kept as in the original.

> Entry type: `analysis` (pre-registration). Plan: add-on 1 of [../paper/national_plan.md](../../paper/national_plan.md) (deposit national forecasts first and score them with inspections published later).
> **At the time of this registration, xROAD returns the FY2024 list of bridges but refuses the FY2024 forms (10 to 12) for every bridge with 400 (fiscal year out of range).** This was confirmed on 11/22, in the preliminary survey and the fetch job, by the record requests themselves (`fy2024_reports_open` is false in the fetch record `sample.json`). No one has seen the FY2024 records that the forecasts target. (Corrected on 2026-11-23 to "we have not seen them"; see the change log.)
> Code: `ml/src/cgm_ml/eval/registry.py` (forecasts), `alg/scripts/s_20261122_xroad_registry_fetch.py` (fetching the inputs). The forecast file itself (which includes the bridge locations) is kept on the NAS; its sha256 is recorded in [national_registry/v0/manifest.json](../measurements/national_registry/v0/manifest.json), which is committed and pushed. **The time of this push is the time of deposit.**

## 1. What was forecast (version 0)

- **Bridges**: 128 bridges chosen in salted order from the 788 bridges of the Ministry of Land, Infrastructure, Transport and Tourism's Tohoku Regional Development Bureau that were inspected in both FY2019 and FY2024. Bridges seen in the preliminary survey were excluded. Because fetching runs under a per-day upper bound, only bridges whose FY2019 forms 0, 11 and 12 were complete at the time of deposit are included. Kinki and Kyushu (150 bridges each) and the rest of Tohoku will be deposited as version 0.1, under the same rules, as soon as they are complete.
- **Inputs**: only those bridges' FY2019 form 11 (main members) and form 12 (other members). The key of an element row is (bridge, span, member code, element number, damage type), and rows with the same key are collapsed to the most severe grade. Rows for elements without damage (type NON) are not used.
- **Forecast**: the probability that a key graded b to d in FY2019 is recorded as more severe on that type's scale in FY2024 (**worsening**, 18,640 keys).
- **New damage is not included in version 0.** xROAD writes an element without damage as 1 NON row rather than as one row per type (about 4 in 10 of the keys of the version 0 bridges). Its definition therefore does not line up with Kanto's new damage, which is per "element × type". In version 0.1 it will be defined at the element level (whether any damage is recorded in FY2024 on an element without damage) and deposited before the FY2024 forms open.
- **Models** (trained on all keys with key_coverage 0.8 or more in the Kanto element panel, FY2019 → FY2024):
  - `table`: the rate per damage type × member × previous grade, shrunk toward coarser strata.
  - `record`: gradient boosting. It uses the type, member, previous grade, whether a measured value exists, the previous surrounding record, and the element's position and neighboring elements. Office and bridge attributes are not used.
- Apart from NON, every damage type name matched Kanto's. For member codes, 96% of keys had a code that occurs in Kanto.

## 2. Scoring (only once, after the FY2024 forms are published)

- **Fetch**: the FY2024 forms 11 and 12 of the same bridges are fetched under the same rules (at most 1 request per second, the per-day upper bound, caching).
- **Matching**: bridges where the share of FY2019 typed-row keys also found in FY2024 is below 0.8 are excluded, as their element numbers are taken to have been renumbered (the same criterion as Kanto). Keys not found are excluded and their number is reported. Elements that have only NON in FY2024 (damage gone, for example through repair) are treated as grade a.
- **Outcome**: computed with the definition above (`registry.outcome`).
- **Metrics**: AUROC, log loss, Brier, calibration slope and intercept. Intervals by bridge bootstrap (2,000 replicates, seed 0).
- **Test R-H1** (primary): for worsening, the lower bound of the 95% interval of the AUROC of `table` is greater than 0.60 (in the Kanto confirm: 0.718, 0.652 to 0.768).
- **Descriptive only**: the AUROC of `record` and its difference from `table` (in the Kanto confirm, the model corresponding to `record` fell below the transition table), calibration (national base rates may differ from Kanto's), and the comparison with the Kanto confirm.

## 3. National replication on the same data

With the records of the 2 cycles fetched for scoring, the 2 findings confirmed in Kanto are examined nationally. They are reported as questions separate from R-H1, without correction.
- **N-S7**: for worsening, the lower bound of the SD of the bridge random intercept with the `table` forecast as offset (within offices, adaptive quadrature, profile likelihood) is greater than 0.5 (1.17 in the Kanto confirm). The office is office_value in form 0.
- **N-S8**: on keys with a measured value in both years, the lower bound of the 95% interval (bridge bootstrap) of the difference between the share identical down to the number and the chance level within the same stratum (bridge × type × unit) is greater than 0 (+42 points in the Kanto confirm). Differences between offices are examined by permuting the office labels across bridges (descriptive).

## 4. Interpretation

- If R-H1 is supported, the regularities of the records learned in Kanto (which types, members and grades tend to be recorded worse) also hold for later inspections in Tohoku.
- If R-H1 is not supported, the way worsening is recorded differs between regions (in recording practice, or in regional differences in deterioration).
- Wording: we do not describe it as inspector error. We do not name offices and do not rank them. Before anything goes out, we check with Prof. Chun (全先生). In line with the xROAD terms of use (Article 12, paragraph 2), we publish only the results of the analysis, never the records themselves. The source is given as "National Road Facility Inspection Database" (全国道路施設点検データベース).

## 5. Version 0.1 (added on 2026-11-23; the FY2024 forms are not open)

> Code: `ml/src/cgm_ml/eval/registry_elements.py` (`build` for the forecasts, `cv` for the Kanto cross-validation), `ml/src/cgm_ml/eval/registry_score.py` (scoring), and the `no-damage` step of `ml/src/cgm_ml/datasets/element_panel.py`. The deposit manifests are kept in [national_registry/v0.1/](../measurements/national_registry/v0.1/). The scoring code, too, is committed while not a single FY2024 form exists. Before the deposit, a fresh agent read the code and this section independently, and its comments were incorporated (see the change log).
> **1st deposit (2026-11-23)**: 150 Tohoku bridges (including the 128 bridges of version 0) and 136 Kinki bridges. New damage: 60,542 elements; worsening: 41,739 keys. The sha256 of the registry file is `d849b24794567c6bc29756d57e7dced4c33db4fd00e388c2adb3c372c3b35ffd` (the file is kept on the NAS). The 18,640 forecasts of version 0 are included with the same values. In the last fetch (started 2026-11-22T15:06Z), the FY2024 forms were closed. The remaining 14 Kinki bridges and the 150 Kyushu bridges will be deposited with the same code as soon as they are fetched.
> **2nd deposit (2026-11-23)**: to the remaining 14 Kinki bridges and the 150 Kyushu bridges were added 150 bridges each from Chugoku, Shikoku, Chubu, Hokuriku and Hokkaido, and 73 Okinawa bridges (all bridges on both the FY2019 and the FY2024 lists). The registry covers 9 regions and 1,273 bridges: 195,092 new-damage elements and 134,277 worsening keys (including the 1st deposit). The sha256 of the registry file is `1d21729880fa8548439ce8329a803f55b45b1382afe60d07f9a1c04e6dc92fb4` (the file is kept on the NAS; the manifest is in [national_registry/v0.1b/](../measurements/national_registry/v0.1b/)). The 18,640 forecasts of version 0 and the 102,281 forecasts of the 1st deposit are included with the same values for every model. In the fetch (started 2026-11-23T01:17Z), the FY2024 forms were closed. Up to this deposit, the only FY2024 items requested were the bridge list (`/list/2024`, 85 requests) and forms (`/report/2024/…`, 13 requests, all 400); not a single PDF or photograph has been requested.

### 5.1 What was added

- **New damage (element level, `new_element`)**: the probability that an element without damage in FY2019 (only a NON row, or all typed rows at a) is recorded at b to e in any typed row in FY2024.
  - An element is (bridge, span, member code, element number). The span includes its subdivision (Kanto's span subdivision number (径間分割番号); xROAD writes it in the span number, in the form 1-1).
  - Rows without a damage type are not treated as element rows (xROAD's "not visible" (不可視), and Kanto's rows without a damage type code). Rows whose grade is not a to e are not used for the outcomes.
- **Climate**: `record_climate` is added for both outcomes. It is `record`'s features plus 4 climate normals of the bridge (annual mean temperature, daily minimum temperature in January, annual precipitation, maximum snow depth). The source is the climate normals mesh of the National Land Numerical Information (G02, 2022 edition). For xROAD bridges, the 3rd-order mesh is looked up from the coordinates in the facility ID.
- **Recalibrated versions** (`record_recal` and `record_climate_recal` for new damage): fitted by a logistic regression of the outcome on the logit, using forecasts from a 3-fold split by bridge within Kanto. The ranking does not change, so the AUROC is the same as the original. Used as descriptive only.
- **Regions**: Kinki and Kyushu (150 bridges each) and the rest of Tohoku (22 bridges) are deposited as they are fetched, with the same code and the same training.
  - Before the 2nd deposit (2026-11-23), Chugoku, Shikoku, Chubu, Hokuriku and Hokkaido (150 bridges each) and Okinawa (73 bridges) were added. The bridges were chosen the same way: the bridges on both years' lists were sorted in salted-hash order and taken from the top. The scoring and tests in sections 5.3 to 5.6 are done on all deposited bridges. Values for only the 3 regions named first (Tohoku, Kinki, Kyushu) are given as descriptive.
  - Each later deposit is checked to hold every forecast of the earlier deposits with the same values (`agreement` in the manifest). The worsening `table` and `record` for the 128 Tohoku bridges of version 0 also come out with the same values.
  - If the last fetch cannot confirm that the FY2024 forms are closed, no deposit is made (`build` stops).

### 5.2 Training for new damage (Kanto)

- The element panel's rows are typed keys only, so elements without damage at both inspections are not in the panel (the same reason as [the S7 new-damage correction](../2026-11-22_p1_s7s8_confirm_results.md)). The `no-damage` step of `element_panel` writes the code-98 elements and each bridge's element match rate to a separate file, and the elements are built by combining these with the panel rows.
- Bridges: bridges that have a role and for which at least 8 in 10 of the previous elements are also found in FY2024 (544 bridges). There are 154,752 elements without damage; training uses the 148,692 of them that also appear in FY2024 (rate at which damage appeared: 8.4%).
- Features: computed the same way for both sources. Only the previous record is used, and shares are counted over graded elements only.
  - Member code.
  - Element position (position within the member's grid, whether it is at an edge).
  - Neighboring elements above, below, left and right (number found, number damaged, most severe grade).
  - The same member within the span (share damaged, most severe grade).
  - Bridge (share of damaged elements, number of d and e keys counted as 1 per type, number of elements).
  - Office and bridge attributes are not used.
- Models: `table` (rates per member code shrunk toward the overall rate), `record` (gradient boosting), `record_climate`.
- Kanto cross-validation (exploratory, 539 bridges, 12 offices): the split by office is the one closer to national scoring, which predicts regions not seen.

| AUROC (95% interval) | 5-fold by bridge | 5-fold by office |
|---|---|---|
| `table` | 0.602 (0.556 to 0.640) | 0.506 (0.453 to 0.566) |
| `record` | 0.697 (0.655 to 0.750) | 0.637 (0.580 to 0.693) |
| `record_climate` | 0.769 (0.722 to 0.818) | 0.704 (0.670 to 0.745) |
| Climate difference (overall AUROC) | +0.072 (0.021 to 0.118) | +0.067 (0.012 to 0.126) |
| Climate difference (AUROC over pairs within the same office only) | +0.048 (−0.016 to 0.101) | +0.069 (0.017 to 0.114) |

- Calibration slope: 0.51 (by bridge) and 0.30 (by office) for `record`. After recalibration, 1.24 and 0.42.
- Per-member rates hardly transfer to other offices (0.506). Which members tend to have new damage recorded differs between offices.
- In the split by bridge, the 1 km mesh climate can act as a marker pointing to nearby bridges of the same office. The split by office is therefore used for the climate reference value.

### 5.3 Scoring (only once, after the FY2024 forms are published)

- Code: `registry_score --deposit <manifest> <registry> ...`. All deposits are passed, oldest first.
  - It stops if the sha256 of a registry file differs from the value in the committed manifest.
  - A deposit made when the FY2024 forms were open (when they could not be confirmed closed) is not used.
  - Each forecast takes, per model, the value from the first deposit that held it.
  - It stops if there is no version 0 deposit.
- Fetch: under the same rules as section 2 of version 0, the FY2024 forms 0, 11 and 12 of all deposited bridges are fetched (`--year 2024 --registries` in the fetch script).
- Parsing: the FY2024 rows are read in the same way as FY2019.
  - Rows without a damage type are not treated as element rows.
  - Rows whose grade is not a to e count toward the match rate but are not used for the outcomes.
  - Bridges without an FY2024 form 11 are not scored. Bridges missing only form 12 are scored with the form 12 rows of both years excluded.
  - If the format of the FY2024 forms has changed (field names, how spans or element numbers are written; for example, a position code attached to the element number), only the reading part may be fixed. The fixed code is committed before a single outcome is computed. The rules in this section are not changed.
- Worsening (section 2 of version 0, specified in detail before the data are seen):
  - The match rate has the same definition as for the Kanto panel: the share of FY2019 typed-row keys also found as typed-row keys in FY2024. Bridges below 0.8 are excluded.
  - The FY2024 grade is the most severe among the graded rows with the same key.
  - If the key has no graded row and the element has a NON row, the grade is a (the same as the substitute value for code 98 in the Kanto panel). This also holds when a NON row and a row of another type are on the same element.
  - Keys that match none of these are excluded as "not found".
- New damage:
  - Match rate: bridges where the share of FY2019 elements (including NON) that also appear in FY2024 is below 0.8 are excluded.
  - Outcome: 1 if an element without damage in FY2019 is at b to e in any typed row in FY2024; 0 if it has a graded row (NON, or a row at a) and no b to e.
  - Elements that do not appear in FY2024 and elements with only ungraded rows are excluded.
- Excluded forecasts are counted and reported by reason (bridge not fetched, form missing, renumbered, not found, no grade).
- Metrics and intervals: the same as version 0 (AUROC, log loss, Brier, calibration slope and intercept; intervals by bridge bootstrap, 2,000 replicates, seed 0). Values per region are also given (descriptive).

### 5.4 Tests

- **R-H1** (unchanged from version 0): on the forecasts of the version 0 deposit (the keys of the 128 Tohoku bridges, version 0 values), the lower bound of the 95% interval of the AUROC of the worsening `table` is greater than 0.60.
- **R-H1-all**: the same condition on all deposited worsening keys.
- **R-H2** (primary for version 0.1): for new damage, the lower bound of the 95% interval of the AUROC of `record` is greater than 0.55. The threshold was set from the office-held-out cross-validation in Kanto (0.637, 0.580 to 0.693).
- **R-H3**: for new damage, the lower bound of the 95% interval of the difference between `record_climate` and `record` in the AUROC counted only over pairs within the same region (each of the 9 deposited regions) is greater than 0. The interval is from a bootstrap that resamples bridges within each region (2,000 replicates, seed 0).
  - Nationally, the 4 climate values almost determine the region. A difference in the AUROC pooled over regions would mix in whether the ordering of the regions' base rates was predicted, so the comparison is made within regions only.
  - The Kanto reference value is the within-office difference in the office-held-out cross-validation, +0.069 (0.017 to 0.114). Kanto's climate range is narrow, so nationally this is extrapolation. Hokkaido and Okinawa lie far outside Kanto's climate range.
- The 4 are reported as separate questions, without correction for multiplicity.
- Descriptive only: the difference between `table` and `record`, calibration and log loss, values per region, the climate difference pooled over regions, and `record_climate` for worsening.

### 5.6 Additional national replication (N-S7-new, added on 2026-11-23)

- N-S7 of section 3 is also applied to new damage (element level). On the new-damage elements whose FY2024 outcome is determined, with the deposited `table` forecast as offset and a fixed shift for each office, the SD of the bridge random intercept is estimated (adaptive quadrature, profile likelihood; the same computation as `random_intercept_unit_within_office` in `panel_forecast.heterogeneity`, with the bridge as the unit).
- The office is `office_value` in the FY2019 form 0 (23 offices for the 286 bridges of the 1st deposit). Forecasts for bridges without form 0 are excluded and their number is reported. N-S7 of section 3 (worsening) is computed with the same construction (`site_spread` in the scoring code).
- Decision: the lower bound of the 95% interval of the SD is greater than 0.5. Reported as a question separate from R-H1 to R-H3 and N-S7, without correction.
- Kanto fit bridges (exploratory; 10 offices, 243 bridges, 81,519 elements without damage): 1.20 (1.08 to 1.34) at the bridge unit, 1.00 (0.87 to 1.17) at the site unit. Using the surrounding record or climate as offset hardly shrinks it (1.15 and 1.14 at the bridge unit). Output: [kanto_sites_fit.json](../measurements/national_registry/v0.1/kanto_sites_fit.json).
- Descriptive: the value with `record_recal` as offset.
- Interpretation: if supported, what was seen on the Kanto elements, "even with the same record and the same office, how readily new damage is recorded differs greatly between bridges", also occurs in later inspections in other regions of the country. This is either recording practice or site differences that do not show in the records; this test alone cannot separate them.

### 5.5 Interpretation

- If R-H2 is supported, which elements without damage will have damage recorded at the next inspection can be predicted across regions from what surrounds them in the previous record (the same member, neighboring elements, the bridge).
- If R-H3 is supported, the climate effect learned in Kanto also transfers to differences within other regions (coast versus mountains, more or less snow). If not supported, the climate effect seen in Kanto may have been another difference that overlaps with climate.
- The previous Kanto inspection is "roughly FY2019", and the inspection interval varies. In xROAD it is exactly 5 years. This mismatch mainly affects calibration and has little effect on the AUROC.
- Wording as in section 4.

## 6. Version 1 (FY2026, blind; added on 2026-12-01)

> For versions 0 and 0.1, we had not seen FY2024 at the time of scoring, but it had been published (2026-11-23 in the change log). Version 1 is deposited at a time when xROAD has not yet released the FY2026 list of bridges. The FY2026 inspections are under way; their results have not been published, and we have no way to see them (the inspectors and the road administrators have seen them). Scoring is done only once, after the FY2026 list and reports are published (expected around November 2027) (section 6.2).
> Code:
> - Fetch: `alg/scripts/s_20261130_xroad_registry_v1_fetch.py`
> - Forecasts: `build --national-scored` in `ml/src/cgm_ml/eval/registry_elements.py`
> - Scoring: `ml/src/cgm_ml/eval/registry_score.py` (the fiscal years are read from the manifest)
>
> The deposit manifest is placed in national_registry/v1/, and the time of the commit and push is taken as the time of deposit. Because the author can set the commit time, the sha256 of the manifest is also sent to OpenTimestamps (a public record of timestamps; only the hash is sent), and the proof (`.ots`) is placed in the same folder ([TIMESTAMPS.md](../measurements/TIMESTAMPS.md)). Before the deposit, a fresh reader is asked to read this section and the code.
>
> Version 1 is made as a single deposit. If the fetch is overtaken partway through by the publication of the FY2026 list, nothing is deposited (`build` stops once the list opens). If the fetch remains stopped partway through, for example at the upper bound, nothing is deposited either (`build` stops). If it has to be split into 2, the earlier registry is passed to the later deposit with `--previous`, and all committed version 1 manifests are passed to scoring. A deposit is committed and pushed within 24 hours of being built.

### 6.1 What is deposited

- **Bridges**: from the bridges on the FY2021 list of the 9 regional development bureaus and equivalent bodies other than Kanto, up to 300 bridges each in salted order (salt `national-registry-v1`) (for Okinawa, all bridges on the list). Increased from 150 bridges for the power of the primary test (section 6.4, 2026-12-02).
  - Bridges in the version 0 to version 0.1b deposits and bridges from the preliminary survey are excluded.
  - Their inspection year differs from that of the confirmation cohort (FY2025) bridges, so they hardly overlap. Overlapping bridges are not excluded (the question is different). The number that overlap is reported.
- **Inputs**: those bridges' FY2021 forms 0, 11 and 12 (JSON).
- **Forecasts**: FY2026 outcomes predicted from FY2021 records.
  - New damage: element level (the same definition as section 5.1).
  - Worsening: key level (the same definition as version 0).
- **Models trained in Kanto**: the same construction as version 0.1 (`table`, `record`, `record_climate`, `record_recal`, `record_climate_recal`). However, the worsening features are computed using all of Kanto's previous keys (`registry.kanto_rows(all_keys=True)`).
  - Version 0.1 computed the features from keys present in both cycles only. It also used keys whose grade had been substituted from code-98 rows. Both depend on the records of the later year (2026-11-23 in the change log).
  - In version 1, keys with substitute values are dropped, keys absent from the later year are also included in the features, and training uses only keys with an outcome.
  - If the Kanto inputs (element panel, elements without damage, bridge matching) do not have the same sha256 as in the version 0.1b manifest, no deposit is made (`--kanto-reference`, mandatory in version 1). The Kanto climate table cannot be checked, because version 0.1b did not record its sha256. It is recorded in the version 1 manifest.
  - The library versions (the scikit-learn version and the sha256 of `ml/uv.lock`) are recorded in the manifest. Gradient-boosting output can change between versions.
- **Models trained nationally** (new): their names end in `_national`.
  - The training data are the results of scoring versions 0 to 0.1b against FY2024 (FY2019 records and FY2024 outcomes; 1,092 bridges, 151,042 new-damage elements, 101,086 worsening keys).
  - The construction is the same as for the models trained in Kanto (`table`, `record`, `record_climate` and the recalibrated versions).
  - The file of scored rows is the one with sha256 `e3c89f7195c43f63c996d33f59fc0d5798a3888828c123d88f4688991f1b7961` (`--national-scored-sha256`, mandatory in version 1). If it differs, no deposit is made.
  - Unless the previous (FY2019) record is found for every scored row, no deposit is made. This keeps the training data from shrinking silently because forms are missing from the stored copies.
  - If the training bridges and the forecast bridges overlap, no deposit is made.
  - The number of forecast bridges within 100 m of a training bridge (separate bridges for the up and down lines, or re-surveyed coordinates) is written in the manifest.
  - The number of overlaps with the bridges of the confirmation cohort is also written in the manifest (`--report-overlap`).
- **Blind check**:
  - At every fetch, whether the FY2026 list is open is queried, bypassing the cache, and the time is recorded. If it is open, neither fetching nor depositing is done. If the query fails, the process stops, since it is not known whether the list is open. (Revised on 2026-12-04: the list is treated as open when 1 or more facilities are on it. See the change log.)
  - Just before the deposit, it is queried once more (the fetch's `--check-only`, 1 request).
  - If the last time the list was confirmed closed is more than 72 hours earlier, no deposit is made (`build` stops).

### 6.2 Scoring (only once, after FY2026 is published)

- **When**: from April 2027, whether the FY2026 list has opened (whether 1 or more facilities are on it; revised on 2026-12-04) is queried only once a month.
  - Once it has opened, the FY2026 reports of the version 1 bridges are fetched under the same rules as version 0.1 (at most 1 request per second, the per-day upper bound).
  - Scoring is done only once, at the point when every report of the version 1 bridges has been fetched or found not to exist. After March 31, 2028, it is done only once, with the bridges fetched by then.
  - If only some regions have been published, we also wait until this deadline. Bridges in regions not published by the deadline are counted as "not fetched" and reported per region.
- **Rules**: the same rules as section 5.3, with only the fiscal years replaced by FY2021 and FY2026.
  - The scoring code reads the fiscal years from the deposit manifest and does not score deposits with different years together. It stops if there is not a single usable deposit.
  - Bridges not on the FY2026 list (for example, bridges re-inspected in FY2025) are counted as "not fetched". The number of version 1 bridges on the FY2025 list (stored copy) at the time of deposit is written in the manifest (`--report-listed 2025`; only the list is used, and the records are not looked at).
- **Parsing**: FY2026 is expected to be scored from the PDFs of the complete report set (the form JSON and photographs are published in a later year). Parsing is the same as for FY2024 (`xroad_pdf`).
  - If the layout of the FY2026 PDFs has changed, only the reading part may be fixed. Only structural counts (the same 3 thresholds as in section 2 of [the confirmation cohort pre-registration](2026-11-30_national_s1_confirm_preregistration.md)) are used for that judgement, and the recorded grades are not looked at.
  - The fixed code is committed before a single outcome is computed.
- **Metrics and intervals**: the same as section 5.3.
- **When the numbers are too small**: R1-H1 to R1-H3, N1-S7 and N1-S7-new are not decided if fewer than 300 bridges could be scored for that outcome (worsening or new damage) or fewer than 200 forecasts have outcome 1; only the estimate and interval are written. N1-S8 uses pairs of measured values, so this lower bound does not apply to it; the numbers of pairs and bridges are given alongside.
- **Expected numbers**: the share of bridges that appear again on the list 5 years later was 95% for FY2019→2024 and 89% for FY2020→2025 (counted from the stored lists). Of the roughly 2,400 version 1 bridges (8 regions × 300, plus Okinawa), around 9 in 10 are expected to be on the FY2026 list, and after the match-rate condition about 1,900 bridges are expected to be scorable.

### 6.3 Tests

- **R1-H1**: for worsening, the lower bound of the 95% interval of the AUROC of the Kanto-trained `table` is greater than 0.60 (a replication of R-H1-all; supported in FY2024 with 0.704).
- **R1-H2**: for new damage, the lower bound for the Kanto-trained `record` is greater than 0.55 (a replication of R-H2; supported in FY2024 with 0.676).
- **R1-H3-new (primary)**: for new damage, the nationally trained `record_climate` predicts better **within the same region** than `record`, the Kanto-trained model that predicted FY2024 best.
  - The AUROC is counted only over pairs within the same region (each of the 9 deposited regions) and pooled over regions (the same construction as R-H3, `within_strata`). A nationally trained model can also learn how likely damage is in each region (3.3 to 16.0% in FY2024). A difference in the AUROC pooled over regions would mix that in.
  - Decision: the lower bound of the 95% interval of the difference between the 2 AUROCs is greater than 0. The interval is from a bootstrap that resamples bridges within each region (2,000 replicates, seed 0).
- **R1-H3-worse**: for worsening, the same comparison (nationally trained `record_climate` against Kanto-trained `record`, within the same region). For worsening, the Kanto `record` predicted best according to the cross-validation retrained with the same construction as version 1, and its difference from `record_climate` is small (0.004 pooled over regions, 0.006 within regions). The within-region value of `table` has not been computed.
- **N1-S7, N1-S7-new, N1-S8**: replications of sections 3 and 5.6 on FY2021→2026.
- Decisions are made only when the numbers in section 6.2 are sufficient. As in version 0, each is reported as a separate question, without correction for multiplicity. The primary test is R1-H3-new.
- Descriptive only:
  - The difference pooled over regions.
  - Differences for the other combinations (within regions and pooled: nationally trained `record_climate` versus Kanto `record_climate`, national versus Kanto `record`, `table` versus `table`, national `record_climate` versus `record`).
  - Calibration and log loss.
  - Values per region.
  - The within-region climate difference (the same construction as R-H3).
  - The within-office comparison (nationally trained `record_climate` versus Kanto `record`; the office from the FY2021 form 0). Because the 1 km climate values can tell offices apart, this shows whether the within-region gain comes from per-office likelihood or from ranking within offices.

### 6.4 Basis for the decisions (exploration on the FY2024 registry)

On the registry scored against FY2024, a cross-validation with the bridges split into 5 folds was run (`registry_elements cv-national`, [cv_national.json](../measurements/national_registry/v1_prep/cv_national.json)).
- The Kanto models for worsening were retrained, as in version 1, with features using all previous keys (`record` 0.716; the deposited version 0.1 value is 0.697).
- The Kanto models for new damage are the deposited version 0.1 forecasts.

| Nationally trained `record_climate` − Kanto-trained `record` | Pooled over regions | Within regions | Direction per region |
|---|---|---|---|
| New damage (Kanto 0.676, national 0.756) | +0.079 (+0.044 to +0.116) | +0.047 (+0.010 to +0.081) | Positive in 8 of 9 regions |
| Worsening (Kanto 0.716, national 0.781) | +0.065 (+0.041 to +0.090) | +0.079 (+0.047 to +0.109) | 0 or above in 8 of 9 regions |

- For new damage, about half of the difference pooled over regions came from the per-region likelihood. A difference remained within regions as well.
- Learned in Kanto alone, the climate variables did not improve new-damage prediction (0.650 versus 0.676; R-H3 in FY2024 was also not supported). Learned nationally, they improved it slightly even within regions (national `record_climate` − national `record`: +0.018, +0.002 to +0.036).
- We expect this estimate to come out larger than the difference in the next cycle.
  - Out of 6 combinations, the one with a large difference was chosen as primary.
  - It is transfer to other bridges within the same cycle. The training and evaluation bridges share the same FY2024 inspections (the same revision of the inspection guideline, the same people carrying out the inspections, the same events of FY2019 to 2024).
  - The version 1 bridges are a different group, inspected in a different fiscal year. The outcome window (FY2021 to 2026) overlaps the training window (FY2019 to 2024) over FY2021 to 2024. A nationally trained model can carry regional events of that period into the next cycle (this is not improper, but it is distinct from having learned regularities of the records).
  - The bootstrap treats offices and regions as fixed. The gain from national training is likely to arise at the level of offices or regions. Conclusions are written as being about these offices.
- Expected power: the standard error of the within-region difference in the cross-validation is about 0.018 for new damage (about 1,000 bridges). With about 1,900 scorable bridges, the standard error becomes about 0.013, and the probability that R1-H3-new is supported is about 0.6 if the true difference is 0.03, about 0.94 if it is 0.047, and above 0.99 if it is 0.06. With 150 bridges per region (about 1,000 bridges), it was about 0.39 at 0.03 and about 0.74 at 0.047.

### 6.5 Interpretation

- If R1-H3-new is supported, relearning from the scored results of the forecast registry predicts the next cycle's not-yet-published inspection records, within the same region, better than the forecasts learned in Kanto. It is the first blind check of the cycle of depositing, scoring, relearning and depositing again.
- If not supported, national training that worked within the same cycle did not transfer to the ranking within the same region in the next cycle. This is written together with the interval of the difference.
- If only the difference pooled over regions appears, we write that national training predicted the per-region likelihood. We do not write that it predicted within regions.
- R1-H1 and R1-H2 check whether the version 0.1 results also appear on other bridges, in another cycle, and blind.
- Wording as in section 4.

## Change log

- 2026-11-23: version 0.1 was added as section 5. The matching rules for version 0 worsening (section 2) were specified in detail in 5.3 before the data were seen.
  - The Kanto features of version 0's `record` (the surrounding record of each key) had FY2024 records mixed in, in 2 ways. One was the substitute-value keys, which appear only on elements written with a type in FY2024 (the same reason as the S7 correction). The other was that keys not found in FY2024 had been dropped before the features were built (pointed out by the independent reader). Version 0's primary test is on `table`, so it is not affected. `record` and version 0.1's worsening `record_climate` are descriptive only.
  - Following the independent reader's comments before the deposit, the following were fixed.
    - R-H3 was changed to the difference in the AUROC within regions only.
    - The office-held-out cross-validation was added to the climate reference value.
    - The R-H2 threshold was set at 0.55 from the office-held-out cross-validation.
    - Scoring now checks every deposit against the sha256 in its manifest and computes R-H1 from the version 0 values.
    - The worsening match rate was given the same definition as the Kanto panel ("the same criterion as Kanto" in section 2).
    - The handling was set for a NON row and a row of another type on the same element, ungraded rows, bridges without form 12, and a change in the format of the forms.
    - The number of climate matches is now counted only over bridges with values.
    - The counting of d and e keys when rows with the same key overlap in xROAD was aligned with Kanto.
  - On the same day, section 5.6 (N-S7-new) was added. It was decided after exploration on the Kanto fit bridges only. The FY2024 forms are still closed.
  - On the same day, N-S7 and N-S8 of section 3 were written into the scoring code (`site_spread` and `carry_over` in `registry_score`). Before the data were seen, the details were set as follows.
    - N-S7: the unit is the bridge, the office is `office_value` in the FY2019 form 0, and the offset is the worsening `table` of all deposits.
    - N-S8: the keys are typed-row keys present in both years (rows with the same key are taken as the most severe row, as in the Kanto panel). Only bridges with a match rate of 0.8 or more are used. Measured values are read as in Kanto's S8 (compared as numbers, units aligned). The stratum is bridge × damage type × FY2024 unit. The interval is a bridge bootstrap with 1,000 replicates (as in Kanto's S8).
  - 2026-11-23 (before depositing the version 0.1 additions): from the Japan Bridge Engineering Center (橋梁調査会) notice "Notice of publication limited to supported fiscal years for the periodic inspection data publication API" (定期点検データ公開用API　対応年度限定公開のお知らせ) (November 2025), we learned that xROAD's per-fiscal-year bridge list API (`/list/`) and periodic inspection report output API (`/pdf/`) cover up to FY2024, and the form JSON (`/report/`) and photographs (`/image/`) up to FY2023. Users could obtain the PDFs of the complete FY2024 report set from November 2025 at the latest.
    - At the top, "No one has seen the FY2024 records that the forecasts target" is changed to "we have not seen them". "The FY2024 forms are closed" at the top and in section 5 refers to the form JSON.
    - As of this addition, the only FY2024 requests in the fetch record (`fetch_log.jsonl` on the NAS and the Mac) are the bridge list (`/list/2024`, 56 requests) and forms (`/report/2024/…`, 13 requests, all 400); there are no requests for PDFs or photographs.
    - If scoring uses PDFs, the PDF parsing (including the mapping of damage types under the FY2024 inspection guideline) is built and checked only on PDFs of Kanto bridges whose FY2024 records we have already seen, and is committed before the PDFs of the deposited bridges are fetched. The rules of section 5.3 (outcome definitions, excluded bridges, tests) are not changed.
- 2026-11-23 (2nd deposit): the regions were expanded to 9 (section 5.1). The FY2024 forms remain closed, and not a single FY2024 PDF or photograph has been requested yet.
  - "The same region" in R-H3 was changed to each of the deposited regions. Tohoku, Kinki and Kyushu in the original parentheses were the regions planned at the time of the 1st deposit. Values for only these 3 regions are given as descriptive.
  - Hokkaido and Okinawa lie far outside Kanto's climate range. The climate difference is also given per region (descriptive; "values per region" in section 5.3).
- 2026-11-23 (PDF parsing; before requesting a single FY2024 PDF, photograph or form of the deposited bridges): FY2024 is scored from PDFs.
  - The PDFs of the complete FY2024 report set contain the evaluation tables of forms 11 and 12 as text. The forms were renumbered, but the table fields are the same as in FY2019, and the NON rows for elements without damage are there too.
  - The parser is `alg/alg/core/inspection_record/xroad_pdf.py` (8e1c758). Table columns are identified by their header words, and the span is read from the cell next to the "span number" (径間番号) cell. To fit how the FY2024 PDFs are written, only the reading part was set as follows (section 5.3).
    - Subdivided spans are written "1‐1" (U+2010). They are normalized to "1-1", as written in the JSON.
    - A position code is attached to the element number (0101B). The number and the position are separated, and rows of the same element and the same type are merged at the most severe grade, as in the Kanto panel.
    - The PDFs do not separate forms 11 and 12. The rows of both are merged into one set and compared with both of the FY2019 forms 11 and 12 (`registry_score --later-pdf-rows`, a967d7c).
  - The check was done only on Kanto bridges whose FY2024 records we have already seen.
    - The 3 trial-fetch bridges: the FY2019 PDF rows matched all 318 rows of form 11 in the JSON. In measured values, 1 row differed only in the separator character; the numbers were the same.
    - 30 Kanto bridges (the 3 trial-fetch bridges and 27 bridges chosen from 12 offices; 18 of the 27 have subdivided spans): the FY2024 PDFs were compared with the evaluation tables in our bureau database (tbl_eval).
      - All 2,666 damaged keys (b to e) were in both, with the same grades.
      - All 3,722 elements without damage were in both.
      - The damage type names (21 types) were also the same.
      - The only difference is the notation: "not visible" (不可視) in the PDF and "x" in the bureau database.
    - For 3 of the chosen bridges, the PDF fetch hit the timeout (120 seconds), and they have not been obtained.
  - Fetch record: the only FY2024 PDFs fetched so far are of Kanto bridges (the 3 trial fetches and the 27 for the check).
    - In the check fetch, the fetch code's automatic retry resent 5 times to each of the 3 timed-out bridges. Requests came to 45, beyond the 30 that had been approved.
    - These retries were not in the fetch record. So requests with no response are now recorded too, PDF resends are limited to 1, and the timeout is 600 seconds (fed560c).
  - The outcome definitions, excluded bridges and tests (sections 5.3 to 5.6) are not changed.
- 2026-11-24 (before fetching the FY2024 PDFs of the deposited bridges): the 3 Kanto bridges not obtained last time were fetched again (4 requests). All are large bridges; the PDFs are 335 MB (1,090 pages), 132 MB and 136 MB. 1 of them timed out at 600 seconds and was obtained on the 2nd attempt.
  - For all 30 chosen bridges, the FY2024 PDFs and the bureau database evaluation tables matched: 7,479 damaged keys (with the same grades), 7,235 elements without damage, and 22 damage type names. The only difference is the notation "not visible" (不可視) versus "x". The parsing was not changed.
  - Adding the 3 trial-fetch bridges gives 7,915 damaged keys and 7,338 elements without damage over 33 bridges.
  - When fetching the deposited bridges, the timeout is set to 1,200 seconds so that large PDFs are not regenerated.
- 2026-12-01 (version 1 draft; not a single FY2021 form of the version 1 bridges has been requested yet): section 6 was added.
  - The scoring code now reads the fiscal years from the deposit manifest. The scoring rules and results of versions 0 and 0.1 do not change.
  - The deposit of nationally trained models (`build --national-scored`) and the cross-validation behind it were added.
  - Before the deposit, a fresh reader is asked to read section 6 and the code.
- 2026-12-01 (version 1 draft, revised after the fresh reader's 1st round of comments; not a single FY2021 form of the version 1 bridges has been requested yet):
  - The features of the Kanto worsening models still had the construction that mixes in records of the later year (the same as the 2026-11-23 entry for version 0.1). In version 1, they are computed using all previous keys.
  - R1-H3 was changed from a comparison pooled over regions to a comparison within the same region. The comparator was set to `record`, the Kanto-trained model that predicted FY2024 best. The cross-validation was redone with this construction (section 6.4).
  - Added: the timing of the blind check, fixing the training data and detecting gaps in it, fixing the Kanto inputs, the single deposit, the timing and deadline of scoring, the handling of too-small numbers, and the expected numbers.
  - "No one has seen" at the top was changed to "have not been published, and we have no way to see them".
- 2026-12-01 (version 1 draft, revised after the same reader's 2nd round of comments; nothing was blocking):
  - The check of the Kanto inputs and the sha256 of the scored-rows file were made mandatory in version 1. No deposit is made from records whose fetch has not finished. The list check just before the deposit (1 request) does not count toward that day's upper bound.
  - The manifest records the Kanto reference manifest that was checked, how the fetch stopped, the library versions, and the number of bridges on the FY2025 list.
  - No lower bound on the numbers is applied to N1-S8. The within-office comparison was added to the descriptive analyses.
  - Not yet decided (the user's call): the number of bridges per region (keep 150 or increase; increasing means more requests to xROAD), and a third-party timestamp record for the manifest. Both are to be decided before the fetch and before the push.
- 2026-12-02 (version 1 draft; before the fetch): the user delegated the 2 decisions ("in terms of making the paper strong").
  - The bridges per region were set to 300 (all of them for Okinawa). The power of the primary test R1-H3-new rises from about 0.39 to about 0.6 at a true difference of 0.03, and from about 0.74 to about 0.94 at 0.047. Requests to xROAD come to about 7,500 (forms 0, 11 and 12 and the list), spread at up to 500 per day and fetched over about 15 days.
  - The sha256 of the deposit manifest is sent to OpenTimestamps. The frozen records (final.json) of the confirmation cohort and of the description of the sites with bulk worsening were also sent, at 2026-12-01T15:02Z, when not a single answer existed ([TIMESTAMPS.md](../measurements/TIMESTAMPS.md)).
- 2026-12-02 (before the version 1 fetch): by the user's decision, the per-day upper bound on xROAD fetching was removed ("Do we need an upper bound? As long as we don't hit a rate limit, we can just keep fetching, right?"). Unchanged: at least 1 second between requests, only 1 fetch running at a time, waiting and retrying on 429 and 5xx, caching, and the rule of not refetching. The version 1 fetch (about 7,500 requests) had been expected to take about 15 days at 500 per day; it is now limited only by xROAD's response speed (about 0.2 per second) and is expected to finish in about 10 hours. The same rules are used for fetching the FY2026 reports (scoring). The statements about the "per-day upper bound" above are replaced by this change. How the forecasts are built, the deposit, and the scoring procedure are not changed.
- 2026-12-04 (before the version 1 fetch; not a single FY2021 form of the version 1 bridges has been requested yet): the condition under which the blind check treats "the FY2026 list is open" was revised so that it is decided by the number of facilities on the list.
  - Background: at 12-03 15:19Z (12-04 0:19 Japan time), the version 1 fetch sent its first query (`/list/2026`, no conditions, 1 request), and xROAD returned 200. The fetch code was built to read 200 as "open" (`year_open`), so, as the rules require, it stopped without fetching anything. This response was 336 bytes. An empty list with 0 FY2026 facilities comes to exactly 336 bytes. With even 1 facility on it, it would be 350 bytes or more (computed from the shape of the FY2024 responses we hold).
  - The fetch record (`fetch_log.jsonl`) shows that the list endpoint (`/list/`) has returned 200 for every fiscal year queried so far (2014, 2018 to 2020, 2023 to 2026) and has never returned 400. Only the form endpoint (`/report/`) has returned 400. `year_open` was written on the expectation that the list endpoint, too, would refuse not-yet-published years with 400, but this had not been checked. This way of checking therefore did not measure the condition in section 6, "deposited at a time when xROAD has not yet released the FY2026 list of bridges".
  - Revised rule: at every fetch and just before the deposit, the number of facilities on the FY2026 list is queried, bypassing the cache (`resultset.count` in the response, or the number listed in `result` if that is larger). If it is 1 or more, the list is treated as open, and neither fetching nor depositing is done. A 400 counts as 0. The response itself is kept in `list_checks/`, and the count, whether the endpoint accepted the year, the sha256 of the response, and the time are written to the fetch record and the manifest (`year_listed`; `registry_elements build` makes no deposit without a record of count 0).
  - Unchanged: bridge selection, inputs, forecasting models, the single deposit, the 72-hour rule, and the timing and rules of scoring (sections 6.1 to 6.4). This revision changes only how the blind condition is measured. At the time of this decision, xROAD's FY2026 list (the list of facilities that have inspection reports) had 0 entries, and there was no FY2026 information that could be used in the decision.
  - "Whether the FY2026 list has opened" in section 6.2 (when scoring starts) is likewise decided by the number of facilities on the list.
  - Before the deposit, a fresh reader is asked to read this revision and the code (the rule in section 6).
- 2026-12-04 (2nd entry; before the version 1 deposit; the FY2021 fetch has been running since 12-04 0:33): a fresh reader (the rule in section 6) read the 1st revision and the code, and the verdict was "fix, then deposit". Following the comments, the following were fixed before the deposit.
  - Correction of an overstatement: in the 1st entry, "At the time of this decision, xROAD's FY2026 list had 0 entries" is an inference, not an observation. The first response (12-03 15:19Z) was not kept. The basis is that its size, 336 bytes, exactly matches the size of an empty list with 0 entries (a response with 1 entry would be 356 bytes, and one with `is_error` true and the other fields empty would be 335 bytes). The decision to revise rested on this inference and on the list endpoint having returned 200 for every year. The response to the 2nd query (15:33Z) was kept: `resultset.count` was 0, `is_error` was false, and the year was 2026 (`data/xroad/registry/list_checks/2026_20261203T153300Z_a60aac94fdb2.json` on the NAS, sha256 a60aac94fdb2e005…).
  - FY2025 on 11-30: the same `year_open` had been used to judge that "the FY2025 list has opened" (`s_20261130_xroad_year_check.py`). That judgement looked only at acceptance. However, that FY2025 actually listed facilities has been confirmed separately: the pages of `/list/2025` on 11-30 (81 requests) returned facility IDs, the confirmation cohort chose 2,354 bridges from them, and all of their PDFs were fetched from 12-01 to 12-03. The conclusion that "FY2025 cannot be blind" therefore does not change. The 2 scripts that use `year_open` (the year check and the preliminary survey) now carry a note that it measures acceptance only.
  - A gap in the parsing: the response's `resultset.is_error` must be false, and the response's year (`metadata.parameter.nendo`) must equal the year queried. A 400 is treated as "unknown", not as "0 entries", because the list endpoint has never returned 400 and its meaning is unknown. An unreadable response counts as a failed check.
  - Controls: at every check, FY2025 (a year that should list facilities) and FY2030 (a year for which reports cannot exist) are also queried, and the 3 responses are kept. If FY2025 has 0 entries, the endpoint is taken as not answering the query, and the check fails. FY2030 is only recorded, for comparison. 1 check takes 3 requests.
  - An "open" record can no longer be lost. When the deposit is built (`build`), every kept FY2026 response is re-read. If even 1 lists a facility, or if one cannot be read, no deposit is made. It is also checked that the FY2026 and FY2025 responses of the last check are among the kept responses, and that FY2025 lists facilities. `--check-only` writes failures to a separate field and does not clear how the fetch stopped (`stopped`). If a facility is listed, it writes `stopped`, and later checks do not clear it.
  - Fetch completion: all 9 regions must be present, and forms 0, 11 and 12 of every chosen bridge must have a final answer (fetched, absent, refused). If there is even 1 temporary error (`error N`), no deposit is made and the fetch is redone.
  - The manifest records the sha256 of the fetch script, the list check code, the xROAD client and this pre-registration, and all kept FY2026 responses (file name, sha256, count). The scoring code (`registry_score.blind_at_fetch`) requires every count in the manifest to be 0.
  - Evidence of timing: the kept FY2026 and FY2030 responses are also committed in the deposit folder (they are empty lists with no bridge IDs; the FY2025 control response contains 1 facility ID, so it is kept on the NAS and only its sha256 and count are written in the manifest). The sha256 of the pre-registration containing this revision is sent to OpenTimestamps before the deposit, because the repository is private and the push record alone is not third-party evidence. After the deposit is stamped and pushed, the list is counted once more (`--check-after-deposit`, 3 requests), and that response is committed too. Because a list that has once listed facilities does not go back to empty, if this response is empty, the list was also empty at the time of the stamp.
  - Rules were also set for writing the fetch code of section 6.2 (scoring). The list is queried bypassing the cache, because the client reuses list pages that returned 200, so a page fetched partway through the region-by-region publication would not be updated. A bridge's report is requested only after the bridge appears on the list, because a 404 stays in the cache as "absent" and is never queried again. Independent evidence of when FY2026 was published (notices from the operator, archived pages) will be sought and compared with the time of deposit.
  - Unchanged: bridge selection, inputs, forecasting models, the single deposit, the 72-hour rule, and the scoring rules.
- 2026-12-04 (3rd entry; before the version 1 deposit): the same reader read the 2nd revision and confirmed that all 6 comments had been fixed. The remaining points were fixed as follows.
  - The FY2030 control no longer fails the check even if its answer cannot be read. Only the count or "unreadable" is recorded (as "only recorded" in the 2nd entry says).
  - Each response is kept with its status code before it is read (the file name is the year, the time, the status and the first 12 characters of the sha256). Unreadable FY2026 responses are kept too. At deposit time, responses that cannot be read strictly are re-read leniently. If the count is positive or an ID is listed, no deposit is made. If neither, the response is written in the manifest as an "unreadable response". Check failures are not cleared but added to a list.
  - The number of bridges in each region is checked. Unless the 8 regions other than Okinawa have 300 bridges each and Okinawa has 1 or more, no deposit is made, because when a list page comes back empty a region silently drops out.
  - Rule for the check after the deposit: right after the push, `--check-after-deposit` is run and repeated until 1 check succeeds. If the FY2026 list then lists facilities, version 1 is described only as "blind up to the check just before the deposit (before build)". The deposit is not withdrawn, and scoring is still done as in section 6.2. "A list that has once listed facilities does not go back to empty" is an assumption and has not been verified.
  - Record of the fetch code: the FY2021 fetch started at 12-04 0:33 (Japan time) ran with the code of commit b40425a (its first check had no controls). What stops the deposit is the new code's `--check-only` (with controls) and build's re-reading of all kept responses. `--check-only` is run after the fetch job has finished, because the fetch's last write overwrites the fetch record and the records of earlier checks would be lost.
  - Nothing else is changed.
- 2026-12-04 (4th entry; before the version 1 deposit): the same reader's 3rd review found nothing that would stop the deposit. The 2 points that could stop it and the 1 suggestion were addressed.
  - Even if the FY2030 query itself fails (no response, or a status code the client does not return), the check does not fail. Only the status code and the error are recorded. A failed FY2026 or FY2025 query still counts as a failed check, as before.
  - The number of candidates in each region was counted from the cached FY2021 list pages only (no requests were sent). Excluding the bridges of earlier deposits and of the preliminary survey, the numbers were Hokkaido 871, Tohoku 885, Hokuriku 839, Chubu 1,261, Kinki 1,183, Chugoku 895, Shikoku 544, Kyushu 960, Okinawa 63. Since 300 bridges each can be chosen in the 8 regions and all 63 in Okinawa, the check "300 bridges in the 8 regions, 1 or more in Okinawa" works correctly as it stands.
  - At deposit time, if any kept FY2026 response contains the facility ID pattern (latitude,longitude) anywhere, no deposit is made, whether the response is readable or not.
  - Nothing else is changed.
