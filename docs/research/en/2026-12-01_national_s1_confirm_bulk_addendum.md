# 2026-12-01 — National S1 confirmation cohort: addendum (a description specified in advance for sites with bulk-recorded worsening)

> English translation of [`2026-12-01_national_s1_confirm_bulk_addendum.md`](../2026-12-01_national_s1_confirm_bulk_addendum.md) (sha256 `eedbf5e845b4239fe5bf2c465329e3fab84547b7f71e0a88bae1456807149974`, as committed in `ec775e6`). Translated on 2026-12-04 for readers who do not read Japanese. The Japanese document is the registered version; where the two differ, the Japanese governs. Labels, numbers, hashes, paths and code are kept as in the original.

> Entry type: `preregistration` (an addendum to the confirmation cohort; **not a test, but a description specified in advance**). The questions, tests and procedures of the confirmation cohort's pre-registration ([2026-11-30](2026-11-30_national_s1_confirm_preregistration.md), frozen in c3c87ed) are not changed. This addendum is frozen **before the confirmation cohort's pairs (`data/xroad/photos/confirm2025/pairs/`) are built**. The freezing is shown by the commit of this document and the commit of [final.json](../measurements/national_s1_confirm_bulk/final.json).
>
> The sha256 of the following are written in final.json.
> - this document
> - all of the code that is run (every project file loaded from the entry point `cgm_ml.eval.bulk_contrast`)
> - the configuration and the lock file
> - the confirmation cohort's final.json
> - the selection file
>
> `bulk_contrast describe` does not run unless these are the same as in final.json. If anything is changed after the freezing, the reason is written in the change log at the end, and the record is made again with `make_final.py --amend`.

## 0. What was seen and not seen at the time of freezing

**Seen on the FY2024 cohort (national S1)**
- The exploration record (the second addendum of 12/01 in the [exploration record](../2026-11-30_national_s1_regions_exploration.md)).
  - The findings text, the bulk-worsened sites and the photograph sizes are in commit d396ab8.
  - The national all-type rule and [explore_bulk_all](../measurements/national_s1/explore_bulk_all/) are in commit 4d10dd2.
  - The results viewed by office are in the same commit as this document.
- Of the quantities in section 3, the following were computed on the FY2024 cohort ([bulk_power.json](../measurements/national_s1_confirm/bulk_power.json)).
  - The within-stratum AUROC.
  - The office t test.
- Other quantities computed: the AUROC of worsening against unchanged in the bulk-worsened units (across regions), an audit split into 3 groups by the sites' worsening rate, and an audit split by the size of the previous photograph.
- This rule and these quantities all come from there.

**Seen for FY2025**
- The number of PDFs fetched and the number of errors (198 as of 2026-12-01T12:15Z; refusals and errors: 0).
- The structural counts from reading the PDFs of the 81 bridges received ([extract_early_counts.json](../measurements/national_s1_confirm/extract_early_counts.json)). Pages without a photograph block 0/1,779, previous photographs whose number could not be read 0/1,096, blocks from which the member code (部材記号) could not be taken 55/10,145.
- This reading wrote the photograph blocks of the 81 bridges, including the grades (程度), to the NAS. Their contents have not been looked at, however.

**Not seen for FY2025**
- The recorded grades, the pairs, the contents of the photographs, the AI's answers.
- The confirmation cohort's pairs have not been built yet (at 2026-12-01T12:15Z, `data/xroad/photos/confirm2025/` on the NAS holds only `blocks.jsonl.gz`, `images/`, `manifest.json` and `places.json`, and no `pairs/`). Not a single answer exists.

**Running at the time of freezing**
- The experiment that downscales the same photographs (`cgm_ml.eval.resolution_check`, FY2024 photographs). Miyabi jobs 4353814 and 4353815 (debug-g) and 4353729 (small-g) are in the queue, and there are no answers yet.

## 1. Why this is not a test

In the FY2024 cohort, there were 9 site units that had 5 or more pairs, 80% or more of which were recorded worse.

- The 9 units were on 14 bridges in 6 offices; by region, Shikoku 5, Hokkaido 2, Hokuriku 1, Kinki 1.
- The 9 units held 217 of the 1,218 records of worsening.
- Comparing the visible change of the other units' worsening with that of the 9 units' worsening within the same region and the same type, with damages pooled, gives an AUROC of 0.649 (0.443 to 0.725 by site-unit bootstrap).

When averaged per office, however, the office means spread from 0.24 to 0.70, and the t test with the office as the unit of replication gave p = 0.44 against 0.5.

- The 2 offices with many damages (105 and 82 damages, 187 of the 215) agreed, at 0.65 and 0.70.
- The spread comes from the 4 offices with few damages (5 to 10 damages, 0.24 to 0.54). A mean over few damages swings widely for that reason alone.
- In other words, the value pooled over damages is the picture of 2 offices, and seen as a number of offices the evidence is weak.
- The rate at which the office t test reaches p < 0.05 in the confirmation cohort is also low. Estimated with the spread of the FY2024 office means, it is 0.19 to 0.47 at a true mean of 0.60, and 0.29 to 0.76 at 0.65 (3 to 8 offices; section 6).

We therefore do not make it a test that decides supported or not supported; instead, **what to count and write, and how, is decided before the data are seen**. A description written this way can be shown not to come from an analysis chosen after the fact. It does not, however, amount to a confirmed claim.

## 2. Rules (decided from the records alone)

- **Pairs**: the confirmation cohort's audit pairs (`pairs/cross.jsonl.gz`, written by the pair building of section 2 of the confirmation pre-registration).
  - Only damages whose current photograph's page has a previous photograph placed alongside become pairs. Which damages get a previous photograph is chosen by the inspectors. That choice also enters the rules below.
- **Bulk-worsened unit**: per site unit, a unit that has 5 or more pairs, 80% or more of which were recorded worse (`bulk_contrast.bulk_units`).
  - Pairs of any type are counted, including pairs whose AI answer cannot be read. The answers are not used.
- **Site unit**: the confirmation cohort's unit (bridges within 300 m and bridges that have the same image, grouped together). It is finer than the unit of the FY2024 exploration (which also grouped bridges in the same office with the same name stem), so even under the same rule the number and size of the units can differ.
- **Office**: the confirmation cohort's office (read from page 1 of the PDF). For damages whose office is unknown, the unit is used as it is.

## 3. Quantities described (E7 and E14, the same for both)

**Office t test (`office_test`)**
- Covered: the records of worsening in bulk-worsened units that lie in strata (region × damage type (損傷の種類)) containing both.
- Placement value: among the other units' worsening in the same stratum, the share whose visible change is larger than its own. Equal values count as one half.
- The placement values are averaged per office, and the office means are compared with 0.5 in a one-sided t test (degrees of freedom: number of offices − 1). When the office means are all the same, as the limit of the t test, p = 0 if they are above 0.5 and p = 1 otherwise.
- The office is the unit of replication because who carries out the inspections, and the contracts, can change from office to office. With fine units, a single event can be split across many units.
- Reported: the office means (in ascending order, each with its number of damages; office names and IDs are not given), the number of offices above 0.5, the mean of the office means, t, p, the numbers of units, offices and damages, and the number of cases in which the office was unknown and the unit was used in its place.
- No decision is made.
- If any of the following applies, "too few to read" is written.
  - Fewer than 5 units.
  - Fewer than 3 offices with 5 or more placement values. Units used in place of offices are not counted.
  - Fewer than 30 damages with a placement value.
  - The 3 offices are there to leave the t test 2 or more degrees of freedom. The 5 per office is there so that the count is not met by the means of offices with only 1 to 2 damages. The 5 units and the 30 damages are there so that the value is not decided by only a few damages.

**Within-stratum AUROC (`bulk_auroc`)**
- Among the records of worsening, damages in other units are positive and damages in bulk-worsened units are negative.
- Counted within strata of region × type and combined with van Elteren's weights.
- Intervals: a bootstrap that resamples site units with replacement within each region, and a bootstrap that resamples offices with replacement (B = 10,000, seed 0). The share of replicates that give no value is also reported.
- What the within-stratum comparison cancels is only region-wide differences in how photographs are taken and in age, and differences in visibility by type. Differences between sites (the camera or the photographer at a given site) are not canceled.

**The same quantities are also computed on the following sets**
- Corrosion (腐食) only.
- Worsening restricted to b→d (to separate whether a difference arises from differences in grade steps, for example from how common d→e is).
- Only damages whose previous photograph is 800 px or more on its long side (the pixel counts of the extraction's blocks).
- Other units restricted to units with 5 or more pairs.
- Changed rules (4 or more pairs and 75% or more; 6 or more pairs and 90% or more).

**Also reported**
- The within-region AUROC of worsening against unchanged in the bulk-worsened units, and of worsening against unchanged in the other units (the confirmation's `region_contrast.within_region_auroc`).
- The confirmation's V-H3 statistic (for corrosion, the other 7 regions − Hokkaido and Shikoku), counted without the bulk-worsened units. There are 2 rules.
  - The all-type rule.
  - The rule counted on corrosion pairs only (5 or more pairs, with 80% or more worsened). This is the one promised in the exploration record.
  - Both are descriptions outside the confirmation pre-registration.
- The number of bulk-worsened units, the numbers of bridges and offices, the number of damages per region, and the counts per type of worsening.
- The result of the confirmation's V-H1 (repair is visible).

## 4. How it is written up

- Since no decision is made, "supported" and "confirmed" are not written.
- The sentence is written with E7's values, with E14's values placed beside them. The FY2024 cohort's values (section 5) are also placed beside them.
- The form of the sentence is the same whatever the result: "Comparing the worsening at sites with bulk-recorded worsening with the worsening at other sites in the same region and of the same type, the change in the photographs was smaller in j of k offices (the office mean of the placement values was above 0.5. Mean of the office means …, t test p = …, within-stratum AUROC pooled over damages … (office-bootstrap interval …)). This is a description specified in advance, not a test." The site-unit bootstrap interval appears only in the table.
- With few offices, all the offices can be above 0.5 even with no effect (1 in 8 with 3 offices). No tendency is stated from j and k alone; p and the interval are always given with them.
- These quantities ask only "whether the change in the photographs is smaller than for the worsening at other sites". The following are not said:
  - That it was read the opposite way in the photographs.
  - That it explains the difference for Hokkaido and Shikoku. What bears on the difference for Hokkaido and Shikoku is the other description, V-H3 counted without the bulk-worsened units.
- If the confirmation's V-H1 is not supported (if repair is not visible), the values of this description are not read.
- The reasons (changes in who carries out the inspections or in how grades are assigned, how photographs are taken, how deterioration progresses) are not separated. It is not written up as inspectors' error.
- Office and site names are not given, and no ranking is made. Unit and office IDs are not given either (counts only). Photographs are not put in the paper. Before anything goes out, it is checked with Prof. Chun.
- In the paper, it is written as a description specified in advance, separate from the confirmation cohort's tests (V-H1 to V-H4).

## 5. Values on the FY2024 cohort (exploratory)

| Quantity (E7) | Value |
|---|---|
| Bulk-worsened units / offices / damages with a placement value | 9 / 6 / 215 |
| Office means (in ascending order; number of damages in parentheses) | 0.2381 (7), 0.4623 (6), 0.4708 (5), 0.5449 (10), 0.6455 (105), 0.6966 (82) |
| Office t test | mean 0.510, t = 0.15, p = 0.44 |
| Within-stratum AUROC | 0.649 (site-unit bootstrap 0.443 to 0.725, office bootstrap 0.408 to 0.703) |

## 6. Rate at which the office t test reaches p < 0.05

With the standard deviation (0.163) of the FY2024 means of the 6 offices, the power of the one-sided t test with 3, 5 and 8 offices was computed from the noncentral t distribution (`cgm_ml.eval.bulk_contrast power`). The standard deviation is an estimate from 6 offices, so it is itself uncertain.

| Number of offices | True value 0.55 | 0.60 | 0.65 | 0.70 |
|---|---|---|---|---|
| 3 | 0.10 | 0.19 | 0.29 | 0.42 |
| 5 | 0.14 | 0.31 | 0.53 | 0.73 |
| 8 | 0.20 | 0.47 | 0.76 | 0.93 |

## 7. Order of execution

1. Commit this document and the code (`ml/src/cgm_ml/eval/bulk_contrast.py`, tests `ml/tests/test_bulk_contrast.py`).
2. Create the frozen record at the repository root and commit it. This is done before the confirmation cohort's pairs are built (before step 5 of section 7 of the confirmation pre-registration).
   ```
   uv run --project ml python infra/onprem_k8s/make_final.py \
       --preregistration docs/research/2026-12-01_national_s1_confirm_bulk_addendum.md \
       --final docs/research/measurements/national_s1_confirm_bulk/final.json \
       --closure ml/src/cgm_ml/eval/bulk_contrast.py \
       --code ml/configs/audit_confirm.yaml ml/uv.lock docs/research/measurements/national_s1_confirm/final.json \
       --data-sha256 data/xroad/confirm2025/selection.json=b8a6d1d172a728600368ca8bc000553da0fa5809322239298d25ece72217e9d8 \
       --note "<0 節の内容と、確定の時点の PDF の件数>"
   ```
3. Carry out steps 3 to 8 of section 7 of the confirmation pre-registration as they stand (this addendum does not change those steps). The answers record of step 7 of section 7 (`answers_sha256.json`) also holds, in addition to the answer and pair files, the sha256 of the extraction's blocks (`blocks.jsonl.gz`; read for the sizes of the previous photographs). This record is created and committed before `confirm_audit` of step 8 of section 7 is run (the audit's result file carries the sha256 of this record; if the blocks are added afterward, `describe` does not accept the audit).
   - If the confirmation pre-registration is recorded again (`make_final.py --amend`), for example because of a fix to the reading method, it no longer matches the confirmation final.json pinned by this addendum, and `describe` does not run. In that case, this addendum is also recorded again, with the reason written in the change log.
4. After that, run `cgm_ml.eval.bulk_contrast describe` once only.
   ```
   --config configs/audit_confirm.yaml --pairs ../data/xroad/photos/confirm2025/pairs
   --audit ../docs/research/measurements/national_s1_confirm/audit/audit.json
   --answers ../docs/research/measurements/national_s1_confirm/answers_sha256.json
   --n-boot 10000 --out ../docs/research/measurements/national_s1_confirm/bulk.json
   ```
   It does not run if any of the following does not match. All results are reported.
   - The frozen record of this addendum.
   - The sha256 of the answers, the pairs and the extraction's blocks (the record of step 7 of section 7 of the confirmation).
   - The audit's result file (the one written by `confirm_audit`).
   - That the output file does not exist yet.

## Change log

- 2026-12-01 (before freezing): following the first round of comments from the checking reader (an agent reading this project for the first time), the test (VB-H1) was changed into a description specified in advance.
  - The bootstrap pooled over damages comes out lenient when there are few bulk-worsened units. Also, the units in the same office may not be independent. The t test with the office as the unit was therefore made the main quantity. On the FY2024 cohort it gave p = 0.44, and the effect was not consistent across offices.
  - The freezing is done before the confirmation cohort's pairs are built.
  - The power was recomputed by simulating the actual quantity.
  - Added: the description of V-H3 under the corrosion-pair rule, counting only the units that enter the statistic, the descriptions of the breakdown within strata (b→d, previous-photograph size, units with many pairs), the wording on overstatement, and the gates the reader tested.
- 2026-12-01 (before freezing, the same reader's second round): the rules for writing it up were put into a neutral form that can be written from the output of the pinned code (j of k offices; written with E7, with E14 placed beside it).
  - The code outputs the office means (in ascending order, with the numbers of damages) and the number above 0.5.
  - The p for when the office means are all the same was defined.
  - The minimum number of offices is counted over known offices only.
  - The sha256 of the extraction's blocks is put in the answers record and checked.
  - Section 6 was recomputed with the noncentral t distribution.
  - Tests that actually exercise the subsets and rules were added.
- 2026-12-01 (before freezing, the same reader's final check): there were no points that would stop it. Minor comments were fixed.
  - The minimum of 3 offices counts only offices with 5 or more placement values.
  - The AUROC interval put in the sentence is the office bootstrap's.
  - The rounding in section 5 was aligned with the record.
  - The blocks are put in the answers record before `confirm_audit`.
  - Section 1 now states that the 2 offices with many damages agree and that the spread comes from the 4 offices with few damages.
