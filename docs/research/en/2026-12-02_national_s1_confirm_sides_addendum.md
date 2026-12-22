# 2026-12-02 — National S1 confirmation cohort: second addendum (a description specified in advance: for the worsening at sites with bulk-recorded worsening, which photograph, the previous or the current, disagrees with the recorded grade)

> English translation of [`2026-12-02_national_s1_confirm_sides_addendum.md`](../2026-12-02_national_s1_confirm_sides_addendum.md) (sha256 `b3fa673b8f8436b158fa7467836c2d8aecbfa1f71640e8f7bb9dc4058bec8957`, as committed in `e08d244`). Translated on 2026-12-04 for readers who do not read Japanese. The Japanese document is the registered version; where the two differ, the Japanese governs. Labels, numbers, hashes, paths and code are kept as in the original.

> Entry type: `preregistration` (the second addendum to the confirmation cohort; **not a test, but a description specified in advance**). It does not change the questions, tests, descriptions or procedures of the confirmation cohort's pre-registration ([2026-11-30](2026-11-30_national_s1_confirm_preregistration.md), frozen in c3c87ed) or of the first addendum ([2026-12-01](2026-12-01_national_s1_confirm_bulk_addendum.md), frozen in 31c69a2). This addendum is frozen **before the confirmation cohort's pairs (`data/xroad/photos/confirm2025/pairs/`) are built**. The freezing is shown by the commit of this document and the commit of [final.json](../measurements/national_s1_confirm_sides/final.json).
>
> final.json records the sha256 of the following:
> - this document
> - the whole code that is run (every project file loaded from the entry point `cgm_ml.eval.bulk_sides`)
> - the configuration and the lock file
> - the confirmation cohort's final.json and the first addendum's final.json
> - the selection file
>
> `bulk_sides describe` does not run unless these are the same as in final.json. When something is changed after freezing, the reason is written in the change log at the end, and the record is made again with `make_final.py --amend` (`--amend` keeps the previous list of files, so when more files come to be loaded, the frozen record is created anew). Only the sha256 of the frozen record is sent to OpenTimestamps ([TIMESTAMPS.md](../measurements/TIMESTAMPS.md)).

## 0. What was and was not seen at the time of freezing

**Seen in the FY2024 cohort (national S1)**
- The exploration record (the note appended on 12/02 to [the exploration record](../2026-11-30_national_s1_regions_exploration.md)).
  - The bureau inspection databases  of Kanto and Chubu contain almost no sites that worsened in bulk ([explore_bulk_db](../measurements/national_s1/explore_bulk_db/)).
  - Which photograph, the previous or the current, disagrees with the recorded grade was computed 3 times. The first ([sides.json](../measurements/national_s1/explore_bulk_sides/sides.json)) had no lower bound on the number of photographs in the national cells, and only site-unit intervals. The second ([sides_v2.json](../measurements/national_s1/explore_bulk_sides/sides_v2.json)) averaged the previous and the current side over different damages. The third ([sides_v3.json](../measurements/national_s1/explore_bulk_sides/sides_v3.json), B = 10,000) computed all the quantities of section 3 of this document with the code to be frozen (section 5).
- 2 checks by a new reader (an agent reading this project for the first time) (change log).
- What is written in section 0 of the first addendum.

**Seen for FY2025**
- The number of PDFs fetched and the number of errors (all 320 of day 1 fetched, refusals and errors 0; day 2 resumed at 0:00 on 2026-12-02 (Japan time)).
- The structure counts from reading the PDFs of the 81 bridges that had arrived, given in section 0 of the first addendum.

**Not seen for FY2025**
- The recorded grades, the pairs, the content of the photographs, the AI answers.
- The confirmation cohort's pairs have not been built yet (as of 2026-12-02, `data/xroad/photos/confirm2025/` on the NAS holds only `blocks.jsonl.gz`, `images/`, `manifest.json` and `places.json`, and there is no `pairs/`). There is not even 1 answer.

## 1. Why a description

- A record of worsening is a change from the previous grade g0 to the current grade g1. When the worsening at sites with bulk-recorded worsening shows less in the photographs, there are 2 directions in which a photograph can disagree with its own grade.
  - The previous photograph looks more severe than photographs recorded at g0 (the previous grade lies on the low side of what the previous photograph shows).
  - The current photograph looks less severe than photographs recorded at g1 (the current grade lies on the high side of what the current photograph shows).
- In the 9 units of the FY2024 cohort, the previous photographs looked slightly more severe (E7 +0.09, E14 +0.11) and the current photographs slightly less severe (both −0.06). However, in the office-unit intervals both the previous and the current side contain 0, which under the rules of section 4 gives "indistinguishable" (section 5).
- How many such sites there are among the new bridges is not known (section 1 of the first addendum). Since enough units for a test cannot be expected, only what is counted, how, and how it is written are decided in advance.
- This quantity only asks which photograph disagrees, and does not separate the reasons (changes in who carries out the inspections or in how grades are assigned, how photographs look at each site, how deterioration progresses). For example, if photographs at a site tend to look more severe, both sides come out more severe, and if the current grade is close to the upper bound (d, e), the current side is less likely to come out more severe. For this reason, the values per transition and the values for b→d only are also shown alongside.

## 2. Rules

- **Bulk-worsening unit**: the first addendum's rule is used as it is (`bulk_contrast.bulk_units`: a site unit with 5 or more pairs, 80% or more of which are recorded worse; pairs of all types are counted).
- **Grouping of the pairs**: worsening in bulk-worsening units, worsening in other units, unchanged, recorded better.
- **Damages**: those for which both the first previous and the first current photograph have a visible severity from the AI (as in the audit).

## 3. Quantities described (E7 and E14, the same for both)

The code is `cgm_ml.eval.bulk_sides` (`describe`).

- **Photograph excess**: the AI's visible severity of the photograph (0 to 1) minus the mean of the first photographs, outside bulk-worsening units, of the same side (previous or current), the same type and the same recorded grade (g0 for a previous photograph, g1 for a current photograph).
  - National mean: when the national cell holds 20 or more photographs.
  - Regional mean: the mean of the same region's cell if it holds 20 or more photographs; otherwise the national mean (when that cell holds 20 or more).
  - A photograph for which neither cell reaches 20 photographs has no excess (the number is reported).
  - Both sides are reported **only for damages with an excess on both the previous and the current side** (so that the same damages are compared with each other). For damages without an excess on one of the sides (for example, those recorded as no damage (損傷なし, a) at the previous inspection), only the count and the mean visible severity of the previous and the current photographs (unsubtracted values) are reported, for the 2 worsening groups (worsening in bulk-worsening units, worsening in other units). For the unchanged and recorded-better groups, the number follows from the difference between the group size and the number with an excess on both sides.
- **Scopes**: all types; corrosion (腐食) only; worsening limited to b→d; damages whose first previous photograph is 800 px or more on its long side (the size of the extraction's blocks); excluding the office that holds the most worsening in bulk-worsening units.
- **Quantities** (2 ways of taking the mean × scopes × previous and current):
  - The mean excess of each of the 4 groups (site-unit bootstrap).
  - The mean of worsening in bulk-worsening units, and worsening in bulk-worsening units − worsening in other units (each with a site-unit and an office-unit bootstrap; for a damage whose office is unknown, the unit stands in for the office).
  - Every bootstrap is stratified by region, B = 10,000, seed 0. The share of replicates that give no value is also reported.
- **Also reported**:
  - For each recorded transition (g0→g1), the count and the mean excess of both worsening groups (national mean).
  - The mean excess per office of the bulk-worsening units (no names given; in descending order of count; those where the unit stands in for the office are marked).
  - Bulk worsening − other under the first addendum's sensitivity rules (4 or more pairs and 75%, 6 or more pairs and 90%) (national mean, all types, office unit).
- **Counts for reading**: counted over the damages, among the worsening in bulk-worsening units, that have an excess on both the previous and the current side.
  - the number of units
  - the number of known offices (k in the sentence), and the number of offices with 5 or more of these damages
  - the number of damages (n in the sentence)

  If any of these does not reach the same lower bounds as in the first addendum (5 units, 3 offices, 30 damages), the sentence is not written, and "too few to read" is written instead. The values are given only in tables.
- If the confirmation's V-H1 (repairs are visible, E7) is not supported, neither the E7 nor the E14 sentence is written (decided by E7, as in the first addendum).

## 4. How it is written

- Since nothing is decided, the words "supported" and "confirmed" are not written.
- **Position of the side** (`classify`): determined over all types, for the previous and the current side separately.
  - "More severe": under both of the 2 ways of taking the mean, the office-unit intervals of both bulk worsening − other and the mean of worsening in bulk-worsening units lie above 0.
  - "Less severe": likewise, both quantities lie below 0 under both ways.
  - "Indistinguishable": anything else (an interval contains 0, the 2 quantities or the 2 ways disagree, there is no value).
- Exactly 1 **sentence** follows mechanically from the positions of the sides (9 cases; `CLAUSES`).
  - "The previous photographs {looked more severe / looked less severe} than photographs recorded at the same previous grade (or "were indistinguishable from"), and the current photographs {looked more severe / looked less severe} than photographs recorded at the same current grade (or "were indistinguishable from")."
  - Always added after it: "Among the worsening at sites with bulk-recorded worsening, E7 values for the n damages (u units, k offices) that have photographs to compare with on both the previous and the current side. The other n' damages have no photographs to compare with on the previous or the current side. E14 is …, and the FY2024 cohort is …. A description specified in advance, not a test." The numerical values are given only in tables.
  - The sentence is written with E7, and E14's positions and values are placed beside it.
- The following words are not used:
  - words that give a reason, such as "re-grading" (付け直し), "over-grading" (付け過ぎ) or "reassessment" (見直し).
  - errors of the inspectors.
- The following are not said:
  - reasons (changes in who carries out the inspections or in how grades are assigned, how photographs are taken, how deterioration progresses). As in section 1, the same pattern can also arise from differences in how photographs look from unit to unit, or from the upper bound of the grades.
  - an explanation of the Hokkaido/Shikoku difference.
- Office and site names are not given, and no ranking is made. Unit and office IDs are not given either (counts only). Photographs are not put in the paper. Before anything is released, it is checked with Professor Chun.
- In the paper, this is written alongside the first addendum's description (the position values and the office t-test), as a description specified in advance, separate from the confirmation cohort's tests (V-H1 to V-H4).

## 5. Values in the FY2024 cohort (exploration)

[sides_v3.json](../measurements/national_s1/explore_bulk_sides/sides_v3.json) (B = 10,000, the code to be frozen). Values with the national mean subtracted, over damages with an excess on both sides (bulk worsening 152, other worsening 921). The parentheses give the 95% interval of the office-unit bootstrap (for the mean of worsening in other units, the site unit).

| Quantity | E7 previous | E7 current | E14 previous | E14 current |
|---|---|---|---|---|
| Mean of worsening in bulk-worsening units | +0.090 (−0.063 to +0.126) | −0.056 (−0.088 to +0.068) | +0.109 (−0.025 to +0.139) | −0.057 (−0.091 to +0.093) |
| Mean of worsening in other units | −0.006 (−0.026 to +0.015) | −0.003 (−0.021 to +0.015) | +0.014 (−0.004 to +0.031) | −0.003 (−0.024 to +0.016) |
| Bulk worsening − other | +0.095 (−0.050 to +0.134) | −0.054 (−0.091 to +0.075) | +0.094 (−0.030 to +0.128) | −0.054 (−0.087 to +0.100) |
| Same (regional mean) | +0.109 (−0.027 to +0.138) | −0.057 (−0.120 to +0.107) | +0.096 (−0.035 to +0.127) | −0.066 (−0.099 to +0.121) |
| Position of the side | indistinguishable | indistinguishable | indistinguishable | indistinguishable |

- Applying the rules of section 4, the FY2024 sentence is "The previous photographs were indistinguishable from photographs recorded at the same previous grade, and the current photographs were indistinguishable from photographs recorded at the same current grade."
- Counts for reading: 9 units, 6 known offices (5 with 5 or more damages), 152 damages with an excess on both sides. The lower bounds are reached.
- Damages without both excesses: bulk worsening 65 (61 of them recorded as no damage (a) at the previous inspection and d at the current one), other worsening 80. The mean visible severity (unsubtracted values, E7) is previous 0.66 and current 0.55 for the 65 bulk worsening, and previous 0.54 and current 0.52 for the other 80.
- The +0.15 (E7) and +0.25 (E14) on the previous side in the first computation (no lower bound on the national cells) included the 61 a→d damages compared with the means of cells with few photographs. In the second, these 61 remained only on the current side, and the current side came out at +0.01.
- Per transition (E7, previous and current): the 96 b→d damages, +0.06 and −0.04 (the 332 b→d damages of other units, −0.06 and −0.02); the 39 d→e damages, +0.19 and −0.13 (the other 178, +0.07 and +0.03); the 8 c→d damages, +0.16 and +0.14.
- Per scope (E7, bulk worsening − other, office unit): for previous photographs of 800 px or more (90 damages), the previous side is +0.098 (+0.008 to +0.130). The other scopes (corrosion, b→d, without the largest office) all contain 0.
- Per office (E7, in descending order of count, damages with an excess on both sides): previous +0.09 and current −0.06 (80 damages), +0.14 and −0.11 (45), +0.06 and +0.04 (11), −0.20 and +0.02 (7), +0.02 and +0.12 (6), +0.09 and +0.08 (3).
- Sensitivity rules (E7, previous and current): 4 or more pairs and 75% gives 20 units and 263 worsening damages, +0.057 and −0.036; 6 or more pairs and 90% gives 5 units and 96 damages, +0.074 and −0.039.

## 6. Order of execution

1. Commit this document and the code (`ml/src/cgm_ml/eval/bulk_sides.py`, test `ml/tests/test_bulk_sides.py`).
2. Create the frozen record at the repository root and commit it. Do this before the confirmation cohort's pairs are built (before step 5 of section 7 of the confirmation pre-registration).
   ```
   uv run --project ml python infra/onprem_k8s/make_final.py \
       --preregistration docs/research/2026-12-02_national_s1_confirm_sides_addendum.md \
       --final docs/research/measurements/national_s1_confirm_sides/final.json \
       --closure ml/src/cgm_ml/eval/bulk_sides.py \
       --code ml/configs/audit_confirm.yaml ml/uv.lock \
              docs/research/measurements/national_s1_confirm/final.json \
              docs/research/measurements/national_s1_confirm_bulk/final.json \
       --data-sha256 data/xroad/confirm2025/selection.json=b8a6d1d172a728600368ca8bc000553da0fa5809322239298d25ece72217e9d8 \
       --note "<0 節の内容と、確定の時点の PDF の件数>"
   ```
3. Send the sha256 of the frozen record to OpenTimestamps (`ots stamp`), and commit the proof and [TIMESTAMPS.md](../measurements/TIMESTAMPS.md).
4. Carry out steps 3 to 8 of section 7 of the confirmation pre-registration and section 7 of the first addendum as they are (this addendum does not change those procedures). The answers record (step 7 of section 7 of the confirmation) contains the extraction's blocks, as set in the first addendum. This addendum uses them for the size of the previous photographs.
   - If the confirmation pre-registration or the first addendum is recorded again (`make_final.py --amend`), it no longer matches the final.json pinned by this addendum, and `describe` does not run. In that case, this addendum is also recorded again, with the reason written in the change log.
5. After that, run `cgm_ml.eval.bulk_sides describe` only once.
   ```
   --config configs/audit_confirm.yaml --pairs ../data/xroad/photos/confirm2025/pairs
   --audit ../docs/research/measurements/national_s1_confirm/audit/audit.json
   --answers ../docs/research/measurements/national_s1_confirm/answers_sha256.json
   --n-boot 10000 --out ../docs/research/measurements/national_s1_confirm/sides.json
   ```
   It does not run if any of the following does not match. All results are reported.
   - This addendum's frozen record.
   - The sha256 of the answers, the pairs and the extraction's blocks (the record of step 7 of section 7 of the confirmation).
   - The audit results file (the one written by `confirm_audit`).
   - That the output file does not exist yet.
   - `explore` does not read the confirmation cohort (the code refuses).

## Change log

- 2026-12-02 (before freezing): revised after the new reader's first check.
  - The rule for the concluding sentence did not cover the 9 cases of the positions of the sides ("both apply" could not hold, and cases such as both the previous and the current being more severe fell into "cannot be separated"). The position is now determined per side, and the sentence is chosen mechanically from the 9 cases. No sentence is written when the counts are insufficient or when V-H1 is not supported.
  - The position had been determined from the site-unit intervals. As in the first addendum, it is determined from the office-unit intervals (with few bulk-worsening units, the site-unit bootstrap comes out too lenient).
  - Because the difference becomes positive even when only the mean of worsening in other units is negative, the mean of worsening in bulk-worsening units is also required to lie on the same side. The values with the regional mean subtracted are also required to lie on the same side.
  - Words that give a reason, such as "re-grading", were dropped. Since the same pattern can also arise from how photographs look in each unit or from the upper bound of the grades, the values per transition, b→d only, previous photographs of 800 px or more, excluding the largest office, and the sensitivity rules were added.
  - A lower bound of 20 photographs was also placed on the national cells. The counts for reading are counted over damages with an excess on both sides. Damages whose office is unknown are marked. The share of replicates without a value is reported. `explore` was made not to read the confirmation cohort.
  - With these revisions, the FY2024 values were recomputed (sides_v2.json). The excess on the previous side went from +0.15 and +0.25 to +0.09 and +0.11, and at the office unit both sides became "indistinguishable". The wording of the exploration record and of the flagship outline was weakened to match.
- 2026-12-02 (before freezing, the same reader's third check): there was no blocking point. The wording of n' (the previous or the current side) and the groups for which the excluded damages are reported (the 2 worsening groups) were corrected.
- 2026-12-02 (before freezing, the same reader's second check): the previous and the current side had been averaged over different damages (the 65 a→x damages were excluded from the previous side only). This was corrected so that both sides are reported only over damages with an excess on both sides, and for the excluded damages the count and the unsubtracted values are reported. FY2024 was recomputed (section 5, sides_v3.json; the current side went from +0.01 to −0.06, and the positions do not change). Along with this, the following were done: the E14 sentence is also decided by E7's V-H1; k in the sentence (the number of known offices) and n' are defined; the section references are fixed.
