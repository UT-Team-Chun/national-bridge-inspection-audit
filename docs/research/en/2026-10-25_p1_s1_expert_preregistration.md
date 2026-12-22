# 2026-10-25 — Pre-registration of S1's expert check: visible worsening that was not recorded, and recorded worsening that does not show in the photographs

> English translation of [`2026-10-25_p1_s1_expert_preregistration.md`](../2026-10-25_p1_s1_expert_preregistration.md) (sha256 `efe93480b686665c27791ab6cd39d8384c57883710671f862a7aae100f7d5633`, as committed in `0ccd909`). Translated on 2026-12-04 for readers who do not read Japanese. The Japanese document is the registered version; where the two differ, the Japanese governs. Labels, numbers, hashes, paths and code are kept as in the original.

> Entry type: `analysis` (pre-registration). The analysis that §4 of the S1 pre-registration ([2026-10-25_p1_s1_preregistration.md](2026-10-25_p1_s1_preregistration.md), 363d6de) said would be "pre-registered in a separate file before the workbooks are handed out".
> At the time this file is committed, the raters have not been chosen and no workbook has been made. There is not a single answer from the experts.
> The analysis code (`cgm_ml.expert.change_analysis`) used is the one in the same commit as this file. Changes are written only in the change log at the end of this file.

## 1. Why ask experts

In S1, a consistent AI rater (E7) graded the previous and the current photographs separately and showed that recorded worsening partly follows the change in the photographs (AUROC 0.62 in half B). This method, however, cannot tell the following 2 things.

- **Visible worsening that was not recorded**: the share of damages whose record is unchanged but that look worse in the photographs. It cannot be separated from the cycle difference (the way older photographs look).
- **Recorded worsening that does not show in the photographs**: the share of damages whose record is worsening but in which no worsening is visible in the photographs. Misses by the instrument (the model) cannot be separated from records made on grounds other than photographs (detailed investigations, flaw-detection tests).

Experts are asked to compare the 2 photographs side by side, and these are obtained, by two-phase sampling estimation, as shares of the population (the damages of half B).

## 2. Sample and workbook

- **First phase**: the cross-cycle damages of half B (3,541) were divided into 9 strata by recorded change (worsening, unchanged, improvement) and E7's visible change (beyond the 90% point of the noise floor: more severe, no change, less severe).
- **Second phase**: at most 35 damages per stratum were drawn in salted order ([measurements/p1_audit/half_b_n8/expert_sample_E7.json](../measurements/p1_audit/half_b_n8/expert_sample_E7.json), made in the confirmatory run of S1; 226 damages in total).

| Stratum (record \| visible change) | Stratum size | Number drawn |
|---|---|---|
| Worsening \| more severe | 11 | 11 |
| Worsening \| no change | 277 | 35 |
| Worsening \| less severe | 2 | 2 |
| Unchanged \| more severe | 85 | 35 |
| Unchanged \| no change | 2,781 | 35 |
| Unchanged \| less severe | 105 | 35 |
| Improvement \| more severe | 3 | 3 |
| Improvement \| no change | 171 | 35 |
| Improvement \| less severe | 106 | 35 |

- **Controls**: damages photographed twice on the same day with the same grade (half B) are added, making up about 1 in 10 of the items. Their true state is the same, so an expert's "one of them is more severe" amounts to variation in how they look (the experts' noise floor).
- **Workbook** (`cgm_ml.expert.change_study`, `change_workbook`): 1 item has 2 photographs. The order is set per item with a salt, and which one is the previous photograph, the recorded grade and whether the item is a control are hidden. The damage type and the member are shown. Each item is assigned to 2 raters in a balanced way.
  - Q1: which photograph shows the damage as more severe (Photograph 1 (写真 1) / Photograph 2 (写真 2) / about the same (同程度) / cannot judge (判断できない))
  - Q2 and Q3: the damage grade of each photograph (a to e / cannot judge)

## 3. Quantities

- **Direction**: Q1 is converted into a direction in time with the correspondence table (key). Current photograph more severe = worsening, previous more severe = improvement, about the same = unchanged. Cannot-judge answers and missing answers are not counted. For the controls, an answer that says either one is more severe is a "false change".
- **Item value**: the share of each direction among that item's answers (the counted answers). This comes to the mean over the 2 raters.
- **Population share**: for a recorded change R, with N_h the size of stratum h, Σ_{h∈R} N_h × (the mean of the item values in stratum h) / Σ_{h∈R} N_h.
- **Intervals and p-values**: a stratified bootstrap that resamples the items with replacement within each stratum (the controls are also resampled with replacement, separately; B = 10,000, seed 0). The one-sided p is the share of replicates at or below the null value 0.

## 4. Tests

- **Prerequisite (repairs are visible)**: among damages whose record is improvement, the share that "look improved" is larger than the same share among damages whose record is unchanged (one-sided p of the difference < 0.05). If this is not met, change is deemed not measurable with the combination of experts and photographs, and E-H1 and E-H2 are not interpreted.
- **E-H1 (unrecorded worsening)**: among damages whose record is unchanged, the share that "look worse" minus the share that "look improved" is greater than 0. Variation in appearance that has no bias in direction cancels out in this difference.
- **E-H2 (validity of the AI rater)**: Cohen's κ between E7's visible change (the second part of the stratum: more severe, no change, less severe) and the experts' majority direction (ties excluded) is greater than 0.
- Holm's correction is applied to E-H1 and E-H2, and they are decided at α = 0.05.

## 5. Descriptive only (not decided)

- E1: the share of unchanged records that look worse. E2: the share of worsening records that do not look worse. E3: the share of improvement records that look improved. The share of false changes among the controls.
- Agreement between raters: Krippendorff's α (nominal for direction, ordinal for grade).
- The experts' grades and the recorded grades: agreement of the previous photograph with the previous grade and of the current photograph with the current grade (exact agreement and QWK, per answer).
- The 3 × 3 table of E7's and the experts' directions. The number of items per stratum, and the number of items with counted answers. The number of cannot-judge answers.
- Sensitivity: with cannot-judge answers counted as "about the same". A site-unit bootstrap (resampling by site with replacement, ignoring the strata).

## 6. Interpretation

| Result | What is written |
|---|---|
| E-H1 supported | Among the records kept unchanged across 5 years, damages in which the photographs show worsening outnumber damages in which they show improvement. The difference (E1 − improvement) is presented as an estimate of the share of unrecorded worsening |
| E-H1 not supported | There is no evidence that unchanged records disagree with how the photographs look |
| E-H2 supported | The visible change from S1's AI rater agrees with the experts' judgments beyond chance (the experts corroborate the results of S1) |
| E2 is large | Many of the worsening records cannot be confirmed in the photographs (grounds other than photographs, such as detailed investigations or flaw-detection tests). This is written alongside S1's exploration (worsening whose memo (メモ) gives grounds other than photographs does not show in the photographs) |

- Whatever the results, everything is reported.
- This is not made into an assessment of inspectors or the agencies concerned. It is written as a matter of how records are made (the limits of the information that remains in 1 photograph), and checked with Prof. Chun (全先生) before publication.

## 7. Weaknesses written in advance

- Uneven weights: from the unchanged \| no change stratum, only 35 were drawn out of 2,781 damages (the weight of 1 item is about 79). The interval of E1 will be wide.
- When the photographs were taken: the order is hidden, but the older one might be guessed from the photographs' image quality or color. The cycle difference (small in S1, +0.016) may mix into the experts' directions, and deciding E-H1 on the difference (worsening − improvement) is also meant to cancel part of it.
- Cannot-judge answers are excluded on the assumption that, within a stratum, whether there is an answer is unrelated to its content (as a sensitivity analysis, the values with them counted as "about the same" are also shown).
- Raters' experience differs from person to person. For each item the mean of the 2 raters is taken, and the agreement between raters is shown.

## 8. Execution

```
cd ml && PYTHONPATH=src:../alg uv run --group analysis python -m cgm_ml.expert.change_analysis \
    --study ../data/derived/inspection_vlm/v1/expert/change_study --answers <返ってきたワークブックの置き場所> \
    --sample ../docs/research/measurements/p1_audit/half_b_n8/expert_sample_E7.json \
    --n-boot 10000 --out ../docs/research/measurements/p1_expert_change
```

- The workbooks are handed out through the lab's Drive (email is not used), after confirming that the raters are within the scope of the agreement on data use. The correspondence table (key.jsonl) does not leave our hands.
- Of the returned answers, nothing other than the number collected (how many have been filled in) is looked at until the command above has been run once.

## Change log

- 2026-11-30 (before the raters were chosen and before any workbook was made; there are no answers from the experts yet): following the plan (0-6 of [national_plan](../../paper/national_plan.md)), checks on the raters were added. The tests (prerequisite, E-H1, E-H2) and their quantities, sample and weights are not changed. What was added is used only for description and sensitivity analyses.
  - **Q4 and Q5**: added Q4 "Do the 2 photographs show the same place?" (same place (同じ場所) / different place (違う場所) / cannot judge) and Q5 "Which one do you think was taken first?" (Photograph 1 / Photograph 2 / cannot judge).
    - Q4 looks at whether the 2 photographs of a pair show the same place. It serves as one check on the result of the national S1 that, depending on the region, changes were less likely to show in the photographs.
    - Q5 looks at whether the order in which the photographs were taken can be guessed from the photographs themselves (the weakness about when the photographs were taken, section 7). The share of answers that correctly pick the previous photograph is given for each recorded change.
  - **Attention checks**: each file gets 2 rows that place the same photograph on the left and on the right (the correct answers are about the same for Q1 and same place for Q4). The number passed is given for each rater, and raters who passed fewer than half are shown with their names withheld. Estimates without those raters' answers are also given.
  - **Re-presentation**: for each rater, 5% of the items assigned to them (at least 1 item) are put once more in their last file, with left and right swapped. The share in which Q1, converted to a direction in time, was the same, and κ, are given. Only the first answers are used in the estimates.
  - **Sensitivity**: estimates are also given without the items that every rater who made a judgment marked as "different place".
  - The guideline for 1 file was revised to 25 to 35 minutes.
  - After collection, the design is explained briefly to the raters (that the order was hidden, and that there were controls and attention-check rows).
  - Code: `cgm_ml.expert.change_workbook`, `change_study`, `change_analysis` (with tests).
- 2026-12-07 (no workbook has been made yet and none has been handed out; there is not a single answer from the experts): following the second simulated review of the national paper ([2026-12-07_flagship_review_round2](../2026-12-07_flagship_review_round2.md): editor M2, methods, domain M1 items 1 to 3 and M3), 4 things were added. The tests (prerequisite, E-H1, E-H2) and their quantities, sample, weights and Holm family are not changed. What was added is not put in the Holm family and is reported as description. The criterion in (1) is there to fix, before any result is seen, the words that will be written. (Translation of the Japanese entry of the same date; Japanese file after the addition: sha256 `983c22e87c719ed430200ccf974c57658d715a505470397b80ea160799ee1e9d`.)
  - **(1) A criterion for substantive agreement**: E-H2 (κ > 0) shows only agreement beyond chance. The following 2 quantities are placed beside it.
    - κ_IPW: the 3 × 3 table of E7's visible change (the second part of the stratum: more severe, no change, less severe) against the experts' majority direction (ties excluded) is built with weight N_h / m_h on each item, and Cohen's κ is computed from that table. m_h is the number of items in stratum h whose majority direction is decided. This is the agreement over all damages of half B, with the unevenness of the draw undone (1 item of unchanged \| no change stands for about 79 damages). The unweighted κ (the E-H2 value) is shown beside it.
    - AUROC: the AUROC with which E7's continuous visible change ΔV (visible severity of the current photograph − visible severity of the previous photograph; the same value that set the strata) separates items whose expert majority is worsening from items whose expert majority is about the same (AUROC_worse). Improvement against about the same is given the same way with −ΔV (AUROC_better). Both use the weights above, counting each pair with the product of its 2 items' weights (ties count one half). Because the strata are set by ΔV, unweighted values come out high by as much as the extreme strata were over-drawn; they are shown for reference.
    - Intervals: 95% intervals from a stratified cluster bootstrap that resamples site units with replacement within each stratum (B = 10,000, seed 0). The weights are recomputed in each replicate.
    - Words to be written: only when the prerequisite is met and either the lower bound of the 95% interval of AUROC_worse exceeds 0.60 or the lower bound for κ_IPW exceeds 0.20 is it written that "the visible change from the AI rater agrees substantively with the experts' judgments". When only E-H2 is supported, it is written that "it agrees beyond chance, but substantive agreement cannot be shown". 0.20 is the upper end of Landis and Koch's "slight agreement".
    - When fewer than 10 items have a majority of worsening, or fewer than 10 a majority of about the same, AUROC_worse is not given and the reading rests on κ_IPW alone (likewise for AUROC_better).
    - Sensitivity: the same quantities are also given with cannot-judge answers counted as about the same (section 5).
  - **(2) By damage type**: the agreement quantities (unweighted κ, κ_IPW, AUROC_worse and AUROC_better, Krippendorff's α, the share answered same place in Q4) are given separately for corrosion (腐食) and cracking (ひびわれ), beside the overall values. E1, E2 and E3 are also given by type.
    - The draw within a stratum follows a salted order unrelated to type, so the same weights (N_h / m_h) are used as they are. The number of items per stratum and per type is also shown.
    - The criterion of (1) is also applied per type and written as description. The numbers per type are small and no power can be expected. When an interval straddles the criterion, it is written as "cannot be shown".
  - **(3) A Chubu stratum (photographs from outside Kanto)**: about 100 items are added from the pairs read in Chubu's C-S1 (`chubu_v1/pairs_main`, 7,692 cross-cycle damages, after removing the 28 that contain a photograph overlapping Kanto's training photographs).
    - First phase: the 7,692 damages are divided into 9 strata by recorded change and E7's visible change. The noise floor is the value from Chubu's audit (0.444 for E7, the threshold in [measurements/chubu/audit/audit.json](../measurements/chubu/audit/audit.json)).
    - Second phase: with the same draw as for Kanto (`cgm_ml.eval.audit.expert_sample`, in the order of `salted_digest(salt, "expert-sample", damage)`, the salt being the Chubu dataset's SALT), 10 damages per stratum (all of a stratum with fewer than 10). To these, 10 items are added as controls, in salted order, from pairs_main's pairs of 2 photographs from the same inspection (7,260).
    - Weights are built separately from Chubu's stratum sizes and are not mixed into the Kanto estimates (E1 to E3, the prerequisite, E-H1, E-H2). For Chubu, the quantities of (1) and (2) and the share of false changes among the controls are given as a pre-specified secondary reading (not decided).
    - The items are mixed into the same workbooks as the Kanto items, with the same blinding (order, recorded grade, whether the item is a control, which bureau the photographs come from), the same attention checks and the same re-presentation. Each item is assigned to 2 raters. The guideline for 1 file (25 to 35 minutes) is kept, and the added items are taken up by the number of files.
    - The Chubu photographs are used under the same agreement on data use as Kanto's, so they are handed out through the lab's Drive only to raters within that scope.
    - The file that records the draw (stratum sizes and the damages drawn) and its sha256 are committed before any workbook is made, and added to this change log.
    - The idea raised in the review (domain M1 item 2, editor M2) of showing national (xROAD) Hokkaido and Shikoku photographs to outside experts is withdrawn. The FY2025 confirmation did not confirm the regional difference (difference 0.003, −0.069 to 0.077), and the paper's claims no longer depend on those regions' photographs.
  - **(4) A single-photograph yardstick that does not depend on the records**: measures, without using the recorded grades, how far the corrosion grade can be told from 1 photograph, and how far the boundary between corrosion and deterioration of the anticorrosion function (防食機能の劣化) can be seen.
    - How well grades can be told: for items whose recorded type is corrosion, the agreement between raters (ordinal Krippendorff's α and exact agreement) of the experts' grades in Q2 and Q3 (per photograph) is given. The mean of E7's visible severity is given for each expert grade (b to e), and the AUROCs between adjacent grades and between b and d are computed. For the same photographs, these are placed beside the same quantities computed by recorded grade. If E7's value rises with the expert grade but not with the recorded grade, this is read as a limit on the side of the record; if it rises with neither, as a limit on the side of the photograph or the rater. The agreement between expert grades and recorded grades (exact agreement and QWK) is also given for corrosion alone.
    - The boundary between corrosion and deterioration of the anticorrosion function: 2 per-photograph questions are added to items whose shown type is corrosion or deterioration of the anticorrosion function.
      - Q6 and Q7: what is seen in Photograph 1 (Q6) and Photograph 2 (Q7) (corrosion with section loss and the like (板厚減少等を伴う腐食) / deterioration of the anticorrosion function only, such as coating deterioration or spot rust (防食機能の劣化だけ（塗装の劣化や点錆）) / neither is seen (どちらも見えない) / cannot judge (判断できない))
      - Q6 and Q7 come after Q5; the wording and order of Q1 to Q5 are not changed.
      - Among photographs recorded as corrosion, the share that the expert majority marks as deterioration of the anticorrosion function only (weighted) is placed beside the share of E7's 9 answers on the same photographs that name deterioration of the anticorrosion function. κ between the experts' majority answer and E7's majority answer (corrosion or deterioration of the anticorrosion function) and the agreement between raters (nominal α) are also given.
    - All of (4) is descriptive and is given separately for Kanto and Chubu.
  - **Added to the interpretation**:
    - The criterion of (1) is met: the visible change from S1's AI rater agrees substantively with the experts' side-by-side comparison of the 2 photographs.
    - Only E-H2 is supported: it agrees beyond chance, but substantive agreement cannot be shown. The paper does not write strongly about the validity of the AI rater.
    - The criterion is met for cracking but not for corrosion: for changes in corrosion, the AI rater agrees poorly even with the experts' comparison (with a note that the numbers per type are small).
    - E7's value rises with the expert grade but not with the recorded grade: the recorded corrosion grades do not fully reflect the grade visible in the photographs.
    - The experts see many photographs recorded as corrosion as deterioration of the anticorrosion function only: corrosion and deterioration of the anticorrosion function are hard to separate in 1 photograph, and part of the disagreement between records and photographs comes from this boundary.
  - **Weaknesses written in advance**:
    - The Chubu stratum has at most 10 items per stratum, and its intervals are wide. There are not enough items to test the difference between Kanto and Chubu.
    - The values per type also rest on small numbers, and no power can be expected.
    - The experts compare the 2 photographs side by side, whereas the AI rater reads each photograph separately. Side-by-side comparison is more sensitive to change, so if agreement is low, part of it comes from the difference in task.
    - Q2, Q3 and Q6, Q7 are answered with the 2 photographs side by side, so strictly they are not judgments of 1 photograph alone.
    - The damage type is shown, so the answers to Q6 and Q7 may be pulled toward the shown type. The share of photographs recorded as corrosion that are marked as deterioration of the anticorrosion function only tends to come out low.
  - **Procedure**: the code for (1) to (4) (κ_IPW and the AUROCs, the per-type tallies, the Chubu draw, Q6 and Q7) is committed before any workbook is made, and that commit is added to this change log. Before handing out, written consent is obtained from the raters to use their answers, with names withheld, in the paper, and whether an ethics review is needed at their institution is checked.
- 2026-12-08 (no workbook has been made yet and none has been handed out; there is not a single answer from the experts): following the third simulated review of the national paper ([2026-12-08_flagship_review_round3](../2026-12-08_flagship_review_round3.md): domain M1, statistics M4), the answers to Q6 and Q7, the quick reference and the photographs were corrected, 1 descriptive quantity was added, and 4 details of the computation were fixed. The tests (prerequisite, E-H1, E-H2) and their quantities, sample, weights and Holm family, and the criterion for substantive agreement in (1) (`substantive_agreement`), are not changed. What was added or fixed is used only for description outside the Holm family. (Translation of the Japanese entry of the same date; Japanese file after the addition: sha256 `301c70716cfa76fe4400ab96b97a0b02e5bf2085e67aa164ba8cb3eb1ea36743`.)
  - **(a) The answers to Q6 and Q7, the quick reference, the photographs**: in MLIT's inspection guidelines, corrosion b and c is superficial rust with no visible loss of plate thickness; only d and e show loss of plate thickness or marked expansion of the steel. With the answers of 2026-12-07 (corrosion with section loss and the like (板厚減少等を伴う腐食) / deterioration of the anticorrosion function only, such as coating deterioration or spot rust (防食機能の劣化だけ（塗装の劣化や点錆）) / neither is seen / cannot judge), the b and c rust that makes up most photographs recorded as corrosion had no answer of its own and was pushed toward the side of deterioration of the anticorrosion function. The answers are therefore now the following 5.
    - corrosion with section loss or marked expansion (corrosion d or e) (板厚減少・著しい膨張を伴う腐食（腐食 d・e 相当）)
    - superficial corrosion without section loss (corrosion b or c) (板厚減少を伴わない表面的な腐食（腐食 b・c 相当）)
    - deterioration of the anticorrosion function only (coating deterioration, spot rust, abnormal rust on weathering steel and the like) (防食機能の劣化だけ（塗膜劣化・点錆・耐候性鋼材さび異常等）)
    - neither is seen (どちらも見えない)
    - cannot judge (判断できない)
    - In the quantities that compare corrosion with deterioration of the anticorrosion function (the weighted shares, κ and α of (4)), the first 2 are counted together as corrosion, so the quantities of (4) keep their meaning. The breakdown of corrosion (d and e against b and c) and the counts of the 5 answers are given separately, weighted (description).
    - The dropdown of the workbooks handed out offers only the 5. The 2 answers of 2026-12-07 can still be read: corrosion with section loss and the like counts as d or e, and deterioration of the anticorrosion function only (coating deterioration or spot rust) as deterioration of the anticorrosion function only.
    - The quick reference now explains the difference between corrosion b, c and d, e, and deterioration of the anticorrosion function (deterioration of coating, plating, metal spraying and other films, and spot rust; abnormal rust on unpainted weathering steel; its grades are a, c, d and e, with no b).
    - Photographs are embedded at up to 960 × 720 pixels (320 × 240 before), and the size at which they show in the cell (320 × 240) is not changed. Raising Excel's zoom lets fine cracks and spot rust be seen enlarged.
  - **(b) A continuous quantity that keeps ties (description)**: items on which the 2 raters split between worsening and improvement, or between worsening and about the same, have no majority direction and drop out of κ_IPW and AUROC_worse. To see whether this dropping moves the results, S_human = (n_worse − n_better) / n_valid is computed per item (n_valid is the number of answers other than cannot judge, and the value runs from −1 to 1; a split between worsening and improvement gives 0, a split between worsening and about the same 0.5). The following 2 quantities are given over all items with a judgment.
    - `auroc_worse_tie_inclusive`: the AUROC with which ΔV separates items with S_human > 0 from items with S_human = 0. The weights are those of E1 to E3 (N_h / m_h, m_h being the number of items with a judgment in stratum h), and the unweighted value is shown beside it. It is not given when either side has fewer than 10 items.
    - `corr_delta_human_ipw`: the weighted Pearson correlation between ΔV and S_human. It is given only with 10 items or more and when neither is constant.
    - The intervals come from the same stratified cluster bootstrap as in (1). These quantities are used neither in the criterion of (1) nor in the interpretation.
  - **(c) Details of the computation (fixed before the code is run)**: the following 4 were fixed in `change_analysis` and `change_study`.
    - (i) In the bootstrap for the intervals of (1), each replicate also needs 10 items on each side of an AUROC (`minimum = 10`). A replicate short of them gives no value and is left out of the interval. The code so far computed a replicate's AUROC from as little as 1 item, so values pushed to 0 or 1 on a thin side could enter the interval.
    - (ii) The weights per type ((2)) are built per pair of stratum and type: N_{h,t} / m_{h,t}. N_{h,t} is the number of first-phase damages of type t in stratum h; `change_study` counts it with the audit's own cut into strata (`expert_sample`, which also leaves out pairs without a readable answer) and writes it in the key (`stratum_type_size`). When the workbooks are made, it is checked that the counts per type add up to the sample's N_h. When the key lacks it, N_h × n_{h,t} / n_h is used (n_h the items drawn in stratum h, n_{h,t} those of type t among them). m_{h,t} is the number of items of type t in stratum h with a decided majority direction (κ_IPW, AUROC) or with a judgment (E1 to E3, the quantities of (b)). When every item has a judgment and the key has no N_{h,t}, this is N_h / n_h, the same weight as before. This replaces the statement in (2) that the same weights (N_h / m_h) are used as they are. Even when corrosion and cracking differ in their shares of ties and of cannot-judge answers, the items missing in one type do not move the weights of the other. The weights for all items (`all`) stay N_h / m_h.
    - (iii) The intervals of (1) (site units resampled within each stratum) stay the main intervals. Beside them, as description, are the 95% intervals of a bootstrap that resamples site units across the strata at once (`joint_site_bootstrap`, with the same B and seed), so that when one site's items sit in several strata, their correlation stays in the interval. The share of replicates that lost a stratum is also given.
    - (iv) Q6 and Q7 ((4)) are tallied per pair of item and side (the item's previous or current photograph), not per photograph. Each pair is counted with the weight N_h / m_h of its own item's stratum (m_h being the number of pairs in stratum h with a decided majority answer). When the same photograph appears in 2 items of different strata, the result does not depend on the order of the items. When all photographs are distinct, the values are the same as before.
  - **Weakness written in advance**: loss of plate thickness is hard to see in 1 photograph, so the breakdown of corrosion into d, e and b, c is expected to separate even less well than the boundary between corrosion and deterioration of the anticorrosion function. The breakdown stays descriptive.
  - **Procedure**: the code (`cgm_ml.expert.change_workbook`, `change_study`, `change_analysis`) and its tests are committed before any workbook is made, and that commit is added to this change log.
- 2026-12-08 (freeze record right before workbook generation): following the procedure of 2026-12-07 and the entry above, the following were fixed before a single workbook was made. (Translation of the Japanese entry of the same date; Japanese file after the addition: sha256 `46ecd404fccfa67e22d98d638473cd671362bf32b1dedc8541519d1d16bcef36`.)
  - Code (`cgm_ml.expert.change_workbook`, `change_study`, `change_analysis` and their tests): commit `c5038c0` (`c5038c090fabef78a90165ca0bce1f71da23d4e5`).
  - The draw of the Chubu stratum (`chubu_v1/pairs_main`, 7,692 damages, threshold 0.444): [measurements/chubu/audit/expert_sample_E7.json](../measurements/chubu/audit/expert_sample_E7.json) (87 damages across the 9 strata, all 7 of `worse|down` and 10 of each other stratum, plus 10 same-inspection controls, 97 items in all), sha256 `36ce2b187fcdc2aa02c2f5370260098b0efe678ad450aff848a2780a289cc70b` (together with Kanto's confirmation-half B sample [measurements/p1_audit/half_b_n8/expert_sample_E7.json](../measurements/p1_audit/half_b_n8/expert_sample_E7.json), 226 damages, sha256 `72f1a3503813cd77d1067a26a54aa5f90518ac32decd5278418f8c5de883a038`, used to build the workbooks for the 4 raters `R1` to `R4`).
