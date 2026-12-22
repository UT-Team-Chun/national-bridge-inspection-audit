# 2026-11-24 — Pre-registration of the national S1 (draft): can the recorded changes be checked in the nationwide photographs as well?

> English translation of [`2026-11-24_national_s1_preregistration.md`](../2026-11-24_national_s1_preregistration.md) (sha256 `f515ce9a9e7825d568a2826f7dbecb279eeada327b7422753c18327a5c540b8d`, as committed in `bc79a53`). Translated on 2026-12-04 for readers who do not read Japanese. The Japanese document is the registered version; where the two differ, the Japanese governs. Labels, numbers, hashes, paths and code are kept as in the original.

> Entry type: `analysis` (draft pre-registration). Plan: [../paper/national_plan.md](../../paper/national_plan.md) (S1 of the flagship claim "auditing the nation's inspection records with a consistent AI eye"). Kanto S1: [2026-10-25_p1_s1_preregistration.md](2026-10-25_p1_s1_preregistration.md).
> This draft is frozen **before** the national forecast registry ([pre-registration](2026-11-22_national_registry_preregistration.md)) is scored. The freezing is shown by the commit of this document and by the commit of [final.json](../measurements/national_s1/final.json), which records this document's sha256.
> Until it is frozen, not a single photograph page of the deposited bridges' FY2024 PDFs is read. The way the photograph pages are read and the way the pairs are built were developed and checked only on the 33 Kanto bridges, whose FY2024 records have already been seen. Changes after the freezing are written only in the change log at the end of this document.

## 1. The question, and what is known from Kanto

The Kanto S1 had a consistent rater (E7) read the previous and current photographs separately, and checked whether the recorded changes follow the changes in the photographs (half B, 3,541 damages). Repairs were visible in the photographs (AUROC 0.785). Recorded worsening was partly visible overall (0.621 excluding the site with the most worsening, 0.629 including it), and was also visible for concrete cracking (ひびわれ; 0.746) and corrosion (腐食; 0.639).

The national question is whether this picture holds in regions outside Kanto when the same rater measures the same quantities. The rater has been trained on Kanto photographs. None of the 1,273 deposited bridges shares a facility ID with the 693 Kanto bridges, and none lies within 50 m of one ([registry_overlap](../measurements/national_s1/registry_overlap.json)). For the rater, the nationwide photographs are photographs from regions it has never seen.

## 2. Data

- **Bridges**: the 1,273 bridges deposited in the national forecast registry (9 regions). The PDFs of the full FY2024 report sets are fetched for scoring the registry; there are no new requests for this analysis.
- **Photograph pages**: Part 3-2 (その 3-2), the damage photographs (損傷写真), is read with `alg.core.inspection_record.xroad_pdf_photos`. A block holds 1 photograph and its record (photograph number (写真番号), date taken (撮影日), member name (部材名), element number (要素番号), damage type (損傷の種類), damage grade (損傷程度), previous grade (前回の程度)). Previous-photograph blocks are those whose photograph number is "previous-N" (前回-N). Blocks whose number is "previous" (前回) with an unreadable N, and blocks whose number is in neither form but which have a previous-inspection fiscal year (前回点検年度), are also treated as previous. Blocks whose number is digits only are treated as current even if a previous-inspection fiscal year is written in the memo (メモ), and their count is reported. On the 33 Kanto bridges, the 7,065 current-photograph blocks and the 1,047 previous-photograph blocks were the same in number as in the bureau database photograph table (tbl_photos). Of the 6,427 photographs with an image, the numbers agreeing with the bureau database were 6,423 for element number, 6,414 for type, 6,425 for grade, 6,425 for previous grade and 6,427 for date taken. For the 1,047 previous photographs, 1,046 or more agreed on every field ([kanto_photo_check](../measurements/national_s1/kanto_photo_check.json)). Most of the images embedded in the PDFs are JPEGs of 1,023–1,598 px, and their pixel counts are also tallied in the same file.
- **Member and material**: the member name and material given to the rater are taken from the rows of the evaluation table (評価表; `xroad_pdf`) in the same PDF. The lookup follows the same order as when the bureau database looks up an element's material (`MaterialIndex`): a row with the same span (径間), member name (the name in the evaluation table) and element number; a row that is the same except for the span's division number (分割番号); a row for the same member in the same span; a row for the same member in the same bridge. Element numbers are assigned per member (there are both a main girder (主桁) 0101 and a deck slab (床版) 0101), so the member name is included in the key. If the rows disagree on a value, the value agreed on by the rows with the same damage type as the block is used; if there is none, the most frequent value. If there is no row at all, the value is left empty and counted. The member name is the formal name of the code (`members.member_code`); if there is no code, the member name in the PDF is used. For material, S is steel (鋼), C is concrete (コンクリート), and any other code is other (その他) (in the bureau database, too, everything other than steel and concrete is other).
- **Damage**: (bridge, span (including the division number), member name, element number (without the position code), damage type). Previous-photograph blocks and current-photograph blocks are joined on this key.
- **Record rules**: the same rules (`qc.label_quality`) as are used for keeping current photographs in the bureau database are applied to the records of the current-photograph blocks. The grade must be on that type's scale (G1), the type must fit the member's material (G3) and the member's category (G4), and the date taken must not be more than 400 days away from the inspection period. Because the PDFs do not give a period for each bridge, the inspection period is taken to be FY2024 (2024-04-01 to 2025-03-31). A record with a type and grade a is treated as a record of an inspection that found no damage, and the type is kept in the pairs (as in the bureau database).
- **Recorded change**: the grade (g1) of the damage's current record (blocks that satisfy the rules, including blocks whose photograph was replaced by a dummy because a person appears in it) and the previous grade (g0) of the same block. Damages whose current records disagree with one another on g1 or g0 are excluded, and their number is reported. On the type's scale, if g1 is more severe than g0 the change is worsening, if less severe it is improvement, and if the same it is unchanged.
  - When 1 photograph had rows for several damages, the bureau database pairs used the grade of that photograph's most severe row. Nationwide, each block's own row is used. The difference in Kanto is counted in the cross-check at the end.
- **Photographs not used**: dummies; photographs whose image is not embedded or cannot be extracted; images that appear in 5 or more blocks (substitute images that are not photographs); images that appear in 2 or more bridges; current photographs that are byte-identical to the previous photograph of the same damage. The number of each is reported.
- **Photograph order**: by the numeric value of the photograph number (for previous photographs, the N of previous-N), then by page order. The audit reads each damage's first current photograph and first previous photograph (as in Kanto).
- **Fiscal year of the previous inspection**: the fiscal year written in the PDF is used as is, and the count for each fiscal year is reported (on the 33 Kanto bridges, 929 photographs in FY2019, 74 in FY2020 and 44 in FY2021).
- **Two photographs from the same inspection (same-inspection pairs)** (noise floor): damages with 2 or more usable current photographs, all of the same grade.
- **Photographs without damage** (type NON): not put into the pairs; put only into the same-inspection pairs (as in the bureau database).
- **Site units**: the same rule as the Kanto split (`splits.site_groups`). Bridges in the same office whose names have the same stem, or bridges within 300 m of each other (regardless of office, as long as they are connected), are grouped together. In addition, bridges that have the same image (excluding substitute images) are grouped together. Office and bridge names are taken from the FY2019 form 0 (様式 0) (`cgm_ml.datasets.xroad_offices`: all 1,273 bridges have an office, and there are 79 offices). A bridge whose office is unknown is not grouped with other bridges by name. The Kanto split also grouped sites that had similar photographs (near-identical photographs), but nationwide only identical images are used for grouping.
- **Halves**: no split. The Kanto S1 serves as the exploration, and all of the national data are used for confirmation (`cgm_ml.eval.audit --all-units`).
- **No names shown**: bridges, damages, site units and offices are hashed with a salt (`data/xroad/photos/SALT`, created when the Kanto pairs were built) that is kept in the same place as the photographs and is not published. The salt's sha256 is written in final.json, and the registry pairs are built only with that salt (the build stops with a different salt or with no salt). No bridge or office name appears anywhere in the output. Region names are shown.
- **Code**:
  - Photograph extraction: `alg/scripts/s_20261124_xroad_photo_extract.py`. `--set registry` runs only when the result of the registry scoring exists and the sha256 of this document is the same as in final.json.
  - Pairs and inference rows: `cgm_ml.datasets.xroad_pairs` (configuration PM, images at most 1,280 px), with `--offices`, `--salt` and `--shards`. With `--shards`, it also writes the form passed to the inference jobs (rows and images bundled together).
  - Audit: `cgm_ml.eval.audit` (configuration `ml/configs/audit_national.yaml`).
  - Kanto image-route comparison: `cgm_ml.eval.image_route` (Section 5).
  - The sha256 of the code of the frozen version is written in final.json. Photograph extraction and pair building for the registry run only when the code in the working copy matches that sha256.

## 3. Raters and quantities

- **Raters**: E7 (primary) and E14 (robustness). The weights are the ones that produced the Kanto answers, merged into one on Miyabi, checked by sha256 and copied to the NAS (`models/merged/e7-merged`, `models/merged/e14-merged-600`).
- **Inference**: run on a lab machine (gpu48_node in onprem_k8s); the photographs do not leave the lab.
  - The environment is vLLM 0.31.0. The model is loaded in FP8 per 128×128 block, Triton kernels are used, and 1 RTX PRO 5000 is used. If gpu48_node cannot be used, another lab machine is set up with the same settings, and this is written in the change log.
  - The answers are 1 greedy-decoding answer and 8 samples at temperature 1, with at most 256 tokens. The random numbers for the samples use seed 0 (the default of `cgm_ml.infer.batch`).
  - The answers of the first run that finishes to the end are used. A run that stops is resumed from where it stopped with the same settings (the resume of `batch_core`). Before the audit, the sha256 of the answer files is committed.
  - The Kanto answers were produced in BF16 on Miyabi. Agreement on the same photographs has been measured in the OES deployment check. On the 16,826 Kanto test-ID photographs, the share with the same (type, grade) was 95.9% for E7 and 96.3% for E14 ([same_answers](../measurements/oes2027_fp8/same_answers.json)).
- **Input**: the same form as in Kanto (the photograph, plus the member name and material). The messages are built with the same function as the bureau database evaluation rows (`build_messages`, configuration PM). The prompt is determined only by the member name and material. On the 33 Kanto bridges, of the 624 damages paired in both, 615 had the same member name and material as the bureau database evaluation rows (cross-check at the end).
- **Quantities**: as in `cgm_ml.eval.audit`. Visible severity, visible change, AUROC, and the one-sided p value (the share of replicates at or below 0.5). Intervals are from a cluster bootstrap over site units (B = 10,000, seed 0).
- **Run**:

```
cd ml && PYTHONPATH=src:../alg uv run --group analysis python -m cgm_ml.eval.audit \
    --config configs/audit_national.yaml --pairs ../data/xroad/photos/registry/pairs \
    --all-units --n-boot 10000 --out ../docs/research/measurements/national_s1/audit
```

## 4. Tests (E7)

The decisions use the outputs of `cgm_ml.eval.audit.decide` and `region_repairs` as they are.

- **N-S1-H1 (prerequisite, positive control)**: repairs are visible. For the AUROC of improvement versus unchanged (downward change), p_above < 0.05. If this is not met, the rater is regarded as unusable on the nationwide photographs, and H2–H4 are not interpreted.
- **N-S1-H2**: recorded worsening of concrete cracking (type `ひびわれ`; deck-slab cracking, `床版ひびわれ`, is not included) can be distinguished in the photographs (AUROC > 0.5).
- **N-S1-H3**: recorded worsening as a whole can be distinguished in the photographs. AUROC > 0.5 after excluding the site unit with the most records of worsening. If several units have the same count, the one with the smaller hash is excluded.
- **N-S1-H4**: recorded worsening of corrosion (type `腐食`) can be distinguished in the photographs (AUROC > 0.5).
- For H2–H4, the Holm correction is applied to p_above, and the decision is made at α = 0.05. If a type has fewer than 15 records of worsening, that test is not decided (it is removed from the family). The 15 and the 30 in the next item are counted after excluding damages whose answers cannot be read.
- **N-S1-R (regions)**: for each region with 30 or more records of improvement, it is checked whether the point estimate of the repair AUROC exceeds 0.70 and the lower bound of the 95% interval (cluster bootstrap over that region's units) exceeds 0.5. If this holds in all such regions, it is supported. If there is no eligible region at all, it is not counted as supported. This is the plan's "repairs are visible in each region (above 0.70)", specified before the data are seen. It is reported as a question separate from H1–H4, and no correction is applied. Regions that do not meet it also have their counts and values reported.

## 5. Descriptive only

- The AUROC of recorded worsening by region.
- The table by type (15 or more records of worsening).
- The cycle difference (whether the previous photographs look milder; including differences in the generation of photography).
- The noise floor.
- Site × type clusters (10 or more records of worsening; kept as hashes).
- The same quantities with E14.
- The difference from Kanto half B.
- Sensitivity analysis: the H1–H4 quantities are computed again with a bootstrap that uses offices as clusters (the decisions stay with site units).
- Counts by fiscal year of the previous inspection.
- Counts of photographs and records that could not be used. Counted are dummies, images that are not embedded, substitute images, images shared across bridges, records excluded by the rules (by reason), g1 and g0 disagreements, how member codes were matched (same span, excluding the division number, disagreement, none), and pages where no photograph is found.
- **Kanto comparison (image route)** (`cgm_ml.eval.image_route`): at the confirmation sites among the 33 Kanto bridges, the damages paired in both the PDF and the bureau database are compared. For each damage's first current and previous photographs, E7 and E14 answer on gpu48_node for both the PDF photograph and the bureau database photograph (cache, at most 1,280 px). The prompt in both cases is the PDF row's, so only the image differs. The following 3 are counted. They show how large a difference between the national and Kanto results could arise from the image route (and gpu48_node's FP8) alone.
  - the share for which the greedy-decoding (type, grade) was the same for the 2 photographs
  - the mean difference in visible severity
  - the repair and worsening AUROCs (3 ways: PDF photographs on gpu48_node, bureau database photographs on gpu48_node, bureau database photographs on Miyabi; cluster bootstrap over site units, B = 2,000)

## 6. How the results are read and written

- H1 and N-S1-R supported → the rater trained in Kanto distinguishes repairs in the nationwide photographs as well. It can be used as a consistent yardstick across regions.
- The H2–H4 results are read in the same way as in the Kanto S1 (cracking follows the photographs, corrosion follows them partly, and so on). Differences between regions are due to one of the following: how the records are made, differences in photography, or differences in deterioration; this analysis alone does not separate them. For the difference between the PDF images and the bureau database images, the Kanto comparison in Section 5 shows its size.
- Results are not written up as inspectors' errors. Office names are not shown, and offices are not ranked either. Photographs are not put in the paper. Before anything goes out, it is checked with Professor Chun. Following xROAD's terms, only the results of the analysis are published.

## 7. Order of execution

1. Freeze this document (commit and final.json).
2. Score the national forecast registry once and commit the result (`infra/onprem_k8s/score_registry.sh`).
3. Building the photograph pairs: from the PDFs of the deposited bridges, extract the photographs and records (`--set registry`) and build the pairs and inference rows (on onprem_k8s; the photographs are kept on the NAS, and only structural counts are output).
   - If the reading breaks down on the PDFs of the deposited bridges (pages where no photograph is found, unreadable numbers, blocks for which no member code can be obtained, and so on), only the reading (the reader and the extraction) may be fixed, and only before inference. Only structural counts are used for the judgement; the recorded grades and the contents of the photographs are not looked at. Any fix is written in the change log, and the cross-check on the 33 Kanto bridges is redone.
4. Rater inference: greedy decoding and samples for E7 and E14, on both the national rows and the rows of the Kanto comparison in Section 5.
5. Run `cgm_ml.eval.audit` with the national configuration only once, and report everything.

At no stage are the photographs sent to an external API or to Azure, and they are shown to no one.

## Cross-check of the pairs in Kanto (before freezing, on the 33 bridges for which FY2024 has already been seen)

Pairs were built from the PDFs of the 33 Kanto bridges with the method of Section 2 and compared damage by damage with the bureau database pairs (`s_20261125_xroad_pairs_identity.py`). The PDF damages were linked, by the number of the current photograph, to rows of the bureau database photograph table (same bridge, photograph category (写真区分) 0, same photograph number, same type and element number).

- **Number of pairs**: 627 pairs from the PDFs, 626 in the bureau database (fit 246, confirm 380). Damages paired in both: 624 (confirm 378, fit 246). Only in the bureau database: 2; only in the PDFs: 3. The number of pairs per bridge was the same for 32 of the 33 bridges ([kanto_pairs_identity](../measurements/national_s1/kanto_pairs_identity.json)).
- **Recorded change**: for the 624 damages present in both, g0, g1 and the change were all the same. The difference due to the bureau database pairs using the grade of the photograph's most severe row did not arise in these 624 damages.
- **What the rater is told**: the member name was the same in all 624. The material was the same in 615. Of the rest, 5 had an empty material in the PDF, 3 had C in the PDF and steel in the bureau database, and 1 had X in the PDF and steel in the bureau database. The member code was the same in 613 (5 were empty in the PDF). Because the prompt is determined only by the member name and material, the text passed to the rater is the same as in the bureau database evaluation rows for 615 damages (98.6%).
- **First photographs**: the first current photograph read by the audit had the same number as in the bureau database for 610 damages (97.8%), and the first previous photograph for 623 damages. Where they differ, it is another photograph of the same damage, from the same inspection, with the same grade.
- **Images**: whether the image of a PDF block is the same as the bureau database photograph with the same number was compared with a difference hash (64 bits). Of the 1,246 first-photograph pairs, 1,244 were within 10 bits (median 0). All 755 pairs at the confirmation sites were identical. The 2 pairs that differed were at sites on the training side ([kanto_image_identity](../measurements/national_s1/kanto_image_identity.json)).
- **Extraction and pair counts** ([kanto_extract_manifest](../measurements/national_s1/kanto_extract_manifest.json), [kanto_pairs_stats](../measurements/national_s1/kanto_pairs_stats.json)):
  - The member code was obtained from the row of the same element for 7,304 blocks, from the row that is the same except for the division number for 15, from the same member in the same span for 108, and from the same member in the same bridge for 12. Of the 673 for which it could not be obtained, 638 were dummies with neither a record nor an image.
  - There was 1 substitute image, appearing in 35 blocks of 2 bridges.
  - Current records excluded by the rules: 9 with a grade not on the scale, 2 with a date taken in 2019, and 648 with no type (including dummies).
  - Damages whose g1 or g0 disagree: 62; same-inspection pairs: 471; units: 31 (grouped by distance alone, because there is no office table for the Kanto bridges).
  - Blocks whose number is digits only and whose memo has a previous-inspection fiscal year: 0; previous photographs with an unreadable number: 0; pages where no photograph was found: 0.

## Change log

- 2026-11-25 (before freezing): following a review by a new reader (an agent reading this project for the first time), the draft and the code were fixed.
  - Linking of member codes and materials: the member name was added to the key, and the lookup was made the same as the bureau database's. Before the fix, the code of a different member with the same element number was sometimes attached.
  - Record rules: the G1, G3, G4 and date-taken rules were added. The records of dummies are also included in the agreement check.
  - Photographs not used: substitute images, images shared across bridges and images identical to the previous one are excluded. Photographs are ordered by the numeric value of their number.
  - Site units: the rule was made the same as for the Kanto split.
  - No names shown: identifiers were made into salted hashes.
  - Decision code: the per-region quantities and the N-S1-R decision, the H1–H4 decisions, and the sensitivity analysis with offices as clusters were added.
  - Freezing and extraction: the freezing was placed before the registry scoring, and the extraction was made to run only with the frozen version.
  - The inference settings and the Kanto comparison (image route) were added.
  - On the 33 Kanto bridges, the damage-by-damage cross-check and the image cross-check were done and written up at the end.
- 2026-11-25 (before freezing, the same reader's 2nd round): the remaining points were fixed.
  - Blocks whose number is digits only are current photographs even if the memo has a previous-inspection fiscal year.
  - Same-inspection pairs, too, require all the kept records of the damage to have the same grade.
  - The salt was fixed (its sha256 is written in final.json), and the registry pairs are built only with that salt.
  - The random seed for inference (seed 0) and the run to use (the first one that finishes to the end) were decided.
  - How to fix the reading if it breaks down on the deposited bridges (before inference, judged on structural counts only) was decided.
  - The code for the image-route comparison (`cgm_ml.eval.image_route`) was named.
  - How N-S1-R is handled when there is no eligible region was decided.
  - The cross-check figures were rewritten precisely (the number of pairs per bridge is the same for 32 of the 33 bridges, and so on).
- 2026-11-27 (after freezing): for the replication in Chubu ([draft pre-registration](2026-11-27_chubu_preregistration.md)), 2 files of the frozen code were changed. Neither changes any quantity of the national S1. At this point, not a single answer or quantity of the national S1 exists (the registry was scored at 12:40 on the same day).
  - `alg/alg/core/inspection_record/splits.py` (6444e9d): the split value `test_region` was added. The national S1 does not use it.
  - `ml/src/cgm_ml/eval/audit.py` (775e93b): the audit that uses all units (`--all-units`) was made to stop if there is any pair that is not for confirmation. All national pairs are for confirmation (`xroad_pairs` labels them `confirm`), so the results do not change.
  - final.json was issued again (`infra/onprem_k8s/make_final.py --amend`). The previous record (7a2f448) remains in `amendments`.
