# 2026-11-27 — Pre-registration of the replication in Chubu (draft): can a consistent rater verify recorded changes even in a region it was not trained on?

> English translation of [`2026-11-27_chubu_preregistration.md`](../2026-11-27_chubu_preregistration.md) (sha256 `cc353b7549850e94e4ecd3353de2069b89d58317334f617b3408d12e2dfec9ac`, as committed in `0bafc8f`). Translated on 2026-12-04 for readers who do not read Japanese. The Japanese document is the registered version; where the two differ, the Japanese governs. Labels, numbers, hashes, paths and code are kept as in the original.

> Entry type: `analysis` (draft pre-registration). Plan: [../paper/national_plan.md](../../paper/national_plan.md). Kanto's S1: [2026-10-25_p1_s1_preregistration.md](2026-10-25_p1_s1_preregistration.md). National S1: [2026-11-24_national_s1_preregistration.md](2026-11-24_national_s1_preregistration.md).
> The regional inspection database of 11 offices of the Chubu Regional Development Bureau (`data/chubu_archive`, provided under the same research-use conditions as Kanto, with original photographs).
> Until this file is frozen, not a single answer is produced for the Chubu photographs, and not a single quantity of this analysis is computed. What has been seen so far is the records only; there is not a single rater answer. The records seen are the following.
> - Counts in the records (bridges, inspection fiscal years, rows per photograph category (写真の区分); the extraction statistics also include the shares of recorded changes)
> - Counts used to decide which photographs to copy
> - Checks of the records before freezing ([record_checks](../measurements/chubu/record_checks.json): damages that share photographs, overlap with the registry, the folders of the previous photographs, the number of recorded changes per type)
>
> Changes after freezing are written only in the change log at the end.

## 1. Questions

- **C-S1 (primary)**: with the same raters, the same quantities and the same tests as Kanto's S1, check whether recorded changes follow the changes in the photographs in a region on which the raters have never been trained (Chubu). Chubu uses the original photographs in the bureau database, so the image route is the same as in Kanto (the national S1 uses photographs embedded in PDFs).
- **C-M (descriptive)**: how well the raters can read damage type and grade in photographs from a region they were not trained on. The same quantities as Kanto's test-ID are reported.

## 2. Data

- **Records**: Chubu's bureau database is read with the same extraction as Kanto (`s_20261009_inspection_vlm_extract.py --data-root`). 1,217 bridges. The inspections are in fiscal 2024 (1,204 bridges); the previous ones are in fiscal 2019–2021.
- **Photographs to copy** (decided before seeing the results; `s_20261127_chubu_photo_selection.py`, [selection](../measurements/chubu/selection.json), the sha256 of the lists in [selection_sha256](../measurements/chubu/selection_sha256.json)):
  - All current and previous photographs (28,641) of the 8,970 damages (644 bridges) that have photographs in both cycles
  - From the damages with 2 or more current photographs (those with no previous photograph), the photographs of 4,000 damages in salted order (10,250 photographs; the noise floor)
  - From all current photographs (259,584), 5,000 photographs in salted order (C-M; includes photographs that overlap the 2 sets above; aligned with Kanto's test-ID, which holds all photographs of its units)
  - 43,366 photographs in total. Including the photographs drawn from the remaining photographs under the first draft, 43,891 photographs were copied to working storage. The 43,366 photographs after the sampling was corrected to draw from the whole set are all among the copied ones. The photographs are kept only on the Mac, Miyabi and the lab's computers, and are not taken outside.
- **Linking photographs and records**: with the copied photographs in place, the extraction is redone (searching the actual folders), and only the records of the copied photographs are used. The records from when the photographs to copy were decided (linked through the listing) are kept in `chubu_v1_listing`.
- **Record rules and pairs**: built with the same code as Kanto.
  - The per-photograph record rules (G1, G3, G4, 400 days from the inspection period; `inspection_vlm golds`).
  - Groups of duplicate photographs (`dedup`). Duplicates are searched for only among the copied photographs.
  - Cross-cycle pairs and two photographs from the same inspection (same-inspection pairs) (`inspection_pairs build`). For the damages with photographs in both cycles, all current and previous photographs were copied, so Kanto's rules apply as they are.
  - Rows of the previous photographs (`inspection_pairs export`). Photographs are used at 1,280 px or less (`cache`).
- **Shared photographs**: the grades of a pair (g1, g0) are taken, as in Kanto, from the per-photograph gold (the most severe row on that photograph that satisfies the rules). When 1 photograph has rows for several damages, the grade of another damage enters. Counted from the records alone, the results are as follows, and the construction that is the same as Kanto's is the primary one.
  - Chubu: 1 of the 7,720 damages with photographs in both cycles (its category of recorded change does not change)
  - Kanto's half B: 1 of 3,541
  - As a sensitivity analysis, the quantities without the damages whose own row's grade differs from the gold are also reported.
- **Noise floor**: same-inspection pairs are built only from the damages all of whose current photographs were copied (the damages in both cycles and the 4,000 selected damages).
- **Pairs read by the audit** (`s_20261127_chubu_pairs_main.py` → `chubu_v1/pairs_main`): rebuilt each time from the pairs of `inspection_pairs build`. The noise floor is limited as above, and the damages that include photographs in the overlap below are removed.
- **Site units**: built with the same rules as Kanto's split (bridges in the same office whose names have the same stem, bridges within 300 m, bridges connected by duplicate photographs).
  - The 300 m rule is applied over all bridges in the bridge record cards (karte, カルテ), including the bridges whose photographs were not copied (1,217; all coordinates in decimal degrees).
  - All Chubu photographs are assigned to `test_region`, and all units are for confirmation (`inspection_vlm split --held-out-region`).
- **Overlap with Kanto's training photographs**: the Chubu current photographs whose difference hashes (horizontal and vertical) are both within 4 bits of a Kanto training photograph (or whose bytes are identical to one) are counted (`s_20261127_chubu_leak_check.py`, right after `dedup`).
  - Damages that have such a photograph among their current photographs are removed from both the cross-cycle pairs and the same-inspection pairs. They are also removed from the C-M rows. The counts are reported.
- **Overlap with the national forecast registry**:
  - All 150 deposited Chubu bridges are in this bureau database. Of the damages whose photographs were copied, 1,383 (919 cross-cycle damages, 464 noise-floor damages) are on them.
  - The national S1 reads the fiscal 2024 photographs of the same bridges from PDFs. On these 150 bridges, the two studies are not independent.
  - As a sensitivity analysis, the C-S1 quantities without these 150 bridges are also reported (`s_20261127_chubu_sensitivity_pairs.py`; it stops if not a single bridge matches).
  - The two pre-registrations are frozen before either audit is run (the national S1 was already frozen on 11/25).
- **Halves**: no split (`cgm_ml.eval.audit --all-units`; in this form, the audit stops if any pair is not for confirmation).

## 3. Raters and quantities

- **Raters**: E7 (primary) and E14 (robustness). The same merged weights on Miyabi that produced Kanto's answers (S1 half B and test-ID) (`runs/e7-azure/merged`, `runs/e14-grpo/merged-600`). The sha256 of the file list of the NAS copy is 7c0c27f6… for E7 and 3666fe33… for E14.
- **Settings**: the same as Kanto.
  - `batch_infer.pbs`, BF16, 1 greedy-decoding answer and 8 samples at temperature 1, at most 256 tokens, seed 0.
  - The prompt matching is done with the same settings as Kanto's P1-W1, and only results with parity=ok are used. If the result is differ, the answers are not used; the problem is fixed, inference is rerun, and this is written in the change log.
- **Reproduction check**:
  - The same 500 reproduction rows as in Kanto's P1-W1 (Kanto current photographs) are added to both the current-photograph jobs and the previous-photograph jobs (`s_20261127_chubu_check_rows.py` → `rows_all.jsonl` in each folder).
  - Greedy jobs: unless at least 97% of the (type, grade) answers are the same as the answers of Kanto's original evaluation, the Chubu answers are not used (`cgm_ml.eval.check_rows`; missing answers and unparseable answers are counted as "different"). The work is stopped, the cause is investigated, and this is written in the change log (in P1-W1: E7 99.2%, E14 98.6%).
  - Sample jobs: samples at temperature 1 do not necessarily give the same answers, so no threshold is set. The share of rows in which the most frequent (type, grade) among the 8 is the same as that of Kanto's original 8 is reported as a descriptive quantity (`check_rows --samples`).
- **Freeze guard**: the scripts that write the inputs of the audit and of C-M (`pairs_main`, the sample rows, the reproduction rows, the sensitivity analysis) do not run unless this document and the code have the sha256 values recorded in [final.json](../measurements/chubu/final.json) (`s_20261127_chubu_gate.py`).
- **Rows**: current photographs in `export/test_region/rows_all.jsonl`, previous photographs in `export/pairs_previous/rows_all.jsonl` (the 500 reproduction rows come after the Chubu rows). The Chubu rows use configuration PM and are built with the same function as Kanto's evaluation rows. The job item count (WORK) is set to the number of lines in `rows_all.jsonl`.
- **Quantities**: as in `cgm_ml.eval.audit` (the same as Kanto's S1). Intervals by site-unit cluster bootstrap (B = 10,000, seed 0). The current code reproduced the 226 frozen values of Kanto's half B exactly, for both E7 and E14 ([kanto_half_b_rerun](../measurements/chubu/kanto_half_b_rerun.json)).
- **Runs**:
  - The answers of the first run that finishes to the end are used. A run that stops is resumed from where it stopped.
  - After checking that every row has an answer, the sha256 of the answer files is committed before the audit.
  - The audit configuration is `ml/configs/audit_chubu.yaml`.

```
cd ml && PYTHONPATH=src:../alg uv run --group analysis python -m cgm_ml.eval.audit \
    --config configs/audit_chubu.yaml --pairs ../data/derived/inspection_vlm/chubu_v1/pairs_main \
    --all-units --n-boot 10000 --out ../docs/research/measurements/chubu/audit
```

## 4. Tests (C-S1, E7)

The decisions use the output of `cgm_ml.eval.audit.decide` as it is (on Kanto's half B, it was checked to give the same decisions as those made by hand).

- **C-S1-H1 (prerequisite, positive control)**: repairs are visible (AUROC of improvement vs. unchanged, downward, p_above < 0.05). If this is not met, H2–H4 are not interpreted.
- **C-S1-H2**: recorded worsening of concrete cracking (type `ひびわれ`; deck slab cracking, `床版ひびわれ`, is not included) is distinguishable in the photographs (AUROC > 0.5).
- **C-S1-H3**: recorded worsening as a whole is distinguishable in the photographs. AUROC excluding the site unit with the most worsening records > 0.5 (if the counts are tied, the one with the smaller hash is excluded).
- **C-S1-H4**: recorded worsening of corrosion (type `腐食`) is distinguishable in the photographs (AUROC > 0.5).
- H2–H4 are decided at α = 0.05 with Holm's correction. The test of a type with fewer than 15 worsening records is not decided. The 15 are counted after removing the damages whose answers cannot be parsed. From the records alone, there are 135 cracking worsenings and 344 corrosion worsenings, so both are expected to be decided.

## 5. Descriptive only

- **C-S1**:
  - Table by type (15 or more worsenings)
  - Cycle difference, noise floor, direction
  - Site × type clusters (kept as hashes)
  - The same quantities with E14
  - Sensitivity analyses: bootstrap with offices as clusters, without the 150 deposited bridges, without the damages whose grade is replaced through a shared photograph
  - Difference from Kanto's half B: the differences in the point estimates of the H1–H4 quantities (Chubu − Kanto). No intervals are attached.
- **C-M**:
  - On the rows of the 5,000 sampled photographs (`export/test_region/rows_sample.jsonl`, `s_20261127_chubu_sample_rows.py`), the same quantities as in the OES test-ID table are reported with the same code (`cgm_ml.eval.progress`, configuration `ml/configs/progress_chubu.yaml`, B = 2,000).
  - Quantities: type (`type_accuracy`, `family_accuracy`), grade (`degree_qwk`, `degree_within_one`), missed severe damage (`severe_undercall_rate`), false alarms on photographs without damage (`false_alarm_rate`). All are computed from the greedy-decoding answers, with intervals from a site-unit cluster bootstrap.
  - The operating point k of the selection that uses samples is fixed at Kanto's values (2 for E7, 1 for E14) and is not chosen on Chubu.
  - Shown side by side with Kanto's test-ID values (E7: type 0.806, QWK 0.733, false alarms 0.100, missed severe 0.263; [metrics](../measurements/oes2027_progress/test_id/metrics.json)). The differences are not tested.
- **PDF vs. bureau database comparison** (descriptive, after the two audits): on the 150 deposited bridges, the damages that entered both the national S1 (PDF photographs) and C-S1 (bureau database photographs) are linked by the same method as the Kanto matching (photograph number, 写真番号), and the differences in the quantities on the same damages are reported.
  - The national S1 answers are FP8 on gpu48_node and the C-S1 answers are BF16 on Miyabi, so this difference mixes the difference in image route with the difference in precision.
  - The size of the image-route difference alone is seen in the national S1's Kanto comparison (both kinds of photographs on gpu48_node).

## 6. Interpretation and reporting

- H1 supported → the rater that learned on Kanto also distinguishes repairs in photographs of a region it was not trained on. H2–H4 are read the same way as in Kanto.
- A difference from Kanto is one of the regional differences (recording practice, photography, deterioration); this analysis alone does not separate them. In Chubu, the share of recorded improvement is higher than in Kanto (34% vs. 8% from the records alone). This too is written up as a difference in recording practice.
- On the 150 deposited bridges, this study is not independent of the national S1, so the two are not counted as independent replications.
- It is not written up as inspector error. The offices are not named and not ranked. Photographs are not printed in the paper. Before anything is released outside, it is checked with Prof. Chun.

## 7. Order of execution

1. Freeze this document (commit).
2. On gpu48_node, run the following in order. Every dataset step is given `--root ../data/derived/inspection_vlm/chubu_v1` (because if it is left off, the step writes into Kanto's working area).
   1. Redo the extraction (`s_20261009_inspection_vlm_extract.py --data-root <chubu_archive> --out <chubu_v1>`; the listing is not used)
   2. `python -m cgm_ml.datasets.inspection_vlm golds`
   3. `python -m cgm_ml.datasets.inspection_vlm dedup --photo-root <chubu_archive>`
   4. `s_20261127_chubu_leak_check.py`
   5. `python -m cgm_ml.datasets.inspection_vlm split --held-out-region`
   6. `python -m cgm_ml.datasets.inspection_vlm cache --photo-root <chubu_archive>`
   7. `python -m cgm_ml.datasets.inspection_vlm export`
   8. `python -m cgm_ml.datasets.inspection_pairs build`
   9. `python -m cgm_ml.datasets.inspection_pairs cache --archive <chubu_archive>`
   10. `python -m cgm_ml.datasets.inspection_pairs export`
   11. `s_20261127_chubu_pairs_main.py`, `s_20261127_chubu_sample_rows.py`, `s_20261127_chubu_check_rows.py`, `s_20261127_chubu_sensitivity_pairs.py`
3. Pack `rows_all.jsonl` and all the photographs it points to into shards (`python -m cgm_ml.datasets.pack_rows`, with SHA256SUMS) and send them to Miyabi. Run the E7 and E14 inference (regular-g, 1 node each; greedy decoding and samples for each of the current and the previous photographs; check the token limit and report the number used).
4. Collect the answers and, after checking the following 3 points, commit the sha256 of the answer files.
   - Every row has an answer
   - The prompt matching is parity=ok
   - The reproduction check passes (`cgm_ml.eval.check_rows`)
5. Right before the audit, check that this document and the code are the same as in final.json (run `s_20261127_chubu_gate.py` as a command).
6. Run the audit only once (the primary audit above, and the 2 sensitivity analyses with `--pairs` set to `pairs_without_registry` and `pairs_without_shared`). Run C-M (`cgm_ml.eval.progress --config configs/progress_chubu.yaml`) only once as well, and report everything.

## Change log

- 2026-11-27 (before freezing): revised after a review by a new reader.
  - Made the C-M sample draw from all current photographs.
  - Counted the shared photographs and the overlap with the national registry from the records alone.
  - Limited the noise floor to the damages whose photographs were all copied.
  - Made the 300 m rule apply over all bridges in the karte.
  - Fixed the k of C-M at Kanto's values.
  - Defined the reproduction check and what is done when the matching does not agree.
  - Decided to check the overlap with Kanto's training photographs.
  - Rewrote the execution commands to go 1 step at a time.
- 2026-11-27 (before freezing, the same reader's 2nd round):
  - Put the removal of photographs that overlap Kanto's training photographs into code (`pairs_main`, the sample rows), and decided to run it right after the duplicate check.
  - Added the reproduction rows to the previous-photograph jobs as well, and wrote the code that builds the rows and the code for the 97% decision.
  - Wrote that the PDF vs. bureau database comparison mixes in the difference in precision.
  - Added the sensitivity-analysis commands to the order of execution.
  - Decided to pin this document and the code with final.json.
- 2026-11-27 (before freezing, the same reader's 3rd round): applied the 97% threshold to the greedy jobs and made the sample jobs descriptive. Decided to check the pinning right before the audit as well, and added the analysis code and configurations to final.json. Decided to build the job item count and the shards from `rows_all.jsonl`.
