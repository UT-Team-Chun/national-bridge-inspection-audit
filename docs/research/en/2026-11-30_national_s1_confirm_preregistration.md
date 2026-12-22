# 2026-11-30 — Pre-registration (draft) for the national S1 confirmation cohort (FY2025): checking the regional differences on new bridges

> English translation of [`2026-11-30_national_s1_confirm_preregistration.md`](../2026-11-30_national_s1_confirm_preregistration.md) (sha256 `821e16010d63cde1ca325b438624fd04c66a4a88731e32a5d626c1146b372d86`, as committed in `54dcfec`). Translated on 2026-12-04 for readers who do not read Japanese. The Japanese document is the registered version; where the two differ, the Japanese governs. Labels, numbers, hashes, paths and code are kept as in the original.

> Entry type: `analysis` (draft pre-registration). Plan: [../paper/national_plan.md](../../paper/national_plan.md). Origin of the question: [the national S1 exploration](../2026-11-30_national_s1_regions_exploration.md) (done outside the pre-registration, after the national S1 results had been seen). National S1: [pre-registration](2026-11-24_national_s1_preregistration.md), [results](../2026-11-29_national_s1_results.md).
> This draft is frozen before a single FY2025 PDF is requested. The freezing is shown by the commit of this document and the commit of [final.json](../measurements/national_s1_confirm/final.json). final.json records the sha256 of this document, the sha256 of all the code that is run (every project file loaded from the entry-point scripts, collected with `alg.core.inspection_record.freeze.closure`), the sha256 of the bridge-selection file, and the sha256 of the salt. Each script does not run unless the code it loads and the selection file are the same as in final.json (`check_final`). Changes after the freezing are written only in the change log at the end.
> Up to the freezing, the only things requested from xROAD were the FY2025 and FY2020 bridge lists. In the request log on the NAS (`data/xroad/cache/fetch_log.jsonl`), as of 2026-12-01 the FY2025 requests were 81 requests for the list and the FY2020 requests were 75, and the requests for FY2025 PDFs, forms or photographs were 0. The Mac's log also has no FY2025 requests.

## 1. The question

In the exploration after national S1 (outside the pre-registration), two patterns appeared.

- Worsening records of concrete cracking (ひびわれ) agreed with the direction in the photographs in all 7 regions where they could be measured with 15 or more worsening records (point estimates 0.59 to 0.80; Okinawa's interval includes 0.5).
- Worsening records of corrosion (腐食) agreed with the photographs in 6 regions, with point estimates 0.56 to 0.69 (the intervals for Kinki, Chugoku and Okinawa include 0.5). In Hokkaido (0.458, 149 worsening records) and Shikoku (0.439, 135 worsening records) they did not agree.

Both were found after the results had been seen, so we check them on new bridges. The PDFs of bridges inspected in FY2025 hold current (FY2025) photographs and previous (mostly FY2020) photographs. We have not yet requested any FY2025 PDF.

## 2. Data

- **Bridges**: among the bridges of the 9 regional development bureaus and equivalent bureaus other than Kanto (Hokkaido, Tohoku, Hokuriku, Chubu, Kinki, Chugoku, Shikoku, Kyushu, Okinawa), the bridges that are on both the FY2025 and the FY2020 lists. The following bridges are excluded.
  - Bridges deposited in the national forecast registry, and bridges looked at in the preliminary checks.
  - Bridges within 300 m of a deposited bridge (for example, the up-line and down-line bridges of the same crossing; measured with the coordinates of the facility ID).
- **Number**: in a salted order (salt `national-s1-confirm-2025`), take the first 150 bridges of each region. For Hokkaido (北海道) and Shikoku (四国), take every bridge that meets the conditions (power, Section 8). The selection is made with `s_20261130_xroad_confirm_fetch.py select --per-area 150 --every-in 北海道 四国`. The selection file is made before the freezing, and its sha256 is written in final.json. After the freezing, the selection is not redone (`select` stops). The numbers selected are given in "Selection" at the end.
- **Fetching**: fetch the PDF of the full FY2025 report set of each selected bridge. The regions are gone through in turn (so that the counts per region are not unbalanced if fetching stops partway). The fetch ledger (`fetch.json`) is carried over across runs. Bridges whose PDF was fetched, bridges for which we were told there is no PDF (404), and bridges that were refused (400) are not fetched again and are not replaced by other bridges. Bridges that ended in a service or network error are fetched again only once per run. If the first 3 requests of a run are all refused (the FY2025 PDFs are not out yet), that run is stopped, and those 3 are not kept in the ledger (they are fetched again in a later run). Likewise, when all the bridges tried in a region (3 or more bridges) are refused, that region is regarded as not out yet, and its bridges are not kept in the ledger (in case releases are made region by region). The cached copy of a refused response expires after 1 day, so a run on a later day asks again. The number that could not be fetched is reported for each region.
- **Photographs and records**: read in the same way as in national S1 (`alg.core.inspection_record.xroad_pdf_photos`, and `s_20261130_xroad_confirm_extract.py`, which calls `s_20261124_xroad_photo_extract.extract`). Member and material, the damage key, the photographs not used, and the photograph order are also the same as in Section 2 of national S1.
- **When the reading breaks down**: the reading has not been checked on FY2025 PDFs. If the structural counts of the extraction (pages without photograph blocks, previous photographs whose number cannot be read, blocks for which no member code (部材記号) is obtained) exceed the following thresholds, the reading (the reader and the extraction), and only the reading, may be fixed, and only before inference. The decision uses only the structural counts; the recorded grades and the contents of the photographs are not looked at. A fix is written in the change log, and the check on the 33 Kanto bridges is redone (the same rule as in Section 7, item 3 of national S1).
  - Pages without photograph blocks: more than 1% of the photograph pages (0 in the 1,273 FY2024 bridges)
  - Previous photographs whose number cannot be read: more than 1% of the previous-photograph blocks (likewise 0)
  - Blocks for which no member code is obtained (excluding dummy photographs): more than 5% of the non-dummy blocks (in the 33 Kanto bridges, 638 of the 673 blocks without a code were dummies)
- **Record rules**: the same rules as in national S1 (`qc.label_quality`: G1, G3, G4, date taken (撮影日)) are applied to the current records. The inspection period is taken to be FY2025 (April 1, 2025 to March 31, 2026).
- **Building the pairs**: `cgm_ml.datasets.xroad_confirm`. It uses the `build` of national S1's `cgm_ml.datasets.xroad_pairs` as it is, with only the period changed to FY2025. The differences from national S1 are the following 3.
  - **Office**: taken from the office-name line on page 1 of the PDF (the first line ending in "…office" (「…事務所」)). In the PDFs of the 1,273 FY2024 bridges, it was found for all 1,273 bridges, and for 1,115 bridges (88%) it was the same as the office name in the FY2019 form 0 (様式 0) (we take the differences to be renamings and the like, but have not checked this). The office is used only for the sensitivity analysis with the office as the cluster. For damages whose office is unknown, that sensitivity analysis uses the site unit as the cluster, and their number is reported.
  - **Site units**: bridges within 300 m of each other and bridges that have the same image are grouped together (bridge names are not used). The units can be finer than national S1's units (which also grouped bridges in the same office whose names had the same stem).
  - **Photographs for inference**: only those the audit reads: the first current photograph and the first previous photograph of each damage, and, for the two photographs from the same inspection (same-inspection pairs), the first 2 photographs. For the same-inspection pairs (noise floor), 3,000 damages are used, taken in salted order from those that have a damage type.
- **No names shown**: bridges, damages, site units and offices are hashed with the same salt as in national S1 (`data/xroad/photos/SALT`). Region names are shown.

## 3. Raters and inference

- **Raters**: E7 (primary) and E14 (robustness). The same merged weights on Miyabi that produced the Kanto and Chubu answers (`runs/e7-azure/merged`, `runs/e14-grpo/merged-600`).
- **Inference**: on Miyabi, with the same settings as Kanto's P1-W1 and Chubu: `batch_infer.pbs`, BF16, 1 greedy-decoding answer and 8 samples at temperature 1, at most 256 tokens, seed 0, prompt parity check (the qwen3_8 template, qwen3_5). The photographs are placed on Miyabi (treated as inside the lab; user, 11/28).
  - The national S1 answers were from FP8 on gpu48_node. On the same 816 damages, the difference from the image route and the precision combined was within 0.02 (addendum to the Chubu results).
- **Reproduction check**: to both the current-photograph job and the previous-photograph job, the same 500 reproduction rows as in Kanto's P1-W1 are added (`s_20261130_xroad_confirm_check_rows.py` writes `rows_all.jsonl`). After that, `cgm_ml.datasets.pack_rows --rows …/rows_all.jsonl` bundles the rows and the images. The count for each job (WORK) is the number of lines in `rows_all.jsonl`. Unless (type, grade) in the greedy-decoding job is the same as in the original Kanto evaluation for 97% or more, the answers are not used (`cgm_ml.eval.check_rows`). The sampling jobs are descriptive only.
- **Answer check**: after confirming that every row has an answer, that the parity check gives parity=ok, and that the reproduction check is passed, the sha256 of the answer files is committed before the audit (`answers_sha256.json`, relative path in the configuration → sha256). A run that stops is resumed from where it left off with the same settings.
- **Compute schedule**: inference is finished before Miyabi's planned shutdown (12/23 9:00). The inference rows are expected to be about 45,000 for current photographs and about 40,000 for previous ones (Hokkaido bridges have more pairs per bridge). The wall-time limits are 4 hours for greedy decoding and 12 hours for sampling (8 samples, at most 64 tokens). A job stopped at the limit is resubmitted with the same EXP and resumes from where it left off. The token limit is checked, and the number used is reported.

## 4. Tests (decided with E7 only)

Every AUROC is computed only over pairs of a "worsening record" and an "unchanged record" **within the same region**. The per-region AUROCs are combined with van Elteren weights (worsening count × unchanged count ÷ (worsening count + unchanged count + 1); close to the inverse of the variance of each region's AUROC). These weights were chosen because weighting by worsening count × unchanged count would give almost all the weight to the region with many unchanged records (Hokkaido). Differences between regions in how the photographs were taken and how old they are (a uniform shift in the visible change) cancel out in the within-region comparisons. Intervals and p values come from a bootstrap that resamples site units with replacement within each region (B = 10,000, seed 0). p is one-sided (the fraction of replicates at or below the null value). Computed with `cgm_ml.eval.region_contrast`.

- **V-H1 (precondition)**: repairs are visible. H1 of `cgm_ml.eval.audit` (AUROC of improvement versus unchanged, downward, p_above < 0.05). If it is not met, V-H2 to V-H4 are not decided.
- **V-H2**: worsening records of concrete cracking (type `ひびわれ`) can be distinguished by the photographs within regions (`cracking` > 0.5).
- **V-H3**: the within-region AUROC of worsening records of corrosion (type `腐食`) is larger in the other 7 regions than in Hokkaido and Shikoku (`corrosion_difference` = other regions − Hokkaido/Shikoku > 0).
- **V-H4**: in the other 7 regions, worsening records of corrosion can be distinguished by the photographs within regions (`corrosion_other` > 0.5).
- V-H2 to V-H4 are decided at α = 0.05 with Holm's correction (`region_contrast.decide`). When a p value cannot be computed (not a single finite replicate), p = 1. A quantity with fewer than 15 worsening records is not decided (15 or more each: for V-H2, the total of cracking worsening records; for V-H3, both groups; for V-H4, the other regions). The 15 are counted after removing damages whose answers cannot be read.
- E14's values are descriptive only, and no decision is made with them. `audit`'s own H2 to H4 (AUROCs pooled over regions) are also descriptive only.

## 5. Descriptive only

- All of `audit`'s quantities: per region, per type, cycle difference, noise floor, direction, site × type concentrations, `without_largest_site`.
- From `region_contrast`: `corrosion_other`, `corrosion_focus`, corrosion and cracking per region (15 or more worsening records), and the counts of corrosion grade transitions (g0 → g1) per group.
- Sensitivity of V-H3: with the site that has the most worsening corrosion removed; with the office as the cluster; with worsening records restricted to b→d (in the FY2024 cohort, 19% of the worsening in Hokkaido/Shikoku was d→e, against 7% in the other regions; this is to separate out whether the difference arises only from the larger number of d→e).
- The region × type table (in the same form as in the exploration), side by side with the values of the FY2024 cohort.
- The regional rule of national S1 (N-S1-R: in every region with 30 or more improvement records, the repair AUROC estimate > 0.70 and the lower bound > 0.5) is applied to this cohort as well.
- The same quantities with E14.
- PDFs that could not be fetched (per region), photographs and records that could not be used, counts by fiscal year of the previous inspection, and the number of bridges excluded as being within 300 m of a deposited bridge.

## 6. Interpretation

- V-H3 and V-H4 supported: worsening records of corrosion agree with the photographs in many regions, and agree less well in the Hokkaido/Shikoku group. This pattern, seen in the exploration, also appears on new bridges. V-H3 is a test of the group, and in the group Hokkaido carries the larger weight (with the FY2024 counts, Shikoku is about 30%). The values for Hokkaido and Shikoku separately are shown descriptively (per-region AUROCs), and we do not write that Shikoku alone was tested. The reasons (how records are made, how photographs are taken, how deterioration progresses) are not separated.
- V-H3 supported and V-H4 not supported: Hokkaido and Shikoku are lower than the other regions, but even in the other regions corrosion worsening does not show clearly in the photographs. That corrosion worsening does not readily show in photographs is written before the regional difference.
- V-H3 not supported: the difference seen in the exploration could not be confirmed on new bridges. By the power estimate in Section 8, if the true difference is 0.10, it is supported with probability 0.99 under the 2,354-bridge option and 0.67 under the 1,270-bridge option. If it is not supported, we write this, together with the interval of the difference, as suggesting that the difference is smaller than that or absent.
- V-H2: this check of whether cracking worsening agrees with the photographs follows Kanto (half B), Chubu and the national analysis, and is the first check on new bridges (Chubu and the national analysis overlap in 150 deposited bridges). Because V-H2 is a within-region comparison, we do not write "in every region"; the per-region values are shown descriptively.
- We do not write that these are inspector errors. Office names are not shown, and offices are not ranked. Photographs are not put in the paper. Following xROAD's terms, only the results of the analysis are published. Before anything goes out, it is checked with Prof. Chun.

## 7. Order of execution

1. Bridge selection (the FY2025 and FY2020 lists only; before the freezing).
2. Freezing of this document (commit and final.json). Run the following at the repository root (for the sha256 of the selection file and of the salt, pass the values computed on the NAS).

   ```
   uv run --project ml python infra/onprem_k8s/make_final.py \
       --preregistration docs/research/2026-11-30_national_s1_confirm_preregistration.md \
       --final docs/research/measurements/national_s1_confirm/final.json \
       --closure alg/scripts/s_20261130_xroad_confirm_fetch.py \
                 alg/scripts/s_20261130_xroad_confirm_extract.py \
                 alg/scripts/s_20261130_xroad_confirm_check_rows.py \
                 ml/src/cgm_ml/datasets/xroad_confirm.py ml/src/cgm_ml/eval/region_contrast.py \
                 ml/src/cgm_ml/eval/confirm_audit.py ml/src/cgm_ml/eval/check_rows.py \
                 ml/src/cgm_ml/datasets/pack_rows.py ml/src/cgm_ml/infer/batch.py \
                 ml/src/cgm_ml/infer/prompt_parity.py \
       --code ml/configs/audit_confirm.yaml infra/miyabi/submit_confirm.sh \
              infra/miyabi/pbs/batch_infer.pbs backend/uv.lock ml/uv.lock \
       --data-sha256 data/xroad/confirm2025/selection.json=<NAS の sha256> \
       --salt-sha256 <NAS の塩の sha256> --note "<確定の時点で見たもの・見ていないもの>"
   ```

   Each script checks the code it loads, the selection file, and the lock files it uses (`backend/uv.lock`, `ml/uv.lock`; they pin the versions of third-party libraries, for example the version of pymupdf, which reads the PDFs). `confirm_audit` and `region_contrast` also check the configuration file. `submit_confirm.sh` checks itself, Miyabi's `batch_infer.pbs`, and the pinned Python code in Miyabi's working copy (including `cgm_ml.infer` for inference) before submitting.
3. Fetching the FY2025 PDFs (`fetch`, up to 320 per day; runs only after the freezing).
4. Photograph extraction (`s_20261130_xroad_confirm_extract.py`). The structural counts are compared with the thresholds in Section 2.
5. Pairs and inference rows (`cgm_ml.datasets.xroad_confirm`), the 500 reproduction rows (`s_20261130_xroad_confirm_check_rows.py`), bundling (`cgm_ml.datasets.pack_rows`). The bundles are sent to Miyabi.
6. E7 and E14 inference (`infra/miyabi/submit_confirm.sh`, 1 node each; greedy decoding and sampling for each of current and previous).
7. Answer check and commit of the sha256. The record (`answers_sha256.json`, path relative to the configuration's root → sha256) includes the answer files and the pair files (`pairs/cross.jsonl.gz`, `pairs/within.jsonl.gz`; they hold the recorded changes).
8. `cgm_ml.eval.confirm_audit` (it runs `cgm_ml.eval.audit` with `--all-units` after the check against the frozen record, and writes in the result file which configuration and which answer record it was run with; configuration `audit_confirm.yaml`, `--n-boot 10000`) and `cgm_ml.eval.region_contrast` (with the record of step 7 as `--answers`) are run only once, and everything is reported. Neither runs unless final.json, the configuration, and the sha256 of the answers and the pairs match. `region_contrast` does not run unless the audit result file is the one `confirm_audit` produced (all units, the same pairs, the same configuration, the same answer record, the same B).

## 8. Power, and weaknesses written in advance

- **Power**: with E7's answers on the FY2024 cohort (national S1), we measured the spread of the V-H3 difference when sites are resampled with replacement within each region to match this cohort's numbers of bridges (`cgm_ml.eval.confirm_power`, 400 replicates, the van Elteren weights of Section 4; the effect size was not used, only the spread).
  | Bridges | SD of the difference | Probability of support at a true difference of 0.10 (α 0.05 / 0.025) | At 0.05 | At 0.15 |
  |---|---|---|---|---|
  | 150 bridges per region (1,270 bridges) | 0.048 | 0.67 / 0.55 | 0.27 | 0.93 |
  | All of Hokkaido and Shikoku, 150 bridges in the others (2,354 bridges) | 0.026 | 0.99 / 0.97 | 0.62 | 1.00 |
  | All of Hokkaido and Shikoku, 300 bridges in the others (3,254 bridges) | 0.023 | 1.00 / 0.99 | 0.71 | 1.00 |
  Most of the spread comes from the Hokkaido/Shikoku side, so we take the option in row 2, which takes those 2 regions in full. On 2026-12-01 the user approved the fetching for this option (2,354 requests, up to 320 per day).
- The question comes from the exploration. The difference in the exploration (about 0.15 to 0.17) came out large because the lowest 2 of the 8 regions were picked. We expect it to regress toward the mean on new bridges (V-H3 asks only about the direction of the difference).
- FY2025 and FY2024 are different inspection years. If the way corrosion grades are assigned changed between fiscal years, that part is mixed in.
- Inspectors choose whether to put a previous photograph in the report, so the damages that enter the pairs may be biased by that choice (the same weakness as in national S1).
- The office is read from page 1 of the PDF, so it differs from the FY2019 form 0 in 12% of cases. The office is used only for the sensitivity analysis.
- The reading has not been checked on FY2025 PDFs (thresholds and rule in Section 2).

## Selection

The selection was redone at 2026-12-01 18:30 JST with `s_20261130_xroad_confirm_fetch.py select --per-area 150 --every-in 北海道 四国` (all lists were read from the cached copies; 0 new requests, and 0 requests for records as well). The first selection (11/30, 150 bridges per region, 1,278 bridges) was rebuilt in response to the checking reader's comments (power, neighboring bridges). The facility IDs are kept in `data/xroad/confirm2025/selection.json` on the NAS, and its sha256 is written in final.json.

| Region | FY2025 list | FY2020 list | Both | Excluded bridges (registry, preliminary checks) | Within 300 m of a deposited bridge | Selected bridges |
|---|---|---|---|---|---|---|
| Hokkaido | 904 | 897 | 815 | 0 | 9 | 806 (all) |
| Tohoku | 927 | 905 | 848 | 4 | 35 | 150 |
| Hokuriku | 673 | 666 | 626 | 0 | 110 | 150 |
| Chubu | 1,225 | 1,179 | 978 | 0 | 51 | 150 |
| Kinki | 1,145 | 956 | 658 | 2 | 46 | 150 |
| Chugoku | 1,042 | 992 | 943 | 0 | 30 | 150 |
| Shikoku | 632 | 605 | 604 | 0 | 26 | 578 (all) |
| Kyushu | 884 | 879 | 810 | 0 | 33 | 150 |
| Okinawa | 79 | 79 | 78 | 0 | 8 | 70 (all) |
| Total | | | | 6 | 348 | 2,354 |

"Within 300 m of a deposited bridge" is the number among all the bridges that meet the conditions; these were excluded before selecting.

## Change log

- 2026-12-01 (before freezing): revised the draft and the code in response to the first round of comments from the checking reader (an agent reading this project for the first time).
  - Tests: within the group of regions, damages of different regions were also being compared with each other, so this was changed to within-region comparisons (weighted per-region AUROCs, resampling within each region). V-H2 was also made a within-region comparison. Decisions use E7 only and are made only when V-H1 is met.
  - Scope of the seal: the frozen record now includes all the code that is loaded and the selection file, and each script checks them (`alg.core.inspection_record.freeze`). After the freezing, the selection does not run.
  - Order of execution: the 500 reproduction rows are added before bundling (in the earlier draft they were added after bundling, so they did not reach Miyabi).
  - Number of bridges: estimated the power and took Hokkaido and Shikoku in full. Excluded bridges within 300 m of a deposited bridge.
  - Office: read from page 1 of the PDF; added the sensitivity analysis with the office as the cluster.
  - Fetching: go through the regions in turn, and stop if the very first request is refused. Bridges that could not be fetched are not replaced.
  - Noise floor: drawn only from pairs that have a damage type.
  - Added the thresholds and rule for when the reading breaks down, the interpretation for each case, and the wording (regions whose interval includes 0.5; not writing "in every region").
- 2026-12-01 (before freezing, the same reader's second round): fixed the points that remained and new points.
  - Region weights: with weights of worsening count × unchanged count, almost all of the weight of the Hokkaido/Shikoku group fell on Hokkaido, and V-H3 had in effect become a test of Hokkaido alone. Switched to van Elteren weights and re-estimated the power (Section 8). Corrected how Shikoku is written about in the interpretation.
  - Seal: pinned files other than Python (the configuration, Miyabi's script and the job definition) and the lock files are also checked by the side that uses them. The audit result file and the pair files are also checked before the analysis.
  - When a p value cannot be computed, p = 1 (so that it does not look supported under Holm's correction).
  - Fetching: because the cached copy of a refused response remained for 30 days, the rule of stopping at the very first request risked the fetching remaining stopped. Changed to deciding on the first 3 requests, keeping the cached copy for 1 day, and carrying the ledger over across runs.
  - Reading thresholds: dummy photographs were excluded from the blocks for which no member code is obtained.
  - Added the handling of damages whose office is unknown, the sensitivity analysis with worsening restricted to b→d, Miyabi's wall-time limits (the inference rows are expected to be about 3 times as many), and the exact way to run make_final.
- 2026-12-01 (before freezing, the same reader's final check): the only remaining blocking condition was the number of fetches (the user's decision). Minor comments were also fixed. The audit is run from the entry point with the check (`cgm_ml.eval.confirm_audit`), and the configuration and answer record it was run with are written in the result. On Miyabi, the Python inference code is also checked against the frozen record. In case FY2025 is released region by region, bridges of regions that are not out yet are no longer lost by staying refused. The power figures in the interpretation were aligned with the table in Section 8.
