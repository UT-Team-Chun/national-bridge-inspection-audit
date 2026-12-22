# English translations of the pre-registration plans

The confirmatory analyses of the national inspection-record audit were planned in Japanese, and each plan was committed to this repository before the data it tests were computed or, for the FY2025 cohort, requested. The files in this folder are English translations of those plans, made on 4 December 2026 for readers who do not read Japanese.

- **The Japanese documents are the registered versions.** Where a translation and its original differ, the original governs. The sha256 below identifies the version translated; the frozen records (`final.json`) and the OpenTimestamps proofs in [../measurements/](../measurements/) pin the originals, not the translations.
- Labels (hypothesis IDs such as H1 or V-H3, rater labels E7 and E14), numbers, hashes, file paths, commands and code are kept exactly as in the originals. E7 is the fine-tuned rater and E14 the reinforcement-learned rater.
- Each translation was checked against its original for completeness: the same headings, table rows and code blocks, every backticked span unchanged, and every number present. Numbers that Japanese writes with a counter (for example 1 回 "once", 8 割 "80%") appear as words.
- A plan changed after freezing only through the change log at its end; the translations include those logs.

| Plan (translation) | Original | sha256 (first 12) | Commit | Rows of Table 1 in the paper |
|---|---|---|---|---|
| [Kanto photograph audit (S1)](2026-10-25_p1_s1_preregistration.md) | [original](../2026-10-25_p1_s1_preregistration.md) | `ed2c20bfe7c0` | `363d6de` | Photograph audit, Kanto confirmation half |
| [Expert two-photograph comparison (analysis plan)](2026-10-25_p1_s1_expert_preregistration.md) | [original](../2026-10-25_p1_s1_expert_preregistration.md) | `efe93480b686` | `0ccd909` | Expert comparison (not run yet) |
| [Earlier photographs in a Kanto forecast (S2)](2026-10-25_p1_s2_preregistration.md) | [original](../2026-10-25_p1_s2_preregistration.md) | `9f5aea717e13` | `8de452b` | Kanto forecast with earlier photographs |
| [Kanto records: site differences and carry-over (S7, S8)](2026-11-22_p1_s7s8_preregistration.md) | [original](../2026-11-22_p1_s7s8_preregistration.md) | `8bca86529631` | `0188ee1` | Records only, Kanto confirmation sites |
| [National forecast registry and its scoring](2026-11-22_national_registry_preregistration.md) | [original](../2026-11-22_national_registry_preregistration.md) | `e3ce6ebb9ac7` | `6a30dc9` | Records only, registry bridges; forecasts scored on FY2024 records; the FY2026 deposit |
| [National photograph audit, nine regions](2026-11-24_national_s1_preregistration.md) | [original](../2026-11-24_national_s1_preregistration.md) | `f515ce9a9e78` | `bc79a53` | Photograph audit, nine regions |
| [Chubu replication](2026-11-27_chubu_preregistration.md) | [original](../2026-11-27_chubu_preregistration.md) | `cc353b754985` | `0bafc8f` | Photograph audit, Chubu database |
| [FY2025 confirmation cohort](2026-11-30_national_s1_confirm_preregistration.md) | [original](../2026-11-30_national_s1_confirm_preregistration.md) | `821e16010d63` | `54dcfec` | Photograph audit, FY2025 cohort |
| [FY2025 cohort, first addendum: sites with bulk-recorded worsening](2026-12-01_national_s1_confirm_bulk_addendum.md) | [original](../2026-12-01_national_s1_confirm_bulk_addendum.md) | `eedbf5e845b4` | `ec775e6` | Pre-specified description (Supplementary Fig. 5e) |
| [FY2025 cohort, second addendum: which photograph departs](2026-12-02_national_s1_confirm_sides_addendum.md) | [original](../2026-12-02_national_s1_confirm_sides_addendum.md) | `b3fa673b8f84` | `e08d244` | Pre-specified description (Supplementary Fig. 5f) |

The earlier versions of the national registry plan (before its fourth change of 4 December 2026) are timestamped separately in [../measurements/national_registry/prereg_ots/](../measurements/national_registry/prereg_ots/); this translation is of the version that the FY2026 deposit's manifest records.
