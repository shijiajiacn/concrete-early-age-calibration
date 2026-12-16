# Addendum to section 1 of the locked v11.1 amendment

2026-12-14T16:05:57.253052+00:00. The two original protocols and their digests remain unchanged. Decimal matches in unrelated cells are catalogued in results/a_f2.json. The estimates below follow the regenerated v11.0 endpoints and the five-comparison family in audit_v11.json. Differences are model minus comparator in MPa².

| Legacy statement | Correct entry | Location and interpretation |
|---|---|---|
| BCCD local 79.56 vs 149.49 | 78.3165 vs 168.9884 | E2 distinct_mix_full_20x20, 7d_k3, CAHM and B0. P1 difference −90.6719. |
| B2_log 89.91 and B5a 136.71, all adjusted p below .005 | Local 75.9479, B0 165.4455, B2_log 81.2330, B1b 99.0032, B5a 106.2059 | E2 distinct_mix_matched_with_retraining, 7d_k3. P2 local minus B2_log −5.2850 [−13.4539, 2.5785], raw .189, Holm .296. No superiority or formal equivalence. |
| UCI 64.08 vs 96.46 | 98.7578 vs 174.3062 | E4 UCI 7d_k3, equal mixture weight, −75.5483 |
| GXRB 113.94 vs 107.18 | 125.5032 vs 112.4899 | E4 GXRB 7d_k3, +13.0133 |
| USDOT 136.12 vs 121.22 | 128.9796 vs 121.1832 | E4 USDOT 7d_k3, +7.7964 |
| All 11 holdouts passed | All 11 eligible 7 d comparisons with B0 favoured L at nominal .05 | E4b groups overlap across axes. At 3 d two eligible groups missed the nominal criterion. No test of joint superiority. |
| Local mechanism established and global model universally preferable | The reported variance components reproduce for the common-feature fit. These diagnose confounding, without identifying the underlying source of the external errors. | E7 is exploratory. B1b has lower errors than G in two primary external cells. The G specification has seven covariance parameters and one fitted mean. L has ten covariance parameters plus its mean. The local kernel itself is a separable product. |
| Pilot values for BMA and chemical extension | The pilot script exists, but no matching machine-readable pilot results are in the frozen output directory. | Treat them as development history only. No pilot number enters the revised results. |

E4 refers to e4_external_validation.json, corpora → domain → horizons → 7d → distinct_mix → k3 → methods → mix_equal_MSE. The older headline values use draw averages. STATUS_R3_experiments.md gives the relevant paired differences. The protocol specifies a mixture bootstrap. It does not unambiguously define the external point weighting. We follow the paired equal-mixture calculation and report draw averages separately.

Prior inspection of both component models on each external dataset precludes independent confirmation of their subsequent average. The same BCCD studies were used in the pilot and follow-up. The USDOT mixed-age outcome had also been inspected. These analyses are exploratory irrespective of whether the combined predictor had been executed before the amendment.
