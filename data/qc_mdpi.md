# MDPI evidence and quality control

## Scope

The search followed the local protocol lock. Publisher searches combined site:mdpi.com with terms for concrete, 7 and 28 days, compressive strength, mixture proportions, kg/m³ and date filters. The targeted set comprises 46 publisher PDFs listed in mdpi/candidates.txt. The second route screened 264 indexed MDPI article records from the project PMC Open Access collection in literature/OA. Eleven overlapped. The inventory in screen_mdpi.csv has 299 distinct DOIs, with seven included at this stage. The remaining 292 comprise 39 publisher PDF exclusions, 29 further article-specific PMC table exclusions and 224 negative PMC table screens. The latter describe the limits of the table search. Articles missed by text indexing, tables rendered only as images and separate supplements may remain undetected. The inventory is purposive. It does not represent a systematic literature review. These decisions precede the central cross-source overlap checks.

Only publisher-reported primary measurements enter the paired file. Units are kg/m³ and MPa. Both the tables and published online dates were checked for every retained study. All retained mixes have day 7 and day 28 values. The dose tables support zeros for absent ingredients, including unmapped calcined clay and limestone powder. Limestone aggregate remains aggregate. Binder substitutions that have no individual column are recorded in other_binder. Reported minor additions without their own predictor remain in the notes.

## Two readings

1. The publisher PDFs were converted with pdftotext -layout. mdpi/extract.py extracts columns by page-line locations and checks ID alignment, selected dosage totals and rounded keys. mdpi/pdf_hashes.txt records the SHA-256 digests and publisher URLs. The retained original PDFs and rendered checks are in mdpi with their publication names or article numbers.
2. The dose and response tables on the 16 retained PDF pages saved as mdpi/check<article>_<page>.png were separately read as page images. The second transcription in mdpi/verify.py uses different expressions for some totals. It reconstructs verify_mdpi.csv and checks the entire 66-pair extract, including 132 age-specific measured responses. There were 0 mismatches in 990 numeric comparisons before correction (15 fields per pair). DOI, first author, online date and mixture ID also matched. Citation title, journal, URL, locators and notes were reviewed and carried forward, outside the numeric mismatch denominator. Both readings used an AI assistant. No independent human audit or blinded second reviewer is claimed. This whole-source check is separate from the locked central sample of 20% of retained age records.
3. One eligibility change arose during source re-reading. Six apparent pairs in 10.3390/su18136632 were removed because §3.1.7 names an iron oxide pigment without an identifiable mix dose in Table 4. This is a study exclusion, outside the retained numeric denominator. No values were imputed or corrected. No new-study prediction was consulted.

## Source decisions and arithmetic

| DOI suffix after 10.3390/ | Pairs | Review and mapping |
|---|---:|---|
| buildings16214407 | 6 | Tables 11–12, pp. 18–19. Only the explicitly separate laboratory series M1–M6 in Table 12. The two dates for 150 mm cubes agree with ages 7 and 28. The group means as printed were used. The third 28-day M6 replicate is unreported. The cure log was unavailable. No historical machine-learning records. |
| su18125848 | 10 | Table 3 p. 7 and Table 8 pp. 15–16. Test means in the primary cube series. Sum the two coarse fractions, 422.81 + 631.84 = 1054.65. Liquid SP 2.16. Use reported component masses throughout. |
| ma19245234 | 16 | Table 3 p. 4 and Table 7 p. 9. Verify number, fly ash, slag and retarder dosage at both locations. Moderate-heat Portland cement, fly ash and slag sum to 418. Coarse aggregate 746 + 320 = 1066. PCE 5.85. The separate compound retarder doses as a percentage of binder are recorded in notes. |
| buildings16152948 | 9 | Tables 2 and 4 pp. 3–4, Table 6 p. 8. Carry the unbroken merged fields for sand 725, coarse aggregate 980 and PCE 8.3 across HQS1–9. Table 2 identifies S95 slag. Other binder includes microbeads. Water agrees with reported w/b × 450. The later optimized validation series repeats the HQS3 formulation in Table 13. Retain the earlier series. |
| ma18225183 | 8 | Table 3 p. 5, §3.2 and Tables 7–8 p. 9. The free water and PC400 doses equal 0.33 × 400 = 132 and 0.008 × 400 = 3.2. Natural coarse total 553 + 368 = 921, recycled 735. Fine includes dune sand, 718 + 308 = 1026 or 846 + 362 = 1208. Use cube F7/F28 results only and omit cylinder f28. |
| app16199752 | 10 | §2.2.1, Tables 2–3 pp. 6–9 and Table A7 p. 25. Total batch water per Table 2 and PCE 0.013 × 550 = 7.15. Sum recycled and natural coarse aggregate. Match Plain to P by stated replacement. In 34FA25 and 34FA25 + SC, 412 + 137.5 = 549.5 conflicts with 550, so both remain out. Other polypropylene and steel-chip variants coincide with reference keys. Prefer the reference recipe. |
| infrastructures11100357 | 7 | §2.3, Table 7 p. 8 and Table 8 p. 11. Tap-water specimens only, N1 and N5–N10. Reference and actual cement both 450. Water 0.40 × 450 = 180, silica fume 0.05 × 450 = 22.5 and SP 0.005 × 450 = 2.25. Include waste glass in the respective coarse or fine fraction. Exclude magnetized-water repeats and N2–4 and N11, where glass powder replaces cement and the reference versus actual denominator for water is unclear. |

## Replay

Set PYTHONHASHSEED=0 and PYTHONDONTWRITEBYTECODE=1. From v11_2, run python data/mdpi/extract.py, python data/mdpi/verify.py and python data/mdpi/screen.py in order using the archived evidence. The last script reads the existing PMC article table archive for DOI and URL mapping. These steps require no prediction code.

