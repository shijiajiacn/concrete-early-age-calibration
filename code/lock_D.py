"""Lock source, fitted binary and inferential procedure BEFORE any holdout search."""
from transfer import *
import json,os,sys
assert os.environ['PYTHONHASHSEED']=='0'
assert (V/'STATUS_C.md').exists() and not (V/'PREREG_v11_2.md').exists()
chosen=sys.argv[1]
assert chosen in ['linear','CAHM_G','CAHM_BMA','half','L_mix']
paths=['code_repro/cahm_core.py','code/transfer.py','code/d_eval.py','code/freeze_models.py','data/models_bccd.pkl','data/harmonized.csv','data/ext_gxrb.csv','data/ext_usdot.csv','data/raw_exclusions.json','results/c_frozen.json']
lock=dict(chosen=chosen,files={p:cc.sha256_file(V/p) for p in paths})
path=V/'data/frozen_manifest.json'
path.write_text(json.dumps(lock,indent=2))
sha=cc.sha256_file(path)
st=cc.utc_now()
doc=f"""# Protocol v11.2 for temporally held-out publications

Local SHA-256 lock prepared at {st}. This is an internal prospective analysis plan for a retrospective sample. No public registry, third-party timestamp, or independent human adjudication is claimed. Earlier results were seen for BCCD, UCI, GXRB and USDOT. Historical sources, including the excluded Kızıldağ release, and papers encountered in reference checking before this lock cannot supply D observations. No new target study data have been acquired or screened for D.

## Frozen prediction

The recommended predictor is **{chosen}**, fixed before retrieval. The two co-primary paired contrasts are this predictor minus B0 and minus B1b. The SHA-256 of data/frozen_manifest.json is {sha}. The manifest fixes the 14-feature learner, typed fitted parameters and code, including the scoring script. Fit once on the 8,260 harmonised BCCD rows only. HGB uses 200 rounds, learning rate .06, 15 leaves, L2 of 1, no early stopping, seed 42. Inner out-of-study five-fold residuals use e4_bccd_oof and seed 42. Training medians and scales only. Only the specified early-age labels from a new study may condition predictions. No tuning, substitutions, new exclusions based on errors or model changes after lock.

B0 retains the fitted base prediction. B1b multiplies it by the mean of measured early strengths divided by the day-28 base prediction (floor .5 MPa) and by exp[.25(1−sqrt(28/t))]. B1c uses normalized t/(4+.85t). Secondary comparisons include additive and log bivariate BLUP, rank-two ICM, G (level and rate), L (additional Matérn 3/2 times exponential age kernel), L_mix (no age decay), original G/L BMA with equal prior odds and the 1:1 mean of their MPa predictions. Use the historical posterior-mean convention with log variance capped at .5. Variance components and remaining settings are fixed in results/c_frozen.json and the hashed code. No old external performance of L_mix has been measured.

The linear rule uses the unpenalised finite-population normal equations for k=3 fitted on eligible BCCD studies using inner held-out predictions, with a pseudoinverse cutoff of 1e−10. For each trial, let r = measured minus predicted early strength, u = the B1b ratio minus one and v = the same ratio replacing the observation by the predicted early strength. Add to each target base value f the quantity b1 mean(r) + f[b2 mean(u) + b3 mean(v)]. The scalar secondary rule uses only u, shrinking its coefficient to the constrained optimum in [0,1]. These are fixed-coefficient predictions. Neither outcome-dependent diagnostic decomposition nor the empirical best allocation selects a model.

## Retrieval, eligibility and screening

Search after lock for open primary experimental papers from 1 August 2025 through 14 December 2026 (online publication date) with concrete mixture quantities and tabulated early and 28-day compressive strengths for the same formulations. Prioritize open journal full texts via public literature indices and journal websites. Also allow a new openly licensed dataset with traceable individual study IDs and the same criteria. Only accessible, lawfully reusable evidence without paywall, registration or sign-in. Target at least 20 qualifying independent studies. Keep all eligible studies in screened batches, including adverse outcomes. Stop after a batch reaches the target, or after documented sources and feasible screening are exhausted. Sampling is purposive, not a systematic review. Each publication is one study. Collapse duplicated experiments across papers to the earliest complete report. Where a common campaign is evident, count it once. Use DOI and a full ingredient signature. Previously examined sources and all 260 BCCD DOIs are excluded.

Use Portland-cement-containing concrete with fine and coarse aggregates. Exclude cement paste, mortar, alkali-only concrete and data compilations lacking separable studies. Require measured strengths in MPa or unambiguously convertible units, and mix quantities in kg/m³ or deterministically convertible to those units. No visual point readings. Exclude unresolved age, dosage, strength, units, contradictory tables, unclear material roles or unresolved correspondence. Record DOI, tables and pages, or unpaginated HTML section/table locators. No exclusion based on performance or strength level apart from invalid nonpositive values. Only comparable, untreated specimens at each age within each mix. Use as-reported group means, or average explicit replicates within a group. Prefer the standard or reference cure and common test geometry when multiple conditions exist. For duplicate age observations take the closest to nominal age then earlier in source order.

Use paired day 7 [6,8] and day 28 [25,31] measurements. Day 3 alone is insufficient for the locked endpoint. At least six distinct paired mixtures must remain per study, so every three-trial draw leaves at least three untested mixtures. Study, ingredient masses, reported specimen and cure identify a pair. Sum aggregate fractions by fine/coarse role. Include reported cement replacements in binder total, supplementary fraction and w/b. Include only identifiable slag and fly ash in those individual columns. Track other binders and minor additions separately. No invented SP dosage. Use zero for absent constituents in a complete recipe and exclude unresolved dosages. For deduplication compare both rounded kg/m³ keys (ties to even) against raw and processed BCCD, UCI, GXRB and USDOT. The ten fields are cement, slag, fly ash, silica fume, calcined clay, limestone, water, superplasticizer, coarse and fine aggregates. The seven omit silica fume, calcined clay and limestone. Drop either match. Within or across new sources keep only one formulation per rounded key, choosing the reference composition in a series differing only by omitted constituents, then earliest publication, DOI and source order. Drop any group made ambiguous by collapsing different formulations. Maintain an inclusion and exclusion inventory.

Verify each extracted publication independently against its source. In addition draw a reproducible 20% random sample of retained age records (round up) using rng_for('D-QC') on DOI, mix_id, age sorted rows. Compare every input and response field with source quantities or documented formulas. Report counts, discrepancy rate before correction, exclusions and fixes. Freeze the cleaned file after QC before predictions. QC reviews see source measurements. No new-study scores may be consulted.

## Outcomes and inference

PYTHONHASHSEED=0, SHA-256 rng_for. Enumerate all unordered sets of three early mixtures per study if at most 2,000 sets, otherwise 2,000 independent draws without replacement within each set (key D|DOI). Evaluate all remaining mixtures at their 28-day-window ages on identical rows. Average squared errors within draw, then over draws, then equally across studies. Primary differences are paired and measured in MPa². No target refitting or use of the held-out 28-day values to make predictions.

At least 15 studies are required for inference. Resample entire studies 10,000 times with replacement (common key D-study-bootstrap), report percentile 95% intervals and two-sided centred bootstrap p-values with plus-one correction. Apply Holm adjustment across the two contrasts at .05. Superiority requires the adjusted p below .05 and the entire interval below zero. No noninferiority or equivalence margin is specified. With 1–14 studies report descriptive means and paired differences only. With zero report non-estimability. All other results including the projected error components, analytic risk check, single-source losses and frequency of improvement are descriptive. No follow-up rerun after opening results. A missing advantage over B1b precludes a claim of model superiority. Failure against B0 or insufficient studies restricts interpretation to empirical boundaries of early-age calibration.
"""
p=V/'PREREG_v11_2.md';p.write_text(doc,encoding='utf8')
sig=cc.sha256_file(p)
(V/'PREREG_v11_2.sha256').write_text(sig+'  '+p.name+'\n')
(V/'STATUS_D1.md').write_text(f"""# D1 本地锁定

完成于 {cc.utc_now()}。此前未检索留出样本、未取得新目标数据。旧引文检索曾返回 2026 年文章摘要（S2352492826004368、10.3390/app16147017、10.1038/s41598-025-29233-6），预先排除，不用于 D。推荐方法 {chosen}，主比较为 B0 与 B1b。研究少于 15 时仅描述。协议哈希 {sig}，模型与代码清单哈希 {sha}。本地时间及哈希可供核验，不构成第三方注册。
""",encoding='utf8')
print(sig,st)

