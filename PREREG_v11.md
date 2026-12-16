# Pre-Registered Experimental Protocol: ConcreteML Paper 2 v11 (Cross-Age Hierarchical Calibration)

- **Protocol Version**: `v11.0-prereg`
- **Lock Timestamp (UTC)**: `2026-12-14`
- **Status**: Locked strictly BEFORE executing experiments E0, E1, E2, E3, E4, E4b, E5, or E6. Every experiment script asserts the SHA-256 digest in `PREREG_v11.sha256` at startup.
- **Scope Boundary**: Completely independent of sibling manuscripts Paper 1 (JOBE R13: conformal mix-acceptance margins) and Paper 3 (*Materials & Structures* v11: random-vs-study-disjoint diagnosis and 28-day single-age updating on BCCD/SCM/AAC/RAC). Zero `SCM`, `AAC`, `RAC`, or `SustainableConcrete` data enter v11; zero random-split shortcut or conformal acceptance-margin analyses are performed.

---

## 1. Frozen Data Inputs & Deduplication Rules

| File | Role | Rows / Studies | SHA-256 |
|---|---|---:|---|
| `v11_crossage/data/harmonized.csv` | Primary BCCD + External UCI | 9,471 total (8,260 dedup BCCD / 251 studies; 1,030 UCI) | `b926dc881ee25e00b5b193a73c9b7428f68048867b19c6634e66547784154772` |
| `v11_crossage/data/ext_gxrb.csv` | External #2: Guangxi Road & Bridge Group plant ledger (`10.17632/zrsbhndz9f.1`, CC BY 4.0) | 1,670 rows / 719 mixes (661 paired 7d–28d) | `45f9ca3564f3a1b5bfab4889b9be74f224e042f7b95dbe000ac2c6ea0f161238` |
| `v11_crossage/data/ext_usdot.csv` | External #3: U.S. DOT / FHWA pavement concrete (`10.17632/pz38ys9pdx.1`, CC BY 4.0) | 1,430 rows / 118 mixes (89 paired 7d–28d; 31 `{3,7,28}`) | `a7134763271efd34d11bac0ec921da4473b8a3c144c2150a6240ac89981545d3` |
| `v11_crossage/data/crossref_affiliations.json` | Crossref/OpenAlex affiliation cache for E4b regional holdout (245/252 DOIs resolved) | 252 BCCD DOIs | Checked in audit |

- **Deduplication (D2)**: Exclude all `156` rows of `10.1016/j.cscm.2024.e03868` and all `25` rows of `10.3390/ma14174934` whose 10-ingredient vector rounded to 1 kg/m³ matches UCI (`181` rows removed; `8,260` BCCD rows / `251` studies retained). Zero overlap verified for `GXRB` and `USDOT` against both dedup BCCD and UCI (both 10-ingredient and 7-ingredient rounded keys).
- **Mixture Pairing Key**:
  - Within BCCD (D1): `(source_study_id, cement, slag, fly_ash, silica_fume, calcined_clay, limestone_powder, water, superplasticizer, coarse_aggregate, fine_aggregate, specimen_volume, aspect_ratio, curing_temp_C)`.
  - External corpora (UCI, GXRB, USDOT): 10-ingredient `mix_key_10`.
- **Age Windows**: `1d: [0.5, 1.5]`, `3d: [2.5, 3.5]`, `7d: [6.0, 8.0]`, `14d: [13.0, 15.0]`, `28d: [25.0, 31.0]`, `56d: [52.0, 60.0]`, `90d: [84.0, 96.0]`.
- **Target Convention (D5)**: Primary within-BCCD target is raw `strength_MPa` with all 24 BCCD predictors (including specimen shape/size and curing). Primary cross-corpus E4 pipeline uses raw `strength_MPa` with the 14 shared mix-proportion + age predictors (`COMMON_FEATURES_EXT`), coding unreported USDOT superplasticizer as `0.0` (verified against `NaN` coding and `strength_cube_eq` in E6).

---

## 2. Evaluation Cohorts, Eligibility & Determinism

- **`distinct-mix` (Primary Cohort)**: For target study $J$, draw $k$ unique mixtures at early age window $t_E$ (one calibration observation per sampled mixture; if replicate rows exist for the same mixture at $t_E$, pick deterministically via sorted order). Evaluate strictly on 28-day rows (`25–31 d`) whose mixture key is **disjoint** from the $k$ calibration mixtures.
- **`same-mix` (Secondary Cohort)**: Evaluate strictly on the 28-day rows sharing the exact mixture keys of the $k$ calibration mixtures (only cohort where `B1a` is defined).
- **Study Eligibility**:
  - `distinct-mix`: Study must have $\ge k$ unique mixtures in window $t_E$ AND retain $\ge 3$ unique 28-day mixtures outside any $k$-mixture early draw (strict feasibility guaranteed for all draws). Cells with $< 8$ eligible studies (specifically `14d, k=5` with $S=6$) are flagged **descriptive only** (no hypothesis tests).
  - `same-mix`: Study must have $\ge k$ paired `(t_E, 28d)` mixtures.
- **Resampling & Seeds**:
  - BCCD main benchmark (E2, E5): `20 × 5` study-level GroupKFold (`PYTHONHASHSEED=0`, SHA-256 `rng_for`, `sorted()` before every set/dict iteration); `20` nested draws per test study per `(rep, fold)` (same exact evaluation rows across ALL methods B0–B6 and CAHM!).
  - External E4 corpora (UCI, GXRB, USDOT): `200` nested distinct-mix draws per `(t_E, k)` (`k in {1, 2, 3, 5, 10}`, `t_E in {3d, 7d}`; GXRB has `7d` only) using BCCD-only models trained on 100% of dedup BCCD (zero external tuning).

---

## 3. Models, Hyperparameters & Baselines (B0–B6 + CAHM)

### 3.1 Base Learner $\hat{f}(x, t)$
- Primary: `HistGradientBoostingRegressor(max_iter=200, learning_rate=0.06, max_leaf_nodes=15, l2_regularization=1.0, early_stopping=False)`, fitted strictly on outer-training studies across ALL ages (all ages of target studies strictly held out).
- Inner 5-fold study-disjoint OOF predictions are computed strictly inside outer-training studies to generate leak-free OOF residuals for empirical-Bayes / GP hyperparameter fitting (`CAHM`, `B2`, `B3`) and inner weight selection (`B5a`).

### 3.2 Proposed Model: Cross-Age Hierarchical Model (`CAHM`)
On log-residuals $r_{Ji}(t) = \log y_{Ji}(t) - \log \hat{f}(x_{Ji}, t)$:
$$r_{Ji}(t) = \mu_0 + a_J + b_J g(t) + h_J(x_{Ji}, t) + \varepsilon_{Ji}(t), \qquad g(t) = 1 - \sqrt{\frac{28}{t}}$$
- $(a_J, b_J)^\top \sim \mathcal{N}(0, \Sigma_{ab})$, parameterized via unconstrained Cholesky $\Sigma_{ab} = L_{ab} L_{ab}^\top$ ($\Sigma_{ab} \succ 0$).
- $h_J(x, t) \sim \mathcal{GP}\!\left(0,\; \tau_{\mathrm{loc}}^2 \, k_{\mathrm{Mat\acute{e}rn}\text{-}3/2}(Z_x; \ell_x)\, \exp(-|g(t) - g(t')|/\ell_g)\right)$, strictly positive-definite by Schur product; $Z_x$ uses training-only median imputation and z-score standardization of non-age mix/specimen features.
- $\varepsilon_{Ji}(t) \sim \mathcal{N}(0, \sigma_{c(t)}^2)$ with 4 pre-specified age regimes: $c(t) \in \{\le 4\text{d},\; (4, 18]\text{d},\; (18, 42]\text{d},\; > 42\text{d}\}$.
- Fitted via exact block-diagonal REML with analytical gradients (Envelope Theorem) on inner OOF residuals; minimum eigenvalue across all training blocks audited (`min_eig > 0`).
- Closed-form GP posterior mean $m_{\mathrm{post}}$ and predictive variance $v_{\mathrm{post}}$ (including target 28d nugget $\sigma_{28}^2$); Bayes-optimal MPa point prediction under squared error: $\hat{y} = \exp(\log \hat{f}_{28} + m_{\mathrm{post}} + \frac{1}{2}\min(v_{\mathrm{post}}, 0.5))$.
- **RQ1 covariate extension (`CAHM_cov`)**: Adds fixed slope interaction $\gamma^\top z_J g(t)$ where $z_J$ = `(scm_ratio, fa_frac, slag_frac, wb, curing_temp_C)` (standardized on training studies; `curing_temp_C` median-imputed with missingness indicator in meta-regression), compared directly against fib MC2010 strength-development classes $s \in \{0.20, 0.25, 0.38\}$.

### 3.3 Baselines (Evaluated on Identical Rows)
| Code | Definition |
|---|---|
| `B0` | Zero-shot outer-training base model $\hat{f}(x, 28)$ |
| `B1a` | Code conversion (same-mix only): $y_i(t_E) / \beta_{cc}(t_E; s=0.25)$ |
| `B1b` | fib MC2010 lab multiplier: $\hat{c}_J = \frac{1}{k}\sum_{j=1}^k \frac{y_j/\beta_{cc}(t_j;0.25)}{\hat{f}(x_j, 28)}$, predicting $\hat{c}_J \hat{f}(x^*, 28)$ |
| `B1c` | ACI 209R lab multiplier: same as B1b with $\beta_{\mathrm{ACI}}(t) = \frac{t/(4+0.85t)}{28/(4+0.85\cdot 28)}$ |
| `B2_log` | Exact joint bivariate REML scalar BLUP on log-residuals (unconstrained Cholesky $\Sigma_{E,28}$, zero $\rho$ clipping, GLS mean centering $\mu_E, \mu_{28}$, log-normal posterior mean) |
| `B2_add` | Exact joint bivariate REML scalar BLUP on additive MPa residuals $y - \hat{f}$ |
| `B3` | Unconstrained multi-output GP (ICM/LMC rank-2 over 6 discrete age buckets, NO $g(t)$ physics shape, exact analytical-gradient REML) |
| `B4` | Same-age 28-day upper bound: CAHM conditioned on $k$ distinct 28d mixtures from the same target study |
| `B5a` | Weighted source+target HGB refitting from scratch with sample weight $w \in \{1, 10, 100\}$ tuned strictly on outer-training studies via inner 5-fold GroupKFold |
| `B5b` | Warm-start HGB fine-tuning (`+10` boosting trees, `min_samples_leaf=1`, `lr=0.06`) on the $k$ target early-age rows |
| `B6_st` | Wang et al. (2026, *CBM* 543, 148238) unweighted `source + target` refitting ($w=1$) |
| `B6_to` | Wang et al. (2026) `target-only` refitting strictly on the $k$ target early-age records |

---

## 4. Metrics, Confirmatory Primary Endpoints & Inference

### 4.1 Metrics
- **Primary accuracy metric**: **Study-equal MSE** ($\mathrm{MPa}^2$: mean squared error averaged within each study across its evaluation rows and nested draws, then averaged equally across all eligible studies).
- **Secondary accuracy metrics**: Record-weighted MSE, study-equal RMSE, pooled $R^2$, median study MSE reduction (%).
- **Probabilistic metrics (E5)**: Exact Baran & Lerch (2015) closed-form log-normal **CRPS** (MPa), **95% PI coverage & width** (stratified by $k$, $t_E$, SCM tercile, study size), and **PIT** calibration.

### 4.2 Confirmatory Primary Endpoints & Multiplicity Control
Whole-study cluster bootstrap ($B = 2,000$, deterministic SHA-256 RNG) for BCCD; mixture-cluster bootstrap ($B = 2,000$) over evaluated 28d mixes for each single-domain external corpus. **Holm–Bonferroni** step-down adjustment applied across the confirmatory primary endpoint family:

1. **P1 (BCCD Early-Age Value)**: BCCD, `t_E = 7d`, `k = 3`, `distinct-mix` — paired study-equal MSE difference $\Delta_{\text{P1}} = \mathrm{MSE}(\text{CAHM}) - \mathrm{MSE}(\text{B0})$.
2. **P2 (BCCD Method Advantage vs Best Competing Baseline)**: BCCD, `t_E = 7d`, `k = 3`, `distinct-mix` — paired study-equal MSE difference $\Delta_{\text{P2}} = \mathrm{MSE}(\text{CAHM}) - \min\{\mathrm{MSE}(\text{B1b}), \mathrm{MSE}(\text{B2\_log}), \mathrm{MSE}(\text{B5a})\}$, evaluated via paired bootstrap of $\mathrm{CAHM} - M^*$ where $M^*$ is the best of `{B1b, B2_log, B5a}` (and individually against each of `B1b, B2_log, B3, B5a, B5b, B6_st`).
3. **P3 (External Generalization)**: External corpora (`UCI`, `GXRB`, `USDOT`, reported separately), `t_E = 7d`, `k = 3`, `distinct-mix` — paired MSE difference $\Delta_{\text{P3},c} = \mathrm{MSE}(\text{CAHM}) - \mathrm{MSE}(\text{B0})$ with zero tuning on external data.

- **Strict Failure & Claim Discipline**:
  - If the 95% CI of **P2** crosses `0` (or Holm-adjusted $p \ge 0.05$), the manuscript MUST report that CAHM is **"statistically equivalent"** to the competing baseline (noting any practical advantages such as calibrated posterior intervals or multi-age design without claiming MSE superiority).
  - If **P3** fails on an external corpus, diagnose and report the exact failure mechanism (e.g., unobserved air entrainment or accelerating admixtures) without post-hoc tuning.

### 4.3 Pre-Specified Secondary Endpoints
- **E1 (RQ1)**: Pairwise cross-age study-effect correlation matrix across `{1d, 3d, 7d, 14d, 28d, 56d, 90d}`; SCM / $w/b$ / curing-temperature tercile stratification of $\rho(7\text{d}, 28\text{d})$ and $\rho(3\text{d}, 28\text{d})$; study-level meta-regression of residual $\hat{b}_J$ and observed MC2010 rate $s_J^{\mathrm{obs}}$ vs fib MC2010 $s \in \{0.20, 0.25, 0.38\}$.
- **E2 secondary**: `t_E in {1d, 3d, 14d}`, full $k \in \{1, 2, 3, 5\}$ curves, and `same-mix` cohort (including `B1a`).
- **E3 (RQ3)**: Joint `age × mix` design on strictly non-transductive 50/50 unique-mix Pool/Eval splits for $T \in \{1, 3, 7, 14, 28\}$ d and $n \in \{3, 6\}$ specimens: (i) all at earliest/single age, (ii) two-age split (e.g., `3d + 7d`, testing the CAHM identifiability proposition), (iii) greedy CAHM posterior-variance A-optimal `(x, t)` selection; full time–accuracy frontier.
- **E4b (Structural Extrapolation, Pre-Specified Groups, `min_studies = 8` for inference)**:
  - Dominant SCM system: `OPC_only`, `fly_ash`, `slag`, `clay_or_limestone`, `silica_fume` (descriptive if $<8$).
  - Geographic macro-region: `Europe`, `East_Asia`, `South_SE_Asia`, `MENA`, `North_America`, `Oceania_Other` (`Unknown` excluded).
  - Specimen geometry: `cube` held out vs `cylinder` held out.
  - Curing temperature: `standard (18–24°C)` vs `non_standard (<18 or >24°C)` (missing excluded).
  - Methods compared at `t_E in {7d, 3d}`, `k = 3`, `distinct-mix`: `B0, B1b, B2_log, B5a, CAHM`.
- **E5**: Stratified 95% PI coverage/width, PIT, CRPS (`CAHM` vs `B2_log` vs `B0`).
- **E6 (Robustness & Ablations)**: Base models (`HGB_mono`, `RF`, `LGBM`); `strength_cube_eq`; cube-only / cylinder-only; curing-temp-reported subset; dedup threshold check; outlier exclusion; `GXRB` without accelerator rows; `USDOT` with `superplasticizer=NaN`; `PYTHONHASHSEED=0` vs `1` bitwise equality; CAHM ablations (drop `b_J`, drop `h_J`, drop age-decay `ell_g`, additive MPa space, add $\gamma^\top z_J g(t)$).

---

## 5. Known-Result (Non-Blind) Disclosure

- In prior work (`v10`, `v9_delivery/results/exp3*`), scalar bivariate BLUP (`B2`) on BCCD (`7d -> 28d` and `3d -> 28d`) and BCCD → UCI (`7d -> 28d`) was previously inspected by the authors (before fixing the `0.99` $\rho$-clipping bug and `PYTHONHASHSEED` nondeterminism).
- Accordingly, **B2 vs B0 on BCCD and UCI is explicitly disclosed as a non-blind historical reference**, NOT a confirmatory endpoint. All confirmatory endpoints (**P1, P2, P3**) evaluate the newly specified `CAHM` model, newly implemented baselines (`B1b, B1c, B3, B5a, B5b, B6`), newly acquired external datasets (`GXRB`, `USDOT`), and pre-specified structural holdouts (`E4b`).
