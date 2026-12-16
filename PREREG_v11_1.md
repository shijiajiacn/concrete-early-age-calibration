# Pre-Registered Protocol Amendment v11.1: Unified CAHM-BMA & Closed-Form Multi-Age Design Theory

- **Protocol Version**: `v11.1-prereg-amendment`
- **Parent Protocol**: `v11_crossage/PREREG_v11.md` (`v11.0-prereg`, SHA-256 `095deaee58f807bc8c67643390a2f2862e2bcbb12c5ec332d8ff59830f89358f`) — **permanently preserved alongside all v11.0 results (`results/e0..e6*.json`, `results/audit_v11.json`)**.
- **Lock Timestamp (UTC)**: `2026-12-14`
- **Status**: Locked strictly **BEFORE** evaluating `CAHM-BMA` on any external dataset (`UCI`, `GXRB`, `USDOT`), running the full `20 × 5` v11.1 BCCD benchmark, or running Theorem-2 crossover / online sequential / E4b structural tests. Every v11.1 experiment script asserts the SHA-256 digest in `PREREG_v11_1.sha256` at startup.
- **Scope Boundary (Unchanged from v11.0)**: Zero `SCM`, `AAC`, `RAC`, or `SustainableConcrete` data; zero random-vs-study-disjoint shortcut analyses; zero conformal acceptance-margin claims.

---

## 1. Transparent Disclosure of v11.0 Diagnostics & Motivation for Amendment

1. **v11.0 Confirmatory Outcome & Root-Cause Diagnosis (`results/e4_external_validation.json`, `results/e7_posthoc_diagnostics.json`)**:
   - Under `PREREG_v11.0`, the full local-kernel model `CAHM-L` (10 variance parameters, including the non-separable mixture-space GP $h_J(x, t)$) achieved strong primary wins on within-BCCD `7d, k=3, distinct-mix` (`79.56` vs `B0 = 149.49`, `B2_log = 89.91`, `B5a = 136.71`, all $p_{\text{Holm}} < 0.005$) and external `UCI` (`64.08` vs `B0 = 96.46`, $p_{\text{Holm}} < 0.005$), AND passed `11/11` inferential structural holdouts in `E4b`.
   - However, on the two newly acquired, high-heterogeneity industrial/DOT external corpora (`GXRB` and `USDOT`), `CAHM-L` degraded relative to `B0` (`GXRB`: `113.94` vs `107.18`; `USDOT`: `136.12` vs `121.22`).
   - Post-hoc parameter audit (`e7_posthoc_diagnostics.json`) identified the exact statistical mechanism: unconstrained joint REML on tight, smooth single-laboratory BCCD studies caused $h_J(x, t)$ to absorb the global study intercept ($\Sigma_{aa}$ collapsed from `0.0485` to `0.00031`, $\rho_{ab} \to -1.000$, $\tau_{\mathrm{loc}}^2 = 0.154$, $\sigma_{7\text{d}}^2 = 0.0083$, a `19:1` signal-to-nugget ratio). On broad industrial catalogs with high batch-to-batch noise (`sd_r = 0.25–0.30`), `CAHM-L` lacked a global intercept pool and overfit noisy early batches.
   - Dropping $h_J(x, t)$ yields the 8-parameter global kinetics model `CAHM-G`, which restores cleanly identified global variance components ($\Sigma_{aa} = 0.0485$, $\Sigma_{bb} = 0.0135$, $\rho_{ab} = -0.057$, $\sigma^2 = [0.110, 0.043, 0.036, 0.029]$). In post-hoc external diagnostics (`e7_cahmg_bootstrap.json`), `CAHM-G` beat both `B0` and `B2_log` across all three external corpora (`UCI`, `GXRB`, `USDOT`), so **`CAHM-G` on external corpora is explicitly labeled non-blind / exploratory**.

2. **BCCD-Only Pilot & Pruning Before Locking (`code/pilot_v11_1_innovations.py`)**:
   - Strictly on a 3×5 BCCD pilot (zero external data read or inspected), two candidate extensions were piloted:
     1. **`CAHM-BMA`** (closed-form exact GP marginal-likelihood Bayesian Model Averaging over `{CAHM-G, CAHM-L}` with flat prior $\pi_{\mathrm{G}} = \pi_{\mathrm{L}} = 0.5$ and **zero additional tuning parameters**): beat BOTH `CAHM-L` and `CAHM-G` on BCCD `7d, k=3` (`73.84` vs `77.88` and `80.56`) and improved CRPS (`5.07` vs `5.28` and `5.15`). **RETAINED as the unified v11.1 flagship model.**
     2. **`CAHM-G-chem`** (log-linear chemistry-modulated rate variance $\Sigma_{bb}(z_J) = \Sigma_{bb,0}\exp(\eta_1 \text{SCM}_J)$): learned positive slope $\eta_1 = +1.49 \pm 1.11$ (consistent with RQ1), but did not improve MSE over constant-$\Sigma_{bb}$ `CAHM-G` (`3d, k=3`: `114.45` vs `113.63`). **PRUNED before locking**; $\eta_1$ is reported solely as an RQ1 supporting diagnostic.
   - **Strict Blindness Guarantee**: At the timestamp of locking `PREREG_v11_1.sha256`, **`CAHM-BMA` has NEVER been run or evaluated on `UCI`, `GXRB`, or `USDOT`**. Its three external evaluations (`P3a, P3b, P3c`) are strictly blind and confirmatory.

---

## 2. Unified v11.1 Model Specification: `CAHM-BMA`

Given outer-training-only REML fits of the two nested, strictly positive-definite physics-constrained GP components on inner 5-fold OOF log-residuals $r_{Ji}(t) = \log y_{Ji}(t) - \log \hat{f}(x_{Ji}, t)$:
- **Global Kinetics Component (`CAHM-G`, 8 parameters)**:
  $$r_{Ji}(t) = \mu_{\mathrm{G}} + a_J + b_J g(t) + \varepsilon_{Ji}(t), \qquad g(t) = 1 - \sqrt{\frac{28}{t}}$$
- **Local Mixture-Space Component (`CAHM-L`, 10 parameters)**:
  $$r_{Ji}(t) = \mu_{\mathrm{L}} + a_J + b_J g(t) + h_J(x_{Ji}, t) + \varepsilon_{Ji}(t)$$

For any target laboratory/plant $J$ providing $k$ early-age calibration observations $(Z_{\mathrm{cal}}, t_{\mathrm{cal}}, r_{\mathrm{cal}})$ (using **zero** 28-day target labels and **zero** external tuning):
1. **Exact GP Marginal Log-Likelihood Evidence** for each component $m \in \{\mathrm{G}, \mathrm{L}\}$:
   $$\log p(r_{\mathrm{cal}} \mid \mathcal{M}_m) = -\frac{1}{2}(r_{\mathrm{cal}} - \mu_m \mathbf{1})^\top K_{cc,m}^{-1} (r_{\mathrm{cal}} - \mu_m \mathbf{1}) - \frac{1}{2}\log |K_{cc,m}| - \frac{k}{2}\log(2\pi)$$
   (For $k = 0$, $\log p = 0$ so $w_{\mathrm{G}} = \pi_{\mathrm{G}} = 0.5$.)
2. **Closed-Form Posterior Model Weights** under fixed uninformative prior $\pi_{\mathrm{G}} = \pi_{\mathrm{L}} = 0.5$:
   $$w_{\mathrm{G}} = \frac{1}{1 + \exp\bigl(\log p(r_{\mathrm{cal}} \mid \mathcal{M}_{\mathrm{L}}) - \log p(r_{\mathrm{cal}} \mid \mathcal{M}_{\mathrm{G}})\bigr)}, \qquad w_{\mathrm{L}} = 1 - w_{\mathrm{G}}$$
   Notice the self-diagnostic physical behavior: whenever target early-age residuals exhibit high batch-to-batch scatter incompatible with `CAHM-L`'s tight single-lab nugget ($\sigma_{7\text{d}}^2 \approx 0.008$), the marginal likelihood automatically down-weights `CAHM-L` ($w_{\mathrm{G}} \to 1$); on smooth single-laboratory campaigns where mixture-space proximity explains residuals, `CAHM-L` is automatically up-weighted ($w_{\mathrm{L}} \to 1$).
3. **Exact 2-Component Log-Normal Mixture Predictive Distribution** (zero moment-matching approximation):
   For each target 28-day mixture $x^*$, let $\mu_m^* = \log \hat{f}(x^*, 28) + m_{\mathrm{post},m}(x^*)$ and $v_m^* = \mathrm{Var}_{\mathrm{post},m}(x^*)$ (including target 28d nugget $\sigma_{28,m}^2$, capped at $v_{m,\mathrm{c}}^* = \min(v_m^*, 0.5)$ for numerical safety):
   - **Exact Bayes-optimal MPa point estimate (under MSE)**:
     $$\hat{y}_{\mathrm{BMA}}^* = w_{\mathrm{G}}\exp\!\left(\mu_{\mathrm{G}}^* + \tfrac{1}{2}v_{\mathrm{G},\mathrm{c}}^*\right) + w_{\mathrm{L}}\exp\!\left(\mu_{\mathrm{L}}^* + \tfrac{1}{2}v_{\mathrm{L},\mathrm{c}}^*\right)$$
   - **Exact closed-form 2-component log-normal mixture CRPS**:
     $$\mathrm{CRPS}(F_{\mathrm{BMA}}, y) = \sum_{m \in \{\mathrm{G},\mathrm{L}\}} w_m\,\mathbb{E}|X_m - y| - \frac{1}{2}\sum_{m,m' \in \{\mathrm{G},\mathrm{L}\}} w_m w_{m'}\,\mathbb{E}|X_m - X_{m'}|$$
     using exact analytical log-normal cross-expectations $\mathbb{E}|X_1 - X_2|$ (`lognorm_mixture2_pred_and_metrics` in `cahm_core.py`).
   - **Exact equal-tailed 95% PI & PIT**: Solved directly from the strictly monotonic 2-component Gaussian mixture CDF on $\log Y^*$ (`45`-step vectorized bisection, precision $< 10^{-11}$).

---

## 3. Closed-Form Theoretical Results Locked for Empirical Validation

Under `CAHM-G` with $\Sigma_{ab} = \begin{pmatrix}\Sigma_{aa} & \Sigma_{ab} \\ \Sigma_{ab} & \Sigma_{bb}\end{pmatrix} \succ 0$ and age-regime variance $\sigma_j^2 = \sigma_{c(t_j)}^2$:
- **Theorem 1 (Single-Age Rate-Confounding Floor & Two-Age Identifiability)**:
  Testing $n$ independent specimens at a single early age $t_E < 28$ leaves an irreducible asymptotic posterior variance floor on the 28-day study shift $a_J$:
  $$V_\infty(t_E) = \lim_{n \to \infty} \mathrm{Var}(a_J \mid n \text{ at } t_E) = \frac{g(t_E)^2 \det(\Sigma_{ab})}{\Sigma_{aa} + 2 g(t_E)\Sigma_{ab} + g(t_E)^2 \Sigma_{bb}} > 0.$$
  Testing at any two distinct ages $t_1 < t_2 < 28$ with positive fractions collapses the asymptotic floor to $0$.
- **Theorem 2 (Exact Finite-Sample Phase Transition & Elfving Asymptotic Allocation)**:
  For total budget $n = n_1 + n_2$ split between ages $t_1 < t_2 < 28$ ($g_1 < g_2 < 0$), $V(n_1) = \mathrm{Var}(a_J \mid n_1, n - n_1)$ is strictly convex on $[0, n]$. Setting $c_j = \Sigma_{aa} + g_j \Sigma_{ab}$:
  1. Pure later-age testing ($n_1^* = 0$) is strictly Bayes-optimal iff $n \le n_{\mathrm{cont}}^*(t_1, t_2)$, where
     $$n_{\mathrm{cont}}^*(t_1, t_2) = \frac{c_1 \sigma_2^2 + |c_2|\sigma_1 \sigma_2}{\det(\Sigma_{ab})\,|g_2|\,(g_2 - g_1)}.$$
  2. For $n > n_{\mathrm{cont}}^*(t_1, t_2)$, a unique interior two-age split $n_1^*(n) \in (0, n)$ strictly dominates pure $t_2$ testing, converging as $n \to \infty$ to the closed-form Elfving c-optimal fraction:
     $$\alpha_\infty^*(t_1, t_2) = \lim_{n \to \infty} \frac{n_1^*(n)}{n} = \frac{|g_2|\sigma_1}{|g_2|\sigma_1 + |g_1|\sigma_2}.$$

---

## 4. v11.1 Confirmatory Primary Endpoints & Multiplicity Control

All data inputs, D2 deduplication, outer `20 × 5` GroupKFold splits (`results/cache_outer_20x5.pkl`), nested calibration/evaluation draws, `PYTHONHASHSEED=0` determinism, and study-cluster / mix-cluster bootstrap ($B = 2,000$) are **identical** to `PREREG_v11.0`. One edge-case guard is added for `B4` (`same-age 28d upper bound`): skip `B4` on any study having $< k + 3$ unique 28d mixes (resolving the single-study `NaN` in `1d_k5` while keeping all `t_E` methods evaluated on identical draws).

**Holm–Bonferroni** step-down adjustment ($\alpha = 0.05$) is applied across the **5-test confirmatory primary endpoint family**:

| ID | Corpus & Cell | Blindness Status | Paired Primary Contrast (Study-Equal / Mix-Equal MSE, $\mathrm{MPa}^2$) |
|---|---|---|---|
| **P1** | BCCD `7d, k=3, distinct-mix` ($S=79$, `20×5` CV) | Confirmatory (BCCD 3×5 piloted) | $\Delta_{\mathrm{P1}} = \mathrm{MSE}(\text{CAHM-BMA}) - \mathrm{MSE}(\text{B0})$ |
| **P2** | BCCD `7d, k=3, distinct-mix` ($S=79$, `20×5` CV) | Confirmatory (BCCD 3×5 piloted) | $\Delta_{\mathrm{P2}} = \mathrm{MSE}(\text{CAHM-BMA}) - \min\{\mathrm{MSE}(\text{B1b}), \mathrm{MSE}(\text{B2\_log}), \mathrm{MSE}(\text{B5a})\}$ |
| **P3a** | External **UCI** `7d, k=3, distinct-mix` (0 ext tuning) | **100% BLIND Confirmatory** | $\Delta_{\mathrm{P3a}} = \mathrm{MSE}(\text{CAHM-BMA}) - \mathrm{MSE}(\text{B0})$ |
| **P3b** | External **GXRB** `7d, k=3, distinct-mix` (0 ext tuning) | **100% BLIND Confirmatory** | $\Delta_{\mathrm{P3b}} = \mathrm{MSE}(\text{CAHM-BMA}) - \mathrm{MSE}(\text{B0})$ |
| **P3c** | External **USDOT** `7d, k=3, distinct-mix` (0 ext tuning) | **100% BLIND Confirmatory** | $\Delta_{\mathrm{P3c}} = \mathrm{MSE}(\text{CAHM-BMA}) - \mathrm{MSE}(\text{B0})$ |

- **Strict Claim Discipline**: If any primary endpoint's 95% CI crosses `0` or Holm-adjusted $p \ge 0.05$, report statistical equivalence or failure transparently without post-hoc modification. Individual paired contrasts of `CAHM-BMA` against `B1b, B1c, B2_log, B2_add, B3, B5a, B5b, B6_st, B6_to, CAHM-G, CAHM-L` are reported alongside `P1–P3c`.

---

## 5. Pre-Specified v11.1 Secondary & Theoretical Verification Endpoints

1. **Full v11.1 BCCD Benchmark & Probabilistic Calibration (`v11_1_e2_main_benchmark.json`, `v11_1_e5_uncertainty.json`)**:
   - All `16` `distinct-mix` cells (`t_E in {1d, 3d, 7d, 14d} × k in {1, 2, 3, 5}`) + `same-mix` cells comparing `B0, B1a(same), B1b, B1c, B2_log, B2_add, B3, B4, CAHM-G, CAHM-L, CAHM-BMA`, plus matched `10`-rep paired comparison with `B5a, B5b, B6_st, B6_to` on `7d_k3` and `3d_k3`.
   - Exact mixture CRPS, 95% PI coverage & width, 20-bin PIT, and posterior BMA weight diagnostics ($\mathbb{E}[w_{\mathrm{G}}]$, $\log\mathrm{BF}_{\mathrm{G/L}}$) stratified by $k$, $t_E$, study size, and SCM tercile.
2. **External Full Curves & Regime Diagnostics (`v11_1_e4_external.json`)**:
   - `UCI`, `GXRB`, `USDOT` across `k in {1, 2, 3, 5, 10}` and `t_E in {3d, 7d}` (`200` nested draws, `B = 2,000` mix-cluster bootstrap), comparing `B0, B1b, B1c, B2_log, B2_add, B3, B5a, B5b, B6_st, B6_to, CAHM-G, CAHM-L, CAHM-BMA`, plus automatic BMA weight $w_{\mathrm{G}}(k)$ and $\log \mathrm{BF}_{\mathrm{G/L}}(k)$ evolution.
3. **T1 — Theorem 2 Crossover Empirical Verification (`v11_1_theorem2_and_online.json`)**:
   - Budgets $n \in \{2, 4, 6, 10, 14, 20\}$ comparing `all_3d`, `all_7d`, `50/50 split`, and `Theorem-2 optimal (n3*, n7*)` on `USDOT` (200 draws), `UCI` (200 draws), and eligible large `{3d, 7d, 28d}` BCCD studies ($\ge 12$ distinct mixes with both 3d and 7d, evaluated strictly out-of-fold across the 20×5 outer CV).
4. **T2 — Online Sequential Day-0 → Day-3 → Day-7 → Day-28 Calibration Trajectory (`v11_1_theorem2_and_online.json`)**:
   - For $k = 3$ trial mixes tracked sequentially at `Day 0` (zero-shot), `Day 3` (`3d` breaks), `Day 7` (`3d + 7d` breaks, and `7d`-only reference), and `Day 28` (`28d` same-age upper bound), evaluate exact MSE, RMSE, CRPS, 95% PI coverage, 95% PI width, and $w_{\mathrm{G}}$ on BCCD (20×5 OOF), `UCI`, and `USDOT`.
5. **T3 — E4b Structural Extrapolation (`v11_1_e4b_structural.json`)**:
   - All 15 pre-specified SCM, geographic macro-region, specimen geometry, and curing-temperature holdouts (`7d, k=3` and `3d, k=3`, `distinct-mix`) comparing `B0, B1b, B2_log, B5a, CAHM-G, CAHM-L, CAHM-BMA`.
6. **Independent v11.1 Audit (`results/audit_v11_1.json`)**:
   - Verifies SHA-256 locks for both `PREREG_v11.md` and `PREREG_v11_1.md`, strict PD (`min_eig > 0` across all 100 `CAHM-G` & `CAHM-L` outer folds), `PYTHONHASHSEED=0` vs `1` bitwise identity of `CAHM-BMA` predictions & weights, exact Theorem-2 analytical identity (`< 1e-12`), paired-difference algebraic identities (`< 1e-9`), and exact 5-test Holm–Bonferroni summary.
