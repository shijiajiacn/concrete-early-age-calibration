"""E1 (RQ1): Cross-Age Residual Covariance Structure, Stratified Correlations, and fib MC2010 Material-Science Law.
Uses strictly leak-free outer study-disjoint OOF predictions from cache_outer_20x5.pkl.
Outputs: v11_crossage/results/e1_crossage_structure.json
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'

import json
import math
import pickle
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cahm_core as cc

def _boot_chunk(args):
    r_all, age_all, g_all, win1, win2, seed_key, B_chunk = args
    studies = sorted(set(g_all.tolist()))
    s_idx = {s: np.flatnonzero(g_all == s) for s in studies}
    rgen = cc.rng_for(seed_key)
    rhos = []; bhits = 0
    for _ in range(B_chunk):
        drawn = rgen.choice(len(studies), size=len(studies), replace=True)
        rs, ags, gs = [], [], []
        for j, si in enumerate(drawn):
            ii = s_idx[studies[si]]
            rs.append(r_all[ii]); ags.append(age_all[ii]); gs.append(np.full(len(ii), f'B{j:03d}'))
        p = cc.fit_bivariate_reml_exact(np.concatenate(rs), np.concatenate(ags), np.concatenate(gs), win1, win2)
        rhos.append(p['rho'])
        if p['boundary_hit']:
            bhits += 1
    return rhos, bhits

def study_bootstrap_bivar_rho(r_all, age_all, g_all, win1, win2, key, B=300, executor=None):
    if executor is None:
        rhos, bhits = _boot_chunk((r_all, age_all, g_all, win1, win2, key, B))
    else:
        n_chunks = 12
        base_c = B // n_chunks
        rem = B % n_chunks
        tasks = [
            (r_all, age_all, g_all, win1, win2, f'{key}_c{ci}', base_c + (1 if ci < rem else 0))
            for ci in range(n_chunks) if (base_c + (1 if ci < rem else 0)) > 0
        ]
        rhos = []; bhits = 0
        for rc, bc in executor.map(_boot_chunk, tasks):
            rhos.extend(rc); bhits += bc
    arr = np.array(rhos, float)
    return dict(ci95=cc.ci95(arr), sd=float(np.std(arr)), boundary_hits=int(bhits), B=len(rhos))

def ols_hc3(X_mat, y_vec, names):
    """OLS with HC3 heteroscedasticity-robust standard errors and two-sided t p-values."""
    n, p = X_mat.shape
    XtX_inv = np.linalg.pinv(X_mat.T @ X_mat)
    beta = XtX_inv @ (X_mat.T @ y_vec)
    resid = y_vec - X_mat @ beta
    h = np.sum((X_mat @ XtX_inv) * X_mat, axis=1)
    scale = (resid / np.maximum(1.0 - h, 1e-4)) ** 2
    meat = (X_mat * scale[:, None]).T @ X_mat
    cov = XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    tval = beta / se
    pval = 2.0 * stats.t.sf(np.abs(tval), df=max(n - p, 1))
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y_vec - np.mean(y_vec)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return dict(
        n=int(n), r2=float(r2),
        terms={
            nm: dict(coef=float(beta[i]), se_hc3=float(se[i]), t=float(tval[i]), p=float(pval[i]))
            for i, nm in enumerate(names)
        }
    )

def dominant_scm_class(fa, slag, sf, ccls, scm_tot):
    if scm_tot < 0.02:
        return 'OPC_only'
    comps = {'fly_ash': fa, 'slag': slag, 'silica_fume': sf, 'clay_or_limestone': ccls}
    return max(comps.items(), key=lambda kv: kv[1])[0]

def main():
    t0 = time.time()
    prereg_sha = cc.check_prereg_lock()

    cache_path = cc.RES_DIR / 'cache_outer_20x5.pkl'
    with cache_path.open('rb') as f:
        cache = pickle.load(f)
    assert cache['prereg_sha256'] == prereg_sha

    d = cc.load_harmonized_v11(dedup_uci=True)
    m_b = (d['ds'] == 'BCCD')
    X = d['X_all'][m_b]; y = d['y'][m_b]; age = d['age'][m_b]; g = d['g'][m_b]
    mix_d1 = d['mix_d1'][m_b]
    scm_ratio = d['scm_ratio'][m_b]; wb = d['wb'][m_b]; temp_c = d['temp_c'][m_b]
    fa_frac = d['fa_frac'][m_b]; slag_frac = d['slag_frac'][m_b]
    sf_frac = d['sf_frac'][m_b]; cc_ls_frac = d['cc_ls_frac'][m_b]
    N = len(y)

    # Aggregate 20-repeat strictly study-disjoint outer OOF predictions per row
    pred_sum = np.zeros(N, float)
    pred_cnt = np.zeros(N, int)
    for fr in cache['folds']:
        idx = fr['te_idx']
        pred_sum[idx] += fr['pred_te']
        pred_cnt[idx] += 1
    assert np.all(pred_cnt == 20), f'Expected 20 outer predictions per row, got min={pred_cnt.min()}'
    f_oof = pred_sum / pred_cnt
    r_oof = np.log(np.maximum(y, 0.5)) - np.log(np.maximum(f_oof, 0.5))
    e_oof = y - f_oof

    # 1. Fit full-OOF CAHM (base & covariate-extended)
    Z_all, _ = cc.impute_scale(X[:, d['mix_idx_all']], X[:, d['mix_idx_all']])
    par_cahm_full = cc.fit_cahm_reml(Z_all, age, r_oof, g)

    # Study-level covariates z_J (standardized across studies; curing_temp median-imputed)
    studies = sorted(set(g.tolist()))
    study_meta = {}
    for s in studies:
        ii = np.flatnonzero(g == s)
        tc = temp_c[ii]
        tc_med = float(np.nanmedian(tc)) if np.any(np.isfinite(tc)) else float('nan')
        s_scm = float(np.mean(scm_ratio[ii]))
        s_fa = float(np.mean(fa_frac[ii]))
        s_sl = float(np.mean(slag_frac[ii]))
        s_sf = float(np.mean(sf_frac[ii]))
        s_cc = float(np.mean(cc_ls_frac[ii]))
        s_wb = float(np.mean(wb[ii]))
        study_meta[s] = dict(
            n=len(ii), scm_ratio=s_scm, fa_frac=s_fa, slag_frac=s_sl, sf_frac=s_sf, cc_ls_frac=s_cc,
            wb=s_wb, temp_c=tc_med, scm_class=dominant_scm_class(s_fa, s_sl, s_sf, s_cc, s_scm),
        )
    tc_vals = [v['temp_c'] for v in study_meta.values() if math.isfinite(v['temp_c'])]
    tc_global_med = float(np.median(tc_vals))

    cov_names = ['scm_ratio', 'fa_frac', 'slag_frac', 'wb', 'temp_c_imp']
    Z_cov_raw = np.zeros((N, len(cov_names)), float)
    for i, s in enumerate(g):
        sm = study_meta[s]
        Z_cov_raw[i] = [sm['scm_ratio'], sm['fa_frac'], sm['slag_frac'], sm['wb'],
                        sm['temp_c'] if math.isfinite(sm['temp_c']) else tc_global_med]
    Z_cov_std, _ = cc.impute_scale(Z_cov_raw, Z_cov_raw)
    par_cahm_cov = cc.fit_cahm_reml(Z_all, age, r_oof, g, z_study_cov=Z_cov_std)

    # 2. Theoretical Identifiability Variance Floor from fitted Sigma_ab (Proposition 1)
    s_aa, s_ab, s_bb = par_cahm_full['Sigma_aa'], par_cahm_full['Sigma_ab'], par_cahm_full['Sigma_bb']
    det_ab = s_aa * s_bb - s_ab * s_ab
    identifiability = {}
    for t_day in (1.0, 3.0, 7.0, 14.0):
        gt = float(cc.g_mc2010(np.array([t_day]))[0])
        var_floor = (gt * gt * det_ab) / max(s_aa + 2.0 * gt * s_ab + gt * gt * s_bb, 1e-12)
        identifiability[f'{int(t_day)}d'] = dict(
            g_t=gt,
            prior_var_a=s_aa,
            asymp_var_a_single_age=float(var_floor),
            max_frac_a_var_explained_single_age=float(1.0 - var_floor / max(s_aa, 1e-12)),
            implied_rho_ab_t_28=float((s_aa + gt * s_ab) / math.sqrt(max(s_aa * (s_aa + 2*gt*s_ab + gt*gt*s_bb), 1e-18))),
        )
    identifiability['two_distinct_ages_asymp_var_a'] = 0.0  # Full-rank 2x2 [1, g(t)] collapses rate-confounding floor to 0

    # 3. Full 7x7 Pairwise Cross-Age Study-Effect Correlation Matrix (exact joint bivariate REML)
    win_order = ['1d', '3d', '7d', '14d', '28d', '56d', '90d']
    corr_matrix = {w: {} for w in win_order}
    vs_28d_detailed = {}
    ex = ProcessPoolExecutor(max_workers=min(12, os.cpu_count() or 4))
    print('  Computing 7x7 cross-age correlation matrix + parallel study-cluster bootstraps...', flush=True)
    for i, w1 in enumerate(win_order):
        corr_matrix[w1][w1] = 1.0
        for j in range(i + 1, len(win_order)):
            w2 = win_order[j]
            p_pair = cc.fit_bivariate_reml_exact(r_oof, age, g, cc.AGE_WINDOWS[w1], cc.AGE_WINDOWS[w2])
            corr_matrix[w1][w2] = float(p_pair['rho'])
            corr_matrix[w2][w1] = float(p_pair['rho'])
        if w1 != '28d':
            p28 = cc.fit_bivariate_reml_exact(r_oof, age, g, cc.AGE_WINDOWS[w1], cc.AGE_WINDOWS['28d'])
            # Count paired studies
            m1 = (age >= cc.AGE_WINDOWS[w1][0]) & (age <= cc.AGE_WINDOWS[w1][1])
            m28 = (age >= 25.0) & (age <= 31.0)
            n_ps = len(set(g[m1].tolist()) & set(g[m28].tolist()))
            bci = study_bootstrap_bivar_rho(r_oof, age, g, cc.AGE_WINDOWS[w1], cc.AGE_WINDOWS['28d'],
                                            key=f'e1_boot_rho_{w1}_28d', B=300, executor=ex)
            vs_28d_detailed[w1] = dict(
                n_paired_studies=int(n_ps),
                rho_log=float(p28['rho']),
                rho_log_ci95=bci['ci95'],
                tau_EE=float(p28['tau_EE']),
                tau_2828=float(p28['tau_2828']),
                sig_E=float(p28['sig_E']),
                sig_28=float(p28['sig_28']),
                boundary_hit=bool(p28['boundary_hit']),
                boot_boundary_hits=int(bci['boundary_hits']),
            )
            print(f'    rho({w1}, 28d) = {p28["rho"]:.4f}, CI={np.round(bci["ci95"],3).tolist()} ({time.time()-t0:.1f}s)', flush=True)

    # 4. Stratified rho(7d, 28d) and rho(3d, 28d) by SCM tercile, w/b tercile, curing temp, and SCM class
    stratified = {}
    for wn in ('7d', '3d'):
        ewin = cc.AGE_WINDOWS[wn]
        mE = (age >= ewin[0]) & (age <= ewin[1])
        m28 = (age >= 25.0) & (age <= 31.0)
        paired_s = sorted(set(g[mE].tolist()) & set(g[m28].tolist()))
        strat_w = {}

        # (a) SCM ratio terciles: OPC/low (<=0.05), moderate (0.05-0.25), high (>0.25) AND exact quantile terciles
        scm_s = np.array([study_meta[s]['scm_ratio'] for s in paired_s])
        q1, q2 = float(np.quantile(scm_s, 1/3)), float(np.quantile(scm_s, 2/3))
        scm_bins = [
            ('low_SCM_tercile', [s for s in paired_s if study_meta[s]['scm_ratio'] <= q1]),
            ('mid_SCM_tercile', [s for s in paired_s if q1 < study_meta[s]['scm_ratio'] <= q2]),
            ('high_SCM_tercile', [s for s in paired_s if study_meta[s]['scm_ratio'] > q2]),
        ]
        # Also engineering-meaningful SCM tiers: OPC (<=0.02), Low/Mod SCM (0.02-0.25), High SCM (>0.25)
        scm_eng_bins = [
            ('OPC_0_2pct', [s for s in paired_s if study_meta[s]['scm_ratio'] <= 0.02]),
            ('Mod_SCM_2_25pct', [s for s in paired_s if 0.02 < study_meta[s]['scm_ratio'] <= 0.25]),
            ('High_SCM_gt25pct', [s for s in paired_s if study_meta[s]['scm_ratio'] > 0.25]),
        ]
        # (b) w/b terciles
        wb_s = np.array([study_meta[s]['wb'] for s in paired_s])
        wq1, wq2 = float(np.quantile(wb_s, 1/3)), float(np.quantile(wb_s, 2/3))
        wb_bins = [
            ('low_wb_tercile', [s for s in paired_s if study_meta[s]['wb'] <= wq1]),
            ('mid_wb_tercile', [s for s in paired_s if wq1 < study_meta[s]['wb'] <= wq2]),
            ('high_wb_tercile', [s for s in paired_s if study_meta[s]['wb'] > wq2]),
        ]
        # (c) Curing temp
        tc_bins = [
            ('standard_18_24C', [s for s in paired_s if math.isfinite(study_meta[s]['temp_c']) and 18.0 <= study_meta[s]['temp_c'] <= 24.0]),
            ('non_standard_temp', [s for s in paired_s if math.isfinite(study_meta[s]['temp_c']) and (study_meta[s]['temp_c'] < 18.0 or study_meta[s]['temp_c'] > 24.0)]),
        ]
        # (d) Dominant SCM class
        cls_bins = [
            (cl, [s for s in paired_s if study_meta[s]['scm_class'] == cl])
            for cl in ('OPC_only', 'fly_ash', 'slag', 'clay_or_limestone', 'silica_fume')
        ]

        for group_name, bins in [
            ('scm_terciles', scm_bins),
            ('scm_eng_tiers', scm_eng_bins),
            ('wb_terciles', wb_bins),
            ('curing_temp', tc_bins),
            ('dominant_scm_class', cls_bins),
        ]:
            g_out = {}
            for bname, slist in bins:
                if len(slist) < 5:
                    g_out[bname] = dict(n_paired_studies=len(slist), status='too_few_studies')
                    continue
                sset = set(slist)
                mm = np.array([s in sset for s in g], bool)
                pb = cc.fit_bivariate_reml_exact(r_oof[mm], age[mm], g[mm], ewin, cc.AGE_WINDOWS['28d'])
                bci = study_bootstrap_bivar_rho(r_oof[mm], age[mm], g[mm], ewin, cc.AGE_WINDOWS['28d'],
                                                key=f'e1_strat_{wn}_{group_name}_{bname}', B=200, executor=ex)
                g_out[bname] = dict(
                    n_paired_studies=len(slist),
                    mean_scm=float(np.mean([study_meta[s]['scm_ratio'] for s in slist])),
                    mean_wb=float(np.mean([study_meta[s]['wb'] for s in slist])),
                    rho_log=float(pb['rho']),
                    rho_log_ci95=bci['ci95'],
                    tau_EE=float(pb['tau_EE']),
                    tau_2828=float(pb['tau_2828']),
                    boundary_hit=bool(pb['boundary_hit']),
                )
            strat_w[group_name] = g_out
        strat_w['scm_tercile_cutoffs'] = [q1, q2]
        strat_w['wb_tercile_cutoffs'] = [wq1, wq2]
        stratified[wn] = strat_w
        print(f'  Finished stratified {wn} ({time.time()-t0:.1f}s)', flush=True)
    ex.shutdown(wait=True)

    # 5. Study-level EB (a_J, b_J) AND observed fib MC2010 rate s_J^obs meta-regression
    eb_rows = []
    for s in studies:
        ii = np.flatnonzero(g == s)
        # Check how many distinct age windows (must have 28d and at least one other age <= 14d or >= 56d)
        ag_s = age[ii]
        has28 = np.any((ag_s >= 25.0) & (ag_s <= 31.0))
        has_early = np.any(ag_s <= 15.0)
        if not (has28 and has_early):
            continue
        a_eb, b_eb = cc.cahm_study_eb_effects(Z_all[ii], ag_s, r_oof[ii], par_cahm_full)

        # Compute observed physical MC2010 rate s_J^obs directly from paired mixes in study s:
        # log(y(t) / y(28)) = s_J * g(t) -> OLS through origin across paired mix-age pairs
        by_mix = defaultdict(list)
        for idx_i in ii:
            by_mix[mix_d1[idx_i]].append((float(age[idx_i]), float(y[idx_i])))
        g_pairs, lograt_pairs = [], []
        for mk, pairs in by_mix.items():
            y28s = [yv for av, yv in pairs if 25.0 <= av <= 31.0]
            if not y28s:
                continue
            y28_m = float(np.mean(y28s))
            for av, yv in pairs:
                if av < 25.0 or av > 31.0:
                    gt_v = float(cc.g_mc2010(np.array([av]))[0])
                    if abs(gt_v) > 0.05 and yv > 0.5 and y28_m > 0.5:
                        g_pairs.append(gt_v)
                        lograt_pairs.append(math.log(yv / y28_m))
        s_obs = float('nan')
        if len(g_pairs) >= 2:
            gp = np.array(g_pairs); lp = np.array(lograt_pairs)
            s_obs = float(np.dot(gp, lp) / max(np.dot(gp, gp), 1e-12))

        sm = study_meta[s]
        eb_rows.append(dict(
            study=s, a_eb=a_eb, b_eb=b_eb, s_obs=s_obs, n_pairs_mc=len(g_pairs),
            **sm,
        ))

    # Meta-regressions:
    # (A) b_eb ~ 1 + scm_ratio + wb + temp_dev (and separately with fa_frac, slag_frac, sf_frac, cc_ls_frac)
    y_b = np.array([r['b_eb'] for r in eb_rows])
    X_m1 = np.column_stack([
        np.ones(len(eb_rows)),
        [r['scm_ratio'] for r in eb_rows],
        [r['wb'] for r in eb_rows],
    ])
    X_m2 = np.column_stack([
        np.ones(len(eb_rows)),
        [r['fa_frac'] for r in eb_rows],
        [r['slag_frac'] for r in eb_rows],
        [r['sf_frac'] for r in eb_rows],
        [r['cc_ls_frac'] for r in eb_rows],
        [r['wb'] for r in eb_rows],
    ])
    reg_b_simple = ols_hc3(X_m1, y_b, ['intercept', 'scm_ratio', 'wb'])
    reg_b_by_scm = ols_hc3(X_m2, y_b, ['intercept', 'fa_frac', 'slag_frac', 'sf_frac', 'cc_ls_frac', 'wb'])

    # Subset with reported curing temp
    eb_tc = [r for r in eb_rows if math.isfinite(r['temp_c'])]
    X_tc = np.column_stack([
        np.ones(len(eb_tc)),
        [r['scm_ratio'] for r in eb_tc],
        [r['wb'] for r in eb_tc],
        [r['temp_c'] - 20.0 for r in eb_tc],
    ])
    reg_b_with_temp = ols_hc3(X_tc, np.array([r['b_eb'] for r in eb_tc]), ['intercept', 'scm_ratio', 'wb', 'temp_minus_20C'])

    # (B) Observed MC2010 rate s_obs ~ binder chemistry + wb (and by SCM class vs MC2010 s = 0.20, 0.25, 0.38!)
    eb_sobs = [r for r in eb_rows if math.isfinite(r['s_obs']) and 0.0 < r['s_obs'] < 1.5]
    y_s = np.array([r['s_obs'] for r in eb_sobs])
    X_s1 = np.column_stack([
        np.ones(len(eb_sobs)),
        [r['scm_ratio'] for r in eb_sobs],
        [r['wb'] for r in eb_sobs],
    ])
    X_s2 = np.column_stack([
        np.ones(len(eb_sobs)),
        [r['fa_frac'] for r in eb_sobs],
        [r['slag_frac'] for r in eb_sobs],
        [r['sf_frac'] for r in eb_sobs],
        [r['cc_ls_frac'] for r in eb_sobs],
        [r['wb'] for r in eb_sobs],
    ])
    reg_sobs_simple = ols_hc3(X_s1, y_s, ['intercept', 'scm_ratio', 'wb'])
    reg_sobs_by_scm = ols_hc3(X_s2, y_s, ['intercept', 'fa_frac', 'slag_frac', 'sf_frac', 'cc_ls_frac', 'wb'])

    eb_sobs_tc = [r for r in eb_sobs if math.isfinite(r['temp_c'])]
    X_stc = np.column_stack([
        np.ones(len(eb_sobs_tc)),
        [r['scm_ratio'] for r in eb_sobs_tc],
        [r['wb'] for r in eb_sobs_tc],
        [r['temp_c'] - 20.0 for r in eb_sobs_tc],
    ])
    reg_sobs_with_temp = ols_hc3(X_stc, np.array([r['s_obs'] for r in eb_sobs_tc]), ['intercept', 'scm_ratio', 'wb', 'temp_minus_20C'])

    # Summary of s_obs and b_eb by dominant SCM class & SCM ratio tiers vs fib MC2010 (0.20 / 0.25 / 0.38)
    by_scm_summary = {}
    for cl in ('OPC_only', 'silica_fume', 'clay_or_limestone', 'slag', 'fly_ash'):
        sub = [r for r in eb_sobs if r['scm_class'] == cl]
        if sub:
            sv = np.array([r['s_obs'] for r in sub])
            bv = np.array([r['b_eb'] for r in sub])
            by_scm_summary[cl] = dict(
                n_studies=len(sub),
                s_obs_mean=float(np.mean(sv)), s_obs_median=float(np.median(sv)),
                s_obs_iqr=[float(np.quantile(sv, 0.25)), float(np.quantile(sv, 0.75))],
                b_eb_mean=float(np.mean(bv)), b_eb_median=float(np.median(bv)),
                b_eb_sd=float(np.std(bv)),
            )

    by_scm_tier_summary = {}
    for tname, lo, hi in [('OPC_le2pct', -1.0, 0.02), ('Mod_2_25pct', 0.02, 0.25), ('High_gt25pct', 0.25, 2.0)]:
        sub = [r for r in eb_sobs if lo < r['scm_ratio'] <= hi]
        if sub:
            sv = np.array([r['s_obs'] for r in sub])
            bv = np.array([r['b_eb'] for r in sub])
            by_scm_tier_summary[tname] = dict(
                n_studies=len(sub),
                s_obs_mean=float(np.mean(sv)), s_obs_median=float(np.median(sv)),
                s_obs_iqr=[float(np.quantile(sv, 0.25)), float(np.quantile(sv, 0.75))],
                b_eb_mean=float(np.mean(bv)), b_eb_median=float(np.median(bv)),
            )

    # Spearman correlations across all multi-age studies
    sp_scm_sobs = stats.spearmanr([r['scm_ratio'] for r in eb_sobs], [r['s_obs'] for r in eb_sobs])
    sp_scm_b = stats.spearmanr([r['scm_ratio'] for r in eb_rows], [r['b_eb'] for r in eb_rows])
    sp_wb_sobs = stats.spearmanr([r['wb'] for r in eb_sobs], [r['s_obs'] for r in eb_sobs])

    out = dict(
        timestamp_utc=cc.utc_now(),
        prereg_sha256=prereg_sha,
        pythonhashseed=os.environ.get('PYTHONHASHSEED', 'unset'),
        runtime_sec=round(time.time() - t0, 2),
        n_bccd_rows=N,
        n_bccd_studies=len(studies),
        cahm_full_oof=par_cahm_full,
        cahm_cov_full_oof=dict(
            cov_names=cov_names,
            beta=par_cahm_cov['beta'],
            Sigma_aa=par_cahm_cov['Sigma_aa'],
            Sigma_ab=par_cahm_cov['Sigma_ab'],
            Sigma_bb=par_cahm_cov['Sigma_bb'],
            tau_loc2=par_cahm_cov['tau_loc2'],
            reml_nll=par_cahm_cov['reml_nll'],
            min_eig_train_blocks=par_cahm_cov['min_eig_train_blocks'],
        ),
        identifiability_proposition=identifiability,
        pairwise_corr_matrix_7x7=corr_matrix,
        vs_28d_detailed=vs_28d_detailed,
        stratified_rho=stratified,
        meta_regression=dict(
            n_multiage_studies_eb=len(eb_rows),
            n_multiage_studies_sobs=len(eb_sobs),
            b_eb_simple=reg_b_simple,
            b_eb_by_scm=reg_b_by_scm,
            b_eb_with_temp=reg_b_with_temp,
            s_obs_simple=reg_sobs_simple,
            s_obs_by_scm=reg_sobs_by_scm,
            s_obs_with_temp=reg_sobs_with_temp,
            by_dominant_scm_class=by_scm_summary,
            by_scm_ratio_tier=by_scm_tier_summary,
            spearman_scm_vs_s_obs=dict(rho=float(sp_scm_sobs.statistic), p=float(sp_scm_sobs.pvalue)),
            spearman_scm_vs_b_eb=dict(rho=float(sp_scm_b.statistic), p=float(sp_scm_b.pvalue)),
            spearman_wb_vs_s_obs=dict(rho=float(sp_wb_sobs.statistic), p=float(sp_wb_sobs.pvalue)),
            mc2010_reference_s=dict(Class_R=0.20, Class_N=0.25, Class_S=0.38),
        ),
    )
    (cc.RES_DIR / 'e1_crossage_structure.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    print('=== E1 COMPLETED in', out['runtime_sec'], 's ===', flush=True)
    print('vs_28d_detailed:', json.dumps(vs_28d_detailed, indent=2), flush=True)
    print('identifiability:', json.dumps(identifiability, indent=2), flush=True)
    print('by_dominant_scm_class:', json.dumps(by_scm_summary, indent=2), flush=True)
    print('spearman scm vs s_obs:', out['meta_regression']['spearman_scm_vs_s_obs'], flush=True)

if __name__ == '__main__':
    main()
