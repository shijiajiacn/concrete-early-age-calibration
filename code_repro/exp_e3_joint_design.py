"""E3 (RQ3): Joint Age x Mix Experimental Design, Identifiability Verification, and Time-Accuracy Frontier.
Uses strictly leak-free 20x5 outer CV cache (cache_outer_20x5.pkl) and strictly non-transductive
50/50 unique-mix Pool/Eval splits (zero eval-mix overlap; zero target y used during design selection).
Tests:
  (A) T=7d Identifiability & Joint Design Cohort ({3d, 7d, 28d} multi-age studies, n in {3, 6}):
      - all_3d (wait 3d), all_7d (wait 7d), split_3d_7d_same_mix, split_3d_7d_diff_mix,
      - pool_a_opt_T7 (non-transductive CAHM A-optimal over Pool 28d envelope),
      - catalog_a_opt_T7 (CAHM A-optimal targeting planned future Eval mix covariates X_E, zero y_E),
      - all_28d (wait 28d upper bound)
  (B) T=3d Identifiability Test ({1d, 3d, 28d} multi-age studies, n in {3, 6}):
      - all_1d, all_3d, split_1d_3d, pool_a_opt_T3, catalog_a_opt_T3, all_28d
  (C) Full Time-Accuracy Frontier over T in {1, 3, 7, 14, 28} days and n in {3, 6} specimens
      (both on all eligible studies per T and on the common {3d, 7d, 28d} cohort).
Outputs: v11_crossage/results/e3_joint_design.json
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
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cahm_core as cc

def summarize_design_mat(study_list, mat, methods, key_prefix, ref_method='all_7d', B=2000):
    bm = cc.bootstrap_study_matrix(mat, key=key_prefix, B=B)
    idx = {m: i for i, m in enumerate(methods)}
    b0_mean = float(np.mean(mat[:, idx['B0']]))
    out = {'n_studies': len(study_list), 'methods': {}, 'paired_diffs': {}}
    for m in methods:
        j = idx[m]
        mse = float(np.mean(mat[:, j]))
        out['methods'][m] = dict(
            study_equal_MSE=mse,
            study_equal_MSE_ci95=cc.ci95(bm[:, j]),
            study_equal_RMSE=float(math.sqrt(max(mse, 0.0))),
            rel_reduction_vs_B0_pct=float(100.0 * (1.0 - mse / max(b0_mean, 1e-12))),
        )
    # Key paired contrasts
    pairs = []
    for a in methods:
        if a != 'B0':
            pairs.append((a, 'B0'))
    if ref_method in idx:
        for a in methods:
            if a not in ('B0', ref_method):
                pairs.append((a, ref_method))
    if 'all_3d' in idx and 'split_3d_7d_diff' in idx:
        pairs.append(('split_3d_7d_diff', 'all_3d'))
    if 'all_3d' in idx and 'split_3d_7d_same' in idx:
        pairs.append(('split_3d_7d_same', 'all_3d'))
    if 'all_3d' in idx and 'split_1d_3d_same' in idx:
        pairs.append(('split_1d_3d_same', 'all_3d'))
    if 'all_3d' in idx and 'pool_a_opt' in idx:
        pairs.append(('pool_a_opt', 'all_3d'))
    seen = set()
    for a, b in pairs:
        if (a, b) in seen or a not in idx or b not in idx:
            continue
        seen.add((a, b))
        diff = float(np.mean(mat[:, idx[a]] - mat[:, idx[b]]))
        bd = bm[:, idx[a]] - bm[:, idx[b]]
        out['paired_diffs'][f'{a}_minus_{b}'] = dict(
            delta_MSE=diff, delta_MSE_ci95=cc.ci95(bd),
            rel_delta_pct=float(100.0 * diff / max(float(np.mean(mat[:, idx[b]])), 1e-12)),
            p_boot_two_sided=float(cc.boot_pvalue_less0(bd)),
            frac_studies_a_better=float(np.mean(mat[:, idx[a]] < mat[:, idx[b]])),
        )
    return out

def eval_cahm_mse(cal_idx, ev_idx, y, age, pred_te, Z_te, loc_map, par_c):
    c_loc = np.array([loc_map[int(i)] for i in cal_idx], int)
    e_loc = np.array([loc_map[int(i)] for i in ev_idx], int)
    r_c = np.log(np.maximum(y[cal_idx], 0.5)) - np.log(np.maximum(pred_te[c_loc], 0.5))
    pm, pv, _ = cc.cahm_predict(Z_te[c_loc], age[cal_idx], r_c, Z_te[e_loc], age[ev_idx], par_c)
    lm = cc.lognorm_pred_and_metrics(pred_te[e_loc], pm, pv, y[ev_idx])
    return float(np.mean((y[ev_idx] - lm['y_mean']) ** 2))

def run_cohort_design(cohort_name, req_ages, T_max_days, n_budgets, y, age, g, mix_d1, fold_by_rep_study, n_splits_per_rep=10):
    """Run non-transductive 50/50 Pool/Eval split joint age x mix design on studies having all req_ages + 28d."""
    win28 = cc.AGE_WINDOWS['28d']
    studies = sorted(set(g.tolist()))
    # Find studies with >= max_min_mixes unique mixes having ALL req_ages AND 28d
    s_mix_rows = {}
    for s in studies:
        ii = np.flatnonzero(g == s)
        by_mix_age = defaultdict(dict)
        for row_i in ii:
            a = age[row_i]; mk = mix_d1[row_i]
            for wn in list(req_ages) + ['28d']:
                lo, hi = cc.AGE_WINDOWS[wn]
                if lo <= a <= hi and wn not in by_mix_age[mk]:
                    by_mix_age[mk][wn] = int(row_i)
        full_mixes = sorted([mk for mk, mp in by_mix_age.items() if all(wn in mp for wn in list(req_ages) + ['28d'])])
        if len(full_mixes) >= 6:  # Guarantees >=3 Pool mixes and >=3 Eval mixes!
            s_mix_rows[s] = (full_mixes, dict(by_mix_age))

    elig_studies = sorted(s_mix_rows.keys())
    res_by_n = {}
    early1, early2 = req_ages[0], req_ages[1]  # e.g. ('3d', '7d') or ('1d', '3d')

    for n_spec in n_budgets:
        # Check eligibility for single-age n_spec (need |Pool| >= n_spec for all_early2, OR allow up to min(n_spec, |Pool|))
        # To keep all strategies strictly fair with EXACT budget n_spec specimens:
        # require |Pool| >= n_spec (i.e. total full_mixes >= max(6, n_spec + 3)) so EVERY strategy uses exactly n_spec specimens!
        min_tot = max(6, n_spec + 3)
        el_n = [s for s in elig_studies if len(s_mix_rows[s][0]) >= min_tot]
        if len(el_n) < 4:
            res_by_n[f'n{n_spec}'] = dict(n_studies=len(el_n), status='insufficient_studies')
            continue

        methods = [
            'B0',
            f'all_{early1}',
            f'all_{early2}',
            f'split_{early1}_{early2}_same',
            f'split_{early1}_{early2}_diff',
            'pool_a_opt',
            'catalog_a_opt',
            'all_28d',
        ]
        mat = np.zeros((len(el_n), len(methods)), float)
        age_choice_counts = {
            'pool_a_opt': {early1: 0, early2: 0},
            'catalog_a_opt': {early1: 0, early2: 0},
        }
        unique_mix_counts = {'pool_a_opt': [], 'catalog_a_opt': []}

        n1 = n_spec // 2
        n2 = n_spec - n1
        # For same-mix two-age split: floor(n_spec/2) mixes tested at BOTH ages, plus 1 mix at early2 if n_spec is odd
        n_both = n_spec // 2
        n_rem = n_spec - 2 * n_both

        for si, s in enumerate(el_n):
            full_mixes, by_mix_age = s_mix_rows[s]
            acc = {m: [] for m in methods}
            n_pool = max(n_spec, len(full_mixes) // 2)
            # Ensure >= 3 eval mixes
            n_pool = min(n_pool, len(full_mixes) - 3)

            for rep in range(20):
                fr = fold_by_rep_study[(rep, s)]
                loc_map = fr['_loc_map']; pred_te = fr['pred_te']; Z_te = fr['Z_te']; par_c = fr['par_cahm']
                rgen = cc.rng_for(f'e3_{cohort_name}_n{n_spec}_r{rep}_s{s}')
                for sp in range(n_splits_per_rep):
                    perm = list(full_mixes); rgen.shuffle(perm)
                    pool_mixes = perm[:n_pool]
                    eval_mixes = perm[n_pool:]
                    # Strictly disjoint!
                    ev_idx = np.array([by_mix_age[mk]['28d'] for mk in eval_mixes], int)
                    ev_loc = np.array([loc_map[int(i)] for i in ev_idx], int)
                    y_ev = y[ev_idx]; f_ev = pred_te[ev_loc]
                    acc['B0'].append(float(np.mean((y_ev - f_ev) ** 2)))

                    # 1. all_early1 (first n_spec mixes from shuffled pool)
                    c1 = np.array([by_mix_age[mk][early1] for mk in pool_mixes[:n_spec]], int)
                    acc[f'all_{early1}'].append(eval_cahm_mse(c1, ev_idx, y, age, pred_te, Z_te, loc_map, par_c))

                    # 2. all_early2
                    c2 = np.array([by_mix_age[mk][early2] for mk in pool_mixes[:n_spec]], int)
                    acc[f'all_{early2}'].append(eval_cahm_mse(c2, ev_idx, y, age, pred_te, Z_te, loc_map, par_c))

                    # 3. split same-mix (n_both mixes tested at BOTH early1 and early2, + n_rem at early2)
                    cs_list = []
                    for mk in pool_mixes[:n_both]:
                        cs_list.append(by_mix_age[mk][early1])
                        cs_list.append(by_mix_age[mk][early2])
                    for mk in pool_mixes[n_both:n_both + n_rem]:
                        cs_list.append(by_mix_age[mk][early2])
                    acc[f'split_{early1}_{early2}_same'].append(
                        eval_cahm_mse(np.array(cs_list, int), ev_idx, y, age, pred_te, Z_te, loc_map, par_c)
                    )

                    # 4. split diff-mix (n1 mixes at early1, next n2 distinct mixes at early2)
                    cd_list = ([by_mix_age[mk][early1] for mk in pool_mixes[:n1]] +
                               [by_mix_age[mk][early2] for mk in pool_mixes[n1:n1 + n2]])
                    acc[f'split_{early1}_{early2}_diff'].append(
                        eval_cahm_mse(np.array(cd_list, int), ev_idx, y, age, pred_te, Z_te, loc_map, par_c)
                    )

                    # 5 & 6. CAHM Greedy Joint (x, t) A-optimal over candidate pool {(x, early1), (x, early2) : x in Pool}
                    cand_rows = []
                    cand_ages_lbl = []
                    cand_mixes = []
                    for mk in pool_mixes:
                        for wn in (early1, early2):
                            cand_rows.append(by_mix_age[mk][wn])
                            cand_ages_lbl.append(wn)
                            cand_mixes.append(mk)
                    cand_rows = np.array(cand_rows, int)
                    cand_loc = np.array([loc_map[int(i)] for i in cand_rows], int)
                    Z_P = Z_te[cand_loc]; age_P = age[cand_rows]
                    sig2_P = np.asarray(par_c['sig2'])[cc.age_nugget_group(age_P)]
                    K_PP = cc.cahm_kernel_matrix(Z_P, age_P, Z_P, age_P, par_c)

                    # 5a. Non-transductive pool_a_opt: target = 28d predictions over Pool's own mixes (zero Eval knowledge!)
                    p28_rows = np.array([by_mix_age[mk]['28d'] for mk in pool_mixes], int)
                    p28_loc = np.array([loc_map[int(i)] for i in p28_rows], int)
                    K_P28_P = cc.cahm_kernel_matrix(Z_te[p28_loc], np.full(len(p28_rows), 28.0), Z_P, age_P, par_c)
                    sel_pool = cc.greedy_joint_a_optimal(K_P28_P, K_PP, sig2_P, k=n_spec)
                    acc['pool_a_opt'].append(eval_cahm_mse(cand_rows[sel_pool], ev_idx, y, age, pred_te, Z_te, loc_map, par_c))
                    for jj in sel_pool:
                        age_choice_counts['pool_a_opt'][cand_ages_lbl[jj]] += 1
                    unique_mix_counts['pool_a_opt'].append(len({cand_mixes[jj] for jj in sel_pool}))

                    # 5b. catalog_a_opt: target = known future mix covariates Z_ev at 28d (zero y_ev used!)
                    K_E_P = cc.cahm_kernel_matrix(Z_te[ev_loc], np.full(len(ev_idx), 28.0), Z_P, age_P, par_c)
                    sel_cat = cc.greedy_joint_a_optimal(K_E_P, K_PP, sig2_P, k=n_spec)
                    acc['catalog_a_opt'].append(eval_cahm_mse(cand_rows[sel_cat], ev_idx, y, age, pred_te, Z_te, loc_map, par_c))
                    for jj in sel_cat:
                        age_choice_counts['catalog_a_opt'][cand_ages_lbl[jj]] += 1
                    unique_mix_counts['catalog_a_opt'].append(len({cand_mixes[jj] for jj in sel_cat}))

                    # 7. all_28d upper bound
                    c28 = np.array([by_mix_age[mk]['28d'] for mk in pool_mixes[:n_spec]], int)
                    acc['all_28d'].append(eval_cahm_mse(c28, ev_idx, y, age, pred_te, Z_te, loc_map, par_c))

            for j, m in enumerate(methods):
                mat[si, j] = float(np.mean(acc[m]))

        sm = summarize_design_mat(el_n, mat, methods, key_prefix=f'e3_{cohort_name}_n{n_spec}',
                                  ref_method=f'all_{early2}', B=2000)
        # Summarize A-optimal age & mix allocation behavior
        alloc = {}
        for am in ('pool_a_opt', 'catalog_a_opt'):
            tot = max(sum(age_choice_counts[am].values()), 1)
            alloc[am] = dict(
                frac_early1=float(age_choice_counts[am][early1] / tot),
                frac_early2=float(age_choice_counts[am][early2] / tot),
                mean_unique_mixes=float(np.mean(unique_mix_counts[am])),
            )
        sm['a_optimal_allocation'] = alloc
        res_by_n[f'n{n_spec}'] = sm
    return res_by_n

def run_time_accuracy_frontier(y, age, g, mix_d1, fold_by_rep_study):
    """Build full Time-Accuracy Frontier over T in {0(B0), 1, 3, 7, 14, 28} days for n in {3, 6}
    using CAHM joint A-optimal vs single-age latest-available on ALL studies having >=1 eligible pool at deadline T."""
    # For each T in (1, 3, 7, 14, 28), include studies that have >= n candidate (mix, age<=T) pairs in Pool
    # AND >= 3 distinct 28d Eval mixes (strict 50/50 unique-mix Pool/Eval split of study's mixes!).
    # Wait: to compare T=1, 3, 7, 14, 28 cleanly without changing study composition, we report BOTH:
    # (1) Matched-study frontier on the 3d+7d+28d cohort (T = 0, 3, 7, 28 on exact same studies!)
    # (2) All-eligible-per-horizon frontier (T = 1, 3, 7, 14, 28 using distinct-mix studies available at T,
    #     reporting % MSE reduction relative to each subset's own B0 AND relative to its own 28d upper bound B4!).
    frontier = {}
    win_days = [('1d', 1), ('3d', 3), ('7d', 7), ('14d', 14), ('28d', 28)]
    studies = sorted(set(g.tolist()))
    win28 = cc.AGE_WINDOWS['28d']

    # Index rows per study by mix and age
    s_data = {}
    for s in studies:
        ii = np.flatnonzero(g == s)
        mix_rows = defaultdict(list)
        m28_rows = defaultdict(list)
        for r_i in ii:
            mk = mix_d1[r_i]
            mix_rows[mk].append((float(age[r_i]), int(r_i)))
            if win28[0] <= age[r_i] <= win28[1]:
                m28_rows[mk].append(int(r_i))
        s_data[s] = (dict(mix_rows), dict(m28_rows))

    for n_spec in (3, 6):
        f_n = {}
        for wname, T_d in win_days:
            # Eligible studies: have at least one mix tested at window wname, AND after 50/50 mix split
            # Pool has >= n_spec (mix, age<=T_d+1) observations and Eval has >= 3 distinct 28d mixes.
            lo_w, hi_w = cc.AGE_WINDOWS[wname]
            el = []
            for s in studies:
                mix_rows, m28_rows = s_data[s]
                m28_keys = sorted(m28_rows.keys())
                # Must actually have data at age window wname
                has_w = any(lo_w <= a <= hi_w for rlist in mix_rows.values() for a, _ in rlist)
                if not has_w or len(m28_keys) < 6:
                    continue
                # Count mixes with any obs <= hi_w
                early_m = [mk for mk, rlist in mix_rows.items() if any(a <= hi_w for a, _ in rlist)]
                if len(early_m) < max(3, n_spec // 2 + 1):
                    continue
                # Check if 50/50 split of m28_keys yields >= n_spec candidate rows in Pool and >=3 in Eval
                n_pool = len(m28_keys) // 2
                if len(m28_keys) - n_pool < 3:
                    continue
                # Check total obs <= hi_w across all mixes not in top-3 eval
                cand_all = sum(1 for mk, rlist in mix_rows.items() for a, _ in rlist if a <= hi_w)
                if cand_all >= n_spec + 3:
                    el.append(s)
            if len(el) < 5:
                f_n[wname] = dict(T_days=T_d, n_studies=len(el), status='too_few')
                continue

            # Evaluate B0, rand_up_to_T, pool_a_opt_up_to_T, catalog_a_opt_up_to_T, and same-study B4_28d
            ms = ['B0', 'rand_T', 'pool_a_opt_T', 'catalog_a_opt_T', 'B4_28d']
            mat = np.zeros((len(el), len(ms)), float)
            valid_el = []
            valid_rows = []
            for s in el:
                mix_rows, m28_rows = s_data[s]
                all_mixes = sorted(mix_rows.keys())
                m28_set = set(m28_rows.keys())
                acc = {m: [] for m in ms}
                for rep in range(20):
                    fr = fold_by_rep_study[(rep, s)]
                    loc_map = fr['_loc_map']; pred_te = fr['pred_te']; Z_te = fr['Z_te']; par_c = fr['par_cahm']
                    rgen = cc.rng_for(f'e3_front_{wname}_n{n_spec}_r{rep}_s{s}')
                    for sp in range(5):
                        perm28 = sorted(m28_set); rgen.shuffle(perm28)
                        n_ev = max(3, len(perm28) // 2)
                        ev_mixes = set(perm28[:n_ev])
                        pool_mixes = [mk for mk in all_mixes if mk not in ev_mixes]
                        cand_T = [ri for mk in pool_mixes for a, ri in mix_rows[mk] if a <= hi_w]
                        cand_28 = [m28_rows[mk][0] for mk in pool_mixes if mk in m28_rows]
                        if len(cand_T) < n_spec or len(cand_28) < min(n_spec, 3):
                            continue
                        ev_idx = np.array([ri for mk in sorted(ev_mixes) for ri in m28_rows[mk]], int)
                        ev_loc = np.array([loc_map[int(i)] for i in ev_idx], int)
                        acc['B0'].append(float(np.mean((y[ev_idx] - pred_te[ev_loc]) ** 2)))

                        # Random n_spec from cand_T
                        c_rand = np.array(rgen.choice(cand_T, size=n_spec, replace=False), int)
                        acc['rand_T'].append(eval_cahm_mse(c_rand, ev_idx, y, age, pred_te, Z_te, loc_map, par_c))

                        # A-optimal over cand_T
                        cand_arr = np.array(cand_T, int)
                        c_loc = np.array([loc_map[int(i)] for i in cand_arr], int)
                        Z_P = Z_te[c_loc]; age_P = age[cand_arr]
                        sig2_P = np.asarray(par_c['sig2'])[cc.age_nugget_group(age_P)]
                        K_PP = cc.cahm_kernel_matrix(Z_P, age_P, Z_P, age_P, par_c)

                        # Pool 28d envelope (unique pool mixes evaluated at t=28)
                        p_rep_rows = np.array([mix_rows[mk][0][1] for mk in pool_mixes], int)
                        p_rep_loc = np.array([loc_map[int(i)] for i in p_rep_rows], int)
                        K_P28_P = cc.cahm_kernel_matrix(Z_te[p_rep_loc], np.full(len(p_rep_rows), 28.0), Z_P, age_P, par_c)
                        sel_p = cc.greedy_joint_a_optimal(K_P28_P, K_PP, sig2_P, k=n_spec)
                        acc['pool_a_opt_T'].append(eval_cahm_mse(cand_arr[sel_p], ev_idx, y, age, pred_te, Z_te, loc_map, par_c))

                        K_E_P = cc.cahm_kernel_matrix(Z_te[ev_loc], np.full(len(ev_idx), 28.0), Z_P, age_P, par_c)
                        sel_c = cc.greedy_joint_a_optimal(K_E_P, K_PP, sig2_P, k=n_spec)
                        acc['catalog_a_opt_T'].append(eval_cahm_mse(cand_arr[sel_c], ev_idx, y, age, pred_te, Z_te, loc_map, par_c))

                        k28 = min(n_spec, len(cand_28))
                        c28 = np.array(rgen.choice(cand_28, size=k28, replace=False), int)
                        acc['B4_28d'].append(eval_cahm_mse(c28, ev_idx, y, age, pred_te, Z_te, loc_map, par_c))
                if len(acc['B0']) >= 20:
                    valid_el.append(s)
                    valid_rows.append([float(np.mean(acc[m])) for m in ms])
            if valid_el:
                vmat = np.array(valid_rows, float)
                sm = summarize_design_mat(valid_el, vmat, ms, key_prefix=f'e3_front_{wname}_n{n_spec}',
                                          ref_method='rand_T', B=2000)
                # Compute fraction of 28d gain captured by deadline T: (B0 - M) / (B0 - B4_28d)
                b0m = sm['methods']['B0']['study_equal_MSE']
                b4m = sm['methods']['B4_28d']['study_equal_MSE']
                denom = max(b0m - b4m, 1e-8)
                sm['T_days'] = T_d
                sm['frac_of_28d_gain_captured'] = {
                    m: float((b0m - sm['methods'][m]['study_equal_MSE']) / denom)
                    for m in ('rand_T', 'pool_a_opt_T', 'catalog_a_opt_T')
                }
                f_n[wname] = sm
        frontier[f'n{n_spec}'] = f_n
    return frontier

def main():
    t0 = time.time()
    prereg_sha = cc.check_prereg_lock()
    with (cc.RES_DIR / 'cache_outer_20x5.pkl').open('rb') as f:
        cache = pickle.load(f)
    assert cache['prereg_sha256'] == prereg_sha

    d = cc.load_harmonized_v11(dedup_uci=True)
    m_b = (d['ds'] == 'BCCD')
    y = d['y'][m_b]; age = d['age'][m_b]; g = d['g'][m_b]; mix_d1 = d['mix_d1'][m_b]

    fold_by_rep_study = {}
    for fr in cache['folds']:
        fr['_loc_map'] = {int(gi): lp for lp, gi in enumerate(fr['te_idx'])}
        for s in fr['te_studies']:
            fold_by_rep_study[(fr['rep'], s)] = fr

    print('Running E3(A): T=7d {3d, 7d, 28d} Identifiability & Joint Design (n=3, 6)...', flush=True)
    cohort_3_7 = run_cohort_design('T7_3d7d', ('3d', '7d'), 7.0, (3, 6), y, age, g, mix_d1, fold_by_rep_study)

    print('Running E3(B): T=3d {1d, 3d, 28d} Identifiability Test (n=3, 6)...', flush=True)
    cohort_1_3 = run_cohort_design('T3_1d3d', ('1d', '3d'), 3.0, (3, 6), y, age, g, mix_d1, fold_by_rep_study)

    print('Running E3(C): Full Time-Accuracy Frontier (T in {1,3,7,14,28}d, n=3, 6)...', flush=True)
    frontier = run_time_accuracy_frontier(y, age, g, mix_d1, fold_by_rep_study)

    out = dict(
        timestamp_utc=cc.utc_now(),
        prereg_sha256=prereg_sha,
        pythonhashseed=os.environ.get('PYTHONHASHSEED', 'unset'),
        runtime_sec=round(time.time() - t0, 2),
        cohort_T7_3d_7d_28d=cohort_3_7,
        cohort_T3_1d_3d_28d=cohort_1_3,
        time_accuracy_frontier=frontier,
    )
    (cc.RES_DIR / 'e3_joint_design.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    print('=== E3 COMPLETED in', out['runtime_sec'], 's ===', flush=True)
    for nkey in ('n3', 'n6'):
        if 'methods' in cohort_3_7.get(nkey, {}):
            print(f'T7_3d7d {nkey} (S={cohort_3_7[nkey]["n_studies"]}):', flush=True)
            for m, v in cohort_3_7[nkey]['methods'].items():
                print(f'  {m:22s}: MSE={v["study_equal_MSE"]:6.2f} (vsB0={v["rel_reduction_vs_B0_pct"]:+5.1f}%)', flush=True)
            print('  A-opt alloc:', cohort_3_7[nkey]['a_optimal_allocation'], flush=True)

if __name__ == '__main__':
    main()
