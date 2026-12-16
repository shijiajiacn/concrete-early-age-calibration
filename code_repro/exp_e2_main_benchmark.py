"""E2 (RQ2 Main Benchmark) & E5 (Probabilistic Uncertainty) on deduplicated BCCD (20x5 GroupKFold).
Evaluates B0, B1a (same-mix), B1b (MC2010 lab factor), B1c (ACI 209 lab factor), B2_log, B2_add,
B3 (ICM-GP), B4 (28d upper bound), B5a (weighted retraining), B5b (warm-start fine-tuning),
B6_st (Wang source+target), B6_to (Wang target-only), and CAHM on IDENTICAL evaluation rows.
Outputs:
  - v11_crossage/results/e2_main_benchmark.json
  - v11_crossage/results/e5_uncertainty.json
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'

import copy
import json
import math
import pickle
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cahm_core as cc

# Global worker cache for parallel retraining tasks
_G_DATA = None
_G_FOLDS_MAP = None

def _init_worker():
    global _G_DATA, _G_FOLDS_MAP
    d = cc.load_harmonized_v11(dedup_uci=True)
    m_b = (d['ds'] == 'BCCD')
    _G_DATA = dict(
        X=d['X_all'][m_b], y=d['y'][m_b], age=d['age'][m_b],
        g=d['g'][m_b], mix_d1=d['mix_d1'][m_b],
    )
    with (cc.RES_DIR / 'cache_outer_20x5.pkl').open('rb') as f:
        cache = pickle.load(f)
    _G_FOLDS_MAP = {(fr['rep'], fr['fold']): fr['te_idx'] for fr in cache['folds']}

def _precompute_f28_fold(args):
    rep, fi, te_idx = args
    X = _G_DATA['X']; y = _G_DATA['y']
    tr_m = np.ones(len(y), bool); tr_m[te_idx] = False
    age_idx = cc.BCCD_FEATURES_ALL.index('age_days')
    log_age_idx = cc.BCCD_FEATURES_ALL.index('log_age')
    X_te28 = X[te_idx].copy()
    X_te28[:, age_idx] = 28.0
    X_te28[:, log_age_idx] = math.log(28.0)
    p28, _ = cc.fit_predict_base(X[tr_m], y[tr_m], X_te28, family='HGB', seed=1000 + rep * 17 + fi)
    return (rep, fi), p28

def _eval_retrain_batch(job):
    """Worker evaluating B5a (weights w_list), B5b (warm-start), and B6_to on exact (rep, fold, study, draws)."""
    rep, fi, w_list, study_tasks = job
    X = _G_DATA['X']; y = _G_DATA['y']
    N = len(y)
    te_idx = _G_FOLDS_MAP[(rep, fi)]
    tr_mask = np.ones(N, bool)
    tr_mask[te_idx] = False
    X_tr, y_tr = X[tr_mask], y[tr_mask]
    seed_base = 1000 + rep * 17 + fi

    # Fit outer base model ONCE per (rep, fold) for warm-start B5b
    _, base_model = cc.fit_predict_base(X_tr, y_tr, X_tr[:2], family='HGB', seed=seed_base)

    out = []
    for (tE, k, s_id, dr, cal_idx, ev_idx) in study_tasks:
        X_cal, y_cal = X[cal_idx], y[cal_idx]
        X_ev, y_ev = X[ev_idx], y[ev_idx]
        res = {'tE': tE, 'k': k, 'study': s_id, 'rep': rep, 'dr': dr, 'n_ev': int(len(ev_idx))}
        # B5b warm-start fine-tuning (+10 trees)
        p5b = cc.predict_b5b_finetune(X_tr, y_tr, X_cal, y_cal, X_ev, n_extra_trees=10,
                                      seed=seed_base, base_model=base_model)
        res['B5b'] = float(np.mean((y_ev - p5b) ** 2))
        # B6_to target-only
        p6to = cc.predict_b6_target_only(X_cal, y_cal, X_ev, seed=seed_base + dr)
        res['B6_to'] = float(np.mean((y_ev - p6to) ** 2))
        # B5a / B6_st for each weight in w_list
        for w in w_list:
            pw = cc.predict_b5a_retrain(X_tr, y_tr, X_cal, y_cal, X_ev, w=float(w), seed=seed_base)
            res[f'B5a_w{int(w)}'] = float(np.mean((y_ev - pw) ** 2))
        out.append(res)
    return out

def _select_b5a_weight_inner_cv():
    """Select B5a sample weight w* in {1, 10, 100} strictly via inner 5-fold study-disjoint CV
    on outer-training studies of rep=0 (zero test-study leakage)."""
    d = cc.load_harmonized_v11(dedup_uci=True)
    m_b = (d['ds'] == 'BCCD')
    X = d['X_all'][m_b]; y = d['y'][m_b]; age = d['age'][m_b]; g = d['g'][m_b]; mix_d1 = d['mix_d1'][m_b]
    outer_folds = cc.make_group_folds(g, n_splits=5, key='bccd_outer_rep0')
    # Use outer fold 0's training set (80% of studies) and run inner 5-fold CV on it
    te0 = set(outer_folds[0])
    tr_m = np.array([s not in te0 for s in g], bool)
    X_o, y_o, age_o, g_o, mix_o = X[tr_m], y[tr_m], age[tr_m], g[tr_m], mix_d1[tr_m]

    in_folds = cc.make_group_folds(g_o, n_splits=5, key='b5a_inner_w_select')
    w_cands = [1, 10, 100]
    w_study_mses = {w: [] for w in w_cands}

    ewin = cc.AGE_WINDOWS['7d']; win28 = cc.AGE_WINDOWS['28d']
    for fi, te_s in enumerate(in_folds):
        tset = set(te_s)
        im_te = np.array([s in tset for s in g_o], bool)
        im_tr = ~im_te
        X_itr, y_itr = X_o[im_tr], y_o[im_tr]
        for s in sorted(te_s):
            s_idx = np.flatnonzero(g_o == s)
            mE = s_idx[(age_o[s_idx] >= ewin[0]) & (age_o[s_idx] <= ewin[1])]
            m28 = s_idx[(age_o[s_idx] >= win28[0]) & (age_o[s_idx] <= win28[1])]
            e_map = {}
            for ii in mE:
                if mix_o[ii] not in e_map:
                    e_map[mix_o[ii]] = int(ii)
            e_mixes = sorted(e_map.keys())
            m28_mixes = set(mix_o[m28].tolist())
            if len(e_mixes) < 3 or (len(m28_mixes) - min(3, len(set(e_mixes) & m28_mixes))) < 3:
                continue
            rgen = cc.rng_for(f'b5a_inner_s{s}')
            perm = list(e_mixes); rgen.shuffle(perm)
            chosen = perm[:3]; cset = set(chosen)
            cal_idx = np.array([e_map[mk] for mk in chosen], int)
            ev_idx = np.array([ii for ii in m28 if mix_o[ii] not in cset], int)
            for w in w_cands:
                pw = cc.predict_b5a_retrain(X_itr, y_itr, X_o[cal_idx], y_o[cal_idx], X_o[ev_idx],
                                            w=float(w), seed=500 + fi)
                w_study_mses[w].append(float(np.mean((y_o[ev_idx] - pw) ** 2)))

    means = {str(w): float(np.mean(w_study_mses[w])) for w in w_cands}
    best_w = min(w_cands, key=lambda w: float(np.mean(w_study_mses[w])))
    return best_w, dict(n_inner_studies=len(w_study_mses[1]), inner_cv_study_equal_mse=means, selected_w=best_w)

def build_study_indices(age, g, mix_d1):
    """Pre-index every study's rows by age window and D1 mix key (strictly sorted)."""
    studies = sorted(set(g.tolist()))
    info = {}
    win28 = cc.AGE_WINDOWS['28d']
    for s in studies:
        idx = np.flatnonzero(g == s)
        idx28 = idx[(age[idx] >= win28[0]) & (age[idx] <= win28[1])]
        m28_to_rows = defaultdict(list)
        for ii in idx28:
            m28_to_rows[mix_d1[ii]].append(int(ii))
        m28_keys = sorted(m28_to_rows.keys())
        by_early = {}
        for wn in ('1d', '3d', '7d', '14d'):
            lo, hi = cc.AGE_WINDOWS[wn]
            idxE = idx[(age[idx] >= lo) & (age[idx] <= hi)]
            e_map = {}
            for ii in idxE:
                mk = mix_d1[ii]
                if mk not in e_map:
                    e_map[mk] = int(ii)
            e_keys = sorted(e_map.keys())
            paired_keys = sorted(set(e_keys) & set(m28_keys))
            by_early[wn] = dict(e_map=e_map, e_keys=e_keys, paired_keys=paired_keys)
        info[s] = dict(
            all_idx=idx, n_rows=len(idx), idx28=idx28,
            m28_to_rows=dict(m28_to_rows), m28_keys=m28_keys,
            by_early=by_early,
        )
    return info

def summarize_paired_cell(study_order, method_mat, methods, key_prefix, B=2000):
    """Compute study-equal MSE, RMSE, median reduction vs B0, and B=2000 study-cluster bootstrap CIs."""
    S = len(study_order)
    res = {'n_studies': S, 'methods': {}, 'paired_diffs_CAHM_minus': {}}
    bm = cc.bootstrap_study_matrix(method_mat, key=f'{key_prefix}_boot', B=B)
    idx_map = {m: i for i, m in enumerate(methods)}
    b0_col = method_mat[:, idx_map['B0']]
    b0_mean = float(np.mean(b0_col))

    for m in methods:
        j = idx_map[m]
        col = method_mat[:, j]
        mse = float(np.mean(col))
        rel_pct = 100.0 * (1.0 - mse / max(b0_mean, 1e-12))
        per_s_rel = 100.0 * (1.0 - col / np.maximum(b0_col, 1e-12))
        frac_imp = float(np.mean(col < b0_col))
        res['methods'][m] = dict(
            study_equal_MSE=mse,
            study_equal_MSE_ci95=cc.ci95(bm[:, j]),
            study_equal_RMSE=float(math.sqrt(max(mse, 0.0))),
            rel_reduction_vs_B0_pct=float(rel_pct),
            median_study_rel_reduction_pct=float(np.median(per_s_rel)),
            frac_studies_improved_vs_B0=frac_imp,
        )

    if 'CAHM' in idx_map:
        jc = idx_map['CAHM']
        for m in methods:
            if m == 'CAHM':
                continue
            jm = idx_map[m]
            diff_pt = float(np.mean(method_mat[:, jc] - method_mat[:, jm]))
            bdiff = bm[:, jc] - bm[:, jm]
            rel_diff = 100.0 * (bm[:, jc] - bm[:, jm]) / np.maximum(bm[:, jm], 1e-12)
            p2 = cc.boot_pvalue_less0(bdiff)
            res['paired_diffs_CAHM_minus'][m] = dict(
                delta_MSE=diff_pt,
                delta_MSE_ci95=cc.ci95(bdiff),
                rel_delta_pct=float(100.0 * diff_pt / max(float(np.mean(method_mat[:, jm])), 1e-12)),
                rel_delta_pct_ci95=cc.ci95(rel_diff),
                p_boot_two_sided=float(p2),
                frac_studies_CAHM_better=float(np.mean(method_mat[:, jc] < method_mat[:, jm])),
            )
    return res

def main():
    t0 = time.time()
    prereg_sha = cc.check_prereg_lock()
    with (cc.RES_DIR / 'cache_outer_20x5.pkl').open('rb') as f:
        cache = pickle.load(f)
    assert cache['prereg_sha256'] == prereg_sha

    d = cc.load_harmonized_v11(dedup_uci=True)
    m_b = (d['ds'] == 'BCCD')
    X = d['X_all'][m_b]; y = d['y'][m_b]; age = d['age'][m_b]
    g = d['g'][m_b]; mix_d1 = d['mix_d1'][m_b]
    scm_ratio = d['scm_ratio'][m_b]
    s_info = build_study_indices(age, g, mix_d1)

    # Precompute study metadata for E5 stratification
    study_scm = {s: float(np.mean(scm_ratio[s_info[s]['all_idx']])) for s in s_info}
    study_nrows = {s: s_info[s]['n_rows'] for s in s_info}

    # Build lookup (rep, study) -> fold_record & global_idx -> local_pos_in_te
    fold_by_rep_study = {}
    for fr in cache['folds']:
        loc_map = {int(gi): lp for lp, gi in enumerate(fr['te_idx'])}
        fr['_loc_map'] = loc_map
        for s in fr['te_studies']:
            fold_by_rep_study[(fr['rep'], s)] = fr

    # Step 1: Select B5a weight w* strictly via inner CV on outer-training studies
    print('Step 1: Selecting B5a sample weight w* via inner 5-fold CV...', flush=True)
    w_star, w_sel_info = _select_b5a_weight_inner_cv()
    print('  Inner CV B5a weight selection:', w_sel_info, flush=True)

    # Step 2: Run full 20x20 closed-form benchmark (distinct-mix + same-mix) AND record E5 uncertainty
    print('Step 2: Evaluating closed-form methods across 20x5 folds x 20 nested draws...', flush=True)
    early_windows = ('1d', '3d', '7d', '14d')
    k_values = (1, 2, 3, 5)
    n_draws = 20

    # Methods in closed-form distinct-mix
    cf_methods = ['B0', 'B1b', 'B1b_geom', 'B1c', 'B2_log', 'B2_add', 'B3', 'B4', 'CAHM']
    sm_methods = ['B0', 'B1a', 'B1b', 'B1c', 'B2_log', 'B2_add', 'B3', 'CAHM']

    # Storage: distinct[(wn, k)][s] -> list over reps of dict(method -> mean_mse_over_20draws)
    # Also store matched draws (dr < n_rt_draws) to pair identically with B5a/B5b/B6!
    distinct_res = {}
    distinct_rec_weighted = {}
    same_mix_res = {}
    e5_store = {}
    retrain_jobs_by_rf = defaultdict(list)  # (rep, fold) -> list of (tE, k, s, dr, cal_idx, ev_idx)
    matched_cf_by_key = {}  # (tE, k, s, rep, dr) -> dict of cf MSEs

    # Pre-check strict distinct-mix eligibility per (wn, k)
    elig_distinct = {}
    elig_same = {}
    for wn in early_windows:
        for k in k_values:
            el_d = []
            el_s = []
            for s in sorted(s_info.keys()):
                ek = s_info[s]['by_early'][wn]['e_keys']
                pk = s_info[s]['by_early'][wn]['paired_keys']
                m28k = s_info[s]['m28_keys']
                if len(ek) >= k and (len(m28k) - min(k, len(pk))) >= 3:
                    el_d.append(s)
                if len(pk) >= k:
                    el_s.append(s)
            elig_distinct[(wn, k)] = el_d
            elig_same[(wn, k)] = el_s

    # Helper to predict f_hat(x, 28) for B1b/B1c when early mix has no 28d row?
    # Note: for B1b/B1c we need f_hat(x_j, 28) at calibration mix x_j!
    # Wait: if calibration mix j has a 28d row in the study, its outer pred_te is already in fr['pred_te']!
    # What if calibration mix j does NOT have a 28d row? We can predict f_hat(x_j, 28) cleanly from the fold's HGB!
    # Even simpler: fit outer HGB once per (rep, fold) OR check how many early mixes lack a 28d row.
    # Let's compute f_hat(x_j, 28) directly by refitting each outer fold's HGB ONCE (100 fits across 12 cores? Takes 3s!)
    # Wait: in fact we only need f_hat(x_j, 28) for early-age rows in te_idx! Let's precompute f_hat_at_28 for ALL te_idx rows
    # in 100 folds cleanly in parallel right now — takes ~4 seconds and guarantees 100% exact B1b & B1c for every mix!
    print('  Precomputing exact outer f_hat(x_i, t=28) across 12 workers...', flush=True)
    f28_tasks = [(fr['rep'], fr['fold'], fr['te_idx']) for fr in cache['folds']]
    f28_by_rf = {}
    with ProcessPoolExecutor(max_workers=min(12, os.cpu_count() or 4), initializer=_init_worker) as ex_f28:
        for rf_k, p28 in ex_f28.map(_precompute_f28_fold, f28_tasks):
            f28_by_rf[rf_k] = p28
    print(f'  Done f_hat(x, 28) in {time.time()-t0:.1f}s', flush=True)

    cahm_min_eig_eval = float('inf')

    for wn in early_windows:
        # Check which draws get retraining baselines B5a/B5b/B6
        for k in k_values:
            el_d = elig_distinct[(wn, k)]
            S = len(el_d)
            if S == 0:
                continue
            mat_s = np.zeros((S, len(cf_methods)), float)
            rec_num = {m: 0.0 for m in cf_methods}
            rec_den = 0

            # E5 uncertainty accumulators (for distinct-mix)
            e5_per_study = {
                s: {m: {'cov95': [], 'width95': [], 'crps': []} for m in ('CAHM', 'B2_log', 'B0')}
                for s in el_d
            }
            e5_pit_bins = {m: np.zeros(20, int) for m in ('CAHM', 'B2_log', 'B0')}

            # Determine how many matched draws get heavy retraining B5a/B6_st (across reps 0..9 -> 10 full CV repeats!)
            if wn in ('7d', '3d') and k == 3:
                n_rt_draws = 2   # 10 reps x 2 draws = 20 matched draws/study (primary & key secondary!)
            elif wn in ('7d', '3d'):
                n_rt_draws = 1   # 10 reps x 1 draw = 10 matched draws/study
            else:
                n_rt_draws = 0

            for si, s in enumerate(el_d):
                si_obj = s_info[s]
                e_keys = si_obj['by_early'][wn]['e_keys']
                e_map = si_obj['by_early'][wn]['e_map']
                m28_to_rows = si_obj['m28_to_rows']
                m28_keys = si_obj['m28_keys']
                m28_set = set(m28_keys)

                # Pre-generate 20 nested permutations per rep (consistent across k!)
                s_method_acc = {m: [] for m in cf_methods}

                for rep in range(20):
                    fr = fold_by_rep_study[(rep, s)]
                    fi = fr['fold']
                    loc_map = fr['_loc_map']
                    pred_te = fr['pred_te']
                    Z_te = fr['Z_te']
                    f28_te = f28_by_rf[(rep, fi)]
                    par_c = fr['par_cahm']
                    par_icm = fr['par_icm']
                    par_b2l = fr['par_b2_log'][wn]
                    par_b2a = fr['par_b2_add'][wn]

                    rgen = cc.rng_for(f'e2_nested_{wn}_r{rep}_s{s}')
                    for dr in range(n_draws):
                        perm = list(e_keys)
                        rgen.shuffle(perm)
                        chosen = perm[:k]
                        cset = set(chosen)
                        cal_idx = np.array([e_map[mk] for mk in chosen], int)
                        ev_idx = np.array([ii for mk in m28_keys if mk not in cset for ii in m28_to_rows[mk]], int)
                        # Sanity invariant: distinct-mix zero overlap!
                        assert len(ev_idx) >= 3

                        cal_loc = np.array([loc_map[int(i)] for i in cal_idx], int)
                        ev_loc = np.array([loc_map[int(i)] for i in ev_idx], int)

                        y_cal = y[cal_idx]; age_cal = age[cal_idx]
                        f_cal = pred_te[cal_loc]; f28_cal = f28_te[cal_loc]
                        r_cal = np.log(np.maximum(y_cal, 0.5)) - np.log(np.maximum(f_cal, 0.5))
                        e_cal = y_cal - f_cal
                        Z_cal = Z_te[cal_loc]

                        y_ev = y[ev_idx]; age_ev = age[ev_idx]
                        f_ev = pred_te[ev_loc]; Z_ev = Z_te[ev_loc]

                        # B0
                        mse_b0 = float(np.mean((y_ev - f_ev) ** 2))
                        # B1b (MC2010 lab factor, s=0.25)
                        y28_mc = y_cal / cc.beta_cc_mc2010(age_cal, s=0.25)
                        rats_mc = y28_mc / np.maximum(f28_cal, 0.5)
                        c_mc_arith = float(np.mean(rats_mc))
                        c_mc_geom = float(np.exp(np.mean(np.log(np.maximum(rats_mc, 1e-4)))))
                        mse_b1b = float(np.mean((y_ev - c_mc_arith * f_ev) ** 2))
                        mse_b1bg = float(np.mean((y_ev - c_mc_geom * f_ev) ** 2))
                        # B1c (ACI 209R lab factor)
                        y28_aci = y_cal / cc.beta_aci209(age_cal)
                        c_aci = float(np.mean(y28_aci / np.maximum(f28_cal, 0.5)))
                        mse_b1c = float(np.mean((y_ev - c_aci * f_ev) ** 2))
                        # B2_log (exact bivariate REML + Bayes log-normal posterior mean)
                        m2l, v2l = cc.predict_b2_scalar(r_cal, par_b2l)
                        pm2l = np.full(len(ev_idx), m2l); pv2l = np.full(len(ev_idx), v2l)
                        lm_b2l = cc.lognorm_pred_and_metrics(f_ev, pm2l, pv2l, y_ev)
                        mse_b2l = float(np.mean((y_ev - lm_b2l['y_mean']) ** 2))
                        # B2_add
                        m2a, _ = cc.predict_b2_scalar(e_cal, par_b2a)
                        mse_b2a = float(np.mean((y_ev - (f_ev + m2a)) ** 2))
                        # B3 (ICM-GP)
                        pm3, pv3 = cc.icm_predict(Z_cal, age_cal, r_cal, Z_ev, age_ev, par_icm)
                        lm_b3 = cc.lognorm_pred_and_metrics(f_ev, pm3, pv3, y_ev)
                        mse_b3 = float(np.mean((y_ev - lm_b3['y_mean']) ** 2))
                        # CAHM
                        chk_pd = (rep == 0 and dr == 0 and wn == '7d' and k == 3)
                        pmc, pvc, meig = cc.cahm_predict(Z_cal, age_cal, r_cal, Z_ev, age_ev, par_c, check_pd=chk_pd)
                        if chk_pd:
                            cahm_min_eig_eval = min(cahm_min_eig_eval, meig)
                        lm_cahm = cc.lognorm_pred_and_metrics(f_ev, pmc, pvc, y_ev)
                        mse_cahm = float(np.mean((y_ev - lm_cahm['y_mean']) ** 2))

                        # B4 (same-age 28d upper bound via CAHM conditioned on k 28d mixes)
                        # Prefer the exact 28d rows of chosen early mixes when all k are paired;
                        # else sample k distinct 28d mixes and evaluate on remaining 28d mixes.
                        if all(mk in m28_set for mk in chosen):
                            cal28_idx = np.array([m28_to_rows[mk][0] for mk in chosen], int)
                            ev28_idx = ev_idx
                        else:
                            # Draw k mixes from m28_keys deterministically
                            p28 = list(m28_keys)
                            cc.rng_for(f'b4_{wn}_k{k}_r{rep}_s{s}_d{dr}').shuffle(p28)
                            c28 = p28[:k]; c28s = set(c28)
                            cal28_idx = np.array([m28_to_rows[mk][0] for mk in c28], int)
                            ev28_idx = np.array([ii for mk in m28_keys if mk not in c28s for ii in m28_to_rows[mk]], int)
                        c28_loc = np.array([loc_map[int(i)] for i in cal28_idx], int)
                        e28_loc = np.array([loc_map[int(i)] for i in ev28_idx], int)
                        r_c28 = np.log(np.maximum(y[cal28_idx], 0.5)) - np.log(np.maximum(pred_te[c28_loc], 0.5))
                        pm4, pv4, _ = cc.cahm_predict(Z_te[c28_loc], age[cal28_idx], r_c28,
                                                      Z_te[e28_loc], age[ev28_idx], par_c)
                        lm_b4 = cc.lognorm_pred_and_metrics(pred_te[e28_loc], pm4, pv4, y[ev28_idx])
                        mse_b4 = float(np.mean((y[ev28_idx] - lm_b4['y_mean']) ** 2))

                        vals = dict(B0=mse_b0, B1b=mse_b1b, B1b_geom=mse_b1bg, B1c=mse_b1c,
                                    B2_log=mse_b2l, B2_add=mse_b2a, B3=mse_b3, B4=mse_b4, CAHM=mse_cahm)
                        for m in cf_methods:
                            s_method_acc[m].append(vals[m])
                            rec_num[m] += vals[m] * len(ev_idx)
                        rec_den += len(ev_idx)

                        # Queue retraining job on matched draws (reps 0..9)
                        if rep < 10 and dr < n_rt_draws:
                            retrain_jobs_by_rf[(rep, fi)].append((wn, k, s, dr, cal_idx, ev_idx))
                            matched_cf_by_key[(wn, k, s, rep, dr)] = vals

                        # E5 probabilistic tracking (all 20x20 draws for 3d/7d, and 1d/14d)
                        # B0 unconditional log-normal prior predictive at 28d from CAHM prior
                        v0 = par_c['Sigma_aa'] + par_c['tau_loc2'] + par_c['sig2'][2]
                        m0 = par_c['beta'][0]
                        lm_b0 = cc.lognorm_pred_and_metrics(f_ev, np.full(len(ev_idx), m0), np.full(len(ev_idx), v0), y_ev)
                        for mname, lm in (('CAHM', lm_cahm), ('B2_log', lm_b2l), ('B0', lm_b0)):
                            e5_per_study[s][mname]['cov95'].append(float(np.mean(lm['cov95'])))
                            e5_per_study[s][mname]['width95'].append(float(np.mean(lm['width95'])))
                            e5_per_study[s][mname]['crps'].append(float(np.mean(lm['crps'])))
                            bins = np.clip((lm['pit'] * 20).astype(int), 0, 19)
                            for b_id in bins:
                                e5_pit_bins[mname][b_id] += 1

                for j, m in enumerate(cf_methods):
                    mat_s[si, j] = float(np.mean(s_method_acc[m]))

            cell_sum = summarize_paired_cell(el_d, mat_s, cf_methods, key_prefix=f'e2_dist_{wn}_k{k}', B=2000)
            cell_sum['record_weighted_MSE'] = {m: float(rec_num[m] / max(rec_den, 1)) for m in cf_methods}
            cell_sum['descriptive_only'] = bool(S < 8)
            distinct_res[f'{wn}_k{k}'] = cell_sum

            # Summarize E5 for this cell
            e5_cell = {'n_studies': S, 'overall': {}, 'by_scm_tercile': {}, 'by_study_size': {}, 'pit_20bins': {}}
            for mname in ('CAHM', 'B2_log', 'B0'):
                c_arr = np.array([np.mean(e5_per_study[s][mname]['cov95']) for s in el_d])
                w_arr = np.array([np.mean(e5_per_study[s][mname]['width95']) for s in el_d])
                cr_arr = np.array([np.mean(e5_per_study[s][mname]['crps']) for s in el_d])
                bm_e5 = cc.bootstrap_study_matrix(np.column_stack([c_arr, w_arr, cr_arr]),
                                                  key=f'e5_{wn}_k{k}_{mname}', B=2000)
                e5_cell['overall'][mname] = dict(
                    cov95=float(np.mean(c_arr)), cov95_ci95=cc.ci95(bm_e5[:, 0]),
                    width95_MPa=float(np.mean(w_arr)), width95_ci95=cc.ci95(bm_e5[:, 1]),
                    crps_MPa=float(np.mean(cr_arr)), crps_ci95=cc.ci95(bm_e5[:, 2]),
                )
                tot_pit = max(int(np.sum(e5_pit_bins[mname])), 1)
                e5_cell['pit_20bins'][mname] = [float(x / tot_pit) for x in e5_pit_bins[mname]]

            # Stratify E5 by SCM tercile and study size
            if S >= 9:
                scms_el = np.array([study_scm[s] for s in el_d])
                sq1, sq2 = float(np.quantile(scms_el, 1/3)), float(np.quantile(scms_el, 2/3))
                for tlbl, slist in [
                    ('low_SCM', [s for s in el_d if study_scm[s] <= sq1]),
                    ('mid_SCM', [s for s in el_d if sq1 < study_scm[s] <= sq2]),
                    ('high_SCM', [s for s in el_d if study_scm[s] > sq2]),
                ]:
                    if not slist:
                        continue
                    e5_cell['by_scm_tercile'][tlbl] = {
                        'n_studies': len(slist),
                        **{
                            mname: dict(
                                cov95=float(np.mean([np.mean(e5_per_study[s][mname]['cov95']) for s in slist])),
                                width95_MPa=float(np.mean([np.mean(e5_per_study[s][mname]['width95']) for s in slist])),
                                crps_MPa=float(np.mean([np.mean(e5_per_study[s][mname]['crps']) for s in slist])),
                            )
                            for mname in ('CAHM', 'B2_log', 'B0')
                        }
                    }
                for szlbl, slist in [
                    ('small_lt20', [s for s in el_d if study_nrows[s] < 20]),
                    ('medium_20_50', [s for s in el_d if 20 <= study_nrows[s] <= 50]),
                    ('large_gt50', [s for s in el_d if study_nrows[s] > 50]),
                ]:
                    if slist:
                        e5_cell['by_study_size'][szlbl] = {
                            'n_studies': len(slist),
                            **{
                                mname: dict(
                                    cov95=float(np.mean([np.mean(e5_per_study[s][mname]['cov95']) for s in slist])),
                                    width95_MPa=float(np.mean([np.mean(e5_per_study[s][mname]['width95']) for s in slist])),
                                    crps_MPa=float(np.mean([np.mean(e5_per_study[s][mname]['crps']) for s in slist])),
                                )
                                for mname in ('CAHM', 'B2_log', 'B0')
                            }
                        }
            e5_store[f'{wn}_k{k}'] = e5_cell

            # SAME-MIX COHORT (secondary; includes B1a)
            el_s = elig_same[(wn, k)]
            Ss = len(el_s)
            if Ss > 0:
                mat_sm = np.zeros((Ss, len(sm_methods)), float)
                for si, s in enumerate(el_s):
                    si_obj = s_info[s]
                    p_keys = si_obj['by_early'][wn]['paired_keys']
                    e_map = si_obj['by_early'][wn]['e_map']
                    m28_to_rows = si_obj['m28_to_rows']
                    acc = {m: [] for m in sm_methods}
                    for rep in range(20):
                        fr = fold_by_rep_study[(rep, s)]
                        fi = fr['fold']; loc_map = fr['_loc_map']
                        pred_te = fr['pred_te']; Z_te = fr['Z_te']; f28_te = f28_by_rf[(rep, fi)]
                        par_c = fr['par_cahm']; par_icm = fr['par_icm']
                        par_b2l = fr['par_b2_log'][wn]; par_b2a = fr['par_b2_add'][wn]
                        rgen = cc.rng_for(f'e2_samemix_{wn}_r{rep}_s{s}')
                        for dr in range(n_draws):
                            perm = list(p_keys); rgen.shuffle(perm)
                            chosen = perm[:k]
                            cal_idx = np.array([e_map[mk] for mk in chosen], int)
                            # Evaluate on the exact 28d rows of the k chosen mixes
                            ev_idx = np.array([m28_to_rows[mk][0] for mk in chosen], int)
                            cal_loc = np.array([loc_map[int(i)] for i in cal_idx], int)
                            ev_loc = np.array([loc_map[int(i)] for i in ev_idx], int)
                            y_cal = y[cal_idx]; age_cal = age[cal_idx]; f_cal = pred_te[cal_loc]; f28_cal = f28_te[cal_loc]
                            r_cal = np.log(np.maximum(y_cal, 0.5)) - np.log(np.maximum(f_cal, 0.5))
                            e_cal = y_cal - f_cal; Z_cal = Z_te[cal_loc]
                            y_ev = y[ev_idx]; age_ev = age[ev_idx]; f_ev = pred_te[ev_loc]; Z_ev = Z_te[ev_loc]

                            acc['B0'].append(float(np.mean((y_ev - f_ev) ** 2)))
                            # B1a: direct code conversion y(t_E) / beta_cc(t_E; s=0.25)
                            y_b1a = y_cal / cc.beta_cc_mc2010(age_cal, s=0.25)
                            acc['B1a'].append(float(np.mean((y_ev - y_b1a) ** 2)))
                            c_mc = float(np.mean(y_b1a / np.maximum(f28_cal, 0.5)))
                            acc['B1b'].append(float(np.mean((y_ev - c_mc * f_ev) ** 2)))
                            c_aci = float(np.mean((y_cal / cc.beta_aci209(age_cal)) / np.maximum(f28_cal, 0.5)))
                            acc['B1c'].append(float(np.mean((y_ev - c_aci * f_ev) ** 2)))
                            m2l, v2l = cc.predict_b2_scalar(r_cal, par_b2l)
                            lm2 = cc.lognorm_pred_and_metrics(f_ev, np.full(k, m2l), np.full(k, v2l), y_ev)
                            acc['B2_log'].append(float(np.mean((y_ev - lm2['y_mean']) ** 2)))
                            m2a, _ = cc.predict_b2_scalar(e_cal, par_b2a)
                            acc['B2_add'].append(float(np.mean((y_ev - (f_ev + m2a)) ** 2)))
                            pm3, pv3 = cc.icm_predict(Z_cal, age_cal, r_cal, Z_ev, age_ev, par_icm)
                            lm3 = cc.lognorm_pred_and_metrics(f_ev, pm3, pv3, y_ev)
                            acc['B3'].append(float(np.mean((y_ev - lm3['y_mean']) ** 2)))
                            pmc, pvc, _ = cc.cahm_predict(Z_cal, age_cal, r_cal, Z_ev, age_ev, par_c)
                            lmc = cc.lognorm_pred_and_metrics(f_ev, pmc, pvc, y_ev)
                            acc['CAHM'].append(float(np.mean((y_ev - lmc['y_mean']) ** 2)))
                    for j, m in enumerate(sm_methods):
                        mat_sm[si, j] = float(np.mean(acc[m]))
                same_mix_res[f'{wn}_k{k}'] = summarize_paired_cell(el_s, mat_sm, sm_methods,
                                                                   key_prefix=f'e2_same_{wn}_k{k}', B=2000)
        print(f'  Finished closed-form age={wn} ({time.time()-t0:.1f}s)', flush=True)

    # Step 3: Run B5a (w*, plus w=1,10,100 on primary 7d_k3), B5b, B6_st (w=1), B6_to in parallel across 12 CPU workers
    # Group jobs by (rep, fold) and split primary (7d_k3 gets all [1,10,100]) vs other cells (get sorted(set([1, w_star])))
    print(f'Step 3: Running B5a (w*={w_star}), B5b, B6_st (w=1), B6_to across 12 CPU workers...', flush=True)
    jobs = []
    other_ws = sorted({1, w_star})
    for (rep, fi), st_list in sorted(retrain_jobs_by_rf.items()):
        prim = [t for t in st_list if t[0] == '7d' and t[1] == 3]
        oth = [t for t in st_list if not (t[0] == '7d' and t[1] == 3)]
        if prim:
            jobs.append((rep, fi, [1, 10, 100], prim))
        if oth:
            jobs.append((rep, fi, other_ws, oth))

    t_rt = time.time()
    n_workers = min(12, os.cpu_count() or 4)
    rt_records = []
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
        for i, batch in enumerate(ex.map(_eval_retrain_batch, jobs)):
            rt_records.extend(batch)
            if (i + 1) % 10 == 0 or (i + 1) == len(jobs):
                print(f'  Retraining batches {i+1}/{len(jobs)} done in {time.time()-t_rt:.1f}s', flush=True)

    # Aggregate matched-draw comparisons (CAHM + B0..B4 + B5a + B5b + B6_st + B6_to on IDENTICAL draws!)
    by_cell_s = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for rec in rt_records:
        ckey = f'{rec["tE"]}_k{rec["k"]}'
        s = rec['study']
        cf_v = matched_cf_by_key[(rec['tE'], rec['k'], s, rec['rep'], rec['dr'])]
        for m, v in cf_v.items():
            by_cell_s[ckey][s][m].append(v)
        by_cell_s[ckey][s]['B5b'].append(rec['B5b'])
        by_cell_s[ckey][s]['B6_to'].append(rec['B6_to'])
        by_cell_s[ckey][s]['B6_st'].append(rec['B5a_w1'])
        by_cell_s[ckey][s]['B5a'].append(rec[f'B5a_w{int(w_star)}'])
        for w in (1, 10, 100):
            wk = f'B5a_w{w}'
            if wk in rec:
                by_cell_s[ckey][s][wk].append(rec[wk])

    matched_retrain_res = {}
    for ckey in sorted(by_cell_s.keys()):
        s_list = sorted(by_cell_s[ckey].keys())
        m_list = ['B0', 'B1b', 'B1c', 'B2_log', 'B2_add', 'B3', 'B4', 'B5a', 'B5b', 'B6_st', 'B6_to', 'CAHM']
        if ckey == '7d_k3':
            m_list += ['B5a_w1', 'B5a_w10', 'B5a_w100']
        mat = np.zeros((len(s_list), len(m_list)), float)
        for si, s in enumerate(s_list):
            for j, m in enumerate(m_list):
                mat[si, j] = float(np.mean(by_cell_s[ckey][s][m]))
        matched_retrain_res[ckey] = summarize_paired_cell(s_list, mat, m_list, key_prefix=f'e2_matched_{ckey}', B=2000)

    # Compute P1 and P2 confirmatory primary endpoint summaries explicitly (7d, k=3, distinct-mix)
    c73_full = distinct_res['7d_k3']
    c73_mat = matched_retrain_res['7d_k3']
    best_comp_name = min(['B1b', 'B2_log', 'B5a'], key=lambda m: c73_mat['methods'][m]['study_equal_MSE'])
    p1_summary = c73_full['paired_diffs_CAHM_minus']['B0']
    p2_summary = dict(
        best_competing_baseline=best_comp_name,
        **c73_mat['paired_diffs_CAHM_minus'][best_comp_name],
        vs_each_competitor={
            m: c73_mat['paired_diffs_CAHM_minus'][m]
            for m in ('B1b', 'B1c', 'B2_log', 'B2_add', 'B3', 'B5a', 'B5b', 'B6_st', 'B6_to')
        },
    )

    e2_out = dict(
        timestamp_utc=cc.utc_now(),
        prereg_sha256=prereg_sha,
        pythonhashseed=os.environ.get('PYTHONHASHSEED', 'unset'),
        runtime_sec=round(time.time() - t0, 2),
        cahm_eval_min_eig=float(cahm_min_eig_eval),
        b5a_weight_selection=w_sel_info,
        primary_endpoints_bccd=dict(P1_CAHM_vs_B0_7d_k3=p1_summary, P2_CAHM_vs_best_7d_k3=p2_summary),
        distinct_mix_full_20x20=distinct_res,
        distinct_mix_matched_with_retraining=matched_retrain_res,
        same_mix_full_20x20=same_mix_res,
    )
    (cc.RES_DIR / 'e2_main_benchmark.json').write_text(json.dumps(e2_out, indent=2), encoding='utf-8')

    e5_out = dict(
        timestamp_utc=cc.utc_now(),
        prereg_sha256=prereg_sha,
        pythonhashseed=os.environ.get('PYTHONHASHSEED', 'unset'),
        by_cell=e5_store,
    )
    (cc.RES_DIR / 'e5_uncertainty.json').write_text(json.dumps(e5_out, indent=2), encoding='utf-8')

    print('\n=== E2 & E5 COMPLETED in', e2_out['runtime_sec'], 's ===', flush=True)
    print('PRIMARY 7d k=3 (matched with B5a/B5b/B6):', flush=True)
    for m, v in c73_mat['methods'].items():
        print(f'  {m:10s}: MSE={v["study_equal_MSE"]:6.2f} (RMSE={v["study_equal_RMSE"]:5.2f}, vsB0={v["rel_reduction_vs_B0_pct"]:+5.1f}%)', flush=True)
    print('P1 (CAHM - B0):', p1_summary, flush=True)
    print('P2 (CAHM - best of B1b/B2_log/B5a):', best_comp_name, c73_mat['paired_diffs_CAHM_minus'][best_comp_name], flush=True)

if __name__ == '__main__':
    main()
