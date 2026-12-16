"""v11.1 Full 20x5 BCCD Benchmark (E2: Primary Endpoints P1 & P2) & Exact Mixture Probabilistic
Calibration (E5) comparing B0, B1a (same), B1b, B1b_geom, B1c, B2_log, B2_add, B3, B4,
B5a, B5b, B6_st, B6_to, CAHM-G, CAHM-L, and unified CAHM-BMA on IDENTICAL evaluation rows.
Uses exact 2-component log-normal mixture mean, closed-form CRPS, exact 95% PI, and exact PIT
for CAHM-BMA (zero tuning parameters, flat prior pi_G = 0.5).
Outputs:
  - v11_crossage/results/v11_1_e2_main_benchmark.json
  - v11_crossage/results/v11_1_e5_uncertainty.json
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cahm_core as cc

EARLY_WINDOWS = ('1d', '3d', '7d', '14d')
K_VALUES = (1, 2, 3, 5)
N_DRAWS = 20
CF_METHODS = ['B0', 'B1b', 'B1b_geom', 'B1c', 'B2_log', 'B2_add', 'B3', 'B4', 'CAHM_G', 'CAHM_L', 'CAHM_BMA']
SM_METHODS = ['B0', 'B1a', 'B1b', 'B1c', 'B2_log', 'B2_add', 'B3', 'CAHM_G', 'CAHM_L', 'CAHM_BMA']
E5_METHODS = ['CAHM_BMA', 'CAHM_G', 'CAHM_L', 'B2_log', 'B0']

_W_STATE = None

def build_study_indices(age, g, mix_d1):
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
        for wn in EARLY_WINDOWS:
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

def _init_worker():
    global _W_STATE
    d = cc.load_harmonized_v11(dedup_uci=True)
    m_b = (d['ds'] == 'BCCD')
    X = d['X_all'][m_b]; y = d['y'][m_b]; age = d['age'][m_b]
    g = d['g'][m_b]; mix_d1 = d['mix_d1'][m_b]
    s_info = build_study_indices(age, g, mix_d1)
    with (cc.RES_DIR / 'cache_outer_20x5.pkl').open('rb') as f:
        c_main = pickle.load(f)
    with (cc.RES_DIR / 'cache_cahm_g_20x5.pkl').open('rb') as f:
        c_g = pickle.load(f)
    g_map = {(r['rep'], r['fold']): r for r in c_g['folds']}
    fold_by_rs = {}
    folds_te_idx = {}
    for fr in c_main['folds']:
        rf = (fr['rep'], fr['fold'])
        gr = g_map[rf]
        fr_merged = dict(
            rep=fr['rep'], fold=fr['fold'], te_idx=fr['te_idx'],
            pred_te=fr['pred_te'], Z_te=fr['Z_te'],
            f28_te=gr['f28_te'], par_G=gr['par_cahm_G'], par_L=fr['par_cahm'],
            par_icm=fr['par_icm'], par_b2_log=fr['par_b2_log'], par_b2_add=fr['par_b2_add'],
            loc_map={int(gi): lp for lp, gi in enumerate(fr['te_idx'])},
        )
        folds_te_idx[rf] = fr['te_idx']
        for s in fr['te_studies']:
            fold_by_rs[(fr['rep'], s)] = fr_merged
    elig_d = {}; elig_s = {}
    for wn in EARLY_WINDOWS:
        for k in K_VALUES:
            el_d = []; el_s = []
            for s in sorted(s_info.keys()):
                ek = s_info[s]['by_early'][wn]['e_keys']
                pk = s_info[s]['by_early'][wn]['paired_keys']
                m28k = s_info[s]['m28_keys']
                if len(ek) >= k and (len(m28k) - min(k, len(pk))) >= 3:
                    el_d.append(s)
                if len(pk) >= k:
                    el_s.append(s)
            elig_d[(wn, k)] = el_d
            elig_s[(wn, k)] = el_s
    _W_STATE = dict(X=X, y=y, age=age, g=g, s_info=s_info,
                    fold_by_rs=fold_by_rs, folds_te_idx=folds_te_idx,
                    elig_d=elig_d, elig_s=elig_s)

def _eval_one_rep(rep: int):
    """Evaluate all 16 distinct-mix + 16 same-mix cells x 20 draws for a single outer CV repeat."""
    st = _W_STATE
    y = st['y']; age = st['age']; s_info = st['s_info']
    fold_by_rs = st['fold_by_rs']

    dist_rep = {}       # (wn, k, s) -> dict(m -> mean_mse_over_20draws)
    dist_rec = {}       # (wn, k) -> dict(num={m: float}, den=int)
    e5_rep = {}         # (wn, k, s) -> dict(m -> (cov95, width95, crps))
    bma_wt_rep = {}     # (wn, k, s) -> (mean_wG, mean_logbf)
    pit_rep = {}        # (wn, k) -> dict(m -> int[20])
    same_rep = {}       # (wn, k, s) -> dict(m -> mean_mse_over_20draws)
    rt_jobs = []        # list of (rep, fi, wn, k, s, dr, cal_idx, ev_idx, cf_vals_dict)
    min_eig_eval = float('inf')

    for wn in EARLY_WINDOWS:
        for k in K_VALUES:
            el_d = st['elig_d'][(wn, k)]
            rec_num = {m: 0.0 for m in CF_METHODS}
            rec_den = {m: 0 for m in CF_METHODS}
            pit_cell = {m: np.zeros(20, int) for m in E5_METHODS}
            n_rt_draws = 2 if (wn in ('7d', '3d') and k == 3) else (1 if wn in ('7d', '3d') else 0)

            for s in el_d:
                si_obj = s_info[s]
                e_keys = si_obj['by_early'][wn]['e_keys']
                e_map = si_obj['by_early'][wn]['e_map']
                m28_to_rows = si_obj['m28_to_rows']
                m28_keys = si_obj['m28_keys']
                m28_set = set(m28_keys)

                fr = fold_by_rs[(rep, s)]
                fi = fr['fold']
                loc_map = fr['loc_map']; pred_te = fr['pred_te']; Z_te = fr['Z_te']
                f28_te = fr['f28_te']; par_G = fr['par_G']; par_L = fr['par_L']
                par_icm = fr['par_icm']; par_b2l = fr['par_b2_log'][wn]; par_b2a = fr['par_b2_add'][wn]

                rgen = cc.rng_for(f'e2_nested_{wn}_r{rep}_s{s}')
                acc = {m: [] for m in CF_METHODS}
                e5_s = {m: [[], [], []] for m in E5_METHODS}
                wg_s = []; bf_s = []

                v0_G = par_G['Sigma_aa'] + par_G['sig2'][2]
                m0_G = par_G['beta'][0]

                for dr in range(N_DRAWS):
                    perm = list(e_keys); rgen.shuffle(perm)
                    chosen = perm[:k]; cset = set(chosen)
                    cal_idx = np.array([e_map[mk] for mk in chosen], int)
                    ev_idx = np.array([ii for mk in m28_keys if mk not in cset for ii in m28_to_rows[mk]], int)
                    cal_loc = np.array([loc_map[int(i)] for i in cal_idx], int)
                    ev_loc = np.array([loc_map[int(i)] for i in ev_idx], int)

                    y_cal = y[cal_idx]; age_cal = age[cal_idx]
                    f_cal = pred_te[cal_loc]; f28_cal = f28_te[cal_loc]
                    r_cal = np.log(np.maximum(y_cal, 0.5)) - np.log(np.maximum(f_cal, 0.5))
                    e_cal = y_cal - f_cal
                    Z_cal = Z_te[cal_loc]

                    y_ev = y[ev_idx]; age_ev = age[ev_idx]
                    f_ev = pred_te[ev_loc]; Z_ev = Z_te[ev_loc]

                    mse_b0 = float(np.mean((y_ev - f_ev) ** 2))
                    y28_mc = y_cal / cc.beta_cc_mc2010(age_cal, s=0.25)
                    rats_mc = y28_mc / np.maximum(f28_cal, 0.5)
                    mse_b1b = float(np.mean((y_ev - float(np.mean(rats_mc)) * f_ev) ** 2))
                    mse_b1bg = float(np.mean((y_ev - float(np.exp(np.mean(np.log(np.maximum(rats_mc, 1e-4))))) * f_ev) ** 2))
                    y28_aci = y_cal / cc.beta_aci209(age_cal)
                    mse_b1c = float(np.mean((y_ev - float(np.mean(y28_aci / np.maximum(f28_cal, 0.5))) * f_ev) ** 2))

                    m2l, v2l = cc.predict_b2_scalar(r_cal, par_b2l)
                    lm_b2l = cc.lognorm_pred_and_metrics(f_ev, np.full(len(ev_idx), m2l), np.full(len(ev_idx), v2l), y_ev)
                    mse_b2l = float(np.mean((y_ev - lm_b2l['y_mean']) ** 2))

                    m2a, _ = cc.predict_b2_scalar(e_cal, par_b2a)
                    mse_b2a = float(np.mean((y_ev - (f_ev + m2a)) ** 2))

                    pm3, pv3 = cc.icm_predict(Z_cal, age_cal, r_cal, Z_ev, age_ev, par_icm)
                    lm_b3 = cc.lognorm_pred_and_metrics(f_ev, pm3, pv3, y_ev)
                    mse_b3 = float(np.mean((y_ev - lm_b3['y_mean']) ** 2))

                    # CAHM-G, CAHM-L, and unified CAHM-BMA (exact 2-component log-normal mixture!)
                    chk_pd = (rep == 0 and dr == 0 and wn == '7d' and k == 3)
                    bma = cc.cahm_bma_predict(Z_cal, age_cal, r_cal, Z_ev, age_ev, par_G, par_L, pi_G=0.5, check_pd=chk_pd)
                    if chk_pd:
                        min_eig_eval = min(min_eig_eval, bma['min_eig'])
                    lm_G = cc.lognorm_pred_and_metrics(f_ev, bma['m_G'], bma['v_G'], y_ev)
                    lm_L = cc.lognorm_pred_and_metrics(f_ev, bma['m_L'], bma['v_L'], y_ev)
                    lm_BMA = cc.lognorm_mixture2_pred_and_metrics(
                        f_ev, bma['w_G'], bma['m_G'], bma['v_G'], bma['w_L'], bma['m_L'], bma['v_L'], y_ev
                    )
                    mse_G = float(np.mean((y_ev - lm_G['y_mean']) ** 2))
                    mse_L = float(np.mean((y_ev - lm_L['y_mean']) ** 2))
                    mse_BMA = float(np.mean((y_ev - lm_BMA['y_mean']) ** 2))
                    wg_s.append(bma['w_G']); bf_s.append(bma['log_bf_G_over_L'])

                    # B4 same-age 28d upper bound (CAHM-BMA conditioned on k distinct 28d mixes; guarded!)
                    if all(mk in m28_set for mk in chosen):
                        cal28_idx = np.array([m28_to_rows[mk][0] for mk in chosen], int)
                        ev28_idx = ev_idx
                        b4_ok = True
                    elif len(m28_keys) >= k + 3:
                        p28 = list(m28_keys)
                        cc.rng_for(f'b4_{wn}_k{k}_r{rep}_s{s}_d{dr}').shuffle(p28)
                        c28 = p28[:k]; c28s = set(c28)
                        cal28_idx = np.array([m28_to_rows[mk][0] for mk in c28], int)
                        ev28_idx = np.array([ii for mk in m28_keys if mk not in c28s for ii in m28_to_rows[mk]], int)
                        b4_ok = (len(ev28_idx) >= 1)
                    else:
                        b4_ok = False

                    if b4_ok:
                        c28_loc = np.array([loc_map[int(i)] for i in cal28_idx], int)
                        e28_loc = np.array([loc_map[int(i)] for i in ev28_idx], int)
                        r_c28 = np.log(np.maximum(y[cal28_idx], 0.5)) - np.log(np.maximum(pred_te[c28_loc], 0.5))
                        bma4 = cc.cahm_bma_predict(Z_te[c28_loc], age[cal28_idx], r_c28,
                                                   Z_te[e28_loc], age[ev28_idx], par_G, par_L, pi_G=0.5)
                        lm_b4 = cc.lognorm_mixture2_pred_and_metrics(
                            pred_te[e28_loc], bma4['w_G'], bma4['m_G'], bma4['v_G'],
                            bma4['w_L'], bma4['m_L'], bma4['v_L'], y[ev28_idx]
                        )
                        mse_b4 = float(np.mean((y[ev28_idx] - lm_b4['y_mean']) ** 2))
                    else:
                        mse_b4 = float('nan')

                    vals = dict(B0=mse_b0, B1b=mse_b1b, B1b_geom=mse_b1bg, B1c=mse_b1c,
                                B2_log=mse_b2l, B2_add=mse_b2a, B3=mse_b3, B4=mse_b4,
                                CAHM_G=mse_G, CAHM_L=mse_L, CAHM_BMA=mse_BMA)
                    n_ev = len(ev_idx)
                    for m in CF_METHODS:
                        if math.isfinite(vals[m]):
                            acc[m].append(vals[m])
                            rec_num[m] += vals[m] * n_ev
                            rec_den[m] += n_ev

                    if rep < 10 and dr < n_rt_draws:
                        rt_jobs.append((rep, fi, wn, k, s, dr, cal_idx, ev_idx, vals))

                    # E5 uncertainty tracking
                    lm_b0 = cc.lognorm_pred_and_metrics(f_ev, np.full(n_ev, m0_G), np.full(n_ev, v0_G), y_ev)
                    for mname, lm in (('CAHM_BMA', lm_BMA), ('CAHM_G', lm_G), ('CAHM_L', lm_L),
                                      ('B2_log', lm_b2l), ('B0', lm_b0)):
                        e5_s[mname][0].append(float(np.mean(lm['cov95'])))
                        e5_s[mname][1].append(float(np.mean(lm['width95'])))
                        e5_s[mname][2].append(float(np.mean(lm['crps'])))
                        bins = np.clip((lm['pit'] * 20).astype(int), 0, 19)
                        for b_id in bins:
                            pit_cell[mname][b_id] += 1

                dist_rep[(wn, k, s)] = {m: (float(np.mean(acc[m])) if len(acc[m]) > 0 else float('nan'))
                                        for m in CF_METHODS}
                e5_rep[(wn, k, s)] = {m: (float(np.mean(e5_s[m][0])), float(np.mean(e5_s[m][1])),
                                          float(np.mean(e5_s[m][2]))) for m in E5_METHODS}
                bma_wt_rep[(wn, k, s)] = (float(np.mean(wg_s)), float(np.mean(bf_s)))

            dist_rec[(wn, k)] = (rec_num, rec_den)
            pit_rep[(wn, k)] = {m: pit_cell[m].tolist() for m in E5_METHODS}

            # Same-mix secondary cohort
            for s in st['elig_s'][(wn, k)]:
                si_obj = s_info[s]
                pk = si_obj['by_early'][wn]['paired_keys']
                e_map = si_obj['by_early'][wn]['e_map']
                m28_to_rows = si_obj['m28_to_rows']
                fr = fold_by_rs[(rep, s)]
                loc_map = fr['loc_map']; pred_te = fr['pred_te']; Z_te = fr['Z_te']
                f28_te = fr['f28_te']; par_G = fr['par_G']; par_L = fr['par_L']
                par_icm = fr['par_icm']; par_b2l = fr['par_b2_log'][wn]; par_b2a = fr['par_b2_add'][wn]
                rgen = cc.rng_for(f'e2_same_{wn}_r{rep}_s{s}')
                acc_sm = {m: [] for m in SM_METHODS}
                for _ in range(N_DRAWS):
                    perm = list(pk); rgen.shuffle(perm); ch = perm[:k]
                    c_i = np.array([e_map[mk] for mk in ch], int)
                    e_i = np.array([m28_to_rows[mk][0] for mk in ch], int)
                    c_loc = np.array([loc_map[int(i)] for i in c_i], int)
                    e_loc = np.array([loc_map[int(i)] for i in e_i], int)
                    yc = y[c_i]; ac = age[c_i]; fc = pred_te[c_loc]; f28c = f28_te[c_loc]
                    rc = np.log(np.maximum(yc, 0.5)) - np.log(np.maximum(fc, 0.5))
                    ec = yc - fc
                    ye = y[e_i]; ae = age[e_i]; fe = pred_te[e_loc]

                    acc_sm['B0'].append(float(np.mean((ye - fe) ** 2)))
                    y_b1a = yc / cc.beta_cc_mc2010(ac, s=0.25)
                    acc_sm['B1a'].append(float(np.mean((ye - y_b1a) ** 2)))
                    acc_sm['B1b'].append(float(np.mean((ye - float(np.mean(y_b1a / np.maximum(f28c, 0.5))) * fe) ** 2)))
                    y_aci = yc / cc.beta_aci209(ac)
                    acc_sm['B1c'].append(float(np.mean((ye - float(np.mean(y_aci / np.maximum(f28c, 0.5))) * fe) ** 2)))
                    m2l, v2l = cc.predict_b2_scalar(rc, par_b2l)
                    acc_sm['B2_log'].append(float(np.mean((ye - cc.lognorm_pred_and_metrics(fe, np.full(k, m2l), np.full(k, v2l), ye)['y_mean']) ** 2)))
                    m2a, _ = cc.predict_b2_scalar(ec, par_b2a)
                    acc_sm['B2_add'].append(float(np.mean((ye - (fe + m2a)) ** 2)))
                    pm3, pv3 = cc.icm_predict(Z_te[c_loc], ac, rc, Z_te[e_loc], ae, par_icm)
                    acc_sm['B3'].append(float(np.mean((ye - cc.lognorm_pred_and_metrics(fe, pm3, pv3, ye)['y_mean']) ** 2)))
                    bma = cc.cahm_bma_predict(Z_te[c_loc], ac, rc, Z_te[e_loc], ae, par_G, par_L, pi_G=0.5)
                    acc_sm['CAHM_G'].append(float(np.mean((ye - cc.lognorm_pred_and_metrics(fe, bma['m_G'], bma['v_G'], ye)['y_mean']) ** 2)))
                    acc_sm['CAHM_L'].append(float(np.mean((ye - cc.lognorm_pred_and_metrics(fe, bma['m_L'], bma['v_L'], ye)['y_mean']) ** 2)))
                    lm_bma = cc.lognorm_mixture2_pred_and_metrics(fe, bma['w_G'], bma['m_G'], bma['v_G'], bma['w_L'], bma['m_L'], bma['v_L'], ye)
                    acc_sm['CAHM_BMA'].append(float(np.mean((ye - lm_bma['y_mean']) ** 2)))
                same_rep[(wn, k, s)] = {m: float(np.mean(acc_sm[m])) for m in SM_METHODS}

    return dict(rep=rep, dist_rep=dist_rep, dist_rec=dist_rec, e5_rep=e5_rep,
                bma_wt_rep=bma_wt_rep, pit_rep=pit_rep, same_rep=same_rep,
                rt_jobs=rt_jobs, min_eig_eval=min_eig_eval)

def _eval_retrain_batch(job):
    rep, fi, w_list, study_tasks = job
    st = _W_STATE
    X = st['X']; y = st['y']; N = len(y)
    te_idx = st['folds_te_idx'][(rep, fi)]
    tr_mask = np.ones(N, bool); tr_mask[te_idx] = False
    X_tr, y_tr = X[tr_mask], y[tr_mask]
    seed_base = 1000 + rep * 17 + fi
    _, base_model = cc.fit_predict_base(X_tr, y_tr, X_tr[:2], family='HGB', seed=seed_base)
    out = []
    for (wn, k, s_id, dr, cal_idx, ev_idx) in study_tasks:
        X_cal, y_cal = X[cal_idx], y[cal_idx]
        X_ev, y_ev = X[ev_idx], y[ev_idx]
        res = {'tE': wn, 'k': k, 'study': s_id, 'rep': rep, 'dr': dr}
        p5b = cc.predict_b5b_finetune(X_tr, y_tr, X_cal, y_cal, X_ev, n_extra_trees=10,
                                      seed=seed_base, base_model=base_model)
        res['B5b'] = float(np.mean((y_ev - p5b) ** 2))
        p6to = cc.predict_b6_target_only(X_cal, y_cal, X_ev, seed=seed_base + dr)
        res['B6_to'] = float(np.mean((y_ev - p6to) ** 2))
        for w in w_list:
            pw = cc.predict_b5a_retrain(X_tr, y_tr, X_cal, y_cal, X_ev, w=float(w), seed=seed_base)
            res[f'B5a_w{int(w)}'] = float(np.mean((y_ev - pw) ** 2))
        out.append(res)
    return out

def summarize_paired_cell(study_order, method_mat, methods, key_prefix, focus_method='CAHM_BMA', B=2000):
    S = len(study_order)
    res = {'n_studies': S, 'methods': {}, f'paired_diffs_{focus_method}_minus': {}}
    bm = cc.bootstrap_study_matrix(method_mat, key=f'{key_prefix}_boot', B=B)
    idx_map = {m: i for i, m in enumerate(methods)}
    b0_col = method_mat[:, idx_map['B0']]
    b0_mean = float(np.nanmean(b0_col))

    for m in methods:
        j = idx_map[m]
        col = method_mat[:, j]
        mse = float(np.nanmean(col))
        rel_pct = 100.0 * (1.0 - mse / max(b0_mean, 1e-12))
        valid = np.isfinite(col)
        per_s_rel = 100.0 * (1.0 - col[valid] / np.maximum(b0_col[valid], 1e-12))
        res['methods'][m] = dict(
            study_equal_MSE=mse,
            study_equal_MSE_ci95=cc.ci95(bm[:, j]),
            study_equal_RMSE=float(math.sqrt(max(mse, 0.0))),
            rel_reduction_vs_B0_pct=float(rel_pct),
            median_study_rel_reduction_pct=float(np.median(per_s_rel)) if len(per_s_rel) else float('nan'),
            frac_studies_improved_vs_B0=float(np.mean(col[valid] < b0_col[valid])) if len(per_s_rel) else float('nan'),
            n_valid_studies=int(np.sum(valid)),
        )

    if focus_method in idx_map:
        jc = idx_map[focus_method]
        for m in methods:
            if m == focus_method:
                continue
            jm = idx_map[m]
            valid = np.isfinite(method_mat[:, jc]) & np.isfinite(method_mat[:, jm])
            diff_pt = float(np.mean(method_mat[valid, jc] - method_mat[valid, jm]))
            bdiff = bm[:, jc] - bm[:, jm]
            rel_diff = 100.0 * bdiff / np.maximum(bm[:, jm], 1e-12)
            p2 = cc.boot_pvalue_less0(bdiff)
            res[f'paired_diffs_{focus_method}_minus'][m] = dict(
                delta_MSE=diff_pt,
                delta_MSE_ci95=cc.ci95(bdiff),
                rel_delta_pct=float(100.0 * diff_pt / max(float(np.mean(method_mat[valid, jm])), 1e-12)),
                rel_delta_pct_ci95=cc.ci95(rel_diff),
                p_boot_two_sided=float(p2),
                frac_studies_better=float(np.mean(method_mat[valid, jc] < method_mat[valid, jm])),
            )
    return res

def main():
    t0 = time.time()
    sha11 = cc.check_prereg_lock()
    sha11_1 = cc.check_prereg_v11_1_lock()
    assert sha11_1 != 'UNLOCKED_PILOT', 'PREREG_v11_1 must be locked!'

    # Read pre-selected B5a inner-CV weight w* from v11.0 E2 (strictly outer-training inner CV!)
    e2_v110 = json.loads((cc.RES_DIR / 'e2_main_benchmark.json').read_text(encoding='utf-8'))
    w_star = int(e2_v110['b5a_weight_selection']['selected_w'])
    w_sel_info = e2_v110['b5a_weight_selection']

    d = cc.load_harmonized_v11(dedup_uci=True)
    m_b = (d['ds'] == 'BCCD')
    age = d['age'][m_b]; g = d['g'][m_b]; mix_d1 = d['mix_d1'][m_b]; scm_ratio = d['scm_ratio'][m_b]
    s_info = build_study_indices(age, g, mix_d1)
    study_scm = {s: float(np.mean(scm_ratio[s_info[s]['all_idx']])) for s in s_info}
    study_nrows = {s: s_info[s]['n_rows'] for s in s_info}

    elig_d = {}; elig_s = {}
    for wn in EARLY_WINDOWS:
        for k in K_VALUES:
            el_d = []; el_s = []
            for s in sorted(s_info.keys()):
                ek = s_info[s]['by_early'][wn]['e_keys']
                pk = s_info[s]['by_early'][wn]['paired_keys']
                m28k = s_info[s]['m28_keys']
                if len(ek) >= k and (len(m28k) - min(k, len(pk))) >= 3:
                    el_d.append(s)
                if len(pk) >= k:
                    el_s.append(s)
            elig_d[(wn, k)] = el_d
            elig_s[(wn, k)] = el_s

    n_workers = min(12, os.cpu_count() or 4)
    print(f'Step 1: Running all 20 outer reps (closed-form + exact CAHM-BMA mixture) across {n_workers} workers...', flush=True)
    rep_outputs = []
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
        for out in ex.map(_eval_one_rep, list(range(20))):
            rep_outputs.append(out)
    rep_outputs.sort(key=lambda x: x['rep'])
    print(f'  Completed 20x5x20 closed-form + E5 in {time.time()-t0:.1f}s!', flush=True)

    # Aggregate closed-form distinct-mix, same-mix, E5, BMA weights, and collect matched retrain jobs
    distinct_res = {}
    same_res = {}
    e5_store = {}
    retrain_jobs_by_rf = defaultdict(list)
    matched_cf_by_key = {}
    min_eig_eval = min(ro['min_eig_eval'] for ro in rep_outputs)

    for ro in rep_outputs:
        for (rep, fi, wn, k, s, dr, cal_idx, ev_idx, vals) in ro['rt_jobs']:
            retrain_jobs_by_rf[(rep, fi)].append((wn, k, s, dr, cal_idx, ev_idx))
            matched_cf_by_key[(wn, k, s, rep, dr)] = vals

    for wn in EARLY_WINDOWS:
        for k in K_VALUES:
            el_d = elig_d[(wn, k)]
            S = len(el_d)
            if S > 0:
                mat_s = np.zeros((S, len(CF_METHODS)), float)
                rec_num = {m: 0.0 for m in CF_METHODS}
                rec_den = {m: 0 for m in CF_METHODS}
                pit_tot = {m: np.zeros(20, int) for m in E5_METHODS}
                for ro in rep_outputs:
                    rn, rd = ro['dist_rec'][(wn, k)]
                    for m in CF_METHODS:
                        rec_num[m] += rn[m]; rec_den[m] += rd[m]
                    for m in E5_METHODS:
                        pit_tot[m] += np.asarray(ro['pit_rep'][(wn, k)][m], int)

                e5_per_s = {m: np.zeros((S, 3), float) for m in E5_METHODS}
                wg_arr = np.zeros(S, float); bf_arr = np.zeros(S, float)
                for si, s in enumerate(el_d):
                    for j, m in enumerate(CF_METHODS):
                        vals_m = [ro['dist_rep'][(wn, k, s)][m] for ro in rep_outputs]
                        fin = [v for v in vals_m if math.isfinite(v)]
                        mat_s[si, j] = float(np.mean(fin)) if len(fin) else float('nan')
                    for m in E5_METHODS:
                        c_l = [ro['e5_rep'][(wn, k, s)][m][0] for ro in rep_outputs]
                        w_l = [ro['e5_rep'][(wn, k, s)][m][1] for ro in rep_outputs]
                        r_l = [ro['e5_rep'][(wn, k, s)][m][2] for ro in rep_outputs]
                        e5_per_s[m][si] = [float(np.mean(c_l)), float(np.mean(w_l)), float(np.mean(r_l))]
                    wg_arr[si] = float(np.mean([ro['bma_wt_rep'][(wn, k, s)][0] for ro in rep_outputs]))
                    bf_arr[si] = float(np.mean([ro['bma_wt_rep'][(wn, k, s)][1] for ro in rep_outputs]))

                cell_sum = summarize_paired_cell(el_d, mat_s, CF_METHODS, key_prefix=f'v11_1_dist_{wn}_k{k}',
                                                 focus_method='CAHM_BMA', B=2000)
                cell_sum['record_weighted_MSE'] = {m: float(rec_num[m] / max(rec_den[m], 1)) for m in CF_METHODS}
                cell_sum['descriptive_only'] = bool(S < 8)
                cell_sum['bma_posterior_weight_G'] = dict(
                    mean=float(np.mean(wg_arr)), sd=float(np.std(wg_arr)),
                    median=float(np.median(wg_arr)),
                    iqr=[float(np.quantile(wg_arr, 0.25)), float(np.quantile(wg_arr, 0.75))],
                    mean_log_bf_G_over_L=float(np.mean(bf_arr)),
                    frac_studies_prefer_G=float(np.mean(wg_arr > 0.5)),
                )
                distinct_res[f'{wn}_k{k}'] = cell_sum

                # E5 summary + paired CRPS diff (CAHM_BMA - M)
                e5_cell = {'n_studies': S, 'overall': {}, 'paired_crps_CAHM_BMA_minus': {},
                           'by_scm_tercile': {}, 'by_study_size': {}, 'pit_20bins': {},
                           'bma_weight_G_by_study_size': {}}
                crps_mat = np.column_stack([e5_per_s[m][:, 2] for m in E5_METHODS])
                bm_crps = cc.bootstrap_study_matrix(crps_mat, key=f'v11_1_e5crps_{wn}_k{k}', B=2000)
                for jm, m in enumerate(E5_METHODS):
                    bm_e5 = cc.bootstrap_study_matrix(e5_per_s[m], key=f'v11_1_e5_{wn}_k{k}_{m}', B=2000)
                    e5_cell['overall'][m] = dict(
                        cov95=float(np.mean(e5_per_s[m][:, 0])), cov95_ci95=cc.ci95(bm_e5[:, 0]),
                        width95_MPa=float(np.mean(e5_per_s[m][:, 1])), width95_ci95=cc.ci95(bm_e5[:, 1]),
                        crps_MPa=float(np.mean(e5_per_s[m][:, 2])), crps_ci95=cc.ci95(bm_e5[:, 2]),
                    )
                    if m != 'CAHM_BMA':
                        bd = bm_crps[:, 0] - bm_crps[:, jm]
                        e5_cell['paired_crps_CAHM_BMA_minus'][m] = dict(
                            delta_crps_MPa=float(np.mean(crps_mat[:, 0] - crps_mat[:, jm])),
                            delta_crps_ci95=cc.ci95(bd),
                            p_boot_two_sided=float(cc.boot_pvalue_less0(bd)),
                        )
                    tot_p = max(int(np.sum(pit_tot[m])), 1)
                    e5_cell['pit_20bins'][m] = [float(x / tot_p) for x in pit_tot[m]]

                if S >= 9:
                    scms_el = np.array([study_scm[s] for s in el_d])
                    sq1, sq2 = float(np.quantile(scms_el, 1/3)), float(np.quantile(scms_el, 2/3))
                    for tlbl, idx_l in [
                        ('low_SCM', [i for i, s in enumerate(el_d) if study_scm[s] <= sq1]),
                        ('mid_SCM', [i for i, s in enumerate(el_d) if sq1 < study_scm[s] <= sq2]),
                        ('high_SCM', [i for i, s in enumerate(el_d) if study_scm[s] > sq2]),
                    ]:
                        if idx_l:
                            e5_cell['by_scm_tercile'][tlbl] = dict(
                                n_studies=len(idx_l),
                                **{m: dict(cov95=float(np.mean(e5_per_s[m][idx_l, 0])),
                                           width95_MPa=float(np.mean(e5_per_s[m][idx_l, 1])),
                                           crps_MPa=float(np.mean(e5_per_s[m][idx_l, 2])))
                                   for m in ('CAHM_BMA', 'CAHM_G', 'CAHM_L', 'B2_log')}
                            )
                    nr_el = np.array([study_nrows[s] for s in el_d])
                    nmed = float(np.median(nr_el))
                    for slbl, idx_l in [
                        ('small_studies', [i for i, s in enumerate(el_d) if study_nrows[s] <= nmed]),
                        ('large_studies', [i for i, s in enumerate(el_d) if study_nrows[s] > nmed]),
                    ]:
                        if idx_l:
                            e5_cell['by_study_size'][slbl] = dict(
                                n_studies=len(idx_l),
                                **{m: dict(cov95=float(np.mean(e5_per_s[m][idx_l, 0])),
                                           width95_MPa=float(np.mean(e5_per_s[m][idx_l, 1])),
                                           crps_MPa=float(np.mean(e5_per_s[m][idx_l, 2])))
                                   for m in ('CAHM_BMA', 'CAHM_G', 'CAHM_L', 'B2_log')}
                            )
                            e5_cell['bma_weight_G_by_study_size'][slbl] = float(np.mean(wg_arr[idx_l]))
                e5_store[f'{wn}_k{k}'] = e5_cell

            # Same-mix aggregation
            el_s = elig_s[(wn, k)]
            if len(el_s) > 0:
                mat_sm = np.zeros((len(el_s), len(SM_METHODS)), float)
                for si, s in enumerate(el_s):
                    for j, m in enumerate(SM_METHODS):
                        mat_sm[si, j] = float(np.mean([ro['same_rep'][(wn, k, s)][m] for ro in rep_outputs]))
                same_res[f'{wn}_k{k}'] = summarize_paired_cell(
                    el_s, mat_sm, SM_METHODS, key_prefix=f'v11_1_same_{wn}_k{k}',
                    focus_method='CAHM_BMA', B=2000
                )

    print('  Closed-form distinct-mix key cells (study-equal MSE, MPa^2):', flush=True)
    for cell in ('1d_k3', '3d_k3', '7d_k1', '7d_k2', '7d_k3', '7d_k5', '14d_k3'):
        m = distinct_res[cell]['methods']
        wg = distinct_res[cell]['bma_posterior_weight_G']['mean']
        print(f'    {cell:6s} (S={distinct_res[cell]["n_studies"]:2d}): '
              f'B0={m["B0"]["study_equal_MSE"]:6.2f}, B1b={m["B1b"]["study_equal_MSE"]:6.2f}, '
              f'B2L={m["B2_log"]["study_equal_MSE"]:6.2f}, B3={m["B3"]["study_equal_MSE"]:6.2f}, '
              f'G={m["CAHM_G"]["study_equal_MSE"]:6.2f}, L={m["CAHM_L"]["study_equal_MSE"]:6.2f}, '
              f'BMA={m["CAHM_BMA"]["study_equal_MSE"]:6.2f} (w_G={wg:.2f})', flush=True)

    # Step 2: Matched retraining baselines B5a, B5b, B6_st, B6_to across reps 0..9
    w_list = sorted(set([1, w_star]))
    rt_job_list = [(rf[0], rf[1], w_list, tasks) for rf, tasks in sorted(retrain_jobs_by_rf.items())]
    tot_rt = sum(len(t) for _, _, _, t in rt_job_list)
    print(f'Step 2: Running {tot_rt} matched retraining draws (B5a w*={w_star}, B5b, B6_st, B6_to) across {n_workers} workers...', flush=True)
    t_rt = time.time()
    rt_records = []
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
        for batch in ex.map(_eval_retrain_batch, rt_job_list):
            rt_records.extend(batch)
    print(f'  Retraining finished in {time.time()-t_rt:.1f}s!', flush=True)

    rt_by_cell_s = defaultdict(lambda: defaultdict(list))
    for rec in rt_records:
        key = (rec['tE'], rec['k'], rec['study'], rec['rep'], rec['dr'])
        cf = matched_cf_by_key[key]
        row = dict(cf)
        row['B5a'] = rec[f'B5a_w{w_star}']
        row['B5b'] = rec['B5b']
        row['B6_st'] = rec['B5a_w1']
        row['B6_to'] = rec['B6_to']
        rt_by_cell_s[(rec['tE'], rec['k'])][rec['study']].append(row)

    rt_methods_all = ['B0', 'B1b', 'B1c', 'B2_log', 'B2_add', 'B3', 'B5a', 'B5b', 'B6_st', 'B6_to',
                      'CAHM_G', 'CAHM_L', 'CAHM_BMA']
    matched_retrain_res = {}
    for (wn, k), s_dict in sorted(rt_by_cell_s.items()):
        s_list = sorted(s_dict.keys())
        mat = np.zeros((len(s_list), len(rt_methods_all)), float)
        for si, s in enumerate(s_list):
            for j, m in enumerate(rt_methods_all):
                mat[si, j] = float(np.mean([r[m] for r in s_dict[s]]))
        matched_retrain_res[f'{wn}_k{k}'] = summarize_paired_cell(
            s_list, mat, rt_methods_all, key_prefix=f'v11_1_rt_{wn}_k{k}',
            focus_method='CAHM_BMA', B=2000
        )

    # Primary Endpoints P1 & P2 on 7d_k3
    c73 = distinct_res['7d_k3']
    rt73 = matched_retrain_res['7d_k3']
    # Best competing baseline among {B1b, B2_log, B5a} (verified on matched 10-rep AND full 20-rep)
    cand_rt = {m: rt73['methods'][m]['study_equal_MSE'] for m in ('B1b', 'B2_log', 'B5a')}
    best_comp = min(cand_rt.keys(), key=lambda m: cand_rt[m])
    p2_contrast = c73['paired_diffs_CAHM_BMA_minus'][best_comp] if best_comp in c73['paired_diffs_CAHM_BMA_minus'] else rt73['paired_diffs_CAHM_BMA_minus'][best_comp]

    p1_p2 = dict(
        P1_CAHM_BMA_minus_B0_full20x5=c73['paired_diffs_CAHM_BMA_minus']['B0'],
        best_competing_among_B1b_B2log_B5a=best_comp,
        competing_MSE_matched10rep=cand_rt,
        P2_CAHM_BMA_minus_best_competing=p2_contrast,
        P2_matched10rep_vs_B5a=rt73['paired_diffs_CAHM_BMA_minus']['B5a'],
        P2_matched10rep_vs_B2_log=rt73['paired_diffs_CAHM_BMA_minus']['B2_log'],
        P2_full20x5_vs_CAHM_L=c73['paired_diffs_CAHM_BMA_minus']['CAHM_L'],
        P2_full20x5_vs_CAHM_G=c73['paired_diffs_CAHM_BMA_minus']['CAHM_G'],
        P2_full20x5_vs_B3_ICM=c73['paired_diffs_CAHM_BMA_minus']['B3'],
    )

    e2_out = dict(
        timestamp_utc=cc.utc_now(),
        prereg_v11_sha256=sha11,
        prereg_v11_1_sha256=sha11_1,
        pythonhashseed=os.environ.get('PYTHONHASHSEED', 'unset'),
        runtime_sec=round(time.time() - t0, 2),
        n_outer_reps=20, n_outer_folds=5, n_nested_draws=N_DRAWS,
        cahm_bma_min_eig_eval=float(min_eig_eval),
        b5a_weight_selection=w_sel_info,
        primary_endpoints_P1_P2_7d_k3=p1_p2,
        distinct_mix_20x5=distinct_res,
        matched_retraining_10rep=matched_retrain_res,
        same_mix_20x5=same_res,
    )
    (cc.RES_DIR / 'v11_1_e2_main_benchmark.json').write_text(json.dumps(e2_out, indent=2), encoding='utf-8')

    e5_out = dict(
        timestamp_utc=cc.utc_now(),
        prereg_v11_1_sha256=sha11_1,
        pythonhashseed=os.environ.get('PYTHONHASHSEED', 'unset'),
        distinct_mix_uncertainty=e5_store,
    )
    (cc.RES_DIR / 'v11_1_e5_uncertainty.json').write_text(json.dumps(e5_out, indent=2), encoding='utf-8')

    print('\n=== v11.1 E2 & E5 COMPLETED in', e2_out['runtime_sec'], 's ===', flush=True)
    print('P1 (7d_k3 CAHM_BMA - B0):', p1_p2['P1_CAHM_BMA_minus_B0_full20x5'], flush=True)
    print(f'P2 (7d_k3 CAHM_BMA - {best_comp}):', p1_p2['P2_CAHM_BMA_minus_best_competing'], flush=True)
    print('7d_k3 CAHM_BMA - CAHM_L:', p1_p2['P2_full20x5_vs_CAHM_L'], flush=True)
    print('7d_k3 CAHM_BMA - CAHM_G:', p1_p2['P2_full20x5_vs_CAHM_G'], flush=True)
    print('7d_k3 E5 overall:', json.dumps(e5_store['7d_k3']['overall'], indent=2), flush=True)

if __name__ == '__main__':
    main()
