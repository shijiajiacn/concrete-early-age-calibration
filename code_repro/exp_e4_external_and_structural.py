"""E4 (External Validation on UCI, GXRB, USDOT -> Primary Endpoint P3) &
E4b (Within-BCCD Structural Extrapolation across SCM system, Geographic Macro-Region,
Specimen Geometry, and Curing Temperature Regime).
Zero target-domain tuning or leakage.
Outputs:
  - v11_crossage/results/e4_external_validation.json
  - v11_crossage/results/e4b_structural_extrapolation.json
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'

import json
import math
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cahm_core as cc

def dominant_scm_class(fa, slag, sf, ccls, scm_tot):
    if scm_tot < 0.02:
        return 'OPC_only'
    comps = {'fly_ash': fa, 'slag': slag, 'silica_fume': sf, 'clay_or_limestone': ccls}
    return max(comps.items(), key=lambda kv: kv[1])[0]

def eval_external_corpus(cname, X_ext, y_ext, age_ext, mix_ext,
                         X_bccd, y_bccd, f_ext, f28_ext, Z_ext, base_model,
                         par_cahm, par_icm, par_b2l_map, par_b2a_map,
                         w_b5a=10.0, horizons=('3d', '7d'), k_list=(1, 2, 3, 5, 10),
                         n_draws=200, n_rt_draws=30):
    """Evaluate B0, B1b, B1c, B2_log, B2_add, B3, B4, B5a, B5b, B6_st, B6_to, CAHM on one external corpus."""
    win28 = cc.AGE_WINDOWS['28d']
    idx28_all = np.flatnonzero((age_ext >= win28[0]) & (age_ext <= win28[1]))
    m28_to_rows = defaultdict(list)
    for ii in idx28_all:
        m28_to_rows[mix_ext[ii]].append(int(ii))
    m28_keys = sorted(m28_to_rows.keys())
    m28_set = set(m28_keys)

    y28_all = y_ext[idx28_all]; f28_all = f_ext[idx28_all]
    ss_tot_28 = float(np.sum((y28_all - np.mean(y28_all)) ** 2))
    r_all = np.log(np.maximum(y_ext, 0.5)) - np.log(np.maximum(f_ext, 0.5))
    e_all = y_ext - f_ext

    corp_out = dict(
        corpus=cname,
        n_rows_total=int(len(y_ext)),
        n_rows_28d=int(len(idx28_all)),
        n_unique_mixes_28d=len(m28_keys),
        zero_shot_28d=dict(
            MSE=float(np.mean((y28_all - f28_all) ** 2)),
            RMSE=float(math.sqrt(float(np.mean((y28_all - f28_all) ** 2)))),
            R2=float(1.0 - float(np.sum((y28_all - f28_all) ** 2)) / max(ss_tot_28, 1e-12)),
            mean_residual_MPa=float(np.mean(y28_all - f28_all)),
            mean_log_ratio=float(np.mean(r_all[idx28_all])),
            geom_strength_ratio=float(math.exp(float(np.mean(r_all[idx28_all])))),
        ),
        horizons={},
    )

    cf_methods = ['B0', 'B1b', 'B1c', 'B2_log', 'B2_add', 'B3', 'B4', 'B5b', 'B6_to', 'CAHM']
    rt_methods = ['B5a', 'B6_st']

    for wn in horizons:
        lo, hi = cc.AGE_WINDOWS[wn]
        idxE = np.flatnonzero((age_ext >= lo) & (age_ext <= hi))
        if len(idxE) < 5:
            corp_out['horizons'][wn] = dict(status='not_available', n_early_rows=int(len(idxE)))
            continue
        e_map = {}
        for ii in idxE:
            mk = mix_ext[ii]
            if mk not in e_map:
                e_map[mk] = int(ii)
        e_keys = sorted(e_map.keys())
        paired_keys = sorted(set(e_keys) & m28_set)
        par_b2l = par_b2l_map[wn]
        par_b2a = par_b2a_map[wn]

        h_out = dict(n_early_rows=int(len(idxE)), n_early_unique_mixes=len(e_keys),
                     n_paired_with_28d=len(paired_keys), distinct_mix={}, same_mix={})

        # Pre-generate n_draws nested permutations of e_keys
        rgen = cc.rng_for(f'e4_nested_{cname}_{wn}')
        perms = []
        for _ in range(n_draws):
            p = list(e_keys); rgen.shuffle(p); perms.append(p)

        for k in k_list:
            if len(e_keys) < k or (len(m28_keys) - min(k, len(paired_keys))) < 3:
                continue

            # Track per-draw MSE AND per-28d-mix MSE across draws (for mixture-cluster bootstrap!)
            draw_mse = {m: [] for m in cf_methods}
            draw_mse_rt = {m: [] for m in cf_methods + rt_methods}
            mix_sq_acc = {mk: {m: [] for m in cf_methods} for mk in m28_keys}
            mix_sq_rt = {mk: {m: [] for m in cf_methods + rt_methods} for mk in m28_keys}
            e5_acc = {m: {'cov95': [], 'width95': [], 'crps': []} for m in ('CAHM', 'B2_log', 'B0')}

            for dr in range(n_draws):
                chosen = perms[dr][:k]
                cset = set(chosen)
                cal_idx = np.array([e_map[mk] for mk in chosen], int)
                ev_mixes = [mk for mk in m28_keys if mk not in cset]
                ev_idx = np.array([ii for mk in ev_mixes for ii in m28_to_rows[mk]], int)
                # Build mix index slices for per-mix MSE accumulation
                y_cal = y_ext[cal_idx]; age_cal = age_ext[cal_idx]
                f_cal = f_ext[cal_idx]; f28_cal = f28_ext[cal_idx]
                r_cal = r_all[cal_idx]; e_cal = e_all[cal_idx]; Z_cal = Z_ext[cal_idx]

                y_ev = y_ext[ev_idx]; age_ev = age_ext[ev_idx]
                f_ev = f_ext[ev_idx]; Z_ev = Z_ext[ev_idx]

                preds = {}
                preds['B0'] = f_ev
                # B1b & B1c
                y28_mc = y_cal / cc.beta_cc_mc2010(age_cal, s=0.25)
                preds['B1b'] = float(np.mean(y28_mc / np.maximum(f28_cal, 0.5))) * f_ev
                y28_aci = y_cal / cc.beta_aci209(age_cal)
                preds['B1c'] = float(np.mean(y28_aci / np.maximum(f28_cal, 0.5))) * f_ev
                # B2_log & B2_add
                m2l, v2l = cc.predict_b2_scalar(r_cal, par_b2l)
                lm_b2l = cc.lognorm_pred_and_metrics(f_ev, np.full(len(ev_idx), m2l), np.full(len(ev_idx), v2l), y_ev)
                preds['B2_log'] = lm_b2l['y_mean']
                m2a, _ = cc.predict_b2_scalar(e_cal, par_b2a)
                preds['B2_add'] = f_ev + m2a
                # B3 ICM-GP
                pm3, pv3 = cc.icm_predict(Z_cal, age_cal, r_cal, Z_ev, age_ev, par_icm)
                preds['B3'] = cc.lognorm_pred_and_metrics(f_ev, pm3, pv3, y_ev)['y_mean']
                # CAHM
                pmc, pvc, _ = cc.cahm_predict(Z_cal, age_cal, r_cal, Z_ev, age_ev, par_cahm)
                lm_c = cc.lognorm_pred_and_metrics(f_ev, pmc, pvc, y_ev)
                preds['CAHM'] = lm_c['y_mean']
                # B4 (28d upper bound on k distinct 28d mixes)
                if all(mk in m28_set for mk in chosen):
                    c28_idx = np.array([m28_to_rows[mk][0] for mk in chosen], int)
                    pm4, pv4, _ = cc.cahm_predict(Z_ext[c28_idx], age_ext[c28_idx], r_all[c28_idx], Z_ev, age_ev, par_cahm)
                    preds['B4'] = cc.lognorm_pred_and_metrics(f_ev, pm4, pv4, y_ev)['y_mean']
                else:
                    # Sample k distinct 28d mixes disjoint from ev_mixes? If ev_mixes misses chosen, pick first k from m28_keys
                    p28 = list(m28_keys); cc.rng_for(f'e4_b4_{cname}_{wn}_k{k}_d{dr}').shuffle(p28)
                    c28_idx = np.array([m28_to_rows[mk][0] for mk in p28[:k]], int)
                    pm4, pv4, _ = cc.cahm_predict(Z_ext[c28_idx], age_ext[c28_idx], r_all[c28_idx], Z_ev, age_ev, par_cahm)
                    preds['B4'] = cc.lognorm_pred_and_metrics(f_ev, pm4, pv4, y_ev)['y_mean']
                # B5b & B6_to (fast)
                preds['B5b'] = cc.predict_b5b_finetune(X_bccd, y_bccd, X_ext[cal_idx], y_cal, X_ext[ev_idx],
                                                       n_extra_trees=10, seed=42, base_model=base_model)
                preds['B6_to'] = cc.predict_b6_target_only(X_ext[cal_idx], y_cal, X_ext[ev_idx], seed=42 + dr)

                # Heavy B5a & B6_st on matched subset dr < n_rt_draws (for k=3 and k=5, 10)
                do_rt = (dr < n_rt_draws and k in (1, 3, 5, 10))
                if do_rt:
                    preds['B5a'] = cc.predict_b5a_retrain(X_bccd, y_bccd, X_ext[cal_idx], y_cal, X_ext[ev_idx],
                                                          w=float(w_b5a), seed=42)
                    preds['B6_st'] = cc.predict_b5a_retrain(X_bccd, y_bccd, X_ext[cal_idx], y_cal, X_ext[ev_idx],
                                                            w=1.0, seed=42)

                # Uncertainty metrics
                v0 = par_cahm['Sigma_aa'] + par_cahm['tau_loc2'] + par_cahm['sig2'][2]
                lm_b0 = cc.lognorm_pred_and_metrics(f_ev, np.full(len(ev_idx), par_cahm['beta'][0]),
                                                    np.full(len(ev_idx), v0), y_ev)
                for mname, lm in (('CAHM', lm_c), ('B2_log', lm_b2l), ('B0', lm_b0)):
                    e5_acc[mname]['cov95'].append(float(np.mean(lm['cov95'])))
                    e5_acc[mname]['width95'].append(float(np.mean(lm['width95'])))
                    e5_acc[mname]['crps'].append(float(np.mean(lm['crps'])))

                # Accumulate draw-level MSE and per-mix MSE
                sq_by_m = {m: (y_ev - preds[m]) ** 2 for m in preds}
                for m in cf_methods:
                    draw_mse[m].append(float(np.mean(sq_by_m[m])))
                if do_rt:
                    for m in cf_methods + rt_methods:
                        draw_mse_rt[m].append(float(np.mean(sq_by_m[m])))

                # Per-mix breakdown for mixture-cluster bootstrap
                pos = 0
                for mk in ev_mixes:
                    cnt = len(m28_to_rows[mk])
                    for m in cf_methods:
                        mix_sq_acc[mk][m].append(float(np.mean(sq_by_m[m][pos:pos + cnt])))
                    if do_rt:
                        for m in cf_methods + rt_methods:
                            mix_sq_rt[mk][m].append(float(np.mean(sq_by_m[m][pos:pos + cnt])))
                    pos += cnt

            # Mixture-cluster bootstrap (B=2000) across all evaluated 28d mixes
            eval_mix_list = [mk for mk in m28_keys if len(mix_sq_acc[mk]['B0']) > 0]
            M_cf = np.array([[float(np.mean(mix_sq_acc[mk][m])) for m in cf_methods] for mk in eval_mix_list], float)
            bm_cf = cc.bootstrap_study_matrix(M_cf, key=f'e4_boot_{cname}_{wn}_k{k}', B=2000)
            b0_draw_mean = float(np.mean(draw_mse['B0']))
            var_y28 = float(np.var(y28_all))

            methods_sum = {}
            for j, m in enumerate(cf_methods):
                dm = float(np.mean(draw_mse[m]))
                methods_sum[m] = dict(
                    draw_mean_MSE=dm,
                    draw_iqr_MSE=[float(np.quantile(draw_mse[m], 0.25)), float(np.quantile(draw_mse[m], 0.75))],
                    mix_equal_MSE=float(np.mean(M_cf[:, j])),
                    mix_equal_MSE_ci95=cc.ci95(bm_cf[:, j]),
                    RMSE=float(math.sqrt(max(dm, 0.0))),
                    R2=float(1.0 - dm / max(var_y28, 1e-12)),
                    rel_reduction_vs_B0_pct=float(100.0 * (1.0 - dm / max(b0_draw_mean, 1e-12))),
                )

            # Paired CAHM - M diffs via mixture-cluster bootstrap
            jc = cf_methods.index('CAHM')
            paired_cf = {}
            for j, m in enumerate(cf_methods):
                if m == 'CAHM': continue
                bd = bm_cf[:, jc] - bm_cf[:, j]
                paired_cf[m] = dict(
                    delta_mix_MSE=float(np.mean(M_cf[:, jc] - M_cf[:, j])),
                    delta_mix_MSE_ci95=cc.ci95(bd),
                    delta_draw_MSE=float(np.mean(draw_mse['CAHM']) - np.mean(draw_mse[m])),
                    rel_delta_pct=float(100.0 * (np.mean(draw_mse['CAHM']) - np.mean(draw_mse[m])) / max(np.mean(draw_mse[m]), 1e-12)),
                    p_mix_boot_two_sided=float(cc.boot_pvalue_less0(bd)),
                )

            # Matched retraining summary if present
            rt_sum = None
            if len(draw_mse_rt['B5a']) > 0:
                rt_mix_list = [mk for mk in m28_keys if len(mix_sq_rt[mk]['B5a']) > 0]
                m_all_rt = cf_methods + rt_methods
                M_rt = np.array([[float(np.mean(mix_sq_rt[mk][m])) for m in m_all_rt] for mk in rt_mix_list], float)
                bm_rt = cc.bootstrap_study_matrix(M_rt, key=f'e4_rtboot_{cname}_{wn}_k{k}', B=2000)
                jcr = m_all_rt.index('CAHM')
                rt_sum = {
                    'n_matched_draws': len(draw_mse_rt['B5a']),
                    'draw_mean_MSE': {m: float(np.mean(draw_mse_rt[m])) for m in m_all_rt},
                    'paired_CAHM_minus': {
                        m: dict(
                            delta_mix_MSE=float(np.mean(M_rt[:, jcr] - M_rt[:, j])),
                            delta_mix_MSE_ci95=cc.ci95(bm_rt[:, jcr] - bm_rt[:, j]),
                            p_mix_boot_two_sided=float(cc.boot_pvalue_less0(bm_rt[:, jcr] - bm_rt[:, j])),
                        )
                        for j, m in enumerate(m_all_rt) if m in ('B5a', 'B6_st', 'B0', 'B1b', 'B2_log')
                    }
                }

            h_out['distinct_mix'][f'k{k}'] = dict(
                n_draws=n_draws, n_eval_mixes=len(eval_mix_list),
                methods=methods_sum,
                paired_CAHM_minus=paired_cf,
                matched_retraining=rt_sum,
                uncertainty={
                    m: dict(
                        cov95=float(np.mean(e5_acc[m]['cov95'])),
                        width95_MPa=float(np.mean(e5_acc[m]['width95'])),
                        crps_MPa=float(np.mean(e5_acc[m]['crps'])),
                    )
                    for m in ('CAHM', 'B2_log', 'B0')
                }
            )

            # Same-mix secondary (B0, B1a, B1b, B2_log, CAHM) for k <= len(paired_keys)
            if len(paired_keys) >= k:
                sm_acc = {m: [] for m in ('B0', 'B1a', 'B1b', 'B2_log', 'CAHM')}
                rgen_s = cc.rng_for(f'e4_same_{cname}_{wn}_k{k}')
                for _ in range(n_draws):
                    p = list(paired_keys); rgen_s.shuffle(p); ch = p[:k]
                    c_i = np.array([e_map[mk] for mk in ch], int)
                    e_i = np.array([m28_to_rows[mk][0] for mk in ch], int)
                    yc = y_ext[c_i]; ac = age_ext[c_i]; fc = f_ext[c_i]; f28c = f28_ext[c_i]
                    ye = y_ext[e_i]; ae = age_ext[e_i]; fe = f_ext[e_i]
                    sm_acc['B0'].append(float(np.mean((ye - fe) ** 2)))
                    y_b1a = yc / cc.beta_cc_mc2010(ac, s=0.25)
                    sm_acc['B1a'].append(float(np.mean((ye - y_b1a) ** 2)))
                    sm_acc['B1b'].append(float(np.mean((ye - float(np.mean(y_b1a / np.maximum(f28c, 0.5))) * fe) ** 2)))
                    m2l, v2l = cc.predict_b2_scalar(r_all[c_i], par_b2l)
                    sm_acc['B2_log'].append(float(np.mean((ye - cc.lognorm_pred_and_metrics(fe, np.full(k, m2l), np.full(k, v2l), ye)['y_mean']) ** 2)))
                    pmc, pvc, _ = cc.cahm_predict(Z_ext[c_i], ac, r_all[c_i], Z_ext[e_i], ae, par_cahm)
                    sm_acc['CAHM'].append(float(np.mean((ye - cc.lognorm_pred_and_metrics(fe, pmc, pvc, ye)['y_mean']) ** 2)))
                h_out['same_mix'][f'k{k}'] = {m: float(np.mean(sm_acc[m])) for m in sm_acc}

        corp_out['horizons'][wn] = h_out
    return corp_out

def _run_one_e4b_holdout(task):
    """Run one structural holdout group in BCCD: hold out ALL studies in held_studies, train strictly on remaining."""
    axis, gname, held_studies, w_b5a = task
    d = cc.load_harmonized_v11(dedup_uci=True)
    m_b = (d['ds'] == 'BCCD')
    X = d['X_all'][m_b]; y = d['y'][m_b]; age = d['age'][m_b]; g = d['g'][m_b]; mix_d1 = d['mix_d1'][m_b]
    mix_idx = d['mix_idx_all']
    age_idx = cc.BCCD_FEATURES_ALL.index('age_days')
    log_age_idx = cc.BCCD_FEATURES_ALL.index('log_age')

    held_set = set(held_studies)
    te_m = np.array([s in held_set for s in g], bool)
    tr_m = ~te_m
    X_tr, y_tr, age_tr, g_tr = X[tr_m], y[tr_m], age[tr_m], g[tr_m]
    X_te, y_te, age_te, g_te, mix_te = X[te_m], y[te_m], age[te_m], g[te_m], mix_d1[te_m]

    # Fit outer base HGB strictly on remaining studies
    pred_te, _ = cc.fit_predict_base(X_tr, y_tr, X_te, family='HGB', seed=777)
    X_te28 = X_te.copy(); X_te28[:, age_idx] = 28.0; X_te28[:, log_age_idx] = math.log(28.0)
    f28_te, _ = cc.fit_predict_base(X_tr, y_tr, X_te28, family='HGB', seed=777)

    # Inner 5-fold OOF strictly on remaining studies
    oof_tr = cc.compute_inner_oof(X_tr, y_tr, g_tr, family='HGB', seed=7770, n_splits=5, key=f'e4b_{axis}_{gname}')
    r_tr = np.log(np.maximum(y_tr, 0.5)) - np.log(np.maximum(oof_tr, 0.5))
    Z_tr, Z_te = cc.impute_scale(X_tr[:, mix_idx], X_te[:, mix_idx])

    par_cahm = cc.fit_cahm_reml(Z_tr, age_tr, r_tr, g_tr)
    par_b2l = {wn: cc.fit_bivariate_reml_exact(r_tr, age_tr, g_tr, cc.AGE_WINDOWS[wn]) for wn in ('3d', '7d')}

    methods = ['B0', 'B1b', 'B2_log', 'B5a', 'CAHM']
    win28 = cc.AGE_WINDOWS['28d']
    out_group = dict(
        axis=axis, group=gname, n_total_held_studies=len(held_studies),
        n_train_studies=len(set(g_tr.tolist())),
        cahm_min_eig=float(par_cahm['min_eig_train_blocks']),
        horizons={},
    )

    for wn in ('7d', '3d'):
        lo, hi = cc.AGE_WINDOWS[wn]
        el_s = []
        s_rows_info = {}
        for s in sorted(held_studies):
            ii = np.flatnonzero(g_te == s)
            i28 = ii[(age_te[ii] >= win28[0]) & (age_te[ii] <= win28[1])]
            iE = ii[(age_te[ii] >= lo) & (age_te[ii] <= hi)]
            m28_map = defaultdict(list)
            for row_i in i28:
                m28_map[mix_te[row_i]].append(int(row_i))
            e_map = {}
            for row_i in iE:
                if mix_te[row_i] not in e_map:
                    e_map[mix_te[row_i]] = int(row_i)
            ek = sorted(e_map.keys()); m28k = sorted(m28_map.keys())
            pk = set(ek) & set(m28k)
            if len(ek) >= 3 and (len(m28k) - min(3, len(pk))) >= 3:
                el_s.append(s)
                s_rows_info[s] = (ek, e_map, m28k, dict(m28_map))

        if len(el_s) == 0:
            out_group['horizons'][wn] = dict(n_eligible_studies=0, descriptive_only=True)
            continue

        mat = np.zeros((len(el_s), len(methods)), float)
        n_draws = 10  # 10 draws per study; all 5 methods including B5a evaluated on exact identical rows
        for si, s in enumerate(el_s):
            ek, e_map, m28k, m28_map = s_rows_info[s]
            rgen = cc.rng_for(f'e4b_draws_{axis}_{gname}_{wn}_{s}')
            acc = {m: [] for m in methods}
            for dr in range(n_draws):
                perm = list(ek); rgen.shuffle(perm); ch = perm[:3]; cset = set(ch)
                c_i = np.array([e_map[mk] for mk in ch], int)
                e_i = np.array([row_i for mk in m28k if mk not in cset for row_i in m28_map[mk]], int)
                yc = y_te[c_i]; ac = age_te[c_i]; fc = pred_te[c_i]; f28c = f28_te[c_i]
                rc = np.log(np.maximum(yc, 0.5)) - np.log(np.maximum(fc, 0.5))
                ye = y_te[e_i]; ae = age_te[e_i]; fe = pred_te[e_i]

                acc['B0'].append(float(np.mean((ye - fe) ** 2)))
                c_mc = float(np.mean((yc / cc.beta_cc_mc2010(ac, s=0.25)) / np.maximum(f28c, 0.5)))
                acc['B1b'].append(float(np.mean((ye - c_mc * fe) ** 2)))
                m2l, v2l = cc.predict_b2_scalar(rc, par_b2l[wn])
                lm2 = cc.lognorm_pred_and_metrics(fe, np.full(len(e_i), m2l), np.full(len(e_i), v2l), ye)
                acc['B2_log'].append(float(np.mean((ye - lm2['y_mean']) ** 2)))
                p5a = cc.predict_b5a_retrain(X_tr, y_tr, X_te[c_i], yc, X_te[e_i], w=float(w_b5a), seed=777)
                acc['B5a'].append(float(np.mean((ye - p5a) ** 2)))
                pmc, pvc, _ = cc.cahm_predict(Z_te[c_i], ac, rc, Z_te[e_i], ae, par_cahm)
                lmc = cc.lognorm_pred_and_metrics(fe, pmc, pvc, ye)
                acc['CAHM'].append(float(np.mean((ye - lmc['y_mean']) ** 2)))
            for j, m in enumerate(methods):
                mat[si, j] = float(np.mean(acc[m]))

        S = len(el_s)
        descriptive_only = bool(S < 8)
        b0_m = float(np.mean(mat[:, 0]))
        h_res = dict(
            n_eligible_studies=S,
            descriptive_only=descriptive_only,
            methods={
                m: dict(
                    study_equal_MSE=float(np.mean(mat[:, j])),
                    study_equal_RMSE=float(math.sqrt(max(float(np.mean(mat[:, j])), 0.0))),
                    rel_reduction_vs_B0_pct=float(100.0 * (1.0 - float(np.mean(mat[:, j])) / max(b0_m, 1e-12))),
                )
                for j, m in enumerate(methods)
            },
            paired_CAHM_minus={},
        )
        if not descriptive_only:
            bm = cc.bootstrap_study_matrix(mat, key=f'e4b_boot_{axis}_{gname}_{wn}', B=2000)
            jc = methods.index('CAHM')
            for j, m in enumerate(methods):
                if m == 'CAHM': continue
                bd = bm[:, jc] - bm[:, j]
                h_res['paired_CAHM_minus'][m] = dict(
                    delta_MSE=float(np.mean(mat[:, jc] - mat[:, j])),
                    delta_MSE_ci95=cc.ci95(bd),
                    p_boot_two_sided=float(cc.boot_pvalue_less0(bd)),
                    frac_studies_CAHM_better=float(np.mean(mat[:, jc] < mat[:, j])),
                )
        out_group['horizons'][wn] = h_res
    return out_group

def main():
    t0 = time.time()
    prereg_sha = cc.check_prereg_lock()

    # Load selected w* from E2 if available, else default 10.0 (consistent with pre-reg {1,10,100})
    w_b5a = 10.0
    e2p = cc.RES_DIR / 'e2_main_benchmark.json'
    if e2p.is_file():
        w_b5a = float(json.loads(e2p.read_text(encoding='utf-8'))['b5a_weight_selection']['selected_w'])

    # =========================================================================
    # PART A: E4 External Validation (BCCD -> UCI, GXRB, USDOT)
    # =========================================================================
    d = cc.load_harmonized_v11(dedup_uci=True)
    m_b = (d['ds'] == 'BCCD'); m_u = (d['ds'] == 'UCI')
    if '--e4b-only' not in sys.argv:
        print(f'=== PART A (E4): Training 100% dedup BCCD models (COMMON_FEATURES_EXT, w_b5a={w_b5a}) ===', flush=True)
        X_b, y_b, age_b, g_b = d['X_com'][m_b], d['y'][m_b], d['age'][m_b], d['g'][m_b]
        mix_idx_c = d['mix_idx_com']
        age_idx_c = cc.COMMON_FEATURES_EXT.index('age_days')
        lage_idx_c = cc.COMMON_FEATURES_EXT.index('log_age')

        # Inner 5-fold study-disjoint OOF strictly inside BCCD
        oof_b = cc.compute_inner_oof(X_b, y_b, g_b, family='HGB', seed=42, n_splits=5, key='e4_bccd_oof')
        r_b = np.log(np.maximum(y_b, 0.5)) - np.log(np.maximum(oof_b, 0.5))
        e_b = y_b - oof_b
        Z_b, _ = cc.impute_scale(X_b[:, mix_idx_c], X_b[:, mix_idx_c])

        par_cahm = cc.fit_cahm_reml(Z_b, age_b, r_b, g_b)
        par_icm = cc.fit_icm_gp_reml(Z_b, age_b, r_b, g_b, rank=2)
        par_b2l = {wn: cc.fit_bivariate_reml_exact(r_b, age_b, g_b, cc.AGE_WINDOWS[wn]) for wn in ('3d', '7d')}
        par_b2a = {wn: cc.fit_bivariate_reml_exact(e_b, age_b, g_b, cc.AGE_WINDOWS[wn]) for wn in ('3d', '7d')}
        _, base_model = cc.fit_predict_base(X_b, y_b, X_b[:2], family='HGB', seed=42)

        print(f'  BCCD CAHM fitted (min_eig={par_cahm["min_eig_train_blocks"]:.3e}), '
              f'B2 rho_7d={par_b2l["7d"]["rho"]:.4f} (boundary={par_b2l["7d"]["boundary_hit"]}), '
              f'rho_3d={par_b2l["3d"]["rho"]:.4f}', flush=True)

        gx = cc.load_external_csv('GXRB')
        us = cc.load_external_csv('USDOT')
        corpora = [
            ('UCI', d['X_com'][m_u], d['y'][m_u], d['age'][m_u], d['mix_10'][m_u], ('3d', '7d')),
            ('GXRB', gx['X_com'], gx['y'], gx['age'], gx['mix_10'], ('7d',)),
            ('USDOT', us['X_com'], us['y'], us['age'], us['mix_10'], ('3d', '7d')),
        ]

        e4_corpora = {}
        for cname, X_e, y_e, age_e, mix_e, hlist in corpora:
            print(f'  Evaluating external corpus {cname} (N={len(y_e)})...', flush=True)
            f_e = base_model.predict(X_e)
            X_e28 = X_e.copy(); X_e28[:, age_idx_c] = 28.0; X_e28[:, lage_idx_c] = math.log(28.0)
            f28_e = base_model.predict(X_e28)
            _, Z_e = cc.impute_scale(X_b[:, mix_idx_c], X_e[:, mix_idx_c])
            e4_corpora[cname] = eval_external_corpus(
                cname, X_e, y_e, age_e, mix_e, X_b, y_b, f_e, f28_e, Z_e, base_model,
                par_cahm, par_icm, par_b2l, par_b2a, w_b5a=w_b5a, horizons=hlist,
            )

        p3_summary = {}
        for cname in ('UCI', 'GXRB', 'USDOT'):
            c73 = e4_corpora[cname]['horizons']['7d']['distinct_mix']['k3']
            p3_summary[cname] = dict(
                B0_MSE=c73['methods']['B0']['draw_mean_MSE'],
                CAHM_MSE=c73['methods']['CAHM']['draw_mean_MSE'],
                rel_reduction_vs_B0_pct=c73['methods']['CAHM']['rel_reduction_vs_B0_pct'],
                CAHM_minus_B0=c73['paired_CAHM_minus']['B0'],
                CAHM_minus_B1b=c73['paired_CAHM_minus']['B1b'],
                CAHM_minus_B2_log=c73['paired_CAHM_minus']['B2_log'],
                CAHM_minus_B3=c73['paired_CAHM_minus']['B3'],
            )

        e4_out = dict(
            timestamp_utc=cc.utc_now(),
            prereg_sha256=prereg_sha,
            pythonhashseed=os.environ.get('PYTHONHASHSEED', 'unset'),
            runtime_sec=round(time.time() - t0, 2),
            bccd_source_params=dict(
                cahm=par_cahm,
                icm_min_eig=par_icm['min_eig_train_blocks'],
                b2_log=par_b2l,
                b2_add=par_b2a,
                w_b5a=w_b5a,
            ),
            primary_endpoint_P3_7d_k3=p3_summary,
            corpora=e4_corpora,
        )
        (cc.RES_DIR / 'e4_external_validation.json').write_text(json.dumps(e4_out, indent=2), encoding='utf-8')
        print('  SAVED e4_external_validation.json! P3 summary:', flush=True)
        for cname, v in p3_summary.items():
            print(f'    {cname:6s}: B0={v["B0_MSE"]:6.2f} -> CAHM={v["CAHM_MSE"]:6.2f} ({v["rel_reduction_vs_B0_pct"]:+5.1f}%), '
                  f'p_boot={v["CAHM_minus_B0"]["p_mix_boot_two_sided"]:.4g}', flush=True)

    # =========================================================================
    # PART B: E4b Within-BCCD Structural Extrapolation (Pre-Specified Groups)
    # =========================================================================
    print('=== PART B (E4b): Structural Extrapolation Holdouts across 12 CPU workers ===', flush=True)
    t_b = time.time()
    g_all = d['g'][m_b]
    studies = sorted(set(g_all.tolist()))
    aff = json.loads((cc.DATA_DIR / 'crossref_affiliations.json').read_text(encoding='utf-8'))['by_doi']

    # Build pre-specified group memberships
    scm_groups = defaultdict(list)
    reg_groups = defaultdict(list)
    geom_groups = defaultdict(list)
    temp_groups = defaultdict(list)

    for s in studies:
        ii = np.flatnonzero(g_all == s)
        s_scm = float(np.mean(d['scm_ratio'][m_b][ii]))
        s_fa = float(np.mean(d['fa_frac'][m_b][ii]))
        s_sl = float(np.mean(d['slag_frac'][m_b][ii]))
        s_sf = float(np.mean(d['sf_frac'][m_b][ii]))
        s_cc = float(np.mean(d['cc_ls_frac'][m_b][ii]))
        scm_groups[dominant_scm_class(s_fa, s_sl, s_sf, s_cc, s_scm)].append(s)

        reg = aff.get(s, {}).get('region', 'Unknown')
        if reg != 'Unknown':
            reg_groups[reg].append(s)

        cyl_frac = float(np.mean(d['is_cyl'][m_b][ii]))
        if cyl_frac >= 0.5:
            geom_groups['cylinder'].append(s)
        else:
            geom_groups['cube'].append(s)

        tc = d['temp_c'][m_b][ii]
        if np.any(np.isfinite(tc)):
            tmed = float(np.nanmedian(tc))
            if 18.0 <= tmed <= 24.0:
                temp_groups['standard_18_24C'].append(s)
            else:
                temp_groups['non_standard_temp'].append(s)

    tasks = []
    for axis, gmap in [
        ('scm_system', scm_groups),
        ('macro_region', reg_groups),
        ('specimen_geometry', geom_groups),
        ('curing_temp', temp_groups),
    ]:
        for gname in sorted(gmap.keys()):
            tasks.append((axis, gname, sorted(gmap[gname]), w_b5a))

    n_workers = min(12, os.cpu_count() or 4)
    holdout_results = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(_run_one_e4b_holdout, tasks):
            holdout_results.append(res)
            h7 = res['horizons'].get('7d', {})
            s7 = h7.get('n_eligible_studies', 0)
            if s7 > 0:
                m = h7['methods']
                print(f'  [{res["axis"]:17s} | {res["group"]:18s}] S_7d={s7:2d} (desc={h7["descriptive_only"]}): '
                      f'B0={m["B0"]["study_equal_MSE"]:6.1f}, B1b={m["B1b"]["study_equal_MSE"]:6.1f}, '
                      f'B2={m["B2_log"]["study_equal_MSE"]:6.1f}, B5a={m["B5a"]["study_equal_MSE"]:6.1f}, '
                      f'CAHM={m["CAHM"]["study_equal_MSE"]:6.1f} ({m["CAHM"]["rel_reduction_vs_B0_pct"]:+5.1f}%)', flush=True)

    e4b_out = dict(
        timestamp_utc=cc.utc_now(),
        prereg_sha256=prereg_sha,
        pythonhashseed=os.environ.get('PYTHONHASHSEED', 'unset'),
        runtime_sec=round(time.time() - t_b, 2),
        w_b5a=w_b5a,
        min_studies_for_inference=8,
        holdouts=holdout_results,
    )
    (cc.RES_DIR / 'e4b_structural_extrapolation.json').write_text(json.dumps(e4b_out, indent=2), encoding='utf-8')
    print('=== E4 & E4b COMPLETED in', round(time.time() - t0, 2), 's ===', flush=True)

if __name__ == '__main__':
    main()
