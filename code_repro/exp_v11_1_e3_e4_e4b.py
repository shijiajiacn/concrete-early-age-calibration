"""v11.1 Part 2 Experiments (Locked under PREREG_v11_1.sha256):
  - PART A (E4): 100% BLIND External Validation of CAHM-BMA (P3a UCI, P3b GXRB, P3c USDOT) +
                 CAHM-G, CAHM-L, B0..B6 + automatic BMA regime weight diagnostics w_G(k).
  - PART B (T1 & T2): Theorem 2 Finite-Sample Crossover Verification (n = 2..20) &
                      Online Sequential Day-0 -> Day-3 -> Day-7 -> Day-28 Calibration Trajectory
                      on BCCD (20x5 OOF), UCI, and USDOT.
  - PART C (T3 / E4b): All 15 Structural Extrapolation Holdouts comparing B0, B1b, B2_log, B5a,
                       CAHM-G, CAHM-L, CAHM-BMA.
Outputs:
  - v11_crossage/results/v11_1_e4_external.json
  - v11_crossage/results/v11_1_theorem2_and_online.json
  - v11_crossage/results/v11_1_e4b_structural.json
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

def dominant_scm_class(fa, slag, sf, ccls, scm_tot):
    if scm_tot < 0.02:
        return 'OPC_only'
    comps = {'fly_ash': fa, 'slag': slag, 'silica_fume': sf, 'clay_or_limestone': ccls}
    return max(comps.items(), key=lambda kv: kv[1])[0]

# =============================================================================
# PART A: E4 Blind External Validation (UCI, GXRB, USDOT)
# =============================================================================
def eval_external_corpus_v11_1(cname, X_ext, y_ext, age_ext, mix_ext,
                               X_bccd, y_bccd, f_ext, f28_ext, Z_ext, base_model,
                               par_G, par_L, par_icm, par_b2l_map, par_b2a_map,
                               w_b5a=10.0, horizons=('3d', '7d'), k_list=(1, 2, 3, 5, 10),
                               n_draws=200, n_rt_draws=30):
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
            mean_log_ratio=float(np.mean(r_all[idx28_all])),
            sd_log_ratio=float(np.std(r_all[idx28_all])),
        ),
        horizons={},
    )

    cf_methods = ['B0', 'B1b', 'B1c', 'B2_log', 'B2_add', 'B3', 'B4', 'B5b', 'B6_to',
                  'CAHM_G', 'CAHM_L', 'CAHM_BMA']
    rt_methods = ['B5a', 'B6_st']
    e5_methods = ['CAHM_BMA', 'CAHM_G', 'CAHM_L', 'B2_log', 'B0']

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
        par_b2l = par_b2l_map[wn]; par_b2a = par_b2a_map[wn]

        h_out = dict(n_early_rows=int(len(idxE)), n_early_unique_mixes=len(e_keys),
                     n_paired_with_28d=len(paired_keys),
                     mean_early_log_ratio=float(np.mean(r_all[idxE])),
                     sd_early_log_ratio=float(np.std(r_all[idxE])),
                     distinct_mix={}, same_mix={})

        rgen = cc.rng_for(f'e4_nested_{cname}_{wn}')
        perms = []
        for _ in range(n_draws):
            p = list(e_keys); rgen.shuffle(p); perms.append(p)

        v0_G = par_G['Sigma_aa'] + par_G['sig2'][2]
        m0_G = par_G['beta'][0]

        for k in k_list:
            if len(e_keys) < k or (len(m28_keys) - min(k, len(paired_keys))) < 3:
                continue

            draw_mse = {m: [] for m in cf_methods}
            draw_mse_rt = {m: [] for m in cf_methods + rt_methods}
            mix_sq_acc = {mk: {m: [] for m in cf_methods} for mk in m28_keys}
            mix_sq_rt = {mk: {m: [] for m in cf_methods + rt_methods} for mk in m28_keys}
            e5_acc = {m: {'cov95': [], 'width95': [], 'crps': []} for m in e5_methods}
            pit_bins = {m: np.zeros(20, int) for m in e5_methods}
            wg_draws = []; bf_draws = []

            for dr in range(n_draws):
                chosen = perms[dr][:k]; cset = set(chosen)
                cal_idx = np.array([e_map[mk] for mk in chosen], int)
                ev_mixes = [mk for mk in m28_keys if mk not in cset]
                ev_idx = np.array([ii for mk in ev_mixes for ii in m28_to_rows[mk]], int)

                y_cal = y_ext[cal_idx]; age_cal = age_ext[cal_idx]
                f_cal = f_ext[cal_idx]; f28_cal = f28_ext[cal_idx]
                r_cal = r_all[cal_idx]; e_cal = e_all[cal_idx]; Z_cal = Z_ext[cal_idx]
                y_ev = y_ext[ev_idx]; age_ev = age_ext[ev_idx]
                f_ev = f_ext[ev_idx]; Z_ev = Z_ext[ev_idx]

                preds = {'B0': f_ev}
                y28_mc = y_cal / cc.beta_cc_mc2010(age_cal, s=0.25)
                preds['B1b'] = float(np.mean(y28_mc / np.maximum(f28_cal, 0.5))) * f_ev
                y28_aci = y_cal / cc.beta_aci209(age_cal)
                preds['B1c'] = float(np.mean(y28_aci / np.maximum(f28_cal, 0.5))) * f_ev

                m2l, v2l = cc.predict_b2_scalar(r_cal, par_b2l)
                lm_b2l = cc.lognorm_pred_and_metrics(f_ev, np.full(len(ev_idx), m2l), np.full(len(ev_idx), v2l), y_ev)
                preds['B2_log'] = lm_b2l['y_mean']
                m2a, _ = cc.predict_b2_scalar(e_cal, par_b2a)
                preds['B2_add'] = f_ev + m2a

                pm3, pv3 = cc.icm_predict(Z_cal, age_cal, r_cal, Z_ev, age_ev, par_icm)
                preds['B3'] = cc.lognorm_pred_and_metrics(f_ev, pm3, pv3, y_ev)['y_mean']

                # CAHM-G, CAHM-L, and unified BLIND CAHM-BMA (exact 2-component mixture!)
                bma = cc.cahm_bma_predict(Z_cal, age_cal, r_cal, Z_ev, age_ev, par_G, par_L, pi_G=0.5)
                lm_G = cc.lognorm_pred_and_metrics(f_ev, bma['m_G'], bma['v_G'], y_ev)
                lm_L = cc.lognorm_pred_and_metrics(f_ev, bma['m_L'], bma['v_L'], y_ev)
                lm_BMA = cc.lognorm_mixture2_pred_and_metrics(
                    f_ev, bma['w_G'], bma['m_G'], bma['v_G'], bma['w_L'], bma['m_L'], bma['v_L'], y_ev
                )
                preds['CAHM_G'] = lm_G['y_mean']
                preds['CAHM_L'] = lm_L['y_mean']
                preds['CAHM_BMA'] = lm_BMA['y_mean']
                wg_draws.append(bma['w_G']); bf_draws.append(bma['log_bf_G_over_L'])

                # B4 same-age 28d upper bound (via CAHM-BMA on k distinct 28d mixes)
                if all(mk in m28_set for mk in chosen):
                    c28_idx = np.array([m28_to_rows[mk][0] for mk in chosen], int)
                else:
                    p28 = list(m28_keys); cc.rng_for(f'e4_b4_{cname}_{wn}_k{k}_d{dr}').shuffle(p28)
                    c28_idx = np.array([m28_to_rows[mk][0] for mk in p28[:k]], int)
                bma4 = cc.cahm_bma_predict(Z_ext[c28_idx], age_ext[c28_idx], r_all[c28_idx], Z_ev, age_ev, par_G, par_L, pi_G=0.5)
                lm4 = cc.lognorm_mixture2_pred_and_metrics(f_ev, bma4['w_G'], bma4['m_G'], bma4['v_G'],
                                                           bma4['w_L'], bma4['m_L'], bma4['v_L'], y_ev)
                preds['B4'] = lm4['y_mean']

                preds['B5b'] = cc.predict_b5b_finetune(X_bccd, y_bccd, X_ext[cal_idx], y_cal, X_ext[ev_idx],
                                                       n_extra_trees=10, seed=42, base_model=base_model)
                preds['B6_to'] = cc.predict_b6_target_only(X_ext[cal_idx], y_cal, X_ext[ev_idx], seed=42 + dr)

                do_rt = (dr < n_rt_draws and k in (1, 3, 5, 10))
                if do_rt:
                    preds['B5a'] = cc.predict_b5a_retrain(X_bccd, y_bccd, X_ext[cal_idx], y_cal, X_ext[ev_idx],
                                                          w=float(w_b5a), seed=42)
                    preds['B6_st'] = cc.predict_b5a_retrain(X_bccd, y_bccd, X_ext[cal_idx], y_cal, X_ext[ev_idx],
                                                            w=1.0, seed=42)

                lm_b0 = cc.lognorm_pred_and_metrics(f_ev, np.full(len(ev_idx), m0_G), np.full(len(ev_idx), v0_G), y_ev)
                for mn, lm in (('CAHM_BMA', lm_BMA), ('CAHM_G', lm_G), ('CAHM_L', lm_L), ('B2_log', lm_b2l), ('B0', lm_b0)):
                    e5_acc[mn]['cov95'].append(float(np.mean(lm['cov95'])))
                    e5_acc[mn]['width95'].append(float(np.mean(lm['width95'])))
                    e5_acc[mn]['crps'].append(float(np.mean(lm['crps'])))
                    bins = np.clip((lm['pit'] * 20).astype(int), 0, 19)
                    for b_id in bins:
                        pit_bins[mn][b_id] += 1

                sq_by_m = {m: (y_ev - preds[m]) ** 2 for m in preds}
                for m in cf_methods:
                    draw_mse[m].append(float(np.mean(sq_by_m[m])))
                if do_rt:
                    for m in cf_methods + rt_methods:
                        draw_mse_rt[m].append(float(np.mean(sq_by_m[m])))

                pos = 0
                for mk in ev_mixes:
                    cnt = len(m28_to_rows[mk])
                    for m in cf_methods:
                        mix_sq_acc[mk][m].append(float(np.mean(sq_by_m[m][pos:pos + cnt])))
                    if do_rt:
                        for m in cf_methods + rt_methods:
                            mix_sq_rt[mk][m].append(float(np.mean(sq_by_m[m][pos:pos + cnt])))
                    pos += cnt

            eval_mix_list = [mk for mk in m28_keys if len(mix_sq_acc[mk]['B0']) > 0]
            M_cf = np.array([[float(np.mean(mix_sq_acc[mk][m])) for m in cf_methods] for mk in eval_mix_list], float)
            bm_cf = cc.bootstrap_study_matrix(M_cf, key=f'v11_1_e4_boot_{cname}_{wn}_k{k}', B=2000)
            b0_dm = float(np.mean(draw_mse['B0']))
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
                    rel_reduction_vs_B0_pct=float(100.0 * (1.0 - dm / max(b0_dm, 1e-12))),
                )

            jb = cf_methods.index('CAHM_BMA')
            paired_bma = {}
            for j, m in enumerate(cf_methods):
                if m == 'CAHM_BMA': continue
                bd = bm_cf[:, jb] - bm_cf[:, j]
                paired_bma[m] = dict(
                    delta_mix_MSE=float(np.mean(M_cf[:, jb] - M_cf[:, j])),
                    delta_mix_MSE_ci95=cc.ci95(bd),
                    delta_draw_MSE=float(np.mean(draw_mse['CAHM_BMA']) - np.mean(draw_mse[m])),
                    rel_delta_pct=float(100.0 * (np.mean(draw_mse['CAHM_BMA']) - np.mean(draw_mse[m])) / max(np.mean(draw_mse[m]), 1e-12)),
                    p_mix_boot_two_sided=float(cc.boot_pvalue_less0(bd)),
                )

            rt_sum = None
            if len(draw_mse_rt['B5a']) > 0:
                rt_mix_list = [mk for mk in m28_keys if len(mix_sq_rt[mk]['B5a']) > 0]
                m_all_rt = cf_methods + rt_methods
                M_rt = np.array([[float(np.mean(mix_sq_rt[mk][m])) for m in m_all_rt] for mk in rt_mix_list], float)
                bm_rt = cc.bootstrap_study_matrix(M_rt, key=f'v11_1_e4_rtboot_{cname}_{wn}_k{k}', B=2000)
                jbr = m_all_rt.index('CAHM_BMA')
                rt_sum = dict(
                    n_matched_draws=len(draw_mse_rt['B5a']),
                    draw_mean_MSE={m: float(np.mean(draw_mse_rt[m])) for m in m_all_rt},
                    paired_CAHM_BMA_minus={
                        m: dict(
                            delta_mix_MSE=float(np.mean(M_rt[:, jbr] - M_rt[:, j])),
                            delta_mix_MSE_ci95=cc.ci95(bm_rt[:, jbr] - bm_rt[:, j]),
                            p_mix_boot_two_sided=float(cc.boot_pvalue_less0(bm_rt[:, jbr] - bm_rt[:, j])),
                        )
                        for j, m in enumerate(m_all_rt) if m in ('B5a', 'B6_st', 'B0', 'B1b', 'B2_log', 'CAHM_G', 'CAHM_L')
                    }
                )

            h_out['distinct_mix'][f'k{k}'] = dict(
                n_draws=n_draws, n_eval_mixes=len(eval_mix_list),
                bma_posterior_weight_G=dict(
                    mean=float(np.mean(wg_draws)), sd=float(np.std(wg_draws)),
                    median=float(np.median(wg_draws)),
                    iqr=[float(np.quantile(wg_draws, 0.25)), float(np.quantile(wg_draws, 0.75))],
                    mean_log_bf_G_over_L=float(np.mean(bf_draws)),
                    frac_draws_prefer_G=float(np.mean(np.asarray(wg_draws) > 0.5)),
                ),
                methods=methods_sum,
                paired_CAHM_BMA_minus=paired_bma,
                matched_retraining=rt_sum,
                uncertainty={
                    mn: dict(
                        cov95=float(np.mean(e5_acc[mn]['cov95'])),
                        width95_MPa=float(np.mean(e5_acc[mn]['width95'])),
                        crps_MPa=float(np.mean(e5_acc[mn]['crps'])),
                        pit_20bins=[float(x / max(int(np.sum(pit_bins[mn])), 1)) for x in pit_bins[mn]],
                    )
                    for mn in e5_methods
                }
            )
        corp_out['horizons'][wn] = h_out
    return corp_out

# =============================================================================
# PART B: T1 (Theorem 2 Crossover) & T2 (Online Day 0 -> 3 -> 7 -> 28 Trajectory)
# =============================================================================
def run_theorem2_and_online_external(cname, y_ext, age_ext, mix_ext, f_ext, f28_ext, Z_ext,
                                     par_G, par_L, par_b2l_map, n_draws=200):
    """Evaluate T1 (Theorem 2 finite-sample crossover n=2..20) & T2 (Day 0->3->7->28 trajectory)
    on an external corpus (UCI or USDOT) using strictly BCCD-trained parameters."""
    win3 = cc.AGE_WINDOWS['3d']; win7 = cc.AGE_WINDOWS['7d']; win28 = cc.AGE_WINDOWS['28d']
    idx3 = np.flatnonzero((age_ext >= win3[0]) & (age_ext <= win3[1]))
    idx7 = np.flatnonzero((age_ext >= win7[0]) & (age_ext <= win7[1]))
    idx28 = np.flatnonzero((age_ext >= win28[0]) & (age_ext <= win28[1]))

    e3_map = {}; e7_map = {}; m28_to_rows = defaultdict(list)
    for ii in idx3:
        if mix_ext[ii] not in e3_map: e3_map[mix_ext[ii]] = int(ii)
    for ii in idx7:
        if mix_ext[ii] not in e7_map: e7_map[mix_ext[ii]] = int(ii)
    for ii in idx28:
        m28_to_rows[mix_ext[ii]].append(int(ii))

    k3_keys = sorted(e3_map.keys())
    k7_keys = sorted(e7_map.keys())
    m28_keys = sorted(m28_to_rows.keys())
    paired_3728 = sorted(set(k3_keys) & set(k7_keys) & set(m28_keys))
    r_all = np.log(np.maximum(y_ext, 0.5)) - np.log(np.maximum(f_ext, 0.5))

    # --- T1: Theorem 2 Crossover over budgets n in {2, 4, 6, 10, 14, 20} ---
    # Design uses n distinct mixes split into n1 at 3d and n2 at 7d (mutually disjoint calibration
    # mixes AND strictly disjoint from evaluated 28d mixes!), testing analytical Theorem-2 split!
    budgets = (2, 4, 6, 10, 14, 20)
    t2_theory = cc.theorem2_exact_allocation(par_G, t1=3.0, t2=7.0, budgets=budgets)
    t2_by_n = {c['n']: c for c in t2_theory['curve']}

    t1_out = dict(
        corpus=cname,
        n_3d_mixes=len(k3_keys), n_7d_mixes=len(k7_keys), n_28d_mixes=len(m28_keys),
        n_paired_3728=len(paired_3728),
        theorem2_bccd_prediction=t2_theory,
        budgets={},
    )
    strategies = ['all_3d', 'all_7d', 'split_50_50', 'theorem2_opt']

    for n in budgets:
        # Check feasibility: need n distinct 3d mixes (for all_3d), n distinct 7d mixes (for all_7d),
        # and at least 3 remaining disjoint 28d mixes.
        if len(k3_keys) < n or len(k7_keys) < n or (len(m28_keys) - n) < 3:
            continue
        opt_n3 = t2_by_n[n]['opt_n1']; opt_n7 = t2_by_n[n]['opt_n2']
        half_n3 = n // 2; half_n7 = n - half_n3

        strat_splits = dict(
            all_3d=(n, 0),
            all_7d=(0, n),
            split_50_50=(half_n3, half_n7),
            theorem2_opt=(opt_n3, opt_n7),
        )
        # Evaluate under BOTH CAHM-G (direct Theorem 2 model) and CAHM-BMA (flagship!)
        res_by_model = {}
        for m_lbl in ('CAHM_G', 'CAHM_BMA'):
            draw_mse = {st: [] for st in strategies}
            mix_acc = {mk: {st: [] for st in strategies} for mk in m28_keys}
            rgen = cc.rng_for(f'v11_1_t2_{cname}_n{n}')
            for dr in range(n_draws):
                p3 = list(k3_keys); rgen.shuffle(p3)
                p7 = list(k7_keys); rgen.shuffle(p7)
                # Build disjoint evaluation 28d set common to ALL 4 strategies on this draw!
                # Wait: to guarantee IDENTICAL 28d evaluation rows across all 4 strategies:
                # choose n calibration mixes from k3 (first n3) and n from k7 (excluding chosen 3d mixes)!
                # Wait: even cleaner — exclude ALL mixes that appear in any of the 4 calibration sets?
                # Better: draw n mixes from paired_3728 if len >= n, else draw disjoint sets and intersect eval!
                if len(paired_3728) >= n:
                    pp = list(paired_3728); rgen.shuffle(pp)
                    cal_mixes = pp[:n]; cset = set(cal_mixes)
                    ev_mixes = [mk for mk in m28_keys if mk not in cset]
                    ev_idx = np.array([ii for mk in ev_mixes for ii in m28_to_rows[mk]], int)
                    def get_cal_idx(n3, n7):
                        c3 = [e3_map[mk] for mk in cal_mixes[:n3]]
                        c7 = [e7_map[mk] for mk in cal_mixes[n3:n3+n7]]
                        return np.array(c3 + c7, int)
                else:
                    # Fallback if fewer than n paired mixes: pick n from k3 and n from k7 disjointly
                    c3_all = p3[:n]
                    c7_all = [mk for mk in p7 if mk not in set(c3_all)][:n]
                    if len(c7_all) < n:
                        c7_all = p7[:n]
                    excl = set(c3_all) | set(c7_all)
                    ev_mixes = [mk for mk in m28_keys if mk not in excl]
                    if len(ev_mixes) < 3:
                        continue
                    ev_idx = np.array([ii for mk in ev_mixes for ii in m28_to_rows[mk]], int)
                    def get_cal_idx(n3, n7):
                        c3 = [e3_map[mk] for mk in c3_all[:n3]]
                        c7 = [e7_map[mk] for mk in c7_all[:n7]]
                        return np.array(c3 + c7, int)

                y_ev = y_ext[ev_idx]; age_ev = age_ext[ev_idx]; f_ev = f_ext[ev_idx]; Z_ev = Z_ext[ev_idx]
                for st in strategies:
                    n3, n7 = strat_splits[st]
                    c_idx = get_cal_idx(n3, n7)
                    if m_lbl == 'CAHM_G':
                        pm, pv, _, _ = cc.cahm_predict_with_lml(Z_ext[c_idx], age_ext[c_idx], r_all[c_idx], Z_ev, age_ev, par_G)
                        yh = cc.lognorm_pred_and_metrics(f_ev, pm, pv, y_ev)['y_mean']
                    else:
                        bma = cc.cahm_bma_predict(Z_ext[c_idx], age_ext[c_idx], r_all[c_idx], Z_ev, age_ev, par_G, par_L, pi_G=0.5)
                        yh = cc.lognorm_mixture2_pred_and_metrics(f_ev, bma['w_G'], bma['m_G'], bma['v_G'],
                                                                  bma['w_L'], bma['m_L'], bma['v_L'], y_ev)['y_mean']
                    sq = (y_ev - yh) ** 2
                    draw_mse[st].append(float(np.mean(sq)))
                    pos = 0
                    for mk in ev_mixes:
                        cnt = len(m28_to_rows[mk])
                        mix_acc[mk][st].append(float(np.mean(sq[pos:pos+cnt])))
                        pos += cnt

            ev_m = [mk for mk in m28_keys if len(mix_acc[mk]['all_7d']) > 0]
            M = np.array([[float(np.mean(mix_acc[mk][st])) for st in strategies] for mk in ev_m], float)
            bm = cc.bootstrap_study_matrix(M, key=f'v11_1_t2boot_{cname}_{m_lbl}_n{n}', B=2000)
            j7 = strategies.index('all_7d')
            st_sum = {}
            for j, st in enumerate(strategies):
                st_sum[st] = dict(
                    split=list(strat_splits[st]),
                    draw_mean_MSE=float(np.mean(draw_mse[st])),
                    mix_equal_MSE=float(np.mean(M[:, j])),
                    mix_equal_MSE_ci95=cc.ci95(bm[:, j]),
                )
            diffs_vs_all7d = {}
            for j, st in enumerate(strategies):
                if st == 'all_7d': continue
                bd = bm[:, j] - bm[:, j7]
                diffs_vs_all7d[st] = dict(
                    delta_mix_MSE=float(np.mean(M[:, j] - M[:, j7])),
                    delta_mix_MSE_ci95=cc.ci95(bd),
                    p_mix_boot_two_sided=float(cc.boot_pvalue_less0(bd)),
                )
            res_by_model[m_lbl] = dict(strategies=st_sum, paired_minus_all_7d=diffs_vs_all7d)
        t1_out['budgets'][f'n{n}'] = res_by_model

    # --- T2: Online Sequential Day 0 -> Day 3 -> Day 7 (3d+7d & 7d-only) -> Day 28 (k=3 trial mixes) ---
    stages = ['Day0_zero_shot', 'Day3_3d_only', 'Day7_7d_only', 'Day7_cumul_3d_7d', 'Day28_cumul_3d_7d_28d', 'Day28_28d_only']
    t2_out = dict(corpus=cname, k_trial_mixes=3, n_paired_3728=len(paired_3728), stages={})
    if len(paired_3728) >= 3 and (len(m28_keys) - 3) >= 3:
        rgen = cc.rng_for(f'v11_1_online_{cname}')
        # Track CAHM_BMA, CAHM_G, CAHM_L, B2_log (at single ages)
        acc_m = {st: {f: [] for f in ('mse', 'cov95', 'width95', 'crps', 'w_G')} for st in stages}
        mix_mse = {mk: {st: [] for st in stages} for mk in m28_keys}
        acc_G = {st: [] for st in stages}
        acc_L = {st: [] for st in stages}
        for dr in range(n_draws):
            pp = list(paired_3728); rgen.shuffle(pp)
            ch = pp[:3]; cset = set(ch)
            ev_mixes = [mk for mk in m28_keys if mk not in cset]
            ev_idx = np.array([ii for mk in ev_mixes for ii in m28_to_rows[mk]], int)
            c3 = np.array([e3_map[mk] for mk in ch], int)
            c7 = np.array([e7_map[mk] for mk in ch], int)
            c28 = np.array([m28_to_rows[mk][0] for mk in ch], int)
            stage_cals = {
                'Day0_zero_shot': np.zeros(0, int),
                'Day3_3d_only': c3,
                'Day7_7d_only': c7,
                'Day7_cumul_3d_7d': np.r_[c3, c7],
                'Day28_cumul_3d_7d_28d': np.r_[c3, c7, c28],
                'Day28_28d_only': c28,
            }
            y_ev = y_ext[ev_idx]; age_ev = age_ext[ev_idx]; f_ev = f_ext[ev_idx]; Z_ev = Z_ext[ev_idx]
            for st in stages:
                ci = stage_cals[st]
                if len(ci) == 0:
                    bma = cc.cahm_bma_predict(np.zeros((0, Z_ext.shape[1])), np.zeros(0), np.zeros(0),
                                              Z_ev, age_ev, par_G, par_L, pi_G=0.5)
                    # Day 0 zero-shot point prediction = f_ev, with CAHM-BMA prior predictive interval!
                    lm = cc.lognorm_mixture2_pred_and_metrics(f_ev, bma['w_G'], bma['m_G'], bma['v_G'],
                                                              bma['w_L'], bma['m_L'], bma['v_L'], y_ev)
                    sq = (y_ev - f_ev) ** 2
                    sq_G = sq; sq_L = sq
                else:
                    bma = cc.cahm_bma_predict(Z_ext[ci], age_ext[ci], r_all[ci], Z_ev, age_ev, par_G, par_L, pi_G=0.5)
                    lm = cc.lognorm_mixture2_pred_and_metrics(f_ev, bma['w_G'], bma['m_G'], bma['v_G'],
                                                              bma['w_L'], bma['m_L'], bma['v_L'], y_ev)
                    sq = (y_ev - lm['y_mean']) ** 2
                    sq_G = (y_ev - cc.lognorm_pred_and_metrics(f_ev, bma['m_G'], bma['v_G'], y_ev)['y_mean']) ** 2
                    sq_L = (y_ev - cc.lognorm_pred_and_metrics(f_ev, bma['m_L'], bma['v_L'], y_ev)['y_mean']) ** 2
                acc_m[st]['mse'].append(float(np.mean(sq)))
                acc_m[st]['cov95'].append(float(np.mean(lm['cov95'])))
                acc_m[st]['width95'].append(float(np.mean(lm['width95'])))
                acc_m[st]['crps'].append(float(np.mean(lm['crps'])))
                acc_m[st]['w_G'].append(bma['w_G'])
                acc_G[st].append(float(np.mean(sq_G)))
                acc_L[st].append(float(np.mean(sq_L)))
                pos = 0
                for mk in ev_mixes:
                    cnt = len(m28_to_rows[mk])
                    mix_mse[mk][st].append(float(np.mean(sq[pos:pos+cnt])))
                    pos += cnt

        ev_m = [mk for mk in m28_keys if len(mix_mse[mk]['Day0_zero_shot']) > 0]
        M_on = np.array([[float(np.mean(mix_mse[mk][st])) for st in stages] for mk in ev_m], float)
        bm_on = cc.bootstrap_study_matrix(M_on, key=f'v11_1_onboot_{cname}', B=2000)
        for j, st in enumerate(stages):
            t2_out['stages'][st] = dict(
                CAHM_BMA_MSE=float(np.mean(acc_m[st]['mse'])),
                CAHM_BMA_RMSE=float(math.sqrt(max(float(np.mean(acc_m[st]['mse'])), 0.0))),
                CAHM_BMA_mix_MSE_ci95=cc.ci95(bm_on[:, j]),
                CAHM_G_MSE=float(np.mean(acc_G[st])),
                CAHM_L_MSE=float(np.mean(acc_L[st])),
                cov95=float(np.mean(acc_m[st]['cov95'])),
                width95_MPa=float(np.mean(acc_m[st]['width95'])),
                crps_MPa=float(np.mean(acc_m[st]['crps'])),
                mean_w_G=float(np.mean(acc_m[st]['w_G'])),
            )
        # Paired Day7_cumul_3d_7d vs Day7_7d_only and Day3_3d_only vs Day0
        for lhs, rhs in [('Day3_3d_only', 'Day0_zero_shot'),
                         ('Day7_cumul_3d_7d', 'Day7_7d_only'),
                         ('Day7_cumul_3d_7d', 'Day3_3d_only'),
                         ('Day7_cumul_3d_7d', 'Day0_zero_shot')]:
            jl, jr = stages.index(lhs), stages.index(rhs)
            bd = bm_on[:, jl] - bm_on[:, jr]
            t2_out[f'paired_{lhs}_minus_{rhs}'] = dict(
                delta_mix_MSE=float(np.mean(M_on[:, jl] - M_on[:, jr])),
                delta_mix_MSE_ci95=cc.ci95(bd),
                p_mix_boot_two_sided=float(cc.boot_pvalue_less0(bd)),
            )
    return t1_out, t2_out

def run_theorem2_and_online_bccd():
    """Evaluate T1 (Theorem 2 crossover) and T2 (Online Day 0->3->7->28 trajectory) strictly
    out-of-fold across the 20x5 BCCD outer CV cache."""
    d = cc.load_harmonized_v11(dedup_uci=True)
    m_b = (d['ds'] == 'BCCD')
    y = d['y'][m_b]; age = d['age'][m_b]; g = d['g'][m_b]; mix_d1 = d['mix_d1'][m_b]
    with (cc.RES_DIR / 'cache_outer_20x5.pkl').open('rb') as f:
        c_main = pickle.load(f)
    with (cc.RES_DIR / 'cache_cahm_g_20x5.pkl').open('rb') as f:
        c_g = pickle.load(f)
    g_map = {(r['rep'], r['fold']): r for r in c_g['folds']}
    fold_by_rs = {}
    for fr in c_main['folds']:
        gr = g_map[(fr['rep'], fr['fold'])]
        fm = dict(pred_te=fr['pred_te'], Z_te=fr['Z_te'], par_G=gr['par_cahm_G'], par_L=fr['par_cahm'],
                  loc_map={int(gi): lp for lp, gi in enumerate(fr['te_idx'])})
        for s in fr['te_studies']:
            fold_by_rs[(fr['rep'], s)] = fm

    win3 = cc.AGE_WINDOWS['3d']; win7 = cc.AGE_WINDOWS['7d']; win28 = cc.AGE_WINDOWS['28d']
    studies = sorted(set(g.tolist()))
    s_maps = {}
    for s in studies:
        ii = np.flatnonzero(g == s)
        e3 = {}; e7 = {}; m28 = defaultdict(list)
        for idx in ii:
            a = age[idx]; mk = mix_d1[idx]
            if win3[0] <= a <= win3[1] and mk not in e3: e3[mk] = int(idx)
            if win7[0] <= a <= win7[1] and mk not in e7: e7[mk] = int(idx)
            if win28[0] <= a <= win28[1]: m28[mk].append(int(idx))
        p3728 = sorted(set(e3.keys()) & set(e7.keys()) & set(m28.keys()))
        s_maps[s] = dict(e3=e3, e7=e7, m28=dict(m28), m28k=sorted(m28.keys()), p3728=p3728)

    # T2 Online Sequential on BCCD: all studies with >= 3 paired {3d, 7d, 28d} mixes AND >= 3 remaining 28d mixes
    el_on = [s for s in studies if len(s_maps[s]['p3728']) >= 3 and (len(s_maps[s]['m28k']) - 3) >= 3]
    stages = ['Day0_zero_shot', 'Day3_3d_only', 'Day7_7d_only', 'Day7_cumul_3d_7d', 'Day28_cumul_3d_7d_28d', 'Day28_28d_only']
    mat_bma = np.zeros((len(el_on), len(stages)), float)
    mat_G = np.zeros((len(el_on), len(stages)), float)
    mat_L = np.zeros((len(el_on), len(stages)), float)
    e5_st = {st: np.zeros((len(el_on), 4), float) for st in stages}  # cov95, width95, crps, w_G

    for si, s in enumerate(el_on):
        sm = s_maps[s]; p3728 = sm['p3728']; m28 = sm['m28']; m28k = sm['m28k']
        acc = {st: [[], [], [], [], [], [], []] for st in stages}  # bma, G, L, cov, wid, crps, wg
        for rep in range(20):
            fm = fold_by_rs[(rep, s)]
            loc = fm['loc_map']; pred_te = fm['pred_te']; Z_te = fm['Z_te']
            par_G = fm['par_G']; par_L = fm['par_L']
            rgen = cc.rng_for(f'v11_1_bccd_on_r{rep}_s{s}')
            for dr in range(20):
                pp = list(p3728); rgen.shuffle(pp); ch = pp[:3]; cset = set(ch)
                ev_idx = np.array([ii for mk in m28k if mk not in cset for ii in m28[mk]], int)
                ev_loc = np.array([loc[int(i)] for i in ev_idx], int)
                c3 = np.array([sm['e3'][mk] for mk in ch], int)
                c7 = np.array([sm['e7'][mk] for mk in ch], int)
                c28 = np.array([m28[mk][0] for mk in ch], int)
                y_ev = y[ev_idx]; age_ev = age[ev_idx]; f_ev = pred_te[ev_loc]; Z_ev = Z_te[ev_loc]
                st_cals = {
                    'Day0_zero_shot': np.zeros(0, int),
                    'Day3_3d_only': c3,
                    'Day7_7d_only': c7,
                    'Day7_cumul_3d_7d': np.r_[c3, c7],
                    'Day28_cumul_3d_7d_28d': np.r_[c3, c7, c28],
                    'Day28_28d_only': c28,
                }
                for st in stages:
                    ci = st_cals[st]
                    if len(ci) == 0:
                        bma = cc.cahm_bma_predict(np.zeros((0, Z_te.shape[1])), np.zeros(0), np.zeros(0),
                                                  Z_ev, age_ev, par_G, par_L, pi_G=0.5)
                        lm = cc.lognorm_mixture2_pred_and_metrics(f_ev, bma['w_G'], bma['m_G'], bma['v_G'],
                                                                  bma['w_L'], bma['m_L'], bma['v_L'], y_ev)
                        mse_b = float(np.mean((y_ev - f_ev) ** 2))
                        mse_g = mse_b; mse_l = mse_b
                    else:
                        cl = np.array([loc[int(i)] for i in ci], int)
                        rc = np.log(np.maximum(y[ci], 0.5)) - np.log(np.maximum(pred_te[cl], 0.5))
                        bma = cc.cahm_bma_predict(Z_te[cl], age[ci], rc, Z_ev, age_ev, par_G, par_L, pi_G=0.5)
                        lm = cc.lognorm_mixture2_pred_and_metrics(f_ev, bma['w_G'], bma['m_G'], bma['v_G'],
                                                                  bma['w_L'], bma['m_L'], bma['v_L'], y_ev)
                        mse_b = float(np.mean((y_ev - lm['y_mean']) ** 2))
                        mse_g = float(np.mean((y_ev - cc.lognorm_pred_and_metrics(f_ev, bma['m_G'], bma['v_G'], y_ev)['y_mean']) ** 2))
                        mse_l = float(np.mean((y_ev - cc.lognorm_pred_and_metrics(f_ev, bma['m_L'], bma['v_L'], y_ev)['y_mean']) ** 2))
                    acc[st][0].append(mse_b); acc[st][1].append(mse_g); acc[st][2].append(mse_l)
                    acc[st][3].append(float(np.mean(lm['cov95']))); acc[st][4].append(float(np.mean(lm['width95'])))
                    acc[st][5].append(float(np.mean(lm['crps']))); acc[st][6].append(bma['w_G'])
        for j, st in enumerate(stages):
            mat_bma[si, j] = float(np.mean(acc[st][0]))
            mat_G[si, j] = float(np.mean(acc[st][1]))
            mat_L[si, j] = float(np.mean(acc[st][2]))
            e5_st[st][si] = [float(np.mean(acc[st][3])), float(np.mean(acc[st][4])),
                             float(np.mean(acc[st][5])), float(np.mean(acc[st][6]))]

    bm_bma = cc.bootstrap_study_matrix(mat_bma, key='v11_1_bccd_on_boot', B=2000)
    bccd_online = dict(corpus='BCCD_20x5_OOF', n_eligible_studies=len(el_on), k_trial_mixes=3, stages={})
    for j, st in enumerate(stages):
        bccd_online['stages'][st] = dict(
            CAHM_BMA_MSE=float(np.mean(mat_bma[:, j])),
            CAHM_BMA_RMSE=float(math.sqrt(max(float(np.mean(mat_bma[:, j])), 0.0))),
            CAHM_BMA_MSE_ci95=cc.ci95(bm_bma[:, j]),
            CAHM_G_MSE=float(np.mean(mat_G[:, j])),
            CAHM_L_MSE=float(np.mean(mat_L[:, j])),
            cov95=float(np.mean(e5_st[st][:, 0])),
            width95_MPa=float(np.mean(e5_st[st][:, 1])),
            crps_MPa=float(np.mean(e5_st[st][:, 2])),
            mean_w_G=float(np.mean(e5_st[st][:, 3])),
        )
    for lhs, rhs in [('Day3_3d_only', 'Day0_zero_shot'),
                     ('Day7_cumul_3d_7d', 'Day7_7d_only'),
                     ('Day7_cumul_3d_7d', 'Day3_3d_only'),
                     ('Day7_cumul_3d_7d', 'Day0_zero_shot')]:
        jl, jr = stages.index(lhs), stages.index(rhs)
        bd = bm_bma[:, jl] - bm_bma[:, jr]
        bccd_online[f'paired_{lhs}_minus_{rhs}'] = dict(
            delta_MSE=float(np.mean(mat_bma[:, jl] - mat_bma[:, jr])),
            delta_MSE_ci95=cc.ci95(bd),
            p_boot_two_sided=float(cc.boot_pvalue_less0(bd)),
        )

    # T1 Theorem 2 Crossover on large BCCD studies (budgets n in {2, 4, 6, 10, 14})
    strategies = ['all_3d', 'all_7d', 'split_50_50', 'theorem2_opt']
    bccd_t1 = dict(corpus='BCCD_20x5_OOF', budgets={})
    for n in (2, 4, 6, 10, 14):
        el_n = [s for s in studies if len(s_maps[s]['p3728']) >= n and (len(s_maps[s]['m28k']) - n) >= 3]
        if len(el_n) < 5:
            continue
        res_n = {}
        for m_lbl in ('CAHM_G', 'CAHM_BMA'):
            mat = np.zeros((len(el_n), len(strategies)), float)
            for si, s in enumerate(el_n):
                sm = s_maps[s]; p3728 = sm['p3728']; m28 = sm['m28']; m28k = sm['m28k']
                acc = {st: [] for st in strategies}
                for rep in range(20):
                    fm = fold_by_rs[(rep, s)]
                    loc = fm['loc_map']; pred_te = fm['pred_te']; Z_te = fm['Z_te']
                    par_G = fm['par_G']; par_L = fm['par_L']
                    t2_f = cc.theorem2_exact_allocation(par_G, t1=3.0, t2=7.0, budgets=(n,))['curve'][0]
                    splits = dict(all_3d=(n, 0), all_7d=(0, n),
                                  split_50_50=(n // 2, n - n // 2),
                                  theorem2_opt=(t2_f['opt_n1'], t2_f['opt_n2']))
                    rgen = cc.rng_for(f'v11_1_bccd_t2_n{n}_r{rep}_s{s}')
                    for dr in range(20):
                        pp = list(p3728); rgen.shuffle(pp); cal_m = pp[:n]; cset = set(cal_m)
                        ev_idx = np.array([ii for mk in m28k if mk not in cset for ii in m28[mk]], int)
                        ev_loc = np.array([loc[int(i)] for i in ev_idx], int)
                        y_ev = y[ev_idx]; age_ev = age[ev_idx]; f_ev = pred_te[ev_loc]; Z_ev = Z_te[ev_loc]
                        for st in strategies:
                            n3, n7 = splits[st]
                            ci = np.array([sm['e3'][mk] for mk in cal_m[:n3]] +
                                          [sm['e7'][mk] for mk in cal_m[n3:n3+n7]], int)
                            cl = np.array([loc[int(i)] for i in ci], int)
                            rc = np.log(np.maximum(y[ci], 0.5)) - np.log(np.maximum(pred_te[cl], 0.5))
                            if m_lbl == 'CAHM_G':
                                pm, pv, _, _ = cc.cahm_predict_with_lml(Z_te[cl], age[ci], rc, Z_ev, age_ev, par_G)
                                yh = cc.lognorm_pred_and_metrics(f_ev, pm, pv, y_ev)['y_mean']
                            else:
                                bma = cc.cahm_bma_predict(Z_te[cl], age[ci], rc, Z_ev, age_ev, par_G, par_L, pi_G=0.5)
                                yh = cc.lognorm_mixture2_pred_and_metrics(f_ev, bma['w_G'], bma['m_G'], bma['v_G'],
                                                                          bma['w_L'], bma['m_L'], bma['v_L'], y_ev)['y_mean']
                            acc[st].append(float(np.mean((y_ev - yh) ** 2)))
                for j, st in enumerate(strategies):
                    mat[si, j] = float(np.mean(acc[st]))
            bm = cc.bootstrap_study_matrix(mat, key=f'v11_1_bccd_t2boot_{m_lbl}_n{n}', B=2000)
            j7 = strategies.index('all_7d')
            res_n[m_lbl] = dict(
                n_eligible_studies=len(el_n),
                strategies={st: dict(study_equal_MSE=float(np.mean(mat[:, j])), ci95=cc.ci95(bm[:, j]))
                            for j, st in enumerate(strategies)},
                paired_minus_all_7d={
                    st: dict(delta_MSE=float(np.mean(mat[:, j] - mat[:, j7])),
                             delta_MSE_ci95=cc.ci95(bm[:, j] - bm[:, j7]),
                             p_boot_two_sided=float(cc.boot_pvalue_less0(bm[:, j] - bm[:, j7])))
                    for j, st in enumerate(strategies) if st != 'all_7d'
                },
            )
        bccd_t1['budgets'][f'n{n}'] = res_n

    return bccd_t1, bccd_online

# =============================================================================
# PART C: T3 / E4b Structural Extrapolation Holdouts (15 groups)
# =============================================================================
def _run_one_e4b_v11_1(task):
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

    pred_te, _ = cc.fit_predict_base(X_tr, y_tr, X_te, family='HGB', seed=777)
    X_te28 = X_te.copy(); X_te28[:, age_idx] = 28.0; X_te28[:, log_age_idx] = math.log(28.0)
    f28_te, _ = cc.fit_predict_base(X_tr, y_tr, X_te28, family='HGB', seed=777)

    oof_tr = cc.compute_inner_oof(X_tr, y_tr, g_tr, family='HGB', seed=7770, n_splits=5, key=f'e4b_{axis}_{gname}')
    r_tr = np.log(np.maximum(y_tr, 0.5)) - np.log(np.maximum(oof_tr, 0.5))
    Z_tr, Z_te = cc.impute_scale(X_tr[:, mix_idx], X_te[:, mix_idx])

    par_L = cc.fit_cahm_reml(Z_tr, age_tr, r_tr, g_tr, use_rate_b=True, use_local_h=True, use_age_decay_h=True)
    par_G = cc.fit_cahm_reml(Z_tr, age_tr, r_tr, g_tr, use_rate_b=True, use_local_h=False, use_age_decay_h=False)
    par_b2l = {wn: cc.fit_bivariate_reml_exact(r_tr, age_tr, g_tr, cc.AGE_WINDOWS[wn]) for wn in ('3d', '7d')}

    methods = ['B0', 'B1b', 'B2_log', 'B5a', 'CAHM_G', 'CAHM_L', 'CAHM_BMA']
    win28 = cc.AGE_WINDOWS['28d']
    out_group = dict(
        axis=axis, group=gname, n_total_held_studies=len(held_studies),
        n_train_studies=len(set(g_tr.tolist())),
        cahm_G_min_eig=float(par_G['min_eig_train_blocks']),
        cahm_L_min_eig=float(par_L['min_eig_train_blocks']),
        horizons={},
    )

    for wn in ('7d', '3d'):
        lo, hi = cc.AGE_WINDOWS[wn]
        el_s = []; s_rows_info = {}
        for s in sorted(held_studies):
            ii = np.flatnonzero(g_te == s)
            i28 = ii[(age_te[ii] >= win28[0]) & (age_te[ii] <= win28[1])]
            iE = ii[(age_te[ii] >= lo) & (age_te[ii] <= hi)]
            m28_map = defaultdict(list)
            for row_i in i28: m28_map[mix_te[row_i]].append(int(row_i))
            e_map = {}
            for row_i in iE:
                if mix_te[row_i] not in e_map: e_map[mix_te[row_i]] = int(row_i)
            ek = sorted(e_map.keys()); m28k = sorted(m28_map.keys()); pk = set(ek) & set(m28k)
            if len(ek) >= 3 and (len(m28k) - min(3, len(pk))) >= 3:
                el_s.append(s); s_rows_info[s] = (ek, e_map, m28k, dict(m28_map))

        if len(el_s) == 0:
            out_group['horizons'][wn] = dict(n_eligible_studies=0, descriptive_only=True)
            continue

        mat = np.zeros((len(el_s), len(methods)), float)
        wg_s = np.zeros(len(el_s), float)
        n_draws = 10
        for si, s in enumerate(el_s):
            ek, e_map, m28k, m28_map = s_rows_info[s]
            rgen = cc.rng_for(f'e4b_draws_{axis}_{gname}_{wn}_{s}')
            acc = {m: [] for m in methods}; wgs = []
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
                acc['B2_log'].append(float(np.mean((ye - cc.lognorm_pred_and_metrics(fe, np.full(len(e_i), m2l), np.full(len(e_i), v2l), ye)['y_mean']) ** 2)))
                p5a = cc.predict_b5a_retrain(X_tr, y_tr, X_te[c_i], yc, X_te[e_i], w=float(w_b5a), seed=777)
                acc['B5a'].append(float(np.mean((ye - p5a) ** 2)))
                bma = cc.cahm_bma_predict(Z_te[c_i], ac, rc, Z_te[e_i], ae, par_G, par_L, pi_G=0.5)
                acc['CAHM_G'].append(float(np.mean((ye - cc.lognorm_pred_and_metrics(fe, bma['m_G'], bma['v_G'], ye)['y_mean']) ** 2)))
                acc['CAHM_L'].append(float(np.mean((ye - cc.lognorm_pred_and_metrics(fe, bma['m_L'], bma['v_L'], ye)['y_mean']) ** 2)))
                lm_bma = cc.lognorm_mixture2_pred_and_metrics(fe, bma['w_G'], bma['m_G'], bma['v_G'],
                                                              bma['w_L'], bma['m_L'], bma['v_L'], ye)
                acc['CAHM_BMA'].append(float(np.mean((ye - lm_bma['y_mean']) ** 2)))
                wgs.append(bma['w_G'])
            for j, m in enumerate(methods):
                mat[si, j] = float(np.mean(acc[m]))
            wg_s[si] = float(np.mean(wgs))

        S = len(el_s); descriptive_only = bool(S < 8)
        b0_m = float(np.mean(mat[:, 0]))
        h_res = dict(
            n_eligible_studies=S, descriptive_only=descriptive_only,
            mean_w_G=float(np.mean(wg_s)),
            methods={
                m: dict(
                    study_equal_MSE=float(np.mean(mat[:, j])),
                    study_equal_RMSE=float(math.sqrt(max(float(np.mean(mat[:, j])), 0.0))),
                    rel_reduction_vs_B0_pct=float(100.0 * (1.0 - float(np.mean(mat[:, j])) / max(b0_m, 1e-12))),
                )
                for j, m in enumerate(methods)
            },
            paired_CAHM_BMA_minus={},
        )
        if not descriptive_only:
            bm = cc.bootstrap_study_matrix(mat, key=f'v11_1_e4b_boot_{axis}_{gname}_{wn}', B=2000)
            jb = methods.index('CAHM_BMA')
            for j, m in enumerate(methods):
                if m == 'CAHM_BMA': continue
                bd = bm[:, jb] - bm[:, j]
                h_res['paired_CAHM_BMA_minus'][m] = dict(
                    delta_MSE=float(np.mean(mat[:, jb] - mat[:, j])),
                    delta_MSE_ci95=cc.ci95(bd),
                    p_boot_two_sided=float(cc.boot_pvalue_less0(bd)),
                    frac_studies_better=float(np.mean(mat[:, jb] < mat[:, j])),
                )
        out_group['horizons'][wn] = h_res
    return out_group

def main():
    t0 = time.time()
    sha11 = cc.check_prereg_lock()
    sha11_1 = cc.check_prereg_v11_1_lock()
    assert sha11_1 != 'UNLOCKED_PILOT', 'PREREG_v11_1 must be locked!'

    e2_v110 = json.loads((cc.RES_DIR / 'e2_main_benchmark.json').read_text(encoding='utf-8'))
    w_b5a = float(e2_v110['b5a_weight_selection']['selected_w'])

    d = cc.load_harmonized_v11(dedup_uci=True)
    m_b = (d['ds'] == 'BCCD'); m_u = (d['ds'] == 'UCI')

    # =========================================================================
    # PART A: Blind External Validation (P3a UCI, P3b GXRB, P3c USDOT)
    # =========================================================================
    print(f'=== PART A (v11.1 E4 BLIND): Training 100% dedup BCCD models (PREREG_v11_1={sha11_1[:12]}) ===', flush=True)
    X_b, y_b, age_b, g_b = d['X_com'][m_b], d['y'][m_b], d['age'][m_b], d['g'][m_b]
    mix_idx_c = d['mix_idx_com']
    age_idx_c = cc.COMMON_FEATURES_EXT.index('age_days')
    lage_idx_c = cc.COMMON_FEATURES_EXT.index('log_age')

    oof_b = cc.compute_inner_oof(X_b, y_b, g_b, family='HGB', seed=42, n_splits=5, key='e4_bccd_oof')
    r_b = np.log(np.maximum(y_b, 0.5)) - np.log(np.maximum(oof_b, 0.5))
    e_b = y_b - oof_b
    Z_b, _ = cc.impute_scale(X_b[:, mix_idx_c], X_b[:, mix_idx_c])

    par_L = cc.fit_cahm_reml(Z_b, age_b, r_b, g_b, use_rate_b=True, use_local_h=True, use_age_decay_h=True)
    par_G = cc.fit_cahm_reml(Z_b, age_b, r_b, g_b, use_rate_b=True, use_local_h=False, use_age_decay_h=False)
    par_icm = cc.fit_icm_gp_reml(Z_b, age_b, r_b, g_b, rank=2)
    par_b2l = {wn: cc.fit_bivariate_reml_exact(r_b, age_b, g_b, cc.AGE_WINDOWS[wn]) for wn in ('3d', '7d')}
    par_b2a = {wn: cc.fit_bivariate_reml_exact(e_b, age_b, g_b, cc.AGE_WINDOWS[wn]) for wn in ('3d', '7d')}
    _, base_model = cc.fit_predict_base(X_b, y_b, X_b[:2], family='HGB', seed=42)
    assert par_G['min_eig_train_blocks'] > 0 and par_L['min_eig_train_blocks'] > 0

    gx = cc.load_external_csv('GXRB')
    us = cc.load_external_csv('USDOT')
    corpora = [
        ('UCI', d['X_com'][m_u], d['y'][m_u], d['age'][m_u], d['mix_10'][m_u], ('3d', '7d')),
        ('GXRB', gx['X_com'], gx['y'], gx['age'], gx['mix_10'], ('7d',)),
        ('USDOT', us['X_com'], us['y'], us['age'], us['mix_10'], ('3d', '7d')),
    ]

    e4_corpora = {}
    ext_prepped = {}
    for cname, X_e, y_e, age_e, mix_e, hlist in corpora:
        print(f'  Evaluating BLIND external corpus {cname} (N={len(y_e)})...', flush=True)
        f_e = base_model.predict(X_e)
        X_e28 = X_e.copy(); X_e28[:, age_idx_c] = 28.0; X_e28[:, lage_idx_c] = math.log(28.0)
        f28_e = base_model.predict(X_e28)
        _, Z_e = cc.impute_scale(X_b[:, mix_idx_c], X_e[:, mix_idx_c])
        ext_prepped[cname] = (y_e, age_e, mix_e, f_e, f28_e, Z_e)
        e4_corpora[cname] = eval_external_corpus_v11_1(
            cname, X_e, y_e, age_e, mix_e, X_b, y_b, f_e, f28_e, Z_e, base_model,
            par_G, par_L, par_icm, par_b2l, par_b2a, w_b5a=w_b5a, horizons=hlist,
        )

    p3_summary = {}
    for cname in ('UCI', 'GXRB', 'USDOT'):
        c73 = e4_corpora[cname]['horizons']['7d']['distinct_mix']['k3']
        p3_summary[cname] = dict(
            B0_MSE=c73['methods']['B0']['draw_mean_MSE'],
            B1b_MSE=c73['methods']['B1b']['draw_mean_MSE'],
            B2_log_MSE=c73['methods']['B2_log']['draw_mean_MSE'],
            CAHM_G_MSE=c73['methods']['CAHM_G']['draw_mean_MSE'],
            CAHM_L_MSE=c73['methods']['CAHM_L']['draw_mean_MSE'],
            CAHM_BMA_MSE=c73['methods']['CAHM_BMA']['draw_mean_MSE'],
            rel_reduction_vs_B0_pct=c73['methods']['CAHM_BMA']['rel_reduction_vs_B0_pct'],
            bma_mean_w_G=c73['bma_posterior_weight_G']['mean'],
            bma_mean_log_bf_G_over_L=c73['bma_posterior_weight_G']['mean_log_bf_G_over_L'],
            CAHM_BMA_minus_B0=c73['paired_CAHM_BMA_minus']['B0'],
            CAHM_BMA_minus_B1b=c73['paired_CAHM_BMA_minus']['B1b'],
            CAHM_BMA_minus_B2_log=c73['paired_CAHM_BMA_minus']['B2_log'],
            CAHM_BMA_minus_CAHM_G=c73['paired_CAHM_BMA_minus']['CAHM_G'],
            CAHM_BMA_minus_CAHM_L=c73['paired_CAHM_BMA_minus']['CAHM_L'],
            uncertainty_CAHM_BMA=c73['uncertainty']['CAHM_BMA'],
        )

    e4_out = dict(
        timestamp_utc=cc.utc_now(),
        prereg_v11_sha256=sha11,
        prereg_v11_1_sha256=sha11_1,
        pythonhashseed=os.environ.get('PYTHONHASHSEED', 'unset'),
        runtime_sec=round(time.time() - t0, 2),
        bccd_source_params=dict(cahm_G=par_G, cahm_L=par_L, b2_log=par_b2l, w_b5a=w_b5a),
        primary_endpoint_P3_blind_7d_k3=p3_summary,
        corpora=e4_corpora,
    )
    (cc.RES_DIR / 'v11_1_e4_external.json').write_text(json.dumps(e4_out, indent=2), encoding='utf-8')
    print('  SAVED v11_1_e4_external.json! BLIND P3 summary (7d, k=3):', flush=True)
    for cname, v in p3_summary.items():
        print(f'    {cname:6s}: B0={v["B0_MSE"]:6.2f}, B2L={v["B2_log_MSE"]:6.2f}, '
              f'G={v["CAHM_G_MSE"]:6.2f}, L={v["CAHM_L_MSE"]:6.2f}, '
              f'BMA={v["CAHM_BMA_MSE"]:6.2f} ({v["rel_reduction_vs_B0_pct"]:+5.1f}%, '
              f'w_G={v["bma_mean_w_G"]:.3f}, cov95={v["uncertainty_CAHM_BMA"]["cov95"]:.3f}, '
              f'p_vs_B0={v["CAHM_BMA_minus_B0"]["p_mix_boot_two_sided"]:.4g})', flush=True)

    # =========================================================================
    # PART B: T1 (Theorem 2 Crossover) & T2 (Online Day-0 -> 3 -> 7 -> 28)
    # =========================================================================
    print('=== PART B (T1 & T2): Theorem 2 Crossover & Online Sequential Calibration ===', flush=True)
    t_b = time.time()
    t1_usdot, t2_usdot = run_theorem2_and_online_external('USDOT', *ext_prepped['USDOT'], par_G, par_L, par_b2l, n_draws=200)
    t1_uci, t2_uci = run_theorem2_and_online_external('UCI', *ext_prepped['UCI'], par_G, par_L, par_b2l, n_draws=200)
    t1_bccd, t2_bccd = run_theorem2_and_online_bccd()

    t12_out = dict(
        timestamp_utc=cc.utc_now(),
        prereg_v11_1_sha256=sha11_1,
        pythonhashseed=os.environ.get('PYTHONHASHSEED', 'unset'),
        runtime_sec=round(time.time() - t_b, 2),
        theorem2_crossover=dict(
            USDOT=t1_usdot,
            UCI=t1_uci,
            BCCD_20x5_OOF=t1_bccd,
        ),
        online_sequential_trajectory=dict(
            BCCD_20x5_OOF=t2_bccd,
            UCI=t2_uci,
            USDOT=t2_usdot,
        ),
    )
    (cc.RES_DIR / 'v11_1_theorem2_and_online.json').write_text(json.dumps(t12_out, indent=2), encoding='utf-8')
    print(f'  SAVED v11_1_theorem2_and_online.json in {t12_out["runtime_sec"]}s!', flush=True)
    print('  Theorem 2 USDOT (CAHM_G):', {k: {st: round(v['strategies'][st]['draw_mean_MSE'], 2) for st in ('all_3d', 'all_7d', 'split_50_50', 'theorem2_opt')} for k, v in ((bk, bv['CAHM_G']) for bk, bv in t1_usdot['budgets'].items())}, flush=True)
    print('  Online Day0->3->7->28 (CAHM_BMA MSE):', flush=True)
    for lbl, obj in [('BCCD', t2_bccd), ('UCI', t2_uci), ('USDOT', t2_usdot)]:
        print(f'    {lbl:5s}: ' + ', '.join(f'{k}={v["CAHM_BMA_MSE"]:.2f}(cov={v["cov95"]:.2f})' for k, v in obj['stages'].items()), flush=True)

    # =========================================================================
    # PART C: T3 / E4b Structural Extrapolation (All 15 Holdouts)
    # =========================================================================
    print('=== PART C (T3 / E4b v11.1): 15 Structural Holdouts across 12 CPU workers ===', flush=True)
    t_c = time.time()
    g_all = d['g'][m_b]; studies = sorted(set(g_all.tolist()))
    aff = json.loads((cc.DATA_DIR / 'crossref_affiliations.json').read_text(encoding='utf-8'))['by_doi']
    scm_groups = defaultdict(list); reg_groups = defaultdict(list)
    geom_groups = defaultdict(list); temp_groups = defaultdict(list)
    for s in studies:
        ii = np.flatnonzero(g_all == s)
        scm_groups[dominant_scm_class(float(np.mean(d['fa_frac'][m_b][ii])),
                                      float(np.mean(d['slag_frac'][m_b][ii])),
                                      float(np.mean(d['sf_frac'][m_b][ii])),
                                      float(np.mean(d['cc_ls_frac'][m_b][ii])),
                                      float(np.mean(d['scm_ratio'][m_b][ii])))].append(s)
        reg = aff.get(s, {}).get('region', 'Unknown')
        if reg != 'Unknown': reg_groups[reg].append(s)
        geom_groups['cylinder' if float(np.mean(d['is_cyl'][m_b][ii])) >= 0.5 else 'cube'].append(s)
        tc = d['temp_c'][m_b][ii]
        if np.any(np.isfinite(tc)):
            temp_groups['standard_18_24C' if 18.0 <= float(np.nanmedian(tc)) <= 24.0 else 'non_standard_temp'].append(s)

    tasks = []
    for axis, gmap in [('scm_system', scm_groups), ('macro_region', reg_groups),
                       ('specimen_geometry', geom_groups), ('curing_temp', temp_groups)]:
        for gname in sorted(gmap.keys()):
            tasks.append((axis, gname, sorted(gmap[gname]), w_b5a))

    n_workers = min(12, os.cpu_count() or 4)
    holdout_results = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(_run_one_e4b_v11_1, tasks):
            holdout_results.append(res)
            h7 = res['horizons'].get('7d', {})
            s7 = h7.get('n_eligible_studies', 0)
            if s7 > 0:
                m = h7['methods']
                print(f'  [{res["axis"]:17s} | {res["group"]:18s}] S7={s7:2d}: '
                      f'B0={m["B0"]["study_equal_MSE"]:6.1f}, B2L={m["B2_log"]["study_equal_MSE"]:6.1f}, '
                      f'G={m["CAHM_G"]["study_equal_MSE"]:6.1f}, L={m["CAHM_L"]["study_equal_MSE"]:6.1f}, '
                      f'BMA={m["CAHM_BMA"]["study_equal_MSE"]:6.1f} (wG={h7["mean_w_G"]:.2f})', flush=True)

    e4b_out = dict(
        timestamp_utc=cc.utc_now(),
        prereg_v11_1_sha256=sha11_1,
        pythonhashseed=os.environ.get('PYTHONHASHSEED', 'unset'),
        runtime_sec=round(time.time() - t_c, 2),
        w_b5a=w_b5a, min_studies_for_inference=8,
        holdouts=holdout_results,
    )
    (cc.RES_DIR / 'v11_1_e4b_structural.json').write_text(json.dumps(e4b_out, indent=2), encoding='utf-8')
    print(f'=== ALL v11.1 PART 2 EXPERIMENTS COMPLETED in {round(time.time()-t0, 2)}s ===', flush=True)

if __name__ == '__main__':
    main()
