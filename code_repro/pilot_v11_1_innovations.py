"""BCCD-only pilot (ZERO external data touched!) to test 4 v11.1 innovation hypotheses before locking PREREG_v11.1:
  1. CAHM-BMA: Exact closed-form GP marginal-likelihood Bayesian Model Averaging between CAHM-G (8p) and CAHM-L (10p)
     using ONLY the k early-age observations r_cal (zero new hyperparameters; Law of Total Variance for posterior var).
  2. CAHM-G-chem: Chemistry-modulated rate variance Sigma_bb(z_J) = exp(eta0 + eta1 * scm_J) on BCCD 3d & 7d.
  3. Proposition 2 Analytical Crossover Budget n*(3d, 7d) & optimal 3d fraction alpha*(n) vs empirical BCCD large-study curve.
  4. E2 Chemistry Decision Map: 3d vs 7d accuracy stratified by (SCM ratio x w/b) on BCCD 20x5 cache.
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
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cahm_core as cc

def cahm_predict_with_lml(Z_cal, age_cal, r_cal, Z_ev, age_ev, par: dict):
    """Exact CAHM posterior mean, predictive variance, AND exact marginal log-likelihood log p(r_cal | par)."""
    beta = np.asarray(par['beta'], float)
    m_cal = np.full(len(age_cal), beta[0], float)
    m_ev = np.full(len(age_ev), beta[0], float)
    sig2 = np.asarray(par['sig2'], float)
    ng_cal = cc.age_nugget_group(age_cal) if par['use_hetero_nugget'] else np.zeros(len(age_cal), int)
    ng_ev = cc.age_nugget_group(age_ev) if par['use_hetero_nugget'] else np.zeros(len(age_ev), int)

    k = len(age_cal)
    K_cc = cc.cahm_kernel_matrix(Z_cal, age_cal, Z_cal, age_cal, par)
    K_cc[np.diag_indices(k)] += sig2[ng_cal]
    K_ec = cc.cahm_kernel_matrix(Z_ev, age_ev, Z_cal, age_cal, par)

    cf = cho_factor(K_cc, lower=True, check_finite=False)
    diff = r_cal - m_cal
    alpha = cho_solve(cf, diff, check_finite=False)
    logdet = 2.0 * float(np.sum(np.log(np.diag(cf[0]))))
    lml = -0.5 * (float(np.dot(diff, alpha)) + logdet + k * math.log(2.0 * math.pi))

    post_mean = m_ev + K_ec @ alpha
    V = cho_solve(cf, K_ec.T, check_finite=False)
    g_ev = cc.g_mc2010(age_ev)
    K_ee_diag = par['Sigma_aa'] + (2.0 * par['Sigma_ab'] * g_ev + par['Sigma_bb'] * g_ev * g_ev if par['use_rate_b'] else 0.0)
    K_ee_diag = K_ee_diag + (par['tau_loc2'] if par['use_local_h'] else 0.0) + sig2[ng_ev]
    post_var = np.maximum(K_ee_diag - np.sum(K_ec * V.T, axis=1), 1e-8)
    return post_mean, post_var, lml

def cahm_bma_predict(Z_cal, age_cal, r_cal, Z_ev, age_ev, par_G: dict, par_L: dict, pi_G: float = 0.5):
    """Exact closed-form Bayesian Model Averaging over {CAHM-G, CAHM-L} using ONLY log p(r_cal | M).
    Uses exact Law of Total Variance for posterior predictive variance."""
    mG, vG, lmlG = cahm_predict_with_lml(Z_cal, age_cal, r_cal, Z_ev, age_ev, par_G)
    mL, vL, lmlL = cahm_predict_with_lml(Z_cal, age_cal, r_cal, Z_ev, age_ev, par_L)
    lpG = math.log(max(pi_G, 1e-9)) + lmlG
    lpL = math.log(max(1.0 - pi_G, 1e-9)) + lmlL
    mx = max(lpG, lpL)
    wG = math.exp(lpG - mx) / (math.exp(lpG - mx) + math.exp(lpL - mx))
    wL = 1.0 - wG
    # Exact moment-matched mixture posterior mean & variance in log space
    m_bma = wG * mG + wL * mL
    v_bma = wG * (vG + (mG - m_bma) ** 2) + wL * (vL + (mL - m_bma) ** 2)
    return m_bma, np.maximum(v_bma, 1e-8), wG, lmlG - lmlL

def fit_cahm_g_chem_reml(age: np.ndarray, r: np.ndarray, g: np.ndarray, scm_study_val: np.ndarray):
    """Global CAHM-G with chemistry-modulated rate variance:
       Sigma_bb(s) = exp(eta0 + eta1 * scm_s), Sigma_ab(s) = rho_ab * sqrt(Sigma_aa * Sigma_bb(s)),
       strictly PD via |rho_ab| = tanh(u) < 1!"""
    gt = cc.g_mc2010(age)
    ngrp = cc.age_nugget_group(age)
    studies = sorted(set(g.tolist()))
    blocks = []
    for s in studies:
        idx = np.flatnonzero(g == s)
        blocks.append((gt[idx], r[idx], ngrp[idx], float(np.mean(scm_study_val[idx]))))

    def unpack(th):
        s_aa = math.exp(th[0])
        eta0 = th[1]; eta1 = th[2]
        rho = math.tanh(th[3])
        sig2 = np.exp(th[4:8])
        return s_aa, eta0, eta1, rho, sig2

    def nll(th):
        s_aa, eta0, eta1, rho, sig2 = unpack(th)
        oneV1 = 0.0; oneVY = 0.0; yVy = 0.0; logdet = 0.0
        for gs, rs, ng, scms in blocks:
            n = len(rs)
            s_bb = math.exp(np.clip(eta0 + eta1 * scms, -10.0, 4.0))
            s_ab = rho * math.sqrt(s_aa * s_bb)
            # Rank-2 Woodbury or small Cholesky (exact Cholesky is <0.05ms per study!)
            V = np.full((n, n), s_aa) + s_ab * (gs[:, None] + gs[None, :]) + s_bb * np.outer(gs, gs)
            V[np.diag_indices(n)] += sig2[ng]
            try:
                cf = cho_factor(V, lower=True, check_finite=False)
            except np.linalg.LinAlgError:
                return 1e12
            logdet += 2.0 * float(np.sum(np.log(np.diag(cf[0]))))
            V1 = cho_solve(cf, np.ones(n), check_finite=False)
            VY = cho_solve(cf, rs, check_finite=False)
            oneV1 += float(np.sum(V1)); oneVY += float(np.sum(VY)); yVy += float(np.dot(rs, VY))
        mu = oneVY / oneV1
        return 0.5 * (logdet + (yVy - mu * oneVY) + math.log(oneV1))

    th0 = np.array([math.log(0.05), math.log(0.01), 1.5, 0.0, math.log(0.10), math.log(0.04), math.log(0.035), math.log(0.03)])
    bnds = [(-8, 4), (-8, 3), (-6, 8), (-3.5, 3.5)] + [(-10, 4)] * 4
    res = minimize(nll, th0, method='L-BFGS-B', bounds=bnds, options={'maxiter': 200, 'ftol': 1e-10})
    s_aa, eta0, eta1, rho, sig2 = unpack(res.x)
    # Recompute mu
    oneV1 = 0.0; oneVY = 0.0
    for gs, rs, ng, scms in blocks:
        n = len(rs)
        s_bb = math.exp(np.clip(eta0 + eta1 * scms, -10.0, 4.0))
        s_ab = rho * math.sqrt(s_aa * s_bb)
        V = np.full((n, n), s_aa) + s_ab * (gs[:, None] + gs[None, :]) + s_bb * np.outer(gs, gs)
        V[np.diag_indices(n)] += sig2[ng]
        cf = cho_factor(V, lower=True, check_finite=False)
        oneV1 += float(np.sum(cho_solve(cf, np.ones(n), check_finite=False)))
        oneVY += float(np.sum(cho_solve(cf, rs, check_finite=False)))
    return dict(Sigma_aa=s_aa, eta0=eta0, eta1=eta1, rho_ab=rho, sig2=[float(x) for x in sig2],
                beta=[float(oneVY / oneV1)], reml_nll=float(res.fun))

def predict_cahm_g_chem(age_cal, r_cal, age_ev, scm_study, par):
    s_aa = par['Sigma_aa']
    s_bb = math.exp(np.clip(par['eta0'] + par['eta1'] * scm_study, -10.0, 4.0))
    s_ab = par['rho_ab'] * math.sqrt(s_aa * s_bb)
    p_tmp = dict(Sigma_aa=s_aa, Sigma_ab=s_ab, Sigma_bb=s_bb, tau_loc2=0.0, ell_x=1.0, ell_g=1e9,
                 sig2=par['sig2'], beta=par['beta'], use_rate_b=True, use_local_h=False,
                 use_age_decay_h=False, use_hetero_nugget=True)
    Z0 = np.zeros((len(age_cal), 1)); Z1 = np.zeros((len(age_ev), 1))
    pm, pv, _ = cc.cahm_predict(Z0, age_cal, r_cal, Z1, age_ev, p_tmp)
    return pm, pv

def _run_pilot_fold(args):
    rep, fi, te_s = args
    d = cc.load_harmonized_v11(dedup_uci=True)
    m_b = (d['ds'] == 'BCCD')
    X = d['X_all'][m_b]; y = d['y'][m_b]; age = d['age'][m_b]; g = d['g'][m_b]
    mix_d1 = d['mix_d1'][m_b]; scm = d['scm_ratio'][m_b]
    mix_idx = d['mix_idx_all']

    tset = set(te_s); te_m = np.array([s in tset for s in g], bool); tr_m = ~te_m
    seed = 1000 + rep * 17 + fi
    pred_te, _ = cc.fit_predict_base(X[tr_m], y[tr_m], X[te_m], family='HGB', seed=seed)
    oof_tr = cc.compute_inner_oof(X[tr_m], y[tr_m], g[tr_m], family='HGB', seed=seed*10, n_splits=5, key=f'inner_r{rep}_f{fi}')
    r_tr = np.log(np.maximum(y[tr_m], 0.5)) - np.log(np.maximum(oof_tr, 0.5))
    Z_tr, Z_te = cc.impute_scale(X[tr_m][:, mix_idx], X[te_m][:, mix_idx])

    par_L = cc.fit_cahm_reml(Z_tr, age[tr_m], r_tr, g[tr_m], use_rate_b=True, use_local_h=True)
    par_G = cc.fit_cahm_reml(Z_tr, age[tr_m], r_tr, g[tr_m], use_rate_b=True, use_local_h=False, use_age_decay_h=False)
    par_Gc = fit_cahm_g_chem_reml(age[tr_m], r_tr, g[tr_m], scm[tr_m])

    y_te = y[te_m]; age_te = age[te_m]; g_te = g[te_m]; mix_te = mix_d1[te_m]; scm_te = scm[te_m]
    win28 = cc.AGE_WINDOWS['28d']
    recs = []
    for s in sorted(te_s):
        ii = np.flatnonzero(g_te == s)
        s_scm = float(np.mean(scm_te[ii]))
        i28 = ii[(age_te[ii] >= win28[0]) & (age_te[ii] <= win28[1])]
        m28m = defaultdict(list)
        for ri in i28: m28m[mix_te[ri]].append(int(ri))
        m28k = sorted(m28m.keys())
        for wn in ('3d', '7d'):
            lo, hi = cc.AGE_WINDOWS[wn]
            iE = ii[(age_te[ii] >= lo) & (age_te[ii] <= hi)]
            emap = {}
            for ri in iE:
                if mix_te[ri] not in emap: emap[mix_te[ri]] = int(ri)
            ek = sorted(emap.keys()); pk = set(ek) & set(m28k)
            for k in (1, 3, 5):
                if len(ek) < k or (len(m28k) - min(k, len(pk))) < 3:
                    continue
                rgen = cc.rng_for(f'e2_nested_{wn}_r{rep}_s{s}')
                acc = defaultdict(list)
                for _ in range(20):
                    perm = list(ek); rgen.shuffle(perm); ch = perm[:k]; cset = set(ch)
                    ci = np.array([emap[mk] for mk in ch], int)
                    ei = np.array([ri for mk in m28k if mk not in cset for ri in m28m[mk]], int)
                    rc = np.log(np.maximum(y_te[ci], 0.5)) - np.log(np.maximum(pred_te[ci], 0.5))
                    ye = y_te[ei]; fe = pred_te[ei]; ae = age_te[ei]
                    acc['B0'].append(float(np.mean((ye - fe)**2)))
                    pmL, pvL, _ = cahm_predict_with_lml(Z_te[ci], age_te[ci], rc, Z_te[ei], ae, par_L)
                    pmG, pvG, _ = cahm_predict_with_lml(Z_te[ci], age_te[ci], rc, Z_te[ei], ae, par_G)
                    pmB, pvB, wG, _ = cahm_bma_predict(Z_te[ci], age_te[ci], rc, Z_te[ei], ae, par_G, par_L, pi_G=0.5)
                    pmGc, pvGc = predict_cahm_g_chem(age_te[ci], rc, ae, s_scm, par_Gc)
                    for nm, pm, pv in [('CAHM_L', pmL, pvL), ('CAHM_G', pmG, pvG), ('CAHM_BMA', pmB, pvB), ('CAHM_G_chem', pmGc, pvGc)]:
                        lm = cc.lognorm_pred_and_metrics(fe, pm, pv, ye)
                        acc[nm].append(float(np.mean((ye - lm['y_mean'])**2)))
                        acc[f'{nm}_crps'].append(float(np.mean(lm['crps'])))
                        acc[f'{nm}_cov95'].append(float(np.mean(lm['cov95'])))
                    acc['wG'].append(wG)
                recs.append((f'{wn}_k{k}', s, {k2: float(np.mean(v)) for k2, v in acc.items()}))
    return par_Gc['eta1'], recs

def prop2_crossover_analysis(par_G):
    """Proposition 2: Exact closed-form posterior variance Var(a_J | n1 at 3d, n2 at 7d) as a function of
    total specimen budget n = n1 + n2, finding exact crossover budget n* and optimal 3d allocation alpha*(n)!"""
    s_aa, s_ab, s_bb = par_G['Sigma_aa'], par_G['Sigma_ab'], par_G['Sigma_bb']
    sig3 = par_G['sig2'][0]   # <=4d nugget
    sig7 = par_G['sig2'][1]   # (4,18]d nugget
    g3 = float(cc.g_mc2010(np.array([3.0]))[0])
    g7 = float(cc.g_mc2010(np.array([7.0]))[0])
    Sig = np.array([[s_aa, s_ab], [s_ab, s_bb]])
    Sig_inv = np.linalg.inv(Sig)

    def post_var_a(n3, n7):
        # Precision matrix: Sig_inv + (n3/sig3)*[1, g3]^T[1, g3] + (n7/sig7)*[1, g7]^T[1, g7]
        v3 = np.array([1.0, g3]); v7 = np.array([1.0, g7])
        Prec = Sig_inv + (n3 / sig3) * np.outer(v3, v3) + (n7 / sig7) * np.outer(v7, v7)
        return float(np.linalg.inv(Prec)[0, 0])

    curve = []
    n_crossover = None
    for n in [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 30, 50, 100]:
        v_all3 = post_var_a(n, 0)
        v_all7 = post_var_a(0, n)
        best_n3, best_v = 0, v_all7
        for n3 in range(n + 1):
            v = post_var_a(n3, n - n3)
            if v < best_v - 1e-12:
                best_v, best_n3 = v, n3
        if best_n3 > 0 and n_crossover is None:
            n_crossover = n
        curve.append(dict(n=n, var_all3=v_all3, var_all7=v_all7, opt_n3=best_n3, opt_n7=n - best_n3,
                          opt_alpha3=best_n3 / n, var_opt=best_v,
                          pct_var_reduction_opt_vs_all7=100.0 * (1.0 - best_v / v_all7)))
    return dict(n_crossover_for_3d_addition=n_crossover, params=dict(s_aa=s_aa, s_ab=s_ab, s_bb=s_bb, sig3=sig3, sig7=sig7), curve=curve)

def chemistry_decision_map_from_cache():
    """Stratify BCCD 20x5 3d vs 7d vs 28d accuracy by (SCM_ratio x w/b) to build engineering decision matrix!"""
    with (cc.RES_DIR / 'cache_outer_20x5.pkl').open('rb') as f:
        cache = pickle.load(f)
    d = cc.load_harmonized_v11(dedup_uci=True)
    m_b = (d['ds'] == 'BCCD')
    y = d['y'][m_b]; age = d['age'][m_b]; g = d['g'][m_b]; mix_d1 = d['mix_d1'][m_b]
    scm = d['scm_ratio'][m_b]; wb = d['wb'][m_b]
    fold_map = {}
    for fr in cache['folds']:
        fr['_lm'] = {int(gi): lp for lp, gi in enumerate(fr['te_idx'])}
        for s in fr['te_studies']: fold_map[(fr['rep'], s)] = fr

    # Evaluate on {3d, 7d, 28d} matched studies (same exact studies for 3d vs 7d vs 28d!)
    win28 = cc.AGE_WINDOWS['28d']
    studies = sorted(set(g.tolist()))
    rows_s = []
    for s in studies:
        ii = np.flatnonzero(g == s)
        i28 = ii[(age[ii] >= win28[0]) & (age[ii] <= win28[1])]
        i3 = ii[(age[ii] >= 2.5) & (age[ii] <= 3.5)]
        i7 = ii[(age[ii] >= 6.0) & (age[ii] <= 8.0)]
        m28 = defaultdict(list); e3 = {}; e7 = {}
        for r in i28: m28[mix_d1[r]].append(int(r))
        for r in i3:
            if mix_d1[r] not in e3: e3[mix_d1[r]] = int(r)
        for r in i7:
            if mix_d1[r] not in e7: e7[mix_d1[r]] = int(r)
        m28k = sorted(m28.keys()); e3k = sorted(e3.keys()); e7k = sorted(e7.keys())
        if len(e3k) < 3 or len(e7k) < 3 or (len(m28k) - min(3, len(set(e3k) & set(m28k)))) < 3 or (len(m28k) - min(3, len(set(e7k) & set(m28k)))) < 3:
            continue
        acc = {'B0': [], '3d': [], '7d': [], '28d': []}
        for rep in range(10):
            fr = fold_map[(rep, s)]; lm = fr['_lm']; fte = fr['pred_te']; Zte = fr['Z_te']; pc = fr['par_cahm']
            for wn, ek, emap in [('3d', e3k, e3), ('7d', e7k, e7)]:
                rgen = cc.rng_for(f'dmap_{wn}_r{rep}_s{s}')
                for _ in range(10):
                    p = list(ek); rgen.shuffle(p); ch = p[:3]; cset = set(ch)
                    ci = np.array([emap[mk] for mk in ch], int)
                    ei = np.array([ri for mk in m28k if mk not in cset for ri in m28[mk]], int)
                    cl = np.array([lm[int(i)] for i in ci], int); el = np.array([lm[int(i)] for i in ei], int)
                    rc = np.log(np.maximum(y[ci], 0.5)) - np.log(np.maximum(fte[cl], 0.5))
                    pm, pv, _ = cc.cahm_predict(Zte[cl], age[ci], rc, Zte[el], age[ei], pc)
                    yh = cc.lognorm_pred_and_metrics(fte[el], pm, pv, y[ei])['y_mean']
                    acc[wn].append(float(np.mean((y[ei] - yh)**2)))
                    if wn == '7d':
                        acc['B0'].append(float(np.mean((y[ei] - fte[el])**2)))
                        # 28d upper bound
                        if all(mk in m28 for mk in ch):
                            c28 = np.array([m28[mk][0] for mk in ch], int)
                            c28l = np.array([lm[int(i)] for i in c28], int)
                            r28 = np.log(np.maximum(y[c28], 0.5)) - np.log(np.maximum(fte[c28l], 0.5))
                            pm4, pv4, _ = cc.cahm_predict(Zte[c28l], age[c28], r28, Zte[el], age[ei], pc)
                            yh4 = cc.lognorm_pred_and_metrics(fte[el], pm4, pv4, y[ei])['y_mean']
                            acc['28d'].append(float(np.mean((y[ei] - yh4)**2)))
        rows_s.append(dict(
            study=s, scm=float(np.mean(scm[ii])), wb=float(np.mean(wb[ii])),
            B0=float(np.mean(acc['B0'])), m3d=float(np.mean(acc['3d'])),
            m7d=float(np.mean(acc['7d'])), m28d=float(np.mean(acc['28d'])) if acc['28d'] else float('nan'),
        ))

    # Stratify into actionable engineering regimes!
    regimes = {
        'Low_SCM_le20pct': [r for r in rows_s if r['scm'] <= 0.20],
        'High_SCM_gt20pct': [r for r in rows_s if r['scm'] > 0.20],
        'Normal_High_wb_ge038': [r for r in rows_s if r['wb'] >= 0.38],
        'Low_wb_lt038': [r for r in rows_s if r['wb'] < 0.38],
        'Favorable_LowSCM_or_HighWB': [r for r in rows_s if (r['scm'] <= 0.25 and r['wb'] >= 0.38)],
        'Challenging_HighSCM_or_LowWB': [r for r in rows_s if not (r['scm'] <= 0.25 and r['wb'] >= 0.38)],
    }
    out = {}
    for rn, sub in regimes.items():
        if not sub: continue
        b0 = np.mean([r['B0'] for r in sub]); m3 = np.mean([r['m3d'] for r in sub])
        m7 = np.mean([r['m7d'] for r in sub]); m28 = np.nanmean([r['m28d'] for r in sub])
        out[rn] = dict(
            n_studies=len(sub), B0_MSE=float(b0), m3d_MSE=float(m3), m7d_MSE=float(m7), m28d_MSE=float(m28),
            red3d_pct=float(100*(1 - m3/b0)), red7d_pct=float(100*(1 - m7/b0)),
            frac28_captured_by_3d=float((b0 - m3)/max(b0 - m28, 1e-8)),
            frac28_captured_by_7d=float((b0 - m7)/max(b0 - m28, 1e-8)),
        )
    return out

def main():
    t0 = time.time()
    d = cc.load_harmonized_v11(dedup_uci=True)
    g_b = d['g'][d['ds'] == 'BCCD']
    tasks = []
    for rep in range(3):
        for fi, te_s in enumerate(cc.make_group_folds(g_b, n_splits=5, key=f'bccd_outer_rep{rep}')):
            tasks.append((rep, fi, te_s))

    print(f'Running 15 BCCD pilot folds (CAHM-L, CAHM-G, CAHM-BMA, CAHM-G-chem) across 12 workers...', flush=True)
    acc = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    eta1s = []
    with ProcessPoolExecutor(max_workers=min(12, os.cpu_count() or 4)) as ex:
        for eta1, recs in ex.map(_run_pilot_fold, tasks):
            eta1s.append(eta1)
            for ck, s, md in recs:
                for k, v in md.items():
                    acc[ck][s][k].append(v)

    print(f'\n=== [1] CAHM-G-chem learned eta1 across 15 folds: mean={np.mean(eta1s):+.3f} (sd={np.std(eta1s):.3f}, range=[{np.min(eta1s):+.2f}, {np.max(eta1s):+.2f}]) ===')
    print('\n=== [2] BCCD 3x5 CV: CAHM-L vs CAHM-G vs CAHM-BMA vs CAHM-G-chem ===')
    for ck in ('3d_k1', '3d_k3', '3d_k5', '7d_k1', '7d_k3', '7d_k5'):
        sl = sorted(acc[ck].keys())
        def gm(k): return float(np.mean([np.mean(acc[ck][s][k]) for s in sl]))
        print(f"  {ck:6s} (S={len(sl):3d}): B0={gm('B0'):6.2f} | L={gm('CAHM_L'):6.2f} (crps={gm('CAHM_L_crps'):.2f},cov={gm('CAHM_L_cov95'):.3f}) | "
              f"G={gm('CAHM_G'):6.2f} (crps={gm('CAHM_G_crps'):.2f},cov={gm('CAHM_G_cov95'):.3f}) | "
              f"BMA={gm('CAHM_BMA'):6.2f} (crps={gm('CAHM_BMA_crps'):.2f},cov={gm('CAHM_BMA_cov95'):.3f}, wG={gm('wG'):.2f}) | "
              f"G_chem={gm('CAHM_G_chem'):6.2f}")

    # Proposition 2 using full-BCCD CAHM-G params from E7
    e7 = json.loads((cc.RES_DIR / 'e7_posthoc_diagnostics.json').read_text(encoding='utf-8'))
    p2 = prop2_crossover_analysis(e7['bccd_params_comparison']['CAHM_global'])
    print('\n=== [3] Proposition 2 Analytical Finite-Sample Crossover n*(3d, 7d) ===')
    print('  Crossover budget n* where adding 3d first beats all-7d:', p2['n_crossover_for_3d_addition'])
    for row in p2['curve']:
        print(f"    n={row['n']:3d}: var(all3)={row['var_all3']:.5f}, var(all7)={row['var_all7']:.5f}, "
              f"opt=({row['opt_n3']}@3d + {row['opt_n7']}@7d, alpha3={row['opt_alpha3']:.2f}) -> var={row['var_opt']:.5f} ({row['pct_var_reduction_opt_vs_all7']:+.1f}% vs all7)")

    print('\n=== [4] Engineering Chemistry Decision Map (Matched {3d, 7d, 28d} BCCD Studies) ===')
    dmap = chemistry_decision_map_from_cache()
    for rn, v in dmap.items():
        print(f"  {rn:30s} (S={v['n_studies']:2d}): B0={v['B0_MSE']:6.1f} | 3d={v['m3d_MSE']:6.1f} ({v['red3d_pct']:+5.1f}%, {100*v['frac28_captured_by_3d']:4.1f}% of 28d) | "
              f"7d={v['m7d_MSE']:6.1f} ({v['red7d_pct']:+5.1f}%, {100*v['frac28_captured_by_7d']:4.1f}% of 28d) | 28d={v['m28d_MSE']:5.1f}")
    print(f'\nPilot finished in {time.time()-t0:.1f}s')

if __name__ == '__main__':
    main()
