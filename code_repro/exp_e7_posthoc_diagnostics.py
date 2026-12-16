"""Exploratory Post-E4 Diagnostic (STRICTLY SEPARATED from PREREG_v11 primary confirmatory results):
Tests two mechanistic hypotheses discovered during E4 audit:
  (H1) Orthogonalized / Two-Stage CAHM (CAHM_2stage) and Global CAHM (CAHM_global = no h_J):
       Fixes intercept-kernel non-identifiability (where unconstrained REML collapsed Sigma_aa -> 0.0003
       into tau_loc2 = 0.154 with ell_x = 2.53, losing global domain shift on broad external catalogs
       and overfitting noisy plant batches).
       Stage 1 estimates (Sigma_aa, Sigma_ab, Sigma_bb) cleanly via CAHM_no_h (strictly PD).
       Stage 2 fixes Sigma_ab at Stage-1 REML and fits local residual GP (tau_loc2, ell_x, ell_g, sig2_t)
       strictly to remaining within-study spatial residuals (strictly PD by construction!).
  (H2) Two-Age (3d + 7d) Identifiability Rescue on External Domains (USDOT & UCI):
       Directly tests whether giving CAHM_global / CAHM_2stage both 3d and 7d observations identifies
       USDOT's rapid-hardening rate shift (b_J < 0, where 3d residual = +0.068 and 7d residual = -0.069
       cross zero toward 28d = -0.153) and rescues 28d calibration where single-age 3d fails!
Outputs: v11_crossage/results/e7_posthoc_diagnostics.json
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'

import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cahm_core as cc

def fit_cahm_2stage_reml(Z_mix: np.ndarray, age: np.ndarray, r: np.ndarray, g: np.ndarray):
    """Two-Stage Orthogonalized CAHM REML:
    Stage 1: Fit global hierarchical model r = mu0 + a_J + b_J*g(t) + eps(t) -> exact identifiable Sigma_ab!
    Stage 2: Hold Sigma_ab fixed at Stage-1 REML (preventing h_J from cannibalizing a_J!) and estimate
             residual local spatial field (tau_loc2, ell_x, ell_g) + heteroscedastic nuggets sig2_t via exact REML.
    Strictly PD by construction (Sigma_ab > 0 + Matern32*Exp >= 0 + diag(sig2_t) > 0)."""
    # Stage 1: pure global (a_J, b_J)
    p1 = cc.fit_cahm_reml(Z_mix, age, r, g, use_rate_b=True, use_local_h=False,
                          use_age_decay_h=False, use_hetero_nugget=True)
    s_aa, s_ab, s_bb = p1['Sigma_aa'], p1['Sigma_ab'], p1['Sigma_bb']

    # Stage 2: fit tau_loc2, ell_x, ell_g, sig2[0..3] holding Sigma_ab fixed
    gt = cc.g_mc2010(age)
    ngrp = cc.age_nugget_group(age)
    studies = sorted(set(g.tolist()))
    blocks = []
    for s in studies:
        idx = np.flatnonzero(g == s)
        gs = gt[idx]
        V_ab = np.full((len(idx), len(idx)), s_aa) + s_ab * (gs[:, None] + gs[None, :]) + s_bb * np.outer(gs, gs)
        blocks.append((V_ab, cdist(Z_mix[idx], Z_mix[idx], 'euclidean'),
                       np.abs(gs[:, None] - gs[None, :]), r[idx], ngrp[idx]))

    def obj_and_grad(th):
        tau2 = math.exp(th[0]); ex = math.exp(th[1]); eg = math.exp(th[2])
        sig2 = np.exp(th[3:7])
        oneV1 = 0.0; oneVY = 0.0; logdet = 0.0; cache = []
        for V_ab, Dx, Dg, rs, ng in blocks:
            n = len(rs)
            Kx, dKx = cc._matern32(Dx, ex)
            Kg, dKg = cc._exp_age_kernel(Dg, eg)
            V = V_ab + tau2 * (Kx * Kg)
            V[np.diag_indices(n)] += sig2[ng]
            try:
                cf = cho_factor(V, lower=True, check_finite=False)
            except np.linalg.LinAlgError:
                return 1e12, np.zeros_like(th)
            logdet += 2.0 * float(np.sum(np.log(np.diag(cf[0]))))
            V1 = cho_solve(cf, np.ones(n), check_finite=False)
            VY = cho_solve(cf, rs, check_finite=False)
            oneV1 += float(np.sum(V1)); oneVY += float(np.sum(VY))
            cache.append((cf, Kx, dKx, Kg, dKg, rs, ng, V1, VY))
        mu = oneVY / oneV1; inv1 = 1.0 / oneV1
        quad = 0.0; grad = np.zeros_like(th)
        for cf, Kx, dKx, Kg, dKg, rs, ng, V1, VY in cache:
            n = len(rs)
            alpha = VY - mu * V1
            quad += float(np.dot(rs - mu, alpha))
            Vinv = cho_solve(cf, np.eye(n), check_finite=False)
            W = Vinv - inv1 * np.outer(V1, V1) - np.outer(alpha, alpha)
            grad[0] += 0.5 * tau2 * float(np.sum(W * (Kx * Kg)))
            grad[1] += 0.5 * tau2 * float(np.sum(W * (dKx * Kg)))
            grad[2] += 0.5 * tau2 * float(np.sum(W * (Kx * dKg)))
            dW = np.diag(W)
            for q in range(4):
                mq = (ng == q)
                if np.any(mq):
                    grad[3 + q] += 0.5 * sig2[q] * float(np.sum(dW[mq]))
        return 0.5 * (logdet + quad + math.log(oneV1)), grad

    th0 = np.array([math.log(0.03), math.log(2.5), math.log(6.0)] + [math.log(max(x, 1e-3)) for x in p1['sig2']])
    bnds = [(-12.0, 4.0), (math.log(0.15), math.log(40.0)), (math.log(0.25), math.log(200.0))] + [(-10.0, 4.0)] * 4
    res = minimize(obj_and_grad, th0, jac=True, method='L-BFGS-B', bounds=bnds, options={'maxiter': 150, 'ftol': 1e-10})
    tau2, ex, eg = math.exp(res.x[0]), math.exp(res.x[1]), math.exp(res.x[2])
    sig2 = np.exp(res.x[3:7])

    # Recompute GLS mu and min_eig
    oneV1 = 0.0; oneVY = 0.0; min_eig = float('inf')
    for V_ab, Dx, Dg, rs, ng in blocks:
        n = len(rs)
        V = V_ab + tau2 * (cc._matern32(Dx, ex)[0] * cc._exp_age_kernel(Dg, eg)[0])
        V[np.diag_indices(n)] += sig2[ng]
        min_eig = min(min_eig, float(eigh(V, eigvals_only=True)[0]))
        cf = cho_factor(V, lower=True, check_finite=False)
        oneV1 += float(np.sum(cho_solve(cf, np.ones(n), check_finite=False)))
        oneVY += float(np.sum(cho_solve(cf, rs, check_finite=False)))
    mu = oneVY / oneV1

    return p1, dict(
        Sigma_aa=float(s_aa), Sigma_ab=float(s_ab), Sigma_bb=float(s_bb),
        rho_ab=float(p1['rho_ab']),
        tau_loc2=float(tau2), ell_x=float(ex), ell_g=float(eg),
        sig2=[float(x) for x in sig2], beta=[float(mu)],
        use_rate_b=True, use_local_h=True, use_age_decay_h=True, use_hetero_nugget=True,
        min_eig_train_blocks=float(min_eig), reml_nll=float(res.fun),
    )

def eval_external_variants(cname, X_e, y_e, age_e, mix_e, f_e, Z_e, par_map, par_b2l, horizons, k_list=(1, 3, 5, 10)):
    win28 = cc.AGE_WINDOWS['28d']
    idx28 = np.flatnonzero((age_e >= win28[0]) & (age_e <= win28[1]))
    m28_map = defaultdict(list)
    for i in idx28: m28_map[mix_e[i]].append(int(i))
    m28k = sorted(m28_map.keys())
    r_e = np.log(np.maximum(y_e, 0.5)) - np.log(np.maximum(f_e, 0.5))
    out = {}

    for wn in horizons:
        lo, hi = cc.AGE_WINDOWS[wn]
        iE = np.flatnonzero((age_e >= lo) & (age_e <= hi))
        emap = {}
        for i in iE:
            if mix_e[i] not in emap: emap[mix_e[i]] = int(i)
        ek = sorted(emap.keys())
        out[wn] = {}
        for k in k_list:
            if len(ek) < k: continue
            rgen = cc.rng_for(f'e7_{cname}_{wn}_k{k}')
            acc = defaultdict(list)
            for _ in range(200):
                p = list(ek); rgen.shuffle(p); ch = p[:k]; cset = set(ch)
                ci = np.array([emap[mk] for mk in ch], int)
                ei = np.array([ri for mk in m28k if mk not in cset for ri in m28_map[mk]], int)
                ye = y_e[ei]; fe = f_e[ei]; ae = age_e[ei]
                acc['B0'].append(float(np.mean((ye - fe) ** 2)))
                m2, v2 = cc.predict_b2_scalar(r_e[ci], par_b2l[wn])
                acc['B2_log'].append(float(np.mean((ye - cc.lognorm_pred_and_metrics(fe, np.full(len(ei), m2), np.full(len(ei), v2), ye)['y_mean']) ** 2)))
                for mname, par in par_map.items():
                    pm, pv, _ = cc.cahm_predict(Z_e[ci], age_e[ci], r_e[ci], Z_e[ei], ae, par)
                    lm = cc.lognorm_pred_and_metrics(fe, pm, pv, ye)
                    acc[mname].append(float(np.mean((ye - lm['y_mean']) ** 2)))
                    acc[f'{mname}_med'].append(float(np.mean((ye - lm['y_med']) ** 2)))
            out[wn][f'k{k}'] = {m: float(np.mean(v)) for m, v in acc.items()}

    # Two-age (3d + 7d) identifiability test when corpus has both 3d and 7d!
    if '3d' in horizons and '7d' in horizons:
        i3 = np.flatnonzero((age_e >= 2.5) & (age_e <= 3.5))
        i7 = np.flatnonzero((age_e >= 6.0) & (age_e <= 8.0))
        e3 = {}; e7 = {}
        for i in i3:
            if mix_e[i] not in e3: e3[mix_e[i]] = int(i)
        for i in i7:
            if mix_e[i] not in e7: e7[mix_e[i]] = int(i)
        both_k = sorted(set(e3.keys()) & set(e7.keys()))
        out['two_age_3d_plus_7d'] = {'n_paired_3d7d_mixes': len(both_k)}
        for k_pair in (2, 3, 5, 10):
            if len(both_k) < k_pair: continue
            rgen = cc.rng_for(f'e7_2age_{cname}_k{k_pair}')
            acc = defaultdict(list)
            for _ in range(200):
                p = list(both_k); rgen.shuffle(p); ch = p[:k_pair]; cset = set(ch)
                c3 = np.array([e3[mk] for mk in ch], int)
                c7 = np.array([e7[mk] for mk in ch], int)
                cboth = np.r_[c3, c7]
                ei = np.array([ri for mk in m28k if mk not in cset for ri in m28_map[mk]], int)
                ye = y_e[ei]; fe = f_e[ei]; ae = age_e[ei]
                acc['B0'].append(float(np.mean((ye - fe) ** 2)))
                for mname, par in par_map.items():
                    # Compare 3d-only (k_pair), 7d-only (k_pair), and 3d+7d (2*k_pair)
                    for tag, ci in [('3d_only', c3), ('7d_only', c7), ('3d_and_7d', cboth)]:
                        pm, pv, _ = cc.cahm_predict(Z_e[ci], age_e[ci], r_e[ci], Z_e[ei], ae, par)
                        lm = cc.lognorm_pred_and_metrics(fe, pm, pv, ye)
                        acc[f'{mname}_{tag}'].append(float(np.mean((ye - lm['y_mean']) ** 2)))
                        acc[f'{mname}_{tag}_med'].append(float(np.mean((ye - lm['y_med']) ** 2)))
            out['two_age_3d_plus_7d'][f'k{k_pair}_per_age'] = {m: float(np.mean(v)) for m, v in acc.items()}
    return out

def main():
    t0 = time.time()
    prereg_sha = cc.check_prereg_lock()
    d = cc.load_harmonized_v11(dedup_uci=True)
    m_b = (d['ds'] == 'BCCD'); m_u = (d['ds'] == 'UCI')

    # 1. Fit CAHM_unconstrained, CAHM_global (no_h), and CAHM_2stage (orthogonalized) on 100% dedup BCCD (COMMON_FEATURES_EXT)
    X_b, y_b, age_b, g_b = d['X_com'][m_b], d['y'][m_b], d['age'][m_b], d['g'][m_b]
    mix_idx_c = d['mix_idx_com']
    oof_b = cc.compute_inner_oof(X_b, y_b, g_b, family='HGB', seed=42, n_splits=5, key='e4_bccd_oof')
    r_b = np.log(np.maximum(y_b, 0.5)) - np.log(np.maximum(oof_b, 0.5))
    Z_b, _ = cc.impute_scale(X_b[:, mix_idx_c], X_b[:, mix_idx_c])

    par_uncon = cc.fit_cahm_reml(Z_b, age_b, r_b, g_b)
    par_glob, par_2st = fit_cahm_2stage_reml(Z_b, age_b, r_b, g_b)
    par_b2l = {wn: cc.fit_bivariate_reml_exact(r_b, age_b, g_b, cc.AGE_WINDOWS[wn]) for wn in ('3d', '7d')}
    _, mdl = cc.fit_predict_base(X_b, y_b, X_b[:2], family='HGB', seed=42)

    print('=== Parameter comparison (100% dedup BCCD OOF) ===', flush=True)
    for nm, p in [('CAHM_unconstrained', par_uncon), ('CAHM_global_no_h', par_glob), ('CAHM_2stage_orth', par_2st)]:
        print(f'  {nm:20s}: Sigma_aa={p["Sigma_aa"]:.5f}, Sigma_ab={p["Sigma_ab"]:+.5f}, Sigma_bb={p["Sigma_bb"]:.5f}, '
              f'rho_ab={p["rho_ab"]:+.3f}, tau_loc2={p["tau_loc2"]:.5f}, ell_x={p["ell_x"]:.2f}, '
              f'sig2={np.round(p["sig2"],4).tolist()}, min_eig={p["min_eig_train_blocks"]:.3e}', flush=True)

    # Identifiability Proposition 1 under clean Stage-1 Sigma_ab!
    s_aa, s_ab, s_bb = par_glob['Sigma_aa'], par_glob['Sigma_ab'], par_glob['Sigma_bb']
    det_ab = s_aa * s_bb - s_ab * s_ab
    prop1_clean = {}
    for td in (1.0, 3.0, 7.0, 14.0):
        gt = float(cc.g_mc2010(np.array([td]))[0])
        vf = (gt * gt * det_ab) / max(s_aa + 2*gt*s_ab + gt*gt*s_bb, 1e-12)
        prop1_clean[f'{int(td)}d'] = dict(
            g_t=gt, prior_var_a=s_aa, asymp_var_a_single_age=float(vf),
            max_frac_a_var_explained=float(1.0 - vf / s_aa),
            implied_rho_t_28=float((s_aa + gt*s_ab) / math.sqrt(s_aa * (s_aa + 2*gt*s_ab + gt*gt*s_bb))),
        )
    print('=== Clean Proposition 1 Identifiability (CAHM_global Sigma_ab) ===', json.dumps(prop1_clean, indent=2), flush=True)

    par_map = {'CAHM_uncon': par_uncon, 'CAHM_global': par_glob, 'CAHM_2stage': par_2st}
    gx = cc.load_external_csv('GXRB')
    us = cc.load_external_csv('USDOT')
    ext_res = {}
    for cname, Xe, ye, ae, me, hlist in [
        ('UCI', d['X_com'][m_u], d['y'][m_u], d['age'][m_u], d['mix_10'][m_u], ('3d', '7d')),
        ('GXRB', gx['X_com'], gx['y'], gx['age'], gx['mix_10'], ('7d',)),
        ('USDOT', us['X_com'], us['y'], us['age'], us['mix_10'], ('3d', '7d')),
    ]:
        fe = mdl.predict(Xe)
        _, Ze = cc.impute_scale(X_b[:, mix_idx_c], Xe[:, mix_idx_c])
        ext_res[cname] = eval_external_variants(cname, Xe, ye, ae, me, fe, Ze, par_map, par_b2l, hlist)
        print(f'\n=== External {cname} ===', flush=True)
        for wn in hlist:
            for k in (3, 10):
                kk = f'k{k}'
                if kk in ext_res[cname][wn]:
                    v = ext_res[cname][wn][kk]
                    print(f'  {wn} {kk}: B0={v["B0"]:6.2f} | B2={v["B2_log"]:6.2f} | '
                          f'uncon={v["CAHM_uncon"]:6.2f} | glob={v["CAHM_global"]:6.2f} (med={v["CAHM_global_med"]:6.2f}) | '
                          f'2st={v["CAHM_2stage"]:6.2f} (med={v["CAHM_2stage_med"]:6.2f})', flush=True)
        if 'two_age_3d_plus_7d' in ext_res[cname]:
            print(f'  TWO-AGE 3d+7d ({cname}):', flush=True)
            for kk in ('k3_per_age', 'k5_per_age', 'k10_per_age'):
                if kk in ext_res[cname]['two_age_3d_plus_7d']:
                    v = ext_res[cname]['two_age_3d_plus_7d'][kk]
                    print(f'    {kk}: B0={v["B0"]:6.2f} | '
                          f'glob[3d={v["CAHM_global_3d_only"]:6.2f}, 7d={v["CAHM_global_7d_only"]:6.2f}, 3d+7d={v["CAHM_global_3d_and_7d"]:6.2f}] | '
                          f'2st[3d={v["CAHM_2stage_3d_only"]:6.2f}, 7d={v["CAHM_2stage_7d_only"]:6.2f}, 3d+7d={v["CAHM_2stage_3d_and_7d"]:6.2f}]', flush=True)

    # 2. Quick 5-fold BCCD check comparing CAHM_uncon, CAHM_global, CAHM_2stage on 7d & 3d k=3 distinct-mix (rep=0..2 -> 15 folds)
    X_all, y_all, age_all, g_all, mix_all = d['X_all'][m_b], d['y'][m_b], d['age'][m_b], d['g'][m_b], d['mix_d1'][m_b]
    mix_idx_a = d['mix_idx_all']
    bccd_acc = {wn: defaultdict(lambda: defaultdict(list)) for wn in ('7d', '3d')}
    win28 = cc.AGE_WINDOWS['28d']
    for rep in range(3):
        for fi, te_s in enumerate(cc.make_group_folds(g_all, n_splits=5, key=f'bccd_outer_rep{rep}')):
            tset = set(te_s); te_m = np.array([s in tset for s in g_all], bool); tr_m = ~te_m
            seed = 1000 + rep * 17 + fi
            pred_te, _ = cc.fit_predict_base(X_all[tr_m], y_all[tr_m], X_all[te_m], family='HGB', seed=seed)
            oof_tr = cc.compute_inner_oof(X_all[tr_m], y_all[tr_m], g_all[tr_m], family='HGB', seed=seed*10, n_splits=5, key=f'inner_r{rep}_f{fi}')
            r_tr = np.log(np.maximum(y_all[tr_m], 0.5)) - np.log(np.maximum(oof_tr, 0.5))
            Z_tr, Z_te = cc.impute_scale(X_all[tr_m][:, mix_idx_a], X_all[te_m][:, mix_idx_a])
            p_u = cc.fit_cahm_reml(Z_tr, age_all[tr_m], r_tr, g_all[tr_m])
            p_g, p_2 = fit_cahm_2stage_reml(Z_tr, age_all[tr_m], r_tr, g_all[tr_m])
            y_te = y_all[te_m]; age_te = age_all[te_m]; g_te = g_all[te_m]; mix_te = mix_all[te_m]
            for s in sorted(te_s):
                ii = np.flatnonzero(g_te == s)
                i28 = ii[(age_te[ii] >= win28[0]) & (age_te[ii] <= win28[1])]
                m28_map = defaultdict(list)
                for ri in i28: m28_map[mix_te[ri]].append(int(ri))
                m28k = sorted(m28_map.keys())
                for wn in ('7d', '3d'):
                    lo, hi = cc.AGE_WINDOWS[wn]
                    iE = ii[(age_te[ii] >= lo) & (age_te[ii] <= hi)]
                    emap = {}
                    for ri in iE:
                        if mix_te[ri] not in emap: emap[mix_te[ri]] = int(ri)
                    ek = sorted(emap.keys())
                    if len(ek) < 3 or (len(m28k) - min(3, len(set(ek) & set(m28k)))) < 3:
                        continue
                    rgen = cc.rng_for(f'e2_nested_{wn}_r{rep}_s{s}')
                    for _ in range(20):
                        perm = list(ek); rgen.shuffle(perm); ch = perm[:3]; cset = set(ch)
                        ci = np.array([emap[mk] for mk in ch], int)
                        ei = np.array([ri for mk in m28k if mk not in cset for ri in m28_map[mk]], int)
                        rc = np.log(np.maximum(y_te[ci], 0.5)) - np.log(np.maximum(pred_te[ci], 0.5))
                        ye = y_te[ei]; fe = pred_te[ei]; ae = age_te[ei]
                        bccd_acc[wn][s]['B0'].append(float(np.mean((ye - fe) ** 2)))
                        for mn, pp in [('CAHM_uncon', p_u), ('CAHM_global', p_g), ('CAHM_2stage', p_2)]:
                            pm, pv, _ = cc.cahm_predict(Z_te[ci], age_te[ci], rc, Z_te[ei], ae, pp)
                            lm = cc.lognorm_pred_and_metrics(fe, pm, pv, ye)
                            bccd_acc[wn][s][mn].append(float(np.mean((ye - lm['y_mean']) ** 2)))
                            bccd_acc[wn][s][f'{mn}_cov95'].append(float(np.mean(lm['cov95'])))
                            bccd_acc[wn][s][f'{mn}_crps'].append(float(np.mean(lm['crps'])))

    bccd_sum = {}
    for wn in ('7d', '3d'):
        sl = sorted(bccd_acc[wn].keys())
        bccd_sum[wn] = {
            'n_studies': len(sl),
            'metrics': {
                k: float(np.mean([np.mean(bccd_acc[wn][s][k]) for s in sl]))
                for k in bccd_acc[wn][sl[0]].keys()
            }
        }
    print('\n=== BCCD 3x5 CV comparison ===', json.dumps(bccd_sum, indent=2), flush=True)

    out = dict(
        timestamp_utc=cc.utc_now(),
        prereg_sha256=prereg_sha,
        status='EXPLORATORY_POSTHOC_DIAGNOSTIC_NOT_PRIMARY_PREREG',
        runtime_sec=round(time.time() - t0, 2),
        bccd_params_comparison=dict(CAHM_uncon=par_uncon, CAHM_global=par_glob, CAHM_2stage=par_2st),
        clean_proposition1_identifiability=prop1_clean,
        external_corpora=ext_res,
        bccd_3x5_comparison=bccd_sum,
    )
    (cc.RES_DIR / 'e7_posthoc_diagnostics.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    print('=== E7 DIAGNOSTIC COMPLETED in', out['runtime_sec'], 's ===', flush=True)

if __name__ == '__main__':
    main()
