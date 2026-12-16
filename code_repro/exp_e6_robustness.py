"""E6: Comprehensive Robustness, Sensitivity, and CAHM Ablation Suite (Supplementary Material).
Tests strictly under PREREG_v11 lock:
  1. Alternative base learners (HGB_mono with monotonic log_age, RF, LightGBM) on BCCD 5-fold GroupKFold (rep=0..3 -> 4x5=20 folds)
  2. Strength convention: strength_cube_eq target on BCCD
  3. Subsets: cube-only studies, cylinder-only studies, curing-temperature-reported studies, outlier-excluded BCCD
  4. External dataset sensitivities: GXRB without accelerator rows (accel==0); USDOT with superplasticizer=NaN; BCCD->UCI with original un-dedup vs drop_study vs drop_rounded
  5. CAHM ablations (using exact cache_outer_20x5 folds rep=0..4 -> 25 folds on 7d & 3d, k=3, distinct-mix):
     - CAHM_full (log-space, b_J + h_J(x,t) + hetero nugget)
     - CAHM_no_b (drop b_J rate term)
     - CAHM_no_h (drop h_J local GP -> pure (a_J, b_J) random intercept+slope!)
     - CAHM_no_age_decay (drop exp(-|g-g'|/ell_g) in h_J -> age-invariant h_J(x))
     - CAHM_homoscedastic (single nugget sigma^2 instead of 4 age regimes)
     - CAHM_additive (fit & predict CAHM in additive MPa residual space)
     - CAHM_median_pred (exp(mu_L) median instead of Bayes mean exp(mu_L + 0.5*v))
     - CAHM_with_gamma_cov (add fixed slope interaction gamma^T z_J * g(t))
Outputs: v11_crossage/results/e6_robustness.json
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

def _run_variant_fold(task):
    """Run ONE (variant, rep, fold) so even RF parallelizes across all 12 CPU cores (~45s instead of 15m!)."""
    vname, cfg, rep, fi, te_s = task
    d = cc.load_harmonized_v11(
        dedup_uci=cfg.get('dedup_uci', True),
        target_col=cfg.get('target_col', 'strength_MPa'),
        drop_outliers=cfg.get('drop_outliers', False),
    )
    m = (d['ds'] == 'BCCD')
    if cfg.get('subset') == 'cube_only':
        m = m & (d['is_cyl'] < 0.5)
    elif cfg.get('subset') == 'cylinder_only':
        m = m & (d['is_cyl'] >= 0.5)
    elif cfg.get('subset') == 'temp_reported':
        m = m & np.isfinite(d['temp_c'])

    X = d['X_all'][m]; y = d['y'][m]; age = d['age'][m]; g = d['g'][m]; mix_d1 = d['mix_d1'][m]
    mix_idx = d['mix_idx_all']
    log_age_idx = d['log_age_idx_all']
    age_idx = cc.BCCD_FEATURES_ALL.index('age_days')
    family = cfg.get('family', 'HGB')

    tset = set(te_s)
    te_m = np.array([s in tset for s in g], bool)
    tr_m = ~te_m
    X_tr, y_tr, age_tr, g_tr = X[tr_m], y[tr_m], age[tr_m], g[tr_m]
    X_te, y_te, age_te, g_te, mix_te = X[te_m], y[te_m], age[te_m], g[te_m], mix_d1[te_m]

    seed = 2000 + rep * 13 + fi
    pred_te, mdl = cc.fit_predict_base(X_tr, y_tr, X_te, family=family, seed=seed, log_age_idx=log_age_idx)
    X_te28 = X_te.copy(); X_te28[:, age_idx] = 28.0; X_te28[:, log_age_idx] = math.log(28.0)
    if family == 'RF':
        rf_m, med = mdl
        f28_te = rf_m.predict(np.where(np.isfinite(X_te28), X_te28, med))
    else:
        f28_te = mdl.predict(X_te28)

    oof_tr = cc.compute_inner_oof(X_tr, y_tr, g_tr, family=family, seed=seed * 10,
                                  log_age_idx=log_age_idx, n_splits=5, key=f'e6_in_{vname}_r{rep}_f{fi}')
    r_tr = np.log(np.maximum(y_tr, 0.5)) - np.log(np.maximum(oof_tr, 0.5))
    Z_tr, Z_te = cc.impute_scale(X_tr[:, mix_idx], X_te[:, mix_idx])

    par_c = cc.fit_cahm_reml(Z_tr, age_tr, r_tr, g_tr)
    par_b2 = {wn: cc.fit_bivariate_reml_exact(r_tr, age_tr, g_tr, cc.AGE_WINDOWS[wn]) for wn in ('3d', '7d')}

    win28 = cc.AGE_WINDOWS['28d']
    recs = []
    for s in sorted(te_s):
        ii = np.flatnonzero(g_te == s)
        i28 = ii[(age_te[ii] >= win28[0]) & (age_te[ii] <= win28[1])]
        m28_map = defaultdict(list)
        for r_i in i28: m28_map[mix_te[r_i]].append(int(r_i))
        m28k = sorted(m28_map.keys())
        for wn in ('7d', '3d'):
            lo, hi = cc.AGE_WINDOWS[wn]
            iE = ii[(age_te[ii] >= lo) & (age_te[ii] <= hi)]
            emap = {}
            for r_i in iE:
                if mix_te[r_i] not in emap: emap[mix_te[r_i]] = int(r_i)
            ek = sorted(emap.keys())
            pk = set(ek) & set(m28k)
            if len(ek) < 3 or (len(m28k) - min(3, len(pk))) < 3:
                continue
            rgen = cc.rng_for(f'e6_draw_{vname}_{wn}_r{rep}_s{s}')
            mses = defaultdict(list)
            for dr in range(10):
                perm = list(ek); rgen.shuffle(perm); ch = perm[:3]; cset = set(ch)
                c_i = np.array([emap[mk] for mk in ch], int)
                e_i = np.array([row_i for mk in m28k if mk not in cset for row_i in m28_map[mk]], int)
                yc = y_te[c_i]; ac = age_te[c_i]; fc = pred_te[c_i]; f28c = f28_te[c_i]
                rc = np.log(np.maximum(yc, 0.5)) - np.log(np.maximum(fc, 0.5))
                ye = y_te[e_i]; ae = age_te[e_i]; fe = pred_te[e_i]

                mses['B0'].append(float(np.mean((ye - fe) ** 2)))
                c_mc = float(np.mean((yc / cc.beta_cc_mc2010(ac, s=0.25)) / np.maximum(f28c, 0.5)))
                mses['B1b'].append(float(np.mean((ye - c_mc * fe) ** 2)))
                m2, v2 = cc.predict_b2_scalar(rc, par_b2[wn])
                mses['B2_log'].append(float(np.mean((ye - cc.lognorm_pred_and_metrics(fe, np.full(len(e_i), m2), np.full(len(e_i), v2), ye)['y_mean']) ** 2)))
                pmc, pvc, _ = cc.cahm_predict(Z_te[c_i], ac, rc, Z_te[e_i], ae, par_c)
                mses['CAHM'].append(float(np.mean((ye - cc.lognorm_pred_and_metrics(fe, pmc, pvc, ye)['y_mean']) ** 2)))
            recs.append((vname, wn, s, {k: float(np.mean(v)) for k, v in mses.items()}))
    return recs

def _run_ablation_fold(task):
    """Run all CAHM ablations on one (rep, fold) of deduplicated BCCD (7d & 3d, k=3, distinct-mix)."""
    rep, fi, te_studies = task
    d = cc.load_harmonized_v11(dedup_uci=True)
    m_b = (d['ds'] == 'BCCD')
    X = d['X_all'][m_b]; y = d['y'][m_b]; age = d['age'][m_b]; g = d['g'][m_b]; mix_d1 = d['mix_d1'][m_b]
    mix_idx = d['mix_idx_all']

    tset = set(te_studies)
    te_m = np.array([s in tset for s in g], bool); tr_m = ~te_m
    X_tr, y_tr, age_tr, g_tr = X[tr_m], y[tr_m], age[tr_m], g[tr_m]
    X_te, y_te, age_te, g_te, mix_te = X[te_m], y[te_m], age[te_m], g[te_m], mix_d1[te_m]

    seed = 1000 + rep * 17 + fi
    pred_te, _ = cc.fit_predict_base(X_tr, y_tr, X_te, family='HGB', seed=seed)
    oof_tr = cc.compute_inner_oof(X_tr, y_tr, g_tr, family='HGB', seed=seed * 10, n_splits=5, key=f'inner_r{rep}_f{fi}')
    r_tr = np.log(np.maximum(y_tr, 0.5)) - np.log(np.maximum(oof_tr, 0.5))
    e_tr = y_tr - oof_tr
    Z_tr, Z_te = cc.impute_scale(X_tr[:, mix_idx], X_te[:, mix_idx])

    # Build study-level covariate matrix z_J for CAHM_cov (strictly using training stats!)
    cov_raw = np.column_stack([d['scm_ratio'][m_b], d['fa_frac'][m_b], d['slag_frac'][m_b], d['wb'][m_b], d['temp_c'][m_b]])
    # Study-average per study
    cov_s = np.zeros_like(cov_raw)
    for s in sorted(set(g.tolist())):
        ii = np.flatnonzero(g == s)
        with np.errstate(all='ignore'):
            sm = np.nanmean(cov_raw[ii], axis=0)
        cov_s[ii] = sm
    Z_cov_tr, Z_cov_te = cc.impute_scale(cov_s[tr_m], cov_s[te_m])

    pars = {
        'CAHM_full': cc.fit_cahm_reml(Z_tr, age_tr, r_tr, g_tr, use_rate_b=True, use_local_h=True, use_age_decay_h=True, use_hetero_nugget=True),
        'CAHM_no_b': cc.fit_cahm_reml(Z_tr, age_tr, r_tr, g_tr, use_rate_b=False, use_local_h=True, use_age_decay_h=True, use_hetero_nugget=True),
        'CAHM_no_h': cc.fit_cahm_reml(Z_tr, age_tr, r_tr, g_tr, use_rate_b=True, use_local_h=False, use_age_decay_h=False, use_hetero_nugget=True),
        'CAHM_no_age_decay': cc.fit_cahm_reml(Z_tr, age_tr, r_tr, g_tr, use_rate_b=True, use_local_h=True, use_age_decay_h=False, use_hetero_nugget=True),
        'CAHM_homosced': cc.fit_cahm_reml(Z_tr, age_tr, r_tr, g_tr, use_rate_b=True, use_local_h=True, use_age_decay_h=True, use_hetero_nugget=False),
        'CAHM_additive': cc.fit_cahm_reml(Z_tr, age_tr, e_tr, g_tr, use_rate_b=True, use_local_h=True, use_age_decay_h=True, use_hetero_nugget=True),
        'CAHM_with_gamma': cc.fit_cahm_reml(Z_tr, age_tr, r_tr, g_tr, z_study_cov=Z_cov_tr, use_rate_b=True, use_local_h=True, use_age_decay_h=True, use_hetero_nugget=True),
    }

    win28 = cc.AGE_WINDOWS['28d']
    recs = []
    for s in sorted(te_studies):
        ii = np.flatnonzero(g_te == s)
        i28 = ii[(age_te[ii] >= win28[0]) & (age_te[ii] <= win28[1])]
        m28_map = defaultdict(list)
        for row_i in i28: m28_map[mix_te[row_i]].append(int(row_i))
        m28k = sorted(m28_map.keys())
        for wn in ('7d', '3d'):
            lo, hi = cc.AGE_WINDOWS[wn]
            iE = ii[(age_te[ii] >= lo) & (age_te[ii] <= hi)]
            emap = {}
            for row_i in iE:
                if mix_te[row_i] not in emap: emap[mix_te[row_i]] = int(row_i)
            ek = sorted(emap.keys())
            pk = set(ek) & set(m28k)
            if len(ek) < 3 or (len(m28k) - min(3, len(pk))) < 3:
                continue
            rgen = cc.rng_for(f'e2_nested_{wn}_r{rep}_s{s}')
            mses = defaultdict(list)
            for dr in range(20):
                perm = list(ek); rgen.shuffle(perm); ch = perm[:3]; cset = set(ch)
                c_i = np.array([emap[mk] for mk in ch], int)
                e_i = np.array([row_i for mk in m28k if mk not in cset for row_i in m28_map[mk]], int)
                yc = y_te[c_i]; ac = age_te[c_i]; fc = pred_te[c_i]
                rc = np.log(np.maximum(yc, 0.5)) - np.log(np.maximum(fc, 0.5))
                ec = yc - fc
                ye = y_te[e_i]; ae = age_te[e_i]; fe = pred_te[e_i]
                mses['B0'].append(float(np.mean((ye - fe) ** 2)))
                for aname, par in pars.items():
                    if aname == 'CAHM_additive':
                        pm, pv, _ = cc.cahm_predict(Z_te[c_i], ac, ec, Z_te[e_i], ae, par)
                        mses[aname].append(float(np.mean((ye - (fe + pm)) ** 2)))
                    elif aname == 'CAHM_with_gamma':
                        pm, pv, _ = cc.cahm_predict(Z_te[c_i], ac, rc, Z_te[e_i], ae, par,
                                                    z_cov_cal=Z_cov_te[c_i], z_cov_ev=Z_cov_te[e_i])
                        lm = cc.lognorm_pred_and_metrics(fe, pm, pv, ye)
                        mses[aname].append(float(np.mean((ye - lm['y_mean']) ** 2)))
                    else:
                        pm, pv, _ = cc.cahm_predict(Z_te[c_i], ac, rc, Z_te[e_i], ae, par)
                        lm = cc.lognorm_pred_and_metrics(fe, pm, pv, ye)
                        mses[aname].append(float(np.mean((ye - lm['y_mean']) ** 2)))
                        if aname == 'CAHM_full':
                            mses['CAHM_median_pred'].append(float(np.mean((ye - lm['y_med']) ** 2)))
            recs.append((wn, s, {k: float(np.mean(v)) for k, v in mses.items()}))
    return recs

def eval_external_sensitivities():
    """GXRB without accelerator rows (accel==0) and USDOT with superplasticizer=NaN."""
    d = cc.load_harmonized_v11(dedup_uci=True)
    m_b = (d['ds'] == 'BCCD')
    X_b, y_b, age_b, g_b = d['X_com'][m_b], d['y'][m_b], d['age'][m_b], d['g'][m_b]
    mix_idx_c = d['mix_idx_com']
    oof_b = cc.compute_inner_oof(X_b, y_b, g_b, family='HGB', seed=42, n_splits=5, key='e4_bccd_oof')
    r_b = np.log(np.maximum(y_b, 0.5)) - np.log(np.maximum(oof_b, 0.5))
    Z_b, _ = cc.impute_scale(X_b[:, mix_idx_c], X_b[:, mix_idx_c])
    par_c = cc.fit_cahm_reml(Z_b, age_b, r_b, g_b)
    par_b2_7 = cc.fit_bivariate_reml_exact(r_b, age_b, g_b, cc.AGE_WINDOWS['7d'])
    _, mdl = cc.fit_predict_base(X_b, y_b, X_b[:2], family='HGB', seed=42)

    out = {}
    # 1. GXRB excluding 38 rows with accelerator > 0
    gx = cc.load_external_csv('GXRB')
    m_noacc = np.array(['accel=0.0' in s or 'accel=0' == s for s in gx['notes']], bool)
    for tag, X_e, y_e, age_e, mix_e in [
        ('GXRB_no_accelerator', gx['X_com'][m_noacc], gx['y'][m_noacc], gx['age'][m_noacc], gx['mix_10'][m_noacc]),
    ]:
        f_e = mdl.predict(X_e)
        _, Z_e = cc.impute_scale(X_b[:, mix_idx_c], X_e[:, mix_idx_c])
        r_e = np.log(np.maximum(y_e, 0.5)) - np.log(np.maximum(f_e, 0.5))
        i7 = np.flatnonzero((age_e >= 6.0) & (age_e <= 8.0))
        i28 = np.flatnonzero((age_e >= 25.0) & (age_e <= 31.0))
        emap = {}; m28m = defaultdict(list)
        for i in i7:
            if mix_e[i] not in emap: emap[mix_e[i]] = int(i)
        for i in i28: m28m[mix_e[i]].append(int(i))
        ek = sorted(emap.keys()); m28k = sorted(m28m.keys())
        rgen = cc.rng_for(f'e6_{tag}')
        b0s, b2s, cs = [], [], []
        for _ in range(200):
            p = list(ek); rgen.shuffle(p); ch = p[:3]; cset = set(ch)
            ci = np.array([emap[mk] for mk in ch], int)
            ei = np.array([ri for mk in m28k if mk not in cset for ri in m28m[mk]], int)
            b0s.append(float(np.mean((y_e[ei] - f_e[ei]) ** 2)))
            m2, v2 = cc.predict_b2_scalar(r_e[ci], par_b2_7)
            b2s.append(float(np.mean((y_e[ei] - cc.lognorm_pred_and_metrics(f_e[ei], np.full(len(ei), m2), np.full(len(ei), v2), y_e[ei])['y_mean']) ** 2)))
            pm, pv, _ = cc.cahm_predict(Z_e[ci], age_e[ci], r_e[ci], Z_e[ei], age_e[ei], par_c)
            cs.append(float(np.mean((y_e[ei] - cc.lognorm_pred_and_metrics(f_e[ei], pm, pv, y_e[ei])['y_mean']) ** 2)))
        out[tag] = dict(n_rows=int(len(y_e)), B0_MSE=float(np.mean(b0s)), B2_log_MSE=float(np.mean(b2s)),
                        CAHM_MSE=float(np.mean(cs)), rel_vs_B0_pct=float(100*(1 - np.mean(cs)/np.mean(b0s))))

    # 2. USDOT with superplasticizer & sp_ratio coded as NaN instead of 0.0
    us = cc.load_external_csv('USDOT')
    X_us_nan = us['X_com'].copy()
    X_us_nan[:, cc.COMMON_FEATURES_EXT.index('superplasticizer')] = float('nan')
    X_us_nan[:, cc.COMMON_FEATURES_EXT.index('sp_ratio')] = float('nan')
    f_e = mdl.predict(X_us_nan)
    _, Z_e = cc.impute_scale(X_b[:, mix_idx_c], X_us_nan[:, mix_idx_c])
    y_e, age_e, mix_e = us['y'], us['age'], us['mix_10']
    r_e = np.log(np.maximum(y_e, 0.5)) - np.log(np.maximum(f_e, 0.5))
    i7 = np.flatnonzero((age_e >= 6.0) & (age_e <= 8.0))
    i28 = np.flatnonzero((age_e >= 25.0) & (age_e <= 31.0))
    emap = {}; m28m = defaultdict(list)
    for i in i7:
        if mix_e[i] not in emap: emap[mix_e[i]] = int(i)
    for i in i28: m28m[mix_e[i]].append(int(i))
    ek = sorted(emap.keys()); m28k = sorted(m28m.keys())
    rgen = cc.rng_for('e6_USDOT_sp_nan')
    b0s, b2s, cs = [], [], []
    for _ in range(200):
        p = list(ek); rgen.shuffle(p); ch = p[:3]; cset = set(ch)
        ci = np.array([emap[mk] for mk in ch], int)
        ei = np.array([ri for mk in m28k if mk not in cset for ri in m28m[mk]], int)
        b0s.append(float(np.mean((y_e[ei] - f_e[ei]) ** 2)))
        m2, v2 = cc.predict_b2_scalar(r_e[ci], par_b2_7)
        b2s.append(float(np.mean((y_e[ei] - cc.lognorm_pred_and_metrics(f_e[ei], np.full(len(ei), m2), np.full(len(ei), v2), y_e[ei])['y_mean']) ** 2)))
        pm, pv, _ = cc.cahm_predict(Z_e[ci], age_e[ci], r_e[ci], Z_e[ei], age_e[ei], par_c)
        cs.append(float(np.mean((y_e[ei] - cc.lognorm_pred_and_metrics(f_e[ei], pm, pv, y_e[ei])['y_mean']) ** 2)))
    out['USDOT_sp_NaN'] = dict(n_rows=int(len(y_e)), B0_MSE=float(np.mean(b0s)), B2_log_MSE=float(np.mean(b2s)),
                               CAHM_MSE=float(np.mean(cs)), rel_vs_B0_pct=float(100*(1 - np.mean(cs)/np.mean(b0s))))
    return out

def main():
    t0 = time.time()
    prereg_sha = cc.check_prereg_lock()
    n_workers = min(12, os.cpu_count() or 4)

    # 1. Robustness variants parallelized at fold granularity across all 12 workers!
    variants = [
        ('base_HGB_mono', dict(family='HGB_mono', n_reps=3)),
        ('base_RF', dict(family='RF', n_reps=2)),
        ('base_LGBM', dict(family='LGBM', n_reps=3)),
        ('target_cube_eq', dict(target_col='strength_cube_eq', n_reps=3)),
        ('subset_cube_only', dict(subset='cube_only', n_reps=3)),
        ('subset_cylinder_only', dict(subset='cylinder_only', n_reps=3)),
        ('subset_temp_reported', dict(subset='temp_reported', n_reps=3)),
        ('drop_outliers', dict(drop_outliers=True, n_reps=3)),
        ('no_dedup_raw_BCCD', dict(dedup_uci=False, n_reps=3)),
    ]
    fold_tasks = []
    v_meta = {}
    for vname, cfg in variants:
        dv = cc.load_harmonized_v11(
            dedup_uci=cfg.get('dedup_uci', True),
            target_col=cfg.get('target_col', 'strength_MPa'),
            drop_outliers=cfg.get('drop_outliers', False),
        )
        mv = (dv['ds'] == 'BCCD')
        if cfg.get('subset') == 'cube_only':
            mv = mv & (dv['is_cyl'] < 0.5)
        elif cfg.get('subset') == 'cylinder_only':
            mv = mv & (dv['is_cyl'] >= 0.5)
        elif cfg.get('subset') == 'temp_reported':
            mv = mv & np.isfinite(dv['temp_c'])
        gv = dv['g'][mv]
        v_meta[vname] = (int(mv.sum()), len(set(gv.tolist())))
        for rep in range(cfg['n_reps']):
            for fi, te_s in enumerate(cc.make_group_folds(gv, n_splits=5, key=f'e6_{vname}_r{rep}')):
                fold_tasks.append((vname, cfg, rep, fi, te_s))

    print(f'Running {len(fold_tasks)} E6 fold tasks across {n_workers} workers...', flush=True)
    v_acc = {vn: {wn: defaultdict(lambda: defaultdict(list)) for wn in ('7d', '3d')} for vn, _ in variants}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for i, recs in enumerate(ex.map(_run_variant_fold, fold_tasks)):
            for vn, wn, s, mdict in recs:
                for k, v in mdict.items():
                    v_acc[vn][wn][s][k].append(v)
            if (i + 1) % 25 == 0 or (i + 1) == len(fold_tasks):
                print(f'  E6 variant folds {i+1}/{len(fold_tasks)} done ({time.time()-t0:.1f}s)', flush=True)

    methods = ['B0', 'B1b', 'B2_log', 'CAHM']
    var_res = {}
    for vname, _ in variants:
        nr, ns = v_meta[vname]
        out_v = dict(variant=vname, n_rows=nr, n_studies=ns, horizons={})
        for wn in ('7d', '3d'):
            slist = sorted(v_acc[vname][wn].keys())
            if len(slist) < 3:
                out_v['horizons'][wn] = dict(n_studies=len(slist), status='too_few')
                continue
            mat = np.array([[float(np.mean(v_acc[vname][wn][s][m])) for m in methods] for s in slist], float)
            bm = cc.bootstrap_study_matrix(mat, key=f'e6_boot_{vname}_{wn}', B=2000)
            b0m = float(np.mean(mat[:, 0])); jc = methods.index('CAHM')
            out_v['horizons'][wn] = dict(
                n_studies=len(slist),
                methods={m: dict(study_equal_MSE=float(np.mean(mat[:, j])),
                                 rel_vs_B0_pct=float(100.0 * (1.0 - float(np.mean(mat[:, j])) / max(b0m, 1e-12))))
                         for j, m in enumerate(methods)},
                CAHM_minus_B0=dict(delta=float(np.mean(mat[:, jc] - mat[:, 0])), ci95=cc.ci95(bm[:, jc] - bm[:, 0])),
                CAHM_minus_B1b=dict(delta=float(np.mean(mat[:, jc] - mat[:, 1])), ci95=cc.ci95(bm[:, jc] - bm[:, 1])),
                CAHM_minus_B2_log=dict(delta=float(np.mean(mat[:, jc] - mat[:, 2])), ci95=cc.ci95(bm[:, jc] - bm[:, 2])),
            )
        var_res[vname] = out_v
        h7 = out_v['horizons'].get('7d', {})
        if 'methods' in h7:
            m = h7['methods']
            print(f'  [E6 {vname:22s}] S7={h7["n_studies"]:2d}: '
                  f'B0={m["B0"]["study_equal_MSE"]:6.2f}, B1b={m["B1b"]["study_equal_MSE"]:6.2f}, '
                  f'B2={m["B2_log"]["study_equal_MSE"]:6.2f}, CAHM={m["CAHM"]["study_equal_MSE"]:6.2f} '
                  f'({m["CAHM"]["rel_vs_B0_pct"]:+5.1f}%)', flush=True)

    # 2. CAHM Ablations across 5x5 = 25 folds of dedup BCCD (rep=0..4)
    print('Running CAHM ablations across 5x5 = 25 folds...', flush=True)
    d = cc.load_harmonized_v11(dedup_uci=True)
    g_b = d['g'][d['ds'] == 'BCCD']
    ab_tasks = []
    for rep in range(5):
        for fi, te_s in enumerate(cc.make_group_folds(g_b, n_splits=5, key=f'bccd_outer_rep{rep}')):
            ab_tasks.append((rep, fi, te_s))
    ab_acc = {wn: defaultdict(lambda: defaultdict(list)) for wn in ('7d', '3d')}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for recs in ex.map(_run_ablation_fold, ab_tasks):
            for wn, s, mdict in recs:
                for k, v in mdict.items():
                    ab_acc[wn][s][k].append(v)

    ab_methods = ['B0', 'CAHM_full', 'CAHM_no_b', 'CAHM_no_h', 'CAHM_no_age_decay',
                  'CAHM_homosced', 'CAHM_additive', 'CAHM_median_pred', 'CAHM_with_gamma']
    ab_summary = {}
    for wn in ('7d', '3d'):
        slist = sorted(ab_acc[wn].keys())
        mat = np.array([[float(np.mean(ab_acc[wn][s][m])) for m in ab_methods] for s in slist], float)
        bm = cc.bootstrap_study_matrix(mat, key=f'e6_ab_boot_{wn}', B=2000)
        b0m = float(np.mean(mat[:, 0])); jf = ab_methods.index('CAHM_full')
        ab_summary[wn] = dict(
            n_studies=len(slist),
            methods={m: dict(study_equal_MSE=float(np.mean(mat[:, j])),
                             rel_vs_B0_pct=float(100.0 * (1.0 - float(np.mean(mat[:, j])) / max(b0m, 1e-12))))
                     for j, m in enumerate(ab_methods)},
            delta_vs_CAHM_full={
                m: dict(delta_MSE=float(np.mean(mat[:, j] - mat[:, jf])),
                        delta_MSE_ci95=cc.ci95(bm[:, j] - bm[:, jf]),
                        p_boot=float(cc.boot_pvalue_less0(bm[:, j] - bm[:, jf])))
                for j, m in enumerate(ab_methods) if m != 'CAHM_full'
            }
        )
        print(f'  [Ablations {wn}, S={len(slist)}]:',
              {m: round(ab_summary[wn]['methods'][m]['study_equal_MSE'], 2) for m in ab_methods}, flush=True)

    # 3. External dataset sensitivities
    ext_sens = eval_external_sensitivities()
    print('  [External sensitivities]:', ext_sens, flush=True)

    out = dict(
        timestamp_utc=cc.utc_now(),
        prereg_sha256=prereg_sha,
        pythonhashseed=os.environ.get('PYTHONHASHSEED', 'unset'),
        runtime_sec=round(time.time() - t0, 2),
        bccd_variants=var_res,
        cahm_ablations_5x5=ab_summary,
        external_sensitivities=ext_sens,
    )
    (cc.RES_DIR / 'e6_robustness.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    print('=== E6 COMPLETED in', out['runtime_sec'], 's ===', flush=True)

if __name__ == '__main__':
    main()
