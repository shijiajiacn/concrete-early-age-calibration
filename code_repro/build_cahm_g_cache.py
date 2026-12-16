"""Build companion 20x5 outer-fold cache for CAHM-G (global kinetics component, 8 params)
and exact outer f_hat(x, t=28), verifying bit-for-bit identical inner OOF residuals against
results/cache_outer_20x5.pkl.
Outputs:
  - v11_crossage/results/cache_cahm_g_20x5.pkl
  - v11_crossage/results/cahm_g_outer_folds_summary.json
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'

import json
import math
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cahm_core as cc

_G_BCCD = None

def _init_worker():
    global _G_BCCD
    d = cc.load_harmonized_v11(dedup_uci=True, target_col='strength_MPa', drop_outliers=False)
    m_b = (d['ds'] == 'BCCD')
    _G_BCCD = dict(
        X=d['X_all'][m_b], y=d['y'][m_b], age=d['age'][m_b], g=d['g'][m_b],
        mix_idx=d['mix_idx_all'],
    )

def _fit_one_fold(task):
    rep, fi, te_idx, ref_oof_mse = task
    X = _G_BCCD['X']; y = _G_BCCD['y']; age = _G_BCCD['age']; g = _G_BCCD['g']
    mix_idx = _G_BCCD['mix_idx']
    N = len(y)
    tr_m = np.ones(N, bool); tr_m[te_idx] = False
    X_tr, y_tr, age_tr, g_tr = X[tr_m], y[tr_m], age[tr_m], g[tr_m]

    seed_base = 1000 + rep * 17 + fi
    # 1. Exact inner 5-fold OOF (must match cache_outer_20x5.pkl to < 1e-12!)
    oof_tr = cc.compute_inner_oof(
        X_tr, y_tr, g_tr, family='HGB', seed=seed_base * 10, n_splits=5,
        key=f'inner_r{rep}_f{fi}'
    )
    oof_mse = float(np.mean((y_tr - oof_tr) ** 2))
    assert abs(oof_mse - ref_oof_mse) < 1e-12, f'OOF mismatch r{rep}f{fi}: {oof_mse} vs {ref_oof_mse}'

    r_tr = np.log(np.maximum(y_tr, 0.5)) - np.log(np.maximum(oof_tr, 0.5))
    Z_tr, _ = cc.impute_scale(X_tr[:, mix_idx], X[te_idx][:, mix_idx])

    # 2. Fit CAHM-G (use_rate_b=True, use_local_h=False, use_age_decay_h=False)
    par_G = cc.fit_cahm_reml(Z_tr, age_tr, r_tr, g_tr,
                             use_rate_b=True, use_local_h=False, use_age_decay_h=False,
                             use_hetero_nugget=True)
    assert par_G['min_eig_train_blocks'] > 0.0, f'Non-PD CAHM-G in r{rep}f{fi}'

    # 3. Precompute exact outer f_hat(x_i, t=28) on te_idx
    age_idx = cc.BCCD_FEATURES_ALL.index('age_days')
    lage_idx = cc.BCCD_FEATURES_ALL.index('log_age')
    X_te28 = X[te_idx].copy()
    X_te28[:, age_idx] = 28.0
    X_te28[:, lage_idx] = math.log(28.0)
    f28_te, _ = cc.fit_predict_base(X_tr, y_tr, X_te28, family='HGB', seed=seed_base)

    # 4. Theorem 1 & Theorem 2 fold-level diagnostics
    t2_37 = cc.theorem2_exact_allocation(par_G, t1=3.0, t2=7.0, budgets=(2, 4, 6, 8, 10, 12, 14, 20))
    return dict(
        rep=rep, fold=fi, oof_mse_diff=abs(oof_mse - ref_oof_mse),
        par_cahm_G=par_G, f28_te=f28_te.astype(np.float64),
        t2_n_cont=t2_37['n_crossover_continuous_exact'],
        t2_n_int=t2_37['n_crossover_integer_first'],
        t2_alpha_inf=t2_37['alpha_inf_c_optimal'],
    )

def main():
    t0 = time.time()
    sha11 = cc.check_prereg_lock()
    sha11_1 = cc.check_prereg_v11_1_lock()
    assert sha11_1 != 'UNLOCKED_PILOT', 'PREREG_v11_1 must be locked!'

    with (cc.RES_DIR / 'cache_outer_20x5.pkl').open('rb') as f:
        cache = pickle.load(f)
    assert cache['prereg_sha256'] == sha11

    tasks = [(fr['rep'], fr['fold'], fr['te_idx'], fr['oof_tr_mse']) for fr in cache['folds']]
    n_workers = min(12, os.cpu_count() or 4)
    print(f'Fitting CAHM-G + f28_te on 100 identical outer folds across {n_workers} workers '
          f'(PREREG_v11_1={sha11_1[:12]})...', flush=True)

    rows = []
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
        for i, res in enumerate(ex.map(_fit_one_fold, tasks)):
            rows.append(res)
            if (i + 1) % 20 == 0 or (i + 1) == len(tasks):
                print(f'  Completed {i+1}/100 folds in {time.time()-t0:.1f}s '
                      f'(latest Saa={res["par_cahm_G"]["Sigma_aa"]:.4f}, Sbb={res["par_cahm_G"]["Sigma_bb"]:.4f}, '
                      f'n*_cont={res["t2_n_cont"]:.2f})', flush=True)

    rows.sort(key=lambda r: (r['rep'], r['fold']))
    out_pkl = cc.RES_DIR / 'cache_cahm_g_20x5.pkl'
    with out_pkl.open('wb') as f:
        pickle.dump(dict(
            prereg_v11_sha256=sha11,
            prereg_v11_1_sha256=sha11_1,
            pythonhashseed=os.environ.get('PYTHONHASHSEED', 'unset'),
            folds=rows,
        ), f, protocol=pickle.HIGHEST_PROTOCOL)

    def qstats(vals):
        a = np.asarray(vals, float)
        return dict(mean=float(np.mean(a)), sd=float(np.std(a)), median=float(np.median(a)),
                    iqr=[float(np.quantile(a, 0.25)), float(np.quantile(a, 0.75))],
                    min=float(np.min(a)), max=float(np.max(a)))

    pars = [r['par_cahm_G'] for r in rows]
    # Theorem 1 unexplained variance floors across folds
    t1_floors = {}
    for tE in (1.0, 3.0, 7.0, 14.0):
        gE = float(cc.g_mc2010(np.array([tE]))[0])
        fracs = []
        for p in pars:
            saa, sab, sbb = p['Sigma_aa'], p['Sigma_ab'], p['Sigma_bb']
            detS = saa * sbb - sab * sab
            v_inf = (gE * gE * detS) / (saa + 2.0 * gE * sab + gE * gE * sbb)
            fracs.append(100.0 * v_inf / saa)
        t1_floors[f'{int(tE)}d_pct_unexplained'] = qstats(fracs)

    summary = dict(
        timestamp_utc=cc.utc_now(),
        prereg_v11_sha256=sha11,
        prereg_v11_1_sha256=sha11_1,
        pythonhashseed=os.environ.get('PYTHONHASHSEED', 'unset'),
        runtime_sec=round(time.time() - t0, 2),
        max_oof_mse_diff=float(max(r['oof_mse_diff'] for r in rows)),
        n_outer_folds=len(rows),
        cahm_G_fold_distribution=dict(
            Sigma_aa=qstats([p['Sigma_aa'] for p in pars]),
            Sigma_ab=qstats([p['Sigma_ab'] for p in pars]),
            Sigma_bb=qstats([p['Sigma_bb'] for p in pars]),
            rho_ab=qstats([p['rho_ab'] for p in pars]),
            sig2_le4d=qstats([p['sig2'][0] for p in pars]),
            sig2_4_18d=qstats([p['sig2'][1] for p in pars]),
            sig2_18_42d=qstats([p['sig2'][2] for p in pars]),
            sig2_gt42d=qstats([p['sig2'][3] for p in pars]),
            min_eig_all_folds_min=float(min(p['min_eig_train_blocks'] for p in pars)),
            all_pd=bool(all(p['min_eig_train_blocks'] > 0.0 for p in pars)),
        ),
        theorem1_single_age_floors_100folds=t1_floors,
        theorem2_3d_7d_100folds=dict(
            n_crossover_continuous=qstats([r['t2_n_cont'] for r in rows]),
            n_crossover_integer_first=qstats([r['t2_n_int'] for r in rows]),
            alpha_inf_c_optimal=qstats([r['t2_alpha_inf'] for r in rows]),
        ),
    )
    (cc.RES_DIR / 'cahm_g_outer_folds_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'SAVED cache_cahm_g_20x5.pkl & cahm_g_outer_folds_summary.json in {summary["runtime_sec"]}s!', flush=True)
    print(json.dumps(summary['theorem2_3d_7d_100folds'], indent=2), flush=True)

if __name__ == '__main__':
    main()
