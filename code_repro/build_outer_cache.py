"""Build deterministic, leak-free 20x5 study-disjoint outer CV cache on deduplicated BCCD (8,260 rows, 251 studies).
Shared identically across E1, E2, E3, and E5 to guarantee 100% cross-experiment consistency.
Runs strictly with PYTHONHASHSEED=0, sorted() keys, SHA-256 RNG, and 1-thread BLAS inside ProcessPoolExecutor."""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'

import json
import pickle
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import scipy
import sklearn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cahm_core as cc

def _run_one_fold(task):
    rep, fi, te_studies = task
    d = cc.load_harmonized_v11(dedup_uci=True, target_col='strength_MPa', drop_outliers=False)
    m_b = (d['ds'] == 'BCCD')
    X = d['X_all'][m_b]
    y = d['y'][m_b]
    age = d['age'][m_b]
    g = d['g'][m_b]
    mix_idx = d['mix_idx_all']

    te_set = set(te_studies)
    te_m = np.array([s in te_set for s in g], bool)
    tr_m = ~te_m

    X_tr, y_tr, age_tr, g_tr = X[tr_m], y[tr_m], age[tr_m], g[tr_m]
    X_te = X[te_m]

    seed_base = 1000 + rep * 17 + fi
    # 1. Outer base HGB prediction on held-out test studies
    pred_te, _ = cc.fit_predict_base(X_tr, y_tr, X_te, family='HGB', seed=seed_base)

    # 2. Inner 5-fold study-disjoint OOF predictions strictly inside outer-training studies
    oof_tr = cc.compute_inner_oof(
        X_tr, y_tr, g_tr, family='HGB', seed=seed_base * 10, n_splits=5,
        key=f'inner_r{rep}_f{fi}'
    )

    r_tr = np.log(np.maximum(y_tr, 0.5)) - np.log(np.maximum(oof_tr, 0.5))
    e_tr = y_tr - oof_tr

    # Training-only median imputation and z-score standardization for mix GP kernel
    Z_tr, Z_te = cc.impute_scale(X_tr[:, mix_idx], X_te[:, mix_idx])

    # 3. Fit CAHM (log-residual) strictly on inner OOF residuals
    par_cahm = cc.fit_cahm_reml(Z_tr, age_tr, r_tr, g_tr)
    assert par_cahm['min_eig_train_blocks'] > 0.0, f'Non-PD CAHM in r{rep}f{fi}'

    # 4. Fit B3 (ICM-GP, 6 discrete age buckets, no g(t)) strictly on inner OOF residuals
    par_icm = cc.fit_icm_gp_reml(Z_tr, age_tr, r_tr, g_tr, rank=2)
    assert par_icm['min_eig_train_blocks'] > 0.0, f'Non-PD ICM in r{rep}f{fi}'

    # 5. Fit exact joint bivariate REML (B2_log and B2_add, ZERO 0.99 clipping) for 1d, 3d, 7d, 14d
    par_b2_log = {}
    par_b2_add = {}
    for wname in ('1d', '3d', '7d', '14d'):
        ewin = cc.AGE_WINDOWS[wname]
        par_b2_log[wname] = cc.fit_bivariate_reml_exact(r_tr, age_tr, g_tr, ewin)
        par_b2_add[wname] = cc.fit_bivariate_reml_exact(e_tr, age_tr, g_tr, ewin)

    return dict(
        rep=rep, fold=fi, te_studies=te_studies,
        te_idx=np.flatnonzero(te_m).astype(np.int32),
        pred_te=pred_te.astype(np.float64),
        Z_te=Z_te.astype(np.float32),
        oof_tr_mse=float(np.mean((y_tr - oof_tr) ** 2)),
        par_cahm=par_cahm,
        par_icm=par_icm,
        par_b2_log=par_b2_log,
        par_b2_add=par_b2_add,
    )

def main():
    t0 = time.time()
    prereg_sha = cc.check_prereg_lock()
    assert prereg_sha != 'UNLOCKED_PILOT', 'PREREG_v11 must be locked!'

    d = cc.load_harmonized_v11(dedup_uci=True, target_col='strength_MPa', drop_outliers=False)
    m_b = (d['ds'] == 'BCCD')
    g_b = d['g'][m_b]
    assert len(g_b) == 8260, f'Expected 8260 dedup BCCD rows, got {len(g_b)}'
    assert len(set(g_b.tolist())) == 251, f'Expected 251 dedup BCCD studies'

    tasks = []
    for rep in range(20):
        folds = cc.make_group_folds(g_b, n_splits=5, key=f'bccd_outer_rep{rep}')
        for fi, te_s in enumerate(folds):
            tasks.append((rep, fi, te_s))

    n_workers = min(12, os.cpu_count() or 4)
    print(f'Launching 100 outer folds (20x5) across {n_workers} CPU workers (PREREG={prereg_sha[:12]})...', flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for i, res in enumerate(ex.map(_run_one_fold, tasks)):
            results.append(res)
            if (i + 1) % 10 == 0 or (i + 1) == len(tasks):
                el = time.time() - t0
                print(f'  Completed {i+1}/100 folds in {el:.1f}s (latest CAHM min_eig={res["par_cahm"]["min_eig_train_blocks"]:.3e}, '
                      f'rho_7d={res["par_b2_log"]["7d"]["rho"]:.3f})', flush=True)

    # Sort canonically by (rep, fold)
    results.sort(key=lambda x: (x['rep'], x['fold']))

    cache_path = cc.RES_DIR / 'cache_outer_20x5.pkl'
    with cache_path.open('wb') as f:
        pickle.dump(dict(
            prereg_sha256=prereg_sha,
            pythonhashseed=os.environ.get('PYTHONHASHSEED', 'unset'),
            n_bccd_rows=int(len(g_b)),
            n_bccd_studies=251,
            folds=results,
        ), f, protocol=pickle.HIGHEST_PROTOCOL)

    # Save concise JSON summary of all 100 folds' learned parameters & PD / boundary diagnostics
    def qstats(vals):
        a = np.asarray(vals, float)
        return dict(mean=float(np.mean(a)), sd=float(np.std(a)),
                    median=float(np.median(a)), iqr=[float(np.quantile(a, 0.25)), float(np.quantile(a, 0.75))],
                    min=float(np.min(a)), max=float(np.max(a)))

    cahm_pars = [r['par_cahm'] for r in results]
    icm_pars = [r['par_icm'] for r in results]
    summary = dict(
        timestamp_utc=cc.utc_now(),
        prereg_sha256=prereg_sha,
        pythonhashseed=os.environ.get('PYTHONHASHSEED', 'unset'),
        python_version=platform.python_version(),
        numpy_version=np.__version__,
        scipy_version=scipy.__version__,
        sklearn_version=sklearn.__version__,
        runtime_sec=round(time.time() - t0, 2),
        n_outer_folds=len(results),
        cahm_fold_distribution=dict(
            Sigma_aa=qstats([p['Sigma_aa'] for p in cahm_pars]),
            Sigma_ab=qstats([p['Sigma_ab'] for p in cahm_pars]),
            Sigma_bb=qstats([p['Sigma_bb'] for p in cahm_pars]),
            rho_ab=qstats([p['rho_ab'] for p in cahm_pars]),
            tau_loc2=qstats([p['tau_loc2'] for p in cahm_pars]),
            ell_x=qstats([p['ell_x'] for p in cahm_pars]),
            ell_g=qstats([p['ell_g'] for p in cahm_pars]),
            sig2_le4d=qstats([p['sig2'][0] for p in cahm_pars]),
            sig2_4_18d=qstats([p['sig2'][1] for p in cahm_pars]),
            sig2_18_42d=qstats([p['sig2'][2] for p in cahm_pars]),
            sig2_gt42d=qstats([p['sig2'][3] for p in cahm_pars]),
            min_eig_all_folds_min=float(min(p['min_eig_train_blocks'] for p in cahm_pars)),
            all_pd=bool(all(p['min_eig_train_blocks'] > 0.0 for p in cahm_pars)),
        ),
        icm_fold_diagnostics=dict(
            ell_x=qstats([p['ell_x'] for p in icm_pars]),
            min_eig_all_folds_min=float(min(p['min_eig_train_blocks'] for p in icm_pars)),
            all_pd=bool(all(p['min_eig_train_blocks'] > 0.0 for p in icm_pars)),
        ),
        b2_log_diagnostics={
            wn: dict(
                rho=qstats([r['par_b2_log'][wn]['rho'] for r in results]),
                tau_EE=qstats([r['par_b2_log'][wn]['tau_EE'] for r in results]),
                tau_2828=qstats([r['par_b2_log'][wn]['tau_2828'] for r in results]),
                boundary_hits=int(sum(1 for r in results if r['par_b2_log'][wn]['boundary_hit'])),
                min_eig_sigma_min=float(min(r['par_b2_log'][wn]['min_eig_sigma'] for r in results)),
            )
            for wn in ('1d', '3d', '7d', '14d')
        },
        b2_add_diagnostics={
            wn: dict(
                rho=qstats([r['par_b2_add'][wn]['rho'] for r in results]),
                boundary_hits=int(sum(1 for r in results if r['par_b2_add'][wn]['boundary_hit'])),
                min_eig_sigma_min=float(min(r['par_b2_add'][wn]['min_eig_sigma'] for r in results)),
            )
            for wn in ('1d', '3d', '7d', '14d')
        },
    )
    (cc.RES_DIR / 'outer_folds_fit_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('SAVED outer_folds_fit_summary.json & cache_outer_20x5.pkl in', summary['runtime_sec'], 's', flush=True)
    print(json.dumps(summary['cahm_fold_distribution'], indent=2), flush=True)
    print(json.dumps(summary['b2_log_diagnostics'], indent=2), flush=True)

if __name__ == '__main__':
    main()
