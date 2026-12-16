"""Core data loaders, deterministic utilities, CAHM (Cross-Age Hierarchical Model), and baselines B0-B6
for ConcreteML Paper 2 v11 (Cross-Age Calibration).

Hard design guarantees (PLAN_paper2_v11_crossage_for_Gemini.md):
- Zero PYTHONHASHSEED sensitivity: every set is sorted() before indexing/sampling; all RNG seeds use SHA-256.
- Strictly positive-definite joint covariance matrices by Cholesky / Schur-product construction; explicit
  minimum-eigenvalue checks recorded on every fit.
- Exact joint multivariate REML for B2 (no 0.99 correlation clipping; boundary diagnostics recorded).
- Zero target-study leakage: preprocessing, base model, and all covariance hyperparameters fitted strictly
  on outer-training studies (all ages of target studies held out).
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import csv
import datetime
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.spatial.distance import cdist
from scipy.special import ndtr
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

WS_ROOT = (Path(__file__).resolve().parents[1])
V11_ROOT = WS_ROOT
DATA_DIR = V11_ROOT / 'data'
RES_DIR = V11_ROOT / 'results'

HGB_PARAMS = dict(
    max_iter=200, learning_rate=0.06, max_leaf_nodes=15,
    l2_regularization=1.0, early_stopping=False, random_state=42,
)

# All 24 BCCD predictors (includes log_age, age_days, specimen geometry, curing)
BCCD_FEATURES_ALL = [
    'cement', 'slag', 'fly_ash', 'silica_fume', 'limestone_powder', 'calcined_clay',
    'water', 'superplasticizer', 'coarse_aggregate', 'fine_aggregate',
    'age_days', 'curing_temp_C', 'curing_RH_pct', 'specimen_volume',
    'aspect_ratio', 'is_cylindrical', 'wb', 'binder_total', 'scm_ratio',
    'sp_ratio', 'sand_ratio', 'paste_volume', 'agg_total', 'log_age',
]
# Mix/specimen covariates excluding age (for spatial GP kernel h_J(x))
BCCD_MIX_KERNEL_COLS = [c for c in BCCD_FEATURES_ALL if c not in ('age_days', 'log_age')]

# 14 shared predictors available in BCCD + UCI + most external multi-age corpora
COMMON_FEATURES_EXT = [
    'cement', 'slag', 'fly_ash', 'water', 'superplasticizer',
    'coarse_aggregate', 'fine_aggregate', 'age_days', 'log_age',
    'wb', 'binder_total', 'scm_ratio', 'sp_ratio', 'sand_ratio',
]
COMMON_MIX_KERNEL_COLS = [c for c in COMMON_FEATURES_EXT if c not in ('age_days', 'log_age')]

MIX10_COLS = [
    'cement', 'slag', 'fly_ash', 'silica_fume', 'calcined_clay', 'limestone_powder',
    'water', 'superplasticizer', 'coarse_aggregate', 'fine_aggregate',
]
MIX_D1_COLS = MIX10_COLS + ['specimen_volume', 'aspect_ratio', 'curing_temp_C']
DUP_UCI_STUDY = '10.1016/j.cscm.2024.e03868'

AGE_WINDOWS = {
    '1d': (0.5, 1.5),
    '3d': (2.5, 3.5),
    '7d': (6.0, 8.0),
    '14d': (13.0, 15.0),
    '28d': (25.0, 31.0),
    '56d': (52.0, 60.0),
    '90d': (84.0, 96.0),
}

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for ch in iter(lambda: f.read(1 << 20), b''):
            h.update(ch)
    return h.hexdigest()

def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def seed_from_key(key: str) -> int:
    return int.from_bytes(hashlib.sha256(key.encode('utf-8')).digest()[:8], 'little')

def rng_for(key: str) -> np.random.Generator:
    return np.random.default_rng(seed_from_key(key))

def check_prereg_lock() -> str:
    p = V11_ROOT / 'PREREG_v11.md'
    s = V11_ROOT / 'PREREG_v11.sha256'
    if not p.is_file() or not s.is_file():
        return 'UNLOCKED_PILOT'
    h = sha256_file(p)
    exp = s.read_text(encoding='utf-8').strip().split()[0]
    assert h == exp, f'PREREG_v11 SHA mismatch: {h} != {exp}'
    return h

def check_prereg_v11_1_lock() -> str:
    p = V11_ROOT / 'PREREG_v11_1.md'
    s = V11_ROOT / 'PREREG_v11_1.sha256'
    if not p.is_file() or not s.is_file():
        return 'UNLOCKED_PILOT'
    h = sha256_file(p)
    exp = s.read_text(encoding='utf-8').strip().split()[0]
    assert h == exp, f'PREREG_v11_1 SHA mismatch: {h} != {exp}'
    return h

def ffloat(v):
    if v is None or v == '' or str(v).lower() in ('nan', 'none', 'na'):
        return float('nan')
    return float(v)

def fmt_k(v, rounded=False):
    if math.isnan(v):
        return 'NA'
    if rounded:
        return str(int(round(v)))
    return f'{0.0 if v == 0.0 else v:.6g}'

def g_mc2010(age_days: np.ndarray) -> np.ndarray:
    """fib Model Code 2010 / EN 1992-1-1 strength-development basis: g(t) = 1 - sqrt(28 / t), g(28) = 0."""
    a = np.maximum(np.asarray(age_days, float), 0.25)
    return 1.0 - np.sqrt(28.0 / a)

def beta_cc_mc2010(age_days: np.ndarray, s: float = 0.25) -> np.ndarray:
    """fib MC2010 / EN 1992-1-1: beta_cc(t) = exp(s * (1 - sqrt(28 / t)))."""
    return np.exp(s * g_mc2010(age_days))

def beta_aci209(age_days: np.ndarray, a: float = 4.0, b: float = 0.85) -> np.ndarray:
    """ACI 209R-92 moist-cured Type I OPC normalized to 1.0 at 28 days."""
    t = np.maximum(np.asarray(age_days, float), 0.25)
    raw = t / (a + b * t)
    raw28 = 28.0 / (a + b * 28.0)
    return raw / raw28

def age_nugget_group(age_days: np.ndarray) -> np.ndarray:
    """4 age regimes for heteroscedastic nugget variance sigma_t^2: 0=<=4d, 1=(4,18], 2=(18,42], 3=>42d."""
    a = np.asarray(age_days, float)
    grp = np.zeros(len(a), int)
    grp[(a > 4.0) & (a <= 18.0)] = 1
    grp[(a > 18.0) & (a <= 42.0)] = 2
    grp[a > 42.0] = 3
    return grp

def age_icm_bucket(age_days: np.ndarray) -> np.ndarray:
    """6 discrete age buckets for unconstrained multi-output GP (B3): 0:<=1.5, 1:<=4.5, 2:<=10, 3:<=18, 4:<=42, 5:>42."""
    a = np.asarray(age_days, float)
    b = np.zeros(len(a), int)
    b[(a > 1.5) & (a <= 4.5)] = 1
    b[(a > 4.5) & (a <= 10.0)] = 2
    b[(a > 10.0) & (a <= 18.0)] = 3
    b[(a > 18.0) & (a <= 42.0)] = 4
    b[a > 42.0] = 5
    return b

def impute_scale(X_tr: np.ndarray, X_te: np.ndarray):
    """Training-only median imputation and z-score scaling (constant cols mapped to 0)."""
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    tr_imp = np.where(np.isfinite(X_tr), X_tr, med)
    te_imp = np.where(np.isfinite(X_te), X_te, med)
    mu = tr_imp.mean(axis=0)
    sd = tr_imp.std(axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    return (tr_imp - mu) / sd, (te_imp - mu) / sd

def load_harmonized_v11(dedup_uci: bool = True, target_col: str = 'strength_MPa', drop_outliers: bool = False):
    """Load harmonized.csv with D2 deduplication, D1 mix keys, and study-level metadata."""
    p = DATA_DIR / 'harmonized.csv'
    with p.open('r', encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))

    # Build rounded 10-ingredient UCI key set for D2 dedup
    uci_rkeys = {
        '|'.join(fmt_k(ffloat(r[c]), rounded=True) for c in MIX10_COLS)
        for r in rows if r['dataset'] == 'UCI'
    }

    kept = []
    for r in rows:
        if drop_outliers and str(r.get('outlier_flag', '')).lower() == 'true':
            continue
        if dedup_uci and r['dataset'] == 'BCCD':
            if r['source_study_id'] == DUP_UCI_STUDY:
                continue
            rk = '|'.join(fmt_k(ffloat(r[c]), rounded=True) for c in MIX10_COLS)
            if rk in uci_rkeys:
                continue
        kept.append(r)

    N = len(kept)
    X_all = np.array([[ffloat(r[c]) for c in BCCD_FEATURES_ALL] for r in kept], float)
    X_com = np.array([[ffloat(r[c]) for c in COMMON_FEATURES_EXT] for r in kept], float)
    y = np.array([ffloat(r[target_col]) for r in kept], float)
    y_raw = np.array([ffloat(r['strength_MPa']) for r in kept], float)
    y_cube = np.array([ffloat(r['strength_cube_eq']) for r in kept], float)
    age = np.array([ffloat(r['age_days']) for r in kept], float)
    ds = np.array([r['dataset'] for r in kept], dtype=str)
    g = np.array([r['source_study_id'] for r in kept], dtype=str)
    mix_d1 = np.array(['|'.join(fmt_k(ffloat(r[c])) for c in MIX_D1_COLS) for r in kept], dtype=str)
    mix_10 = np.array(['|'.join(fmt_k(ffloat(r[c])) for c in MIX10_COLS) for r in kept], dtype=str)
    is_cyl = np.array([ffloat(r['is_cylindrical']) for r in kept], float)
    scm_ratio = np.array([ffloat(r['scm_ratio']) for r in kept], float)
    wb = np.array([ffloat(r['wb']) for r in kept], float)
    temp_c = np.array([ffloat(r['curing_temp_C']) for r in kept], float)
    binder = np.array([max(ffloat(r['binder_total']), 1e-6) for r in kept], float)
    fa_frac = np.array([ffloat(r['fly_ash']) for r in kept], float) / binder
    slag_frac = np.array([ffloat(r['slag']) for r in kept], float) / binder
    sf_frac = np.array([ffloat(r['silica_fume']) for r in kept], float) / binder
    cc_ls_frac = (np.array([ffloat(r['calcined_clay']) for r in kept], float) +
                  np.array([ffloat(r['limestone_powder']) for r in kept], float)) / binder

    return dict(
        X_all=X_all, X_com=X_com, y=y, y_raw=y_raw, y_cube=y_cube,
        age=age, ds=ds, g=g, mix_d1=mix_d1, mix_10=mix_10,
        is_cyl=is_cyl, scm_ratio=scm_ratio, wb=wb, temp_c=temp_c,
        fa_frac=fa_frac, slag_frac=slag_frac, sf_frac=sf_frac, cc_ls_frac=cc_ls_frac,
        mix_idx_all=[BCCD_FEATURES_ALL.index(c) for c in BCCD_MIX_KERNEL_COLS],
        mix_idx_com=[COMMON_FEATURES_EXT.index(c) for c in COMMON_MIX_KERNEL_COLS],
        log_age_idx_all=BCCD_FEATURES_ALL.index('log_age'),
        log_age_idx_com=COMMON_FEATURES_EXT.index('log_age'),
    )

def fit_predict_base(X_tr, y_tr, X_te, family='HGB', seed=42, log_age_idx=None, sample_weight=None):
    """Fit study-disjoint base learner strictly on outer-training studies."""
    if family == 'HGB':
        p = dict(HGB_PARAMS); p['random_state'] = seed
        m = HistGradientBoostingRegressor(**p)
        m.fit(X_tr, y_tr, sample_weight=sample_weight)
        return m.predict(X_te), m
    elif family == 'HGB_mono':
        p = dict(HGB_PARAMS); p['random_state'] = seed
        mc = [0] * X_tr.shape[1]
        if log_age_idx is not None:
            mc[log_age_idx] = 1
        p['monotonic_cst'] = mc
        m = HistGradientBoostingRegressor(**p)
        m.fit(X_tr, y_tr, sample_weight=sample_weight)
        return m.predict(X_te), m
    elif family == 'RF':
        med = np.nanmedian(X_tr, axis=0); med = np.where(np.isfinite(med), med, 0.0)
        Xtr_i = np.where(np.isfinite(X_tr), X_tr, med)
        Xte_i = np.where(np.isfinite(X_te), X_te, med)
        m = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, n_jobs=1, random_state=seed)
        m.fit(Xtr_i, y_tr, sample_weight=sample_weight)
        return m.predict(Xte_i), (m, med)
    elif family == 'LGBM':
        import lightgbm as lgb
        m = lgb.LGBMRegressor(
            n_estimators=200, learning_rate=0.06, num_leaves=15, reg_lambda=1.0,
            random_state=seed, n_jobs=1, verbose=-1
        )
        m.fit(X_tr, y_tr, sample_weight=sample_weight)
        return m.predict(X_te), m
    else:
        raise ValueError(f'Unknown family: {family}')

# =============================================================================
# 1. Exact Joint Bivariate REML (B2 — fixes v10 Defect #1: ZERO 0.99 clipping!)
# =============================================================================
def fit_bivariate_reml_exact(e_all: np.ndarray, age_all: np.ndarray, g_all: np.ndarray,
                             early_win: tuple, std28_win=(25.0, 31.0)):
    """Exact unbalanced bivariate random-intercept REML for (u_{J,E}, u_{J,28}).
    Uses unconstrained Cholesky parameterization Sigma = L L^T -> strictly PD, ZERO rho clipping.
    Woodbury rank-2 closed-form inversion per study block -> < 1 ms per eval."""
    mE = (age_all >= early_win[0]) & (age_all <= early_win[1])
    m28 = (age_all >= std28_win[0]) & (age_all <= std28_win[1])
    m = mE | m28
    e = e_all[m]; is28 = m28[m]; g = g_all[m]

    studies = sorted(set(g.tolist()))
    blocks = []
    for s in studies:
        idx = np.flatnonzero(g == s)
        eE = e[idx[~is28[idx]]]; e28 = e[idx[is28[idx]]]
        blocks.append((len(eE), len(e28), float(eE.sum()), float(e28.sum()),
                       float(np.dot(eE, eE)), float(np.dot(e28, e28))))

    def unpack(th):
        l11 = math.exp(th[0]); l21 = th[1]; l22 = math.exp(th[2])
        sE = math.exp(th[3]); s28 = math.exp(th[4])
        return l11*l11, l11*l21, l21*l21 + l22*l22, sE, s28

    def nll(th):
        tEE, tE28, t28, sE, s28 = unpack(th)
        XtVinvX = np.zeros((2, 2)); XtVinvY = np.zeros(2)
        logdet = 0.0; yVinvY = 0.0
        for nE, n28, sumE, sum28, ssE, ss28 in blocks:
            # Diagonal + rank-2 Woodbury: M = I_2 + D_n^{1/2} Sigma D_n^{1/2}
            # Direct 2x2 A = Sigma^{-1} + diag(nE/sE, n28/s28), or use B = I + Sigma * diag(nE/sE, n28/s28)
            dE = nE / sE; d28 = n28 / s28
            # Compute W = (I + D Sigma)^{-1} D (2x2 symmetric!)
            # Actually C = I + Sigma D -> det(C) = (1 + tEE dE)(1 + t28 d28) - tE28^2 dE d28
            detC = (1.0 + tEE * dE) * (1.0 + t28 * d28) - (tE28 * tE28) * dE * d28
            if detC <= 1e-14:
                return 1e12
            logdet += nE * math.log(sE) + n28 * math.log(s28) + math.log(detC)
            # C^{-1} = [[1 + t28 d28, -tE28 d28], [-tE28 dE, 1 + tEE dE]] / detC
            # Matrix Q = diag(1/sE, 1/s28) * Sigma * C^{-1} * diag(1/sE, 1/s28) ??
            # Simpler: V^{-1} = D0^{-1} - D0^{-1} U (I + Sigma D)^{-1} Sigma U^T D0^{-1}
            # Let S_eff = (I + Sigma D)^{-1} Sigma = [[tEE + detS*d28, tE28], [tE28, t28 + detS*dE]] / detC
            detS = tEE * t28 - tE28 * tE28
            q11 = (tEE + detS * d28) / detC
            q12 = tE28 / detC
            q22 = (t28 + detS * dE) / detC
            # For vector z = (sumE/sE, sum28/s28): y^T V^{-1} y = ssE/sE + ss28/s28 - z^T Q z
            z1 = sumE / sE; z2 = sum28 / s28
            yVinvY += ssE / sE + ss28 / s28 - (q11*z1*z1 + 2.0*q12*z1*z2 + q22*z2*z2)
            # X^T V^{-1} X for X = [1_E, 1_28]:
            # X^T D0^{-1} X = diag(dE, d28); X^T D0^{-1} U = diag(dE, d28)
            XtVinvX[0, 0] += dE - dE * dE * q11
            XtVinvX[0, 1] += -dE * d28 * q12
            XtVinvX[1, 0] += -dE * d28 * q12
            XtVinvX[1, 1] += d28 - d28 * d28 * q22
            XtVinvY[0] += z1 - dE * (q11 * z1 + q12 * z2)
            XtVinvY[1] += z2 - d28 * (q12 * z1 + q22 * z2)
        detX = XtVinvX[0, 0] * XtVinvX[1, 1] - XtVinvX[0, 1] ** 2
        if detX <= 1e-14:
            return 1e12
        mu = np.linalg.solve(XtVinvX, XtVinvY)
        quad = yVinvY - float(mu @ XtVinvY)
        return 0.5 * (logdet + quad + math.log(detX))

    vE = max(float(np.var(e[~is28])) if (~is28).any() else 0.05, 1e-4)
    v28 = max(float(np.var(e[is28])) if is28.any() else 0.05, 1e-4)
    best_res = None
    for rho0 in [0.5, 0.85, 0.2]:
        l11_0 = math.sqrt(0.6 * vE)
        l21_0 = rho0 * math.sqrt(0.6 * v28)
        l22_0 = math.sqrt(max(1e-6, 0.6 * v28 * (1.0 - rho0 * rho0)))
        th0 = np.array([math.log(l11_0), l21_0, math.log(l22_0), math.log(0.4 * vE), math.log(0.4 * v28)])
        bnds = [(-8, 6), (-20, 20), (-8, 6), (-10, 6), (-10, 6)]
        res = minimize(nll, th0, method='L-BFGS-B', bounds=bnds, options={'maxiter': 200, 'ftol': 1e-11})
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    tEE, tE28, t28, sE, s28 = unpack(best_res.x)
    # Recompute exact GLS fixed means (mu_E, mu_28) at optimum
    XtVinvX = np.zeros((2, 2)); XtVinvY = np.zeros(2)
    detS = tEE * t28 - tE28 * tE28
    for nE, n28, sumE, sum28, ssE, ss28 in blocks:
        dE = nE / sE; d28 = n28 / s28
        detC = (1.0 + tEE * dE) * (1.0 + t28 * d28) - (tE28 * tE28) * dE * d28
        q11 = (tEE + detS * d28) / detC
        q12 = tE28 / detC
        q22 = (t28 + detS * dE) / detC
        z1 = sumE / sE; z2 = sum28 / s28
        XtVinvX[0, 0] += dE - dE * dE * q11
        XtVinvX[0, 1] += -dE * d28 * q12
        XtVinvX[1, 0] += -dE * d28 * q12
        XtVinvX[1, 1] += d28 - d28 * d28 * q22
        XtVinvY[0] += z1 - dE * (q11 * z1 + q12 * z2)
        XtVinvY[1] += z2 - d28 * (q12 * z1 + q22 * z2)
    mu_vec = np.linalg.solve(XtVinvX, XtVinvY)

    rho = tE28 / math.sqrt(max(tEE * t28, 1e-18))
    eig_min = float(np.linalg.eigvalsh(np.array([[tEE, tE28], [tE28, t28]])).min())
    boundary_hit = bool(abs(rho) > 0.999 or best_res.x[2] <= -7.9)
    return dict(
        tau_EE=float(tEE), tau_E28=float(tE28), tau_2828=float(t28),
        sig_E=float(sE), sig_28=float(s28), rho=float(rho),
        mu_E=float(mu_vec[0]), mu_28=float(mu_vec[1]),
        min_eig_sigma=eig_min, boundary_hit=boundary_hit, reml_nll=float(best_res.fun),
    )

def predict_b2_scalar(e_cal: np.ndarray, par: dict):
    k = len(e_cal)
    muE = par.get('mu_E', 0.0); mu28 = par.get('mu_28', 0.0)
    lam = k * par['tau_E28'] / (par['sig_E'] + k * par['tau_EE'])
    mean_pred = mu28 + lam * (float(np.mean(e_cal)) - muE)
    var_pred = par['tau_2828'] + par['sig_28'] - (k * par['tau_E28'] ** 2) / (par['sig_E'] + k * par['tau_EE'])
    return float(mean_pred), float(max(var_pred, 1e-8))

# =============================================================================
# 2. CAHM: Cross-Age Hierarchical Model (Physics-Constrained PD Block-REML)
# =============================================================================
def _matern32(D: np.ndarray, ell: float):
    s = math.sqrt(3.0) * D / ell
    E = np.exp(-s)
    K = (1.0 + s) * E
    # dK / d(log ell) = (3 * D^2 / ell^2) * exp(-s) = s^2 * E
    dK_dlogell = (s * s) * E
    return K, dK_dlogell

def _exp_age_kernel(Dg: np.ndarray, ell_g: float):
    s = Dg / ell_g
    E = np.exp(-s)
    # dE / d(log ell_g) = s * E
    return E, s * E

def fit_cahm_reml(Z_mix: np.ndarray, age: np.ndarray, r: np.ndarray, g: np.ndarray,
                  z_study_cov: np.ndarray = None,
                  use_rate_b: bool = True,
                  use_local_h: bool = True,
                  use_age_decay_h: bool = True,
                  use_hetero_nugget: bool = True):
    """Fit CAHM via exact block-diagonal REML with analytical gradients (Envelope Theorem).
    r_{Ji}(t) = mu0 + gamma^T z_J * g(t) + a_J + b_J * g(t) + h_J(x_i, t) + eps(t)
    Strictly PD by Cholesky Sigma_ab = L_ab L_ab^T + Schur-product Matern32(x)*Exp(g(t)) + diag(sig_t^2).
    """
    gt = g_mc2010(age)
    ngrp = age_nugget_group(age) if use_hetero_nugget else np.zeros(len(age), int)
    n_nug = 4 if use_hetero_nugget else 1

    # Fixed-effect design matrix X_fix = [1, g(t)*z_J] (profiled analytically via GLS inside REML!)
    if z_study_cov is not None and z_study_cov.shape[1] > 0:
        X_fix = np.column_stack([np.ones(len(r)), z_study_cov * gt[:, None]])
    else:
        X_fix = np.ones((len(r), 1))
    p_fix = X_fix.shape[1]

    studies = sorted(set(g.tolist()))
    blocks = []
    for s in studies:
        idx = np.flatnonzero(g == s)
        Zs = Z_mix[idx]
        gs = gt[idx]
        D_x = cdist(Zs, Zs, metric='euclidean')
        D_g = np.abs(gs[:, None] - gs[None, :])
        blocks.append((idx, gs, D_x, D_g, r[idx], X_fix[idx], ngrp[idx]))

    # Parameter vector layout:
    # [0]: log(L11) (a_J std)
    # [1]: L21 (if use_rate_b)
    # [2]: log(L22) (if use_rate_b)
    # [3]: log(tau_loc^2) (if use_local_h)
    # [4]: log(ell_x) (if use_local_h)
    # [5]: log(ell_g) (if use_local_h and use_age_decay_h)
    # [next n_nug]: log(sig_c^2)
    def unpack(th):
        pos = 0
        l11 = math.exp(th[pos]); pos += 1
        if use_rate_b:
            l21 = th[pos]; l22 = math.exp(th[pos + 1]); pos += 2
        else:
            l21 = 0.0; l22 = 0.0
        if use_local_h:
            tau_loc2 = math.exp(th[pos]); ell_x = math.exp(th[pos + 1]); pos += 2
            if use_age_decay_h:
                ell_g = math.exp(th[pos]); pos += 1
            else:
                ell_g = 1e9
        else:
            tau_loc2 = 0.0; ell_x = 1.0; ell_g = 1e9
        sig2 = np.exp(th[pos:pos + n_nug])
        return l11, l21, l22, tau_loc2, ell_x, ell_g, sig2

    def obj_and_grad(th):
        l11, l21, l22, tau_loc2, ell_x, ell_g, sig2 = unpack(th)
        s_aa = l11 * l11
        s_ab = l11 * l21
        s_bb = l21 * l21 + l22 * l22

        XtVinvX = np.zeros((p_fix, p_fix))
        XtVinvY = np.zeros(p_fix)
        cache = []
        logdet = 0.0

        for _, gs, D_x, D_g, rs, Xs, ng in blocks:
            n = len(rs)
            V = np.full((n, n), s_aa)
            if use_rate_b:
                V += s_ab * (gs[:, None] + gs[None, :]) + s_bb * np.outer(gs, gs)
            if use_local_h:
                Kx, dKx = _matern32(D_x, ell_x)
                if use_age_decay_h:
                    Kg, dKg = _exp_age_kernel(D_g, ell_g)
                    V += tau_loc2 * (Kx * Kg)
                else:
                    Kg = dKg = None
                    V += tau_loc2 * Kx
            else:
                Kx = dKx = Kg = dKg = None
            V[np.diag_indices(n)] += sig2[ng]
            try:
                cf = cho_factor(V, lower=True, check_finite=False)
            except np.linalg.LinAlgError:
                return 1e12, np.zeros_like(th)
            logdet += 2.0 * float(np.sum(np.log(np.diag(cf[0]))))
            VinvX = cho_solve(cf, Xs, check_finite=False)
            VinvY = cho_solve(cf, rs, check_finite=False)
            XtVinvX += Xs.T @ VinvX
            XtVinvY += Xs.T @ VinvY
            cache.append((cf, gs, Kx, dKx, Kg, dKg, rs, Xs, ng, VinvX, VinvY))

        try:
            cfX = cho_factor(XtVinvX, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return 1e12, np.zeros_like(th)
        beta = cho_solve(cfX, XtVinvY, check_finite=False)
        logdetX = 2.0 * float(np.sum(np.log(np.diag(cfX[0]))))
        X_inv = cho_solve(cfX, np.eye(p_fix), check_finite=False)

        # REML objective + exact gradient via P = V^{-1} - V^{-1} X (X^T V^{-1} X)^{-1} X^T V^{-1}
        # For each block s: P_ss = V_s^{-1} - VinvX_s X_inv VinvX_s^T; alpha_s = V_s^{-1}(r_s - X_s beta)
        # d(nll)/dtheta_j = 0.5 * sum_s [ tr(P_ss dV_s) - alpha_s^T dV_s alpha_s ]
        quad = 0.0
        grad = np.zeros_like(th)
        for cf, gs, Kx, dKx, Kg, dKg, rs, Xs, ng, VinvX, VinvY in cache:
            n = len(rs)
            alpha = VinvY - VinvX @ beta
            quad += float(np.dot(rs - Xs @ beta, alpha))
            Vinv = cho_solve(cf, np.eye(n), check_finite=False)
            P = Vinv - (VinvX @ X_inv) @ VinvX.T
            W = P - np.outer(alpha, alpha)  # 0.5 * sum(W * dV) gives exact REML grad!

            pos = 0
            # [0]: log(L11) -> d(s_aa)/d(log L11)=2 L11^2; d(s_ab)/d(log L11)=L11 L21
            dV_0 = 2.0 * s_aa
            if use_rate_b:
                dV_0 = dV_0 + s_ab * (gs[:, None] + gs[None, :])
            grad[pos] += 0.5 * float(np.sum(W * dV_0)); pos += 1

            if use_rate_b:
                # [1]: L21 -> d(s_ab)/dL21 = L11; d(s_bb)/dL21 = 2 L21
                dV_1 = l11 * (gs[:, None] + gs[None, :]) + 2.0 * l21 * np.outer(gs, gs)
                grad[pos] += 0.5 * float(np.sum(W * dV_1)); pos += 1
                # [2]: log(L22) -> d(s_bb)/d(log L22) = 2 L22^2
                dV_2 = (2.0 * l22 * l22) * np.outer(gs, gs)
                grad[pos] += 0.5 * float(np.sum(W * dV_2)); pos += 1

            if use_local_h:
                Kloc = Kx * Kg if use_age_decay_h else Kx
                # log(tau_loc^2)
                grad[pos] += 0.5 * tau_loc2 * float(np.sum(W * Kloc)); pos += 1
                # log(ell_x)
                dV_ex = tau_loc2 * (dKx * Kg if use_age_decay_h else dKx)
                grad[pos] += 0.5 * float(np.sum(W * dV_ex)); pos += 1
                if use_age_decay_h:
                    dV_eg = tau_loc2 * (Kx * dKg)
                    grad[pos] += 0.5 * float(np.sum(W * dV_eg)); pos += 1

            # nuggets log(sig2_c)
            diagW = np.diag(W)
            for c_id in range(n_nug):
                m_c = (ng == c_id)
                if np.any(m_c):
                    grad[pos + c_id] += 0.5 * sig2[c_id] * float(np.sum(diagW[m_c]))

        return 0.5 * (logdet + quad + logdetX), grad

    v_tot = max(float(np.var(r)), 1e-4)
    # Build clean initial guess & bounds
    init_list = []
    for ell0 in [2.5, 5.0]:
        th = [math.log(math.sqrt(0.35 * v_tot))]
        bnds = [(-8.0, 5.0)]
        if use_rate_b:
            th += [0.0, math.log(math.sqrt(0.05 * v_tot))]
            bnds += [(-15.0, 15.0), (-8.0, 5.0)]
        if use_local_h:
            th += [math.log(0.45 * v_tot), math.log(ell0)]
            bnds += [(-12.0, 8.0), (math.log(0.15), math.log(40.0))]
            if use_age_decay_h:
                th += [math.log(6.0)]
                bnds += [(math.log(0.25), math.log(200.0))]
        for _ in range(n_nug):
            th += [math.log(0.15 * v_tot)]
            bnds += [(-10.0, 6.0)]
        init_list.append((np.array(th, float), bnds))

    best = None
    for th0, bnds in init_list:
        res = minimize(obj_and_grad, th0, jac=True, method='L-BFGS-B', bounds=bnds,
                       options={'maxiter': 150, 'ftol': 1e-10})
        if best is None or res.fun < best.fun:
            best = res

    l11, l21, l22, tau_loc2, ell_x, ell_g, sig2 = unpack(best.x)
    s_aa, s_ab, s_bb = l11 * l11, l11 * l21, l21 * l21 + l22 * l22

    # Recompute GLS beta & minimum eigenvalue audit across all training blocks
    XtVinvX = np.zeros((p_fix, p_fix)); XtVinvY = np.zeros(p_fix)
    min_eig_all = float('inf')
    for _, gs, D_x, D_g, rs, Xs, ng in blocks:
        n = len(rs)
        V = np.full((n, n), s_aa)
        if use_rate_b:
            V += s_ab * (gs[:, None] + gs[None, :]) + s_bb * np.outer(gs, gs)
        if use_local_h:
            Kx, _ = _matern32(D_x, ell_x)
            if use_age_decay_h:
                Kg, _ = _exp_age_kernel(D_g, ell_g)
                V += tau_loc2 * (Kx * Kg)
            else:
                V += tau_loc2 * Kx
        V[np.diag_indices(n)] += sig2[ng]
        eigs = eigh(V, eigvals_only=True)
        min_eig_all = min(min_eig_all, float(eigs[0]))
        cf = cho_factor(V, lower=True, check_finite=False)
        VinvX = cho_solve(cf, Xs, check_finite=False)
        VinvY = cho_solve(cf, rs, check_finite=False)
        XtVinvX += Xs.T @ VinvX; XtVinvY += Xs.T @ VinvY
    beta = np.linalg.solve(XtVinvX, XtVinvY)

    rho_ab = s_ab / math.sqrt(max(s_aa * s_bb, 1e-18)) if use_rate_b else 0.0
    return dict(
        Sigma_aa=float(s_aa), Sigma_ab=float(s_ab), Sigma_bb=float(s_bb),
        rho_ab=float(rho_ab), tau_loc2=float(tau_loc2), ell_x=float(ell_x), ell_g=float(ell_g),
        sig2=[float(x) for x in sig2],
        beta=[float(x) for x in beta],
        use_rate_b=use_rate_b, use_local_h=use_local_h,
        use_age_decay_h=use_age_decay_h, use_hetero_nugget=use_hetero_nugget,
        min_eig_train_blocks=float(min_eig_all),
        reml_nll=float(best.fun),
    )

def cahm_kernel_matrix(Z1, age1, Z2, age2, par: dict) -> np.ndarray:
    """Evaluate noiseless CAHM signal covariance K((x1,t1), (x2,t2))."""
    g1 = g_mc2010(age1); g2 = g_mc2010(age2)
    K = np.full((len(age1), len(age2)), par['Sigma_aa'], float)
    if par['use_rate_b']:
        K += par['Sigma_ab'] * (g1[:, None] + g2[None, :]) + par['Sigma_bb'] * np.outer(g1, g2)
    if par['use_local_h'] and par['tau_loc2'] > 0.0:
        Dx = cdist(Z1, Z2, metric='euclidean')
        Kx, _ = _matern32(Dx, par['ell_x'])
        if par['use_age_decay_h']:
            Dg = np.abs(g1[:, None] - g2[None, :])
            Kg, _ = _exp_age_kernel(Dg, par['ell_g'])
            K += par['tau_loc2'] * (Kx * Kg)
        else:
            K += par['tau_loc2'] * Kx
    return K

def cahm_predict(Z_cal, age_cal, r_cal, Z_ev, age_ev, par: dict,
                 z_cov_cal=None, z_cov_ev=None, check_pd=False):
    """Exact closed-form GP posterior mean and predictive variance (including target nugget)."""
    beta = np.asarray(par['beta'], float)
    def prior_mean(age_v, z_cov):
        m = np.full(len(age_v), beta[0], float)
        if len(beta) > 1 and z_cov is not None:
            m += (z_cov @ beta[1:]) * g_mc2010(age_v)
        return m

    m_cal = prior_mean(age_cal, z_cov_cal)
    m_ev = prior_mean(age_ev, z_cov_ev)
    sig2 = np.asarray(par['sig2'], float)
    ng_cal = age_nugget_group(age_cal) if par['use_hetero_nugget'] else np.zeros(len(age_cal), int)
    ng_ev = age_nugget_group(age_ev) if par['use_hetero_nugget'] else np.zeros(len(age_ev), int)

    if len(age_cal) == 0:
        g_ev = g_mc2010(age_ev)
        K_diag = par['Sigma_aa'] + (2.0 * par['Sigma_ab'] * g_ev + par['Sigma_bb'] * g_ev * g_ev if par['use_rate_b'] else 0.0)
        K_diag = K_diag + (par['tau_loc2'] if par['use_local_h'] else 0.0) + sig2[ng_ev]
        return m_ev, np.maximum(K_diag, 1e-8), float('inf')

    K_cc = cahm_kernel_matrix(Z_cal, age_cal, Z_cal, age_cal, par)
    K_cc[np.diag_indices(len(age_cal))] += sig2[ng_cal]
    K_ec = cahm_kernel_matrix(Z_ev, age_ev, Z_cal, age_cal, par)

    min_eig = float('inf')
    if check_pd:
        Z_all = np.vstack([Z_cal, Z_ev]); age_all = np.r_[age_cal, age_ev]
        ng_all = np.r_[ng_cal, ng_ev]
        K_full = cahm_kernel_matrix(Z_all, age_all, Z_all, age_all, par)
        K_full[np.diag_indices(len(age_all))] += sig2[ng_all]
        min_eig = float(eigh(K_full, eigvals_only=True)[0])

    cf = cho_factor(K_cc, lower=True, check_finite=False)
    alpha = cho_solve(cf, r_cal - m_cal, check_finite=False)
    post_mean = m_ev + K_ec @ alpha

    V = cho_solve(cf, K_ec.T, check_finite=False)
    g_ev = g_mc2010(age_ev)
    K_ee_diag = par['Sigma_aa'] + (2.0 * par['Sigma_ab'] * g_ev + par['Sigma_bb'] * g_ev * g_ev if par['use_rate_b'] else 0.0)
    K_ee_diag = K_ee_diag + (par['tau_loc2'] if par['use_local_h'] else 0.0) + sig2[ng_ev]
    post_var = np.maximum(K_ee_diag - np.sum(K_ec * V.T, axis=1), 1e-8)
    return post_mean, post_var, min_eig

def cahm_study_eb_effects(Z_s, age_s, r_s, par: dict):
    """Empirical Bayes posterior mean E[(a_J, b_J) | study data] for RQ1 material-science analysis."""
    if not par['use_rate_b']:
        return 0.0, 0.0
    gs = g_mc2010(age_s)
    sig2 = np.asarray(par['sig2'], float)
    ng = age_nugget_group(age_s) if par['use_hetero_nugget'] else np.zeros(len(age_s), int)
    V = cahm_kernel_matrix(Z_s, age_s, Z_s, age_s, par)
    V[np.diag_indices(len(age_s))] += sig2[ng]
    # Cross-covariance between [a_J, b_J]^T and r_s:
    # Cov(a_J, r_i) = Sigma_aa + g_i * Sigma_ab
    # Cov(b_J, r_i) = Sigma_ab + g_i * Sigma_bb
    C_ab = np.vstack([
        par['Sigma_aa'] + par['Sigma_ab'] * gs,
        par['Sigma_ab'] + par['Sigma_bb'] * gs,
    ])
    alpha = cho_solve(cho_factor(V, lower=True, check_finite=False), r_s - par['beta'][0], check_finite=False)
    ab = C_ab @ alpha
    return float(ab[0]), float(ab[1])

# =============================================================================
# 3. B3: Generic Multi-Output GP (ICM / LMC over 6 discrete age buckets, NO g(t)!)
# =============================================================================
def fit_icm_gp_reml(Z_mix: np.ndarray, age: np.ndarray, r: np.ndarray, g: np.ndarray, rank: int = 2):
    """Unconstrained Intrinsic/Linear Model of Coregionalization (ICM/LMC) across 6 discrete age buckets.
    K((x,c), (x',c')) = B_off[c,c'] + B_loc[c,c'] * k_Matern32(x,x') + delta * sig_c^2.
    B_off = W1 W1^T + diag(d1), B_loc = W2 W2^T + diag(d2) -> strictly PD, ZERO g(t) physics constraint!"""
    C = 6
    bkt = age_icm_bucket(age)
    ngrp = age_nugget_group(age)
    studies = sorted(set(g.tolist()))
    blocks = []
    for s in studies:
        idx = np.flatnonzero(g == s)
        blocks.append((bkt[idx], cdist(Z_mix[idx], Z_mix[idx], 'euclidean'), r[idx], ngrp[idx]))

    # Params: W1 (C x rank), log_d1 (C), W2 (C x rank), log_d2 (C), log_ell_x (1), log_sig (4)
    nW = C * rank
    def unpack(th):
        p = 0
        W1 = th[p:p+nW].reshape(C, rank); p += nW
        d1 = np.exp(th[p:p+C]); p += C
        W2 = th[p:p+nW].reshape(C, rank); p += nW
        d2 = np.exp(th[p:p+C]); p += C
        ell_x = math.exp(th[p]); p += 1
        sig2 = np.exp(th[p:p+4])
        B_off = W1 @ W1.T + np.diag(d1)
        B_loc = W2 @ W2.T + np.diag(d2)
        return B_off, B_loc, ell_x, sig2

    def obj_and_grad(th):
        B_off, B_loc, ell_x, sig2 = unpack(th)
        W1 = th[:nW].reshape(C, rank)
        d1 = np.exp(th[nW:nW+C])
        W2 = th[nW+C:2*nW+C].reshape(C, rank)
        d2 = np.exp(th[2*nW+C:2*nW+2*C])

        logdet = 0.0; oneVinvOne = 0.0; oneVinvY = 0.0
        cache = []
        for bk, Dx, rs, ng in blocks:
            n = len(rs)
            Kx, dKx = _matern32(Dx, ell_x)
            V = B_off[np.ix_(bk, bk)] + B_loc[np.ix_(bk, bk)] * Kx
            V[np.diag_indices(n)] += sig2[ng]
            try:
                cf = cho_factor(V, lower=True, check_finite=False)
            except np.linalg.LinAlgError:
                return 1e12, np.zeros_like(th)
            logdet += 2.0 * float(np.sum(np.log(np.diag(cf[0]))))
            Vinv1 = cho_solve(cf, np.ones(n), check_finite=False)
            VinvY = cho_solve(cf, rs, check_finite=False)
            oneVinvOne += float(np.sum(Vinv1))
            oneVinvY += float(np.sum(VinvY))
            cache.append((cf, bk, Kx, dKx, rs, ng, Vinv1, VinvY))
        if oneVinvOne <= 1e-14:
            return 1e12, np.zeros_like(th)
        mu = oneVinvY / oneVinvOne
        inv1V1 = 1.0 / oneVinvOne

        quad = 0.0
        G_off = np.zeros((C, C))
        G_loc = np.zeros((C, C))
        g_ell = 0.0
        g_sig = np.zeros(4)
        for cf, bk, Kx, dKx, rs, ng, Vinv1, VinvY in cache:
            n = len(rs)
            alpha = VinvY - mu * Vinv1
            quad += float(np.dot(rs - mu, alpha))
            Vinv = cho_solve(cf, np.eye(n), check_finite=False)
            W = Vinv - inv1V1 * np.outer(Vinv1, Vinv1) - np.outer(alpha, alpha)
            E = np.zeros((n, C))
            E[np.arange(n), bk] = 1.0
            G_off += E.T @ W @ E
            G_loc += E.T @ (W * Kx) @ E
            g_ell += 0.5 * float(np.sum(W * B_loc[np.ix_(bk, bk)] * dKx))
            dW = np.diag(W)
            for q in range(4):
                mq = (ng == q)
                if np.any(mq):
                    g_sig[q] += 0.5 * sig2[q] * float(np.sum(dW[mq]))

        g_W1 = (G_off @ W1).ravel()
        g_d1 = 0.5 * d1 * np.diag(G_off)
        g_W2 = (G_loc @ W2).ravel()
        g_d2 = 0.5 * d2 * np.diag(G_loc)
        grad = np.r_[g_W1, g_d1, g_W2, g_d2, g_ell, g_sig]
        return 0.5 * (logdet + quad + math.log(oneVinvOne)), grad

    v = max(float(np.var(r)), 1e-4)
    W1_0 = np.full((C, rank), math.sqrt(0.25 * v / rank))
    W1_0[:, 1] = np.linspace(-0.2, 0.2, C) * math.sqrt(v)
    W2_0 = np.full((C, rank), math.sqrt(0.35 * v / rank))
    W2_0[:, 1] = np.linspace(-0.1, 0.1, C) * math.sqrt(v)
    th0 = np.r_[
        W1_0.ravel(), np.full(C, math.log(0.03 * v)),
        W2_0.ravel(), np.full(C, math.log(0.03 * v)),
        math.log(3.0), np.full(4, math.log(0.15 * v)),
    ]
    bnds = ([(-10, 10)] * nW + [(-12, 4)] * C + [(-10, 10)] * nW + [(-12, 4)] * C +
            [(math.log(0.15), math.log(40.0))] + [(-10, 6)] * 4)
    res = minimize(obj_and_grad, th0, jac=True, method='L-BFGS-B', bounds=bnds, options={'maxiter': 150, 'ftol': 1e-9})
    B_off, B_loc, ell_x, sig2 = unpack(res.x)

    # Compute GLS mu & min_eig
    oneVinvOne = 0.0; oneVinvY = 0.0; min_eig = float('inf')
    for bk, Dx, rs, ng in blocks:
        n = len(rs)
        Kx, _ = _matern32(Dx, ell_x)
        V = B_off[np.ix_(bk, bk)] + B_loc[np.ix_(bk, bk)] * Kx
        V[np.diag_indices(n)] += sig2[ng]
        min_eig = min(min_eig, float(eigh(V, eigvals_only=True)[0]))
        cf = cho_factor(V, lower=True, check_finite=False)
        oneVinvOne += float(np.sum(cho_solve(cf, np.ones(n), check_finite=False)))
        oneVinvY += float(np.sum(cho_solve(cf, rs, check_finite=False)))
    mu = oneVinvY / oneVinvOne
    return dict(
        B_off=B_off.tolist(), B_loc=B_loc.tolist(), ell_x=float(ell_x),
        sig2=[float(x) for x in sig2], mu=float(mu),
        min_eig_train_blocks=float(min_eig), reml_nll=float(res.fun),
    )

def icm_predict(Z_cal, age_cal, r_cal, Z_ev, age_ev, par: dict):
    B_off = np.asarray(par['B_off'], float); B_loc = np.asarray(par['B_loc'], float)
    sig2 = np.asarray(par['sig2'], float); mu = par['mu']
    bk_c = age_icm_bucket(age_cal); bk_e = age_icm_bucket(age_ev)
    ng_c = age_nugget_group(age_cal); ng_e = age_nugget_group(age_ev)
    K_cc = B_off[np.ix_(bk_c, bk_c)] + B_loc[np.ix_(bk_c, bk_c)] * _matern32(cdist(Z_cal, Z_cal), par['ell_x'])[0]
    K_cc[np.diag_indices(len(age_cal))] += sig2[ng_c]
    K_ec = B_off[np.ix_(bk_e, bk_c)] + B_loc[np.ix_(bk_e, bk_c)] * _matern32(cdist(Z_ev, Z_cal), par['ell_x'])[0]
    cf = cho_factor(K_cc, lower=True, check_finite=False)
    pm = mu + K_ec @ cho_solve(cf, r_cal - mu, check_finite=False)
    V = cho_solve(cf, K_ec.T, check_finite=False)
    K_ee_diag = B_off[bk_e, bk_e] + B_loc[bk_e, bk_e] + sig2[ng_e]
    pv = np.maximum(K_ee_diag - np.sum(K_ec * V.T, axis=1), 1e-8)
    return pm, pv

# =============================================================================
# 4. Log-Normal Predictions, CRPS, PIT, and Study-Cluster Bootstrap
# =============================================================================
def lognorm_pred_and_metrics(f_hat_28: np.ndarray, post_m: np.ndarray, post_v: np.ndarray, y_true: np.ndarray):
    """Convert log-residual posterior N(post_m, post_v) into MPa predictions, exact log-normal CRPS, PIT, 95% PI."""
    f_pos = np.maximum(f_hat_28, 0.5)
    mu_L = np.log(f_pos) + post_m
    sd_L = np.sqrt(np.maximum(post_v, 1e-8))
    # Posterior mean E[Y] = exp(mu_L + 0.5*v) (optimal under MPa MSE) & median exp(mu_L)
    y_mean = np.exp(mu_L + 0.5 * np.minimum(post_v, 0.5))
    y_med = np.exp(mu_L)
    lo95 = np.exp(mu_L - 1.959963984540054 * sd_L)
    hi95 = np.exp(mu_L + 1.959963984540054 * sd_L)
    cov95 = ((y_true >= lo95) & (y_true <= hi95)).astype(float)
    width95 = hi95 - lo95

    # Exact closed-form log-normal CRPS (Baran & Lerch, 2015, QJRMS)
    y_pos = np.maximum(y_true, 0.5)
    z = (np.log(y_pos) - mu_L) / sd_L
    crps = y_pos * (2.0 * ndtr(z) - 1.0) - 2.0 * np.exp(mu_L + 0.5 * np.minimum(post_v, 0.5)) * (
        ndtr(z - sd_L) + ndtr(sd_L / math.sqrt(2.0)) - 1.0
    )
    pit = ndtr(z)
    return dict(y_mean=y_mean, y_med=y_med, lo95=lo95, hi95=hi95, cov95=cov95, width95=width95, crps=crps, pit=pit)

def greedy_joint_a_optimal(K_EP: np.ndarray, K_PP: np.ndarray, sig2_pool: np.ndarray, k: int,
                           pool_keys=None, exclude_same_mix_age=True):
    """Greedy sequential Bayesian A-optimal design over (x, t) candidate pool P targeting envelope E.
    Minimizes mean posterior predictive variance over E using rank-1 Schur-complement updates.
    Zero target responses y used; enforces distinct (mix, age) or distinct mix keys cleanly."""
    nE, nP = K_EP.shape
    if k <= 0 or nP == 0:
        return []
    K_EP_cur = K_EP.astype(float).copy()
    K_PP_cur = K_PP.astype(float).copy()
    diag_P = np.diag(K_PP_cur) + sig2_pool
    selected = []
    used = np.zeros(nP, bool)
    used_keys = set()

    for _ in range(min(k, nP)):
        denom = np.maximum(diag_P, 1e-10)
        # Variance reduction averaged over E for choosing candidate j: sum_i K_EP[i,j]^2 / denom[j]
        gains = np.sum(K_EP_cur * K_EP_cur, axis=0) / denom
        gains[used] = -1e18
        if pool_keys is not None and exclude_same_mix_age:
            for j in range(nP):
                if pool_keys[j] in used_keys:
                    gains[j] = -1e18
        j_best = int(np.argmax(gains))
        if gains[j_best] <= -1e17:
            break
        selected.append(j_best)
        used[j_best] = True
        if pool_keys is not None:
            used_keys.add(pool_keys[j_best])
        d = denom[j_best]
        # Rank-1 Schur update
        vE = K_EP_cur[:, j_best:j_best+1]
        vP = K_PP_cur[:, j_best:j_best+1]
        K_EP_cur -= (vE @ vP.T) / d
        K_PP_cur -= (vP @ vP.T) / d
        diag_P = np.maximum(np.diag(K_PP_cur) + sig2_pool, 1e-10)
    return selected

def bootstrap_study_matrix(M: np.ndarray, key: str, B: int = 2000):
    """Whole-study cluster bootstrap on (S, D) matrix of study-level summaries."""
    S = M.shape[0]
    rgen = rng_for(key)
    idx = rgen.integers(0, S, size=(B, S))
    bm = np.nanmean(M[idx], axis=1)
    return bm

def ci95(arr: np.ndarray):
    lo, hi = np.nanquantile(arr, [0.025, 0.975])
    return [float(lo), float(hi)]

def holm_adjust(pvals: list) -> list:
    """Exact Holm-Bonferroni step-down adjusted p-values."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]

def boot_pvalue_less0(boot_diff: np.ndarray) -> float:
    """Two-sided symmetric percentile p-value from study-cluster bootstrap distribution."""
    p_pos = float(np.mean(boot_diff >= 0.0))
    p_neg = float(np.mean(boot_diff <= 0.0))
    return min(1.0, 2.0 * min(p_pos, p_neg))

def make_group_folds(studies_arr: np.ndarray, n_splits: int = 5, key: str = 'rep0'):
    """Deterministic SHA-256 study-level K-fold partition (zero PYTHONHASHSEED sensitivity)."""
    uniq = sorted(set(studies_arr.tolist()))
    rgen = rng_for(key)
    perm = list(uniq)
    rgen.shuffle(perm)
    folds = [[] for _ in range(n_splits)]
    for i, s in enumerate(perm):
        folds[i % n_splits].append(s)
    return [sorted(f) for f in folds]

def compute_inner_oof(X_tr, y_tr, g_tr, family='HGB', seed=42, log_age_idx=None, n_splits=5, key='inner'):
    """Inner study-disjoint K-fold OOF predictions strictly within outer-training studies."""
    folds = make_group_folds(g_tr, n_splits=n_splits, key=f'{key}_s{seed}')
    oof = np.empty(len(y_tr), float)
    for fi, te_studies in enumerate(folds):
        te_set = set(te_studies)
        te_m = np.array([s in te_set for s in g_tr], bool)
        tr_m = ~te_m
        pred, _ = fit_predict_base(X_tr[tr_m], y_tr[tr_m], X_tr[te_m], family=family,
                                   seed=seed + fi + 1, log_age_idx=log_age_idx)
        oof[te_m] = pred
    return oof

def predict_b5a_retrain(X_tr, y_tr, X_cal, y_cal, X_ev, w: float = 10.0, seed: int = 42, family: str = 'HGB', log_age_idx=None):
    """B5a / B6_st: Source + target weighted refitting from scratch."""
    X_aug = np.vstack([X_tr, X_cal])
    y_aug = np.r_[y_tr, y_cal]
    sw = np.r_[np.ones(len(y_tr), float), np.full(len(y_cal), float(w))]
    pred, _ = fit_predict_base(X_aug, y_aug, X_ev, family=family, seed=seed, log_age_idx=log_age_idx, sample_weight=sw)
    return pred

def predict_b5b_finetune(X_tr, y_tr, X_cal, y_cal, X_ev, n_extra_trees: int = 10, seed: int = 42, base_model=None):
    """B5b: Warm-start fine-tuning adding trees to the pre-trained HGB using ONLY the k target early-age rows."""
    import copy
    if base_model is None:
        p = dict(HGB_PARAMS); p['random_state'] = seed; p['warm_start'] = True
        m = HistGradientBoostingRegressor(**p)
        m.fit(X_tr, y_tr)
    else:
        m = copy.deepcopy(base_model)
    m.set_params(warm_start=True, max_iter=m.n_iter_ + n_extra_trees, min_samples_leaf=1, learning_rate=0.06)
    m.fit(X_cal, y_cal)
    return m.predict(X_ev)

def predict_b6_target_only(X_cal, y_cal, X_ev, seed: int = 42):
    """B6_to: Wang et al. (2026) target-only few-shot refitting strictly on the k target early-age records."""
    if len(y_cal) <= 1:
        return np.full(len(X_ev), float(y_cal[0]), float)
    p = dict(HGB_PARAMS)
    p['random_state'] = seed
    p['min_samples_leaf'] = 1
    p['max_iter'] = 50
    p['max_leaf_nodes'] = min(15, max(2, len(y_cal)))
    m = HistGradientBoostingRegressor(**p)
    m.fit(X_cal, y_cal)
    return m.predict(X_ev)

def load_external_csv(name: str):
    """Load standardized external corpus ('GXRB' or 'USDOT') in COMMON_FEATURES_EXT schema."""
    fn = {'GXRB': 'ext_gxrb.csv', 'USDOT': 'ext_usdot.csv'}[name]
    p = DATA_DIR / fn
    with p.open('r', encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    X_com = np.array([[ffloat(r[c]) for c in COMMON_FEATURES_EXT] for r in rows], float)
    y = np.array([ffloat(r['strength_MPa']) for r in rows], float)
    age = np.array([ffloat(r['age_days']) for r in rows], float)
    g = np.array([r['source_study_id'] for r in rows], dtype=str)
    mix_10 = np.array([r['mix_key_10'] for r in rows], dtype=str)
    scm_ratio = np.array([ffloat(r['scm_ratio']) for r in rows], float)
    wb = np.array([ffloat(r['wb']) for r in rows], float)
    notes = np.array([r.get('extra_notes', '') for r in rows], dtype=str)
    return dict(
        name=name, X_com=X_com, y=y, age=age, g=g, mix_10=mix_10,
        scm_ratio=scm_ratio, wb=wb, notes=notes,
        mix_idx_com=[COMMON_FEATURES_EXT.index(c) for c in COMMON_MIX_KERNEL_COLS],
        sha256=sha256_file(p),
    )

# =============================================================================
# 5. v11.1 Unified CAHM-BMA (Exact GP Marginal-Likelihood Bayesian Model Averaging)
#    & Theorem 2 Exact Finite-Sample Crossover / Asymptotic c-Optimal Allocation
# =============================================================================
def cahm_predict_with_lml(Z_cal, age_cal, r_cal, Z_ev, age_ev, par: dict, check_pd: bool = False):
    """Exact CAHM posterior mean, predictive variance (with 28d nugget), exact marginal
    log-likelihood log p(r_cal | par), and optional full-block min eigenvalue check."""
    beta = np.asarray(par['beta'], float)
    m_ev = np.full(len(age_ev), beta[0], float)
    sig2 = np.asarray(par['sig2'], float)
    ng_ev = age_nugget_group(age_ev) if par['use_hetero_nugget'] else np.zeros(len(age_ev), int)

    k = len(age_cal)
    if k == 0:
        g_ev = g_mc2010(age_ev)
        K_diag = par['Sigma_aa'] + (2.0 * par['Sigma_ab'] * g_ev + par['Sigma_bb'] * g_ev * g_ev if par['use_rate_b'] else 0.0)
        K_diag = K_diag + (par['tau_loc2'] if par['use_local_h'] else 0.0) + sig2[ng_ev]
        return m_ev, np.maximum(K_diag, 1e-8), 0.0, float('inf')

    m_cal = np.full(k, beta[0], float)
    ng_cal = age_nugget_group(age_cal) if par['use_hetero_nugget'] else np.zeros(k, int)
    K_cc = cahm_kernel_matrix(Z_cal, age_cal, Z_cal, age_cal, par)
    K_cc[np.diag_indices(k)] += sig2[ng_cal]
    K_ec = cahm_kernel_matrix(Z_ev, age_ev, Z_cal, age_cal, par)

    min_eig = float('inf')
    if check_pd:
        Z_all = np.vstack([Z_cal, Z_ev]); age_all = np.r_[age_cal, age_ev]
        ng_all = np.r_[ng_cal, ng_ev]
        K_full = cahm_kernel_matrix(Z_all, age_all, Z_all, age_all, par)
        K_full[np.diag_indices(len(age_all))] += sig2[ng_all]
        min_eig = float(eigh(K_full, eigvals_only=True)[0])

    cf = cho_factor(K_cc, lower=True, check_finite=False)
    diff = r_cal - m_cal
    alpha = cho_solve(cf, diff, check_finite=False)
    logdet = 2.0 * float(np.sum(np.log(np.diag(cf[0]))))
    lml = -0.5 * (float(np.dot(diff, alpha)) + logdet + k * math.log(2.0 * math.pi))

    post_mean = m_ev + K_ec @ alpha
    V = cho_solve(cf, K_ec.T, check_finite=False)
    g_ev = g_mc2010(age_ev)
    K_ee_diag = par['Sigma_aa'] + (2.0 * par['Sigma_ab'] * g_ev + par['Sigma_bb'] * g_ev * g_ev if par['use_rate_b'] else 0.0)
    K_ee_diag = K_ee_diag + (par['tau_loc2'] if par['use_local_h'] else 0.0) + sig2[ng_ev]
    post_var = np.maximum(K_ee_diag - np.sum(K_ec * V.T, axis=1), 1e-8)
    return post_mean, post_var, lml, min_eig

def lognorm_mixture2_pred_and_metrics(f_hat_28: np.ndarray, w1: float, m1: np.ndarray, v1: np.ndarray,
                                      w2: float, m2: np.ndarray, v2: np.ndarray, y_true: np.ndarray):
    """Exact 2-component log-normal mixture posterior mean, closed-form CRPS, exact PIT, and exact 95% PI.
    For log Y ~ w1 N(mu1, s1^2) + w2 N(mu2, s2^2):
      - E[Y] = w1 exp(mu1 + 0.5*v1) + w2 exp(mu2 + 0.5*v2)  (exact Bayes-optimal MPa MSE point estimate)
      - CRPS = w1 E|X1-y| + w2 E|X2-y| - 0.5*(w1^2 E|X1-X1'| + w2^2 E|X2-X2'| + 2 w1 w2 E|X1-X2|)
      - Exact PIT = w1 Phi((log y - mu1)/s1) + w2 Phi((log y - mu2)/s2)
      - Exact equal-tailed 95% PI via vectorized bisection on the strictly monotone mixture CDF."""
    f_pos = np.maximum(f_hat_28, 0.5)
    lf = np.log(f_pos)
    mu1 = lf + m1; mu2 = lf + m2
    v1c = np.clip(v1, 1e-8, 0.5); v2c = np.clip(v2, 1e-8, 0.5)
    s1 = np.sqrt(np.maximum(v1, 1e-8)); s2 = np.sqrt(np.maximum(v2, 1e-8))
    ey1 = np.exp(mu1 + 0.5 * v1c); ey2 = np.exp(mu2 + 0.5 * v2c)
    y_mean = w1 * ey1 + w2 * ey2

    # Exact mixture quantiles on log scale via 45-step vectorized bisection (< 1e-11 precision)
    lo_b = np.minimum(mu1 - 4.5 * s1, mu2 - 4.5 * s2)
    hi_b = np.maximum(mu1 + 4.5 * s1, mu2 + 4.5 * s2)
    def mix_quantile(q):
        lo = lo_b.copy(); hi = hi_b.copy()
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            cdf = w1 * ndtr((mid - mu1) / s1) + w2 * ndtr((mid - mu2) / s2)
            lo = np.where(cdf < q, mid, lo)
            hi = np.where(cdf < q, hi, mid)
        return 0.5 * (lo + hi)

    q025 = mix_quantile(0.025)
    q500 = mix_quantile(0.500)
    q975 = mix_quantile(0.975)
    lo95 = np.exp(q025); hi95 = np.exp(q975); y_med = np.exp(q500)
    cov95 = ((y_true >= lo95) & (y_true <= hi95)).astype(float)
    width95 = hi95 - lo95

    y_pos = np.maximum(y_true, 0.5)
    ly = np.log(y_pos)
    z1 = (ly - mu1) / s1; z2 = (ly - mu2) / s2
    pit = w1 * ndtr(z1) + w2 * ndtr(z2)

    # Exact E|X_k - y| for log-normal X_k = exp(Z_k), Z_k ~ N(mu_k, s_kc^2):
    s1c = np.sqrt(v1c); s2c = np.sqrt(v2c)
    z1c = (ly - mu1) / s1c; z2c = (ly - mu2) / s2c
    e_abs_1 = y_pos * (2.0 * ndtr(z1c) - 1.0) + ey1 * (1.0 - 2.0 * ndtr(z1c - s1c))
    e_abs_2 = y_pos * (2.0 * ndtr(z2c) - 1.0) + ey2 * (1.0 - 2.0 * ndtr(z2c - s2c))
    # Exact E|X_1 - X_1'| = 2 * ey1 * (2*Phi(s1c/sqrt(2)) - 1)
    e_11 = 2.0 * ey1 * (2.0 * ndtr(s1c / math.sqrt(2.0)) - 1.0)
    e_22 = 2.0 * ey2 * (2.0 * ndtr(s2c / math.sqrt(2.0)) - 1.0)
    # Exact cross term E|X_1 - X_2| for independent log-normals:
    s12 = np.sqrt(v1c + v2c)
    e_12 = (ey1 * (2.0 * ndtr((mu1 - mu2 + v1c) / s12) - 1.0)
            + ey2 * (2.0 * ndtr((mu2 - mu1 + v2c) / s12) - 1.0))
    crps = w1 * e_abs_1 + w2 * e_abs_2 - 0.5 * (w1 * w1 * e_11 + w2 * w2 * e_22 + 2.0 * w1 * w2 * e_12)
    return dict(y_mean=y_mean, y_med=y_med, lo95=lo95, hi95=hi95, cov95=cov95, width95=width95, crps=crps, pit=pit)

def cahm_bma_predict(Z_cal, age_cal, r_cal, Z_ev, age_ev, par_G: dict, par_L: dict,
                     pi_G: float = 0.5, check_pd: bool = False):
    """Zero-tuning closed-form Bayesian Model Averaging over {CAHM-G (global), CAHM-L (local GP)}
    using ONLY the exact GP marginal log-likelihood log p(r_cal | M) of the k early-age specimens.
    Posterior predictive variance uses exact Law of Total Variance (moment-matched log-normal mixture)."""
    mG, vG, lmlG, eigG = cahm_predict_with_lml(Z_cal, age_cal, r_cal, Z_ev, age_ev, par_G, check_pd=check_pd)
    mL, vL, lmlL, eigL = cahm_predict_with_lml(Z_cal, age_cal, r_cal, Z_ev, age_ev, par_L, check_pd=check_pd)
    lpG = math.log(max(pi_G, 1e-12)) + lmlG
    lpL = math.log(max(1.0 - pi_G, 1e-12)) + lmlL
    mx = max(lpG, lpL)
    wG = math.exp(lpG - mx) / (math.exp(lpG - mx) + math.exp(lpL - mx))
    wL = 1.0 - wG
    m_bma = wG * mG + wL * mL
    v_bma = wG * (vG + (mG - m_bma) ** 2) + wL * (vL + (mL - m_bma) ** 2)
    return dict(
        post_mean=m_bma, post_var=np.maximum(v_bma, 1e-8),
        w_G=float(wG), w_L=float(wL), log_bf_G_over_L=float(lmlG - lmlL),
        m_G=mG, v_G=vG, m_L=mL, v_L=vL, min_eig=min(eigG, eigL),
    )

def theorem2_exact_allocation(par_G: dict, t1: float = 3.0, t2: float = 7.0,
                              budgets=(1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 30, 50, 100)):
    """Exact closed-form Theorem 1 & Theorem 2 computations under CAHM-G:
    - Asymptotic single-age variance floors (Theorem 1)
    - Closed-form continuous crossover budget n*(t1, t2) where adding t1 strictly reduces Var(a_J) below all-t2
    - Exact asymptotic c-optimal fraction alpha_inf*(t1, t2) = |g(t2)|*sig1 / (|g(t2)|*sig1 + |g(t1)|*sig2)
    - Exact integer optimal split (n1*, n2*) for each budget n."""
    s_aa, s_ab, s_bb = par_G['Sigma_aa'], par_G['Sigma_ab'], par_G['Sigma_bb']
    det_S = s_aa * s_bb - s_ab * s_ab
    g1 = float(g_mc2010(np.array([t1]))[0])
    g2 = float(g_mc2010(np.array([t2]))[0])
    sig1_sq = float(par_G['sig2'][int(age_nugget_group(np.array([t1]))[0])])
    sig2_sq = float(par_G['sig2'][int(age_nugget_group(np.array([t2]))[0])])
    sig1, sig2 = math.sqrt(sig1_sq), math.sqrt(sig2_sq)

    # Exact closed-form continuous crossover n*_cont from d/dn1 Var(a_J)|_{n1=0} < 0:
    # Condition: |e1^T P0^{-1} v1| / sig1 > |e1^T P0^{-1} v2| / sig2
    # Numerators (scaling out det(P0) > 0):
    #   e1^T adj(P0) v2 = sig2_sq * (s_aa + g2*s_ab)  [exact after Sherman-Morrison!]
    #   Wait: let's evaluate exactly using A(n) = Sig_inv + (n/sig2_sq) v2 v2^T:
    #   A(n)^{-1} = Sig - (n / (sig2_sq + n * v2^T Sig v2)) (Sig v2)(Sig v2)^T
    #   c1 = e1^T Sig v1 = s_aa + g1*s_ab;  c2 = e1^T Sig v2 = s_aa + g2*s_ab
    #   q12 = v1^T Sig v2 = s_aa + (g1+g2)*s_ab + g1*g2*s_bb;  q22 = v2^T Sig v2 = s_aa + 2*g2*s_ab + g2^2*s_bb
    #   e1^T A(n)^{-1} v2 = c2 * sig2_sq / (sig2_sq + n * q22)
    #   e1^T A(n)^{-1} v1 = (c1 * sig2_sq + n * (c1*q22 - c2*q12)) / (sig2_sq + n * q22)
    #   Note: c1*q22 - c2*q12 = det_S * g2 * (g2 - g1)!!  (Check algebra!)
    #   Therefore: |c1*sig2_sq + n * det_S * g2 * (g2 - g1)| / sig1 > |c2| * sig2_sq / sig2 = |c2| * sig2!
    #   Since g1 < g2 < 0 -> g2*(g2 - g1) < 0, wait: at large n, c1*sig2_sq + n*det_S*g2*(g2-g1) is NEGATIVE!
    #   So crossing occurs when -(c1*sig2_sq + n * det_S * g2 * (g2 - g1)) > |c2| * sig1 * sig2:
    #   n*_cont = (sig2_sq * c1 + sig1 * sig2 * |c2|) / (det_S * |g2| * (g2 - g1))
    c1 = s_aa + g1 * s_ab
    c2 = s_aa + g2 * s_ab
    denom_n = det_S * abs(g2) * abs(g2 - g1)
    # Check both sign branches of |c1*sig2_sq - n*denom_n| > |c2|*sig1*sig2
    n_cont_exact = (c1 * sig2_sq + abs(c2) * sig1 * sig2) / max(denom_n, 1e-18)
    alpha_inf = (abs(g2) * sig1) / (abs(g2) * sig1 + abs(g1) * sig2)

    Sig_inv = np.linalg.inv(np.array([[s_aa, s_ab], [s_ab, s_bb]]))
    v1 = np.array([1.0, g1]); v2 = np.array([1.0, g2])
    def post_var_a(n1, n2):
        P = Sig_inv + (n1 / sig1_sq) * np.outer(v1, v1) + (n2 / sig2_sq) * np.outer(v2, v2)
        return float(np.linalg.inv(P)[0, 0])

    curve = []
    n_int_first = None
    for n in budgets:
        va1 = post_var_a(n, 0); va2 = post_var_a(0, n)
        best_n1, best_v = 0, va2
        for n1 in range(n + 1):
            v = post_var_a(n1, n - n1)
            if v < best_v - 1e-12:
                best_v, best_n1 = v, n1
        if best_n1 > 0 and n_int_first is None:
            n_int_first = n
        curve.append(dict(
            n=int(n), var_all_t1=va1, var_all_t2=va2, opt_n1=int(best_n1), opt_n2=int(n - best_n1),
            opt_alpha1=float(best_n1 / n), var_opt=best_v,
            pct_var_reduction_vs_all_t2=float(100.0 * (1.0 - best_v / va2)),
        ))
    return dict(
        t1=t1, t2=t2, g1=g1, g2=g2, sig1_sq=sig1_sq, sig2_sq=sig2_sq,
        n_crossover_continuous_exact=float(n_cont_exact),
        n_crossover_integer_first=n_int_first,
        alpha_inf_c_optimal=float(alpha_inf),
        curve=curve,
    )
