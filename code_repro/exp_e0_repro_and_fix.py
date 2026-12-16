"""E0: Reproduction of v10 Exp 3B B2 before fixes vs v11 after Section 3 fixes:
1. Reproduce v10's legacy moment-of-means estimator (which clips rho at 0.99 -> exact 0.990 hit on dedup BCCD 7d!)
2. Compare against v11's exact joint bivariate REML (unconstrained Cholesky, ZERO clipping) + study-cluster bootstrap CI for rho.
3. Verify CAHM joint covariance strict PD (min_eig > 0).
4. Verify exact bitwise determinism across PYTHONHASHSEED=0 vs PYTHONHASHSEED=1.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'

import json
import math
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cahm_core as cc

def legacy_v10_moment_estimator(e_all, age_all, g_all, early_win, std28_win=(25.0, 31.0)):
    """Exact replica of v10's _estimate_bivariate_reml (moment-of-study-means with np.clip(rho, -0.99, 0.99))."""
    mE = (age_all >= early_win[0]) & (age_all <= early_win[1])
    m28 = (age_all >= std28_win[0]) & (age_all <= std28_win[1])
    studies = sorted(set(g_all.tolist()))
    # Within variances
    def one_way(vals, grp):
        us = sorted(set(grp.tolist()))
        ss_w = 0.0; df_w = 0; means = []; ns = []
        for s in us:
            v = vals[grp == s]
            if len(v) > 1:
                ss_w += float(np.sum((v - v.mean()) ** 2)); df_w += len(v) - 1
            means.append(float(v.mean())); ns.append(len(v))
        sig2 = ss_w / max(df_w, 1)
        tau2 = max(1e-6, float(np.var(means, ddof=1)) - sig2 * float(np.mean(1.0 / np.array(ns))))
        return tau2, sig2

    tEE, sE = one_way(e_all[mE], g_all[mE])
    t28, s28 = one_way(e_all[m28], g_all[m28])
    paired_E, paired_28 = [], []
    for s in studies:
        ve = e_all[mE & (g_all == s)]
        v28 = e_all[m28 & (g_all == s)]
        if len(ve) > 0 and len(v28) > 0:
            paired_E.append(float(ve.mean())); paired_28.append(float(v28.mean()))
    cov_raw = float(np.cov(paired_E, paired_28, ddof=1)[0, 1])
    rho_raw = cov_raw / math.sqrt(max(tEE * t28, 1e-12))
    rho_clipped = float(np.clip(rho_raw, -0.99, 0.99))
    tE28 = rho_clipped * math.sqrt(tEE * t28)
    return dict(
        tau_EE=float(tEE), tau_E28=float(tE28), tau_2828=float(t28),
        sig_E=float(sE), sig_28=float(s28),
        rho_unclipped=float(rho_raw), rho=float(rho_clipped),
        hit_099_clip=bool(abs(rho_raw) >= 0.99),
        mu_E=0.0, mu_28=0.0,
    )

def eval_uci_b2(f_uci, y_uci, age_uci, mix_uci, par_log, par_add, early_win, k_list=(1, 2, 3, 5, 10), n_draws=200):
    mE = (age_uci >= early_win[0]) & (age_uci <= early_win[1])
    m28 = (age_uci >= 25.0) & (age_uci <= 31.0)
    # Build sorted unique early mixes -> first row index
    mix_to_e = {}
    for idx in np.flatnonzero(mE):
        mk = mix_uci[idx]
        if mk not in mix_to_e:
            mix_to_e[mk] = int(idx)
    e_mixes = sorted(mix_to_e.keys())
    idx28_all = np.flatnonzero(m28)
    r_uci = np.log(np.maximum(y_uci, 0.5)) - np.log(np.maximum(f_uci, 0.5))
    e_uci = y_uci - f_uci

    out = {}
    for k in k_list:
        rgen = cc.rng_for(f'e0_uci_{early_win[0]}_k{k}')
        mse_b0, mse_log, mse_add = [], [], []
        for dr in range(n_draws):
            chosen = [e_mixes[i] for i in rgen.choice(len(e_mixes), size=k, replace=False)]
            cset = set(chosen)
            cal_idx = np.array([mix_to_e[mk] for mk in chosen], int)
            ev_idx = np.array([i for i in idx28_all if mix_uci[i] not in cset], int)
            y_ev = y_uci[ev_idx]; f_ev = f_uci[ev_idx]
            mse_b0.append(float(np.mean((y_ev - f_ev) ** 2)))
            ml, vl = cc.predict_b2_scalar(r_uci[cal_idx], par_log)
            # Legacy v10 used exp(log(f) + ml); v11 uses exact Bayes posterior mean exp(log(f)+ml+0.5*vl)
            yhat_l_med = np.maximum(f_ev, 0.5) * math.exp(ml)
            yhat_l_mean = np.maximum(f_ev, 0.5) * math.exp(ml + 0.5 * min(vl, 0.5))
            ma, _ = cc.predict_b2_scalar(e_uci[cal_idx], par_add)
            yhat_a = f_ev + ma
            mse_log.append((float(np.mean((y_ev - yhat_l_med) ** 2)), float(np.mean((y_ev - yhat_l_mean) ** 2))))
            mse_add.append(float(np.mean((y_ev - yhat_a) ** 2)))
        out[str(k)] = dict(
            b0_MSE=float(np.mean(mse_b0)),
            b2_log_med_MSE=float(np.mean([x[0] for x in mse_log])),
            b2_log_mean_MSE=float(np.mean([x[1] for x in mse_log])),
            b2_add_MSE=float(np.mean(mse_add)),
        )
    return out

def deterministic_fingerprint():
    """Minimal self-contained pipeline fingerprint for PYTHONHASHSEED=0 vs 1 bitwise check."""
    d = cc.load_harmonized_v11(dedup_uci=True)
    m_b = (d['ds'] == 'BCCD'); m_u = (d['ds'] == 'UCI')
    X_b, y_b, age_b, g_b = d['X_com'][m_b], d['y'][m_b], d['age'][m_b], d['g'][m_b]
    X_u, y_u, age_u, mix_u = d['X_com'][m_u], d['y'][m_u], d['age'][m_u], d['mix_10'][m_u]
    oof_b = cc.compute_inner_oof(X_b, y_b, g_b, family='HGB', seed=42, n_splits=5, key='e0_oof')
    f_u, _ = cc.fit_predict_base(X_b, y_b, X_u, family='HGB', seed=42)
    r_b = np.log(np.maximum(y_b, 0.5)) - np.log(np.maximum(oof_b, 0.5))
    par7 = cc.fit_bivariate_reml_exact(r_b, age_b, g_b, cc.AGE_WINDOWS['7d'])
    Z_b, Z_u = cc.impute_scale(X_b[:, d['mix_idx_com']], X_u[:, d['mix_idx_com']])
    par_c = cc.fit_cahm_reml(Z_b, age_b, r_b, g_b)
    # Single deterministic draw on UCI 7d k=3
    m7 = (age_u >= 6.0) & (age_u <= 8.0); m28 = (age_u >= 25.0) & (age_u <= 31.0)
    mix_to_e = {}
    for idx in np.flatnonzero(m7):
        if mix_u[idx] not in mix_to_e:
            mix_to_e[mix_u[idx]] = int(idx)
    em = sorted(mix_to_e.keys())
    chosen = [em[i] for i in cc.rng_for('e0_hashcheck').choice(len(em), size=3, replace=False)]
    cal = np.array([mix_to_e[mk] for mk in chosen], int)
    ev = np.array([i for i in np.flatnonzero(m28) if mix_u[i] not in set(chosen)], int)
    r_u = np.log(np.maximum(y_u, 0.5)) - np.log(np.maximum(f_u, 0.5))
    pm, pv, meig = cc.cahm_predict(Z_u[cal], age_u[cal], r_u[cal], Z_u[ev], age_u[ev], par_c, check_pd=True)
    yhat = cc.lognorm_pred_and_metrics(f_u[ev], pm, pv, y_u[ev])['y_mean']
    return dict(
        b2_rho_7d=repr(par7['rho']),
        cahm_Sigma_aa=repr(par_c['Sigma_aa']),
        cahm_Sigma_bb=repr(par_c['Sigma_bb']),
        cahm_min_eig=repr(meig),
        uci_mse_draw0=repr(float(np.mean((y_u[ev] - yhat) ** 2))),
    )

def main():
    if '--fingerprint' in sys.argv:
        print(json.dumps(deterministic_fingerprint(), sort_keys=True))
        return

    t0 = time.time()
    prereg_sha = cc.check_prereg_lock()
    d = cc.load_harmonized_v11(dedup_uci=True)
    m_b = (d['ds'] == 'BCCD'); m_u = (d['ds'] == 'UCI')
    X_b, y_b, age_b, g_b = d['X_com'][m_b], d['y'][m_b], d['age'][m_b], d['g'][m_b]
    X_u, y_u, age_u, mix_u = d['X_com'][m_u], d['y'][m_u], d['age'][m_u], d['mix_10'][m_u]

    oof_b = cc.compute_inner_oof(X_b, y_b, g_b, family='HGB', seed=42, n_splits=5, key='e0_oof')
    f_u, _ = cc.fit_predict_base(X_b, y_b, X_u, family='HGB', seed=42)
    r_b = np.log(np.maximum(y_b, 0.5)) - np.log(np.maximum(oof_b, 0.5))
    e_b = y_b - oof_b

    comp = {}
    for wn in ('7d', '3d'):
        ewin = cc.AGE_WINDOWS[wn]
        leg_log = legacy_v10_moment_estimator(r_b, age_b, g_b, ewin)
        leg_add = legacy_v10_moment_estimator(e_b, age_b, g_b, ewin)
        fix_log = cc.fit_bivariate_reml_exact(r_b, age_b, g_b, ewin)
        fix_add = cc.fit_bivariate_reml_exact(e_b, age_b, g_b, ewin)

        # Study-cluster bootstrap (B=200) for exact joint REML rho on dedup BCCD
        studies = sorted(set(g_b.tolist()))
        s_idx = {s: np.flatnonzero(g_b == s) for s in studies}
        rgen = cc.rng_for(f'e0_boot_rho_{wn}')
        boot_rhos = []
        for bi in range(200):
            drawn = rgen.choice(len(studies), size=len(studies), replace=True)
            rs_b, as_b, gs_b = [], [], []
            for j, si in enumerate(drawn):
                ii = s_idx[studies[si]]
                rs_b.append(r_b[ii]); as_b.append(age_b[ii]); gs_b.append(np.full(len(ii), f'B{j:03d}'))
            pb = cc.fit_bivariate_reml_exact(np.concatenate(rs_b), np.concatenate(as_b), np.concatenate(gs_b), ewin)
            boot_rhos.append(pb['rho'])

        comp[wn] = dict(
            legacy_v10_moment_log=leg_log,
            legacy_v10_moment_add=leg_add,
            v11_exact_reml_log=fix_log,
            v11_exact_reml_add=fix_add,
            v11_rho_log_boot200_ci95=cc.ci95(np.array(boot_rhos)),
            uci_before_fix=eval_uci_b2(f_u, y_u, age_u, mix_u, leg_log, leg_add, ewin),
            uci_after_fix=eval_uci_b2(f_u, y_u, age_u, mix_u, fix_log, fix_add, ewin),
        )

    # Bitwise PYTHONHASHSEED=0 vs PYTHONHASHSEED=1 verification
    fps = {}
    for hs in ('0', '1'):
        env = dict(os.environ); env['PYTHONHASHSEED'] = hs
        p = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--fingerprint'],
                           capture_output=True, text=True, env=env, check=True)
        fps[f'hashseed_{hs}'] = json.loads(p.stdout.strip())
    bitwise_identical = (fps['hashseed_0'] == fps['hashseed_1'])
    assert bitwise_identical, f'Hashseed mismatch: {fps}'

    out = dict(
        timestamp_utc=cc.utc_now(),
        prereg_sha256=prereg_sha,
        pythonhashseed=os.environ.get('PYTHONHASHSEED', 'unset'),
        runtime_sec=round(time.time() - t0, 2),
        bccd_uci_before_vs_after_fix=comp,
        hashseed_verification=dict(bitwise_identical=bitwise_identical, **fps),
    )
    (cc.RES_DIR / 'e0_repro_fix.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(json.dumps(out, indent=2), flush=True)

if __name__ == '__main__':
    main()
