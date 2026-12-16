"""Print clean summary tables across E0, E1, E2, E3, E4, E4b, E5, E7 AND compute exact B=2000
mix-cluster bootstrap CIs + Holm-Bonferroni p-values for exploratory CAHM-G (no_h) on UCI, GXRB, USDOT
and two-age (3d+7d) USDOT identifiability rescue."""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'

import json
import math
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cahm_core as cc

def main():
    e2 = json.loads((cc.RES_DIR / 'e2_main_benchmark.json').read_text(encoding='utf-8'))
    print('=== E2 DISTINCT-MIX FULL 20x20 SUMMARY ===')
    for wn in ('1d', '3d', '7d', '14d'):
        for k in (1, 2, 3, 5):
            ck = f'{wn}_k{k}'
            if ck not in e2['distinct_mix_full_20x20']: continue
            c = e2['distinct_mix_full_20x20'][ck]
            m = c['methods']
            p_b0 = c['paired_diffs_CAHM_minus']['B0']
            p_b2 = c['paired_diffs_CAHM_minus']['B2_log']
            p_b1 = c['paired_diffs_CAHM_minus']['B1b']
            p_b3 = c['paired_diffs_CAHM_minus']['B3']
            print(f"  {ck:6s} (S={c['n_studies']:3d}): B0={m['B0']['study_equal_MSE']:6.1f} | B1b={m['B1b']['study_equal_MSE']:6.1f} | "
                  f"B2l={m['B2_log']['study_equal_MSE']:6.1f} | B2a={m['B2_add']['study_equal_MSE']:6.1f} | "
                  f"B3={m['B3']['study_equal_MSE']:6.1f} | CAHM={m['CAHM']['study_equal_MSE']:6.1f} ({m['CAHM']['rel_reduction_vs_B0_pct']:+5.1f}%) | "
                  f"B4={m['B4']['study_equal_MSE']:5.1f} | d(C-B2)={p_b2['delta_MSE']:+5.1f} p={p_b2['p_boot_two_sided']:.3f} | "
                  f"d(C-B1b)={p_b1['delta_MSE']:+6.1f} p={p_b1['p_boot_two_sided']:.3f}")

    print('\n=== E2 SAME-MIX FULL 20x20 SUMMARY (includes B1a!) ===')
    for wn in ('1d', '3d', '7d', '14d'):
        for k in (1, 3, 5):
            ck = f'{wn}_k{k}'
            if ck not in e2['same_mix_full_20x20']: continue
            c = e2['same_mix_full_20x20'][ck]
            m = c['methods']
            print(f"  {ck:6s} (S={c['n_studies']:3d}): B0={m['B0']['study_equal_MSE']:6.1f} | B1a={m['B1a']['study_equal_MSE']:6.1f} | "
                  f"B1b={m['B1b']['study_equal_MSE']:6.1f} | B2l={m['B2_log']['study_equal_MSE']:6.1f} | "
                  f"B3={m['B3']['study_equal_MSE']:6.1f} | CAHM={m['CAHM']['study_equal_MSE']:6.1f} ({m['CAHM']['rel_reduction_vs_B0_pct']:+5.1f}%)")

    print('\n=== E2 MATCHED WITH RETRAINING (3d & 7d) ===')
    for ck in ('3d_k1', '3d_k2', '3d_k3', '3d_k5', '7d_k1', '7d_k2', '7d_k3', '7d_k5'):
        if ck not in e2['distinct_mix_matched_with_retraining']: continue
        c = e2['distinct_mix_matched_with_retraining'][ck]
        m = c['methods']
        print(f"  {ck:6s} (S={c['n_studies']:2d}): B0={m['B0']['study_equal_MSE']:6.1f} | B1b={m['B1b']['study_equal_MSE']:6.1f} | "
              f"B2l={m['B2_log']['study_equal_MSE']:6.1f} | B5a={m['B5a']['study_equal_MSE']:6.1f} | "
              f"B5b={m['B5b']['study_equal_MSE']:6.1f} | B6st={m['B6_st']['study_equal_MSE']:6.1f} | "
              f"B6to={m['B6_to']['study_equal_MSE']:6.1f} | CAHM={m['CAHM']['study_equal_MSE']:6.1f}")

    # Exact B=2000 mix-cluster bootstrap CIs for exploratory CAHM-G (no_h) on UCI, GXRB, USDOT (7d k=3 & two-age USDOT)
    e7 = json.loads((cc.RES_DIR / 'e7_posthoc_diagnostics.json').read_text(encoding='utf-8'))
    par_g = e7['bccd_params_comparison']['CAHM_global']
    e4 = json.loads((cc.RES_DIR / 'e4_external_validation.json').read_text(encoding='utf-8'))
    par_b2l = e4['bccd_source_params']['b2_log']

    d = cc.load_harmonized_v11(dedup_uci=True)
    m_b = (d['ds'] == 'BCCD'); m_u = (d['ds'] == 'UCI')
    X_b, y_b = d['X_com'][m_b], d['y'][m_b]
    _, mdl = cc.fit_predict_base(X_b, y_b, X_b[:2], family='HGB', seed=42)
    mix_idx_c = d['mix_idx_com']
    gx = cc.load_external_csv('GXRB'); us = cc.load_external_csv('USDOT')

    print('\n=== EXPLORATORY CAHM-G (Global a_J + b_J*g(t)) EXTERNAL BOOTSTRAP CIs (7d k=3) ===')
    win28 = cc.AGE_WINDOWS['28d']
    cahmg_boot = {}
    for cname, Xe, ye, ae, me in [
        ('UCI', d['X_com'][m_u], d['y'][m_u], d['age'][m_u], d['mix_10'][m_u]),
        ('GXRB', gx['X_com'], gx['y'], gx['age'], gx['mix_10']),
        ('USDOT', us['X_com'], us['y'], us['age'], us['mix_10']),
    ]:
        fe = mdl.predict(Xe)
        _, Ze = cc.impute_scale(X_b[:, mix_idx_c], Xe[:, mix_idx_c])
        re = np.log(np.maximum(ye, 0.5)) - np.log(np.maximum(fe, 0.5))
        i28 = np.flatnonzero((ae >= win28[0]) & (ae <= win28[1]))
        m28m = defaultdict(list)
        for i in i28: m28m[me[i]].append(int(i))
        m28k = sorted(m28m.keys())
        i7 = np.flatnonzero((ae >= 6.0) & (ae <= 8.0))
        e7m = {}
        for i in i7:
            if me[i] not in e7m: e7m[me[i]] = int(i)
        ek = sorted(e7m.keys())
        rgen = cc.rng_for(f'e7boot_{cname}_7d_k3')
        msq = {mk: {'B0': [], 'B2_log': [], 'CAHM_G': []} for mk in m28k}
        cov_g, w_g, crps_g = [], [], []
        for _ in range(200):
            p = list(ek); rgen.shuffle(p); ch = p[:3]; cset = set(ch)
            ci = np.array([e7m[mk] for mk in ch], int)
            evm = [mk for mk in m28k if mk not in cset]
            ei = np.array([ri for mk in evm for ri in m28m[mk]], int)
            yev, fev, aev = ye[ei], fe[ei], ae[ei]
            m2, v2 = cc.predict_b2_scalar(re[ci], par_b2l['7d'])
            yh2 = cc.lognorm_pred_and_metrics(fev, np.full(len(ei), m2), np.full(len(ei), v2), yev)['y_mean']
            pmg, pvg, _ = cc.cahm_predict(Ze[ci], ae[ci], re[ci], Ze[ei], aev, par_g)
            lmg = cc.lognorm_pred_and_metrics(fev, pmg, pvg, yev)
            cov_g.append(float(np.mean(lmg['cov95']))); w_g.append(float(np.mean(lmg['width95']))); crps_g.append(float(np.mean(lmg['crps'])))
            sq0 = (yev - fev)**2; sq2 = (yev - yh2)**2; sqg = (yev - lmg['y_mean'])**2
            pos = 0
            for mk in evm:
                cnt = len(m28m[mk])
                msq[mk]['B0'].append(float(np.mean(sq0[pos:pos+cnt])))
                msq[mk]['B2_log'].append(float(np.mean(sq2[pos:pos+cnt])))
                msq[mk]['CAHM_G'].append(float(np.mean(sqg[pos:pos+cnt])))
                pos += cnt
        M = np.array([[np.mean(msq[mk]['B0']), np.mean(msq[mk]['B2_log']), np.mean(msq[mk]['CAHM_G'])] for mk in m28k])
        bm = cc.bootstrap_study_matrix(M, key=f'e7boot_ci_{cname}', B=2000)
        d0 = float(np.mean(M[:, 2] - M[:, 0])); ci0 = cc.ci95(bm[:, 2] - bm[:, 0]); p0 = cc.boot_pvalue_less0(bm[:, 2] - bm[:, 0])
        d2 = float(np.mean(M[:, 2] - M[:, 1])); ci2 = cc.ci95(bm[:, 2] - bm[:, 1]); p2 = cc.boot_pvalue_less0(bm[:, 2] - bm[:, 1])
        cahmg_boot[cname] = dict(
            B0_mix_MSE=float(M[:, 0].mean()), B2_mix_MSE=float(M[:, 1].mean()), CAHM_G_mix_MSE=float(M[:, 2].mean()),
            delta_vs_B0=d0, ci95_vs_B0=ci0, p_vs_B0=p0,
            delta_vs_B2=d2, ci95_vs_B2=ci2, p_vs_B2=p2,
            cov95=float(np.mean(cov_g)), width95_MPa=float(np.mean(w_g)), crps_MPa=float(np.mean(crps_g)),
        )
        print(f"  {cname:6s}: B0={M[:,0].mean():6.2f}, B2={M[:,1].mean():6.2f}, CAHM-G={M[:,2].mean():6.2f} | "
              f"vsB0={d0:+6.2f} {np.round(ci0,2).tolist()} p={p0:.4f} | "
              f"vsB2={d2:+6.2f} {np.round(ci2,2).tolist()} p={p2:.4f} | cov95={np.mean(cov_g):.3f}, crps={np.mean(crps_g):.2f}")

    # Also bootstrap USDOT two-age 3d+7d vs 7d-only at k=5 and k=10 per age!
    Xe, ye, ae, me = us['X_com'], us['y'], us['age'], us['mix_10']
    fe = mdl.predict(Xe); _, Ze = cc.impute_scale(X_b[:, mix_idx_c], Xe[:, mix_idx_c])
    re = np.log(np.maximum(ye, 0.5)) - np.log(np.maximum(fe, 0.5))
    i28 = np.flatnonzero((ae >= 25.0) & (ae <= 31.0))
    m28m = defaultdict(list)
    for i in i28: m28m[me[i]].append(int(i))
    m28k = sorted(m28m.keys())
    e3, e7 = {}, {}
    for i in np.flatnonzero((ae >= 2.5) & (ae <= 3.5)):
        if me[i] not in e3: e3[me[i]] = int(i)
    for i in np.flatnonzero((ae >= 6.0) & (ae <= 8.0)):
        if me[i] not in e7: e7[me[i]] = int(i)
    both = sorted(set(e3.keys()) & set(e7.keys()))
    usdot_2age = {}
    for kp in (5, 10):
        rgen = cc.rng_for(f'e7boot_usdot_2age_k{kp}')
        msq = {mk: {'B0': [], '3d': [], '7d': [], '3d7d': []} for mk in m28k}
        for _ in range(200):
            p = list(both); rgen.shuffle(p); ch = p[:kp]; cset = set(ch)
            c3 = np.array([e3[mk] for mk in ch], int); c7 = np.array([e7[mk] for mk in ch], int); cb = np.r_[c3, c7]
            evm = [mk for mk in m28k if mk not in cset]
            ei = np.array([ri for mk in evm for ri in m28m[mk]], int)
            yev, fev, aev = ye[ei], fe[ei], ae[ei]
            sq = {'B0': (yev - fev)**2}
            for tag, ci in [('3d', c3), ('7d', c7), ('3d7d', cb)]:
                pm, pv, _ = cc.cahm_predict(Ze[ci], ae[ci], re[ci], Ze[ei], aev, par_g)
                sq[tag] = (yev - cc.lognorm_pred_and_metrics(fev, pm, pv, yev)['y_mean'])**2
            pos = 0
            for mk in evm:
                cnt = len(m28m[mk])
                for tag in sq: msq[mk][tag].append(float(np.mean(sq[tag][pos:pos+cnt])))
                pos += cnt
        M = np.array([[np.mean(msq[mk][t]) for t in ('B0', '3d', '7d', '3d7d')] for mk in m28k])
        bm = cc.bootstrap_study_matrix(M, key=f'e7boot_usdot2_k{kp}', B=2000)
        d7 = float(np.mean(M[:, 3] - M[:, 2])); ci7 = cc.ci95(bm[:, 3] - bm[:, 2]); p7 = cc.boot_pvalue_less0(bm[:, 3] - bm[:, 2])
        d0 = float(np.mean(M[:, 3] - M[:, 0])); ci0 = cc.ci95(bm[:, 3] - bm[:, 0]); p0 = cc.boot_pvalue_less0(bm[:, 3] - bm[:, 0])
        usdot_2age[f'k{kp}'] = dict(B0=float(M[:,0].mean()), m3d=float(M[:,1].mean()), m7d=float(M[:,2].mean()), m3d7d=float(M[:,3].mean()),
                                    d_3d7d_minus_7d=d7, ci_vs_7d=ci7, p_vs_7d=p7, d_3d7d_minus_B0=d0, ci_vs_B0=ci0, p_vs_B0=p0)
        print(f"  USDOT 2-age k={kp:2d}: B0={M[:,0].mean():6.2f}, 3d={M[:,1].mean():6.2f}, 7d={M[:,2].mean():6.2f}, 3d+7d={M[:,3].mean():6.2f} | "
              f"(3d+7d - 7d)={d7:+6.2f} {np.round(ci7,2).tolist()} p={p7:.4f} | (3d+7d - B0)={d0:+6.2f} p={p0:.4f}")

    (cc.RES_DIR / 'e7_cahmg_bootstrap.json').write_text(json.dumps(dict(external_7d_k3=cahmg_boot, usdot_two_age=usdot_2age), indent=2), encoding='utf-8')

if __name__ == '__main__':
    main()
