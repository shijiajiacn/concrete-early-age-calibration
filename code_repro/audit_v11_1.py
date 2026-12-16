"""Independent comprehensive audit for ConcreteML Paper 2 v11.1 (CAHM-BMA + Theorem 1/2 +
3-Continent Blind External Validation + Online Sequential Calibration + E4b Structural Holdouts).
Outputs:
  - v11_crossage/results/audit_v11_1.json
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cahm_core as cc

def check_no_nan(obj, path=''):
    bad = []
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            bad.append(path)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(check_no_nan(v, f'{path}.{k}'))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(check_no_nan(v, f'{path}[{i}]'))
    return bad

def main():
    sha11 = cc.check_prereg_lock()
    sha11_1 = cc.check_prereg_v11_1_lock()
    assert sha11 != 'UNLOCKED_PILOT' and sha11_1 != 'UNLOCKED_PILOT'

    files = {
        'cahm_g_summary': cc.RES_DIR / 'cahm_g_outer_folds_summary.json',
        'e2': cc.RES_DIR / 'v11_1_e2_main_benchmark.json',
        'e5': cc.RES_DIR / 'v11_1_e5_uncertainty.json',
        'e4': cc.RES_DIR / 'v11_1_e4_external.json',
        't12': cc.RES_DIR / 'v11_1_theorem2_and_online.json',
        'e4b': cc.RES_DIR / 'v11_1_e4b_structural.json',
    }
    data = {k: json.loads(p.read_text(encoding='utf-8')) for k, p in files.items()}

    checks = {}

    # 1. Lock integrity across all v11.1 files AND untouched v11.0 audit
    checks['all_v11_1_prereg_sha_match'] = all(d.get('prereg_v11_1_sha256') == sha11_1 for d in data.values())
    v110_audit = json.loads((cc.RES_DIR / 'audit_v11.json').read_text(encoding='utf-8'))
    checks['v11_0_audit_preserved_passed'] = bool(v110_audit.get('ALL_AUDIT_CHECKS_PASSED')) and (v110_audit.get('prereg_sha256') == sha11)

    # 2. Strict PD & OOF alignment
    cg = data['cahm_g_summary']
    checks['cahm_G_all_100folds_pd'] = bool(cg['cahm_G_fold_distribution']['all_pd'])
    checks['cahm_G_oof_exact_match'] = bool(cg['max_oof_mse_diff'] < 1e-12)
    checks['e2_cahm_bma_eval_pd'] = bool(data['e2']['cahm_bma_min_eig_eval'] > 0.0)
    checks['e4_source_G_L_pd'] = bool(
        data['e4']['bccd_source_params']['cahm_G']['min_eig_train_blocks'] > 0.0 and
        data['e4']['bccd_source_params']['cahm_L']['min_eig_train_blocks'] > 0.0
    )
    checks['e4b_all_15_holdouts_pd'] = all(
        h['cahm_G_min_eig'] > 0.0 and h['cahm_L_min_eig'] > 0.0 for h in data['e4b']['holdouts']
    )

    # 3. Zero NaNs / Infs across all 6 v11.1 JSON files
    nan_hits = {k: check_no_nan(v, k) for k, v in data.items()}
    checks['zero_nans_all_v11_1_jsons'] = all(len(v) == 0 for v in nan_hits.values())

    # 4. Algebraic paired-difference identities (< 1e-9)
    max_pair_err = 0.0
    for cell_k, cell in data['e2']['distinct_mix_20x5'].items():
        bma_mse = cell['methods']['CAHM_BMA']['study_equal_MSE']
        for m, pd in cell['paired_diffs_CAHM_BMA_minus'].items():
            if m == 'B4' and cell['methods']['B4']['n_valid_studies'] < cell['n_studies']:
                continue
            err = abs(pd['delta_MSE'] - (bma_mse - cell['methods'][m]['study_equal_MSE']))
            max_pair_err = max(max_pair_err, err)
    for cname, corp in data['e4']['corpora'].items():
        for wn, h in corp['horizons'].items():
            for kk, cell in h.get('distinct_mix', {}).items():
                bma_m = cell['methods']['CAHM_BMA']['mix_equal_MSE']
                for m, pd in cell['paired_CAHM_BMA_minus'].items():
                    err = abs(pd['delta_mix_MSE'] - (bma_m - cell['methods'][m]['mix_equal_MSE']))
                    max_pair_err = max(max_pair_err, err)
    for h in data['e4b']['holdouts']:
        for wn, hr in h['horizons'].items():
            if hr.get('descriptive_only'):
                continue
            bma_m = hr['methods']['CAHM_BMA']['study_equal_MSE']
            for m, pd in hr['paired_CAHM_BMA_minus'].items():
                err = abs(pd['delta_MSE'] - (bma_m - hr['methods'][m]['study_equal_MSE']))
                max_pair_err = max(max_pair_err, err)
    checks['paired_diff_identity_ok'] = bool(max_pair_err < 1e-9)

    # 5. Independent Theorem 2 analytical derivative check on full-BCCD par_G
    par_G_e4 = data['e4']['bccd_source_params']['cahm_G']
    t2 = cc.theorem2_exact_allocation(par_G_e4, t1=3.0, t2=7.0)
    Sig_inv = np.linalg.inv(np.array([[par_G_e4['Sigma_aa'], par_G_e4['Sigma_ab']],
                                      [par_G_e4['Sigma_ab'], par_G_e4['Sigma_bb']]]))
    v1 = np.array([1.0, t2['g1']]); v2 = np.array([1.0, t2['g2']])
    def dV0(n):
        P0_inv = np.linalg.inv(Sig_inv + (n / t2['sig2_sq']) * np.outer(v2, v2))
        return (float(P0_inv[0] @ v2) ** 2) / t2['sig2_sq'] - (float(P0_inv[0] @ v1) ** 2) / t2['sig1_sq']
    n_num = brentq(dV0, 0.5, 100.0, xtol=1e-13)
    t2_err = abs(t2['n_crossover_continuous_exact'] - n_num)
    checks['theorem2_exact_identity_lt_1e12'] = bool(t2_err < 1e-12)

    # 6. PYTHONHASHSEED=0 vs PYTHONHASHSEED=1 bitwise determinism of CAHM-BMA
    probe_code = (
        "import json, pickle, numpy as np, sys; "
        f"sys.path.insert(0, r'{str(Path(__file__).resolve().parent)}'); "
        "import cahm_core as cc; "
        "c1=pickle.load(open(cc.RES_DIR/'cache_outer_20x5.pkl','rb'))['folds'][0]; "
        "c2=pickle.load(open(cc.RES_DIR/'cache_cahm_g_20x5.pkl','rb'))['folds'][0]; "
        "d=cc.load_harmonized_v11(dedup_uci=True); mb=(d['ds']=='BCCD'); "
        "idx=c1['te_idx']; y=d['y'][mb][idx]; age=d['age'][mb][idx]; f=c1['pred_te']; Z=c1['Z_te']; "
        "r=np.log(np.maximum(y,0.5))-np.log(np.maximum(f,0.5)); "
        "bma=cc.cahm_bma_predict(Z[:5],age[:5],r[:5],Z[5:15],age[5:15],c2['par_cahm_G'],c1['par_cahm'],pi_G=0.5); "
        "lm=cc.lognorm_mixture2_pred_and_metrics(f[5:15],bma['w_G'],bma['m_G'],bma['v_G'],bma['w_L'],bma['m_L'],bma['v_L'],y[5:15]); "
        "print(json.dumps({'wG':bma['w_G'],'y_mean':lm['y_mean'].tolist(),'crps':lm['crps'].tolist(),'lo95':lm['lo95'].tolist()}))"
    )
    outs = []
    for hs in ('0', '1'):
        env = dict(os.environ); env['PYTHONHASHSEED'] = hs
        p = subprocess.run([sys.executable, '-c', probe_code], capture_output=True, text=True, env=env, check=True)
        outs.append(p.stdout.strip())
    checks['pythonhashseed_0_vs_1_cahm_bma_bitwise_identical'] = bool(outs[0] == outs[1])

    # 7. Exact 5-test Holm-Bonferroni Primary Endpoint Summary (P1, P2, P3a, P3b, P3c)
    p1 = data['e2']['primary_endpoints_P1_P2_7d_k3']['P1_CAHM_BMA_minus_B0_full20x5']
    p2 = data['e2']['primary_endpoints_P1_P2_7d_k3']['P2_CAHM_BMA_minus_best_competing']
    best_comp = data['e2']['primary_endpoints_P1_P2_7d_k3']['best_competing_among_B1b_B2log_B5a']
    p3 = data['e4']['primary_endpoint_P3_blind_7d_k3']

    primary_list = [
        ('P1_BCCD_7d_k3_vs_B0', p1['delta_MSE'], p1['delta_MSE_ci95'], p1['p_boot_two_sided']),
        (f'P2_BCCD_7d_k3_vs_{best_comp}', p2['delta_MSE'], p2['delta_MSE_ci95'], p2['p_boot_two_sided']),
        ('P3a_UCI_blind_7d_k3_vs_B0', p3['UCI']['CAHM_BMA_minus_B0']['delta_mix_MSE'],
         p3['UCI']['CAHM_BMA_minus_B0']['delta_mix_MSE_ci95'], p3['UCI']['CAHM_BMA_minus_B0']['p_mix_boot_two_sided']),
        ('P3b_GXRB_blind_7d_k3_vs_B0', p3['GXRB']['CAHM_BMA_minus_B0']['delta_mix_MSE'],
         p3['GXRB']['CAHM_BMA_minus_B0']['delta_mix_MSE_ci95'], p3['GXRB']['CAHM_BMA_minus_B0']['p_mix_boot_two_sided']),
        ('P3c_USDOT_blind_7d_k3_vs_B0', p3['USDOT']['CAHM_BMA_minus_B0']['delta_mix_MSE'],
         p3['USDOT']['CAHM_BMA_minus_B0']['delta_mix_MSE_ci95'], p3['USDOT']['CAHM_BMA_minus_B0']['p_mix_boot_two_sided']),
    ]
    raw_p = [x[3] for x in primary_list]
    # Conservative p_floor = 1 / (B + 1) = 1/2001 for B=2000 bootstrap when 0 resamples cross 0
    cons_p = [max(p, 1.0 / 2001.0) for p in raw_p]
    holm_raw = cc.holm_adjust(raw_p)
    holm_cons = cc.holm_adjust(cons_p)

    primary_table = []
    for i, (name, delta, ci, rp) in enumerate(primary_list):
        passed = bool(delta < 0.0 and ci[1] < 0.0 and holm_cons[i] < 0.05)
        primary_table.append(dict(
            endpoint=name, delta_MSE=delta, ci95=ci,
            p_boot_raw=rp, p_boot_conservative=cons_p[i],
            p_holm_raw=holm_raw[i], p_holm_conservative=holm_cons[i],
            passes_alpha_0_05=passed,
        ))

    all_passed = all(checks.values())
    audit_out = dict(
        timestamp_utc=cc.utc_now(),
        prereg_v11_sha256=sha11,
        prereg_v11_1_sha256=sha11_1,
        checks=checks,
        max_paired_diff_err=float(max_pair_err),
        theorem2_exact_err=float(t2_err),
        nan_hits=nan_hits,
        primary_5test_holm_family=primary_table,
        n_primary_endpoints_passed=int(sum(1 for x in primary_table if x['passes_alpha_0_05'])),
        ALL_AUDIT_CHECKS_PASSED=bool(all_passed),
    )
    (cc.RES_DIR / 'audit_v11_1.json').write_text(json.dumps(audit_out, indent=2), encoding='utf-8')
    print(json.dumps(audit_out, indent=2))
    assert all_passed, 'AUDIT v11.1 FAILED!'

if __name__ == '__main__':
    main()
