"""Deep audit and clean harmonization of D4 external multi-age concrete corpora:
  1. GXRB: Guangxi Road & Bridge Group mix-proportion ledger (Mendeley 10.17632/zrsbhndz9f.1, CC BY 4.0)
  2. USDOT: U.S. DOT / FHWA pavement concrete database (Mendeley 10.17632/pz38ys9pdx.1, CC BY 4.0)
Checks:
  - Age distributions & exact multi-age pairing (3d/7d/14d/56d/90d vs 28d)
  - Ingredient-level overlap against deduplicated BCCD and UCI (both exact and 1 kg/m^3 rounded)
  - Missing values, non-positive values, Accelerating_Agent / Air_Content distributions
  - Writes clean standardized CSVs to v11_crossage/data/ and full audit JSON to v11_crossage/results/external_d4_audit.json.
"""
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import openpyxl
import cahm_core as cc

V11_ROOT = (Path(__file__).resolve().parents[1])
EXT_DIR = V11_ROOT / 'data' / 'external_candidates'
DATA_DIR = V11_ROOT / 'data'
RES_DIR = V11_ROOT / 'results'

OUT_COLS = [
    'dataset', 'source_study_id',
    'cement', 'slag', 'fly_ash', 'silica_fume', 'limestone_powder', 'calcined_clay',
    'water', 'superplasticizer', 'coarse_aggregate', 'fine_aggregate',
    'age_days', 'log_age', 'wb', 'binder_total', 'scm_ratio', 'sp_ratio', 'sand_ratio',
    'strength_MPa', 'mix_key_10', 'extra_notes',
]

def rounded_key(c, sl, fa, sf, cc_c, lp, w, sp, ca, fina):
    vals = [c, sl, fa, sf, cc_c, lp, w, sp, ca, fina]
    return '|'.join(str(int(round(v))) for v in vals)

def exact_key(c, sl, fa, sf, cc_c, lp, w, sp, ca, fina):
    vals = [c, sl, fa, sf, cc_c, lp, w, sp, ca, fina]
    return '|'.join(f'{0.0 if v == 0.0 else v:.6g}' for v in vals)

def build_ref_keys():
    d = cc.load_harmonized_v11(dedup_uci=True)
    bccd_m = (d['ds'] == 'BCCD')
    uci_m = (d['ds'] == 'UCI')
    # Extract MIX10_COLS from harmonized.csv directly for rounded match
    with (DATA_DIR / 'harmonized.csv').open('r', encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    uci_r = set(); bccd_r = set()
    for r in rows:
        rk = '|'.join(str(int(round(cc.ffloat(r[c])))) for c in cc.MIX10_COLS)
        if r['dataset'] == 'UCI':
            uci_r.add(rk)
    for r in rows:
        if r['dataset'] == 'BCCD':
            if r['source_study_id'] == cc.DUP_UCI_STUDY:
                continue
            rk = '|'.join(str(int(round(cc.ffloat(r[c])))) for c in cc.MIX10_COLS)
            if rk in uci_r:
                continue
            bccd_r.add(rk)
    # Also 7-ingredient rounded key (cement, slag, fly_ash, water, sp, coarse, fine)
    uci_r7 = set(); bccd_r7 = set()
    cols7 = ['cement', 'slag', 'fly_ash', 'water', 'superplasticizer', 'coarse_aggregate', 'fine_aggregate']
    for r in rows:
        rk7 = '|'.join(str(int(round(cc.ffloat(r[c])))) for c in cols7)
        if r['dataset'] == 'UCI':
            uci_r7.add(rk7)
        elif r['dataset'] == 'BCCD' and r['source_study_id'] != cc.DUP_UCI_STUDY:
            bccd_r7.add(rk7)
    return bccd_r, uci_r, bccd_r7, uci_r7

def make_record(ds_name, study_id, c, sl, fa, sf, lp, clay, w, sp, ca, fina, age, y, notes=''):
    binder = c + sl + fa + sf + lp + clay
    wb = w / binder if binder > 0 else float('nan')
    scm_ratio = (sl + fa + sf + lp + clay) / binder if binder > 0 else 0.0
    sp_ratio = sp / binder if binder > 0 else 0.0
    agg_tot = ca + fina
    sand_ratio = fina / agg_tot if agg_tot > 0 else float('nan')
    return {
        'dataset': ds_name,
        'source_study_id': study_id,
        'cement': c, 'slag': sl, 'fly_ash': fa, 'silica_fume': sf,
        'limestone_powder': lp, 'calcined_clay': clay,
        'water': w, 'superplasticizer': sp,
        'coarse_aggregate': ca, 'fine_aggregate': fina,
        'age_days': age, 'log_age': math.log(age),
        'wb': wb, 'binder_total': binder, 'scm_ratio': scm_ratio,
        'sp_ratio': sp_ratio, 'sand_ratio': sand_ratio,
        'strength_MPa': y,
        'mix_key_10': exact_key(c, sl, fa, sf, clay, lp, w, sp, ca, fina),
        'extra_notes': notes,
        '_rk10': rounded_key(c, sl, fa, sf, clay, lp, w, sp, ca, fina),
        '_rk7': '|'.join(str(int(round(v))) for v in [c, sl, fa, w, sp, ca, fina]),
    }

def audit_records(recs, name, bccd_r10, uci_r10, bccd_r7, uci_r7):
    ages = Counter(round(r['age_days'], 2) for r in recs)
    mixes_by_age = defaultdict(set)
    for r in recs:
        a = r['age_days']
        for wn, (lo, hi) in cc.AGE_WINDOWS.items():
            if lo <= a <= hi:
                mixes_by_age[wn].add(r['mix_key_10'])
    all_mixes = {r['mix_key_10'] for r in recs}
    m28 = mixes_by_age['28d']
    paired = {wn: len(m & m28) for wn, m in mixes_by_age.items() if wn != '28d'}
    distinct_28_not_7 = len(m28 - mixes_by_age['7d'])
    distinct_28_not_3 = len(m28 - mixes_by_age['3d'])

    ov_bccd10 = sum(1 for r in recs if r['_rk10'] in bccd_r10)
    ov_uci10 = sum(1 for r in recs if r['_rk10'] in uci_r10)
    ov_bccd7 = sum(1 for r in recs if r['_rk7'] in bccd_r7)
    ov_uci7 = sum(1 for r in recs if r['_rk7'] in uci_r7)

    ys = np.array([r['strength_MPa'] for r in recs])
    wbs = np.array([r['wb'] for r in recs])
    scms = np.array([r['scm_ratio'] for r in recs])
    return {
        'name': name,
        'n_rows': len(recs),
        'n_unique_mixes': len(all_mixes),
        'age_counts_top15': dict(ages.most_common(15)),
        'unique_mixes_in_windows': {wn: len(s) for wn, s in mixes_by_age.items()},
        'paired_mixes_with_28d': paired,
        'paired_3_7_28': len(mixes_by_age['3d'] & mixes_by_age['7d'] & m28),
        'unique_28d_mixes_without_7d': distinct_28_not_7,
        'unique_28d_mixes_without_3d': distinct_28_not_3,
        'overlap_bccd_10col_rounded': ov_bccd10,
        'overlap_uci_10col_rounded': ov_uci10,
        'overlap_bccd_7col_rounded': ov_bccd7,
        'overlap_uci_7col_rounded': ov_uci7,
        'strength_min_med_max': [float(ys.min()), float(np.median(ys)), float(ys.max())],
        'wb_min_med_max': [float(np.nanmin(wbs)), float(np.nanmedian(wbs)), float(np.nanmax(wbs))],
        'scm_frac_nonzero': float(np.mean(scms > 1e-6)),
        'scm_mean': float(np.mean(scms)),
    }

def write_csv(recs, out_path: Path):
    with out_path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=OUT_COLS)
        w.writeheader()
        for r in recs:
            w.writerow({k: r[k] for k in OUT_COLS})
    return cc.sha256_file(out_path)

def main():
    bccd_r10, uci_r10, bccd_r7, uci_r7 = build_ref_keys()
    summary = {}

    # 1. GXRB (Guangxi Road & Bridge Group)
    p_gx = EXT_DIR / 'mendeley_zrsbhndz9f__混凝土抗压强度与坍落度.xlsx'
    wb = openpyxl.load_workbook(p_gx, data_only=True)
    ws = wb['抗压强度']
    rows_gx = [r for r in ws.iter_rows(values_only=True) if any(x is not None for x in r)]
    hdr_gx = [str(x).strip() for x in rows_gx[0]]
    gx_recs = []
    gx_dropped = 0
    n_accel = 0
    for r in rows_gx[1:]:
        vals = [float(x) if x is not None and str(x).strip() != '' else float('nan') for x in r[:10]]
        if any(math.isnan(v) for v in vals) or vals[8] <= 0 or vals[9] <= 0 or vals[0] <= 0:
            gx_dropped += 1
            continue
        cem, fina, ca, wat, sp, fa, accel, sf, age, y = vals
        if accel > 0:
            n_accel += 1
        gx_recs.append(make_record(
            'GXRB', 'GXRB_2022_ledger',
            c=cem, sl=0.0, fa=fa, sf=sf, lp=0.0, clay=0.0,
            w=wat, sp=sp, ca=ca, fina=fina, age=age, y=y,
            notes=f'accel={accel}'
        ))
    sha_gx = write_csv(gx_recs, DATA_DIR / 'ext_gxrb.csv')
    aud_gx = audit_records(gx_recs, 'GXRB', bccd_r10, uci_r10, bccd_r7, uci_r7)
    aud_gx['dropped_invalid_rows'] = gx_dropped
    aud_gx['n_rows_with_accelerator_gt0'] = n_accel
    aud_gx['sha256'] = sha_gx
    aud_gx['doi'] = '10.17632/zrsbhndz9f.1'
    aud_gx['license'] = 'CC BY 4.0'
    summary['GXRB'] = aud_gx

    # 2. USDOT (U.S. DOT / FHWA Pavement Concrete)
    p_us = EXT_DIR / 'mendeley_pz38ys9pdx__Pavement_Concrete_Compressive_Strength_Dataset.xlsx'
    wb2 = openpyxl.load_workbook(p_us, data_only=True)
    ws2 = wb2['Sheet1']
    rows_us = [r for r in ws2.iter_rows(values_only=True) if any(x is not None for x in r)]
    us_recs = []
    us_dropped = 0
    air_vals = []
    for r in rows_us[1:]:
        vals = [float(x) if x is not None and str(x).strip() != '' else float('nan') for x in r[:11]]
        wat, cem, slag, fa, ca, fina, age, slump, air, alpha_u, y = vals
        if any(math.isnan(v) for v in [wat, cem, slag, fa, ca, fina, age, y]) or age <= 0 or y <= 0 or (cem + slag + fa) <= 0:
            us_dropped += 1
            continue
        air_vals.append(air)
        # Note: SP not reported in pavement dataset -> set 0.0 (or NaN? check carefully; document!)
        us_recs.append(make_record(
            'USDOT', 'USDOT_pavement_2025',
            c=cem, sl=slag, fa=fa, sf=0.0, lp=0.0, clay=0.0,
            w=wat, sp=0.0, ca=ca, fina=fina, age=age, y=y,
            notes=f'air={air:.3f};slump={slump:.2f}' if not math.isnan(air) else ''
        ))
    sha_us = write_csv(us_recs, DATA_DIR / 'ext_usdot.csv')
    aud_us = audit_records(us_recs, 'USDOT', bccd_r10, uci_r10, bccd_r7, uci_r7)
    aud_us['dropped_invalid_rows'] = us_dropped
    aud_us['air_content_min_med_max'] = [float(np.nanmin(air_vals)), float(np.nanmedian(air_vals)), float(np.nanmax(air_vals))]
    aud_us['sha256'] = sha_us
    aud_us['doi'] = '10.17632/pz38ys9pdx.1'
    aud_us['license'] = 'CC BY 4.0'
    summary['USDOT'] = aud_us

    (RES_DIR / 'external_d4_audit.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()
