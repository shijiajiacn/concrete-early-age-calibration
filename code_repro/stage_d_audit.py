"""Stage D (D1, D2, D3, D5) comprehensive data audit for ConcreteML Paper 2 v11 (Cross-Age CAHM).
Copies read-only harmonized.csv into v11_crossage/data/, records SHA-256, audits multi-age pairing,
BCCD-UCI deduplication, SCM/AAC/RAC multi-age availability, specimen geometry, curing temperature,
and outlier flags. Saves v11_crossage/results/data_audit.json."""
import csv
import hashlib
import json
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

WS_ROOT = (Path(__file__).resolve().parents[1])
V11_ROOT = WS_ROOT
SCRATCH_INPUTS = (Path(__file__).resolve().parents[1] / 'data' / 'work_inputs')

for sub in ['data', 'code', 'results', 'figures', 'paper', 'logs']:
    (V11_ROOT / sub).mkdir(parents=True, exist_ok=True)

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def ffloat(v):
    if v is None or v == '' or v.lower() in ('nan', 'none', 'na'):
        return float('nan')
    return float(v)

def fmt_val(v):
    return 'NA' if math.isnan(v) else f'{0.0 if v == 0.0 else v:.6g}'

def age_bucket(a):
    if math.isnan(a): return 'NA'
    if 0.5 <= a <= 1.5: return '1d'
    if 2.5 <= a <= 3.5: return '3d'
    if 6.0 <= a <= 8.0: return '7d'
    if 13.0 <= a <= 15.0: return '14d'
    if 25.0 <= a <= 31.0: return '28d'
    if 52.0 <= a <= 60.0: return '56d'
    if 84.0 <= a <= 96.0: return '90d'
    if a > 96.0: return '>96d'
    return f'other({a:.1f})'

def main():
    src_harm = SCRATCH_INPUTS / 'data/processed/harmonized.csv'
    dst_harm = V11_ROOT / 'data/harmonized.csv'
    if not dst_harm.is_file():
        shutil.copy2(src_harm, dst_harm)
    harm_sha = sha256_file(dst_harm)
    assert harm_sha == sha256_file(src_harm), 'Copy SHA mismatch'

    with dst_harm.open('r', encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))

    # Mix key per PLAN D1: study_id + binder/water/admixture/agg + specimen size + curing temp
    MIX10 = ['cement', 'slag', 'fly_ash', 'silica_fume', 'calcined_clay', 'limestone_powder',
             'water', 'superplasticizer', 'coarse_aggregate', 'fine_aggregate']
    MIX_D1 = MIX10 + ['specimen_volume', 'aspect_ratio', 'curing_temp_C']
    DUP_STUDY = '10.1016/j.cscm.2024.e03868'

    def key_cols(r, cols, rounded=False):
        out = []
        for c in cols:
            v = ffloat(r.get(c, ''))
            if math.isnan(v):
                out.append('NA')
            elif rounded:
                out.append(str(int(round(v))))
            else:
                out.append(fmt_val(v))
        return '|'.join(out)

    # D2: BCCD-UCI deduplication check (exact match to v10 exp3b_dedup_rerun.py)
    uci_rows = [r for r in rows if r['dataset'] == 'UCI']
    bccd_rows = [r for r in rows if r['dataset'] == 'BCCD']
    uci_rkeys = {key_cols(r, MIX10, rounded=True) for r in uci_rows}

    bccd_dup_study_n = sum(1 for r in bccd_rows if r['source_study_id'] == DUP_STUDY)
    bccd_keep_rows = []
    bccd_removed_other_studies = Counter()
    for r in bccd_rows:
        is_ds = (r['source_study_id'] == DUP_STUDY)
        is_rk = (key_cols(r, MIX10, rounded=True) in uci_rkeys)
        if is_ds or is_rk:
            if not is_ds:
                bccd_removed_other_studies[r['source_study_id']] += 1
        else:
            bccd_keep_rows.append(r)

    d2 = dict(
        bccd_total_before=len(bccd_rows),
        uci_total=len(uci_rows),
        dup_study_id=DUP_STUDY,
        dup_study_rows=bccd_dup_study_n,
        other_rounded_match_rows=sum(bccd_removed_other_studies.values()),
        other_rounded_match_studies=dict(bccd_removed_other_studies),
        total_bccd_rows_removed=len(bccd_rows) - len(bccd_keep_rows),
        bccd_total_after_dedup=len(bccd_keep_rows),
        bccd_studies_before=len({r['source_study_id'] for r in bccd_rows}),
        bccd_studies_after=len({r['source_study_id'] for r in bccd_keep_rows}),
    )

    def audit_corpus(sub_rows, label):
        by_study = defaultdict(list)
        by_mix_d1 = defaultdict(set)
        by_mix10 = defaultdict(set)
        age_counts = Counter()
        shape_counts = Counter()
        temp_miss = 0
        rh_miss = 0
        outlier_cnt = 0
        raw_eq_diff = 0
        for r in sub_rows:
            s = r['source_study_id']
            ab = age_bucket(ffloat(r['age_days']))
            age_counts[ab] += 1
            by_study[s].append(ab)
            mk1 = s + '||' + key_cols(r, MIX_D1)
            mk0 = s + '||' + key_cols(r, MIX10)
            by_mix_d1[mk1].add(ab)
            by_mix10[mk0].add(ab)
            cyl = ffloat(r['is_cylindrical'])
            shape_counts['cylinder' if cyl == 1.0 else ('cube' if cyl == 0.0 else 'unknown')] += 1
            if math.isnan(ffloat(r['curing_temp_C'])): temp_miss += 1
            if math.isnan(ffloat(r['curing_RH_pct'])): rh_miss += 1
            if str(r.get('outlier_flag', '')).lower() == 'true': outlier_cnt += 1
            if abs(ffloat(r['strength_MPa']) - ffloat(r['strength_cube_eq'])) > 1e-6: raw_eq_diff += 1

        study_ages = {s: set(v) for s, v in by_study.items()}
        pair_mix_d1 = {h: sum(1 for aset in by_mix_d1.values() if h in aset and '28d' in aset) for h in ['1d','3d','7d','14d','56d','90d']}
        pair_mix_d1['3d_7d_28d'] = sum(1 for aset in by_mix_d1.values() if {'3d','7d','28d'}.issubset(aset))
        pair_mix10 = {h: sum(1 for aset in by_mix10.values() if h in aset and '28d' in aset) for h in ['1d','3d','7d','14d','56d','90d']}
        pair_mix10['3d_7d_28d'] = sum(1 for aset in by_mix10.values() if {'3d','7d','28d'}.issubset(aset))

        pair_studies = {h: sum(1 for aset in study_ages.values() if h in aset and '28d' in aset) for h in ['1d','3d','7d','14d','56d','90d']}
        pair_studies['3d_7d_28d'] = sum(1 for aset in study_ages.values() if {'3d','7d','28d'}.issubset(aset))
        single_age_studies = sum(1 for aset in study_ages.values() if len(aset) == 1)

        # Eligibility per PLAN 5.4: >= k early mixes AND >= 3 distinct 28d eval mixes
        elig = {}
        for h in ['1d', '3d', '7d', '14d']:
            elig[h] = {}
            for k in [1, 2, 3, 5]:
                cnt = 0
                for s in study_ages:
                    srows = [r for r in sub_rows if r['source_study_id'] == s]
                    e_mix = {key_cols(r, MIX_D1) for r in srows if age_bucket(ffloat(r['age_days'])) == h}
                    t28_mix = {key_cols(r, MIX_D1) for r in srows if age_bucket(ffloat(r['age_days'])) == '28d'}
                    # Study must have >= k early mixes AND at least 3 distinct 28d mixes not all overlapping? Check exact condition:
                    # Wait: check both total t28_mix >= 3 AND distinct-from-random-k >= 3!
                    if len(e_mix) >= k and len(t28_mix) >= 3:
                        # Worst-case distinct 28d after removing k early mixes: len(t28_mix - e_mix) + max(0, len(e_mix & t28_mix) - k) >= 3
                        # Even simpler: check how many studies have len(t28_mix - e_mix) >= 3 vs len(t28_mix) >= 3
                        cnt += 1
                elig[h][f'k={k}'] = cnt

        # Also check strict distinct-mix eligibility (where >=3 distinct 28d mixes remain after excluding any k early mixes)
        elig_strict = {}
        for h in ['1d', '3d', '7d', '14d']:
            elig_strict[h] = {}
            for k in [1, 2, 3, 5]:
                cnt = 0
                for s in study_ages:
                    srows = [r for r in sub_rows if r['source_study_id'] == s]
                    e_mix = {key_cols(r, MIX_D1) for r in srows if age_bucket(ffloat(r['age_days'])) == h}
                    t28_mix = {key_cols(r, MIX_D1) for r in srows if age_bucket(ffloat(r['age_days'])) == '28d'}
                    if len(e_mix) >= k and (len(t28_mix) - min(k, len(e_mix & t28_mix))) >= 3:
                        cnt += 1
                elig_strict[h][f'k={k}'] = cnt

        # Study-level SCM primary type distribution (for E4b structural extrapolation!)
        scm_groups = Counter()
        for s in study_ages:
            srows = [r for r in sub_rows if r['source_study_id'] == s]
            # Only studies with 7d & 28d
            if not ('7d' in study_ages[s] and '28d' in study_ages[s]):
                continue
            means = {c: float(np.nanmean([ffloat(r[c]) for r in srows])) for c in ['slag','fly_ash','silica_fume','calcined_clay','limestone_powder','scm_ratio']}
            if means['scm_ratio'] < 0.05:
                scm_groups['OPC_only'] += 1
            else:
                dom = max(['fly_ash','slag','silica_fume','calcined_clay','limestone_powder'], key=lambda c: means[c])
                if dom in ('calcined_clay', 'limestone_powder'):
                    scm_groups['clay_or_limestone'] += 1
                else:
                    scm_groups[dom] += 1

        return dict(
            label=label, rows=len(sub_rows), studies=len(study_ages),
            unique_mixes_D1=len(by_mix_d1), unique_mixes_10=len(by_mix10),
            age_bucket_rows=dict(age_counts.most_common(12)),
            paired_mixes_with_28d_D1=pair_mix_d1,
            paired_mixes_with_28d_10=pair_mix10,
            paired_studies_with_28d=pair_studies,
            single_age_studies=single_age_studies,
            eligible_studies_k_and_3_28d=elig,
            eligible_studies_strict_distinct3=elig_strict,
            shape_counts=dict(shape_counts),
            curing_temp_missing_frac=round(temp_miss / len(sub_rows), 4),
            curing_RH_missing_frac=round(rh_miss / len(sub_rows), 4),
            outlier_rows=outlier_cnt,
            raw_differs_from_cube_eq_rows=raw_eq_diff,
            scm_dominant_groups_in_7d28d_studies=dict(scm_groups),
        )

    # D3: Check SCM, AAC, RAC for multi-age columns/records
    d3 = {}
    for name, rel in [
        ('SCM', 'v5_delivery/data/SCM.csv'),
        ('AAC', 'v4_delivery/data/AAC_fixed.csv'),
        ('RAC', 'v4_delivery/data/RAC.csv'),
    ]:
        p = SCRATCH_INPUTS / rel
        with p.open('r', encoding='utf-8-sig', newline='') as f:
            rdr = csv.DictReader(f)
            cols = rdr.fieldnames
            age_cols = [c for c in cols if 'age' in c.lower() or 'day' in c.lower() or 'cur' in c.lower()]
            sub = list(rdr)
        ages = Counter()
        if age_cols:
            ac = age_cols[0]
            for r in sub:
                ages[r[ac]] += 1
        d3[name] = dict(rows=len(sub), columns=cols, age_related_columns=age_cols, top_age_values=dict(ages.most_common(10)))

    out = dict(
        harmonized_csv_sha256=harm_sha,
        total_rows=len(rows),
        D1_BCCD_raw=audit_corpus(bccd_rows, 'BCCD_raw'),
        D1_BCCD_dedup=audit_corpus(bccd_keep_rows, 'BCCD_dedup'),
        D1_UCI=audit_corpus(uci_rows, 'UCI'),
        D2_deduplication=d2,
        D3_other_corpora_age_check=d3,
    )
    out_path = V11_ROOT / 'results/data_audit.json'
    out_path.write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(json.dumps(out, indent=2))

if __name__ == '__main__':
    main()
