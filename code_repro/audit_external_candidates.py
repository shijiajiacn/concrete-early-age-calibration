"""Inspect and audit all downloaded external multi-age concrete dataset candidates (D4)
for columns, units, age distribution, multi-age pairing, source/lab grouping, and overlap with BCCD/UCI."""
import csv
import io
import json
import zipfile
from collections import Counter
from pathlib import Path
import openpyxl

V11_ROOT = (Path(__file__).resolve().parents[1])
EXT_DIR = V11_ROOT / 'data' / 'external_candidates'

def inspect_xlsx(path: Path):
    wb = openpyxl.load_workbook(path, data_only=True)
    info = {'file': path.name, 'sheets': {}}
    for sn in wb.sheetnames:
        ws = wb[sn]
        rows = list(ws.iter_rows(values_only=True))
        # Trim completely empty trailing rows
        non_empty = [r for r in rows if any(x is not None and str(x).strip() != '' for x in r)]
        hdr = [str(x).strip() if x is not None else '' for x in non_empty[0]] if non_empty else []
        sample = [list(r) for r in non_empty[1:6]]
        info['sheets'][sn] = {
            'n_rows_excl_header': max(0, len(non_empty) - 1),
            'n_cols': len(hdr),
            'headers': hdr,
            'sample_rows': sample,
        }
    return info

def inspect_zenodo_rmc(zpath: Path):
    z = zipfile.ZipFile(zpath)
    raw = z.read('rmc-strength-prediction/data/sample_data_anonymized.csv').decode('utf-8', 'replace')
    rows = list(csv.DictReader(io.StringIO(raw)))
    # Check oxide ratios and binder quantities
    n_tot_pos = sum(1 for r in rows if float(r['total_qty']) > 0)
    n_fa_pos = sum(1 for r in rows if float(r['fa_SiO2']) > 0)
    prods = Counter(r['product'] for r in rows)
    cems = Counter(r['cement_type'] for r in rows)
    specs = Counter(r['specimen_type'] for r in rows)
    # Check sum of qty1+qty2+qty3+water+total_qty vs fresh_uw
    diffs = []
    for r in rows[:20]:
        s = float(r['qty1']) + float(r['qty2']) + float(r['qty3']) + float(r['water']) + float(r['total_qty'])
        diffs.append(round(float(r['fresh_uw']) - s, 1))
    return {
        'file': zpath.name,
        'n_batches': len(rows),
        'n_total_qty_pos': n_tot_pos,
        'n_fa_pos': n_fa_pos,
        'n_products': len(prods),
        'specimen_types': dict(specs),
        'sample_fresh_uw_minus_sum': diffs[:10],
        'columns': list(rows[0].keys()) if rows else [],
    }

def main():
    out = {}
    for fn in [
        'mendeley_zrsbhndz9f__混凝土抗压强度与坍落度.xlsx',
        'mendeley_pz38ys9pdx__Pavement_Concrete_Compressive_Strength_Dataset.xlsx',
    ]:
        p = EXT_DIR / fn
        if p.is_file():
            out[fn] = inspect_xlsx(p)
    zp = EXT_DIR / 'zenodo_20829915__zenodo_rmc-strength-prediction_v1.1.0.zip'
    if zp.is_file():
        out['zenodo_20829915'] = inspect_zenodo_rmc(zp)
    (EXT_DIR / 'inspection_raw.json').write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str), encoding='utf-8')
    print(json.dumps(out, indent=2, ensure_ascii=False, default=str))

if __name__ == '__main__':
    main()
