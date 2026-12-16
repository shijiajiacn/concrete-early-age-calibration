"""Fetch file lists and download tabular files for Mendeley Data external concrete dataset candidates,
plus search Zenodo API for any additional open multi-age concrete datasets with mix proportions."""
import json
from pathlib import Path
import requests

EXT_DIR = (Path(__file__).resolve().parents[1] / 'data' / 'external_candidates')
EXT_DIR.mkdir(parents=True, exist_ok=True)
HEADERS = {'User-Agent': 'ConcreteML-v11-Research/1.0 (Academic Cross-Age Validation)'}

def main():
    sess = requests.Session()
    sess.headers.update(HEADERS)
    out = {}

    mendeley_ids = [
        ('mendeley_zrsbhndz9f', 'zrsbhndz9f', 1),
        ('mendeley_pz38ys9pdx', 'pz38ys9pdx', 1),
        ('mendeley_n2xb5fgrhv', 'n2xb5fgrhv', 1),
    ]
    for tag, mid, ver in mendeley_ids:
        entry = {'id': mid, 'version': ver, 'downloaded': []}
        # Fetch dataset metadata
        r = sess.get(f'https://data.mendeley.com/public-api/datasets/{mid}?version={ver}', timeout=20)
        entry['meta_status'] = r.status_code
        if r.status_code == 200:
            j = r.json()
            entry['name'] = j.get('name')
            entry['doi'] = j.get('doi', {}).get('id') if isinstance(j.get('doi'), dict) else j.get('doi')
            entry['license'] = j.get('license') or j.get('license_info') or j.get('data_licence')
            entry['description'] = (j.get('description') or '')[:500]
            entry['meta_keys'] = sorted(j.keys())
        # Fetch files endpoint
        rf = sess.get(f'https://data.mendeley.com/public-api/datasets/{mid}/files?version={ver}', timeout=20)
        entry['files_status'] = rf.status_code
        files_list = []
        if rf.status_code == 200:
            fj = rf.json()
            if isinstance(fj, dict):
                fj = fj.get('data') or fj.get('files') or []
            for fobj in fj:
                fname = fobj.get('filename') or fobj.get('name') or ''
                fsize = fobj.get('size', 0)
                cd = fobj.get('content_details') or {}
                furl = cd.get('download_url') or fobj.get('download_url')
                files_list.append({'filename': fname, 'size': fsize, 'download_url': furl})
                if furl and fsize < 30_000_000 and fname.lower().endswith(('.csv', '.xlsx', '.xls', '.zip', '.txt')):
                    safe_name = fname.replace('/', '_').replace('\\', '_')
                    dst = EXT_DIR / f'{tag}__{safe_name}'
                    if not dst.is_file():
                        dr = sess.get(furl, timeout=60)
                        if dr.status_code == 200:
                            dst.write_bytes(dr.content)
                            entry['downloaded'].append({'file': dst.name, 'bytes': len(dr.content)})
                            print(f'Downloaded {dst.name} ({len(dr.content)} bytes)', flush=True)
                        else:
                            entry['downloaded'].append({'file': safe_name, 'error': f'http_{dr.status_code}'})
                    else:
                        entry['downloaded'].append({'file': dst.name, 'bytes': dst.stat().st_size, 'cached': True})
        entry['files'] = files_list
        out[tag] = entry

    # Also query Zenodo for any open multi-age ready-mix / concrete compressive strength CSV/XLSX datasets
    z_hits = []
    for q in ['"concrete compressive strength" "7" "28"', 'ready-mixed concrete compressive strength dataset']:
        try:
            zr = sess.get('https://zenodo.org/api/records', params={'q': q, 'size': 10, 'type': 'dataset'}, timeout=20)
            if zr.status_code == 200:
                for h in zr.json().get('hits', {}).get('hits', []):
                    md = h.get('metadata', {})
                    z_hits.append({
                        'id': h.get('id'),
                        'doi': h.get('doi'),
                        'title': md.get('title'),
                        'license': (md.get('license') or {}).get('id'),
                        'files': [{'key': f.get('key'), 'size': f.get('size')} for f in h.get('files', [])[:6]],
                    })
        except Exception as e:
            z_hits.append({'query': q, 'error': str(e)})
    out['zenodo_search_hits'] = z_hits

    (EXT_DIR / 'mendeley_and_zenodo_fetch.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(json.dumps(out, indent=2)[:4000], flush=True)

if __name__ == '__main__':
    main()
