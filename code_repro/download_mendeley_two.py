"""Download files for Mendeley datasets zrsbhndz9f (Guangxi ledger) and pz38ys9pdx (US DOT pavement concrete)."""
import json
from pathlib import Path
import requests

EXT_DIR = (Path(__file__).resolve().parents[1] / 'data' / 'external_candidates')
HEADERS = {'User-Agent': 'ConcreteML-v11-Research/1.0'}

def main():
    s = requests.Session()
    s.headers.update(HEADERS)
    for tag, mid in [('mendeley_zrsbhndz9f', 'zrsbhndz9f'), ('mendeley_pz38ys9pdx', 'pz38ys9pdx')]:
        print(f'=== {tag} ===', flush=True)
        # Try folder_id=root and direct zip endpoint and dataset metadata links
        r0 = s.get(f'https://data.mendeley.com/public-api/datasets/{mid}?version=1', timeout=20)
        if r0.status_code != 200:
            print('  meta failed:', r0.status_code, flush=True)
            continue
        j0 = r0.json()
        print('  links:', j0.get('links'), flush=True)
        # Mendeley public API v2: files with folder_id=root or direct files?folder_id=root
        for ep in [
            f'https://data.mendeley.com/public-api/datasets/{mid}/files?folder_id=root&version=1',
            f'https://data.mendeley.com/public-api/datasets/{mid}/files?version=1',
            f'https://data.mendeley.com/api/datasets-v2/datasets/{mid}/files?folder_id=root&version=1',
        ]:
            rf = s.get(ep, timeout=20)
            print('  try', ep, '->', rf.status_code, 'len:', len(rf.text), rf.text[:300], flush=True)
            if rf.status_code == 200 and len(rf.text) > 5:
                try:
                    items = rf.json()
                    if isinstance(items, list) and len(items) > 0:
                        for it in items:
                            fn = it.get('filename') or it.get('name') or 'unknown'
                            cd = it.get('content_details') or {}
                            url = cd.get('download_url') or it.get('download_url')
                            print(f'    item: {fn} ({it.get("type")}, {it.get("size")}) url={bool(url)}', flush=True)
                            if url:
                                dst = EXT_DIR / f'{tag}__{fn.replace("/", "_")}'
                                if not dst.is_file():
                                    dr = s.get(url, timeout=60)
                                    if dr.status_code == 200:
                                        dst.write_bytes(dr.content)
                                        print(f'    SAVED {dst.name} ({len(dr.content)} bytes)', flush=True)
                            elif it.get('id') and (it.get('type') == 'folder' or 'folder' in str(it)):
                                sub = s.get(f'https://data.mendeley.com/public-api/datasets/{mid}/files?folder_id={it["id"]}&version=1', timeout=20)
                                print('    subfolder:', sub.status_code, sub.text[:300], flush=True)
                        break
                except Exception as e:
                    print('    parse err:', e, flush=True)
        # Fallback: direct zip download
        zurl = f'https://data.mendeley.com/public-api/datasets/{mid}/zip?version=1'
        rz = s.get(zurl, timeout=60, allow_redirects=True)
        print(f'  zip endpoint -> {rz.status_code}, bytes={len(rz.content)}, ct={rz.headers.get("Content-Type")}', flush=True)
        if rz.status_code == 200 and len(rz.content) > 500:
            dst = EXT_DIR / f'{tag}__all.zip'
            dst.write_bytes(rz.content)
            print(f'  SAVED ZIP {dst.name} ({len(rz.content)} bytes)', flush=True)

if __name__ == '__main__':
    main()
