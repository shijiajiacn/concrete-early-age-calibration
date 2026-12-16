"""Fetch Crossref affiliation countries for BCCD DOIs (E4b) and download/inspect candidate public
external multi-age concrete datasets (D4) via official Zenodo / Mendeley public APIs."""
import csv
import datetime
import json
import re
import time
import urllib.parse
from collections import Counter
from pathlib import Path
import requests

V11_ROOT = (Path(__file__).resolve().parents[1])
DATA_DIR = V11_ROOT / 'data'
EXT_DIR = DATA_DIR / 'external_candidates'
EXT_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {'User-Agent': 'ConcreteML-v11-Research/1.0 (Academic Cross-Age Validation)'}

COUNTRY_PATTERNS = [
    ('China', r'\b(china|p\.?r\.?\s*china|beijing|shanghai|tsinghua|tongji|zhejiang|harbin|wuhan|nanjing|chongqing|xi.?an|hong kong|macau)\b'),
    ('USA', r'\b(united states|u\.?s\.?a\.?|california|texas|illinois|michigan|pennsylvania|florida|new york|massachusetts|mit|berkeley|stanford|purdue|fhwa)\b'),
    ('India', r'\b(india|iit\b|nit\b|delhi|mumbai|chennai|roorkee|kharagpur|bangalore|bengaluru|hyderabad|bhubaneswar)\b'),
    ('UK', r'\b(united kingdom|u\.?k\.?|england|scotland|wales|london|cambridge|oxford|sheffield|leeds|imperial college|manchester|dundee)\b'),
    ('Canada', r'\b(canada|toronto|waterloo|british columbia|alberta|montreal|mcgill|sherbrooke|ottawa|ryerson)\b'),
    ('Australia', r'\b(australia|sydney|melbourne|queensland|curtin|unsw|monash|deakin|rmit)\b'),
    ('Taiwan', r'\b(taiwan|taipei|tainan|national cheng kung|ntust)\b'),
    ('South Korea', r'\b(korea|seoul|kaist|hanyang|yonsei|pusan)\b'),
    ('Japan', r'\b(japan|tokyo|kyoto|osaka|tohoku|nagoya|hokkaido)\b'),
    ('Germany', r'\b(germany|deutschland|munich|aachen|rwth|berlin|stuttgart|dresden|karlsruhe|bam\b)\b'),
    ('France', r'\b(france|paris|lyon|toulouse|nantes|ifsttar|cnrs|enpc|inra)\b'),
    ('Spain', r'\b(spain|españa|madrid|barcelona|valencia|upv|upc|csic)\b'),
    ('Italy', r'\b(italy|italia|milan|milano|rome|roma|bologna|turin|torino|naples|napoli|padova)\b'),
    ('Switzerland', r'\b(switzerland|eth zurich|epfl|empa|lausanne|zurich)\b'),
    ('Netherlands', r'\b(netherlands|delft|eindhoven|tno|utrecht)\b'),
    ('Portugal', r'\b(portugal|lisbon|lisboa|porto|minho|coimbra|aveiro)\b'),
    ('Belgium', r'\b(belgium|ghent|gent|leuven|ku leuven|brussels|liege)\b'),
    ('Poland', r'\b(poland|warsaw|krakow|gdansk|wroclaw|poznan)\b'),
    ('Turkey', r'\b(turkey|türkiye|istanbul|ankara|izmir|gaziantep|metu)\b'),
    ('Iran', r'\b(iran|tehran|sharif|amirkabir|isfahan|shiraz|tabriz|mashhad)\b'),
    ('Malaysia', r'\b(malaysia|utm\b|usm\b|um\b|upm\b|kuala lumpur|johor|penang)\b'),
    ('Singapore', r'\b(singapore|ntu\b|nus\b)\b'),
    ('Brazil', r'\b(brazil|brasil|são paulo|sao paulo|rio de janeiro|usp\b|unicamp)\b'),
    ('Egypt', r'\b(egypt|cairo|alexandria|mansoura|ain shams)\b'),
    ('Saudi Arabia', r'\b(saudi arabia|kfupm|king saud|jeddah|riyadh|dhahran)\b'),
    ('Pakistan', r'\b(pakistan|islamabad|lahore|karachi|nust|uet)\b'),
    ('Vietnam', r'\b(vietnam|hanoi|ho chi minh)\b'),
    ('Thailand', r'\b(thailand|bangkok|chulalongkorn|ait\b|khon kaen)\b'),
    ('Norway', r'\b(norway|ntnu|trondheim|oslo|sintef)\b'),
    ('Sweden', r'\b(sweden|kth|chalmers|lulea|lund|stockholm)\b'),
    ('Denmark', r'\b(denmark|dtu\b|copenhagen|aalborg)\b'),
    ('Greece', r'\b(greece|athens|thessaloniki|patras)\b'),
    ('Czechia', r'\b(czech|prague|brno)\b'),
    ('Romania', r'\b(romania|bucharest|cluj|iasi)\b'),
    ('South Africa', r'\b(south africa|cape town|witwatersrand|pretoria|stellenbosch)\b'),
    ('Mexico', r'\b(mexico|méxico|monterrey|unam)\b'),
    ('Colombia', r'\b(colombia|bogota|medellin)\b'),
    ('Iraq', r'\b(iraq|baghdad|basrah|mosul)\b'),
    ('UAE', r'\b(united arab emirates|dubai|abu dhabi|sharjah)\b'),
    ('Algeria', r'\b(algeria|algiers|constantine|oran)\b'),
    ('Morocco', r'\b(morocco|rabat|casablanca)\b'),
    ('Tunisia', r'\b(tunisia|tunis|sfax)\b'),
    ('New Zealand', r'\b(new zealand|auckland|canterbury)\b'),
    ('Austria', r'\b(austria|vienna|graz|innsbruck)\b'),
    ('Finland', r'\b(finland|aalto|helsinki|oulu|tampere)\b'),
    ('Ireland', r'\b(ireland|dublin|cork|galway)\b'),
    ('Hungary', r'\b(hungary|budapest)\b'),
    ('Serbia', r'\b(serbia|belgrade|novi sad)\b'),
    ('Croatia', r'\b(croatia|zagreb|split)\b'),
    ('Russia', r'\b(russia|moscow|st\.? petersburg)\b'),
    ('Indonesia', r'\b(indonesia|jakarta|bandung|surabaya)\b'),
    ('Jordan', r'\b(jordan|amman|irbid)\b'),
    ('Lebanon', r'\b(lebanon|beirut)\b'),
    ('Chile', r'\b(chile|santiago|valparaiso)\b'),
    ('Argentina', r'\b(argentina|buenos aires|cordoba|la plata)\b'),
]

REGION_MAP = {
    'China': 'East_Asia', 'Taiwan': 'East_Asia', 'South Korea': 'East_Asia', 'Japan': 'East_Asia',
    'India': 'South_SE_Asia', 'Malaysia': 'South_SE_Asia', 'Singapore': 'South_SE_Asia',
    'Pakistan': 'South_SE_Asia', 'Vietnam': 'South_SE_Asia', 'Thailand': 'South_SE_Asia', 'Indonesia': 'South_SE_Asia',
    'UK': 'Europe', 'Germany': 'Europe', 'France': 'Europe', 'Spain': 'Europe', 'Italy': 'Europe',
    'Switzerland': 'Europe', 'Netherlands': 'Europe', 'Portugal': 'Europe', 'Belgium': 'Europe',
    'Poland': 'Europe', 'Norway': 'Europe', 'Sweden': 'Europe', 'Denmark': 'Europe', 'Greece': 'Europe',
    'Czechia': 'Europe', 'Romania': 'Europe', 'Austria': 'Europe', 'Finland': 'Europe', 'Ireland': 'Europe',
    'Hungary': 'Europe', 'Serbia': 'Europe', 'Croatia': 'Europe', 'Russia': 'Europe',
    'USA': 'North_America', 'Canada': 'North_America', 'Mexico': 'North_America',
    'Turkey': 'MENA', 'Iran': 'MENA', 'Egypt': 'MENA', 'Saudi Arabia': 'MENA', 'Iraq': 'MENA',
    'UAE': 'MENA', 'Algeria': 'MENA', 'Morocco': 'MENA', 'Tunisia': 'MENA', 'Jordan': 'MENA', 'Lebanon': 'MENA',
    'Australia': 'Oceania_Other', 'New Zealand': 'Oceania_Other', 'Brazil': 'Oceania_Other',
    'South Africa': 'Oceania_Other', 'Colombia': 'Oceania_Other', 'Chile': 'Oceania_Other', 'Argentina': 'Oceania_Other',
}

def infer_country(aff_texts):
    joined = ' ; '.join(aff_texts).lower()
    if not joined.strip():
        return 'Unknown'
    # Prefer country appearing in first author's affiliation first, then any author
    for txt in [aff_texts[0].lower(), joined]:
        for country, pat in COUNTRY_PATTERNS:
            if re.search(pat, txt):
                return country
    return 'Unknown'

ISO2_COUNTRY = {
    'CN': 'China', 'HK': 'China', 'MO': 'China', 'TW': 'Taiwan', 'KR': 'South Korea', 'JP': 'Japan',
    'US': 'USA', 'CA': 'Canada', 'MX': 'Mexico', 'IN': 'India', 'MY': 'Malaysia', 'SG': 'Singapore',
    'PK': 'Pakistan', 'VN': 'Vietnam', 'TH': 'Thailand', 'ID': 'Indonesia', 'AU': 'Australia', 'NZ': 'New Zealand',
    'GB': 'UK', 'DE': 'Germany', 'FR': 'France', 'ES': 'Spain', 'IT': 'Italy', 'CH': 'Switzerland',
    'NL': 'Netherlands', 'PT': 'Portugal', 'BE': 'Belgium', 'PL': 'Poland', 'NO': 'Norway', 'SE': 'Sweden',
    'DK': 'Denmark', 'GR': 'Greece', 'CZ': 'Czechia', 'RO': 'Romania', 'AT': 'Austria', 'FI': 'Finland',
    'IE': 'Ireland', 'HU': 'Hungary', 'RS': 'Serbia', 'HR': 'Croatia', 'RU': 'Russia', 'TR': 'Turkey',
    'IR': 'Iran', 'EG': 'Egypt', 'SA': 'Saudi Arabia', 'IQ': 'Iraq', 'AE': 'UAE', 'DZ': 'Algeria',
    'MA': 'Morocco', 'TN': 'Tunisia', 'JO': 'Jordan', 'LB': 'Lebanon', 'BR': 'Brazil', 'ZA': 'South Africa',
    'CO': 'Colombia', 'CL': 'Chile', 'AR': 'Argentina',
}

def fetch_crossref():
    out_path = DATA_DIR / 'crossref_affiliations.json'
    if out_path.is_file():
        prev = json.loads(out_path.read_text(encoding='utf-8'))
        if prev.get('region_counts', {}).get('Unknown', 999) < prev.get('total_bccd_studies', 252):
            print('Using cached valid crossref_affiliations.json')
            return prev

    with (DATA_DIR / 'harmonized.csv').open('r', encoding='utf-8-sig', newline='') as f:
        dois = sorted({r['source_study_id'] for r in csv.DictReader(f) if r['dataset'] == 'BCCD'})

    records = {}
    sess = requests.Session()
    sess.headers.update(HEADERS)
    for i, doi in enumerate(dois):
        if not doi.startswith('10.'):
            records[doi] = dict(doi=doi, status='non_doi', source='none', country='Unknown', region='Unknown', year=None, affiliations=[])
            continue
        url = f'https://api.crossref.org/works/{urllib.parse.quote(doi, safe="")}'
        ctry, src, yr, jrn, affs, status = 'Unknown', 'crossref', None, '', [], 'init'
        try:
            r = sess.get(url, timeout=15)
            if r.status_code == 200:
                status = 'ok'
                msg = r.json().get('message', {})
                for au in msg.get('author', []):
                    for af in au.get('affiliation', []):
                        nm = af.get('name', '').strip()
                        if nm:
                            affs.append(nm)
                for k in ['published-print', 'published-online', 'issued', 'created']:
                    dp = msg.get(k, {}).get('date-parts', [[]])
                    if dp and dp[0]:
                        yr = dp[0][0]; break
                jrn = (msg.get('container-title') or [''])[0]
                ctry = infer_country(affs)
            else:
                status = f'http_{r.status_code}'
        except Exception as e:
            status = f'err:{type(e).__name__}'

        # OpenAlex public DOI fallback when Crossref affiliation is absent
        if ctry == 'Unknown':
            try:
                oa = sess.get(f'https://api.openalex.org/works/https://doi.org/{urllib.parse.quote(doi, safe="")}', timeout=12)
                if oa.status_code == 200:
                    oj = oa.json()
                    if yr is None:
                        yr = oj.get('publication_year')
                    codes = []
                    for auth in oj.get('authorships', []):
                        for cc in auth.get('countries', []):
                            if cc:
                                codes.append(cc)
                        for inst in auth.get('institutions', []):
                            cc = inst.get('country_code')
                            if cc:
                                codes.append(cc)
                    if codes:
                        c0 = codes[0]
                        ctry = ISO2_COUNTRY.get(c0, c0)
                        src = 'openalex_fallback'
                        if status != 'ok':
                            status = 'ok_openalex'
            except Exception:
                pass

        reg = REGION_MAP.get(ctry, 'Unknown')
        records[doi] = dict(doi=doi, status=status, source=src, country=ctry, region=reg, year=yr, journal=jrn, affiliations=affs[:3])
        if (i + 1) % 25 == 0 or i + 1 == len(dois):
            print(f'Crossref/OpenAlex {i+1}/{len(dois)} queried...', flush=True)
        time.sleep(0.03)

    reg_cnt = Counter(v['region'] for v in records.values())
    ctry_cnt = Counter(v['country'] for v in records.values())
    out = dict(
        query_date_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        total_bccd_studies=len(dois),
        region_counts=dict(reg_cnt.most_common()),
        top_countries=dict(ctry_cnt.most_common(20)),
        by_doi=records,
    )
    out_path.write_text(json.dumps(out, indent=2), encoding='utf-8')
    print('Saved crossref_affiliations.json -> regions:', dict(reg_cnt), flush=True)
    return out

def fetch_external_candidates():
    sess = requests.Session()
    sess.headers.update(HEADERS)
    meta_out = {}

    # 1. Mendeley Data public API for candidates
    mendeley_ids = [
        ('mendeley_zrsbhndz9f', 'zrsbhndz9f', 1),
        ('mendeley_pz38ys9pdx', 'pz38ys9pdx', 1),
        ('mendeley_n2xb5fgrhv', 'n2xb5fgrhv', 1),
    ]
    for tag, mid, ver in mendeley_ids:
        url = f'https://data.mendeley.com/public-api/datasets/{mid}?version={ver}'
        try:
            r = sess.get(url, timeout=20)
            if r.status_code == 200:
                j = r.json()
                lic = j.get('license', {}).get('short_name') or j.get('license', {}).get('name')
                files = []
                for fobj in j.get('files', []):
                    fname = fobj.get('filename')
                    fsize = fobj.get('size', 0)
                    furl = fobj.get('content_details', {}).get('download_url')
                    files.append(dict(filename=fname, size=fsize, download_url=furl))
                    if furl and fsize < 25_000_000 and fname.lower().endswith(('.csv', '.xlsx', '.xls', '.zip')):
                        dst = EXT_DIR / f'{tag}__{fname}'
                        if not dst.is_file():
                            fr = sess.get(furl, timeout=45)
                            if fr.status_code == 200:
                                dst.write_bytes(fr.content)
                                print(f'Downloaded {dst.name} ({len(fr.content)} bytes)', flush=True)
                meta_out[tag] = dict(status='ok', name=j.get('name'), doi=j.get('doi', {}).get('id'),
                                     license=lic, files=files)
            else:
                meta_out[tag] = dict(status=f'http_{r.status_code}')
        except Exception as e:
            meta_out[tag] = dict(status=f'err:{e}')

    # 2. Zenodo record 20829915 (Ready-mixed concrete 2026)
    zurl = 'https://zenodo.org/api/records/20829915'
    try:
        r = sess.get(zurl, timeout=20)
        if r.status_code == 200:
            j = r.json()
            md = j.get('metadata', {})
            files = []
            for fobj in j.get('files', []):
                fname = fobj.get('key')
                fsize = fobj.get('size', 0)
                furl = fobj.get('links', {}).get('self')
                files.append(dict(filename=fname, size=fsize, download_url=furl))
                if furl and fsize < 30_000_000 and fname.lower().endswith(('.csv', '.xlsx', '.zip', '.parquet')):
                    dst = EXT_DIR / f'zenodo_20829915__{fname}'
                    if not dst.is_file():
                        fr = sess.get(furl, timeout=60)
                        if fr.status_code == 200:
                            dst.write_bytes(fr.content)
                            print(f'Downloaded {dst.name} ({len(fr.content)} bytes)', flush=True)
            meta_out['zenodo_20829915'] = dict(status='ok', title=md.get('title'), doi=j.get('doi'),
                                               license=md.get('license', {}).get('id'), files=files)
        else:
            meta_out['zenodo_20829915'] = dict(status=f'http_{r.status_code}')
    except Exception as e:
        meta_out['zenodo_20829915'] = dict(status=f'err:{e}')

    (EXT_DIR / 'candidates_metadata.json').write_text(json.dumps(meta_out, indent=2), encoding='utf-8')
    print(json.dumps(meta_out, indent=2), flush=True)

if __name__ == '__main__':
    fetch_crossref()
    fetch_external_candidates()
