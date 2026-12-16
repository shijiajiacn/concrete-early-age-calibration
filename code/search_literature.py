"""Retrieve open full-text JATS through Europe PMC only after D1. Save table extracts for local double reading."""
from pathlib import Path
import re,json,requests,concurrent.futures,datetime as dt,sys,time,hashlib,threading
from lxml import etree as ET
V=Path(__file__).resolve().parents[1]
assert (V/'STATUS_D1.md').exists()
D=V/'data'; F=D/'literature';F.mkdir(exist_ok=True)
api='https://www.ebi.ac.uk/europepmc/webservices/rest/'
def now():return dt.datetime.now(dt.timezone.utc).isoformat()
def get(url,**kwargs):
    for k in range(3):
        try:
            r=requests.get(url,timeout=25,**kwargs)
            if r.status_code in [403,401,404]:return b''
            r.raise_for_status()
            return r.content
        except Exception:time.sleep(1+k)
    return b''
def search():
    q='(TITLE:concrete AND (ABSTRACT:"compressive strength" OR TITLE:"compressive strength")) AND FIRST_PDATE:[2025-08-01 TO 2026-12-14] AND OPEN_ACCESS:Y AND IN_EPMC:Y'
    recs=[];cur='*'
    for _ in range(8):
        data=get(api+'search',params=dict(query=q,format='json',pageSize=500,cursorMark=cur))
        if not data:break
        r=json.loads(data)
        recs+=r['resultList']['result']
        cur=r.get('nextCursorMark')
        if not cur or len(recs)>=int(r['hitCount']):break
    (F/'results.json').write_text(json.dumps(dict(search=q,at=now(),items=recs),indent=1),encoding='utf8')
    print(len(recs))
def txt(a):return ' '.join(''.join(a.itertext()).split()) if a is not None else ''
def xml_to_txt(xml):
    root=ET.fromstring(xml,ET.XMLParser(resolve_entities=False,no_network=True))
    license=txt(root.find('.//license'))
    blocks=[]
    for t in root.findall('.//table-wrap'):
        lines=[txt(t.find('label'))+' '+txt(t.find('caption'))]
        for tr in t.iter('tr'):
            lines.append(' | '.join(txt(c) for c in tr))
        lines.append(txt(t.find('table-wrap-foot')))
        blocks.append('\n'.join(lines))
    return license,blocks
def fetch(item):
    pmc=item.get('pmcid'); doi=item.get('doi','').lower()
    if not pmc or not doi:return
    if doi in ['10.1038/s41598-025-29233-6','10.3390/app16147017','10.1016/j.conbuildmat.2026.147273']:return
    file=F/(pmc+'.txt')
    if file.exists():return
    xml=get(api+pmc+'/fullTextXML')
    if not xml:return
    try: lic,blocks=xml_to_txt(xml)
    except Exception:return
    head=[pmc,doi,item['title'],item.get('firstPublicationDate',''),hashlib.sha256(xml).hexdigest(),lic]
    file.write_text('\n'.join(head)+'\n\n'+'\n\n'.join(blocks),encoding='utf8')
def shortlist():
    L=[]
    for f in sorted(F.glob('PMC*.txt')):
        z=f.read_text(encoding='utf8').split('\n\n')
        text='\n'.join(z[1:]).lower()
        if not z[1:]:continue
        def score(t):
            return 3*bool(re.search(r'compress|strength|mpa|fcu',t))+2*bool(re.search(r'\b7\s*[-– ]?(?:d|days|D|day)?\b',t))+2*bool(re.search(r'\b28\s*[-– ]?(?:d|days|D|day)?\b',t))+bool(re.search(r'7\s*[-– ]?(?:day|d\b)',t))+bool(re.search(r'28\s*[-– ]?(?:day|d\b)',t))
        def mix(t):return sum(bool(re.search(s,t)) for s in ['cement|opc|binder','sand|fine agg|fa ','water|w/b','coarse|gravel|stone|ca ','mix|proportion|design'])
        ss=max(score(t.lower()) for t in z[1:])
        mm=max(mix(t.lower()) for t in z[1:])
        L.append((ss+mm,ss,mm,f.stem,z[0].splitlines()[1]))
    (F/'ranking.tsv').write_text('\n'.join('\t'.join(map(str,row)) for row in sorted(L,reverse=True)),encoding='utf8')
    print('full',len(L),'high',sum(m>=11 for m,*_ in L))
if __name__=='__main__':
    if 'search' in sys.argv:search()
    if 'fetch' in sys.argv:
        recs=json.loads((F/'results.json').read_text(encoding='utf8'))['items']
        with concurrent.futures.ThreadPoolExecutor(4) as ex:list(ex.map(fetch,recs))
    shortlist()

