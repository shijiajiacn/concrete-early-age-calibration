from search_literature import *
base=V/'data/literature/extra';base.mkdir(exist_ok=True)
def find(jid):
    cache=base/(jid+'.json')
    if not cache.exists():
        u=f'https://api.crossref.org/journals/{jid}/works?query.title=concrete&filter=from-pub-date:2025-08-01,until-pub-date:2026-12-14&rows=1000&select=DOI,title,published,author'
        z=get(u)
        if not z:return []
        cache.write_bytes(z)
    return json.loads(cache.read_text(encoding='utf8'))['message']['items']
J={'2075-5309':'buildings','2076-3417':'applsci','2071-1050':'sustainability','1996-1944':'materials'}
def cand():
    for jid,j in J.items():
        for it in find(jid):
            title=it['title'][0].lower();doi=it['DOI'].lower()
            if not re.search(r'concret',title) or not re.search(r'strength|mixture|performance|waste|replacement|mechanical|ash|cement|powder|sand|admixture|slag',title):continue
            if re.search(r'beam|bridge|pavement|column|steel tube|geopol|bond |soil|asphalt|review|alkali.activated|machine learning|shear|seismic|slab|beam|pavement|piles|damage|finite.element|numerical|impact loading|deep learning|high temp|fire|corrosion|confined|creep|masonry|reinforced concrete |reinforcement|tunnel|punching|walls|concrete-filled|flexural behavi|reliability|cracking| prediction|axial|prestres',title):continue
            if doi in ['10.3390/app16147017']:continue
            m=re.fullmatch('10.3390/[a-z]+([0-9]{2})[0-9]{2}([0-9]+)',doi)
            if not m:continue
            id=f'{j}-{m[1]}-{int(m[2]):05d}'
            u=f'https://mdpi-res.com/d_attachment/{j}/{id}/article_deploy/{id}.xml'
            yield doi,title,u
def download(x):
    doi,title,u=x
    p=base/(doi.split('/')[1]+'.txt')
    if p.exists():return
    try:
        r=requests.get(u,timeout=12)
        if not r.ok or doi not in r.content[:11000].decode('utf8',errors='ignore').lower():return
        lic,bs=xml_to_txt(r.content)
        if not lic:return
        p.write_text('\n'.join([doi,title,u,hashlib.sha256(r.content).hexdigest()])+'\n\n'+'\n\n'.join(bs),encoding='utf8')
    except Exception:pass
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(4) as ex:list(ex.map(find,J))
    pool=list(cand());pool.sort(key=lambda a:('strength' not in a[1] and 'mechanical' not in a[1],hashlib.sha256(a[0].encode()).hexdigest()))
    print(len(pool),flush=True)
    (base/'screen.json').write_text(json.dumps(pool))
    with concurrent.futures.ThreadPoolExecutor(5) as ex:
        for i,_ in enumerate(ex.map(download,pool)):
            if i%40==0:print(i,len(list(base.glob('*.txt'))),flush=True)

