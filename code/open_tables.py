from search_literature import *
meta=json.loads((F/'results.json').read_text(encoding='utf8'))['items']
store=F/'OA';store.mkdir(exist_ok=True)
def retrieve(i):
    p=i.get('pmcid');d=i.get('doi','').lower()
    if not p or not d or d in ('10.1038/s41598-025-29233-6','10.3390/app16147017'):return
    f=store/(p+'.txt')
    if f.exists():return
    try:
        u='https://pmc-oa-opendata.s3.amazonaws.com/'+p+'.1/'+p+'.1.xml'
        r=requests.get(u,timeout=14)
        if not r.ok:return
        a,b=xml_to_txt(r.content)
        if not a:return
        f.write_text('\n'.join([p,d,i['title'],i['firstPublicationDate'],hashlib.sha256(r.content).hexdigest(),a])+'\n\n'+'\n\n'.join(b),encoding='utf8')
    except Exception:pass
if __name__=='__main__':
    # Interleave publisher groups
    arr=sorted(meta,key=lambda x:hashlib.sha256(x['id'].encode()).hexdigest())
    with concurrent.futures.ThreadPoolExecutor(8) as ex:
        for j,_ in enumerate(ex.map(retrieve,arr)):
            if j%50==0:print(j,len(list(store.glob('PMC*.txt'))),flush=True)

