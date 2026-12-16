"""Reconcile machine-readable source tables with paginated originals."""
import re,csv,json
from pathlib import Path
from statistics import mean
D=Path(__file__).resolve().parents[1]/'data'
F=D/'literature'
batch=json.loads((F/'results.json').read_text(encoding='utf8'))['items']
extra=json.loads((F/'extra/screen.json').read_text(encoding='utf8'))
cross={o['DOI'].lower():o for f in (F/'extra').glob('2*.json') for o in json.loads(f.read_text(encoding='utf8'))['message']['items']}
def xml(k,t):
    f=F/'OA/PMC13272776.txt' if k=='plastic' else F/'extra'/(k+'.txt')
    b=next(s for s in re.split(r'\n\n+',f.read_text(encoding='utf8')) if s.startswith('Table '+str(t)+' '))
    return [[v.strip() for v in l.split('|')] for l in b.splitlines()[1:]]
def pdf(k,page):
    p=(D/'primary'/(k+'.txt')).read_text(encoding='utf8').split('\f')[page-1]
    return [l.split() for l in p.splitlines() if l.strip()]
def meta(k):
    if k=='plastic':
        o=next(r for r in batch if r.get('pmcid')=='PMC13272776')
        return [o['doi'],o['firstPublicationDate'],o['authorString'],o['title'],'Scientific Reports','https://pmc.ncbi.nlm.nih.gov/articles/PMC13272776/']
    doi='10.3390/'+k
    o=cross[doi];date='%04d-%02d-%02d'%tuple(o['published']['date-parts'][0])
    return [doi,date,', '.join(a['family']+' '+''.join(x[0] for x in a.get('given','').split()) for a in o['author']),o['title'][0],'Sustainability' if k.startswith('su') else 'Buildings','https://doi.org/'+doi]
def rows(proof=False):
    out=[]
    def add(t,p,m,c,w,ca,fa,y,z,n,sp=0,sf=0,ob=0):
        out.append(meta(k)+[t,p,m]+list(map(float,[c,0,0,sf,0,0,w,sp,ca,fa,ob,7,y,28,z]))+[n])
    k='plastic'
    for a in (pdf(k,4) if proof else xml(k,1)):
        if len(a)<6 or not a[-6].startswith(('MC','MF')) or a[-6]=='MC15PW':continue
        m,c,w,ca,fa,x=a[-6:]
        b=next(l for l in (pdf(k,5) if proof else xml(k,2)) if l[0]==m)
        add('Tables 1 and 2','4,5',m,c,w,float(ca)+(float(x) if m.startswith('MC') else 0),float(fa)+(float(x) if m.startswith('MF') else 0),b[3],b[5],'PW kg/m3='+x+' added to replaced fraction (MC coarse, MF fine). MC15PW excluded for conflicting strengths.')
    k='su18115676'
    for a in (pdf(k,5) if proof else xml(k,2)):
        if not re.fullmatch('F[0-9]+',a[0]):continue
        m=a[0]; b=next(l for l in (pdf(k,14) if proof else xml(k,8)) if l[0]==m)
        add('Tables 2 and 8','5,14',m,a[4],a[2],a[5],a[6],b[1],b[2],'Second group. Same CO2 and air curing throughout. Ferro-Rock replaces cement. Water 1 kg/L.',ob=a[3])
    k='su18147445'
    for a in (pdf(k,5) if proof else xml(k,2)):
        m=a[0]
        if m not in ('R','R4','R5','R6','R9','R10','R11','R13','R15'):continue
        targets=['R6','R7','R8'] if m=='R6' else [m]
        b=[l for l in (pdf(k,7) if proof else xml(k,3)) if l[0] in targets]
        assert len(b)==len(targets)
        ob=600-float(a[1]) if proof else sum(float(a[i]) for i in (8,10,12))
        add('Tables 2 and 3','5,7','+'.join(targets),a[1],a[5],a[4],a[3],mean(float(l[5]) for l in b),mean(float(l[6]) for l in b),'Nano replacements NC, NS, NCel in kg/m3: '+', '.join(a[8::2])+'. Center repetitions pooled.',a[6],a[2],ob)
    k='buildings16081576'
    if proof:
        a=[l[-6:] for l in pdf(k,8) if l[0] in ('0/4','4/16','16/31.5','CEM','Water','1.20') and len(l)>=6 and re.match(r'^\d',l[-6])][:11]
    else:a=[l[1:] for l in xml(k,2)[2:13]]
    for j,m in enumerate('NA1 NA2 MRA1 MRA2 MRA3 RCA'.split()):
        b=next(l for l in (pdf(k,9) if proof else xml(k,3)) if l[0]==m)
        u=[float(x[j]) for x in a]
        add('Tables 2 and 3','8,9',m,u[7]+u[8],u[9],sum(u[i] for i in [1,2,4,5,6]),u[0]+u[3],b[3],b[5],'CEM II as supplied. Water is total batched water. Narrative split of MRA3 conflicts with absorption column but both give 272 total. Fine is 0/4 mm.',u[10])
    k='su18115435'
    if proof:
        a=[l[-16:] for l in pdf(k,12) if l[0] in ['Cement,','Water','River','Bottom','CA,','Admixture'] and len(l)>=16]
        ys=[float(l[1]) for p in (16,17,18) for l in pdf(k,p) if l[0] in ('7','28') and l[2]=='±']
        assert len(ys)==32
    else:a=[xml(k,5)[i][1:] for i in (2,3,5,6,7,8,9)]
    for j,m in enumerate(xml(k,5)[1][1:]):
        if m.startswith(('BAC-AB','BAC-KT')):continue
        u=[0 if x[j]=='–' else float(x[j]) for x in a]
        t=6 if not j else 7+(j-1)//5
        if proof:y,z=ys[2*j:2*j+2]
        else:
            tab=xml(k,t);idx=next(i for i,l in enumerate(tab) if l[0]==m)
            y,z=[float(tab[idx+i][-3].split()[0]) for i in (1,2)]
        add('Tables 5 and '+str(t),'12,'+str(min(t+10,18)),m,u[0],u[1],u[4]+u[5],u[2]+u[3],y,z,'Sand plus bottom ash. PCE identified p. 5. AB and KT share rounded keys and are excluded.',u[6])
    return out
def save(name,head,rs):
    with (D/name).open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f);w.writerow(head);w.writerows(rs)
if __name__=='__main__':
    assert not (D.parent/'logs/d_start.json').exists()
    head=next(csv.reader((D/'extract_mdpi.csv').open(encoding='utf-8-sig')))
    a=rows();b=rows(True)
    assert len(a)==len(b)==42,(len(a),len(b))
    for x,y in zip(a,b):
        assert x[:9]==y[:9] and max(abs(v-w) for v,w in zip(x[9:-1],y[9:-1]))<1e-8,(x,y)
    save('extract_primary.csv',head,a);save('verify_primary.csv',head,b)
    print('XML vs paginated original',len(b))
