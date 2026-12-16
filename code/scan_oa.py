from pathlib import Path
import re,sys
F=Path(__file__).resolve().parents[1]/'data/literature'
def select():
    files={f.stem:f for d in [F,F/'OA'] for f in d.glob('PMC*.txt')}
    for k,f in sorted(files.items()):
        text=f.read_text(encoding='utf8')
        if '10.3390/' in text.splitlines()[1] or '10.1016/' in text.splitlines()[1]:continue
        pieces=re.split(r'\n\n+',text)
        def sc(b):
            t=b.lower()
            if not (re.search(r'\b0?7\s*[-– ]?(days?|d\b)|\b0?7\b',t) and re.search(r'\b28\s*[-– ]?(days?|d\b)|\b28\b',t)):return 0
            return 3*bool(re.search(r'strength|compress|mpa|n/mm|cubic|fcu',t))+2*bool(re.search(r'7\s*[-– ]?(days?|d\b)',t))+bool(re.search(r'28\s*[-– ]?(days?|d\b)',t))+2*bool(re.search(r'7\s*[-– ]?(days?|d\b)|\b7\b',t[:250]) and re.search(r'\b28',t[:250]))+bool(t.count('\n')>=6)
        def mc(b):
            t=b.lower()
            return sum(bool(re.search(a,t)) for a in ['cement|opc|binder','sand|fine ag|fa ','water|w/b','coarse|gravel|stone|ca ','mix|proportion|design'])
        if len(pieces)<2:continue
        u=max(pieces[1:],key=sc); v=max(pieces[1:],key=mc)
        yield k,f,text,sc(u),mc(v),u,v
if __name__=='__main__':
    for k,f,t,ss,mm,u,v in select():
        if len(sys.argv)==1 and ss>=4 and mm>=2:print(k[3:],ss,mm, t.splitlines()[2][:40],u[:100].replace('\n',' '))
        if k[3:] in sys.argv[1:]:
            print('\n',k,*t.splitlines()[1:4])
            for b in t.split('\n\n')[1:]:
                if b==u or b==v:print(b[:2200])
                elif b.strip():print(b[:80].splitlines()[0])

