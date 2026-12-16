"""Stage A. Copy scripts, redirect only paths and run originals in a fresh tree."""
from pathlib import Path
import sys,os,hashlib,subprocess,shutil,datetime as dt,time,re,difflib,json
from concurrent.futures import ThreadPoolExecutor
V=Path(__file__).resolve().parents[1]; OLD=V.parent/'v11_crossage'; L=V/'logs'
def now(): return dt.datetime.now(dt.timezone.utc).isoformat()
def prepare():
    assert not list((V/'results').glob('*.pkl'))
    manifest={p.relative_to(OLD).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OLD.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}
    (L/'v11_inputs.sha256.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    for f in [*OLD.glob('PREREG*'),*OLD.glob('data/*.csv'),*OLD.glob('data/*.json')]:
        shutil.copy2(f,V/f.relative_to(OLD))
    dif=[]
    def repl(m):
        tail=m[1].replace('\\','/').strip('/').split('/')
        if '.gemini' in tail: return "(Path(__file__).resolve().parents[1] / 'data' / 'work_inputs')"
        a=next(i for i,x in enumerate(tail) if x.startswith('混凝土论文'))
        b=tail[a:]
        if b[0]=='混凝土论文2':
            b=b[1:];i=2
            if b and b[0]=='v11_crossage': b=b[1:];i=1
        else:i=3
        return f"(Path(__file__).resolve().parents[{i}]"+''.join(" / "+repr(x) for x in b)+")"
    for p in sorted((OLD/'code').glob('*.py')):
        s=p.read_bytes().decode('utf8')
        t=re.sub(r"Path\(r'[cC]:[\\/]Users[\\/](.*?)'\)",repl,s)
        t=t.replace("WS_ROOT / 'v11_crossage'","WS_ROOT / 'v11_2'")
        t=re.sub(r"Path\(r'[A-Za-z]:[^']*/Pandoc/pandoc\.exe'\)","Path(__file__).resolve().parent / 'pandoc.exe'",t)
        (V/'code_repro'/p.name).write_bytes(t.encode())
        dif.extend(difflib.unified_diff(s.splitlines(keepends=True),t.splitlines(keepends=True),'code/'+p.name,'code_repro/'+p.name,n=1))
    (L/'paths_only.diff').write_bytes(''.join(dif).encode())
    import importlib.metadata as md
    (L/'versions.txt').write_text(sys.version+'\n'+'\n'.join(sorted(f"{p.name}=={p.version}" for p in md.distributions())),encoding='utf8')
def run(name):
    p=next((V/'code_repro').glob(name if name.endswith('.py') else name+'*.py'))
    t=time.time();st=now()
    with (L/(p.stem+'.txt')).open('w',encoding='utf8') as fp:
        c=subprocess.run([sys.executable,'-u',str(p)],cwd=V,stdout=fp,stderr=subprocess.STDOUT).returncode
    with (L/'timing.jsonl').open('a') as f:f.write(json.dumps(dict(script=p.name,start=st,end=now(),seconds=time.time()-t,rc=c))+'\n')
    print(p.name,c,flush=True)
    if c: raise RuntimeError(p.name)
def seq(*names):
    for n in names:run(n)
if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    if len(sys.argv)>1:seq(*sys.argv[1:])
    else:
        prepare()
        with ThreadPoolExecutor(4) as pool:
            a=pool.submit(seq,'exp_e0','exp_e7')
            seq('build_outer','build_cahm')
            b=pool.submit(seq,'exp_e2')
            c=pool.submit(seq,'exp_e3','exp_e1')
            b.result()
            d=pool.submit(seq,'exp_v11_1_e3')
            e=pool.submit(seq,'exp_e4')
            seq('exp_v11_1_e2','exp_e6')
            for f in (a,c,d,e):f.result()


