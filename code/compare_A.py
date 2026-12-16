"""Run archive-level checks and compare every field, including JSON NaN/Infinity."""
from run_A import *
import math
R=V/'results'
def fields(x,k=''):
    if isinstance(x,dict) and x:
        for a,u in x.items():yield from fields(u,k+'/'+str(a))
    elif isinstance(x,list) and x:
        for a,u in enumerate(x):yield from fields(u,k+'/'+str(a))
    else: yield k,x
def special(x):
    if isinstance(x,float) and not math.isfinite(x):return str(x)
def compare(p):
    a=dict(fields(json.loads(p.read_text(encoding='utf8'))))
    if not (R/p.name).exists():return dict(status='no output',keys=list(a))
    b=dict(fields(json.loads((R/p.name).read_text(encoding='utf8'))))
    keys=sorted(set(a)|set(b))
    delta={};mismatch=[];meta=[]
    for k in keys:
        if k not in a or k not in b:mismatch.append(k);continue
        u=a[k];v=b[k]
        if special(u) or special(v):
            if special(u)!=special(v):mismatch.append(k)
            continue
        flag=k.split('/')[-1] in ('timestamp_utc','runtime_sec','audit_timestamp_utc','generated_utc')
        if type(u) in (int,float) and type(v) in (int,float):
            delta[k]=abs(u-v)
        if u!=v or type(u)!=type(v):
            (meta if flag else mismatch).append(k)
    nan=[[k for k,x in t.items() if special(x)=='nan'] for t in (a,b)]
    return dict(status='input manifest (frozen)' if p.name in inputs else 'regenerated',
        n_keys=len(keys),n_numeric=len(delta),max_abs_diff_incl_runtime=max(delta.values(),default=0),
        max_abs_diff=max((v for k,v in delta.items() if k not in meta),default=0),
        nan_count=[len(t) for t in nan],same_nan_positions=sorted(nan[0])==sorted(nan[1]),
        nan_positions_old_new=nan,other_mismatches=mismatch,clock_mismatches=meta)
inputs=['data_audit.json','external_d4_audit.json']
def scan():
    out={str(x):[] for x in [79.56,149.49,89.91,136.71,64.08,96.46,113.94,107.18,136.12,121.22]}
    for p in sorted((OLD/'results').glob('*.json')):
        if p.name.startswith(('v11_1','audit_v11_1','verify','similarity','cahm_g')):continue
        for k,v in fields(json.loads(p.read_text(encoding='utf8'))):
            if type(v) in (int,float) and f'{v:.2f}' in out:out[f'{v:.2f}'].append([p.name,k,v])
    (R/'a_f2.json').write_text(json.dumps(out,indent=2))
    print({k:len(v) for k,v in out.items()})
if __name__=='__main__':
    scan()
    if '--audit' in sys.argv:
        for f in inputs:shutil.copy2(OLD/'results'/f,R/f)
        seq('summarize','audit_v11.py','audit_v11_1')
        # use frozen manuscript only as input, never as current deliverable
        for n in ('manuscript','highlights'):
            shutil.copy2(OLD/'paper'/(n+'_v11.md'),V/'paper'/(n+'_v11.md'))
        try:seq('verify_text','similarity')
        finally:
            for n in ('manuscript','highlights'):
                (V/'paper'/(n+'_v11.md')).replace(L/(n+'_v11.md'))
    out={p.name:compare(p) for p in sorted((OLD/'results').glob('*.json'))}
    for k,v in out.items():
        if 'n_keys' in v:print(k,v['max_abs_diff'],v['other_mismatches'][:3])
    (R/'a_comparison.json').write_text(json.dumps(out,indent=2))

