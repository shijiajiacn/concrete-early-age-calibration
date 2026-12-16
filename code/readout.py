"""Descriptive algebra on archived scores. No predictor calls or new hypothesis tests."""
from pathlib import Path
import numpy as np, json, csv
V=Path(__file__).resolve().parents[1];R=V/'results'
read=lambda n:json.loads((R/(n+'.json')).read_text(encoding='utf8'))
d=read('d_confirmatory');st=d['studies']
c=read('c_bccd')['paired_population']['studies']
h={r['doi']:r for r in csv.DictReader((V/'data/holdout_inventory.csv').open(encoding='utf8')) if r['decision']=='include'}
avg=lambda a:float(np.mean(list(a)))
def stats(c):
    a=np.array(list(c.values()))
    m,b,u,v,l=a.T
    first=[next((k for k in range(1,int(mm)-2) if H+W/k<0),None) for mm,H,W in zip(m,u,v)]
    assert min(v)>-1e-9
    kinds=np.select([u>=0,u+v/(m-3)>=0,u+v/3>=0],[3,2,1],0)
    names=['by_three','later','limited','nonnegative']
    return dict(n=len(c),freq_1=int(sum(u+v<0)),B0=avg(b),linear=avg(l),A=avg(u),V=avg(v),penalty3=avg(v)/3,B1b3=avg(b+u+v/3),best_feasible=avg(b+u+v/(m-3)),n_better_max=int(sum(kinds<2)),n_fail=int(sum(kinds!=0)),**{n:int(sum(kinds==i)) for i,n in enumerate(names)},rows={s:dict(m=int(z[0]),A=z[2],V=z[3],cost=z[3]/3,first=first[j],kind=names[kinds[j]]) for j,(s,z) in enumerate(c.items())})
# The empirical B0 is a Monte Carlo average for two larger studies. Recover the full finite-list B0 from the archived analytical score.
def base_analytic(r):return r['analytical_mse']['B1b']-r['H_minus_2q']-r['V']/3
dco={s:[r['n_mixes'],base_analytic(r),r['H_minus_2q'],r['V'],r['analytical_mse']['linear']] for s,r in st.items()}
out=dict(BCCD=stats(c),D=stats(dco),total_draws=sum(r['n_draws'] for r in st.values()),enumerated=sum(r['enumerated'] for r in st.values()),sampled=sum(not r['enumerated'] for r in st.values()),groups={})
auth=[s for s in st if h[s]['first_author'].startswith('Ahmad')]
assert len(auth)==3
methods=list(d['mse'])
for name,cols in [('all',[[s] for s in st]),('journal',[[s] for s in st if h[s]['batch']!='data']),('repository',[[s] for s in st if h[s]['batch']=='data']),('author',[[s] for s in st if s not in auth]+[auth])]:
    block={f:{m:avg(avg(st[s][f][m] for s in group) for group in cols) for m in methods} for f in ('mse','gain_scale','gain_orth')}
    block.update(n=len(cols),delta0=block['mse']['linear']-block['mse']['B0'],delta1=block['mse']['linear']-block['mse']['B1b'])
    out['groups'][name]=block
out['influence']={}
for ref in ('B0','B1b'):
    x=np.array([s['mse']['linear']-s['mse'][ref] for s in st.values()])
    leave=(x.sum()-x)/(len(x)-1)
    out['influence'][ref]=dict(loo_min=float(min(leave)),loo_max=float(max(leave)),median=float(np.median(x)),worst=float(max(x)),best=float(min(x)),pct_reduction=-d['endpoints'][ref]['relative_pct'])
out['mse_enum_gap']={m:avg(r['analytical_mse'][m] for r in st.values())-d['mse'][m] for m in ('B1b','linear')}
out['sample_gaps']={s:dict(analytic_B0=base_analytic(r),sample_B0=r['mse']['B0'],gap=base_analytic(r)-r['mse']['B0']) for s,r in st.items() if not r['enumerated']}
assert abs(out['D']['B1b3']-avg(r['analytical_mse']['B1b'] for r in st.values()))<1e-9
(R/'readout.json').write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf8')
for n in ['BCCD','D']:print(n,str(out[n]).split("'rows'")[0])
for n,w in out['groups'].items():print(n,w['delta0'],w['delta1'])
print(out['influence'],out['mse_enum_gap'])
