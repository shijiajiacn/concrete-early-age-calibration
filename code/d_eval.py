"""One-pass evaluation of the locked D protocol. No model fitting or model selection."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from transfer import *
from itertools import combinations
from collections import defaultdict
import csv,math,json,pickle,hashlib
D=V/'data'
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as fp:return list(csv.DictReader(fp))
def key(r,how=10):
    return tuple(int(round(float(r[k] or 0))) for k in cc.MIX10_COLS if how==10 or k not in ('limestone_powder','calcined_clay','silica_fume'))
def catalogue():
    old=sum((read(D/k) for k in ['harmonized.csv','ext_gxrb.csv','ext_usdot.csv']),[])
    a=json.loads((D/'raw_exclusions.json').read_text())
    kk={how:{key(r,how) for r in old} for how in (7,10)}
    for row in a['keys']:
        kk[10].add(tuple(row));kk[7].add(tuple(row[:3]+row[6:]))
    return kk,set(a['studies'])|{r['source_study_id'].casefold() for r in old}
def validate(rows):
    keys,stud=catalogue()
    sets={k:defaultdict(set) for k in keys}
    vals=defaultdict(set)
    for r in rows:
        s=r['source_study_id']
        assert s.casefold() not in stud and s==r['doi'] and r['table'] and r['page']
        assert all(math.isfinite(float(r[c])) for c in cc.COMMON_FEATURES_EXT)
        assert 0<float(r['strength_MPa']) and float(r['cement'])>0
        for h in sets:
            a=key(r,h);assert a not in keys[h]
            sets[h][a].add(s)
        t=float(r['age_days'])
        assert 6<=t<=8 or 25<=t<=31
        vals[s,r['mix_id']].add('E' if t<20 else 'T')
    assert all(len(v)==2 for v in vals.values()) and 2*len(vals)==len(rows)
    for h,ss in sets.items():
        assert all(len(x)==1 for x in ss.values()) and len(ss)==len(vals)
    return dict(old_intersection_7=0,old_intersection_10=0,n_pairs=len(vals),n_rows=len(rows),n_studies=len(set(s for s,i in vals)))
def eval_one(s,rows,model):
    rows=sorted(rows,key=lambda r:(float(r['age_days'])>20,r['mix_id']))
    X=np.array([[float(r[k]) for k in cc.COMMON_FEATURES_EXT] for r in rows])
    y=np.array([float(r['strength_MPa']) for r in rows])
    age=X[:,cc.COMMON_FEATURES_EXT.index('age_days')]
    n=len(rows)//2
    assert n>=6 and all(rows[i]['mix_id']==rows[n+i]['mix_id'] for i in range(n))
    f=model['base'].predict(X)
    X28=X.copy()
    X28[:,cc.COMMON_FEATURES_EXT.index('age_days')]=28.
    X28[:,cc.COMMON_FEATURES_EXT.index('log_age')]=np.log(28.)
    f28=model['base'].predict(X28)
    Z=cc.impute_scale(model['Xref'],X[:,model['ix']])[1]
    pars=model['pars'];b=model['transfer']['b']
    z=design(y[:n],f[:n],f28[:n],age[:n])
    r=np.log(np.maximum(y,.5))-np.log(np.maximum(f,.5))
    rng=cc.rng_for('D|'+s)
    full=math.comb(n,3)<=2000
    draws=combinations(range(n),3) if full else (rng.choice(n,3,replace=False) for _ in range(2000))
    losses=defaultdict(list);wg=[];mineig=1e5
    for name in ('CAHM_G','CAHM_L','L_mix'):
        p=pars[name]
        K=cc.cahm_kernel_matrix(Z,age,Z,age,p)
        K[np.diag_indices(len(y))]+=np.array(p['sig2'])[cc.age_nugget_group(age)]
        mineig=min(mineig,float(np.linalg.eigvalsh(K)[0]))
    assert mineig>0
    for C in draws:
        C=np.array(C);T=n+np.setdiff1d(np.arange(n),C)
        assert not set(C)&set(T-n) and len(T)>=3
        F=f[T];Y=y[T];cal=z[C].mean(0)
        pred=dict(B0=F,B1b=F*(1+cal[1]),B1c=F*np.mean(y[C]/cc.beta_aci209(age[C])/np.maximum(f28[C],.5)),
                  linear=update(F,cal,b),scalar=F*(1+cal[1]*model['transfer']['scalar']))
        pred['B2_add']=F+cc.predict_b2_scalar(y[C]-f[C],pars['B2_add'])[0]
        def logmean(m,v):return np.exp(np.log(np.maximum(F,.5))+m+.5*np.clip(v,1e-8,.5))
        pred['B2_log']=logmean(*cc.predict_b2_scalar(r[C],pars['B2_log']))
        arg=(Z[C],age[C],r[C],Z[T],age[T])
        pred['B3']=logmean(*cc.icm_predict(*arg,pars['B3']))
        bm=cc.cahm_bma_predict(*arg,pars['CAHM_G'],pars['CAHM_L'])
        pred['CAHM_G']=logmean(bm['m_G'],bm['v_G'])
        pred['CAHM_L']=logmean(bm['m_L'],bm['v_L'])
        wg.append(bm['w_G'])
        pred['CAHM_BMA']=wg[-1]*pred['CAHM_G']+(1-wg[-1])*pred['CAHM_L']
        pred['half']=(pred['CAHM_L']+pred['CAHM_G'])/2
        pred['L_mix']=logmean(*cc.cahm_predict_with_lml(*arg,pars['L_mix'])[:2])
        for k,p in pred.items():losses[k].append(projection(Y,F,p))
    out={k:{m:float(np.mean(u,0)[i]) for m,u in losses.items()} for i,k in enumerate(('mse','gain_scale','gain_orth'))}
    M=moments(z,f[n:],y[n:])
    check={m:score(M,coef,3) for m,coef in [('linear',np.asarray(b)),('B1b',np.array([0.,1.,0.]))]}
    if full:assert max(abs(v-out['mse'][m]) for m,v in check.items())<1e-7
    out.update(n_mixes=n,n_draws=len(wg),enumerated=full,mean_w_G=float(np.mean(wg)),min_eigen=mineig,
               analytical_mse=check,H_minus_2q=float(M[2][1,1]-2*M[1][1]),V=float(M[3][1,1]))
    return out
def aggregate(st,chosen):
    n=len(st)
    if not n:return dict(status='no eligible studies',studies={})
    mse={m:float(np.mean([a['mse'][m] for a in st.values()])) for m in next(iter(st.values()))['mse']}
    end={}
    if n>=15:boot=cc.rng_for('D-study-bootstrap').integers(n,size=(10000,n))
    for m in ('B0','B1b'):
        d=np.array([a['mse'][chosen]-a['mse'][m] for a in st.values()])
        e=dict(delta=float(d.mean()),better=int(sum(d<0)),relative_pct=float(100*d.mean()/mse[m]))
        if n>=15:
            draws=d[boot].mean(1)
            e.update(ci95=np.quantile(draws,[.025,.975]).tolist(),
                     p_raw=float((1+sum(np.abs(draws-d.mean())>=abs(d.mean())))/10001))
        end[m]=e
    if n>=15:
        for e,p in zip(end.values(),cc.holm_adjust([x['p_raw'] for x in end.values()])):
            e.update(p_holm=float(p),superior=bool(p<.05 and e['ci95'][1]<0))
    return dict(status='confirmatory' if n>=15 else 'descriptive',recommended=chosen,mse=mse,endpoints=end,studies=st)
def run():
    assert os.environ.get('PYTHONHASHSEED')=='0'
    path=R/'d_confirmatory.json'
    assert not path.exists() and not (V/'logs/d_start.json').exists()
    sha=cc.sha256_file(V/'PREREG_v11_2.md')
    assert sha==(V/'PREREG_v11_2.sha256').read_text().split()[0]
    protocol=(V/'PREREG_v11_2.md').read_text(encoding='utf8')
    lockpath=D/'frozen_manifest.json'
    assert cc.sha256_file(lockpath) in protocol
    lock=json.loads(lockpath.read_text(encoding='utf8'))
    assert all(cc.sha256_file(V/k)==v for k,v in lock['files'].items())
    rows=read(D/'holdout.csv');valid=validate(rows)
    qc=json.loads((R/'d_qc.json').read_text(encoding='utf8'))
    assert qc['holdout_sha256']==cc.sha256_file(D/'holdout.csv')
    assert qc['finished']<cc.utc_now() and qc['unresolved']==0
    model=pickle.loads((D/'models_bccd.pkl').read_bytes())
    meta=dict(started=cc.utc_now(),prereg_sha256=sha,holdout_sha256=qc['holdout_sha256'],**valid)
    (V/'logs/d_start.json').write_text(json.dumps(meta,indent=2))
    st={s:eval_one(s,[r for r in rows if r['source_study_id']==s],model) for s in sorted(set(r['source_study_id'] for r in rows))}
    out=aggregate(st,lock['chosen'])
    with path.open('x',encoding='utf8') as f:json.dump(dict(**meta,finished=cc.utc_now(),**out),f,indent=2,allow_nan=False)
    (V/'logs/d_result.sha256').write_text(cc.sha256_file(path))
if __name__=='__main__':run()

