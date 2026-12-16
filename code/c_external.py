"""Post-hoc E4 and E4b. Fixed source/target partitions and nested calibration draws.
External: 200 draws (20 x 5 x 2) with a 100-draw sensitivity. Structural:
100 per eligible target study, with a 10-draw replication against historical E4b.
The axes of the resampling grid are NOT independent source fits or laboratories.
No historical files are written. All response-based projections are diagnostics.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import argparse, json, os, sys
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code_repro'))
import numpy as np
import cahm_core as cc
from exp_v11_1_e3_e4_e4b import dominant_scm_class

BASE=['B0','B1b','B1c','B2_add','B2_log','B3','CAHM_G','CAHM_L','CAHM_BMA','half']
KS=(1,2,3,5,10)
def read(name):
    return json.loads((cc.RES_DIR/name).read_text(encoding='utf8'))

def write(name,obj):
    (cc.RES_DIR/name).write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')

def train(d,mask,ext,key):
    suf='com' if ext else 'all'
    X,y,age,g=[d[c][mask] for c in ('X_'+suf,'y','age','g')]
    ix=d['mix_idx_'+suf]
    oof=cc.compute_inner_oof(X,y,g,family='HGB',seed=42 if ext else 7770,n_splits=5,key=key)
    log_r=np.log(np.maximum(y,.5))-np.log(np.maximum(oof,.5))
    Z,_=cc.impute_scale(X[:,ix],X[:,ix])
    L=cc.fit_cahm_reml(Z,age,log_r,g,use_rate_b=True,use_local_h=True,use_age_decay_h=True)
    G=cc.fit_cahm_reml(Z,age,log_r,g,use_rate_b=True,use_local_h=False,use_age_decay_h=False)
    icm=cc.fit_icm_gp_reml(Z,age,log_r,g,rank=2)
    b2l={w:cc.fit_bivariate_reml_exact(log_r,age,g,cc.AGE_WINDOWS[w]) for w in ['3d','7d']}
    b2a={w:cc.fit_bivariate_reml_exact(y-oof,age,g,cc.AGE_WINDOWS[w]) for w in ['3d','7d']}
    _,model=cc.fit_predict_base(X,y,X[:2],family='HGB',seed=42 if ext else 777)
    eig={name:p['min_eig_train_blocks'] for name,p in [('CAHM_L',L),('CAHM_G',G),('B3',icm)]}
    eig.update({n+'_'+w:item['min_eig_sigma'] for n,p in [('B2_add',b2a),('B2_log',b2l)] for w,item in p.items()})
    assert min(eig.values())>0
    return dict(model=model,src=X[:,ix],ix=ix,L=L,G=G,B3=icm,B2_log=b2l,B2_add=b2a,
                features=cc.COMMON_FEATURES_EXT if ext else cc.BCCD_FEATURES_ALL,eigenvalues=eig)

def target(t,X,y,a,mix):
    X28=X.copy()
    X28[:,t['features'].index('age_days')]=28.
    X28[:,t['features'].index('log_age')]=np.log(28.)
    _,Z=cc.impute_scale(t['src'],X[:,t['ix']])
    f=t['model'].predict(X)
    f28=t['model'].predict(X28)
    logf=np.log(np.maximum(f,.5))
    return dict(f=f,f28=f28,logf=logf,age=a,y=y,mix=mix,Z=Z,r=np.log(np.maximum(y,.5))-logf)

def mean_response(logf,m,v):
    return np.exp(logf + m + .5*np.minimum(v,.5))

def predict(src,tar,w,c,v,mode,l):
    f,age,Z,y,r,logf=[tar[s] for s in ('f','age','Z','y','r','logf')]
    yc,ac,fe,lf= y[c],age[c],f[v],logf[v]
    f28=np.maximum(tar['f28'][c],.5)
    mc=yc/cc.beta_cc_mc2010(ac,s=.25)
    b1b=np.mean(mc/f28)*fe
    b1c=np.mean(yc/cc.beta_aci209(ac)/f28)*fe
    b2a=fe+cc.predict_b2_scalar(yc-f[c],src['B2_add'][w])[0]
    b2l=mean_response(lf,*cc.predict_b2_scalar(r[c],src['B2_log'][w]))
    b3=mean_response(lf,*cc.icm_predict(Z[c],ac,r[c],Z[v],age[v],src['B3']))
    def combine(i):
        b=cc.cahm_bma_predict(Z[i],age[i],r[i],Z[v],age[v],src['G'],src['L'],pi_G=.5)
        G=mean_response(lf,b['m_G'],b['v_G'])
        L=mean_response(lf,b['m_L'],b['v_L'])
        return G,L,b['w_G']*G+b['w_L']*L,b['w_G']
    G,L,BMA,wg=combine(c)
    predictions=[fe,b1b,b1c,b2a,b2l,b3,G,L,BMA,.5*(G+L)]
    if mode=='paired_b4': predictions.append(combine(l)[2])
    if mode=='same_mix': predictions.append(mc)
    return np.column_stack(predictions),wg

def project(y,P,weights):
    """Return per-row proportional and orthogonal gains.
    Weights reflect each row's exposure. Their sum need not be one within a draw.
    """
    f=P[:,0]
    residual=(y-f)[:,None]
    d=P-f[:,None]
    wf=weights*f
    dpar=f[:,None]*((wf@d)/(wf@f))
    dorth=d-dpar
    return ((2*residual-dpar)*dpar,(2*residual-dorth)*dorth)

def pack(names,mat,scale,orth,wg,key,n_draws,unit,draw_mean=None,boot=True):
    """mat contains one mean loss per mix (E4) or study (E4b)."""
    mse=mat.mean(axis=0)
    def labelled(v): return dict(zip(names,map(float,v)))
    err=np.max(np.abs(scale+orth+mse-mse[0]))
    assert err<1e-7,err
    jb=names.index('CAHM_BMA')
    s=dict(n_draws=n_draws,n_units=len(mat),unit=unit,mean_w_G=float(np.mean(wg)),
           mse=labelled(mse),gain_scale=labelled(scale),gain_orth=labelled(orth),
           max_abs_decomposition_error=float(err),
           delta_vs_B0=labelled(mse-mse[0]),delta_vs_B1b=labelled(mse-mse[1]))
    if draw_mean is not None: s['draw_mean_MSE']=labelled(draw_mean)
    if boot and len(mat)>=8:
        # Reproduce original bootstrap indices in batches to limit RAM.
        rnd=cc.rng_for(key)
        z=np.vstack([mat[rnd.integers(0,len(mat),size=(100,len(mat)))].mean(axis=1) for _ in range(20)])
        s['paired_BMA_minus']={m:dict(delta=float(mse[jb]-mse[j]),ci95=cc.ci95(z[:,jb]-z[:,j]))
                               for j,m in enumerate(names) if j!=jb}
        s['paired_minus_B0_ci95']={m:cc.ci95(z[:,j]-z[:,0]) for j,m in enumerate(names) if j}
        s['paired_minus_B1b_ci95']={m:cc.ci95(z[:,j]-z[:,1]) for j,m in enumerate(names) if j!=1}
    return s

def score_external(draws,tar,names,key):
    # Each distinct-mix draw holds out every row of every calibration key.
    # Same-mix mirrors the deterministic first 28d row per key in BCCD.
    y=tar['y']
    N=np.zeros(len(y),dtype=int)
    for v,P,wg in draws:N[v]+=1
    keep=np.flatnonzero(N>0)
    keys,inv,nrep=np.unique(tar['mix'][keep],return_inverse=True,return_counts=True)
    rw=np.zeros(len(y))
    rw[keep]=1/(N[keep]*nrep[inv])
    sums=np.zeros((len(y),len(names)))
    a=np.zeros(len(names));b=np.zeros(len(names))
    dm=[];ws=[]
    for v,P,wg in draws:
        loss=(P-y[v,None])**2
        sums[v]+=loss
        dm.append(loss.mean(axis=0))
        ws.append(wg)
        u,t=project(y[v],P,rw[v])
        a+=rw[v]@u;b+=rw[v]@t
    mat=np.zeros((len(keys),len(names)))
    np.add.at(mat,inv,sums[keep]*rw[keep,None])
    return pack(names,mat,a/len(keys),b/len(keys),ws,key,len(draws),'mix',
                np.mean(dm,axis=0),boot=(len(draws)==200))

def cohort(tar,w,subset):
    lo,hi=cc.AGE_WINDOWS[w];lo28,hi28=cc.AGE_WINDOWS['28d']
    early={};late=defaultdict(list)
    for i in subset:
        age=tar['age'][i];mix=tar['mix'][i]
        if lo<=age<=hi:early.setdefault(mix,int(i))
        if lo28<=age<=hi28:late[mix].append(int(i))
    return early,late

def evaluate(src,tar,w,k,early,late,seed,mode,n,bootkey=None):
    """Use identical permutations at all k within a cohort and all methods."""
    y=tar['y']
    keys=sorted(early) if mode=='distinct_mix' else sorted(set(early)&set(late))
    assert len(keys)>=k
    lkeys=sorted(late)
    rng=cc.rng_for(seed)
    names=BASE+dict(distinct_mix=[],paired_b4=['B4'],same_mix=['B1a'])[mode]
    draws=[];ws=[];loss=[];a=[];b=[]
    for _ in range(n):
        perm=list(keys)
        rng.shuffle(perm)
        chosen=perm[:k];used=set(chosen)
        c=np.array([early[m] for m in chosen])
        l=None
        if mode!='distinct_mix':
            l=np.array([late[m][0] for m in chosen])
            assert np.array_equal(tar['mix'][c],tar['mix'][l])
        if mode=='same_mix':v=l
        else:
            v=np.array([i for m in lkeys if m not in used for i in late[m]])
            assert len(v)>=3 and used.isdisjoint(tar['mix'][v])
        P,wg=predict(src,tar,w,c,v,mode,l)
        if bootkey is not None:
            draws.append((v,P,wg))
        else:
            loss.append(np.mean((y[v,None]-P)**2,axis=0))
            u,t=project(y[v],P,np.ones(len(v)))
            a.append(u.mean(axis=0));b.append(t.mean(axis=0));ws.append(wg)
    if bootkey is not None:
        s=score_external(draws,tar,names,bootkey)
        s['first100']=score_external(draws[:100],tar,names,bootkey)
        return s
    return np.array(loss),np.array(a),np.array(b),ws

def external():
    d=cc.load_harmonized_v11(dedup_uci=True)
    src=train(d,d['ds']=='BCCD',True,'e4_bccd_oof')
    old=read('v11_1_e4_external.json')['corpora']
    out=dict(status='post hoc',source_min_eigenvalues=src['eigenvalues'],corpora={},
             design='Full deduplicated BCCD once. 20 x 5 x 2 nested draws and first 100 sensitivity. Mix bootstrap within each domain.',
             paired_b4='Only the paired calibration pool. Both ages use the same calibration keys, excluded from evaluation.',
             same_mix='Paired pool. One first row per age. n_units counts the distinct sampled keys.',
             max_abs_difference_from_previous_E4=0.0)
    for name in ['UCI','GXRB','USDOT']:
        if name=='UCI':
            data={c:d[c][d['ds']=='UCI'] for c in ['X_com','y','age','mix_10']}
        else:data=cc.load_external_csv(name)
        tar=target(src,*[data[c] for c in ['X_com','y','age','mix_10']])
        res=out['corpora'][name]={}
        for w in (['7d'] if name=='GXRB' else ['3d','7d']):
            early,late=cohort(tar,w,np.arange(len(tar['y'])))
            h=res[w]={}
            for k in KS:
                cell=h[f'k{k}']={}
                for mode in ['distinct_mix','same_mix','paired_b4']:
                    seed=f'e4_nested_{name}_{w}'
                    key=f'v11_1_e4_boot_{name}_{w}_k{k}'
                    if mode!='distinct_mix':key+='_paired_'+mode
                    cell[mode]=evaluate(src,tar,w,k,early,late,seed,mode,200,key)
                test=cell['distinct_mix']
                orig=old[name]['horizons'][w]['distinct_mix'][f'k{k}']['methods']
                for m in BASE:
                    if m not in orig:continue
                    for field,orig_field in [('mse','mix_equal_MSE'),('draw_mean_MSE','draw_mean_MSE')]:
                        err=abs(test[field][m]-orig[m][orig_field])
                        out['max_abs_difference_from_previous_E4']=max(err,out['max_abs_difference_from_previous_E4'])
                        assert err<1e-6,(name,w,k,m,field,err)
                if name=='UCI' and w=='7d':
                    ref=read('a_b4.json')['UCI'][f'k{k}']['paired_pool']['mix_equal_MSE']
                    assert abs(cell['paired_b4']['mse']['B4']-ref['BMA_28d'])<1e-6
                    assert abs(cell['paired_b4']['mse']['CAHM_BMA']-ref['BMA_7d'])<1e-6
            print(name,w,'k3',h['k3']['distinct_mix']['mse'],flush=True)
    write('c_external.json',out)

def group_tasks(d):
    mb=d['ds']=='BCCD'
    g=d['g'][mb]
    aff=json.loads((cc.DATA_DIR/'crossref_affiliations.json').read_text(encoding='utf8'))['by_doi']
    groups={axis:defaultdict(list) for axis in ['scm_system','macro_region','specimen_geometry','curing_temp']}
    for s in sorted(set(g.tolist())):
        ii=np.flatnonzero(g==s)
        scm=dominant_scm_class(*[float(np.mean(d[c][mb][ii])) for c in ('fa_frac','slag_frac','sf_frac','cc_ls_frac','scm_ratio')])
        groups['scm_system'][scm].append(s)
        region=aff.get(s,{}).get('region','Unknown')
        if region!='Unknown':groups['macro_region'][region].append(s)
        geom='cylinder' if float(np.mean(d['is_cyl'][mb][ii]))>=.5 else 'cube'
        groups['specimen_geometry'][geom].append(s)
        T=d['temp_c'][mb][ii]
        if np.any(np.isfinite(T)):
            lab='standard_18_24C' if 18<=np.nanmedian(T)<=24 else 'non_standard_temp'
            groups['curing_temp'][lab].append(s)
    return [(axis,name,gm[name]) for axis,gm in groups.items() for name in sorted(gm)]

def one_group(task):
    axis,name,studies=task
    d=cc.load_harmonized_v11(dedup_uci=True)
    test=(d['ds']=='BCCD')&np.isin(d['g'],studies)
    trainmask=(d['ds']=='BCCD')&~test
    assert set(d['g'][trainmask]).isdisjoint(set(d['g'][test]))
    src=train(d,trainmask,False,f'e4b_{axis}_{name}')
    tar=target(src,*[d[c][test] for c in ('X_all','y','age','mix_d1')])
    res=dict(n_train_studies=len(set(d['g'][trainmask])),n_held_studies=len(studies),source_min_eigenvalues=src['eigenvalues'])
    for w in ['7d','3d']:
        z=[]
        for s in sorted(studies):
            early,late=cohort(tar,w,np.flatnonzero(d['g'][test]==s))
            if len(early)<3 or len(late)-min(3,len(set(early)&set(late)))<3:continue
            trial=evaluate(src,tar,w,3,early,late,f'e4b_draws_{axis}_{name}_{w}_{s}','distinct_mix',100)
            z.append(trial)
        if not z:
            res[w]=dict(n_units=0,descriptive_only=True)
            continue
        mat,a,b,ws=map(np.array,zip(*z))
        out=res[w]=pack(BASE,mat.mean(axis=1),a.mean(axis=(0,1)),b.mean(axis=(0,1)),ws,
                        f'v11_1_e4b_boot_{axis}_{name}_{w}',100,'study')
        out['descriptive_only']=len(z)<8
        out['first10_mse']=dict(zip(BASE,map(float,mat[:,:10,:].mean(axis=(0,1)))))
    print(axis,name,res['7d']['n_units'],res['3d']['n_units'],flush=True)
    return axis,name,res

def structural(workers):
    old={(h['axis'],h['group']):h for h in read('v11_1_e4b_structural.json')['holdouts']}
    tasks=group_tasks(cc.load_harmonized_v11())
    assert len(tasks)==len(old)==15
    result=dict(status='post hoc',holdouts={},max_abs_difference_from_previous_first10=0.,
                design='One model per structural holdout trained on its complement. 20 x 5 calibration draws per eligible study. Compare only first 10 with the historical 10-draw schedule.')
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for axis,name,res in pool.map(one_group,tasks):
            for w in ['7d','3d']:
                q=old[(axis,name)]['horizons'][w]
                assert res[w]['n_units']==q['n_eligible_studies']
                for m,v in q.get('methods',{}).items():
                    if m not in BASE:continue
                    err=abs(res[w]['first10_mse'][m]-v['study_equal_MSE'])
                    result['max_abs_difference_from_previous_first10']=max(result['max_abs_difference_from_previous_first10'],err)
                    assert err<1e-6,(axis,name,w,m,err)
            result['holdouts'].setdefault(axis,{})[name]=res
    write('c_e4b.json',result)

if __name__=='__main__':
    assert os.environ.get('PYTHONHASHSEED')=='0'
    assert cc.check_prereg_lock()!='UNLOCKED_PILOT' and cc.check_prereg_v11_1_lock()!='UNLOCKED_PILOT'
    parser=argparse.ArgumentParser()
    parser.add_argument('--part',choices=['all','external','structural'],default='all')
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    if args.part in ('all','external'):external()
    if args.part in ('all','structural'):structural(args.workers)

