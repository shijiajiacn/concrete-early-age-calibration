"""Post hoc. Complete archived E2 grid, matched half blends, mix-only L and finite-population transfer."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
from transfer import *
import json,pickle
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from scipy.special import expit
import exp_v11_1_e2_e5 as b

def init():
    global folds,gg,X,y,g,age,mix,ix
    dd=cc.load_harmonized_v11();m=dd['ds']=='BCCD'
    X,y,g,age,mix=(dd[n][m] for n in ('X_all','y','g','age','mix_d1'))
    ix=dd['mix_idx_all']
    folds=pickle.loads((R/'cache_outer_20x5.pkl').read_bytes())['folds']
    gg={(f['rep'],f['fold']):f for f in pickle.loads((R/'cache_cahm_g_20x5.pkl').read_bytes())['folds']}

def batch(K,m,r,f,C,T):
    A=K[C[:,:,None],C[:,None,:]]
    B=K[T[:,:,None],C[:,None,:]]
    z=r[C]-m
    inv=np.linalg.inv(A)
    alpha=(inv@z[:,:,None])
    pm=m+(B@alpha)[:,:,0]
    pv=K.diagonal()[T]-((B@inv)*B).sum(2)
    ll=-.5*(np.linalg.slogdet(A)[1]+(z*alpha[:,:,0]).sum(1))
    return np.exp(np.log(np.maximum(f[T],.5))+pm+np.clip(pv,1e-8,.5)/2),ll

def fold(j):
    fr=folds[j]
    rep,fi=fr['rep'],fr['fold'];te=fr['te_idx']
    tr=np.ones(len(y),bool);tr[te]=False
    assert not (set(g[te])&set(g[tr]))
    o,p28=oof_both(X[tr],y[tr],g[tr],(1000+17*rep+fi)*10,f'inner_r{rep}_f{fi}',cc.BCCD_FEATURES_ALL)
    assert abs(np.mean((y[tr]-o)**2)-fr['oof_tr_mse'])<1e-9
    trfit=fit_transfer(y[tr],age[tr],g[tr],mix[tr],o,p28)
    assert trfit['min_eig_M']>0
    beta=trfit['b']
    Z=cc.impute_scale(X[tr][:,ix],X[te][:,ix])[0]
    r=np.log(np.maximum(y[tr],.5)/np.maximum(o,.5))
    par=dict(CAHM_L=fr['par_cahm'],CAHM_G=gg[rep,fi]['par_cahm_G'],
             L_mix=cc.fit_cahm_reml(Z,age[tr],r,g[tr],use_age_decay_h=False))
    rows=[];metrics=[];err=0;mineig=1e5
    for s in sorted(set(g[te].tolist())):
        ind=np.flatnonzero(g[te]==s);I=te[ind]
        h=b.build_study_indices(age[I],g[I],mix[I])[s]
        a=age[I]; Y=y[I]; F=fr['pred_te'][ind]; z=fr['Z_te'][ind]
        f28=gg[rep,fi]['f28_te'][ind];r=np.log(np.maximum(Y,.5)/np.maximum(F,.5))
        u,w=pairs(a,mix[I])
        if len(u)>=6:
            de=design(Y[u],F[u],f28[u],a[u]);mom=moments(de,F[w],Y[w]);base,q,H,VV=mom
            metrics.append((s,len(u),base,H[1,1]-2*q[1],VV[1,1],score(mom,np.asarray(beta),3)))
            if len(u)<=8 and rep==0:err=max(err,audit_moments(de,F[w],Y[w],beta))
        KK={}
        for m,p in par.items():
            K=cc.cahm_kernel_matrix(z,a,z,a,p)
            K[np.diag_indices(len(I))]+=np.array(p['sig2'])[cc.age_nugget_group(a)]
            KK[m]=K
            mineig=min(mineig,float(np.linalg.eigvalsh(K)[0]))
        for wn in b.EARLY_WINDOWS:
            e=h['by_early'][wn];pk=e['paired_keys'];m28=h['m28_keys'];mm=h['m28_to_rows']
            for sm in (False,True):
                pool=pk if sm else e['e_keys']
                if not pool:continue
                rng=cc.rng_for(f"e2_{'same' if sm else 'nested'}_{wn}_r{rep}_s{s}")
                perms=[]
                for _ in range(20):
                    temp=list(pool);rng.shuffle(temp);perms.append(temp)
                for k in b.K_VALUES:
                    if len(pool)<k or (not sm and len(m28)-min(k,len(pk))<3):continue
                    C=np.array([[e['e_map'][mk] for mk in t[:k]] for t in perms])
                    if sm:
                        T=np.array([[mm[mk][0] for mk in t[:k]] for t in perms])
                        W=np.ones_like(T,float)/k
                    else:
                        T=np.tile([i for mk in m28 for i in mm[mk]],(20,1))
                        W=(mix[I][T][:,:,None]!=mix[I][C][:,None,:]).all(2).astype(float)
                        W/=W.sum(1)[:,None]
                        assert not np.any((mix[I][T][:,:,None]==mix[I][C][:,None,:])&(W[:,:,None]>0))
                    f=F[T];yy=Y[T]
                    out={m:batch(K,par[m]['beta'][0],r,F,C,T) for m,K in KK.items()}
                    pred={m:v[0] for m,v in out.items()}
                    wG=expit(out['CAHM_G'][1]-out['CAHM_L'][1])[:,None]
                    pred.update(B0=f,half=.5*(pred['CAHM_G']+pred['CAHM_L']),
                                CAHM_BMA=wG*pred['CAHM_G']+(1-wG)*pred['CAHM_L'])
                    ratio=Y[C]/(cc.beta_cc_mc2010(a[C])*np.maximum(f28[C],.5))
                    pred['B1b']=ratio.mean(1)[:,None]*f
                    if wn=='7d' and k==3:
                        zz=design(Y,F,f28,a)[C].mean(1)
                        pred['linear']=update(f,zz.T[:,:,None],beta)
                        pred['scalar']=f*(1+trfit['scalar']*zz[:,1,None])
                    metrics1={}
                    for meth,pp in pred.items():
                        dd=pp-f
                        dp=((dd*f*W).sum(1)/(W*f*f).sum(1))[:,None]*f
                        metrics1[meth]=[float((W*(yy-pp)**2).sum()/20)]+[float((W*(2*(yy-f)*q-q*q)).sum()/20) for q in (dp,dd-dp)]
                    rows.append(('same' if sm else 'distinct',wn+'_k'+str(k),s,metrics1))
    return dict(rep=rep,fold=fi,transfer=trfit,pars=par,min_eig=mineig,max_enum_error=err),rows,metrics

def dist(x):
    return dict(mean=float(np.mean(x)),sd=float(np.std(x,ddof=1)),min=float(np.min(x)),max=float(np.max(x)),median=float(np.median(x)))
def summarize(F):
    archive=json.loads((R/'v11_1_e2_main_benchmark.json').read_text())
    rec=defaultdict(lambda:defaultdict(list));B=defaultdict(list)
    for params,rows,ms in F:
        for cohort,cell,s,u in rows:rec[cohort,cell][s].append(u)
        for s,*stat in ms:B[s].append(stat)
    par=[v[0] for v in F]
    (R/'c_bccd_fits.json').write_text(json.dumps(par,indent=2,allow_nan=False))
    out=dict(min_eig=min(v['min_eig'] for v in par),max_enum_error=max(v['max_enum_error'] for v in par),
             stability={m:{k:dist([v['pars'][m][k] for v in par]) for k in ['Sigma_aa','Sigma_bb','tau_loc2','rho_ab','ell_x','min_eig_train_blocks']} for m in par[0]['pars']},
             coefficients=[dist([v['transfer']['b'][i] for v in par]) for i in range(3)],distinct={},same={})
    diffs=[]
    for (cohort,cell),d in sorted(rec.items()):
        ref=archive[cohort+'_mix_20x5'][cell]
        n=len(d)
        assert ref['n_studies']==n and all(len(x)==20 for x in d.values())
        stats={m:np.array([np.mean([v[m] for v in d[s]],0) for s in sorted(d)]) for m in next(iter(d.values()))[0]}
        res={k:{m:float(np.mean(rows[:,j])) for m,rows in stats.items()} for j,k in enumerate(('mse','gain_scale','gain_orth'))}
        for m,a in ref['methods'].items():
            if m in stats:diffs.append(abs(res['mse'][m]-a['study_equal_MSE']))
            if m!='B4':res['mse'][m]=a['study_equal_MSE']
        res.update(n=n,paired={})
        if n>=8:
            boot=cc.rng_for('cb'+cohort+cell).integers(n,size=(2000,n))
            for i,m in [('CAHM_BMA','half'),('L_mix','CAHM_L'),('linear','B0'),('linear','B1b'),('linear','CAHM_BMA')]:
                if i not in stats:continue
                diff=stats[i][:,0]-stats[m][:,0]
                res['paired'][i+'-'+m]=dict(delta=float(diff.mean()),ci95=np.quantile(diff[boot].mean(1),[.025,.975]).tolist(),better=int(sum(diff<0)))
        out[cohort][cell]=res
    out['max_abs_replication_error']=max(diffs)
    # Uniform paired cohort and fully enumerated budgets, no Monte Carlo error
    d={s:np.mean(v,0).tolist() for s,v in sorted(B.items())}
    m,b,h,v,l=np.array(list(d.values())).T
    out['paired_population']=dict(n=len(h),b0=float(b.mean()),linear3=float(l.mean()),H_minus_2q=float(h.mean()),V=float(v.mean()),
        B1b3=float(np.mean(b+h+v/3)),gain_at_1=int(sum(h+v<0)),gain_at_3=int(sum(h+v/3<0)),gain_at_max=int(sum(h+v/(m-3)<0)),
        irreducible=int(sum(h>=0)),budget_limited=int(sum((h<0)&(h+v/(m-3)>=0))),gain_after_3=int(sum((h+v/3>=0)&(h+v/(m-3)<0))),
        columns=['m','B0','H_minus_2q','V','linear3'],studies=d)
    (R/'c_bccd.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    assert max(diffs)<1e-6 and out['min_eig']>0 and out['max_enum_error']<1e-8
if __name__=='__main__':
    with ProcessPoolExecutor(10,initializer=init) as ex:
        F=[]
        for r in ex.map(fold,range(100)):
            F.append(r)
            if len(F)%10==0:print(len(F),cc.utc_now(),flush=True)
    with (V/'logs/c_bccd_raw.pkl').open('wb') as fp:pickle.dump(F,fp)
    summarize(F)

