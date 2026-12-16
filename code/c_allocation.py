"""Post hoc C4. Compare all placements of m (of n) breaks at day 3, n-m at day 7.
No regression on target outcomes. No external age/mixture hyperparameter selection.
Run only after run_A.py finishes. All printed diagnostics are descriptive.
"""
from pathlib import Path
import json, math, os, pickle, sys, time
from collections import Counter, defaultdict
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
import numpy as np
from scipy.special import expit
from scipy.spatial.distance import cdist
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code_repro'))
import cahm_core as cc
R=ROOT/'results'
BUDGETS=range(2,21)
METHODS=('B0','B1b','B1c','B2_add','B2_log','B3','CAHM_G','CAHM_L','Fixed50','CAHM_BMA')
TERMS=('MSE','level_loss','shape_energy','twice_alignment','residual_floor','draw_mean_MSE')
def read(name):return json.loads((R/name).read_text(encoding='utf8'))

def index_data(age,mix):
    def window(k):
        lo,hi=cc.AGE_WINDOWS[k]
        return np.flatnonzero((lo<=age)&(age<=hi))
    def first(k):
        d={}
        for i in window(k): d.setdefault(mix[i],i)
        return d
    e3=first('3d'); e7=first('7d')
    m28=defaultdict(list)
    for i in window('28d'):m28[mix[i]].append(i)
    common=sorted(e3.keys() & e7.keys() & m28.keys())
    m28s=sorted(m28)
    return dict(cal=np.array([e3[m] for m in common]+[e7[m] for m in common],int),
                targets=np.array([i for m in m28s for i in m28[m]],int),
                key_index=np.searchsorted(m28s,common), repeats=np.array([len(m28[m]) for m in m28s]),
                n3=len(e3), n7=len(e7), n37=len(e3.keys()&e7.keys()), n3728=len(common), n28=len(m28))

def budgets(idx):
    return [n for n in BUDGETS if idx['n3728']>=n and idx['n28']>=n+3]

def draws(idx,n,name,rep):
    """Match v11.1 T1 permutations; advance both unused shuffles before external T1."""
    is_ext=rep is None
    key=f'v11_1_t2_{name}_n{n}' if is_ext else f'v11_1_bccd_t2_n{n}_r{rep}_s{name}'
    rng=cc.rng_for(key)
    D=200 if is_ext else 20
    P=idx['n3728']
    pick=np.empty((D,n),int)
    for j in range(D):
        if is_ext:
            rng.shuffle(list(range(idx['n3'])));rng.shuffle(list(range(idx['n7'])))
        pool=list(range(P));rng.shuffle(pool);pick[j]=pool[:n]
    incl=np.ones((D,idx['n28']),bool)
    incl[np.arange(D)[:,None],idx['key_index'][pick]]=False
    assert np.all(incl.sum(axis=1)==idx['n28']-n)
    # A single array holds ALL target rows. Rows of any selected calibration
    # mixture have zero weight for every assignment of ages on this draw.
    rows=np.repeat(incl,idx['repeats'],axis=1)
    wd=rows/rows.sum(axis=1,keepdims=True)/D
    if is_ext:
        # Each mixture gets equal total weight, then each available draw,
        # then each duplicate row within that mixture.
        available=incl.sum(axis=0)
        assert np.all(available>0)
        weight=rows/np.repeat(available*idx['repeats'],idx['repeats'])/len(available)
    else:
        weight=wd
    assert abs(weight.sum()-1)<1e-11
    return pick,weight,wd

def kernel(Z,t,idx,p,icm=False):
    """Only the needed blocks of the covariance. No target observations here."""
    c,e=idx['cal'],idx['targets']
    Zc,Ze=Z[c],Z[e]
    tc,te=t[c],t[e]
    if icm:
        A,B=np.asarray(p['B_off']),np.asarray(p['B_loc'])
        bc,be=cc.age_icm_bucket(tc),cc.age_icm_bucket(te)
        def block(x,y,a,b):
            return A[np.ix_(a,b)]+B[np.ix_(a,b)]*cc._matern32(cdist(x,y),p['ell_x'])[0]
        C=block(Zc,Zc,bc,bc)
        cross=block(Zc,Ze,bc,be)
        diag=A[be,be]+B[be,be]
        mu=p['mu']
    else:
        C=cc.cahm_kernel_matrix(Zc,tc,Zc,tc,p)
        cross=cc.cahm_kernel_matrix(Zc,tc,Ze,te,p)
        g=cc.g_mc2010(te)
        diag=p['Sigma_aa']+2*g*p['Sigma_ab']+g*g*p['Sigma_bb']+p['tau_loc2']
        mu=p['beta'][0]
    noise=np.array(p['sig2'])
    C[np.diag_indices(len(c))]+=noise[cc.age_nugget_group(tc)]
    diag=diag+noise[cc.age_nugget_group(te)]
    return C,cross,diag,mu

def batch_gp(cov,J,rc,lf):
    """Posterior predictive means in MPa and marginal log likelihood up to -n log(2pi)/2."""
    K,F,d,mu=cov
    C=K[J[...,None],J[...,None,:]]
    U=F[J]
    delta=(rc[J]-mu)[...,None]
    # One Cholesky factor suffices for the quadratic form, projection and logdet.
    L=np.linalg.cholesky(C)
    Li=np.linalg.inv(L)
    a=Li@delta
    W=Li@U
    mean=mu+np.einsum('...ij,...ik->...k',a,W)
    var=d-np.einsum('...ij,...ij->...j',W,W)
    assert np.min(var)>-1e-8
    loglik=-np.log(L.diagonal(axis1=-2,axis2=-1)).sum(-1)-.5*(a[...,0]**2).sum(-1)
    return np.exp(lf+mean+.5*np.clip(var,1e-8,.5)),loglik

def blended_pair(J,values,p,base,log):
    """At the endpoints this is exactly B2. At mixed ages report explicit
    count-weighted blends of two single-age B2 predictions, not a trivariate fit."""
    n=J.shape[-1]
    sums=np.zeros((*J.shape[:-1],1))
    for k,V in [('3d',values[J]*(np.arange(n)<np.arange(n+1)[:,None])),
                ('7d',values[J]*(np.arange(n)>=np.arange(n+1)[:,None]))]:
        b=p[k]; count=np.arange(n+1) if k=='3d' else np.arange(n,-1,-1)
        den=b['sig_E']+count*b['tau_EE']
        m=b['mu_28']+(V.sum(-1)-count*b['mu_E'])*(b['tau_E28']/den)
        v=b['tau_2828']+b['sig_28']-count*b['tau_E28']**2/den
        shift=np.exp(m+.5*np.clip(v,1e-8,.5)) if log else m
        sums[...,0]+=shift*(count/n)
    return sums*np.maximum(base,.5) if log else base+sums

def evaluate(pred,y,f,w,wd):
    """Weighted orthogonal decomposition, per draw and split, averaged afterwards.
    y = a* f + z, p = a f + h. No target-derived coefficient enters any predictor."""
    # w already includes each draw's mass. Masks are fixed across all age splits.
    ff=w@(f*f)
    fy=w@(f*y)
    ac=fy/ff
    z=y-ac[:,None]*f
    a=np.einsum('dmj,dj->dm',pred,w*f)/ff[:,None]
    h=pred-a[...,None]*f
    sq=(pred-y)**2
    mse=np.einsum('dmj,dj->m',sq,w)
    draw=np.einsum('dmj,dj->m',sq,wd)
    scale=(ff[:,None]*(a-ac[:,None])**2).sum(0)
    energy=np.einsum('dmj,dmj,dj->m',h,h,w)
    reward=2*np.einsum('dmj,dj->m',h,z*w)
    floor=np.full_like(scale,np.sum(w*z*z))
    assert np.max(abs(mse-scale-energy+reward-floor))<1e-7
    return np.stack([mse,scale,energy,reward,floor,draw],axis=-1)

def process(name,rep,idx,y,t,Z,f,f28,params,theory):
    """One independent held-out study and repetition, or one external domain."""
    c=idx['cal']; e=idx['targets']; P=idx['n3728']
    ecal=y[c]-f[c]
    rc=np.log(np.maximum(y[c],.5))-np.log(np.maximum(f[c],.5))
    lf=np.log(np.maximum(f[e],.5))
    ratios=[y[c]/fn(t[c])/np.maximum(f28[c],.5) for fn in (cc.beta_cc_mc2010,cc.beta_aci209)]
    kg=kernel(Z,t,idx,params['g']); kl=kernel(Z,t,idx,params['l'])
    kb=kernel(Z,t,idx,params['b3'],True)
    result={}
    for n in budgets(idx):
        selected,w,wd=draws(idx,n,name,rep)
        # Small batches keep memory bounded even with repeated target rows.
        loss=np.zeros((len(METHODS),n+1,len(TERMS)))
        wG=np.zeros(n+1)
        step=max(1,min(len(w),480000//(len(e)*n*(n+1))))
        age_offset=(np.arange(n)>=np.arange(n+1)[:,None])*P
        for start in range(0,len(w),step):
            s=slice(start,start+step)
            J=selected[s,None,:]+age_offset
            pg,lg=batch_gp(kg,J,rc,lf)
            pl,ll=batch_gp(kl,J,rc,lf)
            wg=expit(lg-ll)
            wG+=wg.sum(axis=0)/len(w)
            phat=[np.broadcast_to(f[e],pg.shape)]
            phat.extend(r[J].mean(-1,keepdims=True)*f[e] for r in ratios)
            phat.extend([blended_pair(J,ecal,params['add'],f[e],False),
                         blended_pair(J,rc,params['log'],f[e],True),
                         batch_gp(kb,J,rc,lf)[0], pg, pl, (pg+pl)/2,
                         wg[...,None]*pg+(1-wg[...,None])*pl])
            for j,pred in enumerate(phat):
                loss[j]+=evaluate(pred,y[e],f[e],w[s],wd[s])
        m=theory['curve'][n-1]['opt_n1']
        assert theory['curve'][n-1]['n']==n
        result[n]=(loss,m,wG)
    return result

def terms(arr):
    return {k:float(v) for k,v in zip(TERMS,arr)}
def summary(items,cluster):
    """Average draws and training repetitions within study, then studies.
    For external corpora there is one aggregated domain using equal-mix weights."""
    if not items: return {'eligible_studies':0}
    S=len(items)
    splits=np.array([[r[1] for r in studies] for studies in items])
    n=items[0][0][0].shape[1]-1
    losses=np.array([[r[0] for r in studies] for studies in items]).mean(axis=1)
    policy=np.array([[r[0][:,r[1]] for r in studies] for studies in items]).mean(axis=1)
    weight=np.array([[r[2] for r in studies] for studies in items])
    out=dict(n=n,n_units=S,unit='study' if cluster else 'domain',
             level='exploratory' if cluster and S>=8 else 'descriptive',
             n3_theory_mean=float(splits.mean()),
             n3_theory_median=float(np.median(splits)),n3_theory_min=int(np.min(splits)),
             n3_theory_max=int(np.max(splits)),theory_share_mean=float(splits.mean()/n),
             mean_wG_by_n3=weight.mean(axis=(0,1)).tolist(),
             mean_wG_theory=float(np.take_along_axis(weight,splits[...,None],axis=2).mean()),
             methods={})
    if cluster and S>=8:
        # Stability of the empirical argmin under study reweighting.
        # No independent test set is implied, and the minimum is optimistically selected.
        counts=cc.rng_for(f'c4_stability_{n}_{S}').multinomial(S,np.full(S,1/S),size=2000)/S
    for j,k in enumerate(METHODS):
        curve=losses[:,j].mean(axis=0)
        m=0 if k=='B0' else int(np.argmin(curve[:,0]))
        theo=policy[:,j].mean(axis=0)
        outm=dict(n3_emp=m,emp_share=m/n,emp_min=float(curve[m,0]),
                  all7=terms(curve[0]),all3=terms(curve[-1]),theory=terms(theo),
                  theory_minus_all7=terms(theo-curve[0]),
                  fixed_n3_curve=[terms(a) for a in curve],
                  theory_minus_min=float(theo[0]-curve[m,0]))
        if cluster and S>=8 and k!='B0':
            best=(counts@losses[:,j,:,0]).argmin(axis=1)
            diff=counts@(policy[:,j,0]-losses[:,j,0,0])
            outm.update(argmin_boot_frequency=(np.bincount(best,minlength=n+1)/len(best)).tolist(),
                        paired_theory_minus_all7_pct95=np.quantile(diff,[.025,.975]).tolist())
        out['methods'][k]=outm
    out['contrasts']={}
    for label,a,b,setting in [
        ('BMA_theory_minus_G_all7','CAHM_BMA','CAHM_G','all7'),
        ('BMA_theory_minus_G_theory','CAHM_BMA','CAHM_G','theory'),
        ('BMA_theory_minus_Fixed50_theory','CAHM_BMA','Fixed50','theory')]:
        out['contrasts'][label]={u:out['methods'][a]['theory'][u]-out['methods'][b][setting][u]
                                 for u in TERMS}
    return out


def budget_diagnostics(table):
    """Empirical minimizers can alternate between endpoints and interior.
    Distinguish a first appearance from a persistent crossover within 2..20."""
    use=[n for n in BUDGETS if table[f'n{n}'].get('n_units',0)]
    if not use:return {}
    out={}
    for model in METHODS[1:]:
        cells=[table[f'n{n}']['methods'][model] for n in use]
        include=[n for n,c in zip(use,cells) if c['n3_emp']>0]
        inner=[n for n,c in zip(use,cells) if 0<c['n3_emp']<n]
        persist=next((n for n in use if all(u in include for u in use if u>=n)),None)
        out[model]=dict(first_observed_day3=min(include,default=None),
                        first_observed_interior=min(inner,default=None),
                        from_here_to_last_always_includes_day3=persist,
                        budgets_with_any_day3=include,budgets_with_mixed_split=inner,
                        budgets_theory_reduces_MSE_vs_all7=[n for n,c in zip(use,cells)
                            if c['theory_minus_all7']['MSE'] < -1e-9])
    return out

def check_old(out,old):
    """Unit, pairing and legacy-implementation cross-check on every T1 anchor."""
    err={}
    for name,src in old.items():
        corpus='BCCD' if name=='BCCD_20x5_OOF' else name
        for n,legacy in src['budgets'].items():
            cell=out[corpus][n]
            for model in ('CAHM_G','CAHM_BMA'):
                methods=cell['methods'][model]
                for strategy,mapped in [('all_7d','all7'),('all_3d','all3'),('theorem2_opt','theory'),('split_50_50','half')]:
                    prev=legacy[model]['strategies'][strategy]
                    here=methods[mapped] if mapped!='half' else methods['fixed_n3_curve'][cell['n']//2]
                    for field,ours in [('study_equal_MSE','MSE'),('mix_equal_MSE','MSE'),('draw_mean_MSE','draw_mean_MSE')]:
                        if field in prev:
                            d=abs(prev[field]-here[ours])
                            err[f'{corpus}.{n}.{model}.{strategy}.{field}']=d
    largest=max(err,key=err.get)
    if err[largest]>1e-7:raise ValueError((largest,err[largest]))
    return dict(n_fields=len(err),max_abs=err[largest],largest=largest)

def solve_theory(p):
    return cc.theorem2_exact_allocation(p,budgets=range(1,21))

def global_parameters(T):
    return {field:dict(mean=float(np.mean(a)),sd=float(np.std(a)),median=float(np.median(a)),
                       min=float(np.min(a)),max=float(np.max(a))) for field in
            ('n_crossover_continuous_exact','n_crossover_integer_first','alpha_inf_c_optimal')
            for a in [[row[field] for row in T]]}

def run():
    t0=time.perf_counter()
    assert cc.check_prereg_lock()!='UNLOCKED_PILOT' and cc.check_prereg_v11_1_lock()!='UNLOCKED_PILOT'
    out={'analysis':'C4 post hoc, v11.1 T1 seeds reused',
         'budgets':list(BUDGETS),'draws':{'BCCD_per_rep':20,'BCCD_reps':20,'external':200},
         'models':list(METHODS),
         'notes':[
            'Index m of fixed_n3_curve corresponds to m at 3 d and n-m at 7 d, all on distinct mixtures.',
            'G-based theory policy applied to every model. BCCD policy varies by fold and may beat the best single fixed split.',
            'B2_* use original B2 at both endpoints. Mixed-age rows are exploratory count-weighted blends of separate single-age MPa predictions.',
            'B0 is constant. Ties select the smaller 3 d allocation. Minima reuse evaluation outcomes and are descriptive benchmarks only.',
            'MSE = residual_floor + level_loss + shape_energy - twice_alignment. All components in MPa^2.',
            'All primary MSE reported study-equal on BCCD and mix-equal on UCI and USDOT. draw_mean_MSE shown separately.',
            'Mean wG averages calibration draws equally. Bootstrap frequency describes the argmin under study reweighting only.',
            'BCCD_12paired requires >=12 early paired keys and eligibility at n. BCCD_fixed20 holds eligible studies fixed across n.']}
    d=cc.load_harmonized_v11(dedup_uci=True)
    b=d['ds']=='BCCD'; u=d['ds']=='UCI'
    X,y,age,g,mix=[d[k][b] for k in ('X_com','y','age','g','mix_d1')]
    outer=pickle.loads((R/'cache_outer_20x5.pkl').read_bytes())['folds']
    global_models=pickle.loads((R/'cache_cahm_g_20x5.pkl').read_bytes())['folds']
    index_g={(r['rep'],r['fold']):r for r in global_models}
    assert len(outer)==len(index_g)==100
    T=[]; acc=defaultdict(lambda:defaultdict(list)); info={}
    for i,fold in enumerate(outer):
        ii=fold['te_idx']; rep=fold['rep']; gm=index_g[(rep,fold['fold'])]
        assert all(np.isin(g[ii],fold['te_studies']))
        pars={'g':gm['par_cahm_G'],'l':fold['par_cahm'],'b3':fold['par_icm'],
              'add':fold['par_b2_add'],'log':fold['par_b2_log']}
        theory=solve_theory(pars['g']); T.append(theory)
        for s in sorted(fold['te_studies']):
            keep=g[ii]==s
            gi=ii[keep]
            idx=index_data(age[gi],mix[gi])
            if not budgets(idx):continue
            info[s]={k:idx[k] for k in ('n3','n7','n28','n37','n3728')}
            ans=process(s,rep,idx,y[gi],age[gi],fold['Z_te'][keep],fold['pred_te'][keep],
                        gm['f28_te'][keep],pars,theory)
            for n,v in ans.items():acc[n][s].append(v)
        if (i+1)%10==0:print(f'C4 fold {i+1}/100 at {time.perf_counter()-t0:.1f}s',flush=True)
    assert all(len(v)==20 for n in BUDGETS for v in acc[n].values())
    out['theory_BCCD']=global_parameters(T)
    out['BCCD_eligible']=info
    out['BCCD']={};out['BCCD_12paired']={};out['BCCD_fixed20']={}
    for n in BUDGETS:
        for key,condition in [('BCCD',lambda s:True),('BCCD_12paired',lambda s:info[s]['n37']>=12),
                              ('BCCD_fixed20',lambda s:s in acc[20])]:
            out[key][f'n{n}']=summary([acc[n][s] for s in sorted(acc[n]) if condition(s)],True)
    # As with T1, use shared predictors trained only on BCCD. G, L, B2 log
    # are already available from fresh A fits. Refit missing B3 and B2 add.
    ext=read('v11_1_e4_external.json')['bccd_source_params']
    mc=d['mix_idx_com']
    oof=cc.compute_inner_oof(X,y,g,family='HGB',seed=42,n_splits=5,key='e4_bccd_oof')
    rr=np.log(np.maximum(y,.5))-np.log(np.maximum(oof,.5))
    Zb,_=cc.impute_scale(X[:,mc],X[:,mc])
    pars={'g':ext['cahm_G'],'l':ext['cahm_L'],'log':ext['b2_log'],
          'b3':cc.fit_icm_gp_reml(Zb,age,rr,g,rank=2),
          'add':{k:cc.fit_bivariate_reml_exact(y-oof,age,g,cc.AGE_WINDOWS[k]) for k in ('3d','7d')}}
    theory=solve_theory(pars['g'])
    out['theory_external']=theory
    _,model=cc.fit_predict_base(X,y,X[:2],family='HGB',seed=42)
    for name,a in [('UCI',{k:d[k][u] for k in ('X_com','y','age','mix_10')}),
                   ('USDOT',cc.load_external_csv('USDOT'))]:
        Xe=a['X_com']
        X28=Xe.copy()
        X28[:,cc.COMMON_FEATURES_EXT.index('age_days')]=28
        X28[:,cc.COMMON_FEATURES_EXT.index('log_age')]=math.log(28)
        _,Ze=cc.impute_scale(X[:,mc],Xe[:,mc])
        idx=index_data(a['age'],a['mix_10'])
        out[name+'_eligible']={k:idx[k] for k in ('n3','n7','n28','n37','n3728')}
        ans=process(name,None,idx,a['y'],a['age'],Ze,model.predict(Xe),model.predict(X28),pars,theory)
        out[name]={f'n{n}':summary([[ans[n]]],False) for n in BUDGETS}
        print(f'C4 {name} at {time.perf_counter()-t0:.1f}s',flush=True)
    out['budget_diagnostics']={k:budget_diagnostics(out[k]) for k in
                               ('BCCD','BCCD_12paired','BCCD_fixed20','UCI','USDOT')}
    out['T1_recheck']=check_old(out,read('v11_1_theorem2_and_online.json')['theorem2_crossover'])
    print(out['T1_recheck'],flush=True)
    return out

if __name__=='__main__':
    assert os.environ.get('PYTHONHASHSEED')=='0'
    output=run()
    (R/'c_allocation.json').write_text(json.dumps(output,allow_nan=False,indent=1),encoding='utf8')

