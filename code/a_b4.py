"""Stage A. Audit historical external B4 overlap; test UCI on genuinely paired draws.
Refits the BCCD-only HGB. Uses the frozen E4 source covariance parameters to
isolate the effect of the sampling rule. No tuning or inference on targets.
"""
from pathlib import Path
from collections import defaultdict
import os,sys,json
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[name]='1'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code_repro'))
import cahm_core as cc
import numpy as np

def maps(age,mix,wn):
    lo,hi=cc.AGE_WINDOWS[wn]
    early={}; late=defaultdict(list)
    for i,t in enumerate(age):
        if lo<=t<=hi: early.setdefault(mix[i],i)
        if cc.AGE_WINDOWS['28d'][0]<=t<=cc.AGE_WINDOWS['28d'][1]: late[mix[i]].append(i)
    return early,late

def samples(early,late,cname,wn,k,paired=False,n=200):
    lkeys=sorted(late)
    keys=sorted(set(early)&set(late)) if paired else sorted(early)
    rng=cc.rng_for(f'e4_nested_{cname}_{wn}')
    for dr in range(n):
        perm=list(keys)
        rng.shuffle(perm)
        e=perm[:k];l=list(e)
        if not all(m in late for m in e):
            l=list(lkeys)
            cc.rng_for(f'e4_b4_{cname}_{wn}_k{k}_d{dr}').shuffle(l)
            l=l[:k]
        yield e,l

def age_points(c,v,y,f,Z,r,age,pG,pL):
    q=cc.cahm_bma_predict(Z[c],age[c],r[c],Z[v],age[v],pG,pL,pi_G=.5)
    G=cc.lognorm_pred_and_metrics(f[v],q['m_G'],q['v_G'],y[v])['y_mean']
    L=cc.lognorm_pred_and_metrics(f[v],q['m_L'],q['v_L'],y[v])['y_mean']
    return np.column_stack([G,L,q['w_G']*G+q['w_L']*L,(G+L)/2]),q['w_G']

def check_uci(X,y,f,Z,age,mix,early,late,k,pG,pL,mode):
    r=np.log(np.maximum(y,.5))-np.log(np.maximum(f,.5))
    # every UCI test row is retained. Repeated observations for a mix have equal weight within that mix.
    keys=sorted(late)
    rows=[late[m] for m in keys]
    S=np.zeros((len(y),8));Q=S.copy();N=np.zeros(len(y))
    W=[]; draw_mse=[]; overlaps=0; skipped=0
    for e,l in samples(early,late,'UCI','7d',k,paired=(mode=='paired_pool')):
        if mode=='matched_only' and e!=l:
            skipped+=1; continue
        ec=np.array([early[m] for m in e]); lc=np.array([late[m][0] for m in l])
        used=set(e)
        if mode=='joint_exclusion': used.update(l)
        v=np.array([i for m in keys if m not in used for i in late[m]])
        nleak=len(set(l)-used)
        overlaps+=nleak
        if mode!='legacy': assert not nleak
        a,w7=age_points(ec,v,y,f,Z,r,age,pG,pL)
        b,w28=age_points(lc,v,y,f,Z,r,age,pG,pL)
        W.append([w7,w28])
        E=np.column_stack([a,b])-y[v,None]
        S[v]+=E;Q[v]+=E**2;N[v]+=1
        draw_mse.append((E**2).mean(axis=0))
    assert np.all(N[np.concatenate(rows)]>0)
    # conditional on an evaluation row, decompose MSE across the calibration draws that leave it out.
    def agg(m):
        return np.mean([np.mean(m[ix],axis=0) for ix in rows],axis=0)
    mse=agg(Q/np.maximum(N[:,None],1))
    bias2=agg((S/np.maximum(N[:,None],1))**2)
    var=mse-bias2
    strata={}
    for label,kk in [('all',keys),('shared',[m for m in keys if m in early]),('late_only',[m for m in keys if m not in early])]:
        w=np.zeros(len(y))
        for m in kk: w[late[m]]=1/(len(kk)*len(late[m]))
        mean_error=S/np.maximum(N[:,None],1)
        mse_by_row=Q/np.maximum(N[:,None],1)
        bma_mean_err=w@mean_error[:,[2,6]]
        bma_mse=w@mse_by_row[:,[2,6]]
        scale=(w*f)@(mean_error[:,[0,2,4,6]] + y[:,None])/((w*f)@f)
        strata[label]=dict(n_mixes=len(kk),B0_mean_error_MPa=w@(f-y),BMA_mean_error_MPa_7d=bma_mean_err[0],
                           BMA_mean_error_MPa_28d=bma_mean_err[1],BMA_MSE_7d=bma_mse[0],BMA_MSE_28d=bma_mse[1],
                           best_scalar_for_description=(w*f)@y/((w*f)@f),G_factor7=scale[0],BMA_factor7=scale[1],
                           G_factor28=scale[2],BMA_factor28=scale[3])
    names=[f'{m}_{t}' for t in ('7d','28d') for m in ('G','L','BMA','half')]
    return dict(strata=strata,draws=len(W),skipped=skipped,overlapping_keys=overlaps,mean_w_G_7d=float(np.mean(W,axis=0)[0]),mean_w_G_28d=float(np.mean(W,axis=0)[1]),
                mix_equal_MSE=dict(zip(names,mse)),draw_mean_MSE=dict(zip(names,np.mean(draw_mse,axis=0))),
                squared_mean_error=dict(zip(names,bias2)),within_row_variance=dict(zip(names,var)),
                BMA_28d_minus_7d=dict(mix_equal_MSE=mse[6]-mse[2],squared_mean_error=bias2[6]-bias2[2],
                                     variance=var[6]-var[2]))
def main():
    assert os.environ.get('PYTHONHASHSEED')=='0'
    d=cc.load_harmonized_v11(dedup_uci=True)
    source=d['ds']=='BCCD';target=d['ds']=='UCI'
    X,y,age,mix=[d[v][target] for v in ('X_com','y','age','mix_10')]
    B=d['X_com'][source];idx=d['mix_idx_com']
    f,_=cc.fit_predict_base(B,d['y'][source],X,family='HGB',seed=42)
    _,Z=cc.impute_scale(B[:,idx],X[:,idx])
    old=json.loads((ROOT.parent/'v11_crossage/results/v11_1_e4_external.json').read_text(encoding='utf-8'))
    pars=old['bccd_source_params']
    gx,us=[cc.load_external_csv(c) for c in ['GXRB','USDOT']]
    out={'F3':{},'overlap':{},'UCI':{},'max_abs_error_legacy_replay':0.0}
    for c,ag,mi in [('UCI',age,mix),('GXRB',gx['age'],gx['mix_10']),('USDOT',us['age'],us['mix_10'])]:
        out['overlap'][c]={};out['F3'][c]={}
        for wn,h in old['corpora'][c]['horizons'].items():
            early,late=maps(ag,mi,wn)
            data=out['overlap'][c][wn]={}
            out['F3'][c][wn]={}
            for kk,src in h['distinct_mix'].items():
                k=int(kk[1:])
                mixes=[len(set(l)-set(e)) for e,l in samples(early,late,c,wn,k)]
                data[kk]=dict(n_early=len(early),n_paired=len(set(early)&set(late)),n_28=len(late),
                              n_draws=len(mixes),overlapping_draws=int(np.count_nonzero(mixes)),overlapping_keys=int(sum(mixes)))
                out['F3'][c][wn][kk]={metric:{name:sc[metric] for name,sc in src['methods'].items()} for metric in ('mix_equal_MSE','draw_mean_MSE')}
                if c=='UCI' and wn=='7d':
                    paired=out['UCI'][kk]={}
                    for mode in ['legacy','matched_only','joint_exclusion','paired_pool']:
                        paired[mode]=check_uci(X,y,f,Z,age,mix,early,late,k,pars['cahm_G'],pars['cahm_L'],mode)
                    for m1,m2 in [('B4','BMA_28d'),('CAHM_BMA','BMA_7d'),('CAHM_L','L_7d'),('CAHM_G','G_7d')]:
                        for met in ('mix_equal_MSE','draw_mean_MSE'):
                            err=abs(paired['legacy'][met][m2]-src['methods'][m1][met])
                            out['max_abs_error_legacy_replay']=max(out['max_abs_error_legacy_replay'],err)
                            assert err<1e-8,(kk,m1,met,err)
                    print(kk,paired["paired_pool"]["strata"],flush=True)

    print(out['max_abs_error_legacy_replay'])
    (ROOT/'results/a_b4.json').write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf8')
if __name__=='__main__': main()

