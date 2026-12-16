"""Post-result extension. Enumerate triplets in the BCCD archive only.
The predictor of marginal benefit has no access to a 28-day measurement."""
import c_bccd as b
from transfer import *
import json,math
from collections import defaultdict
def estimates(z,F):
    # z is the vector of early ratios minus one. F is base strength at target ages.
    u=F**2;n=len(F)
    H=(z[:,None]-z[None,:])**2*.5*(u.sum()-u[:,None]-u[None,:])/(n-2)
    j,l,r=np.array(list(combinations(range(n),3)),dtype=int).T
    return (H[j,l]+H[j,r]+H[l,r])/36
def run():
    b.init()
    log=defaultdict(list);worst=0.;gaps=[];triples=0;worst2=0.
    for fr in b.folds:
        rep,fi,te=fr['rep'],fr['fold'],fr['te_idx']
        for s in sorted(set(b.g[te])):
            ind=np.flatnonzero(b.g[te]==s);I=te[ind]
            u,w=pairs(b.age[I],b.mix[I])
            if len(u)<7:continue
            F=fr['pred_te'][ind];f28=b.gg[rep,fi]['f28_te'][ind]
            z=design(b.y[I[u]],F[u],f28[u],b.age[I[u]])
            es=estimates(z[:,1],F[w])
            if rep==0:triples+=len(es)
            mom=moments(z,F[w],b.y[I[w]])
            q=[0.,1.,0.]
            delta=score(mom,q,3)-score(mom,q,4)
            assert delta>0
            worst=max(worst,abs(es.mean()-delta))
            if len(u)<=9 and rep==0:
                def enumerate_loss(k):
                    idx=np.array(list(combinations(range(len(u)),k)))
                    pred=F[w][None,:]*(1+z[idx,1].mean(1)[:,None])
                    choose=np.ones_like(pred,bool)
                    choose[np.arange(len(idx))[:,None],idx]=False
                    return ((pred-b.y[I[w]][None,:])**2)[choose].mean()
                gaps.append(abs(enumerate_loss(3)-enumerate_loss(4)-es.mean()))
            ratio=es/delta
            log[s].append([len(u),delta,np.median(ratio),ratio.std(),np.mean(ratio<.5),np.mean(ratio>2),np.mean(abs(ratio-1)),np.quantile(ratio,.1),np.quantile(ratio,.9)])
    assert worst<1e-8 and max(gaps)<1e-8 and all(len(v)==20 for v in log.values())
    names=['mixes','saving','median_ratio','cv','below_half','above_double','mare','p10_ratio','p90_ratio']
    ss={k:dict(zip(names,np.mean(z,0))) for k,z in sorted(log.items())}
    res=dict(level='Exploratory, derived after D. BCCD only.',n=len(ss),triples_per_repeat=triples,repeats=20,fold_study_count=sum(map(len,log.values())),max_gap=worst,small_n=len(gaps),max_enumeration_gap=max(gaps),studies=ss)
    for nm in names:
        a=[v[nm] for v in ss.values()]
        res[nm]=dict(mean=np.mean(a),median=np.median(a),q25=np.quantile(a,.25),q75=np.quantile(a,.75),min=min(a),max=max(a))
    res.update(p_under=100*res['below_half']['mean'],p_over=100*res['above_double']['mean'])
    print({k:v for k,v in res.items() if k not in ('studies',*names) or k in ('saving','cv')})
    (R/'marginal.json').write_text(json.dumps(res,indent=2,allow_nan=False),encoding='utf8')
if __name__=='__main__':run()
