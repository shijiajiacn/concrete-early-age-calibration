"""v11.2 C5 and P2 algebra checks. Read only reproduced BCCD fits and fixed parameters.
No external responses are used. Results are conditional on the fitted base predictions.
Run with PYTHONHASHSEED=0. The --self-test option uses artificial parameters only.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
import json
import math
import pickle
import sys
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2, t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code_repro"))
import cahm_core as cc
from exp_e1_crossage_structure import dominant_scm_class

R = ROOT / "results"
B = 10000
def summarize(x):
    a = np.asarray(x, float)
    return dict(n=len(a), mean=float(a.mean()), median=float(np.median(a)),
                sd=float(a.std()), iqr=np.quantile(a,[.25,.75]).tolist(),
                min=float(a.min()), max=float(a.max()))

def read_json(name):
    return json.loads((R / name).read_text(encoding="utf-8"))

def theory_one(p, horizon=20):
    # m counts the earlier age. t1,t2 below denote variances.
    a,b,c = p['Sigma_aa'],p['Sigma_ab'],p['Sigma_bb']
    t1,t2 = p['sig2'][:2]
    s1,s2 = math.sqrt(t1),math.sqrt(t2)
    g1,g2 = 1-math.sqrt(28/3),-1.0
    h = g2-g1
    d = a*c-b*b
    c1,c2 = a+b*g1,a+b*g2
    assert a>0 and d>0 and t1>0 and t2>0
    margin = c2*s1-abs(c1)*s2
    assert c2>0 and margin>0, 'Proposition 2 conditions fail'
    K = d*abs(g2)*h
    u,v = c1*t2/K,c2*s1*s2/K
    r = abs(g1)*s2/(abs(g2)*s1)
    alpha = 1/(1+r)
    nc = u+v
    ni = u+.5+math.sqrt(v*v+r*v+.25)
    first = math.floor(ni)+1
    assert min(1,.5/alpha)-1e-10 <= ni-nc <= max(1,.5/alpha)+1e-10
    assert first <= horizon
    P0 = np.linalg.inv(np.array([[a,b],[b,c]]))
    U,V = np.outer([1,g1],[1,g1])/t1,np.outer([1,g2],[1,g2])/t2
    discrete, continuous = [],[]
    errs, diff, kkt = [],[],[]
    q=p["sig2"][2]
    assert 1e-8<q and a+q<.5, "lognormal mean would be clipped"
    predicted_drop=[]
    risk_check=[]
    nodes,weights=np.polynomial.hermite.hermgauss(15)
    # Normalize the uncorrected median f*exp(beta0) to one.
    def risk(var):
        calc=math.exp(2*(a+q))*(-math.expm1(-var-q))
        # Integrate conditional lognormal variance over Gaussian posterior means.
        z=math.sqrt(2*max(0.,a-var))*nodes
        quad=weights@(np.exp(2*z+var+q)*np.expm1(var+q))/math.sqrt(math.pi)
        risk_check.append(float(abs(calc-quad)))
        return calc
    for n in range(1,horizon+1):
        P = P0 + np.arange(n+1)[:,None,None]*U + np.arange(n,-1,-1)[:,None,None]*V
        vals = np.linalg.inv(P)[:,0,0]
        m = alpha*max(0,n-nc)
        continuous.append(m)
        cand = sorted({math.floor(m),math.ceil(m)})
        mi = min(cand,key=lambda j: vals[j])
        brute = int(np.argmin(vals))
        discrete.append(brute)
        predicted_drop.append(100.*(1.-risk(vals[brute])/risk(vals[0])))
        assert mi == brute
        assert bool(mi>0) == bool(n>=first)
        # Independently compare the root identity to directly inverted posterior variances.
        F = (c1*t2-n*K)**2 - c2**2*t1*t2 - d*(t2*a+n*d*g2*g2)*h*h
        gap = F/(d*d*t1*t2*t2*np.linalg.det(P[0])*np.linalg.det(P[1]))
        errs.append(abs((vals[0]-vals[1])-gap))
        diff.append(float(vals[0]-vals[1]))
        w = np.linalg.inv(P0+m*U+(n-m)*V)[:,0]
        derivative = -w@(U-V)@w
        kkt.append(abs(derivative) if m>0 else max(-derivative,0.0))
    assert max(errs)<1e-12 and max(kkt)<1e-12
    assert max(risk_check)<1e-12
    return dict(c1=c1, c2=c2, initial_margin=margin, alpha_inf=alpha, n_cont=nc,
                day28_prior_log_var=a+q, max_abs_risk_quadrature_error=max(risk_check),
                model_expected_MSE_drop_pct_vs_all7=predicted_drop,
                model_expected_drop_at_first_integer_pct=predicted_drop[first-1],
                n_integer_root=ni, root_delay=ni-nc, first_integer=first,
                min_variance_n3=discrete, continuous_n3=continuous, V0_minus_V1=diff,
                max_abs_Vgap_error=float(max(errs)), max_stationarity_error=float(max(kkt)))

def theory_check(gfolds, common):
    rows = []
    for row in gfolds:
        z = theory_one(row["par_cahm_G"])
        assert abs(z["n_cont"]-row["t2_n_cont"])<1e-10
        assert abs(z["alpha_inf"]-row["t2_alpha_inf"])<1e-10
        z.update(rep=row["rep"],fold=row["fold"],v11_grid_first=row["t2_n_int"])
        rows.append(z)
    summary = {k:summarize([row[k] for row in rows]) for k in
               ["initial_margin","c1","c2","n_cont","alpha_inf","n_integer_root",
                "root_delay","first_integer","v11_grid_first","max_abs_Vgap_error",
                "max_stationarity_error","day28_prior_log_var","max_abs_risk_quadrature_error",
                "model_expected_drop_at_first_integer_pct"]}
    summary["model_expected_MSE_drop_pct_vs_all7_by_budget"]={
        str(j+1):summarize([row["model_expected_MSE_drop_pct_vs_all7"][j] for row in rows])
        for j in range(20)}
    v11 = np.array([r["v11_grid_first"] for r in rows])
    dense = np.array([r["first_integer"] for r in rows])
    assert np.all(v11>=dense)
    return dict(budgets=list(range(1,21)),v11_BCCD_grid=[2,4,6,8,10,12,14,20],
                n_BCCD_folds=len(rows), BCCD_summary=summary,
                first_integer_counts={str(k):v for k,v in sorted(Counter(dense.tolist()).items())},
                n_grid_overestimates=int((v11>dense).sum()),max_grid_overestimate=int((v11-dense).max()),
                n_discrete_mismatches=0,BCCD_folds=rows, common_BCCD_fit=theory_one(common))

def loss_grad(theta,X,m,n,ss):
    """Gaussian ML for two random age intercepts with continuous moderators.
    X=(1, standardized study SCM share, standardized study w/b).
    Given study pair effects the rows have independent age-specific errors.
    Fitting means and within-age sums of squares is sufficient for the full likelihood.
    """
    cf = theta[:15].reshape(3,5)
    E,L,a,b,q = (X@cf).T
    s = np.exp(theta[15:])
    T,W = np.exp(a),np.exp(b)
    rho = np.tanh(q)
    C = np.sqrt(T*W)*rho
    A,D = T+s[0]/n[:,0], W+s[1]/n[:,1]
    det = A*D-C*C
    e,l = m[:,0]-E, m[:,1]-L
    z1,z2 = (D*e-C*l)/det,(A*l-C*e)/det
    f = .5*(np.sum(np.log(det)+e*z1+l*z2) + np.sum((n-1)*theta[15:]+ss/s))
    dA,dD,dC = .5*(D/det-z1*z1),.5*(A/det-z2*z2),-C/det-z1*z2
    score = np.stack([-z1,-z2,dA*T+.5*C*dC,dD*W+.5*C*dC,dC*np.sqrt(T*W)*(1-rho*rho)],axis=1)
    grad = (X.T@score).ravel()
    g_noise = np.sum(np.stack([dA,dD],axis=1)*s/n+.5*((n-1)-ss/s),axis=0)
    return float(f), np.r_[grad,g_noise]

def fit_ml(X,m,n,ss,initial=None,fixed=None):
    # Residual scale normalized per age. Numerical box limits are audited.
    bounds = [(-10,10),(-10,10),(-12,8),(-12,8),(-7,7)]+[(-5,5)]*10+[(-12,8)]*2
    if fixed is not None:
        bounds[fixed]=(0.,0.)
    starts = []
    if initial is not None:
        starts.append(initial.copy())
    for guess in ([.1,.7] if initial is None else [.1]):
        init=np.zeros(17)
        init[0:2]=m.mean(axis=0)
        init[2:4]=np.log(np.maximum(m.var(axis=0),.01))
        init[4]=guess
        init[15:]=np.log(np.maximum(ss.sum(0)/(n-1).sum(0),.001))
        starts.append(init)
    fits=[]
    for start in starts:
        if fixed is not None:
            start[fixed]=0.
        fit = minimize(loss_grad,start,args=(X,m,n,ss),jac=True,method='L-BFGS-B',
                       bounds=bounds,options=dict(maxiter=600,ftol=1e-13,gtol=1e-8,maxls=50))
        if fit.success and np.isfinite(fit.fun):
            fits.append(fit)
    if not fits:
        raise ArithmeticError("No converged covariance regression")
    fit = min(fits,key=lambda f:f.fun)
    coef = fit.x[:15].reshape(3,5)
    rhos = np.tanh(X@coef[:,4])
    flags = [i for i,(lo,hi) in enumerate(bounds)
             if i!=fixed and min(fit.x[i]-lo,hi-fit.x[i])<1e-4]
    return fit,flags,int(np.sum(abs(rhos)>.999))

def trend(ages,study_mean_scm,study_mean_wb,residual,ids):
    # Only studies represented at both ages enter this model. Like v11, the
    # early and late rows do not have to share individual mixtures.
    early=(ages>=2.5)&(ages<=3.5)
    late=(ages>=25)&(ages<=31)
    paired=sorted(set(ids[early])&set(ids[late]))
    N = len(paired)
    z=np.array([[study_mean_scm[s],study_mean_wb[s]] for s in paired])
    X=np.column_stack([np.ones(N),(z-z.mean(0))/z.std(0)])
    m,n,ss=(np.empty((N,2)) for _ in range(3))
    scales=np.empty(2)
    for j,mask in enumerate((early,late)):
        scales[j]=residual[mask & np.isin(ids,paired)].std()
        for i,study in enumerate(paired):
            x=residual[mask & (ids==study)]/scales[j]
            m[i,j],n[i,j],ss[i,j]=x.mean(),len(x),np.sum((x-x.mean())**2)
    assert np.all(np.isfinite(X)) and N>17
    best,active,near=fit_ml(X,m,n,ss)
    jack,active_j,near_j=[],[],[]
    for i in range(N):
        keep=np.arange(N)!=i
        fit,flags,nh=fit_ml(X[keep],m[keep],n[keep],ss[keep],initial=best.x)
        jack.append(fit.x)
        active_j.append(flags)
        near_j.append(nh)
    jack=np.array(jack)
    se=np.sqrt((N-1)/N*np.sum((jack-jack.mean(axis=0))**2,axis=0))
    terms={}
    for j,var in enumerate(["SCM","wb"]):
        k=9+5*j
        red,flags,_=fit_ml(X,m,n,ss,initial=best.x,fixed=k)
        assert red.fun>=best.fun-1e-7
        lr=2*max(0,red.fun-best.fun)
        b,ds=best.x[k],se[k]
        crit=t.ppf(.975,N-1)
        lo,hi=b-crit*ds,b+crit*ds
        terms[var]=dict(z_mean=float(z[:,j].mean()),z_sd=float(z[:,j].std()),
            slope_Fisher_per_sd=float(b),se_delete_study=float(ds),ci95=[float(lo),float(hi)],
            p_jackknife_t=float(2*t.sf(abs(b/ds),N-1)),
            p_LR_sensitivity=float(chi2.sf(lr,1)),LR=float(lr),
            null_bounds=flags,leave_one_out_range=[float(jack[:,k].min()),float(jack[:,k].max())],
            fitted_rho_at_minus1SD_mean_plus1SD=np.tanh(best.x[4]+np.arange(-1,2)*b).tolist())
    order=sorted(terms,key=lambda k:terms[k]["p_jackknife_t"])
    last=0.
    for i,k in enumerate(order):
        last=min(1.,max(last,(len(order)-i)*terms[k]["p_jackknife_t"]))
        terms[k]["p_Holm"]=last
    return dict(n_paired_studies=N, n_records_by_age=n.sum(0).astype(int).tolist(),
        age_residual_scales=scales.tolist(),terms=terms,
        fitted_coefficients=best.x.tolist(),negative_log_likelihood_wo_constants=float(best.fun),
        n_parameters=len(best.x), active_bounds=active, n_studies_abs_rho_gt_0999=near,
        n_leave_one_out_any_bound=sum(bool(x) for x in active_j),
        n_leave_one_out_any_abs_rho_gt_0999=sum(v>0 for v in near_j),
        note="Post hoc. Bivariate random-intercept Gaussian ML. Fitted mean at each age, log between-study variances and Fisher correlation each linear in both standardized covariates. Residual variance constant within age. Jackknife SE with two-sided t reference (paired studies minus one df) and two-test Holm correction. LR sensitivity is unadjusted. Conditional on cross-fitted predictions.")


def rates_one(age,y,mix,ii):
    if not (np.any((age[ii]>=25)&(age[ii]<=31)) and np.any(age[ii]<=15)):
        return None,None
    by=defaultdict(list)
    for i in ii:
        by[mix[i]].append(i)
    gvals,ratios,day7=[],[],[]
    for idx in by.values():
        ref=[y[j] for j in idx if 25<=age[j]<=31]
        if not ref:
            continue
        y28=float(np.mean(ref))
        for j in idx:
            if 25<=age[j]<=31:
                continue
            gt=float(cc.g_mc2010(np.array([age[j]]))[0])
            if abs(gt)>.05 and y[j]>.5 and y28>.5:
                gvals.append(gt)
                ratios.append(math.log(float(y[j])/y28))
                day7.append(6<=age[j]<=8)
    def calc(sel):
        x=np.array(gvals)[sel]
        z=np.array(ratios)[sel]
        if len(x)<2:
            return None
        return float((x@z)/(x@x))
    return calc(slice(None)),calc(np.asarray(day7,bool))

def rate_stats(vals,key):
    v=np.asarray(vals,float)
    out=summarize(v)
    if len(v)<8:
        out.update(level="Descriptive",ci95_mean=None,ci95_median=None)
    else:
        bs=cc.rng_for("v11.2_C5_sobs_"+key).choice(v,(B,len(v)),replace=True)
        out.update(level="Exploratory",ci95_mean=np.quantile(bs.mean(1),[.025,.975]).tolist(),
                   ci95_median=np.quantile(np.median(bs,axis=1),[.025,.975]).tolist())
    return out

def rates_by_class(d,studies,scm,legacy):
    summary={}
    for s,ii in studies.items():
        cls=dominant_scm_class(*[float(d[k][ii].mean()) for k in
             ("fa_frac","slag_frac","sf_frac","cc_ls_frac")],scm[s])
        full,only7=rates_one(d['age'],d['y'],d['mix_d1'],ii)
        summary[s]=dict(group=cls,s_obs=full,s_7_only=only7)
    out={}
    for key in ["s_obs","s_7_only"]:
        by=defaultdict(list)
        excluded,miss=0,0
        for j in summary.values():
            if j[key] is None:
                miss+=1
            elif 0<j[key]<1.5:
                by[j['group']].append(j[key])
            else:
                excluded+=1
        sk={k:rate_stats(v,key+"_"+k) for k,v in sorted(by.items())}
        out[key]=dict(groups=sk,n_included=sum(len(v) for v in by.values()),
                       n_insufficient=miss,n_outside_0_1p5=excluded)
    for k,row in legacy['by_dominant_scm_class'].items():
        now=out['s_obs']['groups'][k]
        assert now['n']==row['n_studies']
        assert abs(now['mean']-row['s_obs_mean'])<1e-12
        assert abs(now['median']-row['s_obs_median'])<1e-12
    out.update(reference_coefficients=legacy['mc2010_reference_s'], B=B,
       note="Study bootstrap percentile CIs for mean and median conditional on class. n<8 has IQR only. Legacy v11 s_obs uses all qualifying non-reference ages, including late ages. s_7_only restricts to 6-8 d. At least two ratios, 0<s<1.5. Dominant SCM is not a cement grade.")
    return out

def matched(d,studies,r):
    records=[]
    IDs=[]
    for s,ii in studies.items():
        by=defaultdict(list)
        for i in ii:
            by[d['mix_d1'][i]].append(i)
        for key,idx in sorted(by.items()):
            x=d['age'][idx]
            js=[r[idx][(x>=a)&(x<=b)] for a,b in ((2.5,3.5),(6,8),(25,31))]
            if all(len(q) for q in js):
                records.append([float(q.mean()) for q in js])
                IDs.append(s)
    g=np.array(IDs)
    M=np.array(records)
    L=sorted(set(IDs))
    S=np.array([M[g==s].mean(axis=0) for s in L])
    def pair_reml(A,gr):
        out=[]
        for j,t1 in enumerate([3.,7.]):
            p=cc.fit_bivariate_reml_exact(A[:,[j,2]].ravel(),
                 np.tile([t1,28.],len(gr)),np.repeat(gr,2),cc.AGE_WINDOWS[f'{int(t1)}d'])
            out.append(p)
        return out
    model=pair_reml(M,g)
    remldiff=model[1]["rho"]-model[0]["rho"]
    jk=[]
    for s in L:
        keep=g!=s
        p=pair_reml(M[keep],g[keep])
        jk.append([p[0]["rho"],p[1]["rho"],p[1]["rho"]-p[0]["rho"]])
    jk=np.asarray(jk)
    se=jk.std(0)*math.sqrt(len(L)-1)
    center=np.array([model[0]["rho"],model[1]["rho"],remldiff])
    interval=np.array([center-t.ppf(.975,len(L)-1)*se,center+t.ppf(.975,len(L)-1)*se]).T
    def contrast(z):
        q=z-z.mean(axis=-2,keepdims=True)
        q=q/np.sqrt(np.sum(q*q,axis=-2,keepdims=True))
        a=np.sum(q[...,0]*q[...,2],axis=-1)
        b=np.sum(q[...,1]*q[...,2],axis=-1)
        return np.stack([a,b,b-a],axis=-1)
    values=contrast(S)
    bs=cc.rng_for("v11.2_C5_paired_3728").integers(0,len(L),size=(B,len(L)))
    pct=np.quantile(contrast(S[bs]),[.025,.975],axis=0).T
    return dict(n_studies=len(L),n_mixes=len(IDs),B=B,
          order=["rho3_28","rho7_28","rho7_28_minus_rho3_28"],
          reml= center.tolist(),reml_jackknife_t_ci95=interval.tolist(),
          reml_abs_rho_gt_0999=[bool(p['boundary_hit']) for p in model],
          reml_LOO_boundaries=(np.abs(jk[:,:2])>.999).sum(0).tolist(),
          study_means_Pearson=values.tolist(),Pearson_bootstrap_ci95=pct.tolist(),
          note="Identical complete 3/7/28-day mixtures for both correlations. Average repeated log residuals first within each study-mix-age. REML refers to random intercepts, with untruncated delete-study jackknife t intervals. Raw Pearson refers to observed study means, with paired whole-study bootstrap percentile intervals. Conditional on OOF predictions.")

def e1_checks(e1,d,r,studies,scm,wb):
    age=d["age"]
    gr=d["g"]
    cor=e1["pairwise_corr_matrix_7x7"]
    matrix=np.array([[cor[k][j] for j in cor] for k in cor])
    vals=np.linalg.eigvalsh(matrix)
    edges=[]
    for wn,table in e1["stratified_rho"].items():
        for group,bins in table.items():
            if isinstance(bins,dict):
                for name,point in bins.items():
                    if point.get("boundary_hit"):
                        edges.append(dict(age=wn,group=group,stratum=name,
                            rho=point["rho_log"],n=point["n_paired_studies"]))
    max_diff=0.
    for wn in ('3d','7d'):
        lo,hi=cc.AGE_WINDOWS[wn]
        paired=sorted(set(gr[(age>=lo)&(age<=hi)])&set(gr[(age>=25)&(age<=31)]))
        for var,mean in [('scm',scm),('wb',wb)]:
            x=np.array([mean[s] for s in paired])
            q=np.quantile(x,[1/3,2/3])
            rank=np.searchsorted(q,x,side="left")
            cells=e1["stratified_rho"][wn][var+"_terciles"]
            for j,(label,point) in enumerate(cells.items()):
                keep=np.isin(gr,np.array(paired)[rank==j])
                check=cc.fit_bivariate_reml_exact(r[keep],age[keep],gr[keep],(lo,hi))
                max_diff=max(max_diff,abs(check["rho"]-point["rho_log"]))
    assert max_diff<1e-8
    return dict(eigenvalues=vals.tolist(),n_negative=int((vals<0).sum()),
       interpretation="Independently fitted bivariate REML entries cannot be treated as one joint covariance matrix. No such matrix enters prediction.",
       unstratified_boundary=[k for k,w in e1['vs_28d_detailed'].items() if w["boundary_hit"]],
       stratified_boundary=edges,
       maximum_abs_difference_12_tercile_refits=max_diff)

def self_test():
    rng=cc.rng_for("v11.2_C5_gradient_test")
    N=62
    X=np.column_stack([np.ones(N),rng.normal(size=(N,2))])
    m=rng.normal(size=(N,2))
    n=rng.integers(3,10,size=(N,2))
    ss=(n-1)*rng.uniform(.2,1.1,size=(N,2))
    theta=.2*rng.normal(size=17)
    grad=loss_grad(theta,X,m,n,ss)[1]
    h=1e-5
    num=np.array([(loss_grad(theta+h*e,X,m,n,ss)[0]-loss_grad(theta-h*e,X,m,n,ss)[0])/(2*h)
                   for e in np.eye(17)])
    assert np.max(abs(grad-num))<1e-6
    fit,active,near=fit_ml(X,m,n,ss)
    assert fit.success
    for b in (-.002,.001):
        theory_one(dict(Sigma_aa=.045,Sigma_ab=b,Sigma_bb=.015,sig2=[.11,.04,.035]))
    print("Synthetic gradient and allocation checks passed.")

def main():
    assert os.environ.get("PYTHONHASHSEED") in ("0","1")
    sha,sha1=cc.check_prereg_lock(),cc.check_prereg_v11_1_lock()
    with (R/"cache_outer_20x5.pkl").open("rb") as f:
        outer=pickle.load(f)
    with (R/"cache_cahm_g_20x5.pkl").open("rb") as f:
        global_fit=pickle.load(f)
    assert sha==outer["prereg_sha256"]==global_fit["prereg_v11_sha256"]
    assert sha1==global_fit["prereg_v11_1_sha256"]
    shared=read_json("v11_1_e4_external.json")["bccd_source_params"]["cahm_G"]
    theory=theory_check(global_fit["folds"], shared)
    print("Initial all-budget check",theory['first_integer_counts'],flush=True)
    e1=read_json("e1_crossage_structure.json")
    assert sha==e1['prereg_sha256']
    raw=cc.load_harmonized_v11(dedup_uci=True)
    d={k:v[raw['ds']=='BCCD'] for k,v in raw.items() if isinstance(v,np.ndarray)}
    g=d['g']
    pred,count=np.zeros(len(g)),np.zeros(len(g),int)
    for row in outer["folds"]:
        pred[row["te_idx"]]+=row["pred_te"]
        count[row["te_idx"]]+=1
    assert len(g)==e1["n_bccd_rows"] and np.all(count==20)
    r=np.log(np.maximum(d["y"],.5))-np.log(np.maximum(pred/count,.5))
    studies={s:np.flatnonzero(g==s) for s in sorted(set(g))}
    scm={s:float(np.mean(d["scm_ratio"][idx])) for s,idx in studies.items()}
    wb={s:float(np.mean(d["wb"][idx])) for s,idx in studies.items()}
    out=dict(level="Exploratory / post hoc",v11=sha,v11_1=sha1,
             proposition2=theory,
             pairwise_audit=e1_checks(e1,d,r,studies,scm,wb),
             rate_stats=rates_by_class(d,studies,scm,e1["meta_regression"]),
             trends=trend(d["age"],scm,wb,r,g))
    print("Trend tests",out["trends"]["terms"],flush=True)
    out["matched_3728"]=matched(d,studies,r)
    print("Matched",out["matched_3728"],flush=True)
    (R/"c_trends.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding='utf8')

if __name__=="__main__":
    if "--self-test" in sys.argv:
        self_test()
    else:
        main()

