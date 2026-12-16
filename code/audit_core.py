"""Numerical part of the v11.2 audit. No new-study data, labels or scores are read.

Run with PYTHONHASHSEED=0. The two isolated workers refit only on BCCD, after
the historical ingredient overlap filter in load_harmonized_v11. They import
train as a function and never invoke its pre-lock file-writing entry point.
"""
import os, sys
sys.dont_write_bytecode = True
for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[var] = '1'
from pathlib import Path
import hashlib, json, pickle, struct, subprocess, math
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from transfer import V, R, cc, design, update, pairs, projection

def read(name):
    return json.loads((R / (name + '.json')).read_text('utf-8'))

def check(condition, description):
    if not condition:
        raise AssertionError(description)

def digest(obj):
    """Hash numeric bits and all shape, type, ordering and key information."""
    h = hashlib.sha256()
    def put(x):
        if isinstance(x, np.ndarray):
            check(x.dtype.kind in 'bfiuc', 'Expected numeric array')
            put((x.dtype.str, x.shape))
            h.update(np.ascontiguousarray(x).tobytes())
        elif isinstance(x, dict):
            h.update(b'{')
            for k in sorted(x):
                put(k)
                put(x[k])
            h.update(b'}')
        elif isinstance(x, (list, tuple)):
            h.update(b'[')
            for y in x:
                put(y)
            h.update(b']')
        elif isinstance(x, (float, np.floating)):
            h.update(b'F' + struct.pack('>d', x))
        else:
            h.update(json.dumps(x, ensure_ascii=True).encode('ascii') + b'\0')
    put(obj)
    return h.hexdigest()

def records():
    a = cc.load_harmonized_v11()
    m = a['ds'] == 'BCCD'
    return tuple(a[key][m] for key in ('X_com', 'y', 'age', 'g', 'mix_d1'))

def seed_replay():
    import freeze_models as freeze
    from transfer import oof_both
    x,y,age,g,mix = records()
    check(len(y)==8260 and len(set(g))==251, 'BCCD scope')
    # Recalculate both actual-age and 28-day out-of-fold predictions independently.
    o,p = oof_both(x,y,g,42,'e4_bccd_oof',cc.COMMON_FEATURES_EXT)
    fresh = freeze.train()
    ref = pickle.loads((V / 'data/models_bccd.pkl').read_bytes())
    theta = {k:fresh[k] for k in ('pars','transfer')}
    locked = read('c_frozen')
    check(digest(theta)==digest(locked), 'BCCD parameter bits disagree with c_frozen.json')
    check(digest(theta)==digest({k:ref[k] for k in theta}), 'BCCD parameter bits disagree with model')
    for k in ('Xref','ix'):
        check(digest(fresh[k])==digest(ref[k]), 'BCCD '+k+' changed')
    x28=x.copy()
    x28[:,cc.COMMON_FEATURES_EXT.index('age_days')] = 28
    x28[:,cc.COMMON_FEATURES_EXT.index('log_age')] = np.log(28.)
    base = [fresh['base'].predict(z) for z in (x,x28)]
    check(digest(base)==digest([ref['base'].predict(z) for z in (x,x28)]), 'BCCD HGB predictions changed')
    # This probes the fitted update and keyed sampling on old training studies.
    # It is a numerical reproducibility check, not an out-of-sample evaluation.
    probes=[]
    for s in sorted(set(g.tolist())):
        I = np.flatnonzero(g==s)
        a,b = pairs(age[I],mix[I])
        if len(a)<6:
            continue
        ci = cc.rng_for('F-BCCD|'+s).choice(len(a),size=3,replace=False)
        C = I[a[ci]]
        T = I[b[np.setdiff1d(np.arange(len(b)),ci)]]
        z = design(y[C],o[C],p[C],age[C]).mean(0)
        pred = update(o[T],z,theta['transfer']['b'])
        probes.append((s,C,T,pred,projection(y[T],o[T],pred)))
    check(len(probes)==theta['transfer']['n'], 'Missing BCCD studies in audit probe')
    return dict(rows=len(y),studies=len(set(g)),probe_studies=len(probes),
                locked_parameter_match=True, locked_model_prediction_match=True,
                sha256=dict(parameters=digest(theta),reference=digest(fresh['Xref']),
                            hgb_fitted=digest(base),oof=digest([o,p]),linear_probe=digest(probes)))

def seeded():
    def worker(seed):
        env=dict(os.environ, PYTHONHASHSEED=str(seed), PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1')
        out=subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()),'--seed-replay'],
                           env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding='utf-8')
        check(out.returncode==0, f'BCCD replay failed at seed {seed}. {out.stderr[-1800:]}')
        return json.loads(out.stdout.strip().splitlines()[-1])
    with ThreadPoolExecutor(max_workers=2) as pool:
        a,b=pool.map(worker,[0,1])
    check(a==b, 'BCCD refits differ across PYTHONHASHSEED')
    return dict(seeds=[0,1],bitwise_identical=True,scope='BCCD common-feature refits, including 5-fold OOF, all frozen numerical parameters, HGB predictions and linear update probes. No D replay.',**a)

def minimum(M):
    check(np.isfinite(M).all() and np.max(np.abs(M-M.T))<1e-10,'nonfinite or asymmetric covariance')
    return float(np.linalg.eigvalsh(M)[0])

def covariance():
    """Check fitted structural matrices and reconstruct full held-out study blocks."""
    d=cc.load_harmonized_v11()
    m=d['ds']=='BCCD'
    age,g=d['age'][m],d['g'][m]
    def key(f):
        return f['rep'],f['fold']
    def folds(stem):
        return {key(f):f for f in pickle.loads((R/(stem+'.pkl')).read_bytes())['folds']}
    outer=folds('cache_outer_20x5')
    cached_g=folds('cache_cahm_g_20x5')
    fitted={key(f):f for f in read('c_bccd_fits')}
    check(set(outer)==set(cached_g)==set(fitted)=={(i,j) for i in range(20) for j in range(5)},'fold IDs')
    for rep in range(20):
        idx=np.concatenate([outer[rep,j]['te_idx'] for j in range(5)])
        check(np.array_equal(np.sort(idx),np.arange(len(age))),'outer coverage')
    a=defaultdict(lambda:defaultdict(list))
    def log(name,what,v):
        check(math.isfinite(v),name+' '+what)
        a[name][what].append(float(v))
    for key_,f in outer.items():
        ft=fitted[key_]
        ps=dict(ft['pars'],B3=f['par_icm'])
        check(ps['CAHM_L']==f['par_cahm'] and ps['CAHM_G']==cached_g[key_]['par_cahm_G'],'parameter mismatch')
        log('linear','normal_eigenvalue',minimum(np.array(ft['transfer']['H'])+np.array(ft['transfer']['V'])/3))
        te=f['te_idx']
        z=f['Z_te']
        check(not (set(g[te]) & set(np.delete(g,te))), 'training and test share a study')
        for name,p in ps.items():
            log(name,'train_observation',p['min_eig_train_blocks'])
            log(name,'noise',min(p['sig2']))
            if name=='B3':
                for k in ['B_off','B_loc']:
                    log(name,k,minimum(np.array(p[k])))
            else:
                S=np.array([[p['Sigma_aa'],p['Sigma_ab']],[p['Sigma_ab'],p['Sigma_bb']]])
                log(name,'structural',minimum(S))
                rho=S[0,1]/math.sqrt(S[0,0]*S[1,1])
                check(abs(rho-p['rho_ab'])<1e-10,name+' correlation')
                log(name,'abs_rho',abs(rho))
                check(p['tau_loc2']>=0 and p['ell_g']>0 and p['ell_x']>0,'kernel parameter domain')
        for nm in ['add','log']:
            for w,p in f['par_b2_'+nm].items():
                name='B2_'+nm+'_'+w
                S=np.array([[p['tau_EE'],p['tau_E28']],[p['tau_E28'],p['tau_2828']]])
                log(name,'structural',minimum(S))
                # Z S Z^T is PSD. The noise bound holds for every calibration set.
                log(name,'noise',min(p['sig_E'],p['sig_28']))
                log(name,'abs_rho',abs(p['rho']))
                log(name,'boundary',int(p['boundary_hit']))
        # Any calibration subset is a principal submatrix of one of these full blocks.
        fold_min=float('inf')
        for s in np.unique(g[te]):
            ix=np.flatnonzero(g[te]==s)
            Z,ages=z[ix],age[te[ix]]
            bk=cc.age_icm_bucket(ages)
            ng=cc.age_nugget_group(ages)
            for name,p in ps.items():
                if name=='B3':
                    B=np.array(p['B_off'])[np.ix_(bk,bk)]
                    L=np.array(p['B_loc'])[np.ix_(bk,bk)]
                    K=B+L*cc._matern32(cc.cdist(Z,Z),p['ell_x'])[0]
                else:
                    K=cc.cahm_kernel_matrix(Z,ages,Z,ages,p)
                # Repeated inputs and finite rank can make the latent Gram singular.
                # Check PSD up to a scale-adjusted eigensolver tolerance.
                norm=max(1.,len(K)*float(np.max(np.abs(np.diag(K)))))
                lo=minimum(K)
                check(lo>=-1e-12*norm, f'{name} latent covariance is indefinite')
                log(name,'latent',lo)
                K[np.diag_indices(len(ages))]+=np.asarray(p['sig2'])[ng]
                v=minimum(K)
                log(name,'test_observation',v)
                if name!='B3':
                    fold_min=min(fold_min,v)
        check(abs(fold_min-ft['min_eig'])<1e-10,'stored test eigenvalue mismatch')
    summary={}
    for name,D in sorted(a.items()):
        out={}
        for k,vals in D.items():
            blocks=k in ('latent','test_observation')
            check(len(vals)==(20*251 if blocks else 100),f'{name} {k} coverage')
            if k=='abs_rho':
                out['max_abs_rho']=max(vals)
                for t in (.99,.999,.9999):
                    out['n_abs_rho_gt_'+str(t)]=sum(v>t for v in vals)
            elif k=='boundary':
                out['n_optimizer_boundary_flags']=int(sum(vals))
            else:
                if k!='latent':
                    check(min(vals)>0,f'{name} {k} nonpositive')
                out['min_'+k]=min(vals)
        summary[name]=out
    return dict(n_folds=100,n_study_blocks_per_kernel=5020,
                models=summary,positive=True,
                scope='Structural covariance eigensystems recomputed. Train observation minima recorded by fit. Test blocks recomputed from all held-out rows. B2 observation positivity follows from its positive noise bound. Latent study Gram matrices are PSD, not necessarily PD. Correlation cutoffs describe proximity to a boundary only.')

def matched_b4():
    """Use the B4-valid study support, since two historical 1-day cells lack one study each."""
    file=V/'logs/c_bccd_raw.pkl'
    check(file.exists(),'Need logs/c_bccd_raw.pkl from c_bccd.py for two legacy B4 support checks')
    a=pickle.loads(file.read_bytes())
    _,_,age,g,mix=records()
    avg=defaultdict(lambda:defaultdict(list))
    for fit,rows,_ in a:
        for cohort,cell,s,score in rows:
            if cohort=='distinct' and cell in ('1d_k3','1d_k5'):
                avg[cell][s].append(score['CAHM_BMA'][0])
    out={}
    for name,x in avg.items():
        k=int(name[-1])
        valid=[]
        for s,vals in x.items():
            check(len(vals)==20, 'incomplete BCCD repeat support')
            def keys(w):
                lo,hi=cc.AGE_WINDOWS[w]
                return set(mix[(g==s)&(age>=lo)&(age<=hi)])
            late,early=keys('28d'),keys('1d')
            # See exp_v11_1_e2_e5.py, B4 fallback and distinct eligibility.
            if len(late)>=k+3 or len(late & early)>=k:
                valid.append(float(np.mean(vals)))
        out[name]=dict(n_total=len(x),n_paired=len(valid),BMA_common_MSE=float(np.mean(valid)))
    return out

def paired():
    errors=defaultdict(list)
    def equal(test,a,b):
        e=abs(a-b)
        check(math.isfinite(e) and e<1e-9,f'{test} discrepancy {e}: {a} vs {b}')
        errors[test].append(e)
    def cells(x):
        if isinstance(x,dict):
            if isinstance(x.get('mse'),dict):
                yield x
            for v in x.values():
                yield from cells(v)
    for name in ['c_bccd','c_external','c_e4b']:
        d=read(name)
        for p in cells(d):
            mse=p['mse']
            for m,v in p['gain_scale'].items():
                equal(name+'_projection',mse['B0']-mse[m],v+p['gain_orth'][m])
            for key,v in p.get('paired',{}).items():
                left,right=key.split('-')
                equal(name+'_paired',v['delta'],mse[left]-mse[right])
            for base in ['B0','B1b']:
                for m,v in p.get('delta_vs_'+base,{}).items():
                    equal(name+'_versus_'+base,v,mse[m]-mse[base])
            for m,v in p.get('paired_BMA_minus',{}).items():
                equal(name+'_paired_BMA',v['delta'],mse['CAHM_BMA']-mse[m])
    # Formula for the uniform paired BCCD cohort, without simulation.
    p=read('c_bccd')['paired_population']
    equal('c_budget_risk',p['B1b3']-p['b0'],p['H_minus_2q']+p['V']/3)
    allocation=read('c_allocation')
    for group in ('BCCD','BCCD_12paired','BCCD_fixed20','UCI','USDOT'):
        for budget,d in allocation[group].items():
            methods=d['methods']
            for m,p in methods.items():
                for v in p['fixed_n3_curve']+[p['theory'],p['all7'],p['all3']]:
                    equal('c_allocation_projection',v['MSE'],v['level_loss']+v['shape_energy']-v['twice_alignment']+v['residual_floor'])
                equal('c_allocation_minimum',p['emp_min'],min(v['MSE'] for v in p['fixed_n3_curve']))
                equal('c_allocation_minus_min',p['theory_minus_min'],p['theory']['MSE']-p['emp_min'])
                for k,v in p['theory_minus_all7'].items():
                    equal('c_allocation_minus_all7',v,p['theory'][k]-p['all7'][k])
            for label,diff in d['contrasts'].items():
                method,rule=label.split('_minus_')[1].split('_')
                method='CAHM_G' if method=='G' else method
                for k,v in diff.items():
                    equal('c_allocation_bma',v,methods['CAHM_BMA']['theory'][k]-methods[method][rule][k])
    special=matched_b4()
    unavailable=0
    undefined=[]
    for tag,ref in [('v11','CAHM'),('v11_1','CAHM_BMA')]:
        prefix='' if tag=='v11' else tag+'_'
        E2=read(prefix+'e2_main_benchmark')
        for section,rows in E2.items():
            if not section.startswith(('distinct_mix','same_mix','matched_retraining')):
                continue
            for cell,p in rows.items():
                for m,v in p['paired_diffs_'+ref+'_minus'].items():
                    x=p['methods'][ref]['study_equal_MSE']
                    y=p['methods'][m]['study_equal_MSE']
                    if not math.isfinite(y) or not math.isfinite(v['delta_MSE']):
                        check((tag,section,cell,m)==('v11','distinct_mix_full_20x20','1d_k5','B4') and
                              math.isnan(y) and math.isnan(v['delta_MSE']), 'unexpected undefined comparison')
                        undefined.append('v11 distinct 1d_k5 B4 MSE and paired difference undefined. Check v11.1 using common support.')
                        continue
                    n=p['methods'][m].get('n_valid_studies',p['n_studies'])
                    if n!=p['n_studies']:
                        q=special[cell]
                        check(m=='B4' and q['n_total']==p['n_studies'] and q['n_paired']==n,'B4 support mismatch')
                        x=q['BMA_common_MSE']
                    equal(tag+'_E2',v['delta_MSE'],x-y)
        E4=read('e4_external_validation' if tag=='v11' else 'v11_1_e4_external')
        for corp in E4['corpora'].values():
            for h in corp['horizons'].values():
                for cell,p in h['distinct_mix'].items():
                    for m,v in p['paired_'+ref+'_minus'].items():
                        for dk,mk in [('delta_mix_MSE','mix_equal_MSE'),('delta_draw_MSE','draw_mean_MSE')]:
                            if dk in v:
                                equal(tag+'_E4_'+mk,v[dk],p['methods'][ref][mk]-p['methods'][m][mk])
                    rt=p.get('matched_retraining')
                    if rt:
                        unavailable+=len(rt.get('paired_'+ref+'_minus',{}))
        E4b=read('e4b_structural_extrapolation' if tag=='v11' else 'v11_1_e4b_structural')
        for holdout in E4b['holdouts']:
            for p in holdout['horizons'].values():
                for m,v in p.get('paired_'+ref+'_minus',{}).items():
                    equal(tag+'_E4b',v['delta_MSE'],p['methods'][ref]['study_equal_MSE']-p['methods'][m]['study_equal_MSE'])
    E3=read('e3_joint_design')
    for group in ['cohort_T7_3d_7d_28d','cohort_T3_1d_3d_28d']:
        for p in E3[group].values():
            for k,v in p['paired_diffs'].items():
                left,right=k.split('_minus_')
                equal('v11_E3',v['delta_MSE'],p['methods'][left]['study_equal_MSE']-p['methods'][right]['study_equal_MSE'])
    E3b=read('v11_1_theorem2_and_online')
    for corpus in E3b['theorem2_crossover'].values():
        for c in corpus['budgets'].values():
            for p in c.values():
                for m,v in p['paired_minus_all_7d'].items():
                    dk,mk=('delta_mix_MSE','mix_equal_MSE') if 'delta_mix_MSE' in v else ('delta_MSE','study_equal_MSE')
                    equal('v11_1_allocation',v[dk],p['strategies'][m][mk]-p['strategies']['all_7d'][mk])
    for s,p in E3b['online_sequential_trajectory'].items():
        if not s.startswith('BCCD'):
            # Marginal MSE is averaged across draws, but these differences average across mixtures.
            # Test the independent additive identity for all three available links.
            def delta(a,b):
                return p['paired_'+a+'_minus_'+b]['delta_mix_MSE']
            t0,t3,t7='Day0_zero_shot','Day3_3d_only','Day7_cumul_3d_7d'
            equal('v11_1_online_external_transitivity',delta(t7,t0),delta(t7,t3)+delta(t3,t0))
            continue
        for k,v in p.items():
            if not k.startswith('paired_'):
                continue
            left,right=k[len('paired_'):].split('_minus_')
            metric='delta_MSE' if s.startswith('BCCD') else 'delta_mix_MSE'
            equal('v11_1_online',v[metric],p['stages'][left]['CAHM_BMA_MSE']-p['stages'][right]['CAHM_BMA_MSE'])
    return dict(tolerance=1e-9, passed=True, max_error=max(map(max,errors.values())),
                n_identities=sum(map(len,errors.values())),common_support_B4=special,
                unavailable_legacy_matched_retraining=unavailable,undefined_old_v11=undefined,
                limitation='Historical E4 matched-retraining summaries report mix-weighted differences but only draw-weighted marginal means. These contrasts lack comparable marginal means and are not independently identified by subtraction. The old external online trajectories likewise store differently weighted summaries. For these only additive transitivity of the three connected paired differences is checked.',
                tests={k:dict(n=len(v),max_error=max(v)) for k,v in sorted(errors.items())})

def cohort_7d():
    """Count actual support for historical E2 without evaluating any new publication."""
    from exp_v11_1_e2_e5 import build_study_indices
    d=cc.load_harmonized_v11()
    m=d['ds']=='BCCD'
    age,g,z,recipe,X=[d[k][m] for k in ('age','g','mix_d1','mix_10','X_com')]
    lookup=build_study_indices(age,g,z)
    counts=defaultdict(Counter)
    flagged={}
    cohorts=defaultdict(set)
    for s,v in lookup.items():
        h=v['by_early']['7d']
        n,p,t=len(h['e_keys']),len(h['paired_keys']),len(v['m28_keys'])
        eligible={'distinct':n>=3 and t-min(3,p)>=3,'same':p>=3,'paired_population':p>=6}
        for label,ok in eligible.items():
            if not ok:
                continue
            y=counts[label]
            cohorts[label].add(s)
            y['studies']+=1
            y['early_keys']+=n
            y['late_keys']+=t
            y['paired_keys']+=p
            y['additional_early_rows']+=int(np.sum((g==s)&(age>=6)&(age<=8)))-n
            y['additional_late_rows']+=len(v['idx28'])-t
        if not eligible['distinct']:
            continue
        early={i:recipe[h['e_map'][i]] for i in h['e_keys']}
        late={i:recipe[rows[0]] for i,rows in v['m28_to_rows'].items()}
        possible=any(i!=j and x==y for i,x in early.items() for j,y in late.items())
        if not possible:
            continue
        overlaps=0
        for rep in range(20):
            rng=cc.rng_for(f'e2_nested_7d_r{rep}_s{s}')
            for draw in range(20):
                perm=list(h['e_keys'])
                rng.shuffle(perm)
                cal=set(perm[:3])
                target=set(late)-cal
                overlaps+=int(bool({early[i] for i in cal}&{late[j] for j in target}))
        flagged[s]=overlaps
    hist=read('c_bccd')
    for label in ('distinct','same'):
        check(counts[label]['studies']==hist[label]['7d_k3']['n'],'eligibility '+label)
    check(counts['paired_population']['studies']==hist['paired_population']['n'],'paired population eligibility')
    check(cohorts['paired_population']<=cohorts['distinct']<=cohorts['same'],'eligibility nesting')
    check(np.all(age[(age>=6)&(age<=8)]==7) and np.all(age[(age>=25)&(age<=31)]==28),'BCCD age alignment changed')
    # Scope sensitivity using archived predictions. No refitting, model choice or D analysis.
    raw=pickle.loads((V/'logs/c_bccd_raw.pkl').read_bytes())
    by_study=defaultdict(list)
    for ft,rows,_ in raw:
        for cohort,cell,s,score in rows:
            if cohort=='distinct' and cell=='7d_k3':
                by_study[s].append(score)
    check(set(by_study)==cohorts['distinct'] and all(len(rows)==20 for rows in by_study.values()),'raw cell')
    methods=['B0','B1b','linear','CAHM_G','CAHM_L','CAHM_BMA','half','L_mix','scalar']
    def mean_mse(studies):
        return {k:float(np.mean([np.mean([x[k][0] for x in by_study[s]]) for s in sorted(studies)])) for k in methods}
    original=mean_mse(set(by_study))
    for k,v in original.items():
        check(abs(v-hist['distinct']['7d_k3']['mse'][k])<1e-9,'recovery of '+k)
    final=set(by_study)-set(flagged)
    b=lambda k:X[:,cc.COMMON_FEATURES_EXT.index(k)]
    with np.errstate(invalid='ignore',divide='ignore'):
        f=dict(log_age=np.log(age),wb=b('water')/b('binder_total'),sp_ratio=b('superplasticizer')/b('binder_total'),
               scm_ratio=1-b('cement')/b('binder_total'),
               sand_ratio=b('fine_aggregate')/(b('fine_aggregate')+b('coarse_aggregate')))
    for k,y in f.items():
        check(np.allclose(b(k),y,rtol=0,atol=1e-12,equal_nan=True),'common feature '+k)
    return dict(ages_exact=True,cohorts=counts,key=cc.MIX_D1_COLS,rounding='six significant digits',
                distinct_total_draws=400*len(by_study),distinct_draws_with_chemical_overlap=sum(flagged.values()),
                overlaps_by_study=flagged,scope='Historical E2 7-day k=3. Same ingredient signature may recur under different specimen or cure keys. Sensitivity drops entire affected studies from archived test losses, without refitting. This is not the uniform paired cohort.',
                all_mse=original,n_after_removal=len(final),after_removal_mse=mean_mse(final),
                full_predictors=len(cc.BCCD_FEATURES_ALL),common_predictors=len(cc.COMMON_FEATURES_EXT),
                common_missing={name:int(np.isnan(b(name)).sum()) for name in cc.COMMON_FEATURES_EXT if np.isnan(b(name)).any()},
                formula_checks=list(f))

def conditional_value():
    """Post-result, BCCD only. Pre-draw and conditional values of a fourth B1b test."""
    import c_bccd as b
    from transfer import moments,score
    from marginal import estimates
    from itertools import combinations
    b.init()
    labels=['mixes','n_triples','mean_conditional','mean_estimator','p_negative','p_nonpositive_estimator',
            'p_negative_positive_estimator','mean_positive_part','mean_negative_part','min_conditional','max_conditional']
    log=defaultdict(list)
    n_direct=0
    worse=defaultdict(float)
    count=0
    min_est=float('inf')
    for fr in b.folds:
        rep,fi,te=fr['rep'],fr['fold'],fr['te_idx']
        for s in sorted(set(b.g[te])):
            ind=np.flatnonzero(b.g[te]==s)
            I=te[ind]
            u,w=pairs(b.age[I],b.mix[I])
            if len(u)<7:
                continue
            F=fr['pred_te'][ind]
            f28=b.gg[rep,fi]['f28_te'][ind]
            z=design(b.y[I[u]],F[u],f28[u],b.age[I[u]])[:,1]
            f,y=F[w],b.y[I[w]]
            estimate=estimates(z,f)
            min_est=min(min_est,float(estimate.min()))
            C=np.array(list(combinations(range(len(z)),3)))
            t=z[C].mean(1)
            count+=len(C)
            # Sums over unmeasured U for each unordered triplet C, using only O(m^3) storage.
            def U(v):
                return np.sum(v)-v[C].sum(1)
            A=f*f
            B=(y-f)*f
            N=len(z)-3
            D=(U(z)-N*t)/4
            D2=(U(z*z)-2*t*U(z)+N*t*t)/16
            E=U(B)-t*U(A)
            ED=(U(B*z)-t*U(B)-t*U(A*z)+t*t*U(A))/4
            AD2=(U(A*z*z)-2*t*U(A*z)+t*t*U(A))/16
            # Remove i=j from the two product sums to represent exactly the same targets.
            truth=(2*(E*D-ED)-(U(A)*D2-AD2))/(N*(N-1))
            moments_=moments(np.column_stack((0*z,z,0*z)),f,y)
            gap=score(moments_,[0,1,0],3)-score(moments_,[0,1,0],4)
            worse['estimator_vs_conditional']=max(worse['estimator_vs_conditional'],abs(float(truth.mean()-estimate.mean())))
            worse['analytic_vs_conditional']=max(worse['analytic_vs_conditional'],abs(float(truth.mean()-gap)))
            # At least one reproducibly chosen triplet in every repeat-study. For
            # m<=9 on repeat 0 additionally check every triplet by explicit loops.
            pick=cc.rng_for(f'F-conditional|{rep}|{s}').integers(len(C))
            selected=range(len(C)) if rep==0 and len(u)<=9 else [int(pick)]
            for pos in selected:
                cc3=C[pos]
                unseen=np.setdiff1d(np.arange(len(z)),cc3)
                before=np.mean((y[unseen]-f[unseen]*(1+np.mean(z[cc3])))**2)
                next_losses=[]
                for j in unseen:
                    remaining=unseen[unseen!=j]
                    ratio=1+np.mean(z[np.append(cc3,j)])
                    next_losses.append(np.mean((y[remaining]-f[remaining]*ratio)**2))
                direct=before-np.mean(next_losses)
                worse['direct_vs_conditional']=max(worse['direct_vs_conditional'],abs(float(direct-truth[pos])))
                n_direct+=1
            log[s].append([len(u),len(C),truth.mean(),estimate.mean(),np.mean(truth<0),np.mean(estimate<=0),
                           np.mean((truth<0)&(estimate>0)),np.maximum(truth,0).mean(),np.minimum(truth,0).mean(),
                           truth.min(),truth.max()])
    check(max(worse.values())<1e-8 and all(len(v)==20 for v in log.values()),'conditional value audit')
    by_study={s:dict(zip(labels,map(float,np.mean(vals,axis=0)))) for s,vals in sorted(log.items())}
    avg={k:float(np.mean([row[k] for row in by_study.values()])) for k in labels[2:9]}
    risk=avg['p_negative']
    check(min_est>0 and risk==avg['p_negative_positive_estimator'],'conditional sign counts')
    p=np.array([v['p_negative'] for v in by_study.values()])
    # A pair of possible completions, both with increasing strength from day 7.
    exc=np.array([-.1,0,.1]+[.2]*4)
    predicted=40*np.ones(7)
    early=np.exp(-.25)*(1+exc)*predicted
    v3=40*(1+exc[:3].mean())
    v4=40*(1+exc[:4].mean())
    case=dict(f28=40,z=exc.tolist(),early_MPa=early.tolist(),
              estimate=float(estimates(exc,predicted)[0]),possible_targets=[40,42],
              conditional=[float((y-v3)**2-(y-v4)**2) for y in [40,42]])
    check(max(early)<40 and case['conditional']==[-4,4] and abs(case['estimate']-4/3)<1e-10,'counterexample')
    return dict(scope='Exploratory after the held-out evaluation. BCCD E2 outer predictions. Treat each study equally after averaging its triplets within repeat, then its 20 repeats. Conditional means integrate over a uniformly random fourth test, with no refitting.',
                n_studies=len(log),repeats=20,n_study_repeats=sum(map(len,log.values())),
                triplets_per_repeat=count//20,triplets_total=count,checked_direct=n_direct,
                max_errors=dict(worse),averages=avg,negative_pct=100*risk,
                min_estimate=min_est,median_study_negative_pct=100*float(np.median(p)),
                n_any_negative=int(sum(p>0)),n_majority_negative=int(sum(p>.5)),
                counterexample=case,study_means=by_study)

def main():
    # Worker environments fix the exact seeds. The calling process checks only
    # stored folds and deterministic formulas and never launches the D script.
    result=dict(seed_replay=seeded(),covariance=covariance(),paired=paired(),historical_cohort=cohort_7d(),conditional=conditional_value(),passed=True)
    (R/'audit_core.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('BCCD seed replays match. Covariance and paired checks passed.',result['paired']['n_identities'],'identities.')
    return result

if __name__=='__main__':
    if sys.argv[1:]==['--seed-replay']:
        print(json.dumps(seed_replay(),allow_nan=False))
    else:
        main()

