"""BCCD-only training. Run before D protocol lock. All fit decisions live in this file and transfer.py."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from transfer import *
import pickle,json
def train():
    d=cc.load_harmonized_v11()
    m=d['ds']=='BCCD'
    X,y,age,g,mix=(d[n][m] for n in ('X_com','y','age','g','mix_d1'))
    assert len(y)==8260 and len(set(g))==251
    ix=d['mix_idx_com']
    oof,p28=oof_both(X,y,g,42,'e4_bccd_oof',cc.COMMON_FEATURES_EXT)
    f=fit_transfer(y,age,g,mix,oof,p28)
    r=np.log(np.maximum(y,.5))-np.log(np.maximum(oof,.5))
    e=y-oof
    Z,_=cc.impute_scale(X[:,ix],X[:,ix])
    pars={name:cc.fit_cahm_reml(Z,age,r,g,use_local_h=local,use_age_decay_h=decay)
          for name,local,decay in [('CAHM_G',False,False),('CAHM_L',True,True),('L_mix',True,False)]}
    pars['B3']=cc.fit_icm_gp_reml(Z,age,r,g,rank=2)
    assert min(a['min_eig_train_blocks'] for a in pars.values())>0
    for k,z in [('B2_add',e),('B2_log',r)]:
        pars[k]=cc.fit_bivariate_reml_exact(z,age,g,cc.AGE_WINDOWS['7d'])
    base=cc.fit_predict_base(X,y,X[:2],seed=42)[1]
    return dict(pars=pars,transfer=f,ix=ix,Xref=X[:,ix],base=base)
if __name__=='__main__':
    assert not (V/'PREREG_v11_2.sha256').exists()
    model=train()
    (V/'data/models_bccd.pkl').write_bytes(pickle.dumps(model))
    (R/'c_frozen.json').write_text(json.dumps({k:model[k] for k in ('pars','transfer')},indent=2,allow_nan=False))

