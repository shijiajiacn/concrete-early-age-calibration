"""Finalize evidence prior to scoring. Fails closed on collisions or unresolved audit discrepancies."""
from d_eval import D,cc,R,V,validate,read
from primary import save,batch,F,extra
from collections import Counter,defaultdict
import math,json,datetime
assert not (V/'logs/d_start.json').exists()
why={}
for group,r in [
('12432117 12756221 12876852 13369922','alkali activation without eligible Portland concrete'),
('12484777 12673063 12635176 13187302 12491573 12357869 buildings16061163 buildings16030532 buildings15213857 ma19143142','fewer than six paired mixtures'),
('12513998 12852889 13482831 13187477 12630791 12972133 ma19112193 su18021021 su18147391 su18168184 buildings16071331 ma19153238','fewer than six distinct keys after aggregation'),
('12680640','Tables 12 and 15 conflict or overlap'),('12830727 buildings16214365','missing coarse aggregate'),('13249819','missing aggregate dose'),
('12461221 ma19081493 ma19020237','coded factors or ratios without complete batched masses'),
('buildings16010148','no fine aggregate'),('buildings15173124','inconsistent water dose and w/c'),
('buildings16091767','Table 2/3 recipe linkage ambiguous'),('ma19194060','no paired day 7 endpoint'),
('ma19132871','Tables 3/7 conflict in mass per volume. S1 listed components sum to 1215.5 kg/m3 yet dry density 2089. No conversion assumed.'),
('13272776','MC15PW removed. Table 2 value 24.44 differs from text and difference table implying 22.44.'),
('su18115676','F1-F6 no Portland cement. F7-F17 common curing.'),
('su18147445','Reference retained over R3. Ambiguous rounded R1/R2 and R12/R14 dropped. R6-R8 replicated centre averaged.'),
('buildings16081576','Total water unambiguous. Absorption not used.'),
('su18115435','AB/KT share dosage keys at each level and are removed.')]:
    for t in group.split():why[t]=r
def screen(used):
    allrows=[]
    for o in batch:
        pm=o.get('pmcid','')
        if pm:allrows.append([o.get('doi') or pm,'https://pmc.ncbi.nlm.nih.gov/articles/'+pm+'/',pm[3:],(F/'OA'/(pm+'.txt')).exists()])
    for doi,title,url in extra:
        allrows.append([doi,url,doi.split('/')[-1],(F/'extra'/(doi.split('/')[-1]+'.txt')).exists()])
    out=[]
    for doi,url,x,ok in allrows:
        reason=why.get(x,'Table triage did not establish a complete eligible paired set in this batch' if ok else 'no locally usable open XML in this batch')
        if doi.lower() in ('10.3390/app16147017','10.1038/s41598-025-29233-6'):reason='pre-lock bibliographic hit'
        out.append([doi.lower(),url,'include' if x in why and doi.lower() in used else 'triage',reason])
    save('screen_primary.csv',['doi','url','decision','reason'],out)
teams=['primary','journal','mdpi','data']
src={}
audit={}
team={}
for t in teams:
    for prefix,where in [('extract',src),('verify',audit)]:
        for r in read(D/(prefix+'_'+t+'.csv')):
            k=r['doi'],r['mix_id']
            assert k not in where and k[0]==k[0].lower()
            assert '2025-08-01'<=r['date']<='2026-12-14'
            assert k[0] not in ('10.3390/app16147017','10.1038/s41598-025-29233-6')
            where[k]=r;team[k[0]]=t
assert set(src)==set(audit)
cnt=Counter(x for x,y in src)
assert min(cnt.values())>=6
screen(set(cnt))
screened=defaultdict(list)
for t in teams:
    for row in read(D/('screen_'+t+'.csv')):
        screened[row['doi'].lower().strip() or row['url']].append((t,row))
out=[]
for doi in sorted(set(cnt)|set(screened)):
    entries=screened[doi]
    if doi in cnt:
        v=next(r for (d,m),r in src.items() if d==doi)
        reason=' / '.join(set(r['reason'] for t,r in entries if t==team[doi] and r['decision'].lower()=='include')) or 'Complete paired set'
        out.append([doi,v['url'],'include',reason,team[doi],cnt[doi],v['date'],v['first_author'],v['title'],v['journal']])
    else:
        entries.sort(key=lambda x:x[0]=='primary' and 'triage' in x[1]['reason'])
        t,r=entries[0]
        out.append([doi,r['url'],'exclude',r['reason'],'+'.join(sorted(set(x for x,y in entries))),0,'','','',''])
save('holdout_inventory.csv','doi url decision reason batch pairs date first_author title journal'.split(),out)
fields=list(read(D/'harmonized.csv')[0])+['other_binder','doi','date','first_author','title','journal','url','table','page','notes']
masses=list(cc.MIX10_COLS)+['other_binder']
hr=[]
for (d,m),r in sorted(src.items()):
    x={k:float(r[k]) for k in masses}
    B=sum(x[k] for k in masses[:6]+['other_binder'])
    A=x['coarse_aggregate']+x['fine_aggregate']
    assert all(v>=0 for v in x.values()) and min(x['fine_aggregate'],x['coarse_aggregate'],x['water'])>0
    for i in ('7','28'):
        t=float(r['age'+i]);y=float(r['y'+i])
        s=dict(r,**x,source_study_id=d,age_days=t,strength_MPa=y,log_age=math.log(t),dataset='D',origin=team[d],binder_total=B,agg_total=A,
        wb=x['water']/B,scm_ratio=1-x['cement']/B,sp_ratio=x['superplasticizer']/B,sand_ratio=x['fine_aggregate']/A,total_mass=sum(x.values()))
        hr.append([s.get(f,'') for f in fields])
save('holdout.csv',fields,hr)
rows=read(D/'holdout.csv');valid=validate(rows)
chosen=sorted(cc.rng_for('D-QC').choice(len(rows),math.ceil(.2*len(rows)),replace=False))
trace=[];bad=0;badall=0
for j,r in enumerate(rows):
    v=audit[r['doi'],r['mix_id']]
    x={k:float(v[k]) for k in masses}
    i='7' if float(r['age_days'])<20 else '28'
    x.update(age_days=float(v['age'+i]),strength_MPa=float(v['y'+i]))
    b=x['other_binder']+x['limestone_powder']+x['calcined_clay']+x['silica_fume']+x['slag']+x['fly_ash']+x['cement']
    a=x['fine_aggregate']+x['coarse_aggregate']
    x.update(log_age=math.log(x['age_days']),binder_total=b,agg_total=a,wb=x['water']/b,scm_ratio=(b-x['cement'])/b,sp_ratio=x['superplasticizer']/b,sand_ratio=x['fine_aggregate']/a,total_mass=b+a+x['water']+x['superplasticizer'])
    for f,e in x.items():
        err=abs(float(r[f])-e)>1e-7;badall+=err
        if err:print(j,r['doi'],r['mix_id'],f,r[f],e)
        if j in chosen:
            trace.append([j,r['doi'],r['mix_id'],i,r['table'],r['page'],f,r[f],e,int(err)])
            bad+=err
save('sample_qc.csv','zero_based_row doi mix_id horizon table page field extracted verified discrepancy'.split(),trace)
assert not badall and all(x[3] for x in out)
qc=dict(**valid,holdout_sha256=cc.sha256_file(D/'holdout.csv'),inventory_sha256=cc.sha256_file(D/'holdout_inventory.csv'),
     all_field_checks=len(rows)*len(x),all_field_discrepancies=badall,random_sample=len(chosen),sample_fields=len(trace),
     sample_studies=len({rows[i]['doi'] for i in chosen}),sample_discrepancies=bad,rate_before_correction=bad/len(trace),
     screened=len(out),papers=sum(t!='data' for t in team.values()),datasets=sum(t=='data' for t in team.values()),
     study_sizes=cnt,unresolved=0,finished=cc.utc_now())
print(qc)
(R/'d_qc.json').write_text(json.dumps(qc,indent=2),encoding='utf8')
