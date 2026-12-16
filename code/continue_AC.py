from run_A import *
fns=['exp_e0_repro_and_fix','exp_e1_crossage_structure','exp_e2_main_benchmark','exp_e3_joint_design','exp_e4_external_and_structural','exp_e6_robustness','exp_e7_posthoc_diagnostics','exp_v11_1_e2_e5','exp_v11_1_e3_e4_e4b']
def task(name,*args):
    p=V/'code'/(name+'.py')
    st=now()
    with (L/(name+'.txt')).open('w',encoding='utf8') as log:
        rc=subprocess.run([sys.executable,'-u',str(p),*args],stdout=log,stderr=subprocess.STDOUT).returncode
    with (L/'next.jsonl').open('a') as fp:fp.write(json.dumps(dict(script=name,start=st,end=now(),rc=rc))+'\n')
    print(st,now(),name,rc,flush=True)
    if rc:raise RuntimeError(name)
if __name__=='__main__':
    while True:
        done={d['script']:d['rc'] for d in map(json.loads,(L/'timing.jsonl').read_text().splitlines())}
        if all(n+'.py' in done for n in fns):break
        time.sleep(15)
    assert all(done[n+'.py']==0 for n in fns)
    task('compare_A','--audit')
    task('finish_ab')
    with ThreadPoolExecutor(4) as pool:
        jobs=[pool.submit(task,n) for n in ('c_bccd','c_allocation','c_trends','freeze_models')]
        jobs[-1].result()
        task('c_external','--workers','5')
        for j in jobs:j.result()

