"""Independent C2 assessment: 12 fresh profiles, 3 search seeds, 15 policies."""
import csv,json,math,argparse
from dataclasses import asdict
from run_calibration import ROOT,OUT,P,POL,sha,rows
from tuning.instances import ALL_CONFIGURATIONS
from tuning.irace_target import AlnsConfig,DrlConfig,evaluate_alns,evaluate_drl,make_policy_selector
from data.generator import InstanceGenerator
from data.loader import load_instance_from_excel
from BPM_Generate_Test_Data import write_instance_excel

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cpu');ap.add_argument('--reuse-existing',action='store_true');a=ap.parse_args()
    base=OUT/'C2_assessment_instances';base.mkdir(parents=True,exist_ok=True)
    manifest=base/'manifest.csv'; records=[]
    for m,e in ALL_CONFIGURATIONS:
        seed=9_026_120_300+100_000_000+m*10000+e*100+1
        name=f'n100_m{m}_e{e}-1';p=base/f'100lot_{m}machine_{e}recipe'/f'{name}.xlsx'
        if not p.exists():write_instance_excel(InstanceGenerator(seed).generate_training_large_tw(name=name,n_lots=100,n_machines=m,n_recipes=e),p)
        records.append(dict(instance=name,seed=seed,relative_path=p.relative_to(base).as_posix(),sha256=sha(p),n_machines=m,n_recipes=e))
    if manifest.exists():assert rows(manifest)==[{k:str(v) for k,v in r.items()} for r in records], 'assessment manifest changed'
    else:
        with manifest.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    policies={'RW':None}
    for c in P:
        for s in (1,2,3):
            key=f'{c}_s{s}';policies[key]=POL if a.reuse_existing and key=='P0_s1' else OUT/'C2'/key/'checkpoint-best.pt'
    for key,p in policies.items():
        if p is not None:assert p.is_file(),p
    out=OUT/'C2_assessment.csv';done={(r['policy'],r['instance_path'],int(r['seed'])) for r in rows(out)} if out.exists() else set()
    with out.open('a',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['policy','instance_path','instance_sha256','policy_sha256','algorithm','instance','seed','best_cmax','initial_cmax','runtime_s','iterations'])
        if f.tell()==0:w.writeheader()
        for key,p in policies.items():
            selector=make_policy_selector(p,a.device) if p else None
            for r in records:
                for seed in (1,2,3):
                    if (key,r['relative_path'],seed) in done:continue
                    inst=load_instance_from_excel(base/r['relative_path'])
                    res=evaluate_drl(inst,DrlConfig(),seed,selector,200,200) if selector else evaluate_alns(inst,AlnsConfig(),seed,200,200)
                    assert math.isfinite(res.best_cmax) and res.iterations==200
                    w.writerow(dict(policy=key,instance_path=r['relative_path'],instance_sha256=r['sha256'],policy_sha256=sha(p) if p else '',**asdict(res)));f.flush();print(key,r['instance'],seed,res.best_cmax,flush=True)
if __name__=='__main__':main()
