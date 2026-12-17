"""Place in original repository root. Run --help for stages."""
import argparse,csv,hashlib,json,math,subprocess,sys
from pathlib import Path
from dataclasses import asdict
from statistics import mean
from tuning.irace_target import AlnsConfig,DrlConfig,evaluate_alns,evaluate_drl,make_policy_selector
from alns.acceptance import SACalibration
from data.loader import load_instance_from_excel
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'calibration_results'
POL=ROOT/'results/train_lot100_9action_rewardv2_full/checkpoint-best.pt'
SA=[(.6,.01),(.8,.05),(.9,.1)]
C={f'C{i*3+j+1}':(r,*s) for i,r in enumerate((.2,.4,.6)) for j,s in enumerate(SA)}
D={'D0':C['C5'],'D1':C['C2'],'D2':C['C8'],'D3':C['C4'],'D4':C['C6']}
P={'P0':(.0003,.03),'P1':(.0001,.03),'P2':(.001,.03),'P3':(.0003,.01),'P4':(.0003,.05)}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def manifest(split):
    base=ROOT/'dataset'/split
    rr=rows(base/'manifest.csv')
    for r in rr:
        p=base/r['relative_path']; assert sha(p)==r['sha256'],p
        yield r,p

def search(stage,configs,split,seeds,device,smoke=False):
    OUT.mkdir(exist_ok=True)
    out=OUT/(stage+('_smoke' if smoke else '')+'.csv')
    done={(r['config'],r['instance_path'],int(r['seed'])) for r in rows(out)} if out.exists() else set()
    fields=['config','instance_path','instance_sha256','seed','rho','p0','pf','delta_ratio','policy_sha256','algorithm','instance','best_cmax','initial_cmax','runtime_s','iterations']
    selector=make_policy_selector(POL,device) if stage=='C1c' else None
    with out.open('a',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        if f.tell()==0:w.writeheader()
        for r,p in list(manifest(split))[:1] if smoke else manifest(split):
            for name,(rho,p0,pf) in configs.items():
                for seed in seeds[:1] if smoke else seeds:
                    key=(name,str(p.relative_to(ROOT)),seed)
                    if key in done:continue
                    inst=load_instance_from_excel(p); sa=SACalibration(p0,pf,.05)
                    k=2 if smoke else 200
                    if selector: res=evaluate_drl(inst,DrlConfig(sa=sa,destroy_fraction=rho),seed,selector,k,200)
                    else: res=evaluate_alns(inst,AlnsConfig(destroy_fraction=rho,reaction=.2,sa=sa),seed,k,200)
                    assert math.isfinite(res.best_cmax) and res.iterations==k
                    w.writerow(dict(config=name,instance_path=key[1],instance_sha256=r['sha256'],rho=rho,p0=p0,pf=pf,delta_ratio=.05,policy_sha256=sha(POL) if selector else '',**asdict(res)));f.flush()
                    print(stage,name,p.name,seed,res.best_cmax,flush=True)
def rank():
    rr=rows(OUT/'C1a.csv'); assert len(rr)==648,'C1a incomplete'
    base={(r['instance_path'],r['seed']):float(r['best_cmax']) for r in rr if r['config']=='C5'}
    scores={c:mean(100*(float(r['best_cmax'])/base[r['instance_path'],r['seed']]-1) for r in rr if r['config']==c) for c in C}
    order=sorted(C,key=lambda c:(scores[c],c)); print(json.dumps(scores,indent=2)); return {c:C[c] for c in dict.fromkeys(['C5']+[c for c in order if c!='C5'][:2])}
def train(device,only,reuse):
    for name,(lr,ent) in P.items():
        for seed in (1,2,3):
            if only and only!=f'{name}_s{seed}':continue
            if reuse and name=='P0' and seed==1:continue
            p=OUT/'C2'/f'{name}_s{seed}'/'checkpoint-best.pt'
            if p.exists():raise FileExistsError(f'{p}: verify completed run or move folder before rerun')
            cmd=[sys.executable,'BPM_Trainer.py','--seed',str(seed),'--total-timesteps','128000','--num-steps','128','--max-iterations','200','--learning-rate',str(lr),'--ent-coef',str(ent),'--save-path',str(p),'--device',device,'--log-interval','1','--validation-instances','12','--validation-interval','100','--validation-iterations','200','--validation-seed','1000004','--validation-baseline-seed','1','--hide-instance-log','--data-source','generated','--profile','lot100']
            p.parent.mkdir(parents=True,exist_ok=True)
            (p.parent/'command.json').write_text(json.dumps(cmd,indent=2))
            with (p.parent/'console.log').open('w') as f:subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=['C1a','C1b','C1c','C2']);a.add_argument('--device',default='cpu');a.add_argument('--smoke',action='store_true');a.add_argument('--only');a.add_argument('--reuse-existing',action='store_true');x=a.parse_args()
    if x.stage=='C1a':search(x.stage,C,'tuning',[1,2,3],x.device,x.smoke)
    elif x.stage=='C1b':search(x.stage,rank(),'validation',[1,2,3,4,5],x.device,x.smoke)
    elif x.stage=='C1c':search(x.stage,D,'validation',[1,2,3],x.device,x.smoke)
    else:
        if x.smoke:a.error('C2 smoke not supported; use trainer help and a separate temporary short run')
        train(x.device,x.only,x.reuse_existing)
