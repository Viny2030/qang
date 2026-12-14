"""P2 robotica (simulado): lectura de estado/control en qg (toy 1 articulacion).

Compara politica Born (qang.qagent.born_policy) vs baseline determinista.
Metrica: MAE de trayectoria, reward medio. Ablacion por ruido. Sin SLAM/ventaja real.
"""
from __future__ import annotations
import argparse,json,math,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from qang.qagent import born_policy

def _stats(v):
    a=np.asarray(v,float); n=a.size; m=float(a.mean()) if n else None
    if n<2: return {"n":int(n),"media":m,"desvio":None,"varianza":None}
    var=float(a.var(ddof=1)); return {"n":int(n),"media":m,"desvio":float(math.sqrt(var)),"varianza":var}

def run(*,seeds,steps=50, noise_sigmas=(0.0,0.01,0.05)):
    target=0.7  # qg objetivo (adimensional, dentro [-1,1])
    dt=0.1
    rows=[]
    for noise_sigma in noise_sigmas:
        for policy_name in ["determinista","born"]:
            errs=[]; rewards=[]
            for seed in seeds:
                rng=np.random.default_rng(seed)
                theta= -0.5  # estado inicial (qg)
                err_acc=[]; rew=0.0
                for _ in range(steps):
                    e=target-theta
                    if policy_name=="determinista":
                        action = float(np.clip(0.8*e,-0.2,0.2))
                    else:
                        p0, _p1 = born_policy(float(np.clip(e, -math.pi, math.pi))); p0=float(p0)
                        choice = int(rng.choice([0,1],p=[p0,1.0-p0]))
                        action = [0.1,-0.1][choice] * min(1.0,abs(e)*2)
                    theta = float(np.clip(theta + action*dt + rng.normal(0,noise_sigma), -1.0, 1.0))
                    err_acc.append(abs(target-theta))
                    rew += -abs(target-theta)
                errs.append(float(np.mean(err_acc)))
                rewards.append(float(rew/steps))
            rows.append({"policy":policy_name,"noise_sigma":noise_sigma,"mae_qg":_stats(errs),"reward_medio":_stats(rewards),"steps":steps})
    return {"experimento":"p2_robot_1dof_qg_smoke","estado":"simulado","backend":"numpy-rng","seeds":seeds,"n_runs":len(seeds),"target_qg":target,"noise_sigmas":list(noise_sigmas),"nota":"qg adimensional; no ventaja robotica real; no SLAM. Ablacion por ruido.","rows":rows}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--smoke",action="store_true"); ap.add_argument("--out",type=Path,default=Path("experiments/results/p2_robot_1dof_qg_smoke.json"))
    args=ap.parse_args(); seeds=[0,1,2] if args.smoke else list(range(10))
    res=run(seeds=seeds,steps=30 if args.smoke else 100)
    args.out.parent.mkdir(parents=True,exist_ok=True); args.out.write_text(json.dumps(res,indent=2,ensure_ascii=False),encoding="utf-8")
    for r in res["rows"]:
        print(f"policy={r['policy']} noise={r['noise_sigma']} mae_media={r['mae_qg']['media']:.6g} mae_var={r['mae_qg']['varianza']} n={r['mae_qg']['n']}")
    print(f"estado={res['estado']}")
if __name__=='__main__': main()
