"""P2 ML (simulado): benchmark sintético pequeño con baseline clásico vs kernel qg.

Dataset sintético (2 clases por ángulo). Baseline: umbral clásico.
Modelo qg: kernel por fidelidad 1-qubit cos^2((a-b)/2), normalizado por clase.
Métricas: accuracy, n, varianza sobre seeds (NA si n<2). Sin claim de ventaja.
"""
from __future__ import annotations
import argparse,json,math,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))

def _stats(v):
    a=np.asarray(v,float); n=a.size; m=float(a.mean()) if n else None
    if n<2: return {"n":int(n),"media":m,"desvio":None,"varianza":None}
    var=float(a.var(ddof=1)); return {"n":int(n),"media":m,"desvio":float(math.sqrt(var)),"varianza":var}

def make_data(seed,n=40):
    rng=np.random.default_rng(seed)
    a0=rng.normal(-0.6,0.2,size=n//2); a1=rng.normal(0.6,0.2,size=n//2)
    angles=np.concatenate([a0,a1])
    y=np.array([0]*(n//2)+[1]*(n//2))
    X=np.stack([np.cos(angles), np.sin(angles)],axis=1)
    return X,y,angles

def classical_baseline(angles):
    return (angles>0).astype(int)

def qg_kernel_predict(angles_train,y_train,angles_test):
    preds=[]
    n0=max(1,int((y_train==0).sum())); n1=max(1,int((y_train==1).sum()))
    for a in angles_test:
        scores=[0.0,0.0]
        for b,yy in zip(angles_train,y_train):
            k=math.cos((a-b)/2)**2
            scores[int(yy)]+=k
        scores[0]/=n0; scores[1]/=n1
        preds.append(int(np.argmax(scores)))
    return np.array(preds)

def run(*,seeds):
    acc_base=[]; acc_qg=[]
    for seed in seeds:
        X,y,ang=make_data(seed,n=40)
        Xtr,Xte=X[:30],X[30:]; ytr,yte=y[:30],y[30:]; atr,ate=ang[:30],ang[30:]
        pred_b=classical_baseline(ate)
        pred_q=qg_kernel_predict(atr,ytr,ate)
        acc_base.append(float((pred_b==yte).mean()))
        acc_qg.append(float((pred_q==yte).mean()))
    return {
        "experimento":"p2_ml_kernel_toy_qg_smoke",
        "estado":"simulado",
        "backend":"numpy (kernel toy; sin entrenamiento)",
        "dataset":"sintético 2-clases angular (declarado), n=40, split 30/10",
        "seeds":seeds,"n_runs":len(seeds),
        "baseline_clasico_umbral_angulo":{"accuracy":_stats(acc_base)},
        "qg_kernel_angular":{"accuracy":_stats(acc_qg)},
        "nota":"Toy sintético. Sin claim de ventaja. Sin dataset real; ablación/entrenamiento WeightQNN pendiente."
    }

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--smoke",action="store_true"); ap.add_argument("--out",type=Path,default=Path("experiments/results/p2_ml_kernel_toy_qg_smoke.json"))
    args=ap.parse_args(); seeds=[0,1,2] if args.smoke else list(range(10))
    res=run(seeds=seeds); args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(res,indent=2,ensure_ascii=False),encoding="utf-8")
    b=res["baseline_clasico_umbral_angulo"]["accuracy"]; q=res["qg_kernel_angular"]["accuracy"]
    print(f"baseline acc_media={b['media']} var={b['varianza']} n={b['n']}")
    print(f"qg_kernel acc_media={q['media']} var={q['varianza']} n={q['n']}")
    print(f"estado={res['estado']}")
if __name__=='__main__': main()
