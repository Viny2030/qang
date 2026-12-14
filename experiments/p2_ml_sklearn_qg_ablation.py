"""P2 ML (simulado): benchmark reproducible con dataset público sklearn.

Ablación: baseline (features crudas) vs features mapeadas a qg_Z = cos(theta).
Clasificador: LogisticRegression (sklearn, determinista dado seed/split).
Dataset: breast_cancer (o iris) de sklearn (público, incluido).
Métricas: accuracy media/desvío/varianza por seeds (NA si n<2). Sin claim de ventaja.
"""
from __future__ import annotations
import argparse,json,math,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))

from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


def _stats(v):
    a=np.asarray(v,float); n=a.size; m=float(a.mean()) if n else None
    if n<2: return {"n":int(n),"media":m,"desvio":None,"varianza":None}
    var=float(a.var(ddof=1)); return {"n":int(n),"media":m,"desvio":float(math.sqrt(var)),"varianza":var}


def qg_map_features(X: np.ndarray) -> np.ndarray:
    # Mapeo declarado: theta_i = clip(zscore, -pi, pi); feature_qg = cos(theta)=qg_Z de Ry(theta)|0>
    theta = np.clip(X, -math.pi, math.pi)
    return np.cos(theta)  # qg_Z in [-1,1]


def run(*, seeds: list[int], dataset: str = "breast_cancer") -> dict:
    if dataset == "iris":
        data = load_iris()
    else:
        data = load_breast_cancer()
        dataset = "breast_cancer"
    X, y = data.data, data.target
    acc_raw=[]; acc_qg=[]; acc_raw_train=[]; acc_qg_train=[]
    for seed in seeds:
        Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=0.25,random_state=seed,stratify=y)
        # baseline: escalado + LR sobre features crudas
        pipe_raw = Pipeline([("scaler",StandardScaler()),("lr",LogisticRegression(max_iter=500,random_state=seed))])
        pipe_raw.fit(Xtr,ytr)
        acc_raw.append(float(pipe_raw.score(Xte,yte)))
        acc_raw_train.append(float(pipe_raw.score(Xtr,ytr)))
        # ablación qg: escalado -> mapeo qg_Z=cos(theta) -> LR
        scaler = StandardScaler()
        Xtr_s = scaler.fit_transform(Xtr)
        Xte_s = scaler.transform(Xte)
        Xtr_qg = qg_map_features(Xtr_s)
        Xte_qg = qg_map_features(Xte_s)
        lr_qg = LogisticRegression(max_iter=500,random_state=seed)
        lr_qg.fit(Xtr_qg,ytr)
        acc_qg.append(float(lr_qg.score(Xte_qg,yte)))
        acc_qg_train.append(float(lr_qg.score(Xtr_qg,ytr)))
    return {
        "experimento":"p2_ml_sklearn_qg_ablation",
        "estado":"simulado",
        "backend":"sklearn+numpy (sin circuito cuántico ejecutado; mapeo qg_Z=cos(theta) analítico)",
        "dataset":dataset,
        "n_samples":int(len(y)),"n_features":int(X.shape[1]),"n_classes":int(len(np.unique(y))),
        "split":"train_test_split(test_size=0.25,stratify=y,random_state=seed)",
        "seeds":seeds,"n_runs":len(seeds),
        "baseline_crudo":{"accuracy_test":_stats(acc_raw),"accuracy_train":_stats(acc_raw_train)},
        "ablacion_qg_cos_theta":{"accuracy_test":_stats(acc_qg),"accuracy_train":_stats(acc_qg_train)},
        "nota":"Ablación de representación (crudo vs qg_Z=cos(theta)). No es modelo cuántico entrenado. Sin claim de ventaja."
    }


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--smoke",action="store_true"); ap.add_argument("--dataset",default="breast_cancer",choices=["breast_cancer","iris"])
    ap.add_argument("--out",type=Path,default=Path("experiments/results/p2_ml_sklearn_qg_ablation.json"))
    args=ap.parse_args(); seeds=[0,1,2] if args.smoke else list(range(10))
    res=run(seeds=seeds,dataset=args.dataset)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(res,indent=2,ensure_ascii=False),encoding="utf-8")
    b=res["baseline_crudo"]["accuracy_test"]; q=res["ablacion_qg_cos_theta"]["accuracy_test"]
    print(f"dataset={res['dataset']} n={res['n_samples']} features={res['n_features']}")
    print(f"baseline acc_media={b['media']:.6g} var={b['varianza']} n={b['n']}")
    print(f"qg_cos   acc_media={q['media']:.6g} var={q['varianza']} n={q['n']}")
    print(f"estado={res['estado']}")
if __name__=='__main__': main()
