"""P3 finanzas (EXPLORATORIO / NO ADOPTADA): toy portfolio cardinalidad K con lectura qg.

Estado: unverified/exploratorio. Ap. H: finanzas no adoptada.
Sin dataset real, sin ventaja, sin measured gain. Baseline clásico aleatorio.
Solo demuestra mapeo peso-de-Hamming/K a testigo qg (witness_mqg) en toy.
"""
from __future__ import annotations
import argparse,json,math,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from qang.qchem import witness_mqg, mean_qz_ideal

def _stats(v):
    a=np.asarray(v,float); n=a.size; m=float(a.mean()) if n else None
    if n<2: return {"n":int(n),"media":m,"desvio":None,"varianza":None}
    var=float(a.var(ddof=1)); return {"n":int(n),"media":m,"desvio":float(math.sqrt(var)),"varianza":var}

def run(*,seeds,n_assets=6,K=2):
    # toy costs (declarados, sintéticos)
    rng0=np.random.default_rng(123)
    costs=rng0.normal(0,1,size=n_assets)
    # evaluar todas carteras de cardinalidad K (pequeño)
    from itertools import combinations
    best=None; best_cost=1e9
    for comb in combinations(range(n_assets),K):
        x=np.zeros(n_assets); x[list(comb)]=1
        c=float(costs@x)
        if c<best_cost: best_cost=c; best=x
    # lectura qg de ocupación (x_i=1 -> qubit |1>, qg_Z=-1; x_i=0 -> +1)
    def qz_from_x(x): return 1.0-2.0*x
    qz_best=qz_from_x(best)
    witness_best=float(witness_mqg(qz_best,N=K))
    # baseline aleatorio (respeta o no K)
    rows=[]
    for respect_k in [False,True]:
        wits=[]; costs_sel=[]
        for seed in seeds:
            rng=np.random.default_rng(seed)
            if respect_k:
                idx=rng.choice(n_assets,size=K,replace=False); x=np.zeros(n_assets); x[idx]=1
            else:
                x=(rng.random(n_assets)<(K/n_assets)).astype(float)
            qz=qz_from_x(x)
            wits.append(float(witness_mqg(qz,N=K)))
            costs_sel.append(float(costs@x))
        rows.append({"baseline":"aleatorio_respeta_K" if respect_k else "aleatorio_sin_restriccion","testigo_mqg":_stats(wits),"coste_toy":_stats(costs_sel)})
    return {
        "experimento":"p3_finance_portfolio_toy_qg_smoke",
        "estado":"unverified_exploratorio",
        "apendice_H":"finanzas no adoptada; este smoke no cambia ese estado",
        "backend":"numpy-exacto/toy",
        "parametros_declarados":{"n_assets":n_assets,"K":K,"costs_seed":123,"costs":"normal(0,1) sintético"},
        "solucion_optima_toy":{"coste":best_cost,"x":best.tolist(),"qg_Z":qz_best.tolist(),"testigo_mqg":witness_best,"qg_Z_media_ideal":float(mean_qz_ideal(n_assets,K))},
        "seeds":seeds,"n_runs":len(seeds),
        "baselines":rows,
        "nota":"EXPLORATORIO. Sin dataset real. Sin ventaja/measured gain. m-qg no es dinero/utilidad. No adopción."
    }

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--smoke",action="store_true"); ap.add_argument("--out",type=Path,default=Path("experiments/results/p3_finance_portfolio_toy_qg_smoke.json"))
    args=ap.parse_args(); seeds=[0,1,2] if args.smoke else list(range(10))
    res=run(seeds=seeds)
    args.out.parent.mkdir(parents=True,exist_ok=True); args.out.write_text(json.dumps(res,indent=2,ensure_ascii=False),encoding="utf-8")
    o=res["solucion_optima_toy"]
    print(f"opt coste={o['coste']:.6g} testigo_mqg={o['testigo_mqg']} qgZ_media_ideal={o['qg_Z_media_ideal']}")
    for r in res["baselines"]:
        print(f"{r['baseline']} testigo_media={r['testigo_mqg']['media']} testigo_var={r['testigo_mqg']['varianza']} coste_media={r['coste_toy']['media']}")
    print(f"estado={res['estado']} apH={res['apendice_H']}")
if __name__=='__main__': main()
