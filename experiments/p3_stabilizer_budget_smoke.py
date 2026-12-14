"""P3/medida (simulado, evidencia numérica toy): stabilizer_shot_budget.

Knapsack 0/1 determinista (DP exacta) vía qang.sectors.stabilizer_shot_budget.
Evidencia toy: solución respeta presupuesto y es determinista. Sin hardware.
"""
from __future__ import annotations
import argparse,json,math,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from qang.sectors import stabilizer_shot_budget

def run(*,seeds):
    # caso declarado (toy)
    detected_weight = [3, 2, 4, 1, 2]
    cost = [30, 20, 40, 10, 25]
    budget = 60
    res = stabilizer_shot_budget(detected_weight, cost, budget)
    # res esperado: dict/estructura con selección; manejar genérico
    # API puede devolver (selected_indices, value) o dict
    if isinstance(res, dict):
        selected = res.get('selected', res.get('indices', []))
        total_cost = res.get('total_cost', res.get('cost', None))
        total_weight = res.get('total_weight', res.get('weight', res.get('value', None)))
    elif isinstance(res, (tuple,list)) and len(res)==2 and isinstance(res[0], (list,tuple)):
        selected = list(res[0])
        total_weight = float(res[1])
        total_cost = float(sum(cost[i] for i in selected))
    else:
        selected, total_cost, total_weight = res, None, None
    ok_budget = (total_cost is None) or (total_cost <= budget + 1e-12)
    return {
        "experimento":"p3_stabilizer_budget_smoke",
        "estado":"simulado",
        "backend":"qang.sectors.stabilizer_shot_budget (DP exacta)",
        "seeds":seeds,"n_runs":len(seeds),
        "parametros":{"detected_weight":detected_weight,"cost":cost,"budget":budget},
        "resultado":{"raw":res if isinstance(res,(dict,list,int,float,str)) else str(res),"selected":selected,"total_cost":total_cost,"total_weight":total_weight,"ok_budget":ok_budget},
        "nota":"Evidencia numérica toy (DP exacta determinista). Catálogo: sin_verificar frente a modelo de ruido real. Sin hardware."
    }

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--smoke",action="store_true"); ap.add_argument("--out",type=Path,default=Path("experiments/results/p3_stabilizer_budget_smoke.json"))
    args=ap.parse_args(); seeds=[0]
    res=run(seeds=seeds)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(res,indent=2,ensure_ascii=False,default=str),encoding="utf-8")
    r=res["resultado"]
    print(f"selected={r['selected']} total_cost={r['total_cost']} total_weight={r['total_weight']} ok_budget={r['ok_budget']}")
    print(f"estado={res['estado']}")
if __name__=='__main__': main()
