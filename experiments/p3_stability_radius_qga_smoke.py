"""P3/medida (simulado, evidencia numérica toy): stability_radius_qga.

Mide el radio de estabilidad (qga) como paso máximo con infidelidad acotada,
según qang.qthermo_geom.stability_radius_qga. Barrido numérico por theta.
Sin hardware. Sin measured gain.
"""
from __future__ import annotations
import argparse,json,math,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from qang.qthermo_geom import stability_radius_qga

def run(*,seeds):
    r = 1.0
    epsilon = 0.01
    n_shots = 1024
    thetas = [0.2, 0.5, 1.0, 1.3]
    G_qga = (math.pi**2) * (r**2) / 1e6  # métrica polar escalar (1x1)
    rows=[]
    for theta in thetas:
        out = stability_radius_qga(G_qga, epsilon, r2=r*r, qg_s=0.5, n=1, n_shots=n_shots)
        rad = float(out["radius_qga"]) if isinstance(out, dict) else float(out)
        ok = math.isfinite(rad) and rad >= 0.0
        rows.append({"theta":theta,"r":r,"epsilon":epsilon,"n_shots":n_shots,"radius_qga":rad,"ok":ok})
    # nota: radius depende de G_qga,epsilon,r2,qg_s,n,n_shots (no de theta en esta métrica escalar)
    return {
        "experimento":"p3_stability_radius_qga_smoke",
        "estado":"simulado",
        "backend":"qang.qthermo_geom (determinista)",
        "seeds":seeds,"n_runs":len(seeds),
        "parametros":{"r":r,"epsilon":epsilon,"n_shots":n_shots,"thetas":thetas,"G_qga":G_qga,"qg_s":0.5},
        "rows":rows,
        "nota":"Evidencia numérica toy de stability_radius_qga (catálogo: sin_verificar por término C_qg). Sin hardware. qga no es energía."
    }

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--smoke",action="store_true"); ap.add_argument("--out",type=Path,default=Path("experiments/results/p3_stability_radius_qga_smoke.json"))
    args=ap.parse_args(); seeds=[0] if args.smoke else [0,1,2]
    res=run(seeds=seeds)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(res,indent=2,ensure_ascii=False),encoding="utf-8")
    for row in res["rows"]:
        print(f"theta={row['theta']} radius_qga={row['radius_qga']:.6g} ok={row['ok']}")
    print(f"estado={res['estado']}")
if __name__=='__main__': main()
