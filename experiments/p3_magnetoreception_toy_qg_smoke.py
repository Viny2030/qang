"""P3 magnetorrecepción (exploratorio/simulado toy): contraste singlete-tripleto en qg.

Modelo toy MUY simplificado (2 niveles) con parámetros declarados.
NO mecanismo biológico real. NO parámetros reales de criptocromo.
Métrica: qg_Z/qga como lectura de contraste; sensibilidad Fisher (numérica) toy.
"""
from __future__ import annotations
import argparse,json,math,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from qang.probability import shot_noise_milliqang, shots_for_resolution

def _stats(v):
    a=np.asarray(v,float); n=a.size; m=float(a.mean()) if n else None
    if n<2: return {"n":int(n),"media":m,"desvio":None,"varianza":None}
    var=float(a.var(ddof=1)); return {"n":int(n),"media":m,"desvio":float(math.sqrt(var)),"varianza":var}

def singlet_yield_toy(theta, B_uT=50.0, k=1.0):
    # TOY: probabilidad "singlete" = (1 + cos(theta)*exp(-k*B/100))/2 (no física real)
    p = (1.0 + math.cos(theta) * math.exp(-k * B_uT / 100.0)) / 2.0
    p = min(1.0,max(0.0,p))
    qg_z = 1.0 - 2.0 * (1.0 - p)  # mapear p_singlete a qg_Z toy
    return p, qg_z

def run(*,seeds):
    # parámetros declarados (toy)
    theta = math.pi/3
    B_values = [0.0, 25.0, 50.0, 100.0]
    rows=[]
    for B in B_values:
        p,qg = singlet_yield_toy(theta, B_uT=B)
        # shot-noise de lectura
        noise = []
        for shots in [256,1024]:
            for seed in seeds:
                rng=np.random.default_rng(seed)
                counts = rng.binomial(shots,p)
                p_hat = counts/shots
                qg_hat = 1.0 - 2.0*(1.0-p_hat)
                noise.append((shots, seed, abs(qg_hat-qg)*1000))
        # resumir por shots
        for shots in [256,1024]:
            vals=[x[2] for x in noise if x[0]==shots]
            rows.append({"B_uT":B,"p_singlete_toy":p,"qg_Z_toy":qg,"m_qg_toy":1000*qg,"shots":shots,"abs_error_mqg":_stats(vals)})
    # sensibilidad numérica dqg/dB
    dp = (singlet_yield_toy(theta,50.1)[1]-singlet_yield_toy(theta,49.9)[1])/0.2
    return {
        "experimento":"p3_magnetoreception_toy_qg_smoke",
        "estado":"simulado_exploratorio",
        "backend":"numpy-rng (toy)",
        "parametros_declarados":{"theta_rad":theta,"k":1.0,"B_uT_grid":B_values,"modelo":"p=(1+cos(theta)*exp(-k*B/100))/2 (TOY, no criptocromo real)"},
        "seeds":seeds,"n_runs":len(seeds),
        "sensibilidad_dqg_dB_en_50uT_toy":dp,
        "rows":rows,
        "nota":"EXPLORATORIO. No mecanismo biológico real. No parámetros reales. m-qg no es Tesla/nT. Sin measured gain.",
    }

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--smoke",action="store_true"); ap.add_argument("--out",type=Path,default=Path("experiments/results/p3_magnetoreception_toy_qg_smoke.json"))
    args=ap.parse_args(); seeds=[0,1,2] if args.smoke else list(range(8))
    res=run(seeds=seeds); args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(res,indent=2,ensure_ascii=False),encoding="utf-8")
    for r in res["rows"]:
        if r["shots"]==1024:
            print(f"B={r['B_uT']} qg={r['qg_Z_toy']:.6g} mqg={r['m_qg_toy']:.6g} err_mqg_media={r['abs_error_mqg']['media']:.4g} var={r['abs_error_mqg']['varianza']}")
    print(f"dqg/dB@50uT_toy={res['sensibilidad_dqg_dB_en_50uT_toy']:.6g} estado={res['estado']}")
if __name__=='__main__': main()
