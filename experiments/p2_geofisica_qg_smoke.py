"""P2 geofísica (simulado): toys sintéticos con parámetros declarados.

- Redshift/fase de reloj por altura (clock_comparison.redshift_phase) - exacto.
- Perfil densidad sintético -> "señal" grav (modelo toy lineal) y recuperación por inversión.
- MSW 2 sabores (qang.neutrino) como base existente.

NO datos reales PREM/campo/densidad. Unidades: fase en rad, densidad toy adimensional.
"""
from __future__ import annotations

import argparse, json, math, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qang.clock_comparison import redshift_phase
from qang.neutrino import two_flavour_probability, mass_sector_probabilities


def _stats(values):
    arr=np.asarray(values,float); n=int(arr.size); mean=float(arr.mean()) if n else None
    if n<2: return {"n":n,"media":mean,"desvio":None,"varianza":None}
    var=float(arr.var(ddof=1)); return {"n":n,"media":mean,"desvio":float(math.sqrt(var)),"varianza":var}


def clock_toy():
    # parámetros declarados (toy)
    nu_hz = 1e15
    heights = [0.0, 10.0, 100.0, 1000.0]
    t_s = 1.0
    phases = [redshift_phase(nu_hz=nu_hz, height_m=h, t_s=t_s) for h in heights]
    return {"nu_hz":nu_hz,"t_s":t_s,"heights_m":heights,"phases_rad":phases,"nota":"fase de redshift gravitacional (toy); no medición real."}


def density_inversion_toy(seeds):
    # toy 1D: observable g(z) = g0 + k * rho(z) + ruido; invertir rho
    g0, k = 9.8, 0.01
    z = np.linspace(0, 1, 8)
    rho_true = 0.5 + 0.2*np.sin(2*math.pi*z)  # densidad sintética declarada
    g_true = g0 + k*rho_true
    rows=[]
    for noise_sigma in [0.0, 0.001, 0.01]:
        errs=[]
        for seed in seeds:
            rng=np.random.default_rng(seed)
            g_obs = g_true + rng.normal(0, noise_sigma, size=g_true.shape)
            rho_est = (g_obs - g0)/k
            errs.append(float(np.sqrt(np.mean((rho_est-rho_true)**2))))
        rows.append({"noise_sigma":noise_sigma,"rmse_rho":_stats(errs)})
    return {"modelo":"g = g0 + k*rho + ruido (toy lineal)","g0":g0,"k":k,"n_points":len(z),"rmse":rows,"nota":"inversión toy; no PREM/campo real."}


def msw_vacuum_toy():
    # 2 sabores vacío: P = sin^2(2theta)*sin^2(delta), delta = 1.267*dm2[eV^2]*L[km]/E[GeV]
    # Parámetros declarados (toy, no ajuste a datos reales)
    theta = math.radians(33.44)
    dm2 = 7.42e-5
    L_km = np.array([1.0, 10.0, 100.0, 1000.0])
    E_GeV = 0.002  # 2 MeV
    P = []
    for L in L_km:
        delta = 1.26693 * dm2 * float(L) / E_GeV
        P.append(float(two_flavour_probability(theta=theta, delta=delta)))
    return {"modelo":"2 sabores vacío","theta_rad":theta,"dm2_eV2":dm2,"L_km":L_km.tolist(),"E_GeV":E_GeV,"P_transicion":P,"estado":"simulado","nota":"parámetros declarados (toy); no ajuste a datos reales / no PREM."}


def run(*, seeds):
    return {
        "experimento":"p2_geofisica_qg_smoke",
        "estado":"simulado",
        "backend":"numpy/exacto",
        "seeds":seeds,"n_runs":len(seeds),
        "clock_redshift": clock_toy(),
        "density_inversion_toy": density_inversion_toy(seeds),
        "msw_vacuum_baseline": msw_vacuum_toy(),
        "nota":"Toys sintéticos declarados. No datos PREM/campo/densidades reales. m-qg no aplica aquí; fase/observables en unidades del modelo."
    }


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--smoke",action="store_true"); ap.add_argument("--out",type=Path,default=Path("experiments/results/p2_geofisica_qg_smoke.json"))
    args=ap.parse_args(); seeds=[0,1] if args.smoke else list(range(5))
    res=run(seeds=seeds); args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(res,indent=2,ensure_ascii=False),encoding="utf-8")
    c=res["clock_redshift"]; d=res["density_inversion_toy"]["rmse"]; m=res["msw_vacuum_baseline"]
    print(f"clock phases_rad={c['phases_rad']}")
    for row in d: print(f"density noise={row['noise_sigma']} rmse_media={row['rmse_rho']['media']}")
    print(f"msw estado={m.get('estado')}")
    print(f"estado={res['estado']}")

if __name__=='__main__': main()
