from __future__ import annotations
import math, numpy as np
from .qecho import readout_affine, invert_readout, mse_raw_vs_inverted, drag_free_point, sector_readout_error_order
from .qkd import qber as qkd_qber, key_rate_individual, sifted_bits_for_qber_sigma
from .qrng import certified_min_entropy, point_min_entropy, block_drift_chi2, toeplitz_extract, bell_chsh
from .statistics import qg_estimate

RAD_PER_QGA = 2.0*math.pi/1000.0

def _binom(p,n,rng):
    return int(rng.binomial(n, np.clip(p,0,1)))

# P1 Readout/echo (T01-T04)
def t01_readout_affine_bias(e01=0.03,e10=0.02,m_true=200.0,N=4096,trials=800,seed=174001):
    rng=np.random.default_rng(seed)
    m_obs=readout_affine(m_true,e01,e10)
    p1=(1-m_obs/1000)/2
    raw,cor=[],[]
    for _ in range(trials):
        k1=_binom(p1,N,rng)
        m_hat=1000*(1-2*k1/N)
        m_cor=invert_readout(m_hat,e01,e10)
        raw.append(abs(m_hat-m_true)); cor.append(abs(m_cor-m_true))
    return float(np.mean(raw)-np.mean(cor))

def t02_readout_inversion_mse(e01=0.03,e10=0.02,m_true=200.0,N=4096,N_cal=200000,seed=174002):
    mse_raw,mse_inv,_,_=mse_raw_vs_inverted(m_true,e01,e10,N,N_cal)
    return float(mse_raw/max(mse_inv,1e-12))

def t03_sector_filter_residual(n=4,e01=0.03,e10=0.02):
    p=np.array([0.4,0.3,0.2,0.1])
    _, maxres, bound = sector_readout_error_order(p,e01,e10)
    raw_order = e01 + e10
    return float(1000*(raw_order - maxres))

def t04_drag_free_point_error(e01=0.03,e10=0.02,m_probe=200.0):
    mstar=drag_free_point(e01,e10)
    err_probe=abs(readout_affine(m_probe,e01,e10)-m_probe)
    err_star=abs(readout_affine(mstar,e01,e10)-mstar)
    return float(1000*(err_probe-err_star))

# P2 QKD (T05-T08)
def t05_qber_physical_clip(f=0.2,p=0.01,n_shots=4096,trials=600,seed=174005):
    rng=np.random.default_rng(seed)
    true=qkd_qber(f,p)
    raw,cor=[],[]
    for _ in range(trials):
        k=_binom(true,n_shots,rng)
        e_hat=k/n_shots
        e_cor=float(np.clip(e_hat,0,0.5))
        raw.append(abs(e_hat-true)); cor.append(abs(e_cor-true))
    return float(1000*(np.mean(raw)-np.mean(cor)))

def t06_key_rate_conservative_alarm(f=0.05,p=0.0,n_shots=8192,alpha=0.05,trials=600,seed=174006):
    rng=np.random.default_rng(seed)
    true_e=qkd_qber(f,p)
    safe=0
    for _ in range(trials):
        k=_binom(true_e,n_shots,rng)
        est=qg_estimate(n_shots-k,n_shots,method='wilson')
        e_hi=(1-est.low)/2
        # conservative: declare secure only if upper QBER still yields positive key
        if key_rate_individual(min(max(e_hi,1e-6),0.499))>0:
            safe += 1
    return float(safe/trials)

def t07_sifted_bits_ci_coverage(e=0.05,sigma_target=0.01,trials=500,seed=174007):
    # simulate estimating N needed; compare Wald vs Wilson coverage on e
    rng=np.random.default_rng(seed)
    N=int(sifted_bits_for_qber_sigma(e,sigma_target))
    N=max(N,100)
    wilson, wald = 0,0
    for _ in range(trials):
        k=_binom(e,N,rng)
        est=qg_estimate(N-k,N,method='wilson')
        # qg = 1-2e => e=(1-qg)/2
        e_lo=(1-est.high)/2; e_hi=(1-est.low)/2
        wilson += e_lo <= e <= e_hi
        e_hat=k/N; se=math.sqrt(max(e_hat*(1-e_hat)/N,1e-12))
        wald += (e_hat-1.96*se)<=e<=(e_hat+1.96*se)
    return float((wilson-wald)/trials)

def t08_intercept_resend_alarm(f=0.2,p=0.0,n_shots=4096,alpha=0.05,trials=600,seed=174008):
    rng=np.random.default_rng(seed)
    true_e=qkd_qber(f,p)
    det=0
    for _ in range(trials):
        k=_binom(true_e,n_shots,rng)
        est=qg_estimate(n_shots-k,n_shots,method='wilson')
        e_lo=(1-est.high)/2
        # alarm if lower bound on QBER > small threshold 0.01
        if e_lo > 0.01:
            det += 1
    return float(det/trials)

# P3 QRNG (T09-T12)
def t09_certified_min_entropy_gap(n=4096,seed=174009):
    rng=np.random.default_rng(seed)
    k0=_binom(0.5,n,rng)
    cert=certified_min_entropy(k0,n)
    point=point_min_entropy(k0,n)
    return float(point-cert)

def t10_block_drift_detection(n=4096,block=256,drift=0.03,seed=174010,trials=300):
    rng=np.random.default_rng(seed)
    det=0
    for t in range(trials):
        bits=np.zeros(n,dtype=int)
        nb=n//block
        for b in range(nb):
            p=0.5 + drift*(b-nb/2)/(nb/2)
            bits[b*block:(b+1)*block]=rng.binomial(1,np.clip(p,0,1),size=block)
        chi2,df,_=block_drift_chi2(bits,block)
        # chi2 critical approx
        from math import sqrt
        crit=df + 2.33*math.sqrt(2*df)
        det += chi2>crit
    return float(det/trials)

def t11_toeplitz_uniformity(n_input=1024,n_output=256,seed=174011,trials=500):
    rng=np.random.default_rng(seed)
    biases=[]
    for t in range(trials):
        bits=rng.integers(0,2,size=n_input,dtype=np.uint8)
        out=toeplitz_extract(bits,n_output,seed=seed+t)
        biases.append(abs(out.mean()-0.5)*100)
    return float(np.mean(biases))

def t12_bell_chsh_reporting():
    e=[0.7,0.7,0.7,-0.7]
    r=bell_chsh(e)
    return float(abs(r['S'] - 2.8))

FRONT_FUNCS = {
    'T01': t01_readout_affine_bias,
    'T02': t02_readout_inversion_mse,
    'T03': t03_sector_filter_residual,
    'T04': t04_drag_free_point_error,
    'T05': t05_qber_physical_clip,
    'T06': t06_key_rate_conservative_alarm,
    'T07': t07_sifted_bits_ci_coverage,
    'T08': t08_intercept_resend_alarm,
    'T09': t09_certified_min_entropy_gap,
    'T10': t10_block_drift_detection,
    'T11': t11_toeplitz_uniformity,
    'T12': t12_bell_chsh_reporting,
}
