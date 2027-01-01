"""Calibración del peso de las coherencias pasivas con velocidad conocida: ¿qué temperatura da intervalos del 90 % que contengan la verdad 90 de cada 100 veces?
Mismo modelo de ajuste que sesgos_libre.py. La simulación corrige lo que señaló la auditoría : verdad en la frecuencia que se compara, 10 % de columnas ajenas,
información de la parte imaginaria tomada en el máximo, y error lento entre columnas (LENTO = fracción de varianza).
Se muestrea con temperatura 0,5 y se repesa a las demás (misma población, ESS anotado).     uso: sesgos_cal.py CAMPO DESDE HASTA [muestras=400] [LENTO=0] [NPHI=2]  → cal_CAMPO_LENTO.csv"""
import sys, os, csv, time, numpy as np; from scipy.special import logsumexp, j0
from numba import njit, prange
import sesgos_cpu as S, sesgos_libre as SL
_o = np.argsort(SL.TT.mean(1)); TODAS = SL.TT; SL.TT = np.array([TODAS[q].mean(0) for q in np.array_split(_o, 12)])      # el ajuste promedia sobre 12 niveles de campo común; la simulación sortea entre los 32
FT = tuple(map(float, os.environ.get('TEMPS', '.25 .35 .5 .7 1. 1.25').split())); F0 = float(os.environ.get('BASE', '.5')); AJENOS = .1; JF = (0, S.NF//2, S.NF-1)
NI, PR = 81, 2
@njit(cache=True, fastmath=True)
def tabla(L, SI, IM):
    """ln p(re, im) de cada captura y frecuencia en una malla, para no evaluar exponenciales dentro del promedio"""
    NP, NF, NR = L.shape; NR = (NR-1)//PR+1; t = np.zeros((NP, NF, NR, NI), np.float32)
    for i in range(NP):
        for q in range(NF):
            for j in range(NR):
                for m in range(NI): e = (-1+2*m/(NI-1)-IM[i, q, j*PR])/SI[i, q, j*PR]; t[i, q, j, m] = np.log(.95*np.exp(L[i, q, j*PR]-.5*e*e)*.7978845608/SI[i, q, j*PR]+.05)
    return t
@njit(parallel=True, fastmath=True, cache=True)
def nucleo_tabla(K, D, G, TA, W, PH, r, TE, R0, DR, eta, JT):
    n, NF = K.shape; NP, NW, NT = len(r), len(W), len(TE); N = W.shape[1]-2; NR = TA.shape[2]; o = np.zeros(n)
    for a in prange(n):
        g_ = np.zeros((2, N+1, NF)); T = np.zeros(NW*NT); RE = np.zeros(NF); IMG = np.zeros(NF); tot = 0.
        for i in range(NP):
            for q in range(NF):
                x = K[a, q]*r[i]/.002; j = min(int(x), len(JT)-2); g_[0, 0, q] = JT[j]+(x-j)*(JT[j+1]-JT[j])
                for m in range(N): t = K[a, q]*D[a, m, i]; g_[0, m+1, q] = G[a, m, i]*np.cos(t); g_[1, m+1, q] = G[a, m, i]*np.sin(t)
            h = 0
            for w in range(NW):
                cph = np.cos(PH[w])
                for q in range(NF):
                    re = im = 0.
                    for m in range(N+1): re += W[w, m]*g_[0, m, q]; im += W[w, m]*g_[1, m, q]
                    ph = K[a, q]*r[i]*cph; RE[q] = re+W[w, N+1]*np.cos(ph); IMG[q] = im+W[w, N+1]*np.sin(ph)
                for t in range(NT):
                    v = 0.
                    for q in range(NF):
                        x = min(max((TE[t, q]*RE[q]-R0)/DR, 0.), NR-1.001); j = int(x); x -= j; y = min(max((TE[t, q]*IMG[q]+1)*.5*(NI-1), 0.), NI-1.001); k = int(y); y -= k
                        v += (TA[i, q, j, k]*(1-y)+TA[i, q, j, k+1]*y)*(1-x)+(TA[i, q, j+1, k]*(1-y)+TA[i, q, j+1, k+1]*y)*x
                    T[h] = v*eta; h += 1
            mx = T.max(); tot += mx+np.log(np.exp(T-mx).mean())
        o[a] = tot
    return o
class MT(SL.ML):
    def __init__(s, N, T, ta, nphi): super().__init__(N, T, nphi=nphi); s.ta = ta
    def __call__(s, u):
        N = s.N; th = np.pi*u[:, :N]; D = 15*np.exp(u[:, N:2*N]*np.log(1000/15)); X, Y = (D*np.cos(th))[..., None], (D*np.sin(th))[..., None]; d1, d2 = np.hypot(X+S.r/2, Y), np.hypot(X-S.r/2, Y)
        return nucleo_tabla(2*np.pi*S.f/s.c(u[:, 2*N:]), d1-d2, np.sqrt(4*d1*d2)/(d1+d2), s.ta, s.WL, s.PH, S.r, SL.TT, S.R[0], S.DR*PR, S.eta, S.JT)
def simula(campo, s, lento):
    g = np.random.default_rng([s, 77]); c0 = np.exp(g.uniform(np.log(110), np.log(480))); ex = g.uniform(0, .8); ne = {'parejo': 0, 'una': 1}.get(campo, 3); lej = lambda: (g.uniform(0, np.pi, 3), np.exp(g.uniform(np.log(18), np.log(80), 3))); fijo = lej(); T = {k: v.copy() for k, v in S.REAL.items()}; c = c0*(S.f/S.f.mean())**-ex; k = 2*np.pi*S.f/c; R = S.R; AC = .35
    for i in range(S.NP):
        w = g.dirichlet(np.ones(ne+1)) if ne else np.ones(1); K = w[0]*j0(k*S.r[i])+0j; t, dd = lej() if campo == 'cambian' or (campo == 'mitad' and g.random() < .5) else fijo
        for m in range(ne): K = K+w[m+1]*np.exp(1j*k*S.r[i]*np.cos(t[m]))
        l = S.REAL['L'][i]; e = np.exp(l-l.max(1, keepdims=True)); e /= e.sum(1, keepdims=True); mu = e@R; sr = np.sqrt((e*(R-mu[:, None])**2).sum(1)); si = S.REAL['SI'][i][np.arange(S.NF), l.argmax(1)]; te = TODAS[g.integers(len(TODAS))]
        z = g.standard_normal((2, S.NF+4)); z = np.array([np.convolve(x, [AC, 1, AC], 'same')[2:-2] for x in z])/np.sqrt(1+2*AC**2)
        if lento: u = g.standard_normal((2, S.NF)); q = np.exp(-.25/1.); [u.__setitem__((slice(None), j), q*u[:, j-1]+np.sqrt(1-q*q)*u[:, j]) for j in range(1, S.NF)]; z = np.sqrt(1-lento)*z+np.sqrt(lento)*u
        cen, ci = te*K.real+sr*z[0], te*K.imag+si*z[1]; aj = g.random(S.NF) < AJENOS; cen[aj], ci[aj] = g.uniform(-.9, .9, aj.sum()), g.uniform(-.4, .4, aj.sum())
        a = -.5*((R-cen[:, None])/sr[:, None])**2; a -= np.log(np.trapezoid(np.exp(a), R, axis=1)/2)[:, None]; T['L'][i] = a; T['SI'][i] = si[:, None]; T['IM'][i] = ci[:, None]
    return c[list(JF)], T
def una(campo, s, n, lento, nphi):
    v, T = simula(campo, s, lento); ta = tabla(T['L'], T['SI'], T['IM']); e0 = S.eta; lz, C, W = [], [], []
    for N in range(5):
        m = MT(N, T, ta, nphi); S.eta = e0*F0; z, X = S.smc(m, 2*N+2, s, n); l0 = m(X); w = []
        for t in FT: S.eta = e0*t; w.append((m(X) if t != F0 else l0)-l0)
        S.eta = e0; lz.append(z); C.append(m.c(X[:, 2*N:])[:, list(JF)]); W.append(w)
    W = np.array(W)+np.array(lz)[:, None, None]-np.log(n); C = np.concatenate(C); o = []      # (familia, temperatura, partícula)
    for j, t in enumerate(FT):
        w = W[:, j].ravel(); w = np.exp(w-logsumexp(w)); ess = 1/(w**2).sum()
        for k in range(3): i = np.argsort(C[:, k]); h = np.cumsum(w[i]); o.append([t, k, v[k], *np.interp([.05, .5, .95], h, C[i, k]), float(np.interp(v[k], C[i, k], h, 0, 1)), ess])
    return o
if __name__ == '__main__':
    if len(sys.argv) < 4: sys.exit(__doc__)
    campo, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); n = int(sys.argv[4]) if len(sys.argv) > 4 else 400; lento = float(sys.argv[5]) if len(sys.argv) > 5 else 0.; nphi = int(sys.argv[6]) if len(sys.argv) > 6 else 2; p = f'cal_{campo}_{lento:g}.csv'; H = {int(x['sim']) for x in csv.DictReader(open(p))} if os.path.exists(p) else set()
    for s in range(a, b):
        if s in H: continue
        t = time.time(); o = una(campo, s, n, lento, nphi); nuevo = not os.path.exists(p)
        with open(p, 'a', newline='') as h: w = csv.writer(h); nuevo and w.writerow(['sim', 'temperatura', 'frec', 'real', 'p5', 'p50', 'p95', 'percentil', 'ess', 'segundos']); w.writerows([s, *(round(float(x), 4) for x in q), round(time.time()-t)] for q in o)
        print(campo, lento, s, f'{time.time()-t:.0f} s', [[round(x, 1) for x in q[2:6]] for q in o if q[1] == 1 and q[0] in (.25, 1.)], flush=True)
