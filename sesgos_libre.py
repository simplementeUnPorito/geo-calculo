"""Tarea 2 de TAREAS.md: el modelo de sesgos_cpu.py (fuentes compartidas por todas las capturas, reparto de fuerza
libre por captura) más UNA dirección libre por captura, que se promedia en vez de ajustarse.
- La onda libre es plana: exp(i k r cos φ), φ en [0, π) (el signo de la fase lo da cos φ).
- Su peso entra como un componente más del Dirichlet (concentración 1, igual que los demás): Dir(1,…,1) en N+2.
- El promedio es conjunto sobre (reparto, φ): cada uno de los 60 repartos del modelo original se repite con NPHI
  ángulos estratificados (φ = π(j+u)/NPHI, u fijo por reparto), así la integral sobre φ es una red de paso π/NPHI
  y el costo sube NPHI veces, no 60·NPHI.
- Con peso libre 0 el núcleo da exactamente lo mismo que sesgos_cpu.M (se comprueba con `comprobar`).
Por qué promediar y no ajustar φ: con una dirección ajustada por captura, cada captura solo mide c/cos φ y el
ajuste puede llevar todas a cos φ < 1 (velocidad baja sin castigo); eso es lo que dio error típico 21–33 % y
cobertura 35–55 % en sesgos.py. Promediada con previa uniforme en ángulo, la parte libre paga su volumen.
uso: sesgos_libre.py comprobar | sesgos_libre.py CAMPO DESDE HASTA [muestras=800] [NPHI=4]  → sesgos_libre_CAMPO.csv"""
import sys, os, csv, time, numpy as np; from numba import njit, prange; from scipy.special import logsumexp
import sesgos_cpu as S
TT = np.asarray(S.Z['TT'], float) if 'TT' in S.Z.files else np.repeat(S.TE[:, None], S.NF, 1)      # fracción de campo común: por frecuencia si el archivo la trae
@njit(parallel=True, fastmath=True, cache=True)
def nucleo_libre(K, D, G, L, SI, IM, W, PH, r, TE, R0, DR, eta, JT):
    n, NF = K.shape; NP, NW, NT = len(r), len(W), len(TE); N = W.shape[1]-2; NR = L.shape[2]; o = np.zeros(n)
    for a in prange(n):
        gr = np.zeros((N+1, NF)); gi = np.zeros((N+1, NF)); T = np.zeros(NW*NT); RE = np.zeros(NF); IMG = np.zeros(NF); tot = 0.
        for i in range(NP):
            for q in range(NF):
                x = K[a, q]*r[i]/.002; j = min(int(x), len(JT)-2); gr[0, q] = JT[j]+(x-j)*(JT[j+1]-JT[j])
                for m in range(N): t = K[a, q]*D[a, m, i]; gr[m+1, q] = G[a, m, i]*np.cos(t); gi[m+1, q] = G[a, m, i]*np.sin(t)
            h = 0
            for w in range(NW):
                cph = np.cos(PH[w])
                for q in range(NF):      # la mezcla no depende de TE: se arma una vez por reparto (antes, NT veces)
                    re = im = 0.
                    for m in range(N+1): re += W[w, m]*gr[m, q]; im += W[w, m]*gi[m, q]
                    if W[w, N+1] != 0.: ph = K[a, q]*r[i]*cph; re += W[w, N+1]*np.cos(ph); im += W[w, N+1]*np.sin(ph)
                    RE[q] = re; IMG[q] = im
                for t in range(NT):
                    v = 0.
                    for q in range(NF):
                        re = RE[q]; im = IMG[q]
                        x = min(max((TE[t, q]*re-R0)/DR, 0.), NR-1.); j = min(int(x), NR-2); x -= j; d = SI[i, q, j]*(1-x)+SI[i, q, j+1]*x; e = (TE[t, q]*im-IM[i, q, j]*(1-x)-IM[i, q, j+1]*x)/d
                        v += np.log(.95*np.exp(L[i, q, j]*(1-x)+L[i, q, j+1]*x-.5*e*e)*.7978845608/d+.05)
                    T[h] = v*eta; h += 1
            mx = T.max(); tot += mx+np.log(np.exp(T-mx).mean())
        o[a] = tot
    return o
class ML(S.M):
    def __init__(s, N, T, NW=60, sem=5, nphi=4, libre=True):
        super().__init__(N, T, NW, sem); g = np.random.default_rng(sem+1000)
        W = np.random.default_rng(sem).dirichlet(np.ones(N+2), NW) if libre else np.c_[s.W, np.zeros(NW)]
        u = g.random(NW); s.WL = np.repeat(W, nphi, 0); s.PH = (np.pi*(np.arange(nphi)[None]+u[:, None])/nphi).ravel()
    def __call__(s, u):
        N = s.N; th = np.pi*u[:, :N]; D = 15*np.exp(u[:, N:2*N]*np.log(1000/15)); X, Y = (D*np.cos(th))[..., None], (D*np.sin(th))[..., None]; d1, d2 = np.hypot(X+S.r/2, Y), np.hypot(X-S.r/2, Y)
        return nucleo_libre(2*np.pi*S.f/s.c(u[:, 2*N:]), d1-d2, np.sqrt(4*d1*d2)/(d1+d2), s.T['L'], s.T['SI'], s.T['IM'], s.WL, s.PH, S.r, TT, S.R[0], S.DR, S.eta, S.JT)
def una(campo, s, n, nphi):
    c0, T = S.simula(campo, s); lz, C = [], []
    for N in range(5): m = ML(N, T, nphi=nphi); z, X = S.smc(m, 2*N+2, s, n); lz.append(z); C.append(m.c(X[:, 2*N:])[:, [0, S.NF//2, -1]])
    w = np.exp(np.array(lz)-logsumexp(lz)); c, W = np.concatenate(C), np.repeat(w/n, n); g = np.random.default_rng(s); g.uniform(); ex = g.uniform(0, .8); o = []
    for k, j in enumerate((0, S.NF//2, S.NF-1)): v = c0*(S.f[j]/S.f.mean())**-ex; i = np.argsort(c[:, k]); h = np.cumsum(W[i]); o += [v, *np.interp([.05, .5, .95], h, c[i, k]), float(np.interp(v, c[i, k], h, 0, 1))]
    return o, int(w.argmax())
if __name__ == '__main__':
    if len(sys.argv) < 2: sys.exit(__doc__)
    if sys.argv[1] == 'comprobar':
        u = np.random.default_rng(1).random((40, 10)); a = S.M(4, S.REAL)(u); b = ML(4, S.REAL, libre=False)(u); print('peso libre 0 contra sesgos_cpu.M, diferencia máxima', abs(a-b).max())
        for nphi in (4, 8): t = time.time(); ML(4, S.REAL, nphi=nphi)(np.random.default_rng(2).random((800, 10))); print(f'800 evaluaciones, 4 fuentes, NPHI {nphi}: {time.time()-t:.2f} s')
        sys.exit()
    campo, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); n = int(sys.argv[4]) if len(sys.argv) > 4 else 800; nphi = int(sys.argv[5]) if len(sys.argv) > 5 else 4; p = os.path.join(os.getcwd(), f'sesgos_libre_{campo}.csv'); H = {int(x['sim']): x for x in csv.DictReader(open(p))} if os.path.exists(p) else {}
    for s in range(a, b):
        if s in H: continue
        t = time.time(); o, k = una(campo, s, n, nphi); nuevo = not os.path.exists(p)
        with open(p, 'a', newline='') as h: w = csv.writer(h); nuevo and w.writerow(['sim']+[f'{q}_{x}' for x in (4, 6, 7.75) for q in ('real', 'p5', 'p50', 'p95', 'percentil')]+['fuentes', 'segundos']); w.writerow([s, *(round(x, 4) for x in o), k, round(time.time()-t)])
        print(campo, s, [round(x, 2) for x in o], k, f'{time.time()-t:.0f} s', flush=True)
