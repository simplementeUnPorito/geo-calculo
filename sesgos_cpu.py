"""Prueba de sesgo de la velocidad con ruido ambiente, versión autónoma para CPU (numpy, scipy, numba). Mismo modelo que fuentes_gpu.py + sesgos_fuentes.py.
Datos: datos_sesgo.npz (verosimilitudes de coherencia de 18 capturas; no hay registros crudos).
uso: sesgos_cpu.py comprobar | sesgos_cpu.py CAMPO DESDE HASTA [muestras=800]     agrega una línea por simulación a sesgos_CAMPO.csv y retoma donde quedó
ROBUSTO=1 en el entorno: con la parte libre por captura.
CAMPO: parejo, una, tres, cambian, mitad, cercanas, cercanas_cambian"""
import sys, os, csv, time, numpy as np; from numba import njit, prange; from scipy.special import j0, logsumexp
A = os.path.dirname(os.path.abspath(__file__)); Z = np.load(os.path.join(A, os.environ.get('DATOS', 'datos_sesgo.npz'))); f, r, R, TE, eta = Z['f'], Z['r'], Z['R'], Z['TE'], float(Z['eta']); REAL = {k: Z[k].astype(float) for k in ('L', 'SI', 'IM')}; DR = R[1]-R[0]; NF, NP = len(f), len(r)
XT = np.arange(0, 400, .002); JT = j0(XT); ROB = bool(os.environ.get('ROBUSTO'))      # cada captura puede apartarse de las fuentes compartidas con probabilidad e (una incógnita más)
@njit(parallel=True, fastmath=True, cache=True)
def nucleo(K, D, G, L, SI, IM, W, r, TE, R0, DR, eta, JT, EP):
    n, NF = K.shape; NP, NW, NT = len(r), len(W), len(TE); N = W.shape[1]-1; NR = L.shape[2]; o = np.zeros(n)
    for a in prange(n):
        gr = np.zeros((N+1, NF)); gi = np.zeros((N+1, NF)); T = np.zeros((NW+48)*NT); tot = 0.
        for i in range(NP):
            for q in range(NF):
                x = K[a, q]*r[i]/.002; j = min(int(x), len(JT)-2); gr[0, q] = JT[j]+(x-j)*(JT[j+1]-JT[j])
                for m in range(N): t = K[a, q]*D[a, m, i]; gr[m+1, q] = G[a, m, i]*np.cos(t); gi[m+1, q] = G[a, m, i]*np.sin(t)
            h = 0
            nw = NW+48 if EP[a] > 0 else NW
            for w in range(nw):
                pe = np.log((1-EP[a])/NW) if w < NW else np.log(EP[a]/48); mu = -1+2*((w-NW)//4+.5)/12; be = ((w-NW) % 4+.5)/4
                for t in range(NT):
                    v = 0.
                    for q in range(NF):
                        re = im = 0.
                        if w < NW:
                            for m in range(N+1): re += W[w, m]*gr[m, q]; im += W[w, m]*gi[m, q]
                        else: x = K[a, q]*r[i]*mu; re = (1-be)*gr[0, q]+be*np.cos(x); im = be*np.sin(x)
                        x = min(max((TE[t]*re-R0)/DR, 0.), NR-1.); j = min(int(x), NR-2); x -= j; d = SI[i, q, j]*(1-x)+SI[i, q, j+1]*x; e = (TE[t]*im-IM[i, q, j]*(1-x)-IM[i, q, j+1]*x)/d
                        v += np.log(.95*np.exp(L[i, q, j]*(1-x)+L[i, q, j+1]*x-.5*e*e)*.7978845608/d+.05)
                    T[h] = v*eta+pe; h += 1
            mx = T[:h].max(); tot += mx+np.log(np.exp(T[:h]-mx).sum()/NT)
        o[a] = tot
    return o
class M:
    def __init__(s, N, T, NW=60, sem=5): s.N, s.T = N, T; s.W = np.random.default_rng(sem).dirichlet(np.ones(N+1), NW)
    def c(s, u): return 90*np.exp(u[:, :1]*np.log(600/90))*(f/f.mean())**(-.8*u[:, 1:2])
    def __call__(s, u):
        N = s.N; th = np.pi*u[:, :N]; D = 15*np.exp(u[:, N:2*N]*np.log(1000/15)); X, Y = (D*np.cos(th))[..., None], (D*np.sin(th))[..., None]; d1, d2 = np.hypot(X+r/2, Y), np.hypot(X-r/2, Y)
        return nucleo(2*np.pi*f/s.c(u[:, 2*N:2*N+2]), d1-d2, np.sqrt(4*d1*d2)/(d1+d2), s.T['L'], s.T['SI'], s.T['IM'], s.W, r, TE, R[0], DR, eta, JT, np.clip(u[:, -1], 1e-4, 1-1e-4) if ROB else np.zeros(len(u)))
def smc(L, dim, sem, n=700):
    """temperado con mitad de muestra efectiva, 8 barridas por escalón y 16 en el último; devuelve ln Z y la población"""
    g = np.random.default_rng(sem); X = g.random((n, dim)); l = L(X); b = lz = 0.
    while b < 1:
        lo, hi = b, 1.
        for _ in range(30):
            m = (lo+hi)/2 if _ else 1.; w = np.exp((m-b)*(l-l.max())); ok = w.sum()**2/(w**2).sum() > .5*n
            if _ == 0 and ok: lo = 1.; break
            lo, hi = (m, hi) if ok else (lo, m)
        w = (lo-b)*l; lz += logsumexp(w)-np.log(n); w = np.exp(w-logsumexp(w)); b = lo; q = np.searchsorted(np.cumsum(w), (np.arange(n)+g.random())/n).clip(0, n-1); X, l = X[q], l[q]
        for it in range(8 if b < 1 else 16):
            i, j = g.integers(n, size=(2, n)); ga = np.where(g.random(n) < .1, 1., 2.38/np.sqrt(2*dim)*np.exp(g.normal(0, .5, n)))[:, None]; m = g.random((n, dim)) < (1 if it % 2 else .4); Y = np.abs((X+m*(ga*(X[i]-X[j])+g.normal(0, .01, (n, dim))))%2); Y = np.where(Y > 1, 2-Y, Y); ly = L(Y); a = np.log(g.random(n)) < b*(ly-l); X[a], l[a] = Y[a], ly[a]
    return lz, X
def simula(campo, s):
    g = np.random.default_rng(s); c0 = np.exp(g.uniform(np.log(130), np.log(420))); ex = g.uniform(0, .8); ne = {'parejo': 0, 'una': 1}.get(campo, 3); lej = lambda: (g.uniform(0, np.pi, 3), np.exp(g.uniform(np.log(18), np.log(80), 3))); fijo = lej(); T = {k: v.copy() for k, v in REAL.items()}; k = 2*np.pi*f/(c0*(f/f.mean())**-ex); cerca = campo.startswith('cercanas')
    for i in range(NP):
        w = g.dirichlet(np.ones(ne+1)) if ne else np.ones(1); K = w[0]*j0(k*r[i])+0j; t, dd = lej() if campo in ('cambian', 'cercanas_cambian') or (campo == 'mitad' and g.random() < .5) else fijo
        for m in range(ne):
            if cerca: a, b = np.hypot(dd[m]*np.cos(t[m])+r[i]/2, dd[m]*np.sin(t[m])), np.hypot(dd[m]*np.cos(t[m])-r[i]/2, dd[m]*np.sin(t[m])); K = K+w[m+1]*np.sqrt(4*a*b)/(a+b)*np.exp(1j*k*(a-b))
            else: K = K+w[m+1]*np.exp(1j*k*r[i]*np.cos(t[m]))
        l = REAL['L'][i]; e = np.exp(l-l.max(1, keepdims=True)); e /= e.sum(1, keepdims=True); mu = e@R; sr = np.sqrt((e*(R-mu[:, None])**2).sum(1)); si = np.median(REAL['SI'][i], 1); te = Z['TT'][g.integers(len(Z['TT']))] if 'TT' in Z.files else g.uniform(.4, .95); z = g.standard_normal((2, NF+4)); z = np.apply_along_axis(lambda x: np.convolve(x, [.35, 1, .35], 'same')[2:-2], 1, z)/np.sqrt(1+2*.35**2)
        a = -.5*((R-(te*K.real+sr*z[0])[:, None])/sr[:, None])**2; a -= np.log(np.trapezoid(np.exp(a), R, axis=1)/2)[:, None]; T['L'][i] = a; T['SI'][i] = si[:, None]; T['IM'][i] = (te*K.imag+si*z[1])[:, None]
    return c0, T
def una(campo, s, n):
    c0, T = simula(campo, s); lz, C = [], []
    for N in range(5): m = M(N, T); z, X = smc(m, 2*N+2+ROB, s, n); lz.append(z); C.append(m.c(X[:, 2*N:2*N+2])[:, NF//2])
    w = np.exp(np.array(lz)-logsumexp(lz)); c, W = np.concatenate(C), np.repeat(w/n, n); i = np.argsort(c); h = np.cumsum(W[i]); return c0, *np.interp([.05, .5, .95], h, c[i]), float(np.interp(c0, c[i], h, 0, 1)), int(w.argmax())
if __name__ == '__main__':
    if len(sys.argv) < 2: sys.exit(__doc__)
    if sys.argv[1] == 'comprobar': u = np.random.default_rng(1).random((40, 10)); v = M(4, REAL)(u); print('diferencia máxima con la referencia de GPU', abs(v-Z['ref']).max(), 'de', np.ptp(v)); t = time.time(); M(4, REAL)(np.random.default_rng(2).random((800, 10))); print(f'800 evaluaciones con 4 fuentes: {time.time()-t:.2f} s'); sys.exit()
    campo, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); n = int(sys.argv[4]) if len(sys.argv) > 4 else 800; p = os.path.join(A, f'sesgos_{campo}{"_robusto" if ROB else ""}.csv'); H = {int(x['sim']): x for x in csv.DictReader(open(p))} if os.path.exists(p) else {}
    for s in range(a, b):
        if s in H: continue
        t = time.time(); o = una(campo, s, n); nuevo = not os.path.exists(p)
        with open(p, 'a', newline='') as h: w = csv.writer(h); nuevo and w.writerow(['sim', 'c_real', 'p5', 'mediana', 'p95', 'percentil', 'fuentes']); w.writerow([s, *(round(x, 4) for x in o[:5]), o[5]])
        print(campo, s, [round(x, 2) for x in o], f'{time.time()-t:.0f} s', flush=True)
    B = [(float(x['mediana'])/float(x['c_real'])-1, float(x['percentil'])) for x in csv.DictReader(open(p))]; e, u = np.array(B).T; print(f'{campo}: n {len(e)}, sesgo {100*np.median(e):+.1f} %, error típico {100*np.median(abs(e)):.1f} %, cobertura 68/90: {100*np.mean(abs(u-.5) < .34):.0f}/{100*np.mean(abs(u-.5) < .45):.0f}')
