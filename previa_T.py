"""Pérdida de coherencia aprendida de los pares casi juntos (≤ 2,5 m), donde la coherencia del campo es casi 1 cualquiera sea el suelo.
Cada captura tiene una de las formas de T; las formas salen de un reparto común desconocido, Dirichlet(α·parejo), con α también desconocido (ln α parejo). Gibbs → probabilidad de cada forma para una captura nueva. Sin pares cercanos queda pareja, como antes.
Como el núcleo promedia filas con igual peso, la tabla se rehace repitiendo formas en proporción a su probabilidad."""
import numpy as np; from scipy.special import j0, logsumexp, gammaln
def vero(p, T, c=None, q0=.05):
    """(par cercano, forma): ln L de las coherencias reales; a ~2 m J0 depende poco de la velocidad: se promedia c entre la mitad y el doble de la curva medida por los golpes"""
    q = np.where(p.r < 2.5)[0]; o = np.zeros((len(q), len(T)))
    for a, i in enumerate(q):
        h = []; LR = np.asarray(p.L[i], float); LR = LR-np.log(np.trapezoid(np.exp(LR-LR.max(1, keepdims=True)), p.R, axis=1)/2)[:, None]-LR.max(1, keepdims=True); LR = np.logaddexp(np.log1p(-q0)+LR, np.log(q0)) if q0 else LR      # cada columna puede ser ajena con probabilidad q0, como en el resto del ajuste
        for e in ((1.,) if p.r[i] < .5 or c is None else np.geomspace(.5, 2, 9)):
            J = np.ones(len(p.f)) if p.r[i] < .5 or c is None else j0(2*np.pi*p.f*p.r[i]/(c*e)); x = T*J[None]; l = np.zeros(len(T))
            for b in np.array_split(np.arange(len(p.f)), 3): l += np.logaddexp.reduce([np.array([sum(np.interp(x[t, j], p.R, LR[j]) for j in b) for t in range(len(T))])*p.eta], 0)
            h.append(l)
        o[a] = logsumexp(h, 0)-np.log(len(h))
    return q, o
def predictiva(l, it=20000, sem=0, rango=(.01, 100.)):
    n, K = l.shape
    if not n: return np.full(K, 1/K), np.nan
    g = np.random.default_rng(sem); e = np.exp(l-l.max(1, keepdims=True)); t = l.argmax(1); A = np.geomspace(*rango, 60); a = 1.; w = np.zeros(K); al = []
    for s in range(it):
        for i in range(n): m = np.bincount(np.delete(t, i), minlength=K); q = e[i]*(a/K+m); t[i] = np.searchsorted(np.cumsum(q), g.random()*q.sum())
        m = np.bincount(t, minlength=K); m_ = m[m > 0]; v = gammaln(A)-gammaln(A+n)+sum(gammaln(A/K+k)-gammaln(A/K) for k in m_); v = np.exp(v-v.max()); a = A[min(np.searchsorted(np.cumsum(v), g.random()*v.sum()), 59)]
        if s > it//10: w += (a/K+m)/(a+n); al.append(a)
    return w/w.sum(), float(np.median(al))
def repetir(T, w, n=32): i = np.searchsorted(np.cumsum(w), (np.arange(n)+.5)/n); return T[np.minimum(i, len(T)-1)]
