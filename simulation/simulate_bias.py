"""Simulation for 'Bias-Transparent Fusion' (Sec. 7.2.4). Synthetic data only; fixed seed.
(a) pass-through law up to saturation, single window and sliding window
(b) invariance of in-range error to the weighting scheme
(c) scalar and angular elevation calibration for a level and a pitched radar
"""
import sys, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
r = np.random.default_rng(7); D2R = np.pi/180; SD = 0.05           # Doppler noise (m/s)
def scan(n, mu=0., su=8., se=0.):
    az = r.uniform(-60, 60, n)*D2R; el = (mu+su*r.standard_normal(n))*D2R; eo = el+se*D2R*r.standard_normal(n)
    f = lambda e: np.c_[np.cos(e)*np.cos(az), np.cos(e)*np.sin(az), np.sin(e)]
    return f(el), f(eo)
def rot(a, b):
    ca, sa, cb, sb = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
    return np.array([[ca,-sa,0],[sa,ca,0],[0,0,1]])@np.array([[cb,0,sb],[0,1,0],[-sb,0,cb]])
# ---------- (a)
U, _ = scan(60); B = U.T@U/SD**2; Q = rot(.4, .3)
F = Q@np.diag([30., 1.2, 25.])@Q.T*np.trace(B)                       # LiDAR information, one weak axis, not aligned with B
comm = np.linalg.norm(F@B-B@F)/np.linalg.norm(F@B)
L = np.linalg.cholesky(F+B); Li = np.linalg.inv(L); s, V = np.linalg.eigh(Li@B@Li.T); T = Li.T@V; j = int(np.argmax(s))
delta = T@np.eye(3)[j]*.05/np.linalg.norm(T[:, j]); dj = np.linalg.solve(T, delta)[j]
K = np.logspace(0, 5, 11); M = 1500; W = 60; res = {}
Lf = np.linalg.cholesky(F)
for mode in ('single', 'sliding'):
    out = []
    for k in K:
        S0 = F+k*B; Qp = np.linalg.inv(F+B)*.02                      # small process noise -> strong prior
        P = np.zeros((3, 3)); x = np.zeros((M, 3)); e = []
        for w in range(1 if mode == 'single' else W):
            zl = r.standard_normal((M, 3))@Lf.T                      # F x_l with noise covariance F
            zr = (B@delta)+r.standard_normal((M, 3))@np.linalg.cholesky(B).T
            if mode == 'single': Pf = 24*F; pb = r.standard_normal((M, 3))@np.linalg.cholesky(Pf).T   # unbiased prior
            else: Pf = P; pb = x@Pf
            S = Pf+S0; x = np.linalg.solve(S, (pb+zl+k*zr).T).T; P = np.linalg.inv(np.linalg.inv(S)+Qp)
        out.append(np.linalg.solve(T, x.T)[j].mean()/dj)
    res[mode] = np.array(out)
law = lambda s: K*s/(1-s+K*s)
s1 = np.sort(np.linalg.eigvals(np.linalg.solve(25*F+B, B)).real)[-1]
pred_s, pred_w = law(s1), law(s[j])
print('commutator', round(comm, 3), 'share fresh', s[j], 'single', s1, 'kc', (1-s[j])/s[j], (1-s1)/s1)
for n, p in (('single', pred_s), ('sliding', pred_w)): print(n, np.round(res[n], 3), 'max|err|', np.abs(res[n]-p).max().round(4))
# ---------- (b)
def wls(H, z, w): return np.linalg.solve(H.T@(w[:, None]*H), H.T@(w*z))
def irls(H, z, psi):
    x = np.linalg.lstsq(H, z, rcond=None)[0]
    for _ in range(60): x = wls(H, z, psi(np.abs(z-H@x)/SD))
    return x
q = np.array([1., 0, 0]); sch = {
 'uniform': lambda H, z: wls(H, z, np.ones(len(z))), 'directional': lambda H, z: wls(H, z, np.exp(2.2*(H@q)**2)**2),
 'random': lambda H, z: wls(H, z, R), 'Huber': lambda H, z: irls(H, z, lambda a: np.minimum(1, 1.345/np.maximum(a, 1e-9))),
 'Cauchy': lambda H, z: irls(H, z, lambda a: 1/(1+(a/2.385)**2))}
d = np.array([-.05, 0, .10]); IN = {k: [] for k in sch}; OUT = {k: [] for k in sch}; v = np.array([1., .1, -.3])
for _ in range(3000):
    U, _ = scan(60); R = r.uniform(.05, 3, 60); n = SD*r.standard_normal(60); H = -U; z = H@v+n
    zo = z.copy(); idx = np.argsort(U[:, 2])[:6]; zo[idx] += .5      # 10 % lowest returns corrupted
    for k, f in sch.items():
        x0 = f(H, z); IN[k].append(f(H, z+H@d)-x0); OUT[k].append(f(H, zo)-x0)
IN = {k: np.linalg.norm(np.mean(a, 0)) for k, a in IN.items()}; OUT = {k: np.linalg.norm(np.mean(a, 0)) for k, a in OUT.items()}
print('delta', np.linalg.norm(d)); print('in-range', IN); print('out-of-range', OUT)
# ---------- (c)
def trial(th, mu, su, N=4000, n=60):
    """1 m/s forward motion; elevation noise equal to elevation spread (lambda = 0.5)."""
    se = su; vr = np.array([np.cos(th*D2R), 0, -np.sin(th*D2R)]); lam = su**2/(su**2+se**2); tau2 = lam*(se*D2R)**2
    a = {k: [] for k in ('none', 'scalar', 'angular')}
    for _ in range(N):
        az = r.uniform(-60, 60, n)*D2R; el = (mu+su*r.standard_normal(n))*D2R; eo = el+se*D2R*r.standard_normal(n)
        f = lambda e: np.c_[np.cos(e)*np.cos(az), np.cos(e)*np.sin(az), np.sin(e)]
        z = -f(el)@vr+SD*r.standard_normal(n); uo = f(eo)
        cal = np.exp(-tau2/2)*f(mu*D2R+lam*(eo-mu*D2R))                # E[u | observed angles], Eq. (15)
        for k, H in (('none', uo), ('scalar', uo*[1, 1, lam]), ('angular', cal)):
            a[k].append(np.linalg.lstsq(-H, z, rcond=None)[0])
    m = {k: np.mean(b, 0) for k, b in a.items()}
    Rb = np.array([[np.cos(th*D2R), 0, -np.sin(th*D2R)], [0, 1, 0], [np.sin(th*D2R), 0, np.cos(th*D2R)]])
    return {k: (100*Rb@(b-vr), b[0]/vr[0], b[2]/vr[2] if th else np.nan) for k, b in m.items()}
C = {}
for nm, th, mu, su in (('A pitched mean 0', 19.7, 0, 8), ('B pitched mean 25', 19.7, 25, 8), ('C level mean 0', 0, 0, 8), ('B wide spread', 19.7, 25, 20)):
    c = trial(th, mu, su)
    print(nm, {k: (np.round(x[0], 2), 'norm %.1f' % np.linalg.norm(x[0]), 'radar slopes x %.3f z %.3f' % x[1:]) for k, x in c.items()})
    C[nm] = {k: x[0] for k, x in c.items()}
C.pop('B wide spread')
# ---------- figure
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'mathtext.fontset': 'stix', 'axes.linewidth': .6, 'pdf.fonttype': 42})
RD, G, BL, O = '#c0392b', '#1b8a78', '#2a5599', '#c77d0a'; f, a = plt.subplots(1, 3, figsize=(7.3, 2.45))
x = a[0]; Kf = np.logspace(0, 5, 300); lw = lambda s: Kf*s/(1-s+Kf*s)
x.semilogx(Kf, lw(s[j]), color=BL, lw=1.2, label='predicted, steady state'); x.semilogx(K, res['sliding'], 'o', color=BL, ms=4, label='simulated, sliding window')
x.semilogx(Kf, lw(s1), color=O, lw=1.2, ls='--', label='predicted, single window'); x.semilogx(K, res['single'], 's', color=O, ms=3.5, label='simulated, single window')
x.set_xlabel(r'gain $\kappa$'); x.set_ylabel('pass-through'); x.set_ylim(-.03, 1.75); x.set_yticks([0, .5, 1]); x.legend(frameon=False, fontsize=6.2, loc='upper left')
x = a[1]; X = np.arange(5); x.bar(X-.2, [IN[k] for k in sch], .38, color=RD, label='in-range error'); x.bar(X+.2, [OUT[k] for k in sch], .38, color=G, label='out-of-range error')
x.axhline(np.linalg.norm(d), color='k', lw=.7, ls=':'); x.text(4.55, np.linalg.norm(d)+.004, r'$\|\delta\|$', ha='right'); x.set_xticks(X, sch, rotation=25, ha='right'); x.set_ylabel('shift of radar velocity (m/s)'); x.set_ylim(0, max(max(OUT.values()), .11)*1.45); x.legend(frameon=False, fontsize=6.5, loc='upper right')
x = a[2]; X = np.arange(3)
for i, (k, c) in enumerate((('none', RD), ('scalar', O), ('angular', G))): x.bar(X+(i-1)*.27, [np.linalg.norm(b[k]) for b in C.values()], .26, color=c, label={'none': 'uncorrected', 'scalar': r'scalar, Eq. (16)', 'angular': 'angular, Eq. (15)'}[k])
x.set_xticks(X, ['pitched\nzero mean', 'pitched\n'+r'mean $25^\circ$', 'level\nzero mean']); x.set_ylim(0, 42); x.set_ylabel('velocity error (% of speed)'); x.legend(frameon=False, fontsize=6.5, loc='upper right')
for i, t in zip(a, 'abc'): i.set_title(f'({t})', fontsize=9); i.spines[['top', 'right']].set_visible(False)
f.tight_layout(w_pad=1.1); f.savefig(sys.argv[1] if len(sys.argv) > 1 else 'fig_simulation.pdf')
