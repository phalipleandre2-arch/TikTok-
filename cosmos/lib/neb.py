"""Nébuleuses : distorsion de domaine + filaments + relief, guidés par la palette mesurée."""
from core import *; import noise as N
def nebula(frame, sigma=8, holes=(), warp=16, k=1.1, scale=70, kind='cloud', seed=0, local=.35, dz=2.5, aniso=(1, 1), sharp=.5, g=None, km=None):
    x, y = grid(); u, v = x/scale/aniso[0], y/scale/aniso[1]; g = g or guide(frame, sigma, holes)
    qx = N.fbm(u*.8, v*.8, 3.1, o=8, gain=.56, seed=seed+20); qy = N.fbm(u*.8, v*.8, 9.7, o=8, gain=.56, seed=seed+40)
    c = look(g, x+qx*warp*2, y+qy*warp*2); s0 = lum(c); s0 = cv2.GaussianBlur(s0, (0, 0), 9*TS); gr = np.hypot(cv2.Sobel(s0, 5, 1, 0), cv2.Sobel(s0, 5, 0, 1))*TS/(s0+.006)
    amp = np.clip(.30+cv2.GaussianBlur(gr, (0, 0), 16*TS)*26, 0, 1.25)*np.clip(.85+1.1*N.fbm(u*.35, v*.35, 5, o=3, seed=seed+60), .35, 1.4)   # détail concentré là où la matière varie
    if km is not None: amp = amp*km
    U, V = u+qx*1.1, v+qy*1.1
    if kind == 'cloud': d = .62*(1-N.billow(U, V, 0, o=8, gain=.55, seed=seed))+.38*N.ridged(U*1.7, V*1.7, 4, o=7, seed=seed+3); d = d-d.mean()
    elif kind == 'fil': d = N.ridged(U, V, 0, o=9, gain=.62, seed=seed); d = d-d.mean()
    else: d = N.fbm(U, V, 0, o=8, seed=seed)
    d = d/(d.std()+1e-6)*amp
    L = lum(c); Lb = cv2.GaussianBlur(L, (0, 0), 38*TS); lc = (L+.004)/(Lb+.004)
    c = c*np.clip(lc, .3, 3)[..., None]**local*np.exp(k*.42*np.clip(d, -2.6, 2.6)-.09*k*k)[..., None]
    if sharp: c = np.maximum(c+sharp*(c-cv2.GaussianBlur(c, (0, 0), 2.2*TS)), 0)
    dep = cv2.GaussianBlur(np.clip(L/(np.percentile(L, 99)+1e-4), 0, 1), (0, 0), 14*TS)*dz+cv2.GaussianBlur(d.astype(np.float32), (0, 0), 7*TS)*dz*.12
    return c.astype(np.float32), dep.astype(np.float32), d
def blank(c, *holes):
    """assombrit la toile derrière les objets opaques"""
    x, y = grid(); 
    for X, Y, r in holes: c = c*N.sstep(r*.85, r*1.1, np.hypot(x-X, y-Y))[..., None]
    return c

def puff(x, y, s, seed=0, rough=.5):
    """hauteur de volutes (cumulus) : union de sphères à 4 échelles"""
    q1 = N.fbm(x/s*.7, y/s*.7, 2, o=2, seed=seed+1); q2 = N.fbm(x/s*.7, y/s*.7, 8, o=2, seed=seed+2); X, Y = x/s+q1*.4, y/s+q2*.4; h = 0.; a = 1.; t = 0.
    for i, k in enumerate((1., 2.3, 5.1, 11.)):
        w, _ = N.worley(X*k+i*3.1, Y*k, i*1.7, seed+i); h = h+a*np.sqrt(np.clip(1-(w/.85)**2, 0, 1)); t += a; a *= rough
    return h/t
def shade(h, lx, ly, k=9., amb=.25):
    """éclairage du relief par une direction (vers la lumière, repère image)"""
    h = cv2.GaussianBlur(h.astype(np.float32), (0, 0), 1.1*TS); gx, gy = cv2.Sobel(h, 5, 1, 0)/8*TS, cv2.Sobel(h, 5, 0, 1)/8*TS
    n = np.sqrt(1+(k*gx)**2+(k*gy)**2); m = np.sqrt(lx*lx+ly*ly)+1e-6; d = (-(k*gx)*lx/m-(k*gy)*ly/m)*.8+.6; return amb+(1-amb)*np.clip(d/n, 0, 1.5)

import numba as nb
@nb.njit(fastmath=True)
def _zbuf(S, x0, y0, st, H):
    h, w = H.shape
    for i in range(len(S)):
        X, Y, Z, r = S[i]; a = (X-x0)/st; b = (Y-y0)/st; q = r/st
        for j in range(max(0, int(b-q)), min(h, int(b+q)+2)):
            for k in range(max(0, int(a-q)), min(w, int(a+q)+2)):
                d = q*q-(k-a)**2-(j-b)**2
                if d > 0:
                    z = Z+d**.5*st
                    if z > H[j, k]: H[j, k] = z
def cumulus(x, y, cen, seed=0, n1=16, n2=12, k1=.46, k2=.42, fine=1., warp=0.):
    """vrai cumulus : grosses sphères -> bourgeons -> petits bourgeons ; rend (relief px, masque, éclairage(lx, ly))"""
    R = np.random.default_rng(seed); L = [np.asarray(cen, np.float64)]
    for n, k in ((n1, k1), (n2, k2), (7, .42), (6, .45)):
        p = L[-1]; v = R.normal(0, 1, (len(p), n, 3)); v[..., 2] = np.abs(v[..., 2]); v /= np.linalg.norm(v, axis=-1)[..., None]; r = p[:, None, 3]*k*R.uniform(.55, 1.15, (len(p), n)); c = p[:, None, :3]+v*p[:, None, 3:4]*.88
        L.append(np.concatenate([c, r[..., None]], -1).reshape(-1, 4))
    st = float(x[0, 1]-x[0, 0]); H = np.full(x.shape, -999., np.float64); _zbuf(np.concatenate(L), float(x[0, 0]), float(y[0, 0]), st, H); m = (H > -900).astype(np.float32); lo = H[H > -900].min(); H = np.where(m > 0, H, lo).astype(np.float32); 
    if warp:            # déformation turbulente : les lobes deviennent des volutes de fumée
        wx = (N.fbm(x/26, y/26, 3., o=7, gain=.55, seed=seed+80)*warp*2.2/st).astype(np.float32); wy = (N.fbm(x/26, y/26, 9., o=7, gain=.55, seed=seed+81)*warp*2.2/st).astype(np.float32)
        jj, ii = np.meshgrid(np.arange(x.shape[1], dtype=np.float32), np.arange(x.shape[0], dtype=np.float32)); H = cv2.remap(H, jj+wx, ii+wy, 1, borderMode=1); m = cv2.remap(m, jj+wx, ii+wy, 1, borderMode=1)
    H = H+fine*m*(1.5*N.fbm(x/5, y/5, 1., o=7, gain=.6, seed=seed+70)+2.4*N.ridged(x/16, y/16, 2., o=7, gain=.58, seed=seed+71)).astype(np.float32)
    def light(lx, ly, lz=.45, amb=.2, soft=.8):
        h = cv2.GaussianBlur(H, (0, 0), soft/st); gx, gy = cv2.Sobel(h, 5, 1, 0)/8/st, cv2.Sobel(h, 5, 0, 1)/8/st; q = np.sqrt(1+gx*gx+gy*gy); l = np.sqrt(lx*lx+ly*ly+1e-6); e = np.sqrt(1+lz*lz)
        d = np.clip(((-(gx*lx+gy*ly)/l+lz)/q/e+.42)/1.42, 0, 1)**1.35; ao = np.clip((h-cv2.GaussianBlur(h, (0, 0), 7/st))/9+.62, .12, 1.15)*np.clip((h-cv2.GaussianBlur(h, (0, 0), 1.6/st))/1.6*fine+1-.15*fine, .35, 1.3); return (amb+(1-amb)*d)*ao
    m = cv2.GaussianBlur(m, (0, 0), 3.2/st); m = N.sstep(.18, .85, m+.22*N.fbm(x/7, y/7, 4., o=6, seed=seed+72)*(m > .02)).astype(np.float32); return H, m, light
