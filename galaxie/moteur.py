"""Moteur de rendu : bruit 3D, gaz volumétrique, disque, galaxie, trou noir, étoiles, finition. Tout en numba (processeur)."""
import os, numpy as np, cv2
from numba import njit, prange
from scipy import fft, ndimage
CACHE = os.environ.get('GALAXIE_CACHE', os.path.expanduser('~/.cache/galaxie')); os.makedirs(CACHE, exist_ok=True)
F = np.float32

def cache(name, fn):
    p = f'{CACHE}/{name}.npy'
    if os.path.exists(p): return np.load(p)
    a = fn(); np.save(p, a); return a

# ---------- bruit 3D périodique ----------
def _band(n, k0, seed):
    r = np.random.default_rng(seed); a = fft.rfftn(r.standard_normal((n, n, n), dtype=F), workers=4)
    f = [fft.fftfreq(n)*n]*2+[fft.rfftfreq(n)*n]; k = np.sqrt(f[0][:, None, None]**2+f[1][None, :, None]**2+f[2][None, None]**2)
    a *= np.exp(-(np.log2(np.maximum(k, .01)/k0)/.55)**2); a[0, 0, 0] = 0; b = fft.irfftn(a, (n, n, n), workers=4).astype(F); return b/b.std()
def bruit(n=256, ridged=False, seed=0, gain=.55, k0=3, octaves=6, warp=0.):
    s = np.zeros((n, n, n), F); g = 1.
    for o in range(octaves):
        b = _band(n, k0*2**o, seed*50+o); s += g*((1-np.minimum(np.abs(b), 1.6)*1.25) if ridged else b); g *= gain
    if warp:
        w = [_band(n, 4, seed*50+20+i)*warp for i in range(3)]; c = np.meshgrid(*[np.arange(n, dtype=F)]*3, indexing='ij'); s = ndimage.map_coordinates(s, [c[i]+w[i] for i in range(3)], order=1, mode='grid-wrap').astype(F)
    s -= s.mean(); return (s/s.std()).astype(F)
def volumes():
    return cache('fbm', lambda: bruit(256, False, 1, .58, 3, 6, 5)), cache('rid', lambda: bruit(256, True, 2, .6, 3, 6, 7))

@njit(fastmath=True, inline='always')
def tex(V, x, y, z):
    n = V.shape[0]; m = n-1; x *= n; y *= n; z *= n
    i = int(np.floor(x)); j = int(np.floor(y)); k = int(np.floor(z)); a = x-i; b = y-j; c = z-k
    i0 = i & m; i1 = (i+1) & m; j0 = j & m; j1 = (j+1) & m; k0 = k & m; k1 = (k+1) & m
    return ((V[i0, j0, k0]*(1-c)+V[i0, j0, k1]*c)*(1-b)+(V[i0, j1, k0]*(1-c)+V[i0, j1, k1]*c)*b)*(1-a)+((V[i1, j0, k0]*(1-c)+V[i1, j0, k1]*c)*(1-b)+(V[i1, j1, k0]*(1-c)+V[i1, j1, k1]*c)*b)*a
@njit(fastmath=True, inline='always')
def sst(a, b, x):
    t = min(max((x-a)/(b-a), 0.), 1.); return t*t*(3-2*t)
@njit(fastmath=True, inline='always')
def ign(x, y, f):       # bruit d'échantillonnage à gradient entrelacé
    v = 52.9829189*((.06711056*(x+5.588238*f)+.00583715*(y+5.588238*f)) % 1.); return v % 1.

# ---------- caméra ----------
class Cam:
    def __init__(s, pos, cible, fov=50, roll=0.):
        s.o = np.float64(pos); f = np.float64(cible)-s.o; f /= np.linalg.norm(f); up = np.array([0, 1., 0]) if abs(f[1]) < .999 else np.array([0, 0, 1.])
        r = np.cross(f, up); r /= np.linalg.norm(r); u = np.cross(r, f); c, d = np.cos(roll), np.sin(roll); s.R = np.array([r*c+u*d, u*c-r*d, f]); s.t = np.tan(np.radians(fov)/2)
    def proj(s, p, w, h):
        q = (p-s.o)@s.R.T; z = np.where(q[:, 2] > 1e-6, q[:, 2], np.nan); k = h/2/s.t/z; return q[:, 0]*k+w/2, h/2-q[:, 1]*k, k

# ---------- nébuleuse : gaz éclairé par une étoile centrale ----------
@njit(fastmath=True, inline='always')
def rho_neb(A, B, x, y, z, cav, fin):
    r = np.sqrt(x*x+y*y+z*z); n = tex(A, x*.11+.13, y*.085+.2, z*.11+.37)*.62+tex(B, x*.17, y*.13, z*.17)*.38
    if fin: n += tex(B, x*.61+.3, y*.61, z*.61)*.17+tex(A, x*1.9, y*1.9, z*1.9)*.07
    return max(n-.28+.10*r*(r < 2.6)-.10*max(r-2.6, 0.), 0.)*1.25*sst(cav*.55, cav*1.35, r+.12*n*cav)*sst(5.2, 3.6, r)
@njit(parallel=True, fastmath=True)
def ombre_neb(A, B, n, cav, ext):
    T = np.empty((n, n, n), np.float32); s = 9./n
    for i in prange(n):
        for j in range(n):
            for k in range(n):
                x = (i+.5)*s-4.5; y = (j+.5)*s-4.5; z = (k+.5)*s-4.5; a = 0.
                for q in range(28):
                    t = (q+.5)/28; a += rho_neb(A, B, x*t, y*t, z*t, cav, False)
                T[i, j, k] = np.exp(-a*np.sqrt(x*x+y*y+z*z)/28*ext)
    return T
@njit(parallel=True, fastmath=True)
def nebuleuse(A, B, T, o, R, tf, w, h, cav, lum, ext, fr, n=110):
    im = np.zeros((h, w, 4), np.float32); N = T.shape[0]
    for j in prange(h):
        for i in range(w):
            u = (i+.5-w/2)/(h/2)*tf; v = -(j+.5-h/2)/(h/2)*tf
            dx = R[0, 0]*u+R[1, 0]*v+R[2, 0]; dy = R[0, 1]*u+R[1, 1]*v+R[2, 1]; dz = R[0, 2]*u+R[1, 2]*v+R[2, 2]; l = 1/np.sqrt(dx*dx+dy*dy+dz*dz); dx *= l; dy *= l; dz *= l
            b = o[0]*dx+o[1]*dy+o[2]*dz; d = b*b-(o[0]**2+o[1]**2+o[2]**2)+5.2**2
            if d <= 0: im[j, i, 3] = 1; continue
            d = np.sqrt(d); t0 = max(-b-d, .05); st = (-b+d-t0)/n; t = t0+st*ign(i, j, fr % 8); cr = 0.; cg = 0.; cb = 0.; tr = 1.
            for q in range(n):
                x = o[0]+dx*t; y = o[1]+dy*t; z = o[2]+dz*t; t += st; p = rho_neb(A, B, x, y, z, cav, True)*sst(.35, 1.7, t)
                if p > .004:
                    r2 = x*x+y*y+z*z; r = np.sqrt(r2); a = int(min(max((x+4.5)/9*N, 0), N-1)); e = int(min(max((y+4.5)/9*N, 0), N-1)); c = int(min(max((z+4.5)/9*N, 0), N-1)); fx = (x+4.5)/9*N-.5; fy = (y+4.5)/9*N-.5; fz = (z+4.5)/9*N-.5
                    s = tex(T, fx/N, fy/N, fz/N); ct = (x*dx+y*dy+z*dz)/(r+1e-4); ph = .55+.9*max(ct*-1, 0.)**3+.25*ct*ct
                    L = lum*s*ph/(r2*.55+.10); k = sst(.3, 3.4, r); e_ = np.exp(-p*ext*st)
                    io = np.exp(-p*5.5)*s           # bord ionisé : oxygène turquoise
                    er = L*(1.*(1-k)+.62*k)+.0016+.05*io*lum; eg = L*(.60*(1-k)+.20*k)+.0032+.75*io*lum*k; eb = L*(.26*(1-k)+.13*k)+.0075+.95*io*lum*k
                    g = tr*(1-e_); cr += g*er; cg += g*eg; cb += g*eb; tr *= e_
                    if tr < .01: break
            im[j, i, 0] = cr; im[j, i, 1] = cg; im[j, i, 2] = cb; im[j, i, 3] = tr
    return im

# ---------- disque de poussière, jets et planète ----------
@njit(fastmath=True, inline='always')
def rho_dis(A, B, x, y, z, ph, fin):
    r = np.sqrt(x*x+z*z)
    if r < .28 or r > 4.6: return 0.
    hh = .028+.052*r*np.sqrt(r)*.62; q = y/hh
    if q*q > 7: return 0.
    s = 0.; a0 = np.arctan2(z, x)
    for m in range(2):       # deux phases fondues : cisaillement képlérien sans enroulement infini
        f = (ph*.25+.5*m) % 1.; a = a0-(f-.5)*4*1.1/r**1.5; g = 1-abs(2*f-1); c = np.cos(a)*r; e = np.sin(a)*r
        n = tex(A, c*.16+.1+m*.37, y*.3, e*.16+.4)*.35+tex(B, r*.72+m*.31, y*.5+a*.159155, .3+m*.2)*.55
        if fin: n += tex(B, c*.7, y*1.1+m*.4, e*.7)*.28+tex(A, c*2.1, y*2.1, e*2.1+m*.3)*.12
        s += g*n
    an = .55+.45*np.sin(r*7.+.5*np.sin(r*3.1)); gap = 1-.93*np.exp(-((r-2.35)/.17)**2)-.75*np.exp(-((r-1.18)/.07)**2)
    return max(1.+.55*s, 0.)**1.6*np.exp(-q*q)*an*gap*sst(.28, .42, r)*sst(4.6, 3., r)*min(1.6/r, 2.)
@njit(parallel=True, fastmath=True)
def ombre_dis(A, B, n, m, ph, ext):       # (r, y, angle) -> transmission depuis l'étoile
    T = np.empty((n, 48, m), np.float32)
    for k in prange(m):
        a = (k+.5)/m*2*np.pi-np.pi; c = np.cos(a); s = np.sin(a)
        for j in range(48):
            e = (j+.5)/48*1.2-.6; ac = 0.
            for i in range(n):
                r = (i+.5)/n*4.8; ac += rho_dis(A, B, c*r, e*r, s*r, ph, False)*4.8/n; T[i, j, k] = np.exp(-ac*ext)
    return T
@njit(parallel=True, fastmath=True)
def disque(A, B, T, o, R, tf, w, h, ph, lum, ext, fr, pl, n=96):
    im = np.zeros((h, w, 4), np.float32); nr, ne, na = T.shape
    for j in prange(h):
        for i in range(w):
            u = (i+.5-w/2)/(h/2)*tf; v = -(j+.5-h/2)/(h/2)*tf
            dx = R[0, 0]*u+R[1, 0]*v+R[2, 0]; dy = R[0, 1]*u+R[1, 1]*v+R[2, 1]; dz = R[0, 2]*u+R[1, 2]*v+R[2, 2]; l = 1/np.sqrt(dx*dx+dy*dy+dz*dz); dx *= l; dy *= l; dz *= l
            # sphère englobante, puis tranche |y|<.95
            tp = 1e9; b = (o[0]-pl[0])*dx+(o[1]-pl[1])*dy+(o[2]-pl[2])*dz; d = b*b-((o[0]-pl[0])**2+(o[1]-pl[1])**2+(o[2]-pl[2])**2)+pl[3]**2
            if d > 0 and -b-np.sqrt(d) > 0: tp = -b-np.sqrt(d)
            b = o[0]*dx+o[1]*dy+o[2]*dz; d = b*b-(o[0]**2+o[1]**2+o[2]**2)+4.7**2; cr = 0.; cg = 0.; cb = 0.; tr = 1.
            if d > 0:
                d = np.sqrt(d); t0 = max(-b-d, .02); t1 = min(-b+d, tp)
                if abs(dy) > 1e-5:
                    ta = (-.95-o[1])/dy; tb = (.95-o[1])/dy; t0 = max(t0, min(ta, tb)); t1 = min(t1, max(ta, tb))
                if t1 > t0:
                    st = (t1-t0)/n; t = t0+st*ign(i, j, fr % 8)
                    for q in range(n):
                        x = o[0]+dx*t; y = o[1]+dy*t; z = o[2]+dz*t; t += st; p = rho_dis(A, B, x, y, z, ph, True)
                        if p > .004:
                            r = np.sqrt(x*x+z*z); a = np.arctan2(z, x); ka = ((a+np.pi)/(2*np.pi)*na) % na; kr = min(max(r/4.8*nr-.5, 0), nr-1.01); ke = min(max((y/r+.6)/1.2*48-.5, 0), 46.99)
                            ia = int(ka) % na; ir = int(kr); ie = int(ke); fa = ka-int(ka); f1 = kr-ir; f2 = ke-ie; ib = (ia+1) % na
                            s = ((T[ir, ie, ia]*(1-fa)+T[ir, ie, ib]*fa)*(1-f2)+(T[ir, ie+1, ia]*(1-fa)+T[ir, ie+1, ib]*fa)*f2)*(1-f1)+((T[ir+1, ie, ia]*(1-fa)+T[ir+1, ie, ib]*fa)*(1-f2)+(T[ir+1, ie+1, ia]*(1-fa)+T[ir+1, ie+1, ib]*fa)*f2)*f1
                            ct = (x*dx+y*dy+z*dz)/r; L = lum*s*(.5+.5*max(-ct, 0.)**4+.2*ct*ct)/(r*r*.5+.06); k = sst(.4, 3.3, r); e_ = np.exp(-p*ext*st); am = .035*np.exp(-r*.5)
                            er = L*(1.-.52*k)+am*2.; eg = L*(.56-.20*k)+am*.9; eb = L*(.24+.30*k)+am*1.1
                            g = tr*(1-e_); cr += g*er; cg += g*eg; cb += g*eb; tr *= e_
                            if tr < .01: break
            if tp < 1e8:       # planète éclairée par l'étoile
                x = o[0]+dx*tp; y = o[1]+dy*tp; z = o[2]+dz*tp; nx = (x-pl[0])/pl[3]; ny = (y-pl[1])/pl[3]; nz = (z-pl[2])/pl[3]
                rr = np.sqrt(pl[0]**2+pl[1]**2+pl[2]**2); lam = -(nx*pl[0]+ny*pl[1]+nz*pl[2])/rr; e = .008
                bd = tex(A, nx*.12+.3, ny*.9+tex(A, nx*.4, ny*.5, nz*.4)*.05, nz*.12)*.5+tex(B, nx*.35, ny*1.7, nz*.35)*.35
                g0 = tex(B, nx*.8, ny*.8, nz*.8)*.2; f = -(nx*dx+ny*dy+nz*dz); at = (1-max(f, 0.))**3
                di = max(lam+.05+.05*g0, 0.)**.8; ec = max(dx*pl[0]+dy*pl[1]+dz*pl[2], -1e9)/rr; ec = max(-ec, 0.)**6*(1-max(f, 0.))**5*lum*(.55+.45*min(max(lam+.6, 0.), 1.)); q = min(max(.5+.32*bd+g0*.5, 0.), 1.); lg = lum*.9/(rr*rr*.5+.06)
                cr += tr*(di*lg*(.30+.62*q)+at*di*lg*.5+ec*1.5); cg += tr*(di*lg*(.17+.40*q)+at*di*lg*.55+ec*.72); cb += tr*(di*lg*(.16+.26*q)+at*di*lg*.8+ec*.42); tr = 0.
            im[j, i, 0] = cr; im[j, i, 1] = cg; im[j, i, 2] = cb; im[j, i, 3] = tr
    return im

# ---------- galaxie spirale ----------
def carte_galaxie(n=2048, seed=4):
    """vue de dessus : lumière jeune (bleue), vieille (dorée), poussière, régions roses. Rayon 10 sur ±11."""
    A, B = volumes(); g = (np.arange(n)+.5)/n*22-11; x, z = np.meshgrid(g, g, indexing='ij'); r = np.hypot(x, z)+1e-3; a = np.arctan2(z, x)
    f = lambda V, k, s: ndimage.map_coordinates(V, [np.full(x.shape, s*256.), (x*k*256) % 256, (z*k*256) % 256], order=1, mode='grid-wrap').astype(F)
    wr = f(A, .05, .1)*.55+f(A, .13, .3)*.20+f(B, .3, .5)*.10; R_ = np.maximum(r+wr*sst_(1, 5, r), .05); ph = a-np.log(R_/1.6)/np.tan(np.radians(17.5))
    arm = lambda d, p, m=2: np.exp(-((np.abs((((ph+d)*m/(2*np.pi)) % 1)-.5)*2)/p)**2)
    br = arm(0, .24)*1.+arm(0, .6)*.16+arm(.9, .13, 2)*.40+arm(1.9, .11, 2)*.28+arm(.4, .2, 3)*.22*sst_(3.5, 7, r); env = np.exp(-r/3.3)*sst_(10.6, 7, r)*sst_(.6, 2.2, r)
    n1 = f(B, .22, .7); n2 = f(B, .8, .2); n3 = f(A, 1.7, .4); n4 = f(B, 2.6, .8); jeune = env*(br*np.clip(1+.26*n1+.36*n2+.30*n3+.30*n4, 0, 4)**1.9+.16*np.clip(1+.3*n2+.4*n4, 0, 3))*2.2
    vieux = (np.exp(-(r/.62)**1.15)*4.5+np.exp(-r/2.3)*.42)*sst_(10.6, 6, r); lane = arm(-.33, .15)*1.+arm(-.62, .06)*.45+arm(.55, .07)*.4
    pous = np.clip(lane*np.clip(.7+.7*n1+.45*n2+.2*n3, 0, 3)**1.4*1.5+.16*np.clip(n1+.6*n2+.4*n4, 0, 3), 0, 4)*np.exp(-r/6)*sst_(.45, 1.3, r)*sst_(10, 7, r); rng = np.random.default_rng(seed)
    p = (env*br*np.clip(n1+.3, 0, 3)).ravel(); q = rng.choice(p.size, 620, p=p/p.sum()); hii = np.zeros(x.shape, F); hii.ravel()[q] = rng.random(620)**3*260+18; hii = cv2.GaussianBlur(hii, (0, 0), 3.)*np.clip(1+.5*n2+.5*n3, 0, 3)+.6*cv2.GaussianBlur(hii, (0, 0), 9.)
    return np.stack([jeune, vieux, pous, hii*env**.3], -1).astype(F)
def sst_(a, b, x): t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)
def etoiles_galaxie(M, n=1500000, seed=9):
    rng = np.random.default_rng(seed); m = M.shape[0]; o = []
    for k, (c, nn, ha) in enumerate(((0, int(n*.62), .07), (1, int(n*.38), .22))):
        p = cv2.resize(M[..., c]/(1+M[..., 2]*.7), (512, 512), interpolation=cv2.INTER_AREA).ravel()**(.9 if c == 0 else .75); i = np.searchsorted(np.cumsum(p)/p.sum(), rng.random(nn)).clip(0, p.size-1)
        x = ((i//512)+rng.random(nn))/512*22-11; z = ((i % 512)+rng.random(nn))/512*22-11; r = np.hypot(x, z); y = rng.laplace(0, 1, nn)*ha*(1+(1.4*np.exp(-(r/1.)**2) if c else 0))
        l = rng.pareto(1.35, nn).clip(0, 60)*.06+.03; t = rng.random(nn)[:, None]
        col = (np.float32([.55, .74, 1])*(1-t)+np.float32([.92, .95, 1])*t) if c == 0 else (np.float32([1, .72, .42])*(1-t)+np.float32([1, .88, .70])*t); o.append((np.stack([x, y, z], 1), col*l[:, None]))
    return np.concatenate([a for a, _ in o]), np.concatenate([b for _, b in o]).astype(F)
@njit(parallel=True, fastmath=True)
def galaxie(A, B, M, o, R, tf, w, h, fr, gain, n=72):
    im = np.zeros((h, w, 4), np.float32); m = M.shape[0]; H = .62
    for j in prange(h):
        for i in range(w):
            u = (i+.5-w/2)/(h/2)*tf; v = -(j+.5-h/2)/(h/2)*tf
            dx = R[0, 0]*u+R[1, 0]*v+R[2, 0]; dy = R[0, 1]*u+R[1, 1]*v+R[2, 1]; dz = R[0, 2]*u+R[1, 2]*v+R[2, 2]; l = 1/np.sqrt(dx*dx+dy*dy+dz*dz); dx *= l; dy *= l; dz *= l
            if abs(dy) < 1e-4: dy = 1e-4
            ta = (-H-o[1])/dy; tb = (H-o[1])/dy; t0 = max(min(ta, tb), .01); t1 = min(max(ta, tb), 60.); cr = 0.; cg = 0.; cb = 0.; tr = 1.; tg = 1.; tu = 1.
            b = o[0]*dx+o[2]*dz; aa = dx*dx+dz*dz; d = b*b-aa*(o[0]**2+o[2]**2-121)
            if d > 0 and t1 > t0:
                d = np.sqrt(d); t0 = max(t0, (-b-d)/aa); t1 = min(t1, (-b+d)/aa)
                if t1 > t0:
                    st = (t1-t0)/n; t = t0+st*ign(i, j, fr % 8)
                    for q in range(n):
                        x = o[0]+dx*t; y = o[1]+dy*t; z = o[2]+dz*t; t += st; fx = (x+11)/22*m-.5; fz = (z+11)/22*m-.5
                        if fx < 0 or fz < 0 or fx >= m-1 or fz >= m-1: continue
                        ix = int(fx); iz = int(fz); a = fx-ix; c = fz-iz; w0 = (1-a)*(1-c); w1 = (1-a)*c; w2 = a*(1-c); w3 = a*c
                        yj = np.exp(-abs(y)*13); yd = np.exp(-(y/.055)**2); r2 = x*x+z*z; bu = np.exp(-abs(y)*(4.2-1.6*np.exp(-r2)))
                        J = (M[ix, iz, 0]*w0+M[ix, iz+1, 0]*w1+M[ix+1, iz, 0]*w2+M[ix+1, iz+1, 0]*w3)*yj; V = (M[ix, iz, 1]*w0+M[ix, iz+1, 1]*w1+M[ix+1, iz, 1]*w2+M[ix+1, iz+1, 1]*w3)*bu; D = (M[ix, iz, 2]*w0+M[ix, iz+1, 2]*w1+M[ix+1, iz, 2]*w2+M[ix+1, iz+1, 2]*w3)*yd; K = (M[ix, iz, 3]*w0+M[ix, iz+1, 3]*w1+M[ix+1, iz, 3]*w2+M[ix+1, iz+1, 3]*w3)*yj
                        if J+V+D+K < 1e-4: continue
                        nz = 1+.45*tex(B, x*.9, y*2.2, z*.9)+.3*tex(A, x*2.3, y*3, z*2.3); nz = max(nz, .05); J *= nz; D *= nz; sg = st*gain
                        cr += tr*sg*(J*.26+V*1.0+K*1.6); cg += tg*sg*(J*.52+V*.58+K*.26); cb += tu*sg*(J*1.25+V*.24+K*.62)
                        tr *= np.exp(-D*st*7); tg *= np.exp(-D*st*10.5); tu *= np.exp(-D*st*14)
            im[j, i, 0] = cr; im[j, i, 1] = cg; im[j, i, 2] = cb; im[j, i, 3] = tg
    return im

# ---------- trou noir : géodésiques de Schwarzschild ----------
def ciel(n=6144, seed=3):
    rng = np.random.default_rng(seed); m = n//2; im = np.zeros((m, n, 3), F); k = 60000; y = np.arccos(rng.uniform(-1, 1, k))/np.pi*m; x = rng.random(k)*n; l = rng.pareto(1.25, k).clip(0, 90)*.16+.05; t = rng.random(k)[:, None]
    c = np.where(t < .5, np.float32([.6, .78, 1]), np.float32([1, .84, .62]))*(.6+.4*rng.random((k, 1)))*l[:, None]; np.add.at(im, (y.astype(int).clip(0, m-1), x.astype(int).clip(0, n-1)), c)
    im = cv2.GaussianBlur(im, (0, 0), .75)*3; A, B = volumes(); la = (np.arange(m)+.5)/m*np.pi-np.pi/2; lo = (np.arange(n)+.5)/n*2*np.pi; p = np.stack([np.cos(la)[:, None]*np.cos(lo), np.repeat(np.sin(la)[:, None], n, 1), np.cos(la)[:, None]*np.sin(lo)])
    f = lambda V, k, s: ndimage.map_coordinates(V, [((p[i]*k+s)*256) % 256 for i in range(3)], order=1, mode='grid-wrap').astype(F)
    b = p[1]*.8+p[0]*.5+.10*f(A, .3, .2); n1 = f(B, .3, .1); n2 = f(B, .9, .4); vo = np.exp(-(b/.24)**2)*np.clip(.6+.5*n1+.3*n2, 0, 3)**1.6
    return im+(vo[..., None]*(np.float32([.16, .20, .42])*(1-sst_(0, .5, n1)[..., None])+np.float32([.45, .20, .26])*sst_(0, .5, n1)[..., None]))*.03
@njit(parallel=True, fastmath=True)
def trou_noir(B, S, o, R, tf, w, h, t_, gain, ss=1):
    im = np.zeros((h, w, 3), np.float32); sh, sw = S.shape[:2]; ri = 2.7; ro = 12.
    for j in prange(h):
        for i in range(w):
          for q in range(ss):
            ox = .5 if ss == 1 else (.25+.5*(q % 2)); oy = .5 if ss == 1 else ((.25+.5*(q//2)) if ss == 4 else .25+.5*q)
            u = (i+ox-w/2)/(h/2)*tf; v = -(j+oy-h/2)/(h/2)*tf
            dx = R[0, 0]*u+R[1, 0]*v+R[2, 0]; dy = R[0, 1]*u+R[1, 1]*v+R[2, 1]; dz = R[0, 2]*u+R[1, 2]*v+R[2, 2]; l = 1/np.sqrt(dx*dx+dy*dy+dz*dz); dx *= l; dy *= l; dz *= l
            x = o[0]; y = o[1]; z = o[2]; a = y*dz-z*dy; b = z*dx-x*dz; c = x*dy-y*dx; h2 = a*a+b*b+c*c; cr = 0.; cg = 0.; cb = 0.; tr = 1.; esc = False
            for s in range(420):
                r2 = x*x+y*y+z*z; r = np.sqrt(r2)
                if r < 1.: break
                if r > 40. and x*dx+y*dy+z*dz > 0: esc = True; break
                dt = min(.075*r*(1+.05*r), 1.6) if r > 2.4 else .05*r; k = -1.5*h2/(r2*r2*r)*dt; dx += k*x; dy += k*y; dz += k*z; xx = x+dx*dt; yy = y+dy*dt; zz = z+dz*dt
                if yy*y < 0:
                    f = y/(y-yy); px = x+(xx-x)*f; pz = z+(zz-z)*f; rd = np.sqrt(px*px+pz*pz)
                    if ri < rd < ro:
                        an = np.arctan2(pz, px)/(2*np.pi); om = 2.6/rd**1.5; sm = 0.
                        for m in range(2):
                            g = (t_*.22+.5*m) % 1.; e = an-(g-.5)*om*2.2/1.; wg = 1-abs(2*g-1); lr = np.log(rd)
                            n = tex(B, lr*1.05+m*.37, e*1., .21+m*.3)*.55+tex(B, lr*2.9, e*2.+m*.4, .62)*.42+tex(B, lr*7.3+m*.2, e*5., .11)*.30; sm += wg*n
                        # orbite képlérienne : effet Doppler relativiste + décalage gravitationnel
                        be = np.sqrt(.5/(rd-1.)); vx = -pz/rd; vz = px/rd; nd = 1/np.sqrt(dx*dx+dy*dy+dz*dz); mu = -(vx*dx+vz*dz)*nd; gf = np.sqrt(1-be*be)/(1-be*mu*.8)*np.sqrt(1-1./rd)*1.35
                        T = (ri/rd)**.75*gf; I = gf**3*(ri/rd)**1.55*max(1.02+.72*sm, .02)**2.1*sst(ri, ri*1.22, rd)*sst(ro, ro*.55, rd)
                        q1 = sst(.12, .62, T); q2 = sst(.55, 1.35, T); er = 1.; eg = .13+.30*q1+.40*q2; eb = .02+.07*q1+.72*q2
                        al = min(sst(ri, ri*1.1, rd)*sst(ro, ro*.62, rd)*(.62+.35*sm), .96); al = max(al, 0.); I *= gain; cr += tr*I*er; cg += tr*I*eg; cb += tr*I*eb; tr *= 1-al
                x = xx; y = yy; z = zz
            if esc and tr > .01:
                l = 1/np.sqrt(dx*dx+dy*dy+dz*dz); fy = np.arccos(min(max(dy*l, -1.), 1.))/np.pi*sh-.5; fx = (np.arctan2(dz, dx)/(2*np.pi) % 1.)*sw-.5; iy = int(min(max(fy, 0), sh-2)); ix = int(np.floor(fx)); a = fx-ix; b = min(max(fy-iy, 0.), 1.); x0 = ix % sw; x1 = (ix+1) % sw
                cr += tr*((S[iy, x0, 0]*(1-a)+S[iy, x1, 0]*a)*(1-b)+(S[iy+1, x0, 0]*(1-a)+S[iy+1, x1, 0]*a)*b); cg += tr*((S[iy, x0, 1]*(1-a)+S[iy, x1, 1]*a)*(1-b)+(S[iy+1, x0, 1]*(1-a)+S[iy+1, x1, 1]*a)*b); cb += tr*((S[iy, x0, 2]*(1-a)+S[iy, x1, 2]*a)*(1-b)+(S[iy+1, x0, 2]*(1-a)+S[iy+1, x1, 2]*a)*b)
            im[j, i, 0] += min(cr, 30.)/ss; im[j, i, 1] += min(cg, 30.)/ss; im[j, i, 2] += min(cb, 30.)/ss
    return im

# ---------- étoiles ponctuelles avec flou de mouvement ----------
@njit(parallel=True, fastmath=True)
def _pts(bufs, x0, y0, x1, y1, s, c):
    nt, h, w, _ = bufs.shape; n = x0.size
    for t in prange(nt):
        for i in range(t, n, nt):
            dx = x1[i]-x0[i]; dy = y1[i]-y0[i]; L = np.sqrt(dx*dx+dy*dy)
            if not (L < 1400): continue
            r = s[i]; k = max(int(L/(r*.9))+1, 1); e = 1./k; m = int(r*2.4+1); q = -.5/(r*r)
            for a in range(k):
                f = (a+.5)/k; px = x0[i]+dx*f; py = y0[i]+dy*f; ix = int(px); iy = int(py)
                if ix < -m or iy < -m or ix >= w+m or iy >= h+m: continue
                for y in range(max(iy-m, 0), min(iy+m+1, h)):
                    for x in range(max(ix-m, 0), min(ix+m+1, w)):
                        g = np.exp(((x+.5-px)**2+(y+.5-py)**2)*q)*e; bufs[t, y, x, 0] += g*c[i, 0]; bufs[t, y, x, 1] += g*c[i, 1]; bufs[t, y, x, 2] += g*c[i, 2]
def points(ca, cb, p, col, w, h, taille=.62, gain=1., diam=0., rmax=14.):
    """ca -> cb : caméras à l'ouverture et à la fermeture de l'obturateur ; diam : taille réelle (0 = point à l'infini)"""
    x0, y0, _ = ca.proj(p, w, h); x1, y1, k = cb.proj(p, w, h); s0 = w/1080; r = np.maximum(taille*s0, np.minimum(diam*k, rmax*s0)); ok = np.isfinite(x0) & np.isfinite(x1) & (np.maximum(x0, x1) > -20) & (np.minimum(x0, x1) < w+20) & (np.maximum(y0, y1) > -20) & (np.minimum(y0, y1) < h+20)
    if diam: f = np.minimum(k*diam/(taille*s0), 1.)**1.0*gain
    else: f = np.full(len(p), gain)
    b = np.zeros((4, h, w, 3), F); _pts(b, *[v[ok].astype(F) for v in (x0, y0, x1, y1, r)], (col*f[:, None])[ok].astype(F)); return b.sum(0)
def champ(n, seed, lum=(.05, 3.)):
    r = np.random.default_rng(seed); v = r.normal(size=(n, 3)); v /= np.linalg.norm(v, axis=1)[:, None]; t = r.random((n, 1)); q = r.random(n)**9
    return v*1e4, ((np.float32([.62, .8, 1])*(1-t)+np.float32([1, .84, .66])*t)*(lum[0]+q*(lum[1]-lum[0]))[:, None]).astype(F)

# ---------- finition ----------
def eclat(im, x, y, coul, coeur, halo, aigrettes=0., rot=0.):
    h, w = im.shape[:2]; s = w/1080; Y, X = np.mgrid[0:h, 0:w].astype(F); X = (X-x)/s; Y = (Y-y)/s; r2 = X*X+Y*Y; c = np.float32(coul)
    g = np.exp(-r2/(2*coeur**2))*6+halo*.05/(1+r2/(coeur*5)**2)**1.25
    if aigrettes:
        for a in (0, np.pi/2, np.pi/4, -np.pi/4):
            u = X*np.cos(a+rot)+Y*np.sin(a+rot); v = -X*np.sin(a+rot)+Y*np.cos(a+rot); k = 1 if abs(a) in (0, np.pi/2) else .3; g += aigrettes*k*np.exp(-np.abs(v)/(coeur*.16+.7))*np.exp(-np.abs(u)/(coeur*13*k**.5))
    im += g[..., None]*c; return im
def finition(im, expo=1., grain=.012, f=0, bloom=(.10, .09, .08, .07), vig=.28):
    h, w = im.shape[:2]; im = np.nan_to_num(im)*expo; s = w/1080; o = im.copy(); b = cv2.resize(np.minimum(im, 40), (w//2, h//2), interpolation=cv2.INTER_AREA)
    for sg, k in zip((2.5, 9, 30, 90), bloom):
        q = 1 if sg < 5 else (2 if sg < 20 else 8); c = cv2.resize(b, (w//2//q, h//2//q), interpolation=cv2.INTER_AREA); c = cv2.GaussianBlur(c, (0, 0), sg*s/q); o += k*cv2.resize(c, (w, h), interpolation=cv2.INTER_CUBIC).clip(0)
    Y, X = np.mgrid[-1:1:h*1j, -1:1:w*1j].astype(F); o *= (1-vig*np.clip((X*X*.6+Y*Y*.8), 0, 1.4)**1.5)[..., None]
    l = o.mean(-1, keepdims=True); o = np.maximum(l+(o-l)*1.32, 0); m = np.float32([[.86, .10, .04], [.05, .90, .05], [.04, .08, .88]]); o = o@m.T; o = (o*(2.51*o+.03))/(o*(2.43*o+.59)+.14); o = np.clip(o, 0, 1)**(1/2.2)
    r = np.random.default_rng(f); g = r.standard_normal((h//1, w//1), dtype=F); g = cv2.GaussianBlur(g, (0, 0), .7*s)*1.6; o += (g*grain*(.35+np.sqrt(np.clip(o.mean(-1), 0, 1))*(1-o.mean(-1))*1.6))[..., None]
    return (np.clip(o, 0, 1)*255+r.random((h, w, 1), dtype=F)-.5).clip(0, 255).round().astype(np.uint8)[..., ::-1]
