"""Particules HDR (traînées 3D réelles avec obturateur), halos, traînées verticales, finition."""
import numpy as np, cv2, os
from numba import njit, prange
from core import *

@njit(parallel=True, fastmath=True)
def _splat(bufs, x0, y0, x1, y1, s, c):
    nt = bufs.shape[0]; h = bufs.shape[1]; w = bufs.shape[2]; n = x0.size
    for t in prange(nt):
        for i in range(t, n, nt):
            r = s[i]; m = r*2.6+1
            ax = x0[i]; ay = y0[i]; dx = x1[i]-ax; dy = y1[i]-ay; L2 = dx*dx+dy*dy
            xa = int(max(min(ax, ax+dx)-m, 0)); xb = int(min(max(ax, ax+dx)+m+1, w)); ya = int(max(min(ay, ay+dy)-m, 0)); yb = int(min(max(ay, ay+dy)+m+1, h))
            if xa >= xb or ya >= yb or L2 > 1.6e7: continue
            q = -.5/(r*r); e = 1./(1+np.sqrt(L2)/(r*2.5))     # énergie conservée le long de la traînée
            for y in range(ya, yb):
                for x in range(xa, xb):
                    px = x+.5-ax; py = y+.5-ay
                    u = (px*dx+py*dy)/L2 if L2 > 1e-6 else 0.
                    u = min(max(u, 0.), 1.); a = px-u*dx; b = py-u*dy; d = (a*a+b*b)*q
                    if d > -5:
                        g = np.exp(d)*e
                        bufs[t, y, x, 0] += g*c[i, 0]; bufs[t, y, x, 1] += g*c[i, 1]; bufs[t, y, x, 2] += g*c[i, 2]

def splat(cam, f, pos, size, col, vel=None, shutter=.6, res=None, perspective=True, minpx=.55, pos0=None, energy=1.):
    """pos (n,3) monde ; size en px de vignette ; vel en unités/image ; pos0 : position à l'ouverture"""
    w = res or RES; h = w*16//9; col = np.broadcast_to(np.asarray(col, np.float32), (len(pos), 3)).astype(np.float32)
    a = pos0 if pos0 is not None else (pos if vel is None else pos-vel*shutter)
    x1, y1, k = cam.project(f, pos); x0, y0, k0 = cam.project(f-shutter, a)
    ok = (k > 0) & (k0 > 0) & (np.maximum(x0, x1) > -.15) & (np.minimum(x0, x1) < 1.15) & (np.maximum(y0, y1) > -.1) & (np.minimum(y0, y1) < 1.1)
    s = np.broadcast_to(size, len(pos))*(k if perspective else 1)*w/PW
    g = np.minimum(s/minpx, 1)**2; s = np.clip(s, minpx, 60*w/1080)
    b = np.zeros((4, h, w, 3), np.float32)
    _splat(b, *[v[ok].astype(np.float32) for v in (x0*w, y0*h, x1*w, y1*h, s)], (col*g[:, None])[ok]*energy)
    return b.sum(0)

def stars(n, seed=0, zr=(-60, -4), spread=1.6, size=(.25, 1.1), tint=((1, 1, 1), (.7, .85, 1), (1, .8, .6)), power=3.5, lum=(.15, 2.)):
    r = np.random.default_rng(seed); z = r.uniform(*zr, n); k = (D-z)/D
    p = np.stack([r.uniform(-.5, .5, n)*W*spread*k, r.uniform(-.5, .5, n)*H*spread*k, z], 1); q = r.random(n)**power
    c = np.array(tint, np.float32)[r.integers(0, len(tint), n)]*(lum[0]+q*(lum[1]-lum[0]))[:, None]
    return p, (size[0]+q*(size[1]-size[0]))/k, c

def scatter(prob, n, seed=0, z=(-1, 1)):
    """positions 3D tirées selon une carte de densité (toile M)"""
    r = np.random.default_rng(seed); s = cv2.resize(prob.astype(np.float32), (384, 683), interpolation=cv2.INTER_AREA).clip(0); c = np.cumsum(s.ravel()); i = np.searchsorted(c, r.random(n)*c[-1]).clip(0, s.size-1)
    x = ((i % 384+r.random(n))/384-.5)*M*PW+PW/2; y = ((i//384+r.random(n))/683-.5)*M*PH+PH/2; zz = r.uniform(*z, n)
    return np.stack(P(x, y, zz), 1), x, y

def bloom(a, amt=(.10, .08, .06, .05), scale=1., solid=None):
    h, w = a.shape[:2]; o = a.copy(); b = cv2.resize(a, (w//2, h//2), interpolation=cv2.INTER_AREA)
    s = scale*w/1080
    for sg, k in zip((3, 9, 28, 80), amt):
        f = 1 if sg < 5 else (2 if sg < 20 else 8); c = cv2.resize(b, (w//2//f, h//2//f), interpolation=cv2.INTER_AREA)
        c = cv2.GaussianBlur(c, (0, 0), sg*s/f); c = k*cv2.resize(c, (w, h), interpolation=cv2.INTER_CUBIC).clip(0)
        o += c if solid is None else c*(1-solid*(.3 if sg < 5 else .8))     # les astres sombres restent noirs
    return o
def vstreak(a, thr=1., amt=.1, length=260, width=5, tint=(1, 1, 1)):
    """traînée anamorphique verticale, signature de la référence"""
    h, w = a.shape[:2]; b = cv2.resize(np.maximum(a-thr, 0), (w//4, h//4), interpolation=cv2.INTER_AREA); s = w/1080/4
    b = cv2.GaussianBlur(b, (0, 0), sigmaX=max(width*s, .4), sigmaY=length*s); return a+amt*cv2.resize(b, (w, h), interpolation=cv2.INTER_CUBIC).clip(0)*np.float32(tint)
def flare(a, cam, f, x, y, z=0., color=(1, 1, 1), core=8, glow=60, gain=2., glowg=.4, vs=0., hs=0., vlen=200, rays=0, seed=0):
    """source lumineuse : coeur, halo, aigrettes"""
    h, w = a.shape[:2]; u, v, k = cam.project(f, np.array([P(x, y, z)])); u, v = u[0]*w, v[0]*h; s = w/PW*k[0]
    Y, X = np.mgrid[0:h, 0:w].astype(np.float32); X = (X-u)/s; Y = (Y-v)/s; r = np.sqrt(X*X+Y*Y)
    g = gain*np.exp(-(r/core)**2)+glowg*np.exp(-r/glow*2.2)
    if vs: g = g+vs*np.exp(-np.abs(X)/2.2-np.abs(Y)/vlen*2.5)
    if hs: g = g+hs*np.exp(-np.abs(Y)/1.8-np.abs(X)/60)
    if rays:
        t = np.arctan2(Y, X); q = sum(np.cos(t*n0+p0) for n0, p0 in zip((5, 9, 14, 23), np.random.default_rng(seed).uniform(0, 6, 4)))/4
        g = g+rays*np.maximum(q, 0)**2*np.exp(-r/glow*1.5)
    c = np.float32(color); wht = np.exp(-(r/core/1.3)**2)[..., None]; return a+g[..., None]*(c*(1-wht)+wht)

def finish(a, sat=1., gain=1., gamma=1., black=0., vig=0., fade=1.):
    a = np.maximum(a*np.float32(gain)-black, 0)
    l = a.mean(-1, keepdims=True); a = np.maximum(l+(a-l)*sat, 0)
    a = np.where(a > .7, .7+.3*(1-np.exp(-(a-.7)/.3)), a); a = a**gamma if gamma != 1 else a
    if vig:
        h, w = a.shape[:2]; Y, X = np.mgrid[-1:1:h*1j, -1:1:w*1j]; a = a*(1-vig*np.clip((X*X+Y*Y)/2, 0, 1))[..., None]
    o = srgb(a)*255*fade; o = o+np.random.default_rng(1).normal(0, .6, o.shape[:2])[..., None]   # tramage anti-bandes
    return np.clip(o+.5, 0, 255).astype(np.uint8)[..., ::-1]
exr = exr_read
