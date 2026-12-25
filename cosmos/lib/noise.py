"""Bruits procéduraux (gradient 3D, fbm, crêtes, cellules) compilés avec numba."""
import numpy as np
from numba import njit, prange

@njit(inline='always', fastmath=True)
def _h(i, j, k, s):
    n = (i*374761393 + j*668265263 + k*2147483647 + s*1274126177) & 0xffffffff
    n = ((n ^ (n >> 13))*1274126177) & 0xffffffff
    return (n ^ (n >> 16)) & 0xffffffff

@njit(inline='always', fastmath=True)
def _g(h, x, y, z):
    h &= 15
    u = x if h < 8 else y
    v = y if h < 4 else (x if h == 12 or h == 14 else z)
    return (u if h & 1 == 0 else -u) + (v if h & 2 == 0 else -v)

@njit(inline='always', fastmath=True)
def pn(x, y, z, s):
    i = int(np.floor(x)); j = int(np.floor(y)); k = int(np.floor(z))
    x -= i; y -= j; z -= k
    u = x*x*x*(x*(x*6-15)+10); v = y*y*y*(y*(y*6-15)+10); w = z*z*z*(z*(z*6-15)+10)
    def_ = 0.
    a = _g(_h(i,j,k,s),x,y,z);       b = _g(_h(i+1,j,k,s),x-1,y,z)
    c = _g(_h(i,j+1,k,s),x,y-1,z);   d = _g(_h(i+1,j+1,k,s),x-1,y-1,z)
    e = _g(_h(i,j,k+1,s),x,y,z-1);   f = _g(_h(i+1,j,k+1,s),x-1,y,z-1)
    g = _g(_h(i,j+1,k+1,s),x,y-1,z-1); h = _g(_h(i+1,j+1,k+1,s),x-1,y-1,z-1)
    l0 = a+u*(b-a); l1 = c+u*(d-c); l2 = e+u*(f-e); l3 = g+u*(h-g)
    m0 = l0+v*(l1-l0); m1 = l2+v*(l3-l2)
    return m0+w*(m1-m0) + def_

@njit(parallel=True, fastmath=True)
def _run(x, y, z, octv, gain, lac, seed, mode):
    o = np.empty(x.size, np.float32)
    for q in prange(x.size):
        a = 1.; t = 0.; n = 0.; X = x[q]; Y = y[q]; Z = z[q]; prev = 1.
        for k in range(octv):
            v = pn(X, Y, Z, seed+k)
            if mode == 1:                       # crêtes
                v = 1-abs(v)*1.6
                v = max(v, 0.); v = v*v*prev; prev = min(max(v*1.6, 0.), 1.)
            elif mode == 2: v = abs(v)*1.6      # billow
            t += a*v; n += a; a *= gain
            X = X*lac+17.3; Y = Y*lac-9.1; Z = Z*lac+4.7
        o[q] = t/n
    return o

@njit(parallel=True, fastmath=True)
def _wor(x, y, z, seed):
    f1 = np.empty(x.size, np.float32); f2 = np.empty(x.size, np.float32)
    for q in prange(x.size):
        i = int(np.floor(x[q])); j = int(np.floor(y[q])); k = int(np.floor(z[q])); a = 9.; b = 9.
        for di in range(-1, 2):
            for dj in range(-1, 2):
                for dk in range(-1, 2):
                    h = _h(i+di, j+dj, k+dk, seed)
                    dx = i+di+(h & 1023)/1023.-x[q]; dy = j+dj+((h >> 10) & 1023)/1023.-y[q]; dz = k+dk+((h >> 20) & 1023)/1023.-z[q]
                    d = dx*dx+dy*dy+dz*dz
                    if d < a: b = a; a = d
                    elif d < b: b = d
        f1[q] = np.sqrt(a); f2[q] = np.sqrt(b)
    return f1, f2

def _p(x, y, z):
    x, y, z = np.broadcast_arrays(x, y, z)
    return x.shape, x.astype(np.float64).ravel(), y.astype(np.float64).ravel(), z.astype(np.float64).ravel()
def fbm(x, y, z=0., o=7, gain=.5, lac=2.03, seed=0):
    s, x, y, z = _p(x, y, z); return _run(x, y, z, o, gain, lac, seed, 0).reshape(s)
def ridged(x, y, z=0., o=7, gain=.55, lac=2.07, seed=0):
    s, x, y, z = _p(x, y, z); return _run(x, y, z, o, gain, lac, seed, 1).reshape(s)
def billow(x, y, z=0., o=7, gain=.5, lac=2.03, seed=0):
    s, x, y, z = _p(x, y, z); return _run(x, y, z, o, gain, lac, seed, 2).reshape(s)
def worley(x, y, z=0., seed=0):
    s, x, y, z = _p(x, y, z); a, b = _wor(x, y, z, seed); return a.reshape(s), b.reshape(s)
def sstep(a, b, x):
    t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)
