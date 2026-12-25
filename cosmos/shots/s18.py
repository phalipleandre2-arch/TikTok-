"""Étoile blanche et astres, fondu au noir (images 538-557)"""
from base import *
N_FRAMES = 20; C = (298, 608, 50); cam = Cam((240, 335), (243, 338), 1.025, n=20)
def build():
    import bl
    s = bl.reset(cam, 20, 10); c, d, n = nebula(539, 6, [(*C[:2], 54), (222, 279, 8), (425, 300, 1)], warp=16, k=.8, scale=70, seed=41, local=.45, dz=3, kind='fil'); bl.card('nebuleuse', blank(c, C), d-1)
    X = bl.sph_tex(*C, 1024); q = N.ridged(X[2]*4, X[3]*4, X[4]*4, o=8, seed=4); r = np.hypot(X[2], X[3]); a = np.arctan2(X[3], X[2]); e = N.sstep(.86, 1, r)**1.5*(.12+.88*(.5+.5*np.cos(a-1.0))**1.6)
    col = e[..., None]*np.float32([1, .9, .78])*1.7+lin([.13, .10, .07])*q[..., None]*(.25+N.sstep(.4, 1, r)[..., None]); bl.planet('astre', *C, col, q, (.4, .6, .5), relief=.4, bump=.05, z=2); bl.halo('ah', *C, lin([1, .85, .65]), (.5, .8), .03, gain=.8, z=2, power=1.6, wrap=.3)
    bl.planet('l1', 340, 611, 10.5, np.full((8, 8, 3), .003), z=4); bl.planet('l2', 222, 279, 7, np.full((8, 8, 3), .002), z=1); return s
st = fx.stars(650, 21, zr=(-30, 5), lum=(.03, 1.1), tint=((1, 1, 1), (1, .9, .75)), size=(.16, .55))
wm = lin([1, .84, .58]); FL = [dict(x=240, y=335, color=wm, core=17, glow=62, gain=2.6, glowg=.65, hs=.3, vs=.2, vlen=70, rays=.8, seed=3), dict(x=283, y=637, color=lin([1, .75, .45]), core=7, glow=14, gain=1.8, glowg=.4), dict(x=271, y=496, color=wm, core=4, glow=14, gain=1.1, glowg=.4), dict(x=413, y=694, color=wm, core=3, glow=8, gain=.8, glowg=.3), dict(x=265, y=410, color=wm, core=2.5, glow=12, gain=.4, glowg=.2)]
SH = np.array(P(420, 315, 1)), np.array(P(438, 372, 1))
def comp(f, a):
    k = max(1-(f/19.6)**1.25, 0)
    m = lambda t: SH[0]*(1-t)+SH[1]*t
    sp = (m(f/19.)[None], .5, np.float32([[1, .9, .75]])*1.2); front = [(*sp[:1], sp[1], sp[2]*3, np.array([[-.12, .55, 0]]), 1.)]
    return compose(cam, f, a, [st], front, FL, streak=(1, .02), fade=k, hide=.0, bloom=(.09, .07, .05, .03))
