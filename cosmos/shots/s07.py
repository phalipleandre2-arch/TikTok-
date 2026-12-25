"""Planète noire fissurée d'énergie bleue, recul rapide (images 298-319)"""
from base import *
N_FRAMES = 22; C = (245, 433, 198); cam = Cam((245, 433), s0=1.44, s1=1., a0=(250, 440), b=(245, 433), ease=2.)
def build():
    import bl
    s = bl.reset(cam, 22, 12); c, d, n = nebula(319, 9, [(*C[:2], 220)], warp=16, k=1.3, scale=50, seed=3, kind='fil', aniso=(1.6, .7)); bl.card('fond', blank(c, C), d-5)
    x, y, X, Y, Z = bl.sph_tex(*C, 2048); g = guide(319, 3.5); q = N.fbm(X*4, Y*4, Z*4, o=7, seed=1); q2 = N.fbm(X*4+7, Y*4, Z*4, o=7, seed=2); col = look(g, x+q*12, y+q2*12)
    w1, w2 = N.worley(X*7+q*1.4, Y*7+q2*1.4, Z*7, 3); w3, w4 = N.worley(X*20+q*4, Y*20+q2*4, Z*20, 5); r = N.ridged(X*6+q, Y*6, Z*6, o=8, gain=.6, seed=9)
    sn = N.sstep(-.12, -.5, Y+q*.35)
    patch = N.sstep(.02, .22, lum(col))*(1-sn*.6); fine = N.ridged(X*15+q*3, Y*11, Z*15, o=7, gain=.65, seed=14)
    col = col*(1-patch[..., None])*(.55+.9*r[..., None])+col*patch[..., None]*np.exp((fine-fine.mean())*2.6)[..., None]*1.8
    col *= (1-.75*N.sstep(.10, .02, w2-w1)*(1-sn))[..., None]; rk = N.sstep(.05, .3, N.fbm(X*9, Y*14, Z*9, o=7, seed=22)); col *= (1-.7*rk*sn)[..., None]
    col = col*np.float32([.8, .9, 1.12]); col += lin([.12, .16, .28])*(.12*N.sstep(.55, .8, r))[..., None]
    bl.planet('planete', *C, col, r*.8+fine*.35+w1*.4-rk*.25, (.25, -.8, .55), relief=.6, bump=.035, spec=.3, spin=(3, 3, 0), pw=1.1)
    bl.halo('atmo', *C, lin([.10, .55, 1]), (0, -1), .035, gain=1.0, power=1.4, wrap=.5, inner=.9); return s
st = fx.stars(260, 9, lum=(.03, .6), tint=((.8, .9, 1), (1, .8, .7)))
def comp(f, a): return compose(cam, f, a, [st], streak=(.9, .02, 200, 5, (.4, .7, 1)), sat=1.15, bloom=(.12, .12, .09, .05))
