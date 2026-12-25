"""Limbe de planète violette/cyan et étoile bleue (images 363-384)"""
from base import *
N_FRAMES = 22; C = (-335, 500, 625); cam = Cam((290, 500), (335, 500), 1.0)
def build():
    import bl
    s = bl.reset(cam, 22, 12); x, y, X, Y, Z = bl.sph_tex(*C, 3400); g = guide(384, 5); q = N.fbm(X*9, Y*9, Z*9, o=7, seed=1); q2 = N.fbm(X*9+4, Y*9, Z*9, o=7, seed=2)
    col = look(g, x+45+q*13, y+q2*13); r = N.ridged(X*30+q*2, Y*16+q, Z*30, o=8, gain=.62, seed=3); b = 1-N.billow(X*50+q*3, Y*28+X*30, Z*50, o=6, seed=5); v = N.ridged(X*16+q*3, Y*5+q2, Z*16, o=8, gain=.6, seed=8)
    band = N.sstep(58, 18, path_dist(x+q*16, y, smooth([(150, 285), (185, 380), (195, 480), (180, 580), (175, 690)]))[0])
    col = col*np.exp(((b-b.mean())*2.2*(1-band)+(v-v.mean())*2.8*band+(r-r.mean())*.8))[..., None]*1.2*(1-.6*N.sstep(.62, .45, X))[..., None]
    bl.planet('planete', *C, col, r*.5+b*.35*(1-band)+v*.9*band, (.75, .25, .6), relief=.65, bump=.014, spec=.12, spin=(0, 1.2, 0), pw=1.15)
    bl.halo('atmo', *C, lin([.40, .16, 1]), (1, 0), .016, gain=2.6, wrap=.9, power=1, inner=.5); return s
st = fx.stars(420, 12, lum=(.04, .8), tint=((.8, .9, 1), (1, .9, .9)))
FL = [dict(x=360, y=125, color=lin([.0, .55, .95]), core=9, glow=62, gain=1.2, glowg=1.)]
def comp(f, a): return compose(cam, f, a, [st], [], FL, streak=None, sat=1.06, bloom=(.09, .06, .025, .012))
