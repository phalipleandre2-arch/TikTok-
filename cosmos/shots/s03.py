"""Planète bleue/violette, rochers au premier plan (images 210-231)"""
from base import *
N_FRAMES = 22; cam = Cam((250, 395), (208, 401), 1.0)
def build():
    import bl
    s = bl.reset(cam, 22, 10, True); c = (240, 395, 335); L = (.9, -.25, .45)
    x, y, X, Y, Z = bl.sph_tex(*c, 2048); g = guide(211, 4.5, [(60, 620, 70)])
    q = N.fbm(X*4, Y*4, Z*4, o=6, seed=3); col = look(g, x+q*14, y+N.fbm(X*4+9, Y*4, Z*4, o=6, seed=4)*14)
    basin = N.sstep(1.05, .7, np.hypot((x-285)/165, (y-385)/200)); can = N.sstep(.5, .1, np.hypot((x-215)/170, (y-420)/170))
    r1 = N.ridged(X*7+q, Y*12+q*2, Z*7, o=7, seed=7); r2 = 1-N.billow(X*15+q*3, Y*26, Z*15, o=4, seed=8); r3 = N.ridged(X*9+q*2, Y*2.6+q, Z*9, o=8, gain=.62, seed=11)
    h = (r1*.35+r2*.75)*(1-.8*basin)*(1-can)+can*r3*1.5+basin*(1-can)*N.billow(X*12, Y*12, Z*12, o=5, seed=5)*.6
    d = (r2-r2.mean())*(1-basin)*1.4+(r3-r3.mean())*can*3+q*.35; col = col*np.exp(np.clip(d, -2, .8))[..., None]*(1.05*N.sstep(-.85, .15, X+Y*-.1))[..., None]
    sp = N.sstep(.18, .5, N.fbm(X*38, Y*26, Z*38, o=4, seed=2))*N.sstep(75, 15, np.hypot(x-262, (y-460)*.55)); col += lin([1, .55, .8])*sp[..., None]*.5
    bl.planet('planete', *c, col, h, L, relief=.8, bump=.02, spec=.35, spin=(0, 2.5, 0), pw=1.25)
    bl.halo('atmo', *c, lin([.45, .12, 1.]), L=(.8, -.2), width=.012, gain=2.2, wrap=.9, power=1.2, inner=.35)
    m = bl.rockmat('roche', (.05, .055, .10), .55); kw = dict(mat=m, sub=6)
    bl.rock('r1', 95, 40, 150, 7, 3, amp=.45, stretch=(1.15, 1, .8), rot=(.3, .4, .5), **kw)
    bl.rock('r2', 28, 625, 78, 7, 5, amp=.45, stretch=(.95, 1.1, .8), **kw); bl.rock('r3', 212, 850, 50, 8, 8, amp=.45, **kw); bl.rock('r4', 0, 840, 50, 8, 9, **kw)
    bl.rock('r5', 125, 832, 18, 6, 10, mat=m, sub=5); bl.rock('r6', 148, 625, 15, 5, 14, amp=.6, mat=m, sub=5); bl.rock('r7', 165, 665, 8, 5, 13, mat=m, sub=4)
    bl.sun((.8, -.35, -.75), (.42, .45, 1), 6); bl.sun((.5, .8, -.6), (.55, .5, 1), 1.6); return s
st = fx.stars(300, 3, lum=(.05, .7)); du = fx.stars(140, 4, (6, 20), size=(.1, .3), lum=(.02, .25))
def comp(f, a): return compose(cam, f, a, [st], [du], sat=1.04, gamma=1.06)
