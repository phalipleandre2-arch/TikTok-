"""Champ de rochers devant une planète turquoise (images 320-340)"""
from base import *
N_FRAMES = 21; cam = Cam((303, 345), (258, 358), 1.04); C = circle([(100, 325), (262, 500), (490, 608)])
def build():
    import bl
    s = bl.reset(cam, 21, 14, True); H8 = [(303, 345, 42), (218, 378, 36), (365, 370, 24), (297, 213, 16)]
    x, y, X, Y, Z = bl.sph_tex(*C, 2800); g = guide(321, 5, H8); q = N.fbm(X*7, Y*7, Z*7, o=7, seed=1); q2 = N.fbm(X*7+5, Y*7, Z*7, o=7, seed=2)
    col = look(g, x+q*16, y+q2*16); vis = N.sstep(0, 45, (x-160)*.79+(y-325)*.61)*N.sstep(-40, 40, 605-y+(x-300)*.35); col = col*vis[..., None]+lin([.02, .38, .44])*(1-vis[..., None])
    r = N.ridged(X*13+q*2, Y*9+X*6, Z*13, o=8, seed=5); w1, w2 = N.worley(X*210, Y*210, Z*210, 6); mask = N.sstep(-.05, .25, N.fbm(X*6+1, Y*10, Z*6, o=6, seed=8)+.0)*N.sstep(480, 330, y)
    col = col*np.exp((r-r.mean())*1.1)[..., None]*(1+mask*(N.sstep(.6, .15, w1)*1.5-.45))[..., None]
    st1 = N.ridged(X*3.5+Y*4+q*.6, Y*9-X*5, Z*4, o=6, seed=12); col += lin([.05, .55, 1])*(N.sstep(.62, .95, st1)*N.sstep(500, 300, y))[..., None]*.4
    rr = np.hypot(X, Y); col += lin([0, 1, .98])*(N.sstep(.90, .992, rr)**2.*N.sstep(.3, -.5, Y))[..., None]*.95
    bl.planet('planete', *C, col, r+.6*mask*(1-w1), (-.35, -.6, .7), relief=.45, bump=.005, spin=(0, .4, 0), z=-14); bl.halo('atmo', *C, lin([0, .85, .85]), (-.6, -.8), .008, gain=.9, wrap=.8, inner=.35, power=.7, z=-14)
    m = bl.rockmat('roche', (.035, .06, .07), .38, 3.5, .9, .8); k6 = dict(mat=m, sub=7, freq=1.4, rough=.75, facet=.5)
    for i, t in enumerate([(70, 130, 175, 5), (255, 40, 135, 5.5), (365, -45, 85, 5), (165, 215, 85, 4.5), (120, 10, 200, 3)]): bl.rock(f'plafond{i}', *t, seed=31+i, amp=.36, rot=(i, i*.6, -.6), stretch=(1.1, .95, .7), **k6)
    bl.rock('sol', 235, 800, 205, 6, 33, amp=.36, stretch=(1.0, 1.08, .8), rot=(.2, 0, .2), **k6); bl.rock('g', 60, 600, 82, 4, 35, amp=.36, stretch=(1.15, .8, .8), **k6)
    bl.rock('dr', 480, 745, 100, 7, 37, amp=.36, stretch=(.7, 1.1, .8), **k6); bl.rock('dr2', 455, 860, 75, 8, 38, amp=.36, **k6); bl.rock('g2', 0, 760, 34, 9, 39, mat=m, sub=6); bl.rock('bas', 110, 800, 110, 5, 45, amp=.4, **k6)
    ms = bl.rockmat('silhouette', (.02, .035, .045), .6, 3, .6)
    for i, (a, b, c_, z) in enumerate([(303, 345, 34, 2), (219, 378, 28, 3), (363, 370, 17, 2), (297, 213, 12, 1), (344, 423, 7, 1), (116, 437, 12, 5), (145, 638, 8, 5), (374, 102, 6, 0), (410, 295, 5, 0), (398, 330, 5, 1), (232, 361, 4, 1), (420, 395, 4, 1), (447, 520, 4, 1), (343, 528, 4, 1), (405, 568, 5, 1), (470, 518, 3, 0), (200, 497, 6, 4), (252, 522, 7, 4), (356, 612, 4, 3), (300, 330, 3, 0), (365, 275, 4, 0)]):
        bl.rock(f'a{i}', a, b, c_, z, 50+i, sub=6 if c_ > 10 else 4, amp=.4, mat=ms if z < 4 else m, facet=1., rough=.4, rot=(i, i*2, i*.7), stretch=(1, .8+.5*((i*37) % 10)/10, .8), spin=(6, 9, 4), nf=21)
    bl.sun((.85, -.05, -.45), (.3, .85, 1), 11); bl.sun((.5, .8, -.22), (.4, .85, .95), 4.); bl.sun((.6, -.3, .25), (.1, .6, .6), .35); return s
st = fx.stars(60, 9, lum=(.03, .3)); du = fx.stars(200, 10, (2, 14), size=(.1, .25), lum=(.02, .25), tint=((.5, .9, 1),))
def comp(f, a): return compose(cam, f, a, [st], [du], streak=None, sat=1.15, bloom=(.09, .08, .05, .03))
