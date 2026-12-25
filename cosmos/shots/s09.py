"""Planète rouge (images 341-362)"""
from base import *
N_FRAMES = 22; C = (250, 445, 133); cam = Cam((250, 445), (252, 455), 1.24); B = circle([(8, 480), (105, 610), (185, 871)])
def build():
    import bl
    s = bl.reset(cam, 22, 12, True); hs = [(*C[:2], 145), (77, 240, 33), (360, 830, 42), (30, 640, 110), (80, 790, 140)]
    c, d, n = nebula(343, 7, hs, warp=17, k=.95, scale=80, seed=5, kind='fil', dz=3, local=.4); x, y = grid(); w = N.fbm(x/70, y/70, 0, o=7, seed=2)
    f1 = N.ridged(x/95+w*1.3, y/95+w, 5, o=5, gain=.5, seed=19); a = N.sstep(260, 60, np.hypot(x-120, (y-230)*.8))+N.sstep(620, 780, y)*N.sstep(150, 260, x)
    c += lin([1, .10, .12])*(N.sstep(.80, .97, f1)*a)[..., None]*.55; bl.card('nebuleuse', blank(c, (*C[:2], C[2]*.8)), d*3-45)
    x, y, X, Y, Z = bl.sph_tex(*C, 1800); g = guide(343, 4); q = N.fbm(X*3, Y*3, Z*3, o=7, seed=4); col = look(g, x+q*11, y+N.fbm(X*3, Y*3+4, Z*3, o=7, seed=6)*11)
    b = N.billow(X*4+Y*2+q, Y*4+q*1.4, Z*4, o=7, seed=8); r = N.ridged(X*9, Y*9, Z*9, o=8, gain=.6, seed=3); dark = N.sstep(.05, .5, Y+q*.5-X*.35)
    col = col*np.exp((b-b.mean())*2.6)[..., None]*(1-.55*dark)[..., None]+lin([.16, .11, .2])*(dark*N.sstep(.45, .8, r)*.35)[..., None]
    bl.planet('planete', *C, col, b*.8+r*.4, (.55, -.5, .6), relief=.6, bump=.05, spin=(0, 5, 0)); bl.halo('atmo', *C, lin([1, .15, .2]), (.7, -.6), .015, gain=.5, inner=.6)
    x, y, X, Y, Z = bl.sph_tex(*B, 1600); q = N.fbm(X*6, Y*6, Z*6, o=7, seed=14); r = N.ridged(X*8+q, Y*14, Z*8, o=8, seed=15)
    bl.planet('geante', *B, (lin([.62, .16, .30])*(1+q[..., None]*.9)*(.35+1.0*r[..., None])+lin([.7, .03, .08])*N.sstep(.1, .35, q)[..., None]*.35)*(N.sstep(.80, 1., np.hypot(X, Y))**1.5*(.4+.9*N.sstep(-.1, .25, q)))[..., None]*.8*np.float32([.8, .8, 1.25]), r, (.8, .4, .4), relief=.6, bump=.02, z=9, spin=(0, 3, 0)); bl.halo('g_h', *B, lin([.9, .2, .4]), (.9, .3), .008, gain=.5, z=9)
    x, y, X, Y, Z = bl.sph_tex(77, 240, 30, 512); r = N.ridged(X*3, Y*3, Z*3, o=8, seed=16); bl.planet('lune', 77, 240, 30, lin([.62, .05, .07])*(r[..., None]*1.3+.12), r, (.6, -.3, .5), bump=.08, z=-30)
    m = bl.rockmat('roche', (.12, .05, .07), .7, 4, .5); bl.rock('ast', 392, 850, 42, 6, 71, sub=6, amp=.4, stretch=(1.1, .9, .8), mat=m)
    R = np.random.default_rng(4)
    for i, (a, b_, c_) in enumerate([(243, 828, 13), (340, 720, 9), (305, 780, 9), (352, 770, 10), (286, 806, 6), (294, 852, 9), (12, 392, 11), (300, 800, 5), (88, 455, 5), (40, 490, 9)]): bl.rock(f'p{i}', a, b_, c_, 5, 80+i, sub=5, amp=.45, mat=m, rot=(i, i, 0), spin=(8, 10, 5))
    for i in range(60):
        k = i < 32; X = R.normal(45, 32) if k else R.uniform(215, 480); Y = R.normal(465, 26) if k else R.normal(700, 45); bl.rock(f'q{i}', X, Y, R.uniform(1, 4), R.uniform(3, 7), 100+i % 9, sub=3, amp=.5, mat=m, rot=(i, i*2, 0))
    bl.sun((.4, .6, -.25), (1, .2, .35), 3); bl.sun((-.5, .8, .5), (.8, .5, .8), .9); return s
st = fx.stars(160, 9, lum=(.03, .7), tint=((1, .5, .5), (1, .8, .8)))
FL = [dict(z=-45, x=62, y=133, color=lin([1, .25, .45]), core=1, glow=40, gain=0, glowg=.45)]+[dict(z=-45, x=a, y=b, color=lin([1, .6, .8]), core=1.5, glow=6, gain=1.2, glowg=.3) for a, b in ((62, 133), (55, 141), (64, 148), (346, 71))]
def comp(f, a): return compose(cam, f, a, [st], [], FL, streak=None)
