"""Galaxie bleue et sphère de verre noire (images 276-297)"""
from base import *
N_FRAMES = 22; cam = Cam((258, 432), (255, 438), 1.27); C = (258, 432, 87)
g0 = guide(277, 6, [(258, 432, 100), (372, 157, 14)])
def build():
    import bl
    s = bl.reset(cam, 22, 12); c, d, n = nebula(277, 6, warp=13, k=1.3, scale=48, seed=11, g=g0, dz=3, local=.5)
    x, y = grid(); w = N.fbm(x/40, y/40, 0, o=7, seed=3); dl, _ = path_dist(x+w*34, y+w*10, [(135, 220), (142, 300), (165, 380), (185, 420)])
    lane = np.exp(-(dl/7)**2)*N.sstep(-.3, .2, N.fbm(x/14, y/14, 2, o=6, seed=5)); c = c*(1-lane[..., None]*np.float32([.35, .72, .7]))
    bl.card('galaxie', blank(c, C), d-1, gain=.8)
    x, y, X, Y, Z = bl.sph_tex(*C, 1024); r = np.hypot(X, Y); a = np.arctan2(Y, X); wob = .014*np.sin(a*2+1)+.008*np.sin(a*5+2.2)
    ring = np.exp(-((r-.93+wob)/.022)**2)*(.5+.5*np.cos(a-.5))**1.5*2.2+np.exp(-((r-.965)/.02)**2)*.45+np.exp(-((r-.84-wob*1.6)/.03)**2)*(.5+.5*np.cos(a+2.2))**2*.35
    col = ring[..., None]*(lin([1, .72, .85])*N.sstep(-.4, .4, X)[..., None]+lin([.45, .7, 1])*N.sstep(.4, -.4, X)[..., None])+lin([.05, .10, .2])*(1+r[..., None]**4*2)
    st_ = N.sstep(.72, .8, N.fbm(X*30, Y*10, 0, o=3, seed=7)+.45*N.sstep(.6, .9, r)*(Y < 0)); col += st_[..., None]*lin([.3, .6, 1])*.6
    bl.planet('verre', *C, col, squash=1.22, z=2.6); 
    for i, (px, py, pr) in enumerate([(372, 157, 8), (462, 735, 26), (35, 862, 9)]):
        x, y, X, Y, Z = bl.sph_tex(px, py, pr, 256); r = np.hypot(X, Y); e = np.exp(-((r-.93)/.05)**2)*(.6+.4*np.cos(np.arctan2(Y, X)-1.))*.12
        bl.planet(f'bulle{i}', px, py, pr, e[..., None]*np.float32([.8, .85, 1])+.002, z=3)
    return s
def _p():
    x, y = grid(); L = lum(look(g0, x, y)); cl = N.sstep(.0, .45, N.fbm(x/26, y/26, 0, o=6, seed=40)); L = np.where(L > .012, L, 0)**.55*(.12+cl)
    p, X, Y = fx.scatter(L, 60000, 3, (-2.5, 2)); r = np.random.default_rng(1); q = r.random(len(p))**9; c = look(g0, X[None], Y[None])[0]; c = c/(c.max(1, keepdims=True)+.02)
    c = c*.5+lin([.35, .68, 1])*.6; red = r.random(len(p)) < .03; c[red] = lin([1, .45, .5]); return p, .16+q*1.0, c*(.028+q*1.2)[:, None]
pt = _p(); st = fx.stars(90, 6, lum=(.1, 1.3), size=(.3, .9), tint=((1, 1, 1), (1, .5, .25), (.6, .8, 1)))
FL = [dict(x=93, y=400, color=lin([1, .35, .2]), core=3, glow=9, gain=.8, glowg=.3)]
def comp(f, a): return compose(cam, f, a, [pt, st], [], FL, sat=1.2, bloom=(.12, .10, .07, .035), streak=(1, .02, 200, 5, (1, .6, .5)))
