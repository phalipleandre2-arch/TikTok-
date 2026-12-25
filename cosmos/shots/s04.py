"""Déchirure violette : colonne rocheuse, croissant de lumière, sphère (images 232-253)"""
from base import *
N_FRAMES = 22; cam = Cam((418, 435), (405, 400), 1.03)
ARC = smooth([(205, 20), (240, 115), (300, 190), (350, 270), (385, 345), (418, 435)])
def build():
    import bl
    s = bl.reset(cam, 22, 10, True); x, y = grid()
    c, d, n = nebula(233, 5, [(245, 740, 74), (205, 215, 62)], warp=9, k=.9, scale=60, kind='fil', seed=4, dz=1.5, aniso=(.8, 1.5), km=.06+1.05*N.sstep(330, 200, x))
    w = N.fbm(x/60, y/60, 1, o=7, seed=9); spine = [(300, 230), (240, 320), (212, 400), (208, 480), (200, 580), (190, 680), (182, 790), (178, 900)]
    ds, t = path_dist(x+w*26, y, smooth(spine)); v = N.ridged(x/26+w*1.5, y/120+w, 0, o=8, gain=.62, seed=12)
    veins = np.exp(-(ds/42)**2)*N.sstep(.38, .8, v)+np.exp(-(ds/2.2)**2)*.9*N.sstep(-.35, .25, w)
    side = N.sstep(-150, 40, x-90)*N.sstep(230, 160, x); rel = N.ridged(x/55, y/85, 7, o=9, gain=.6, seed=31)
    c = c+veins[..., None]*lin([.95, .45, .95])*.55*N.sstep(180, 330, y)[..., None]; c *= (1-.55*side*N.sstep(.5, .25, rel))[..., None]
    da, ta = path_dist(x+w*3, y+w*3, ARC); wd = .8+2.3*np.clip(np.sin(np.clip(ta, 0, 1)*np.pi), 0, 1)**1.2
    inner = np.clip(((x-300)*.86-(y-200)*.52)*-1/26, 0, 4)*N.sstep(0, .2, ta)
    hot = np.exp(-(da/wd)**2)*1.6+np.exp(-da/9)*.22*(1-.6*ta); col = lin([1, .82, .78])*(1-ta[..., None])+lin([1, .15, .75])*ta[..., None]
    web = np.exp(-da/22)*N.sstep(.45, .8, N.ridged(x/20, y/20, 3, o=7, seed=8))*.5*N.sstep(.95, .5, ta)*N.sstep(.15, .4, ta)
    c = c+(hot*N.sstep(0, .12, ta)*(1-.25*N.sstep(.4, .7, v)))[..., None]*col+web[..., None]*lin([.95, .6, .95])
    bl.card('decor', c, d+side*1.2, height=rel*side+v*.5*np.exp(-(ds/55)**2), L=(.7, .3, .5), relief=.35, bump=.5, ref=.5)
    # rocher sombre et sphère : vraie géométrie éclairée par le croissant
    m = bl.rockmat('roche', (.045, .016, .05), .45, 5, .8); bl.rock('masse', 200, 210, 80, 1.5, 21, sub=7, amp=.45, rough=.9, stretch=(1, 1.05, .8), mat=m, spin=(0, 4, 0))
    X = bl.sph_tex(240, 745, 74, 1024); q = N.ridged(X[2]*5, X[3]*5, X[4]*5, o=8, seed=3); e = N.sstep(.35, 1.02, X[3]*.95+X[2]*.15)[..., None]
    pc = lin([.95, .7, .9])*e**1.6*3.2+lin([.6, .1, .5])*(N.sstep(.75, 1, np.hypot(X[2], X[3]))*N.sstep(-.7, .4, X[2]))[..., None]*.6+lin([.10, .03, .12])*.5
    bl.planet('sphere', 240, 745, 74, pc*(.4+q[..., None]*1.3), q, (.2, .9, .4), relief=.7, bump=.06, z=2.8, pw=1.2); bl.halo('sph_h', 240, 745, 74, lin([.9, .4, .9]), (.1, 1), .03, gain=.7, z=2.8, power=2)
    bl.sun((.92, .12, -.38), (1, .5, .9), 5., .25); bl.sun((-.25, .95, -.15), (1, .08, .22), 3., .3); bl.sun((.3, .2, .9), (.45, .3, 1), .35, .5); return s
st = fx.stars(260, 5, lum=(.03, .6), tint=((1, .8, 1), (.8, .7, 1)))
def _emb():
    r = np.random.default_rng(8); n = 260; X = r.normal(120, 45, n); Y = r.uniform(80, 860, n); z = r.uniform(0, 9, n); q = r.random(n)**14
    return np.stack(P(X, Y, z), 1), .3+q*1.3, lin([1, .12, .22])*(.12+q*2.5)[:, None]
em = _emb()
FL = [dict(x=300, y=588, color=lin([.2, .65, .95]), core=1, glow=70, gain=0, glowg=.28), dict(x=330, y=215, color=lin([.95, .6, .85]), core=1, glow=95, gain=0, glowg=.3)]
def comp(f, a): return compose(cam, f, a, [st], [em], FL, sat=1.15)
